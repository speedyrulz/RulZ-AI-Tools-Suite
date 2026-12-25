import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { BatchState, Step, TaskRecord } from '../src/shared/types'
import { statusLine } from '../src/lib/alerts'
import { RemoteLink } from '../src/lib/remote'
import { maybeBatch, newRunMemory, seeBatch } from '../src/lib/runWatch'
import { countSteps, elapsedText, everySecond, planCount, stepsText, TaskClocks, type RunningWork } from '../src/lib/taskProgress'
import { combinedStatus, watchedTask, Watcher } from '../src/lib/watchers'

vi.stubGlobal('document', { addEventListener() {} })
vi.mock('@capacitor/core', () => ({ Capacitor: { isNativePlatform: () => false }, SystemBars: {}, SystemBarsStyle: {} }))
vi.mock('@capacitor/app', () => ({ App: {} }))
vi.mock('@capacitor/browser', () => ({ Browser: {} }))
vi.mock('@capacitor/preferences', () => ({ Preferences: {} }))
vi.mock('sonner', () => ({ toast: {} }))

const MIN = 60_000
const step = (id: string, taskId = 'T', status: Step['status'] = 'running'): Step => ({ id, taskId, title: id, status, tool: 'x' })
const task = (over: Partial<TaskRecord> = {}): TaskRecord => ({ id: 'T', title: 'Make it', startedAt: 0, outcome: 'running', steps: [], files: [], ...over })

beforeEach(() => vi.useFakeTimers({ now: 10_000 * MIN }))
afterEach(() => vi.useRealTimers())

describe('time and steps in words', () => {
  it('reads like a clock, with hours only once there are some', () => {
    expect([0, 999, 59_999, 252_000, 3_852_000, 36_000_000, -5000].map(elapsedText)).toEqual(['0:00', '0:00', '0:59', '4:12', '1:04:12', '10:00:00', '0:00'])
  })

  it('counts steps by their id, and the checklist', () => {
    expect([0, 1, 12, 1200].map(stepsText)).toEqual(['', '1 step', '12 steps', '1,200 steps'])
    expect(countSteps(task({ steps: [step('a'), step('b'), step('a', 'T', 'done')] }))).toBe(2)
    expect(planCount([{ text: 'x', status: 'done' }, { text: 'y', status: 'doing' }, { text: 'z', status: 'todo' }])).toEqual({ done: 1, total: 3 })
    expect([planCount([]), planCount(undefined)]).toEqual([null, null])
  })

  it('never lets a screen reader read the clock, only the steps', async () => {
    const { ProgressText } = await import('../src/components/RunningLine')
    const html = (time: string, steps: string, after = true): string => renderToStaticMarkup(createElement(ProgressText, { time, steps, after }))
    expect(html('4:12', '12 steps')).toBe('<span aria-hidden="true" class="tabular-nums"> · 4:12</span> · 12 steps')
    expect(html('', '1 step', false)).toBe('1 step')
    expect(html('4:12', '', false)).toBe('<span aria-hidden="true" class="tabular-nums">4:12</span>')
  })
})

describe('when a task started, by the phone’s clock', () => {
  const now = (): number => Date.now()

  it('takes how far the clocks are apart from a start seen live, also for a later look', () => {
    const c = new TaskClocks()
    // The computer is 10 minutes behind.
    const at = now() - 10 * MIN
    c.started('b', at)
    expect(c.startOf('b', at)).toBe(now())
    vi.advanceTimersByTime(5 * MIN)
    expect(now() - c.startOf('b', at)!).toBe(5 * MIN)
    // Another computer's clock is its own.
    expect(now() - c.startOf('c', now() - MIN)!).toBe(MIN)
  })

  it('goes by the start that arrived soonest: a late message is no slow clock', () => {
    const c = new TaskClocks()
    c.started('b', now() - 100)
    c.started('b', now() - 20 * MIN)
    expect(now() - c.startOf('b', now() - 20 * MIN)!).toBe(20 * MIN - 100)
    // A clock that really changed is taken over after a few.
    for (let i = 0; i < 3; i++) c.started('b', now() - 20 * MIN)
    expect(c.startOf('b', now() - 20 * MIN)).toBe(now())
  })

  it('with only the computer’s time: that, never in the future, and it counts on from there', () => {
    const c = new TaskClocks()
    expect(c.startOf('b', now() - 3 * MIN)).toBe(now() - 3 * MIN)
    const ahead = now() + 7 * MIN
    const start = c.startOf('b', ahead)
    expect(start).toBe(now())
    vi.advanceTimersByTime(MIN)
    expect(c.startOf('b', ahead)).toBe(start)
  })

  it('says nothing rather than days when the clocks were never compared', () => {
    const c = new TaskClocks()
    const at = now() - 2000 * MIN
    expect(c.startOf('b', at)).toBeNull()
    c.started('b', at)
    expect(c.startOf('b', at)).toBe(now())
    expect(c.startOf('b', Number.NaN)).toBeNull()
  })
})

describe('the ticking', () => {
  const page = () => {
    const listeners = new Set<() => void>()
    return {
      visibilityState: 'visible' as DocumentVisibilityState,
      addEventListener: (_: string, f: never) => void listeners.add(f),
      removeEventListener: (_: string, f: never) => void listeners.delete(f),
      listeners,
      show(v: DocumentVisibilityState) {
        this.visibilityState = v
        for (const f of listeners) f()
      }
    }
  }

  it('ticks as each second is full, not while the page is hidden, and leaves nothing behind', () => {
    const doc = page()
    const tick = vi.fn()
    const stop = everySecond(doc as never, Date.now() - 300, tick)
    vi.advanceTimersByTime(699)
    expect(tick).toHaveBeenCalledTimes(0)
    vi.advanceTimersByTime(1)
    expect(tick).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(5000)
    expect(tick).toHaveBeenCalledTimes(6)
    doc.show('hidden')
    expect(vi.getTimerCount()).toBe(0)
    vi.advanceTimersByTime(60_000)
    expect(tick).toHaveBeenCalledTimes(6)
    doc.show('visible')
    expect(tick).toHaveBeenCalledTimes(7)
    stop()
    expect(vi.getTimerCount()).toBe(0)
    expect(doc.listeners.size).toBe(0)
  })
})

describe('the ongoing notification', () => {
  const work: RunningWork = { taskId: 'T', projectPath: 'C:\\p', startedAt: 1, steps: 12, plan: { done: 1, total: 3 }, canStop: true }
  const base = { computer: 'pc', link: 'connected' as const, project: 'p', running: true, task: 'Make it', doing: 'Editing files', prompt: null, work }

  it('says the steps after what the agent does, also when that is cut', () => {
    expect(statusLine(base)).toEqual({ title: 'Working on “Make it”', text: 'Editing files · 12 steps' })
    expect(statusLine({ ...base, doing: 'x'.repeat(500) }).text).toMatch(/… · 12 steps$/)
    expect(statusLine({ ...base, work: { ...work, steps: 0 } }).text).toBe('Editing files')
    // A question is quoted as it is.
    expect(statusLine({ ...base, prompt: { id: 'q', kind: 'question', question: 'Which?' } }).text).toBe('Which?')
  })

  it('carries the task of the one computer shown, only while connected', () => {
    const idle = { id: 'a', name: 'pc-a', input: { computer: 'pc-a', link: 'connected' as const, running: false, prompt: null } }
    const b = { id: 'b', name: 'pc-b', input: base }
    expect(combinedStatus([idle, b], 'a')).toMatchObject({ computerId: 'b', work: { taskId: 'T' } })
    const asks = { id: 'c', name: 'pc-c', input: { ...base, prompt: { id: 'q', kind: 'question' as const, question: 'Which?' }, work: { ...work, taskId: 'C' } } }
    expect(combinedStatus([idle, b, asks], 'a')).toMatchObject({ computerId: 'c', work: { taskId: 'C' } })
    expect(combinedStatus([{ ...b, input: { ...base, link: 'connecting' } }], 'b')).not.toHaveProperty('work')
    expect(combinedStatus([idle], 'a')).not.toHaveProperty('work')
  })
})

describe('whether a task may be a practice batch’s', () => {
  const re = { kind: 'practice', target: '', goal: '', record: false, practice: { taskId: 'x', family: 'f', tier: 't' } } as TaskRecord['re']
  const batch = (activeId: string | null): BatchState => ({
    activeId,
    stopping: null,
    runs: [{ id: 'R', label: '', createdAt: 1000, status: activeId ? 'running' : 'done', finishedAt: activeId ? undefined : 2000, projectPath: 'C:\\p', modelName: 'm', kitDir: '', record: false, options: {} as never, items: [] }]
  })

  it('counts not knowing as yes, for practice tasks only', () => {
    const m = newRunMemory()
    const own = task({ startedAt: 1500 })
    const practice = task({ startedAt: 5000, re })
    expect([maybeBatch(m, own, 'C:\\p'), maybeBatch(m, practice, 'C:\\p')]).toEqual([false, false])
    m.learning = true
    expect([maybeBatch(m, own, 'C:\\p'), maybeBatch(m, practice, 'C:\\p')]).toEqual([false, true])
    Object.assign(m, { learning: false, stale: true })
    expect([maybeBatch(m, own, 'C:\\p'), maybeBatch(m, practice, 'C:\\p')]).toEqual([false, true])
    m.stale = false
    seeBatch(m, batch('R'))
    expect([maybeBatch(m, own, 'C:\\p'), maybeBatch(m, practice, 'C:\\p')]).toEqual([true, true])
    seeBatch(m, batch(null))
    // Started after it ended: the owner's own practice.
    expect([maybeBatch(m, own, 'C:\\p'), maybeBatch(m, practice, 'C:\\p')]).toEqual([false, false])
  })
})

describe('a watched computer’s steps', () => {
  it('starts from the whole state, and a status update or a reconnect counts none twice; only numbers are kept', async () => {
    const sockets: { sent: { id: string; channel?: string }[]; onmessage: ((e: { data: string }) => void) | null; onopen: (() => void) | null; onclose: (() => void) | null; readyState: number }[] = []
    let state = task({ steps: [step('1', 'T', 'done'), step('2')], plan: [{ text: 'a', status: 'done' }, { text: 'b', status: 'todo' }] })
    state.steps[0].output = 'megabytes'
    const link = new RemoteLink(() => {
      const s = { sent: [] as never[], readyState: 1, onopen: null, onmessage: null, onclose: null, onerror: null, close() {}, send(data: string) { (s.sent as object[]).push(JSON.parse(data)) } }
      sockets.push(s as never)
      return s as never
    })
    const changed = vi.fn()
    const w = new Watcher({ id: 'b', name: 'pc-b', host: '1', port: 1, token: 't' }, 'Pixel', { changed, observed: () => true, denied: () => undefined }, () => link)
    const last = () => sockets[sockets.length - 1]
    const reply = (m: object): void => last().onmessage!({ data: JSON.stringify(m) })
    const event = (e: object): void => reply({ t: 'event', channel: 'agent:event', payload: { projectPath: 'C:\\p', ...e } })
    const connect = async (): Promise<void> => {
      last().onopen!()
      reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.37.3', name: 'pc' })
      const ask = last().sent.find((m) => m.channel === 'projects:current')!
      reply({ t: 'result', id: ask.id, ok: true, value: { project: { path: 'C:\\p', name: 'p', lastOpened: 0 }, timeline: [], tasks: [state], running: true, prompt: null } })
      await vi.advanceTimersByTimeAsync(0)
    }
    w.start()
    await connect()
    expect(w.summary.task).toEqual({ id: 'T', title: 'Make it', startedAt: 0, re: undefined, steps: 2, plan: { done: 1, total: 2 } })
    event({ type: 'step', step: step('2', 'T', 'done') })
    const calls = changed.mock.calls.length
    event({ type: 'step', step: step('2', 'T', 'done') })
    expect(changed.mock.calls.length).toBe(calls)
    event({ type: 'step', step: step('3') })
    event({ type: 'step', step: step('9', 'another task') })
    expect(w.summary.task?.steps).toBe(3)
    event({ type: 'plan', taskId: 'T', plan: [{ text: 'a', status: 'done' }, { text: 'b', status: 'done' }] })
    event({ type: 'plan', taskId: 'other', plan: [] })
    expect(w.summary.task?.plan).toEqual({ done: 2, total: 2 })

    state = { ...state, steps: [step('1'), step('2'), step('3')] }
    last().onclose!()
    await vi.advanceTimersByTimeAsync(1100)
    await connect()
    event({ type: 'step', step: step('3', 'T', 'done') })
    expect(w.summary.task?.steps).toBe(3)
    event({ type: 'task-end', task: { ...state, outcome: 'done' } })
    expect(w.summary.task).toBeNull()
    event({ type: 'task-start', task: task({ id: 'U' }), item: {} })
    event({ type: 'step', step: step('1', 'U') })
    expect(w.summary.task).toMatchObject({ id: 'U', steps: 1, plan: null })
    expect(w.newestTask).toBe('U')
    w.stop()
  })

  it('keeps no steps in what it remembers', () => {
    expect(JSON.stringify(watchedTask(task({ steps: [{ ...step('1'), output: 'secret output' }] })))).not.toContain('secret output')
  })
})
