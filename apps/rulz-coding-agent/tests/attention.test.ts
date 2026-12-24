import { describe, expect, it, vi } from 'vitest'
import { Attention, AttentionRule, type AttentionDeps, type AttentionSignal } from '../src/main/attention'
import { QUEUE_PAUSED_BY_OWNER, QUEUE_STOPPED_BY_OWNER } from '../src/main/agent/queue'
import { codingRefusesSettings } from '../src/main/agent/codingRuns'
import { parseSettings } from '../src/main/settings'
import { QUEUE_CLOSED_WHY } from '../src/main/project/store'

const PROJECT = 'C:\\coding\\Video Upscaler'

const prompt = (kind: string | null): unknown => ({
  type: 'prompt',
  projectPath: PROJECT,
  prompt: kind && { id: 'p', kind, question: 'SECRET?', detail: 'rm -rf SECRET', message: 'SECRET' }
})
const end = (outcome: string, more: object = {}): unknown => ({ type: 'task-end', projectPath: PROJECT, task: { id: 't', outcome }, ...more })
const queue = (state: string, more: object = {}): unknown => ({ projectPath: PROJECT, items: [], state, ...more })
const batch = (activeId: string | null, run: object = {}, stopping: string | null = null): unknown => ({
  activeId,
  stopping,
  runs: [{ id: 'r', projectPath: PROJECT, status: 'done', ...run }]
})

const body = (s: AttentionSignal): string | null => (s && 'body' in s ? s.body : null)

function feed(steps: [string, unknown][]): string[] {
  const rule = new AttentionRule()
  return steps.map(([c, p]) => body(rule.onBroadcast(c, p))).filter((b): b is string => b !== null)
}

describe('the attention rule', () => {
  it('words each kind of question without saying what is in it', () => {
    const rule = new AttentionRule()
    const said = ['approval', 'question', 'stuck'].map((k) => rule.onBroadcast('agent:event', prompt(k)))
    for (const s of said) {
      expect(s).toMatchObject({ title: 'Video Upscaler', prompt: true })
      expect(body(s)).not.toContain('SECRET')
    }
    expect(new Set(said.map(body)).size).toBe(3)
    expect(rule.onBroadcast('agent:event', prompt(null))).toEqual({ clear: true })
  })

  it('words each way a task ends differently, and says nothing about a stopped one', () => {
    const said = [
      end('done'),
      end('error'),
      end('done', { cutOff: true }),
      end('done', { checks: { works: 1, broken: 1, couldNotRun: 0 } }),
      end('done', { checks: { works: 1, broken: 0, couldNotRun: 1 } })
    ].map((e) => feed([['agent:event', e]])[0])
    expect(new Set(said).size).toBe(5)
    expect(feed([['agent:event', end('stopped')]])).toEqual([])
  })

  it('gives one alert for the last task of a queue (task-end goes out while the queue still runs)', () => {
    expect(
      feed([
        ['queue:changed', queue('running')],
        ['agent:event', end('done')],
        ['queue:changed', queue('running')],
        ['agent:event', end('done')],
        ['queue:changed', queue('idle')]
      ])
    ).toEqual(['The queue is finished.'])
  })

  it('alerts when the queue pauses with a problem, but not for the owner, the closing app or a loaded queue', () => {
    const paused = (why: string): string[] => feed([['queue:changed', queue('running')], ['agent:event', end('error')], ['queue:changed', queue('paused', { pausedWhy: why })]])
    expect(paused('The task failed: SECRET')).toEqual(['The queue paused because of a problem. Have a look.'])
    for (const why of [QUEUE_PAUSED_BY_OWNER, QUEUE_STOPPED_BY_OWNER, QUEUE_CLOSED_WHY]) expect(paused(why)).toEqual([])
    expect(feed([['queue:changed', queue('running')], ['agent:event', end('stopped')], ['queue:changed', queue('paused', { pausedWhy: 'The task was stopped.' })]])).toEqual([])
    expect(feed([['queue:changed', queue('paused', { pausedWhy: 'The task failed.' })]])).toEqual([])
  })

  it('alerts once when a batch run ends, not for its tasks, and not when the owner stopped it', () => {
    expect(feed([['batch:changed', batch('r')], ['agent:event', end('done')], ['batch:changed', batch(null)], ['batch:changed', batch(null)]])).toEqual(['The batch run is finished.'])
    expect(feed([['batch:changed', batch('r')], ['batch:changed', batch(null, { status: 'stopped', stopNote: 'SECRET' })]])).toEqual(['The batch run stopped because of a problem.'])
    expect(feed([['batch:changed', batch('r')], ['batch:changed', batch('r', {}, 'after')], ['batch:changed', batch(null)]])).toEqual([])
    // A later run is not affected by the earlier stop.
    expect(feed([['batch:changed', batch('q', {}, 'now')], ['batch:changed', batch(null)], ['batch:changed', batch('r')], ['batch:changed', batch(null)]])).toHaveLength(1)
  })

  it('does not name the practice folder', () => {
    const rule = new AttentionRule()
    rule.onBroadcast('coding:changed', batch('r'))
    expect(rule.onBroadcast('agent:event', end('done'))).toBeNull()
    expect(rule.onBroadcast('coding:changed', batch(null))).toEqual({ title: 'Coding practice', body: 'The coding practice run is finished.' })
  })
})

function setup(over: Partial<AttentionDeps> = {}) {
  const win = {
    isDestroyed: () => false,
    isFocused: () => false,
    isMinimized: () => true,
    restore: vi.fn(),
    show: vi.fn(),
    focus: vi.fn(),
    flashFrame: vi.fn()
  }
  const made: { show: () => void; close: () => void; click?: () => void }[] = []
  const attention = new Attention({
    window: () => win,
    supported: () => true,
    create: () => {
      const n: (typeof made)[number] & { on: (e: 'click', f: () => void) => void } = { show: vi.fn<() => void>(), close: vi.fn<() => void>(), on: (_e, f) => void (n.click = f) }
      made.push(n)
      return n
    },
    enabled: () => true,
    background: () => false,
    closing: () => false,
    ...over
  })
  return { attention, win, made, ask: () => attention.onBroadcast('agent:event', prompt('question')) }
}

describe('showing it', () => {
  it('flashes and notifies, and a click only brings the window up', () => {
    const { win, made, ask } = setup()
    ask()
    expect(made[0].show).toHaveBeenCalled()
    expect(win.flashFrame).toHaveBeenLastCalledWith(true)
    made[0].click!()
    expect(win.restore).toHaveBeenCalled()
    expect(win.show).toHaveBeenCalled()
    expect(win.focus).toHaveBeenCalled()
  })

  it('keeps one at a time, and takes a question down once it is answered or the window is in front', () => {
    const { attention, win, made, ask } = setup()
    ask()
    ask()
    expect(made[0].close).toHaveBeenCalled()
    attention.onBroadcast('agent:event', prompt(null))
    expect(made[1].close).toHaveBeenCalled()
    expect(win.flashFrame).toHaveBeenLastCalledWith(false)
    attention.onBroadcast('agent:event', end('done'))
    attention.onBroadcast('agent:event', prompt(null))
    expect(made[2].close).not.toHaveBeenCalled()
    attention.dismiss()
    expect(made[2].close).toHaveBeenCalled()
  })

  it('stays quiet when focused, off, in background mode, closing or without a window', () => {
    const quiet: Partial<AttentionDeps>[] = [{ enabled: () => false }, { background: () => true }, { closing: () => true }, { window: () => null }]
    for (const over of quiet) {
      const { win, made, ask } = setup(over)
      ask()
      expect(made).toHaveLength(0)
      expect(win.flashFrame).not.toHaveBeenCalledWith(true)
    }
    const focused = setup()
    focused.win.isFocused = () => true
    focused.ask()
    expect(focused.made).toHaveLength(0)
  })

  it('still flashes when notifications are not supported or fail', () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const fail = (): never => {
      throw new Error('no')
    }
    for (const over of [{ supported: () => false }, { create: fail }]) {
      const { win, ask } = setup(over)
      expect(ask).not.toThrow()
      expect(win.flashFrame).toHaveBeenLastCalledWith(true)
    }
    error.mockRestore()
  })
})

describe('the setting', () => {
  it('is on by default and may change during a coding practice run', () => {
    expect(parseSettings({}).notifyWhenNeeded).toBe(true)
    expect(parseSettings({ notifyWhenNeeded: false }).notifyWhenNeeded).toBe(false)
    expect(codingRefusesSettings({ notifyWhenNeeded: false })).toBe(false)
  })
})
