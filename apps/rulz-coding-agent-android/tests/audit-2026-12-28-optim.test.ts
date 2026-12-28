// The speed audit of 2026-12-28: a project comes without the step outputs nobody opened (Step.outputLeft).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { ProjectState, Step, TaskRecord } from '../src/shared/types'
import { DEFAULT_ALERT_PREFS, type AlertAction } from '../src/lib/alerts'
import type { Computer } from '../src/lib/computers'
import { Notifier } from '../src/lib/notifier'
import { link, RemoteLink } from '../src/lib/remote'
import { Watcher } from '../src/lib/watchers'
import { useWorkspace } from '../src/stores/workspace'

/** The computer: it answers like RulZ Coding Agent, `old` like one from before the option was there. */
class Pc {
  asked: { channel: string; args: unknown[] }[] = []
  tasks: TaskRecord[] = []
  running = false
  down = false
  private socket: any = null
  constructor(readonly old = false) {}

  readonly makeSocket = (): any => {
    const socket: any = { readyState: 1, close: () => socket.onclose?.({}), send: (d: string) => this.heard(socket, JSON.parse(d)) }
    if (this.down) setTimeout(() => socket.onclose({}))
    else setTimeout(() => socket.onopen({}))
    return (this.socket = socket)
  }
  drop(): void {
    this.socket.onclose({})
  }
  event(channel: string, payload: unknown): void {
    this.socket.onmessage({ data: JSON.stringify({ t: 'event', channel, payload }) })
  }
  state(outputs?: 'last' | 'none'): ProjectState {
    const tasks = this.tasks.map((t, i) => {
      if (this.old || !outputs || (outputs === 'last' && i === this.tasks.length - 1)) return t
      return { ...t, steps: t.steps.map((s) => (s.output ? { ...s, output: undefined, outputLeft: true as const } : s)) }
    })
    const timeline = this.tasks.map((t) => ({ id: `say${t.id}`, kind: 'assistant' as const, text: `Finished ${t.id}.`, taskId: t.id }))
    return { project: { path: 'C:\\p', name: 'shop', lastOpened: 0 }, timeline, tasks, running: this.running, prompt: null, runCommand: null, memory: '', context: null, notes: [] }
  }
  asks(channel: string): unknown[][] {
    return this.asked.filter((a) => a.channel === channel).map((a) => a.args)
  }
  private heard(socket: any, m: { t: string; id: string; channel: string; args: any[] }): void {
    const reply = (msg: object): void => void setTimeout(() => socket.onmessage?.({ data: JSON.stringify(msg) }))
    if (m.t === 'hello') return reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.42.0', name: 'pc' })
    this.asked.push({ channel: m.channel, args: m.args })
    if (m.channel === 'projects:current') return reply({ t: 'result', id: m.id, ok: true, value: this.state(m.args[0]?.outputs) })
    if (m.channel === 'task:stepOutput') {
      const found = this.old ? undefined : this.tasks.find((t) => t.id === m.args[1])?.steps.find((s) => s.id === m.args[2])
      return reply({ t: 'result', id: m.id, ...(found ? { ok: true, value: found.output ?? '' } : { ok: false, error: 'That step isn’t there any more.' }) })
    }
    reply({ t: 'result', id: m.id, ok: true, value: null })
  }
}

const step = (taskId: string, status: Step['status'] = 'done'): Step => ({ id: `s${taskId}`, taskId, title: 'Running the tests', tool: 'run_command', status, output: `output of ${taskId}` })
const task = (id: string, outcome: TaskRecord['outcome'] = 'done'): TaskRecord => ({ id, title: `Task ${id}`, startedAt: 0, outcome, files: [], steps: [step(id, outcome === 'running' ? 'running' : 'done')] })
const computer: Computer = { id: 'b', name: 'pc', host: 'h', port: 1, token: 't', slot: 1 }

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

describe('the project on screen', () => {
  const settle = (): Promise<unknown> => vi.advanceTimersByTimeAsync(20)
  const shown = (id: string): Step => useWorkspace.getState().tasks.find((t) => t.id === id)!.steps[0]
  /** Opens a step like its row does. */
  const open = async (id: string): Promise<void> => {
    const done = useWorkspace.getState().loadOutput(shown(id))
    done.catch(() => undefined)
    await settle()
    return done
  }
  const connect = async (pc: Pc): Promise<void> => {
    ;(link as unknown as { makeSocket: unknown }).makeSocket = pc.makeSocket
    link.connect(computer, 'Pixel')
    await settle()
    await sync()
  }
  const sync = async (): Promise<void> => {
    void useWorkspace.getState().resync()
    await settle()
  }
  beforeEach(() => void vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener() {} }) }))
  afterEach(() => {
    link.disconnect()
    useWorkspace.setState({ project: null, tasks: [], timeline: [], selectedTaskId: null })
    vi.unstubAllGlobals()
  })

  it('comes with the output of the newest task only; an older step’s is asked for once it is opened', async () => {
    const pc = new Pc()
    pc.tasks = ['A', 'B', 'C'].map((id) => task(id))
    await connect(pc)
    expect(pc.asks('projects:current')).toEqual([[{ outputs: 'last' }]])
    expect(['A', 'B', 'C'].map((id) => shown(id).output)).toEqual([undefined, undefined, 'output of C'])
    expect(pc.asks('task:stepOutput')).toEqual([])

    await open('A')
    expect(pc.asks('task:stepOutput')).toEqual([['C:\\p', 'A', 'sA']])
    expect(shown('A').output).toBe('output of A')
    expect(shown('A').outputLeft).toBeUndefined()
    expect(shown('B').outputLeft).toBe(true)
  })

  it('an older computer sends everything, and is never asked for what it doesn’t know', async () => {
    const pc = new Pc(true)
    pc.tasks = ['A', 'B'].map((id) => task(id))
    await connect(pc)
    expect(['A', 'B'].map((id) => shown(id).output)).toEqual(['output of A', 'output of B'])
    expect(['A', 'B'].map((id) => shown(id).outputLeft)).toEqual([undefined, undefined])
  })

  it('connecting again leaves the step being read as it is, and lets go of the other tasks’ outputs', async () => {
    const pc = new Pc()
    pc.tasks = ['A', 'B', 'C'].map((id) => task(id))
    await connect(pc)
    await open('A')
    await open('B')
    useWorkspace.getState().selectTask('A')
    await sync()
    expect(shown('A')).toMatchObject({ output: 'output of A' })
    expect(shown('A').outputLeft).toBeUndefined()
    expect(shown('B')).toMatchObject({ outputLeft: true })
    expect(shown('B').output).toBeUndefined()
    expect(pc.asks('task:stepOutput')).toHaveLength(2)
  })

  it('half an output from before the connection dropped is not taken for the whole one', async () => {
    const pc = new Pc()
    pc.tasks = [{ ...task('A', 'running'), steps: [{ ...step('A', 'running'), output: 'the first ha' }] }]
    pc.running = true
    await connect(pc)
    useWorkspace.getState().selectTask('A')
    expect(shown('A').output).toBe('the first ha')
    // Meanwhile that task ended and another one started.
    pc.tasks = [task('A'), task('B', 'running')]
    await sync()
    expect(shown('A')).toMatchObject({ outputLeft: true })
    expect(shown('A').output).toBeUndefined()
    await open('A')
    expect(shown('A').output).toBe('output of A')
  })

  it('says why when the output can’t be had, and a newer state that came first is not overwritten', async () => {
    const pc = new Pc()
    pc.tasks = ['A', 'B'].map((id) => task(id))
    await connect(pc)
    const [, b] = pc.tasks
    pc.tasks = [b]
    await expect(open('A')).rejects.toThrow('That step isn’t there any more.')
    expect(shown('A').outputLeft).toBe(true)

    pc.tasks = [task('A'), b]
    const answer = useWorkspace.getState().loadOutput(shown('A'))
    pc.event('project:changed', { ...pc.state(), tasks: [{ ...task('A'), steps: [{ ...step('A'), output: 'newer' }] }, b] })
    await settle()
    await answer
    expect(shown('A').output).toBe('newer')

    await sync()
    pc.down = true
    pc.drop()
    await expect(open('A')).rejects.toThrow('Not connected to pc.')
  })
})

describe('a computer that is not on screen', () => {
  it('sends no step output at all, and its finished tasks are still told of', async () => {
    const pc = new Pc()
    pc.tasks = [task('A'), task('B', 'running')]
    pc.running = true
    const notes: AlertAction[] = []
    const n = new Notifier()
    const got: (ProjectState | null)[] = []
    const w = new Watcher(
      computer,
      'Pixel',
      { changed: () => undefined, denied: () => undefined, observed: (_, o) => notes.push(...n.observe('b', o, { prefs: DEFAULT_ALERT_PREFS, slot: 1, buttons: false, quiet: false })) },
      () => new RemoteLink(pc.makeSocket)
    )
    const invoke = w.link.invoke.bind(w.link) as (...a: unknown[]) => Promise<unknown>
    ;(w.link as any).invoke = async (...a: unknown[]) => {
      const value = await invoke(...a)
      if (a[0] === 'projects:current') got.push(value as ProjectState)
      return value
    }
    w.start()
    await vi.advanceTimersByTimeAsync(20)
    expect(w.summary).toMatchObject({ running: true, task: { id: 'B', steps: 1 } })

    pc.tasks = [task('A'), task('B')]
    pc.running = false
    pc.event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: pc.tasks[1] })
    await vi.advanceTimersByTimeAsync(20)
    expect(pc.asks('projects:current')).toEqual([[{ outputs: 'none' }], [{ outputs: 'none' }]])
    expect(got.flatMap((s) => s!.tasks.flatMap((t) => t.steps.map((x) => x.output)))).toEqual([undefined, undefined, undefined, undefined])
    expect(notes.filter((a) => a.kind === 'show')).toMatchObject([{ title: 'Done: Task B', body: 'Finished B.' }])
    w.stop()
  })
})
