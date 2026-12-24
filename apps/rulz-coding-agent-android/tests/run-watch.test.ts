import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { BatchItem, BatchItemStatus, BatchRun, BatchState, PendingPrompt, ProjectState, QueueItemStatus, QueueState, TaskRecord } from '../src/shared/types'
import { DEFAULT_ALERT_PREFS, runAlert, type AlertAction } from '../src/lib/alerts'
import type { Computer } from '../src/lib/computers'
import { Notifier, type NotifyContext, type Observation } from '../src/lib/notifier'
import { RemoteLink } from '../src/lib/remote'
import { LEARN_TIMEOUT_MS } from '../src/lib/runWatch'
import { Watcher } from '../src/lib/watchers'

// One notification when the queue or a practice batch ends, or pauses, by itself (lib/runWatch.ts).

const P = 'C:\\work\\shop'
const ctx = (over: Partial<NotifyContext> = {}): NotifyContext => ({ prefs: DEFAULT_ALERT_PREFS, slot: 0, buttons: false, quiet: false, ...over })
const queue = (state: QueueState['state'], items: QueueItemStatus[], over: Partial<QueueState> = {}): QueueState => ({
  projectPath: P,
  state,
  items: items.map((status, i) => ({ id: `r${i}`, text: `Request ${i}`, status })),
  ...over
})
const item = (status: BatchItemStatus, taskRecordId?: string): BatchItem => ({ taskId: 'x', family: 'f', tier: 't', attempt: 1, status, ...(taskRecordId ? { taskRecordId } : {}) })
const run = (over: Partial<BatchRun> = {}): BatchRun => ({
  id: 'R1', label: 'base', createdAt: 1000, status: 'running', projectPath: P, modelName: 'm', kitDir: '', record: false,
  options: { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 0, skills: false }, items: [item('running')], ...over
})
const batch = (activeId: string | null, runs: BatchRun[], stopping: BatchState['stopping'] = null): BatchState => ({ activeId, runs, stopping })
const task = (id: string, outcome: TaskRecord['outcome'], over: Partial<TaskRecord> = {}): TaskRecord => ({ id, title: `Task ${id}`, startedAt: 0, outcome, steps: [], files: [], ...over })
const practice = (id: string, outcome: TaskRecord['outcome'], startedAt: number): TaskRecord =>
  task(id, outcome, { startedAt, re: { kind: 'practice', target: '', goal: '', record: false, practice: { taskId: 'x', family: 'f', tier: 't' } } })
const texts = (actions: AlertAction[]): string[] => actions.flatMap((a) => (a.kind === 'show' ? [`${a.title} | ${a.body}`] : []))

const seeQ = (n: Notifier, state: QueueState, c = ctx()): AlertAction[] => n.seeRuns('a', { kind: 'queue', state }, c)
const seeB = (n: Notifier, state: BatchState, c = ctx()): AlertAction[] => n.seeRuns('a', { kind: 'batch', state }, c)

describe('the queue', () => {
  it('tells once that it finished, with how many requests were done', () => {
    const n = new Notifier()
    expect(seeQ(n, queue('running', ['running', 'waiting']))).toEqual([])
    expect(seeQ(n, queue('running', ['done', 'running']))).toEqual([])
    expect(seeQ(n, queue('idle', ['done', 'done']))).toEqual([{ kind: 'show', id: 100, channel: 'finished', title: 'Queue finished · shop', body: 'All 2 requests done.' }])
    expect(seeQ(n, queue('idle', ['done', 'done']))).toEqual([])
  })

  it('counts only this time round, and what was cleared off the list meanwhile', () => {
    const n = new Notifier()
    seeQ(n, queue('idle', ['done', 'failed']))
    seeQ(n, queue('running', ['done', 'failed', 'running', 'waiting']))
    seeQ(n, queue('running', ['done', 'failed', 'done', 'running']))
    // Clear finished: only the running one is left.
    seeQ(n, { ...queue('running', []), items: [{ id: 'r3', text: '', status: 'running' }] })
    expect(texts(seeQ(n, { ...queue('idle', []), items: [{ id: 'r3', text: '', status: 'done' }] }))).toEqual(['Queue finished · shop | All 2 requests done.'])
    seeQ(n, { ...queue('running', []), items: [{ id: 'r3', text: '', status: 'done' }, { id: 'r4', text: '', status: 'running' }] })
    expect(texts(seeQ(n, { ...queue('idle', []), items: [{ id: 'r3', text: '', status: 'done' }, { id: 'r4', text: '', status: 'done' }] }))).toEqual(['Queue finished · shop | 1 request done.'])
  })

  it('gives no number when it was going, with ended requests on its list, when first seen', () => {
    const n = new Notifier()
    seeQ(n, queue('running', ['done', 'failed', 'running']))
    expect(texts(seeQ(n, queue('idle', ['done', 'failed', 'done'])))).toEqual(['Queue finished · shop | All its requests have run.'])
    // From the next time round it can count.
    seeQ(n, queue('running', ['done', 'failed', 'done', 'running']))
    expect(texts(seeQ(n, queue('idle', ['done', 'failed', 'done', 'done'])))).toEqual(['Queue finished · shop | 1 request done.'])
  })

  it('stopped and emptied by the owner while the phone was away is not "finished"', () => {
    for (const left of [[], ['stopped']] as QueueItemStatus[][]) {
      const n = new Notifier()
      seeQ(n, queue('running', ['running', 'waiting']))
      expect(seeQ(n, queue('idle', left))).toEqual([])
    }
    // Also with requests done before that.
    const n = new Notifier()
    seeQ(n, queue('running', ['done', 'running', 'waiting']))
    expect(seeQ(n, queue('idle', []))).toEqual([])
  })

  it('tells why it paused by itself, in plain words, and says so for a queue that went on after that', () => {
    const n = new Notifier()
    seeQ(n, queue('running', ['running', 'waiting']))
    expect(texts(seeQ(n, queue('paused', ['failed', 'waiting'], { pausedWhy: 'The task failed: **npm** could not `build` it.' }), ctx({ computer: 'office-pc' })))).toEqual([
      'Queue paused · shop on office-pc | The task failed: npm could not build it.'
    ])
    seeQ(n, queue('running', ['failed', 'running']))
    expect(texts(seeQ(n, queue('idle', ['failed', 'done'])))).toEqual(['Queue finished · shop | 1 of 2 requests done.'])
  })

  it('cuts a long reason', () => {
    const [a] = runAlert({ run: 'queue', ended: 'paused', projectPath: P, why: 'x'.repeat(1000) }, { prefs: DEFAULT_ALERT_PREFS, finishedCount: 0 })
    expect(a.kind === 'show' && a.body.length).toBe(300)
  })

  it.each(['You paused it.', 'You stopped it.', 'The task was stopped.', 'The app was closed while the queue ran.'])('says nothing when the owner did it: %s', (pausedWhy) => {
    const n = new Notifier()
    seeQ(n, queue('running', ['running']))
    expect(seeQ(n, queue('paused', ['stopped'], { pausedWhy }))).toEqual([])
    expect(seeQ(n, queue('idle', []))).toEqual([])
  })

  it('says nothing about one that had ended when first seen', () => {
    expect(seeQ(new Notifier(), queue('idle', ['done']))).toEqual([])
    expect(seeQ(new Notifier(), queue('paused', ['failed'], { pausedWhy: 'The task failed: x' }))).toEqual([])
  })

  it('a project switch or close is not "finished"', () => {
    const o = (path: string | null): Observation => ({ project: path ? { path, name: 'x' } : null, running: false, runningTaskId: null, prompt: null, tasks: [], timeline: [] })
    for (const other of ['C:\\other', null]) {
      const n = new Notifier()
      seeQ(n, queue('running', ['running']))
      n.observe('a', o(P), ctx())
      n.observe('a', o(other), ctx())
      expect(seeQ(n, queue('idle', ['done']))).toEqual([])
    }
    // Another project's queue is not this one's end either.
    const n = new Notifier()
    seeQ(n, queue('running', ['running']))
    expect(seeQ(n, queue('idle', [], { projectPath: 'C:\\other' }))).toEqual([])
  })

  it('queued tasks still notify one by one', () => {
    const n = new Notifier()
    seeQ(n, queue('running', ['running', 'waiting']))
    const o = { project: { path: P, name: 'shop' }, prompt: null, timeline: [] }
    n.observe('a', { ...o, running: true, runningTaskId: 'A', tasks: [task('A', 'running')] }, ctx())
    // Between two requests nothing runs: that is not the queue's end.
    const between = n.observe('a', { ...o, running: false, runningTaskId: null, tasks: [task('A', 'done')] }, ctx())
    expect(texts(between)).toEqual(['Done: Task A | Finished in shop.'])
    expect(texts(seeQ(n, queue('idle', ['done', 'done'])))).toEqual(['Queue finished · shop | All 2 requests done.'])
  })
})

describe('what the settings and the screen say', () => {
  it('follows "When a task is finished"', () => {
    const n = new Notifier()
    const off = ctx({ prefs: { ...DEFAULT_ALERT_PREFS, finished: false } })
    seeQ(n, queue('running', ['running']), off)
    expect(seeQ(n, queue('idle', ['done']), off)).toEqual([])
    seeB(n, batch('R1', [run()]), off)
    expect(seeB(n, batch(null, [run({ status: 'done', items: [item('solved')] })]), off)).toEqual([])
  })

  it('says nothing for the computer on screen with the app open, also not later', () => {
    const n = new Notifier()
    seeQ(n, queue('running', ['running']), ctx({ quiet: true }))
    expect(seeQ(n, queue('idle', ['done']), ctx({ quiet: true }))).toEqual([])
    expect(seeQ(n, queue('idle', ['done']))).toEqual([])
  })

  it('a run seen on screen and ended through a watcher (or the other way round) is told once', () => {
    const n = new Notifier()
    seeQ(n, queue('running', ['running']), ctx({ quiet: true }))
    seeB(n, batch('R1', [run()]), ctx({ quiet: true }))
    expect(texts(seeQ(n, queue('idle', ['done']), ctx({ computer: 'pc' })))).toHaveLength(1)
    const done = batch(null, [run({ status: 'done', items: [item('solved')] })])
    expect(texts(seeB(n, done, ctx({ computer: 'pc' })))).toEqual(['Practice batch finished · shop on pc | base: 1 of 1 solved.'])
    expect(seeB(n, done)).toEqual([])
    expect(seeQ(n, queue('idle', ['done']))).toEqual([])
  })

  it('uses the finished ids of its computer, never the waiting one, in turn with finished tasks', () => {
    const n = new Notifier()
    const c = ctx({ slot: 2 })
    const o = { project: { path: P, name: 'shop' }, prompt: null, timeline: [] }
    const ids: number[] = []
    n.observe('a', { ...o, running: true, runningTaskId: 'A', tasks: [task('A', 'running')] }, c)
    const collect = (l: AlertAction[]): void => void ids.push(...l.filter((a) => a.kind === 'show').map((a) => a.id))
    collect(n.observe('a', { ...o, running: false, runningTaskId: null, tasks: [task('A', 'done')] }, c))
    seeQ(n, queue('running', ['running']), c)
    collect(seeQ(n, queue('idle', ['done']), c))
    seeB(n, batch('R1', [run()]), c)
    collect(seeB(n, batch(null, [run({ status: 'done' })]), c))
    expect(ids).toEqual([2100, 2101, 2102])
  })
})

describe('a practice batch', () => {
  const ended = (over: Partial<BatchRun>): BatchState => batch(null, [run({ finishedAt: 9000, ...over })])

  it('tells the score and its label when it finished', () => {
    const n = new Notifier()
    seeB(n, batch('R1', [run()]))
    const items = [item('solved'), item('solved'), item('wrong'), item('solved'), item('timeout')]
    expect(texts(seeB(n, ended({ status: 'done', items })))).toEqual(['Practice batch finished · shop | base: 3 of 5 solved.'])
    expect(seeB(n, ended({ status: 'done', items }))).toEqual([])
  })

  it('tells the reason and the score when it stopped by itself', () => {
    const n = new Notifier()
    seeB(n, batch('R1', [run()]))
    expect(texts(seeB(n, ended({ label: '', status: 'stopped', stopNote: 'The rental is gone.', items: [item('solved'), item('error'), item('pending')] })))).toEqual([
      'Practice batch stopped · shop | 1 of 1 solved, 1 not counted, 1 not run. The rental is gone.'
    ])
  })

  it('says nothing when the owner stopped it', () => {
    // Seen asking to stop, even if it got to the end after all.
    for (const status of ['stopped', 'done'] as const) {
      const n = new Notifier()
      seeB(n, batch('R1', [run()]))
      seeB(n, batch('R1', [run()], 'after'))
      expect(seeB(n, ended({ status, stopNote: 'x' }))).toEqual([])
    }
    // Stopped while the phone was away: no reason given. Or deleted.
    for (const s of [ended({ status: 'stopped' }), batch(null, [])]) {
      const n = new Notifier()
      seeB(n, batch('R1', [run()]))
      expect(seeB(n, s)).toEqual([])
    }
  })

  it('says nothing about one that had ended when first seen', () => {
    expect(seeB(new Notifier(), ended({ status: 'done' }))).toEqual([])
  })

  it('one that ended while the phone was away is told also when the next one goes already', () => {
    const n = new Notifier()
    seeB(n, batch('R1', [run()], 'after'))
    const n2 = new Notifier()
    seeB(n2, batch('R1', [run()]))
    const next = batch('R2', [run({ id: 'R2', createdAt: 9500 }), run({ status: 'done', finishedAt: 9000, items: [item('solved')] })])
    expect(seeB(n, next)).toEqual([])
    expect(texts(seeB(n2, next))).toEqual(['Practice batch finished · shop | base: 1 of 1 solved.'])
    // The stop asked of the first is not the second's.
    expect(texts(seeB(n, batch(null, [run({ id: 'R2', createdAt: 9500, status: 'done' })])))).toHaveLength(1)
  })
})

describe('the tasks of a practice batch', () => {
  const o = (tasks: TaskRecord[], prompt: PendingPrompt | null = null): Observation => {
    const going = tasks.find((t) => t.outcome === 'running')
    return { project: { path: P, name: 'shop' }, running: !!going, runningTaskId: going?.id ?? null, prompt, tasks, timeline: [] }
  }

  it('do not notify one by one, done or failed, but remove an old question', () => {
    const n = new Notifier()
    seeB(n, batch('R1', [run({ items: [item('running', 'A'), item('pending')] })]))
    n.observe('a', o([practice('A', 'running', 1100)], { id: 'q', kind: 'question', question: '?' }), ctx())
    expect(n.observe('a', o([practice('A', 'done', 1100), practice('B', 'running', 1200)]), ctx())).toEqual([{ kind: 'cancel', id: 1 }])
    expect(texts(n.observe('a', o([practice('A', 'done', 1100), practice('B', 'error', 1200)]), ctx()))).toEqual([])
  })

  it('an ordinary task right before or after the batch still does, also a practice task', () => {
    const n = new Notifier()
    n.observe('a', o([practice('before', 'running', 900)]), ctx())
    seeB(n, batch('R1', [run()]))
    expect(texts(n.observe('a', o([practice('before', 'done', 900), task('plain', 'running', { startedAt: 9001 })]), ctx()))).toEqual(['Done: Task before | Finished in shop.'])
    seeB(n, batch(null, [run({ status: 'done', finishedAt: 9000 })]))
    n.observe('a', o([practice('after', 'running', 9001)]), ctx())
    expect(texts(n.observe('a', o([task('plain', 'done', { startedAt: 9001 }), practice('after', 'done', 9001)]), ctx()))).toEqual(['Done: Task plain | Finished in shop.', 'Done: Task after | Finished in shop.'])
  })

  it('are known also when the computer put one back to "not run"', () => {
    const n = new Notifier()
    n.observe('a', o([practice('A', 'running', 1100)]), ctx())
    seeB(n, batch(null, [run({ status: 'stopped', stopNote: 'x', finishedAt: 9000, items: [item('pending')] })]))
    expect(texts(n.observe('a', o([practice('A', 'error', 1100)]), ctx()))).toEqual([])
  })

  it('of any of 200 saved runs keeps only a few, and the one going', () => {
    const n = new Notifier()
    const old = Array.from({ length: 200 }, (_, i) => run({ id: `o${i}`, createdAt: 500 - i, finishedAt: 501 - i, status: 'done', items: [item('solved', `t${i}`)] }))
    for (let i = 0; i < 40; i++) seeB(n, batch(`new${i}`, [run({ id: `new${i}`, createdAt: 1000 + i }), ...old]))
    const { runs } = n.tracker('a').runs
    expect(runs.size).toBeLessThanOrEqual(12)
    expect(runs.has('new39')).toBe(true)
  })

  it('wait for the batch state after connecting; everything else is told at once', () => {
    const n = new Notifier()
    n.observe('a', o([practice('A', 'running', 1100), task('plain', 'running')]), ctx())
    n.seeRuns('a', { kind: 'learning' }, ctx())
    const q: PendingPrompt = { id: 'q', kind: 'question', question: 'Which colour?' }
    const first = { ...o([practice('A', 'done', 1100), task('plain', 'done')], q), seenRunning: ['plain'] }
    expect(texts(n.observe('a', first, ctx()))).toEqual(['Done: Task plain | Finished in shop.', 'Question · shop | Which colour?'])
    // It was the owner's own practice task.
    expect(texts(seeB(n, batch(null, [])))).toEqual(['Done: Task A | Finished in shop.'])
    expect(seeB(n, batch(null, []))).toEqual([])
  })

  it('that waited are dropped when they were the batch’s, or when the app is open on that computer by then', () => {
    for (const quiet of [false, true]) {
      const n = new Notifier()
      seeB(n, batch('R1', [run({ items: [item('running')] })]))
      n.observe('a', o([practice('A', 'running', 1100)]), ctx())
      n.seeRuns('a', { kind: 'learning' }, ctx())
      expect(texts(n.observe('a', o([practice('A', 'done', 1100)]), ctx()))).toEqual([])
      const state = quiet ? batch(null, []) : batch(null, [run({ status: 'done', finishedAt: 9000, items: [item('solved', 'A')] })])
      expect(texts(seeB(n, state, ctx({ quiet })))).toEqual(quiet ? [] : ['Practice batch finished · shop | base: 1 of 1 solved.'])
    }
  })

  it('that waited are not told later either, once the app was opened on that computer', () => {
    const n = new Notifier()
    n.observe('a', o([practice('A', 'running', 1100)]), ctx())
    n.seeRuns('a', { kind: 'learning' }, ctx())
    const ended = o([practice('A', 'done', 1100)])
    n.observe('a', ended, ctx())
    n.observe('a', ended, ctx({ quiet: true }))
    expect(seeB(n, batch(null, []))).toEqual([])
  })

  it('the owner’s own practice task notifies when the batch state never comes, also one that ends after that', () => {
    const n = new Notifier()
    const o = (running: string | null, tasks: TaskRecord[]): Observation => ({ project: { path: P, name: 'shop' }, running: !!running, runningTaskId: running, prompt: null, tasks, timeline: [] })
    seeB(n, batch('R1', [run({ items: [item('running', 'b1')] })]))
    n.seeRuns('a', { kind: 'learning' }, ctx())
    n.observe('a', o('mine', [practice('mine', 'running', 5000)]), ctx())
    expect(texts(n.observe('a', o(null, [practice('mine', 'done', 5000)]), ctx()))).toEqual([])
    expect(texts(n.seeRuns('a', { kind: 'unlearned' }, ctx()))).toEqual(['Done: Task mine | Finished in shop.'])
    n.observe('a', o('mine2', [practice('mine2', 'running', 6000)]), ctx())
    expect(texts(n.observe('a', o(null, [practice('mine2', 'done', 6000)]), ctx()))).toEqual(['Done: Task mine2 | Finished in shop.'])
    // Once the state comes after all, the batch's tasks are told apart again, also one not linked yet.
    seeB(n, batch('R1', [run({ items: [item('running', 'b1')] })]))
    n.observe('a', o('b2', [practice('b2', 'running', 7000)]), ctx())
    expect(texts(n.observe('a', o(null, [practice('b2', 'done', 7000)]), ctx()))).toEqual([])
    // A task the batch is known to have run still doesn't.
    n.observe('a', o('b1', [practice('b1', 'running', 2000)]), ctx())
    expect(texts(n.observe('a', o(null, [practice('b1', 'done', 2000)]), ctx()))).toEqual([])
  })

  it('a batch that went when last heard of says nothing about a practice task started since', () => {
    const n = new Notifier()
    seeB(n, batch('R1', [run()]))
    n.seeRuns('a', { kind: 'learning' }, ctx())
    n.observe('a', o([practice('A', 'running', 9500)]), ctx())
    expect(texts(n.observe('a', o([practice('A', 'done', 9500)]), ctx()))).toEqual([])
    expect(texts(seeB(n, batch(null, [run({ status: 'stopped', finishedAt: 9000 })])))).toEqual(['Done: Task A | Finished in shop.'])
  })
})

// ---------- Over a connection ----------

class Socket {
  static all: Socket[] = []
  static version = '0.37.3'
  readyState = 0
  sent: { t: string; id?: string; channel?: string; args?: unknown[] }[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor() {
    Socket.all.push(this)
  }
  send(d: string): void {
    this.sent.push(JSON.parse(d))
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  reply(m: object): void {
    this.onmessage?.({ data: JSON.stringify(m) } as MessageEvent)
  }
  welcome(): void {
    this.readyState = 1
    this.onopen?.({} as Event)
    this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: Socket.version, name: 'pc' })
  }
  asked(channel: string): number {
    return this.sent.filter((m) => m.channel === channel).length
  }
  answer(channel: string, value: unknown, ok = true): void {
    const req = [...this.sent].reverse().find((m) => m.channel === channel)
    if (!req) throw new Error(`no ${channel} request`)
    this.reply({ t: 'result', id: req.id, ok, ...(ok ? { value } : { error: String(value) }) })
  }
  event(channel: string, payload: unknown): void {
    this.reply({ t: 'event', channel, payload })
  }
}
const socket = (): Socket => Socket.all[Socket.all.length - 1]
const state = (tasks: TaskRecord[], prompt: PendingPrompt | null = null): ProjectState => ({
  project: { path: P, name: 'shop', lastOpened: 0 }, timeline: [], tasks, running: tasks.some((t) => t.outcome === 'running'), prompt, runCommand: null, memory: '', context: null, notes: []
})
const tick = (ms = 0): Promise<unknown> => vi.advanceTimersByTimeAsync(ms)

describe('a watcher', () => {
  let n: Notifier
  let notes: string[]
  let w: Watcher
  const pc: Computer = { id: 'a', name: 'pc', host: '100.0.0.1', port: 7420, token: 't', slot: 0 }
  const start = (): void => {
    w = new Watcher(
      pc,
      'Pixel',
      {
        changed: () => undefined,
        denied: () => undefined,
        observed: (_, obs) => notes.push(...texts(n.observe('a', obs, ctx()))),
        runs: (_, seen) => notes.push(...texts(n.seeRuns('a', seen, ctx())))
      },
      () => new RemoteLink(() => new Socket() as never)
    )
    w.start()
  }
  beforeEach(() => {
    vi.useFakeTimers()
    Socket.all = []
    Socket.version = '0.37.3'
    n = new Notifier()
    notes = []
  })
  afterEach(() => {
    w.stop()
    vi.useRealTimers()
  })

  it('asks for the project first, then the batches, and for the queue once the project is known', async () => {
    start()
    socket().welcome()
    await tick()
    expect(socket().sent.slice(1).map((m) => m.channel)).toEqual(['projects:current', 'batch:state'])
    socket().answer('projects:current', state([]))
    await tick()
    expect(socket().sent.at(-1)).toMatchObject({ channel: 'queue:state', args: [P] })
    // The same project again: not asked again.
    socket().event('project:changed', state([]))
    expect(socket().asked('queue:state')).toBe(1)
    socket().event('project:changed', { ...state([]), project: { path: 'C:\\b', name: 'b', lastOpened: 0 } })
    expect(socket().sent.at(-1)).toMatchObject({ channel: 'queue:state', args: ['C:\\b'] })
  })

  it('never asks an older computer', async () => {
    for (const [version, batches, queues] of [['0.21.9', 0, 0], ['0.22.0', 1, 0], ['0.28.9', 1, 0], ['0.29.0', 1, 1], ['', 0, 0]] as const) {
      Socket.version = version
      start()
      socket().welcome()
      await tick()
      socket().answer('projects:current', state([]))
      await tick()
      expect([version, socket().asked('batch:state'), socket().asked('queue:state')]).toEqual([version, batches, queues])
      w.stop()
    }
    start()
  })

  it('a queue that finished while the phone was away: exactly one alert', async () => {
    start()
    socket().welcome()
    socket().answer('projects:current', state([]))
    await tick()
    socket().answer('queue:state', queue('running', ['running', 'waiting']))
    await tick()
    socket().close()
    await tick(1000)
    for (let i = 0; i < 2; i++) {
      socket().welcome()
      socket().answer('projects:current', state([]))
      await tick()
      socket().answer('queue:state', queue('idle', ['done', 'done']))
      await tick()
      expect(notes).toEqual(['Queue finished · shop | All 2 requests done.'])
      socket().close()
      await tick(3000)
    }
  })

  it('an event that comes while the state is on its way is the newer one', async () => {
    start()
    socket().welcome()
    socket().answer('projects:current', state([]))
    await tick()
    socket().event('queue:changed', queue('running', ['running']))
    socket().event('queue:changed', queue('idle', ['done']))
    socket().event('batch:changed', batch('R1', [run()]))
    socket().event('batch:changed', batch(null, [run({ status: 'done', items: [item('solved')] })]))
    // Answered before those events happened.
    socket().answer('queue:state', queue('running', ['running']))
    socket().answer('batch:state', batch('R1', [run()]))
    await tick()
    socket().event('queue:changed', queue('idle', ['done']))
    socket().event('batch:changed', batch(null, [run({ status: 'done', items: [item('solved')] })]))
    expect(notes).toHaveLength(2)
  })

  it('a refused, garbled or missing answer never shows an error', async () => {
    start()
    socket().welcome()
    socket().answer('projects:current', state([practice('A', 'running', 1100)]))
    await tick()
    socket().answer('queue:state', 'That project is not open.', false)
    socket().answer('batch:state', null)
    socket().event('queue:changed', null)
    socket().event('batch:changed', null)
    // Runs without their items (a broken file on the computer) are no batch state either.
    socket().event('batch:changed', { activeId: null, stopping: null, runs: [{ id: 'R1' }] })
    await tick(10_000)
    expect(notes).toEqual([])
    // The queue's state is asked for again with the computer's next whole state, not by itself.
    expect(socket().asked('queue:state')).toBe(1)
    socket().event('project:changed', state([practice('A', 'running', 1100)]))
    await tick()
    expect(socket().asked('queue:state')).toBe(2)
    socket().answer('queue:state', queue('running', ['running']))
    await tick()
    socket().event('project:changed', state([practice('A', 'running', 1100)]))
    await tick()
    expect(socket().asked('queue:state')).toBe(2)
  })

  it('an ended practice task waits at most 5 seconds for the batch state, and a question not at all', async () => {
    start()
    socket().welcome()
    socket().answer('projects:current', state([practice('A', 'running', 1100)]))
    await tick()
    socket().answer('batch:state', batch(null, []))
    await tick()
    socket().close()
    await tick(1000)
    socket().welcome()
    socket().answer('projects:current', state([practice('A', 'done', 1100)], { id: 'q', kind: 'question', question: 'Which colour?' }))
    await tick()
    expect(notes).toEqual(['Question · shop | Which colour?'])
    await tick(LEARN_TIMEOUT_MS - 1)
    expect(notes).toHaveLength(1)
    await tick(1)
    expect(notes).toEqual(['Question · shop | Which colour?', 'Done: Task A | Finished in shop.'])
  })

  it('a batch of 5, followed live and through a dropped connection: one alert', async () => {
    start()
    socket().welcome()
    socket().answer('projects:current', state([]))
    await tick()
    socket().answer('batch:state', batch(null, []))
    await tick()
    const items = Array.from({ length: 5 }, () => item('pending'))
    const tasks: TaskRecord[] = []
    const going = (): BatchState => batch('R1', [run({ items: items.map((i) => ({ ...i })) })])
    for (let i = 0; i < 5; i++) {
      const id = `T${i}`
      items[i].status = 'running'
      socket().event('batch:changed', going())
      tasks.push(practice(id, 'running', 1100 + i))
      socket().event('agent:event', { type: 'task-start', projectPath: P, task: tasks[i], item: { id: `u${i}`, kind: 'user', text: 'x', taskId: id } })
      items[i].taskRecordId = id
      socket().event('batch:changed', going())
      tasks[i] = { ...tasks[i], outcome: i === 3 ? 'error' : 'done' }
      items[i].status = i === 3 ? 'error' : 'solved'
      if (i === 2) {
        socket().close()
        await tick(1000)
        socket().welcome()
        socket().answer('projects:current', state(tasks))
        await tick()
        socket().answer('batch:state', going())
        await tick()
        continue
      }
      socket().event('agent:event', { type: 'task-end', projectPath: P, task: tasks[i] })
      socket().event('batch:changed', going())
      socket().answer('projects:current', state(tasks))
      await tick()
    }
    expect(notes).toEqual([])
    const done = run({ status: 'done', finishedAt: 2000, items })
    socket().event('batch:changed', batch('R1', [done]))
    socket().event('batch:changed', batch(null, [done]))
    expect(notes).toEqual(['Practice batch finished · shop | base: 4 of 4 solved, 1 not counted.'])
  })

  it('keeps what it saw for an observer that comes late', async () => {
    let taken = false
    w = new Watcher(pc, 'Pixel', { changed: () => undefined, denied: () => undefined, observed: () => taken, runs: () => taken }, () => new RemoteLink(() => new Socket() as never))
    w.start()
    socket().welcome()
    socket().answer('projects:current', state([]))
    await tick()
    for (const s of ['running', 'running', 'idle', 'idle'] as const) socket().event('queue:changed', queue(s, [s === 'running' ? 'running' : 'done']))
    taken = true
    w.replayRuns((seen) => notes.push(...texts(n.seeRuns('a', seen, ctx()))))
    w.replayRuns((seen) => notes.push(...texts(n.seeRuns('a', seen, ctx()))))
    expect(notes).toEqual(['Queue finished · shop | 1 request done.'])
  })
})

describe('checking the connection while a batch state is on its way', () => {
  it('gives it the time of a big answer', async () => {
    vi.useFakeTimers()
    Socket.all = []
    const l = new RemoteLink(() => new Socket() as never)
    l.connect({ id: 'a', name: 'pc', host: '100.0.0.1', port: 7420, token: 't' }, 'Pixel')
    socket().welcome()
    void l.invoke('batch:state').catch(() => undefined)
    void l.check()
    await tick(20_000)
    expect(Socket.all).toHaveLength(1)
    await tick(11_000)
    expect(Socket.all).toHaveLength(2)
    l.disconnect()
    vi.useRealTimers()
  })
})
