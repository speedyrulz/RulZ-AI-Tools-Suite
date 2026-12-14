import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { PendingPrompt, ProjectState, TaskRecord } from '../src/shared/types'
import { alertIds, DEFAULT_ALERT_PREFS, isWaitingId, WAITING_ID, type AlertAction } from '../src/lib/alerts'
import { freeSlot, withSlots, type Computer } from '../src/lib/computers'
import { Notifier, type NotifyContext, type Observation } from '../src/lib/notifier'
import type { NotificationPress } from '../src/lib/notificationAnswer'
import { RemoteLink } from '../src/lib/remote'
import { combinedStatus, countLine, mostNeeding, routePress, Watcher, WATCHER_MAX_BACKOFF_MS, WatcherSet, type ComputerStatus, type PressTarget, type WatcherHooks } from '../src/lib/watchers'

// ---------- A fake computer at the other end of a socket ----------

class FakeSocket {
  static all: FakeSocket[] = []
  readyState = 0
  sent: Record<string, unknown>[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor(readonly url: string) {
    FakeSocket.all.push(this)
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent)
  }
  welcome(): void {
    this.readyState = 1
    this.onopen?.({} as Event)
    this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.30.0', name: 'pc' })
  }
  /** Answers the last request on `channel`. */
  answer(channel: string, value: unknown): void {
    const req = [...this.sent].reverse().find((m) => m.t === 'invoke' && m.channel === channel)
    if (!req) throw new Error(`no ${channel} request`)
    this.reply({ t: 'result', id: req.id, ok: true, value })
  }
  event(channel: string, payload: unknown): void {
    this.reply({ t: 'event', channel, payload })
  }
}

const makeLink = (): RemoteLink => new RemoteLink((url) => new FakeSocket(url) as never)
const lastSocket = (): FakeSocket => FakeSocket.all[FakeSocket.all.length - 1]

const pc = (id: string, slot?: number, extra: Partial<Computer> = {}): Computer => ({ id, name: `pc-${id}`, host: `100.0.0.${id.length}`, port: 7420, token: 't', slot, ...extra })
const task = (id: string, outcome: TaskRecord['outcome']): TaskRecord => ({ id, title: `Task ${id}`, startedAt: 0, outcome, steps: [], files: [] })
const question = (id: string): PendingPrompt => ({ id, kind: 'question', question: 'Which colour?' })
const projectState = (tasks: TaskRecord[], prompt: PendingPrompt | null): ProjectState => ({
  project: { path: 'C:\\p', name: 'Phone Test', lastOpened: 0 },
  timeline: [{ id: 'a', kind: 'assistant', text: 'All **done**.', taskId: 'A' }],
  tasks,
  running: tasks.some((t) => t.outcome === 'running'),
  prompt,
  runCommand: null,
  memory: '',
  context: null,
  notes: []
})
const ctx = (slot: number, over: Partial<NotifyContext> = {}): NotifyContext => ({ prefs: DEFAULT_ALERT_PREFS, slot, buttons: false, quiet: false, ...over })
const shows = (actions: AlertAction[]) => actions.filter((a) => a.kind === 'show')

describe('notification ids per computer', () => {
  it('keeps the first computer on the ids earlier versions used, and gives the others their own', () => {
    expect(alertIds(0)).toEqual({ waiting: WAITING_ID, finished: Array.from({ length: 20 }, (_, i) => 100 + i) })
    const one = alertIds(1)
    expect(one.waiting).toBe(1001)
    expect(one.finished[0]).toBe(1100)
    for (let s = 0; s < 12; s++) {
      const ids = alertIds(s)
      expect([ids.waiting, ...ids.finished]).not.toContain(99)
      expect([ids.waiting, ...ids.finished]).not.toContain(7420)
      expect(isWaitingId(ids.waiting)).toBe(true)
      expect(ids.finished.some(isWaitingId)).toBe(false)
    }
    expect(isWaitingId(99)).toBe(false)
  })

  it('gives saved computers slots once: the first existing one gets 0, new ones the lowest free slot, and slots never move', () => {
    const saved = withSlots([pc('a'), pc('b')])
    expect(saved.map((c) => c.slot)).toEqual([0, 1])
    expect(withSlots(saved)).toBe(saved)
    // Forgetting a computer frees its slot; the others keep theirs, whatever the order.
    const left = [saved[1]]
    expect(freeSlot(left)).toBe(0)
    expect(withSlots([pc('c', 3), pc('d'), pc('e', 0)]).map((c) => c.slot)).toEqual([3, 1, 0])
  })

  it('uses the same ids for a computer whether it is on screen or watched', () => {
    const n = new Notifier()
    const o: Observation = { project: { path: 'C:\\p', name: 'Phone Test' }, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')], timeline: [] }
    // Watched (another computer on screen).
    expect(shows(n.observe('b', o, ctx(1)))).toMatchObject([{ id: 1001, channel: 'waiting' }])
    // On screen, app in the background: the question went away and a new one came; same ids.
    expect(n.observe('b', { ...o, prompt: question('q2') }, ctx(1))).toMatchObject([{ kind: 'show', id: 1001 }])
    const ended = n.observe('b', { ...o, running: false, runningTaskId: null, prompt: null, tasks: [task('A', 'done')] }, ctx(1))
    expect(ended).toContainEqual({ kind: 'cancel', id: 1001 })
    expect(shows(ended)).toMatchObject([{ id: 1100, channel: 'finished' }])
    // Forgetting the computer removes all of its notifications, and only its.
    const gone = n.forget('b', 1)
    expect(gone).toHaveLength(21)
    expect(gone.every((a) => a.kind === 'cancel' && a.id >= 1000 && a.id < 2000)).toBe(true)
  })

  it('names the computer in the titles when several are saved', () => {
    const n = new Notifier()
    const o: Observation = { project: { path: 'C:\\p', name: 'Phone Test' }, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')], timeline: [] }
    expect(shows(n.observe('b', o, ctx(1, { computer: 'office-pc' })))).toMatchObject([{ title: 'Question · Phone Test on office-pc' }])
  })
})

describe('comparing states, not trusting events', () => {
  it('reports a task that ended meanwhile once, does not repeat a question, and removes one that went away', () => {
    const n = new Notifier()
    const base = { project: { path: 'C:\\p', name: 'Phone Test' }, timeline: [{ id: 'x', kind: 'assistant' as const, text: 'Your page is ready.', taskId: 'A' }] }
    // Last seen (as the screen showed it, app open): task A running, question q1 waiting.
    expect(n.observe('a', { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }, ctx(0, { quiet: true }))).toEqual([])
    // Watched after a switch, same state: nothing again.
    expect(n.observe('a', { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }, ctx(0))).toEqual([])
    // Reconnected later: A ended meanwhile and B runs now; the question went away.
    const later: Observation = { ...base, running: true, runningTaskId: 'B', prompt: null, tasks: [task('A', 'done'), task('B', 'running')] }
    const actions = n.observe('a', later, ctx(0))
    expect(actions).toContainEqual({ kind: 'cancel', id: WAITING_ID })
    expect(shows(actions)).toEqual([{ kind: 'show', id: 100, channel: 'finished', title: 'Done: Task A', body: 'Your page is ready.' }])
    // Another reconnect with the same state: nothing.
    expect(n.observe('a', later, ctx(0))).toEqual([])
  })

  it('leaves the waiting notification to a press being answered', () => {
    const n = new Notifier()
    const o: Observation = { project: { path: 'C:\\p', name: 'P' }, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')], timeline: [] }
    n.observe('b', o, ctx(1))
    n.pressStart('b', 'tok', 'q1')
    // The answer goes out: the prompt clears, but the notification belongs to the press until it is done.
    expect(n.observe('b', { ...o, prompt: null }, ctx(1))).toEqual([])
    n.pressEnd('b', 'tok')
    expect(n.observe('b', { ...o, prompt: question('q2') }, ctx(1))).toMatchObject([{ kind: 'show', id: 1001 }])
  })
})

describe('a watcher', () => {
  let observed: { id: string; o: Observation }[]
  let denied: string[]
  const hooks: WatcherHooks = {
    changed: () => undefined,
    observed: (w, o) => observed.push({ id: w.computer.id, o }),
    denied: (w, reason) => denied.push(`${w.computer.id}:${reason}`)
  }
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.all = []
    observed = []
    denied = []
  })
  afterEach(() => vi.useRealTimers())

  it('reads the whole state on every connection and reports a task that ended while it was away', async () => {
    const n = new Notifier()
    const notes: AlertAction[] = []
    const w = new Watcher(pc('b', 1), 'Pixel', { ...hooks, observed: (_, o) => notes.push(...n.observe('b', o, ctx(1))) }, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], question('q1')))
    await vi.advanceTimersByTimeAsync(0)
    expect(w.summary).toMatchObject({ running: true, task: { id: 'A' }, prompt: { id: 'q1' } })
    expect(shows(notes)).toMatchObject([{ id: 1001, title: 'Question · Phone Test' }])

    // The connection drops; meanwhile the task ends on the computer.
    notes.length = 0
    lastSocket().close()
    expect(w.summary.link.kind).toBe('connecting')
    await vi.advanceTimersByTimeAsync(1000)
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'done')], null))
    await vi.advanceTimersByTimeAsync(0)
    expect(notes).toContainEqual({ kind: 'cancel', id: 1001 })
    expect(shows(notes)).toEqual([{ kind: 'show', id: 1100, channel: 'finished', title: 'Done: Task A', body: 'All done.' }])

    // A third connection with nothing new: no notification.
    notes.length = 0
    lastSocket().close()
    await vi.advanceTimersByTimeAsync(1000)
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'done')], null))
    await vi.advanceTimersByTimeAsync(0)
    expect(notes).toEqual([])
    w.stop()
  })

  it('asks for the whole state when a task ends, so the notification quotes the agent', async () => {
    const n = new Notifier()
    const notes: AlertAction[] = []
    const w = new Watcher(pc('b', 1), 'Pixel', { ...hooks, observed: (_, o) => notes.push(...n.observe('b', o, ctx(1))) }, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], null))
    await vi.advanceTimersByTimeAsync(0)
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'c:\\P', task: task('A', 'done') })
    // A new task starts before the answer comes: the ended one is still found in the full state.
    lastSocket().event('agent:event', { type: 'task-start', projectPath: 'C:\\p', task: task('B', 'running'), item: { id: 'u', kind: 'user', text: 'x', taskId: 'B' } })
    expect(shows(notes)).toEqual([])
    lastSocket().answer('projects:current', projectState([task('A', 'done'), task('B', 'running')], null))
    await vi.advanceTimersByTimeAsync(0)
    expect(shows(notes)).toMatchObject([{ id: 1100, title: 'Done: Task A', body: 'All done.' }])
    w.stop()
  })

  it('answers a prompt on its own connection', async () => {
    const w = new Watcher(pc('b', 1), 'Pixel', hooks, makeLink)
    w.start()
    const socket = lastSocket()
    socket.welcome()
    socket.answer('projects:current', projectState([task('A', 'running')], question('q1')))
    await vi.advanceTimersByTimeAsync(0)
    const result = w.answer('q1', { kind: 'question', text: 'Red' })
    expect(socket.sent.at(-1)).toMatchObject({ t: 'invoke', channel: 'task:answer', args: ['C:\\p', 'q1', { kind: 'question', text: 'Red' }] })
    socket.answer('task:answer', null)
    await expect(result).resolves.toBeNull()
    await expect(w.answer('q1', { kind: 'question', text: 'Red' })).resolves.toBe('That question was already answered.')
    w.stop()
  })

  it('backs off more slowly than the computer on screen', async () => {
    const w = new Watcher(pc('b', 1), 'Pixel', hooks, makeLink)
    expect(w.link.maxBackoffMs).toBe(WATCHER_MAX_BACKOFF_MS)
    w.start()
    for (let i = 0; i < 8; i++) {
      lastSocket().close()
      await vi.advanceTimersByTimeAsync(Math.min(1000 * 2 ** i, WATCHER_MAX_BACKOFF_MS))
    }
    const count = FakeSocket.all.length
    lastSocket().close()
    await vi.advanceTimersByTimeAsync(59_999)
    expect(FakeSocket.all).toHaveLength(count)
    await vi.advanceTimersByTimeAsync(1)
    expect(FakeSocket.all).toHaveLength(count + 1)
    w.stop()
  })

  it('never tries again by itself once the computer turned the phone away, not even after a restart or resume', async () => {
    const w = new Watcher(pc('b', 1), 'Pixel', hooks, makeLink)
    w.start()
    lastSocket().readyState = 1
    lastSocket().onopen?.({} as Event)
    lastSocket().reply({ t: 'denied', reason: 'wrong-code' })
    expect(denied).toEqual(['b:wrong-code'])
    expect(w.summary.link).toEqual({ kind: 'denied', reason: 'wrong-code' })
    await vi.advanceTimersByTimeAsync(10 * 60_000)
    await w.link.check() // the app came back to the front
    expect(FakeSocket.all).toHaveLength(1)
    w.stop()

    // The refusal was saved on the computer: a new watcher (app restarted, or back from the background) doesn't connect at all.
    const again = new Watcher(pc('b', 1, { denied: 'wrong-code' }), 'Pixel', hooks, makeLink)
    again.start()
    expect(again.summary.link).toEqual({ kind: 'denied', reason: 'wrong-code' })
    await again.link.check()
    await vi.advanceTimersByTimeAsync(10 * 60_000)
    expect(FakeSocket.all).toHaveLength(1)
    again.stop()
  })
})

describe('which computers are watched', () => {
  const make = () => {
    const started: string[] = []
    const stopped: string[] = []
    const set = new WatcherSet((c) => ({ computer: c, start: () => started.push(c.id), stop: () => stopped.push(c.id) }) as unknown as Watcher)
    return { set, started, stopped }
  }
  const computers = [pc('a', 0), pc('b', 1), pc('c', 2)]

  it('watches every saved computer but the one on screen, and every one on the Computers page', () => {
    const { set, started, stopped } = make()
    set.sync(computers, 'a', true)
    expect([...set.watchers.keys()]).toEqual(['b', 'c'])
    // Choosing b: its watcher stops (the screen's connection takes over), a gets one.
    set.sync(computers, 'b', true)
    expect([...set.watchers.keys()].sort()).toEqual(['a', 'c'])
    expect(stopped).toEqual(['b'])
    // Back to the Computers page: all of them.
    set.sync(computers, null, true)
    expect([...set.watchers.keys()].sort()).toEqual(['a', 'b', 'c'])
    expect(started).toEqual(['b', 'c', 'a', 'b'])
  })

  it('stops a forgotten computer’s watcher, restarts on a new pairing code, and stops all in the background when asked', () => {
    const { set, stopped } = make()
    set.sync(computers, null, true)
    set.sync([computers[0], { ...computers[1], token: 'new' }], null, true)
    expect(stopped.sort()).toEqual(['b', 'c'])
    expect([...set.watchers.keys()].sort()).toEqual(['a', 'b'])
    // A refusal being saved on the computer does not restart its watcher (that would try the code again).
    set.sync([computers[0], { ...computers[1], token: 'new', denied: 'wrong-code' }], null, true)
    expect(stopped.sort()).toEqual(['b', 'c'])
    set.sync(computers, null, false)
    expect(set.watchers.size).toBe(0)
  })
})

describe('notification buttons', () => {
  const press = (over: Partial<NotificationPress> = {}): NotificationPress => ({ token: 't', computerId: 'b', projectPath: 'C:\\p', promptId: 'q1', kind: 'question', decision: 'reply', text: 'Red', ...over })
  const target = (over: Partial<PressTarget> = {}): PressTarget => ({ connected: true, computerName: 'pc', projectPath: 'C:\\p', prompt: question('q1'), ...over })
  const computers = [pc('a', 0), pc('b', 1)]

  it('answer on the computer they came from, on screen or not', () => {
    const watched = (id: string) => (id === 'b' ? target() : undefined)
    expect(routePress(press(), { computers, currentId: 'a', selected: target({ prompt: null }), watched })).toEqual({
      to: 'watcher',
      check: { ok: true, answer: { kind: 'question', text: 'Red' } }
    })
    expect(routePress(press({ computerId: 'a' }), { computers, currentId: 'a', selected: target(), watched })).toMatchObject({ to: 'selected', check: { ok: true } })
  })

  it('are refused for a prompt that is gone, another project, a lost connection or a forgotten computer', () => {
    const route = (p: NotificationPress, w: PressTarget) => routePress(p, { computers, currentId: 'a', selected: target(), watched: () => w })
    expect(route(press({ promptId: 'old' }), target()).check).toEqual({ ok: false, message: 'That question was already answered.' })
    expect(route(press(), target({ projectPath: 'C:\\other' })).check).toEqual({ ok: false, message: 'Another project is open on the computer now.' })
    expect(route(press(), target({ connected: false, computerName: 'pc-b' })).check).toEqual({ ok: false, message: 'Not connected to pc-b.' })
    expect(route(press({ computerId: 'zz' }), target())).toMatchObject({ to: null, check: { ok: false } })
    expect(routePress(press(), { computers, currentId: 'a', selected: target(), watched: () => undefined })).toMatchObject({ to: null, check: { ok: false, message: 'Not connected to pc-b.' } })
  })
})

describe('the computer that needs you most', () => {
  const status = (id: string, over: Partial<ComputerStatus['input']> = {}): ComputerStatus => ({
    id,
    name: `pc-${id}`,
    input: { computer: `pc-${id}`, link: 'connected', project: 'Proj', running: false, prompt: null, ...over }
  })

  it('is the one waiting, then paused, then working, then the one on screen', () => {
    const idle = status('a')
    const working = status('b', { running: true, task: 'Build' })
    const paused = status('c', { prompt: { id: 's', kind: 'stuck', message: 'Stuck', reason: 'errors' } as PendingPrompt })
    const waiting = status('d', { prompt: question('q') })
    expect(mostNeeding([idle, working, paused, waiting], 'a')?.id).toBe('d')
    expect(mostNeeding([idle, working, paused], 'a')?.id).toBe('c')
    expect(mostNeeding([idle, working], 'a')?.id).toBe('b')
    expect(mostNeeding([status('x'), idle], 'a')?.id).toBe('a')
    expect(mostNeeding([status('x'), idle], null)?.id).toBe('x')
    expect(mostNeeding([], null)).toBeUndefined()
  })

  it('is shown named, with a count line, when several computers are saved', () => {
    const list = [status('a'), status('b', { prompt: question('q') }), status('c', { running: true }), status('d', { link: 'connecting' })]
    expect(countLine(list)).toBe('4 computers: 1 waiting, 1 working, 1 offline')
    expect(countLine([status('a'), status('b')])).toBe('2 computers: nothing running')
    expect(combinedStatus(list, 'a')).toMatchObject({ title: 'pc-b: Question for you · Proj', text: 'Which colour?\n4 computers: 1 waiting, 1 working, 1 offline', state: 'waiting', project: 'Proj' })
    // One computer: as before.
    expect(combinedStatus([status('a')], 'a')).toMatchObject({ title: 'Connected to pc-a', state: 'idle' })
  })
})
