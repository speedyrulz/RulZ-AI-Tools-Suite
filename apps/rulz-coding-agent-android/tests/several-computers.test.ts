import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { PendingPrompt, ProjectState, TaskRecord } from '../src/shared/types'
import { alertIds, DEFAULT_ALERT_PREFS, isWaitingId, WAITING_ID, type AlertAction } from '../src/lib/alerts'
import { freeSlot, withSlots, type Computer } from '../src/lib/computers'
import { Notifier, type NotifyContext, type Observation } from '../src/lib/notifier'
import type { NotificationPress } from '../src/lib/notificationAnswer'
import { RemoteLink } from '../src/lib/remote'
import { combinedStatus, countLine, mostNeeding, routePress, selectedStatus, Watcher, WATCHER_MAX_BACKOFF_MS, WatcherSet, type ComputerStatus, type PressTarget, type WatcherHooks } from '../src/lib/watchers'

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
    // Last seen (as the screen showed it, app open): task A running, question q1 waiting. Nothing is shown; a
    // waiting notification left from before (another question) is removed.
    expect(n.observe('a', { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }, ctx(0, { quiet: true }))).toEqual([
      { kind: 'cancel', id: WAITING_ID }
    ])
    // Watched after a switch, same state: the question was only seen on screen, so it is notified now, once.
    const watched: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    expect(shows(n.observe('a', watched, ctx(0)))).toMatchObject([{ id: WAITING_ID, channel: 'waiting' }])
    expect(n.observe('a', watched, ctx(0))).toEqual([])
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
    await expect(result).resolves.toEqual({ status: 'sent' })
    await expect(w.answer('q1', { kind: 'question', text: 'Red' })).resolves.toEqual({ status: 'failed', message: 'That question was already answered.' })
    w.stop()
  })

  it('says "not known" rather than failed when the app closed the connection while an answer was out', async () => {
    const w = new Watcher(pc('b', 1), 'Pixel', hooks, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], question('q1')))
    await vi.advanceTimersByTimeAsync(0)
    const result = w.answer('q1', { kind: 'question', text: 'Red' })
    // The owner chose this computer (or forgot it) before it confirmed the answer.
    w.stop()
    await expect(result).resolves.toEqual({ status: 'unknown' })
  })

  it('answers no notification button between connecting and the whole state arriving', async () => {
    const n = new Notifier()
    const notes: AlertAction[] = []
    const w = new Watcher(pc('b', 1), 'Pixel', { ...hooks, observed: (_, o) => notes.push(...n.observe('b', o, ctx(1))) }, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], question('q1')))
    await vi.advanceTimersByTimeAsync(0)
    expect(w.pressTarget()).toMatchObject({ connected: true, prompt: { id: 'q1' } })
    // The connection drops and comes back: q1 is what was known before, maybe answered on the computer meanwhile.
    lastSocket().close()
    expect(w.summary.ready).toBe(false)
    await vi.advanceTimersByTimeAsync(1000)
    lastSocket().welcome()
    expect(w.link.connected).toBe(true)
    expect(w.pressTarget().connected).toBe(false)
    const press: NotificationPress = { token: 't', computerId: 'b', projectPath: 'C:\\p', promptId: 'q1', kind: 'question', decision: 'reply', text: 'Red' }
    const route = routePress(press, { computers: [pc('a', 0), pc('b', 1)], currentId: 'a', selected: { connected: true, computerName: 'pc-a', projectPath: null, prompt: null }, watched: () => w.pressTarget() })
    expect(route.check.ok).toBe(false)
    // A single event before the whole state does not count either.
    notes.length = 0
    lastSocket().event('agent:event', { type: 'prompt', projectPath: 'C:\\p', prompt: question('q2') })
    expect(notes).toEqual([])
    lastSocket().answer('projects:current', projectState([task('A', 'running')], question('q2')))
    await vi.advanceTimersByTimeAsync(0)
    expect(w.pressTarget()).toMatchObject({ connected: true, prompt: { id: 'q2' } })
    expect(shows(notes)).toMatchObject([{ id: 1001 }])
    w.stop()
  })

  it('reports a task that started and ended between two full states', async () => {
    const n = new Notifier()
    const notes: AlertAction[] = []
    const w = new Watcher(pc('b', 1), 'Pixel', { ...hooks, observed: (_, o) => notes.push(...n.observe('b', o, ctx(1))) }, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], null))
    await vi.advanceTimersByTimeAsync(0)
    // A ends; while its full state is on the way, B starts and ends too, and C starts.
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('A', 'done') })
    lastSocket().event('agent:event', { type: 'task-start', projectPath: 'C:\\p', task: task('B', 'running'), item: { id: 'u', kind: 'user', text: 'x', taskId: 'B' } })
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('B', 'done') })
    lastSocket().event('agent:event', { type: 'task-start', projectPath: 'C:\\p', task: task('C', 'running'), item: { id: 'v', kind: 'user', text: 'y', taskId: 'C' } })
    // The computer read the first answer before B started; the second one has B's end.
    const [first, second] = lastSocket().sent.filter((x) => x.t === 'invoke' && x.channel === 'projects:current').slice(-2)
    lastSocket().reply({ t: 'result', id: first.id, ok: true, value: projectState([task('A', 'done')], null) })
    await vi.advanceTimersByTimeAsync(0)
    expect(shows(notes).map((a) => (a.kind === 'show' ? a.title : ''))).toEqual(['Done: Task A'])
    lastSocket().reply({ t: 'result', id: second.id, ok: true, value: projectState([task('A', 'done'), task('B', 'done'), task('C', 'running')], null) })
    await vi.advanceTimersByTimeAsync(0)
    expect(shows(notes).map((a) => (a.kind === 'show' ? a.title : ''))).toEqual(['Done: Task A', 'Done: Task B'])
    // C ends later: reported too, once.
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('C', 'done') })
    lastSocket().answer('projects:current', projectState([task('A', 'done'), task('B', 'done'), task('C', 'done')], null))
    await vi.advanceTimersByTimeAsync(0)
    expect(shows(notes).map((a) => (a.kind === 'show' ? a.title : ''))).toEqual(['Done: Task A', 'Done: Task B', 'Done: Task C'])
    w.stop()
  })

  it('hands what it saw to an observer that came late', async () => {
    const w = new Watcher(pc('b', 1), 'Pixel', hooks, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], question('q1')))
    await vi.advanceTimersByTimeAsync(0)
    const n = new Notifier()
    const notes: AlertAction[] = []
    w.replay((o) => notes.push(...n.observe('b', o, ctx(1))))
    expect(shows(notes)).toMatchObject([{ id: 1001, channel: 'waiting' }])
    w.stop()
  })

  it('hands tasks that ended before the observer came to it, once', async () => {
    // Nobody takes the reports yet (the app is still starting).
    const w = new Watcher(pc('b', 1), 'Pixel', { ...hooks, observed: () => false }, makeLink)
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], null))
    await vi.advanceTimersByTimeAsync(0)
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('A', 'done') })
    lastSocket().answer('projects:current', projectState([task('A', 'done')], null))
    await vi.advanceTimersByTimeAsync(0)
    expect(w.summary.running).toBe(false)
    // The observer comes: A's end is told, once.
    const n = new Notifier()
    const notes: AlertAction[] = []
    w.replay((o) => notes.push(...n.observe('b', o, ctx(1))))
    expect(shows(notes)).toMatchObject([{ id: 1100, title: 'Done: Task A' }])
    notes.length = 0
    w.replay((o) => notes.push(...n.observe('b', o, ctx(1))))
    expect(notes).toEqual([])
    w.stop()
  })

  it('hands over tasks seen running when it stops mid-request, so the screen’s state still reports them', async () => {
    const n = new Notifier()
    const notes: AlertAction[] = []
    const w = new Watcher(
      pc('b', 1),
      'Pixel',
      { ...hooks, observed: (_, o) => notes.push(...n.observe('b', o, ctx(1))), unreported: (_, ids) => n.carry('b', ids) },
      makeLink
    )
    w.start()
    lastSocket().welcome()
    lastSocket().answer('projects:current', projectState([task('A', 'running')], null))
    await vi.advanceTimersByTimeAsync(0)
    // A ends; B starts and ends before the full state comes back; then the owner chooses this computer.
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('A', 'done') })
    lastSocket().event('agent:event', { type: 'task-start', projectPath: 'C:\\p', task: task('B', 'running'), item: { id: 'u', kind: 'user', text: 'x', taskId: 'B' } })
    lastSocket().event('agent:event', { type: 'task-end', projectPath: 'C:\\p', task: task('B', 'done') })
    w.stop()
    expect(shows(notes)).toEqual([])
    // The workspace's state of that computer, as the screen reads it (the app in the background).
    const selected: Observation = { project: { path: 'C:\\p', name: 'Phone Test' }, running: false, runningTaskId: null, prompt: null, tasks: [task('A', 'done'), task('B', 'done')], timeline: [] }
    expect(shows(n.observe('b', selected, ctx(1))).map((a) => (a.kind === 'show' ? a.title : ''))).toEqual(['Done: Task A', 'Done: Task B'])
    expect(n.observe('b', selected, ctx(1))).toEqual([])
  })

  it('holds a computer that turned the phone away without trying it, until the owner tries', async () => {
    const l = makeLink()
    const states: string[] = []
    l.onState((s) => states.push(s.kind))
    l.hold(pc('a', 0, { denied: 'wrong-code' }), 'Pixel', 'wrong-code')
    expect(l.state).toEqual({ kind: 'denied', reason: 'wrong-code' })
    expect(l.target?.id).toBe('a')
    await l.check()
    await vi.advanceTimersByTimeAsync(10 * 60_000)
    expect(FakeSocket.all).toHaveLength(0)
    // The banner's Try again.
    l.retryNow()
    expect(FakeSocket.all).toHaveLength(1)
    expect(states).toEqual(['denied', 'connecting'])
    l.disconnect()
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
    expect(combinedStatus(list, 'a')).toMatchObject({ title: 'pc-b: Question for you · Proj', text: 'Which colour?\n4 computers: 1 waiting, 1 working, 1 offline', state: 'waiting', project: 'Proj', computerId: 'b' })
    // One computer: as before.
    expect(combinedStatus([status('a')], 'a')).toMatchObject({ title: 'Connected to pc-a', state: 'idle', computerId: 'a' })
  })
})

describe('the waiting notification within one observation', () => {
  const base = { project: { path: 'C:\\p', name: 'P' }, timeline: [] }

  it('never removes a question asked right after a task ended (one computer or several)', () => {
    for (const slot of [0, 1]) {
      const n = new Notifier()
      const waiting = alertIds(slot).waiting
      n.observe('a', { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }, ctx(slot))
      // Seen next: A ended (its question with it) and B asks a new question.
      const actions = n.observe('a', { ...base, running: true, runningTaskId: 'B', prompt: question('q2'), tasks: [task('A', 'done'), task('B', 'running')] }, ctx(slot))
      const ids = actions.filter((a) => a.id === waiting).map((a) => a.kind)
      expect(ids).toEqual(['show'])
      expect(shows(actions).map((a) => (a.kind === 'show' ? a.channel : ''))).toEqual(['finished', 'waiting'])
    }
  })

  it('removes the notification of an older question when a new one is on screen', () => {
    for (const slot of [0, 1]) {
      const waiting = alertIds(slot).waiting
      const n = new Notifier()
      const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
      // q1 notified while the app was in the background (or on another computer's screen).
      expect(shows(n.observe('a', o, ctx(slot)))).toMatchObject([{ id: waiting }])
      // Back on screen, q2 is asked instead: q2 isn't notified (the app shows it), and q1's notification goes.
      const onScreen = n.observe('a', { ...o, prompt: question('q2') }, ctx(slot, { quiet: true }))
      expect(onScreen).toEqual([{ kind: 'cancel', id: waiting }])
      expect(n.observe('a', { ...o, prompt: question('q2') }, ctx(slot, { quiet: true }))).toEqual([])
      // The app goes to the background with q2 unanswered: q2 is notified now.
      expect(shows(n.observe('a', { ...o, prompt: question('q2') }, ctx(slot)))).toMatchObject([{ id: waiting, channel: 'waiting' }])
    }
    // After a restart, Android may still show an old question: the first state on screen with another one removes it.
    const fresh = new Notifier()
    expect(fresh.observe('a', { ...base, running: false, runningTaskId: null, prompt: question('q2'), tasks: [] }, ctx(0, { quiet: true }))).toEqual([{ kind: 'cancel', id: WAITING_ID }])
  })

  it('removes an older question’s notification when waiting notifications are off and another question comes', () => {
    const n = new Notifier()
    const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    expect(shows(n.observe('b', o, ctx(1)))).toMatchObject([{ id: 1001 }])
    // Waiting notifications turned off; q2 replaces q1 (seen after a reconnect).
    const off = ctx(1, { prefs: { ...DEFAULT_ALERT_PREFS, waiting: false } })
    expect(n.observe('b', { ...o, prompt: question('q2') }, off)).toEqual([{ kind: 'cancel', id: 1001 }])
    // Not again for the same question.
    expect(n.observe('b', { ...o, prompt: question('q2') }, off)).toEqual([])
    // After a restart with a notification left over: the first question seen removes it too.
    const fresh = new Notifier()
    expect(fresh.observe('b', { ...o, prompt: question('q3') }, off)).toEqual([{ kind: 'cancel', id: 1001 }])
  })

  it('posts a question again after posting its notification failed', () => {
    const n = new Notifier()
    const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    const first = n.observe('b', o, ctx(1))
    const posted = first.find((a) => a.kind === 'show' && a.id === 1001)!
    expect(n.observe('b', o, ctx(1))).toEqual([])
    // Android refused it (no permission yet): the next look posts it again.
    n.postFailed('b', posted)
    expect(shows(n.observe('b', o, ctx(1)))).toMatchObject([{ id: 1001, channel: 'waiting' }])
    // A failure of an older post doesn't undo a newer one.
    const q2 = n.observe('b', { ...o, prompt: question('q2') }, ctx(1))
    expect(shows(q2)).toMatchObject([{ id: 1001 }])
    n.postFailed('b', posted)
    expect(n.observe('b', { ...o, prompt: question('q2') }, ctx(1))).toEqual([])
  })

  it('asks for one more look when notifications became possible while a failed post was on its way', () => {
    const n = new Notifier()
    const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    const posted = n.observe('b', o, ctx(1)).find((a) => a.kind === 'show' && a.id === 1001)!
    // The look taken when permission came back saw it as posted and skipped it.
    expect(n.observe('b', o, ctx(1))).toEqual([])
    // The rejection arrives afterwards: reset, and one more look is asked for.
    expect(n.postFailed('b', posted, true)).toBe(true)
    expect(shows(n.observe('b', o, ctx(1)))).toMatchObject([{ id: 1001, channel: 'waiting' }])
    // No change meanwhile, or an older post failing: no extra look.
    const second = n.observe('b', { ...o, prompt: question('q2') }, ctx(1)).find((a) => a.kind === 'show')!
    expect(n.postFailed('b', second, false)).toBe(false)
    expect(n.postFailed('b', posted, true)).toBe(false)
  })

  it('still never cancels a question in the same observation that posts it', () => {
    const n = new Notifier()
    n.observe('a', { ...base, running: true, runningTaskId: 'A', prompt: null, tasks: [task('A', 'running')] }, ctx(0))
    const actions = n.observe('a', { ...base, running: true, runningTaskId: 'B', prompt: question('q2'), tasks: [task('A', 'done'), task('B', 'running')] }, ctx(0))
    expect(actions.filter((a) => a.id === WAITING_ID).map((a) => a.kind)).toEqual(['show'])
  })

  it('removes a waiting notification left from before the app started, once, when there is no question', () => {
    const n = new Notifier()
    const idle: Observation = { ...base, running: false, runningTaskId: null, prompt: null, tasks: [] }
    expect(n.observe('b', idle, ctx(1, { quiet: true }))).toEqual([{ kind: 'cancel', id: 1001 }])
    expect(n.observe('b', idle, ctx(1))).toEqual([])
    // With a question waiting it is shown instead.
    const m = new Notifier()
    const asking = m.observe('c', { ...idle, prompt: question('q1') }, ctx(2))
    expect(asking.filter((a) => a.id === 2001).map((a) => a.kind)).toEqual(['show'])
  })

  it('does not post a question again over the notice of a press that failed', () => {
    const n = new Notifier()
    const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    n.observe('b', o, ctx(1))
    n.pressStart('b', 'tok', 'q1')
    // The answer goes out (the question clears), fails, and the question is put back.
    expect(n.observe('b', { ...o, prompt: null }, ctx(1))).toEqual([])
    expect(n.observe('b', o, ctx(1))).toEqual([])
    n.pressEnd('b', 'tok')
    // Native shows why it failed; the same state seen again must not cover that with the question.
    expect(n.observe('b', o, ctx(1))).toEqual([])
    expect(n.observe('b', o, ctx(1, { quiet: false }))).toEqual([])
  })

  it('decides the waiting notification again after a press whose result is not known', () => {
    const n = new Notifier()
    const o: Observation = { ...base, running: true, runningTaskId: 'A', prompt: question('q1'), tasks: [task('A', 'running')] }
    n.observe('b', o, ctx(1))
    n.pressStart('b', 'tok', 'q1')
    // The answer went out: the watcher shows no question; the press owns the notification meanwhile.
    expect(n.observe('b', { ...o, prompt: null }, ctx(1))).toEqual([])
    n.pressEnd('b', 'tok', false)
    // The computer's next state still has no question: the notification goes.
    expect(n.observe('b', { ...o, prompt: null }, ctx(1))).toContainEqual({ kind: 'cancel', id: 1001 })
  })
})

describe('what a computer leaving the screen showed', () => {
  it('starts only that computer’s next watcher with it', () => {
    const seeds: Record<string, unknown> = {}
    const set = new WatcherSet((c, seed) => {
      seeds[c.id] = seed
      return { computer: c, start: () => undefined, stop: () => undefined } as unknown as Watcher
    })
    const computers = [pc('a', 0), pc('b', 1), pc('c', 2)]
    set.sync(computers, 'a', true)
    // a leaves the screen for b; c's watcher restarts (new code) before a's starts.
    set.seed('a', { prompt: question('q1') })
    set.sync([computers[0], computers[1], { ...computers[2], token: 'new' }], 'b', true)
    expect(seeds.a).toEqual({ prompt: question('q1') })
    expect(seeds.c).toBeUndefined()
    // Used once.
    set.sync(computers, null, false)
    set.sync(computers, 'b', true)
    expect(seeds.a).toBeUndefined()
  })
})

describe('the status of the computer on screen', () => {
  it('shows nothing of the previous computer while switching, and points at the one chosen', () => {
    const a: ComputerStatus = { id: 'a', name: 'pc-a', input: { computer: 'pc-a', link: 'connected', project: 'Old', running: true, prompt: question('qa') } }
    // b chosen: the app's connection is still a's, and the workspace still shows a's project and question.
    const b: ComputerStatus = { id: 'b', name: 'pc-b', input: selectedStatus('pc-b', null, null) }
    expect(b.input).toEqual({ computer: 'pc-b', link: 'connecting', running: false, prompt: null })
    // Connected to b, but its state isn't loaded yet: still connecting.
    expect(selectedStatus('pc-b', { kind: 'connected', name: 'pc-b', version: '0.31.0' } as never, null).link).toBe('connecting')
    // a, watched now, still waits: the status and its tap are a's, never a's question under b's id.
    expect(combinedStatus([b, { ...a }], 'b')).toMatchObject({ computerId: 'a', state: 'waiting' })
    expect(combinedStatus([b], 'b')).toMatchObject({ computerId: 'b', state: 'offline' })
    // Loaded: b's own work.
    expect(selectedStatus('pc-b', { kind: 'connected', name: 'pc-b', version: '0.31.0' } as never, { project: 'New', running: false, prompt: null })).toEqual({
      computer: 'pc-b',
      link: 'connected',
      project: 'New',
      running: false,
      prompt: null
    })
  })
})
