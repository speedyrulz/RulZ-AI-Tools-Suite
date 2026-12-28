import type { ProjectState, QueueState } from '@shared/types'
import { clip } from './alerts'
import { samePath } from './projectState'
import { RESUME_CHECK_TIMEOUT_MS, UnconfirmedError, type RemoteLink } from './remote'
import { computerAtLeast, QUEUE_MIN_VERSION } from './version'

// The buttons that act on a task from a notification: Stop on the ongoing one, Reply on a finished one's. Android hands
// the press to the app's web part (KeepAlivePlugin's "taskAction" event); this decides whether it may be sent, sends it
// at most once and says how it went. Kept free of the phone's plugins so it can be tested.
//
// Two rules above all: an old button never stops or starts anything else than what it said, and nothing is sent twice.
// So everything is checked in the same moment it is sent, a request that may have arrived is never sent again, and a
// press Android has given up on already (it told the owner so) is not sent at all.

/** What a press is checked against, on one computer as it is now. */
export interface TaskTarget {
  /** Connected, and its whole state was read on this connection. */
  connected: boolean
  /** Not yet, but it is being tried (or read). */
  connecting: boolean
  computerName: string
  /** " on pc-b" when several computers are saved, else empty. */
  on: string
  version: string
  /** The project open on the computer. */
  projectPath: string | null
  running: boolean
  task: { id: string; title: string } | null
  /** The project's newest task, whatever became of it. */
  newestTask: string | null
  /** The running task is, or may be, a practice batch's. */
  batchTask: boolean
  /** A practice batch is known to go. */
  batch: boolean
  /** The project's queue is known to run (also between two of its tasks). */
  queueRunning: boolean
}

export type PressLink = Pick<RemoteLink, 'invoke' | 'check'>

export interface PressDeps {
  /** Null: the computer isn't saved any more. */
  target: (computerId: string) => TaskTarget | null
  /** The connection to the computer now: the app's own, or its watcher's. */
  link: (computerId: string) => PressLink | undefined
}

const NOT_SAVED = 'That computer isn’t saved in the app any more.'
const TOO_SLOW = 'Your computer took too long to answer, so nothing was sent. Press Stop again.'
const DROPPED = 'The connection dropped before your computer confirmed it. Open the app to check.'
const notConnected = (t: TaskTarget): string => `Not connected to ${t.computerName}, so nothing was sent.`
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const sleep = (ms: number): Promise<'late'> => new Promise((resolve) => setTimeout(() => resolve('late'), Math.max(0, ms)))

// ---------- Stop ----------

export interface StopPress {
  token: string
  computerId: string
  projectPath: string
  taskId: string
  /** When it was pressed (the phone's clock). */
  at: number
}

/**
 * Without the computer's answer, "Stopping…" ends after this. Also how old a press may be when it is sent. Same as
 * ConnectionService.STOP_TIMEOUT_MS (android/), after which Android says itself that there was no answer.
 */
export const STOP_CONFIRM_MS = 8000
/** The computer has it, but ending the task can take a moment (a command that has to be ended first). */
export const STOP_END_MS = 30_000
/** How long the reason a Stop didn't work stays before the normal status comes back. */
export const STOP_NOTICE_MS = 8000

/** Whether the press may be sent right now; else the reason. */
export function checkStop(press: StopPress, t: TaskTarget | null): string | null {
  if (!t) return NOT_SAVED
  if (!t.connected) return notConnected(t)
  if (!samePath(t.projectPath, press.projectPath)) return 'Another project is open on the computer now.'
  if (!t.running || t.task?.id !== press.taskId) return 'That task had already ended.'
  if (t.batchTask) return 'A practice batch is running. Stop it in the app.'
  return null
}

/** What the ongoing notification says about a press, instead of the status. */
export interface StopNotice {
  title: string
  text: string
  computerId: string
}

interface Stopping {
  press: StopPress
  name: string
  /**
   * `checking`: nothing was sent yet. `sending`: it went out, no answer yet. `sent`: the computer has it. `failed` (it
   * surely did nothing), `unsure`: over, said for a while.
   */
  phase: 'checking' | 'sending' | 'sent' | 'failed' | 'unsure'
  reason: string
  until: number
}

export class Stopper {
  private now: Stopping | null = null
  private timer: ReturnType<typeof setTimeout> | null = null

  /** `changed`: what notice() says changed. */
  constructor(private readonly deps: PressDeps & { changed: () => void }) {}

  async press(p: StopPress): Promise<void> {
    // One at a time: a second press while one is on its way sends nothing.
    if (this.notice() && this.now && this.now.phase !== 'failed' && this.now.phase !== 'unsure') return
    const t = this.deps.target(p.computerId)
    const link = this.deps.link(p.computerId)
    const task = t?.task?.id === p.taskId ? t.task : null
    const s: Stopping = { press: p, name: task ? `“${clip(task.title, 40)}”` : 'the task', phase: 'checking', reason: '', until: 0 }
    this.now = s
    const left = (): number => p.at + STOP_CONFIRM_MS - Date.now()
    // Android said there was no answer already: stopping it now would come out of nowhere.
    const late = left() <= 0 ? 'The app answered too late, so nothing was sent. Press Stop again.' : null
    const no = late ?? checkStop(p, t) ?? (link || !t ? null : notConnected(t))
    if (no || !t || !link) return this.go(s, 'failed', STOP_NOTICE_MS, no ?? NOT_SAVED)
    this.go(s, 'checking', left())
    // task:stop names only the project, and what the app shows can be old: the connection may be dead without knowing it,
    // or this task may have ended and the queue's next one begun, with that news still on its way. The answer comes after
    // all news from before it.
    const answered = await Promise.race([link.check(RESUME_CHECK_TIMEOUT_MS).catch(() => false), sleep(left())])
    // From here to the request nothing waits: what is checked is what is sent to. It may be over by now: the news said
    // that the task ended, or the time is up.
    this.notice()
    if (this.now !== s || s.phase !== 'checking') return this.deps.changed()
    const t2 = this.deps.target(p.computerId)
    const link2 = this.deps.link(p.computerId)
    const no2 = checkStop(p, t2) ?? (answered === true && link2 ? null : TOO_SLOW)
    if (no2 || !t2?.projectPath || !link2) return this.go(s, 'failed', STOP_NOTICE_MS, no2 ?? NOT_SAVED)
    this.go(s, 'sending', STOP_CONFIRM_MS)
    try {
      await link2.invoke('task:stop', t2.projectPath)
      this.go(s, 'sent', STOP_END_MS)
    } catch (e) {
      if (e instanceof UnconfirmedError) this.go(s, 'unsure', STOP_NOTICE_MS, DROPPED)
      else this.go(s, 'failed', STOP_NOTICE_MS, message(e))
    }
  }

  /** Null: the normal status shows. */
  notice(): StopNotice | null {
    const s = this.now
    if (!s) return null
    if (s.phase !== 'failed') {
      const t = this.deps.target(s.press.computerId)
      // The state shows that it ended (or its project was closed): that is the answer.
      if (!t || (t.connected && (!samePath(t.projectPath, s.press.projectPath) || t.task?.id !== s.press.taskId))) return this.end()
    }
    // By the clock, not by the timer alone: Android can hold timers back while the app is closed.
    if (Date.now() >= s.until) this.expire(s)
    if (this.now !== s) return null
    const computerId = s.press.computerId
    if (s.phase === 'failed') return { title: `Couldn’t stop ${s.name}`, text: s.reason, computerId }
    if (s.phase === 'unsure') return { title: 'Stop sent, not confirmed', text: s.reason, computerId }
    return { title: `Stopping ${s.name}…`, text: s.phase === 'sent' ? 'Your computer is ending the task.' : 'Telling your computer.', computerId }
  }

  private end(): null {
    this.now = null
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    return null
  }

  private go(s: Stopping, phase: Stopping['phase'], ms: number, reason = ''): void {
    // Another press, or it was seen ending meanwhile.
    if (this.now !== s) return
    this.set(s, phase, ms, reason)
    this.deps.changed()
  }

  private set(s: Stopping, phase: Stopping['phase'], ms: number, reason: string): void {
    Object.assign(s, { phase, reason, until: Date.now() + ms })
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => this.deps.changed(), ms)
  }

  private expire(s: Stopping): void {
    if (s.phase === 'checking') this.set(s, 'failed', STOP_NOTICE_MS, TOO_SLOW)
    else if (s.phase === 'sending') this.set(s, 'unsure', STOP_NOTICE_MS, 'No answer from your computer yet. Open the app to check.')
    else if (s.phase === 'sent') this.set(s, 'unsure', STOP_NOTICE_MS, 'Your computer got it, but the task hasn’t ended yet. Open the app to check.')
    else this.end()
  }
}

// ---------- Reply ----------

export interface ReplyPress {
  token: string
  computerId: string
  projectPath: string
  /** The finished task the notification was about. */
  taskId: string
  text: string
  /** When it was sent off on the phone (its clock). */
  at: number
}

/**
 * How a reply went, for its notification. `unknown`: it went out but wasn't confirmed. `retry`: it surely did nothing, so
 * the notification may offer Reply again. An empty `message` with `ok`: Android shows the request itself, which it still
 * has. What the owner typed never goes back to it: a test build writes such calls to the phone's log.
 */
export interface ReplyResult {
  ok: boolean
  unknown?: boolean
  retry?: boolean
  title: string
  message: string
}

/** How long a reply waits for a connection that has to be made again. */
export const REPLY_CONNECT_MS = 20_000
/**
 * Nothing is sent later than this after the press. Well before TaskAction.REPLY_TIMEOUT_MS (android/), when Android tells
 * the owner that it isn't known: by then they may have sent it another way.
 */
export const REPLY_SEND_BY_MS = 40_000
/** Without an answer for this long after sending, the owner is told that it isn't sure. A later answer still counts. */
export const REPLY_CONFIRM_MS = 15_000
/** After an unconfirmed send, the computer's next state is looked at when it comes within this time. */
export const REPLY_SETTLE_MS = 30 * 60_000

const SURE: Pick<ReplyResult, 'ok' | 'retry'> = { ok: false, retry: true }
/** The computer's words when something else runs (agent/session.ts, agent/queue.ts and agent/batch.ts there). */
const BUSY = /already running|queue is running|batch run is going/i

const failed = (reason: string): ReplyResult => ({ ...SURE, title: 'Not sent', message: reason })
const unsure = (): ReplyResult => ({ ok: false, unknown: true, title: 'Not sure it arrived', message: 'Open the app to check.' })
const started = (t: TaskTarget): ReplyResult => ({ ok: true, title: `Started${t.on}`, message: '' })

function queued(t: TaskTarget, q: QueueState): ReplyResult {
  // Pausing: it stops after the running task, so what waits doesn't run by itself.
  const runs = q.state === 'running' && !q.pausing
  return { ok: true, title: `Added to the queue${t.on}`, message: runs ? 'It runs by itself.' : t.batch ? 'Start it in the app once the practice batch has ended.' : 'Start it in the app.' }
}

const busy = (t: TaskTarget): boolean => t.running || t.queueRunning || t.batch

/** Why a reply can't go to this computer as it is now; null when it can. */
export function checkReply(press: Pick<ReplyPress, 'projectPath'>, t: TaskTarget): string | null {
  if (!t.connected) return `Not connected to ${t.computerName}, so nothing was sent. Open the app to see why.`
  if (!t.projectPath) return `No project is open on ${t.computerName} now, so nothing was started.`
  if (!samePath(t.projectPath, press.projectPath)) return `Another project is open on ${t.computerName} now, so nothing was started.`
  return null
}

/** The project's tasks started after `newest` with exactly this request, oldest first. */
export function startedIn(state: ProjectState | null, projectPath: string, newest: string | null, text: string): string[] {
  if (!state || !samePath(state.project.path, projectPath)) return []
  const at = newest === null ? -1 : state.tasks.findIndex((x) => x.id === newest)
  // The task it is measured from is gone (deleted): nothing to tell old from new by.
  if (newest !== null && at < 0) return []
  const asked = new Set(state.timeline.flatMap((i) => (i.kind === 'user' && !i.note && !i.answer && i.text === text ? [i.taskId] : [])))
  return state.tasks.slice(at + 1).map((x) => x.id).filter((id) => asked.has(id))
}

export interface ReplyDeps extends PressDeps {
  /** Resolves once the computer is connected with its state read, or it is clear that it won't be, or after `ms`. */
  ready: (computerId: string, ms: number) => Promise<void>
  /** Tells the notification; can come again for the same press, when an unsure one turns out. */
  report: (press: ReplyPress, result: ReplyResult) => void
}

/** What became of a request that went out: done, surely refused, or not known (yet). */
type Sent<T> = { value: T } | { refused: string } | { lost: true }

/** A request that went out and may have become a task or a queue entry that isn't known to be its own. */
interface Open {
  computerId: string
  path: string
  text: string
  /** An entry in the queue; else a task. */
  queue: boolean
  /** Its entry in the queue is known. The task that starts from it isn't. */
  settled?: boolean
}

export class Replier {
  /** Presses taken: each is handled once, whatever is handed over again. */
  private readonly taken = new Set<string>()
  /** Tasks and queue entries that are known to be some press's own. */
  private readonly claimed = new Set<string>()
  private readonly open = new Set<Open>()

  constructor(private readonly deps: ReplyDeps) {}

  /** Resolves when the notification was told (an unsure one is followed up after that). */
  async press(p: ReplyPress): Promise<void> {
    if (this.taken.has(p.token)) return
    this.taken.add(p.token)
    const text = p.text.trim()
    let result: ReplyResult
    try {
      result = text ? await this.deliver(p, text) : failed('Your request was empty.')
    } catch (e) {
      // Only what comes before sending can fail like this (send never throws).
      result = failed(message(e))
    }
    this.deps.report(p, result)
  }

  private async deliver(p: ReplyPress, text: string): Promise<ReplyResult> {
    const by = p.at + REPLY_SEND_BY_MS
    const left = (): number => by - Date.now()
    if (!this.deps.target(p.computerId)) return { ...failed(NOT_SAVED), retry: false }
    // Nothing ran, so the phone may have slept: the connection can be dead without knowing it, and what it shows old.
    await Promise.race([this.deps.link(p.computerId)?.check(RESUME_CHECK_TIMEOUT_MS), sleep(left())])
    await this.deps.ready(p.computerId, Math.min(REPLY_CONNECT_MS, left()))

    /** The computer said something else runs, whatever its state shows here. */
    let refusedBusy = false
    /** The queue as it was before adding to it, to know the new request by. */
    let before: QueueState | null = null
    // Twice round at most: refused as busy, or no longer busy once the queue was read.
    for (let round = 0; round < 4; round++) {
      // From here to the request nothing waits: what is checked is what is sent to.
      const t = this.deps.target(p.computerId)
      const link = this.deps.link(p.computerId)
      if (!t) return { ...failed(NOT_SAVED), retry: false }
      const no = checkReply(p, t)
      if (no || !t.projectPath || !link) return failed(no ?? `Not connected to ${t.computerName}, so nothing was sent.`)
      if (left() <= 0) return failed('It took too long to reach your computer, so nothing was sent.')
      const path = t.projectPath

      if (!busy(t) && !refusedBusy) {
        const newest = t.newestTask
        const o: Open = { computerId: p.computerId, path, text, queue: false }
        const r = await this.send(
          () => link.invoke('task:start', path, text),
          p,
          o,
          () => started(t),
          async (l) => (this.mine(o, startedIn(await l.invoke('projects:current', { outputs: 'none' }), path, newest, text)) ? started(t) : null)
        )
        if ('value' in r) {
          // The computer tells of the new task before it answers, so the newest one is this press's now.
          const n = this.deps.target(p.computerId)
          if (n?.newestTask && n.newestTask !== newest && samePath(n.projectPath, path)) this.claim(o, n.newestTask)
          return started(t)
        }
        if ('lost' in r) return unsure()
        // A sure no. Something else started meanwhile: then it goes into the queue, like when that had been known before.
        const now = this.deps.target(p.computerId)
        if (!BUSY.test(r.refused) && !(now && busy(now))) return failed(r.refused)
        refusedBusy = true
        continue
      }

      if (!computerAtLeast(t.version, QUEUE_MIN_VERSION)) {
        return failed(`${t.computerName} is busy with something else, so nothing was sent. Lining up requests needs RulZ Coding Agent ${QUEUE_MIN_VERSION} or later there.`)
      }
      if (!before) {
        // Only read, so whatever goes wrong here, nothing was sent.
        const q = await Promise.race([link.invoke('queue:state', path), sleep(Math.min(10_000, left()))])
        if (q === 'late') return failed('Your computer took too long to answer, so nothing was sent.')
        before = q
        continue
      }
      const had = new Set(before.items.map((i) => i.id))
      const o: Open = { computerId: p.computerId, path, text, queue: true }
      const added = (q: QueueState): string[] => q.items.filter((i) => !had.has(i.id) && i.text === text).map((i) => i.id)
      const done = (q: QueueState): ReplyResult => {
        this.mine(o, added(q))
        return queued(this.deps.target(p.computerId) ?? t, q)
      }
      const r = await this.send(
        () => link.invoke('queue:add', path, text),
        p,
        o,
        done,
        async (l) => {
          const q = await l.invoke('queue:state', path)
          return this.mine(o, added(q)) ? queued(this.deps.target(p.computerId) ?? t, q) : null
        }
      )
      if ('value' in r) return done(r.value)
      if ('lost' in r) return unsure()
      return failed(r.refused)
    }
    return failed('Your computer was busy, so nothing was sent.')
  }

  private claim(o: Open, id: string): void {
    this.claimed.add(`${o.computerId} ${id}`)
    // An entry in the queue starts a task with the same words later, which this never hears of: that one still counts
    // when tasks are looked at.
    if (o.queue) o.settled = true
    else this.open.delete(o)
  }

  /**
   * Whether one of the tasks or queue entries found with this request's words must be its own; that one is then taken.
   * Each can stand for one press only. The others that went out with the same words may all have become one of them, so
   * there has to be one more than those: in doubt it stays unsure.
   */
  private mine(o: Open, found: string[]): boolean {
    const free = found.filter((id) => !this.claimed.has(`${o.computerId} ${id}`))
    const others = [...this.open].filter((x) => x !== o && x.computerId === o.computerId && samePath(x.path, o.path) && x.text === o.text && !(o.queue && (!x.queue || x.settled)))
    if (free.length <= others.length) return false
    this.claim(o, free[0])
    return true
  }

  /**
   * Sends a request and waits for its answer; never throws, and never sends it again. When it isn't known in time, it is
   * followed up: a late answer, or the computer's next state (`found`), still settles the notification.
   */
  private async send<T>(request: () => Promise<T>, p: ReplyPress, o: Open, done: (value: T) => ReplyResult, found: (link: PressLink) => Promise<ReplyResult | null>): Promise<Sent<T>> {
    this.open.add(o)
    const answer = request().then(
      (value): Sent<T> => ({ value }),
      (e): Sent<T> => {
        if (e instanceof UnconfirmedError) return { lost: true }
        this.open.delete(o)
        return { refused: message(e) }
      }
    )
    const r = await Promise.race([answer, sleep(REPLY_CONFIRM_MS)])
    if (r !== 'late' && !('lost' in r)) return r
    void this.follow(answer, p, done, found)
    return { lost: true }
  }

  private async follow<T>(answer: Promise<Sent<T>>, p: ReplyPress, done: (value: T) => ReplyResult, found: (link: PressLink) => Promise<ReplyResult | null>): Promise<void> {
    const until = Date.now() + REPLY_SETTLE_MS
    const r = await answer
    // After the notification was told that it isn't sure.
    await sleep(0)
    if ('value' in r) return this.deps.report(p, done(r.value))
    if ('refused' in r) return this.deps.report(p, failed(r.refused))
    while (Date.now() < until) {
      await this.deps.ready(p.computerId, until - Date.now())
      const link = this.deps.link(p.computerId)
      if (!link || !this.deps.target(p.computerId)?.connected) return
      try {
        const result = await found(link)
        // Not there is no proof that it won't arrive: it stays unsure.
        if (result) this.deps.report(p, result)
        return
      } catch (e) {
        // Dropped again: the next connection is asked. A refusal (another project is open now) tells nothing.
        if (!(e instanceof UnconfirmedError)) return
      }
    }
  }
}
