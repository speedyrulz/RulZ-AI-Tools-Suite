import { summarize } from '@shared/batch'
import type { BatchRun, BatchState, QueueItem, QueueState, TaskRecord } from '@shared/types'
import { samePath } from './projectState'
import type { LinkState, RemoteLink } from './remote'
import { BATCH_MIN_VERSION, computerAtLeast, QUEUE_MIN_VERSION } from './version'

// The two kinds of runs on a computer: the task queue and a practice batch. The owner gets one notification when one
// ends, or pauses because of a problem, by itself.
//
// Two halves. RunWatch sits on one connection (the computer on screen's, or a watcher's), asks for the runs' state and
// follows their events. RunMemory is what is known of one computer, whichever connection reads it: it lives beside the
// notifier's trackers (notifier.ts), so a run seen on screen and later through a watcher ends once, not twice or never.

/** Something a connection learned about the computer's runs. */
export type RunSeen =
  | { kind: 'queue'; state: QueueState }
  | { kind: 'batch'; state: BatchState }
  /** The batch state was asked for: until it comes, whether an ended practice task belonged to a batch is not known. */
  | { kind: 'learning' }
  /** It won't come: the computer is too old for batches, refused, or took too long. What is known has to do. */
  | { kind: 'unlearned' }

/** A run that ended (or paused) by itself, for its notification (runAlert in alerts.ts). */
export type RunEnd =
  | { run: 'queue'; ended: 'finished'; projectPath: string; /** Requests done, of those that ran; `total` 0: how many isn't known. */ done: number; total: number }
  | { run: 'queue'; ended: 'paused'; projectPath: string; why: string }
  | {
      run: 'batch'
      ended: 'finished' | 'stopped'
      projectPath: string
      label: string
      solved: number
      scored: number
      /** Tries that say nothing about the model (an error, or the owner's Stop on that task). */
      uncounted: number
      notRun: number
      /** Why it stopped, or what needs a look although it finished. */
      why: string
    }

/**
 * The computer's own words for a queue that paused because the owner did it (QUEUE_PAUSED_BY_OWNER and the others in its
 * agent/queue.ts, QUEUE_CLOSED_WHY in project/store.ts). Its app being closed is the owner's doing too.
 */
const OWNERS_PAUSES: ReadonlySet<string> = new Set(['You paused it.', 'You stopped it.', 'The task was stopped.', 'The app was closed while the queue ran.'])

// ---------- What is known of a computer's runs ----------

interface KnownQueue {
  projectPath: string
  /** Seen running, and its end not told yet. */
  running: boolean
  /** Requests that had ended already when the queue last stood idle: they are not this time's. */
  before: ReadonlySet<string>
  /** Requests that ended since, kept here too: the owner may clear them off the list while the queue runs. */
  done: Set<string>
  undone: Set<string>
  /** False when first seen going with ended requests on its list: whether those are from an earlier time isn't known. */
  counted: boolean
}

interface KnownRun {
  projectPath: string
  createdAt: number
  /** Infinity while it goes; null when not known (the computer's app was closed during it). */
  until: number | null
  /** The project tasks its items ran as. */
  tasks: Set<string>
}

export interface RunMemory {
  queue: KnownQueue | null
  /** The batch seen going, and whether the owner was seen asking it to stop. */
  batch: { id: string; stopAsked: boolean } | null
  /** Recent batch runs, to tell their tasks from the owner's. */
  runs: Map<string, KnownRun>
  /** See RunSeen's 'learning'. */
  learning: boolean
  /** The batch state never came on this connection: a run that went when last heard of may be over. */
  stale: boolean
}

export const newRunMemory = (): RunMemory => ({ queue: null, batch: null, runs: new Map(), learning: false, stale: false })

/** How many batch runs are remembered; of a state's up to 200, only this many of the newest are read. */
const MAX_KNOWN_RUNS = 10

const ended = (i: QueueItem): boolean => i.status === 'done' || i.status === 'failed' || i.status === 'stopped'

/** Takes in the queue's state; says when it finished or paused by itself. */
export function seeQueue(m: RunMemory, s: QueueState): RunEnd | null {
  if (!m.queue || !samePath(m.queue.projectPath, s.projectPath)) m.queue = { projectPath: s.projectPath, running: false, before: new Set(), done: new Set(), undone: new Set(), counted: s.state === 'idle' || !s.items.some(ended) }
  const q = m.queue
  for (const i of s.items) {
    if (q.before.has(i.id)) continue
    if (i.status === 'done') q.done.add(i.id)
    else if (i.status === 'failed' || i.status === 'stopped') q.undone.add(i.id)
  }
  const was = q.running
  q.running = s.state === 'running'
  if (s.state === 'idle') {
    // A queue finishes right after its last request is done, so that one is on the list. Without one, the owner was there
    // since: stopped it and emptied the list, or cleared what was done.
    const finished = was && s.items.some((i) => i.status === 'done' && !q.before.has(i.id))
    const end: RunEnd = { run: 'queue', ended: 'finished', projectPath: s.projectPath, done: q.counted ? q.done.size : 0, total: q.counted ? q.done.size + q.undone.size : 0 }
    // The next start is another time round: what is on the list now has been told.
    q.before = new Set(s.items.filter(ended).map((i) => i.id))
    q.done = new Set()
    q.undone = new Set()
    q.counted = true
    return finished ? end : null
  }
  if (!was || q.running) return null
  const why = s.pausedWhy?.trim() ?? ''
  return OWNERS_PAUSES.has(why) ? null : { run: 'queue', ended: 'paused', projectPath: s.projectPath, why }
}

/** The project open on the computer now: a queue belongs to its project, so with another one (or none) open its end can't be known. */
export function seeProject(m: RunMemory, projectPath: string | null): void {
  if (m.queue && !samePath(m.queue.projectPath, projectPath)) m.queue = null
}

/** Takes in the batch runs' state; says when the one seen going ended by itself. */
export function seeBatch(m: RunMemory, s: BatchState): RunEnd | null {
  // Only a few of the runs: the state can hold 200, each with hundreds of items, and comes with every step of a batch.
  s.runs.forEach((r, i) => {
    if (i < MAX_KNOWN_RUNS || r.id === s.activeId || r.id === m.batch?.id) remember(m, r, r.id === s.activeId)
  })
  const was = m.batch
  if (s.activeId) m.batch = { id: s.activeId, stopAsked: !!s.stopping || (was?.id === s.activeId && was.stopAsked) }
  else m.batch = null
  // Ended, also when another one goes already (both happened while the phone was away).
  if (!was || was.id === s.activeId || was.stopAsked) return null
  const run = s.runs.find((r) => r.id === was.id)
  // Deleted meanwhile, or stopped without a reason: the owner's doing (or its app was closed).
  if (!run || run.status === 'running' || (run.status === 'stopped' && !run.stopNote)) return null
  const { solved, scored, counts } = summarize(run)
  return {
    run: 'batch',
    ended: run.status === 'done' ? 'finished' : 'stopped',
    projectPath: run.projectPath,
    label: run.label,
    solved,
    scored,
    uncounted: counts.error + counts.stopped,
    notRun: counts.pending + counts.running,
    why: run.stopNote ?? ''
  }
}

function remember(m: RunMemory, r: BatchRun, going: boolean): void {
  const known = m.runs.get(r.id)
  // Over, and read after it was: nothing about it changes any more.
  if (known && !going && known.until !== Infinity) return
  const tasks = known?.tasks ?? new Set<string>()
  // Added to, never taken from: a task put back to "not run" is still the batch's.
  for (const i of r.items) if (i.taskRecordId) tasks.add(i.taskRecordId)
  m.runs.set(r.id, { projectPath: r.projectPath, createdAt: r.createdAt, until: going ? Infinity : (r.finishedAt ?? null), tasks })
  // Room for the newest, the one going and the one seen going before; past that the oldest goes.
  if (m.runs.size > MAX_KNOWN_RUNS + 2) m.runs.delete([...m.runs].reduce((a, b) => (b[1].createdAt < a[1].createdAt ? b : a))[0])
}

/** What batchTask looks at: also kept of a task whose notification waits for the batch state. */
export type TaskMark = Pick<TaskRecord, 'id' | 'startedAt' | 're'>

/**
 * Whether a task was one of a practice batch's: those don't notify one by one. The computer links each item of a run to
 * the task it ran as, except one it put back to "not run"; so a practice task started while a run went in that project
 * counts too (nothing else can start a task then). A task that is no practice task never is a batch's, so an ordinary
 * one never waits for the batch state.
 */
export function batchTask(m: RunMemory, task: TaskMark, projectPath: string): boolean | 'unknown' {
  const runs = [...m.runs.values()]
  if (runs.some((r) => r.tasks.has(task.id))) return true
  if (!task.re?.practice) return false
  const during = runs.filter((r) => r.until !== null && samePath(r.projectPath, projectPath) && task.startedAt >= r.createdAt && task.startedAt <= r.until)
  if (during.some((r) => r.until !== Infinity)) return true
  // A run that went when last heard of may have ended before this task started.
  // When that can't be learned, one alert too many is better than none for the owner's own task.
  return m.learning ? 'unknown' : !m.stale && during.length > 0
}

/**
 * Whether Stop on a running task could be a practice batch's: it would only skip that one try, so the notification offers
 * none then. Unlike for a notification (batchTask), not knowing counts as yes.
 */
export function maybeBatch(m: RunMemory, task: TaskMark, projectPath: string): boolean {
  const unsure = m.learning || m.stale
  if (task.re?.practice) return unsure || batchTask(m, task, projectPath) !== false
  // Only a practice task can be one, but a batch known to go now has the last word.
  return !unsure && m.batch !== null
}

// ---------- One connection ----------

/** An ended practice task waits at most this long for the batch state (nothing else ever does). */
export const LEARN_TIMEOUT_MS = 5000

export type RunLink = Pick<RemoteLink, 'on' | 'onState' | 'invoke' | 'state'>

/** An answer or event that isn't what it should be is left out: telling the owner about a run is never worth an error. */
const isQueue = (s: QueueState | null): s is QueueState => typeof s?.projectPath === 'string' && Array.isArray(s.items)
const isBatch = (s: BatchState | null): s is BatchState => Array.isArray(s?.runs) && s.runs.every((r) => Array.isArray(r?.items))

const goes = (s: RunSeen): boolean => (s.kind === 'queue' ? s.state.state === 'running' : s.kind === 'batch' && !!s.state.activeId)

/**
 * Reads the runs over one connection. Make it before anything else that listens to that connection: a computer that
 * just connected must count as "batch state not known yet" before its tasks are judged.
 */
export class RunWatch {
  private readonly offs: (() => void)[]
  /** Counts connections: an answer from an earlier one is dropped. */
  private conn = 0
  private version: string | null = null
  /** The project whose queue was asked for on this connection. */
  private asked: string | null = null
  /** Counts events: an answer asked for before one is older than it. */
  private queueSeq = 0
  private batchSeq = 0
  private timer: ReturnType<typeof setTimeout> | null = null
  /** What nobody took yet (`report` said false), for replay. */
  private waiting: RunSeen[] = []

  /** `report` returns false when nobody can take it yet (see replay). */
  constructor(
    private readonly link: RunLink,
    private readonly report: (seen: RunSeen) => unknown
  ) {
    this.offs = [
      link.on('queue:changed', (state) => {
        this.queueSeq++
        if (isQueue(state)) this.tell({ kind: 'queue', state })
      }),
      link.on('batch:changed', (state) => {
        this.batchSeq++
        if (isBatch(state)) this.learned({ kind: 'batch', state })
      }),
      link.onState((s) => this.onState(s))
    ]
    if (link.state.kind === 'connected') this.onState(link.state)
  }

  stop(): void {
    this.conn++
    for (const off of this.offs) off()
    this.clearTimer()
    this.waiting = []
  }

  /** The project open on the computer, as its whole state says (also again and again): its queue is asked for once per connection. */
  project(path: string | null): void {
    if (this.version === null || !computerAtLeast(this.version, QUEUE_MIN_VERSION)) return
    if (path === this.asked) return
    this.asked = path
    if (path === null) return
    const { conn, queueSeq } = this
    this.link.invoke('queue:state', path).then(
      (state) => {
        if (conn === this.conn && this.asked === path && queueSeq === this.queueSeq && isQueue(state)) this.tell({ kind: 'queue', state })
      },
      // Another project was opened meanwhile, or the connection dropped: the next state asks again. Never the owner's concern.
      () => {
        if (conn === this.conn && this.asked === path) this.asked = null
      }
    )
  }

  /** Hands what nobody took yet to an observer that started late. */
  replay(fn: (seen: RunSeen) => void): void {
    const all = this.waiting
    this.waiting = []
    all.forEach(fn)
  }

  private onState(s: LinkState): void {
    this.conn++
    this.asked = null
    this.version = s.kind === 'connected' ? s.version : null
    // Not connected: a task waiting for the batch state still gets its answer in time, from the timer.
    if (s.kind !== 'connected') return
    if (!computerAtLeast(s.version, BATCH_MIN_VERSION)) return this.learned({ kind: 'unlearned' })
    this.clearTimer()
    this.timer = setTimeout(() => this.learned({ kind: 'unlearned' }), LEARN_TIMEOUT_MS)
    this.tell({ kind: 'learning' })
    // After what the others ask for on connecting: this answer can be megabytes, and a question must not wait behind it.
    const conn = this.conn
    queueMicrotask(() => {
      if (conn === this.conn) this.askBatch()
    })
  }

  private askBatch(): void {
    const { conn, batchSeq } = this
    this.link.invoke('batch:state').then(
      (state) => {
        if (conn === this.conn && batchSeq === this.batchSeq) this.learned(isBatch(state) ? { kind: 'batch', state } : { kind: 'unlearned' })
      },
      () => {
        if (conn === this.conn && batchSeq === this.batchSeq) this.learned({ kind: 'unlearned' })
      }
    )
  }

  private learned(seen: RunSeen): void {
    this.clearTimer()
    this.tell(seen)
  }

  private clearTimer(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }

  private tell(seen: RunSeen): void {
    if (this.report(seen) !== false) return
    // Only the last of each kind, and before it one that shows the run going: enough to know that it ended.
    const keep = goes(seen) ? undefined : [...this.waiting].reverse().find((x) => x.kind === seen.kind && goes(x))
    this.waiting = [...this.waiting.filter((x) => x.kind !== seen.kind || x === keep), seen]
  }
}
