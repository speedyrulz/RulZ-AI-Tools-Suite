import type { AgentEvent, PendingPrompt, ProjectState, PromptAnswer, TaskRecord } from '@shared/types'
import { agentState, type AgentState } from './agentState'
import { statusLine, type StatusInput } from './alerts'
import type { Computer } from './computers'
import type { Observation } from './notifier'
import { checkPress, type NotificationPress, type PressCheck } from './notificationAnswer'
import { runningTask, samePath } from './projectState'
import { RemoteLink, UnconfirmedError, type LinkState } from './remote'
import { RunWatch, type RunSeen, type TaskMark } from './runWatch'
import { countSteps, planCount, taskClocks, type PlanCount, type RunningWork } from './taskProgress'

// Several computers at once. The computer on screen keeps the app's one connection (`link` in remote.ts) and
// its stores; every other saved computer gets a watcher: its own connection (same handshake, backoff and
// pairing code) that keeps only a summary of what happens there. Kept free of the phone's plugins so it can be tested.

/** A watched computer's running task: numbers only, its steps and their output can be megabytes. */
export interface WatchedTask extends TaskMark {
  title: string
  steps: number
  plan: PlanCount | null
}

export const watchedTask = (t: TaskRecord): WatchedTask => ({ id: t.id, title: t.title, startedAt: t.startedAt, re: t.re, steps: countSteps(t), plan: planCount(t.plan) })

/** What the app knows about a computer it watches. */
export interface WatchSummary {
  link: LinkState
  /**
   * The computer's whole state arrived since the latest connection. Until then the rest is what was known
   * before (shown, but no notification button is answered from it).
   */
  ready: boolean
  project: { path: string; name: string } | null
  running: boolean
  /** The running task. */
  task: WatchedTask | null
  prompt: PendingPrompt | null
  /** What the agent says it is doing, while it works. */
  doing: string
}

const EMPTY_SUMMARY: WatchSummary = { link: { kind: 'idle' }, ready: false, project: null, running: false, task: null, prompt: null, doing: '' }

/** Watchers wait at most this long between tries (the computer on screen: 15 s), to save battery. */
export const WATCHER_MAX_BACKOFF_MS = 60_000

export interface WatcherHooks {
  /** The summary changed (the Computers page, the ongoing notification). */
  changed: (w: Watcher) => void
  /** A state to compare with the last one (notifications). false: nobody took it yet (the observer comes later). */
  observed: (w: Watcher, o: Observation) => unknown
  /** The connection learned something about the computer's queue or practice batches. false: nobody took it yet. */
  runs?: (w: Watcher, seen: RunSeen) => unknown
  /** The computer turned the phone away (wrong code, locked): saved, so it isn't tried again by itself. */
  denied: (w: Watcher, reason: string) => void
  /** The watcher stopped with tasks seen running that no full state reported yet: whoever reads the computer next must. */
  unreported?: (w: Watcher, taskIds: string[]) => void
}

/**
 * How sending an answer went: `unknown` when it went out but wasn't confirmed: the app itself closed the connection
 * (the owner chose that computer, or forgot it), or with `dropped`, the connection was lost or the computer took
 * too long. The computer may have taken it.
 */
export type AnswerResult = { status: 'sent' } | { status: 'failed'; message: string } | { status: 'unknown'; dropped?: boolean }

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export class Watcher {
  readonly link: RemoteLink
  summary: WatchSummary
  private readonly offs: (() => void)[] = []
  /** Bumped by every project:changed: an older projects:current answer still on its way is dropped. */
  private changeSeq = 0
  /** projects:current requests on their way: single events wait for the full state meanwhile (a task that ended is found there). */
  private resyncing = 0
  /** Tasks seen starting since the last full state: one can start and end before the next full state arrives. */
  private readonly seen = new Set<string>()
  /** Tasks seen running in full states nobody took yet (no observer then). */
  private readonly missed = new Set<string>()
  /**
   * The last full state, for an observer that came late (replay). Once taken, only what a second look needs is kept:
   * the conversation and the tasks' outputs can be megabytes.
   */
  private lastFull: Observation | null = null
  /** The running task's steps, by id: one comes again with every change of its status. */
  private stepIds = new Set<string>()
  /** The project's newest task, whatever became of it. */
  newestTask: string | null = null
  private stopped = false
  /** The computer's queue and practice batches. */
  private readonly runs: RunWatch

  constructor(
    readonly computer: Computer,
    private device: string,
    private readonly hooks: WatcherHooks,
    makeLink: () => RemoteLink = () => new RemoteLink(),
    seed?: Partial<WatchSummary>
  ) {
    this.link = makeLink()
    this.link.maxBackoffMs = WATCHER_MAX_BACKOFF_MS
    this.summary = { ...EMPTY_SUMMARY, ...seed, link: { kind: 'idle' }, ready: false }
    // Before the listeners below: the batch state counts as not known yet before the computer's whole state is asked for.
    this.runs = new RunWatch(this.link, (seen) => (this.stopped ? undefined : this.hooks.runs?.(this, seen)))
    this.offs.push(
      this.link.onState((s) => {
        if (this.stopped) return
        // Every new connection waits for the computer's whole state before its prompt counts.
        // What it was doing may be long over by then, and a status from the new connection must not be lost.
        this.update(s.kind === 'connected' ? { link: s } : { link: s, ready: false, doing: '' })
        if (s.kind === 'connected') void this.resync()
        else if (s.kind === 'denied') this.hooks.denied(this, s.reason)
      }),
      this.link.on('agent:event', (e) => this.onEvent(e)),
      this.link.on('project:changed', (state) => {
        this.changeSeq++
        this.apply(state)
      })
    )
  }

  /** Connects, unless the computer turned this phone away before: then it waits for the owner. */
  start(): void {
    if (this.stopped) return
    if (this.computer.denied) {
      this.update({ link: { kind: 'denied', reason: this.computer.denied } })
      return
    }
    this.link.connect(this.computer, this.device)
  }

  /** A new name for this phone: this computer gets it with the next (re)connection. */
  setDevice(device: string): void {
    this.device = device
    this.link.setDevice(device)
  }

  stop(): void {
    if (this.stopped) return
    this.stopped = true
    for (const off of this.offs) off()
    this.runs.stop()
    this.link.disconnect()
    // Tasks seen starting while a full state was on its way (or before anyone took the reports): handed over, so
    // the one that ended meanwhile is still reported once the computer's next state is read (on screen, say).
    const unreported = [...new Set([...this.missed, ...this.seen])]
    if (unreported.length) this.hooks.unreported?.(this, unreported)
  }

  /**
   * Reports the computer as it is now (the last full state's tasks, with what changed since, and every task seen
   * running that nobody took yet), to an observer that started late. Not while reconnecting: the next full state
   * is reported anyway.
   */
  replay(fn: (o: Observation) => void): void {
    if (this.stopped || !this.lastFull || !this.summary.ready) return
    // Only what nobody took: tasks reported already must not be reported again.
    const seenRunning = [...this.missed]
    this.missed.clear()
    const o = { ...this.lastFull, ...this.current(), seenRunning }
    this.lastFull = this.current()
    fn(o)
  }

  /** Hands what the queue and the practice batches did before anyone took it to an observer that started late (before replay). */
  replayRuns(fn: (seen: RunSeen) => void): void {
    if (!this.stopped) this.runs.replay(fn)
  }

  /** What a notification button press is checked against: only after the whole state arrived on this connection. */
  pressTarget(): PressTarget {
    return { connected: this.link.connected && this.summary.ready, computerName: this.computer.name, projectPath: this.summary.project?.path ?? null, prompt: this.summary.prompt }
  }

  /** Sends the answer to a waiting prompt, like the workspace's answer. */
  async answer(promptId: string, answer: PromptAnswer): Promise<AnswerResult> {
    const { project, prompt } = this.summary
    if (!project || !prompt || prompt.id !== promptId) return { status: 'failed', message: 'That question was already answered.' }
    this.update({ prompt: null })
    this.observeEvent()
    try {
      await this.link.invoke('task:answer', project.path, promptId, answer)
      return { status: 'sent' }
    } catch (e) {
      // The app closed this connection itself while the answer was out: whether it arrived isn't known. The
      // computer's next state (on screen now, or gone) settles the notification.
      if (this.stopped) return { status: 'unknown' }
      if (!this.summary.prompt && this.summary.project && samePath(this.summary.project.path, project.path)) {
        this.update({ prompt })
        this.observeEvent()
      }
      // Lost on the way: the computer's next state tells whether the question is still open.
      if (e instanceof UnconfirmedError) return { status: 'unknown', dropped: true }
      return { status: 'failed', message: message(e) }
    }
  }

  /** Asks the computer for its whole state (after connecting, and after a task ended: the finished notification quotes the agent's last words). */
  private async resync(): Promise<void> {
    const seq = this.changeSeq
    this.resyncing++
    try {
      // Nothing here shows a step's output, and it can be megabytes.
      const state = await this.link.invoke('projects:current', { outputs: 'none' })
      if (!this.stopped && seq === this.changeSeq) this.apply(state)
    } catch {
      // Not connected any more: the next connection asks again.
    } finally {
      this.resyncing--
    }
  }

  private apply(state: ProjectState | null): void {
    if (this.stopped) return
    const task = state ? runningTask(state.tasks) : undefined
    const running = !!state?.running
    this.stepIds = new Set(task?.steps.map((s) => s.id))
    this.newestTask = state?.tasks.at(-1)?.id ?? null
    this.update({
      ready: this.link.connected,
      project: state ? { path: state.project.path, name: state.project.name } : null,
      running,
      task: task ? watchedTask(task) : null,
      prompt: state?.prompt ?? null,
      doing: running ? this.summary.doing : ''
    })
    const o: Observation = {
      project: this.summary.project,
      running,
      runningTaskId: task?.id ?? null,
      prompt: this.summary.prompt,
      tasks: state?.tasks ?? [],
      timeline: state?.timeline ?? [],
      seenRunning: [...new Set([...this.missed, ...this.seen])]
    }
    this.seen.clear()
    this.missed.clear()
    this.lastFull = this.current()
    if (this.hooks.observed(this, o) === false) {
      this.lastFull = o
      // Nobody took it: its running tasks are handed to the next report (or replay), so their end is still told.
      for (const id of o.seenRunning ?? []) this.missed.add(id)
      if (o.runningTaskId) this.missed.add(o.runningTaskId)
    }
    this.runs.project(state?.project.path ?? null)
  }

  private onEvent(e: AgentEvent): void {
    const project = this.summary.project
    if (this.stopped || !project || !samePath(project.path, e.projectPath)) return
    switch (e.type) {
      case 'prompt':
        this.update({ prompt: e.prompt })
        this.observeEvent()
        break
      case 'task-start':
        this.seen.add(e.task.id)
        taskClocks.started(this.computer.id, e.task.startedAt)
        this.stepIds = new Set(e.task.steps.map((s) => s.id))
        this.newestTask = e.task.id
        this.update({ running: true, task: watchedTask(e.task), doing: '' })
        this.observeEvent()
        break
      case 'step': {
        const task = this.summary.task
        if (!task || e.step.taskId !== task.id || this.stepIds.has(e.step.id)) break
        this.stepIds.add(e.step.id)
        this.update({ task: { ...task, steps: this.stepIds.size } })
        break
      }
      case 'plan':
        if (this.summary.task?.id === e.taskId) this.update({ task: { ...this.summary.task, plan: planCount(e.plan) } })
        break
      case 'status':
        this.update({ doing: e.status.phase === 'idle' ? '' : e.status.text })
        break
      case 'task-end':
        this.update({ running: false, task: null, prompt: null, doing: '' })
        // The full state tells the notifier which task ended, with the agent's last words.
        void this.resync()
        break
    }
  }

  private current(): Observation {
    const s = this.summary
    return { project: s.project, running: s.running, runningTaskId: s.task?.id ?? null, prompt: s.prompt }
  }

  /** A single event's change: compared at once, unless a full state is on its way (it holds this change too). */
  private observeEvent(): void {
    if (this.resyncing || !this.summary.ready) return
    this.hooks.observed(this, this.current())
  }

  private update(patch: Partial<WatchSummary>): void {
    this.summary = { ...this.summary, ...patch }
    this.hooks.changed(this)
  }
}

/** A different address, code or name: the watcher starts over. Being cleared of a refusal does too (the owner wants it tried again). */
function needsRestart(old: Computer, next: Computer): boolean {
  return old.host !== next.host || old.dns !== next.dns || old.port !== next.port || old.token !== next.token || old.name !== next.name || (!!old.denied && !next.denied)
}

/** The watchers of all saved computers but the one on screen. */
export class WatcherSet {
  readonly watchers = new Map<string, Watcher>()
  /** What the screen showed of a computer that just left it, for its next watcher only. */
  private readonly seeds = new Map<string, Partial<WatchSummary>>()

  constructor(private readonly make: (computer: Computer, seed?: Partial<WatchSummary>) => Watcher) {}

  /** The next watcher of `id` starts out showing `summary` (until it has connected). */
  seed(id: string, summary: Partial<WatchSummary>): void {
    this.seeds.set(id, summary)
  }

  /**
   * Every saved computer except the one on screen gets a watcher while `enabled`; with none on screen (the
   * Computers page), every saved computer does. Forgotten computers' watchers stop.
   */
  sync(computers: Computer[], currentId: string | null, enabled: boolean): void {
    const want = enabled ? computers.filter((c) => c.id !== currentId) : []
    for (const [id, w] of [...this.watchers]) {
      const c = want.find((x) => x.id === id)
      if (!c || needsRestart(w.computer, c)) {
        w.stop()
        this.watchers.delete(id)
      }
    }
    for (const id of [...this.seeds.keys()]) if (!computers.some((c) => c.id === id)) this.seeds.delete(id)
    for (const c of want) {
      if (this.watchers.has(c.id)) continue
      const seed = this.seeds.get(c.id)
      this.seeds.delete(c.id)
      const w = this.make(c, seed)
      this.watchers.set(c.id, w)
      w.start()
    }
  }

  /** Hands what every watcher saw of the queue and practice batches to an observer that started late. */
  replayRuns(fn: (w: Watcher, seen: RunSeen) => void): void {
    for (const w of this.watchers.values()) w.replayRuns((seen) => fn(w, seen))
  }

  /** Hands every watcher's last full state to an observer that started late. */
  replay(fn: (w: Watcher, o: Observation) => void): void {
    for (const w of this.watchers.values()) w.replay((o) => fn(w, o))
  }
}

// ---------- Notification button presses ----------

/** What a press is checked against, on one computer. */
export interface PressTarget {
  connected: boolean
  computerName: string
  projectPath: string | null
  prompt: PendingPrompt | null
}

/**
 * Where a notification button press goes: the computer on screen (the workspace answers it) or that computer's
 * watcher. Each checks it against its own connection, project and prompt, with the same rules (checkPress).
 */
export function routePress(
  press: NotificationPress,
  o: { computers: Pick<Computer, 'id' | 'name'>[]; currentId: string | null; selected: PressTarget; watched: (id: string) => PressTarget | undefined }
): { to: 'selected' | 'watcher' | null; check: PressCheck } {
  const c = o.computers.find((x) => x.id === press.computerId)
  if (!c) return { to: null, check: { ok: false, message: 'That computer isn’t saved in the app any more.' } }
  if (c.id === o.currentId) return { to: 'selected', check: checkPress(press, { ...o.selected, computerId: c.id }) }
  const w = o.watched(c.id)
  if (!w) return { to: null, check: { ok: false, message: `Not connected to ${c.name}.` } }
  return { to: 'watcher', check: checkPress(press, { ...w, computerId: c.id }) }
}

// ---------- The ongoing notification, the tile and the widget ----------

export interface ComputerStatus {
  id: string
  name: string
  input: StatusInput
}

/** A connection's state in the words of the ongoing notification. */
export function linkWord(s: LinkState): StatusInput['link'] {
  return s.kind === 'connected' ? 'connected' : s.kind === 'connecting' ? 'connecting' : 'stopped'
}

/** A watched computer's status. `work`: its running task, once its whole state arrived on this connection. */
export function watchStatus(name: string, s: WatchSummary, work?: RunningWork): StatusInput {
  return { computer: name, link: linkWord(s.link), project: s.project?.name, running: s.running, task: s.task?.title, doing: s.doing || undefined, prompt: s.prompt, ...(work ? { work } : {}) }
}

/** What the workspace shows of the computer on screen (see selectedStatus). */
export interface ShownWork {
  project?: string
  running: boolean
  task?: string
  doing?: string
  prompt: PendingPrompt | null
  work?: RunningWork
}

/**
 * The status of the computer on screen. `link`: the app's connection state, or null while it belongs to another
 * computer (just switched). `work`: what the workspace shows, or null until it was loaded for this computer on
 * this connection: until then the computer counts as connecting with nothing to show, so another computer's
 * project or question never appears under its name (nor sends a tap to it).
 */
export function selectedStatus(name: string, link: LinkState | null, work: ShownWork | null): StatusInput {
  const word = link ? linkWord(link) : 'connecting'
  if (!work) return { computer: name, link: word === 'connected' ? 'connecting' : word, running: false, prompt: null }
  return { computer: name, link: word, ...work }
}

const RANK: Record<AgentState['state'], number> = { waiting: 0, paused: 1, working: 2, idle: 3, offline: 3 }

/** The computer that needs the owner most: waiting for an answer, then paused, then working, then the one on screen. */
export function mostNeeding(list: ComputerStatus[], currentId: string | null): ComputerStatus | undefined {
  let best: ComputerStatus | undefined
  let bestKey = Infinity
  list.forEach((c, i) => {
    const key = RANK[agentState(c.input).state] * 10_000 + (c.id === currentId ? 0 : 1 + i)
    if (key < bestKey) {
      best = c
      bestKey = key
    }
  })
  return best
}

/** "2 computers: 1 waiting, 1 working". */
export function countLine(list: ComputerStatus[]): string {
  const counts: Record<AgentState['state'], number> = { waiting: 0, paused: 0, working: 0, idle: 0, offline: 0 }
  for (const c of list) counts[agentState(c.input).state]++
  const parts = (['waiting', 'paused', 'working', 'offline'] as const).filter((k) => counts[k]).map((k) => `${counts[k]} ${k}`)
  return `${list.length} computers: ${parts.length ? parts.join(', ') : 'nothing running'}`
}

/**
 * The one status the ongoing notification, the tile and the widget show: the computer that needs the owner most.
 * `computerId`: that computer, so tapping them opens it. `work`: its running task (the ongoing notification's alone).
 */
export function combinedStatus(list: ComputerStatus[], currentId: string | null): ({ title: string; text: string; computerId: string; work?: RunningWork } & AgentState) | null {
  const pick = mostNeeding(list, currentId)
  if (!pick) return null
  const line = statusLine(pick.input)
  const work = pick.input.link === 'connected' ? pick.input.work : undefined
  const state = { ...agentState(pick.input), ...(work ? { work } : {}) }
  if (list.length < 2) return { ...line, ...state, computerId: pick.id }
  const title = line.title.includes(pick.name) ? line.title : `${pick.name}: ${line.title}`
  return { title, text: `${line.text}\n${countLine(list)}`, ...state, computerId: pick.id }
}
