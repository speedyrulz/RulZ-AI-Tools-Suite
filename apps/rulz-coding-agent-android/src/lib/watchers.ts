import type { AgentEvent, PendingPrompt, ProjectState, PromptAnswer } from '@shared/types'
import { agentState, type AgentState } from './agentState'
import { statusLine, type StatusInput } from './alerts'
import type { Computer } from './computers'
import type { Observation } from './notifier'
import { checkPress, type NotificationPress, type PressCheck } from './notificationAnswer'
import { RemoteLink, type LinkState } from './remote'

// Several computers at once. The computer on screen keeps the app's one connection (`link` in remote.ts) and
// its stores; every other saved computer gets a watcher: its own connection (same handshake, backoff and
// pairing code) that keeps only a summary of what happens there. Kept free of the phone's plugins so it can be tested.

/** What the app knows about a computer it watches. */
export interface WatchSummary {
  link: LinkState
  project: { path: string; name: string } | null
  running: boolean
  /** The running task. */
  task: { id: string; title: string } | null
  prompt: PendingPrompt | null
  /** What the agent says it is doing, while it works. */
  doing: string
}

export const EMPTY_SUMMARY: WatchSummary = { link: { kind: 'idle' }, project: null, running: false, task: null, prompt: null, doing: '' }

/** Watchers wait at most this long between tries (the computer on screen: 15 s), to save battery. */
export const WATCHER_MAX_BACKOFF_MS = 60_000

export interface WatcherHooks {
  /** The summary changed (the Computers page, the ongoing notification). */
  changed: (w: Watcher) => void
  /** A state to compare with the last one (notifications). */
  observed: (w: Watcher, o: Observation) => void
  /** The computer turned the phone away (wrong code, locked): saved, so it isn't tried again by itself. */
  denied: (w: Watcher, reason: string) => void
}

const samePath = (a: string, b: string): boolean => a.toLowerCase() === b.toLowerCase()
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export class Watcher {
  readonly link: RemoteLink
  summary: WatchSummary
  private readonly offs: (() => void)[] = []
  /** Bumped by every project:changed: an older projects:current answer still on its way is dropped. */
  private changeSeq = 0
  /** projects:current requests on their way: single events wait for the full state meanwhile (a task that ended is found there). */
  private resyncing = 0
  private stopped = false

  constructor(
    readonly computer: Computer,
    private readonly device: string,
    private readonly hooks: WatcherHooks,
    makeLink: () => RemoteLink = () => new RemoteLink(),
    seed?: Partial<WatchSummary>
  ) {
    this.link = makeLink()
    this.link.maxBackoffMs = WATCHER_MAX_BACKOFF_MS
    this.summary = { ...EMPTY_SUMMARY, ...seed, link: { kind: 'idle' } }
    this.offs.push(
      this.link.onState((s) => {
        if (this.stopped) return
        this.update({ link: s })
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

  stop(): void {
    this.stopped = true
    for (const off of this.offs) off()
    this.link.disconnect()
  }

  /** Sends the answer to a waiting prompt, like the workspace's answer. Returns why it failed, or null. */
  async answer(promptId: string, answer: PromptAnswer): Promise<string | null> {
    const { project, prompt } = this.summary
    if (!project || !prompt || prompt.id !== promptId) return 'That question was already answered.'
    this.update({ prompt: null })
    this.observeEvent()
    try {
      await this.link.invoke('task:answer', project.path, promptId, answer)
      return null
    } catch (e) {
      if (!this.stopped && !this.summary.prompt && this.summary.project && samePath(this.summary.project.path, project.path)) {
        this.update({ prompt })
        this.observeEvent()
      }
      return message(e)
    }
  }

  /** Asks the computer for its whole state (after connecting, and after a task ended: the finished notification quotes the agent's last words). */
  private async resync(): Promise<void> {
    const seq = this.changeSeq
    this.resyncing++
    try {
      const state = await this.link.invoke('projects:current')
      if (!this.stopped && seq === this.changeSeq) this.apply(state)
    } catch {
      // Not connected any more: the next connection asks again.
    } finally {
      this.resyncing--
    }
  }

  private apply(state: ProjectState | null): void {
    if (this.stopped) return
    const task = state ? [...state.tasks].reverse().find((t) => t.outcome === 'running') : undefined
    const running = !!state?.running
    this.update({
      project: state ? { path: state.project.path, name: state.project.name } : null,
      running,
      task: task ? { id: task.id, title: task.title } : null,
      prompt: state?.prompt ?? null,
      doing: running ? this.summary.doing : ''
    })
    this.hooks.observed(this, {
      project: this.summary.project,
      running,
      runningTaskId: task?.id ?? null,
      prompt: this.summary.prompt,
      tasks: state?.tasks ?? [],
      timeline: state?.timeline ?? []
    })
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
        this.update({ running: true, task: { id: e.task.id, title: e.task.title }, doing: '' })
        this.observeEvent()
        break
      case 'status':
        this.update({ doing: e.status.phase === 'idle' ? '' : e.status.text })
        break
      case 'task-end':
        this.update({ running: false, prompt: null, doing: '' })
        // The full state tells the notifier which task ended, with the agent's last words.
        void this.resync()
        break
    }
  }

  /** A single event's change: compared at once, unless a full state is on its way (it holds this change too). */
  private observeEvent(): void {
    if (this.resyncing) return
    const s = this.summary
    this.hooks.observed(this, { project: s.project, running: s.running, runningTaskId: s.task?.id ?? null, prompt: s.prompt })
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

  constructor(private readonly make: (computer: Computer) => Watcher) {}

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
    for (const c of want) {
      if (this.watchers.has(c.id)) continue
      const w = this.make(c)
      this.watchers.set(c.id, w)
      w.start()
    }
  }

  stopAll(): void {
    for (const w of this.watchers.values()) w.stop()
    this.watchers.clear()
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

/** A watched computer's status. */
export function watchStatus(name: string, s: WatchSummary): StatusInput {
  return { computer: name, link: linkWord(s.link), project: s.project?.name, running: s.running, task: s.task?.title, doing: s.doing || undefined, prompt: s.prompt }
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

/** The one status the ongoing notification, the tile and the widget show: the computer that needs the owner most. */
export function combinedStatus(list: ComputerStatus[], currentId: string | null): ({ title: string; text: string } & AgentState) | null {
  const pick = mostNeeding(list, currentId)
  if (!pick) return null
  const line = statusLine(pick.input)
  const state = agentState(pick.input)
  if (list.length < 2) return { ...line, ...state }
  const title = line.title.includes(pick.name) ? line.title : `${pick.name}: ${line.title}`
  return { title, text: `${line.text}\n${countLine(list)}`, ...state }
}
