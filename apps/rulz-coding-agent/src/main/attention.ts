// "Get my attention": a Windows notification and a flashing taskbar button when the agent needs the owner, or is done,
// while the main window is not in front. No electron import: tests can load this file.
import type { AgentEvent, BatchState, CodingState, PendingPrompt, QueueState } from '@shared/types'
import { QUEUE_PAUSED_BY_OWNER, QUEUE_STOPPED_BY_OWNER } from './agent/queue'
import { QUEUE_CLOSED_WHY } from './project/store'

export interface Alert {
  title: string
  body: string
  /** The agent waits for an answer: taken down as soon as the question is answered anywhere. */
  prompt?: true
}

/** An alert to show, `clear` (the question was answered: take its alert down), or nothing. */
export type AttentionSignal = Alert | { clear: true } | null

const APP_TITLE = 'RulZ Coding Agent'
const PRACTICE_TITLE = 'Coding practice'

const PROMPT_TEXT: Record<PendingPrompt['kind'], string> = {
  approval: 'I need your OK before I go on.',
  question: 'I have a question for you.',
  stuck: "I'm stuck and need you to decide what to do."
}

/** The project's folder name (Windows or other separators). */
const projectName = (path: string): string => path.split(/[\\/]/).filter(Boolean).pop() ?? APP_TITLE

interface RunWatch {
  id: string | null
  /** The owner asked this run to stop. */
  stopAsked: boolean
}

interface RunLike {
  id: string
  status: 'running' | 'done' | 'stopped'
  stopNote?: string
}

/** Follows the broadcasts to know which runs are going, and says which of them is worth an alert. */
export class AttentionRule {
  private readonly queues = new Set<string>()
  /** A queued task was stopped by the owner, so the pause that follows is theirs too. */
  private queueTaskStopped = false
  private readonly batch: RunWatch = { id: null, stopAsked: false }
  private readonly coding: RunWatch = { id: null, stopAsked: false }

  onBroadcast(channel: string, payload: unknown): AttentionSignal {
    if (channel === 'agent:event') return this.agent(payload as AgentEvent)
    if (channel === 'queue:changed') return this.queue(payload as QueueState)
    if (channel === 'batch:changed') {
      const s = payload as BatchState
      const ended = this.ended(this.batch, s)
      if (!ended) return null
      const run = s.runs.find((r) => r.id === ended)
      return run ? { title: projectName(run.projectPath), body: runText('batch run', run) } : null
    }
    if (channel === 'coding:changed') {
      const s = payload as CodingState
      const ended = this.ended(this.coding, s)
      if (!ended) return null
      const run = s.runs.find((r) => r.id === ended)
      // The practice folder is the app's own: it is not named.
      return run ? { title: PRACTICE_TITLE, body: runText('coding practice run', run) } : null
    }
    return null
  }

  private agent(e: AgentEvent): AttentionSignal {
    if (e.type === 'prompt') {
      return e.prompt ? { title: projectName(e.projectPath), body: PROMPT_TEXT[e.prompt.kind], prompt: true } : { clear: true }
    }
    if (e.type !== 'task-end') return null
    // While a queue or a run goes, only its own end alerts.
    if (this.queues.size) {
      if (e.task.outcome === 'stopped') this.queueTaskStopped = true
      return null
    }
    if (this.batch.id || this.coding.id) return null
    const title = projectName(e.projectPath)
    if (e.task.outcome === 'error') return { title, body: 'The task ran into a problem and stopped.' }
    if (e.task.outcome !== 'done') return null
    if (e.cutOff) return { title, body: "The task ended early because the model's replies kept getting cut off." }
    if (e.checks?.broken) return { title, body: 'The task is done, but some saved checks are now broken.' }
    if (e.checks?.couldNotRun) return { title, body: 'The task is done, but some saved checks could not run.' }
    return { title, body: 'The task is done.' }
  }

  private queue(q: QueueState): AttentionSignal {
    const was = this.queues.has(q.projectPath)
    if (q.state === 'running') {
      if (!was) this.queueTaskStopped = false
      this.queues.add(q.projectPath)
      return null
    }
    this.queues.delete(q.projectPath)
    if (!was) return null
    const title = projectName(q.projectPath)
    if (q.state === 'idle') return { title, body: 'The queue is finished.' }
    const owners = [QUEUE_PAUSED_BY_OWNER, QUEUE_STOPPED_BY_OWNER, QUEUE_CLOSED_WHY]
    if (this.queueTaskStopped || owners.includes(q.pausedWhy ?? '')) return null
    return { title, body: 'The queue paused because of a problem. Have a look.' }
  }

  /** The id of the run that has just ended without the owner asking for it, or null. */
  private ended(watch: RunWatch, s: { activeId: string | null; stopping: 'after' | 'now' | null }): string | null {
    const before = watch.id
    watch.id = s.activeId
    if (s.activeId) {
      if (s.activeId !== before) watch.stopAsked = false
      if (s.stopping) watch.stopAsked = true
      return null
    }
    return watch.stopAsked ? null : before
  }
}

function runText(what: string, run: RunLike): string {
  if (run.status === 'done') return run.stopNote ? `The ${what} finished, but something needs a look.` : `The ${what} is finished.`
  return `The ${what} stopped because of a problem.`
}

// ---------- Showing it ----------

export interface AttentionWindow {
  isDestroyed(): boolean
  isFocused(): boolean
  isMinimized(): boolean
  restore(): void
  show(): void
  focus(): void
  flashFrame(on: boolean): void
}

export interface AttentionNotification {
  on(event: 'click', listener: () => void): unknown
  show(): void
  close(): void
}

export interface AttentionDeps {
  window: () => AttentionWindow | null
  /** Windows can show notifications here. */
  supported: () => boolean
  create: (options: { title: string; body: string }) => AttentionNotification
  /** The "Tell me when you need me" setting. */
  enabled: () => boolean
  /** RULZ_BACKGROUND: an agent is testing the app, so nothing pops up. */
  background: () => boolean
  closing: () => boolean
}

export class Attention {
  private readonly rule = new AttentionRule()
  /** Held so it is not garbage collected while it shows; at most one. */
  private notification: AttentionNotification | null = null
  private current: Alert | null = null

  constructor(private readonly deps: AttentionDeps) {}

  onBroadcast(channel: string, payload: unknown): void {
    const signal = this.rule.onBroadcast(channel, payload)
    if (!signal) return
    if ('clear' in signal) {
      if (this.current?.prompt) this.dismiss()
      return
    }
    this.alert(signal)
  }

  /** Takes the notification down and stops the flashing (also when the owner comes to the window). */
  dismiss(): void {
    const shown = this.notification
    this.notification = null
    this.current = null
    quietly(() => shown?.close())
    quietly(() => {
      const win = this.deps.window()
      if (win && !win.isDestroyed()) win.flashFrame(false)
    })
  }

  private alert(alert: Alert): void {
    if (this.deps.closing() || this.deps.background() || !this.deps.enabled()) return
    const win = this.deps.window()
    if (!win || win.isDestroyed() || win.isFocused()) return
    this.dismiss()
    this.current = alert
    quietly(() => win.flashFrame(true))
    quietly(() => {
      if (!this.deps.supported()) return
      const n = this.deps.create({ title: alert.title, body: alert.body })
      // A click only brings the window up; it never answers anything.
      n.on('click', () => this.bringUp())
      this.notification = n
      n.show()
    })
  }

  private bringUp(): void {
    quietly(() => {
      const win = this.deps.window()
      if (!win || win.isDestroyed()) return
      if (win.isMinimized()) win.restore()
      win.show()
      win.focus()
    })
  }
}

/** Telling the owner is never worth an error anywhere else. */
function quietly(fn: () => void): void {
  try {
    fn()
  } catch (e) {
    console.error('[attention]', e)
  }
}
