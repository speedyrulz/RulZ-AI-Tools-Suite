import type { PendingPrompt, TaskRecord, TimelineItem } from '@shared/types'
import { alertFor, alertIds, type AlertAction, type AlertPrefs } from './alerts'
import { waitingActions } from './notificationAnswer'

// One notifier for every saved computer. The computer on screen (the workspace store) and every other saved
// computer (its watcher, see watchers.ts) report what they see; this compares it with what the same computer
// showed last and decides the notifications. It compares states rather than trusting single events, so a task
// that ended while the phone was away, or while another computer was on screen, is still reported once, and a
// question already notified is not notified again. Kept free of the phone's plugins so it can be tested.

/** What a computer shows right now. */
export interface Observation {
  project: { path: string; name: string } | null
  running: boolean
  /** The running task, if any. */
  runningTaskId: string | null
  prompt: PendingPrompt | null
  /**
   * The project's tasks and conversation: given with a full state (after connecting, a project change, a task's
   * end). Left out for a single event, which can't tell whether a task ended.
   */
  tasks?: TaskRecord[]
  timeline?: TimelineItem[]
}

export interface NotifyContext {
  prefs: AlertPrefs
  /** The computer's notification ids (`Computer.slot`). */
  slot: number
  /** The computer's name, when more than one computer is saved. */
  computer?: string
  /** The waiting notification gets answer buttons (the app stays connected in the background). */
  buttons: boolean
  /** The computer is on screen and the app is open: the app shows it already, so old notifications are only removed. */
  quiet: boolean
}

/** What the notifier remembers of one computer. */
export interface Tracker {
  projectPath: string | null
  runningTaskId: string | null
  /** The prompt last seen (notified or shown in the app). */
  promptId: string | null
  /** The prompt whose waiting notification this side last showed. */
  shown: string | null
  /** Notification button presses being answered: token → prompt id. */
  pressing: Map<string, string>
  /** Counts finished notifications, for their ids. */
  finishedCount: number
}

const samePath = (a: string | null | undefined, b: string | null | undefined): boolean => !!a && !!b && a.toLowerCase() === b.toLowerCase()

export class Notifier {
  private readonly trackers = new Map<string, Tracker>()

  tracker(computerId: string): Tracker {
    let t = this.trackers.get(computerId)
    if (!t) this.trackers.set(computerId, (t = { projectPath: null, runningTaskId: null, promptId: null, shown: null, pressing: new Map(), finishedCount: 0 }))
    return t
  }

  /** The notifications to show or remove after `computerId` was seen in state `o`. */
  observe(computerId: string, o: Observation, ctx: NotifyContext): AlertAction[] {
    const t = this.tracker(computerId)
    const waitingId = alertIds(ctx.slot).waiting
    const out: AlertAction[] = []
    const visible = (actions: AlertAction[]): AlertAction[] => (ctx.quiet ? actions.filter((a) => a.kind === 'cancel') : actions)
    // One writer for the waiting notification: a press being answered owns it (see waitingActions).
    const own = (actions: AlertAction[], promptId: string | null): AlertAction[] => {
      const r = waitingActions(actions, { promptId, shown: t.shown, pressing: new Set(t.pressing.values()) }, waitingId)
      t.shown = r.shown
      return r.actions
    }
    const base = { prefs: ctx.prefs, projectName: o.project?.name ?? 'your project', timeline: o.timeline ?? [], slot: ctx.slot, computer: ctx.computer }

    const promptId = o.prompt?.id ?? null
    if (promptId !== t.promptId) {
      const answerFrom = ctx.buttons && o.project ? { computerId, projectPath: o.project.path } : undefined
      const actions = alertFor({ type: 'prompt', projectPath: o.project?.path ?? '', prompt: o.prompt }, { ...base, finishedCount: t.finishedCount, answerFrom })
      out.push(...own(visible(actions), promptId))
      t.promptId = promptId
    }

    if (o.tasks) {
      if (t.runningTaskId && t.runningTaskId !== o.runningTaskId) {
        const ended = samePath(t.projectPath, o.project?.path) ? o.tasks.find((x) => x.id === t.runningTaskId && x.outcome !== 'running') : undefined
        if (ended && o.project) {
          const actions = own(visible(alertFor({ type: 'task-end', projectPath: o.project.path, task: ended }, { ...base, finishedCount: t.finishedCount })), null)
          t.finishedCount += actions.filter((a) => a.kind === 'show' && a.channel === 'finished').length
          out.push(...actions)
        }
      }
      t.runningTaskId = o.runningTaskId
    } else if (o.runningTaskId) {
      t.runningTaskId = o.runningTaskId
    }
    t.projectPath = o.project?.path ?? null
    return out
  }

  /** A notification button press for `computerId` is being answered (until pressEnd). */
  pressStart(computerId: string, token: string, promptId: string): void {
    this.tracker(computerId).pressing.set(token, promptId)
  }

  pressEnd(computerId: string, token: string): void {
    this.trackers.get(computerId)?.pressing.delete(token)
  }

  /** A forgotten computer: forget what was seen and remove all its notifications. */
  forget(computerId: string, slot: number): AlertAction[] {
    this.trackers.delete(computerId)
    const ids = alertIds(slot)
    return [ids.waiting, ...ids.finished].map((id) => ({ kind: 'cancel', id }) as const)
  }
}
