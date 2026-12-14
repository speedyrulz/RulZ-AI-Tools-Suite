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
  /** Tasks seen running since the last full state (a task can start and end before the full state arrives). */
  seenRunning?: string[]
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
  /** Tasks known to be running and not reported as ended yet. */
  running: Set<string>
  /** The prompt last seen (notified, or shown in the app). */
  promptId: string | null
  /** The prompt whose waiting notification was last posted (null: none since). */
  notified: string | null
  /** The waiting notification posted for `notified`: if posting it fails, it doesn't count (see postFailed). */
  notifiedShow: AlertAction | null
  /** The prompt whose waiting notification this side last showed (waitingActions' bookkeeping). */
  shown: string | null
  /** Notification button presses being answered: token → prompt id. */
  pressing: Map<string, string>
  /** Counts finished notifications, for their ids. */
  finishedCount: number
  /** Not observed yet since the app started: a waiting notification left from before may still show. */
  fresh: boolean
  /** A press ended without a known result: the next state decides the waiting notification again. */
  recheck: boolean
}

const samePath = (a: string | null | undefined, b: string | null | undefined): boolean => !!a && !!b && a.toLowerCase() === b.toLowerCase()

/**
 * A cancel of the waiting notification must never follow a show of it in the same batch (it would remove the
 * question just posted): such cancels are dropped, and so is a second cancel of it.
 */
export function orderWaiting(actions: AlertAction[], waitingId: number): AlertAction[] {
  let shown = false
  let cancelled = false
  return actions.filter((a) => {
    if (a.id !== waitingId) return true
    if (a.kind === 'show') {
      shown = true
      return true
    }
    if (shown || cancelled) return false
    cancelled = true
    return true
  })
}

export class Notifier {
  private readonly trackers = new Map<string, Tracker>()

  tracker(computerId: string): Tracker {
    let t = this.trackers.get(computerId)
    if (!t) {
      t = { projectPath: null, running: new Set(), promptId: null, notified: null, notifiedShow: null, shown: null, pressing: new Map(), finishedCount: 0, fresh: true, recheck: false }
      this.trackers.set(computerId, t)
    }
    return t
  }

  /** The notifications to show or remove after `computerId` was seen in state `o`. */
  observe(computerId: string, o: Observation, ctx: NotifyContext): AlertAction[] {
    const t = this.tracker(computerId)
    const waitingId = alertIds(ctx.slot).waiting
    const visible = (actions: AlertAction[]): AlertAction[] => (ctx.quiet ? actions.filter((a) => a.kind === 'cancel') : actions)
    // One writer for the waiting notification: a press being answered owns it (see waitingActions).
    const own = (actions: AlertAction[], promptId: string | null): AlertAction[] => {
      const r = waitingActions(actions, { promptId, shown: t.shown, pressing: new Set(t.pressing.values()) }, waitingId)
      t.shown = r.shown
      return r.actions
    }
    const base = { prefs: ctx.prefs, projectName: o.project?.name ?? 'your project', timeline: o.timeline ?? [], slot: ctx.slot, computer: ctx.computer }
    const promptId = o.prompt?.id ?? null
    const out: AlertAction[] = []

    // Ended tasks first, so a question asked after them is the last word on the waiting notification.
    for (const id of o.seenRunning ?? []) t.running.add(id)
    if (o.runningTaskId) t.running.add(o.runningTaskId)
    if (o.tasks) {
      const tasks = o.tasks
      // Not seen before (a late observer, or after no project was open): the tasks seen running belong to this project.
      const sameProject = t.projectPath === null ? !!o.project : samePath(t.projectPath, o.project?.path)
      for (const id of [...t.running]) {
        if (id === o.runningTaskId) continue
        const task = sameProject ? tasks.find((x) => x.id === id) : undefined
        // Still running, or newer than this state (seen starting after it was read): the next full state tells.
        if (sameProject && (!task || task.outcome === 'running')) continue
        t.running.delete(id)
        const ended = o.project ? task : undefined
        if (!ended || !o.project) continue
        // A question waiting now outlives the task that ended: its notification stays.
        const endActions = alertFor({ type: 'task-end', projectPath: o.project.path, task: ended }, { ...base, finishedCount: t.finishedCount }).filter(
          (a) => !(promptId !== null && a.kind === 'cancel' && a.id === waitingId)
        )
        const actions = own(visible(endActions), null)
        t.finishedCount += actions.filter((a) => a.kind === 'show' && a.channel === 'finished').length
        out.push(...actions)
      }
    }

    // The question: when it changed, when it was only seen on screen and the screen shows another computer now
    // (or the app went to the background), and after a press whose result isn't known.
    const unnotified = promptId !== null && !ctx.quiet && t.notified !== promptId
    if (promptId !== t.promptId || unnotified || t.recheck) {
      const answerFrom = ctx.buttons && o.project ? { computerId, projectPath: o.project.path } : undefined
      const alert = visible(alertFor({ type: 'prompt', projectPath: o.project?.path ?? '', prompt: o.prompt }, { ...base, finishedCount: t.finishedCount, answerFrom }))
      // A new question that gets no notification (on screen, or waiting notifications turned off): a waiting
      // notification still up (an older question, or one left from before the app started) is about another
      // question, so it goes.
      const posts = alert.some((a) => a.kind === 'show' && a.id === waitingId)
      if (promptId !== null && !posts && t.notified !== promptId && (promptId !== t.promptId || t.fresh || t.recheck)) {
        alert.push({ kind: 'cancel', id: waitingId })
      }
      const actions = own(alert, promptId)
      out.push(...actions)
      const posted = actions.find((a) => a.kind === 'show' && a.id === waitingId)
      if (posted) {
        t.notified = promptId
        t.notifiedShow = posted
      }
      // Gone only once its notification went too: a press being answered keeps it (and says how it went there).
      else if (t.shown === null) {
        t.notified = null
        t.notifiedShow = null
      }
      t.promptId = promptId
      t.recheck = false
    } else if (t.fresh && promptId === null) {
      // The app started: a waiting notification may have outlived the app's last run.
      out.push(...own([{ kind: 'cancel', id: waitingId }], null))
    }
    t.fresh = false
    t.projectPath = o.project?.path ?? null
    return orderWaiting(out, waitingId)
  }

  /**
   * Tasks a computer's watcher saw running but couldn't report yet (it stopped while waiting for the full state,
   * e.g. the owner chose that computer): the next full state of `computerId`, from whichever side, reports their end.
   */
  carry(computerId: string, taskIds: string[]): void {
    const t = this.tracker(computerId)
    for (const id of taskIds) t.running.add(id)
  }

  /**
   * Posting `action` failed (no permission to show notifications, say): if it is the computer's latest waiting
   * notification, it doesn't count as notified, so the next observation posts it again.
   * `availabilityChanged`: notifications became possible again while the post was on its way (the look taken
   * then still counted it as posted). Returns whether the computer should be looked at once more now; never
   * for an older post, so a failing post can't loop.
   */
  postFailed(computerId: string, action: AlertAction, availabilityChanged = false): boolean {
    const t = this.trackers.get(computerId)
    if (!t || t.notifiedShow !== action) return false
    t.notified = null
    t.notifiedShow = null
    t.shown = null
    return availabilityChanged
  }

  /** A notification button press for `computerId` is being answered (until pressEnd). */
  pressStart(computerId: string, token: string, promptId: string): void {
    this.tracker(computerId).pressing.set(token, promptId)
  }

  /** `settled`: the answer surely went through; otherwise the next state decides the waiting notification again. */
  pressEnd(computerId: string, token: string, settled = true): void {
    const t = this.trackers.get(computerId)
    if (!t) return
    t.pressing.delete(token)
    if (!settled) t.recheck = true
  }

  /** A forgotten computer: forget what was seen and remove all its notifications. */
  forget(computerId: string, slot: number): AlertAction[] {
    this.trackers.delete(computerId)
    const ids = alertIds(slot)
    return [ids.waiting, ...ids.finished].map((id) => ({ kind: 'cancel', id }) as const)
  }
}
