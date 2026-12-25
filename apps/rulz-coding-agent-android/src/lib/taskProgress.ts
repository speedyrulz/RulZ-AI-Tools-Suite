import type { PlanItem, TaskRecord } from '@shared/types'

// How far the running task is: how long it runs, how many steps it took, and its checklist. The chat's status line and
// the ongoing notification show the same, from the computer on screen and from the watched ones (watchers.ts).

// ---------- When it started, by this phone's clock ----------

/** Of this many task starts seen live, the one that arrived soonest counts: a late message must not look like a slow clock. */
const KEPT_STARTS = 3
/** With only the computer's own time to go by, a task that seems to run longer than this says more about the clocks. */
const MAX_BELIEVED_MS = 24 * 60 * 60_000

/**
 * A task's start is stamped by the computer's clock, which can differ from the phone's. A task seen starting tells by
 * how much, and that holds for every later look at that computer (also from its whole state after a reconnect).
 */
export class TaskClocks {
  /** Phone's time minus computer's time, as each task start seen live showed it, by computer id. */
  private readonly offsets = new Map<string, number[]>()

  /** A task started just now (its message arrived live). */
  started(computerId: string | undefined, startedAt: number, now = Date.now()): void {
    if (Number.isFinite(startedAt)) this.add(computerId, now - startedAt)
  }

  /**
   * When a running task started, by the phone's clock; never in the future. Null when that can't be told: the clocks
   * were never compared, and by the computer's own time it would have run for days.
   */
  startOf(computerId: string | undefined, startedAt: number, now = Date.now()): number | null {
    if (!Number.isFinite(startedAt)) return null
    const known = this.offsets.get(computerId ?? '')
    const start = startedAt + (known ? Math.min(...known) : 0)
    if (start > now) {
      // The computer's clock is ahead by at least this much. Kept, so the time counts on from here instead of standing still.
      this.add(computerId, now - startedAt)
      return now
    }
    return !known && now - start > MAX_BELIEVED_MS ? null : start
  }

  private add(computerId: string | undefined, offset: number): void {
    const id = computerId ?? ''
    this.offsets.set(id, [...(this.offsets.get(id) ?? []), offset].slice(-KEPT_STARTS))
  }
}

/** One for the whole app: a computer keeps its clock whether it is on screen or watched. */
export const taskClocks = new TaskClocks()

/** "4:12", "1:04:12". */
export function elapsedText(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  const two = (n: number): string => String(n).padStart(2, '0')
  const h = Math.floor(s / 3600)
  const m = Math.floor(s / 60) % 60
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`
}

/**
 * Calls `tick` as each second of the time since `start` is full, only while the page is visible (and at once when it
 * becomes visible again). Returns what stops it.
 */
export function everySecond(doc: Pick<Document, 'visibilityState' | 'addEventListener' | 'removeEventListener'>, start: number, tick: () => void): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null
  const stop = (): void => {
    if (timer) clearTimeout(timer)
    timer = null
  }
  const arm = (): void => {
    stop()
    if (doc.visibilityState !== 'visible') return
    const into = Math.max(0, Date.now() - start) % 1000
    timer = setTimeout(() => {
      tick()
      arm()
    }, 1000 - into)
  }
  const onVisible = (): void => {
    if (doc.visibilityState === 'visible') tick()
    arm()
  }
  doc.addEventListener('visibilitychange', onVisible)
  arm()
  return () => {
    stop()
    doc.removeEventListener('visibilitychange', onVisible)
  }
}

// ---------- Steps and the checklist ----------

/** Steps by their id: a step comes again with every change of its status. */
export const countSteps = (task: Pick<TaskRecord, 'steps'>): number => new Set(task.steps.map((s) => s.id)).size

/** "1 step", "12 steps"; nothing before the first one. */
export const stepsText = (n: number): string => (n > 0 ? `${n.toLocaleString('en-US')} ${n === 1 ? 'step' : 'steps'}` : '')

export interface PlanCount {
  done: number
  total: number
}

/** The agent's checklist in numbers; null when it keeps none. */
export function planCount(plan: PlanItem[] | undefined): PlanCount | null {
  if (!Array.isArray(plan) || !plan.length) return null
  return { done: plan.filter((i) => i.status === 'done').length, total: plan.length }
}

/** The running task, for the ongoing notification (its timer, bar and Stop button). */
export interface RunningWork {
  taskId: string
  projectPath: string
  /** By the phone's clock; null when not known. */
  startedAt: number | null
  steps: number
  plan: PlanCount | null
  /** The notification gets a Stop button. */
  canStop: boolean
}
