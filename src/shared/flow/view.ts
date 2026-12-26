// What the Workflows window offers for a run, worked out from its files alone. Pure, so the window and its tests share it,
// and so that no button is shown that `answerRequest` (run.ts) would refuse.
import { endOf } from './approval'
import { costOf, exists, gone, openNote, perDay, type LastLook, type RentalNote } from './rentals'
import { nextStep, type RunState, type Workflow } from './run'
import type { RentalQuestion, RentalView, RowMachine, Shown, StepStateV } from './window'

export type RunGroup = 'running' | 'waiting' | 'finished'

/** The group of the Runs page a run is listed in. One that is over but left something about a rented machine waits for the user. */
export function groupOf(shown: Shown, machine?: RowMachine): RunGroup {
  const group = groupOfShown(shown)
  return machine && machine !== 'ending' && machine !== 'closed-left' && group === 'finished' ? 'waiting' : group
}

function groupOfShown(shown: Shown): RunGroup {
  switch (shown) {
    case 'checking':
    case 'working':
      return 'running'
    case 'waiting-for-you':
    case 'paused':
    case 'interrupted':
    case 'failed':
      return 'waiting'
    case 'stopped':
    case 'done':
    case 'closed':
      return 'finished'
  }
}

export interface Offers {
  /** Made but never begun: a start that was refused, or one its first check failed. */
  start: boolean
  pause: boolean
  resume: boolean
  stop: boolean
  close: boolean
  /** Only after a plain close that could not end everything for certain, a rented machine among it. */
  closeAnyway: boolean
  /** The current step waits for the user: Review, Captions, or a dataset check that said `look` or `stop`. */
  answer: boolean
  /** A pause is asked for and not reached yet, or a stop or close: the buttons wait. */
  busy: boolean
}

/**
 * When a machine was deleted, or null. `settledAt` is the first time it was known to be stopped **or** gone, and `at` the time of
 * the file that says it is gone. Only when both say the same is it the time of the deletion: a machine may have been stopped
 * days before, and a file may be written again, or be read for the first time, long after.
 */
const SAME_MS = 10 * 60_000
const deletedAt = (n: RentalNote): number | null =>
  n.rental.state === 'deleted' && !n.vanished && n.settledAt !== null && Math.abs(n.settledAt - n.at) <= SAME_MS ? n.at : null

/**
 * A closed run whose machines are all deleted, as far as is known, while vast.ai still listed one at the last look. After Close
 * anyway (`error`) the user knows. After a plain close nobody was told, so it is said for a day; but nothing looks at vast.ai for
 * a closed run any more, and its list may only have been late, so it is not said for ever.
 */
export const leftOfClosed = (error: string | null, look: LastLook, now: number): 'left' | 'closed-left' => (error !== null || now - look.at > 86_400_000 ? 'closed-left' : 'left')

/** One rented machine as the window is given it. */
export function rentalView(n: RentalNote, now: number): RentalView {
  const r = n.rental
  const cost = costOf(n, now)
  return {
    key: r.key, step: n.step, label: r.label, state: r.state, instance: r.instance, gpu: r.gpu, pricePerHour: n.price, diskPerDay: r.diskPerDay,
    perDay: perDay(r, n.price), spent: cost?.spent ?? null, worst: cost && cost.spent + cost.committed, startedAt: r.startedAt, timerEndsAt: r.timerEndsAt,
    endedAt: n.settledAt, deletedAt: deletedAt(n), held: r.held === true, vanished: n.vanished === true
  }
}

/** What only the user can decide about the machines, while nobody works on the workflow. */
export function rentalQuestions(w: Workflow, notes: RentalNote[]): RentalQuestion[] {
  return notes.flatMap((n): RentalQuestion[] => {
    const r = n.rental
    if (gone(r)) return []
    const what = { key: r.key, label: r.label, instance: r.instance, gpu: r.gpu, perDay: perDay(r, n.price), missing: n.missing ?? null, missingCount: n.missingCount ?? null }
    const again: RentalQuestion[] = openNote(n) || endOf(w, n.step) === 'delete' ? [{ ask: 'end', ...what }] : []
    return [...again, { ask: exists(r) ? 'delete-anyway' : 'dismiss', ...what }]
  })
}

/** The step whose `unsure` counts: the one the run is at. */
export function unsureStep(w: Workflow, s: RunState): StepStateV | null {
  const at = (s.steps as Record<string, StepStateV>)[s.step]
  if (at?.unsure) return at
  const here = nextStep(w, s)
  const next = here ? (s.steps as Record<string, StepStateV>)[here.id] : null
  return next?.unsure ? next : null
}

/** The buttons of a run. `alive`: a runner works on it now. `lost`: what it was doing cannot be read, so it can only be ended. */
export function offersOf(w: Workflow, s: RunState | null, alive: boolean, lost = false): Offers {
  const none: Offers = { start: false, pause: false, resume: false, stop: false, close: false, closeAnyway: false, answer: false, busy: false }
  if (lost) return { ...none, stop: !alive, close: true, busy: alive }
  if (!s) return { ...none, start: !alive, close: true }
  if (s.status === 'closed') return none
  const over = s.status === 'done'
  // (`after`: it only ends its rented machines now, and comes to rest after that)
  const ending = alive && s.after !== undefined
  const busy = alive && (s.wanted !== null || ending)
  const here = nextStep(w, s)
  const at = here ? s.steps[here.id] : null
  const answer =
    !over && !alive && !!here && !!at &&
    (at.state === 'waiting-for-you' || (here.type === 'job' && at.state === 'failed' && at.verdict?.verdict === 'stop'))
  const unsure = unsureStep(w, s)
  const started = Object.values(s.steps).some((x) => x.attempt > 0)
  const stoppable = ['checking', 'working', 'paused', 'waiting-for-you'].includes(s.status)
  return {
    start: !over && !alive && !started,
    pause: alive && !busy && (s.status === 'checking' || s.status === 'working'),
    resume: !over && started && (alive ? s.wanted === 'pause' : s.status !== 'waiting-for-you'),
    stop: !over && !busy && (alive || stoppable || !!unsure),
    close: !(busy && (s.wanted === 'close' || s.after === 'closed')),
    closeAnyway: !alive && s.status === 'failed' && (unsure?.unsure?.after === 'close' || s.after === 'closed'),
    answer,
    busy
  }
}
