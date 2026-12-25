// What the Workflows window offers for a run, worked out from its files alone. Pure, so the window and its tests share it,
// and so that no button is shown that `answerRequest` (run.ts) would refuse.
import { nextStep, type RunState, type Workflow } from './run'
import type { Shown, StepStateV } from './window'

export type RunGroup = 'running' | 'waiting' | 'finished'

/** The group of the Runs page a run is listed in. */
export function groupOf(shown: Shown): RunGroup {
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

/** The step whose `unsure` counts: the one the run is at. */
export function unsureStep(w: Workflow, s: RunState): StepStateV | null {
  const at = (s.steps as Record<string, StepStateV>)[s.step]
  if (at?.unsure) return at
  const here = nextStep(w, s)
  const next = here ? (s.steps as Record<string, StepStateV>)[here.id] : null
  return next?.unsure ? next : null
}

/** The buttons of a run. `alive`: a runner works on it now. */
export function offersOf(w: Workflow, s: RunState | null, alive: boolean): Offers {
  const none: Offers = { start: false, pause: false, resume: false, stop: false, close: false, closeAnyway: false, answer: false, busy: false }
  if (!s) return { ...none, start: !alive, close: true }
  if (s.status === 'closed') return none
  const over = s.status === 'done'
  const busy = alive && s.wanted !== null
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
    pause: alive && s.wanted === null && (s.status === 'checking' || s.status === 'working'),
    resume: !over && started && (alive ? s.wanted === 'pause' : s.status !== 'waiting-for-you'),
    stop: !over && !busy && (alive || stoppable || !!unsure),
    close: !(busy && s.wanted === 'close'),
    closeAnyway: !alive && s.status === 'failed' && (unsure?.unsure?.after === 'close' || s.after === 'closed'),
    answer,
    busy
  }
}
