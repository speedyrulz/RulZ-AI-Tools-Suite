// What the phone shows for the computer's task queue, kept apart from the screens so it can be tested.
import { CLOUD_NOTE, RENTAL_NOTE } from '@shared/modes'
import type { ModelInfo, QueueItem, QueueState } from '@shared/types'

/** The computer's limits (it checks them too, for every caller). */
export const QUEUE_MAX_ITEMS = 30
export const QUEUE_MAX_TEXT = 4000

/** A request that has not started yet: it can be moved and removed. */
export const queueWaiting = (i: QueueItem): boolean => i.status === 'waiting' || i.status === 'paused-here'
/** A request that is over: done, stopped or failed. */
export const queueFinished = (i: QueueItem): boolean => i.status === 'done' || i.status === 'stopped' || i.status === 'failed'

export const QUEUE_STATUS_LABEL: Record<QueueItem['status'], string> = {
  waiting: 'Waiting',
  'paused-here': 'Not started: the queue paused here',
  running: 'Running now',
  done: 'Done',
  stopped: 'Stopped',
  failed: 'Failed'
}

/** One line for the bar above the message box: "Running · 1 of 3 done", "Paused", "2 waiting", "Finished". */
export function queueSummary(q: QueueState): string {
  const done = q.items.filter((i) => i.status === 'done').length
  const waiting = q.items.filter(queueWaiting).length
  if (q.state === 'running') return q.pausing ? 'Pausing after this task' : `Running · ${done} of ${q.items.length} done`
  if (q.state === 'paused') return 'Paused'
  return waiting ? `${waiting} waiting` : 'Finished'
}

/** Why a request can't be added, checked on the phone before sending (null: it can). */
export function queueAddProblem(text: string, q: QueueState | null): string | null {
  const t = text.trim()
  if (!t) return 'Type a request to add to the queue.'
  if (t.length > QUEUE_MAX_TEXT) return `A request in the queue can be at most ${QUEUE_MAX_TEXT.toLocaleString('en-US')} characters.`
  if (q && q.items.length >= QUEUE_MAX_ITEMS) return `The queue holds at most ${QUEUE_MAX_ITEMS} requests. Clear the finished ones or remove some first.`
  return null
}

/** Which buttons the queue sheet shows. Start needs a waiting request and no task running (the computer says the same). */
export function queueControls(q: QueueState, taskRunning: boolean): { start: boolean; startDisabled: boolean; pause: boolean; stop: boolean; clear: boolean } {
  const running = q.state === 'running'
  return {
    start: !running && q.items.some(queueWaiting),
    startDisabled: taskRunning,
    pause: running && !q.pausing,
    stop: running,
    clear: !running && q.items.some(queueFinished)
  }
}

/**
 * The warning to show before starting the queue with a model off the computer (a rented computer or OpenRouter), or null for
 * a model on the computer. The yes then goes with queue:start; without it the computer refuses.
 */
export function queueOffMachineWarning(model: Pick<ModelInfo, 'rental' | 'cloud'> | undefined): string | null {
  if (model?.cloud) return `${CLOUD_NOTE} The queue sends every waiting request there, one after another.`
  if (model?.rental) return `${RENTAL_NOTE} The queue sends every waiting request there, one after another.`
  return null
}
