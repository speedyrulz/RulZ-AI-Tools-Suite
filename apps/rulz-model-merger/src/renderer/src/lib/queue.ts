// Pure helpers for the Queue page and the "Add to queue" buttons (no React, no IPC).
import type { GridRequest } from '@shared/grid'
import { QUEUE_MAX_ENTRIES, queueEntryEnded, type QueueEntry, type QueueKind, type QueueState, type QueueStatus } from '@shared/queue'
import { entrySummary, mergeRecipeSummary } from './history'
import { recipeSummary as loraRecipeSummary } from './loraMerge'
import { combineRecipeSummary } from './combine'
import { extractRecipeSummary } from './extract'
import { quantRecipeSummary } from './quant'
import type { StatusTone } from '../components/ui'

export const QUEUE_STATUS: Record<QueueStatus, { label: string; tone: StatusTone; busy: boolean }> = {
  waiting: { label: 'Waiting', tone: 'idle', busy: false },
  checking: { label: 'Checking', tone: 'warn', busy: true },
  running: { label: 'Running', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false },
  interrupted: { label: 'Interrupted', tone: 'warn', busy: false }
}

export const QUEUE_KIND_LABEL: Record<QueueKind | 'invalid', string> = {
  merge: 'Merge',
  loraMerge: 'LoRA merge',
  extract: 'Extract',
  combine: 'Combine',
  quantize: 'Quantize',
  quantMix: 'Mix build',
  grid: 'Sweep',
  invalid: 'Unknown'
}

export const QUEUE_EMPTY_TEXT =
  'Nothing is queued. Press Add to queue next to the start button on the Merge, LoRA merge, Quantize or Sweep page, then come back and press Start queue. The queue does not start by itself when the app opens.'

/** How many jobs wait to be run (shown beside the Queue page's icon). */
export function queueWaitingCount(s: Pick<QueueState, 'entries'> | null): number {
  return s ? s.entries.filter((e) => e.status === 'waiting' || e.status === 'checking').length : 0
}

/** The label of the Queue item in the navigation: the count is in the words too, not only in the badge. */
export function queueNavLabel(waiting: number): string {
  return waiting > 0 ? `Queue, ${waiting} ${waiting === 1 ? 'job' : 'jobs'} waiting` : 'Queue'
}

/** Why a job cannot be added now (the file is locked, or the queue is full), or null. */
export function queueAddBlock(s: Pick<QueueState, 'entries' | 'locked'> | null): string | null {
  if (!s) return null
  if (s.locked) return s.locked
  if (s.entries.length >= QUEUE_MAX_ENTRIES) return `The queue is full (${QUEUE_MAX_ENTRIES} jobs). Clear finished jobs or remove some first.`
  return null
}

/** What the queue is doing, in one sentence. */
export function queueStateText(s: QueueState): string {
  if (s.locked) return s.locked
  if (s.running) {
    if (s.pausing) return 'Pausing: the queue stops after the job that is going now.'
    return s.waiting ?? 'The queue is running.'
  }
  const waiting = queueWaitingCount(s)
  if (s.pauseReason) return s.pauseReason
  return waiting > 0 ? 'The queue is stopped. Press Start queue to run the waiting jobs.' : 'The queue is stopped.'
}

/** What a queued job does, in the words of the pages and of History. Never throws. */
export function queueEntrySummary(e: QueueEntry): string {
  try {
    switch (e.kind) {
      case 'merge':
        return mergeRecipeSummary(e.recipe)
      case 'loraMerge':
        return loraRecipeSummary(e.recipe)
      case 'extract':
        return extractRecipeSummary(e.recipe)
      case 'combine':
        return combineRecipeSummary(e.recipe)
      case 'quantize':
        return quantRecipeSummary(e.recipe)
      case 'quantMix':
        return `A saved mix of a measured report, saved as ${e.recipe.outputName}`
      case 'grid':
        return entrySummary({ kind: 'grid', job: { request: e.recipe as GridRequest } as never })
      default:
        return 'This entry could not be read.'
    }
  } catch {
    return ''
  }
}

/** Position of an entry among the ones still to do (1 for the next), or null for an ended one. */
export function queuePosition(entries: QueueEntry[], id: string): number | null {
  let n = 0
  for (const e of entries) {
    if (queueEntryEnded(e.status)) {
      if (e.id === id) return null
      continue
    }
    n++
    if (e.id === id) return n
  }
  return null
}

/** Whether Try again applies. */
export function canRetry(e: QueueEntry): boolean {
  return queueEntryEnded(e.status) && (e.kind !== 'invalid' || e.rawKind !== null)
}

/** The progress of a job as a share 0..1 and a short text, from what the job stores hold; null when there is none to show. */
export function progressText(p: { done: number; total: number } | { value: number; max: number } | null | undefined): { fraction: number; text: string } | null {
  if (!p) return null
  const done = 'done' in p ? p.done : p.value
  const total = 'total' in p ? p.total : p.max
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0) return null
  const fraction = Math.min(1, Math.max(0, done / total))
  return { fraction, text: `${Math.round(fraction * 100)}%` }
}
