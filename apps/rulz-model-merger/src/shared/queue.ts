// The job queue (0.25.0): jobs added with "Add to queue" run one after another, unattended, through the same service
// methods as the start buttons. Shared by the main process and the renderer.
import type { CombineRecipe } from './combine'
import type { ExtractRecipe } from './extract'
import type { GridRequest } from './grid'
import type { LoraMergeRecipe } from './loraMerge'
import type { MergeRecipe } from './merge'
import type { QuantMixBuildRequest, QuickQuantRecipe } from './quant'

export const QUEUE_KINDS = ['merge', 'loraMerge', 'extract', 'combine', 'quantize', 'quantMix', 'grid'] as const
export type QueueKind = (typeof QUEUE_KINDS)[number]

/** Most entries the queue holds (ended ones count until they are cleared). */
export const QUEUE_MAX_ENTRIES = 100
/** The queue file's format version. 2: the WSL settings of a job became the Windows folders (QueuePlace). */
export const QUEUE_VERSION = 2

/** waiting: not started yet. checking: claimed by the loop, being checked. running: its job runs in a service. interrupted:
 *  the app closed while it was checking or running. */
export type QueueStatus = 'waiting' | 'checking' | 'running' | 'done' | 'error' | 'cancelled' | 'interrupted'

/** Jobs that go to a ComfyUI server (merge, sweep) remember which one. */
export type QueueTarget = { mode: 'own' } | { mode: 'url'; url: string }

/** The Windows folders the job was added under (ComfyUI folder, models folder). */
export interface QueuePlace {
  comfyDir: string
  modelsDir: string
}

export interface QueueEntryBase {
  id: string
  title: string
  addedAt: number
  /** Server jobs only (merge, sweep); null for the others. */
  target: QueueTarget | null
  /** Jobs that use files on this PC (the ComfyUI and models folders); null for a sweep and for a merge on a server by URL.
   *  The field keeps its old name `wsl` in queue.json for this release. */
  wsl: QueuePlace | null
  /** What the recipe only refers to, when that can change (a workflow file's text, a saved mix): null otherwise. */
  stamp: string | null
  status: QueueStatus
  /** The id the service gave the job once it started. */
  jobId: string | null
  error: string | null
  /** Something to know about a job that went on (memory was tight when it started, cells of a sweep failed). */
  note: string | null
  startedAt: number | null
  finishedAt: number | null
}

export type QueueEntry = QueueEntryBase &
  (
    | { kind: 'merge'; recipe: MergeRecipe }
    | { kind: 'loraMerge'; recipe: LoraMergeRecipe }
    | { kind: 'extract'; recipe: ExtractRecipe }
    | { kind: 'combine'; recipe: CombineRecipe }
    | { kind: 'quantize'; recipe: QuickQuantRecipe }
    | { kind: 'quantMix'; recipe: QuantMixBuildRequest }
    | { kind: 'grid'; recipe: GridRequest }
    /** An entry of the file that could not be read as a job (an unknown kind or a recipe of the wrong shape). It is kept as an
     *  error and never run; Try again reads it once more. `rawKind` is the kind the file named, when it was one we know. */
    | { kind: 'invalid'; rawKind: QueueKind | null; recipe: unknown }
  )

/** What the renderer sends to add a job: the same recipe the page's start button sends. */
export type QueueAddRequest =
  | { kind: 'merge'; recipe: MergeRecipe }
  | { kind: 'loraMerge'; recipe: LoraMergeRecipe }
  | { kind: 'extract'; recipe: ExtractRecipe }
  | { kind: 'combine'; recipe: CombineRecipe }
  | { kind: 'quantize'; recipe: QuickQuantRecipe }
  | { kind: 'quantMix'; recipe: QuantMixBuildRequest }
  | { kind: 'grid'; recipe: GridRequest }

export interface QueueState {
  /** Goes up with every change, so the page can tell an answer that was overtaken by a newer event. Not saved. */
  rev: number
  /** The loop is going: it starts the next waiting job when the last one ends. Never true after a restart. */
  running: boolean
  /** "Pause after this job" was pressed: the job going now ends normally, then the queue stops. */
  pausing: boolean
  /** Why the queue is stopped, when it is not just idle ("The queue does not start by itself after a restart."). */
  pauseReason: string | null
  stopOnFailure: boolean
  entries: QueueEntry[]
  /** What the loop waits for right now ("Waiting for a merge to finish."), or null. Not saved. */
  waiting: string | null
  /** A message about the queue file at load (a damaged file was set aside). Not saved. */
  notice: string | null
  /** The last save failed: the queue goes on in memory, but the next job does not start until a save works. Not saved. */
  saveError: string | null
  /** Why jobs cannot be added or changed (the file was saved by a newer version of the app), or null. Not saved. */
  locked: string | null
}

/** queue.json */
export interface QueueFile {
  version: number
  stopOnFailure: boolean
  entries: unknown[]
}

export function emptyQueueState(): QueueState {
  return { rev: 0, running: false, pausing: false, pauseReason: null, stopOnFailure: true, entries: [], waiting: null, notice: null, saveError: null, locked: null }
}

export function isQueueKind(v: unknown): v is QueueKind {
  return typeof v === 'string' && (QUEUE_KINDS as readonly string[]).includes(v)
}

/** Statuses the loop has not finished with: such an entry cannot be moved or removed. */
export function queueEntryIsBusy(status: QueueStatus): boolean {
  return status === 'checking' || status === 'running'
}

/** Statuses of an entry that is over (Try again and Clear finished apply to these). */
export function queueEntryEnded(status: QueueStatus): boolean {
  return status === 'done' || status === 'error' || status === 'cancelled' || status === 'interrupted'
}

export const QUEUE_RESTART_REASON = 'The queue does not start by itself after a restart.'
export const QUEUE_INTERRUPTED_TEXT = 'The app closed while this job ran.'
