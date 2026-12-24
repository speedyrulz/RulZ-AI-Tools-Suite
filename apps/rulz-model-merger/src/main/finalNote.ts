// The job note for a merge, LoRA merge, extracted LoRA, merge of fine-tunes, quantize, measuring or verify run or sweep that reached a final status
// (docs/job-notes-contract.md). jobNoteFor() is the decision; finalNoter() adds "only the first final state".
import type { CombineJob } from '@shared/combine'
import type { ExtractJob } from '@shared/extract'
import type { GridJob } from '@shared/grid'
import { resumedAtOf } from '@shared/gridFinish'
import type { LoraMergeJob } from '@shared/loraMerge'
import type { MergeJob } from '@shared/merge'
import type { QuantJob, QuantMeasureJob, QuantVerifyJob } from '@shared/quant'
import { jobKey, postJobNote, type JobNote } from './rulzEvents'

export type FinalEntry =
  | { kind: 'merge'; job: MergeJob }
  | { kind: 'loraMerge'; job: LoraMergeJob }
  | { kind: 'extract'; job: ExtractJob }
  | { kind: 'combine'; job: CombineJob }
  | { kind: 'quantize'; job: QuantJob }
  | { kind: 'quantMeasure'; job: QuantMeasureJob }
  | { kind: 'quantVerify'; job: QuantVerifyJob }
  | { kind: 'grid'; job: GridJob }

const APP = 'model-merger'

/** The name to show: the output name of a merge, bake, LoRA merge, extract, combine or quantize; the model measured or verified;
 *  "Sweep" and the name of model A. Never a
 *  prompt, a workflow path or an error (the writer also cuts any folder from it). */
function titleOf(entry: FinalEntry): string {
  switch (entry.kind) {
    case 'merge':
    case 'loraMerge':
    case 'extract':
    case 'combine':
    case 'quantize':
      return entry.job.recipe.outputName
    case 'quantMeasure':
      return entry.job.request.source
    case 'quantVerify':
      return entry.job.request.target
    case 'grid': {
      const { axis, recipe } = entry.job.request
      // A model file sweep merges nothing, so model A says nothing about it.
      if (axis.kind === 'modelFile') return 'Sweep of model files'
      const file = recipe.a.split(/[\\/]/).pop() ?? ''
      return `Sweep ${file.replace(/\.[^.]+$/, '')}`
    }
  }
}

/** What makes this end this job's end. A sweep can end again (a cancelled one finished later), so its end time counts too. */
function endOf(entry: FinalEntry): Array<string | number> {
  return entry.kind === 'grid' ? [entry.kind, entry.job.id, entry.job.finishedAt ?? 0] : [entry.kind, entry.job.id]
}

/** The note for a job in its final state, or null when it writes none: a cancelled job, a job still going. done is done
 *  and error is failed. Seconds run from createdAt (a sweep whose missing images were made later: from resumedAt) to
 *  finishedAt; where is vast for a measuring run on a rental. */
export function jobNoteFor(entry: FinalEntry): JobNote | null {
  const { job } = entry
  if (job.status !== 'done' && job.status !== 'error') return null
  const finished = typeof job.finishedAt === 'number' && job.finishedAt > 0 ? job.finishedAt : undefined
  const started = (entry.kind === 'grid' && resumedAtOf(entry.job)) || job.createdAt
  const seconds = finished !== undefined && typeof started === 'number' && finished >= started ? (finished - started) / 1000 : undefined
  // Without an end time an old sweep that was only starred would pass for a new one.
  if (entry.kind === 'grid' && finished === undefined) return null
  const cells = entry.kind === 'grid' ? entry.job.cells : null
  return {
    app: APP,
    result: job.status === 'done' ? 'done' : 'failed',
    title: String(titleOf(entry) ?? ''),
    key: jobKey(APP, ...endOf(entry)),
    where: entry.kind === 'quantMeasure' && entry.job.request.target === 'vast' ? 'vast' : 'pc',
    at: finished,
    seconds,
    done: cells?.filter((c) => c.status === 'done').length,
    failed: cells?.filter((c) => c.status === 'error').length
  }
}

const SEEN_MAX = 2000
/** A final state older than this is an edit of an old job (the set below is empty after a restart), not a job end. */
const FRESH_MS = 5 * 60 * 1000

/** A function to call with every entry that reached a final status. It leaves a note for the first final state of each
 *  (kind, id) only (a sweep: of each kind, id and end time), kept in a set: a later edit of a finished job (Move into models, a verify result) writes nothing
 *  more. After an app restart the set is empty, so an entry whose finishedAt is more than 5 minutes old counts as such
 *  an edit and writes nothing either. */
export function finalNoter(
  post: (note: JobNote) => unknown = (n) => postJobNote(n),
  now: () => number = Date.now
): (entry: FinalEntry) => void {
  const seen = new Set<string>()
  return (entry) => {
    try {
      // A running sweep must not use up its end (it has no end time yet, and starring emits the job again).
      if (entry.kind === 'grid' && entry.job.status === 'running') return
      const id = endOf(entry).join(':')
      if (seen.has(id)) return
      if (seen.size >= SEEN_MAX) seen.delete(seen.values().next().value as string)
      seen.add(id)
      const note = jobNoteFor(entry)
      if (!note) return
      if (note.at !== undefined && now() - note.at > FRESH_MS) return
      post(note)
    } catch {
      // a note never touches the job
    }
  }
}
