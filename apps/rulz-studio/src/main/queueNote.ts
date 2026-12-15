// The job note for a render queue that ran empty (docs/job-notes-contract.md): one note, not one per picture.
import { jobKey, type JobNote } from './rulzEvents'
import type { QueueDone } from './scheduler'

/** The note for a queue that ran empty, or null when only cancelled jobs ended (nothing to say). Failed only when
 *  nothing was done. The title is fixed: a prompt or a recipe name never goes in a note. */
export function queueNote(r: QueueDone): JobNote | null {
  if (r.done + r.failed <= 0) return null
  return {
    app: 'rulz-studio',
    result: r.done > 0 ? 'done' : 'failed',
    title: 'Render queue',
    key: jobKey('rulz-studio', r.firstId, r.lastId, r.endedAt),
    where: 'pc',
    at: r.endedAt,
    seconds: Math.max(0, (r.endedAt - r.startedAt) / 1000),
    done: r.done,
    failed: r.failed
  }
}
