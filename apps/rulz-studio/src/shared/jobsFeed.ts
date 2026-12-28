// How the window hears about the job list. The list can hold thousands of jobs that have ended, and a rendering queue gives
// a notice several times a second, so a notice carries only what is new. queue.list() still gives the whole list.
import type { Job } from './types'

export interface JobsChange {
  /** The ids of all jobs, in the order of the list; left out when they are the same as in the notice before. */
  ids?: string[]
  /** The jobs that are new or not the same as in the notice before. */
  changed: Job[]
}

export interface JobsFeed {
  /** The notice about this list. Undefined when nothing changed since the last one. */
  (jobs: Job[]): JobsChange | undefined
  /** The window reads the whole list: the next notice names every job. What it reads may be over again before that notice,
   *  which would otherwise see no change since the last one, and the window would go on showing it. */
  restart(): void
}

/** Makes the notices from the full lists the scheduler gives. */
export function createJobsFeed(): JobsFeed {
  let sent = new Map<string, Job | string>()
  let order: string[] | undefined
  const notice = (jobs: Job[]): JobsChange | undefined => {
    const marks = new Map<string, Job | string>()
    const changed: Job[] = []
    for (const job of jobs) {
      // the scheduler hands out one frozen copy of a job that has ended: that object stands for its content
      const mark = Object.isFrozen(job) ? job : JSON.stringify(job)
      if (sent.get(job.id) !== mark) changed.push(job)
      marks.set(job.id, mark)
    }
    const ids = jobs.map((j) => j.id)
    const before = order
    const same = ids.length === before?.length && ids.every((id, i) => id === before[i])
    sent = marks
    order = ids
    if (same && changed.length === 0) return undefined
    return same ? { changed } : { ids, changed }
  }
  const restart = (): void => {
    sent = new Map()
    order = undefined
  }
  return Object.assign(notice, { restart })
}

/** The list after a notice: jobs that did not change stay the same objects. Null when the notice is about a job this list
 *  does not have (nothing was read yet, or a read failed): the whole list has to be read then. */
export function applyJobsChange(jobs: Job[], change: JobsChange): Job[] | null {
  const known = new Map(jobs.map((j) => [j.id, j]))
  if (!change.ids && change.changed.some((j) => !known.has(j.id))) return null
  for (const j of change.changed) known.set(j.id, j)
  const out = (change.ids ?? jobs.map((j) => j.id)).flatMap((id) => known.get(id) ?? [])
  return change.ids && out.length < change.ids.length ? null : out
}

/** The full list that was read, with the notices that came while it was read. Electron delivers an answer and a notice in
 *  either order, so nobody knows which is the newer one. The notice wins: if it was the older one, the newer state is still
 *  on its way in a later notice, while nothing would ever correct a list that is too old. */
export function withNotices(jobs: Job[], came: JobsChange[]): Job[] {
  const known = new Map(jobs.map((j) => [j.id, j]))
  let ids = jobs.map((j) => j.id)
  for (const change of came) {
    for (const j of change.changed) known.set(j.id, j)
    if (change.ids) ids = change.ids
  }
  return ids.flatMap((id) => known.get(id) ?? [])
}
