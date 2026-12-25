import { readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import type { JobFile } from '@shared/flow/contract'
import { onVast, rentalAsk } from '@shared/flow/approval'
import { notesOfSpend, plainRental, settled, type RentalFile, type RentalNote, type Renter } from '@shared/flow/rentals'
import { usedStep, type JobStep, type Step, type Workflow } from '@shared/flow/run'
import { namesIn } from './files'
import { readJob } from './result'

// The rentals in the files of a run folder: every `steps/*/job.json`, those of earlier attempts too, and every
// `ends/*/job.json`. Read anew at every start, so that nothing hangs on what a runner that is gone remembered.

const FILE_MAX = 32 * 1024 * 1024

/** The job step a result folder belongs to: "7-train", or "7-train-2" for its second attempt. */
export function stepOfOut(w: Workflow, name: string): JobStep | null {
  const jobs = w.steps.filter((s): s is JobStep => s.type === 'job')
  const base = /^(.+)-\d+$/.exec(name)?.[1]
  return jobs.find((s) => s.id === name) ?? jobs.find((s) => s.id === base) ?? null
}

export interface Rentals {
  files: RentalFile[]
  /** Result folders of steps on vast.ai whose `job.json` is there and cannot be read: a machine may be named in it. */
  unread: string[]
}

/** Takes a `job.json` (or why there is none) into the list. A damaged one of a rental-end adds nothing: its request had the keys. */
export function addJob(to: Rentals, out: string, step: JobStep | null, job: JobFile | 'none' | 'damaged', at: number): void {
  if (job === 'damaged') {
    if (step?.where.place === 'vast') to.unread.push(out)
  } else if (job !== 'none' && job.rentals.length) to.files.push({ at, out, step: step?.id ?? null, rentals: job.rentals.map(plainRental) })
}

export function readRentals(folder: string, w: Workflow): Rentals {
  const found: Rentals = { files: [], unread: [] }
  for (const dir of ['steps', 'ends']) {
    for (const name of namesIn(join(folder, dir))) {
      const step = dir === 'steps' ? stepOfOut(w, name) : null
      if (dir === 'steps' ? !step : !/^\d+$/.test(name)) continue
      const out = join(folder, dir, name)
      const job = readJob(out, step)
      if (job === 'none') continue
      let at = 0
      try {
        at = statSync(join(out, 'job.json')).mtimeMs
      } catch {
        // (just being replaced: the oldest, so that no other file is overruled by it)
      }
      addJob(found, `${dir}/${name}`, step, job, at)
    }
  }
  return found
}

export function readSpend(folder: string): RentalNote[] {
  try {
    const file = join(folder, 'spend.jsonl')
    return statSync(file).size > FILE_MAX ? [] : notesOfSpend(readFileSync(file, 'utf8'))
  } catch {
    return []
  }
}

/**
 * The job of a step may still run. One on vast.ai has nothing else than its rentals: when every one of them is settled by the
 * file that counts (the machine was ended by a rental-end, or the user dismissed a rent that never happened), it is over,
 * though its own `job.json` could not learn of that.
 */
export function jobOpen(job: JobFile | 'none' | 'damaged', step: Step | undefined, notes: RentalNote[]): boolean {
  if (typeof job === 'string') return job === 'damaged'
  if (job.state === 'ended') return false
  if (!step || !onVast(step) || job.programs.length || !job.rentals.length) return true
  return !job.rentals.every((r) => notes.some((n) => n.rental.key === r.key && settled(n.rental)))
}

/** What foldNotes needs to know of the workflow. */
export const renterOf = (w: Workflow): Renter => ({
  of: (id) => {
    const step = w.steps.find((s) => s.id === id)
    return (step && usedStep(step)) ?? id
  },
  hours: (id) => rentalAsk(w.steps.find((s) => s.id === id))?.hours ?? null
})
