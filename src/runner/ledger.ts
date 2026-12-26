import { existsSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import type { JobFile } from '@shared/flow/contract'
import { onVast, rentalAsk, vastSteps } from '@shared/flow/approval'
import { notesOfSpend, openNote, plainRental, settled, spendWhole, type RentalFile, type RentalNote, type Renter } from '@shared/flow/rentals'
import { newState, readState, usedStep, type JobStep, type RunState, type Step, type Workflow } from '@shared/flow/run'
import { listed } from './files'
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
  /**
   * Result folders of steps on vast.ai whose `job.json` is there and cannot be read: a machine may be named in it. `steps`,
   * `ends` or `jobs` when that whole folder is there and cannot be read.
   */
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
  // (no machine is named in `jobs`, but what was asked for is: one that cannot be read is no better than the other two)
  if (!listed(join(folder, 'jobs'))) found.unread.push('jobs')
  for (const dir of ['steps', 'ends']) {
    const names = listed(join(folder, dir))
    if (!names) found.unread.push(dir)
    for (const name of names ?? []) {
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

export interface Spend {
  /** What can be read of it. */
  notes: RentalNote[]
  /** `unreadable`: it is there, and something in it or all of it cannot be read. What was spent is not known then. */
  file: 'none' | 'whole' | 'unreadable'
  /** Its last line was cut off. */
  cut: boolean
}

export function readSpend(folder: string): Spend {
  const file = join(folder, 'spend.jsonl')
  try {
    if (statSync(file).size > FILE_MAX) return { notes: [], file: 'unreadable', cut: false }
    const text = readFileSync(file, 'utf8')
    return { notes: notesOfSpend(text), file: spendWhole(text) ? 'whole' : 'unreadable', cut: text !== '' && !text.endsWith('\n') }
  } catch (e) {
    return { notes: [], file: (e as NodeJS.ErrnoException).code === 'ENOENT' ? 'none' : 'unreadable', cut: false }
  }
}

/** Something in a folder of the run fits, or the folder cannot be read, so that nobody knows. */
const mayHave = (folder: string, dir: string, fits: (name: string) => boolean): boolean => listed(join(folder, dir))?.some(fits) ?? true

/** A machine was rented for this workflow, or may have been: whatever is left in its folder says so. */
export function mayHaveRented(folder: string, w: Workflow): boolean {
  const vast = vastSteps(w)
  const ofVast = (name: string): boolean => vast.some((s) => s === stepOfOut(w, name))
  return (
    vast.length > 0 &&
    (existsSync(join(folder, 'spend.jsonl')) || mayHave(folder, 'ends', () => true) ||
      mayHave(folder, 'steps', (n) => ofVast(n) && existsSync(join(folder, 'steps', n, 'job.json'))) ||
      // (the request of a step that rents: its command was about to start)
      mayHave(folder, 'jobs', (n) => n.endsWith('.json') && !n.endsWith('.check.json') && ofVast(n.slice(0, -5))))
  )
}

/**
 * Something of this workflow was begun, so a `state.json` that is not there was lost: without this the workflow would look
 * new, and its machines would be nobody's. Only for a workflow with a step on vast.ai.
 */
export const wasBegun = (folder: string, w: Workflow): boolean =>
  vastSteps(w).length > 0 && (mayHaveRented(folder, w) || mayHave(folder, 'steps', (n) => existsSync(join(folder, 'steps', n, 'job.json'))))

/** The state is lost, and so is what was spent: nobody can say what this workflow rented and what that cost. */
export const spendLost = (folder: string, w: Workflow, state: RunState | null, spend: Spend): boolean =>
  spend.file === 'unreadable' || (state === null && spend.file === 'none' && mayHaveRented(folder, w))

/**
 * The state in `x`, the JSON value of `state.json`: undefined when it is not there, null when it is no JSON. `lost`: why it
 * cannot be used. The state is an empty one then.
 */
export function stateFrom(folder: string, w: Workflow, x: unknown): { state: RunState | null; lost?: string } {
  if (x === undefined) return wasBegun(folder, w) ? { state: newState(w), lost: 'state.json is missing, and this workflow was begun.' } : { state: null }
  const state = readState(x, w)
  if (typeof state !== 'string') return { state }
  return { state: newState(w), lost: `state.json is ${state === 'newer' ? 'from a newer version' : 'damaged'}. It was left as it is.` }
}

/**
 * The training whose held machine is still for somebody when this step comes: the step it was held for, its test, gets it once
 * the training is done. The training itself keeps it only when a runner was cut off before it could save that it is done: its
 * result is there, or nobody had asked it to stop. A machine that a stopped training hands over is held for nobody, so it is
 * ended before anything else begins.
 */
export function holderFor(folder: string, s: RunState, step: Step): string | null {
  const from = usedStep(step)
  if (from !== null) return s.steps[from].state === 'done' ? from : null
  const { state, out } = s.steps[step.id]
  if (out === null || !['running', 'checking', 'waiting-for-app'].includes(state)) return null
  const has = (name: string): boolean => existsSync(join(folder, ...out.split('/'), name))
  return has('result.json') || !has('STOP') ? step.id : null
}

/**
 * The machines that are still to be ended and do not belong to this step: neither its own nor, with `keep`, held for it. The
 * command of the step finds its own machine by a job that is open; without one it would rent a second machine beside this one.
 */
export function straysOf(folder: string, s: RunState, notes: RentalNote[], step: Step | null, keep: boolean): RentalNote[] {
  const out = step && s.steps[step.id].out
  const own = out && jobOpen(readJob(join(folder, ...out.split('/')), step), step, notes) ? out : null
  const holder = step && keep ? holderFor(folder, s, step) : null
  return notes.filter((n) => openNote(n) && !(own && n.outs.includes(own)) && !(n.rental.held && holder !== null && n.step === holder))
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
