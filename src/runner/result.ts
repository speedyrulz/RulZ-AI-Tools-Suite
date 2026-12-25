import { realpathSync, statSync } from 'node:fs'
import { join, sep } from 'node:path'
import { itemsFromInput, jobOk, resultOk, type JobFile, type JobResult } from '@shared/flow/contract'
import { readJson } from './files'

/**
 * The long job of a step: none was ever made, its `job.json`, or one that is there and cannot be read. `by`: the step, whose
 * approval says whether it may leave its rented machine for the next one.
 */
export function readJob(out: string, by?: unknown): JobFile | 'none' | 'damaged' {
  try {
    const x = readJson(join(out, 'job.json'), 8 * 1024 * 1024)
    return x === undefined ? 'none' : jobOk(x, by) ? (x as JobFile) : 'damaged'
  } catch {
    return 'damaged'
  }
}

/** The step may have a long job that is not over. One that cannot be read counts as one. */
export function mayHaveJob(job: JobFile | 'none' | 'damaged'): boolean {
  return job === 'damaged' || (job !== 'none' && job.state !== 'ended')
}

/** The `result.json` of a step that was accepted before; null when it cannot be read. */
export function readResult(out: string): JobResult | null {
  try {
    const x = readJson(join(out, 'result.json'))
    return resultOk(x) ? (x as JobResult) : null
  } catch {
    return null
  }
}

/** Whether a real path lies inside a real folder. */
export function insideRoot(root: string, file: string): boolean {
  return file.toLowerCase().startsWith(root.toLowerCase().replace(/[\\/]+$/, '') + sep)
}

/**
 * The real place of a name inside `out`, or null when there is no such file or a link leads out of the folder. For the
 * runner, which has no window to hold up; the launcher asks the same without waiting (realFileOf in flowFiles.ts).
 */
export function realFile(out: string, name: string): string | null {
  try {
    const root = realpathSync.native(out)
    const file = realpathSync.native(join(out, ...name.split('/')))
    return insideRoot(root, file) && statSync(file).isFile() ? file : null
  } catch {
    return null
  }
}

export interface ResultQuestion {
  out: string
  kind: string
  /** The result folder of the step before, for a kind that has one. */
  input: string | null
  leaveOut: string[]
  hash: (file: string) => Promise<string>
}

/** Reads and checks what a finished command left: its result, or a sentence that says what is wrong with it. */
export async function checkResult(q: ResultQuestion): Promise<JobResult | string> {
  if (!realFile(q.out, 'result.json')) return 'The step left no result.'
  const result = readResult(q.out)
  if (!result || result.kind !== q.kind) return 'The result of the step cannot be read.'
  const done = result.items.filter((i) => i.state === 'done')
  if (q.kind !== 'rental-end' && !done.length) return 'The step finished without making anything.'
  if (itemsFromInput(q.kind)) {
    const before = q.input === null ? null : readResult(q.input)
    if (!before) return 'The result of the step before cannot be read.'
    const known = new Set(before.items.map((i) => i.id))
    const seen = new Set(result.items.map((i) => i.from))
    const lost = before.items.filter((i) => i.state === 'done' && !seen.has(i.id)).length
    if (lost) return `The step says nothing about ${lost} of the pictures it was given.`
    if (result.items.some((i) => !known.has(i.from ?? ''))) return 'The result names a picture that the step was not given.'
    const given = new Set(before.items.filter((i) => i.state === 'done').map((i) => i.id))
    if (done.some((i) => !given.has(i.from ?? ''))) return 'The step used a picture that the step before had left out.'
    const unticked = new Set(q.leaveOut)
    if (done.some((i) => unticked.has(i.from ?? ''))) return 'The step used a picture that you left out.'
  }
  for (const i of done) {
    for (const f of i.caption ? [i, i.caption] : [i]) {
      const file = realFile(q.out, f.file)
      if (!file) return `The file ${f.file} of the result is missing.`
      const sum = await q.hash(file).catch(() => null)
      if (sum !== f.sha256) return `The file ${f.file} is not the one that the step made.`
    }
  }
  return result
}
