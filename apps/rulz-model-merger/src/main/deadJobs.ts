// Clears what jobs of an earlier session left in the base folder. A job removes its own files when it ends, also when it is
// cancelled or the app closes. When the app is killed (a crash, a power cut, a Windows restart, "Quit now"), nothing does:
// the unfinished file, up to the size of the whole model, would stay for good.
//
// Only folders with this app's own job names that were made before this session are looked at, links are never followed,
// and only files with the jobs' own names are deleted, then the empty folder. A finished file is never deleted unless the
// app had not checked it yet: it can be a result that could not be moved and that the user was told is kept.
import { lstat, open, readdir, unlink } from 'node:fs/promises'
import { join } from 'node:path'
import { rmdirWithRetry } from './win/retry'

/** `<what>-<time in base 36>-<random>`: the job ids of the LoRA merge, extract, combine, compare and score services. */
const STAGED_JOB = /^(?:lora|extract|combine|diff|score)-([0-9a-z]{8,9})-[0-9a-z]{1,6}$/
/** The run folders of the quantize service. */
const QUANT_JOB = /^q-([0-9a-z]{8,9})-[0-9a-z]{1,6}$/
const SCRIPTS: ReadonlySet<string> = new Set(['combine_models.py', 'extract_lora.py', 'diff_models.py', 'score_images.py'])
const PARTIAL = '.safetensors.partial'
const MODEL = '.safetensors'
const RECIPE = '.safetensors.recipe.json'

/** A process that did not end, or a second copy of the app with other data, may still use a folder: only quiet ones go. */
const PARTIAL_QUIET_MS = 2 * 60_000
const OTHER_QUIET_MS = 60 * 60_000

export interface DeadJobsOptions {
  /** Folders made at or after this time belong to this session and are left alone. */
  before: number
  now?: () => number
  log?: (text: string) => void
}

export interface DeadJobsResult {
  /** The files that were deleted (scripts and empty folders are not named). */
  removed: string[]
  /** Checked models whose job was cut off before they were moved. Each is named once: its job's scripts are gone after that. */
  kept: string[]
}

interface Found {
  dir: string
  /** The plain files in it. */
  files: string[]
  /** How long nothing in the folder has changed. */
  quietMs: number
}

/** The job folders directly in `root` that were made before this session. A missing root has none. */
async function jobFolders(root: string, name: RegExp, o: DeadJobsOptions): Promise<Found[]> {
  const out: Found[] = []
  for (const e of await readdir(root, { withFileTypes: true }).catch(() => [])) {
    const made = name.exec(e.name)
    if (!made || !e.isDirectory() || parseInt(made[1], 36) >= o.before) continue
    const dir = join(root, e.name)
    try {
      const entries = await readdir(dir, { withFileTypes: true })
      const times = await Promise.all([dir, ...entries.map((f) => join(dir, f.name))].map(async (p) => (await lstat(p)).mtimeMs))
      out.push({ dir, files: entries.filter((f) => f.isFile()).map((f) => f.name), quietMs: (o.now ?? Date.now)() - Math.max(...times) })
    } catch {
      // Gone meanwhile, or not readable: left alone.
    }
  }
  return out
}

/** True only when the file ends before the data its own header announces: its writing was cut off. */
async function isCutShort(path: string): Promise<boolean> {
  const fh = await open(path, 'r')
  try {
    const { size } = await fh.stat()
    if (size < 8) return true
    const len = Buffer.alloc(8)
    await fh.read(len, 0, 8, 0)
    const n = Number(len.readBigUInt64LE(0))
    if (n > 100 * 1024 * 1024) return false
    if (8 + n > size) return true
    const head = Buffer.alloc(n)
    if ((await fh.read(head, 0, n, 8)).bytesRead < n) return false
    const tensors = Object.values(JSON.parse(head.toString('utf8')) as Record<string, { data_offsets?: number[] }>)
    return tensors.some((t) => Number(t.data_offsets?.[1] ?? 0) > size - 8 - n)
  } catch {
    // Not readable as a model: not known to be unfinished.
    return false
  } finally {
    await fh.close()
  }
}

/** Clears the job folders of earlier sessions below `baseDir`. Never throws: what cannot be deleted now is tried again at the next start. */
export async function clearDeadJobs(baseDir: string, o: DeadJobsOptions): Promise<DeadJobsResult> {
  const log = o.log ?? ((t: string) => console.warn(`[merger] ${t}`))
  const result: DeadJobsResult = { removed: [], kept: [] }
  const remove = async (path: string): Promise<boolean> => {
    try {
      await unlink(path)
      return true
    } catch (e) {
      log(`Could not remove ${path} of a job that was cut off (${(e as NodeJS.ErrnoException).code}).`)
      return false
    }
  }

  for (const { dir, files, quietMs } of await jobFolders(join(baseDir, 'lora-merge'), STAGED_JOB, o)) {
    const partials = files.filter((f) => f.endsWith(PARTIAL))
    if (quietMs < (partials.length ? PARTIAL_QUIET_MS : OTHER_QUIET_MS)) continue
    try {
      // The job file goes when a job ends, also when its finished model is kept, and the recipe file is written once the
      // model was checked. So a model beside a job file and without a recipe file is one the app never checked.
      const cutOff = files.includes('job.json') && files.some((f) => SCRIPTS.has(f))
      const models = files.filter((f) => f.endsWith(MODEL))
      const unfinished: string[] = [...partials]
      for (const m of models) {
        const unchecked = cutOff && !files.includes(`${m}.recipe.json`)
        if (unchecked || (await isCutShort(join(dir, m)))) unfinished.push(m)
      }
      let locked = false
      for (const f of unfinished) {
        const path = join(dir, f)
        if (await remove(path)) result.removed.push(path)
        else locked = true
      }
      // A file in use means that its process may still be running: the rest of its folder stays too.
      if (locked) continue
      const kept = models.filter((m) => !unfinished.includes(m))
      for (const m of kept) {
        log(`A finished model of an earlier job was not moved into the models folder. It is still at ${join(dir, m)}.`)
        if (cutOff) result.kept.push(join(dir, m))
      }
      const rest = files.filter((f) => f === 'job.json' || SCRIPTS.has(f) || (f.endsWith(RECIPE) && !kept.length && unfinished.includes(f.slice(0, -'.recipe.json'.length))))
      for (const f of rest) await remove(join(dir, f))
      // Only an empty folder goes: anything else in it was not made by the job.
      if (!(await readdir(dir)).length) await rmdirWithRetry(dir)
    } catch (e) {
      log(`Could not clear ${dir} (${(e as Error).message}).`)
    }
  }

  // A build keeps its run folder (recipe and log), so only its unfinished file goes. Measurements, rentals and
  // verifications have a job.json; their files are looked after on the Quantize page.
  for (const { dir, files, quietMs } of await jobFolders(join(baseDir, 'quant'), QUANT_JOB, o)) {
    if (quietMs < PARTIAL_QUIET_MS || files.includes('job.json') || !files.includes('recipe.json')) continue
    for (const f of files.filter((x) => x.endsWith(PARTIAL))) if (await remove(join(dir, f))) result.removed.push(join(dir, f))
  }

  if (result.removed.length) log(`Removed ${result.removed.length} unfinished file(s) of jobs that were cut off: ${result.removed.join('; ')}.`)
  return result
}
