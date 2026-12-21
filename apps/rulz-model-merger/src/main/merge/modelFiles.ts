// Model files on Windows: where the models folder is, which output files a merge left, free memory, and moving a
// finished file into the models folder without ever overwriting anything.
//
// The Windows counterpart of wslFiles.ts (which the services that still run in WSL keep using until they are ported).
// The move keeps that file's contract: a free name (`x.safetensors`, `x-2.safetensors`, ...; the recipe file's name
// must be free too), the source deleted only after the file is proven complete under its final name, and a stopped
// move never leaves a half-written file under a name ComfyUI lists.
import { createHash } from 'node:crypto'
import { constants as fsConstants, createReadStream, createWriteStream, promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import { pipeline } from 'node:stream/promises'
import type { OwnServerSettings } from '@shared/types'
import { expandHome, joinInside, relativeNameParts } from '../win/paths'
import { retryOnLock, type RetryOptions } from '../win/retry'
import { freeMemoryBytes as osFreeMemory } from '../win/system'

export type ModelKind = 'checkpoint' | 'diffusion' | 'lora'
export type ModelSubfolder = 'checkpoints' | 'diffusion_models' | 'loras'

export function subfolderOf(kind: ModelKind): ModelSubfolder {
  if (kind === 'lora') return 'loras'
  return kind === 'checkpoint' ? 'checkpoints' : 'diffusion_models'
}

/** On Windows a path is read as it is (the WSL version turned a Linux path into a \\wsl.localhost path). */
export function toUncPath(p: string): string {
  return p
}

/** `<models>\<checkpoints|diffusion_models|loras>\<name>`. Names may hold sub-folders (`/` or `\`); `..`, absolute names
 *  and names Windows cannot use are refused. */
export function sourcePath(modelsAbs: string, kind: ModelKind, name: string): string {
  // Not trimmed: " a.safetensors" and "a.safetensors" are different names.
  return joinInside(win32.join(modelsAbs, subfolderOf(kind)), name, 'name inside the models folder')
}

/** The models folder of the settings: the models folder setting, or `<ComfyUI folder>\models`. `~` is the home folder. */
export function modelsPath(s: Pick<OwnServerSettings, 'modelsDir' | 'comfyDir'>): string {
  const m = s.modelsDir.trim()
  return m ? win32.resolve(expandHome(m)) : win32.join(win32.resolve(expandHome(s.comfyDir.trim())), 'models')
}

/** The real path of the models folder (links resolved). Throws a plain message when it is missing or not a folder. */
export async function resolveModelsDir(s: Pick<OwnServerSettings, 'modelsDir' | 'comfyDir'>): Promise<string> {
  const p = modelsPath(s)
  let real: string
  try {
    real = await fs.realpath(p)
  } catch {
    throw new Error(`The models folder "${p}" was not found.`)
  }
  const st = await fs.stat(real).catch(() => null)
  if (!st?.isDirectory()) throw new Error(`The models folder "${p}" is not a folder.`)
  return real
}

export interface OutputCandidate {
  /** Full Windows path. */
  path: string
  name: string
  sizeBytes: number
  /** Modification time, seconds since the epoch. */
  mtime: number
}

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Files `<outputDir>\<subfolder>\<stem>_*_.safetensors` (the names ComfyUI's save nodes give), matched with exact case
 * as the WSL listing did. Folders and links are skipped. A missing folder gives [].
 */
export async function listOutputCandidates(outputDirAbs: string, subfolder: string, stem: string): Promise<OutputCandidate[]> {
  const sub = subfolder.replace(/^[\\/]+|[\\/]+$/g, '')
  const dir = sub ? win32.join(outputDirAbs, ...relativeNameParts(sub, 'output folder')) : outputDirAbs
  const re = new RegExp(`^${escapeRegExp(stem)}_.*_\\.safetensors$`)
  let names: string[]
  try {
    names = await fs.readdir(dir)
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return []
    throw new Error(`Could not list the output folder ${dir}: ${(e as Error).message}`)
  }
  const out: OutputCandidate[] = []
  for (const name of names) {
    if (!re.test(name)) continue
    const full = win32.join(dir, name)
    try {
      const st = await fs.lstat(full)
      if (!st.isFile()) continue
      out.push({ path: full, name, sizeBytes: st.size, mtime: Math.floor(st.mtimeMs / 1000) })
    } catch {
      // gone meanwhile
    }
  }
  return out
}

/** Memory free for new programs, in bytes. */
export async function freeMemoryBytes(): Promise<number | null> {
  const n = osFreeMemory()
  return Number.isFinite(n) && n > 0 ? n : null
}

/** The move was stopped (cancelled or out of time). The source file was kept: callers must not delete it. */
export class MoveUnfinishedError extends Error {
  readonly source: string
  readonly targetDir: string
  constructor(source: string, targetDir: string) {
    super(
      `The move into ${targetDir} did not finish in time, so it was stopped. The original file is still at ${source}; nothing under the final name was left half-written. Try again.`
    )
    this.name = 'MoveUnfinishedError'
    this.source = source
    this.targetDir = targetDir
  }
}

export const MOVE_TIMEOUT_MS = 3_600_000

export interface MoveResult {
  /** Where the file is now. */
  path: string
  /** Where its recipe file is now; null when it had none (or it could not be moved; it then stays at the source). */
  sidecar: string | null
  /**
   * Set when the file was put in place but its source could not be deleted afterwards (another program held it open):
   * both copies exist then. A sentence for the user, naming the source; null when the source is gone.
   */
  sourceKept: string | null
}

/** Ways the move reaches the disk; replaced in tests (a lock, a second drive). */
export interface MoveFs {
  link: (existing: string, newPath: string) => Promise<void>
  unlink: (path: string) => Promise<void>
  /** Volume of a folder (fs.stat dev): same volume means a hard link works. */
  volumeOf: (dir: string) => Promise<number | bigint | null>
}

export interface MoveOptions {
  signal?: AbortSignal
  /** Default MOVE_TIMEOUT_MS (a copy to another drive of a large model can take long). */
  timeoutMs?: number
  retry?: RetryOptions
  fs?: Partial<MoveFs>
}

const realMoveFs: MoveFs = {
  link: (a, b) => fs.link(a, b),
  unlink: (p) => fs.unlink(p),
  volumeOf: async (dir) => {
    try {
      return (await fs.stat(dir)).dev
    } catch {
      return null
    }
  }
}

async function lexists(p: string): Promise<boolean> {
  try {
    await fs.lstat(p)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code !== 'ENOENT'
  }
}

/** The name for try number n: `x.safetensors`, then `x-2.safetensors`, ... */
function candidateName(base: string, n: number): string {
  if (n === 1) return base
  const stem = base.toLowerCase().endsWith('.safetensors') ? base.slice(0, -'.safetensors'.length) : base
  const ext = base.length > stem.length ? base.slice(stem.length) : ''
  return `${stem}-${n}${ext}`
}

/** The hidden part file of a cross-drive copy: one per source path, so a retry finds (and removes) its own leftover. */
export function partFileName(sourceAbs: string): string {
  return `.rulz-part-${createHash('sha256').update(win32.resolve(sourceAbs).toLowerCase(), 'utf8').digest('hex').slice(0, 32)}`
}

/** Errors of fs.link on a drive that has no hard links (FAT, exFAT, some network shares). */
const NO_HARD_LINKS = new Set(['EISDIR', 'ENOTSUP', 'EINVAL', 'ENOSYS'])

/**
 * Publishes `from` under the first free name in `dir` (also the recipe file's name free), never replacing anything:
 * fs.link fails with EEXIST for a taken name, which then moves on to the next one. Returns the final path; `from` still
 * exists afterwards, except on a drive without hard links, where `from` is renamed to the free name it was just checked
 * to have (`renamed`).
 */
async function linkToFreeName(
  mfs: MoveFs,
  from: string,
  dir: string,
  base: string,
  retry: RetryOptions | undefined
): Promise<{ target: string; renamed: boolean }> {
  for (let n = 1; n < 10_000; n++) {
    const target = win32.join(dir, candidateName(base, n))
    if ((await lexists(target)) || (await lexists(`${target}.recipe.json`))) continue
    try {
      await retryOnLock(() => mfs.link(from, target), retry)
      return { target, renamed: false }
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code ?? ''
      if (code === 'EEXIST') continue
      if (!NO_HARD_LINKS.has(code)) throw e
      // No hard links here: a rename onto the name that was free a moment ago (Windows' rename would replace a file
      // that appeared in between, so the name is checked again right before).
      if (await lexists(target)) continue
      await retryOnLock(() => fs.rename(from, target), retry)
      return { target, renamed: true }
    }
  }
  throw new Error(`No free name was found for ${base} in ${dir}.`)
}

/**
 * Moves `from` into `toDir` under a free name (see linkToFreeName), and `<from>.recipe.json` along under the matching
 * name. Same drive: a hard link under the final name, then the source deleted. Other drive: a copy to a hidden part file
 * in the target folder (exclusive create), its size checked, a hard link under the final name, then the part file and
 * the source deleted. A stopped or failed copy removes its part file and keeps the source (MoveUnfinishedError when it
 * was stopped). When the source cannot be deleted after the file is in place, both are kept and `sourceKept` says so.
 */
export async function moveNoOverwrite(from: string, toDir: string, opts: MoveOptions = {}): Promise<MoveResult> {
  const mfs: MoveFs = { ...realMoveFs, ...opts.fs }
  const retry = opts.retry
  const src = win32.resolve(from)
  const srcStat = await fs.stat(src).catch(() => null)
  if (!srcStat?.isFile()) throw new Error('The file is no longer there.')
  const dir = win32.resolve(toDir)
  try {
    await fs.mkdir(dir, { recursive: true })
  } catch {
    throw new Error('Could not create the target folder.')
  }
  const dirReal = await fs.realpath(dir)
  const srcDirReal = await fs.realpath(win32.dirname(src))
  const base = win32.basename(src)
  const sideSrc = `${src}.recipe.json`
  if (dirReal.toLowerCase() === srcDirReal.toLowerCase()) {
    return { path: src, sidecar: (await lexists(sideSrc)) ? sideSrc : null, sourceKept: null }
  }

  const [srcVol, dirVol] = await Promise.all([mfs.volumeOf(srcDirReal), mfs.volumeOf(dirReal)])
  let sameVolume = srcVol !== null && dirVol !== null && srcVol === dirVol
  let target: string | null = null
  if (sameVolume) {
    try {
      target = (await linkToFreeName(mfs, src, dirReal, base, retry)).target
    } catch (e) {
      // Another drive after all (a drive mounted into a folder of the path): copy instead.
      if ((e as NodeJS.ErrnoException).code !== 'EXDEV') throw new Error(`The move failed: ${(e as Error).message}`)
      sameVolume = false
    }
  }
  if (!target) target = await copyIn(mfs, src, srcStat.size, dirReal, base, opts)

  // The file is in place under its final name. The source goes only now; a lock that does not let go keeps both.
  let sourceKept: string | null = null
  try {
    await unlinkVia(mfs, src, retry)
  } catch (e) {
    sourceKept = `The original file could not be deleted (${(e as NodeJS.ErrnoException).code ?? (e as Error).message}), so it is still at ${src} as well. Delete it by hand once no program uses it.`
  }

  const sidecar = await moveSidecar(mfs, sideSrc, `${target}.recipe.json`, sameVolume, retry)
  return { path: target, sidecar, sourceKept }
}

/** Deletes through the move's fs (a missing file counts as deleted), retrying while it is locked. */
function unlinkVia(mfs: MoveFs, p: string, retry: RetryOptions | undefined): Promise<void> {
  return retryOnLock(async () => {
    try {
      await mfs.unlink(p)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e
    }
  }, retry)
}

/** Copy to another drive: part file (exclusive create), size check, hard link under a free name, part file deleted. */
async function copyIn(mfs: MoveFs, src: string, size: number, dir: string, base: string, opts: MoveOptions): Promise<string> {
  const part = win32.join(dir, partFileName(src))
  const ac = new AbortController()
  const onAbort = (): void => ac.abort()
  opts.signal?.addEventListener('abort', onAbort, { once: true })
  if (opts.signal?.aborted) ac.abort()
  const timer = setTimeout(() => ac.abort(), opts.timeoutMs ?? MOVE_TIMEOUT_MS)
  const removePart = (): Promise<void> => unlinkVia(mfs, part, opts.retry).catch(() => undefined)
  try {
    // A leftover of a killed earlier move of this same source would block the exclusive create.
    await unlinkVia(mfs, part, opts.retry)
    if (ac.signal.aborted) throw new MoveUnfinishedError(src, dir)
    try {
      await pipeline(createReadStream(src), createWriteStream(part, { flags: 'wx' }), { signal: ac.signal })
    } catch (e) {
      await removePart()
      if (ac.signal.aborted) throw new MoveUnfinishedError(src, dir)
      throw new Error(`The copy into the models folder failed: ${(e as Error).message}`)
    }
    const partSize = (await fs.stat(part).catch(() => null))?.size
    if (partSize !== size) {
      await removePart()
      throw new Error('The copy is incomplete.')
    }
    let placed: { target: string; renamed: boolean }
    try {
      placed = await linkToFreeName(mfs, part, dir, base, opts.retry)
    } catch (e) {
      await removePart()
      throw new Error(`The move could not be finished: ${(e as Error).message}`)
    }
    // The part file is a second name of the final file now; removing it only tidies up.
    if (!placed.renamed) await removePart()
    return placed.target
  } finally {
    clearTimeout(timer)
    opts.signal?.removeEventListener('abort', onAbort)
  }
}

/** Moves the recipe file along (small, so a copy is fine across drives). Failures leave it at the source. */
async function moveSidecar(mfs: MoveFs, from: string, to: string, sameVolume: boolean, retry: RetryOptions | undefined): Promise<string | null> {
  if (!(await lexists(from)) || (await lexists(to))) return null
  try {
    if (sameVolume) {
      try {
        await retryOnLock(() => mfs.link(from, to), retry)
      } catch (e) {
        if (!NO_HARD_LINKS.has((e as NodeJS.ErrnoException).code ?? '')) throw e
        await fs.copyFile(from, to, fsConstants.COPYFILE_EXCL)
      }
    } else {
      await fs.copyFile(from, to, fsConstants.COPYFILE_EXCL)
    }
  } catch {
    return null
  }
  await unlinkVia(mfs, from, retry).catch(() => undefined)
  return to
}
