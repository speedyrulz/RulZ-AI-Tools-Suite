// Model files on Windows: where the models folder is, which output files a merge left, free memory, and moving a
// finished file into the models folder without ever overwriting anything.
//
// The Windows counterpart of wslFiles.ts (which the services that still run in WSL keep using until they are ported).
// The move keeps that file's contract: a free name (`x.safetensors`, `x-2.safetensors`, ...; the recipe file's name
// must be free too), the source deleted only after the file is proven complete under its final name, and a stopped
// move never leaves a half-written file under a name ComfyUI lists.
import { createHash, randomBytes } from 'node:crypto'
import { constants as fsConstants, createReadStream, promises as fs } from 'node:fs'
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
  /**
   * Set (only) when a hidden part file of this move could not be removed afterwards: a sentence for the user naming
   * the file. The moved file itself is complete either way.
   */
  leftover?: string
  /**
   * Set (only) when the file's recipe file (`<name>.recipe.json`) did not end up moved: the path of the recipe at the
   * source. `sidecar` is null then (the name was taken, the link or the copy failed) or, when the recipe was copied
   * but its original could not be deleted, still set. Use sidecarKeptNote() for the sentence.
   */
  sidecarKept?: string
}

/** A sentence for the user about a recipe file that stayed at the source (MoveResult.sidecarKept), or null. */
export function sidecarKeptNote(r: Pick<MoveResult, 'sidecar' | 'sidecarKept'>): string | null {
  if (!r.sidecarKept) return null
  return r.sidecar
    ? `The recipe file was copied next to the model, but the original could not be deleted, so it is still at ${r.sidecarKept} as well.`
    : `The recipe file could not be moved next to the model (the name was taken or the copy failed), so it is still at ${r.sidecarKept}.`
}

/** Ways the move reaches the disk; replaced in tests (a lock, a second drive, a failing copy). */
export interface MoveFs {
  link: (existing: string, newPath: string) => Promise<void>
  unlink: (path: string) => Promise<void>
  /** Volume of a folder (fs.stat dev): same volume means a hard link works. */
  volumeOf: (dir: string) => Promise<number | bigint | null>
  /** Copies a small file (the recipe) to a new name; fails when the name is taken (COPYFILE_EXCL). */
  copyFile: (from: string, to: string) => Promise<void>
}

export interface MoveOptions {
  signal?: AbortSignal
  /** Default MOVE_TIMEOUT_MS (a copy to another drive of a large model can take long). */
  timeoutMs?: number
  retry?: RetryOptions
  fs?: Partial<MoveFs>
  /** The unique part of each part file name (tests only). Default: 16 random hex digits. */
  partId?: () => string
}

const realMoveFs: MoveFs = {
  link: (a, b) => fs.link(a, b),
  unlink: (p) => fs.unlink(p),
  copyFile: (a, b) => fs.copyFile(a, b, fsConstants.COPYFILE_EXCL),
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

/**
 * The hidden part file of one copy: `.rulz-part-<source hash>-<unique>`. Unique per move, so two moves of the same
 * source never share (or delete) each other's part file; each move removes only the part file it created itself. A
 * move that was killed leaves its part file behind: hidden, and without the .safetensors ending ComfyUI lists.
 */
export function partFileName(sourceAbs: string, unique: string = randomBytes(8).toString('hex')): string {
  const id = createHash('sha256').update(win32.resolve(sourceAbs).toLowerCase(), 'utf8').digest('hex').slice(0, 16)
  return `.rulz-part-${id}-${unique}`
}

/** Errors of fs.link on a drive that has no hard links (FAT, exFAT, some network shares). */
const NO_HARD_LINKS = new Set(['EISDIR', 'ENOTSUP', 'EINVAL', 'ENOSYS'])

const isNoHardLinks = (e: unknown): boolean => NO_HARD_LINKS.has((e as NodeJS.ErrnoException).code ?? '')

/**
 * Without hard links there is no way (from Node) to put a file under a name that fails when the name is taken: a
 * rename would replace a file that appeared in between. So such a drive is refused, never renamed onto.
 */
function noHardLinksError(dir: string): Error {
  return new Error(
    `The drive of ${dir} does not support hard links (FAT32, exFAT and some network drives do not), and the move needs them to be sure it never replaces a file. Move the file by hand, or use a models folder on an NTFS drive.`
  )
}

/** A sentence for the user about a part file that could not be removed. */
function leftoverNote(part: string, e: unknown): string {
  return `A hidden part file of the move could not be removed (${(e as NodeJS.ErrnoException).code ?? (e as Error).message}): ${part}. Delete it by hand.`
}

/**
 * Publishes `from` under the first free name in `dir` (also the recipe file's name free), never replacing anything:
 * fs.link fails with EEXIST for a taken name, which then moves on to the next one. Returns the final path; `from` still
 * exists afterwards. A drive without hard links is refused (noHardLinksError).
 */
async function linkToFreeName(mfs: MoveFs, from: string, dir: string, base: string, retry: RetryOptions | undefined): Promise<string> {
  for (let n = 1; n < 10_000; n++) {
    const target = win32.join(dir, candidateName(base, n))
    if ((await lexists(target)) || (await lexists(`${target}.recipe.json`))) continue
    try {
      await retryOnLock(() => mfs.link(from, target), retry)
      return target
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'EEXIST') continue
      if (isNoHardLinks(e)) throw noHardLinksError(dir)
      throw e
    }
  }
  throw new Error(`No free name was found for ${base} in ${dir}.`)
}

/**
 * Moves `from` into `toDir` under a free name (see linkToFreeName), and `<from>.recipe.json` along under the matching
 * name. Same drive: a hard link under the final name, then the source deleted. Other drive: a copy to a hidden part file
 * of its own in the target folder (exclusive create), its size checked, a hard link under the final name, then the part
 * file and the source deleted. A stopped or failed copy removes its part file and keeps the source (MoveUnfinishedError
 * when it was stopped). When the source cannot be deleted after the file is in place, both are kept and `sourceKept`
 * says so; a part file that cannot be removed is named in `leftover` (or in the error).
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
  const leftovers: string[] = []
  if (sameVolume) {
    try {
      target = await linkToFreeName(mfs, src, dirReal, base, retry)
    } catch (e) {
      // Another drive after all (a drive mounted into a folder of the path): copy instead.
      if ((e as NodeJS.ErrnoException).code !== 'EXDEV') throw new Error(`The move failed: ${(e as Error).message}`)
      sameVolume = false
    }
  }
  if (!target) {
    const copied = await copyIn(mfs, src, srcStat.size, dirReal, base, opts)
    target = copied.target
    if (copied.leftover) leftovers.push(copied.leftover)
  }

  // The file is in place under its final name. The source goes only now; a lock that does not let go keeps both.
  let sourceKept: string | null = null
  try {
    await unlinkVia(mfs, src, retry)
  } catch (e) {
    sourceKept = `The original file could not be deleted (${(e as NodeJS.ErrnoException).code ?? (e as Error).message}), so it is still at ${src} as well. Delete it by hand once no program uses it.`
  }

  const side = await moveSidecar(mfs, sideSrc, `${target}.recipe.json`, sameVolume, opts)
  if (side.leftover) leftovers.push(side.leftover)
  const result: MoveResult = { path: target, sidecar: side.path, sourceKept }
  if (side.kept) result.sidecarKept = sideSrc
  if (leftovers.length) result.leftover = leftovers.join(' ')
  return result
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

/** Removes a part file this move created; a sentence naming it when that fails, else null. */
async function removeOwnPart(mfs: MoveFs, part: string, retry: RetryOptions | undefined): Promise<string | null> {
  try {
    await unlinkVia(mfs, part, retry)
    return null
  } catch (e) {
    return leftoverNote(part, e)
  }
}

/**
 * Copy to another drive: a part file of this move's own (exclusive create, so it never takes over another file), a
 * hard-link check before the long copy, the copy, size check, hard link under a free name, part file deleted. Only the
 * part file this move created is ever deleted; one that cannot be is named (`leftover`, or in the error).
 */
async function copyIn(
  mfs: MoveFs,
  src: string,
  size: number,
  dir: string,
  base: string,
  opts: MoveOptions
): Promise<{ target: string; leftover: string | null }> {
  const part = win32.join(dir, partFileName(src, opts.partId?.()))
  const ac = new AbortController()
  const onAbort = (): void => ac.abort()
  opts.signal?.addEventListener('abort', onAbort, { once: true })
  if (opts.signal?.aborted) ac.abort()
  const timer = setTimeout(() => ac.abort(), opts.timeoutMs ?? MOVE_TIMEOUT_MS)
  let created = false
  /** Removes the own part file (if made) and throws `err`, naming the part file when it could not be removed. */
  const fail = async (err: Error): Promise<never> => {
    const left = created ? await removeOwnPart(mfs, part, opts.retry) : null
    if (left) err.message = `${err.message} ${left}`
    throw err
  }
  try {
    if (ac.signal.aborted) throw new MoveUnfinishedError(src, dir)
    let fh: Awaited<ReturnType<typeof fs.open>>
    try {
      fh = await fs.open(part, 'wx')
    } catch (e) {
      throw new Error(`The copy into the models folder failed: ${(e as Error).message}`)
    }
    created = true
    try {
      // Before a copy that can take many minutes: a drive without hard links is refused now, not after it.
      const probe = `${part}-link`
      let probeErr: unknown = null
      try {
        await mfs.link(part, probe)
      } catch (e) {
        probeErr = e
      }
      if (probeErr && isNoHardLinks(probeErr)) {
        await fh.close().catch(() => undefined)
        return await fail(noHardLinksError(dir))
      }
      const probeLeft = probeErr ? null : await removeOwnPart(mfs, probe, opts.retry)
      if (ac.signal.aborted) {
        await fh.close().catch(() => undefined)
        return await fail(withNote(new MoveUnfinishedError(src, dir), probeLeft))
      }
      try {
        await pipeline(createReadStream(src), fh.createWriteStream(), { signal: ac.signal })
      } catch (e) {
        await fh.close().catch(() => undefined)
        if (ac.signal.aborted) return await fail(withNote(new MoveUnfinishedError(src, dir), probeLeft))
        return await fail(withNote(new Error(`The copy into the models folder failed: ${(e as Error).message}`), probeLeft))
      }
      await fh.close().catch(() => undefined)
      const partSize = (await fs.stat(part).catch(() => null))?.size
      if (partSize !== size) return await fail(withNote(new Error('The copy is incomplete.'), probeLeft))
      let target: string
      try {
        target = await linkToFreeName(mfs, part, dir, base, opts.retry)
      } catch (e) {
        return await fail(withNote(new Error(`The move could not be finished: ${(e as Error).message}`), probeLeft))
      }
      // The part file is a second name of the final file now; removing it only tidies up.
      const left = [probeLeft, await removeOwnPart(mfs, part, opts.retry)].filter(Boolean).join(' ')
      return { target, leftover: left || null }
    } finally {
      await fh.close().catch(() => undefined)
    }
  } finally {
    clearTimeout(timer)
    opts.signal?.removeEventListener('abort', onAbort)
  }
}

function withNote<E extends Error>(err: E, note: string | null): E {
  if (note) err.message = `${err.message} ${note}`
  return err
}

/**
 * Moves the recipe file along. Same drive: a hard link under the final name. Other drive: a copy to a part file of
 * its own (exclusive create), published with a hard link (never replaces a file), part file removed; a failed copy
 * never leaves anything under the final name. Any failure leaves the recipe at the source (`path` null).
 */
async function moveSidecar(
  mfs: MoveFs,
  from: string,
  to: string,
  sameVolume: boolean,
  opts: MoveOptions
): Promise<{ path: string | null; leftover: string | null; kept: boolean }> {
  const retry = opts.retry
  // No recipe file at the source: nothing to move, nothing left behind.
  if (!(await lexists(from))) return { path: null, leftover: null, kept: false }
  // The name is taken: the recipe stays at the source (kept).
  if (await lexists(to)) return { path: null, leftover: null, kept: true }
  let leftover: string | null = null
  if (sameVolume) {
    try {
      await retryOnLock(() => mfs.link(from, to), retry)
    } catch {
      return { path: null, leftover: null, kept: true }
    }
  } else {
    const part = win32.join(win32.dirname(to), partFileName(from, opts.partId?.()))
    try {
      await mfs.copyFile(from, part)
    } catch (e) {
      // EEXIST: the name is another file's, not this move's; anything else may have left a partial copy of ours.
      if ((e as NodeJS.ErrnoException).code === 'EEXIST') return { path: null, leftover: null, kept: true }
      return { path: null, leftover: await removeOwnPart(mfs, part, retry), kept: true }
    }
    let placed = false
    try {
      await retryOnLock(() => mfs.link(part, to), retry)
      placed = true
    } catch {
      // taken meanwhile, or no hard links: the recipe stays at the source
    }
    leftover = await removeOwnPart(mfs, part, retry)
    if (!placed) return { path: null, leftover, kept: true }
  }
  // Placed under its final name: when the original cannot be deleted, both exist (kept says so).
  const deleted = await unlinkVia(mfs, from, retry).then(
    () => true,
    () => false
  )
  return { path: to, leftover, kept: !deleted }
}
