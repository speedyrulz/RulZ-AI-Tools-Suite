// Deleting coding practice folders, and what the app keeps per practice folder (its project file, Undo snapshots,
// backups and attachments). Only ever inside the app's own folders: real paths are checked, links (symlinks and
// junctions) are removed as links and never followed, so whatever they point at survives, and a folder that turns into
// something else while it is being emptied is left alone. A practice root (or a run folder) that is itself a link is
// never deleted through. The app's data for a practice folder that could not be deleted (a locked snapshot) is noted in
// coding-cleanup.json and tried again at the next start.
import { promises as fs, type Stats } from 'node:fs'
import { basename, dirname, join, posix, relative, resolve, sep, win32 } from 'node:path'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { projectKey } from './store'

/** Practice runs older than this have their folders deleted at app start. */
export const PRACTICE_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000
/** The file of project keys whose data is still to be deleted (userData/coding-cleanup.json). */
export const CLEANUP_FILE = 'coding-cleanup.json'
const KEY = /^[0-9a-z_-]{1,200}$/i

/** A path for comparing: case is ignored only on Windows, where the file system ignores it too. */
export const normPath = (p: string, platform: NodeJS.Platform = process.platform): string => (platform === 'win32' ? win32.resolve(p).toLowerCase() : posix.resolve(p))

/** True when `p` is `root` or inside it (case ignored on Windows only). */
export function insideRoot(root: string, p: string, platform: NodeJS.Platform = process.platform): boolean {
  const P = platform === 'win32' ? win32 : posix
  const rel = P.relative(normPath(root, platform), normPath(p, platform))
  return rel === '' || (!rel.startsWith('..') && !rel.startsWith(P.sep) && !P.isAbsolute(rel) && !/^[a-z]:/i.test(rel))
}

const strictlyInside = (root: string, p: string): boolean => insideRoot(root, p) && normPath(root) !== normPath(p)
const code = (e: unknown): string | undefined => (e as NodeJS.ErrnoException | null)?.code
const same = (a: Stats, b: Stats): boolean => a.dev === b.dev && a.ino === b.ino && a.isDirectory() === b.isDirectory() && a.isSymbolicLink() === b.isSymbolicLink()

/** Removes a link itself (a file symlink, a directory symlink or a junction), never what it points at. */
async function removeLink(p: string): Promise<void> {
  try {
    await fs.unlink(p)
  } catch {
    // A directory symlink or junction on Windows is removed with rmdir (which never removes the target's files).
    await fs.rmdir(p)
  }
}

/** Runs `fn`, and once more after clearing the read-only attribute when Windows refuses (git makes its files read-only). */
async function withWritable(p: string, fn: () => Promise<void>): Promise<void> {
  try {
    await fn()
  } catch (e) {
    if (code(e) !== 'EPERM' && code(e) !== 'EACCES') throw e
    await fs.chmod(p, 0o777)
    await fn()
  }
}

/** Throws when `p` is no longer what was first seen there (it was swapped for a link or another folder meanwhile). */
async function unchanged(p: string, first: Stats): Promise<void> {
  const now = await fs.lstat(p)
  if (!same(first, now)) throw new Error(`${p} changed while it was being deleted, so it was left alone.`)
}

/** Walks down without following links: links are removed as links, folders emptied then removed, files deleted. */
async function removeWalk(p: string): Promise<void> {
  const st = await fs.lstat(p).catch(() => null)
  if (!st) return
  if (st.isSymbolicLink()) return removeLink(p)
  if (st.isDirectory()) {
    await unchanged(p, st)
    for (const name of await fs.readdir(p)) await removeWalk(join(p, name))
    await unchanged(p, st)
    await withWritable(p, () => fs.rmdir(p))
    return
  }
  await withWritable(p, () => fs.unlink(p))
}

/** Throws when `p` exists and is a link (a symlink or a junction): nothing is deleted through it. */
async function notALink(p: string, what: string): Promise<void> {
  const st = await fs.lstat(p).catch(() => null)
  if (st?.isSymbolicLink()) throw new Error(`${what} (${p}) is a link, so nothing was deleted through it.`)
}

/**
 * Deletes `target` (a file, folder or link) only when it is strictly inside `root`, and its parent folder really is
 * inside the real `root` (no link on the way out). Throws otherwise, touching nothing.
 */
export async function removeInside(root: string, target: string): Promise<void> {
  const abs = resolve(target)
  if (!strictlyInside(root, abs)) throw new Error(`${abs} is not inside ${root}, so it was not deleted.`)
  const realRoot = await fs.realpath(root).catch(() => null)
  if (!realRoot) return
  const realParent = await fs.realpath(dirname(abs)).catch(() => null)
  if (!realParent) return
  if (!insideRoot(realRoot, realParent)) throw new Error(`${abs} leads out of ${root}, so it was not deleted.`)
  await removeWalk(join(realParent, basename(abs)))
}

/** Deletes the app's data for one project key. */
export type ForgetFn = (userData: string, key: string) => Promise<void>

/** The app's files for one project (by its key): project file, Undo snapshots, backups, attachments. Throws on the first failure. */
export const forgetProjectKey: ForgetFn = async (userData, key) => {
  if (!KEY.test(key)) throw new Error(`"${key}" is not a project key.`)
  const errors: string[] = []
  for (const [dir, name] of [
    ['projects', `${key}.json`],
    ['snapshots', `${key}.git`],
    ['backups', key],
    ['attachments', key]
  ] as const) {
    await removeInside(join(userData, dir), join(userData, dir, name)).catch((e: unknown) => errors.push(`${dir}/${name}: ${e instanceof Error ? e.message : String(e)}`))
  }
  if (errors.length) throw new Error(errors.join('; '))
}

/** The project keys whose data is still to be deleted. */
async function readPending(userData: string): Promise<string[]> {
  const raw = await readJson<unknown>(join(userData, CLEANUP_FILE), { v: 1, keys: [] }).catch(() => null)
  const o = raw as { v?: unknown; keys?: unknown } | null
  return o && o.v === 1 && Array.isArray(o.keys) ? o.keys.filter((k): k is string => typeof k === 'string' && KEY.test(k)) : []
}

let pendingQueue: Promise<unknown> = Promise.resolve()

/** Changes the pending list in turn (Remove and the start-up clean-up may run together). */
function changePending(userData: string, fn: (keys: Set<string>) => void): Promise<void> {
  const next = pendingQueue
    .catch(() => undefined)
    .then(async () => {
      const keys = new Set(await readPending(userData))
      const before = [...keys].join('\n')
      fn(keys)
      if ([...keys].join('\n') === before) return
      if (keys.size) await writeJsonAtomic(join(userData, CLEANUP_FILE), { v: 1, keys: [...keys] })
      else await fs.rm(join(userData, CLEANUP_FILE), { force: true })
    })
  pendingQueue = next
  return next
}

/** Deletes the data of each key; the ones that fail are logged and kept for the next start. Returns the failed keys. */
export async function forgetKeys(userData: string, keys: Iterable<string>, forget: ForgetFn = forgetProjectKey): Promise<string[]> {
  const failed: string[] = []
  const done: string[] = []
  for (const key of new Set(keys)) {
    try {
      await forget(userData, key)
      done.push(key)
    } catch (e) {
      console.error(`[coding] could not delete the app's data of a practice folder (${key}); it is tried again at the next start:`, e)
      failed.push(key)
    }
  }
  await changePending(userData, (pending) => {
    for (const k of done) pending.delete(k)
    for (const k of failed) pending.add(k)
  }).catch((e) => console.error('[coding] could not note the practice data still to delete:', e))
  return failed
}

/** At app start: tries again to delete the data that could not be deleted before. Returns the keys still failing. */
export async function retryPendingForget(userData: string, forget: ForgetFn = forgetProjectKey): Promise<string[]> {
  const keys = await readPending(userData)
  return keys.length ? forgetKeys(userData, keys, forget) : []
}

/**
 * Deletes one run's folders (`<practiceRoot>/<runId>`) and the app's data for each task folder: the keys recorded when
 * the folders were made (`keys`) and those of the folders found there. Refuses a root or run folder that is a link.
 */
export async function removeRunFolders(userData: string, practiceRoot: string, runId: string, opts: { keys?: string[]; forget?: ForgetFn } = {}): Promise<void> {
  const runDir = join(practiceRoot, runId)
  if (!strictlyInside(practiceRoot, runDir) || runId.includes('/') || runId.includes('\\') || runId.startsWith('.')) throw new Error('Not a practice run folder.')
  await notALink(practiceRoot, 'The practice folder')
  await notALink(runDir, "The run's folder")
  const keys = new Set(opts.keys ?? [])
  const st = await fs.lstat(runDir).catch(() => null)
  if (st?.isDirectory()) {
    for (const name of await fs.readdir(runDir).catch(() => [] as string[])) keys.add(projectKey(join(runDir, name)))
  }
  await forgetKeys(userData, keys, opts.forget)
  if (st) await removeInside(practiceRoot, runDir)
}

/**
 * At app start: deletes the run folders under `practiceRoot` older than `maxAgeMs` (by the run's start when the
 * store knows it, else by the folder's time), with their project data (`keysOf`: the keys the store recorded), after
 * retrying the data deletes that failed before. Returns the ids of the runs deleted.
 */
export async function cleanupPractice(opts: {
  userData: string
  practiceRoot: string
  now: number
  maxAgeMs?: number
  startedAt?: (runId: string) => number | undefined
  keysOf?: (runId: string) => string[]
  forget?: ForgetFn
}): Promise<Set<string>> {
  const gone = new Set<string>()
  await retryPendingForget(opts.userData, opts.forget)
  const top = await fs.lstat(opts.practiceRoot).catch(() => null)
  // The root itself is never a link: then nothing is touched.
  if (!top?.isDirectory() || top.isSymbolicLink()) return gone
  const maxAge = opts.maxAgeMs ?? PRACTICE_MAX_AGE_MS
  for (const name of await fs.readdir(opts.practiceRoot)) {
    const p = join(opts.practiceRoot, name)
    const st = await fs.lstat(p).catch(() => null)
    if (!st) continue
    const at = opts.startedAt?.(name) ?? st.mtimeMs
    if (opts.now - at <= maxAge) continue
    try {
      if (st.isDirectory() && !st.isSymbolicLink()) await removeRunFolders(opts.userData, opts.practiceRoot, name, { keys: opts.keysOf?.(name), forget: opts.forget })
      // A link where a run folder should be: removed as a link, never followed.
      else await removeInside(opts.practiceRoot, p)
      gone.add(name)
    } catch (e) {
      console.error('[coding] could not delete an old practice folder:', e)
    }
  }
  return gone
}

/** Throws when the practice root, or any folder between it and `folder`, is a link (nothing is made through one). */
export async function assertNoLinks(practiceRoot: string, folder: string): Promise<void> {
  if (!strictlyInside(practiceRoot, folder)) throw new Error(`${folder} is not inside ${practiceRoot}.`)
  let p = resolve(practiceRoot)
  await notALink(p, 'The practice folder')
  for (const part of relative(p, resolve(folder)).split(sep)) {
    p = join(p, part)
    await notALink(p, 'A practice folder')
  }
}
