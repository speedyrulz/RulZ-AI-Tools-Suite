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

/** lstat, or null when nothing is there (ENOENT); any other failure is thrown, never taken for "gone". */
async function lstatOrNull(p: string): Promise<Stats | null> {
  try {
    return await fs.lstat(p)
  } catch (e) {
    if (code(e) === 'ENOENT') return null
    throw e
  }
}

/** Removes a link itself (a file symlink, a directory symlink or a junction), never what it points at. */
async function removeLink(p: string): Promise<void> {
  try {
    await fs.unlink(p)
  } catch {
    // A directory symlink or junction on Windows is removed with rmdir (which never removes the target's files).
    await fs.rmdir(p)
  }
}

/**
 * Runs `fn`, and once more after clearing the read-only attribute when Windows refuses (git makes its files read-only).
 * `recheck` (the folder holding `p` is still the one first seen) runs again between the chmod and the retry.
 */
export async function withWritable(p: string, fn: () => Promise<void>, recheck: () => Promise<void> = async () => undefined, chmod: (p: string) => Promise<void> = (q) => fs.chmod(q, 0o777)): Promise<void> {
  try {
    await fn()
  } catch (e) {
    if (code(e) !== 'EPERM' && code(e) !== 'EACCES') throw e
    await chmod(p)
    await recheck()
    await fn()
  }
}

/** The file system calls the identity check uses (replaceable in tests). */
export interface IdentityFs {
  lstat(p: string): Promise<Stats>
  realpath(p: string): Promise<string>
}
const realFs: IdentityFs = { lstat: (p) => fs.lstat(p), realpath: (p) => fs.realpath(p) }

/**
 * Throws unless the folder `dir` is still what was first seen there (same dev/ino, a folder, not a link) and its real
 * path is still `dir` itself, inside `realRoot`: a parent swapped for a link or another folder meanwhile is caught here.
 */
export async function verifyDir(dir: string, first: Stats, realRoot: string, io: IdentityFs = realFs): Promise<void> {
  const changed = new Error(`${dir} changed while it was being deleted, so it was left alone.`)
  const now = await io.lstat(dir).catch(() => null)
  if (!now || !same(first, now) || now.isSymbolicLink() || !now.isDirectory()) throw changed
  const real = await io.realpath(dir).catch(() => null)
  if (!real || normPath(real) !== normPath(dir) || !insideRoot(realRoot, real)) throw changed
}

/**
 * Walks down without following links: links are removed as links, folders emptied then removed, files deleted. `p` is a
 * real path inside `realRoot`; the folder holding it is checked (`parent`) before each operation on it.
 */
async function removeWalk(p: string, realRoot: string, parent?: { dir: string; st: Stats }): Promise<void> {
  const check = (): Promise<void> => (parent ? verifyDir(parent.dir, parent.st, realRoot) : Promise.resolve())
  await check()
  const st = await fs.lstat(p).catch((e: unknown) => {
    if (code(e) === 'ENOENT') return null
    throw e
  })
  if (!st) return
  if (st.isSymbolicLink()) {
    await check()
    return removeLink(p)
  }
  if (st.isDirectory()) {
    await verifyDir(p, st, realRoot)
    for (const name of await fs.readdir(p)) await removeWalk(join(p, name), realRoot, { dir: p, st })
    await verifyDir(p, st, realRoot)
    await check()
    await withWritable(p, () => fs.rmdir(p), check)
    return
  }
  await check()
  await withWritable(p, () => fs.unlink(p), check)
}

/** Throws when `p` exists and is a link (a symlink or a junction): nothing is deleted through it. */
async function notALink(p: string, what: string): Promise<void> {
  const st = await lstatOrNull(p)
  if (st?.isSymbolicLink()) throw new Error(`${what} (${p}) is a link, so nothing was deleted through it.`)
}

/**
 * Throws when `root`, or any folder between `anchor` (the app's data folder) and it, is a link, or when its real path is
 * not where its path says (under the real `anchor`). Returns that path, the boundary nothing may be deleted outside of,
 * or null when `root` is not there.
 */
export async function lexicalRoot(anchor: string, root: string): Promise<string | null> {
  if (!strictlyInside(anchor, root)) throw new Error(`${root} is not inside ${anchor}.`)
  let p = resolve(anchor)
  for (const part of relative(p, resolve(root)).split(sep)) {
    p = join(p, part)
    const st = await lstatOrNull(p)
    if (!st) return null
    if (st.isSymbolicLink()) throw new Error(`${p} is a link, so nothing was deleted through it.`)
  }
  const realAnchor = await fs.realpath(anchor)
  const expected = join(realAnchor, relative(resolve(anchor), resolve(root)))
  const real = await fs.realpath(root)
  if (normPath(real) !== normPath(expected)) throw new Error(`${root} leads somewhere else (${real}), so nothing was deleted there.`)
  return expected
}

/**
 * Deletes `target` (a file, folder or link) only when it is strictly inside `root`, and its parent folder really is
 * inside the real `root` (no link on the way out). Throws otherwise, touching nothing. With `anchor` (the app's data
 * folder) `root` itself and every folder up to `anchor` must not be links (see lexicalRoot); with `rootSt` the root must
 * still be the folder first seen (same dev/ino, not a link).
 */
export async function removeInside(root: string, target: string, opts: { anchor?: string; rootSt?: Stats } = {}): Promise<void> {
  const abs = resolve(target)
  if (!strictlyInside(root, abs)) throw new Error(`${abs} is not inside ${root}, so it was not deleted.`)
  // Only "not there" (ENOENT) counts as already deleted; any other failure is a failure (kept for a retry).
  const gone = (e: unknown): null => {
    if (code(e) === 'ENOENT') return null
    throw e
  }
  if (opts.rootSt) {
    const now = await lstatOrNull(root)
    if (!now || !same(opts.rootSt, now) || now.isSymbolicLink()) throw new Error(`${root} changed while it was being deleted, so it was left alone.`)
  }
  const realRoot = opts.anchor ? await lexicalRoot(opts.anchor, root) : await fs.realpath(root).catch(gone)
  if (!realRoot) return
  const realParent = await fs.realpath(dirname(abs)).catch(gone)
  if (!realParent) return
  if (!insideRoot(realRoot, realParent)) throw new Error(`${abs} leads out of ${root}, so it was not deleted.`)
  const parentSt = await fs.lstat(realParent)
  await removeWalk(join(realParent, basename(abs)), realRoot, { dir: realParent, st: parentSt })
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
    await removeInside(join(userData, dir), join(userData, dir, name), { anchor: userData }).catch((e: unknown) => errors.push(`${dir}/${name}: ${e instanceof Error ? e.message : String(e)}`))
  }
  if (errors.length) throw new Error(errors.join('; '))
}

/** A practice folder's project key with the folder it belongs to (so the key can be checked again before deleting by it). */
export interface PracticeKey {
  key: string
  folder: string
}

/**
 * The entries whose key really is their folder's (projectKey of the folder) and whose folder is a task folder inside the
 * practice root (`<root>/<run>/<task>`): anything else (an edited file could name the owner's project) is ignored and
 * logged, so data is only ever deleted for practice folders.
 */
export function checkedKeys(practiceRoot: string, entries: Iterable<PracticeKey>): PracticeKey[] {
  const out = new Map<string, PracticeKey>()
  for (const e of entries) {
    const ok =
      !!e && typeof e.key === 'string' && typeof e.folder === 'string' && KEY.test(e.key) && strictlyInside(practiceRoot, e.folder) &&
      relative(resolve(practiceRoot), resolve(e.folder)).split(sep).length === 2 && projectKey(e.folder) === e.key
    if (ok) out.set(e.key, { key: e.key, folder: e.folder })
    else console.warn('[coding] ignored a project key that is not its practice folder\'s:', e)
  }
  return [...out.values()]
}

/** The entries whose data is still to be deleted (an older file of bare keys can't be checked, so it is ignored). */
async function readPending(userData: string): Promise<PracticeKey[]> {
  const raw = await readJson<unknown>(join(userData, CLEANUP_FILE), { v: 2, items: [] }).catch(() => null)
  const o = raw as { v?: unknown; items?: unknown } | null
  if (!o || o.v !== 2 || !Array.isArray(o.items)) return []
  return o.items.filter((x): x is PracticeKey => !!x && typeof x === 'object' && typeof (x as PracticeKey).key === 'string' && typeof (x as PracticeKey).folder === 'string')
}

let pendingQueue: Promise<unknown> = Promise.resolve()

/** Changes the pending list in turn (Remove and the start-up clean-up may run together). */
function changePending(userData: string, fn: (pending: Map<string, PracticeKey>) => void): Promise<void> {
  const next = pendingQueue
    .catch(() => undefined)
    .then(async () => {
      const pending = new Map((await readPending(userData)).map((e) => [e.key, e] as const))
      const before = JSON.stringify([...pending.values()])
      fn(pending)
      if (JSON.stringify([...pending.values()]) === before) return
      if (pending.size) await writeJsonAtomic(join(userData, CLEANUP_FILE), { v: 2, items: [...pending.values()] })
      else await fs.rm(join(userData, CLEANUP_FILE), { force: true })
    })
  pendingQueue = next
  return next
}

/**
 * Deletes the data of each practice folder (entries checked with checkedKeys first); the ones that fail are logged and
 * kept for the next start. Returns the failed keys.
 */
export async function forgetKeys(userData: string, practiceRoot: string, entries: Iterable<PracticeKey>, forget: ForgetFn = forgetProjectKey): Promise<string[]> {
  const failed: PracticeKey[] = []
  const done: string[] = []
  for (const e of checkedKeys(practiceRoot, entries)) {
    try {
      await forget(userData, e.key)
      done.push(e.key)
    } catch (err) {
      console.error(`[coding] could not delete the app's data of a practice folder (${e.key}); it is tried again at the next start:`, err)
      failed.push(e)
    }
  }
  await changePending(userData, (pending) => {
    for (const k of done) pending.delete(k)
    for (const e of failed) pending.set(e.key, e)
  }).catch((err) => console.error('[coding] could not note the practice data still to delete:', err))
  return failed.map((e) => e.key)
}

/** At app start: tries again to delete the data that could not be deleted before (checked again). Returns the keys still failing. */
export async function retryPendingForget(userData: string, practiceRoot: string, forget: ForgetFn = forgetProjectKey): Promise<string[]> {
  const pending = await readPending(userData)
  if (!pending.length) return []
  const ok = new Set(checkedKeys(practiceRoot, pending).map((e) => e.key))
  // Entries that fail the check are dropped from the file, never deleted by.
  if (ok.size < pending.length) await changePending(userData, (p) => {
    for (const k of [...p.keys()]) if (!ok.has(k)) p.delete(k)
  }).catch(() => undefined)
  return forgetKeys(userData, practiceRoot, pending, forget)
}

/** The folder the practice root's parents are checked up to: the app's data folder when the root is inside it. */
const anchorOf = (userData: string, practiceRoot: string): string => (strictlyInside(userData, practiceRoot) ? userData : dirname(resolve(practiceRoot)))

/**
 * Deletes one run's folders (`<practiceRoot>/<runId>`) and the app's data for each task folder: the keys recorded when
 * the folders were made (`keys`) and those of the folders found there. Refuses a root or run folder that is a link.
 */
export async function removeRunFolders(userData: string, practiceRoot: string, runId: string, opts: { keys?: PracticeKey[]; forget?: ForgetFn } = {}): Promise<void> {
  const runDir = join(practiceRoot, runId)
  if (!strictlyInside(practiceRoot, runDir) || runId.includes('/') || runId.includes('\\') || runId.startsWith('.')) throw new Error('Not a practice run folder.')
  await notALink(practiceRoot, 'The practice folder')
  await notALink(runDir, "The run's folder")
  const rootSt = await lstatOrNull(practiceRoot)
  const keys: PracticeKey[] = [...(opts.keys ?? [])]
  const st = await lstatOrNull(runDir)
  if (st?.isDirectory()) {
    for (const name of await fs.readdir(runDir).catch(() => [] as string[])) keys.push({ key: projectKey(join(runDir, name)), folder: join(runDir, name) })
  }
  await forgetKeys(userData, practiceRoot, keys, opts.forget)
  if (!st || !rootSt) return
  // Checked again after the (slow) data deletes: the root and the run folder must still be the ones first seen.
  const rootNow = await lstatOrNull(practiceRoot)
  const runNow = await lstatOrNull(runDir)
  if (!rootNow || !same(rootSt, rootNow) || rootNow.isSymbolicLink()) throw new Error('The practice folder changed while its run was being deleted, so it was left alone.')
  if (!runNow) return
  if (!same(st, runNow) || runNow.isSymbolicLink()) throw new Error("The run's folder changed while it was being deleted, so it was left alone.")
  // The root is checked against what was seen at the start, not trusted afresh.
  await removeInside(practiceRoot, runDir, { rootSt, anchor: anchorOf(userData, practiceRoot) })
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
  keysOf?: (runId: string) => PracticeKey[]
  /** The runs the store knows (with their checked keys): an old one whose folder is gone still has its data deleted. */
  runs?: () => Array<{ id: string; startedAt: number; keys: PracticeKey[]; done: boolean }>
  /** The open project's folder: a run folder holding it is left alone. */
  openProject?: () => string | null
  forget?: ForgetFn
}): Promise<Set<string>> {
  const gone = new Set<string>()
  await retryPendingForget(opts.userData, opts.practiceRoot, opts.forget)
  const maxAge = opts.maxAgeMs ?? PRACTICE_MAX_AGE_MS
  const top = await fs.lstat(opts.practiceRoot).catch(() => null)
  // The root itself is never a link: then nothing is touched.
  if (top?.isSymbolicLink() || (top && !top.isDirectory())) return gone
  const names = top ? await fs.readdir(opts.practiceRoot) : []
  // Old runs whose whole folder is gone already (deleted by hand): only their recorded data is left to delete.
  const present = new Set(names.map((n) => normPath(join(opts.practiceRoot, n))))
  for (const run of opts.runs?.() ?? []) {
    if (run.done || opts.now - run.startedAt <= maxAge || present.has(normPath(join(opts.practiceRoot, run.id)))) continue
    const failed = await forgetKeys(opts.userData, opts.practiceRoot, run.keys, opts.forget)
    if (!failed.length) gone.add(run.id)
  }
  for (const name of names) {
    const p = join(opts.practiceRoot, name)
    const st = await fs.lstat(p).catch(() => null)
    if (!st) continue
    const at = opts.startedAt?.(name) ?? st.mtimeMs
    if (opts.now - at <= maxAge) continue
    const open = opts.openProject?.()
    if (open && insideRoot(p, open)) continue
    try {
      if (st.isDirectory() && !st.isSymbolicLink()) await removeRunFolders(opts.userData, opts.practiceRoot, name, { keys: opts.keysOf?.(name), forget: opts.forget })
      // A link where a run folder should be: removed as a link, never followed.
      else await removeInside(opts.practiceRoot, p, { anchor: anchorOf(opts.userData, opts.practiceRoot), ...(top ? { rootSt: top } : {}) })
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
