// Deleting coding practice folders, and what the app keeps per practice folder (its project file, Undo snapshots,
// backups and attachments). Only ever inside the app's own folders: real paths are checked, and links (symlinks and
// junctions) are removed as links, never followed, so whatever they point at survives.
import { promises as fs } from 'node:fs'
import { basename, dirname, join, relative, resolve, sep } from 'node:path'
import { projectKey } from './store'

/** Practice runs older than this have their folders deleted at app start. */
export const PRACTICE_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000

const norm = (p: string): string => resolve(p).toLowerCase()

/** True when `p` is `root` or inside it (case ignored, as on Windows). */
export function insideRoot(root: string, p: string): boolean {
  const rel = relative(norm(root), norm(p))
  return rel === '' || (!rel.startsWith('..') && !rel.startsWith(sep) && !/^[a-z]:/i.test(rel))
}

const strictlyInside = (root: string, p: string): boolean => insideRoot(root, p) && norm(root) !== norm(p)

/** Removes a link itself (a file symlink, a directory symlink or a junction), never what it points at. */
async function removeLink(p: string): Promise<void> {
  try {
    await fs.unlink(p)
  } catch {
    // A directory symlink or junction on Windows is removed with rmdir (which never removes the target's files).
    await fs.rmdir(p)
  }
}

async function removeFile(p: string): Promise<void> {
  try {
    await fs.unlink(p)
  } catch (e) {
    // Git makes its object files read-only.
    if ((e as NodeJS.ErrnoException).code !== 'EPERM' && (e as NodeJS.ErrnoException).code !== 'EACCES') throw e
    await fs.chmod(p, 0o666)
    await fs.unlink(p)
  }
}

/** Walks down without following links: links are removed as links, folders emptied then removed, files deleted. */
async function removeWalk(p: string): Promise<void> {
  const st = await fs.lstat(p).catch(() => null)
  if (!st) return
  if (st.isSymbolicLink()) return removeLink(p)
  if (st.isDirectory()) {
    for (const name of await fs.readdir(p)) await removeWalk(join(p, name))
    await fs.rmdir(p)
    return
  }
  await removeFile(p)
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

/** The app's files for one project folder that was opened as a practice project. */
export async function forgetProjectData(userData: string, projectPath: string): Promise<void> {
  const key = projectKey(projectPath)
  await removeInside(join(userData, 'projects'), join(userData, 'projects', `${key}.json`)).catch(() => undefined)
  for (const [dir, name] of [
    ['snapshots', `${key}.git`],
    ['backups', key],
    ['attachments', key]
  ] as const) {
    await removeInside(join(userData, dir), join(userData, dir, name)).catch(() => undefined)
  }
}

/** Deletes one run's folders (`<practiceRoot>/<runId>`) and the app's data for each task folder in it. */
export async function removeRunFolders(userData: string, practiceRoot: string, runId: string): Promise<void> {
  const runDir = join(practiceRoot, runId)
  if (!strictlyInside(practiceRoot, runDir) || runId.includes('/') || runId.includes('\\') || runId.startsWith('.')) throw new Error('Not a practice run folder.')
  const st = await fs.lstat(runDir).catch(() => null)
  if (!st) return
  if (st.isDirectory()) {
    for (const name of await fs.readdir(runDir).catch(() => [] as string[])) await forgetProjectData(userData, join(runDir, name))
  }
  await removeInside(practiceRoot, runDir)
}

/**
 * At app start: deletes the run folders under `practiceRoot` older than `maxAgeMs` (by the run's start when the
 * store knows it, else by the folder's time), with their project data. Returns the ids of the runs deleted.
 */
export async function cleanupPractice(opts: { userData: string; practiceRoot: string; now: number; maxAgeMs?: number; startedAt?: (runId: string) => number | undefined }): Promise<Set<string>> {
  const gone = new Set<string>()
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
      if (st.isDirectory() && !st.isSymbolicLink()) await removeRunFolders(opts.userData, opts.practiceRoot, name)
      else await removeInside(opts.practiceRoot, p)
      gone.add(name)
    } catch (e) {
      console.error('[coding] could not delete an old practice folder:', e)
    }
  }
  return gone
}
