// The handlers of files:list and files:read: the phone's read-only Files tab. The phone is not trusted: every check is
// made here, on every call (a direct call with a path the listing marked blocked or skipped fails the same way).
//  - The project must be the open one, opened on this computer at least once, and not a drive, the user folder (or a
//    folder above it), one of its well-known folders or anything in AppData.
//  - Paths are relative to the project; no "..", no links that lead out, no ":" (Windows file streams), no device names.
//  - Sensitive names (keys, secrets, .env, .git, ...) are blocked on every part of the path inside the project, both as
//    given and as Windows really names it (8.3 short names like SECRE~1 are expanded by the real path).
import { promises as fs, realpath as realpathCb } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { FileDiff, ProjectFileContent, ProjectFileEntry, ProjectFileListing } from '@shared/types'
import { SKIP_DIRS } from '../agent/fileTools'
import { fileUrlInside } from '../agent/pageCheck'
import { isInside, PathError, resolveInProject } from '../agent/pathGuard'

/** Files larger than this are not read. */
export const MAX_READ_BYTES = 1_048_576
/** A NUL byte in this many first bytes makes a file binary (the diff view looks at the first 8000). */
const BINARY_SNIFF_BYTES = 8192
/** A listing holds at most this many entries. */
export const MAX_LIST_ENTRIES = 2000
/** A folder is read no further than this many entries (a huge folder is never read whole); the listing then says it is cut. */
export const MAX_SCAN_ENTRIES = 5000
/** Paths from the phone longer than this, or with a part longer than MAX_PART_CHARS, are refused before any other work. */
export const MAX_PATH_CHARS = 1024
export const MAX_PART_CHARS = 255

/**
 * A sentence of this module's own, safe to show on the phone (no absolute paths). Anything else thrown while listing
 * or reading (a raw file-system error) is logged here and replaced by a plain "Can't open" (see `plainErrors`).
 */
class PlainError extends Error {}

export interface ProjectFileDeps {
  /** The open project's session for this path; throws "That project is not open." for any other. */
  session: (projectPath: string) => { root: string }
  /** Whether the project's recent-list entry says it was opened on this computer (no entry: false). */
  openedHere: (root: string) => Promise<boolean>
  /** The user's home folder (tests give their own). */
  home?: () => string
}

const USER_FOLDER = "Your user folder can't be browsed from the phone. Open a project folder inside it instead."
const DRIVE = "A whole drive can't be browsed from the phone. Open a project folder instead."
const NOT_HERE = 'Open this project once on the computer to browse its files from the phone.'
const SENSITIVE_ROOT = "This project is in a folder that may hold keys or passwords, so it can't be browsed from the phone."
const NOT_OPEN = 'That project is not open.'

/** The home's well-known folders (also inside a OneDrive folder, where Windows may move them). */
const WELL_KNOWN = new Set(['desktop', 'documents', 'downloads', 'pictures', 'music', 'videos', 'appdata'])

/** A name as Windows matches it: lower case, without dots and spaces at the end (a loop: linear on any input). */
const plain = (name: string): string => {
  let end = name.length
  while (end > 0 && (name[end - 1] === '.' || name[end - 1] === ' ')) end--
  return name.slice(0, end).toLowerCase()
}

const BLOCKED_NAMES = new Set(['.env', '.ssh', '.aws', '.gnupg', '.git', '.npmrc', '.netrc'])

/** More names of key and secret files, as in Save to GitHub's own list. */
const BLOCKED_FILES = /\.(env|jks|keystore|ppk|p8|kdbx|tfvars)$|\.tfstate(\.|$)|^service-account.*\.json$|^\.(envrc|dev\.vars|pypirc|yarnrc\.yml)$/

/** The exact sensitive names (.ssh, .aws, .env.local, ...), without the word rules ("token", "secret", ...). */
const isSensitiveFolderName = (name: string): boolean => {
  const n = plain(name)
  return BLOCKED_NAMES.has(n) || n.startsWith('.env.')
}

/** A sensitive file or folder name: shown in listings, never opened from the phone. */
export function isBlockedName(name: string): boolean {
  const n = plain(name)
  return (
    BLOCKED_NAMES.has(n) ||
    n.startsWith('.env.') ||
    /\.(pem|key|pfx|p12)$/.test(n) ||
    BLOCKED_FILES.test(n) ||
    n.startsWith('id_') ||
    /secret|credential|token|password/.test(n)
  )
}

const isSkippedName = (name: string): boolean => SKIP_DIRS.has(plain(name))

const DEVICE = /^(con|prn|aux|nul|com[0-9]|lpt[0-9]|conin\$|conout\$)(\..*)?$/i

/** Throws for a part Windows treats specially: a ":" (file streams) or a device name, with any extension. */
function checkPart(part: string, raw: string): void {
  if (part.includes(':')) throw new PathError(`"${raw}" has a ":" in it, which Windows uses for hidden file streams, so it can't be opened.`)
  if (DEVICE.test(plain(part))) throw new PathError(`"${raw}" uses a name Windows keeps for devices (${part}), so it can't be opened.`)
}

const sameFolder = (a: string, b: string): boolean => resolve(a).toLowerCase() === resolve(b).toLowerCase()

/** The real path as Windows names it (links, junctions and 8.3 short names resolved). */
const realNative = (p: string): Promise<string> =>
  new Promise((ok, fail) => realpathCb.native(p, (err, real) => (err ? fail(err) : ok(real))))

/** Throws when the project folder is one the phone may never browse (see the file's comment). */
export async function checkReadableRoot(root: string, home: string): Promise<void> {
  const roots = [resolve(root)]
  const realRoot = await realNative(root).catch(() => null)
  if (realRoot) roots.push(resolve(realRoot))
  const homes = [resolve(home)]
  const realHome = await realNative(home).catch(() => null)
  if (realHome) homes.push(resolve(realHome))
  for (const r of roots) {
    if (dirname(r) === r) throw new PlainError(DRIVE)
    for (const h of homes) {
      // The home itself, or a folder above it (that holds it).
      if (isInside(r, h)) throw new PlainError(USER_FOLDER)
      if (isInside(join(h, 'AppData'), r)) throw new PlainError(USER_FOLDER)
      const parent = dirname(r)
      const name = basename(r).toLowerCase()
      const known = WELL_KNOWN.has(plain(name))
      if (sameFolder(parent, h) && (known || name.startsWith('onedrive'))) throw new PlainError(USER_FOLDER)
      if (known && sameFolder(dirname(parent), h) && basename(parent).toLowerCase().startsWith('onedrive')) throw new PlainError(USER_FOLDER)
      // A folder like ~/.ssh, ~/.aws or one inside them. The folders above the project count with every rule; the
      // project folder's own name only with the exact names (a project called "token-counter" is fine).
      if (isInside(h, r)) {
        const parts = relative(h, r).split(sep).filter(Boolean)
        if (parts.slice(0, -1).some(isBlockedName) || isSensitiveFolderName(parts[parts.length - 1] ?? '')) throw new PlainError(SENSITIVE_ROOT)
      }
    }
  }
}

interface Target {
  /** Relative to the project, with forward slashes ("" = the project folder). */
  rel: string
  /** The real path on disk (links and short names resolved). */
  real: string
  realRoot: string
  /** A part of the path is a sensitive name. */
  blocked: boolean
}

/** Checks a path the phone gave and finds it on disk. Blocked paths are found out before the disk is touched. */
async function locate(root: string, input: unknown, what: 'folder' | 'file'): Promise<Target> {
  if (typeof input !== 'string') throw new PathError('The path must be text, like "src/main.js".')
  // Before any other work: a long path or name costs nothing more than this.
  if (input.length > MAX_PATH_CHARS) throw new PathError(`The path is too long (over ${MAX_PATH_CHARS} characters).`)
  if (input.includes('\0')) throw new PathError('The path is not valid.')
  const inputParts = input.split(/[\\/]/)
  if (inputParts.some((p) => p.length > MAX_PART_CHARS)) throw new PathError(`A name in the path is too long (over ${MAX_PART_CHARS} characters).`)
  if (isAbsolute(input) || /^[\\/]/.test(input) || /^[a-z]:/i.test(input)) {
    throw new PathError('Give a path inside the project, like "src/main.js", not a full path.')
  }
  for (const part of inputParts) checkPart(part, input)
  const { abs, rel } = await resolveInProject(root, input)
  const parts = rel === '' ? [] : rel.split('/')
  for (const part of parts) checkPart(part, input)
  if (what === 'file' && rel === '') throw new PathError('Give a file inside the project, not the project folder.')
  // Inside the project only: the project folder's own name never counts.
  const dirParts = what === 'folder' ? parts : parts.slice(0, -1)
  if (parts.some(isBlockedName)) return { rel, real: abs, realRoot: root, blocked: true }
  if (dirParts.some(isSkippedName)) throw new PathError(`"${rel}" is inside an installed or generated folder, which isn't shown.`)

  const realRoot = await realNative(root)
  let real: string
  try {
    real = await realNative(abs)
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ENOTDIR') throw new PathError(`"${rel}" doesn't exist.`)
    throw e
  }
  if (!isInside(realRoot, real)) throw new PathError(`"${rel}" leads outside the project folder through a link, so it can't be opened.`)
  const realRel = relative(realRoot, real)
  const realParts = realRel === '' ? [] : realRel.split(sep)
  if (realParts.some(isBlockedName)) return { rel, real, realRoot, blocked: true }
  const realDirParts = what === 'folder' ? realParts : realParts.slice(0, -1)
  if (realDirParts.some(isSkippedName)) throw new PathError(`"${rel}" is inside an installed or generated folder, which isn't shown.`)
  return { rel, real, realRoot, blocked: false }
}

/**
 * Whether a page whose picture goes to the phone (run:screenshot) may load this file: address: only a file that is really
 * inside the project, with no sensitive name on the way, as given and as Windows really names it. Folders are refused (the
 * browser would show a list of their files) and Windows shortcuts too (it would open what they point at). Installed and
 * generated folders are fine here: a built page is often in one (dist).
 */
export async function pageFileAllowed(root: string, url: string): Promise<boolean> {
  try {
    // First by path: a network path is refused before the disk is asked about it.
    if (!(await fileUrlInside(url, root))) return false
    const path = fileURLToPath(new URL(url))
    const [realRoot, real] = await Promise.all([realNative(root), realNative(path)])
    if (!isInside(realRoot, real)) return false
    const parts = relative(realRoot, real).split(sep)
    for (const base of [root, realRoot]) if (isInside(base, path)) parts.push(...relative(base, path).split(sep))
    if (parts.some((p) => isBlockedName(p) || p.includes(':') || DEVICE.test(plain(p)) || plain(p).endsWith('.lnk'))) return false
    return (await fs.stat(real)).isFile()
  } catch {
    // Not there, or not readable: there is nothing to show either way.
    return false
  }
}

const byName = (a: ProjectFileEntry, b: ProjectFileEntry): number => {
  if (a.kind !== b.kind) return a.kind === 'folder' ? -1 : 1
  const x = a.name.toLowerCase()
  const y = b.name.toLowerCase()
  return x < y ? -1 : x > y ? 1 : a.name < b.name ? -1 : a.name > b.name ? 1 : 0
}

/** Runs `work`; a raw error (not PathError nor this module's own sentence) is logged and becomes a plain "Can't open". */
async function plainErrors<T>(what: unknown, work: () => Promise<T>): Promise<T> {
  try {
    return await work()
  } catch (e) {
    if (e instanceof PathError || e instanceof PlainError) throw e
    console.error('[files] ', e)
    // `what` is the phone's own relative path (full paths are refused before the disk is touched).
    const shown = typeof what === 'string' && what.length <= MAX_PATH_CHARS ? what : ''
    throw new PlainError(shown ? `Can't open "${shown}".` : "Can't open the project folder.")
  }
}

export function projectFileHandlers(deps: ProjectFileDeps) {
  /** The open project's folder for `projectPath`, or "That project is not open." (whatever the session lookup threw). */
  const openRoot = (projectPath: string): string => {
    try {
      return deps.session(projectPath).root
    } catch {
      throw new PlainError(NOT_OPEN)
    }
  }

  /** The open project's folder, once every project-level check passed. */
  const project = async (projectPath: unknown): Promise<string> => {
    if (typeof projectPath !== 'string' || !projectPath || projectPath.length > 32767 || projectPath.includes('\0')) {
      throw new PlainError('The project path is missing or not valid.')
    }
    const root = openRoot(projectPath)
    await checkReadableRoot(root, (deps.home ?? homedir)())
    if (!(await deps.openedHere(root))) throw new PlainError(NOT_HERE)
    return root
  }

  /** After the awaits, just before answering: the project may have been closed or switched meanwhile. */
  const stillOpen = (projectPath: unknown, root: string): void => {
    if (!sameFolder(openRoot(projectPath as string), root)) throw new PlainError(NOT_OPEN)
  }

  /** files:list: the folder's entries, read no further than MAX_SCAN_ENTRIES; links resolved only for those returned. */
  const list = async (projectPath: unknown, dir: unknown): Promise<ProjectFileListing> => {
    const root = await project(projectPath)
    const t = await locate(root, dir, 'folder')
    if (t.blocked) throw new PlainError(`"${t.rel}" may hold keys or passwords, so it can't be opened from the phone.`)
    const st = await fs.stat(t.real)
    if (!st.isDirectory()) throw new PlainError(`"${t.rel}" is not a folder.`)
    const entries: Array<ProjectFileEntry & { link?: boolean }> = []
    let more = false
    // `for await` closes the folder handle on break and on error.
    for await (const d of await fs.opendir(t.real)) {
      if (entries.length >= MAX_SCAN_ENTRIES) {
        more = true
        break
      }
      // A link (or junction) is sorted as a file until it is resolved below.
      const e: ProjectFileEntry & { link?: boolean } = { name: d.name, kind: d.isDirectory() && !d.isSymbolicLink() ? 'folder' : 'file' }
      if (d.isSymbolicLink()) e.link = true
      entries.push(e)
    }
    entries.sort(byName)
    const kept = entries.slice(0, MAX_LIST_ENTRIES)
    const out: ProjectFileEntry[] = []
    for (const { link, ...e } of kept) {
      if (link) {
        // A link counts as a folder only when it leads to one inside the project; anything else is shown as a file
        // without a size, and opening it goes through the same checks (which refuse links out).
        const target = await realNative(join(t.real, e.name)).catch(() => null)
        if (target && isInside(t.realRoot, target)) {
          const ts = await fs.stat(target).catch(() => null)
          if (ts?.isDirectory()) e.kind = 'folder'
        }
      } else if (e.kind === 'file') {
        const ls = await fs.lstat(join(t.real, e.name)).catch(() => null)
        if (ls) e.size = ls.size
      }
      if (isBlockedName(e.name)) e.blocked = true
      if (e.kind === 'folder' && isSkippedName(e.name)) e.skipped = true
      out.push(e)
    }
    // Links that turned out to be folders go with the folders.
    out.sort(byName)
    stillOpen(projectPath, root)
    return { dir: t.rel, entries: out, ...(more || entries.length > kept.length ? { truncated: true as const } : {}) }
  }

  /** files:read: one file of at most MAX_READ_BYTES, as text (or why it isn't shown). */
  const read = async (projectPath: unknown, path: unknown): Promise<ProjectFileContent> => {
    const root = await project(projectPath)
    const t = await locate(root, path, 'file')
    if (t.blocked) {
      stillOpen(projectPath, root)
      return { path: t.rel, size: 0, kind: 'blocked' }
    }
    const content = await readFile(t)
    stillOpen(projectPath, root)
    return content
  }

  return {
    /** The open project's folder once every project-level check passed, for run:screenshot; `stillOpen` after its waits. */
    root: (projectPath: unknown): Promise<string> => plainErrors('', () => project(projectPath)),
    stillOpen,
    list: (projectPath: unknown, dir: unknown): Promise<ProjectFileListing> => plainErrors(dir, () => list(projectPath, dir)),
    read: (projectPath: unknown, path: unknown): Promise<ProjectFileContent> => plainErrors(path, () => read(projectPath, path))
  }
}

/** Reads a located file (not blocked) from one handle. */
async function readFile(t: Target): Promise<ProjectFileContent> {
  const fh = await fs.open(t.real, 'r').catch((e: NodeJS.ErrnoException) => {
    throw e.code === 'EISDIR' ? new PlainError(`"${t.rel}" is not a file.`) : e
  })
  try {
    const st = await fh.stat()
    if (!st.isFile()) throw new PlainError(`"${t.rel}" is not a file.`)
    if (st.size > MAX_READ_BYTES) return { path: t.rel, size: st.size, kind: 'tooLarge' }
    // Read from the same handle, never more than the size seen (the file may grow meanwhile).
    const buf = Buffer.alloc(st.size)
    let got = 0
    while (got < buf.length) {
      const { bytesRead } = await fh.read(buf, got, buf.length - got, got)
      if (bytesRead === 0) break
      got += bytesRead
    }
    const bytes = buf.subarray(0, got)
    if (bytes.subarray(0, BINARY_SNIFF_BYTES).includes(0)) return { path: t.rel, size: got, kind: 'binary' }
    return { path: t.rel, size: got, kind: 'text', text: bytes.toString('utf8') }
  } finally {
    await fh.close().catch(() => undefined)
  }
}

/** What a task record needs for checkPhoneDiff. */
export interface DiffTask {
  id: string
  files: ReadonlyArray<{ path: string }>
}

/**
 * files:diff asked from the phone: only a file the task changed, never a sensitive one. The path is resolved the way
 * the diff resolves it (resolveInProject trims spaces and quotes), and that resolved path is what is compared with the
 * task's files (resolved the same way), checked for sensitive names (as given and as Windows really names it) and
 * returned: the diff then reads exactly that path. The window is not asked through here.
 */
export async function checkPhoneDiff(root: string, tasks: ReadonlyArray<DiffTask>, taskId: unknown, rel: unknown): Promise<string> {
  if (typeof taskId !== 'string' || typeof rel !== 'string') throw new PathError('The task and the file must be given as text.')
  if (rel.length > MAX_PATH_CHARS) throw new PathError(`The path is too long (over ${MAX_PATH_CHARS} characters).`)
  if (rel.split(/[\\/]/).some((p) => p.length > MAX_PART_CHARS)) throw new PathError(`A name in the path is too long (over ${MAX_PART_CHARS} characters).`)
  if (rel.includes('\0')) throw new PathError('The path is not valid.')
  const task = tasks.find((t) => t.id === taskId)
  if (!task) throw new PlainError("That task isn't in this project's history any more.")
  const target = await resolveInProject(root, rel)
  // The diff resolves the path again: it must come out the same (a path like '""x""' would lose a second pair of quotes).
  if ((await resolveInProject(root, target.rel)).rel !== target.rel) throw new PathError('The path is not valid.')
  const notChanged = new PlainError(`"${target.rel}" isn't one of the files that task changed.`)
  if (target.rel === '') throw notChanged
  let found = false
  for (const f of task.files) {
    const recorded = await resolveInProject(root, f.path).catch(() => null)
    if (recorded && recorded.rel === target.rel) {
      found = true
      break
    }
  }
  if (!found) throw notChanged
  const blocked = new PlainError(`"${target.rel}" may hold keys or passwords, so it can't be opened from the phone.`)
  if (target.rel.split('/').some(isBlockedName)) throw blocked
  const real = await realNative(target.abs).catch(() => null)
  const realRoot = real ? await realNative(root).catch(() => null) : null
  if (real && realRoot && isInside(realRoot, real)) {
    const realRel = relative(realRoot, real)
    if (realRel.split(sep).some(isBlockedName)) throw blocked
  }
  return target.rel
}

/** The session files:diff works on: its folder, its tasks and its diff. */
export interface DiffSession {
  root: string
  data: { tasks: ReadonlyArray<DiffTask> }
  diff: (taskId: string, rel: string) => Promise<FileDiff>
}

/**
 * files:diff from the phone: checkPhoneDiff, the diff of the path it returns, and a last check that the same session
 * is still the open one. Errors are plain sentences only (anything else is logged here and answered generically).
 */
export function phoneDiff(session: (projectPath: string) => DiffSession, projectPath: unknown, taskId: unknown, rel: unknown): Promise<FileDiff> {
  return plainErrors(rel, async () => {
    if (typeof projectPath !== 'string' || !projectPath || projectPath.length > 32767) throw new PlainError('The project path is missing or not valid.')
    const current = (): DiffSession | null => {
      try {
        return session(projectPath)
      } catch {
        return null
      }
    }
    const s = current()
    if (!s) throw new PlainError(NOT_OPEN)
    try {
      const path = await checkPhoneDiff(s.root, s.data.tasks, taskId, rel)
      const out = await s.diff(taskId as string, path)
      if (current() !== s) throw new PlainError(NOT_OPEN)
      return out
    } catch (e) {
      // Closed or switched meanwhile (the session's own "was closed" included): said plainly.
      if (current() !== s) throw new PlainError(NOT_OPEN)
      throw e
    }
  })
}
