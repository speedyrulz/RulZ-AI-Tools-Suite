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
import type { ProjectFileContent, ProjectFileEntry, ProjectFileListing } from '@shared/types'
import { SKIP_DIRS } from '../agent/fileTools'
import { isInside, PathError, resolveInProject } from '../agent/pathGuard'

/** Files larger than this are not read. */
export const MAX_READ_BYTES = 1_048_576
/** A NUL byte in this many first bytes makes a file binary (the diff view looks at the first 8000). */
const BINARY_SNIFF_BYTES = 8192
/** A listing holds at most this many entries. */
export const MAX_LIST_ENTRIES = 2000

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

/** The home's well-known folders (also inside a OneDrive folder, where Windows may move them). */
const WELL_KNOWN = new Set(['desktop', 'documents', 'downloads', 'pictures', 'music', 'videos', 'appdata'])

/** A name as Windows matches it: lower case, without dots and spaces at the end. */
const plain = (name: string): string => name.toLowerCase().replace(/[. ]+$/, '')

const BLOCKED_NAMES = new Set(['.env', '.ssh', '.aws', '.gnupg', '.git', '.npmrc', '.netrc'])

/** A sensitive file or folder name: shown in listings, never opened from the phone. */
export function isBlockedName(name: string): boolean {
  const n = plain(name)
  return (
    BLOCKED_NAMES.has(n) ||
    n.startsWith('.env.') ||
    /\.(pem|key|pfx|p12)$/.test(n) ||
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
    if (dirname(r) === r) throw new Error(DRIVE)
    for (const h of homes) {
      // The home itself, or a folder above it (that holds it).
      if (isInside(r, h)) throw new Error(USER_FOLDER)
      if (isInside(join(h, 'AppData'), r)) throw new Error(USER_FOLDER)
      const parent = dirname(r)
      const name = basename(r).toLowerCase()
      const known = WELL_KNOWN.has(plain(name))
      if (sameFolder(parent, h) && (known || name.startsWith('onedrive'))) throw new Error(USER_FOLDER)
      if (known && sameFolder(dirname(parent), h) && basename(parent).toLowerCase().startsWith('onedrive')) throw new Error(USER_FOLDER)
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
  if (input.length > 32767 || input.includes('\0')) throw new PathError('The path is not valid.')
  if (isAbsolute(input) || /^[\\/]/.test(input) || /^[a-z]:/i.test(input)) {
    throw new PathError('Give a path inside the project, like "src/main.js", not a full path.')
  }
  for (const part of input.split(/[\\/]/)) checkPart(part, input)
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

const byName = (a: ProjectFileEntry, b: ProjectFileEntry): number => {
  if (a.kind !== b.kind) return a.kind === 'folder' ? -1 : 1
  const x = a.name.toLowerCase()
  const y = b.name.toLowerCase()
  return x < y ? -1 : x > y ? 1 : a.name < b.name ? -1 : a.name > b.name ? 1 : 0
}

export function projectFileHandlers(deps: ProjectFileDeps) {
  /** The open project's folder, once every project-level check passed. */
  const project = async (projectPath: unknown): Promise<string> => {
    if (typeof projectPath !== 'string' || !projectPath || projectPath.length > 32767 || projectPath.includes('\0')) {
      throw new Error('The project path is missing or not valid.')
    }
    const root = deps.session(projectPath).root
    await checkReadableRoot(root, (deps.home ?? homedir)())
    if (!(await deps.openedHere(root))) throw new Error(NOT_HERE)
    return root
  }

  return {
    list: async (projectPath: unknown, dir: unknown): Promise<ProjectFileListing> => {
      const root = await project(projectPath)
      const t = await locate(root, dir, 'folder')
      if (t.blocked) throw new Error(`"${t.rel}" may hold keys or passwords, so it can't be opened from the phone.`)
      const st = await fs.stat(t.real)
      if (!st.isDirectory()) throw new Error(`"${t.rel}" is not a folder.`)
      const dirents = await fs.readdir(t.real, { withFileTypes: true })
      const entries: Array<ProjectFileEntry & { link?: boolean }> = []
      for (const d of dirents) {
        let kind: 'file' | 'folder' = d.isDirectory() ? 'folder' : 'file'
        const link = d.isSymbolicLink()
        if (link) {
          // A link (or junction) counts as a folder only when it leads to one inside the project; anything else is shown
          // as a file without a size, and opening it goes through the same checks (which refuse links out).
          kind = 'file'
          const target = await realNative(join(t.real, d.name)).catch(() => null)
          if (target && isInside(t.realRoot, target)) {
            const ts = await fs.stat(target).catch(() => null)
            if (ts?.isDirectory()) kind = 'folder'
          }
        }
        const e: ProjectFileEntry & { link?: boolean } = { name: d.name, kind }
        if (link) e.link = true
        if (isBlockedName(d.name)) e.blocked = true
        if (kind === 'folder' && isSkippedName(d.name)) e.skipped = true
        entries.push(e)
      }
      entries.sort(byName)
      const kept = entries.slice(0, MAX_LIST_ENTRIES)
      const out: ProjectFileEntry[] = []
      for (const { link, ...e } of kept) {
        if (e.kind === 'file' && !link) {
          const ls = await fs.lstat(join(t.real, e.name)).catch(() => null)
          if (ls) e.size = ls.size
        }
        out.push(e)
      }
      return { dir: t.rel, entries: out, ...(entries.length > kept.length ? { truncated: true as const } : {}) }
    },

    read: async (projectPath: unknown, path: unknown): Promise<ProjectFileContent> => {
      const root = await project(projectPath)
      const t = await locate(root, path, 'file')
      if (t.blocked) return { path: t.rel, size: 0, kind: 'blocked' }
      const fh = await fs.open(t.real, 'r').catch((e: NodeJS.ErrnoException) => {
        throw e.code === 'EISDIR' ? new Error(`"${t.rel}" is not a file.`) : e
      })
      try {
        const st = await fh.stat()
        if (!st.isFile()) throw new Error(`"${t.rel}" is not a file.`)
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
  }
}
