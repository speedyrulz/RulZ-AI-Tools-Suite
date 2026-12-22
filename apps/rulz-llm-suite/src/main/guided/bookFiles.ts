// Guided writing S4 (12.7): zipping, the folder rules, names and the no-replace publish of the book files.
// Plain functions; paths come from main, which has already checked the request. No Electron.

import { createHash, randomBytes } from 'node:crypto'
import { constants as fsConstants, promises as fsp, readdirSync, realpathSync, statSync, mkdirSync } from 'node:fs'
import { basename, isAbsolute, join, relative } from 'node:path'
import { zipSync, type Zippable } from 'fflate'
import { slugify } from '@shared/novelOutline'
import {
  docxParts,
  epubParts,
  markdownBook,
  plainTextBook,
  type Book,
  type BookPart
} from '@shared/guidedBook'
import { GUIDED_BOOK_FORMATS, type GuidedBookFormat } from '@shared/guided'

export const BOOK_FOLDER_MESSAGE = 'Choose a folder outside the project, or its Exports folder.'
export const BOOK_NO_NAME_MESSAGE = 'Could not find a free file name in that folder.'
export const BOOK_MAX_SUFFIX_TRIES = 20

const EXTENSION: Record<GuidedBookFormat, string> = { markdown: 'md', text: 'txt', docx: 'docx', epub: 'epub' }
const LABEL: Record<GuidedBookFormat, string> = { markdown: 'Markdown file', text: 'text file', docx: 'Word file', epub: 'EPUB' }

export class BookExportError extends Error {
  /** Warnings that go with the failure (a part-written file that was left in the folder). */
  warnings: string[] = []
}

/** A file was created but its identity could not be read, so it was not removed. */
class LeftFile extends Error {
  constructor(
    readonly file: string,
    readonly original: unknown
  ) {
    super(original instanceof Error ? original.message : String(original))
  }
}

export function leftFileWarning(name: string): string {
  return `A part-written file was left: ${name}. Delete it if you don't need it.`
}

// ---------------------------------------------------------------------------------------------
// Building the bytes
// ---------------------------------------------------------------------------------------------

export function zipParts(parts: BookPart[], mtime: Date): Uint8Array {
  const entries: Zippable = {}
  for (const p of parts) {
    // Object key order is the zip order; `mimetype` (stored) comes first in epubParts.
    entries[p.name] = p.stored ? [p.data, { level: 0, mtime }] : [p.data, { level: 6, mtime }]
  }
  return zipSync(entries)
}

const encoder = new TextEncoder()

/** One format's file bytes. */
export function renderBookFile(format: GuidedBookFormat, book: Book, now: Date): Uint8Array {
  switch (format) {
    case 'markdown':
      return encoder.encode(markdownBook(book))
    case 'text':
      return encoder.encode(plainTextBook(book))
    case 'docx':
      return zipParts(docxParts(book, now), now)
    case 'epub':
      return zipParts(epubParts(book, now), now)
  }
}

export function bookExtension(format: GuidedBookFormat): string {
  return EXTENSION[format]
}

/** The formats of a request in a fixed order, without repeats or unknown values. */
export function orderedFormats(formats: readonly string[]): GuidedBookFormat[] {
  return GUIDED_BOOK_FORMATS.filter((f) => formats.includes(f))
}

export function bookSlug(title: string): string {
  return slugify(title)
}

// ---------------------------------------------------------------------------------------------
// Folder rules
// ---------------------------------------------------------------------------------------------

const CASELESS = process.platform === 'win32' || process.platform === 'darwin'
const norm = (p: string): string => (CASELESS ? p.toLowerCase() : p)

function isInside(root: string, p: string): boolean {
  const a = norm(root)
  const b = norm(p)
  if (a === b) return true
  const rel = relative(a, b)
  return rel !== '' && !rel.startsWith('..') && !isAbsolute(rel)
}

export function exportsFolderPath(projectFolder: string): string {
  return join(projectFolder, 'Exports')
}

/** Creates `<project>/Exports` when missing and returns its real path (the phone's target). */
const GUARDED = ['.rulz', 'manuscript', 'bible']

function realNative(p: string): string {
  return realpathSync.native(p)
}

/** True when `real` is the project itself or lies in .rulz, manuscript or bible, by the joined path or the real
 * path of each (a guarded folder can itself be a junction or symlink elsewhere). */
function isGuarded(project: string, real: string): boolean {
  if (norm(real) === norm(project)) return true
  for (const g of GUARDED) {
    const joined = join(project, g)
    if (isInside(joined, real)) return true
    try {
      if (isInside(realNative(joined), real)) return true
    } catch {
      // does not exist: the joined path was checked
    }
  }
  return false
}

/** Creates `<project>/Exports` when missing and returns its real path (the phone's target). Refuses when it
 * resolves into the project root, .rulz, manuscript or bible (a junction or symlink). */
export function ensureExportsFolder(projectFolder: string): string {
  const dir = exportsFolderPath(projectFolder)
  mkdirSync(dir, { recursive: true })
  const real = realNative(dir)
  if (isGuarded(realNative(projectFolder), real)) throw new BookExportError(BOOK_FOLDER_MESSAGE)
  return real
}

export type FolderCheck = { ok: true; path: string } | { ok: false; message: string }

/**
 * A chosen folder must exist, be absolute, and lie outside the project, or be the project's Exports folder or inside
 * it. `.rulz`, `manuscript`, `bible` and the project folder itself are always refused (native real paths, so 8.3 short
 * names resolve; case-insensitive where the file system is).
 */
export function checkExportFolder(projectFolder: string, chosen: string): FolderCheck {
  const refuse = { ok: false as const, message: BOOK_FOLDER_MESSAGE }
  if (typeof chosen !== 'string' || !chosen || !isAbsolute(chosen)) return refuse
  let real: string
  let project: string
  try {
    real = realNative(chosen)
    if (!statSync(real).isDirectory()) return refuse
    project = realNative(projectFolder)
  } catch {
    return refuse
  }
  if (isGuarded(project, real)) return refuse
  if (!isInside(project, real)) return { ok: true, path: real }
  let exportsReal: string | null = null
  try {
    exportsReal = realNative(exportsFolderPath(project))
  } catch {
    exportsReal = null
  }
  if (exportsReal && !isGuarded(project, exportsReal) && isInside(exportsReal, real)) return { ok: true, path: real }
  return refuse
}
// ---------------------------------------------------------------------------------------------
// Leftovers
// ---------------------------------------------------------------------------------------------

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** The names `.~<slug>.<8 hex>.tmp` in a folder. Never deleted. */
export function findLeftovers(dir: string, slug: string): string[] {
  const re = new RegExp(`^\\.~${escapeRe(slug)}\\.[0-9a-f]{8}\\.tmp$`)
  try {
    return readdirSync(dir).filter((n) => re.test(n))
  } catch {
    return []
  }
}

export function leftoverWarning(count: number): string {
  return `This folder has ${count} unfinished export file${count === 1 ? '' : 's'} from an earlier export (names starting with .~). You can delete them.`
}

// ---------------------------------------------------------------------------------------------
// The no-replace publish
// ---------------------------------------------------------------------------------------------

export interface BookFileInput {
  format: GuidedBookFormat
  data: Uint8Array
}

/** Failure injection and outside-program simulation for tests. Not used in production. */
export interface BookFilesHooks {
  /** Called after the tmp file is written and before the final name is published. */
  beforePublish?: (finalPath: string, format: GuidedBookFormat) => void | Promise<void>
  /** Replaces fs.link (to force the 'wx' fallback with ENOTSUP, or to fail). */
  link?: (tmp: string, final: string) => Promise<void>
  /** Replaces the write of the bytes into a newly created file (a throw after a partial write simulates a full disk). */
  /** Replaces the read of the new handle's id (a throw simulates a failed fstat). */
  stat?: (fh: import('node:fs/promises').FileHandle) => Promise<{ dev: bigint; ino: bigint }>
  write?: (path: string, fh: import('node:fs/promises').FileHandle, data: Uint8Array) => Promise<void>
  /** Called after a file is published and recorded; a throw simulates a failure halfway. */
  afterPublish?: (finalPath: string, format: GuidedBookFormat) => void | Promise<void>
}

export interface PublishOptions {
  /** A real, existing folder that main already checked. */
  dir: string
  /** The slug used in file names (`<slug>.md`, `<slug> (2).md`). */
  slug: string
  files: BookFileInput[]
  hooks?: BookFilesHooks
}

export interface PublishResult {
  /** File names only, never a full path. */
  files: string[]
  warnings: string[]
}

interface Owned {
  path: string
  dev: bigint
  ino: bigint
  sha: string
}

class NameTaken extends Error {}

const sha256 = (data: Uint8Array): string => createHash('sha256').update(data).digest('hex')
const code = (e: unknown): string => (e as NodeJS.ErrnoException)?.code ?? ''
const reason = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export function bookFileName(slug: string, n: number, format: GuidedBookFormat): string {
  return `${slug}${n <= 1 ? '' : ` (${n})`}.${EXTENSION[format]}`
}

async function exists(p: string): Promise<boolean> {
  try {
    await fsp.lstat(p)
    return true
  } catch (e) {
    if (code(e) === 'ENOENT') return false
    throw e
  }
}

async function writeExclusive(
  path: string,
  data: Uint8Array,
  hooks: BookFilesHooks | undefined
): Promise<{ dev: bigint; ino: bigint }> {
  const fh = await fsp.open(path, fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL, 0o644)
  // The file exists now and is ours: record its id before anything can fail, so a failed write removes it.
  let id: { dev: bigint; ino: bigint } | null = null
  try {
    const st = hooks?.stat ? await hooks.stat(fh) : await fh.stat({ bigint: true })
    id = { dev: st.dev, ino: st.ino }
    if (hooks?.write) await hooks.write(path, fh, data)
    else await fh.writeFile(data)
    await fh.sync()
    return id
  } catch (e) {
    await fh.close().catch(() => undefined)
    // Never unlink without a proven identity: with none, leave the file and say so.
    if (!id) throw new LeftFile(basename(path), e)
    await removeCreated(path, id)
    throw e
  } finally {
    await fh.close().catch(() => undefined)
  }
}

/** Removes a file this call just created exclusively and failed to finish (its bytes are partial, so no hash check). */
// The lstat-then-unlink window is the same accepted race as the rollback (12.7): Node has no unlink by handle.
async function removeCreated(path: string, id: { dev: bigint; ino: bigint }): Promise<void> {
  try {
    const st = await fsp.lstat(path, { bigint: true })
    if (st.dev !== id.dev || st.ino !== id.ino) return
    await fsp.unlink(path)
  } catch {
    // already gone
  }
}
/** Removes a path only while it is still the file this export made: same dev, same ino and the same bytes. */
async function removeIfOwned(o: Owned): Promise<void> {
  try {
    const st = await fsp.lstat(o.path, { bigint: true })
    if (st.dev !== o.dev || st.ino !== o.ino) return
    const now = sha256(await fsp.readFile(o.path))
    if (now !== o.sha) return
    await fsp.unlink(o.path)
  } catch {
    // gone, or not readable: nothing of ours to remove
  }
}

async function publishOne(
  dir: string,
  slug: string,
  finalName: string,
  file: BookFileInput,
  hooks: BookFilesHooks | undefined
): Promise<Owned> {
  const tmp = join(dir, `.~${slug}.${randomBytes(4).toString('hex')}.tmp`)
  const final = join(dir, finalName)
  const sha = sha256(file.data)
  const id = await writeExclusive(tmp, file.data, hooks)
  const tmpOwned: Owned = { path: tmp, dev: id.dev, ino: id.ino, sha }
  try {
    await hooks?.beforePublish?.(final, file.format)
    let owned: Owned
    try {
      await (hooks?.link ?? ((a: string, b: string) => fsp.link(a, b)))(tmp, final)
      owned = { path: final, dev: id.dev, ino: id.ino, sha }
    } catch (e) {
      const c = code(e)
      if (c === 'EEXIST') throw new NameTaken()
      if (c !== 'EPERM' && c !== 'ENOTSUP' && c !== 'EXDEV' && c !== 'ENOSYS' && c !== 'EOPNOTSUPP' && c !== 'EISDIR') throw e
      // No hard links here (FAT, exFAT, some network shares): create the final name directly, exclusively.
      // EISDIR is Node's code for Windows' ERROR_INVALID_FUNCTION, which exFAT and FAT32 answer to a hard link.
      try {
        const fid = await writeExclusive(final, file.data, hooks)
        owned = { path: final, dev: fid.dev, ino: fid.ino, sha }
      } catch (e2) {
        if (code(e2) === 'EEXIST') throw new NameTaken()
        throw e2
      }
    }
    await removeIfOwned(tmpOwned)
    return owned
  } catch (e) {
    await removeIfOwned(tmpOwned)
    throw e
  }
}

/**
 * Writes the set under one shared name. Nothing is ever replaced: a taken name moves the whole set to the next
 * suffix (" (2)", " (3)", ... at most 20 tries). Failure removes only the files this call owns.
 */
export async function publishBookFiles(opts: PublishOptions): Promise<PublishResult> {
  const { dir, slug, files, hooks } = opts
  if (files.length === 0) throw new BookExportError('No format was chosen.')
  const warnings: string[] = []
  const leftovers = findLeftovers(dir, slug)
  if (leftovers.length > 0) warnings.push(leftoverWarning(leftovers.length))

  for (let n = 1; n <= BOOK_MAX_SUFFIX_TRIES; n++) {
    const names = files.map((f) => bookFileName(slug, n, f.format))
    let taken = false
    for (const name of names) {
      if (await exists(join(dir, name))) {
        taken = true
        break
      }
    }
    if (taken) continue
    const owned: Owned[] = []
    let retry = false
    for (let i = 0; i < files.length; i++) {
      try {
        owned.push(await publishOne(dir, slug, names[i], files[i], hooks))
        await hooks?.afterPublish?.(join(dir, names[i]), files[i].format)
      } catch (e) {
        for (const o of owned.reverse()) await removeIfOwned(o)
        if (e instanceof NameTaken) {
          retry = true
          break
        }
        const left = e instanceof LeftFile ? e : null
        const err = new BookExportError(
          `The export failed while writing the ${LABEL[files[i].format]}: ${reason(left ? left.original : e)}.` +
            (left ? ` ${leftFileWarning(left.file)}` : '')
        )
        if (left) err.warnings.push(leftFileWarning(left.file))
        throw err
      }
    }
    if (retry) continue
    return { files: names, warnings }
  }
  throw new BookExportError(BOOK_NO_NAME_MESSAGE)
}

/** Builds every chosen format in memory first, then publishes the set. */
export async function exportBookFiles(args: {
  dir: string
  book: Book
  formats: readonly GuidedBookFormat[]
  now: Date
  hooks?: BookFilesHooks
}): Promise<PublishResult> {
  const formats = orderedFormats(args.formats)
  const files: BookFileInput[] = formats.map((format) => ({ format, data: renderBookFile(format, args.book, args.now) }))
  return publishBookFiles({ dir: args.dir, slug: bookSlug(args.book.title), files, hooks: args.hooks })
}
