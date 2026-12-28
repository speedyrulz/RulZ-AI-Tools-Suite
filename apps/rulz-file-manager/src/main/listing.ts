// What is in a folder.
import type { Dirent } from 'node:fs'
import type { Entry, Listing } from '@shared/types'
import { Refused } from './errors'
import { errorCode, pooled, type FileSystem } from './fileSystem'
import type { HiddenNames } from './hidden'
import { addressCandidates, childOf, parentOf } from './paths'

const AT_ONCE = 32
/** A file that was written to so shortly before it was read is read again each time. */
const SETTLED_MS = 60 * 60 * 1000

/** What is known of a folder that was read while it was being watched. */
export interface Since {
  folder: string
  /** Which folder that was: by now another one can have its path. */
  id: string
  /** Its rows by name. */
  rows: ReadonlyMap<string, Entry>
  /** When they were read. */
  at: number
  /** The names that Windows has told about since then. */
  changed: ReadonlySet<string>
}

/** One row of a list. Never throws: what cannot be read is null, and the folder is still listed. */
export async function readEntry(fs: FileSystem, folder: string, dirent: Dirent, hidden: boolean): Promise<Entry> {
  const path = childOf(folder, dirent.name)
  const entry: Entry = {
    name: dirent.name,
    path,
    isFolder: dirent.isDirectory(),
    isLink: dirent.isSymbolicLink(),
    hidden,
    size: null,
    modified: null
  }
  try {
    let st = await fs.lstat(path)
    entry.isLink = st.isSymbolicLink()
    entry.isFolder = st.isDirectory()
    entry.modified = Number(st.mtimeMs)
    if (entry.isLink) st = await fs.stat(path) // what it points to; fails for a broken link, which then stays a file
    entry.isFolder = st.isDirectory()
    entry.modified = Number(st.mtimeMs)
    entry.size = entry.isFolder ? null : Number(st.size)
  } catch {
    /* keeps what is known */
  }
  return entry
}

/**
 * Picks the rows that need not be read again: plain files that Windows told nothing about. Not the ones written to lately: a
 * program that keeps a file open can write on without a word from Windows. And none at all when a name that Windows told about
 * is in neither list: it may be the short name (LONGNA~1.PNG) of any of them.
 */
function unchanged(dirents: readonly Dirent[], since: Since): (dirent: Dirent) => Entry | null {
  const { rows, changed, at } = since
  const names = new Set(dirents.map((d) => d.name))
  if ([...changed].some((name) => !rows.has(name) && !names.has(name))) return () => null
  return (dirent) => {
    const row = rows.get(dirent.name)
    if (!row || changed.has(row.name) || !dirent.isFile()) return null
    return row.size !== null && row.modified !== null && at - row.modified > SETTLED_MS ? row : null
  }
}

export class FolderReader {
  constructor(
    private readonly fs: FileSystem,
    private readonly hiddenNames: HiddenNames,
    private readonly env: Record<string, string | undefined> = process.env
  ) {}

  /** The folder a typed address means. Throws with a sentence when there is none. */
  async folder(typed: string): Promise<string> {
    let failure: unknown
    for (const path of addressCandidates(typed, this.env)) {
      try {
        if ((await this.fs.stat(path)).isDirectory()) return path
        failure = new Refused('This is a file, not a folder.')
      } catch (e) {
        failure = errorCode(e) === 'ENOENT' ? new Refused(`This folder could not be found: ${path}`) : e
      }
    }
    throw failure
  }

  /** The whole list; with `since`, only what may have changed is read again. */
  async list(typed: string, since: Since | null = null): Promise<Listing & { id: string }> {
    const path = await this.folder(typed)
    // looked up before the names are read: whoever begins to watch the folder later sees whether something came in between
    const st = await this.fs.stat(path)
    const id = `${st.dev}:${st.ino}`
    const [dirents, hidden] = await Promise.all([this.fs.readdir(path), this.hiddenNames(path)])
    const known = since?.folder === path && since.id === id ? unchanged(dirents, since) : () => null
    const entries = await pooled(dirents, AT_ONCE, async (d) => {
      const row = known(d)
      return row ? { ...row, hidden: hidden.has(d.name) } : readEntry(this.fs, path, d, hidden.has(d.name))
    })
    return { path, parent: parentOf(path), entries, modified: Number(st.mtimeMs), id }
  }
}
