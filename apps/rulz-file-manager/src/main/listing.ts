// What is in a folder.
import type { Dirent } from 'node:fs'
import type { Entry, Listing } from '@shared/types'
import { Refused } from './errors'
import { errorCode, pooled, type FileSystem } from './fileSystem'
import type { HiddenNames } from './hidden'
import { addressCandidates, childOf, parentOf } from './paths'

const AT_ONCE = 32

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

  async list(typed: string): Promise<Listing> {
    const path = await this.folder(typed)
    // looked up before the names are read: whoever begins to watch the folder later sees whether something came in between
    const modified = Number((await this.fs.stat(path)).mtimeMs)
    const [dirents, hidden] = await Promise.all([this.fs.readdir(path), this.hiddenNames(path)])
    const entries = await pooled(dirents, AT_ONCE, (d) => readEntry(this.fs, path, d, hidden.has(d.name)))
    return { path, parent: parentOf(path), entries, modified }
  }
}
