// Lists the files under a folder the way ComfyUI sees them: junctions and symbolic links to folders and files are
// followed (fs.stat), and a folder reached a second time (a link that points back up, or two links to one folder) is
// skipped, so a loop can never make the walk run forever.
import { promises as fs, type Dirent, type Stats } from 'node:fs'
import { win32 } from 'node:path'

export interface WalkName {
  /** Full path, through any links on the way. */
  path: string
  /** Path below the root, with backslashes. */
  rel: string
  name: string
}

export interface WalkEntry extends WalkName {
  sizeBytes: number
  /** Modification time, milliseconds since the epoch. */
  mtimeMs: number
}

export interface WalkOptions {
  /** Which files to keep (folders are always walked). Default: all. */
  include?: (rel: string, name: string) => boolean
  /** Stop after this many files. Default 100 000. */
  maxFiles?: number
  /** Deepest folder level below the root. Default 32. */
  maxDepth?: number
}

/** The order of localeCompare(b, undefined, { sensitivity: 'base' }). */
const BY_NAME = new Intl.Collator(undefined, { sensitivity: 'base' })

/**
 * Every file below `root`, folder by folder (names sorted case-insensitively in each folder, a folder's files and
 * sub-folders in that one order). A missing root gives []. Entries that cannot be read
 * (a broken link, no access) are skipped.
 */
export async function walkFiles(root: string, opts: WalkOptions = {}): Promise<WalkEntry[]> {
  const out: WalkEntry[] = []
  await walk(root, opts, false, (f, st) => out.push({ ...f, sizeBytes: st!.size, mtimeMs: st!.mtimeMs }))
  return out
}

/** The same files in the same order without size and time, which saves one disk read per plain file. */
export async function walkFileNames(root: string, opts: WalkOptions = {}): Promise<WalkName[]> {
  const out: WalkName[] = []
  await walk(root, opts, true, (f) => out.push(f))
  return out
}

/** `st` is null only for a plain file with `namesOnly`. */
async function walk(root: string, opts: WalkOptions, namesOnly: boolean, add: (f: WalkName, st: Stats | null) => void): Promise<void> {
  const maxFiles = opts.maxFiles ?? 100_000
  const maxDepth = opts.maxDepth ?? 32
  let count = 0
  const visited = new Set<string>()

  const visit = async (dir: string, rel: string, depth: number): Promise<void> => {
    let real: string
    try {
      real = (await fs.realpath(dir)).toLowerCase()
    } catch {
      return
    }
    if (visited.has(real)) return
    visited.add(real)
    let entries: Dirent[]
    try {
      entries = await fs.readdir(dir, { withFileTypes: true })
    } catch {
      return
    }
    const relOf = (name: string): string => (rel ? `${rel}\\${name}` : name)
    // Previews and notes beside the models are dropped before the sort and the stat, which are the slow part. A link is
    // not isFile() here, so it still goes through fs.stat below.
    const kept = entries.filter((e) => !(opts.include && e.isFile() && !opts.include(relOf(e.name), e.name)))
    kept.sort((a, b) => BY_NAME.compare(a.name, b.name))
    for (const entry of kept) {
      const name = entry.name
      if (count >= maxFiles) return
      const full = win32.join(dir, name)
      const childRel = relOf(name)
      if (namesOnly && entry.isFile()) {
        // Already passed include() above. A link is still asked for: it may lead to a folder.
        count++
        add({ path: full, rel: childRel, name }, null)
        continue
      }
      let st
      try {
        st = await fs.stat(full) // follows junctions and symbolic links
      } catch {
        continue
      }
      if (st.isDirectory()) {
        if (depth < maxDepth) await visit(full, childRel, depth + 1)
      } else if (st.isFile()) {
        if (opts.include && !opts.include(childRel, name)) continue
        count++
        add({ path: full, rel: childRel, name }, st)
      }
    }
  }

  await visit(win32.resolve(root), '', 0)
}

const LISTED = new Intl.Collator('en', { sensitivity: 'base', numeric: true })

/** The order the model and LoRA lists are shown in. One collator: localeCompare with options costs about 20 times more. */
export function compareNames(a: string, b: string): number {
  return LISTED.compare(a, b) || (a < b ? -1 : a > b ? 1 : 0)
}
