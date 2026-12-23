// Lists the files under a folder the way ComfyUI sees them: junctions and symbolic links to folders and files are
// followed (fs.stat), and a folder reached a second time (a link that points back up, or two links to one folder) is
// skipped, so a loop can never make the walk run forever.
import { promises as fs, type Dirent } from 'node:fs'
import { win32 } from 'node:path'

export interface WalkEntry {
  /** Full path, through any links on the way. */
  path: string
  /** Path below the root, with backslashes. */
  rel: string
  name: string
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

/**
 * Every file below `root`, folder by folder (names sorted case-insensitively in each folder, a folder's files and
 * sub-folders in that one order). A missing root gives []. Entries that cannot be read
 * (a broken link, no access) are skipped.
 */
export async function walkFiles(root: string, opts: WalkOptions = {}): Promise<WalkEntry[]> {
  const maxFiles = opts.maxFiles ?? 100_000
  const maxDepth = opts.maxDepth ?? 32
  const out: WalkEntry[] = []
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
    const names = entries.filter((e) => !(opts.include && e.isFile() && !opts.include(relOf(e.name), e.name))).map((e) => e.name)
    names.sort((a, b) => a.localeCompare(b, undefined, { sensitivity: 'base' }))
    for (const name of names) {
      if (out.length >= maxFiles) return
      const full = win32.join(dir, name)
      const childRel = relOf(name)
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
        out.push({ path: full, rel: childRel, name, sizeBytes: st.size, mtimeMs: st.mtimeMs })
      }
    }
  }

  await visit(win32.resolve(root), '', 0)
  return out
}
