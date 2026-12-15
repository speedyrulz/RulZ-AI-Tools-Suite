import { existsSync } from 'node:fs'
import { lstat, readdir } from 'node:fs/promises'
import { join } from 'node:path'
import {
  cacheFolders,
  classifyTopLevel,
  type DiskApp,
  type DiskCache,
  type DiskKind,
  type DiskProgress,
  type DiskReport
} from '@shared/maintenance'

/** How many folders are read at the same time: enough to keep the disk busy, few enough to leave the launcher responsive. */
const WORKERS = 6
/** How many entries of one folder are looked at at once. */
const BATCH = 48

export interface WalkOptions {
  signal?: AbortSignal
  /** Called with the number of entries counted since the last call. */
  onEntries?: (n: number) => void
}

/**
 * The size of everything below `root`, in bytes (a file's own size, not the space it takes on the disk). A symlink or
 * junction is counted as the link itself and never followed, so a link back up the tree can't loop and a link to another
 * drive doesn't count that drive's files. Unreadable folders and files are skipped. Only the folders still to read are
 * kept in memory (never a list of files), so a Python environment of 100,000 files costs no more than a small one.
 */
export async function folderSize(root: string, o: WalkOptions = {}): Promise<number> {
  const stack: string[] = [root]
  let bytes = 0
  let working = 0
  let waiting: Array<() => void> = []
  const wake = (): void => {
    const w = waiting
    waiting = []
    for (const f of w) f()
  }
  const aborted = (): boolean => !!o.signal?.aborted

  const scan = async (dir: string): Promise<void> => {
    let names: string[]
    try {
      names = await readdir(dir)
    } catch {
      return
    }
    for (let i = 0; i < names.length && !aborted(); i += BATCH) {
      let counted = 0
      await Promise.all(
        names.slice(i, i + BATCH).map(async (name) => {
          const path = join(dir, name)
          try {
            const st = await lstat(path)
            bytes += st.size
            counted++
            if (st.isDirectory() && !st.isSymbolicLink()) {
              stack.push(path)
              wake()
            }
          } catch {
            // gone, or not allowed: skipped
          }
        })
      )
      if (counted) o.onEntries?.(counted)
    }
  }

  const worker = async (): Promise<void> => {
    for (;;) {
      if (aborted()) return
      const dir = stack.pop()
      if (dir === undefined) {
        if (working === 0) return
        await new Promise<void>((resolve) => waiting.push(resolve))
        continue
      }
      working++
      try {
        await scan(dir)
      } finally {
        working--
        wake()
      }
    }
  }

  // The root itself must be a real folder: a link as the root is counted as the link, nothing more.
  try {
    const st = await lstat(root)
    if (!st.isDirectory() || st.isSymbolicLink()) return st.size
  } catch {
    return 0
  }
  await Promise.all(Array.from({ length: WORKERS }, worker))
  return bytes
}

export type Sizes = Record<DiskKind, number>

/** An install folder split into its kinds (see classifyTopLevel). Null when the folder isn't there. */
export async function measureInstall(dir: string, o: WalkOptions = {}): Promise<Sizes | null> {
  let names: string[]
  try {
    names = await readdir(dir)
  } catch {
    return null
  }
  const sizes: Sizes = { program: 0, venv: 0, models: 0, outputs: 0, other: 0 }
  for (const name of names) {
    if (o.signal?.aborted) break
    const path = join(dir, name)
    let st
    try {
      st = await lstat(path)
    } catch {
      continue
    }
    o.onEntries?.(1)
    // A link is named like a folder would be, but only the link itself is counted.
    const isDir = st.isDirectory() || st.isSymbolicLink()
    const kind = classifyTopLevel(name, isDir)
    sizes[kind] += st.isDirectory() && !st.isSymbolicLink() ? await folderSize(path, o) : st.size
  }
  return sizes
}

export interface MeasureTarget {
  appId: string
  name: string
  dir: string
}

/** Measures every install and the shared caches, one after the other. Returns null when cancelled (nothing is half-reported). */
export async function measureAll(
  targets: readonly MeasureTarget[],
  env: Record<string, string | undefined>,
  home: string,
  o: { signal?: AbortSignal; onProgress?: (p: DiskProgress) => void; now?: () => number } = {}
): Promise<DiskReport | null> {
  let files = 0
  let last = 0
  let label = ''
  const report = (force = false): void => {
    const t = Date.now()
    if (!force && t - last < 120) return
    last = t
    o.onProgress?.({ files, label })
  }
  const walk: WalkOptions = {
    signal: o.signal,
    onEntries: (n) => {
      files += n
      report()
    }
  }
  const apps: DiskApp[] = []
  for (const t of targets) {
    if (o.signal?.aborted) return null
    if (!existsSync(t.dir)) continue
    label = t.name
    report(true)
    const sizes = await measureInstall(t.dir, walk)
    if (!sizes) continue
    apps.push({ appId: t.appId, name: t.name, dir: t.dir, total: sizes.program + sizes.venv + sizes.models + sizes.outputs + sizes.other, ...sizes })
  }
  const caches: DiskCache[] = []
  for (const c of cacheFolders(env, home)) {
    if (o.signal?.aborted) return null
    label = c.label
    report(true)
    caches.push({ ...c, bytes: existsSync(c.path) ? await folderSize(c.path, walk) : null })
  }
  if (o.signal?.aborted) return null
  report(true)
  return { measuredAt: (o.now ?? Date.now)(), apps, caches }
}
