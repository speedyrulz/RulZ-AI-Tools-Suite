import { lstat, opendir, stat } from 'node:fs/promises'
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
  /** Something could not be read for a reason other than being gone (no access, a disk error): the total is too low. */
  onUnreadable?: () => void
}

/** A file or folder that vanished while measuring is not a problem; anything else is. */
const gone = (e: unknown): boolean => ['ENOENT', 'ENOTDIR'].includes((e as NodeJS.ErrnoException)?.code ?? '')

/** Reads the next entry of an opened folder: the entry, null at the end of the folder, or throws on a read error. */
async function nextEntry(handle: { read: () => Promise<{ name: string } | null> }): Promise<{ name: string } | null> {
  return handle.read()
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

  // The folder is read entry by entry (opendir), BATCH names at a time, never all of its names at once: a folder of
  // a million files costs the same memory as a small one, and a cancel is noticed between two reads.
  const scan = async (dir: string): Promise<void> => {
    let handle
    try {
      handle = await opendir(dir)
    } catch (e) {
      if (!gone(e)) o.onUnreadable?.()
      return
    }
    try {
      for (;;) {
        const names: string[] = []
        let ended = false
        while (names.length < BATCH && !aborted()) {
          let entry
          try {
            entry = await nextEntry(handle)
          } catch (e) {
            // A read error is not the end of the folder: what was not read is missing from the total.
            if (!gone(e)) o.onUnreadable?.()
            ended = true
            break
          }
          if (!entry) {
            ended = true
            break
          }
          names.push(entry.name)
        }
        if (!names.length) return
        let counted = 0
        await Promise.all(
          names.map(async (name) => {
            const path = join(dir, name)
            try {
              const st = await lstat(path)
              bytes += st.size
              counted++
              if (st.isDirectory() && !st.isSymbolicLink()) {
                stack.push(path)
                wake()
              }
            } catch (e) {
              if (!gone(e)) o.onUnreadable?.()
            }
          })
        )
        if (counted) o.onEntries?.(counted)
        if (ended || names.length < BATCH) return
      }
    } finally {
      await handle.close().catch(() => undefined)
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
  } catch (e) {
    if (!gone(e)) o.onUnreadable?.()
    return 0
  }
  await Promise.all(Array.from({ length: WORKERS }, worker))
  return bytes
}

export type Sizes = Record<DiskKind, number>

/** An install folder split into its kinds (see classifyTopLevel). Null when the folder isn't there. */
export async function measureInstall(dir: string, o: WalkOptions = {}): Promise<Sizes | null> {
  const sizes: Sizes = { program: 0, venv: 0, models: 0, outputs: 0, other: 0 }
  // The install folder itself may be a link: then only the link is counted and nothing behind it is walked.
  try {
    const root = await lstat(dir)
    if (root.isSymbolicLink()) {
      sizes.program = root.size
      return sizes
    }
    if (!root.isDirectory()) return null
  } catch (e) {
    if (!gone(e)) o.onUnreadable?.()
    return null
  }
  let handle
  try {
    handle = await opendir(dir)
  } catch (e) {
    if (!gone(e)) o.onUnreadable?.()
    return null
  }
  try {
    for (;;) {
      if (o.signal?.aborted) break
      let entry
      try {
        entry = await nextEntry(handle)
      } catch (e) {
        if (!gone(e)) o.onUnreadable?.()
        break
      }
      if (!entry) break
      await measureTop(dir, entry.name, sizes, o)
    }
  } finally {
    await handle.close().catch(() => undefined)
  }
  return sizes
}

async function measureTop(dir: string, name: string, sizes: Sizes, o: WalkOptions): Promise<void> {
  {
    const path = join(dir, name)
    let st
    try {
      st = await lstat(path)
    } catch (e) {
      if (!gone(e)) o.onUnreadable?.()
      return
    }
    o.onEntries?.(1)
    // A link is named like a folder would be, but only the link itself is counted.
    const isDir = st.isDirectory() || st.isSymbolicLink()
    const kind = classifyTopLevel(name, isDir)
    const size = st.isDirectory() && !st.isSymbolicLink() ? await folderSize(path, o) : st.size
    sizes[kind] += size
  }
}

/** Whether a root folder is there: 'no' only for "not there"; any other failure (no access, a disk error) is 'unknown'. */
async function lookAt(path: string): Promise<'yes' | 'no' | 'unknown'> {
  return stat(path).then(
    () => 'yes' as const,
    (e) => (gone(e) ? ('no' as const) : ('unknown' as const))
  )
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
  let incomplete = false
  const walk: WalkOptions = {
    signal: o.signal,
    onUnreadable: () => {
      incomplete = true
    },
    onEntries: (n) => {
      files += n
      report()
    }
  }
  const apps: DiskApp[] = []
  for (const t of targets) {
    if (o.signal?.aborted) return null
    const there = await lookAt(t.dir)
    if (there === 'unknown') incomplete = true
    if (there !== 'yes') continue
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
    const there = await lookAt(c.path)
    if (there === 'unknown') incomplete = true
    caches.push({ ...c, bytes: there === 'yes' ? await folderSize(c.path, walk) : null })
  }
  if (o.signal?.aborted) return null
  report(true)
  return { measuredAt: (o.now ?? Date.now)(), apps, caches, ...(incomplete ? { incomplete: true } : {}) }
}
