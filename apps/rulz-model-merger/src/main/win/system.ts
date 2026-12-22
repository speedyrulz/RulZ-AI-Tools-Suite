// Free disk space and memory on this PC.
import { promises as fs } from 'node:fs'
import { freemem, totalmem } from 'node:os'
import { win32 } from 'node:path'

/**
 * Free bytes on the drive that holds `dir`, for the current user (statfs `bavail`). A folder that does not exist yet
 * is measured at its nearest existing parent. Null when nothing could be measured.
 */
export async function freeSpaceBytes(dir: string): Promise<number | null> {
  let p = win32.resolve(dir)
  for (let i = 0; i < 64; i++) {
    try {
      const st = await fs.statfs(p)
      const free = Number(st.bavail) * Number(st.bsize)
      return Number.isFinite(free) ? free : null
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code
      if (code !== 'ENOENT' && code !== 'ENOTDIR') return null
    }
    const parent = win32.dirname(p)
    if (parent === p) return null
    p = parent
  }
  return null
}

/** Memory free for new programs right now (os.freemem: physical memory that is free or can be freed at once). */
export function freeMemoryBytes(): number {
  return freemem()
}

export function totalMemoryBytes(): number {
  return totalmem()
}
