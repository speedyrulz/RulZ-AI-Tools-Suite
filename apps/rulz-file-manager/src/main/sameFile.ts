// Whether two paths are the same thing on the disk (rules 2, 3 and 7 of docs/design.md).
import { win32 } from 'node:path'
import type { FileSystem, Stats } from './fileSystem'
import { isAtOrInside, sameText } from './paths'

/** The real path, or the path itself where Windows cannot tell (some virtual drives). */
export async function realPath(fs: FileSystem, path: string): Promise<string> {
  try {
    return await fs.realpath(path)
  } catch {
    return path
  }
}

/** By volume and file number; by real path where the drive has no file numbers. */
export async function isSameThing(fs: FileSystem, a: string, aStats: Stats, b: string, bStats: Stats): Promise<boolean> {
  if (aStats.ino !== 0n && bStats.ino !== 0n) return aStats.dev === bStats.dev && aStats.ino === bStats.ino
  return sameText(await realPath(fs, a), await realPath(fs, b))
}

export async function isSameFolder(fs: FileSystem, a: string, b: string): Promise<boolean> {
  if (sameText(a, b) || sameText(await realPath(fs, a), await realPath(fs, b))) return true
  return isSameThing(fs, a, await fs.stat(a), b, await fs.stat(b))
}

/**
 * `isSameFolder` for one target, asked once per folder: the files of one paste mostly come from the same one, and asking
 * takes four calls to the disk each time. Not kept beyond one paste. A folder that cannot be read is asked again.
 */
export function sameFolderAs(fs: FileSystem, target: string): (folder: string) => Promise<boolean> {
  const known = new Map<string, boolean>()
  return async (folder) => {
    let same = known.get(folder)
    if (same === undefined) known.set(folder, (same = await isSameFolder(fs, folder, target)))
    return same
  }
}

/**
 * True when `target` is `folder` or lies inside it. By real path, and also by asking every folder above the target who it is:
 * the same place may be reached under another name (\\localhost\C$).
 */
export async function isInsideFolder(fs: FileSystem, target: string, folder: string): Promise<boolean> {
  const realTarget = await realPath(fs, target)
  if (isAtOrInside(target, folder) || isAtOrInside(realTarget, await realPath(fs, folder))) return true
  const me = await fs.stat(folder)
  for (let at = realTarget; ; at = win32.dirname(at)) {
    if (await isSameThing(fs, at, await fs.stat(at), folder, me)) return true
    if (win32.dirname(at) === at) return false
  }
}
