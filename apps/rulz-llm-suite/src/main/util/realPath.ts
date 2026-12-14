// Path checks shared by the chat export and the Discover downloads. No Electron here.
import { promises as fs } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

const WINDOWS = process.platform === 'win32'

/** True when `child` is `parent` or inside it (compared case-insensitively on Windows). */
export function isInside(parent: string, child: string): boolean {
  const norm = (p: string): string => (WINDOWS ? resolve(p).toLowerCase() : resolve(p))
  const rel = relative(norm(parent), norm(child))
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel))
}

/**
 * The real path of `p` as far as it exists: the nearest existing ancestor is resolved (links, junctions, subst drives,
 * 8.3 short names) and the part that does not exist yet is added back.
 */
export async function realNearest(p: string): Promise<string> {
  let cur = resolve(p)
  const tail: string[] = []
  for (;;) {
    try {
      return join(await fs.realpath(cur), ...tail.reverse())
    } catch {
      const up = dirname(cur)
      if (up === cur) return resolve(p)
      tail.push(basename(cur))
      cur = up
    }
  }
}
