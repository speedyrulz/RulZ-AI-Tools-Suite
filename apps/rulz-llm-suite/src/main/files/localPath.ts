// Following links without leaving this computer, for the file tools and read_pdf.
import { promises as fs } from 'node:fs'
import { join, parse, resolve } from 'node:path'

/**
 * Network shares (\\host\share, //host) and device paths (\\?\, \\.\). Opening a share makes
 * Windows sign in to that host with the user's NTLM credentials, so a model told to read one
 * could leak them; these tools are for this computer's own files.
 */
export const NETWORK_OR_DEVICE = /^[\\/]{2}/
const MAX_LINKS = 40

/**
 * Follows the links in a path one at a time, reading only where each one points. realpath or stat alone would contact a
 * share a link leads to (\\host\share) before it could be refused, and contacting it signs in to that host.
 */
export async function followLinks(full: string, refuse: (target: string) => Error): Promise<string> {
  let path = full
  for (let hop = 0; hop <= MAX_LINKS; hop++) {
    let at = parse(path).root
    const rest = path.slice(at.length).split(/[\\/]+/).filter(Boolean)
    let next: string | null = null
    for (let i = 0; i < rest.length && next === null; i++) {
      const here = join(at, rest[i])
      if ((await fs.lstat(here)).isSymbolicLink()) {
        // "\\?\C:\..." is a local path in its long form.
        const target = (await fs.readlink(here)).replace(/^\\\\\?\\(?=[a-z]:[\\/])/i, '')
        if (NETWORK_OR_DEVICE.test(target)) throw refuse(target)
        next = resolve(at, target, ...rest.slice(i + 1))
        if (NETWORK_OR_DEVICE.test(next)) throw refuse(next)
      }
      at = here
    }
    if (next === null) return path
    path = next
  }
  throw new Error(`"${full}" goes through too many links.`)
}

/** Throws when a link in the path leads to a network share or device. A path that is missing or denied is left to the caller's own check. */
export async function refuseNetworkLinks(full: string): Promise<void> {
  try {
    await followLinks(full, (to) => new Error(`"${full}" leads to a network or device path (${to}); only files on this computer can be read.`))
  } catch (e) {
    if (!(e as NodeJS.ErrnoException).code) throw e
  }
}
