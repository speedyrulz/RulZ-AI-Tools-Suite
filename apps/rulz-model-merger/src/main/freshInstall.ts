// Is this a new install? Only used to hide the note about rentals of versions before 0.27.0, which may still cost money:
// so anything short of proof says no, and the note shows. No electron import: tests can load this file.
import { mkdirSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

/** The stored proof, in the app's data folder. */
export const FRESH_INSTALL_MARK = 'fresh-install'

/**
 * Call at start, before anything writes into `userData` (the app, or Chromium once it is ready). The folder of an earlier
 * run of any version always holds something; at this point a new one holds nothing but the single-instance lock.
 */
export function detectFreshInstall(userData: string): boolean {
  try {
    const mark = join(userData, FRESH_INSTALL_MARK)
    if (statSync(mark, { throwIfNoEntry: false })?.isFile()) return true
    mkdirSync(userData, { recursive: true })
    if (readdirSync(userData).some((name) => name !== 'lockfile')) return false
    writeFileSync(mark, 'New install: no earlier version of the app ran here.\n', { flag: 'wx' })
    return true
  } catch {
    return false
  }
}
