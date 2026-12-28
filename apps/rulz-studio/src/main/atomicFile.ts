// Writes a file through a temp file beside it and a rename, so a crash or a full disk never leaves half a file.
import { randomBytes } from 'node:crypto'
import { mkdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

/** For the app's own files in its data folder. The temp name is always the same: a synchronous write is never under way
 *  twice, and what a crash left behind is written over instead of piling up. */
export function writeAtomicSync(file: string, text: string): void {
  mkdirSync(dirname(file), { recursive: true })
  const tmp = `${file}.tmp`
  for (let attempt = 0; ; attempt++) {
    try {
      writeFileSync(tmp, text)
      renameSync(tmp, file)
      return
    } catch (e) {
      try {
        rmSync(tmp, { force: true })
      } catch {
        // held as well: the next attempt, or the next write, goes over it
      }
      // Windows can refuse a rename for a moment while a virus scanner holds the file
      if (attempt >= 2) throw e
    }
  }
}

/** For files of the library folder. Each write has a temp file of its own, as two can run at the same time. */
export async function writeAtomic(file: string, data: Uint8Array | string): Promise<void> {
  await mkdir(dirname(file), { recursive: true })
  const tmp = `${file}.${randomBytes(6).toString('hex')}.tmp`
  try {
    await writeFile(tmp, data)
    await rename(tmp, file)
  } catch (e) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}
