// Which names in a folder have Windows' Hidden attribute, which Node does not know.
import { win32 } from 'node:path'
import { isNetworkPath } from './paths'
import { runProgram, system32, type RunProgram } from './systemPrograms'

/** cmd's own output with /u: UTF-16LE, one name per line. */
export function parseHidden(output: Buffer): Set<string> {
  return new Set(
    output
      .toString('utf16le')
      .split(/\r?\n/)
      .filter((name) => name !== '')
  )
}

export type HiddenNames = (folder: string) => Promise<Set<string>>

/** Never fails: without an answer nothing counts as hidden, so nothing disappears from the list. */
export function createHiddenNames(run: RunProgram = runProgram): HiddenNames {
  return async (folder) => {
    // cmd cannot work in a network folder (it would list C:\Windows instead), nor in one with a very long path
    if (isNetworkPath(folder) || folder.length > 240) return new Set()
    const r = await run(win32.join(system32(), 'cmd.exe'), ['/d', '/u', '/c', 'dir', '/a:h', '/b'], { cwd: folder, timeoutMs: 4000 })
    // code 1 means "none", with nothing on stdout
    return r.code === 0 ? parseHidden(r.stdout) : new Set()
  }
}
