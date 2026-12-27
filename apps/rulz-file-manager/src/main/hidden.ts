// Which names in a folder have Windows' Hidden attribute, which Node does not know.
import { win32 } from 'node:path'
import { isNetworkPath, isShellSafe } from './paths'
import { runProgram, system32, type RunPowerShell, type RunProgram } from './systemPrograms'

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

/** Answers with the places in the list, not with names. */
export const HIDDEN_SCRIPT = `
$hidden = New-Object 'System.Collections.Generic.List[int]'
$i = 0
foreach ($path in $given.paths) {
  try { if ([System.IO.File]::GetAttributes($path) -band [System.IO.FileAttributes]::Hidden) { $hidden.Add($i) } } catch { }
  $i++
}
Write-Answer @{ hidden = [int[]]$hidden.ToArray() }
`

export type HiddenPaths = (paths: string[]) => Promise<Set<string>>

/** The same for many full paths in different folders, with one program for all of them. Never fails either. */
export function createHiddenPaths(powershell: RunPowerShell): HiddenPaths {
  return async (paths) => {
    // .NET would look at another file for a name that ends with a dot or a space
    const asked = paths.filter((p) => !isNetworkPath(p) && p.length < 260 && isShellSafe(p))
    if (asked.length === 0) return new Set()
    const r = await powershell(HIDDEN_SCRIPT, { paths: asked }, 15_000)
    const places = (r.lines[0] as { hidden?: unknown } | null | undefined)?.hidden
    return new Set(r.ok && Array.isArray(places) ? places.flatMap((i) => asked[i as number] ?? []) : [])
  }
}
