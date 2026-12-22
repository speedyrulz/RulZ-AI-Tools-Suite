// How large a thing may be so that Windows really puts it in the Recycle Bin (rule 1 of docs/design.md). Everything that is
// not known for certain is a refusal: Windows deletes for good, without a word, what does not fit.
import type { FileSystem } from './fileSystem'
import { fullPath, isNetworkPath } from './paths'
import { win32 } from 'node:path'
import type { RunPowerShell } from './systemPrograms'

export type RecycleLimit = { ok: true; bytes: number } | { ok: false; reason: string }

/** Reads the drive's volume, its Recycle Bin setting and the policies. `$given.root` is checked to be like "C:\". */
export const LIMIT_SCRIPT = `
$root = [string]$given.root
if ($root -notmatch '^[A-Za-z]:\\\\$') { throw 'root' }
$drive = New-Object System.IO.DriveInfo $root
$answer = @{ type = [string]$drive.DriveType; total = $drive.TotalSize; volume = $null; stored = $false }
$volume = [string](& (Join-Path $env:SystemRoot 'System32\\mountvol.exe') $root '/L')
if ($volume -match 'Volume(\\{[0-9A-Fa-f-]{36}\\})') {
  $answer.volume = $Matches[1]
  $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\BitBucket\\Volume\\' + $answer.volume)
  if ($null -ne $key) {
    $answer.stored = $true
    $answer.max = $key.GetValue('MaxCapacity', $null)
    $answer.nuke = $key.GetValue('NukeOnDelete', $null)
  }
}
$policies = @()
foreach ($hive in @([Microsoft.Win32.Registry]::CurrentUser, [Microsoft.Win32.Registry]::LocalMachine)) {
  $key = $hive.OpenSubKey('Software\\Microsoft\\Windows\\CurrentVersion\\Policies\\Explorer')
  if ($null -ne $key) { $policies += @{ off = $key.GetValue('NoRecycleFiles', $null); percent = $key.GetValue('RecycleBinSize', $null) } }
}
$answer.policies = $policies
Write-Answer $answer
`

const MB = 1024 * 1024
const UNREADABLE = "The Recycle Bin's settings for this drive could not be read, so nothing was deleted."

const missing = (v: unknown): boolean => v === null || v === undefined
/** A registry DWORD, which .NET gives as a signed number; NaN when it is something else. */
const dword = (v: unknown): number => (typeof v === 'number' && Number.isInteger(v) ? v >>> 0 : Number.NaN)

/** The limit from what the script answered. */
export function limitFrom(answer: unknown): RecycleLimit {
  const no = (reason: string): RecycleLimit => ({ ok: false, reason })
  if (!answer || typeof answer !== 'object') return no(UNREADABLE)
  const a = answer as Record<string, unknown>
  if (typeof a.volume !== 'string') return no('Windows does not say which drive this is, so its Recycle Bin is not known. Nothing was deleted.')
  if (a.type !== 'Fixed') return no('This drive has no Recycle Bin, so nothing was deleted.')
  if (typeof a.total !== 'number' || !(a.total > 0) || !Array.isArray(a.policies)) return no(UNREADABLE)

  // Windows' own default is about 5% (10% up to 40 GB)
  let bytes = a.total * 0.04
  if (a.stored === true) {
    if (!missing(a.nuke)) {
      const nuke = dword(a.nuke)
      if (Number.isNaN(nuke)) return no(UNREADABLE)
      if (nuke !== 0) return no('This drive is set to delete files at once instead of using the Recycle Bin, so nothing was deleted.')
    }
    if (!missing(a.max)) {
      const max = dword(a.max)
      if (Number.isNaN(max)) return no(UNREADABLE)
      bytes = max * MB
    }
  } else if (a.stored !== false) return no(UNREADABLE)

  for (const policy of a.policies as unknown[]) {
    if (!policy || typeof policy !== 'object') return no(UNREADABLE)
    const { off, percent } = policy as Record<string, unknown>
    if (!missing(off) && dword(off) !== 0) return no('The Recycle Bin is turned off on this PC by a Windows policy, so nothing was deleted.')
    if (!missing(percent)) {
      const share = dword(percent)
      if (Number.isNaN(share)) return no(UNREADABLE)
      bytes = Math.min(bytes, (a.total * share) / 100)
    }
  }
  return { ok: true, bytes }
}

export type ReadRecycleLimit = (path: string) => Promise<RecycleLimit>

export interface LimitDeps {
  fs: FileSystem
  powershell: RunPowerShell
  now?: () => number
}

/** An answer is used again for a few seconds, so that recycling 500 files does not start PowerShell 500 times. */
const KEEP_MS = 5000

export function createRecycleLimits(deps: LimitDeps): ReadRecycleLimit {
  const now = deps.now ?? Date.now
  const kept = new Map<string, { at: number; limit: RecycleLimit }>()
  return async (path) => {
    const no = (reason: string): RecycleLimit => ({ ok: false, reason })
    if (isNetworkPath(path)) return no('Network folders have no Recycle Bin, so nothing was deleted.')
    let root: string
    try {
      // the real folder: the path may lead through a junction or a drive letter made with subst
      const folder = fullPath(await deps.fs.realpath(win32.dirname(path)))
      if (!folder) return no(UNREADABLE)
      if (isNetworkPath(folder)) return no('Network folders have no Recycle Bin, so nothing was deleted.')
      root = win32.parse(folder).root
      const [here, top] = [await deps.fs.lstat(folder), await deps.fs.lstat(root)]
      if (here.dev !== top.dev) {
        return no('This folder belongs to a drive that is mounted inside another one, and its Recycle Bin is not known. Nothing was deleted.')
      }
    } catch {
      return no(UNREADABLE)
    }
    const old = kept.get(root)
    if (old && now() - old.at < KEEP_MS && now() >= old.at) return old.limit
    const r = await deps.powershell(LIMIT_SCRIPT, { root }, 15_000)
    const limit = r.ok && r.lines.length === 1 ? limitFrom(r.lines[0]) : no(UNREADABLE)
    if (limit.ok) kept.set(root, { at: now(), limit })
    else kept.delete(root)
    return limit
  }
}
