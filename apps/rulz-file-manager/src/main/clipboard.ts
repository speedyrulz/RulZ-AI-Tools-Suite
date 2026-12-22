// The Windows clipboard's file list, shared with File Explorer, through Windows PowerShell (.NET's Clipboard needs -STA).
import { Refused } from './errors'
import { fullPath } from './paths'
import type { RunPowerShell } from './systemPrograms'

export interface ClipboardFiles {
  mode: 'copy' | 'move'
  paths: string[]
}

export interface FileClipboard {
  read(): Promise<ClipboardFiles | null>
  write(files: ClipboardFiles): Promise<void>
  /** Empties the clipboard, but only if it still holds exactly this. */
  clearIfSame(files: ClipboardFiles): Promise<void>
}

const COPY = 1
const MOVE = 2
const LINK = 4
const TIME_LIMIT = 15_000

// .NET cuts a path from a file list at 259 characters without a word. The app's own copies carry the whole paths in a format
// of their own; a cut path from another program is refused, as it could name another file.
const OWN_FORMAT = 'RulZ File Manager Paths'
const CUT_AT = 259

const READ = `
Add-Type -AssemblyName System.Windows.Forms
function Read-Files {
  $data = [System.Windows.Forms.Clipboard]::GetDataObject()
  if ($null -eq $data -or -not $data.GetDataPresent('FileDrop')) { return @{ paths = $null; effect = $null } }
  $effect = $null
  try {
    $stream = $data.GetData('Preferred DropEffect')
    if ($stream -is [System.IO.Stream]) {
      $buffer = New-Object byte[] 4
      $stream.Position = 0
      if ($stream.Read($buffer, 0, 4) -eq 4) { $effect = [BitConverter]::ToInt32($buffer, 0) }
    }
  } catch { $effect = $null }
  $paths = [string[]]@($data.GetData('FileDrop'))
  $own = $data.GetData('${OWN_FORMAT}')
  if ($own -is [System.IO.MemoryStream]) {
    try {
      $list = $utf8.GetString($own.ToArray()).TrimEnd([char]0) | ConvertFrom-Json
      $whole = [string[]]@($list | ForEach-Object { $_ })
      if ($whole.Count -eq $paths.Count) { return @{ paths = $whole; effect = $effect; own = $true } }
    } catch { }
  }
  return @{ paths = $paths; effect = $effect; own = $false }
}
`

export const READ_SCRIPT = `${READ}
Write-Answer (Read-Files)
`

// SetDataObject with $true keeps the list on the clipboard after this process has ended.
export const WRITE_SCRIPT = `
Add-Type -AssemblyName System.Windows.Forms
$data = New-Object System.Windows.Forms.DataObject
$data.SetData('FileDrop', $true, [string[]]@($given.paths))
$stream = New-Object System.IO.MemoryStream
$stream.Write([BitConverter]::GetBytes([int]$given.effect), 0, 4)
$data.SetData('Preferred DropEffect', $stream)
$whole = $utf8.GetBytes((ConvertTo-Json -InputObject ([string[]]@($given.paths)) -Compress))
$data.SetData('${OWN_FORMAT}', (New-Object System.IO.MemoryStream (, $whole)))
[System.Windows.Forms.Clipboard]::SetDataObject($data, $true, 10, 100)
Write-Answer @{ done = $true }
`

export const CLEAR_SCRIPT = `${READ}
$now = Read-Files
$same = $null -ne $now.paths -and $now.effect -eq $given.effect -and $now.paths.Count -eq @($given.paths).Count
if ($same) {
  for ($i = 0; $i -lt $now.paths.Count; $i++) { if ($now.paths[$i] -cne @($given.paths)[$i]) { $same = $false } }
}
if ($same) { [System.Windows.Forms.Clipboard]::Clear() }
Write-Answer @{ done = $same }
`

/** Move only when the effect says move and nothing else; missing, unreadable or mixed means copy. */
export function modeOfEffect(effect: unknown): 'copy' | 'move' {
  if (typeof effect !== 'number' || !Number.isInteger(effect)) return 'copy'
  return (effect & MOVE) !== 0 && (effect & COPY) === 0 ? 'move' : 'copy'
}

/** What the read script answered; null when there are no files. Throws when the answer is not one. */
export function parseClipboard(answer: unknown): ClipboardFiles | null {
  if (!answer || typeof answer !== 'object') throw new Refused('The Windows clipboard could not be read. Try again.')
  const { paths, effect, own } = answer as { paths?: unknown; effect?: unknown; own?: unknown }
  if (paths === null || paths === undefined) return null
  const list = (Array.isArray(paths) ? paths : [paths]).filter((p): p is string => typeof p === 'string' && fullPath(p) !== null)
  if (own !== true && list.some((p) => p.length >= CUT_AT)) {
    throw new Refused('A path on the clipboard is too long to be read. Copy it in RulZ File Manager instead.')
  }
  return list.length === 0 ? null : { mode: modeOfEffect(effect), paths: list }
}

function effectOf(mode: 'copy' | 'move'): number {
  return mode === 'move' ? MOVE : COPY | LINK
}

export function createFileClipboard(powershell: RunPowerShell): FileClipboard {
  return {
    async read() {
      const r = await powershell(READ_SCRIPT, null, TIME_LIMIT)
      if (!r.ok || r.lines.length === 0) throw new Refused('The Windows clipboard could not be read. Another program may be using it. Try again.')
      return parseClipboard(r.lines[r.lines.length - 1])
    },
    async write(files) {
      const r = await powershell(WRITE_SCRIPT, { paths: files.paths, effect: effectOf(files.mode) }, TIME_LIMIT)
      if (!r.ok) throw new Refused('The files could not be put on the Windows clipboard. Another program may be using it. Try again.')
    },
    async clearIfSame(files) {
      await powershell(CLEAR_SCRIPT, { paths: files.paths, effect: effectOf(files.mode) }, TIME_LIMIT)
    }
  }
}
