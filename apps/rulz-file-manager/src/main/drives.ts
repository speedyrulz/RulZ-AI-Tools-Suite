// The drives of This PC, through System.IO.DriveInfo.
import type { Drive } from '@shared/types'
import type { RunPowerShell } from './systemPrograms'

// First one line per drive with what Windows knows at once, then one with its name and space: a network drive that does not
// answer then costs only its own details. Network drives come last.
export const DRIVES_SCRIPT = `
$all = @([System.IO.DriveInfo]::GetDrives())
foreach ($d in $all) { Write-Answer @{ path = $d.Name; type = [string]$d.DriveType } }
foreach ($d in ($all | Sort-Object { $_.DriveType -eq 'Network' })) {
  try {
    if ($d.IsReady) {
      Write-Answer @{ path = $d.Name; type = [string]$d.DriveType; label = $d.VolumeLabel; total = $d.TotalSize; free = $d.AvailableFreeSpace }
    }
  } catch { }
}
`

const KINDS: Record<string, [Drive['kind'], string]> = {
  Fixed: ['fixed', 'Local disk'],
  Removable: ['removable', 'USB drive'],
  Network: ['network', 'Network drive'],
  CDRom: ['cd', 'CD drive'],
  Ram: ['other', 'RAM disk']
}

const size = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null)

export function parseDrives(lines: readonly unknown[]): Drive[] {
  const found = new Map<string, Drive>()
  for (const line of lines) {
    if (!line || typeof line !== 'object') continue
    const { path, type, label, total, free } = line as Record<string, unknown>
    if (typeof path !== 'string' || !/^[A-Za-z]:\\$/.test(path)) continue
    const [kind, word] = KINDS[String(type)] ?? ['other', 'Drive']
    const name = typeof label === 'string' && label.trim() !== '' ? label.trim() : word
    found.set(path.toUpperCase(), { path: path.toUpperCase(), label: name, kind, total: size(total), free: size(free) })
  }
  return [...found.values()].sort((a, b) => a.path.localeCompare(b.path))
}

export function createDrives(powershell: RunPowerShell): () => Promise<Drive[]> {
  let running: Promise<Drive[]> | null = null
  // several windows that ask at the same time share one answer
  return () =>
    (running ??= powershell(DRIVES_SCRIPT, null, 10_000)
      .then((r) => parseDrives(r.lines))
      .finally(() => (running = null)))
}
