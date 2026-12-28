// The drives of This PC, through System.IO.DriveInfo. The free space alone comes without a program.
import type { Drive } from '@shared/types'
import { nodeFileSystem, type FileSystem } from './fileSystem'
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

/** So long a list may be used again when only the free space is asked for. */
const LIST_MS = 60_000

export interface DriveDeps {
  fs?: Pick<FileSystem, 'space'>
  /** Has Windows told about a new or a removed device since the last call? */
  devicesChanged?: () => boolean
  now?: () => number
}

/**
 * The same drives with their free space of now, or null when they are not the same any more. Network drives stay as they are:
 * one that does not answer would hold up a file thread. One drive after another, so that a broken one takes only one thread.
 */
async function withSpace(fs: Pick<FileSystem, 'space'>, drives: readonly Drive[]): Promise<Drive[] | null> {
  const out: Drive[] = []
  for (const drive of drives) {
    if (drive.kind !== 'fixed' && drive.kind !== 'removable') {
      out.push(drive)
      continue
    }
    const now = await fs.space(drive.path).catch(() => null)
    // pulled out, put in, or another one under the same letter
    if ((now?.total ?? null) !== drive.total) return null
    out.push({ ...drive, free: now?.free ?? null })
  }
  return out
}

/** `spaceOnly` is for a window that comes back to the front: PowerShell then starts only when the list is old or may be wrong. */
export function createDrives(powershell: RunPowerShell, deps: DriveDeps = {}): (spaceOnly?: boolean) => Promise<Drive[]> {
  const { fs = nodeFileSystem(), devicesChanged = () => false, now = () => performance.now() } = deps
  let running: Promise<Drive[]> | null = null
  let looking: Promise<Drive[] | null> | null = null
  let last: { drives: Drive[]; at: number } | null = null

  // several windows that ask at the same time share one answer
  const list = (): Promise<Drive[]> => {
    if (running) return running
    devicesChanged() // this list has them
    const at = now()
    return (running = powershell(DRIVES_SCRIPT, null, 10_000)
      .then((r) => {
        const drives = parseDrives(r.lines)
        last = drives.length > 0 ? { drives, at } : null
        return drives
      })
      .finally(() => (running = null)))
  }

  return async (spaceOnly = false) => {
    if (!spaceOnly || running || !last || now() - last.at >= LIST_MS || devicesChanged()) return list()
    looking ??= withSpace(fs, last.drives).finally(() => (looking = null))
    return (await looking) ?? list()
  }
}
