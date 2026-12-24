import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'

export const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    // A process nobody has waited for yet still has its id on Linux; it doesn't run any more.
    return process.platform !== 'linux' || !/^\d+ \(.*\) Z/.test(readFileSync(`/proc/${pid}/stat`, 'utf8'))
  } catch {
    return false
  }
}

/** The process numbers a test app wrote down in `file`. */
export const notedPids = (file: string): number[] => (existsSync(file) ? readFileSync(file, 'utf8').trim().split('\n').map(Number) : [])

/**
 * Those of them that still run. Windows soon gives the number of a program that ended to another one. A program writes
 * its number down after it started, so one that started later than the last line was written is another program. (So a
 * test begins with an empty file: with older lines in it, a line that is added makes them all look new.)
 * On Windows each comes with its name, start and command line, so that a failure shows what it is.
 */
export function stillRunning(file: string): (number | string)[] {
  return notedPids(file).flatMap((pid): (number | string)[] => {
    if (!alive(pid)) return []
    if (process.platform !== 'win32') return [pid]
    const script = `Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}' -ErrorAction Stop | ForEach-Object { 'found:' + $(if ($_.CreationDate) { ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds() }) + ' ' + $_.Name + ' ' + $_.CommandLine }`
    const found = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { encoding: 'utf8', windowsHide: true }).trim()
    // Nothing: it ended just now. No time after "found:": that can't be read, so it counts as still running.
    const started = Number(/^found:(\d*)/.exec(found)?.[1])
    const noted = statSync(file).mtimeMs
    return found === '' || started > noted ? [] : [`${pid}, noted by ${Math.round(noted)}, ${found}`]
  })
}
