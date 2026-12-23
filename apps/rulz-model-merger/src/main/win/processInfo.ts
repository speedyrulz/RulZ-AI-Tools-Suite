// Facts about one Windows process by its number: its creation time and command line, read with
// `Get-CimInstance Win32_Process` through powershell.exe (wmic is gone from current Windows).
//
// The creation time is always produced by the same query and in the same text form (UTC, ISO 8601 with 7 decimals),
// both when the app records a process and when it later checks one, so the two can be compared as plain strings.
import { execFile } from 'node:child_process'

export interface WinProcessInfo {
  pid: number
  /** CreationDate as UTC ISO 8601 text (`2026-12-21T10:39:30.1234560Z`). */
  creationDate: string
  /** The full command line; null when Windows does not show it (another user's process). */
  commandLine: string | null
}

/** What a query found: the process, or that no process has this number, or that the query itself failed. */
export type ProcessQuery = { status: 'found'; info: WinProcessInfo } | { status: 'none' } | { status: 'unknown'; error: string }

/** PowerShell for one pid: prints one JSON object, or nothing when there is no such process. */
export function processQueryScript(pid: number): string {
  const n = Math.trunc(pid)
  if (!Number.isInteger(n) || n <= 0) throw new Error(`Invalid process number ${pid}`)
  return [
    "$ErrorActionPreference = 'Stop'",
    // Windows PowerShell writes to a pipe in the console's code page; the answer is read as UTF-8 (a path can hold an accent).
    'try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }',
    `$p = Get-CimInstance -ClassName Win32_Process -Filter 'ProcessId = ${n}'`,
    'if ($p) {',
    "  [pscustomobject]@{ pid = [int]$p.ProcessId; created = $p.CreationDate.ToUniversalTime().ToString('o'); cmd = $p.CommandLine } | ConvertTo-Json -Compress",
    '}'
  ].join('\n')
}

/** Parses the script's output. Empty output: no such process. */
export function parseProcessQuery(stdout: string): ProcessQuery {
  const text = stdout.replace(/^\uFEFF/, '').trim()
  if (!text) return { status: 'none' }
  try {
    const o = JSON.parse(text) as { pid?: unknown; created?: unknown; cmd?: unknown }
    if (typeof o.pid !== 'number' || typeof o.created !== 'string' || !o.created) return { status: 'unknown', error: 'unexpected answer' }
    return { status: 'found', info: { pid: o.pid, creationDate: o.created, commandLine: typeof o.cmd === 'string' ? o.cmd : null } }
  } catch {
    return { status: 'unknown', error: `unexpected answer: ${text.slice(0, 200)}` }
  }
}

export type PowerShellRunner = (script: string) => Promise<{ code: number | null; stdout: string; stderr: string }>

/** Runs a script with Windows PowerShell 5.1, hidden, no profile, passed as -EncodedCommand (no quoting problems). */
export const runPowerShell: PowerShellRunner = (script) =>
  new Promise((resolve) => {
    const encoded = Buffer.from(script, 'utf16le').toString('base64')
    execFile(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded],
      { windowsHide: true, timeout: 30_000, maxBuffer: 1 << 20 },
      (err, stdout, stderr) => {
        const code = err ? (typeof (err as { code?: unknown }).code === 'number' ? ((err as { code: number }).code as number) : null) : 0
        resolve({ code, stdout: String(stdout ?? ''), stderr: String(stderr ?? '') })
      }
    )
  })

/** Looks one process up. A failing PowerShell gives `unknown`, never `none`. */
export async function queryProcess(pid: number, run: PowerShellRunner = runPowerShell): Promise<ProcessQuery> {
  let script: string
  try {
    script = processQueryScript(pid)
  } catch (e) {
    return { status: 'unknown', error: (e as Error).message }
  }
  const r = await run(script)
  if (r.code !== 0) return { status: 'unknown', error: r.stderr.trim().slice(0, 300) || 'PowerShell did not answer' }
  return parseProcessQuery(r.stdout)
}

/**
 * Splits a Windows command line into arguments the way the C runtime (CommandLineToArgvW) does: spaces and tabs
 * separate, double quotes group, `\"` is a quote, 2n backslashes before a quote are n backslashes.
 */
export function splitCommandLine(cmd: string): string[] {
  const args: string[] = []
  let cur = ''
  let inArg = false
  let quoted = false
  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i]
    if (ch === '\\') {
      let n = 0
      while (cmd[i] === '\\') {
        n++
        i++
      }
      if (cmd[i] === '"') {
        cur += '\\'.repeat(Math.floor(n / 2))
        if (n % 2 === 1) cur += '"'
        else {
          quoted = !quoted
        }
        inArg = true
      } else {
        cur += '\\'.repeat(n)
        i--
        inArg = true
      }
      continue
    }
    if (ch === '"') {
      // "" inside quotes is a literal quote (MSVC 2008+)
      if (quoted && cmd[i + 1] === '"') {
        cur += '"'
        i++
      } else {
        quoted = !quoted
      }
      inArg = true
      continue
    }
    if ((ch === ' ' || ch === '\t') && !quoted) {
      if (inArg) args.push(cur)
      cur = ''
      inArg = false
      continue
    }
    cur += ch
    inArg = true
  }
  if (inArg) args.push(cur)
  return args
}
