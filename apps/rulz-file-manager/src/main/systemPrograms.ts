// Runs the few Windows programs the app needs: by absolute path, without a window, with a time limit. Paths of the user's
// files never go into a command line: they go through stdin as UTF-8 JSON, or as the working directory.
import { spawn } from 'node:child_process'
import { win32 } from 'node:path'

export interface RunOptions {
  stdin?: string
  cwd?: string
  timeoutMs: number
  maxBytes?: number
  /** At the time limit, also ends the programs that it started. */
  wholeTree?: boolean
  /** Instead of the app's own environment. */
  env?: Record<string, string | undefined>
}

export interface RunResult {
  /** null when it did not end by itself (time limit, too much output) or could not start. */
  code: number | null
  stdout: Buffer
  stderr?: Buffer
  timedOut: boolean
}

export type RunProgram = (file: string, args: string[], options: RunOptions) => Promise<RunResult>

type Env = Record<string, string | undefined>

export function system32(env: Env = process.env): string {
  const root = env.SystemRoot ?? env.SYSTEMROOT ?? env.windir
  return win32.join(root && /^[A-Za-z]:\\/.test(root) ? root : 'C:\\Windows', 'System32')
}

/** Settings of the user's own shells that would change what our calls do. */
export function cleanEnv(env: Env = process.env): Env {
  const out: Env = {}
  for (const [key, value] of Object.entries(env)) {
    // DIRCMD adds switches to dir; PowerShell 7's PSModulePath breaks the modules of Windows PowerShell 5.1
    if (!/^(dircmd|copycmd|psmodulepath|prompt)$/i.test(key)) out[key] = value
  }
  return out
}

/** Never throws: a program that cannot start answers with code null. */
export const runProgram: RunProgram = (file, args, options) =>
  new Promise((done) => {
    const chunks: Buffer[] = []
    const errors: Buffer[] = []
    let errorBytes = 0
    let bytes = 0
    let ended = false
    let timedOut = false
    const finish = (code: number | null): void => {
      if (ended) return
      ended = true
      clearTimeout(timer)
      done({ code, stdout: Buffer.concat(chunks), stderr: Buffer.concat(errors), timedOut })
    }
    let timer: NodeJS.Timeout | undefined
    try {
      const child = spawn(file, args, { cwd: options.cwd, windowsHide: true, shell: false, env: cleanEnv(options.env), stdio: ['pipe', 'pipe', 'pipe'] })
      timer = setTimeout(() => {
        timedOut = true
        if (!options.wholeTree || child.pid === undefined) {
          child.kill()
          finish(null)
          return
        }
        const killer = spawn(win32.join(system32(), 'taskkill.exe'), ['/pid', String(child.pid), '/t', '/f'], { windowsHide: true, stdio: 'ignore' })
        const gone = (): void => {
          child.kill()
          finish(null)
        }
        killer.on('error', gone)
        killer.on('close', gone)
      }, options.timeoutMs)
      child.on('error', () => finish(null))
      child.stdout.on('data', (chunk: Buffer) => {
        if (ended) return
        chunks.push(chunk)
        bytes += chunk.length
        if (bytes > (options.maxBytes ?? 32 * 1024 * 1024)) {
          child.kill()
          finish(null)
        }
      })
      child.stderr.on('data', (chunk: Buffer) => {
        // read on, so that the program never waits for us, but keep only the end
        errors.push(chunk)
        errorBytes += chunk.length
        while (errors.length > 1 && errorBytes - errors[0].length >= 64 * 1024) errorBytes -= errors.shift()!.length
      })
      child.stdin.on('error', () => undefined)
      child.stdin.end(options.stdin ?? '', 'utf8')
      child.on('close', (code) => finish(code))
    } catch {
      finish(null)
    }
  })

// The console code page would spoil names outside it, so both directions are plain UTF-8 bytes.
const PRELUDE = `
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$utf8 = New-Object System.Text.UTF8Encoding $false
$stdout = [Console]::OpenStandardOutput()
function Write-Answer($value) {
  $bytes = $utf8.GetBytes((ConvertTo-Json -InputObject $value -Compress -Depth 4) + "\`n")
  $stdout.Write($bytes, 0, $bytes.Length)
  $stdout.Flush()
}
$reader = New-Object System.IO.StreamReader ([Console]::OpenStandardInput()), $utf8
$text = $reader.ReadToEnd()
if ($text) { $given = $text | ConvertFrom-Json }
`

/** Arguments for Windows PowerShell 5.1 with one of the app's fixed scripts. `$given` is the JSON from stdin. */
export function powershellArgs(script: string): string[] {
  return ['-NoLogo', '-NoProfile', '-NonInteractive', '-STA', '-EncodedCommand', Buffer.from(PRELUDE + script, 'utf16le').toString('base64')]
}

export interface PowerShellAnswer {
  ok: boolean
  /** One parsed JSON value per line that the script wrote (also when it was stopped by the time limit). */
  lines: unknown[]
}

export type RunPowerShell = (script: string, input: unknown, timeoutMs: number) => Promise<PowerShellAnswer>

export function createPowerShell(run: RunProgram = runProgram, env: Env = process.env): RunPowerShell {
  const file = win32.join(system32(env), 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  return async (script, input, timeoutMs) => {
    const r = await run(file, powershellArgs(script), { stdin: JSON.stringify(input ?? null), timeoutMs })
    const lines: unknown[] = []
    for (const line of r.stdout.toString('utf8').split('\n')) {
      if (line.trim() === '') continue
      try {
        lines.push(JSON.parse(line))
      } catch {
        /* a line that was cut off by the time limit */
      }
    }
    return { ok: r.code === 0, lines }
  }
}
