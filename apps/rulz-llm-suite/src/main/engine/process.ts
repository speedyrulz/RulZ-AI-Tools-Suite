import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { join } from 'node:path'

/**
 * Folders holding DLLs a llama.cpp build commonly links against but that are often not on the
 * PATH Windows gives apps started from Explorer: the CUDA runtime and OpenSSL.
 */
function runtimeDllDirs(): string[] {
  const dirs: string[] = []
  const cuda = process.env.CUDA_PATH
  if (cuda) dirs.push(join(cuda, 'bin', 'x64'), join(cuda, 'bin'))
  dirs.push('C:\\OpenSSL-Win64\\bin', 'C:\\Program Files\\OpenSSL-Win64\\bin', 'C:\\Program Files\\OpenSSL\\bin')
  return dirs.filter((d) => existsSync(d))
}

/** The GPUs (uuids) in the app's own order, when it numbers them itself; see gpuOrder.ts. */
let cudaOrder: string | null = null

/** Set by HardwareMonitor together with the snapshot that is numbered this way; null = the app does not number the cards. */
export function setCudaOrder(visibleDevices: string | null): void {
  cudaOrder = visibleDevices
}

/**
 * Environment for llama.cpp child processes. CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA0/CUDA1
 * match nvidia-smi's GPU numbering (CUDA otherwise orders by speed); where the app numbers the
 * GPUs itself, CUDA_VISIBLE_DEVICES lists them in that order.
 */
export function engineEnv(): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env, CUDA_DEVICE_ORDER: 'PCI_BUS_ID' }
  if (cudaOrder !== null) env.CUDA_VISIBLE_DEVICES = cudaOrder
  const extra = runtimeDllDirs()
  if (extra.length) {
    const pathKey = Object.keys(env).find((k) => k.toLowerCase() === 'path') ?? 'PATH'
    env[pathKey] = [...extra, env[pathKey] ?? ''].join(';')
  }
  return env
}

/** Explains Windows loader exit codes, which come with no output at all. */
export function describeExitCode(code: number | null): string | undefined {
  if (code === null) return undefined
  const unsigned = code < 0 ? code + 0x100000000 : code
  switch (unsigned) {
    case 0xc0000135:
      return 'A DLL that llama-server.exe needs could not be found (Windows error 0xC0000135). Make sure the CUDA and OpenSSL DLLs it was built against are installed and on PATH, or copy them next to llama-server.exe.'
    case 0xc000007b:
      return 'llama-server.exe or one of its DLLs is the wrong architecture (Windows error 0xC000007B).'
    case 0xc0000139:
      return 'A DLL loaded by llama-server.exe is the wrong version (Windows error 0xC0000139, entry point not found).'
    case 0xc0000005:
      return 'llama-server.exe crashed (access violation, 0xC0000005).'
    default:
      return undefined
  }
}

/**
 * Explains load failures that llama-server's log names plainly but buries among follow-on errors.
 * `rental` is set for a server on a vast.ai rental, where the fix is another build tag, not a rebuild.
 */
export function describeLoadLog(log: readonly string[], rental?: { label: string; tag: string }): string | undefined {
  for (const line of log) {
    const arch = line.match(/unknown model architecture:\s*'([^']*)'/i)?.[1]
    if (arch === undefined) continue
    if (rental) {
      return (
        `The llama.cpp build on ${rental.label} (${rental.tag}) does not support the model type '${arch}'. ` +
        'On the vast.ai page, open Advanced, set "llama.cpp build for instances" to a newer build and save. ' +
        'Then install the engine on the rental (the button can take a minute to appear) and load again; the model files stay. ' +
        'Build tags are listed at github.com/ggml-org/llama.cpp/releases. If the newest build does not support this type either, the model needs a later llama.cpp release.'
      )
    }
    return (
      `This llama.cpp build does not support the model type '${arch}'. ` +
      'Update llama.cpp and rebuild llama-server to get newer model types. ' +
      'If the newest llama.cpp does not list this type either, the model needs a llama.cpp fork or a later llama.cpp release.'
    )
  }
  return undefined
}

export interface CaptureResult {
  code: number | null
  output: string
}

/** Runs a short-lived command and returns combined stdout+stderr. */
export function runCapture(exe: string, args: string[], cwd: string, timeoutMs = 15000): Promise<CaptureResult> {
  return new Promise((resolve) => {
    let output = ''
    let settled = false
    const child = spawn(exe, args, { cwd, env: engineEnv(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    const finish = (code: number | null, extra = ''): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({ code, output: output + extra })
    }
    const timer = setTimeout(() => {
      killTree(child.pid)
      finish(null, '\n[timed out]')
    }, timeoutMs)
    child.stdout.on('data', (d: Buffer) => (output += d.toString()))
    child.stderr.on('data', (d: Buffer) => (output += d.toString()))
    child.on('error', (err) => finish(null, `\n${err.message}`))
    child.on('close', (code) => finish(code))
  })
}

/** Kills a process and all of its children. */
export function killTree(pid: number | undefined | null, sync = false): void {
  if (!pid) return
  if (process.platform === 'win32') {
    const args = ['/pid', String(pid), '/T', '/F']
    if (sync) spawnSync('taskkill', args, { windowsHide: true, stdio: 'ignore' })
    else spawn('taskkill', args, { windowsHide: true, stdio: 'ignore' }).on('error', () => undefined)
    return
  }
  try {
    process.kill(pid, 'SIGTERM')
  } catch {
    // already gone
  }
}

/** The programs the app starts model servers with. */
export type ServerProgram = 'llama-server' | 'basalt'

/** PIDs of every running process of a server program, from one process listing (used to clean up after a crash). */
export function serverPids(program: ServerProgram): Set<number> {
  if (process.platform !== 'win32') return new Set()
  const r = spawnSync('tasklist', ['/FI', `IMAGENAME eq ${program}.exe`, '/FO', 'CSV', '/NH'], {
    windowsHide: true,
    encoding: 'utf8'
  })
  return parseTasklistPids(r.stdout ?? '', program)
}

/** Reads the PID column of `tasklist /FO CSV /NH` output for the rows of a server program. */
export function parseTasklistPids(csv: string, program: ServerProgram = 'llama-server'): Set<number> {
  const row = new RegExp(`^"([^"]*${program}[^"]*)","(\\d+)"`, 'i')
  const pids = new Set<number>()
  for (const line of csv.split(/\r?\n/)) {
    const m = row.exec(line.trim())
    if (m) pids.add(Number(m[2]))
  }
  return pids
}

/** True while a process with this PID exists. */
export function isPidAlive(pid: number | undefined | null): boolean {
  if (!pid) return false
  try {
    process.kill(pid, 0)
    return true
  } catch (err) {
    // EPERM: it exists but belongs to someone else.
    return (err as NodeJS.ErrnoException).code === 'EPERM'
  }
}

export function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close(() => (port ? resolve(port) : reject(new Error('Could not allocate a port'))))
    })
  })
}

export { splitArgs } from '@shared/engineOptions'
