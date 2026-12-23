// Checks before the own server starts: are ComfyUI and its Python there, is a port free, is the chosen GPU there and
// free, is there enough memory.
import { promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import type { GpuInfo, OwnServerSettings, PreflightCode, PreflightIssue, PreflightReport, RunningServer } from '@shared/types'
import { freeMemoryBytes, totalMemoryBytes } from '../win/system'
import { isFullWindowsPath, isInsideOrSame, isWslPath } from '../win/paths'
import { baseDirOf, comfyDirOf, pythonOf, USER_COMFY_PORT } from './launch'
import { scanForFreePort } from './ports'

export interface PreflightFacts {
  settings: OwnServerSettings
  gpus: GpuInfo[]
  runningServers: RunningServer[]
  freeRamGiB: number | null
  totalRamGiB: number | null
  port: number | null
  comfyFound: boolean
  pythonFound: boolean
  ownRunning: boolean
}

const GIB = 1024 ** 3

/** Flags the app sets itself; the user's extra options must not repeat or override them. */
export const MANAGED_FLAGS = [
  '--port',
  '--listen',
  '--base-directory',
  '--models-directory',
  '--cuda-device',
  '--cpu',
  '--extra-model-paths-config',
  '--output-directory',
  '--input-directory',
  '--user-directory',
  '--default-device'
]

/** The managed flags used in an extra-options string, including `--flag=value` forms and argparse abbreviations. */
export function findManagedFlags(extraArgs: string): string[] {
  const found = new Set<string>()
  for (const tok of extraArgs.split(/\s+/).filter(Boolean)) {
    if (!tok.startsWith('--')) continue
    const flag = tok.split('=')[0]
    for (const m of MANAGED_FLAGS) {
      // argparse accepts any unambiguous prefix of a flag, such as --base-dir
      if (flag === m || (flag.length >= 5 && m.startsWith(flag))) found.add(m)
    }
  }
  return [...found]
}

/** A folder setting the own server can use: a full Windows path (drive or share), not `~`, not a path into WSL. */
export function isUsableFolderPath(p: string): boolean {
  const t = p.trim()
  return isFullWindowsPath(t) && !isWslPath(t)
}

const fmt = (n: number): string => n.toFixed(1)

export function buildIssues(f: PreflightFacts): PreflightIssue[] {
  const issues: PreflightIssue[] = []
  const add = (code: PreflightCode, level: PreflightIssue['level'], message: string): void => {
    issues.push({ code, level, message })
  }
  const s = f.settings

  const badPaths: string[] = []
  if (!isUsableFolderPath(s.baseDir)) badPaths.push(`the base folder "${s.baseDir}"`)
  if (!isUsableFolderPath(s.comfyDir)) badPaths.push(`the ComfyUI folder "${s.comfyDir}"`)
  if (s.modelsDir.trim() && !isUsableFolderPath(s.modelsDir)) badPaths.push(`the models folder "${s.modelsDir}"`)
  if (isWslPath(s.python)) badPaths.push(`the Python "${s.python}"`)
  if (badPaths.length) {
    add('path-not-absolute', 'block', `${badPaths.join(', ')} must be a full Windows path, such as C:\\ai\\ComfyUI. Change it in the settings.`)
  } else if (isInsideOrSame(baseDirOf(s), comfyDirOf(s))) {
    add('base-in-comfy', 'block', `The base folder "${s.baseDir}" is inside the ComfyUI folder. Choose a base folder outside it, so the app's server never writes into your ComfyUI.`)
  }
  const managed = findManagedFlags(s.extraArgs)
  if (managed.length) {
    add('managed-arg', 'block', `The extra options contain ${managed.join(', ')}, which this app sets itself. Remove ${managed.length > 1 ? 'them' : 'it'} from the extra options.`)
  }

  if (!badPaths.length) {
    if (!f.comfyFound) {
      add('comfy-missing', 'block', `There is no ComfyUI (main.py) in ${s.comfyDir}. Set the right folder in the settings.`)
    } else if (!f.pythonFound) {
      add('python-missing', 'block', `The Python "${s.python}" was not found for the ComfyUI in ${s.comfyDir}. Set the right Python in the settings.`)
    }
  }
  if (f.port === null && !f.ownRunning) {
    add('no-free-port', 'block', `No port is free from ${s.portStart} upwards, so the server cannot start. Choose another starting port in the settings.`)
  }
  if (f.ownRunning) add('already-running', 'block', "The app's own ComfyUI server is already running. Stop it first if you want to start it again.")

  const dev = s.device
  if (dev.kind === 'gpu') {
    const gpu = f.gpus.find((g) => g.index === dev.index)
    if (!gpu) {
      add('gpu-unknown', 'confirm', `The GPU you chose (${dev.name}) was not found in the list from nvidia-smi, so you cannot see whether other ComfyUI servers are using it. Start anyway only if you know it is free.`)
    } else if (gpu.name.trim().toLowerCase() !== dev.name.trim().toLowerCase()) {
      add('gpu-changed', 'block', `GPU ${dev.index} is now ${gpu.name}, not the ${dev.name} you chose. Pick the GPU again on the Server page.`)
    } else {
      for (const srv of f.runningServers) {
        if (!srv.own && srv.gpuIndexes.includes(dev.index)) {
          add('gpu-in-use-by-server', 'confirm', `${gpu.name} is used by the ComfyUI server on port ${srv.port}; a second server on it can run out of memory and slow its renders down.`)
        }
      }
      const freeGiB = (gpu.memoryTotalMiB - gpu.memoryUsedMiB) / 1024
      if (freeGiB < 4) add('gpu-low-vram', 'info', `${gpu.name} has only ${fmt(Math.max(0, freeGiB))} GiB of video memory free right now, so large models may not fit.`)
    }
  }
  if (f.freeRamGiB !== null && f.freeRamGiB < s.minFreeRamGiB) {
    add('low-ram', 'confirm', `Only ${fmt(f.freeRamGiB)} GiB of memory is free and you asked for at least ${fmt(s.minFreeRamGiB)} GiB. Merging large models may make Windows swap or fail.`)
  }
  return issues
}

export interface PreflightDeps {
  settings: OwnServerSettings
  listGpus: () => Promise<GpuInfo[]>
  probe: (url: string) => Promise<RunningServer | null>
  ownRunning: boolean
  ownPort: number | null
  /** Ports held for the app's other server: never offered here, also while that server has not bound its port yet. */
  reservedPorts?: readonly number[]
  /** Test hooks. */
  isFile?: (p: string) => Promise<boolean>
  memory?: () => { free: number; total: number }
  scanPorts?: (start: number) => Promise<{ port: number | null; listening: Set<number> }>
}

const MAX_PROBED_PORTS = 40

/** Ports to look at for other ComfyUI servers: the usual ones, then the ports seen in use (1024 and up). */
export function portsToProbe(portStart: number, listening: Set<number>, ownPort: number | null): number[] {
  const first: number[] = []
  for (let p = USER_COMFY_PORT; p <= USER_COMFY_PORT + 11; p++) first.push(p)
  for (let p = portStart; p <= portStart + 11; p++) if (p >= 1 && p <= 65535) first.push(p)
  const rest = [...listening].filter((p) => p >= 1024).sort((a, b) => a - b)
  const all: number[] = []
  const seen = new Set<number>()
  for (const p of [...first, ...rest]) {
    if (p === ownPort || seen.has(p)) continue
    seen.add(p)
    all.push(p)
    if (all.length >= MAX_PROBED_PORTS) break
  }
  return all.sort((a, b) => a - b)
}

async function isFileOnDisk(p: string): Promise<boolean> {
  try {
    return (await fs.stat(p)).isFile()
  } catch {
    return false
  }
}

export async function runPreflight(d: PreflightDeps): Promise<PreflightReport> {
  const s = d.settings
  const isFile = d.isFile ?? isFileOnDisk
  const pathsOk = isUsableFolderPath(s.comfyDir) && !isWslPath(s.python)
  // nvidia-smi and the probes below (up to a second each on Windows) run at the same time.
  const files = Promise.all([
    pathsOk ? isFile(win32.join(comfyDirOf(s), 'main.py')) : Promise.resolve(false),
    pathsOk ? isFile(pythonOf(s)) : Promise.resolve(false),
    d.listGpus().catch(() => [] as GpuInfo[])
  ])
  // Read below; a port scan that throws first must not leave this rejection unhandled.
  files.catch(() => undefined)
  const scan = await (d.scanPorts ?? ((start: number) => scanForFreePort(start, undefined, undefined, d.reservedPorts)))(s.portStart)
  const port = d.ownRunning ? d.ownPort : scan.port

  const probePorts = portsToProbe(s.portStart, scan.listening, d.ownPort)
  const found = await Promise.all(probePorts.map((p) => d.probe(`http://127.0.0.1:${p}`).catch(() => null)))
  const runningServers = found.filter((x): x is RunningServer => x !== null)

  const [comfyFound, pythonFound, gpus] = await files
  const mem = (d.memory ?? (() => ({ free: freeMemoryBytes(), total: totalMemoryBytes() })))()
  const freeRamGiB = Number.isFinite(mem.free) && mem.total > 0 ? mem.free / GIB : null
  const totalRamGiB = Number.isFinite(mem.total) && mem.total > 0 ? mem.total / GIB : null

  const facts: PreflightFacts = {
    settings: s,
    gpus,
    runningServers,
    freeRamGiB,
    totalRamGiB,
    port,
    comfyFound,
    pythonFound,
    ownRunning: d.ownRunning
  }
  return { freeRamGiB, totalRamGiB, gpus, runningServers, port, issues: buildIssues(facts) }
}
