import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { open, readdir, statfs } from 'node:fs/promises'
import { join } from 'node:path'
import {
  cudaText,
  decodeWslList,
  driveOf,
  findDistInfo,
  formatSize,
  freeSpaceLevel,
  hasDistro,
  ONNX_FIX,
  onnxruntimeClash,
  parseDriverCuda,
  parseTorchVersion,
  torchNeedsNewerDriver,
  venvNames,
  WSL_APPS,
  WSL_DISTRO,
  worstLevel,
  type CheckItem,
  type CheckRow,
  type CudaVersion
} from '@shared/maintenance'
import type { AppView } from '@shared/types'
import { capture, nvidiaSmiText } from './process'

// "Check all apps": reads each installed app's folders and its Python environment and says in plain words what is fine
// and what is not. It starts no app and loads no model: PyTorch's version is read from its package folder, never by
// importing it. Everything that touches the PC goes through HealthDeps, so the checks run on a fake PC in the tests.

/** How long one step (starting an environment's Python, asking WSL, reading a folder) may take before it counts as failed. */
export const STEP_TIMEOUT_MS = 8000
/** The environment's Python must start and answer within this. */
export const PYTHON_TIMEOUT_MS = 5000
/** Apps checked at the same time. */
export const CHECK_PARALLEL = 3

export interface HealthDeps {
  exists: (path: string) => boolean
  /** The names in a folder; null when it can't be read. */
  list: (dir: string) => Promise<string[] | null>
  /** The first bytes of a text file; null when it can't be read. */
  head: (file: string, bytes: number) => Promise<string | null>
  /** Starts the environment's python.exe with `-c "import sys;print(sys.version)"`; its output, or null on failure or after the timeout. */
  python: (exe: string) => Promise<string | null>
  /** The plain nvidia-smi text; null when it is missing or fails. */
  nvidia: () => Promise<string | null>
  /** The WSL distros (wsl.exe -l -q); null when WSL can't be asked. */
  wsl: () => Promise<string[] | null>
  /** Free bytes on the drive of a path; null when unknown. */
  free: (path: string) => Promise<number | null>
}

/** Runs one step with a time limit; a step that fails or hangs gives `fallback`, so one app never holds up the rest. */
export async function guard<T>(step: () => Promise<T>, fallback: T, ms = STEP_TIMEOUT_MS): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([
      step(),
      new Promise<T>((resolve) => {
        timer = setTimeout(() => resolve(fallback), ms)
      })
    ])
  } catch {
    return fallback
  } finally {
    if (timer) clearTimeout(timer)
  }
}

/** What the run asks the PC only once, however many apps need it. */
class Shared {
  private driver: Promise<{ text: string | null; cuda: CudaVersion | null }> | null = null
  private wslList: Promise<string[] | null> | null = null
  constructor(private readonly deps: HealthDeps) {}

  nvidia(): Promise<{ text: string | null; cuda: CudaVersion | null }> {
    this.driver ??= guard(() => this.deps.nvidia(), null).then((text) => ({ text, cuda: parseDriverCuda(text) }))
    return this.driver
  }

  wsl(): Promise<string[] | null> {
    this.wslList ??= guard(() => this.deps.wsl(), null)
    return this.wslList
  }
}

const item = (level: CheckItem['level'], text: string): CheckItem => ({ level, text })

/** The checks of one installed app. */
async function checkApp(view: AppView, deps: HealthDeps, shared: Shared): Promise<CheckRow> {
  const { app, installed } = view
  const name = app.name
  if (!installed) return { appId: app.id, name, level: 'ok', items: [], repair: false }
  const items: CheckItem[] = []
  let repair = false
  const dir = installed.dir

  // 1. The folder, the program file and the setup: the same facts as "Files missing" and "Setup incomplete" on the cards.
  if (!deps.exists(dir)) {
    items.push(item('danger', `Install folder not found: ${dir}. If it is on another drive, connect that drive.`))
    return { appId: app.id, name, level: 'danger', items, repair: false }
  }
  items.push(item('ok', `Install folder found: ${dir}`))
  if (installed.needsSetup) {
    items.push(item('warn', 'Setup is not finished. Repair runs the setup steps again.'))
    repair = installed.managed
  } else {
    items.push(item('ok', 'Setup finished'))
    items.push(
      view.missing
        ? item('danger', `Files missing: the program file ${installed.launchPath} is not there.`)
        : item('ok', 'Program file found')
    )
  }

  // 2. The Python environment.
  const venv = await findVenv(app, dir, deps)
  if (venv) {
    const exe = join(dir, venv, 'Scripts', 'python.exe')
    const out = await guard(() => deps.python(exe), null, PYTHON_TIMEOUT_MS)
    const version = out ? /\d+\.\d+(?:\.\d+)?/.exec(out)?.[0] : undefined
    if (version) {
      items.push(item('ok', `Python ${version} runs in ${venv}`))
    } else {
      items.push(item('danger', `The Python in ${venv} does not start (or took longer than 5 seconds). ${installed.managed ? 'Repair rebuilds it.' : ''}`.trim()))
      repair = repair || installed.managed
    }
    items.push(...(await packageChecks(view, join(dir, venv, 'Lib', 'site-packages'), deps, shared)))
  } else if (venvNames(app).length && installed.managed && !installed.needsSetup) {
    items.push(item('danger', 'The Python environment folder (.venv or venv) is missing. Repair makes it again.'))
    repair = true
  }

  // 3. WSL, for the apps that run in it.
  if (WSL_APPS.has(app.id)) {
    const list = await shared.wsl()
    if (list === null) items.push(item('warn', "Couldn't ask WSL (wsl.exe is missing or did not answer). The launcher does not install WSL."))
    else if (hasDistro(list)) items.push(item('ok', `WSL distro ${WSL_DISTRO} found`))
    else if (list.length) items.push(item('warn', `WSL has no ${WSL_DISTRO} distro (found: ${list.join(', ')}). The app can use another one if you set it in its settings.`))
    else items.push(item('danger', `WSL has no distro installed. The app needs ${WSL_DISTRO}; the launcher does not install it.`))
  }

  // 4. Free space on the drive the app is installed on.
  const drive = driveOf(dir)
  const free = drive ? await guard(() => deps.free(dir), null) : null
  if (free === null) items.push(item('warn', `Couldn't read the free space${drive ? ` on ${drive}` : ''}.`))
  else {
    const level = freeSpaceLevel(free)
    const tail = level === 'danger' ? ' Less than 5 GB: installs and updates may fail.' : level === 'warn' ? ' Less than 20 GB.' : ''
    items.push(item(level, `Free space on ${drive}: ${formatSize(free)}.${tail}`))
  }

  return { appId: app.id, name, level: worstLevel(items), items, repair }
}

/** The folder of the app's Python environment (.venv or venv) that has a python.exe, or null (also for an app without one). */
async function findVenv(app: AppView['app'], dir: string, deps: HealthDeps): Promise<string | null> {
  for (const n of venvNames(app)) if (deps.exists(join(dir, n, 'Scripts', 'python.exe'))) return n
  return null
}

/** PyTorch against the driver, and the onnxruntime clash, read from the environment's package folders. */
async function packageChecks(view: AppView, site: string, deps: HealthDeps, shared: Shared): Promise<CheckItem[]> {
  const items: CheckItem[] = []
  const heavy = !!view.app.gpuHeavy
  const entries = await guard(() => deps.list(site), null)
  if (!entries) return items

  const torchDir = findDistInfo(entries, 'torch')
  const meta = torchDir ? await guard(() => deps.head(join(site, torchDir, 'METADATA'), 4096), null) : null
  const torch = meta ? parseTorchVersion(meta) : null
  if (torch) {
    if (torch.build === 'cuda' && torch.cuda) {
      const driver = await shared.nvidia()
      if (!driver.text) {
        items.push(item(heavy ? 'warn' : 'ok', `No NVIDIA driver found (PyTorch ${torch.version} is built for CUDA ${cudaText(torch.cuda)}).`))
      } else if (!driver.cuda) {
        items.push(item(heavy ? 'warn' : 'ok', `PyTorch ${torch.version} is built for CUDA ${cudaText(torch.cuda)}; the driver's CUDA version could not be read.`))
      } else if (torchNeedsNewerDriver(torch.cuda, driver.cuda)) {
        items.push(
          item(
            'danger',
            `PyTorch ${torch.version} needs CUDA ${cudaText(torch.cuda)}, but the NVIDIA driver offers only ${cudaText(driver.cuda)}. Update the NVIDIA driver, or Repair to get a PyTorch built for an older CUDA.`
          )
        )
      } else {
        items.push(item('ok', `PyTorch ${torch.version} (CUDA ${cudaText(torch.cuda)}) fits the driver (CUDA ${cudaText(driver.cuda)}).`))
      }
    } else if (torch.build === 'cpu' || torch.build === 'plain') {
      const what = torch.build === 'cpu' ? 'is a CPU build' : 'has no CUDA tag (on Windows that usually means a CPU build)'
      items.push(item(heavy ? 'warn' : 'ok', `PyTorch ${torch.version} ${what}${heavy ? ': this app works much slower, or not at all, without CUDA.' : '.'}`))
    } else {
      items.push(item('ok', `PyTorch ${torch.version}`))
    }
  }

  if (onnxruntimeClash(entries)) items.push(item('danger', `Both onnxruntime and onnxruntime-gpu are installed, so the GPU one is not used. ${ONNX_FIX}`))
  return items
}

/** Runs `work` over `list` with at most `limit` at a time. */
export async function mapLimit<T>(list: readonly T[], limit: number, work: (x: T) => Promise<void>): Promise<void> {
  let next = 0
  const run = async (): Promise<void> => {
    while (next < list.length) await work(list[next++])
  }
  await Promise.all(Array.from({ length: Math.min(limit, list.length) }, run))
}

/** Checks every installed app, a few at a time. `onRow` gets each row as it is ready; a failing app gets a row saying so. */
export async function checkAll(views: readonly AppView[], deps: HealthDeps, onRow?: (row: CheckRow) => void): Promise<CheckRow[]> {
  const installed = views.filter((v) => v.installed)
  const shared = new Shared(deps)
  const rows = new Map<string, CheckRow>()
  await mapLimit(installed, CHECK_PARALLEL, async (view) => {
    let row: CheckRow
    try {
      row = await checkApp(view, deps, shared)
    } catch (e) {
      row = { appId: view.app.id, name: view.app.name, level: 'warn', items: [item('warn', `The check failed: ${e instanceof Error ? e.message : String(e)}`)], repair: false }
    }
    rows.set(view.app.id, row)
    onRow?.(row)
  })
  return installed.map((v) => rows.get(v.app.id)!)
}

// ---------- The real PC ----------

export function realDeps(): HealthDeps {
  return {
    exists: (p) => existsSync(p),
    list: (dir) => readdir(dir).catch(() => null),
    head: async (file, bytes) => {
      let fh
      try {
        fh = await open(file, 'r')
        const buf = Buffer.alloc(bytes)
        const { bytesRead } = await fh.read(buf, 0, bytes, 0)
        return buf.subarray(0, bytesRead).toString('utf8')
      } catch {
        return null
      } finally {
        await fh?.close().catch(() => undefined)
      }
    },
    python: (exe) => capture(exe, ['-c', 'import sys;print(sys.version)'], PYTHON_TIMEOUT_MS),
    nvidia: () => nvidiaSmiText(),
    wsl: () =>
      new Promise((resolve) => {
        // Only lists the distros: nothing is started. The output is UTF-16, so it is read as bytes.
        execFile('wsl.exe', ['-l', '-q'], { encoding: 'buffer', timeout: STEP_TIMEOUT_MS, windowsHide: true }, (err, stdout) => {
          resolve(err ? null : decodeWslList(stdout))
        })
      }),
    free: async (path) => {
      try {
        const s = await statfs(path)
        return Number(s.bavail) * Number(s.bsize)
      } catch {
        return null
      }
    }
  }
}
