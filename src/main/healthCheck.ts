import { execFile, spawn } from 'node:child_process'
import { open, readdir, stat, statfs } from 'node:fs/promises'
import { join } from 'node:path'
import {
  cudaFit,
  cudaText,
  decodeWslList,
  driveOf,
  findDistInfo,
  formatSize,
  freeSpaceLevel,
  hasDistro,
  onnxFix,
  onnxruntimeClash,
  parseDriverCuda,
  parsePythonProbe,
  parseTorchVersion,
  PY_PROBE_ARGS,
  venvNames,
  WSL_APPS,
  WSL_DISTRO,
  worstLevel,
  type CheckItem,
  type CheckRow,
  type CudaVersion
} from '@shared/maintenance'
import type { AppView } from '@shared/types'
import { killTreeAndWait, nvidiaSmiText, TREE_LIST_TIMEOUT_MS } from './process'

// "Check all apps": reads each installed app's folders and its Python environment and says in plain words what is fine
// and what is not. It starts no app and loads no model: PyTorch's version is read from its package folder, never by
// importing it. Everything that touches the PC goes through HealthDeps, so the checks run on a fake PC in the tests.

/** How long one step (starting an environment's Python, asking WSL, reading a folder) may take before it counts as failed. */
export const STEP_TIMEOUT_MS = 8000
/** The environment's Python must start and answer within this. */
export const PYTHON_TIMEOUT_MS = 5000
/** Apps checked at the same time. */
export const CHECK_PARALLEL = 3

/** The probe's Python did not end when its process tree was ended: it is still running. */
export interface PythonStuck {
  stuck: true
}

export interface HealthDeps {
  /** Whether the path is there. Answers false only for "not there"; any other failure (no access, a disk error) rejects. */
  exists: (path: string) => Promise<boolean>
  /** The names in a folder; null when it can't be read. */
  list: (dir: string) => Promise<string[] | null>
  /** The first bytes of a text file; null when it can't be read. */
  head: (file: string, bytes: number) => Promise<string | null>
  /** Starts the environment's python.exe with PY_PROBE_ARGS (isolated, no site); its output, or null on failure or after the timeout (the probe's own process tree is ended). */
  python: (exe: string) => Promise<string | null | PythonStuck>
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
  const here = await guard<boolean | undefined>(() => deps.exists(dir), undefined)
  if (here === undefined) {
    items.push(item('warn', `Couldn't look at the install folder ${dir} (no access, or the drive did not answer), so it was not checked.`))
    return { appId: app.id, name, level: 'warn', items, repair: false }
  }
  if (!here) {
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
  const found = await findVenv(app, dir, deps)
  const venv = found.venv
  // A failed look at any candidate is said, also when another candidate works: the failed one may be the one in use.
  if (found.failed && venvNames(app).length) {
    items.push(item('warn', "Couldn't look at the Python environment (no access, or the folder did not answer), so it was not fully checked."))
  }
  if (venv) {
    const exe = join(dir, venv, 'Scripts', 'python.exe')
    // The probe owns its own stop (listing up to TREE_LIST_TIMEOUT_MS + taskkill 5 s + wait 2 s): this outer limit is longer
    // than all of that, and running out of it counts as stuck, never as a clean result.
    const out = await guard(() => deps.python(exe), { stuck: true } as const, PYTHON_TIMEOUT_MS + TREE_LIST_TIMEOUT_MS + 5_000 + 2_000 + 10_000)
    const stuck = !!out && typeof out === 'object'
    const version = typeof out === 'string' ? parsePythonProbe(out) : null
    if (stuck) {
      repair = false
      items.push(item('danger', `The check could not stop the Python of ${venv} it started: it is still running. End python.exe in Task Manager before using Repair.`))
    } else if (version) {
      items.push(item('ok', `Python ${version} runs in ${venv}`))
    } else {
      items.push(item('danger', `The Python in ${venv} does not start (or took longer than 5 seconds). ${installed.managed ? 'Repair rebuilds it.' : ''}`.trim()))
      repair = repair || installed.managed
    }
    items.push(...(await packageChecks(view, join(dir, venv, 'Lib', 'site-packages'), exe, deps, shared)))
  } else if (venvNames(app).length && !found.failed && installed.managed && !installed.needsSetup) {
    items.push(item('danger', 'The Python environment folder (.venv or venv) is missing. Repair makes it again.'))
    repair = true
  }

  // 3. WSL, for the apps that can use it.
  if (WSL_APPS.has(app.id)) {
    const list = await shared.wsl()
    if (list === null) items.push(item('warn', "Couldn't ask WSL (wsl.exe is missing or did not answer). The launcher does not install WSL."))
    else if (hasDistro(list)) items.push(item('ok', `WSL distro ${WSL_DISTRO} found`))
    else if (list.length) items.push(item('warn', `WSL has no ${WSL_DISTRO} distro (only other distros). The app can use another one if you set it in its settings.`))
    else items.push(item('warn', 'WSL has no distro installed. The app only needs one for a ComfyUI that runs in WSL; the launcher does not install it.'))
  }

  // 4. Free space on the drive the app is installed on.
  const drive = driveOf(dir)
  const free = drive ? await guard(() => deps.free(dir), null) : null
  if (free === null) items.push(item('warn', `Couldn't read the free space${drive ? ` on ${drive}` : ''}.`))
  else {
    const level = freeSpaceLevel(free)
    const tail = level === 'danger' ? ' Less than 5 GB: installs and updates may fail.' : level === 'warn' ? ' Less than 20 GB.' : ''
    items.push(item(level, `${drive} has ${formatSize(free)} free.${tail}`))
  }

  return { appId: app.id, name, level: worstLevel(items), items, repair }
}

/** The folder of the app's Python environment (.venv or venv) that has a python.exe, or null (also for an app without one). */
async function findVenv(app: AppView['app'], dir: string, deps: HealthDeps): Promise<{ venv: string | null; failed: boolean }> {
  const names = venvNames(app)
  // Asked together, so one name that hangs costs one time limit, not one each.
  const looks = await Promise.all(names.map((n) => guard<boolean | undefined>(() => deps.exists(join(dir, n, 'Scripts', 'python.exe')), undefined)))
  const at = looks.findIndex((x) => x === true)
  return { venv: at >= 0 ? names[at] : null, failed: looks.some((x) => x === undefined) }
}

/** PyTorch against the driver, and the onnxruntime clash, read from the environment's package folders. */
async function packageChecks(view: AppView, site: string, pythonExe: string, deps: HealthDeps, shared: Shared): Promise<CheckItem[]> {
  const items: CheckItem[] = []
  const heavy = !!view.app.gpuHeavy
  const entries = await guard(() => deps.list(site), null)
  if (!entries) return [item('warn', "Couldn't read the packages installed in the Python environment, so PyTorch and onnxruntime were not checked.")]

  const torchDir = findDistInfo(entries, 'torch')
  const meta = torchDir ? await guard(() => deps.head(join(site, torchDir, 'METADATA'), 4096), null) : null
  const torch = meta ? parseTorchVersion(meta) : null
  if (torchDir && !torch) items.push(item('warn', "Couldn't read the version of the installed PyTorch."))
  else if (!torchDir && view.app.needsTorch) items.push(item("warn", "No PyTorch found in the Python environment, and this app's setup installs it. Repair installs it."))
  if (torch) {
    if (torch.build === 'cuda' && torch.cuda) {
      const driver = await shared.nvidia()
      if (!driver.text) {
        items.push(item(heavy ? 'warn' : 'ok', `No NVIDIA driver found (PyTorch ${torch.version} is built for CUDA ${cudaText(torch.cuda)}).`))
      } else if (!driver.cuda) {
        items.push(item(heavy ? 'warn' : 'ok', `PyTorch ${torch.version} is built for CUDA ${cudaText(torch.cuda)}; the driver's CUDA version could not be read.`))
      } else if (cudaFit(torch.cuda, driver.cuda) === 'major') {
        items.push(
          item(
            'danger',
            `PyTorch ${torch.version} needs CUDA ${cudaText(torch.cuda)}, but the NVIDIA driver offers only ${cudaText(driver.cuda)}. Update the NVIDIA driver, or Repair to get a PyTorch built for an older CUDA.`
          )
        )
      } else if (cudaFit(torch.cuda, driver.cuda) === 'minor') {
        items.push(
          item(
            'warn',
            `PyTorch ${torch.version} is built for CUDA ${cudaText(torch.cuda)}, a little newer than the driver's ${cudaText(driver.cuda)}. It may still work through CUDA minor-version compatibility; if the app can't use the GPU, Repair.`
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

  if (onnxruntimeClash(entries)) items.push(item('danger', `Both onnxruntime and onnxruntime-gpu are installed, so the GPU one is not used. ${onnxFix(pythonExe)}`))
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
    exists: (p) =>
      stat(p).then(
        () => true,
        (e) => {
          // Only "not there" is an answer; any other failure is not known.
          if (['ENOENT', 'ENOTDIR'].includes((e as NodeJS.ErrnoException).code ?? '')) return false
          throw e
        }
      ),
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
    python: (exe) => runPythonProbe(exe),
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

/**
 * Starts the environment's python.exe in isolated mode without site (nothing of the environment's packages or sitecustomize
 * runs) and reads what it prints. It is our own child: when it takes longer than the limit its whole process tree is ended
 * (a venv's python.exe is a launcher that starts the real one).
 */
export function runPythonProbe(
  exe: string,
  timeoutMs = PYTHON_TIMEOUT_MS,
  args: readonly string[] = PY_PROBE_ARGS,
  kill: (pid: number | undefined) => Promise<boolean> = killTreeAndWait
): Promise<string | null | PythonStuck> {
  return new Promise((resolve) => {
    let out = ''
    let done = false
    let timedOut = false
    const child = spawn(exe, args, { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] })
    const finish = (value: string | null | PythonStuck): void => {
      if (done) return
      done = true
      clearTimeout(timer)
      resolve(value)
    }
    const timer = setTimeout(() => {
      // Our own child: end its process tree. From here the answer waits for that: the probe's own exit does not settle it.
      timedOut = true
      void kill(child.pid)
        .catch(() => false)
        .then((ended) => finish(ended ? null : { stuck: true }))
    }, timeoutMs)
    child.stdout?.on('data', (d: Buffer) => {
      if (out.length < 4096) out += d.toString('utf8')
    })
    child.on('error', () => finish(null))
    child.on('close', (code) => {
      if (!timedOut) finish(code === 0 ? out : null)
    })
  })
}
