// LPIPS for the scores of a sweep. The package is installed by the app, on a button press, into its own folder
// (<app data>\python-libs\lpips) with ComfyUI's Python and `pip install --target`. It is never installed into ComfyUI's
// venv or folder. The scoring script gets that folder at the END of PYTHONPATH, so nothing in the venv is ever shadowed.
//
// LPIPS needs torchvision, scipy and tqdm. They are not installed here: when ComfyUI's Python lacks one, the result says
// which, and the user installs it themselves.
import { existsSync, promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import type { LpipsInstallResult, LpipsStatus } from '@shared/scores'
import type { OwnServerSettings } from '@shared/types'
import { pythonOf } from '../server/launch'
import { pythonEnv } from '../win/env'
import { renameWithRetry } from '../win/retry'
import { startHostedProcess } from '../win/processHost'

/** What the lpips package imports besides torch. */
export const LPIPS_NEEDS = ['torchvision', 'scipy', 'tqdm'] as const

/** The folder the app installs lpips into. */
export function lpipsDirOf(userData: string): string {
  return win32.join(userData, 'python-libs', 'lpips')
}

/** Where pip builds the install before it replaces the folder. */
export function lpipsStagingOf(dir: string): string {
  return `${dir}.installing`
}

/** The lpips package is in the folder (`<dir>\lpips\__init__.py`). */
export function lpipsInstalledIn(dir: string): boolean {
  try {
    return existsSync(win32.join(dir, 'lpips', '__init__.py'))
  } catch {
    return false
  }
}

/** PYTHONPATH with `dir` added at the END (what is there stays first); unchanged when there is no folder. */
export function withLpipsPath(existing: string | undefined, dir: string | null): string | undefined {
  if (!dir) return existing
  const parts = (existing ?? '').split(';').filter(Boolean)
  if (!parts.some((p) => p.toLowerCase() === dir.toLowerCase())) parts.push(dir)
  return parts.join(';')
}

/** The Python that checks what ComfyUI's Python has: prints `RULZ_MISSING=<name>` for each package that does not import. */
const CHECK_SCRIPT = [
  `for name in ${JSON.stringify([...LPIPS_NEEDS]).replace(/"/g, "'")}:`,
  '    try:',
  '        __import__(name)',
  '    except Exception:',
  "        print('RULZ_MISSING=' + name)",
  ''
].join('\n')

export interface RunResult {
  code: number | null
  output: string
}

/** Runs ComfyUI's Python with these arguments (no window) and returns its exit code and output. */
export type LpipsRunner = (python: string, args: string[], env: NodeJS.ProcessEnv, timeoutMs: number) => Promise<RunResult>

/** The real runner: through the process host (a job object, so nothing outlives the app), no window. */
export function hostedRunner(helpersDir: string): LpipsRunner {
  return async (python, args, env, timeoutMs) => {
    const host = startHostedProcess({ python, helpersDir, target: [python, ...args], env })
    let output = ''
    const add = (t: string): void => {
      output = (output + t).slice(-64_000)
    }
    host.on('stdout', add)
    host.on('stderr', add)
    const timer = setTimeout(() => void host.stop({ ctrlCTimeoutMs: 0 }), timeoutMs)
    try {
      const exit = await host.done
      const started = await host.started.then(
        () => null,
        (e: unknown) => e as Error
      )
      if (started) return { code: null, output: `${output}${output ? '\n' : ''}${started.message}` }
      return { code: exit.code, output }
    } finally {
      clearTimeout(timer)
    }
  }
}

export interface LpipsDeps {
  settings: () => OwnServerSettings
  /** The folder lpips is installed into (see lpipsDirOf). */
  dir: string
  /** The folder with winhost.py and ctrlc.py (engine/win). */
  helpersDir: string
  /** True while the scores are being made (their children may be using the folder). */
  isBusy?: () => boolean
  /** Test hooks. */
  run?: LpipsRunner
  pythonExists?: (path: string) => boolean
  log?: (text: string) => void
}

const CHECK_TIMEOUT_MS = 180_000
const PIP_TIMEOUT_MS = 900_000

const tail = (text: string, lines = 12): string => text.trim().split(/\r?\n/).slice(-lines).join('\n')

export class LpipsService {
  private installing = false

  constructor(private readonly d: LpipsDeps) {}

  status(): LpipsStatus {
    return { installed: lpipsInstalledIn(this.d.dir), busy: this.installing }
  }

  private fail(message: string, output = '', missing: string[] = []): LpipsInstallResult {
    return { ok: false, message, missing, output }
  }

  /** Installs the package. One at a time; never throws for a failed install. */
  async install(): Promise<LpipsInstallResult> {
    if (this.installing) return this.fail('LPIPS is already being installed.')
    this.installing = true
    try {
      return await this.installInner()
    } catch (e) {
      return this.fail(`LPIPS could not be installed: ${(e as Error).message}`)
    } finally {
      this.installing = false
    }
  }

  private async installInner(): Promise<LpipsInstallResult> {
    const d = this.d
    const log = d.log ?? ((t: string) => console.log(`[lpips] ${t}`))
    const run = d.run ?? hostedRunner(d.helpersDir)
    // The folder is deleted and replaced below: only a folder of the app's own name is ever touched.
    if (win32.basename(d.dir).toLowerCase() !== 'lpips') throw new Error('the install folder is not the app’s own')
    if (d.isBusy?.()) return this.fail('Scores are being made. Wait for them to finish first.')
    const python = pythonOf(d.settings())
    if (!(d.pythonExists ?? existsSync)(python)) {
      return this.fail(`ComfyUI’s Python was not found at ${python}. Set the ComfyUI folder and Python on the Server page first.`)
    }
    if (lpipsInstalledIn(d.dir)) return { ok: true, message: 'LPIPS is already installed.', missing: [], output: '' }

    // 1. What LPIPS needs must already be there: read only, nothing is installed.
    const env = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' })
    const check = await run(python, ['-c', CHECK_SCRIPT], env, CHECK_TIMEOUT_MS)
    log(`check: exit ${check.code}\n${tail(check.output)}`)
    if (check.code !== 0) {
      return this.fail(`ComfyUI’s Python could not be used to check for ${LPIPS_NEEDS.join(', ')}: ${tail(check.output, 3) || `exit code ${check.code ?? 'none'}`}`, check.output)
    }
    const missing = [...check.output.matchAll(/^RULZ_MISSING=([A-Za-z0-9_]+)\s*$/gm)].map((m) => m[1])
    if (missing.length) {
      const list = missing.join(' and ')
      return this.fail(
        `LPIPS needs ${LPIPS_NEEDS.join(', ')}. ${list} ${missing.length === 1 ? 'is' : 'are'} missing from ComfyUI’s Python. The app never installs into ComfyUI’s folder, so install ${missing.length === 1 ? 'it' : 'them'} yourself and press the button again.`,
        check.output,
        missing
      )
    }

    // 2. pip builds the install in a folder of its own next to the final one, then it takes the place of the final one.
    const staging = lpipsStagingOf(d.dir)
    await fs.rm(staging, { recursive: true, force: true })
    await fs.mkdir(win32.dirname(staging), { recursive: true })
    // pip may reach the network here (the app's Python environment otherwise forbids it).
    const pipEnv = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', PIP_NO_INDEX: undefined })
    const pip = await run(
      python,
      ['-m', 'pip', 'install', '--target', staging, '--no-deps', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', 'lpips'],
      pipEnv,
      PIP_TIMEOUT_MS
    )
    log(`pip: exit ${pip.code}\n${tail(pip.output, 40)}`)
    if (pip.code !== 0 || !lpipsInstalledIn(staging)) {
      await fs.rm(staging, { recursive: true, force: true }).catch(() => undefined)
      const why = pip.code === 0 ? 'pip finished without installing the package' : tail(pip.output, 3) || `exit code ${pip.code ?? 'none'}`
      return this.fail(`pip could not install LPIPS: ${why}`, pip.output)
    }
    // A folder left by an earlier half-made install (no package inside) is the app's own and is replaced.
    await fs.rm(d.dir, { recursive: true, force: true })
    await renameWithRetry(staging, d.dir)

    // 3. The package must import with ComfyUI's Python and the new folder at the end of PYTHONPATH.
    const importEnv = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', PYTHONPATH: withLpipsPath(process.env.PYTHONPATH, d.dir) })
    const imported = await run(python, ['-c', 'import lpips'], importEnv, CHECK_TIMEOUT_MS)
    log(`import: exit ${imported.code}\n${tail(imported.output)}`)
    if (imported.code !== 0) {
      await fs.rm(d.dir, { recursive: true, force: true }).catch(() => undefined)
      return this.fail(`LPIPS was installed but could not be imported, so it was removed again: ${tail(imported.output, 3) || `exit code ${imported.code ?? 'none'}`}`, imported.output)
    }
    return {
      ok: true,
      message: 'LPIPS is installed. Its weights (AlexNet, about 233 MB) are downloaded the first time scores are made with it. Score again to add LPIPS.',
      missing: [],
      output: tail(pip.output, 12)
    }
  }
}
