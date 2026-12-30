// Installs WanGP and its own Python into the engine folder. Everything goes to a new folder first, and state.json, which
// names the folder in use, is written last: until then the version that works stays in use. What was downloaded is kept,
// so an install that was stopped or failed goes on where it was.
import { randomBytes } from 'node:crypto'
import { promises as fs, readFileSync } from 'node:fs'
import { join, relative, win32 } from 'node:path'
import type { InstallProgress } from '@shared/types'
import { system32 } from '../engine/kill'
import { UserError } from '../errors'
import { isFile, isRecord, JsonFile, move, removeAll } from '../files'
import { download } from './download'
import type { Generation } from './gpus'
import { isInstallFolder, type Setup } from './pins'
import { tryPython, type Tried } from './probe'
import type { Run, RunResult } from './run'
import { commands, placesFor, UvDownloads, type Command, type Places } from './steps'

export interface Installed {
  /** Name of WanGP's folder in the engine folder. */
  dir: string
  version: string
  commit: string
  generation: Generation
  /** What PyTorch said about the card at the end of the install, or at the last check. */
  device: string | null
}

export const stateFile = (engineDir: string): JsonFile => new JsonFile(join(engineDir, 'state.json'))

/** The install in use, or null. */
export function readInstalled(engineDir: string): Installed | null {
  const s = stateFile(engineDir).read()
  // The name becomes a path, so only one this app can have written counts.
  if (!isRecord(s) || typeof s.dir !== 'string' || !isInstallFolder(s.dir) || typeof s.version !== 'string') return null
  const generation = (['20', '30', '40', '50'] as const).find((g) => g === s.generation)
  return generation ? { dir: s.dir, version: s.version, commit: String(s.commit ?? ''), generation, device: typeof s.device === 'string' ? s.device : null } : null
}

/** WanGP's version, from the first lines of its program. */
export function versionOf(root: string): string | null {
  try {
    const head = readFileSync(join(root, 'wgp.py'), 'utf8').slice(0, 65_536)
    return /^WanGP_version\s*(?::[^=]*)?=\s*["']([0-9][\w.+-]{0,79})["']/m.exec(head)?.[1] ?? null
  } catch {
    return null
  }
}

/** What is missing in an installed copy, as a sentence, or null. */
export async function installProblem(places: Places, setup: Setup): Promise<string | null> {
  const files = [...setup.pins.wangp.files.map((f) => join(places.root, f)), places.python]
  for (const file of files) {
    if (!(await isFile(file))) return `The engine is not complete: ${relative(places.engineDir, file)} is missing. A virus scanner may have removed it. Install the engine again.`
  }
  return null
}

export interface InstallerDeps {
  setup: Setup
  run: Run
  fetch: typeof fetch
  /** Unpacks a zip into a folder that exists. `strip`: folders to leave out at the front of every name. */
  unzip?: (zip: string, folder: string, strip: number, signal: AbortSignal) => Promise<void>
  platform?: string
}

export interface InstallJob {
  engineDir: string
  generation: Generation
  /** CUDA_VISIBLE_DEVICES and the like, for the check at the end. */
  cudaVars: Record<string, string>
  signal: AbortSignal
  onProgress: (progress: InstallProgress) => void
  onLine: (line: string) => void
}

const FFMPEG = ['ffmpeg.exe', 'ffprobe.exe', 'ffplay.exe']
/** Written when the whole source was unpacked. */
const COMPLETE = '.rulz-complete'

/** Thrown when the person stopped the install. */
export class Stopped extends Error {}

export class Installer {
  constructor(private readonly d: InstallerDeps) {}

  /** Everything up to state.json, and state.json. Throws a sentence, or Stopped. */
  async install(job: InstallJob): Promise<{ installed: Installed; tried: Tried }> {
    const { setup } = this.d
    const { pins } = setup
    const dir = setup.folderFor(job.generation)
    const places = placesFor(job.engineDir, dir, pins.uv.version, this.d.platform)
    const work = join(job.engineDir, `tmp-${randomBytes(4).toString('hex')}`)
    const list = commands(setup, places, job.generation)
    const steps = 3 + list.length + 1
    let step = 0
    const next = (text: string): ((done: number | null, total: number | null) => void) => {
      if (job.signal.aborted) throw new Stopped()
      step++
      const tell = (done: number | null, total: number | null): void => job.onProgress({ text, step, steps, done, total })
      job.onLine(text)
      tell(null, null)
      return tell
    }

    try {
      await fs.mkdir(work, { recursive: true })
      await this.getUv(places, work, job, next('Downloading the installer'))
      await this.getSource(places, work, job, next(`Downloading WanGP ${pins.wangp.version}`))
      await this.getFfmpeg(places, work, job, next('Downloading FFmpeg'))
      await this.outOfUse(places)
      // An environment that was only half made can look complete, so it is always made anew. uv has the downloads.
      await removeAll(places.environment)
      for (const command of list) await this.command(command, job, next(command.text))
      // WanGP's own tools find the environment through this file.
      await fs.writeFile(join(places.root, 'envs.json'), JSON.stringify({ active: 'env_uv', envs: { env_uv: { type: 'uv', path: '.\\env_uv' } } }, null, 4))
      next('Checking the engine')
      const tried = await this.check(places, job)
      if (job.signal.aborted) throw new Stopped()
      const installed: Installed = { dir, version: pins.wangp.version, commit: pins.wangp.commit, generation: job.generation, device: tried.device }
      await stateFile(job.engineDir).write(installed)
      return { installed, tried }
    } catch (e) {
      // A half made environment must not be taken for a complete one.
      if (readInstalled(job.engineDir)?.dir !== dir) await removeAll(places.environment).catch(() => undefined)
      throw job.signal.aborted ? new Stopped() : e
    } finally {
      await removeAll(work).catch(() => undefined)
    }
  }

  /** The version in use is repaired in its own folder. From here on it does not work until the end. */
  private async outOfUse(places: Places): Promise<void> {
    if (join(places.engineDir, readInstalled(places.engineDir)?.dir ?? '') === places.root) await fs.rm(stateFile(places.engineDir).path, { force: true })
  }

  /** Deletes what a stopped install left behind and the versions that are not in use. */
  async tidy(engineDir: string): Promise<void> {
    const used = readInstalled(engineDir)
    const names = await fs.readdir(engineDir).catch(() => [] as string[])
    for (const name of names) {
      const path = join(engineDir, name)
      if (/^(tmp|old)-[0-9a-f]{8}$/.test(name)) await removeAll(path).catch(() => undefined)
      // Without a version in use, a folder of this kind is an install that was stopped and can go on.
      else if (used && isInstallFolder(name) && name !== used.dir) await this.discard(engineDir, path).catch(() => undefined)
    }
  }

  /** Moves a folder aside first, which fails as a whole while a program runs from it. */
  private async discard(engineDir: string, path: string): Promise<void> {
    const aside = join(engineDir, `old-${randomBytes(4).toString('hex')}`)
    await move(path, aside, 3)
    await removeAll(aside)
  }

  private async getUv(places: Places, work: string, job: InstallJob, tell: (done: number, total: number) => void): Promise<void> {
    if (await isFile(places.uv)) return
    const unpacked = join(work, 'uv')
    await this.fetchZip('uv', this.d.setup.pins.uv, unpacked, 0, work, job, tell)
    const target = join(places.uv, '..')
    await removeAll(target)
    await fs.mkdir(join(target, '..'), { recursive: true })
    await move(unpacked, target)
    if (!(await isFile(places.uv))) throw new UserError('The installer was downloaded, but its program is missing. A virus scanner may have removed it. Try again.')
  }

  private async getSource(places: Places, work: string, job: InstallJob, tell: (done: number, total: number) => void): Promise<void> {
    const { wangp } = this.d.setup.pins
    const complete = async (root: string): Promise<boolean> => {
      if (versionOf(root) !== wangp.version) return false
      for (const file of wangp.files) if (!(await isFile(join(root, file)))) return false
      return true
    }
    if ((await isFile(join(places.root, COMPLETE))) && (await complete(places.root))) return
    const unpacked = join(work, 'wangp')
    // GitHub packs this archive anew at times, so it has no lasting checksum. It is asked for by its commit.
    await this.fetchZip('WanGP', { url: wangp.url, bytes: wangp.bytes }, unpacked, 1, work, job, tell)
    if (!(await complete(unpacked))) throw new UserError(`The download of WanGP is not version ${wangp.version} or not complete. Try again. If it happens again, install the newest version of this app.`)
    await fs.writeFile(join(unpacked, COMPLETE), wangp.commit)
    await this.outOfUse(places)
    await removeAll(places.root)
    await move(unpacked, places.root)
  }

  /** WanGP would download the newest FFmpeg by itself at its first start; it uses these files when they are there. */
  private async getFfmpeg(places: Places, work: string, job: InstallJob, tell: (done: number, total: number) => void): Promise<void> {
    const target = join(places.root, 'ffmpeg_bins')
    const there = async (): Promise<boolean> => (await Promise.all(FFMPEG.map((f) => isFile(join(target, f))))).every(Boolean)
    if (await there()) return
    const unpacked = join(work, 'ffmpeg')
    await this.fetchZip('FFmpeg', this.d.setup.pins.ffmpeg, unpacked, 1, work, job, tell)
    await fs.mkdir(target, { recursive: true })
    for (const name of FFMPEG) await move(join(unpacked, 'bin', name), join(target, name))
    await move(join(unpacked, 'LICENSE'), join(target, 'LICENSE')).catch(() => undefined)
  }

  private async fetchZip(what: string, file: { url: string; bytes: number; sha256?: string }, folder: string, strip: number, work: string, job: InstallJob, tell: (done: number, total: number) => void): Promise<void> {
    const zip = join(work, `${what}.zip`)
    job.onLine(file.url)
    await download({ ...file, dest: zip, what, fetch: this.d.fetch, signal: job.signal, onProgress: tell })
    if (job.signal.aborted) throw new Stopped()
    await fs.mkdir(folder, { recursive: true })
    await (this.d.unzip ?? this.tar)(zip, folder, strip, job.signal)
    if (job.signal.aborted) throw new Stopped()
    await fs.rm(zip, { force: true })
  }

  /**
   * Windows' own tar.exe. It works in the target folder with a relative path, because it cannot take a path with letters
   * outside the system's code page.
   */
  private readonly tar = async (zip: string, folder: string, strip: number, signal: AbortSignal): Promise<void> => {
    const r = await this.d.run(win32.join(system32(), 'tar.exe'), ['-xf', relative(folder, zip), '--strip-components', String(strip)], {
      cwd: folder,
      env: { ...(process.env as Record<string, string>) },
      timeoutMs: 20 * 60_000,
      signal
    })
    if (r.code !== 0 && !signal.aborted) throw new UserError(`A download could not be unpacked. ${r.timedOut ? 'It took too long.' : fullOr(r, 'Windows could not read it.')}`)
  }

  private async command(c: Command, job: InstallJob, tell: (done: number | null, total: number | null) => void): Promise<void> {
    const downloads = new UvDownloads(c.bytes)
    const r = await this.d.run(c.command, c.args, {
      cwd: c.cwd,
      env: c.env,
      timeoutMs: c.timeoutMs,
      signal: job.signal,
      onLine: (line) => {
        job.onLine(line)
        if (!downloads.read(line)) return
        const p = downloads.progress
        if (p) tell(p.done, p.total)
      }
    })
    if (job.signal.aborted) throw new Stopped()
    if (r.code !== 0) throw new UserError(uvProblem(r))
  }

  private async check(places: Places, job: InstallJob): Promise<Tried> {
    const { value, result } = await tryPython(this.d.run, places.python, places.engineDir, job.cudaVars, job.signal, job.onLine)
    if (value) return value
    if (job.signal.aborted) throw new Stopped()
    throw new UserError(`The engine was installed, but its Python does not work. ${importProblem(result)}`)
  }
}

/** Why PyTorch, OpenCV or PyAV could not be loaded. */
export function importProblem(r: RunResult): string {
  const text = r.lines.join('\n')
  if (r.timedOut) return 'It took too long to answer. A virus scanner may still be checking it. Try again later.'
  if (r.error) return `It could not be started (${r.error.message}). A virus scanner may have blocked it.`
  if (/WinError (126|1114)|DLL load failed|vcruntime|msvcp/i.test(text)) return 'A library of Windows is missing. Install the Visual C++ runtime, then try again.'
  const missing = /No module named '([\w.]+)'/.exec(text)?.[1]
  if (missing) return `The package ${missing} is missing.`
  return fullOr(r, 'It gave no reason.')
}

const fullOr = (r: RunResult, otherwise: string): string => {
  const line = r.lines.at(-1)?.trim()
  return line ? `It said: ${line.slice(0, 300)}` : otherwise
}

/** What a failed uv command means. uv writes "error: ..." and then one "cause: ..." line per step down. */
export function uvProblem(r: RunResult): string {
  const text = r.lines.join('\n')
  if (r.timedOut) return 'The install took too long. Start it again: what was downloaded is kept.'
  if (r.error) return `The installer could not be started (${r.error.message}). A virus scanner may have blocked it.`
  if (/not enough space|no space left|os error (28|112)\b/i.test(text)) return 'The drive with the engine folder is full. Free some space, then install again. What was downloaded is kept.'
  if (/hash mismatch/i.test(text)) return 'A downloaded package is not the one this version of the app was made for, so nothing was installed. Look for a newer version of this app, or try again later.'
  if (/os error (5|32)\b|access is denied/i.test(text)) return 'Windows did not allow the installer to write a file. A virus scanner may be holding it. Try again in a moment. What was downloaded is kept.'
  if (/error sending request|client error|failed to (download|fetch)|request failed|timed out|connection|dns error/i.test(text))
    return 'The connection was lost while packages were being downloaded. Check the internet connection, then install again. What was downloaded is kept.'
  const why = r.lines.find((l) => /^\s*error:/i.test(l))?.trim().replace(/^error:\s*/i, '') ?? r.lines.at(-1)?.trim() ?? `exit code ${r.code}`
  return `The engine could not be installed. The installer said: ${/[.!?]$/.test(why) ? why : `${why}.`}`
}
