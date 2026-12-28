// The Basalt engine on this PC: finding it, installing and updating it, and looking whether it can run (basalt doctor).
//
// In dataDir: one folder per installed build, `state.json` (which of them is in use), and what they share: `uv`, the
// Python it downloaded (`python`) and its `cache`, and `cublas`. Work in progress is in one `tmp-*` folder.
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { isAbsolute, join } from 'node:path'
import type { BasaltCheck, BasaltGpu, BasaltStatus } from '@shared/basalt'
import type { BasaltSettings } from '@shared/types'
import { freePort } from '../engine/process'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { downloadFile } from '../voice/download'
import { doctorArgs, failedCheck, noReport, parseDoctor, parseVersion, problemOf, type DoctorReport } from './doctor'
import { readFlags } from './flags'
import {
  assetUrl,
  basaltEnv,
  CUBLAS,
  CUBLAS_DLLS,
  explain,
  findRoot,
  folderOf,
  isFile,
  isNewer,
  isRoot,
  isVersionFolder,
  move,
  newestRelease,
  removeAll,
  tarUnzip,
  UV,
  uvEnv,
  uvProblem,
  uvSyncArgs,
  type Pinned,
  type Release
} from './install'
import { Runner, type SpawnChild } from './run'
import type { BasaltLaunch } from './runtime'

export interface BasaltServiceDeps {
  /** <userData>\basalt: the installed versions, cuBLAS, uv and its Python. */
  dataDir: string
  settings: () => BasaltSettings
  /** engineEnv(), read at every use (the app can number the GPUs anew). Resolves once the GPUs were read for the first time. */
  env: () => Promise<NodeJS.ProcessEnv>
  /** A Basalt model is loaded or loading: its files must not be deleted. */
  inUse: () => boolean
  onChange: (status: BasaltStatus) => void
  onLog: (line: string) => void
  fetch?: typeof fetch
  spawn?: SpawnChild
  kill?: (pid: number | undefined, sync?: boolean) => void
  /** Unpacks a zip into a folder (Windows: tar.exe). */
  unzip?: (zip: string, dir: string) => Promise<void>
  now?: () => number
  platform?: NodeJS.Platform
}

/** state.json: the build in use. */
interface Installed {
  /** Its folder in dataDir. */
  dir: string
  version: string
  repo: string
}

/** Where a Basalt is, before it was asked anything. */
interface Place {
  source: 'app' | 'own' | null
  folder: string | null
  /** The install root and the program; null = there is none in `folder`. */
  at: { root: string; exe: string } | null
  version: string | null
  problem: string | null
  /** None is in use, but what the versions share is there. */
  leftovers?: boolean
}

/** What a look at it gave. */
interface Look extends Omit<Place, 'at'> {
  /** What it depended on: with the same key a new look would find the same. */
  key: string
  at: Place['at']
  report: DoctorReport | null
  checks: BasaltCheck[]
  gpus: BasaltGpu[]
  python: boolean
  cublas: boolean
  flags: ReadonlySet<string> | null
}

/** A running install or set-up. */
interface Work {
  ctrl: AbortController
  step: string
  /** Bytes of the downloads that are done, and of all that are known to come. */
  done: number
  total: number
  tmp: string
}

const NOT_INSTALLED = 'Basalt is not installed. Install it in Settings, under Basalt.'
/** What the versions share, in dataDir. A folder of your own that was set up here uses it too. */
const SHARED = ['uv', 'python', 'cache', 'cublas']
const LOG_LINES = 500
/** The first start of a program this large can wait long for a virus scanner. */
const DOCTOR_MS = 120_000
const SYNC_MS = 45 * 60_000
/** A load gets its files' folder some seconds before its process holds them. */
const LAUNCH_GRACE_MS = 60_000
const STOPPED = Symbol('stopped')

const sentence = (e: unknown): string => {
  const m = e instanceof Error ? e.message : String(e)
  return /[.!?)]$/.test(m) ? m : `${m}.`
}

export class BasaltService {
  private readonly runner: Runner
  private readonly fetch: typeof fetch
  private readonly now: () => number
  private readonly windows: boolean
  private readonly exeName: string
  private seq = 0
  private last: Look | null = null
  /** Looks run one after the other, so that a second one can use what the first found. */
  private looks: Promise<unknown> = Promise.resolve()
  private latest: { repo: string; release: Release } | null = null
  private installed: Installed | null = null
  private work: Work | null = null
  private outcome: BasaltStatus['outcome'] = null
  private lines: string[] = []
  private launchedAt = Number.NEGATIVE_INFINITY
  private tidying: Promise<void> | null = null
  private removing = false
  private disposed = false

  constructor(private readonly deps: BasaltServiceDeps) {
    this.runner = new Runner(deps.spawn, deps.kill)
    this.fetch = deps.fetch ?? fetch
    this.now = deps.now ?? Date.now
    this.windows = (deps.platform ?? process.platform) === 'win32'
    this.exeName = this.windows ? 'basalt.exe' : 'basalt'
  }

  // ---------- For the window and for loads ----------

  async status(): Promise<BasaltStatus> {
    await this.look()
    return this.snapshot()
  }

  async refresh(): Promise<BasaltStatus> {
    await this.look(true)
    return this.snapshot()
  }

  async check(): Promise<BasaltStatus> {
    const repo = this.deps.settings().repo
    const release = await newestRelease(repo, this.fetch)
    this.latest = { repo, release }
    await this.look()
    this.changed()
    return this.snapshot()
  }

  async install(): Promise<BasaltStatus> {
    this.refuseTwo()
    const { folder, repo } = this.deps.settings()
    if (folder.trim()) throw new Error('A Basalt folder of your own is set, so there is nothing to install. Empty that field first to use the Basalt the app installs.')
    if (!this.windows) throw new Error('Basalt can be installed by the app on Windows only.')
    this.begin((w) => this.runInstall(w, repo), () => (this.installed ? `Stopped. Basalt ${this.installed.version} stays as it was.` : 'Stopped. Basalt was not installed.'))
    return this.snapshot()
  }

  async prepare(): Promise<BasaltStatus> {
    this.refuseTwo()
    const place = await this.find()
    this.refuseTwo()
    if (!place.at) throw new Error(place.problem ?? NOT_INSTALLED)
    if (!this.windows) throw new Error('Basalt can be set up by the app on Windows only.')
    this.begin((w) => this.runPrepare(w, place), () => 'Stopped. Basalt is not set up completely.')
    return this.snapshot()
  }

  cancel(): void {
    this.work?.ctrl.abort()
  }

  async remove(): Promise<BasaltStatus> {
    this.refuseTwo()
    if (this.deps.inUse()) throw new Error('A Basalt model is loaded or loading. Unload it first, then remove Basalt.')
    this.removing = true
    try {
      await this.tidying
      // In turn with the looks: a doctor that runs from the folder would keep it from being deleted.
      await this.inTurn(() => this.removeInstalled())
    } finally {
      this.removing = false
      this.outcome = null
      await this.look(true)
    }
    return this.snapshot()
  }

  private async removeInstalled(): Promise<void> {
    const state = await this.readState()
    const { dataDir } = this.deps
    // A folder of your own that was set up here goes on using the Python and the cuBLAS.
    const shared = this.deps.settings().folder.trim() ? [] : SHARED
    const goes = (name: string): boolean => isVersionFolder(name) || this.isLeftover(name) || this.isDamagedState(name) || shared.includes(name)
    // Without a Basalt in use there can still be what a stopped install or a folder of your own left behind.
    if (!state && !(await this.entries()).some(goes)) throw new Error('The app has not installed Basalt, so there is nothing to remove.')
    // First out of the way in one step: Windows refuses that while a file in it is open, and then nothing is lost.
    try {
      if (state) await this.discard(join(dataDir, state.dir), 5)
    } catch {
      throw new Error("Basalt's files are in use by another program. Close it, then remove Basalt again.")
    }
    await fs.rm(this.stateFile, { force: true })
    this.installed = null
    try {
      for (const name of await this.entries()) if (goes(name)) await removeAll(join(dataDir, name))
      await fs.rmdir(dataDir).catch(() => undefined)
    } catch (e) {
      throw new Error(`Basalt is removed, but some of its files in ${dataDir} could not be deleted: ${sentence(e)}`)
    }
  }

  log(): string[] {
    return [...this.lines]
  }

  /** The folder or repository setting changed. */
  settingsChanged(): void {
    // Before anyone asked for the status there is nothing to bring up to date.
    if (!this.last) return
    void this.look()
      .then(() => this.changed())
      .catch(() => undefined)
  }

  async launch(again?: boolean): Promise<BasaltLaunch> {
    const before = this.last
    let look = await this.look()
    // What was wrong can be put right by now (a virus scanner that blocked it, an old driver, a busy PC) without anything
    // in the key showing it. An answer that is new with this call is not asked for twice.
    if (again && look === before && look.at && !this.isReady(look) && !this.work) look = await this.look(look)
    if (this.removing) throw new Error('Basalt is being removed.')
    if (!look.at || !this.isReady(look)) {
      if (this.work) throw new Error(`Basalt is being ${look.at ? 'set up' : 'installed'}. Try again when that is done.`)
      throw new Error(look.problem ?? NOT_INSTALLED)
    }
    this.launchedAt = this.now()
    return {
      exe: look.at.exe,
      dir: look.at.root,
      version: look.version,
      env: basaltEnv(await this.deps.env(), await this.cublasDir()),
      flags: look.flags,
      gpus: look.gpus
    }
  }

  /** Ends a running install at once; for the quit teardown. What it leaves behind goes at the next start. */
  disposeSync(): void {
    this.disposed = true
    this.work?.ctrl.abort()
    this.runner.killAllSync()
  }

  // ---------- Finding it and looking at it ----------

  private get stateFile(): string {
    return join(this.deps.dataDir, 'state.json')
  }

  private async readState(): Promise<Installed | null> {
    const s = await readJson<Partial<Installed> | null>(this.stateFile, null)
    // The name becomes a path, so only one this service can have written counts.
    this.installed = typeof s?.dir === 'string' && isVersionFolder(s.dir) && typeof s.version === 'string' ? { dir: s.dir, version: s.version, repo: String(s.repo ?? '') } : await this.takeOver()
    return this.installed
  }

  private async writeState(state: Installed): Promise<void> {
    await writeJsonAtomic(this.stateFile, state)
    // The damaged one is what lets takeOver() act. Kept any longer, it would let a build through whose install never ended.
    for (const name of await this.entries()) if (this.isDamagedState(name)) await fs.rm(join(this.deps.dataDir, name), { force: true }).catch(() => undefined)
  }

  /** The build in use when state.json was damaged and readJson has put it aside: the only one there is. Null = not known. */
  private async takeOver(): Promise<Installed | null> {
    const names = await this.entries()
    // The build of a running install is not complete yet.
    if (this.work || !names.some((n) => this.isDamagedState(n))) return null
    const builds: string[] = []
    for (const name of names) if (isVersionFolder(name) && (await isRoot(join(this.deps.dataDir, name), this.exeName))) builds.push(name)
    if (builds.length !== 1) return null
    const state = { dir: builds[0], version: builds[0].replace(/-[0-9a-f]{8}$/, ''), repo: this.deps.settings().repo }
    // When it cannot be written now, the next look does the same again.
    await this.writeState(state).catch(() => undefined)
    return state
  }

  private placeAt(source: 'app' | 'own', root: string, version: string | null): Place {
    return { source, folder: root, at: { root, exe: join(root, 'bin', this.exeName) }, version, problem: null }
  }

  private async find(): Promise<Place> {
    // Explorer's "Copy as path" puts quotes around it.
    const own = this.deps.settings().folder.trim().replace(/^"(.*)"$/, '$1')
    if (own) {
      const root = isAbsolute(own) ? await findRoot(own, this.exeName) : null
      if (root) return this.placeAt('own', root, null)
      return { source: 'own', folder: own, at: null, version: null, problem: `There is no Basalt in ${own}. Choose the folder that holds bin, serve and data in Settings, under Basalt, or leave the field empty.` }
    }
    const state = await this.readState()
    if (state) {
      const root = join(this.deps.dataDir, state.dir)
      if (await isRoot(root, this.exeName)) return this.placeAt('app', root, state.version)
    }
    const problem = state ? 'Files of the installed Basalt are missing; a virus scanner may have removed them. Install it again in Settings, under Basalt.' : NOT_INSTALLED
    return { source: null, folder: null, at: null, version: null, problem, leftovers: (await this.entries()).some((n) => SHARED.includes(n)) }
  }

  /** The folder with the app's own cuBLAS; null = not downloaded. */
  private async cublasDir(): Promise<string | null> {
    const dir = join(this.deps.dataDir, 'cublas', CUBLAS.version)
    for (const dll of CUBLAS_DLLS) if (!(await isFile(join(dir, dll)))) return null
    return dir
  }

  /**
   * The Basalt in use and whether it runs. Asks it only when something changed since the last time, or with `fresh`. A look
   * given as `fresh` is made anew only while it is still the last one, so that several callers wait for one answer.
   */
  private look(fresh: boolean | Look = false): Promise<Look> {
    return this.inTurn(async () => {
      const place = await this.find()
      this.tidying ??= this.tidy()
      const key = await this.keyOf(place)
      if (this.last?.key === key && fresh !== true && fresh !== this.last) return this.last
      return this.keep(await this.examine(place, key))
    })
  }

  private inTurn<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.looks.then(fn)
    this.looks = next.catch(() => undefined)
    return next
  }

  /** Takes over a look that the work made, when the Basalt it was at is the one in use. */
  private adopt(look: Look, first?: () => Promise<void>): Promise<void> {
    return this.inTurn(async () => {
      await first?.()
      if ((await this.find()).at?.exe === look.at?.exe) this.keep(look)
    })
  }

  /** What the answer of a look depends on. Nothing is asked of the graphics cards while there is no Basalt. */
  private async keyOf(place: Place): Promise<string> {
    if (!place.at) return JSON.stringify([place.source, place.folder, place.problem, place.leftovers])
    const st = await fs.stat(place.at.exe).catch(() => null)
    const env = await this.deps.env()
    return JSON.stringify([place.source, place.at.exe, st?.size, st?.mtimeMs, env.CUDA_VISIBLE_DEVICES ?? null, await this.cublasDir()])
  }

  private keep(look: Look): Look {
    this.last = look
    this.changed()
    return look
  }

  private async examine(place: Place, key: string, signal?: AbortSignal): Promise<Look> {
    const nothing = { key, report: null, gpus: [], python: false, cublas: false, flags: null }
    // Files that should be there and are not are a failed check; no Basalt at all is none.
    if (!place.at) return { ...place, ...nothing, checks: !place.problem || place.problem === NOT_INSTALLED ? [] : [{ id: 'install', status: 'fail', message: place.problem }] }
    const { root, exe } = place.at
    const cublasDir = await this.cublasDir()
    const o = { cwd: root, env: basaltEnv(await this.deps.env(), cublasDir), signal, timeoutMs: DOCTOR_MS }
    const [doctor, version, flags] = await Promise.all([
      freePort().then((port) => this.runner.run(exe, doctorArgs(port), o)),
      place.version ? null : this.runner.run(exe, ['--version'], o),
      readFlags(root)
    ])
    const report = parseDoctor(doctor.stdout)
    const problem = report ? problemOf(report, !!cublasDir) : noReport(doctor)
    return {
      ...place,
      ...nothing,
      version: place.version ?? (version && parseVersion(version.stdout)),
      problem,
      report,
      checks: report?.checks ?? [{ id: 'env', status: 'fail', message: problem ?? '' }],
      gpus: report?.gpus ?? [],
      python: !!report?.python && !failedCheck(report.checks, 'python'),
      cublas: report?.cublas ?? false,
      flags
    }
  }

  private isReady(look: Look): boolean {
    return !!look.report && !look.problem
  }

  private updateAvailable(look: Look | null): boolean {
    const latest = this.known()
    if (look?.source !== 'app' || !latest || !this.installed) return false
    // A number does not tell which is newer when the release is from another repository than the installed build, or was
    // built anew under the same number. Then any other build is offered.
    const moved = this.installed.repo.toLowerCase() !== this.deps.settings().repo.toLowerCase()
    if (moved || latest.version === this.installed.version) return folderOf(latest) !== this.installed.dir
    return isNewer(latest.version, this.installed.version)
  }

  /** The newest release, as far as it was asked for from the repository set now. */
  private known(): Release | null {
    return this.latest?.repo === this.deps.settings().repo ? this.latest.release : null
  }

  private snapshot(): BasaltStatus {
    const look = this.last
    const latest = this.known()
    const w = this.work
    return {
      seq: this.seq,
      source: look?.source ?? null,
      folder: look?.folder ?? null,
      version: look?.version ?? null,
      ready: !!look && this.isReady(look),
      problem: look ? look.problem : NOT_INSTALLED,
      checks: look?.checks ?? [],
      gpus: look?.gpus ?? [],
      python: look?.python ?? false,
      cublas: look?.cublas ?? false,
      latest: latest && { version: latest.version, sizeBytes: latest.asset.size, minDriver: latest.minDriver },
      updateAvailable: this.updateAvailable(look),
      adapters: look?.flags?.has('adapter'),
      leftovers: !!look?.leftovers,
      busy: w && { step: w.step, done: w.done, total: w.total || null },
      outcome: this.outcome
    }
  }

  private changed(): void {
    this.seq++
    if (!this.disposed) this.deps.onChange(this.snapshot())
  }

  // ---------- Installing ----------

  private refuseTwo(): void {
    if (this.work) throw new Error('Basalt is already being installed or set up. Wait until that is done, or stop it.')
    if (this.removing) throw new Error('Basalt is being removed. Wait until that is done.')
  }

  private say(line: string): void {
    this.lines.push(line)
    if (this.lines.length > LOG_LINES) this.lines.splice(0, this.lines.length - LOG_LINES)
    if (!this.disposed) this.deps.onLog(line)
  }

  /** Starts work in the background. It ends in `outcome`: what `run` returns, its error, or `stopped` after a cancel. */
  private begin(run: (w: Work) => Promise<string>, stopped: () => string): void {
    const w: Work = { ctrl: new AbortController(), step: 'Starting', done: 0, total: 0, tmp: join(this.deps.dataDir, `tmp-${randomBytes(4).toString('hex')}`) }
    this.work = w
    this.outcome = null
    this.lines = []
    this.changed()
    void (async () => {
      let outcome: { ok: boolean; message: string }
      try {
        await this.tidying
        outcome = { ok: true, message: await run(w) }
      } catch (e) {
        outcome = { ok: false, message: e === STOPPED || w.ctrl.signal.aborted ? stopped() : sentence(e) }
      }
      await removeAll(w.tmp).catch(() => undefined)
      this.say(outcome.message)
      this.work = null
      this.outcome = outcome
      this.changed()
      // What a first install downloaded before it failed is there to be removed.
      if (!this.last?.at) void this.look().catch(() => undefined)
    })()
  }

  private step(w: Work, step: string): void {
    if (w.ctrl.signal.aborted) throw STOPPED
    w.step = step
    this.say(step)
    this.changed()
  }

  private async runInstall(w: Work, repo: string): Promise<string> {
    const { dataDir } = this.deps
    this.step(w, 'Looking up the newest release')
    const release = await newestRelease(repo, this.fetch, w.ctrl.signal)
    this.latest = { repo, release }
    const before = await this.readState()
    const dir = folderOf(release)
    const root = join(dataDir, dir)
    const place = this.placeAt('app', root, release.version)
    if (before?.dir === dir && (await isRoot(root, this.exeName))) {
      await this.runPrepare(w, place)
      return `Basalt ${release.version} is the newest release and is set up.`
    }

    // Whether the PC has a cuBLAS of its own shows only once the new Basalt can be asked.
    w.total = release.asset.size + (await this.uvToLoad()) + (this.last?.cublas ? 0 : await this.cublasToLoad())
    const zip = await this.download(w, `Basalt ${release.version}`, { url: assetUrl(repo, release), host: 'github.com', size: release.asset.size, sha256: release.asset.sha256 })
    const unpacked = await this.unpack(w, 'Basalt', zip)
    const found = await findRoot(unpacked, this.exeName)
    if (!found) throw new Error('The downloaded Basalt is not complete: it has no bin\\basalt.exe or no serve folder.')
    // Left over from an install that never ended, or files are missing in it.
    await this.discard(root)
    await move(found, root)
    try {
      const look = await this.complete(w, place, true)
      const missing = this.missing(look)
      if (missing) throw new Error(missing)
      if (w.ctrl.signal.aborted) throw STOPPED
      await this.adopt(look, () => this.writeState({ dir, version: release.version, repo }))
    } catch (e) {
      // What was in use goes on as before; the new build is not kept half done.
      await this.discard(root).catch(() => undefined)
      throw e
    }
    this.tidying = this.tidy(true)
    await this.tidying
    return `Basalt ${release.version} is installed.`
  }

  private async runPrepare(w: Work, place: Place): Promise<string> {
    let look: Look
    try {
      look = await this.complete(w, place, false)
    } catch (e) {
      // A part of it may have worked.
      void this.look(true).catch(() => undefined)
      throw e
    }
    await this.adopt(look)
    const missing = this.missing(look)
    if (missing) throw new Error(missing)
    return 'Basalt is set up.'
  }

  /**
   * Adds what an unpacked Basalt still needs, asking its doctor: the Python environment and cuBLAS. `bare`: it was
   * unpacked just now, so there is no environment yet. Gives the last look at it.
   */
  private async complete(w: Work, place: Place, bare: boolean): Promise<Look> {
    const examine = async (): Promise<Look> => {
      this.step(w, 'Checking Basalt')
      const look = await this.examine(place, await this.keyOf(place), w.ctrl.signal)
      if (w.ctrl.signal.aborted) throw STOPPED
      for (const c of look.checks) this.say(`${c.status}: ${c.message}`)
      return look
    }
    let look = bare ? null : await examine()
    if (look?.report) w.total = (failedCheck(look.checks, 'python') ? await this.uvToLoad() : 0) + (failedCheck(look.checks, 'cublas') ? await this.cublasToLoad() : 0)
    if (!look || (look.report && failedCheck(look.checks, 'python'))) {
      await this.sync(w, place, look?.report ?? null)
      look = await examine()
    }
    if (!look.report) return look
    if (failedCheck(look.checks, 'cublas')) {
      if (await this.cublasDir()) return look
      await this.getCublas(w)
      look = await examine()
    } else if (w.total > w.done) {
      // It was counted, but the PC has one already.
      w.total = w.done
    }
    return look
  }

  /** What an install is there to provide and what is still missing; other problems are the PC's, not the install's. */
  private missing(look: Look): string | null {
    if (!look.report) return look.problem
    const c = failedCheck(look.checks, 'python') ?? failedCheck(look.checks, 'cublas')
    return c ? `Basalt still does not work after it was set up. It says: ${c.message}` : null
  }

  private get uvExe(): string {
    return join(this.deps.dataDir, 'uv', UV.version, 'uv.exe')
  }

  /** The bytes a step will download; 0 when it is there already. */
  private async uvToLoad(): Promise<number> {
    return (await isFile(this.uvExe)) ? 0 : UV.size
  }

  private async cublasToLoad(): Promise<number> {
    return (await this.cublasDir()) ? 0 : CUBLAS.size
  }

  /** Makes the Python environment (.venv) in the install root. */
  private async sync(w: Work, place: Place, report: DoctorReport | null): Promise<void> {
    const root = place.at!.root
    if (!(await isFile(this.uvExe))) {
      const dir = await this.unpack(w, UV.name, await this.download(w, UV.name, UV))
      if (!(await isFile(join(dir, 'uv.exe')))) throw new Error('The downloaded uv has no uv.exe.')
      await this.shelve(dir, 'uv', UV.version)
    }
    this.step(w, 'Setting up Python')
    // In a folder of your own an environment that runs, with a Python Basalt can use, only gets the right packages.
    // (Basalt takes the Python in .venv when there is one, so that is the one that answered.)
    const [, major, minor] = /^(\d+)\.(\d+)/.exec(report?.python ?? '')?.map(Number) ?? []
    const usable = place.source === 'own' && major === 3 && minor >= 12 && (await isFile(join(root, '.venv', 'Scripts', 'python.exe')))
    const env = uvEnv(await this.deps.env(), this.deps.dataDir, !usable)
    const r = await this.runner.run(this.uvExe, uvSyncArgs(place.source === 'own'), { cwd: root, env, timeoutMs: SYNC_MS, signal: w.ctrl.signal, onLine: (l) => this.say(l) })
    if (w.ctrl.signal.aborted) throw STOPPED
    if (r.code !== 0) throw new Error(uvProblem(r))
  }

  private async getCublas(w: Work): Promise<void> {
    const dir = await this.unpack(w, CUBLAS.name, await this.download(w, CUBLAS.name, CUBLAS))
    const [top] = (await fs.readdir(dir, { withFileTypes: true })).filter((e) => e.isDirectory())
    const archive = join(dir, top?.name ?? '')
    // Only the two libraries Basalt loads and their licence are kept; headers and import libraries are for building.
    const kept = join(w.tmp, 'cublas-kept')
    await fs.mkdir(kept)
    for (const dll of CUBLAS_DLLS) {
      const from = join(archive, 'bin', 'x64', dll)
      if (!(await isFile(from))) throw new Error(`The downloaded cuBLAS has no ${dll}.`)
      await move(from, join(kept, dll))
    }
    await fs.rename(join(archive, 'LICENSE'), join(kept, 'LICENSE')).catch(() => undefined)
    await this.shelve(kept, 'cublas', CUBLAS.version)
  }

  /** Puts a finished folder at dataDir\<name>\<version>, in one step so that a half one is never found there. */
  private async shelve(dir: string, name: string, version: string): Promise<void> {
    const to = join(this.deps.dataDir, name, version)
    await removeAll(to)
    await fs.mkdir(join(this.deps.dataDir, name), { recursive: true })
    await move(dir, to)
  }

  private async download(w: Work, what: string, file: Pick<Pinned, 'url' | 'host' | 'size' | 'sha256'>): Promise<string> {
    this.step(w, `Downloading ${what}`)
    this.say(file.url)
    await fs.mkdir(w.tmp, { recursive: true })
    const zip = join(w.tmp, `${randomBytes(4).toString('hex')}.zip`)
    const before = w.done
    w.total = Math.max(w.total, before + file.size)
    try {
      await downloadFile({
        url: file.url,
        dest: zip,
        size: file.size,
        sha256: file.sha256,
        signal: w.ctrl.signal,
        fetch: this.fetch,
        onProgress: (done) => {
          w.done = before + Math.min(done, file.size)
          this.changed()
        }
      })
    } catch (e) {
      if (w.ctrl.signal.aborted) throw STOPPED
      throw explain(e, what, file.host)
    }
    w.done = before + file.size
    return zip
  }

  /** Unpacks a downloaded zip into a new folder of the work, deletes the zip and gives the folder. */
  private async unpack(w: Work, what: string, zip: string): Promise<string> {
    this.step(w, `Unpacking ${what}`)
    const dir = zip.replace(/\.zip$/, '')
    await fs.mkdir(dir)
    await (this.deps.unzip ? this.deps.unzip(zip, dir) : tarUnzip(this.runner, zip, dir, w.ctrl.signal))
    if (w.ctrl.signal.aborted) throw STOPPED
    await removeAll(zip)
    return dir
  }

  // ---------- Clearing up ----------

  private entries(): Promise<string[]> {
    return fs.readdir(this.deps.dataDir).catch(() => [])
  }

  private isLeftover(name: string): boolean {
    return /^(tmp|old)-[0-9a-f]{8}$/.test(name)
  }

  /** A state.json that could not be read, as readJson renames it. */
  private isDamagedState(name: string): boolean {
    return name.startsWith('state.json.corrupt-')
  }

  /** Deletes a folder, moving it aside first: that fails as a whole while a program runs from it. */
  private async discard(dir: string, attempts?: number): Promise<void> {
    const aside = join(this.deps.dataDir, `old-${randomBytes(4).toString('hex')}`)
    try {
      await move(dir, aside, attempts)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return
      throw e
    }
    // What cannot be deleted now goes at the next start.
    await removeAll(aside).catch(() => undefined)
  }

  /** Deletes what an ended or killed install left behind and the versions no longer in use. `ours`: called by the running work. */
  private async tidy(ours = false): Promise<void> {
    if (this.work && !ours) return
    const names = await this.entries()
    if (!names.length) return
    const state = await this.readState().catch(() => undefined)
    // Not known which one is in use, because state.json says nothing usable or was put aside as damaged: nothing is deleted.
    if (state === undefined || (!state && names.some((n) => n.startsWith('state.json')))) return
    const loaded = this.deps.inUse() || this.now() - this.launchedAt < LAUNCH_GRACE_MS
    for (const name of names) {
      const path = join(this.deps.dataDir, name)
      if (this.isLeftover(name) && path !== this.work?.tmp) await removeAll(path).catch(() => undefined)
      else if (isVersionFolder(name) && name !== state?.dir && !loaded) await this.discard(path, 1).catch(() => undefined)
    }
  }
}
