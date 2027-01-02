// The engine as the window sees it: whether it is set up, what the PC lacks, the install, the models and the graphics
// memory. It also knows how the engine's process has to be started.
import { promises as fs } from 'node:fs'
import { join, posix, win32 } from 'node:path'
import type { Check, EngineState, MissingModel, Mode } from '@shared/types'
import { fileProblem, sentence, UserError } from '../errors'
import { freeBytes, isFile, isFolder, isRecord, removeAll } from '../files'
import type { SettingsStore } from '../settings'
import type { AppStore } from '../store'
import { MODELS_TEXT, preflight, PROGRAM_BYTES, type Facts } from '../wangp/checks'
import { detectOwn } from '../wangp/detect'
import { listCards, pickCard, type Card } from '../wangp/gpus'
import { importProblem, installProblem, readInstalled, stateFile, Stopped, type Installer } from '../wangp/install'
import type { Setup } from '../wangp/pins'
import { tryPython } from '../wangp/probe'
import type { Run } from '../wangp/run'
import { placesFor } from '../wangp/steps'
import { hubEnv, pythonEnv, withPath } from './env'
import type { EngineHost, EngineSpec } from './host'
import { system32 } from './kill'

const NOT_SET_UP = 'The engine is not set up yet. Open the Engine page and install it, then try again.'
const INSTALL_LINES = 1000
/** WanGP loads slowly the first time. */
const LOAD_MS = 20 * 60_000
const RUNTIME = ['vcruntime140_1.dll', 'msvcp140.dll']
const NO_MODELS_KNOWN: Pick<EngineState, 'models' | 'modelsMissing' | 'hdrMissing' | 'taomateMissing' | 'taomateFits'> = { models: 'unknown', modelsMissing: [], hdrMissing: null, taomateMissing: null, taomateFits: null }

export const EMPTY_ENGINE: EngineState = {
  status: 'missing',
  source: 'app',
  folder: null,
  version: null,
  tested: false,
  problem: null,
  checks: [],
  gpus: [],
  install: null,
  outcome: null,
  models: 'unknown',
  modelsMissing: [],
  hdrMissing: null,
  taomateMissing: null,
  taomateFits: null,
  running: false,
  busy: null,
  held: false,
  partsBytes: null,
  updateReady: false
}

/** What the engine's process is started with. */
interface Launch {
  python: string
  path: string[]
  /** null: it can look at videos but not render. */
  wangp: string | null
  sharedModels: string[]
  /** The LoRA folder of the person's WanGP: the engine only takes from it. */
  sharedLoras: string | null
  cudaVars: Record<string, string>
}

export interface EngineControlDeps {
  store: AppStore
  settings: SettingsStore
  host: EngineHost
  setup: Setup
  run: Run
  installer: Installer
  /** The folder with service.py. */
  engineCode: string
  /** For development and tests: this Python instead of the installed one. */
  devPython?: string | null
  /** A render is running. */
  rendering: () => boolean
  /** Keeps the PC awake while the reason holds. */
  awake: (reason: string, on: boolean) => void
  platform?: string
  /** Where Windows keeps its libraries. */
  libraries?: string
}

export class EngineControl {
  private launch: Launch | null = null
  private why: string | null = null
  private card: Card | null = null
  /** The install that runs. `inPlace`: it replaces the files of the engine in use. */
  private work: { stop: AbortController; done: Promise<void>; inPlace: boolean } | null = null
  private installLog: string[] = []
  private looks: Promise<unknown> = Promise.resolve()
  private releaseTimer: NodeJS.Timeout | null = null
  private closed = false

  constructor(private readonly d: EngineControlDeps) {
    d.host.on('running', (running) => this.set(running ? { running } : { running, held: false }))
    d.host.on('memory', (_loaded, held) => {
      this.set({ held })
      this.planRelease()
    })
  }

  private get state(): EngineState {
    return this.d.store.get().engine
  }

  private set(change: Partial<EngineState>): void {
    this.d.store.update({ engine: { ...this.state, ...change } })
  }

  private get platform(): string {
    return this.d.platform ?? process.platform
  }

  get installing(): boolean {
    return this.work !== null
  }

  // ---------- Whether it is set up ----------

  /** Looks at the PC and the engine. `thorough`: also loads PyTorch and tries the card, which takes some seconds. */
  look(thorough = false): Promise<void> {
    const next = this.looks.then(() => this.examine(thorough))
    this.looks = next.catch(() => undefined)
    return next
  }

  /** The thorough look, asked for by the person. */
  async check(): Promise<void> {
    if (this.state.busy) throw new UserError('The engine is busy. Try again when it is done.')
    this.set({ busy: 'Checking the engine' })
    try {
      await this.look(true)
    } finally {
      this.set({ busy: null })
      this.planRelease()
    }
  }

  private async examine(thorough: boolean): Promise<void> {
    const { settings: store, setup, run, devPython } = this.d
    const s = store.get()
    const cards = await listCards(run, pythonEnv({}))
    const card = pickCard(cards ?? [], s.gpu)
    const cudaVars: Record<string, string> = { CUDA_DEVICE_ORDER: 'PCI_BUS_ID', ...(card ? { CUDA_VISIBLE_DEVICES: String(card.index) } : {}) }
    const own = s.engineSource === 'own' && s.ownWangp !== null
    const installed = own ? null : readInstalled(s.engineDir)

    let found: Pick<EngineState, 'folder' | 'version' | 'tested'> = { folder: null, version: null, tested: false }
    let launch: Launch | null = null
    let problem: string | null = null
    let checks: Check[] = []
    const sharedModels = s.extraModels ? [s.extraModels] : []

    if (own) {
      try {
        const w = await detectOwn(s.ownWangp!, { run, pins: setup.pins, python: devPython ?? undefined, platform: this.platform })
        found = { folder: w.root, version: w.version, tested: w.tested }
        launch = { python: w.python, path: w.path, wangp: w.root, sharedModels: [...w.models, ...sharedModels], sharedLoras: w.loras, cudaVars }
        checks = w.checks
      } catch (e) {
        problem = sentence(e)
        found = { ...found, folder: s.ownWangp }
      }
    } else if (installed) {
      const places = placesFor(s.engineDir, installed.dir, setup.pins.uv.version, this.platform)
      problem = devPython ? null : await installProblem(places, setup)
      found = { folder: places.root, version: installed.version, tested: setup.pins.wangp.tested.includes(installed.version) }
      if (!problem) launch = { python: devPython ?? places.python, path: [], wangp: places.root, sharedModels, sharedLoras: null, cudaVars }
      checks = [{ id: 'version', status: 'ok', text: `WanGP ${installed.version}, installed by this app.` }]
      // Cards of different kinds can need the same parts.
      if (card?.generation && setup.folderFor(card.generation) !== installed.dir)
        checks.push({ id: 'generation', status: 'warn', text: `The engine was installed for an RTX ${installed.generation} card. Install it again so that it fits ${card.name}.` })
    }
    const root = (this.platform === 'win32' ? win32 : posix).parse(s.engineDir).root
    if (!(await isFolder(root))) checks.push({ id: 'folder', status: 'fail', text: `The drive ${root} with the engine folder is not there. Connect it and check again, or choose another engine folder.` })
    if (!launch && devPython) launch = { python: devPython, path: [], wangp: null, sharedModels: [], sharedLoras: null, cudaVars }

    const facts: Facts = {
      cards,
      card,
      pickedIsGone: s.gpu !== null && card !== null && card.uuid !== s.gpu,
      minDriver: setup.pins.driver,
      engineDir: s.engineDir,
      freeBytes: await freeBytes(s.engineDir),
      ownCopy: !own,
      installed: installed !== null,
      missingRuntime: await this.missingRuntime()
    }
    const pc = preflight(facts).map((c): Check => (devPython && c.status === 'fail' ? { ...c, status: 'warn' } : c))
    checks = [...pc, ...checks]
    if (problem) checks.push({ id: 'engine', status: 'fail', text: problem })
    else if (launch?.wangp && !devPython) checks.push(...(await this.tryCard(launch, thorough && !this.d.rendering(), installed !== null)))

    this.card = card
    this.launch = launch
    const failed = checks.find((c) => c.status === 'fail')
    const setUp = own || installed !== null || failed?.id === 'folder'
    this.why = !setUp ? null : (failed?.text ?? null)
    this.set({
      ...found,
      source: own ? 'own' : 'app',
      status: this.work ? 'installing' : !setUp ? 'missing' : failed ? 'broken' : 'ready',
      problem: this.why,
      checks,
      gpus: (cards ?? []).map(({ uuid, name, memoryMb, driver }) => ({ uuid, name, memoryMb, driver })),
      updateReady: !!installed && !!card?.generation && setup.folderFor(card.generation) !== installed.dir
    })
  }

  /** Whether PyTorch works with the card: asked now, or as it was at the last time. */
  private async tryCard(launch: Launch, now: boolean, ours: boolean): Promise<Check[]> {
    const id = 'cuda'
    const { engineDir } = this.d.settings.get()
    if (!now) {
      const last = ours ? readInstalled(engineDir) : null
      return last && !last.device ? [{ id, status: 'fail', text: noCard(null) }] : []
    }
    await fs.mkdir(engineDir, { recursive: true }).catch(() => undefined)
    const { value, result } = await tryPython(this.d.run, launch.python, engineDir, withPath(launch.cudaVars, launch.path))
    if (!value) return [{ id, status: 'fail', text: `The engine's Python does not work. ${importProblem(result)}` }]
    const last = ours ? readInstalled(engineDir) : null
    if (last && last.device !== value.device) await stateFile(engineDir).write({ ...last, device: value.device }).catch(() => undefined)
    if (!value.device) return [{ id, status: 'fail', text: noCard(value.problem) }]
    return [{ id, status: 'ok', text: `PyTorch ${value.torch.split('+')[0]} works with ${value.device}.` }]
  }

  private async missingRuntime(): Promise<string[]> {
    if (this.platform !== 'win32') return []
    const folder = this.d.libraries ?? system32()
    const there = await Promise.all(RUNTIME.map((f) => isFile(join(folder, f))))
    return RUNTIME.filter((_, i) => !there[i])
  }

  // ---------- The process ----------

  private async spec(launch: Launch): Promise<EngineSpec> {
    const { engineDir } = this.d.settings.get()
    const folder = (name: string): string => join(engineDir, name)
    await fs.mkdir(folder('work'), { recursive: true })
    const args = ['-I', '-u', '-X', 'utf8', join(this.d.engineCode, 'service.py'), '--work', folder('work')]
    if (launch.wangp) {
      args.push('--wangp', launch.wangp, '--config', folder('config'), '--models', folder('models'), '--loras', folder('loras'))
      for (const models of new Set(launch.sharedModels)) args.push('--shared-models', models)
      if (launch.sharedLoras) args.push('--shared-loras', launch.sharedLoras)
    }
    return { command: launch.python, args, cwd: folder('work'), env: withPath(pythonEnv({ ...launch.cudaVars, ...hubEnv(folder('huggingface')) }), launch.path) }
  }

  /** Has the engine running, with the settings of now. Throws a sentence when it is not set up. */
  async start(forRender = false): Promise<void> {
    await this.looks
    if (this.closed) throw new UserError('The app is closing.')
    // A render goes on with the settings it was started with.
    if (!forRender && this.d.rendering() && this.d.host.running) return
    if (this.work && (this.work.inPlace || !this.launch)) throw new UserError('The engine is being installed. Try again when that is done.', 'app')
    if (!this.launch) throw new UserError(this.why ?? NOT_SET_UP, 'app')
    const spec = await this.spec(this.launch).catch((e) => {
      throw new UserError(`The engine folder cannot be used. ${sentence(e)}`, 'app')
    })
    await this.d.host.ensure(spec)
  }

  /** Throws a sentence when a render cannot work. */
  mustBeReady(): void {
    if (this.work) throw new UserError('The engine is being installed. Start again when that is done.', 'app')
    if (this.state.status === 'missing') throw new UserError(NOT_SET_UP, 'app')
    if (this.state.status !== 'ready') throw new UserError(this.why ?? NOT_SET_UP, 'app')
  }

  /** The engine is asked, and started for it when it does not run. `check`: comes right before the question, and throws when nobody wants the
   *  answer any more. */
  async ask(cmd: string, fields: Record<string, unknown> = {}, timeoutMs?: number | null, check?: () => void): Promise<unknown> {
    await this.start()
    check?.()
    return this.d.host.request(cmd, fields, timeoutMs)
  }

  /** Tells the engine something it needs only while it runs. */
  mention(cmd: string, fields: Record<string, unknown>): void {
    if (this.d.host.running) this.d.host.request(cmd, fields).catch(() => undefined)
  }

  // ---------- Install ----------

  /** Starts the install in the background; it ends in `outcome`. Throws a sentence when it cannot start. */
  async install(): Promise<void> {
    const { engineDir } = this.d.settings.get()
    const free = await freeBytes(engineDir)
    await this.look()
    // From here to the start nothing is waited for, so that two calls never start two installs.
    if (this.work) throw new UserError('The engine is already being installed.')
    const s = this.d.settings.get()
    if (s.engineSource === 'own') throw new UserError('A WanGP folder of your own is set, so there is nothing to install. Go back to the copy of the app first.')
    if (!s.licences.wangp) throw new UserError('Read and agree to the WanGP license on the Engine page first.')
    if (this.d.rendering()) throw new UserError('A render is running. Install when it is finished.')
    const generation = this.card?.generation
    const stops = this.state.checks.find((c) => c.status === 'fail' && ['gpu', 'driver', 'folder', 'path', 'vcredist'].includes(c.id))
    if (stops || !generation) throw new UserError(stops?.text ?? 'No NVIDIA card was found. The engine needs an NVIDIA RTX card.')
    const wanted = this.d.setup.folderFor(generation)
    if (free !== null && free < PROGRAM_BYTES && readInstalled(s.engineDir)?.dir !== wanted)
      throw new UserError(`Only ${Math.floor(free / 1e9)} GB are free on the drive of the engine folder, and the install needs ${PROGRAM_BYTES / 1e9} GB. Free some space or choose a folder on another drive.`)

    const stop = new AbortController()
    const worked = this.state.status === 'ready'
    this.installLog = []
    this.set({ status: 'installing', outcome: null, install: null })
    this.d.awake('install', true)
    const inPlace = readInstalled(s.engineDir)?.dir === wanted
    const done = this.runInstall(s.engineDir, generation, { inPlace, worked }, stop.signal)
    this.work = { stop, done, inPlace }
  }

  private async runInstall(engineDir: string, generation: NonNullable<Card['generation']>, before: { inPlace: boolean; worked: boolean }, signal: AbortSignal): Promise<void> {
    let outcome: { ok: boolean; message: string }
    try {
      await fs.mkdir(engineDir, { recursive: true })
      // Windows changes no file that a program runs from.
      if (before.inPlace) await this.d.host.close()
      const { installed, tried } = await this.d.installer.install({
        engineDir,
        generation,
        cudaVars: { CUDA_DEVICE_ORDER: 'PCI_BUS_ID', CUDA_VISIBLE_DEVICES: String(this.card?.index ?? 0) },
        signal,
        onProgress: (install) => this.set({ install }),
        onLine: (line) => this.note(line)
      })
      await this.d.host.close()
      outcome = tried.device
        ? { ok: true, message: `WanGP ${installed.version} is installed. The models, ${MODELS_TEXT}, are downloaded at the first render.` }
        : { ok: false, message: noCard(tried.problem) }
      void this.d.installer.tidy(engineDir)
    } catch (e) {
      const still = readInstalled(engineDir)
      const kept = still ? ` WanGP ${still.version} stays ${before.worked ? 'in use' : 'as it was'}.` : null
      if (e instanceof Stopped) outcome = { ok: false, message: still ? `Stopped.${kept}` : 'Stopped. What was downloaded is kept, so the next install goes on from there.' }
      else {
        if (!(e instanceof UserError)) console.error('RulZ Video Upscaler: the install failed:', e)
        outcome = { ok: false, message: `${e instanceof UserError ? e.message : fileProblem(e, 'The engine could not be installed')}${kept ?? ''}` }
      }
    }
    this.note(outcome.message)
    this.work = null
    this.d.awake('install', false)
    if (!this.closed) await this.look().catch(() => undefined)
    this.set({ install: null, outcome, ...NO_MODELS_KNOWN })
    this.d.store.flush()
  }

  cancelInstall(): void {
    this.work?.stop.abort()
  }

  private note(line: string): void {
    this.installLog.push(line)
    if (this.installLog.length > INSTALL_LINES) this.installLog.splice(0, this.installLog.length - INSTALL_LINES)
  }

  log(): string[] {
    return [...this.installLog, ...this.d.host.log()]
  }

  /** Says how a change ended, for the Engine page. */
  tell(ok: boolean, message: string): void {
    this.set({ outcome: { ok, message } })
  }

  /** The engine folder or the WanGP to use changed: what was known counts no more. */
  async changed(): Promise<void> {
    await this.d.host.close()
    this.set({ ...NO_MODELS_KNOWN, partsBytes: null })
    await this.look()
  }

  // ---------- Models, memory and kept parts ----------

  async checkModels(): Promise<void> {
    await this.looks
    this.mustBeReady()
    if (this.d.rendering()) throw new UserError('A render is running. Check the models when it is finished.')
    if (this.state.busy) throw new UserError('The engine is busy. Try again when it is done.')
    this.set({ models: 'checking', busy: 'Loading WanGP and looking for the models' })
    try {
      const answer = await this.ask('models', {}, LOAD_MS)
      const given = isRecord(answer) ? answer : {}
      this.set({
        models: (['missing', 'partial', 'ready'] as const).find((m) => m === given.state) ?? 'unknown',
        modelsMissing: missingModels(given.missing),
        hdrMissing: missingModels(given.hdr),
        taomateMissing: Array.isArray(given.taomate) ? missingModels(given.taomate) : null,
        // An answer of null: this WanGP has no TaoMate that fits.
        taomateFits: given.taomate === undefined ? null : given.taomate !== null
      })
    } catch (e) {
      this.set(NO_MODELS_KNOWN)
      throw e
    } finally {
      this.set({ busy: null })
      this.planRelease()
    }
  }

  /** A render downloaded what was missing. */
  modelsAreThere(mode: Mode): void {
    if (mode === 'skin') return // needs none
    if (mode === 'taomate') this.set({ taomateMissing: [], taomateFits: true })
    else this.set({ models: 'ready', modelsMissing: [], ...(mode === 'hdr' ? { hdrMissing: [] } : {}) })
  }

  async release(): Promise<void> {
    if (this.d.host.running) await this.d.host.request('release')
    this.set({ held: false })
  }

  /** Gives the graphics memory back some minutes after the last use, as the person set it. */
  planRelease(): void {
    if (this.releaseTimer) clearTimeout(this.releaseTimer)
    this.releaseTimer = null
    if (!this.state.held || this.state.busy || this.d.rendering() || this.closed) return
    this.releaseTimer = setTimeout(
      () => void this.release().catch(() => undefined),
      this.d.settings.get().keepLoaded * 60_000
    )
  }

  async measureParts(): Promise<void> {
    this.set({ partsBytes: bytesOf(await this.ask('usage', {}, 10 * 60_000)) })
  }

  async clearParts(): Promise<void> {
    if (this.d.rendering()) throw new UserError('A render is running. Delete the kept parts when it is finished.')
    await this.ask('clear', {}, 10 * 60_000)
    // A file that is being shown can stay.
    await this.measureParts()
  }

  /** Empties the folder for what a render needs only while it runs, such as the photos it works with: one that was ended hard
   *  leaves them there. The engine does the same when it starts. Never while a render runs. */
  async clearLeftovers(): Promise<void> {
    const empty = async (name: string): Promise<void> => {
      const folder = join(this.d.settings.get().engineDir, 'work', name)
      for (const one of await fs.readdir(folder).catch(() => [] as string[])) await removeAll(join(folder, one))
    }
    // The copy of a shot in which a face is followed. It holds no photo, so one that is still in use is no problem.
    const following = this.d.host.running && this.d.store.get().source?.following
    await Promise.all([empty('wangp'), following ? null : empty('follow').catch(() => undefined)])
  }

  // ---------- The end ----------

  async dispose(): Promise<void> {
    this.closed = true
    if (this.releaseTimer) clearTimeout(this.releaseTimer)
    const work = this.work
    work?.stop.abort()
    await Promise.all([work?.done, this.d.host.dispose()])
  }
}

const missingModels = (list: unknown): MissingModel[] =>
  (Array.isArray(list) ? list : []).flatMap((m) => (isRecord(m) && typeof m.name === 'string' ? [{ name: m.name, bytes: typeof m.bytes === 'number' ? m.bytes : null }] : []))

const bytesOf = (answer: unknown): number | null => (isRecord(answer) && typeof answer.bytes === 'number' ? answer.bytes : null)

export const noCard = (problem: string | null): string =>
  `PyTorch cannot use the graphics card. Install the newest NVIDIA driver, restart the PC, then check again.${problem ? ` It said: ${problem.slice(0, 300)}` : ''}`
