// Everything behind window.upscaler, put together without Electron, so that it can be tested as a whole. Every argument
// comes from the window, so each is checked here. Files come from dialogs, drops and the lists, never as a path from the
// window.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { H3_BASES, H3_LICENCE, LICENCES, type Answer, type AppState, type FolderKind, type Job, type Settings } from '@shared/types'
import { Commands, type CommandLimits, type WindowAsk } from './commands'
import { EMPTY_ENGINE, EngineControl } from './engine/control'
import { EngineHost, type HostDeps } from './engine/host'
import { answer, fileProblem, sentence, UserError } from './errors'
import { isFullPath } from './files'
import { Helper, NO_HELPER, type HelperLimits } from './helper/helper'
import type { SafeStorage } from './helper/key'
import { checkEngineFolder, engineFolderIn, mustBeWritable, type EngineFolderRules } from './folders'
import { Jobs } from './jobs'
import { MediaFiles } from './media'
import { People } from './people'
import { PHOTO_TYPES, Photos } from './photos'
import { Projects } from './projects'
import { Results } from './results'
import { checkPatch, SettingsStore } from './settings'
import { PICTURE_TYPES, Sources, VIDEO_TYPES } from './sources'
import { AppStore } from './store'
import { isProject, PROJECT_TYPE } from './projectFile'
import { LINKS } from './trust'
import { detectOwn } from './wangp/detect'
import { Installer, type InstallerDeps } from './wangp/install'
import { Setup } from './wangp/pins'
import type { Run } from './wangp/run'

export interface FileFilter {
  name: string
  extensions: string[]
}

export interface Question {
  message: string
  detail?: string
  yes: string
  no: string
  careful?: boolean
}

/** The parts of Electron and Windows the app uses. */
export interface System {
  /** null: cancelled. */
  pickFile(title: string, filters: FileFilter[]): Promise<string | null>
  pickFolder(title: string, start: string | null): Promise<string | null>
  /** Asks where to save a file. null: cancelled. */
  saveFile(title: string, start: string, filters: FileFilter[]): Promise<string | null>
  /** A question with two answers. `careful`: Enter means no. Esc always does. */
  confirm(question: Question): Promise<boolean>
  /** Opens a file or folder; a text when it did not work. */
  openPath(path: string): Promise<string>
  showInFolder(path: string): void
  trashItem(path: string): Promise<void>
  openLink(url: string): Promise<void>
  keepAwake(reason: string, on: boolean): void
}

export interface AppDeps {
  version: string
  dataDir: string
  folders: Pick<Settings, 'outputDir' | 'engineDir'>
  /** The folder with service.py and setup. */
  engineCode: string
  installDir: string | null
  devPython?: string | null
  system: System
  run: Run
  fetch: typeof fetch
  /** For a language model on this PC or in the own network: past every proxy. `fetch` without it. */
  nearFetch?: typeof fetch
  /** Encrypts the key of the helper. Without it no key is kept. */
  safeStorage?: SafeStorage
  send: (state: AppState) => void
  /** Hands the window a command from outside. False when there is no window. */
  sendCommand?: (ask: WindowAsk) => boolean
  /** Closes the app, asked for by a command. */
  quit?: () => void
  settingsChanged?: (settings: Settings) => void
  /** A render ended by itself. */
  jobEnded?: (job: Job) => void
  // For tests.
  host?: HostDeps
  unzip?: InstallerDeps['unzip']
  platform?: string
  libraries?: string
  realPath?: EngineFolderRules['realPath']
  stopMs?: number
  commandLimits?: Partial<CommandLimits>
  helperLimits?: Partial<HelperLimits>
}

export type Calls = Record<string, (...args: unknown[]) => Promise<unknown>>

const NO_STORAGE: SafeStorage = { isEncryptionAvailable: () => false, encryptString: () => Buffer.alloc(0), decryptString: () => '' }

const FOLDER_KINDS: readonly FolderKind[] = ['output', 'engine', 'wangp', 'models']
const FILTERS: FileFilter[] = [
  { name: 'Videos, pictures and projects', extensions: [...VIDEO_TYPES, ...PICTURE_TYPES, PROJECT_TYPE] },
  { name: 'Videos', extensions: VIDEO_TYPES },
  { name: 'Pictures', extensions: PICTURE_TYPES },
  { name: 'Projects', extensions: [PROJECT_TYPE] }
]

const refuse = (): never => {
  throw new UserError('This call is not valid.')
}
const oneOf = <T extends string>(allowed: readonly T[], v: unknown): T => (allowed.includes(v as T) ? (v as T) : refuse())
const flag = (v: unknown): boolean => (typeof v === 'boolean' ? v : refuse())
const resultId = (v: unknown): string => (typeof v === 'string' && /^[\w-]{1,64}$/.test(v) ? v : refuse())
const fileNumber = (v: unknown): number => (Number.isInteger(v) && (v as number) >= 0 && (v as number) < 100_000 ? (v as number) : refuse())
/** From preload's webUtils.getPathForFile: empty for a file that is not on a drive, such as a picture dragged from a web page. */
const droppedPath = (v: unknown): string => {
  if (typeof v !== 'string') return refuse()
  if (!isFullPath(v)) throw new UserError('This is not a file on this PC. Save it first, then drop it here.')
  return v
}

export class App {
  readonly store: AppStore
  readonly settings: SettingsStore
  readonly media = new MediaFiles()
  readonly host: EngineHost
  readonly engine: EngineControl
  readonly jobs: Jobs
  readonly commands: Commands
  readonly helper: Helper
  readonly calls: Calls
  private readonly setup: Setup
  private readonly projects: Projects
  private readonly photos: Photos
  private readonly people: People
  private readonly results: Results
  private readonly sources: Sources
  private readonly installer: Installer
  /** What the window sent to be saved and what is not taken over yet. */
  private saving: Promise<unknown> = Promise.resolve()
  /** Photos are being taken out for good. A render that is started meanwhile waits, or it would look for one that is gone. */
  private removing: Promise<unknown> | null = null
  /** Install was pressed, and the drive and the card are still being looked at. */
  private installBegins = false
  /** The first look at the PC, null when it is over. */
  private beginning: Promise<unknown> | null = null

  constructor(private readonly d: AppDeps) {
    const data = (name: string): string => join(d.dataDir, name)
    this.settings = new SettingsStore(data('settings.json'), d.folders)
    this.store = new AppStore({ version: d.version, settings: this.settings.get(), engine: EMPTY_ENGINE, source: null, opening: null, job: null, results: [], known: [], helper: NO_HELPER, notice: null }, d.send)
    this.projects = new Projects(data('projects.json'))
    this.photos = new Photos(data('photos'), this.media)
    this.people = new People(data('people.json'), (id, name) => this.photos.find(id, name))
    this.results = new Results({ file: data('results.json'), thumbs: data('thumbs'), media: this.media, trashItem: (path) => d.system.trashItem(path) })
    this.setup = new Setup(join(d.engineCode, 'setup'))
    this.host = new EngineHost(d.host)
    this.installer = new Installer({ setup: this.setup, run: d.run, fetch: d.fetch, unzip: d.unzip, platform: d.platform })
    const awake = (reason: string, on: boolean): void => d.system.keepAwake(reason, on)
    this.engine = new EngineControl({
      store: this.store,
      settings: this.settings,
      host: this.host,
      setup: this.setup,
      run: d.run,
      installer: this.installer,
      engineCode: d.engineCode,
      devPython: d.devPython,
      rendering: () => this.jobs.running,
      awake,
      platform: d.platform,
      libraries: d.libraries
    })
    this.sources = new Sources({ store: this.store, engine: this.engine, media: this.media, projects: this.projects, photos: this.photos, system: d.system, version: d.version })
    this.host.on('follow', (share) => this.sources.followed(share))
    this.jobs = new Jobs({
      store: this.store,
      settings: this.settings,
      engine: this.engine,
      host: this.host,
      sources: this.sources,
      photos: this.photos,
      results: this.results,
      awake,
      makeRoom: (mode, signal) => this.helper.leaveCard(mode, signal),
      ended: d.jobEnded,
      stopMs: d.stopMs
    })
    this.commands = new Commands({
      store: this.store,
      engine: this.engine,
      jobs: this.jobs,
      sources: this.sources,
      photos: this.photos,
      open: (path, replace) => this.open(path, { quiet: true, replace }),
      start: (into, check) => this.start(into, check),
      lookAtResults: () => this.lookAtResults(),
      busy: () => this.busy,
      quit: () => d.quit?.(),
      begun: () => this.beginning,
      send: (ask) => d.sendCommand?.(ask) ?? false,
      limits: d.commandLimits
    })
    this.helper = new Helper({
      store: this.store,
      dataDir: d.dataDir,
      commands: this.commands,
      engine: this.engine,
      checkStart: () => void this.jobs.check(),
      rendering: () => this.jobs.running,
      stopFollowing: () => this.sources.stopFollowing(),
      near: d.nearFetch ?? d.fetch,
      online: d.fetch,
      safeStorage: d.safeStorage ?? NO_STORAGE,
      limits: d.helperLimits
    })
    this.calls = this.makeCalls()
  }

  /** The first look at the PC and at the results. The window can open meanwhile. */
  async begin(): Promise<void> {
    const engine = this.engine.look()
    const all = Promise.all([this.lookAtResults(), this.showKnown(), this.photos.tidy(this.usedPhotos()), engine.then(() => this.tidy())])
    // Commands wait for it. When it fails they say themselves what is missing.
    this.beginning = all.catch(() => undefined).then(() => (this.beginning = null))
    await all
  }

  private async tidy(): Promise<void> {
    if (!this.engine.installing && this.settings.get().engineSource === 'app') await this.installer.tidy(this.settings.get().engineDir)
  }

  /** null when nobody knows, because a file was damaged or could not be written: then no photo is deleted. */
  private usedPhotos(): Set<string> | null {
    const [projects, people] = [this.projects.usedPhotos(), this.people.usedPhotos()]
    return projects && people && new Set([...projects, ...people])
  }

  private async showKnown(): Promise<void> {
    this.store.update({ known: await this.people.view() })
  }

  /** The person can delete or move results outside the app. */
  async lookAtResults(): Promise<void> {
    await this.results.look()
    const results = this.results.view()
    if (JSON.stringify(results) !== JSON.stringify(this.store.get().results)) this.store.update({ results })
  }

  /** A project that was double-clicked. Nobody waits for the answer, so a problem becomes a message. */
  async openGiven(path: string): Promise<void> {
    const a = await answer(() => this.open(path))
    if (!a.ok) this.sources.tell(a.message, 'error')
    this.store.flush()
  }

  /** False when something else was opened meanwhile. `quiet`: refuses instead of asking a question. `replace`: what it would ask about the
   *  setup that is there is allowed. */
  private open(path: string, how: { quiet?: boolean; replace?: boolean } = {}): Promise<boolean> {
    return isProject(path) ? this.sources.openProject(path, how) : this.sources.open(path)
  }

  /** `check`: throws when it must not begin after all. Nothing is waited for between it and the render. */
  private async start(into?: string, check?: () => void): Promise<void> {
    if (this.removing) await this.removing
    this.notWhenClosing()
    check?.()
    await this.jobs.start(into)
  }

  /** What would be lost if the app closed now. */
  get busy(): 'render' | 'install' | null {
    return this.jobs.running ? 'render' : this.engine.installing || this.installBegins ? 'install' : null
  }

  /** `quit` was answered: what begins now would be ended without a question. */
  private notWhenClosing(): void {
    if (this.commands.closing) throw new UserError('The app is closing.')
  }

  private async install(): Promise<void> {
    this.notWhenClosing()
    this.installBegins = true
    try {
      await this.engine.install()
    } finally {
      this.installBegins = false
    }
  }

  /** Ends the render, the install and the engine, and waits until everything is written. */
  async shutdown(): Promise<void> {
    const talked = this.helper.close()
    this.commands.close()
    await this.jobs.stopAndWait()
    await this.engine.dispose()
    await Promise.all([this.settings.idle(), this.saving, talked])
    await Promise.all([this.projects.idle(), this.people.idle(), this.results.idle()])
    // No undo step can bring a photo back any more, and no engine works with the copies of a render that was ended hard.
    await Promise.all([this.photos.tidy(this.usedPhotos()), this.engine.clearLeftovers().catch(() => undefined)])
    this.store.stop()
  }

  // ---------- Calls ----------

  private async change(settings: Partial<Settings>): Promise<void> {
    const written = this.settings.set(settings)
    const now = this.settings.get()
    this.store.update({ settings: now })
    this.d.settingsChanged?.(now)
    await written.catch((e) => {
      throw new UserError(`${fileProblem(e, 'The settings could not be saved')} The change counts until the app is closed.`)
    })
  }

  private notNow(): void {
    if (this.jobs.running) throw new UserError('A render is running. Change this when it is finished.')
    if (this.engine.installing) throw new UserError('The engine is being installed. Change this when it is done.')
  }

  private notWhileRendering(): void {
    if (this.jobs.running) throw new UserError('A render is running. Remove this when it is finished.')
  }

  // ---------- Remembered people and things ----------

  private async remember(given: unknown, agreed: boolean, replace: string | null): Promise<void> {
    await this.people.remember(given, agreed, replace)
    await this.showKnown()
  }

  /** Without `everywhere` only the entry goes: its photo can still be in a project or in an undo step, so it is looked at when the
   *  app closes. */
  private async forget(id: string, everywhere: boolean): Promise<string[]> {
    const { photo } = this.people.get(id)
    try {
      if (everywhere && photo) return await this.forgetPhoto(id, photo.id)
      await this.people.forget(id)
      return []
    } finally {
      await this.showKnown()
    }
  }

  /** Gives the ids of all copies of the photo. They are out of the videos whatever the disk says, so a problem with it becomes a
   *  message: the window has to take them out of its undo steps all the same. */
  private async forgetPhoto(entry: string, photo: string): Promise<string[]> {
    this.notWhileRendering()
    const copies = await this.photos.copiesOf(photo)
    this.notWhileRendering()
    // When the list cannot be written, the entry stays, and then its photo has to stay too.
    await this.people.forget(entry)
    // First nobody gets them any more, then whoever still got them is waited for.
    const removed = Promise.allSettled(copies.filter((c) => !this.people.uses(c)).map((c) => this.photos.remove(c)))
    this.sources.dropPhoto(copies)
    await this.saving
    this.sources.dropPhoto(copies)
    const done = [...(await Promise.allSettled([this.projects.withoutPhoto(copies), this.engine.clearLeftovers()])), ...(await removed)]
    const failed = done.find((d) => d.status === 'rejected')
    if (failed) this.sources.tell(failed.reason instanceof UserError ? failed.reason.message : fileProblem(failed.reason, 'The photo is not used any more, but not every trace of it could be deleted yet'), 'error')
    return copies
  }

  /** Runs what takes photos out for good. */
  private remove<T>(run: () => Promise<T>): Promise<T> {
    const mine = run()
    const all = Promise.allSettled([this.removing, mine]).then(() => {
      if (this.removing === all) this.removing = null
    })
    this.removing = all
    return mine
  }

  private async forgetEverything(): Promise<void> {
    this.notWhileRendering()
    await this.saving
    this.notWhileRendering()
    this.sources.forgetAll()
    // It names boxes and says what the person wanted.
    this.helper.fresh()
    const done = await Promise.allSettled([this.people.clear(), this.projects.clear(), this.photos.clear(), this.results.forgetNames(), this.engine.clearLeftovers()])
    // The message of the last render can name boxes too.
    this.store.update({ results: this.results.view(), job: null })
    await this.showKnown()
    const failed = done.find((d) => d.status === 'rejected')
    if (failed) throw new UserError(`${fileProblem(failed.reason, 'Not everything could be removed')} Then press Remove everything again.`)
  }

  private async pickFolder(kind: FolderKind): Promise<string | null> {
    const s = this.settings.get()
    const { system } = this.d
    if (kind !== 'output') this.notNow()
    const titles: Record<FolderKind, [string, string | null]> = {
      output: ['Choose the folder for the results', s.outputDir],
      engine: ['Choose the folder for the engine and its models', s.engineDir],
      wangp: ['Choose the folder of your WanGP', s.ownWangp],
      models: ['Choose a folder with more models', s.extraModels]
    }
    const picked = await system.pickFolder(...titles[kind])
    if (!picked) return null
    if (kind === 'output') {
      await mustBeWritable(picked, 'the results')
      await this.change({ outputDir: picked })
      return picked
    }
    // The dialog can stay open for as long as the person likes.
    this.notNow()
    if (kind === 'engine') return this.moveEngine(picked)
    if (kind === 'models') await this.change({ extraModels: picked })
    else {
      const { root } = await detectOwn(picked, { run: this.d.run, pins: this.setup.pins, python: this.d.devPython ?? undefined, platform: this.d.platform })
      this.notNow()
      await this.change({ ownWangp: root, engineSource: 'own' })
    }
    await this.engine.changed()
    return this.settings.get()[kind === 'models' ? 'extraModels' : 'ownWangp']
  }

  private async moveEngine(picked: string): Promise<string> {
    const { engineDir: old } = this.settings.get()
    const folder = await engineFolderIn(picked)
    if (folder === old) return folder
    await checkEngineFolder(folder, { installDir: this.d.installDir, platform: this.d.platform, realPath: this.d.realPath })
    this.notNow()
    await this.change({ engineDir: folder })
    await this.engine.changed()
    const left = await fs.readdir(old).catch(() => [] as string[])
    this.engine.tell(
      true,
      left.length
        ? `The engine folder is now ${folder}. Nothing was moved or deleted: ${old} still holds what was there. You can move its folder "models" yourself, or delete the old folder.`
        : `The engine folder is now ${folder}.`
    )
    return folder
  }

  private async openFolder(kind: FolderKind): Promise<void> {
    const s = this.settings.get()
    const folder = { output: s.outputDir, engine: s.engineDir, wangp: this.store.get().engine.folder, models: s.extraModels ?? join(s.engineDir, 'models') }[kind]
    if (!folder) throw new UserError('This folder is not there yet.')
    if (kind === 'output' || kind === 'engine') await fs.mkdir(folder, { recursive: true }).catch(() => undefined)
    if (!(await fs.stat(folder).catch(() => null))) throw new UserError(`The folder ${folder} is not there yet.`)
    const problem = await this.d.system.openPath(folder)
    if (problem) throw new UserError(`The folder could not be opened. ${sentence(problem)}`)
  }

  private makeCalls(): Calls {
    const { system } = this.d
    /** Answers once the window has the state that the call led to. */
    const call =
      <T>(run: (...args: unknown[]) => Promise<T> | T) =>
      async (...args: unknown[]): Promise<Answer<T | null>> => {
        const result = await answer(async () => (await run(...args)) ?? null)
        this.store.flush()
        return result
      }
    const open = async (path: string): Promise<void> => void (await this.open(path))
    return {
      state: async () => this.store.get(),
      setSettings: call(async (patch) => {
        const change = checkPatch(patch)
        if (!change) return refuse()
        await this.change(change)
        if ('gpu' in change) await this.engine.look()
        if ('keepLoaded' in change) this.engine.planRelease()
      }),
      pickFolder: call((kind) => this.pickFolder(oneOf(FOLDER_KINDS, kind))),
      clearFolder: call(async (kind) => {
        const which = oneOf(['wangp', 'models'] as const, kind)
        this.notNow()
        await this.change(which === 'wangp' ? { engineSource: 'app', ownWangp: null } : { extraModels: null })
        await this.engine.changed()
      }),
      agree: call((licence) => {
        const which = oneOf(['ltx', 'wangp'] as const, licence)
        return this.change({ licences: { ...this.settings.get().licences, [which]: LICENCES[which] } })
      }),
      agreeH3: call((basis) => this.change({ h3Licence: { version: H3_LICENCE, basis: oneOf(H3_BASES, basis) } })),

      openDialog: call(async () => {
        const path = await system.pickFile('Open a video, a picture or a project', FILTERS)
        if (path) await open(path)
      }),
      openDropped: call((path) => open(droppedPath(path))),
      openResultAsSource: call((id) => open(this.results.path(resultId(id), 0))),
      closeSource: call(() => this.sources.close()),
      saveProject: call((project) => {
        const mine = this.sources.save(project)
        this.saving = Promise.allSettled([this.saving, mine])
        return mine
      }),
      saveProjectFile: call(() => this.sources.saveFile()),
      findCuts: call(() => this.sources.findCuts()),
      thumbs: call((frames, width) => this.sources.thumbs(frames, width)),
      skinShot: call((request) => this.sources.skinShot(request)),
      followFace: call((request) => this.sources.followFace(request)),
      stopFollowing: call(() => this.sources.stopFollowing()),
      pickPhoto: call(async () => {
        const path = await system.pickFile('Choose a photo', [{ name: 'Pictures', extensions: PHOTO_TYPES }])
        return path ? this.photos.add(path) : null
      }),
      dropPhoto: call((path) => this.photos.add(droppedPath(path))),

      remember: call((given, agreed, replace) => this.remember(given, flag(agreed), replace === null ? null : resultId(replace))),
      forget: call((id, everywhere) => this.remove(() => this.forget(resultId(id), flag(everywhere)))),
      forgetEverything: call(() => this.remove(() => this.forgetEverything())),

      start: call(() => this.start()),
      stop: call((force) => this.jobs.stop(flag(force))),

      showResult: call(async (id, file) => {
        const path = this.results.path(resultId(id), fileNumber(file))
        if (!(await fs.stat(path).catch(() => null))) return this.goneResult()
        system.showInFolder(path)
      }),
      playResult: call(async (id, file) => {
        const path = this.results.path(resultId(id), fileNumber(file))
        if (!(await fs.stat(path).catch(() => null))) return this.goneResult()
        const problem = await system.openPath(path)
        if (problem) throw new UserError(`The file could not be opened. ${sentence(problem)}`)
      }),
      removeResult: call(async (id, toBin) => {
        try {
          await this.results.remove(resultId(id), flag(toBin))
        } finally {
          await this.lookAtResults()
        }
      }),

      checkEngine: call(() => this.engine.check()),
      install: call(() => this.install()),
      cancelInstall: call(() => this.engine.cancelInstall()),
      checkModels: call(() => this.engine.checkModels()),
      releaseMemory: call(() => this.engine.release()),
      measureParts: call(() => this.engine.measureParts()),
      clearParts: call(async () => {
        try {
          await this.engine.clearParts()
        } finally {
          // The copies the window plays are among the kept parts.
          await Promise.all([this.sources.checkCopy(), this.lookAtResults()])
        }
      }),
      engineLog: call(() => this.engine.log()),

      commandsReady: call(() => this.commands.windowReady()),
      commandDone: call((id, given) => this.commands.windowDone(id, given)),

      helperSetup: call((patch) => this.helper.change(patch)),
      helperKey: call((key) => this.helper.setKey(key)),
      helperAgree: call((origin) => this.helper.agree(origin)),
      helperModels: call(() => this.helper.look()),
      helperSend: call((text) => this.helper.send(text)),
      helperStop: call(() => this.helper.stop()),
      helperAnswer: call((card, yes) => this.helper.click(card, yes)),
      helperNew: call(() => this.helper.fresh()),

      openLink: call((link) => {
        if (typeof link !== 'string' || !Object.hasOwn(LINKS, link)) return refuse()
        return system.openLink(LINKS[link as keyof typeof LINKS])
      }),
      openFolder: call((kind) => this.openFolder(oneOf(FOLDER_KINDS, kind)))
    }
  }

  private async goneResult(): Promise<never> {
    await this.lookAtResults()
    throw new UserError('This file is not there any more. It was moved or deleted outside the app.')
  }
}
