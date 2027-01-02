// First: a preview process (preview/entry.ts) branches off here, before anything of the app.
import { isPreviewProcess } from './preview/entry'
import { promises as fs } from 'node:fs'
import { dirname, join } from 'node:path'
import { homedir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, Notification, safeStorage, shell, Tray, type WebContents } from 'electron'
import { batchAdapters } from '@shared/batch'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { CloseFlush, unsavedQuestion } from './closeFlush'
import { isBasalt } from '@shared/basalt'
import { isLocalInstance, isLocalModel, type CloudIpcInvoke } from '@shared/cloud'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { resolveDraft } from '@shared/draft'
import { APP_MODES, modeSampling, type AppMode } from '@shared/modes'
import type { RemoteIpcInvoke } from '@shared/remote'
import { META_TOOL_DEFS, toolCatalogNote } from '@shared/tools'
import type { AppSettings, ChatExportScope, Conversation, EngineBuildChoice, EngineInfo, LoadConfig, LoadedInstance, LoadNeedsUnload, LoadUnloadChoice, McpServerConfig, MemoryEstimate, ModelEntry, RePracticeSource, Theme } from '@shared/types'
import { loadForTasks } from './basalt/launch'
import { BasaltPlanner } from './basalt/planner'
import { BasaltService } from './basalt/service'
import { ChatService, localModelInUse } from './chat/service'
import { createCloudService } from './cloud/service'
import { ConversationStore } from './chat/conversations'
import { discoverHandlers } from './discover/ipc'
import { openFolderPath } from './openFolder'
import { PromptStore } from './prompts/store'
import { DatasetService } from './dataset/service'
import { JudgeService } from './judge/service'
import { CloudKeyStore } from './cloud/keyStore'
import { searchWeb, type WebToolDeps } from './web/tools'
import { WEB_TOOLS } from '@shared/web'
import { RUN_PYTHON_TOOL } from '@shared/python'
import { SpareSandbox, type PythonDeps } from './python/sandbox'
import { exportDatasetRun } from './dataset/export'
import { parseInputs } from '@shared/dataset'
import { DiscoverService } from './discover/service'
import { exportChatDocuments, exportChatTraining, safeFileName, withoutImageData } from './chat/export'
import { CheckoutLock } from './engine/checkoutLock'
import { EngineService } from './engine/engine'
import { EngineUpdater } from './engine/updater'
import { GpuOrderStore } from './engine/gpuOrderStore'
import { HardwareMonitor } from './engine/hardware'
import { McpManager } from './mcp/manager'
import { InstanceManager, LoadNeedsUnloadError, resolveAdapters, type LoadOptions } from './engine/instances'
import { HelpProbe } from './engine/helpProbe'
import { EngineOptions, moeCacheForEstimate, toOptionSupport } from './engine/engineOptions'
import { engineEnv, runCapture } from './engine/process'
import { PromptCache } from './engine/promptCache'
import { broadcast, handle, handleFrom } from './ipc'
import { estimateMemory, freeForFit, planFill, type FreeMemory, type MoeCacheSupport } from './models/estimate'
import type { FillPlan } from './models/fillSplit'
import { calibrate, samplesFromRuns, type VramSample } from '@shared/calibration'
import { AdapterConverter } from './models/convert'
import { QualityStore } from './models/qualityStore'
import { QuantizeService } from './models/quantize'
import { ServerEmbedder } from './rag/embedder'
import { documentRetriever } from './rag/retriever'
import { RagService } from './rag/service'
import { VoiceService } from './voice/service'
import { createModelCatalog, withoutTensorSizes } from './models/catalog'
import { ModelLibrary } from './models/library'
import { ApiServer } from './server/apiServer'
import { resolveModel } from './server/helpers'
import { parseLoadConfig } from './settings/schema'
import { SettingsStore } from './settings/store'
import { FILE_TOOLS_SERVER, setGrepWorkerPath } from './files/fileTools'
import { PdfWorkerReader } from './pdf/reader'
import { readOfficeAttachment, readPdfAttachment } from './pdf/tool'
import { API_RE_PREFIX, CLONE_FILE_TOOLS, extractAnswer, PRACTICE_HIDDEN_TOOLS, SKILL_TOOL, TRIAGE_TOOL } from '@shared/re'
import { BatchStore } from './re/batches'
import { loadWithOverride, settleAdapters } from './re/adapterOverride'
import { ReBatchService } from './re/batchApi'
import { PracticePool, type PoolHost } from './re/pool'
import { SkillLibrary } from './re/skills'
import { FunctionTriage } from './re/triage'
import { poolHandlers } from './re/poolIpc'
import { quitQuestion } from './remote/quitQuestion'
import { createRemoteService } from './remote/service'
import { BenchmarkRunner } from './bench/runner'
import { BenchStore } from './bench/store'
import { WritingBenchStore } from './wbench/store'
import { CompareStore } from './compare/store'
import { gradePractice, listPractice, practiceSource, preparePractice, prunePracticeFolders, sourceOf } from './re/practice'
import { SetGenerator, setFolder } from './re/generate'
import { buildOverview, MAX_OVERVIEW_SESSIONS } from './re/overview'
import { findPython, type PythonCommand } from './re/python'
import { exportDataset, TraceStore, type ExportSession } from './re/traces'
import { registerNovelIpc } from './novel/ipc'
import { NovelStore, runAs, WINDOW_OWNER } from './novel/store'
import { JobNotifier, toastShower } from './notify'
import { createPhoneService, type PhoneService } from './phone/host'
import { settingsForRenderer, settingsPatchFromRenderer } from './phone/settings'
import { asPhone, ChatEventTap, chatAdapter, chatBusyReason, modelsAdapter, storeAdapter } from './writing/adapters'
import { WritingEvents, writingHandlers } from './writing/ipc'
import { PhoneModes } from './writing/modeInfo'
import { WritingRuns } from './writing/runs'
import { PHONE_WRITING_CHANNELS } from '@shared/phone'
import { PHONE_ADVENTURE_CHANNELS } from '@shared/adventure'
import { adventureDesktopHandlers, adventureHandlers } from './adventure/ipc'
import { AdventureRuns } from './adventure/runs'
import { AdventureStore } from './adventure/store'
import { ModelGate } from './modelGate'
import { PHONE_GUIDED_CHANNELS } from '@shared/guided'
import { guidedHandlers } from './guided/ipc'
import { LastGuidedModels } from './guided/lastModels'
import { GuidedRuns } from './guided/runs'
import { SceneBusy } from './guided/scenes'
import { GuidedStore, guidedSceneFiles, guidedWorkOf } from './guided/store'
import { GateIpc, isCloudTarget, watchGateOwner, type GateOwnerEvents } from './gateIpc'
import { PreviewHost } from './preview/host'
import { damagedFiles, onDamagedFile, writeTextAtomic } from './util/jsonFile'

const MiB = 1024 * 1024
const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

// A second copy only hands over to the first (second-instance shows its window). It must not run
// main(): its startup cleanup would kill the first copy's models.
const isPrimaryInstance = !isPreviewProcess && app.requestSingleInstanceLock(backgroundLockData())
if (!isPrimaryInstance && !isPreviewProcess) app.quit()

let mainWindow: BrowserWindow | null = null
let tray: Tray | null = null
let phone!: PhoneService
/** Set once the app is really exiting, so close-to-tray lets the window close. */
let quitting = false

function showMainWindow(): void {
  // Destroyed: closed already, while the app still finishes its last steps.
  if (!mainWindow || mainWindow.isDestroyed()) return
  mainWindow.show()
  if (mainWindow.isMinimized()) mainWindow.restore()
  mainWindow.focus()
}

/** Whether the user is looking at the window. */
function windowInFront(): boolean {
  return !!mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible() && !mainWindow.isMinimized() && mainWindow.isFocused()
}

/** The tray icon only exists while the window is hidden to it. */
function ensureTray(): void {
  if (tray) return
  // build/ isn't packaged; electron-builder copies the icon into resources.
  const icon = app.isPackaged ? join(process.resourcesPath, 'icon.ico') : join(__dirname, '../../build/icon.ico')
  tray = new Tray(icon)
  tray.setToolTip('RulZ LLM Suite')
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: 'Show RulZ LLM Suite', click: showMainWindow },
      { type: 'separator' },
      { label: 'Quit', click: () => app.quit() }
    ])
  )
  tray.on('click', showMainWindow)
}

function destroyTray(): void {
  tray?.destroy()
  tray = null
}

/** Window background for a theme, so no wrong-coloured frame shows while the page loads or resizes. */
function isDarkTheme(theme: Theme): boolean {
  return theme === 'dark' || (theme === 'system' && nativeTheme.shouldUseDarkColors)
}
const windowBackground = (theme: Theme): string => (isDarkTheme(theme) ? '#050505' : '#ffffff')

function createWindow(theme: Theme): BrowserWindow {
  const win = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1024,
    minHeight: 640,
    show: false,
    title: 'RulZ LLM Suite',
    backgroundColor: windowBackground(theme),
    autoHideMenuBar: true,
    // Packaged builds take the icon from the .exe; dev runs need it explicitly.
    ...(app.isPackaged ? {} : { icon: join(__dirname, '../../build/icon.png') }),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })
  win.setMenuBarVisibility(false)
  // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
  win.once('ready-to-show', () => (isBackgroundMode() ? win.minimize() : win.show()))

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
    return { action: 'deny' }
  })
  win.webContents.on('will-navigate', (e, url) => {
    if (!isDev || !url.startsWith(process.env.ELECTRON_RENDERER_URL!)) e.preventDefault()
  })
  win.webContents.on('before-input-event', (e, input) => {
    if (input.type !== 'keyDown') return
    if (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i')) {
      win.webContents.toggleDevTools()
      e.preventDefault()
    } else if (isDev && input.control && input.key.toLowerCase() === 'r') {
      win.webContents.reload()
      e.preventDefault()
    }
  })

  // The page applies this before its first paint; the saved settings take over once they load.
  const look = isDarkTheme(theme) ? 'dark' : 'light'
  if (isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL!}?theme=${look}`)
  else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { theme: look } })
  return win
}

async function main(): Promise<void> {
  await app.whenReady()
  app.setAppUserModelId('com.rulz.llmsuite')
  const userData = app.getPath('userData')

  const settings = new SettingsStore(userData)
  await settings.init()

  // One Windows notification when a long job ends by itself while the window is not in front.
  const notifier = new JobNotifier({
    enabled: () => settings.get().notifyWhenDone,
    windowFocused: windowInFront,
    quitting: () => quitting,
    background: isBackgroundMode(),
    show: toastShower((title, body) => (Notification.isSupported() ? new Notification({ title, body }) : null)),
    open: (target) => {
      showMainWindow()
      broadcast('notify:open', target)
    }
  })
  handle('notify:job', (job) => notifier.windowJob(job))

  // The device list is shown by position as GPU0, GPU1, ..., so it is asked for only once the app's GPU order is known.
  const engine = new EngineService(
    () => settings.get().enginePath,
    async (...a) => {
      await hardware.firstReading()
      return runCapture(...a)
    }
  )
  const benchStore = new BenchStore(join(userData, 'benchmarks.json'))
  const hardware = new HardwareMonitor(
    (s) => broadcast('hardware:update', s),
    () =>
      (!!mainWindow && mainWindow.isVisible() && !mainWindow.isMinimized() && mainWindow.isFocused()) ||
      instances.list().some((i) => i.status === 'loading'),
    new GpuOrderStore({ path: join(userData, 'gpu-order.json'), benchRuns: () => benchStore.list() })
  )
  const library = new ModelLibrary(
    join(userData, 'gguf-cache.json'),
    () => settings.get().modelsDir,
    () => broadcast('models:changed', modelsForWindow()),
    (adapters) => broadcast('adapters:changed', withoutTensorSizes(adapters))
  )

  // Basalt, the second engine for models on this PC (docs/basalt-design.md).
  const basalt: BasaltService = new BasaltService({
    dataDir: join(userData, 'basalt'),
    settings: () => settings.get().basalt,
    // Its children need the app's GPU order, like llama-server.
    env: async () => {
      await hardware.firstReading()
      return engineEnv()
    },
    inUse: () => instances.basaltStarting() || instances.list().some((i) => isBasalt(i)),
    onChange: (status) => broadcast('basalt:changed', status),
    onLog: (line) => broadcast('basalt:logLine', line)
  })
  const basaltPlanner: BasaltPlanner = new BasaltPlanner({ launch: (again) => basalt.launch(again) })

  // `model`: the model the preview is for. With "Fill one GPU first" its own loaded instance counts as free too, since a reload
  // replaces it (the other modes keep their old numbers). `reading`: nothing is given back, because the caller has just read the
  // GPUs after the unloads (a launch).
  const freeMemory = (cfg: LoadConfig, kept: readonly string[] = [], model?: string, reading = false): FreeMemory => {
    const snap = hardware.snapshot()
    // Models that will be unloaded first give their memory back; models the load keeps (a practice run's other models) do not.
    // Models on rentals and at OpenRouter use no memory here and are not unloaded by a load here.
    const local: LoadedInstance[] = instances.list().filter((i) => isLocalInstance(i) && i.status !== 'stopping')
    const unloading = reading
      ? []
      : settings.get().unloadPreviousOnLoad
        ? instances.list().filter((i) => isLocalInstance(i) && !kept.includes(i.modelId))
        : cfg.splitMode === 'fill' && model
          ? local.filter((i) => i.modelId === model)
          : []
    const freed = (index: number): number =>
      unloading.reduce((sum, i) => sum + (i.estimate?.perGpu?.find((g) => g.index === index)?.bytes ?? 0), 0)
    const all = [...snap.gpus]
      .sort((a, b) => a.index - b.index)
      .map((g) => {
        const totalBytes = g.memTotalMiB * MiB
        return { index: g.index, name: g.name, totalBytes, freeBytes: Math.min(totalBytes, (g.memTotalMiB - g.memUsedMiB) * MiB + freed(g.index)) }
      })
    const gpus = cfg.splitMode === 'single' ? snap.gpus.filter((g) => g.index === cfg.mainGpu) : snap.gpus
    let vram = gpus.length ? gpus.reduce((sum, g) => sum + (g.memTotalMiB - g.memUsedMiB) * MiB, 0) : null
    if (vram !== null && unloading.length) {
      vram += unloading.reduce((sum, i) => sum + (i.estimate?.gpuBytes ?? 0), 0)
      vram = Math.min(vram, gpus.reduce((sum, g) => sum + g.memTotalMiB * MiB, 0))
    }
    return { vramBytes: vram, ramBytes: snap.ramTotalBytes - snap.ramUsedBytes, gpus: all }
  }
  const draftFor = (model: ModelEntry, cfg: LoadConfig) => resolveDraft(model, cfg, library.list())
  // Adapter files the load would pass to llama-server (same filter as the load itself), for the estimate.
  const adapterBytes = (cfg: LoadConfig): number =>
    resolveAdapters(cfg.adapters ?? [], (id) => library.getAdapter(id)).loaded.reduce((sum, a) => sum + (library.getAdapter(a.id)?.sizeBytes ?? 0), 0)
  let sampleIndex = new Map<string, VramSample[]>()
  let calibrationBuild: string | undefined
  // What the llama.cpp build can do. An estimate cannot wait for the answer: it uses the latest one, and where there is
  // none the preview assumes the build has the options, while auto-unload (which frees memory on it) assumes it has not.
  // One --help per build, for these options and for fast resume.
  const engineHelp = new HelpProbe()
  const engineOptions = new EngineOptions({ help: engineHelp })
  const moeCacheSupport = (cfg: LoadConfig, unknown: 'yes' | 'no'): MoeCacheSupport => moeCacheForEstimate(cfg, engineOptions.known(), engineEnv(), unknown)
  // A Basalt model's estimate comes from Basalt's own planner; the split settings of llama.cpp say nothing about it. 'fill'
  // counts the model's own loaded instance as free, which is right here too: Basalt fills the card, and a reload empties it.
  const basaltEstimate = (model: ModelEntry, cfg: LoadConfig, kept?: readonly string[]): MemoryEstimate =>
    basaltPlanner.estimate(model, cfg, freeMemory({ ...cfg, splitMode: 'fill' }, kept, model.id))
  const rawEstimate = (model: ModelEntry, cfg: LoadConfig, kept?: readonly string[]) =>
    isBasalt(model) ? basaltEstimate(model, cfg, kept) : estimateMemory({ ...model, draft: draftFor(model, cfg) }, cfg, freeMemory(cfg, kept, model.id), adapterBytes(cfg), moeCacheSupport(cfg, 'yes'))
  // `fillPlan`: the plan a launch worked out (fillPlanFor); the estimate then rates that plan instead of resolving a new one.
  // A plan comes with a reading taken for the launch, so no memory is given back again.
  const estimate = (model: ModelEntry, cfg: LoadConfig, kept?: readonly string[], moeCache?: MoeCacheSupport, fillPlan?: FillPlan | null) => {
    if (isBasalt(model)) return basaltEstimate(model, cfg, kept)
    const free = freeMemory(cfg, kept, model.id, fillPlan !== undefined)
    const raw = estimateMemory({ ...model, draft: draftFor(model, cfg) }, cfg, free, adapterBytes(cfg), moeCache ?? moeCacheSupport(cfg, 'yes'), fillPlan)
    return calibrate(raw, cfg, model, sampleIndex.get(model.id) ?? [], free.gpus ?? [], calibrationBuild)
  }
  // "Fill one GPU first" at launch: the plan, worked out once from the reading just taken (after the unloads), given to the
  // arguments and to the stored estimate alike. Null = behave like Auto.
  const fillPlanFor = (model: ModelEntry, cfg: LoadConfig, kept: readonly string[], moeCache: MoeCacheSupport): FillPlan | null =>
    planFill({ ...model, draft: draftFor(model, cfg) }, cfg, freeMemory(cfg, kept, model.id, true), adapterBytes(cfg), moeCache)
  // VRAM-aware auto-unload (InstanceManager.makeRoom): the same calibrated estimate, with the `freed` instances' memory
  // given back and the memory of local loads still starting (not yet in nvidia-smi's reading) taken.
  const fitEstimate = (model: ModelEntry, cfg: LoadConfig, freed: readonly string[]) => {
    const snap = hardware.snapshot()
    const read = [...snap.gpus]
      .sort((a, b) => a.index - b.index)
      .map((g) => ({ index: g.index, name: g.name, totalBytes: g.memTotalMiB * MiB, freeBytes: Math.max(0, (g.memTotalMiB - g.memUsedMiB) * MiB) }))
    const local = instances.list().filter((i) => isLocalInstance(i))
    const free = freeForFit(read, snap.ramTotalBytes - snap.ramUsedBytes, cfg, local, freed)
    if (isBasalt(model)) return basaltPlanner.estimate(model, cfg, free)
    const raw = estimateMemory({ ...model, draft: draftFor(model, cfg) }, cfg, free, adapterBytes(cfg), moeCacheSupport(cfg, 'no'))
    return calibrate(raw, cfg, model, sampleIndex.get(model.id) ?? [], free.gpus ?? [], calibrationBuild)
  }

  // The model's default load settings, or the ones of a mode that has its own.
  const getDefaults = (id: string, mode?: AppMode): LoadConfig => settings.loadFor(id, mode)
  const isMode = (m: unknown): m is AppMode => typeof m === 'string' && (APP_MODES as string[]).includes(m)
  const sendModeDefaults = (): void => broadcast('models:modeDefaults', settings.allModeDefaults())
  const sendLabels = (): void => broadcast('models:labels', settings.allLabels())
  // A deleted model takes its default load settings and all its modes with it; the pages hear about the modes.
  const forgetModel = async (modelId: string): Promise<void> => {
    try {
      await settings.forgetModel(modelId)
    } finally {
      sendModeDefaults()
      sendLabels()
    }
  }
  // Models on rented vast.ai instances (docs/vast-design.md).
  const remote = createRemoteService({
    userData,
    homedir: homedir(),
    env: process.env,
    safeStorage,
    getLocalModel: (id) => library.get(id),
    getAdapter: (id) => library.getAdapter(id),
    getDefaults,
    // Files of every mode's load settings go to a rental with the model, so a load in any mode finds its draft and adapters.
    getModeLoads: (id) => {
      const modes = settings.modeDefaults(id)
      return APP_MODES.flatMap((m) => modes[m]?.load ?? [])
    },
    draftFor,
    adapterBytes,
    localEngineBuild: async () => {
      const build = /\bbuild:?\s+(\d+)/i.exec((await engine.getInfo()).version ?? '')?.[1]
      return build ? Number(build) : null
    },
    loadOn: (host, modelId, config) => instances.load(modelId, config, host),
    isLoaded: (modelId) => instances.list().some((i) => i.modelId === modelId),
    isLoadedOn: (rentalId) => instances.list().some((i) => i.host?.rentalId === rentalId),
    // Read when a load is asked for (gateIpc is made further down): a rental load follows instances:load's rule.
    guardLoad: (owner, gateToken, run) => gateIpc.guardLoad(owner, gateToken, false, run),
    forgetDefaults: (modelId) => forgetModel(modelId),
    // A batch run's tasks there go back to pending once its instance is gone.
    onStopping: async (rentalId) => {
      const there = instances.list().filter((i) => i.host?.rentalId === rentalId)
      await Promise.allSettled(there.map((i) => instances.unload(i.instanceId)))
    },
    onChange: (state) => broadcast('remote:changed', state),
    onModels: () => broadcast('models:changed', modelsForWindow())
  })
  // OpenRouter models (docs/cloud-design.md). instances, apiServer and catalog are used only when a call comes in, so they may come later.
  const cloud = createCloudService({
    userData,
    safeStorage,
    appVersion: app.getVersion(),
    onChange: (state) => broadcast('cloud:changed', state),
    onModels: () => {
      broadcast('models:changed', modelsForWindow())
      // Connected models read their limits again, and one that is gone from the list is ejected.
      void instances.refreshCloud().catch((err) => console.error('Could not refresh the OpenRouter models:', cloud.scrub(err)))
    },
    eject: async (modelId) => {
      for (const i of instances.list().filter((x) => x.modelId === modelId)) {
        apiServer.forget(i.instanceId)
        await instances.unload(i.instanceId)
      }
    },
    usersOf: (modelId) => instances.list().filter((i) => i.modelId === modelId).reduce((n, i) => n + instances.usersOf(i.instanceId), 0),
    forgetDefaults: (modelId) => forgetModel(modelId)
  })
  const catalog = createModelCatalog(library, remote.models, cloud.models)
  const modelsForWindow = (): ModelEntry[] => withoutTensorSizes(catalog.list())

  // Fast resume (docs/feature-plan-2026-12.md, feature 5): the folder llama-server keeps long processed prompts in.
  const promptCache = new PromptCache({ root: join(userData, 'prompt-cache'), settings: () => settings.get().promptCache, help: engineHelp })
  const instances = new InstanceManager({
    engine,
    promptCache,
    engineOptions,
    basalt: basaltPlanner,
    moeCacheDir: join(userData, 'expert-cache'),
    launcher: remote.launcher,
    cloud,
    onUse: (instance, by, what) => (instance.host ? remote.rentals.use(instance.host.rentalId, what, by) : () => undefined),
    getModel: (id) => catalog.get(id),
    draftFor,
    getDefaults,
    unloadPreviousOnLoad: () => settings.get().unloadPreviousOnLoad,
    estimate,
    gpus: (cfg, kept) => freeMemory(cfg, kept).gpus ?? [],
    fillPlan: fillPlanFor,
    // This PC's GPUs as the last reading shows them, nothing added back.
    gpuReading: (): { index: number; freeBytes: number; totalBytes: number }[] =>
      [...hardware.snapshot().gpus]
        .sort((a, b) => a.index - b.index)
        .map((g) => ({ index: g.index, freeBytes: Math.max(0, (g.memTotalMiB - g.memUsedMiB) * MiB), totalBytes: g.memTotalMiB * MiB })),
    fitEstimate,
    // One nvidia-smi run from now on (two only when one was already running); false when it failed.
    refreshHardware: (): Promise<boolean> => hardware.readFresh(),
    gpusReady: (): Promise<void> => hardware.firstReading(),
    // Held between requests although nobody holds them this moment: a practice batch run's models, and models an API
    // client leased with X-RulZ-Mode. (pool and apiServer are made further down; this is only asked during a load.)
    busy: (i: LoadedInstance): boolean => (pool.busy && pool.activeInstances.includes(i.instanceId)) || apiServer.leasedUntil(i.modelId) !== null,
    getAdapter: (id) => library.getAdapter(id),
    pidFile: join(userData, 'running-pids.json'),
    onChange: (list) => broadcast('instances:changed', list),
    onError: (e) => broadcast('instances:error', e),
    onGone: (id) => chat.forget(id),
    onNinferCapacity: (report) => void remote.recordCapacity(report)
  })
  await instances.cleanupOrphans()
  // After the orphans are gone, so nothing writes there any more; every load waits for it.
  void promptCache.init()

  // The llama.cpp checkout: a LoRA conversion and the updater's git steps never run at the same time.
  const checkoutLock = new CheckoutLock()
  const converter = new AdapterConverter({
    checkoutLock,
    resolveExe: () => engine.resolveExe(),
    getModelsDir: () => settings.get().modelsDir,
    findPython,
    onLog: (line) => broadcast('adapters:convertLog', line),
    onConverted: () => void library.scan(),
    fetch: (...a) => fetch(...a),
    hfToken: () => remote.hfToken()
  })
  // Quantize your own models (0.79.0): llama-quantize and llama-imatrix from the engine's folder. The optional
  // quality measurement (llama-perplexity) keeps its numbers per file in quality-measurements.json.
  const qualityStore = new QualityStore(join(userData, 'quality-measurements.json'))
  const quantizer = new QuantizeService({
    checkoutLock,
    resolveExe: () => engine.resolveExe(),
    findPython,
    models: () => library.list(),
    modelsDir: () => settings.get().modelsDir,
    onProgress: (p) => broadcast('quantize:progress', p),
    onLog: (line) => broadcast('quantize:log', line),
    onWritten: () => void library.scan().catch(() => undefined),
    onEnded: (e) => notifier.quantize(e),
    saveQuality: (m) => qualityStore.save(m)
  })

  // Discover: Hugging Face search, fit verdicts and downloads into the models folder (feature-plan-2026-12.md, feature 1).
  // A finished file is renamed into the folder the library watches; the explicit scan only saves the watcher's delay.
  const discover = new DiscoverService({
    fetch: (...a) => fetch(...a),
    hfToken: () => remote.hfToken(),
    userData,
    modelsDir: () => settings.get().modelsDir,
    defaultLoad: () => getDefaults('discover:probe'),
    fit: (model, cfg) => fitEstimate(model, cfg, []),
    trash: (path) => shell.trashItem(path),
    onDownloaded: () => void library.scan().catch(() => undefined),
    onChange: (list) => {
      broadcast('discover:changed', list)
      notifier.downloads(list)
    },
    models: () => library.list(),
    isLoaded: (modelId) => instances.list().some((i) => i.modelId === modelId),
    onUpdates: (report) => broadcast('discover:updatesChanged', report)
  })
  await discover.init()
  // Model update notices (0.71.0): with the setting on, compare the models with their repositories once a day. The first
  // check waits a few minutes after the start, so it never slows the launch.
  const DAY_MS = 24 * 60 * 60 * 1000
  const autoUpdateCheck = (): void => {
    if (!settings.get().checkModelUpdates) return
    const last = discover.updateReport().checkedAt ?? 0
    if (Date.now() - last < DAY_MS) return
    void discover.checkUpdates().catch((err) => console.warn(`Model update check failed: ${(err as Error).message}`))
  }
  setTimeout(autoUpdateCheck, 3 * 60 * 1000).unref?.()
  setInterval(autoUpdateCheck, 60 * 60 * 1000).unref?.()

  const mcpConfigPath = join(userData, 'mcp.json')
  // The RE calculator (a sandboxed Python MCP server from the RE training kit) runs when Python 3 is installed.
  const calcScript = app.isPackaged ? join(process.resourcesPath, 'calc_mcp.py') : join(__dirname, '../../resources/calc_mcp.py')
  let python: PythonCommand | null = null
  // PDFs are parsed in worker threads (out/main/pdfWorker.js), never here. pdf.js's character maps (for Chinese, Japanese
  // and Korean text) ship next to the app as a resource folder.
  const pdfReader = new PdfWorkerReader({
    workerPath: join(__dirname, 'pdfWorker.js'),
    cmapDir: () => (app.isPackaged ? join(process.resourcesPath, 'pdfjs-cmaps') : join(__dirname, '../../node_modules/pdfjs-dist/cmaps'))
  })
  // The built-in grep also runs in a worker thread (out/main/grepWorker.js), so a slow regular expression cannot freeze the window.
  setGrepWorkerPath(join(__dirname, 'grepWorker.js'))
  // Skills for RE sessions: the copy that ships with the app, and the user's own folder from the settings.
  const skillLibrary = new SkillLibrary({
    bundledDir: () => (app.isPackaged ? join(process.resourcesPath, 're-skills') : join(__dirname, '../../resources/re-skills')),
    userDir: () => settings.get().re.skillsDir ?? '',
    warn: (message) => console.warn(message)
  })
  // Web tools (0.77.0): the Brave Search key, encrypted in its own file like the OpenRouter key.
  const webKeys = new CloudKeyStore({ path: join(userData, 'web-secrets.json'), safeStorage })
  void webKeys.load()
  const webDeps: WebToolDeps = { settings: () => settings.get().web, braveKey: () => webKeys.get() }
  // Python tool (0.78.0): this app's own executable runs as Node in a locked-down process, with Pyodide beside it.
  const pythonSpare = new SpareSandbox()
  const pythonDeps: PythonDeps = {
    settings: () => settings.get().python,
    spare: pythonSpare,
    paths: () => {
      const base = app.isPackaged ? join(process.resourcesPath, 'python-sandbox') : join(__dirname, '../../resources/python-sandbox')
      return {
        execPath: process.execPath,
        runner: join(base, 'runner.cjs'),
        pyodideDir: app.isPackaged ? join(base, 'pyodide') : join(__dirname, '../../node_modules/pyodide')
      }
    }
  }
  // Function triage (0.111.0): rank_functions keeps every program's decompiled functions in re-triage, and uses the
  // document-folder embedding model when one is chosen.
  const triage = new FunctionTriage({ dir: () => join(userData, 're-triage'), embedder: () => embedder })
  // Programs not ranked for 30 days, off the startup path; their folders are made again when needed.
  void triage.prune()
  const mcp = new McpManager(
    mcpConfigPath,
    (s) => broadcast('mcp:changed', s),
    (c) => broadcast('mcp:config', c),
    (): Record<string, McpServerConfig> =>
      python ? { calc: { command: python.command, args: [...python.args, '-I', calcScript] } } : {},
    () => broadcast('mcp:reaTaken', undefined),
    pdfReader,
    skillLibrary,
    webDeps,
    pythonDeps,
    triage
  )
  void findPython()
    .then((p) => {
      python = p
    })
    .finally(() => void mcp.init())
  const traces = new TraceStore(join(userData, 're-data'))
  const practiceRoot = join(userData, 're-practice')
  // Old attempts' copies of the task binaries pile up; drop those older than 30 days, off the startup path.
  // Practice starts and grading wait for it, so the sweep never removes a folder one of them is using.
  const practicePruned = prunePracticeFolders(practiceRoot).catch(() => undefined)
  const practicePrepare = async (kitDir: string, taskId: string): Promise<{ target: string; prompt: string; family: string; tier: string; source: RePracticeSource }> => {
    await practicePruned
    const { target, prompt, task } = await preparePractice(kitDir, practiceRoot, taskId)
    return { target, prompt, family: task.family, tier: task.tier, source: sourceOf(task) }
  }
  const practiceGrade = async (kitDir: string, taskId: string, target: string, finalText: string): Promise<{ answer: string | null; passed: boolean; expected: string }> => {
    const answer = extractAnswer(finalText)
    await practicePruned
    const { passed, expected } = await gradePractice(kitDir, practiceRoot, taskId, target, answer)
    return { answer, passed, expected }
  }
  const batches = new BatchStore(join(userData, 're-batches.json'))
  const apiRe = (id: string): string => API_RE_PREFIX + id
  benchStore.onChange = (runs) => { sampleIndex = samplesFromRuns(runs) }
  void benchStore.list().then((runs) => { sampleIndex = samplesFromRuns(runs) }).catch(() => undefined)
  const writingBenchStore = new WritingBenchStore(userData)
  const compareStore = new CompareStore(userData)
  // One model job at a time on the whole computer (docs/guided-writing-design.md, section 3): main's own jobs take it
  // directly, the window over gate:take (below).
  const modelGate = new ModelGate()
  // The llama.cpp updater (Settings, Engine): builds a newer llama-server beside the one in use and switches to it.
  const updater = new EngineUpdater({
    engine,
    settings,
    pinnedDirs: () => settings.pinnedEngineDirs(),
    gate: modelGate,
    instances,
    checkoutLock,
    trash: (path) => shell.trashItem(path),
    onStatus: (s) => {
      broadcast('engineUpdate:changed', s)
      notifier.engineUpdate(s)
    },
    onLog: (entry) => broadcast('engineUpdate:log', entry),
    onEngineChanged: (info) => {
      calibrationBuild = info.version
    }
  })
  await updater.init().catch((err) => console.error('Could not mark interrupted llama.cpp builds:', err))
  // The llama.cpp builds a model can be pinned to: the load form's picker and the benchmark's build choice.
  const listEngineBuilds = async (): Promise<EngineBuildChoice[]> => {
    const s = settings.get()
    const app = await engine.getInfo()
    const out: EngineBuildChoice[] = [{ dir: '', source: 'app', ok: app.ok, version: app.version, error: app.error }]
    const seen = new Set<string>(app.exePath ? [dirname(app.exePath).toLowerCase()] : [])
    const add = async (dir: string, source: EngineBuildChoice['source']): Promise<void> => {
      if (!dir || seen.has(dir.toLowerCase())) return
      seen.add(dir.toLowerCase())
      const info = await engine.getInfoAt(dir).catch((e) => ({ ok: false, version: undefined, error: (e as Error).message }) as Partial<EngineInfo>)
      out.push({ dir, source, ok: !!info.ok, version: info.version, error: info.error })
    }
    for (const b of [...s.engineBuilds].filter((b) => b.state === 'ready').sort((a, b) => b.build - a.build)) await add(b.exeDir, 'updater')
    await add(s.previousEngineDir, 'previous')
    return out
  }
  const bench = new BenchmarkRunner({
    engineBuilds: listEngineBuilds,
    instances,
    getModel: (id) => catalog.get(id),
    estimate,
    rawEstimate,
    draftFor,
    basalt: basaltPlanner,
    sampleGpus: async () => (await hardware.refresh()).gpus,
    engineVersion: async () => (calibrationBuild = (await engine.getInfo()).version),
    onChange: (run) => broadcast('bench:changed', run),
    onActive: (active) => broadcast('bench:activeChanged', active),
    onEnded: (e) => notifier.bench(e),
    store: benchStore,
    gate: modelGate
  })

  // Task sets and batch runs for other apps (/v1/re/sets, /v1/re/batches). pool and setGenerator come later in this
  // function; they are only used when a call comes in.
  const batchApi = new ReBatchService({
    kitDir: () => settings.get().re.kitDir,
    practice: (kitDir) => listPractice(kitDir),
    generator: {
      get running() {
        return setGenerator.running
      },
      listFamilies: (kitDir) => setGenerator.listFamilies(kitDir),
      generate: (kitDir, req, onProgress) => setGenerator.generate(kitDir, req, onProgress)
    },
    get pool() {
      return pool
    },
    store: batches,
    models: () => catalog.list(),
    adapters: () => library.listAdapters(),
    changed: () => broadcast('re:setsChanged', undefined),
    uid: () => randomUUID()
  })
  const apiServer = new ApiServer({
    instances,
    getModels: () => catalog.list(),
    cloudAllowed: (id) => cloud.allowedForApps(id),
    getAdapters: () => library.listAdapters(),
    getSettings: () => settings.get().apiServer,
    documentReader: pdfReader,
    getLoadDefaults: (id) => settings.getModelDefaults(id),
    setLoadDefaults: (id, config) => settings.setModelDefaults(id, config),
    estimate,
    primeEstimate: (model, config) => basaltPlanner.prime(model, config),
    gpus: () => hardware.snapshot().gpus,
    onStatus: (s) => broadcast('server:changed', s),
    onRequest: (e) => broadcast('server:request', e),
    // Loads, reloads and unloads other apps cause go through the model gate (gateIpc is made further down; read on use).
    loadGate: {
      guard: (run) => gateIpc.guardServerLoad(run),
      busy: () => gateIpc.jobBusyReason()
    },
    // Per-mode settings and reloads for other apps (docs/app-modes-design.md); reloadBlock and modelGate are set up below.
    modes: {
      get: (id) => settings.modeDefaults(id),
      setLoad: (id, mode, load) => settings.setModeLoad(id, mode, load),
      changed: sendModeDefaults,
      reloadBlock: (instanceId, holding) => reloadBlock(instanceId, holding),
      takeGate: (holder) => modelGate.take(holder)
    },
    re: {
      batches: batchApi,
      enabled: () => settings.get().re.recordApi,
      record: (id, round) => {
        const dir = apiRe(id)
        // A session the app never described still gets an entry, so it shows on the page.
        void traces
          .ensureApiSession(dir, { client: 'Another app', title: id })
          .then(() => traces.record(dir, round, { shrinkIsTrim: true }))
          .then(() => broadcast('re:changed', undefined))
          .catch((err) => console.error('Could not record an RE round:', err))
      },
      session: (id) => traces.apiSession(apiRe(id)),
      skills: async () => ({ offer: settings.get().re.skills, skills: await skillLibrary.skills() }),
      update: async (id, patch) => {
        // The app only names the task; its family, tier, set and program go into the recording from the kit.
        const practice = patch.practice && { ...patch.practice, ...(await practiceSource(settings.get().re.kitDir, patch.practice.taskId)) }
        const s = await traces.updateApiSession(apiRe(id), { ...patch, practice })
        broadcast('re:changed', undefined)
        return s
      },
      overview: async (model) => {
        const summaries = await conversations.list()
        const chats = await conversations.reChats(summaries.filter((s) => s.reOutcome).slice(0, MAX_OVERVIEW_SESSIONS))
        const re = settings.get().re
        const library = catalog.list()
        // The model asked for may be a public id: its library entry gives the name the practice results are matched by;
        // a text that names no model is matched as it is.
        const asked = model ? (resolveModel(library, model)?.id ?? model) : undefined
        return buildOverview({
          chats,
          traces: await traces.list(),
          practice: await listPractice(re.kitDir),
          recording: re.recordApi,
          model: asked,
          summaries,
          runs: await batches.list(),
          models: library.map((m) => ({ id: m.id, name: m.name }))
        })
      },
      // The kit folder is read on each call: the setting can change while the server runs.
      preparePractice: (taskId) => practicePrepare(settings.get().re.kitDir, taskId),
      gradePractice: (taskId, target, text) => practiceGrade(settings.get().re.kitDir, taskId, target, text),
      // The kit field saves `{ re: { ...re, kitDir } }` through settings:update. That handler does not
      // broadcast; the window applies its own reply. re:changed is the event the page already follows
      // when another app changes RE data.
      setKit: async (kitDir) => {
        const saved = await settings.update({ re: { ...settings.get().re, kitDir } })
        broadcast('re:changed', undefined)
        return listPractice(saved.re.kitDir)
      }
    }
  })

  // The gate for the window: its tokens, its chat requests and its model loads (src/main/gateIpc.ts).
  const gateIpc = new GateIpc({ gate: modelGate, broadcast: (status) => broadcast('gate:changed', status) })
  const gateWatched = new WeakSet<WebContents>()
  /** The window's id for its tokens; the first take also releases them when the window reloads, crashes or closes. */
  const gateOwner = (sender: WebContents): number => {
    if (!gateWatched.has(sender)) {
      gateWatched.add(sender)
      watchGateOwner(sender as unknown as GateOwnerEvents, gateIpc)
    }
    return sender.id
  }
  ipcMain.handle('gate:take', (e, holder: unknown) => gateIpc.take(gateOwner(e.sender), holder))
  ipcMain.handle('gate:release', (e, token: unknown) => gateIpc.release(e.sender.id, token))
  ipcMain.handle('gate:status', () => gateIpc.status())
  // Phone writing runs wait for their own requests' events through this tap.
  const chatTap = new ChatEventTap()
  // Requests of the practice pool: the window has no part in them (it would release their tool rounds).
  const poolRequests = new Set<string>()
  const chat = new ChatService(instances, (e) => {
    if (!poolRequests.has(e.requestId)) broadcast('chat:event', e)
    chatTap.push(e)
  }, (req) => {
    const disabled = new Set(settings.get().disabledTools)
    // The web tools exist only once switched on in Settings.
    if (!settings.get().web.enabled) for (const n of WEB_TOOLS) disabled.add(n)
    if (!settings.get().python.enabled) disabled.add(RUN_PYTHON_TOOL)
    // The write/read file tools exist only in clone sessions.
    if (!req.files) for (const n of CLONE_FILE_TOOLS) disabled.add(n)
    // Practice sessions keep the tools and prompts their recorded data was made with.
    if (req.practice) for (const n of PRACTICE_HIDDEN_TOOLS) disabled.add(n)
    // The skill tool belongs to RE sessions that have skills on.
    if (!req.skills) disabled.add(SKILL_TOOL)
    // So does the ranking tool, to those with function triage on.
    if (!req.triage) disabled.add(TRIAGE_TOOL)
    if (req.mode === 'all') return { defs: mcp.toolDefinitions(disabled) }
    // On demand: the three loader tools, the loaded tools' full descriptions, and a name catalog.
    const available = mcp.availableTools(disabled)
    // The built-in file tools are small and often needed first, so they stay loaded.
    const pinned = available.filter((t) => t.server === FILE_TOOLS_SERVER).map((t) => t.qualifiedName)
    const active = [...new Set([...pinned, ...req.active])].filter((n) => available.some((t) => t.qualifiedName === n))
    return {
      defs: [...META_TOOL_DEFS, ...mcp.toolDefinitions(disabled, new Set(active))],
      note: available.length ? toolCatalogNote(available, active, req.describing) : undefined
    }
  }, (conversationId, round) => void traces.record(conversationId, round))
  const conversations = new ConversationStore(join(userData, 'conversations'))

  // Document folders (0.80.0): an embedding model in its own llama-server (CPU by default) and an index per folder.
  const embedder = new ServerEmbedder({
    resolveExe: () => engine.resolveExe(),
    model: () => {
      const r = settings.get().rag
      const m = r.embeddingModelId ? library.list().find((x) => x.id === r.embeddingModelId && isLocalModel(x)) : undefined
      return m ? { path: m.path, gpuLayers: r.gpuLayers, contextLength: m.info?.contextLength } : null
    }
  })
  const rag = new RagService({
    dataDir: join(userData, 'rag'),
    embedder,
    watch: true,
    readPdf: async (path, signal) => {
      const r = await pdfReader.run(await fs.readFile(path), { type: 'pages', pages: null, maxChars: 20_000_000 }, signal)
      return r.pages ?? []
    },
    readOffice: async (path, signal) => {
      const r = await pdfReader.run(await fs.readFile(path), { type: 'office', parts: true }, signal)
      return r.office!
    },
    onChange: (folders) => broadcast('rag:changed', folders)
  })
  await rag.init()
  chat.setRagRetriever(documentRetriever(rag, () => settings.get().rag))
  // Voice in and out (0.81.0).
  const voice = new VoiceService({
    dataDir: join(userData, 'voice'),
    settings: () => settings.get().voice,
    resolveEngineExe: () => engine.resolveExe(),
    onAudio: (e) => broadcast('voice:audio', e),
    onDownload: (d) => broadcast('voice:download', d)
  })
  handle('voice:status', () => voice.status())
  // whisper takes a GPU by position too, so it waits for the app's GPU order like a load does.
  handle('voice:transcribe', async (wav) => hardware.firstReading().then(() => voice.transcribe(wav instanceof Uint8Array ? wav : new Uint8Array(0))))
  handle('voice:speak', (id, text) => voice.speak(String(id), String(text ?? '')))
  handle('voice:stopSpeaking', () => voice.stopSpeaking())
  handle('voice:get', (what) => voice.get(what))
  handle('voice:cancelGet', () => voice.cancelGet())
  handle('rag:list', () => rag.list())
  handle('rag:add', (path) => rag.add(String(path ?? '')))
  handle('rag:remove', (id) => rag.remove(String(id)))
  handle('rag:reindex', (id, full) => rag.reindex(String(id), !!full))
  handle('rag:search', async (ids, query) => {
    try {
      const list = Array.isArray(ids) ? ids.map(String) : []
      return { ok: true as const, hits: await rag.search(list, String(query ?? '').slice(0, 4000), settings.get().rag.topK) }
    } catch (e) {
      return { ok: false as const, error: (e as Error).message }
    }
  })

  // ---- IPC ----
  handle('app:damagedFiles', () => [...damagedFiles()])
  onDamagedFile((file) => broadcast('app:damagedFile', file))
  handle('app:info', () => ({
    version: app.getVersion(),
    userData,
    platform: process.platform,
    decensorDir: process.env.LLAMA_DECENSOR_CACHE?.trim() || join(process.env.LOCALAPPDATA || join(homedir(), '.cache'), 'llama-decensor')
  }))
  // The pairing code never goes to the window (only phone:pairing carries it); phone access is switched by phone:*.
  handle('settings:get', () => settingsForRenderer(settings.get()))
  handle('settings:update', async (patch) => {
    const before = settings.get()
    // An engine-folder change is refused during a switch or a clean-up, and a clean-up waits for one in flight.
    const write = (): Promise<AppSettings> => settings.update(settingsPatchFromRenderer(patch))
    const saved = patch?.enginePath !== undefined ? await updater.guardEnginePathWrite(write) : await write()
    const next = settingsForRenderer(saved)
    if (saved.phonePort !== before.phonePort) void phone.access.start()
    if (next.modelsDir !== before.modelsDir) void library.scan()
    if (next.enginePath !== before.enginePath) { calibrationBuild = undefined; void engine.getInfo(true).then((info) => { calibrationBuild = info.version }).finally(() => void updater.engineChanged()) }
    if (next.basalt.folder !== before.basalt.folder || next.basalt.repo !== before.basalt.repo) basalt.settingsChanged()
    if (next.theme !== before.theme) mainWindow?.setBackgroundColor(windowBackground(next.theme))
    if (next.promptCache.maxGB !== before.promptCache.maxGB) void promptCache.enforceLimit()
    if (!next.python.enabled) pythonSpare.stop()
    if (!next.minimizeToTray && !next.closeToTray && tray) showMainWindow()
    // The key, CORS and model settings are read per request; the address needs a new listener, or
    // switching from the network to this computer only would leave it reachable from the network.
    const api = (s: typeof next): string => `${s.apiServer.bind}:${s.apiServer.port}`
    // A failure (port in use) shows in the server status, not as a failed settings save.
    if (api(next) !== api(before)) await apiServer.restart().catch(() => undefined)
    return next
  })
  handle('promptCache:status', async () => {
    const support = await engine.resolveExe().then((exe) => promptCache.supports(exe)).catch(() => 'failed' as const)
    return { folder: promptCache.folder, ...(await promptCache.usage()), engine: support === 'failed' ? 'unknown' : support }
  })
  handle('promptCache:clear', () => promptCache.clear())
  handle('dialog:pickFolder', async ({ title, defaultPath }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, defaultPath, properties: ['openDirectory'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  handle('dialog:pickFile', async ({ title, filters }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, filters, properties: ['openFile'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  // Prompt library (0.72.0).
  const prompts = new PromptStore(join(userData, 'prompts.json'))
  handle('prompts:list', () => prompts.all())
  handle('prompts:save', (p) => prompts.save(p))
  handle('prompts:delete', (id) => prompts.remove(String(id)))
  handle('prompts:used', (id) => prompts.used(String(id)))
  handle('prompts:import', async () => {
    const r = await dialog.showOpenDialog(mainWindow!, { title: 'Import prompts', filters: [{ name: 'Prompt list', extensions: ['json'] }], properties: ['openFile'] })
    return r.canceled || !r.filePaths[0] ? null : prompts.importFile(r.filePaths[0])
  })
  handle('prompts:export', async () => {
    const r = await dialog.showSaveDialog(mainWindow!, { title: 'Export prompts', defaultPath: 'rulz-prompts.json', filters: [{ name: 'Prompt list', extensions: ['json'] }] })
    if (r.canceled || !r.filePath) return null
    return { path: r.filePath, count: await prompts.exportFile(r.filePath) }
  })
  handle('shell:showItem', (path) => shell.showItemInFolder(path))
  handle('shell:openPath', (path) => openFolderPath(path, (p) => shell.openPath(p)))

  const discoverTable = discoverHandlers(discover)
  for (const channel of Object.keys(discoverTable) as (keyof typeof discoverTable)[]) handle(channel, discoverTable[channel] as never)

  // A llama.cpp build per model (0.73.0): the builds a model's load settings can name.
  handle('engine:builds', listEngineBuilds)
  handle('engine:probeDir', (dir) => {
    if (typeof dir !== 'string' || !dir.trim() || dir.length > 1000) throw new Error('Choose a folder.')
    return engine.getInfoAt(dir, true)
  })
  handle('engine:info', async (refresh) => { const info = await engine.getInfo(refresh); calibrationBuild = info.version; return info })
  // The load form asks when it opens and when the engine changes: which options the llama.cpp build in use has.
  handle('engine:options', async () => toOptionSupport(await engine.resolveExe().then((exe) => engineOptions.support(exe)).catch(() => null)))
  handle('engineUpdate:status', () => updater.freshStatus())
  handle('engineUpdate:check', () => updater.checkNow())
  // The updater checks the shapes of these requests itself (start, switch, cleanup).
  handle('engineUpdate:start', (req) => updater.start(req))
  handle('engineUpdate:cancel', () => void updater.cancel())
  handle('engineUpdate:log', () => updater.logLines())
  handle('engineUpdate:switch', async (target, unloadFirst) => {
    const r = await updater.switchTo(target, unloadFirst)
    return r.ok ? { ...r, settings: settingsForRenderer(r.settings) } : r
  })
  handle('engineUpdate:cleanupList', () => updater.cleanupList())
  handle('engineUpdate:cleanup', (dirs) => updater.cleanup(dirs))

  handle('basalt:status', () => basalt.status())
  handle('basalt:refresh', () => basalt.refresh())
  handle('basalt:check', () => basalt.check())
  handle('basalt:install', () => basalt.install())
  handle('basalt:prepare', () => basalt.prepare())
  handle('basalt:cancel', () => basalt.cancel())
  handle('basalt:remove', () => basalt.remove())
  handle('basalt:log', () => basalt.log())

  handle('models:list', () => modelsForWindow())
  handle('models:rescan', async () => {
    await library.scan()
    return modelsForWindow()
  })
  handle('models:trash', async (modelId) => {
    const model = catalog.get(modelId)
    if (!model) throw new Error('Model not found')
    if (model.remote) throw new Error('This model is defined on the vast.ai page; delete it there.')
    if (model.cloud) throw new Error('Remove it on the OpenRouter page.')
    if (instances.list().some((i) => i.modelId === modelId)) throw new Error('Eject the model before deleting it.')
    for (const f of model.files) await shell.trashItem(f)
    await forgetModel(modelId)
    await library.scan()
  })
  handle('adapters:list', () => withoutTensorSizes(library.listAdapters()))
  handle('adapters:trash', async (adapterId) => {
    const adapter = library.getAdapter(adapterId)
    if (!adapter) throw new Error('Adapter not found')
    // A loaded adapter is held open by llama-server; its model has to be ejected first.
    if (instances.list().some((i) => isLocalInstance(i) && i.adapters.some((a) => a.id === adapterId))) throw new Error('Eject the model using this adapter before deleting it.')
    await shell.trashItem(adapter.path)
    await library.scan()
  })
  handle('adapters:converterStatus', () => converter.status())
  handle('adapters:convert', (req) => converter.convert(req))
  handle('adapters:cancelConvert', () => converter.cancel())
  handle('quantize:status', () => quantizer.status())
  handle('quantize:start', (job) => quantizer.start(job))
  handle('quantize:stop', () => quantizer.stop())
  handle('quantize:last', () => quantizer.last())
  handle('quantize:quality', (path) => qualityStore.get(path))
  handle('models:getDefaults', (modelId) => settings.getModelDefaults(modelId))
  handle('models:setDefaults', (modelId, config) => settings.setModelDefaults(modelId, config))
  handle('models:modeDefaults', () => settings.allModeDefaults())
  handle('models:labels', () => settings.allLabels())
  handle('models:setLabel', async (modelId, label) => {
    try {
      await settings.setLabel(modelId, label ?? null)
    } finally {
      sendLabels()
    }
  })
  handle('models:setModeDefaults', async (modelId, mode, defaults) => {
    if (typeof modelId !== 'string' || !modelId) throw new Error('Model not found')
    if (!isMode(mode)) throw new Error('Unknown mode')
    await settings.setModeDefaults(modelId, mode, defaults ?? null)
    sendModeDefaults()
  })
  handle('models:estimate', async (modelId, config) => {
    const model = catalog.get(modelId)
    if (!model) throw new Error('Model not found')
    // Nothing is loaded here for an OpenRouter model, so there is no memory to estimate.
    if (model.cloud) throw new Error('An OpenRouter model has no memory estimate.')
    if (isBasalt(model)) await basaltPlanner.prime(model, config)
    return estimate(model, config)
  })

  handle('instances:list', () => instances.list())
  // While the gate is held, only its holder (passing its token, from the window that took it) may load, switch or unload
  // a model on this PC or a rental. A load outside any job holds the gate itself until it has ended (gateIpc.guardLoad).
  // VRAM-aware auto-unload from the window: 'ask' answers LoadNeedsUnload (nothing unloaded) so the window can ask, and
  // the window loads again with the instances the user confirmed; no choice (or 'anyway') loads as it always did.
  const autoUnloadOf = (choice: unknown): LoadOptions['autoUnload'] => {
    const c = choice as LoadUnloadChoice | undefined
    if (c?.mode === 'ask') return 'ask'
    if (c?.mode === 'unload' && Array.isArray(c.instanceIds)) return { confirmed: c.instanceIds.filter((id): id is string => typeof id === 'string') }
    return undefined
  }
  const askedLoad = async <T>(run: () => Promise<T>): Promise<T | LoadNeedsUnload> => {
    try {
      return await run()
    } catch (err) {
      if (err instanceof LoadNeedsUnloadError) return err.plan
      throw err
    }
  }
  // refuseReloadInUse: the load is refused (nothing unloaded) while it would replace an instance something is using.
  const guardOpts = (guard: unknown): Pick<LoadOptions, 'refuseReloadInUse'> => ((guard as { refuseReloadInUse?: unknown } | undefined)?.refuseReloadInUse === true ? { refuseReloadInUse: true } : {})
  handleFrom('instances:load', (sender, modelId, config, gateToken, choice, guard) =>
    gateIpc.guardLoad(sender, gateToken, isCloudTarget(modelId), () =>
      askedLoad(async () => {
        const autoUnload = autoUnloadOf(choice)
        // Checked like saved settings, so a bad value from the page can't reach the command line.
        const inst = await instances.load(modelId, config ? parseLoadConfig(config) : null, undefined, undefined, { ...(autoUnload ? { autoUnload } : {}), ...guardOpts(guard) })
        // Loading it yourself makes it yours, even if the API server started it: no idle-unload.
        apiServer.forget(inst.instanceId)
        return inst
      })
    )
  )
  // A chat that needs its model: an instance already loading (from the picker, with other settings)
  // is waited for rather than replaced by one with the saved defaults.
  handleFrom('instances:ensure', (sender, modelId, mode, gateToken, choice, guard) =>
    gateIpc.guardLoad(sender, gateToken, isCloudTarget(modelId), () =>
      askedLoad(async () => {
        const autoUnload = autoUnloadOf(choice)
        const { instance } = await instances.ensure(modelId, isMode(mode) ? mode : undefined, { ...(autoUnload ? { autoUnload } : {}), ...guardOpts(guard) })
        apiServer.forget(instance.instanceId)
        return instance
      })
    )
  )
  // Cancel loading and Eject: an unload runs during a load the user started (gateIpc.guardUnload).
  handleFrom('instances:unload', (sender, id, gateToken) =>
    gateIpc.guardUnload(sender, gateToken, !!instances.get(id)?.cloud, () => {
      apiServer.forget(id)
      return instances.unload(id)
    })
  )
  // Free VRAM / Take back: the GPU cache of a loaded model. Through the same gate as an unload.
  handleFrom('instances:moeCache', (sender, id, action, gateToken) => {
    if (action !== 'release' && action !== 'restore') return Promise.reject(new Error('The action must be release or restore.'))
    return gateIpc.guardUnload(sender, gateToken, false, () => instances.setMoeCache(id, action))
  })
  handleFrom('instances:unloadAll', (sender, gateToken) =>
    gateIpc.guardUnload(sender, gateToken, false, () => {
      for (const i of instances.list()) apiServer.forget(i.instanceId)
      return instances.unloadAll()
    })
  )
  handle('instances:log', (id) => instances.getLog(id))
  handle('instances:ninferStats', (id) => instances.ninferStats(id))

  handle('hardware:snapshot', () => hardware.refresh())

  handleFrom('chat:start', (sender, req) => {
    // Fail closed: a request to a model on this PC or a rental must come from the window job that holds the gate.
    gateIpc.checkRequest(sender, req)
    const { gateToken: _gateToken, ...request } = req
    void chat.start(request, 'window')
  })
  handle('chat:abort', (id) => chat.abort(id))
  handle('chat:releaseTurn', (id) => chat.releaseTurn(id))
  handle('chat:countTokens', (modelId, messages, tools) => chat.countTokens(modelId, messages, tools))
  handle('chat:countText', (modelId, text) => chat.countText(modelId, text))

  handle('conversations:list', () => conversations.list())
  handle('conversations:get', (id) => conversations.get(id))
  handle('conversations:save', (c) => conversations.save(c))
  handle('conversations:search', (query) => conversations.search(query))
  // Fast resume: the saved text goes before the chat itself, so the app stopping in between cannot leave text of a chat that is
  // gone. When the delete itself then fails, the chat only has to be processed again.
  const deleteWithSavedText = async (owner: string, remove: () => Promise<void>): Promise<void> => {
    const undo = await promptCache.deleteOwner(owner)
    try {
      await remove()
    } catch (err) {
      undo()
      throw err
    }
  }
  handle('conversations:delete', async (id) => {
    await deleteWithSavedText(`chat:${id}`, () => conversations.delete(id))
    // Its recorded RE data goes too (to the Recycle Bin, like the chat), after any round still being
    // written; a round that finishes later (a stopped reply's last event) is not recorded.
    await traces.delete(id, (dir) => shell.trashItem(dir), { forever: true }).catch(() => undefined)
  })
  // Chat export (feature 4): the chats are read from disk (the window saves the open one first); files never go inside the app's data folder.
  const chatsInScope = async (scope: ChatExportScope): Promise<{ chats: Conversation[]; label: string; skipped: { id: string; reason: string }[] }> => {
    const list = await conversations.list()
    const picked = scope.type === 'chat' ? list.filter((s) => s.id === scope.id) : scope.type === 'folder' ? list.filter((s) => s.folder === scope.folder) : list
    const chats: Conversation[] = []
    // A chat whose file is locked is not in the list: an export of everything says so.
    const skipped: { id: string; reason: string }[] = scope.type === 'all' ? conversations.unreadIds().map((id) => ({ id, reason: 'Another program is using the chat file.' })) : []
    for (const s of picked) {
      const c = await conversations.get(s.id).catch((err: unknown) => {
        skipped.push({ id: s.id, reason: err instanceof Error ? err.message : String(err) })
        return null
      })
      // No export writes image data, so it is dropped now and the full chat can be freed before the next one is read.
      if (c) chats.push(withoutImageData(c))
    }
    if (!chats.length) throw new Error('There are no chats to export.')
    return { chats, label: scope.type === 'chat' ? chats[0].title : scope.type === 'folder' ? scope.folder : 'All chats', skipped }
  }
  handle('chatExport:docs', async (req) => {
    const { chats, skipped } = await chatsInScope(req.scope)
    const r = await dialog.showOpenDialog(mainWindow!, {
      title: req.format === 'json' ? 'Export chats as JSON' : 'Export chats as Markdown',
      buttonLabel: 'Export here',
      properties: ['openDirectory', 'createDirectory']
    })
    if (r.canceled || !r.filePaths[0]) return null
    const done = await exportChatDocuments(chats, r.filePaths[0], req.format === 'json' ? 'json' : 'markdown', { forbid: [userData] })
    return { ...done, skipped }
  })
  // Dataset generator (0.74.0).
  const datasets = new DatasetService({
    userData,
    chat: chatAdapter(chat, chatTap, 'window'),
    models: modelsAdapter(catalog, instances, { by: 'window' }),
    gate: modelGate,
    onChange: (run) => broadcast('dataset:changed', run),
    onItem: (e) => broadcast('dataset:item', e),
    onDelta: (d) => broadcast('dataset:delta', d),
    onEnded: (e) => notifier.dataset(e)
  })
  // Judge model (0.76.0).
  const judge = new JudgeService({
    chat: chatAdapter(chat, chatTap, 'window'),
    models: modelsAdapter(catalog, instances, { by: 'window' }),
    gate: modelGate,
    onProgress: (p) => broadcast('judge:progress', p),
    onVerdict: (v) => broadcast('judge:verdict', v),
    onEnded: (e) => notifier.judge(e)
  })
  handle('web:hasBraveKey', () => !!webKeys.get())
  handle('web:setBraveKey', async (key) => {
    await webKeys.save(typeof key === 'string' ? key.slice(0, 500) : '')
    return !!webKeys.get()
  })
  handle('web:test', async (query) => {
    try {
      const results = await searchWeb(String(query || 'llama.cpp').slice(0, 200), 5, webDeps)
      return { ok: true as const, count: results.length, first: results[0]?.title ?? null }
    } catch (e) {
      return { ok: false as const, error: webKeys.scrub((e as Error).message) }
    }
  })
  handle('judge:start', (job) => judge.start(job))
  handle('judge:stop', (id) => judge.stop(String(id)))
  handle('judge:active', () => judge.active())
  handle('dataset:list', () => datasets.list())
  handle('dataset:get', (id) => datasets.read(String(id)))
  handle('dataset:create', (req) => datasets.create(req))
  handle('dataset:start', (id) => datasets.start(String(id)))
  handle('dataset:stop', (id, now) => datasets.stop(String(id), now === true))
  handle('dataset:mark', (id, itemId, patch) => datasets.mark(String(id), String(itemId), patch ?? {}))
  handle('dataset:markMany', (id, itemIds, from, to) => datasets.markMany(String(id), itemIds, from, to))
  handle('dataset:retry', (id, itemIds) => datasets.retry(String(id), Array.isArray(itemIds) ? itemIds.map(String).slice(0, 10000) : []))
  handle('dataset:judge', (id, req) => datasets.judge(String(id), req))
  handle('dataset:delete', (id) => datasets.remove(String(id)))
  handle('dataset:export', async (id, opts) => {
    const run = await datasets.read(String(id))
    const r = await dialog.showSaveDialog(mainWindow!, {
      title: 'Export training data: name a new folder',
      buttonLabel: 'Export',
      defaultPath: join(app.getPath('documents'), safeFileName(run.title, 'dataset')),
      properties: ['createDirectory']
    })
    if (r.canceled || !r.filePath) return null
    return exportDatasetRun(run, r.filePath, { undecided: opts?.undecided === true, forbid: [userData], appVersion: app.getVersion(), modelName: (mid) => catalog.get(mid)?.name ?? mid })
  })
  handle('dataset:importInputs', async () => {
    const r = await dialog.showOpenDialog(mainWindow!, { title: 'Import inputs', filters: [{ name: 'Inputs', extensions: ['jsonl', 'csv', 'txt'] }], properties: ['openFile'] })
    const file = r.canceled ? null : r.filePaths[0]
    if (!file) return null
    const st = await fs.stat(file)
    if (st.size > 50 * 1024 * 1024) throw new Error('The file is larger than 50 MB.')
    const text = await fs.readFile(file, 'utf8')
    const kind = /\.jsonl$/i.test(file) ? 'jsonl' : /\.csv$/i.test(file) ? 'csv' : 'lines'
    return { inputs: parseInputs(text, kind), file }
  })
  handle('chatExport:training', async (req) => {
    const { chats, label, skipped } = await chatsInScope(req.scope)
    const r = await dialog.showSaveDialog(mainWindow!, {
      title: 'Export training data: name a new folder',
      buttonLabel: 'Export',
      defaultPath: join(app.getPath('documents'), 'chat-training-data'),
      properties: ['createDirectory']
    })
    if (r.canceled || !r.filePath) return null
    const done = await exportChatTraining(chats, r.filePath, { forbid: [userData], appVersion: app.getVersion(), label, unreadable: skipped })
    return { ...done, skipped }
  })
  handle('folders:list', () => conversations.listFolders())
  handle('folders:save', (f) => conversations.saveFolders(f))
  handle('folders:settings', () => conversations.folderSettings())
  handle('folders:saveSettings', (folder, project) => conversations.saveFolderSettings(folder, project))

  handle('mcp:getConfig', () => mcp.config())
  handle('mcp:saveConfig', (text) => mcp.saveConfig(text))
  handle('mcp:status', () => mcp.status())
  handle('mcp:restart', (name) => mcp.restart(name))
  // Running tool calls by the renderer's key, so Stop can cancel the one in progress.
  const toolCalls = new Map<string, AbortController>()
  handle('mcp:callTool', async (name, args, callKey, files) => {
    const ctrl = new AbortController()
    if (callKey) toolCalls.set(callKey, ctrl)
    try {
      return await mcp.callTool({ name, arguments: args }, ctrl.signal, files)
    } finally {
      if (callKey) toolCalls.delete(callKey)
    }
  })
  handle('mcp:cancelTool', (callKey) => {
    toolCalls.get(callKey)?.abort()
  })
  const pdfReads = new Map<string, AbortController>()
  handle('attachments:readPdf', async (name, bytes, readKey) => {
    const ctrl = new AbortController()
    pdfReads.set(readKey, ctrl)
    try {
      return await readPdfAttachment(name, bytes, pdfReader, ctrl.signal)
    } finally {
      pdfReads.delete(readKey)
    }
  })
  handle('attachments:readOffice', async (name, bytes, readKey) => {
    const ctrl = new AbortController()
    pdfReads.set(readKey, ctrl)
    try {
      return await readOfficeAttachment(name, bytes, pdfReader, ctrl.signal)
    } finally {
      pdfReads.delete(readKey)
    }
  })
  handle('attachments:cancelPdf', (readKey) => {
    pdfReads.get(readKey)?.abort()
  })

  handle('server:status', () => apiServer.getStatus())
  handle('server:start', () => apiServer.start())
  handle('server:stop', () => apiServer.stop())
  handle('server:log', () => apiServer.getLog())
  handle('server:clearLog', () => apiServer.clearLog())

  handle('re:traces', () => traces.list())
  handle('re:deleteTrace', (id) => traces.delete(id, (dir) => shell.trashItem(dir)))
  handle('re:setApiOutcome', async (id, outcome) => {
    if (!id.startsWith(API_RE_PREFIX) || !(await traces.apiSession(id))) throw new Error('Not an API session.')
    await traces.updateApiSession(id, { outcome })
  })
  handle('re:dataFolder', async () => {
    const dir = join(userData, 're-data')
    await fs.mkdir(dir, { recursive: true })
    return dir
  })
  handle('re:skills', async (reload) => {
    // The page asks right after it changed the folder, while that is still being saved.
    await settings.settled()
    if (reload) skillLibrary.reload()
    return skillLibrary.info()
  })
  handle('re:calcStatus', () => ({ available: !!python, python: python ? `${python.command} ${python.version}` : null }))
  handle('re:export', async (opts) => {
    const chats = await conversations.reChats((await conversations.list()).filter((s) => s.reOutcome))
    const sessions: ExportSession[] = chats.map(({ id, re }) => ({ id, re }))
    // Sessions other apps ran through the API server.
    for (const t of await traces.list()) {
      if (!t.api) continue
      const a = t.api
      sessions.push({
        id: t.conversationId,
        source: a.client,
        kind: a.kind,
        // The practice task too, so these samples carry it and count toward the per-task limit.
        re: { target: a.target, goal: a.goal, collect: true, outcome: a.outcome, notes: a.notes, ...(a.practice ? { practice: a.practice } : {}) }
      })
    }
    return exportDataset(traces, sessions, opts)
  })
  handle('re:practiceList', (kitDir) => listPractice(kitDir))
  handle('re:practicePrepare', practicePrepare)
  handle('re:practiceGrade', practiceGrade)

  // New task sets from the kit's generator. These always use the saved kit folder (never one the window names): the
  // generator is Python code that runs from that folder.
  const setGenerator = new SetGenerator({ findPython, onState: (p) => broadcast('re:generateProgress', p) })
  handle('re:kitFamilies', () => setGenerator.listFamilies(settings.get().re.kitDir))
  handle('re:generateSet', async (req) => {
    const kitDir = settings.get().re.kitDir
    const { setId } = await setGenerator.generate(kitDir, req, () => undefined)
    broadcast('re:setsChanged', undefined)
    return { info: await listPractice(kitDir), setId }
  })
  handle('re:generateStatus', () => setGenerator.progress)
  handle('re:generateCancel', () => setGenerator.cancel())
  handle('re:removeSet', async (setId) => {
    const kitDir = settings.get().re.kitDir
    if (setGenerator.running) throw new Error('A set is being generated; wait for it to finish or cancel it first.')
    if (pool.busy) throw new Error('A batch run is going, and it may use this set. Wait for it to end or stop it first.')
    // Results recorded for the set's tasks stay: they are keyed by task id.
    await shell.trashItem(setFolder(kitDir, setId))
    broadcast('re:setsChanged', undefined)
    return listPractice(kitDir)
  })

  // ---- Practice batch runs: several sessions at once, here or on rentals (docs/vast-design.md, section 8) ----
  const poolHost = (i: LoadedInstance, dollarsPerHour: number): PoolHost => ({
    instanceId: i.instanceId,
    hostLabel: i.cloud ? 'OpenRouter' : (i.host?.label ?? 'This PC'),
    dollarsPerHour,
    ...(i.host ? { rentalId: i.host.rentalId } : {}),
    ...(i.cloud ? { cloud: true } : {}),
    modelName: i.cloud ? i.modelId : i.modelName,
    contextLength: i.contextLength,
    adapters: batchAdapters(i.adapters)
  })
  const pool = new PracticePool({
    now: () => Date.now(),
    sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
    uid: () => randomUUID(),
    store: batches,
    conversations,
    events: {
      batchChanged: (run, active, stopping) => broadcast('re:batchChanged', { run, active, stopping }),
      poolChats: (ids) => broadcast('re:poolChats', ids),
      chatLive: (c) => broadcast('re:chatLive', c),
      conversationSaved: (s) => broadcast('conversations:saved', s)
    },
    busy: (hosts) => {
      if (bench.isRunning()) return 'A load benchmark is running. Wait for it or stop it first.'
      if (!hosts.some((h) => h.kind === 'local')) return null
      // The model gate is taken by the pool itself before this is asked (PoolDeps.gate).
      // A model here that is in use: a reply, a tool round or an API request.
      return instances.list().some((i) => isLocalInstance(i) && i.status === 'ready' && instances.idleSince(i.instanceId) === null) ? 'A reply is still being written on this PC. Wait for it or stop it first.' : null
    },
    // `keep`: a run with several models on this PC; loading one of them never unloads the others.
    modelInfo: (id) => {
      const m = catalog.get(id)
      return m ? { name: m.name, kind: m.cloud ? 'cloud' : m.remote ? 'remote' : 'local' } : undefined
    },
    prepareHosts: (target, modelId, load, keep, adapters) =>
      Promise.all(
        target.hosts.map(async (h): Promise<PoolHost> => {
          const model = catalog.get(modelId)
          if (!model) throw new Error(`${modelId} is no longer in your models.`)
          // An OpenRouter model has one host, OpenRouter, and nothing else runs there.
          if (model.cloud && h.kind !== 'cloud') throw new Error(`${model.name} is an OpenRouter model. It can only run on the OpenRouter host, not on this PC or a rental.`)
          if (h.kind === 'cloud') {
            if (!model.cloud) throw new Error(`${model.name} is not an OpenRouter model. The OpenRouter host only runs models you added on the OpenRouter page.`)
            // No load settings: nothing is loaded.
            return poolHost((await instances.ensure(modelId, 're')).instance, 0)
          }
          if (h.kind === 'local') {
            if (model.remote) throw new Error(`${model.name} runs on a vast.ai rental, not on this PC.`)
            const opts = keep ? { keep } : undefined
            const asked = loadForTasks(model, load)
            if (adapters) {
              // An API run's adapters: a per-run override, never saved (see loadWithOverride).
              const inst = await loadWithOverride(model, adapters, asked, {
                load: (config) => instances.load(modelId, config, undefined, undefined, opts),
                base: () => getDefaults(modelId, 're'),
                adapters: () => library.listAdapters()
              })
              return poolHost(inst, 0)
            }
            const inst = asked
              ? await instances.load(modelId, { ...getDefaults(modelId, 're'), ...asked }, undefined, undefined, opts)
              : (instances.readyFor(modelId) ?? (await instances.ensure(modelId, 're', opts)).instance)
            return poolHost(inst, 0)
          }
          if (!model.remote) throw new Error(`${model.name} runs on this PC. Choose a vast.ai model to run on a rental.`)
          const host = remote.host(h.rentalId)
          const release = remote.rentals.use(h.rentalId, 'loading a model', 'window')
          try {
            const there = instances.list().find((i) => i.modelId === modelId && i.host?.rentalId === h.rentalId && i.status === 'ready')
            const inst = load ? await instances.load(modelId, { ...getDefaults(modelId, 're'), ...load }, host) : (there ?? (await instances.load(modelId, getDefaults(modelId, 're'), host)))
            return poolHost(inst, remote.rentals.info(h.rentalId)?.dollarsPerHour ?? 0)
          } finally {
            release()
          }
        })
      ),
    // After an API run: nothing stays loaded with the run's adapters unless the model's saved settings describe them.
    settleAdapters: (modelId) =>
      settleAdapters(modelId, {
        loaded: (id) => instances.list().filter((i) => i.modelId === id && isLocalInstance(i) && i.status !== 'stopping'),
        saved: (id) => batchAdapters(resolveAdapters(getDefaults(id, 're').adapters ?? [], (a) => library.getAdapter(a)).loaded) ?? [],
        unload: async (instanceId) => {
          apiServer.forget(instanceId)
          await instances.unload(instanceId)
        }
      }).then(() => undefined),
    gate: modelGate,
    useHost: (instanceId) => instances.acquire(instanceId, 'window', 'batch run'),
    servers: () => mcp.status(),
    openScope: (opts) => mcp.openScope(opts),
    settings: () => settings.get(),
    chat: {
      start: async (req, onEvent) => {
        poolRequests.add(req.requestId)
        const off = chatTap.subscribe(req.requestId, onEvent)
        try {
          await chat.start(req, 'window')
        } finally {
          off()
          poolRequests.delete(req.requestId)
        }
      },
      abort: (id) => chat.abort(id),
      releaseTurn: (id) => chat.releaseTurn(id)
    },
    instance: (id) => instances.get(id),
    instanceState: (id) => {
      const i = instances.get(id)
      if (!i || i.status !== 'ready') return 'gone'
      return i.reconnecting ? 'reconnecting' : 'ready'
    },
    prepare: practicePrepare,
    grade: practiceGrade,
    modeDefaults: (id) => settings.modeDefaults(id),
    skillsSection: () => skillLibrary.section(),
    onEnded: (run, rentalIds, stopped) => {
      notifier.batch(run, stopped)
      if (rentalIds.length) remote.rentals.stopAfterRun(rentalIds)
    },
    warn: (message) => console.warn(message)
  })
  const poolTable = poolHandlers(pool, (id) => batches.delete(id))
  for (const channel of Object.keys(poolTable) as (keyof typeof poolTable)[]) handle(channel, poolTable[channel] as never)
  handle('re:batches', () => batches.list())

  // ---- OpenRouter (window only, like vast.ai: never registered for the phone or the API server) ----
  for (const channel of Object.keys(cloud.handlers) as (keyof CloudIpcInvoke)[]) {
    const fn = cloud.handlers[channel] as (...args: unknown[]) => Promise<unknown>
    // Whatever goes wrong, the key never leaves in the message.
    handle(channel, (async (...args: unknown[]) => {
      try {
        return await fn(...args)
      } catch (err) {
        throw new Error(cloud.scrub(err))
      }
    }) as never)
  }

  // ---- vast.ai (window only: never registered for the phone or the API server) ----
  for (const channel of Object.keys(remote.handlers) as (keyof RemoteIpcInvoke)[]) {
    if (channel !== 'remote:load') handle(channel, remote.handlers[channel] as never)
  }
  // A rental load goes through the model gate as the window that asked (remote.handlers' fifth argument is that window).
  handleFrom('remote:load', (sender, rentalId, modelId, config, gateToken) =>
    (remote.handlers['remote:load'] as (r: unknown, m: unknown, c: unknown, t: unknown, s: number) => Promise<LoadedInstance>)(rentalId, modelId, config, gateToken, sender)
  )

  handle('bench:list', () => benchStore.list())
  handle('wbench:list', () => writingBenchStore.list())
  handle('wbench:save', (run) => writingBenchStore.save(run))
  handle('wbench:delete', (id) => deleteWithSavedText(`wbench:${id}`, () => writingBenchStore.delete(id)))
  handle('wbench:prompts', () => writingBenchStore.prompts())
  handle('wbench:savePrompts', (prompts) => writingBenchStore.savePrompts(prompts))
  handle('compare:list', () => compareStore.list())
  handle('compare:save', (session) => compareStore.save(session))
  handle('compare:delete', (id) => deleteWithSavedText(`compare:${id}`, () => compareStore.delete(id)))
  const benchBlocked = (): void => {
    if (pool.busy) throw new Error('A batch run is in progress. Wait for it or stop it first.')
    // The benchmark unloads every model on this PC; one that is answering something would be killed mid-reply.
    // Another app's mode reload holds the gate while it loads or swaps a model.
    const held = modelGate.busyReason()
    if (held) throw new Error(held)
    if (localModelInUse(instances)) throw new Error('A model on this PC is in use (a chat reply, an API request or a Writing job). Wait for it to finish first.')
  }
  handle('bench:start', (req) => {
    benchBlocked()
    return bench.start(req)
  })
  handle('bench:startSeries', (req) => {
    benchBlocked()
    return bench.startSeries(req)
  })
  handle('bench:active', () => bench.activeNow())
  handle('bench:stop', () => bench.stop())
  handle('bench:delete', (id) => benchStore.delete(id))

  // ---- Writing mode ----
  // S3 (docs/guided-writing-design.md 11.1): the scenes a guided job runs for; deletes of them are refused.
  const sceneBusy = new SceneBusy()
  /** Set by guidedHandlers (sceneFileHook): announces an approved scene whose file changed. */
  let guidedSceneFile: ((folder: string, path: string) => Promise<void>) | null = null
  const novel = new NovelStore({
    rootSetting: () => settings.get().writingRoot,
    documents: () => app.getPath('documents'),
    trashItem: (path) => shell.trashItem(path),
    // The window already has the result of its own requests; everything else (a phone's save, an outside edit)
    // goes to the window and to the phones.
    emit: (change, origin) => {
      if (origin !== WINDOW_OWNER) broadcast('novel:changed', change)
      phone.emit('novel:changed', change)
      // S3 (11.6): an approved scene's file changed: its summary (Changed since approval) goes out as guided:sceneChanged.
      if ((change.kind === 'text' || change.kind === 'deleted') && change.path.startsWith('manuscript/') && guidedSceneFile) {
        void guidedSceneFile(change.folder, change.path).catch(() => undefined)
      }
    },
    appVersion: () => app.getVersion(),
    // S3: a scene's guided folder goes to the trash with it; started and drafted scenes are never blank. These read
    // the disk or memory only (no queue: they run inside the store's own chain).
    guidedFiles: guidedSceneFiles,
    sceneBusy: (folder, sceneId) => sceneBusy.busy(folder, sceneId),
    guidedWork: guidedWorkOf,
    // A new project starts with the Writing sampling of the model that would write it (the newest loaded one), when it has
    // some of its own; otherwise with the built-in fiction preset.
    newProjectSampling: () => {
      const newest = instances
        .list()
        .filter((i) => i.status === 'ready')
        .sort((a, b) => b.startedAt - a.startedAt)[0]
      const modes = newest ? settings.modeDefaults(newest.modelId) : undefined
      return modes?.writing?.sampling ? modeSampling('writing', modes, DEFAULT_SAMPLING) : null
    }
  })
  // The close-time handshake (data safety rule 4): the window saves its chats, saves or journals its dirty buffers, and answers.
  const closeFlush = new CloseFlush((part) => {
    // A page that is gone, or still loading, cannot answer.
    const page = mainWindow && !mainWindow.isDestroyed() ? mainWindow.webContents : null
    if (!page || page.isCrashed() || page.isLoading() || (part === 'novel' && !novel.hasOpenProject())) return false
    if (part === 'novel') broadcast('novel:flush', undefined)
    else broadcast('chat:flush', undefined)
    return true
  })
  handle('chat:flushDone', (failed) => closeFlush.done('chat', failed))
  registerNovelIpc(
    novel,
    (failed) => closeFlush.done('novel', failed),
    // Without its id the project cannot be told from the others: the saved files of every project go, which costs speed only.
    (projectId) => (projectId ? promptCache.deleteOwner(`writing:${projectId}`) : promptCache.deleteOwnersOfKind('writing:').then(() => () => undefined))
  )

  // ---- Phone access (RulZ Writer for Android) ----
  // `phone` is read by the novel store's emit above, which only runs after startup.
  phone = createPhoneService({
    settings,
    novel,
    version: app.getVersion(),
    emitStatus: (status) => broadcast('phone:changed', status)
  })
  handle('phone:status', () => phone.access.status())
  handle('phone:setEnabled', (enabled) => phone.access.setEnabled(enabled === true))
  handle('phone:pairing', () => phone.access.pairing())
  handle('phone:newToken', () => phone.access.newToken())
  handle('phone:disconnect', (clientId) => phone.access.disconnect(clientId))
  // Writing runs: AI actions started from the phone, run here (docs/phone-access-design.md, "Writing runs").
  const writingEvents = new WritingEvents()
  const chatReason = chatBusyReason(chat, () => bench.isRunning(), modelGate)
  const chatReasonPastGate = chatBusyReason(chat, () => bench.isRunning())
  // A batch run on rentals alone leaves this PC's model free.
  const busyReason = (pastGate = false): string | null =>
    pool.busy && pool.activeInstances.some((id) => { const i = instances.get(id); return !i || isLocalInstance(i) })
      ? 'A practice batch run is using the model on the computer.'
      : pastGate
        ? chatReasonPastGate()
        : chatReason()
  // Why a loaded model cannot be reloaded now: the model gate, a chat, a benchmark or a practice batch (busyReason), and
  // anything still using this instance. The API's reload and the phone's reload both ask it, then hold the gate until
  // the load has ended. `holding`: the reload that holds the gate itself asks again, so the gate is no reason then.
  const reloadBlock = (instanceId: string, holding?: string): string | null => {
    const inst = instances.get(instanceId)
    if (!inst || inst.status === 'stopping') return 'The model is not loaded.'
    if (inst.status === 'loading') return 'The model is still loading.'
    const why = busyReason(holding !== undefined && modelGate.heldBy() === holding)
    if (why) return why
    if (pool.busy && pool.activeInstances.includes(instanceId)) return 'A practice batch run is using the model.'
    if (instances.usersOf(instanceId) > 0) return 'The model is in use.'
    // With "unload the previous model" on, the reload takes every other model on this PC down with it.
    if (settings.get().unloadPreviousOnLoad && instances.list().some((i) => isLocalInstance(i) && instances.usersOf(i.instanceId) > 0)) {
      return 'Another model on this PC is in use, and loading a model unloads it.'
    }
    return null
  }
  // A phone may use only the OpenRouter models ticked for other apps.
  const writingModels = modelsAdapter(catalog, instances, { by: 'phone', cloudAllowed: (id) => cloud.allowedForApps(id) })
  const writingRuns = new WritingRuns({
    store: storeAdapter(novel),
    chat: chatAdapter(chat, chatTap, 'phone'),
    models: writingModels,
    busyReason: () => busyReason(),
    gate: modelGate,
    // A phone may use a project's jobs while it holds the project open (a reconnected phone has a new id).
    holds: (owner, folder) => novel.ownersOf(folder).includes(owner),
    modeDefaults: (id) => settings.modeDefaults(id),
    emit: writingEvents.emit
  })
  writingEvents.subscribe((job) => phone.emit('writing:job', job))
  const phoneModes = new PhoneModes({
    getEntry: (id) => catalog.get(id),
    cloudAllowed: (id) => cloud.allowedForApps(id),
    newestReady: () => writingModels.ready(null)?.modelId ?? null,
    readyFor: (id) => instances.readyFor(id),
    modeDefaults: (id) => settings.modeDefaults(id),
    loadDefaults: (id) => settings.getModelDefaults(id).config,
    reloadBlock,
    leased: (id) => apiServer.leasedUntil(id) !== null,
    reload: (model, mode, also) => apiServer.requestModeReload(model, mode, also)
  })
  const writing = writingHandlers(writingRuns, phoneModes)
  for (const channel of PHONE_WRITING_CHANNELS) {
    // runAs: a state patch from Apply is announced as the phone's change, so the window hears about it.
    phone.handlers.register(channel, ((owner: string, ...args: unknown[]) => runAs(owner, () => writing[channel](owner, ...args))) as never)
  }

  // ---- Adventure mode (docs/adventure-mode-design.md): saved files, jobs, and the same channels for window and phone ----
  const adventureStore = new AdventureStore({
    dir: join(userData, 'adventures'),
    trash: (path) => shell.trashItem(path),
    emit: (change) => {
      broadcast('adventure:changed', change)
      phone.emit('adventure:changed', change)
    }
  })
  const adventureRuns = new AdventureRuns({
    store: adventureStore,
    chat: chatAdapter(chat, chatTap),
    // The window's own adventure jobs run as the window; a phone's calls are wrapped in asPhone below.
    models: modelsAdapter(catalog, instances, { cloudAllowed: (id) => cloud.allowedForApps(id) }),
    gate: modelGate,
    busyReason,
    modeDefaults: (id) => settings.modeDefaults(id),
    emit: (job) => {
      broadcast('adventure:job', job)
      phone.emit('adventure:job', job)
    }
  })
  const adventureDeps = { store: adventureStore, runs: adventureRuns, novel }
  const adventureTable = adventureHandlers(adventureDeps)
  const adventureDesktopTable = adventureDesktopHandlers({
    ...adventureDeps,
    chooseSavePath: async (defaultName) => {
      const r = await dialog.showSaveDialog(mainWindow!, {
        title: 'Export the story',
        defaultPath: join(app.getPath('documents'), defaultName),
        filters: [{ name: 'Markdown', extensions: ['md'] }]
      })
      return r.canceled || !r.filePath ? null : r.filePath
    },
    writeText: (path, text) => writeTextAtomic(path, text),
    onDeleting: (id) => promptCache.deleteOwner(`adventure:${id}`)
  })
  for (const channel of Object.keys({ ...adventureTable, ...adventureDesktopTable }) as (keyof typeof adventureTable | keyof typeof adventureDesktopTable)[]) {
    const fn = channel in adventureTable ? adventureTable[channel as keyof typeof adventureTable] : adventureDesktopTable[channel as keyof typeof adventureDesktopTable]
    handle(channel, ((...args: unknown[]) => fn(WINDOW_OWNER, ...args)) as never)
  }
  // The phone may call PHONE_ADVENTURE_CHANNELS only (no deletes, no save dialog); adventure:create's worldFolder is
  // checked in the phone dispatcher (phone/registry.ts).
  for (const channel of PHONE_ADVENTURE_CHANNELS) {
    phone.handlers.register(channel, ((owner: string, ...args: unknown[]) => asPhone(() => adventureTable[channel](owner, ...args))) as never)
  }

  // ---- Guided writing (docs/guided-writing-design.md, sections 4 to 7): guided.json, saving forms, AI help jobs ----
  const guidedStore = new GuidedStore({
    // Every guided event goes to the phones that hold its project only (S3, 11.3): the folder is passed along.
    emit: (change) => {
      broadcast('guided:changed', change)
      phone.emit('guided:changed', change, change.folder)
    },
    // S2: plan.json (proposals waiting for approval, the last Story check).
    emitPlan: (change) => {
      broadcast('guided:planChanged', change)
      phone.emit('guided:planChanged', change, change.folder)
    },
    // S3: every scene-folder write runs inside the novel store's chain, on a scene that is in the outline.
    withScene: (folder, sceneId, fn) => novel.withScene(folder, sceneId, fn)
  })
  // 0.61.0: the last Planning and Writing model pair (settings.guidedModels), the last pair USED (every guided job notes its pair) and the start of every new guided story.
  const lastGuidedModels = new LastGuidedModels(
    { get: () => settings.get().guidedModels, set: async (guidedModels) => void (await settings.update({ guidedModels })) },
    (id) => catalog.get(id) !== undefined
  )
  const guidedRuns = new GuidedRuns({
    lastModels: lastGuidedModels,
    store: storeAdapter(novel),
    chat: chatAdapter(chat, chatTap),
    // The window's own jobs run as the window; a phone's calls are wrapped in asPhone below (cloud-model rule).
    models: modelsAdapter(catalog, instances, { cloudAllowed: (id) => cloud.allowedForApps(id) }),
    gate: modelGate,
    busyReason,
    holds: (owner, folder) => novel.ownersOf(folder).includes(owner),
    emit: (job) => {
      broadcast('guided:job', job)
      phone.emit('guided:job', job, job.folder)
    },
    // S2 planning jobs: their own event, so an S1 listener of guided:job never gets one.
    guided: guidedStore,
    emitPlan: (job) => {
      broadcast('guided:planJob', job)
      phone.emit('guided:planJob', job, job.folder)
    }
  })
  const guidedTable = guidedHandlers({
    novel,
    store: guidedStore,
    runs: guidedRuns,
    lastModels: lastGuidedModels,
    emitScene: (change) => {
      broadcast('guided:sceneChanged', change)
      phone.emit('guided:sceneChanged', change, change.folder)
    },
    sceneFileHook: (fn) => {
      guidedSceneFile = fn
    },
    // 0.56.0 (guided-writing-design.md 12.8): guided writing records for training data while Recording is on.
    recordLines: { record: (folder, line) => novel.record(folder, line), appVersion: () => app.getVersion() },
    // S3 phase 2: the scene jobs (questions, plan, draft, change, continuity) on the same gate as every other job.
    sceneJobs: {
      // A job holds its project open (owner job:<id>) for its whole run, as GuidedRuns' jobs do.
      novel: {
        hold: async (folder, owner) => void (await novel.openProject(folder, owner)),
        release: (folder, owner) => novel.closeProject(folder, owner),
        statePatch: (folder, ops, guard) => novel.statePatch(folder, ops, guard),
        createGuidedEntry: (folder, req, guard) => novel.createGuidedEntry(folder, req, guard),
        deleteEntry: (folder, entryId, guard) => novel.deleteEntry(folder, entryId, guard),
        settleGuidedEntryUndo: (folder, entryId, trashId, afterHash, name) => novel.settleGuidedEntryUndo(folder, entryId, trashId, afterHash, name)
      },
      chat: chatAdapter(chat, chatTap),
      models: modelsAdapter(catalog, instances, { cloudAllowed: (id) => cloud.allowedForApps(id) }),
      gate: modelGate,
      busy: sceneBusy,
      busyReason,
      holds: (owner, folder) => novel.ownersOf(folder).includes(owner),
      modeDefaults: (id) => settings.modeDefaults(id),
      emit: (job) => {
        broadcast('guided:sceneJob', job)
        phone.emit('guided:sceneJob', job, job.folder)
      }
    }
  })
  for (const channel of Object.keys(guidedTable) as (keyof typeof guidedTable)[]) {
    handle(channel, ((...args: unknown[]) => guidedTable[channel](WINDOW_OWNER, ...args)) as never)
  }
  // Every guided channel's folder is checked in the phone dispatcher (phone/registry.ts); abort and dismiss check the
  // job's folder in GuidedRuns.
  for (const channel of PHONE_GUIDED_CHANNELS) {
    phone.handlers.register(channel, ((owner: string, ...args: unknown[]) => asPhone(() => runAs(owner, () => guidedTable[channel](owner, ...args)))) as never)
  }
  void phone.access.start()

  handle('presets:list', () => settings.listPresets())
  handle('presets:save', (p) => settings.savePreset(p))
  handle('presets:delete', (id) => settings.deletePreset(id))

  // HTML and SVG previews, each in a separate process (preview/child.ts). Not for the phone or the API.
  const preview = new PreviewHost({
    mainWindow: () => (mainWindow && !mainWindow.isDestroyed() ? mainWindow.webContents.id : null),
    tell: (id, news) => broadcast('preview:news', { id, news }),
    exe: process.execPath,
    appPath: process.defaultApp ? app.getAppPath() : undefined,
    tempDir: app.getPath('temp')
  })
  handleFrom('preview:open', (sender, id, page) => preview.open(sender, id, page))
  void preview.cleanLeftovers()

  // ---- Lifecycle ----
  /** Answered once per quit: rentals keep costing money after the app is gone. False = do not quit. */
  let rentalsSettled = false
  let asking: Promise<boolean> | null = null
  const settleRentals = (): Promise<boolean> => {
    if (rentalsSettled) return Promise.resolve(true)
    asking ??= (async () => {
      const q = quitQuestion(remote.rentals.quitSummary())
      if (!q) return true
      const opts = {
        type: 'warning' as const,
        title: 'RulZ LLM Suite',
        message: q.message,
        detail: q.detail,
        buttons: q.buttons,
        defaultId: q.actions.indexOf('cancel'),
        cancelId: q.actions.indexOf('cancel'),
        noLink: true
      }
      const { response } = mainWindow && !mainWindow.isDestroyed() ? await dialog.showMessageBox(mainWindow, opts) : await dialog.showMessageBox(opts)
      const choice = q.actions[response]
      if (choice !== 'quit' && choice !== 'stop') return false
      // The user is quitting: a run that ends because its rental is stopped below is not announced as failed.
      quitting = true
      if (choice === 'quit') return true
      const errors = await remote.rentals.stopAllForQuit()
      if (!errors.length) return true
      const again = await dialog.showMessageBox({ type: 'error', title: 'RulZ LLM Suite', message: 'Not every rental was stopped.', detail: errors.join('\n'), buttons: ['Quit anyway', 'Cancel'], defaultId: 1, cancelId: 1, noLink: true })
      return again.response === 0
    })()
      .then((ok) => {
        rentalsSettled = ok
        // Cancelled: the app goes on, and closing to the tray has to work again.
        if (!ok) quitting = false
        return ok
      })
      .finally(() => {
        asking = null
      })
    return asking
  }
  let windowFlushed = false
  let flushAsking: Promise<boolean> | null = null
  /** Lets the window save what is only in it. False = something could not be saved and the user chose not to close over it. */
  const settleWindow = (): Promise<boolean> => {
    flushAsking ??= (async () => {
      const failed = await closeFlush.run()
      // Windows is shutting down: nobody can answer, and a question would only hold it up.
      if (failed.length && !sessionEnding) {
        const opts = { type: 'warning' as const, title: 'RulZ LLM Suite', noLink: true, ...unsavedQuestion(failed) }
        const { response } = mainWindow && !mainWindow.isDestroyed() ? await dialog.showMessageBox(mainWindow, opts) : await dialog.showMessageBox(opts)
        if (response !== 0) {
          // The app goes on: closing to the tray works again, and the next quit asks about the rentals again.
          quitting = false
          rentalsSettled = false
          return false
        }
      }
      windowFlushed = true
      return true
    })().finally(() => {
      flushAsking = null
    })
    return flushAsking
  }
  const rentalsRunning = (): boolean => !rentalsSettled && !sessionEnding && quitQuestion(remote.rentals.quitSummary()) !== null
  let sessionEnding = false
  let poolDisposed = false
  let discoverDisposed = false
  let modelsClosed = false
  mainWindow = createWindow(settings.get().theme)
  // The page asks for the chats once it has loaded. Meanwhile there is time to look at the file of each one.
  void conversations.list().catch(() => undefined)
  mainWindow.on('minimize', () => {
    if (!settings.get().minimizeToTray) return
    ensureTray()
    mainWindow?.hide()
  })
  mainWindow.on('close', (e) => {
    if (!quitting && settings.get().closeToTray) {
      e.preventDefault()
      ensureTray()
      mainWindow?.hide()
      return
    }
    if (rentalsRunning()) {
      e.preventDefault()
      void settleRentals().then((ok) => {
        if (ok) mainWindow?.close()
      })
      return
    }
    // Really closing: let the window save its chats and its open text first, then close for real.
    if (windowFlushed) return
    e.preventDefault()
    void settleWindow().then((ok) => {
      if (ok && mainWindow && !mainWindow.isDestroyed()) mainWindow.close()
    })
  })
  // Windows logoff/shutdown must not be blocked by close-to-tray. The system gives little time, so the
  // window is asked to flush at once and waits at most a second. The real backstop is the journal:
  // the Writing page writes every dirty buffer through novel:journal about 300 ms after each edit, so at
  // most that much typing can be missing after a forced shutdown, and it is offered back on the next open.
  mainWindow.on('session-end', () => {
    quitting = true
    sessionEnding = true
    closeFlush.timeoutMs = 1000
    void closeFlush.run()
    void datasets.flush()
  })
  mainWindow.on('show', destroyTray)
  mainWindow.on('hide', () => preview.close())
  mainWindow.on('closed', () => preview.close())
  mainWindow.on('focus', () => hardware.poke())
  hardware.start()
  void remote.load().catch((err) => console.error('Could not read the vast.ai state:', remote.scrub(err)))
  // The OpenRouter models are known once its files are read, maybe after the window asked for the list.
  void cloud.load().then(() => broadcast('models:changed', modelsForWindow())).catch((err) => console.error('Could not read the OpenRouter state:', cloud.scrub(err)))
  // Document folders are brought up to date once the embedding model is known.
  void library.scan().then(() => rag.catchUp())
  void engine.getInfo().then((info) => { calibrationBuild = info.version })
  if (settings.get().apiServer.autoStart) apiServer.start().catch(() => undefined)

  // A second copy started with RULZ_BACKGROUND (an agent testing the app) must not bring the window to the front.
  app.on('second-instance', (_e, _argv, _cwd, data) => {
    if (!sentInBackground(data)) showMainWindow()
  })
  app.on('window-all-closed', () => app.quit())
  app.on('before-quit', (e) => {
    quitting = true
    if (rentalsRunning()) {
      e.preventDefault()
      void settleRentals().then((ok) => {
        if (ok) app.quit()
      })
      return
    }
    // app.quit() fires this before the window's close event. Hold the quit until the window has saved its chats and its
    // text, then quit again; the last pass tears everything down. Before the steps below: they cannot be undone, and the
    // user can still cancel here.
    if (!windowFlushed && mainWindow && !mainWindow.isDestroyed()) {
      e.preventDefault()
      void settleWindow().then((ok) => {
        if (ok) app.quit()
      })
      return
    }
    // Finished dataset items that wait for the next save (bounded, like the batch run below).
    if (datasets.unsaved) {
      e.preventDefault()
      void Promise.race([datasets.flush(), new Promise((r) => setTimeout(r, 5000))]).finally(() => app.quit())
      return
    }
    // The batch run notes which tasks it did not finish.
    if (pool.busy && !poolDisposed) {
      e.preventDefault()
      // Bounded: a chat or run that cannot be saved must not keep the app from closing.
      const saved = Promise.race([pool.dispose().then(() => pool.whenIdle()), new Promise((r) => setTimeout(r, 8000))])
      void saved.catch(() => undefined).finally(() => {
        poolDisposed = true
        app.quit()
      })
      return
    }
    // Running downloads are paused and the list saved before the app goes (bounded, like the batch run above).
    if (!discoverDisposed) {
      e.preventDefault()
      void Promise.race([discover.dispose(), new Promise((r) => setTimeout(r, 5000))])
        .catch(() => undefined)
        .finally(() => {
          discoverDisposed = true
          app.quit()
        })
      return
    }
    // Fast resume: models on this PC with long chats are closed normally, so llama-server saves them (bounded). Not at a
    // Windows logoff, which gives too little time.
    if (!modelsClosed && !sessionEnding) {
      e.preventDefault()
      // A benchmark ends here: with loads refused from now on, the rest of its queue would be saved as failed runs.
      void bench.stop()
      void instances
        .closeForQuit()
        .catch(() => undefined)
        .finally(() => {
          modelsClosed = true
          app.quit()
        })
      return
    }
    destroyTray()
    preview.dispose()
    novel.dispose()
    void phone.access.dispose()
    hardware.stop()
    library.dispose()
    // The benchmark first: it sets its stop flag and starts unloading before the servers are killed.
    void bench.stop()
    // Requests to OpenRouter that are running are aborted (their reservations are settled at the next start).
    cloud.dispose()
    instances.killAllSync()
    // A running LoRA conversion or set generation would otherwise outlive the app and leave its partial output behind.
    converter.disposeSync()
    quantizer.disposeSync()
    rag.dispose()
    embedder.dispose(true)
    voice.dispose()
    basaltPlanner.disposeSync()
    basalt.disposeSync()
    // A running llama.cpp build (cmake and MSBuild) would otherwise outlive the app.
    updater.disposeSync()
    setGenerator.disposeSync()
    remote.rentals.dispose()
    pythonSpare.dispose()
    void mcp.dispose()
    void apiServer.stop()
  })
}

if (isPrimaryInstance) {
  main().catch((err) => {
    // Without this no window ever appears while the process keeps the single-instance lock.
    dialog.showErrorBox('RulZ LLM Suite could not start', err instanceof Error ? err.message : String(err))
    app.exit(1)
  })
}
