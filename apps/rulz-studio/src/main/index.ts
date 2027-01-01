import './useDataFolder'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { spawn } from 'node:child_process'
import { app, BrowserWindow, dialog, ipcMain, Menu, nativeImage, net, nativeTheme, Notification, protocol, safeStorage, screen, shell, Tray } from 'electron'
import type { LibraryItem } from '@shared/types'
import type { InputStore, Scheduler, Library } from './contracts'
import { defaultLibraryFolder } from './dataFolder'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { clipRefFromMediaUrl, createInputStore, inputRefFromMediaUrl } from './inputs'
import { createLibrary } from './library'
import { createDatasetExport } from './library/exportDataset'
import { isVideoPath, videoResponse } from './media'
import { createRecipes } from './recipes'
import { createScheduler } from './scheduler'
import { queueNote } from './queueNote'
import { postJobNote } from './rulzEvents'
import { createSendHandlers, SendReceiver, sendDir } from './rulzSendto'
import { createTestService, type TestServiceImpl } from './tests'
import { libraryForTests } from './tests/library'
import { createFileSize } from './integrations/wslFiles'
import { createHandoff } from './integrations/handoff'
import { createLoraCatalog } from './integrations/loras'
import { modelLibraryIndexPath } from './integrations/modelLibrary'
import { createHandlers, forWindow, registerIpc } from './ipc'
import { createModelService } from './models'
import { createModelsCheck } from './modelsCheck'
import { loadManifest, type Manifest } from './rental/manifest'
import { createUpscalerClient } from './clipUpscale/client'
import { findUpscaler } from './clipUpscale/find'
import { createClipUpscaleHandlers } from './clipUpscale/handlers'
import { createClipUpscaleService, type ClipUpscaleService } from './clipUpscale/service'
import { createLikenessHandlers } from './likeness/handlers'
import { createPresetHandlers } from './presets/handlers'
import { createFormStore } from './workflows/forms'
import { createWorkflowHandlers } from './workflows/handlers'
import { createWorkflowRunner } from './workflows/runner'
import { createWorkflowService } from './workflows/service'
import { createSnapshotStore } from './workflows/store'
import { createLooksStore, createWildcardStore } from './presets/store'
import { createLikenessService, type LikenessService } from './likeness/service'
import type { ChildLike } from './likeness/runner'
import { createPromptHelper } from './promptHelper'
import { createJobsFeed } from '@shared/jobsFeed'
import type { RentalApi } from '@shared/rental'
import { createLocalLoras } from './localLoras'
import type { RentalService } from './rental/contract'
import { createRentalHandlers } from './rental/handlers'
import { createNotificationHandlers, createPageOpener, createRentalNotifier, createToaster } from './rental/notify'
import { askBeforeQuit } from './rental/quit'
import { startRental } from './rental/start'
import { createServerRegistry, detectWsl, forgetGoneRental } from './servers'
import { loadSettings } from './settings'
import { makeThumbnail } from './thumbnails'
import { PhoneAccess } from './phone/access'
import { createStudioPhoneHost, type StudioPhoneHost } from './phone/host'
import { onSessionEnd, phoneWindowHandlers, shouldHideOnClose } from './phone/window'
import { indexHtmlPath, isAllowedExternal, isTrustedSender, isTrustedUrl, mediaCorsOrigin, type SenderEventLike, type TrustedPage } from './trust'

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

// Must be registered before the app is ready.
protocol.registerSchemesAsPrivileged([
  { scheme: 'studio-media', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, corsEnabled: true } }
])

// Windows shows notifications only for an app that says who it is: the appId of electron-builder.yml, which the
// installer's shortcut carries too.
if (process.platform === 'win32') app.setAppUserModelId('com.rulz.studio')

const primary = app.requestSingleInstanceLock(backgroundLockData())
if (!primary) app.quit()

let mainWindow: BrowserWindow | null = null
let scheduler: Scheduler | undefined
let library: Library | undefined
let quitting = false
let serverUrls: () => string[] = () => []
let inputStore: { whenCopied(): Promise<void> } | undefined
let phoneHost: StudioPhoneHost | undefined
let phoneAccess: PhoneAccess | undefined
/** Likeness scores of LoRA tests (RulZ AI Trainer's scoring command on the CPU). */
let likeness: LikenessService | undefined
/** Finished clips made bigger by RulZ Video Upscaler. */
let clipUpscale: ClipUpscaleService | undefined
/** The rented vast.ai card; undefined when its shipped model list could not be read. */
let rental: RentalService | undefined
/** "Send to": looks in this app's inbox of the launcher for a LoRA that another RulZ app handed over. */
let sendReceiver: SendReceiver | undefined
/** A page a notification was clicked for; it is held until the window's page listens. */
const pageOpener = createPageOpener((page) => send('openPage', page))
/** Whether phone access is on (closing the window then hides it to the tray), and the one-time tray note. */
let phoneSettings: { phoneEnabled(): boolean; noteShown(): boolean; setNoteShown(): void } | undefined
let tray: Tray | null = null
/** Windows is logging off or shutting down: the window must really close. */
let sessionEnding = false

function appIcon(): string {
  return app.isPackaged ? join(process.resourcesPath, 'icon.ico') : join(app.getAppPath(), 'build', 'icon.png')
}

function showMainWindow(): void {
  if (!mainWindow) return
  mainWindow.show()
  if (mainWindow.isMinimized()) mainWindow.restore()
  mainWindow.focus()
}

/** The tray icon only exists while the window is hidden to it. */
function ensureTray(): void {
  if (tray) return
  tray = new Tray(appIcon())
  tray.setToolTip('RulZ Render')
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: 'Open RulZ Render', click: showMainWindow },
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

/** Said once ever, the first time closing the window hides it. */
function trayNote(): void {
  if (!phoneSettings || phoneSettings.noteShown()) return
  phoneSettings.setNoteShown()
  const content = 'RulZ Render keeps running in the tray so your phone can reach it. Quit it from the tray icon.'
  try {
    if (process.platform === 'win32' && tray) tray.displayBalloon({ title: 'RulZ Render', content, iconType: 'info' })
    else if (Notification.isSupported()) new Notification({ title: 'RulZ Render', body: content }).show()
  } catch {
    /* a note is not worth failing over */
  }
}

const trustedPage = (): TrustedPage => ({
  devUrl: isDev ? process.env.ELECTRON_RENDERER_URL : undefined,
  indexHtml: indexHtmlPath(__dirname)
})

/** Opens a web address in the browser if it is a configured server page or a RulZ GitHub page. */
function openAllowed(url: string): void {
  if (isAllowedExternal(url, serverUrls())) void shell.openExternal(url)
}

/** Sends an event to the main window if there is one. */
function send(name: string, payload: unknown): void {
  const wc = mainWindow?.webContents
  if (!wc || wc.isDestroyed()) return
  try {
    wc.send(`studio:event.${name}`, payload)
  } catch {
    /* the page is closing */
  }
}

// ---- window bounds -------------------------------------------------------------------------------------------------------
interface Bounds { x?: number; y?: number; width: number; height: number; maximized?: boolean }

function readBounds(file: string): Bounds {
  const fallback: Bounds = { width: 1360, height: 880 }
  try {
    const b = JSON.parse(readFileSync(file, 'utf8')) as Bounds
    if (!Number.isFinite(b.width) || !Number.isFinite(b.height) || b.width < 400 || b.height < 300) return fallback
    if (Number.isFinite(b.x) && Number.isFinite(b.y)) {
      const visible = screen.getAllDisplays().some((d) => {
        const a = d.workArea
        return b.x! < a.x + a.width - 50 && b.x! + b.width > a.x + 50 && b.y! >= a.y - 10 && b.y! < a.y + a.height - 50
      })
      if (!visible) return { width: b.width, height: b.height, maximized: b.maximized }
    }
    return b
  } catch {
    return fallback
  }
}

function createWindow(theme: 'dark' | 'light'): void {
  const boundsFile = join(app.getPath('userData'), 'window.json')
  const b = readBounds(boundsFile)
  const win = new BrowserWindow({
    x: b.x,
    y: b.y,
    width: b.width,
    height: b.height,
    minWidth: 960,
    minHeight: 620,
    show: false,
    title: 'RulZ Render',
    backgroundColor: theme === 'dark' ? '#050505' : '#ffffff',
    autoHideMenuBar: true,
    icon: appIcon(),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })
  mainWindow = win
  pageOpener.loading()
  win.webContents.on('did-start-navigation', (_e, _url, inPlace, mainFrame) => {
    if (mainFrame && !inPlace) pageOpener.loading()
  })
  if (b.maximized) win.maximize()
  win.setMenuBarVisibility(false)
  // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
  win.once('ready-to-show', () => (isBackgroundMode() ? win.minimize() : win.show()))
  const saveBounds = (): void => {
    if (win.isDestroyed() || win.isMinimized()) return
    const n = win.getNormalBounds()
    try {
      writeFileSync(boundsFile, JSON.stringify({ ...n, maximized: win.isMaximized() }), 'utf8')
    } catch {
      /* not worth a message */
    }
  }
  win.on('close', saveBounds)
  // Phone access on: closing hides the window to the tray, so renders go on and phones stay connected.
  win.on('close', (e) => {
    if (!shouldHideOnClose({ quitting, sessionEnding, phoneEnabled: phoneSettings?.phoneEnabled() ?? false })) return
    // no tray icon (its file is missing): close as usual rather than hide the window where nobody can reach it
    try {
      ensureTray()
    } catch (err) {
      console.error('RulZ Render: no tray icon, so the window closes:', err)
      return
    }
    e.preventDefault()
    win.hide()
    trayNote()
  })
  // A rental that runs costs money: the question comes while the window is still there, so Cancel can keep it.
  win.on('close', (e) => {
    if (e.defaultPrevented || quitting || sessionEnding || !rental?.quitInfo()) return
    e.preventDefault()
    app.quit()
  })
  win.on('show', destroyTray)
  // Windows logoff or shutdown: never held up by the tray, and the queue is saved even when the window is hidden.
  win.on('session-end', () => {
    onSessionEnd({
      markEnding: () => (sessionEnding = true),
      stopScheduler: () => void scheduler?.stop().catch(() => undefined),
      quit: () => app.quit()
    })
  })
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null
  })
  win.webContents.setWindowOpenHandler(({ url }) => {
    openAllowed(url)
    return { action: 'deny' }
  })
  win.webContents.on('will-navigate', (e, url) => {
    if (!isTrustedUrl(url, trustedPage())) e.preventDefault()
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
  // the page reads ?theme= for its first paint (index.html starts dark), so a light theme does not flash dark
  if (isDev) {
    const u = new URL(process.env.ELECTRON_RENDERER_URL!)
    u.searchParams.set('theme', theme)
    void win.loadURL(u.toString())
  } else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { theme } })
}

// ---- studio-media:// -----------------------------------------------------------------------------------------------------
/** Answers with a local file; the app's own page (and no other) may read it, because the Test page and the edit
 *  tools draw these pictures onto a canvas and export it. */
async function serveFile(path: string, request: Request, contentType?: string): Promise<Response> {
  // a video needs byte ranges (206) to play and seek: answered here, not by the file protocol
  const res = isVideoPath(path) ? await videoResponse(path, request.headers.get('Range')) : await net.fetch(pathToFileURL(path).toString())
  const headers = new Headers(res.headers)
  if (contentType) headers.set('Content-Type', contentType)
  headers.delete('Access-Control-Allow-Origin')
  const allow = mediaCorsOrigin(request.headers.get('Origin'), trustedPage())
  if (allow) headers.set('Access-Control-Allow-Origin', allow)
  headers.append('Vary', 'Origin')
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers })
}

/** 'studio-media://item/<id>' with an optional '?thumb=1', 'studio-media://input/<sha256>' and 'studio-media://clip/<sha256>'; everything else is a 404. */
function registerMediaScheme(lib: Library, inputs: InputStore): void {
  protocol.handle('studio-media', async (request) => {
    const notFound = (): Response => new Response('Not found', { status: 404 })
    try {
      const u = new URL(request.url)
      if (u.hostname === 'input') {
        const ref = inputRefFromMediaUrl(u)
        const path = ref ? inputs.path(ref) : null
        return path ? await serveFile(path, request, 'image/png') : notFound()
      }
      if (u.hostname === 'clip') {
        // a stored clip: an .mp4 with byte ranges, like a library video
        const ref = clipRefFromMediaUrl(u)
        const path = ref ? inputs.path(ref) : null
        return path ? await serveFile(path, request, 'video/mp4') : notFound()
      }
      if (u.hostname !== 'item' || u.username || u.password || u.port || u.hash) return notFound()
      const rest = u.pathname.replace(/^\//, '')
      const itemId = decodeURIComponent(rest)
      if (!/^[A-Za-z0-9._-]{1,120}$/.test(itemId)) return notFound()
      const params = [...u.searchParams.entries()]
      const thumb = params.length === 1 && params[0][0] === 'thumb' && params[0][1] === '1'
      if (params.length > 0 && !thumb) return notFound()
      const path = thumb ? await lib.thumbnailPath(itemId) : lib.filePath(itemId)
      if (!path || !existsSync(path)) return notFound()
      return await serveFile(path, request)
    } catch {
      return notFound()
    }
  })
}

// ---- start ---------------------------------------------------------------------------------------------------------------
async function main(): Promise<void> {
  await app.whenReady()
  const userData = app.getPath('userData')
  const appData = app.getPath('appData')
  const settings = loadSettings(join(userData, 'settings.json'), { defaultLibraryDir: defaultLibraryFolder(app.getPath('pictures'), existsSync) })
  nativeTheme.themeSource = settings.get().theme

  const noServers = process.env.STUDIO_NO_SERVERS === '1'
  const rentalsDir = app.isPackaged ? join(process.resourcesPath, 'rentals') : join(app.getAppPath(), 'rentals')
  const recipesDir = app.isPackaged ? join(process.resourcesPath, 'recipes') : join(app.getAppPath(), 'recipes')
  const recipes = createRecipes(recipesDir)
  try {
    rental = startRental({
      userDataDir: userData,
      rentalsDir,
      safeStorage,
      recipes: () => recipes.list()
    })
  } catch (e) {
    // Everything else works without it.
    console.error('RulZ Render: renting is not available:', e instanceof Error ? e.message : e)
  }
  const rented = rental
  // WSL's defaults are looked up lazily, once, when a launcher profile needs them: a PC with no such profile never starts
  // wsl.exe, and a profile added later is met at the next re-read of the launcher's list.
  const servers = createServerRegistry({
    appData,
    settings,
    noServers,
    rental: () => rented?.server(),
    detectWsl: () => detectWsl(),
    onWsl: () => {
      try {
        models.forgetLoras()
      } catch {
        /* the model service is not made yet: it has no lists to forget */
      }
      void scheduler?.refresh().catch(() => undefined)
    }
  })
  serverUrls = () => servers.list().map((c) => c.url)
  if (settings.firstStart) servers.seedDefaults()

  library = createLibrary({
    appDataDir: userData,
    getSettings: settings.get,
    trash: (p) => shell.trashItem(p),
    makeThumbnail,
    recipeInfo: (recipeId) => {
      const r = recipes.get(recipeId)
      return r ? { family: r.family, label: r.label } : undefined
    }
  })
  const lib = library
  const loras = createLoraCatalog({ appDataDir: userData, modelLibraryIndexPath: modelLibraryIndexPath(appData) })
  const localLoras = createLocalLoras({ servers: () => servers.list(), modelLibraryIndexPath: modelLibraryIndexPath(appData) })
  const handoff = createHandoff({
    library: lib,
    libraryDir: () => settings.get().libraryDir,
    openPath: (p) => shell.openPath(p),
    openExternal: async (url) => {
      if (isAllowedExternal(url, serverUrls())) await shell.openExternal(url)
    },
    showItemInFolder: (p) => shell.showItemInFolder(p),
    spawn: (cmd, args, opts) => spawn(cmd, args, opts),
    appData,
    localAppData: process.env.LOCALAPPDATA
  })

  const inputs = createInputStore({
    appDataDir: userData,
    getSettings: settings.get,
    decodeImage: (bytes) => {
      const img = nativeImage.createFromBuffer(Buffer.from(bytes))
      if (img.isEmpty()) return null
      const { width, height } = img.getSize()
      return width > 0 && height > 0 ? { width, height } : null
    },
    toPng: (bytes) => {
      const img = nativeImage.createFromBuffer(Buffer.from(bytes))
      return img.isEmpty() ? null : new Uint8Array(img.toPNG())
    }
  })

  let tests: TestServiceImpl | undefined
  inputStore = inputs
  // the snapshots live beside the library, so a moved or shared library keeps what its pictures were made with
  const snapshots = createSnapshotStore({ libraryDir: () => settings.get().libraryDir })
  const jobsFeed = createJobsFeed()
  const sched = createScheduler({
    workflows: createWorkflowRunner(snapshots),
    appDataDir: userData,
    servers: () => servers.handles(),
    recipes,
    library: lib,
    inputs,
    loraInfo: (file) => loras.get(file),
    getSettings: settings.get,
    fileSize: createFileSize(),
    rental: rented,
    readLoras: (serverId) => models.loras(serverId),
    hasTest: (testId) => tests?.list().some((t) => t.run.id === testId) ?? true,
    onJobs: (jobs) => {
      const change = jobsFeed(jobs)
      if (change) send('jobs', change)
      phoneHost?.jobsChanged(jobs)
      tests?.refresh()
    },
    onPreview: (frame) => send('preview', frame),
    // a note for the launcher when the queue runs empty; none in the no-servers (screenshot) mode
    onQueueDone: noServers
      ? undefined
      : (r) => {
          const note = queueNote(r)
          if (note) postJobNote(note)
        },
    onServers: (status) => {
      send('servers', status)
      phoneHost?.serversChanged(status)
    },
    onLibraryAdded: (items) => {
      send('libraryAdded', items.map(forWindow))
      phoneHost?.libraryAdded(items)
      tests?.libraryChanged(
        items.map((i) => i.testId).filter((t): t is string => !!t),
        items.map((i) => i.jobId)
      )
      clipUpscale?.libraryAdded(items)
    }
  })
  scheduler = sched

  /** A new item that is not the result of a job: a test's grid, an upscaled clip. */
  const tellAdded = (items: LibraryItem[]): void => {
    send('libraryAdded', items.map(forWindow))
    phoneHost?.libraryAdded(items)
  }

  const upscales = createClipUpscaleService({
    appDataDir: userData,
    find: () => findUpscaler({ appData, localAppData: process.env.LOCALAPPDATA, env: process.env, packaged: app.isPackaged }),
    connect: (upscaler) => createUpscalerClient({ upscaler, env: process.env }),
    scheduler: sched,
    library: lib,
    recipeTask: (recipeId) => recipes.get(recipeId)?.task,
    settings,
    onList: (list) => send('clipUpscales', list),
    onAdded: tellAdded
  })
  clipUpscale = upscales

  const models = createModelService({
    handles: () => servers.handles(),
    recipes,
    loras,
    rental: rented,
    localLoras,
    isOnline: (id) => sched.status().some((s) => s.id === id && s.online)
  })

  // The likeness service and the test service need each other: this one is made first and reaches the tests lazily.
  const likenessService = createLikenessService({
    appDataDir: userData,
    appData,
    packaged: app.isPackaged,
    env: process.env,
    spawn: (command, args, opts) => spawn(command, args, opts) as unknown as ChildLike,
    killTree:
      process.platform === 'win32'
        ? (pid, failed) => {
            const exe = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'taskkill.exe')
            const k = spawn(exe, ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
            k.on('error', failed)
            k.on('exit', (code) => {
              if (code !== 0) failed()
            })
          }
        : undefined,
    timers: { set: (fn, ms) => setTimeout(fn, ms), clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) },
    listTests: () => tests?.list() ?? [],
    filePath: (itemId) => lib.filePath(itemId),
    // the wrapped trash below, so the test service hears about the picture that went
    trash: (ids) => ipcLibrary.trash(ids),
    pick: async (kind) => {
      const opts =
        kind === 'folder'
          ? { title: 'Choose a folder of photos', properties: ['openDirectory' as const] }
          : {
              title: 'Choose photos',
              properties: ['openFile' as const, 'multiSelections' as const],
              filters: [{ name: 'Pictures (PNG, JPEG, WebP)', extensions: ['png', 'jpg', 'jpeg', 'webp'] }]
            }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled ? [] : r.filePaths
    },
    onRecords: (records) => send('likeness', records),
    refresh: () => tests?.refresh()
  })
  likeness = likenessService

  tests = createTestService({
    appDataDir: userData,
    recipes,
    scheduler: sched,
    library: lib,
    loras: (serverId, fresh) => {
      if (fresh) models.forgetLoras()
      return models.loras(serverId)
    },
    holdGrid: (testId) => likenessService.holdGrid(testId),
    onTests: (list) => {
      send('tests', list)
      likenessService.testsChanged(list)
    },
    onLibraryAdded: tellAdded
  })
  const testService = tests
  const ipcLibrary = libraryForTests(lib, testService)

  // RulZ Render's list of downloadable model files, read once when the Models check first needs it
  let fileList: Manifest | undefined | null = null
  const modelsCheck = createModelsCheck({
    handles: () => servers.handles(),
    recipes,
    isOnline: (id) => sched.status().some((s) => s.id === id && s.online),
    manifest: () => {
      if (fileList === null) {
        try {
          fileList = loadManifest(rentalsDir)
        } catch {
          fileList = undefined // the check still works: every missing file is then "not known"
        }
      }
      return fileList
    },
    openPath: (p) => shell.openPath(p)
  })

  const datasets = createDatasetExport({
    getItem: (id) => lib.get(id),
    recipeTask: (recipeId) => recipes.get(recipeId)?.task,
    libraryDir: () => settings.get().libraryDir,
    chooseDirectory: async () => {
      const opts = { title: 'Choose the folder for the training pictures', properties: ['openDirectory' as const, 'createDirectory' as const] }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled || r.filePaths.length === 0 ? null : r.filePaths[0]
    },
    openPath: (p) => shell.openPath(p)
  })

  const handlers = createHandlers({
    datasets,
    modelsCheck,
    servers,
    scheduler: sched,
    tests: testService,
    likeness: likenessService,
    recipes,
    models,
    loras,
    library: ipcLibrary,
    handoff,
    inputs,
    settings,
    promptHelper: createPromptHelper({ getSettings: () => settings.get().promptHelper }),
    version: app.getVersion(),
    libraryMoved: (from) => snapshots.bringFrom(from),
    chooseDirectory: async () => {
      const opts = { title: 'Choose the picture library folder', properties: ['openDirectory' as const, 'createDirectory' as const] }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled || r.filePaths.length === 0 ? null : r.filePaths[0]
    },
    chooseInputFile: async () => {
      const opts = {
        title: 'Choose a picture',
        properties: ['openFile' as const],
        filters: [{ name: 'Pictures (PNG, JPEG)', extensions: ['png', 'jpg', 'jpeg'] }]
      }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled || r.filePaths.length === 0 ? null : r.filePaths[0]
    },
    openExternal: async (url) => {
      if (isAllowedExternal(url, serverUrls())) await shell.openExternal(url)
    },
    serverUrls,
    revealFile: (p) => shell.showItemInFolder(p),
    // The scheduler reads servers() on every poll; this just makes it look now.
    serversChanged: () => void sched.refresh().catch(() => undefined)
  })
  // Phone access: the phone gets only PHONE_INVOKE channels, answered by these same handlers (src/main/phone/host.ts).
  phoneSettings = {
    phoneEnabled: () => settings.phone().phoneEnabled,
    noteShown: () => settings.phone().trayNoteShown,
    setNoteShown: () => {
      try {
        settings.setPhone({ trayNoteShown: true })
      } catch {
        /* read-only profile: the note may show again */
      }
    }
  }
  let access: PhoneAccess | undefined
  const host = createStudioPhoneHost({
    handlers,
    library: ipcLibrary,
    scheduler: sched,
    servers,
    settings,
    inputs,
    makeThumbnail,
    videoThumb: async (file, size) => {
      if (process.platform !== 'win32' && process.platform !== 'darwin') return null
      const img = await nativeImage.createThumbnailFromPath(file, { width: size, height: size })
      return img.isEmpty() ? null : new Uint8Array(img.toJPEG(85))
    },
    dataDir: userData,
    version: app.getVersion(),
    hasClients: () => (access?.clientCount() ?? 0) > 0
  })
  phoneHost = host
  access = new PhoneAccess({ settings, host, emit: (status) => send('phoneStatus', status) })
  phoneAccess = access
  // Send to (docs/send-to-contract.md): a LoRA handed over through the launcher. Only an installed app listens at the real
  // folder; a development run, the no-servers mode and the tests follow RULZ_SEND_DIR only. Its calls are the window's
  // alone: they are spread into registerIpc below and into nothing the phone host gets.
  const sendTo = (sendReceiver = new SendReceiver({
    folder: sendDir({ env: process.env, platform: process.platform, packaged: app.isPackaged && !noServers }),
    now: () => Date.now(),
    timers: { set: (fn, ms) => setTimeout(fn, ms), clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) },
    onArrived: () => {
      showMainWindow() // also from the tray
      send('sendTo', null)
    }
  }))
  const sendHandlers = createSendHandlers({
    receiver: sendTo,
    freshLoras: async (sid) => {
      models.forgetLoras()
      return models.loras(sid)
    }
  })
  // The likeness calls are the window's alone, like the send-to ones: they are spread into registerIpc and nothing else.
  const likenessHandlers = createLikenessHandlers(likenessService)
  const clipUpscaleHandlers = createClipUpscaleHandlers(upscales)
  // Looks and wildcard lists are the window's alone too: spread into registerIpc and into nothing the phone host gets.
  const presetHandlers = createPresetHandlers({ looks: createLooksStore(userData), wildcards: createWildcardStore(userData) })
  // Workflow forms are the window's alone as well: the phone can neither open nor run one.
  const workflowHandlers = createWorkflowHandlers(
    createWorkflowService({
      servers: () => servers.handles(),
      isOnline: (id) => sched.status().some((s) => s.id === id && s.online),
      store: snapshots,
      forms: createFormStore(userData),
      inputs,
      submit: (req) => sched.submitWorkflow(req)
    })
  )
  // The rental spends money and knows the keys: the window's alone as well.
  const noRental = new Proxy({} as RentalApi, {
    get: () => () => Promise.reject(new Error('Renting is not available: a file of RulZ Render is missing or damaged. Install the app again.'))
  })
  const rentalHandlers = createRentalHandlers(rented ?? noRental)
  // The page subscribes to the events before it loads anything, so this call says that it can hear 'openPage'.
  const rentalState = rentalHandlers['rental.state']
  rentalHandlers['rental.state'] = (...args) => {
    pageOpener.ready()
    return rentalState(...args)
  }
  const toaster = createToaster({
    supported: () => Notification.isSupported(),
    create: (options) => new Notification(options),
    onClick: () => {
      showMainWindow()
      pageOpener.open('rental')
    }
  })
  const notifier = createRentalNotifier({
    userDataDir: userData,
    enabled: () => settings.notifications().rental,
    show: (note) => toaster.show(note)
  })
  const notificationHandlers = createNotificationHandlers(settings, toaster)
  // The window's own read of the job list restarts its notices. The phone calls `handlers`, and its notices are its own.
  const windowQueue = {
    'queue.list': () => {
      jobsFeed.restart()
      return handlers['queue.list']()
    }
  }
  registerIpc(ipcMain, { ...handlers, ...windowQueue, ...phoneWindowHandlers(access), ...sendHandlers, ...likenessHandlers, ...clipUpscaleHandlers, ...presetHandlers, ...workflowHandlers, ...rentalHandlers, ...notificationHandlers }, (e) =>
    !!mainWindow && isTrustedSender(e as SenderEventLike, mainWindow.webContents.mainFrame, trustedPage())
  )
  registerMediaScheme(lib, inputs)

  createWindow(settings.get().theme)
  // Once the page is loaded the launcher can hand something over; a second load (a reload) changes nothing.
  mainWindow?.webContents.once('did-finish-load', () => sendTo.start())
  let rentedServer = ''
  rented?.onState((state) => {
    const now = rented.server()
    const key = now ? `${now.id} ${now.url} ${state.rental?.connected ?? false}` : ''
    // also without a change of the server: a rental that ends during its setup never was one
    forgetGoneRental(settings, (id) => rented.unavailable(id))
    if (key !== rentedServer) {
      rentedServer = key
      void sched.refresh().catch(() => undefined)
    }
    send('rental', state)
    notifier.state(state)
  })
  // Before the queue: a render that went on in the upscaler keeps the cards of this PC.
  if (!noServers) upscales.start()
  await sched.start()
  // After the queue has its jobs back: the rental asks how many are open before it decides anything.
  if (!noServers) {
    void rented
      ?.begin({ jobs: (id) => sched.rentalJobs(id), localLora: (file) => localLoras.path(file) })
      .then(() => forgetGoneRental(settings, (id) => rented.unavailable(id)))
      .catch((e) => console.error('RulZ Render: the rental could not be read:', e instanceof Error ? e.message : e))
  }
  // the scheduler has its jobs back: records are checked against the tests, unfinished scorings start again
  likenessService.start()
  void access.start().catch((e) => console.error('RulZ Render: phone access could not start:', e instanceof Error ? e.message : e))
}

app.on('second-instance', (_e, _argv, _cwd, data) => {
  // A second copy started with RULZ_BACKGROUND (an agent testing the app) must not bring the window to the front.
  if (sentInBackground(data)) return
  // the window may be hidden in the tray: show() brings it back
  showMainWindow()
})

// Quit waits for the scheduler: it writes jobs.json once and lets a picture that is being filed finish (at most
// ~5 s), so the library is closed only when nothing uses it any more.
let quitReady = false
/** The question about a running rental is on screen. */
let askingToQuit = false
app.on('before-quit', (event) => {
  if (quitReady) return
  event.preventDefault()
  // A logoff waits for nobody, also not for an open question: the rental holds its own limit.
  if (quitting || (askingToQuit && !sessionEnding)) return
  if (!sessionEnding && rental?.quitInfo()) {
    askingToQuit = true
    void askAboutRental(rental).then((go) => {
      askingToQuit = false
      if (go && !quitting) quitNow()
    })
    return
  }
  quitNow()
})

async function askAboutRental(service: RentalService): Promise<boolean> {
  showMainWindow()
  const show = (o: Electron.MessageBoxOptions): Promise<Electron.MessageBoxReturnValue> =>
    mainWindow ? dialog.showMessageBox(mainWindow, o) : dialog.showMessageBox(o)
  try {
    return await askBeforeQuit(
      service,
      async (q) => (await show({ type: 'warning', title: 'RulZ Render', noLink: true, ...q })).response,
      (sentence) => show({ type: 'error', title: 'RulZ Render', message: 'The rental still runs, so RulZ Render stays open.', detail: sentence, buttons: ['OK'] })
    )
  } catch {
    return false
  }
}

function quitNow(): void {
  quitting = true
  sendReceiver?.stop()
  destroyTray()
  // Phones are disconnected first, so nothing they send lands after the scheduler stopped.
  const phoneStopped = Promise.race([
    Promise.all([phoneAccess?.dispose(), phoneHost?.dispose()]).catch(() => undefined),
    new Promise<void>((r) => setTimeout(r, 3000))
  ])
  // the scoring child is ended with the scheduler; its record stays as it is, so the next start scores again
  const likenessStopped = Promise.race([
    (likeness ? likeness.stop() : Promise.resolve()).catch(() => undefined),
    new Promise<void>((r) => setTimeout(r, 2500))
  ])
  // the upscaler goes on by itself; a clip that is being copied into the library gets a moment to arrive
  const upscaleStopped = Promise.race([
    (clipUpscale ? clipUpscale.stop() : Promise.resolve()).catch(() => undefined),
    new Promise<void>((r) => setTimeout(r, 5000))
  ])
  const stopped = phoneStopped.then(() => Promise.all([scheduler ? scheduler.stop() : Promise.resolve(), likenessStopped, upscaleStopped])).then(() =>
    // an unfinished copy of stored edit pictures is resumed at the next start
    inputStore ? Promise.race([inputStore.whenCopied(), new Promise<void>((r) => setTimeout(r, 5000))]) : undefined
  )
  void stopped
    .catch((e) => console.error('RulZ Render: scheduler stop failed:', e))
    // last: results are fetched through the rental's connection until the scheduler has stopped
    .then(() => rental?.dispose())
    .catch((e) => console.error('RulZ Render: closing the connection to the rental failed:', e))
    .finally(() => {
      try {
        library?.close()
      } finally {
        quitReady = true
        app.quit()
      }
    })
}

app.on('window-all-closed', () => app.quit())

if (primary) {
  main().catch((e) => {
    console.error('RulZ Render could not start:', e)
    dialog.showErrorBox('RulZ Render could not start', e instanceof Error ? e.message : String(e))
    app.quit()
  })
}
