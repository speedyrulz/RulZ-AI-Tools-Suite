import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { app, BaseWindow, BrowserWindow, dialog, globalShortcut, nativeTheme, net, Notification, powerSaveBlocker, protocol, safeStorage, screen, shell } from 'electron'
import { existsSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { cleanAccelerator } from '@shared/accelerator'
import { CATALOG, findApp } from '@shared/catalog'
import {
  cleanLaunchData,
  isSendData,
  isTrayData,
  parseLaunchArg,
  parseSendArg,
  parseTrayArg,
  SEND_FLAG,
  trayStart,
  type LaunchData,
  type SendData,
  type TrayData
} from '@shared/launchRequest'
import type { SendQuestion } from '@shared/sendTo'
import { moneyWarningOn } from '@shared/rentals'
import { SETTINGS_SPEC } from '@shared/settingsSpec'
import { earlyCloseText } from '@shared/running'
import type { ClosedEarly, Settings, ThemeName } from '@shared/types'
import type { UpdateAllSummary } from '@shared/updateAll'
import type { ReopenOutcome } from '@shared/updateReopen'
import { AppManager, FIRST_LOOK_MS } from './apps'
import { backgroundLockData, isBackgroundMode, sentInBackground, showAtStart } from './backgroundMode'
import { checkToken, rateLimitStatus, setFetch, setToken, tokenState } from './github'
import { Flow } from './flow'
import { setUpWorkflows, type Workflows } from './flowWindow'
import { GitHubTokenSettings, GitHubTokenStore } from './githubToken'
import { createKeyStores } from './keys'
import { broadcast, handle } from './ipc'
import { hasUserDataDir, JumpList, jumpListArgsPrefix, jumpListItem, jumpListMode } from './jumpList'
import { JobNews, jobNewsFile, jobNotesFolder } from './jobNews'
import { LaunchRequests } from './launchRequests'
import { Maintenance } from './maintenance'
import { SettingsBackup } from './settingsBackup'
import { settingsPlaces } from './settingsPlaces'
import { latestPhoneApp } from './phoneApp'
import { nvidiaStatus } from './process'
import { QuickBox } from './quickBox'
import { HOTKEY_TAKEN, QuickKey } from './quickKey'
import { Rentals } from './rentals'
import { StillBilled } from './stillBilled'
import { rentalNotes, rentalNotesFile } from './rentalNotes'
import { checkRequirements, installRequirement } from './requirements'
import { checkSelfUpdate, installSelfUpdate, offeredUpdate } from './selfUpdate'
import { sendFolder, SendTo } from './sendTo'
import { knownFolder } from './shortcuts'
import { Store } from './store'
import { BusyWatch } from './busyWatch'
import { askAgain, closeDecision, hotkeyAllowed, LockAnswer, loginItemPlan, quitDecision, quitQuestion, systemMode } from './tray'
import { TrayIcon } from './trayIcon'
import { UsageStore } from './usage'
import { demoRentals, VastApi, type Timers } from './vastApi'
import { machineListPath, readMachines, setIgnored } from './vastMachines'
import { cleanWindowState, createCoverState, pageReloads, quitAfterFlush, startBounds, trackWindowState, type StartBounds } from './windowState'

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

// Started from the taskbar's jump list (--rulz-launch=<app>): start that app without a window (see launchRequests.ts).
const launchAtStart = parseLaunchArg(process.argv)
// Started by the shortcut the apps' Send to buttons use (--rulz-send): ask about what they sent, without a window.
const sendAtStart: SendData | null = !launchAtStart && parseSendArg(process.argv) ? { send: true } : null
// Started at sign-in (--rulz-tray): stay in the tray without a window, if the tray is on (decided in main()).
const trayArg = parseTrayArg(process.argv)

// A second copy hands over to the first (see 'second-instance') and does nothing else. The app to start goes as
// additionalData: Chromium adds and reorders switches in the argv the first copy receives.
const primary = launchAtStart
  ? app.requestSingleInstanceLock({ launch: launchAtStart, ...backgroundLockData() } satisfies LaunchData)
  : sendAtStart
    ? app.requestSingleInstanceLock({ ...sendAtStart, ...backgroundLockData() })
    : trayArg
      ? app.requestSingleInstanceLock({ tray: true, ...backgroundLockData() } satisfies TrayData)
      : app.requestSingleInstanceLock(backgroundLockData())
if (!primary) app.quit()

// Listening from the start: a jump list click that arrives while this copy is still starting is held until it is ready.
// A second copy from the login item while this one runs already asks for nothing.
const requests = new LaunchRequests()
if (primary) {
  app.on('second-instance', (_e, _argv, _cwd, data) => {
    if (isSendData(data)) requests.request({ send: true })
    else if (!isTrayData(data)) requests.request(cleanLaunchData(data), sentInBackground(data))
  })
}

// rulz://catalog/<app>/... serves the screenshots, icons and README copies shipped with the launcher.
protocol.registerSchemesAsPrivileged([
  { scheme: 'rulz', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } }
])

let mainWindow: BrowserWindow | null = null

const WINDOW_COLORS = {
  dark: { background: '#050505', symbols: '#e5e5e5' },
  light: { background: '#ffffff', symbols: '#111114' }
}

/** Title bar buttons, window background and the READMEs' prefers-color-scheme follow the theme. */
function applyTheme(win: BrowserWindow | null, theme: ThemeName): void {
  nativeTheme.themeSource = theme
  if (!win || win.isDestroyed()) return
  const c = WINDOW_COLORS[theme]
  win.setBackgroundColor(c.background)
  win.setTitleBarOverlay({ color: c.background, symbolColor: c.symbols, height: 48 })
}

function createWindow(theme: ThemeName, start: StartBounds): BrowserWindow {
  const colors = WINDOW_COLORS[theme]
  const win = new BrowserWindow({
    width: start.width,
    height: start.height,
    ...(start.x !== undefined && start.y !== undefined ? { x: start.x, y: start.y } : {}),
    minWidth: 1000,
    minHeight: 640,
    show: false,
    title: 'RulZ AI Tools Suite',
    backgroundColor: colors.background,
    titleBarStyle: 'hidden',
    titleBarOverlay: { color: colors.background, symbolColor: colors.symbols, height: 48 },
    // Packaged builds take the icon from the .exe; dev runs need it explicitly.
    ...(app.isPackaged ? {} : { icon: join(__dirname, '../../build/icon.png') }),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })
  // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
  win.once('ready-to-show', () => showAtStart(win, { background: isBackgroundMode(), maximized: start.maximized }))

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

  loadPage(win, theme)
  return win
}

/** The theme goes in the URL so the first paint already has the right colors. */
function loadPage(win: BrowserWindow, theme: ThemeName): void {
  if (isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL!}?theme=${theme}`)
  else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { theme } })
}

async function main(): Promise<void> {
  await app.whenReady()
  // The jump list belongs to the AppUserModelID: only the installed launcher on its normal profile sets the owner's
  // (see jumpList.ts). A test run with its own profile may name another one to set a real list on.
  // Only a --user-data-dir=<folder> that Chromium takes is a profile of its own (a bare switch may be the owner's).
  const jumpMode = jumpListMode({
    packaged: app.isPackaged,
    userDataDirGiven: app.commandLine.hasSwitch('user-data-dir') || hasUserDataDir(process.argv),
    userDataDirValue: app.commandLine.getSwitchValue('user-data-dir'),
    testAumid: process.env.RULZ_JUMPLIST_TEST_AUMID
  })
  app.setAppUserModelId(jumpMode.aumid)
  setFetch((url, init) => net.fetch(url, init))

  const userData = app.getPath('userData')
  // The optional GitHub token, set before anything can ask GitHub (safeStorage needs the app ready).
  const githubToken = new GitHubTokenSettings({
    store: new GitHubTokenStore(join(userData, 'github-token.json'), safeStorage),
    isEncryptionAvailable: () => safeStorage.isEncryptionAvailable(),
    checkToken,
    setToken,
    tokenState
  })
  await githubToken.load()
  // Settings' Keys section: the plain key files in the user's profile the apps read (see keys.ts).
  const keys = createKeyStores({ home: homedir(), env: process.env })
  const catalogDir = app.isPackaged ? join(process.resourcesPath, 'catalog') : join(app.getAppPath(), 'catalog')

  const store = new Store(userData)
  await store.init()
  const usage = new UsageStore(join(userData, 'usage.json'))
  await usage.init()
  let jumpList: JumpList | null = null
  let trayIcon: TrayIcon | null = null
  /** The views changed (or the saved order): the jump list and the tray menu follow, each after a short wait. */
  const viewsChanged = (): void => {
    jumpList?.schedule()
    trayIcon?.schedule()
  }
  // The workflow runner (docs/workflow-runner.md) is started with this program. Its window comes later.
  const flow: Flow = new Flow({
    userData,
    program: process.execPath,
    runner: join(__dirname, 'runner.js'),
    installed: (id) => store.getInstalled(id),
    isBusy: (id) => apps.isBusy(id),
    isHeld: (id) => apps.holdsWorkflows(id),
    // (as the login item: never from a dev or test copy)
    rent: () => systemMode(jumpMode.mode) === 'real'
  })
  /** The Workflows window and its pictures, IPC and notices (flowWindow.ts); made once the notifications are set up. */
  let workflows: Workflows | null = null
  /** Keeps the PC awake while an app works (busyWatch.ts); made once the window's state can be asked. */
  let busyWatch: BusyWatch | null = null
  /** Tells of an app that closed right after starting; set once the notifications and the window are set up. */
  let tellClosedEarly: ((appId: string, info: ClosedEarly) => void) | null = null
  /** Tells how an update that opens its app again ended; set at the same place. */
  let tellReopened: ((outcome: ReopenOutcome) => void) | null = null
  /** The same for a whole Update all. */
  let tellUpdateAll: ((summary: UpdateAllSummary) => void) | null = null
  const apps = new AppManager({
    store,
    onStatus: (id, port, answer) => busyWatch?.observe(id, port, answer),
    usage,
    workflowBlocks: (id) => flow.blocks(id),
    catalogDir,
    // Not in a dev run (unless RULZ_CATALOG_CACHE=1): a fetched copy would hide edits made to catalog/ here.
    catalogCacheDir: app.isPackaged || process.env.RULZ_CATALOG_CACHE === '1' ? join(userData, 'catalog-cache') : undefined,
    launcherVersion: app.getVersion(),
    downloadsDir: join(app.getPath('temp'), 'RulZ AI Tools Suite'),
    iconsDir: join(userData, 'icons'),
    emitApps: (list) => {
      broadcast('apps:changed', list)
      // A start, install, uninstall or cleared history changes what the jump list and the tray menu hold.
      viewsChanged()
    },
    emitJob: (job) => broadcast('job:update', job),
    emitLog: (lines) => broadcast('job:log', lines),
    // A background start is a coding agent testing the app: it is not the user's to hear about.
    onClosedEarly: (id, info, background) => {
      if (!background) tellClosedEarly?.(id, info)
    },
    emitSpace: (warnings) => broadcast('apps:spaceWarning', warnings),
    emitReopened: (outcome) => {
      broadcast('apps:reopened', outcome)
      tellReopened?.(outcome)
    },
    emitUpdateAll: (state, news) => {
      broadcast('apps:updateAllState', state)
      if (news) tellUpdateAll?.(news)
    }
  })
  // Quick (cached answers and the bundled files); the registry search for outside installs runs once the window is up.
  await apps.init()

  // The taskbar jump list: set once now, then after each change. Nothing in it may stop a start. Not at all ('off')
  // when the profile may be the owner's but the run is not the installed launcher's normal start.
  if (jumpMode.mode !== 'off') {
    try {
      const argsPrefix = jumpListArgsPrefix({
        // A dev run's program is electron.exe, which needs the app's folder first.
        appPath: app.isPackaged ? null : app.getAppPath(),
        // A test run's items start its own profile (the absolute folder Chromium uses), never the owner's launcher.
        userDataDir: jumpMode.mode === 'test' ? userData : null
      })
      jumpList = new JumpList({
        mode: jumpMode.mode,
        source: () => ({ views: apps.views(), installedOrder: store.getSettings().installedOrder }),
        item: (view) => {
          // The catalog's icon (the one shortcuts use), else the launcher's own.
          const ico = join(catalogDir, view.app.id, 'icon.ico')
          return jumpListItem(view, { program: process.execPath, argsPrefix, iconPath: existsSync(ico) ? ico : process.execPath })
        },
        setJumpList: (categories) => app.setJumpList(categories),
        removedArgs: () => app.getJumpListSettings().removedItems.map((i) => i.args),
        removedFile: join(userData, 'jumplist-removed.json'),
        previewFile: join(userData, 'jumplist-preview.json'),
        resultFile: join(userData, 'jumplist-result.json'),
        log: (message) => console.warn(message)
      })
      jumpList.update()
    } catch (e) {
      jumpList = null
      console.warn('Jump list not set up:', e)
    }
  }

  // Newer copies fetched from GitHub first (catalog-cache), then the files shipped with the launcher. The ?v= that
  // screenshot URLs carry only keeps Chromium from showing an old picture; it isn't part of the file name.
  protocol.handle('rulz', (req) => {
    const url = new URL(req.url)
    // rulz://flow/...: the pictures of a workflow's steps, for the Workflows window (flowFiles.ts findPicture).
    if (url.host === 'flow') return workflows ? workflows.picture(req.url) : new Response('Not found', { status: 404 })
    let rel: string
    try {
      rel = decodeURIComponent(url.pathname).replace(/^\/+/, '')
    } catch {
      return new Response('Not found', { status: 404 })
    }
    const file = url.host === 'catalog' ? apps.catalogFile(rel) : null
    if (!file) return new Response('Not found', { status: 404 })
    return net.fetch(pathToFileURL(file).toString()).catch(() => new Response('Not found', { status: 404 }))
  })

  // ---- Tray, Start with Windows, quick-launch shortcut ----
  // All three are off by default; with them off nothing here is made, and the launcher quits and closes as before.

  /** Set on the quit that went through (before-quit not stopped), and when Windows ends the session. */
  let realQuit = false
  /** Windows is shutting down or signing out: nothing may hold that up (no questions, no hiding). */
  let sessionEnding = false
  const endSession = (): void => {
    sessionEnding = true
    realQuit = true
  }
  const trayActive = (): boolean => !!trayIcon?.active
  // The login item and the global shortcut belong to the installed launcher on its own profile; any other run (dev, a
  // test's --user-data-dir) writes what it would set to a preview file instead.
  const sysMode = systemMode(jumpMode.mode)
  const log = (message: string): void => console.warn(message)

  // Saves the window's place; there is none while the launcher only starts an app from the jump list or sits in the tray.
  let tracker: { flush(): Promise<void> } | null = null
  /** Set once the window has shown itself (it focuses itself then; bringing it forward before would show it blank). */
  let windowShown = false

  /** Hides the main window (tray on). The tracker skips its save when the close is stopped, so it is saved here. */
  const hideMain = (): void => {
    const win = mainWindow
    if (!win || win.isDestroyed()) return
    void tracker?.flush()
    win.hide()
  }

  const applyLoginItem = (): void => {
    // Maybe the owner's real profile, but not the installed launcher's normal start: nothing at all.
    if (sysMode === 'off') return
    const s = store.getSettings()
    const plan = loginItemPlan({ trayMode: s.trayMode, startWithWindows: s.startWithWindows })
    try {
      // Never a dev or test copy at sign-in: only the installed launcher on its normal profile.
      if (sysMode === 'real') app.setLoginItemSettings({ openAtLogin: plan.openAtLogin, args: plan.args })
      else writeFileSync(join(userData, 'login-item-preview.json'), JSON.stringify({ ...plan, path: process.execPath }, null, 2), 'utf8')
    } catch (e) {
      log(`Login item not set: ${e instanceof Error ? e.message : String(e)}`)
    }
  }
  // Once at start too, so turning it off sticks even if the last change never reached Windows. Not while settings.json
  // could not be read: the settings in memory are then defaults, and would take the owner's Start with Windows away.
  if (!store.settingsLocked) applyLoginItem()

  // Updates are looked for every 6 hours while the launcher sits in the tray (if the start-up check is on).
  const TRAY_CHECK_MS = 6 * 60 * 60 * 1000
  let trayCheckTimer: ReturnType<typeof setInterval> | null = null
  const stopTrayCheck = (): void => {
    if (trayCheckTimer) clearInterval(trayCheckTimer)
    trayCheckTimer = null
  }

  /** Makes the tray icon if the setting is on. False when the setting is off or the icon could not be made. */
  const ensureTray = (): boolean => {
    if (store.getSettings().trayMode !== true) return false
    if (trayIcon?.active) return true
    const icon = new TrayIcon({
      // Packaged: the icon file copied next to the catalog (electron-builder extraResources); dev: build/icon.ico.
      iconPath: app.isPackaged ? join(process.resourcesPath, 'icon.ico') : join(__dirname, '../../build/icon.ico'),
      source: () => ({ views: apps.views(), installedOrder: store.getSettings().installedOrder, removed: jumpList?.removedIds() ?? [] }),
      onOpen: () => requests.openFromOutside(),
      onStart: (id) => requests.startFromOutside(id),
      onCheck: () => void apps.refreshLatest(true).catch((e: unknown) => log(`Update check failed: ${String(e)}`)),
      // The quit asks first while an install runs (confirmQuit, without a hidden window as its parent).
      onQuit: () => app.quit(),
      log
    })
    if (!icon.create()) return false
    trayIcon = icon
    stopTrayCheck()
    trayCheckTimer = setInterval(() => {
      if (store.getSettings().checkUpdatesOnStart) void apps.refreshLatest(false).catch(() => undefined)
    }, TRAY_CHECK_MS)
    return true
  }
  const removeTray = (): void => {
    stopTrayCheck()
    trayIcon?.destroy()
    trayIcon = null
  }

  const quickBox = new QuickBox({
    isDev,
    theme: () => store.getSettings().theme ?? 'dark',
    realQuit: () => realQuit,
    sessionEnding: endSession,
    keepOnBlur: process.env.RULZ_QUICK_KEEP_ON_BLUR === '1'
  })
  const quickKey = new QuickKey({
    allowed: hotkeyAllowed(jumpMode.mode, process.env.RULZ_TEST_HOTKEY),
    register: (accelerator, onPress) => globalShortcut.register(accelerator, onPress),
    unregister: (accelerator) => globalShortcut.unregister(accelerator),
    onPress: () => quickBox.toggle(),
    previewFile: sysMode === 'off' ? null : join(userData, 'hotkey-preview.json'),
    log
  })

  // ---- Rentals: the vast.ai account's instances (see rentals.ts) ----
  const timers: Timers = {
    set: (fn, ms) => setTimeout(fn, ms),
    clear: (handle) => clearTimeout(handle as ReturnType<typeof setTimeout>)
  }
  // vast.ai, the key and the shared machine list are reached only by the installed launcher on its normal profile. Any
  // other run never makes the real client: it shows <userData>/rentals-demo.json, or a PC without a key. Its machine
  // list has a name of its own, because a dev run's userData can be the folder of the real list.
  const vast =
    sysMode === 'real'
      ? {
          api: new VastApi({ fetch: (url, init) => net.fetch(url, init), timers }),
          readKey: () => keys.readVast(),
          machines: machineListPath(process.env, app.getPath('appData'))
        }
      : {
          ...demoRentals(async () => JSON.parse(await readFile(join(userData, 'rentals-demo.json'), 'utf8')) as unknown),
          machines: join(userData, 'rentals-demo-machines.json')
        }
  /** Every notification is kept until it closes or is clicked: a collected one would lose its click. */
  const liveNotes = new Set<Notification>()
  const showNotification = (title: string, body: string, onClick: () => void): void => {
    if (!Notification.isSupported()) return
    const note = new Notification({ title, body })
    const drop = (): void => void liveNotes.delete(note)
    note.on('click', () => {
      drop()
      onClick()
    })
    note.on('close', drop)
    note.on('failed', drop)
    // Windows does not always say that a toast went to the action center: the oldest are let go.
    while (liveNotes.size >= 20) liveNotes.delete(liveNotes.values().next().value as Notification)
    liveNotes.add(note)
    note.show()
  }
  /** A rentals notification was clicked and the window has not shown the page yet (see rentals:takeOpen). */
  let rentalsWanted = false
  const openRentalsPage = (): void => {
    rentalsWanted = true
    requests.openFromOutside()
    broadcast('rentals:open', true)
  }
  const rentals = new Rentals({
    api: vast.api,
    readKey: vast.readKey,
    readMachines: () => readMachines(vast.machines),
    setIgnored: (change) => setIgnored(vast.machines, change),
    ignoreOff: sysMode === 'off',
    now: () => Date.now(),
    timers,
    emit: (state) => broadcast('rentals:changed', state),
    notify: ({ title, body }) => showNotification(title, body, openRentalsPage),
    background: sysMode === 'real',
    trayOn: trayActive,
    warnIdle: () => store.getSettings().warnIdleRentals !== false,
    warnMoney: () => moneyWarningOn(store.getSettings()),
    // (jobNews is made further down; a key is only ever dropped after that)
    keyDropped: () => void jobNews.dropBilled(),
    ...rentalNotes(rentalNotesFile(sysMode, userData))
  })

  // ---- The Workflows window (flowWindow.ts): opened from the launcher's Workflows button or a notice of a run ----
  workflows = setUpWorkflows({
    isDev,
    userData,
    documents: knownFolder('documents'),
    flow,
    jobApps: () => CATALOG.flatMap((a) => (a.jobs ? [{ id: a.id, name: a.name, kinds: a.jobs.kinds }] : [])),
    installed: (id) => store.getInstalled(id),
    isBusy: (id) => apps.isBusy(id),
    launch: async (id) => {
      await apps.launch(id)
    },
    rent: () => sysMode === 'real',
    openRentals: openRentalsPage,
    notify: showNotification,
    log
  })
  // A run that waits for the user, is done or failed is told while the launcher runs (a test run that writes nothing
  // tells nothing).
  if (sysMode !== 'off') workflows.startNotices()
  handle('workflows:open', () => workflows?.open())

  // ---- Job notes: the apps leave a note when a long job ends; a notification and the news list follow (jobNews.ts) ----
  // The installed launcher on its normal profile reads the contract's folder. Any other run has a folder of its own
  // (a dev run's userData can be the real profile), and a run that must write nothing ('off') has none.
  // The notification's AppUserModelID is jumpMode.aumid: com.rulz.aitoolssuite, the appId in electron-builder.yml.
  /** A notification about several jobs was clicked and the window has not shown the list yet (see jobnews:takeOpenPanel). */
  let newsPanelWanted = false
  const jobNews = new JobNews({
    folder: jobNotesFolder({ mode: sysMode, env: process.env, appData: app.getPath('appData'), userData }),
    newsFile: jobNewsFile(sysMode, userData),
    now: () => Date.now(),
    timers,
    emit: (state) => broadcast('jobnews:changed', state),
    notify: (notice) =>
      showNotification(notice.title, notice.body, () => {
        // One app: its page. Several: the window with the news list.
        if (notice.appIds.length === 1) {
          requests.showApp(notice.appIds[0])
          return
        }
        newsPanelWanted = true
        requests.openFromOutside()
        broadcast('jobnews:openPanel', true)
      }),
    settings: () => store.getSettings(),
    log
  })
  // A rental that is still billed after its job ended: the job notes say when to look (stillBilled.ts).
  const stillBilled = new StillBilled({
    now: () => Date.now(),
    timers,
    source: jobNews,
    rentals,
    settings: () => store.getSettings(),
    notify: ({ title, body }) => showNotification(title, body, openRentalsPage)
  })

  // ---- Send to: an app leaves a request and starts launcher.lnk; the launcher asks and hands over (sendTo.ts) ----
  /**
   * The question, in front of everything and without the launcher's window (which may be in the tray). Its owner is a
   * window that is never shown but always on top: Windows keeps an owned dialog above its owner, so the question is on
   * top as well. A BaseWindow has no page, and gets no broadcasts. It goes with the question.
   */
  let sendOwner: BaseWindow | null = null
  const askSend = async (q: SendQuestion, signal: AbortSignal): Promise<boolean> => {
    const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea
    const owner = new BaseWindow({
      x: Math.round(area.x + area.width / 2),
      y: Math.round(area.y + area.height / 2),
      width: 1,
      height: 1,
      show: false,
      frame: false,
      skipTaskbar: true,
      alwaysOnTop: true,
      title: 'RulZ AI Tools Suite'
    })
    sendOwner = owner
    try {
      const { response } = await dialog.showMessageBox(owner, {
        type: 'question',
        title: 'RulZ AI Tools Suite',
        message: q.message,
        detail: q.detail,
        buttons: q.buttons,
        defaultId: 1,
        cancelId: 1,
        noLink: true,
        signal
      })
      return response === 0 && !signal.aborted
    } finally {
      sendOwner = null
      if (!owner.isDestroyed()) owner.destroy()
    }
  }
  const sendDir = sendFolder({ mode: sysMode, env: process.env, appData: app.getPath('appData'), userData })
  // The apps that a dev or test run starts look where this run leaves its files, and never reach the real launcher.
  if (sysMode !== 'real') process.env.RULZ_SEND_DIR = sendDir ?? ''
  const sendTo = new SendTo({
    folder: sendDir,
    shortcut: {
      target: process.execPath,
      // As the jump list's items: a dev run needs the app's folder, a run with its own profile that profile.
      args: `${jumpListArgsPrefix({
        appPath: app.isPackaged ? null : app.getAppPath(),
        userDataDir: app.commandLine.getSwitchValue('user-data-dir').trim() ? userData : null
      })}${SEND_FLAG}`,
      read: (path) => {
        try {
          const l = shell.readShortcutLink(path)
          return { target: l.target, args: l.args ?? '' }
        } catch {
          return null
        }
      },
      write: (path, to) => {
        // 'create' also overwrites (see shortcuts.ts).
        if (!shell.writeShortcutLink(path, 'create', { ...to, description: 'Send to, from the apps of RulZ AI Tools Suite' })) {
          log('The Send to shortcut was not made.')
        }
      }
    },
    now: () => Date.now(),
    timers,
    ask: askSend,
    receiveProblem: (id, kind) => apps.receiveProblem(id, kind),
    isRunning: (id) => apps.runsNow(id),
    ownStart: (id) => apps.ownStart(id),
    start: (id, background) => apps.launch(id, false, background),
    log
  })
  // At every start, also one without a window: the apps offer Send to only when the shortcut is there.
  void sendTo.prepare()

  const mainVisible = (): boolean =>
    !!mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible() && !mainWindow.isMinimized()
  /** Other windows cover the launcher completely, as its page last said ('window:covered'). */
  const cover = createCoverState()
  /** The running apps are looked for, one PowerShell every 10 seconds, only while the window can be seen. */
  const syncWatching = (): void => apps.setWatching(mainVisible() && !cover.get())

  /** Windows' own sleep timer is held off while an app reports a job; the screen may still turn off. */
  let sleepBlocker: number | null = null
  busyWatch = new BusyWatch({
    targets: () => apps.workTargets(),
    ask: (port) => apps.askWork(port),
    awake: {
      set: (on) => {
        if (on) sleepBlocker ??= powerSaveBlocker.start('prevent-app-suspension')
        else if (sleepBlocker !== null) {
          powerSaveBlocker.stop(sleepBlocker)
          sleepBlocker = null
        }
      }
    },
    enabled: () => sysMode === 'real' && store.getSettings().keepAwakeWhileBusy !== false,
    visible: mainVisible,
    emit: (id, work) => apps.setWork(id, work),
    log,
    now: () => performance.now(),
    timers
  })

  /** Once, for a window start and a tray start alike (not for a headless start from the jump list until it opens the window). */
  const interactive = (): void => {
    // Newer READMEs and screenshots follow their own setting (the update check runs this too, sharing the request).
    void apps.detectInstalls().then(() => {
      if (store.getSettings().checkUpdatesOnStart) void apps.refreshLatest(false)
      else void apps.syncCatalog(false)
    })
    ensureTray()
    rentals.settingsChanged()
    void jobNews.start()
    stillBilled.start()
    quickKey.start(store.getSettings().quickLaunchKey ?? null)
    busyWatch?.start()
  }

  // Seen on the app's page and card when the window can be seen; a Windows notification says it otherwise.
  tellClosedEarly = (appId, info) => {
    if (sysMode === 'off' || (mainVisible() && !cover.get())) return
    const name = findApp(appId)?.name ?? appId
    showNotification(`${name} closed right after starting`, `${earlyCloseText(name, info)} Open its page for help.`, () =>
      requests.showApp(appId)
    )
  }

  // The window always gets it as a toast; a Windows notification says it when the window can't be seen.
  tellReopened = (outcome) => {
    if (sysMode === 'off' || (mainVisible() && !cover.get())) return
    const name = findApp(outcome.appId)?.name ?? outcome.appId
    showNotification(`Update of ${name}`, outcome.text, () => requests.showApp(outcome.appId))
  }
  tellUpdateAll = ({ title, notice }) => {
    if (sysMode === 'off' || (mainVisible() && !cover.get())) return
    showNotification(title, notice, () => requests.openFromOutside())
  }

  // ---- IPC ----
  handle('app:info', () => ({ version: app.getVersion(), userData, platform: process.platform }))
  handle('settings:get', () => store.getSettings())
  handle('settings:launchOption', (appId, optionId, on) => store.setLaunchOption(appId, optionId, on))
  /** What a saved settings change sets in motion. */
  const afterSettings = (patch: Partial<Settings>, next: Settings): Settings => {
    if (patch.theme) applyTheme(mainWindow, patch.theme)
    if ('liveReadme' in patch) apps.settingsChanged()
    // "My apps" in the jump list and the tray menu follows the saved order.
    if ('installedOrder' in patch) viewsChanged()
    if ('trayMode' in patch) {
      if (next.trayMode) ensureTray()
      else removeTray()
    }
    if ('trayMode' in patch || 'startWithWindows' in patch) applyLoginItem()
    if ('trayMode' in patch || 'warnIdleRentals' in patch || 'warnVastMoney' in patch) rentals.settingsChanged()
    if ('keepAwakeWhileBusy' in patch) busyWatch?.kick()
    return next
  }
  handle('settings:update', async (patch) => {
    if ('quickLaunchKey' in patch) {
      const raw = patch.quickLaunchKey
      const key = raw === null || raw === undefined ? null : cleanAccelerator(raw)
      // The dialog only sends combinations that pass the same check; a hand-made call gets this.
      if (raw !== null && raw !== undefined && !key) throw new Error('That key combination is not one the launcher can use.')
      // Registered first: a combination another program has is not saved, and the old one stays.
      const before = store.getSettings().quickLaunchKey ?? null
      if (!quickKey.change(key)) throw new Error(HOTKEY_TAKEN)
      patch = { ...patch, quickLaunchKey: key }
      let saved: Settings
      try {
        saved = await store.updateSettings(patch)
      } catch (e) {
        // Not saved: the shortcut goes back to the saved one, so the key that works is the one in settings.json.
        quickKey.change(before)
        throw e
      }
      // Outside the try: the key is saved by now, so nothing after this may take it back.
      return afterSettings(patch, saved)
    }
    return afterSettings(patch, await store.updateSettings(patch))
  })
  handle('quick:status', () => ({ error: quickKey.error() }))
  handle('quick:launch', (id) => {
    quickBox.hide()
    requests.startFromOutside(id)
  })
  handle('quick:open', (id) => {
    quickBox.hide()
    requests.showApp(id)
  })
  handle('quick:hide', () => quickBox.hide())
  handle('quick:resize', (height) => quickBox.resize(height))
  handle('dialog:pickFolder', async ({ title, defaultPath }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, defaultPath, properties: ['openDirectory', 'createDirectory'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  handle('shell:openExternal', async (url) => {
    if (!/^https?:\/\//i.test(url)) throw new Error('Only web links can be opened.')
    await shell.openExternal(url)
  })
  // The GitHub token: checked, saved encrypted, and never sent back, logged or put in an error (see githubToken.ts).
  handle('github:tokenStatus', () => githubToken.status())
  handle('github:setToken', (token) => githubToken.set(token))
  handle('github:test', () => rateLimitStatus())
  // The Hugging Face, vast.ai and Civitai keys: plain files the apps read (see keys.ts). The stores never throw; a
  // failure that gets here anyway is answered with a fixed text, never one that could hold a value.
  handle('keys:status', async () => {
    try {
      return await keys.status()
    } catch {
      const line = 'The key could not be read.'
      return { hf: { set: false, from: null, line }, vast: { set: false, from: null, line }, civitai: { set: false, from: null, line } }
    }
  })
  handle('keys:save', async (name, value) => {
    try {
      return await keys.save(name, value)
    } catch {
      return { ok: false, message: 'The key could not be saved on this PC.' }
    } finally {
      if (name === 'vast') rentals.keyChanged()
    }
  })
  handle('keys:clear', async (name) => {
    try {
      return await keys.clear(name)
    } catch {
      return { ok: false, message: 'The saved key could not be removed.' }
    } finally {
      if (name === 'vast') rentals.keyChanged()
    }
  })

  /**
   * Looks at the installed apps' files first (bounded: a drive or share that does not answer gives up after a few seconds),
   * for the handlers that read a card's `missing`. The views themselves never wait for the disk.
   */
  const looked = (): Promise<void> => apps.lookAtInstalls().catch(() => undefined)
  handle('apps:list', async () => {
    // The page shows nothing until this answers, so it does not wait for a drive that is slow or off: when the look then
    // finds something else, the views are sent again (apps:changed, which the page listens to before it asks).
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([looked(), new Promise<void>((resolve) => (timer = setTimeout(resolve, FIRST_LOOK_MS)))])
    clearTimeout(timer)
    return apps.views()
  })
  handle('apps:refresh', async () => {
    await apps.refreshLatest(true)
    await looked()
    return apps.views()
  })
  handle('apps:markSeen', (id) => apps.markSeen(id))
  handle('apps:readme', (id) => apps.readme(id, store.getSettings().liveReadme))
  handle('apps:defaultDir', (id) => apps.defaultDir(id))
  handle('apps:install', (id, opts) => apps.install(id, opts))
  handle('apps:space', (items) => apps.space(items))
  handle('apps:update', (id) => apps.update(id))
  handle('apps:reopenInfo', (id) => apps.reopenInfo(id))
  handle('apps:updateReopen', (id, confirmId, saved) => apps.updateReopen(id, typeof confirmId === 'string' ? confirmId : null, saved === true))
  handle('apps:reopenMissed', () => apps.missedReopens())
  handle('apps:updateAllInfo', () => apps.updateAll.info())
  handle('apps:updateAll', (planId, ticked) => apps.updateAll.start(planId, ticked))
  handle('apps:updateAllState', () => apps.updateAll.state())
  handle('apps:updateAllSeen', (id, closed) => apps.updateAll.seen(id, closed === true))
  handle('apps:repair', (id) => apps.repair(id))
  handle('apps:versions', (id) => apps.versions(id))
  handle('apps:heldVersions', (items) => apps.heldVersions(items))
  handle('apps:installVersion', (id, tag) => apps.installVersion(id, tag))
  handle('apps:setHold', (id, held) => apps.setHold(id, held))
  handle('apps:cancel', (id) => apps.cancel(id))
  /** Close-on-launch's wait after the Launch button (800 ms). */
  let launchCloseTimer: ReturnType<typeof setTimeout> | null = null
  handle('apps:launch', async (id, stay) => {
    await apps.launch(id)
    // The restore dialog asks for the app to be closed again and then goes on, so the launcher must still be there.
    if (stay === true) return
    // The app runs on its own, so the launcher can go (to the tray, when it is on). Not while an install is still
    // running: quitting would cancel it. Nor during a Destroy on the Rentals page: its outcome would be lost. Only the
    // Launch button: starts from the tray, the quick box or the jump list don't.
    // Nor while something sent from an app is asked about or handed over.
    const busy = (): boolean => apps.hasActiveJobs() || apps.lockText() !== null || rentals.destroyRunning() > 0 || sendTo.active
    if (store.getSettings().closeOnLaunch && !busy()) {
      // One at a time, and called off when the window is brought back in the meantime (see showWindow).
      if (launchCloseTimer) clearTimeout(launchCloseTimer)
      launchCloseTimer = setTimeout(() => {
        launchCloseTimer = null
        // Looked at again: an install started (or the setting turned off) in the meantime keeps the launcher as it is.
        if (!store.getSettings().closeOnLaunch || busy()) return
        if (trayActive()) hideMain()
        else app.quit()
      }, 800)
    }
  })
  handle('apps:dismissClosed', (id) => apps.dismissClosedEarly(id))
  handle('usage:clear', () => {
    // Apps taken off the jump list come back with a cleared history. First, so the list rebuilt after it has them.
    jumpList?.clearRemoved()
    return apps.clearUsage()
  })
  // A start from the jump list that was refused before the page had loaded (null once taken).
  handle('startup:pending', () => requests.takePending())
  handle('apps:uninstall', (id) => apps.uninstall(id))
  handle('apps:locate', async (id) => {
    const r = await dialog.showOpenDialog(mainWindow!, {
      title: `Locate ${findApp(id)?.name ?? 'the app'}: pick its program file`,
      filters: [{ name: 'Programs', extensions: ['exe', 'bat', 'cmd'] }],
      properties: ['openFile']
    })
    if (r.canceled || !r.filePaths[0]) return false
    await apps.locate(id, r.filePaths[0])
    return true
  })
  handle('apps:setShortcuts', (id, opts) => apps.setShortcuts(id, opts))
  handle('apps:openFolder', (id) => apps.openFolder(id))
  handle('apps:openBrowser', (id) => apps.openInBrowser(id))
  handle('apps:stopInfo', (id) => apps.stopInfo(id))
  handle('apps:stop', (id, force, confirmId) => apps.stop(id, force === true, typeof confirmId === 'string' ? confirmId : null))
  handle('apps:stopCheck', (id) => apps.stopCheck(id))
  handle('gpu:status', () => nvidiaStatus())
  // The Maintenance page: health check, disk use and Clean up (see maintenance.ts).
  const maintenance = new Maintenance({
    userData,
    views: () => apps.views(),
    anyBusy: () => apps.busyFor('cleanup'),
    trash: (path) => shell.trashItem(path),
    open: (path) => shell.openPath(path),
    setLock: (on) => apps.setLock('cleanup', on),
    workflowBlocks: (id) => flow.blocks(id),
    env: process.env,
    home: homedir(),
    emitRow: (row) => broadcast('maintenance:row', row),
    emitProgress: (p) => broadcast('maintenance:diskProgress', p)
  })
  handle('maintenance:check', async () => {
    await looked()
    return maintenance.check()
  })
  handle('maintenance:checkOne', async (id) => {
    await looked()
    return maintenance.checkOne(id)
  })
  handle('maintenance:report', (rows) => maintenance.report(rows))
  handle('maintenance:diskCached', () => maintenance.cachedDisk())
  handle('maintenance:diskMeasure', () => maintenance.measureDisk())
  handle('maintenance:diskCancel', () => maintenance.cancelDisk())
  handle('maintenance:diskStatus', () => maintenance.diskStatus())
  handle('maintenance:diskAttach', () => maintenance.attachDisk())
  handle('maintenance:cleanupList', () => maintenance.cleanupList())
  handle('maintenance:cleanup', (confirmId, ids) => maintenance.cleanup(confirmId, ids))
  handle('maintenance:openFolder', (path) => maintenance.openKept(path))
  // Back up and restore settings (see settingsBackup.ts). What comes from the window is checked there; none of these throws.
  const places = settingsPlaces({ real: sysMode === 'real', env: process.env, home: homedir(), appData: app.getPath('appData'), userData, temp: app.getPath('temp') })
  const settingsBackup = new SettingsBackup({
    ...places,
    spec: SETTINGS_SPEC,
    launcherVersion: app.getVersion(),
    now: () => Date.now(),
    views: () => places.views(apps.views()),
    runsNow: (ids) => apps.runsNowAll(ids),
    anyBusy: () => apps.busyFor('settings'),
    setLock: (on) => apps.setLock('settings', on),
    holdLaunch: (ids) => apps.holdLaunch(ids),
    workflowBlocks: (id) => flow.blocks(id),
    saveDialog: async (name) => {
      const r = await dialog.showSaveDialog(mainWindow!, {
        title: 'Save your settings',
        defaultPath: join(knownFolder('documents'), name),
        filters: [{ name: 'RulZ settings', extensions: ['json'] }]
      })
      return r.canceled || !r.filePath ? null : r.filePath
    },
    openDialog: async () => {
      const r = await dialog.showOpenDialog(mainWindow!, {
        title: 'Open a settings backup',
        defaultPath: knownFolder('documents'),
        filters: [{ name: 'RulZ settings', extensions: ['json'] }],
        properties: ['openFile']
      })
      return r.canceled ? null : (r.filePaths[0] ?? null)
    },
    log
  })
  handle('settingsBackup:save', async () => {
    await looked()
    return settingsBackup.backup()
  })
  handle('settingsBackup:open', async () => {
    await looked()
    return settingsBackup.preview()
  })
  handle('settingsBackup:check', async (confirmId) => {
    await looked()
    return settingsBackup.check(confirmId)
  })
  handle('settingsBackup:again', async (backupId) => {
    await looked()
    return settingsBackup.again(backupId)
  })
  handle('settingsBackup:close', (backupId) => settingsBackup.close(backupId))
  handle('settingsBackup:restore', async (confirmId, choices) => {
    await looked()
    return settingsBackup.restore(confirmId, choices)
  })
  handle('settingsBackup:undoView', async () => {
    await looked()
    return settingsBackup.undoView()
  })
  handle('settingsBackup:undo', async (confirmId, closedByOwner) => {
    await looked()
    return settingsBackup.undo(confirmId, closedByOwner)
  })
  handle('apps:log', (id) => apps.getLog(id))

  handle('window:covered', (covered) => {
    cover.set(covered)
    syncWatching()
  })

  // The Rentals page. What comes from the window is checked in rentals.ts (ids, the confirm id); none of these throws.
  handle('rentals:refresh', () => rentals.refresh())
  handle('rentals:watch', (open) => {
    rentals.setVisible(mainVisible())
    return rentals.watch(open === true)
  })
  handle('rentals:prepareDestroy', (id) => rentals.prepareDestroy(id))
  handle('rentals:destroy', (confirmId) => rentals.destroy(confirmId))
  handle('rentals:setIgnored', (id, ignored) => rentals.setIgnored(id, ignored))
  handle('rentals:takeOpen', () => {
    const wanted = rentalsWanted
    rentalsWanted = false
    return wanted
  })

  handle('jobnews:state', () => jobNews.state())
  handle('jobnews:markRead', () => jobNews.markAllRead())
  handle('jobnews:clear', () => jobNews.clear())
  handle('jobnews:takeOpenPanel', () => {
    const wanted = newsPanelWanted
    newsPanelWanted = false
    return wanted
  })
  handle('jobnews:test', () => {
    if (sysMode === 'off') return { ok: false, message: 'Notifications are off in this run of the launcher.' }
    if (!Notification.isSupported()) return { ok: false, message: 'Windows does not support notifications here.' }
    showNotification('RulZ AI Tools Suite', 'This is a test notification. Job notifications look like this.', () => requests.openFromOutside())
    return { ok: true, message: 'Test notification sent. If you do not see it, check the Windows notification settings and Focus assist.' }
  })

  handle('phone:latest', (id) => latestPhoneApp(id))

  handle('self:check', (force) => checkSelfUpdate(store, !!force).catch(() => null))
  handle('self:install', async (u) => {
    try {
      // Installs the update this process found on GitHub; the window only says which one.
      const known = offeredUpdate(u.tag)
      if (!known) throw new Error('Check for updates again, then update.')
      // No workflow is started from here on: the setup would end it.
      flow.hold(true)
      await installSelfUpdate(known, (f) => broadcast('self:progress', f), () => {
        // (asked before the download and again before the updater starts: it ends in a quit)
        if (rentals.destroyRunning()) throw new Error('A vast.ai instance is still being destroyed. Update the launcher when that is done.')
        const other = apps.lockText()
        if (other) throw new Error(other)
        return apps.activeJobNames()
      }, () => flow.running())
    } catch (e) {
      flow.hold(false)
      broadcast('self:progress', -1)
      throw e
    }
  })
  handle('requirements:check', (reloadPath) => checkRequirements(reloadPath))
  handle('requirements:install', async (id) => {
    await installRequirement(id, (line) => broadcast('job:log', [{ appId: `requirement:${id}`, line }]))
    return checkRequirements()
  })

  // ---- Lifecycle ----
  const theme = store.getSettings().theme ?? 'dark'
  applyTheme(null, theme)

  // Quitting mid-install would leave pip, git or a setup program running on their own, with a half-made install
  // behind; ask first, and cancel the jobs properly when the answer is to quit.
  /** The quit is certain (see quitDecision): nothing is asked any more. Only set together with rentals.close(). */
  let quitting = false
  /** "Cancel install and quit" was chosen and the jobs are still being stopped: a further quit waits for that. */
  let cancelling = false
  /** The question is open: a second quit (the tray's Quit again) must not open a second one on top. */
  let asking = false
  /** Shows a quit question; true for its second button. */
  const askToQuit = (question: ReturnType<typeof quitQuestion>): boolean => {
    const options: Electron.MessageBoxSyncOptions = { type: 'warning', title: 'RulZ AI Tools Suite', ...question, defaultId: 0, cancelId: 0, noLink: true }
    // A hidden or minimized window (the tray's Quit) makes a poor parent: the question would not be seen. Then it
    // stands alone.
    const win = mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible() && !mainWindow.isMinimized() ? mainWindow : null
    asking = true
    try {
      return (win ? dialog.showMessageBoxSync(win, options) : dialog.showMessageBoxSync(options)) === 1
    } finally {
      asking = false
    }
  }
  const lockAnswer = new LockAnswer()
  const confirmQuit = (): boolean => {
    if (!quitting && !sessionEnding && !cancelling && !lockAnswer.mayQuit(apps.lockText(), (q) => !asking && askToQuit(q))) return false
    const destroyRun = rentals.destroyRunning()
    const destroying = destroyRun > 0
    const decision = quitDecision({ quitting, hasJobs: apps.hasActiveJobs(), sessionEnding, cancelling, asking, destroying })
    if (decision === 'quit') return true
    // Windows is shutting down or signing out: never hold it up with a question. The jobs end with the session.
    if (decision === 'stop-and-quit') {
      quitting = true
      rentals.close()
      void apps.cancelAll().catch(() => undefined)
      return true
    }
    // The quit comes by itself once the jobs are stopped (below, at most 15 s); quitting now would leave them running
    // half-stopped. The open question is not asked twice.
    if (decision === 'wait') return false
    if (!askToQuit(quitQuestion(decision === 'ask' ? apps.activeJobNames() : [], destroying, decision === 'ask' ? apps.closedJobNames() : []))) {
      lockAnswer.calledOff()
      return false
    }
    // Nothing is closed yet, so an answer to this second question can still keep the launcher as it was.
    if (askAgain({ decision, destroyRun }, { hasJobs: apps.hasActiveJobs(), destroyRun: rentals.destroyRunning() })) return confirmQuit()
    // Certain from here on: no new Destroy (nor install, see cancelAll), and nothing more is asked or handed over, also
    // not during the up to 15 s the jobs take to stop.
    rentals.close()
    sendTo.close()
    if (decision === 'ask-destroy') {
      quitting = true
      return true
    }
    cancelling = true
    void apps.cancelAll().finally(() => {
      cancelling = false
      quitting = true
      app.quit()
    })
    return false
  }
  // Every quit comes here: the window closed with the tray off, the tray's Quit, close-on-launch, the headless start's
  // quit, the launcher's own update. The pass that goes through is the real quit: windows close instead of hiding.
  app.on('before-quit', (e) => {
    if (!confirmQuit()) {
      e.preventDefault()
      return
    }
    realQuit = true
    // The windows close next, each asking confirmQuit: a Destroy or install begun since must not stop a quit half-way.
    quitting = true
    rentals.close()
    requests.markQuitting()
    // An open question counts as No; a hand-over nobody was started for is deleted (flushed in will-quit below).
    sendTo.close()
  })

  /** The window and everything that comes with it. Once: every path that shows the launcher comes here. */
  const openWindow = (): void => {
    if (mainWindow) return
    const start = startBounds(
      store.getSettings().windowState,
      screen.getAllDisplays().map((d) => d.workArea)
    )
    const win = createWindow(theme, start)
    mainWindow = win
    cover.reset()
    win.once('ready-to-show', () => {
      windowShown = true
    })
    // The running apps are looked for only while the window can be seen (not hidden to the tray, minimized, covered or
    // closed). The Rentals page's reads likewise, except that a covered window goes on.
    const watch = (): void => {
      syncWatching()
      rentals.setVisible(mainVisible())
    }
    const uncovered = (): void => {
      cover.reset()
      watch()
    }
    win.on('show', uncovered)
    win.on('hide', watch)
    win.on('minimize', watch)
    win.on('restore', uncovered)
    win.on('focus', uncovered)
    win.on('closed', () => {
      apps.setWatching(false)
      rentals.setVisible(false)
      rentals.watch(false)
    })
    // A page that was reloaded or crashed never says that it was left. (did-navigate, not did-start-navigation: that
    // one also comes for a link that is then opened in the browser instead.) Nor that it is not covered any more.
    const pageGone = (): void => {
      rentals.watch(false)
      uncovered()
    }
    win.webContents.on('did-navigate', pageGone)
    // A crashed page is loaded again (jobs run on here, in the main process). Without this the window stays empty, and
    // with the tray on it comes back empty each time. Not reload(): the theme in the URL may be an older one.
    const mayReload = pageReloads()
    win.webContents.on('render-process-gone', (_e, details) => {
      pageGone()
      log(`the launcher's page ended (${details.reason})`)
      if (details.reason === 'clean-exit') return
      setImmediate(() => {
        if (realQuit || quitting || sessionEnding || win.isDestroyed()) return
        if (mayReload()) return loadPage(win, store.getSettings().theme ?? 'dark')
        void dialog.showMessageBox({
          type: 'error',
          title: 'RulZ AI Tools Suite',
          message: 'The launcher window keeps closing down',
          detail: 'Its page stopped several times within a minute. Quit the launcher and start it again; restart the PC if that does not help.'
        })
      })
    })
    // (The start-up work, finding installs and the update check, runs in `interactive`, once.)
    win.on('close', (e) => {
      // With the tray: hidden, and nothing is asked (nothing is quitting). Without it, or on the real quit: as before.
      if (closeDecision({ trayActive: trayActive(), realQuit }) === 'hide') {
        e.preventDefault()
        hideMain()
        return
      }
      if (!confirmQuit()) e.preventDefault()
    })
    // Closed for real (the tray off, or a real quit): the quick-launch box goes too, so no window keeps a launcher
    // without its main window running. In 'closed', not 'close': the question above may still keep the window.
    win.on('closed', () => quickBox.destroy())
    // The Workflows window likewise (its runs go on: the runner is a program of its own).
    win.on('closed', () => workflows?.close())
    // An open Send to question likewise. Its owner still counts as a window, so the quit does not come by itself.
    win.on('closed', () => {
      sendTo.close()
      if (sendOwner && !trayActive()) app.quit()
    })
    // Only the session that really ends: query-session-end can be followed by the user cancelling the shut-down, with
    // no event to say so, and the launcher would then quit on the next close instead of hiding. Neither is stopped.
    win.on('session-end', endSession)
    // After the close listener above, so its preventDefault is visible to the tracker's own close listener.
    tracker = trackWindowState(
      win,
      (s) => store.updateSettings({ windowState: s }),
      500,
      cleanWindowState(store.getSettings().windowState)
    )
  }

  // A start just made must be in Recently used even when the launcher quits right after it (headless, close-on-launch
  // or a plain close): the waiting jump list update is made now, before the wait below.
  app.on('will-quit', () => jumpList?.flush())
  // The shortcut, the tray icon and its timer go with the launcher.
  app.on('will-quit', () => {
    rentals.dispose()
    busyWatch?.dispose()
    jobNews.dispose()
    stillBilled.dispose()
    workflows?.dispose()
    sendTo.close()
    quickKey.stop()
    try {
      globalShortcut.unregisterAll()
    } catch {
      // Nothing registered.
    }
    removeTray()
  })
  // The one wait at quit: the last window state gets up to 2 seconds to reach the disk, then the quit goes through.
  // It must stay bounded: a process that never exits keeps the single-instance lock.
  // A further quit during the wait (the close-on-launch timer, say) is held until it is over. The exit is app.exit(0),
  // not app.quit(): before-quit is answered and every window closed by now, and app.quit() is ignored while Electron
  // is still inside its own will-quit emit.
  app.on(
    'will-quit',
    quitAfterFlush(
      // The window state and the launch record (a start can be the last thing before a close-on-launch quit). Then the
      // jump list once more: a usage write that ends in this wait (a locked usage.json read again) sends the views
      // again, which schedules an update. One task later, so the callbacks of that write have run. Within the same
      // 2-second bound.
      () =>
        Promise.all([
          Promise.all([tracker?.flush(), usage.flush()])
            .then(() => new Promise<void>((resolve) => setImmediate(resolve)))
            .then(() => jumpList?.flush()),
          sendTo.flush()
        ]),
      () => app.exit(0)
    )
  )
  // With the tray, closing windows never ends the launcher (Alt+F4 on the quick box of a tray start has no main window
  // to fall back on); only a quit does. A quit that went through (or an ended session) still ends here.
  app.on('window-all-closed', () => {
    // Without a window (a start from the jump list or from Send to) the only one that closes is the owner of a Send to
    // question: LaunchRequests quits when everything is done.
    if (requests.state === 'headless') return
    if (!trayActive() || realQuit || quitting) app.quit()
  })

  // A normal start opens the window. A start from the jump list starts its app without one, one from an app's Send to
  // button asks without one, and one from the login item stays in the tray (see launchRequests.ts); the requests of second copies held since the start are handled now.
  // The tray start needs the tray icon first: without it, it is a normal start.
  const asksTray = trayArg && !launchAtStart && !sendAtStart
  const trayMode = store.getSettings().trayMode
  const resident = trayStart({ trayArg: asksTray, trayMode, trayOk: asksTray && trayMode === true && ensureTray() })
  requests.start(
    {
      launch: (id) => apps.launch(id),
      send: (refuse) => sendTo.run(refuse),
      openWindow,
      hasWindow: () => !!mainWindow && !mainWindow.isDestroyed(),
      showWindow: () => {
        const win = mainWindow
        if (!win || win.isDestroyed() || !windowShown) return
        // Brought back: a close-on-launch still waiting must not hide or quit it now.
        if (launchCloseTimer) clearTimeout(launchCloseTimer)
        launchCloseTimer = null
        // Hidden by the tray: shown again.
        if (!win.isVisible()) win.show()
        // Its page crashed too often to be loaded again by itself: the user asking for the window is a new try.
        if (win.webContents.isCrashed()) loadPage(win, store.getSettings().theme ?? 'dark')
        if (win.isMinimized()) win.restore()
        win.focus()
      },
      interactive,
      sendOpenApp: (request) => broadcast('launcher:openApp', request),
      quit: () => app.quit(),
      fail: (e) => {
        dialog.showErrorBox("RulZ AI Tools Suite couldn't start", e instanceof Error ? e.message : String(e))
        app.exit(1)
      },
      log: (e) => console.warn(e)
    },
    launchAtStart ?? sendAtStart,
    resident
  )
}

if (primary) {
  main().catch((e) => {
    // Without this no window opens and the process keeps the single-instance lock, so every later launch quits silently.
    dialog.showErrorBox("RulZ AI Tools Suite couldn't start", e instanceof Error ? e.message : String(e))
    app.exit(1)
  })
}
