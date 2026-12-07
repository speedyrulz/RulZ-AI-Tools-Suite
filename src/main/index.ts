import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { app, BrowserWindow, dialog, nativeTheme, net, protocol, screen, shell } from 'electron'
import { existsSync } from 'node:fs'
import { findApp } from '@shared/catalog'
import { cleanLaunchData, parseLaunchArg, type LaunchData } from '@shared/launchRequest'
import type { ThemeName } from '@shared/types'
import { AppManager } from './apps'
import { setFetch } from './github'
import { broadcast, handle } from './ipc'
import { hasUserDataDir, JumpList, jumpListArgsPrefix, jumpListItem, jumpListMode } from './jumpList'
import { LaunchRequests } from './launchRequests'
import { latestPhoneApp } from './phoneApp'
import { checkRequirements, installRequirement } from './requirements'
import { checkSelfUpdate, installSelfUpdate, offeredUpdate } from './selfUpdate'
import { Store } from './store'
import { UsageStore } from './usage'
import { cleanWindowState, quitAfterFlush, startBounds, trackWindowState, type StartBounds } from './windowState'

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

// Started from the taskbar's jump list (--rulz-launch=<app>): start that app without a window (see launchRequests.ts).
const launchAtStart = parseLaunchArg(process.argv)

// A second copy hands over to the first (see 'second-instance') and does nothing else. The app to start goes as
// additionalData: Chromium adds and reorders switches in the argv the first copy receives.
const primary = launchAtStart
  ? app.requestSingleInstanceLock({ launch: launchAtStart } satisfies LaunchData)
  : app.requestSingleInstanceLock()
if (!primary) app.quit()

// Listening from the start: a jump list click that arrives while this copy is still starting is held until it is ready.
const requests = new LaunchRequests()
if (primary) app.on('second-instance', (_e, _argv, _cwd, data) => requests.request(cleanLaunchData(data)))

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
  win.once('ready-to-show', () => {
    if (start.maximized) win.maximize()
    win.show()
    // The user types to search right after start.
    win.focus()
  })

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

  // The theme goes in the URL so the first paint already has the right colors.
  if (isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL!}?theme=${theme}`)
  else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { theme } })
  return win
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
  const catalogDir = app.isPackaged ? join(process.resourcesPath, 'catalog') : join(app.getAppPath(), 'catalog')

  const store = new Store(userData)
  await store.init()
  const usage = new UsageStore(join(userData, 'usage.json'))
  await usage.init()
  let jumpList: JumpList | null = null
  const apps = new AppManager({
    store,
    usage,
    catalogDir,
    // Not in a dev run (unless RULZ_CATALOG_CACHE=1): a fetched copy would hide edits made to catalog/ here.
    catalogCacheDir: app.isPackaged || process.env.RULZ_CATALOG_CACHE === '1' ? join(userData, 'catalog-cache') : undefined,
    launcherVersion: app.getVersion(),
    downloadsDir: join(app.getPath('temp'), 'RulZ AI Tools Suite'),
    iconsDir: join(userData, 'icons'),
    emitApps: (list) => {
      broadcast('apps:changed', list)
      // A start, install, uninstall or cleared history changes what the jump list holds.
      jumpList?.schedule()
    },
    emitJob: (job) => broadcast('job:update', job),
    emitLog: (lines) => broadcast('job:log', lines)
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

  // ---- IPC ----
  handle('app:info', () => ({ version: app.getVersion(), userData, platform: process.platform }))
  handle('settings:get', () => store.getSettings())
  handle('settings:launchOption', (appId, optionId, on) => store.setLaunchOption(appId, optionId, on))
  handle('settings:update', async (patch) => {
    const next = await store.updateSettings(patch)
    if (patch.theme) applyTheme(mainWindow, patch.theme)
    if ('liveReadme' in patch) apps.settingsChanged()
    // "My apps" in the jump list follows the saved order.
    if ('installedOrder' in patch) jumpList?.schedule()
    return next
  })
  handle('dialog:pickFolder', async ({ title, defaultPath }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, defaultPath, properties: ['openDirectory', 'createDirectory'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  handle('shell:openExternal', async (url) => {
    if (!/^https?:\/\//i.test(url)) throw new Error('Only web links can be opened.')
    await shell.openExternal(url)
  })

  handle('apps:list', () => apps.views())
  handle('apps:refresh', async () => {
    await apps.refreshLatest(true)
    return apps.views()
  })
  handle('apps:markSeen', (id) => apps.markSeen(id))
  handle('apps:readme', (id) => apps.readme(id, store.getSettings().liveReadme))
  handle('apps:defaultDir', (id) => apps.defaultDir(id))
  handle('apps:install', (id, opts) => apps.install(id, opts))
  handle('apps:update', (id) => apps.update(id))
  handle('apps:repair', (id) => apps.repair(id))
  handle('apps:cancel', (id) => apps.cancel(id))
  handle('apps:launch', async (id) => {
    await apps.launch(id)
    // The app runs on its own, so the launcher can go. Not while an install is still running: quitting would cancel it.
    if (store.getSettings().closeOnLaunch && !apps.hasActiveJobs()) setTimeout(() => app.quit(), 800)
  })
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
  handle('apps:log', (id) => apps.getLog(id))

  handle('phone:latest', (id) => latestPhoneApp(id))

  handle('self:check', (force) => checkSelfUpdate(store, !!force).catch(() => null))
  handle('self:install', async (u) => {
    try {
      // Installs the update this process found on GitHub; the window only says which one.
      const known = offeredUpdate(u.tag)
      if (!known) throw new Error('Check for updates again, then update.')
      await installSelfUpdate(known, (f) => broadcast('self:progress', f), () => apps.activeJobNames())
    } catch (e) {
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
  let quitting = false
  const confirmQuit = (): boolean => {
    if (quitting || !apps.hasActiveJobs()) return true
    const names = apps.activeJobNames()
    const options: Electron.MessageBoxSyncOptions = {
      type: 'warning',
      title: 'RulZ AI Tools Suite',
      message: `${names.join(', ')} ${names.length > 1 ? 'are' : 'is'} still being installed or updated.`,
      detail: 'Quitting now cancels it. You can install or repair it again later.',
      buttons: ['Keep installing', 'Cancel install and quit'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    }
    const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : null
    const choice = win ? dialog.showMessageBoxSync(win, options) : dialog.showMessageBoxSync(options)
    if (choice !== 1) return false
    quitting = true
    void apps.cancelAll().finally(() => app.quit())
    return false
  }
  app.on('before-quit', (e) => {
    if (!confirmQuit()) e.preventDefault()
  })

  // Saves the window's place; there is none while the launcher only starts an app from the jump list.
  let tracker: { flush(): Promise<void> } | null = null
  /** Set once the window has shown itself (it focuses itself then; bringing it forward before would show it blank). */
  let windowShown = false

  /** The window and everything that comes with it. Once: every path that shows the launcher comes here. */
  const openWindow = (): void => {
    if (mainWindow) return
    const start = startBounds(
      store.getSettings().windowState,
      screen.getAllDisplays().map((d) => d.workArea)
    )
    const win = createWindow(theme, start)
    mainWindow = win
    win.once('ready-to-show', () => {
      windowShown = true
    })
    void apps.detectInstalls().then(() => {
      if (store.getSettings().checkUpdatesOnStart) void apps.refreshLatest(false)
      // Newer READMEs and screenshots follow their own setting (the update check runs this too, sharing the request).
      else void apps.syncCatalog(false)
    })
    win.on('close', (e) => {
      if (!confirmQuit()) e.preventDefault()
    })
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
        Promise.all([tracker?.flush(), usage.flush()])
          .then(() => new Promise<void>((resolve) => setImmediate(resolve)))
          .then(() => jumpList?.flush()),
      () => app.exit(0)
    )
  )
  app.on('window-all-closed', () => app.quit())

  // A normal start opens the window. A start from the jump list starts its app without one (see launchRequests.ts),
  // and the requests of second copies held since the start are handled now.
  requests.start(
    {
      launch: (id) => apps.launch(id),
      openWindow,
      hasWindow: () => !!mainWindow && !mainWindow.isDestroyed(),
      showWindow: () => {
        const win = mainWindow
        if (!win || win.isDestroyed() || !windowShown) return
        if (win.isMinimized()) win.restore()
        win.focus()
      },
      sendOpenApp: (request) => broadcast('launcher:openApp', request),
      quit: () => app.quit(),
      fail: (e) => {
        dialog.showErrorBox("RulZ AI Tools Suite couldn't start", e instanceof Error ? e.message : String(e))
        app.exit(1)
      },
      log: (e) => console.warn(e)
    },
    launchAtStart
  )
}

if (primary) {
  main().catch((e) => {
    // Without this no window opens and the process keeps the single-instance lock, so every later launch quits silently.
    dialog.showErrorBox("RulZ AI Tools Suite couldn't start", e instanceof Error ? e.message : String(e))
    app.exit(1)
  })
}
