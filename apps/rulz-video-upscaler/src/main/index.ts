import { existsSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, net, Notification, powerSaveBlocker, protocol, screen, session, shell } from 'electron'
import type { Settings } from '@shared/types'
import { App, type System } from './app'
import { projectArgument, startArguments } from './argument'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { writeAtomic } from './files'
import { FOLDER_NAME } from './folders'
import { registerIpc, STATE_CHANNEL } from './ipc'
import { noteFor, notificationFor } from './jobEnd'
import { keepAwake } from './keepAwake'
import { MEDIA_SCHEME } from './media'
import { quitGuard } from './quit'
import { postJobNote } from './rulzEvents'
import { indexHtmlPath, isTrustedSender, isTrustedUrl, type SenderEventLike, type TrustedPage } from './trust'
import { Runner } from './wangp/run'
import { MIN_HEIGHT, MIN_WIDTH, restoreBounds } from './windowBounds'

const NAME = 'RulZ Video Upscaler'
const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL
/** The guide's comfortable-bg. */
const BACKGROUND = { dark: '#111114', light: '#f3f3f6' } as const

const primary = app.requestSingleInstanceLock(backgroundLockData())
if (!primary) app.quit()

protocol.registerSchemesAsPrivileged([{ scheme: MEDIA_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } }])

let win: BrowserWindow | null = null
let upscaler: App | null = null
/** The person said "Stop and close", or nothing runs any more. */
let mayClose = false
let asking = false
/** Windows is logging off or shutting down: nothing is asked. */
let sessionEnding = false
/** The window is gone and the engine is being ended. */
let leaving = false
/** The person started the app again meanwhile. */
let startAgain = false
/** How many arguments start the app itself: in development its folder is one. */
const OWN = app.isPackaged ? 1 : 2
/** A project that was double-clicked and is not opened yet. */
let given = projectArgument(process.argv, OWN)
/** The first look at the PC is over, so that files can be opened. */
let begun = false

const runner = new Runner()
const awake = keepAwake(
  () => powerSaveBlocker.start('prevent-app-suspension'),
  (id) => powerSaveBlocker.stop(id)
)

const trustedPage = (): TrustedPage => ({
  devUrl: isDev ? process.env.ELECTRON_RENDERER_URL : undefined,
  indexHtml: indexHtmlPath(__dirname)
})

const themeNow = (): 'dark' | 'light' => (nativeTheme.shouldUseDarkColors ? 'dark' : 'light')

function bringForward(): void {
  if (!win || win.isDestroyed()) return
  if (win.isMinimized()) win.restore()
  win.show()
  win.focus()
}

// ---- the window ------------------------------------------------------------------------------------------------------------
const boundsFile = (): string => join(app.getPath('userData'), 'window.json')

function savedBounds(): unknown {
  try {
    return JSON.parse(readFileSync(boundsFile(), 'utf8'))
  } catch {
    return null
  }
}

function openWindow(me: App): void {
  const bounds = restoreBounds(
    savedBounds(),
    screen.getAllDisplays().map((d) => d.workArea)
  )
  const w = new BrowserWindow({
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    minWidth: MIN_WIDTH,
    minHeight: MIN_HEIGHT,
    show: false,
    title: NAME,
    backgroundColor: BACKGROUND[themeNow()],
    autoHideMenuBar: true,
    icon: app.isPackaged ? join(process.resourcesPath, 'icon.ico') : join(app.getAppPath(), 'build', 'icon.png'),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false
    }
  })
  win = w
  w.once('ready-to-show', () => {
    // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work
    if (isBackgroundMode()) w.minimize()
    else if (bounds.maximized) w.maximize()
    else w.show()
  })
  w.on('close', (e) => {
    if (!w.isMinimized()) {
      const now = JSON.stringify({ ...w.getNormalBounds(), maximized: w.isMaximized() })
      void writeAtomic(boundsFile(), now).catch(() => undefined) // not worth a message
    }
    if (mayClose || sessionEnding || isBackgroundMode() || !me.busy) return
    e.preventDefault()
    if (asking) return
    asking = true
    void askToClose(w, me)
      .then((close) => {
        if (!close || w.isDestroyed()) return
        mayClose = true
        w.close()
      })
      .finally(() => (asking = false))
  })
  w.on('session-end', () => {
    sessionEnding = true
    runner.killAllSync()
    me.host.killSync()
  })
  w.on('closed', () => (win = null))
  w.on('focus', () => void me.lookAtResults().catch(() => undefined))
  w.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  w.webContents.on('will-navigate', (e, url) => {
    if (!isTrustedUrl(url, trustedPage())) e.preventDefault()
  })
  w.webContents.on('will-attach-webview', (e) => e.preventDefault())
  if (isDev) {
    w.webContents.on('before-input-event', (e, input) => {
      if (input.type !== 'keyDown' || input.key !== 'F12') return
      w.webContents.toggleDevTools()
      e.preventDefault()
    })
  }
  // preload reads ?theme= before the first paint, so a light theme does not flash dark.
  if (isDev) {
    const url = new URL(process.env.ELECTRON_RENDERER_URL!)
    url.searchParams.set('theme', themeNow())
    void w.loadURL(url.toString())
  } else void w.loadFile(trustedPage().indexHtml, { query: { theme: themeNow() } })
}

/** True when the app may close although something runs. */
async function askToClose(w: BrowserWindow, me: App): Promise<boolean> {
  const render = me.busy === 'render'
  const { response } = await dialog.showMessageBox(w, {
    type: 'question',
    title: NAME,
    message: render ? 'A render is still running.' : 'The engine is still being installed.',
    detail: render
      ? 'If you stop now, the finished parts are kept, and the next start goes on from there.'
      : 'If you stop now, what was downloaded is kept, and the next install goes on from there.',
    buttons: ['Keep going', 'Stop and close'],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })
  return response === 1
}

// ---- start -----------------------------------------------------------------------------------------------------------------
const system: System = {
  async pickFile(title, filters) {
    if (!win) return null
    const r = await dialog.showOpenDialog(win, { title, filters, properties: ['openFile'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  },
  async pickFolder(title, start) {
    if (!win) return null
    const r = await dialog.showOpenDialog(win, { title, defaultPath: start && existsSync(start) ? start : undefined, properties: ['openDirectory', 'createDirectory'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  },
  async saveFile(title, start, filters) {
    if (!win) return null
    const r = await dialog.showSaveDialog(win, { title, filters, defaultPath: start })
    return r.canceled ? null : r.filePath || null
  },
  async confirm({ message, detail, yes, no, careful }) {
    if (!win) return false
    if (!isBackgroundMode()) bringForward() // the question may belong to a double click in Explorer
    const { response } = await dialog.showMessageBox(win, { type: 'question', title: NAME, message, detail, buttons: [yes, no], defaultId: careful ? 1 : 0, cancelId: 1, noLink: true })
    return response === 0
  },
  openPath: (path) => shell.openPath(path),
  showInFolder: (path) => shell.showItemInFolder(path),
  trashItem: (path) => shell.trashItem(path),
  openLink: (url) => shell.openExternal(url),
  keepAwake: (reason, on) => awake.set(reason, on)
}

function videosFolder(): string {
  try {
    return app.getPath('videos')
  } catch {
    return app.getPath('home') // Windows does not know the folder
  }
}

function applyTheme({ theme }: Settings): void {
  nativeTheme.themeSource = theme
  if (win && !win.isDestroyed()) win.setBackgroundColor(BACKGROUND[themeNow()])
}

function openGiven(): void {
  if (!given || !begun || leaving) return
  const path = given
  given = null
  void upscaler?.openGiven(path)
}

async function main(): Promise<void> {
  await app.whenReady()
  app.setAppUserModelId('com.rulz.videoupscaler')
  Menu.setApplicationMenu(null)
  session.defaultSession.setPermissionRequestHandler((_wc, _permission, done) => done(false))
  session.defaultSession.setPermissionCheckHandler(() => false)

  const me = new App({
    version: app.getVersion(),
    dataDir: app.getPath('userData'),
    folders: {
      outputDir: join(videosFolder(), NAME),
      engineDir: join(process.env.LOCALAPPDATA ?? app.getPath('userData'), FOLDER_NAME)
    },
    engineCode: app.isPackaged ? join(process.resourcesPath, 'engine') : join(app.getAppPath(), 'engine'),
    installDir: app.isPackaged ? dirname(process.execPath) : null,
    devPython: app.isPackaged ? null : (process.env.RULZ_UPSCALER_PYTHON ?? null),
    system,
    run: runner.run,
    // Chromium's downloads know the proxy and the certificates of Windows.
    fetch: ((input, init) => net.fetch(input as string, init as RequestInit)) as typeof fetch,
    send: (state) => {
      if (win && !win.isDestroyed()) win.webContents.send(STATE_CHANNEL, state)
    },
    settingsChanged: applyTheme,
    jobEnded: (job) => {
      const note = noteFor(job, Date.now())
      if (note) postJobNote(note)
      const text = notificationFor(job, isBackgroundMode() || !!win?.isFocused())
      if (!text || !Notification.isSupported()) return
      const notification = new Notification(text)
      notification.on('click', bringForward)
      notification.show()
    }
  })
  upscaler = me
  applyTheme(me.settings.get())
  protocol.handle(MEDIA_SCHEME, (request) => me.media.answer(request))
  registerIpc(ipcMain, me.calls, (event) => !!win && !win.isDestroyed() && isTrustedSender(event as SenderEventLike, win.webContents.mainFrame, trustedPage()))
  openWindow(me)
  await me.begin().catch((e) => console.error(`${NAME}: the first look at the engine failed:`, e))
  begun = true
  openGiven()
}

app.on('second-instance', (_e, argv, _cwd, data) => {
  given = projectArgument(argv, OWN) ?? given
  if (leaving) startAgain = true
  else {
    if (!sentInBackground(data)) bringForward()
    openGiven()
  }
})
app.on('window-all-closed', () => app.quit())

const holdQuit = quitGuard(() => app.quit())
app.on('before-quit', (e) => {
  if (!upscaler || sessionEnding) return
  const me = upscaler
  leaving = true
  holdQuit(e, async () => {
    await me.shutdown()
    awake.release()
  })
})
// Whatever is left when the clean-up took too long.
app.on('will-quit', () => {
  runner.killAllSync()
  upscaler?.host.killSync()
  if (startAgain) app.relaunch({ args: startArguments(process.argv, OWN, given) })
})

if (primary) {
  main().catch((e) => {
    console.error(`${NAME} could not start:`, e)
    if (!isBackgroundMode()) dialog.showErrorBox(`${NAME} could not start`, e instanceof Error ? e.message : String(e))
    app.quit()
  })
}
