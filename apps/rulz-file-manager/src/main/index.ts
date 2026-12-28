import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, nativeImage, nativeTheme, screen, session, shell } from 'electron'
import type { Place, PlaceId, Settings, ThemeName } from '@shared/types'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { createFileClipboard } from './clipboard'
import { createDrives } from './drives'
import { nodeFileSystem } from './fileSystem'
import { createHiddenNames, createHiddenPaths } from './hidden'
import { createHandlers, registerIpc, type Handlers } from './ipc'
import { FolderReader } from './listing'
import { OperationQueue } from './operationQueue'
import { Engine } from './operations'
import { folderArgument } from './paths'
import { createRecycleLimits } from './recycleLimits'
import { Searches } from './search'
import { loadSettings, writeAtomic } from './settings'
import { createPowerShell, runProgram } from './systemPrograms'
import { Thumbnails } from './thumbnails'
import { Git } from './git'
import { HELP_URL, indexHtmlPath, isTrustedSender, isTrustedUrl, type SenderEventLike, type TrustedPage } from './trust'
import { FolderWatchers } from './watch'
import { MIN_HEIGHT, MIN_WIDTH, restoreBounds } from './windowBounds'

// Electron's fs without its patches, which would show an .asar file as a folder. Not an import: the bundler does not know it.
const originalFs = createRequire(__filename)('original-fs') as typeof import('node:fs')

const NAME = 'RulZ File Manager'
const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL
/** The guide's comfortable-bg. */
const BACKGROUND: Record<ThemeName, string> = { dark: '#111114', light: '#f3f3f6' }

const primary = app.requestSingleInstanceLock(backgroundLockData())
if (!primary) app.quit()

interface OpenWindow {
  win: BrowserWindow
  startFolder: string
  /** Opened in background mode. */
  background: boolean
  /** The user said "Stop and close", or nothing runs any more. */
  mayClose: boolean
  asking: boolean
}

/** Windows sends it to every window when a drive or another device comes or goes. */
const WM_DEVICECHANGE = 0x0219
let devicesChanged = false

/** By the id of the window's webContents. */
const windows = new Map<number, OpenWindow>()
/** Windows is logging off or shutting down: nothing is asked. */
let sessionEnding = false
/** Every window so far was opened in background mode, so no work of the user can be running. */
let onlyBackground = true

const trustedPage = (): TrustedPage => ({
  devUrl: isDev ? process.env.ELECTRON_RENDERER_URL : undefined,
  indexHtml: indexHtmlPath(__dirname)
})

function send(windowId: number, name: string, payload: unknown): void {
  const wc = windows.get(windowId)?.win.webContents
  if (!wc || wc.isDestroyed()) return
  try {
    wc.send(`files:event.${name}`, payload)
  } catch {
    /* the page is closing */
  }
}

// ---- windows -------------------------------------------------------------------------------------------------------------
const boundsFile = (): string => join(app.getPath('userData'), 'window.json')

function savedBounds(): unknown {
  try {
    return JSON.parse(readFileSync(boundsFile(), 'utf8'))
  } catch {
    return null
  }
}

function saveBounds(win: BrowserWindow): void {
  if (win.isDestroyed() || win.isMinimized()) return
  try {
    writeAtomic(boundsFile(), JSON.stringify({ ...win.getNormalBounds(), maximized: win.isMaximized() }))
  } catch {
    /* not worth a message */
  }
}

function appIcon(): string {
  return app.isPackaged ? join(process.resourcesPath, 'icon.ico') : join(app.getAppPath(), 'build', 'icon.png')
}

function openWindow(startFolder: string, theme: ThemeName, background: boolean, handlers: Handlers, queue: OperationQueue, git: Git): void {
  const bounds = restoreBounds(
    savedBounds(),
    screen.getAllDisplays().map((d) => d.workArea)
  )
  // a further window opens a little beside the one in use
  const from = BrowserWindow.getFocusedWindow() ?? [...windows.values()].at(-1)?.win
  if (from && !from.isDestroyed()) {
    const b = from.getNormalBounds()
    Object.assign(bounds, restoreBounds({ ...b, x: b.x + 32, y: b.y + 32 }, screen.getAllDisplays().map((d) => d.workArea)))
  }
  const win = new BrowserWindow({
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    minWidth: MIN_WIDTH,
    minHeight: MIN_HEIGHT,
    show: false,
    title: NAME,
    backgroundColor: BACKGROUND[theme],
    autoHideMenuBar: true,
    icon: appIcon(),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
      additionalArguments: [`--rulz-version=${app.getVersion()}`]
    }
  })
  const id = win.webContents.id
  const me: OpenWindow = { win, startFolder, background, mayClose: false, asking: false }
  windows.set(id, me)
  onlyBackground &&= background

  win.once('ready-to-show', () => {
    // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work
    if (background) win.minimize()
    else if (bounds.maximized) win.maximize()
    else win.show()
  })
  win.on('close', (e) => {
    saveBounds(win)
    if (me.mayClose || sessionEnding || windows.size > 1 || (!queue.busy && !git.running)) return
    e.preventDefault()
    if (me.asking) return
    me.asking = true
    void (queue.busy ? askToClose(me, queue) : Promise.resolve(true))
      .then(async (close) => {
        if (close && git.running && !win.isDestroyed()) {
          win.hide() // a Git pull ends by itself, mostly in seconds: it is finished, not cut off
          await git.idle()
        }
        if (!close || win.isDestroyed()) return
        me.mayClose = true
        win.close()
      })
      .finally(() => (me.asking = false))
  })
  if (process.platform === 'win32') win.hookWindowMessage(WM_DEVICECHANGE, () => (devicesChanged = true))
  win.on('session-end', () => {
    sessionEnding = true
    queue.cancelAll()
  })
  win.on('closed', () => {
    windows.delete(id)
    handlers.forget(id)
  })
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  win.webContents.on('will-navigate', (e, url) => {
    if (!isTrustedUrl(url, trustedPage())) e.preventDefault()
  })
  win.webContents.on('will-attach-webview', (e) => e.preventDefault())
  if (isDev) {
    win.webContents.on('before-input-event', (e, input) => {
      if (input.type !== 'keyDown' || input.key !== 'F12') return
      win.webContents.toggleDevTools()
      e.preventDefault()
    })
  }
  // the page reads ?theme= for its first paint, so a light theme does not flash dark
  if (isDev) {
    const u = new URL(process.env.ELECTRON_RENDERER_URL!)
    u.searchParams.set('theme', theme)
    void win.loadURL(u.toString())
  } else void win.loadFile(trustedPage().indexHtml, { query: { theme } })
}

/** The last window closes while files are being copied, moved or deleted. True when it may close now. */
async function askToClose(me: OpenWindow, queue: OperationQueue): Promise<boolean> {
  if (me.background) {
    // never a dialog in background mode; work that the user started in another window is finished first
    if (onlyBackground) queue.cancelAll()
    me.win.hide()
    await queue.idle()
    return true
  }
  const { response } = await dialog.showMessageBox(me.win, {
    type: 'question',
    title: NAME,
    message: 'Files are still being copied, moved or deleted.',
    detail: 'If you stop now, what is finished stays, and the rest is left where it is.',
    buttons: ['Keep going', 'Stop and close'],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })
  if (response !== 1) return false
  queue.cancelAll()
  // the step that is running ends first: an old file that is in the Recycle Bin must get its replacement
  const idle = queue.idle().then(() => true)
  for (;;) {
    if (await Promise.race([idle, new Promise<boolean>((r) => setTimeout(() => r(false), 60_000))])) return true
    const again = await dialog.showMessageBox(me.win, {
      type: 'warning',
      title: NAME,
      message: 'The last step is still not finished.',
      detail: 'A drive may be slow or gone. If you close now, a file can be left with a temporary name that starts with "~rulz-".',
      buttons: ['Keep waiting', 'Close anyway'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })
    if (again.response === 1) return true
  }
}

// ---- start ---------------------------------------------------------------------------------------------------------------
function places(): Place[] {
  const wanted: [PlaceId, string][] = [
    ['home', 'Home'],
    ['desktop', 'Desktop'],
    ['downloads', 'Downloads'],
    ['documents', 'Documents'],
    ['pictures', 'Pictures'],
    ['music', 'Music'],
    ['videos', 'Videos']
  ]
  return wanted.flatMap(([id, label]) => {
    try {
      return [{ id, label, path: app.getPath(id) }]
    } catch {
      return [] // Windows does not know this folder
    }
  })
}

type OpenFrom = (argv: readonly string[], cwd: string, background: boolean) => Promise<void>
let started: (open: OpenFrom) => void
/** Opens windows once everything is ready; a second start may come before that. */
const opener = new Promise<OpenFrom>((resolve) => (started = resolve))

async function main(): Promise<void> {
  await app.whenReady()
  app.setAppUserModelId('com.rulz.filemanager')
  Menu.setApplicationMenu(null)
  session.defaultSession.setPermissionRequestHandler((_wc, _permission, answer) => answer(false))
  session.defaultSession.setPermissionCheckHandler(() => false)

  const settings = loadSettings(join(app.getPath('userData'), 'settings.json'))
  nativeTheme.themeSource = settings.get().theme

  const fs = nodeFileSystem(originalFs)
  const powershell = createPowerShell()
  const hiddenNames = createHiddenNames()
  const reader = new FolderReader(fs, hiddenNames)
  const queue = new OperationQueue({ send: (id, progress) => send(id, 'progress', progress) })
  const watchers = new FolderWatchers({
    watch: (folder, changed) => originalFs.watch(folder, { persistent: false }, changed),
    notify: (id, folder) => send(id, 'folder', folder),
    reach: (folder) => fs.stat(folder)
  })
  const engine = new Engine({
    fs,
    trashItem: (path) => shell.trashItem(path),
    recycleLimit: createRecycleLimits({ fs, powershell }),
    releaseFolder: (folder) => watchers.release(folder)
  })

  const git = new Git({ fs, run: runProgram, releaseFolder: (folder) => watchers.release(folder) })
  const handlers = createHandlers({
    fs,
    reader,
    engine,
    queue,
    clipboard: createFileClipboard(powershell),
    watchers,
    searches: new Searches({ fs, hiddenNames, hiddenPaths: createHiddenPaths(powershell) }, (id, batch) => send(id, 'search', batch)),
    thumbnails: new Thumbnails({
      fs,
      make: async (path, size) => {
        const image = await nativeImage.createThumbnailFromPath(path, { width: size, height: size })
        return image.isEmpty() ? null : image.toDataURL()
      }
    }),
    git,
    settings,
    settingsChanged: (next: Settings) => {
      nativeTheme.themeSource = next.theme
      for (const { win } of windows.values()) win.setBackgroundColor(BACKGROUND[next.theme])
    },
    startDrag: async (id, paths, wanted) => {
      const win = windows.get(id)?.win
      if (!win || win.isDestroyed()) return
      // the drag must start while the button is still down: no long wait for a picture
      const own = app.getFileIcon(paths[0], { size: 'normal' }).catch(() => null)
      const found = await Promise.race([own, new Promise<null>((r) => setTimeout(() => r(null), 100))])
      // Electron does nothing at all without a picture
      const icon = found && !found.isEmpty() ? found : nativeImage.createFromPath(appIcon()).resize({ width: 32 })
      if (win.isDestroyed() || !wanted()) return
      if (isBackgroundMode()) {
        // a real drag follows the user's own mouse, and would drop the files where it happens to be
        console.log(`drag not started in background mode: ${JSON.stringify(paths)}`)
        return
      }
      win.webContents.startDrag({ file: paths[0], files: paths, icon })
    },
    viewsChanged: (views) => {
      for (const id of windows.keys()) send(id, 'folder-views', views)
    },
    pinsChanged: (pinned) => {
      for (const id of windows.keys()) send(id, 'pins', pinned)
    },
    problemsLeft: (problems) => {
      const id = [...windows.keys()].at(-1)
      if (id !== undefined) send(id, 'problems', problems)
    },
    places,
    drives: createDrives(powershell, {
      fs,
      devicesChanged: () => {
        const changed = devicesChanged
        devicesChanged = false
        return changed
      }
    }),
    startFolder: (id) => windows.get(id)?.startFolder ?? app.getPath('home'),
    newWindow: (folder) => openWindow(folder, settings.get().theme, isBackgroundMode() && onlyBackground, handlers, queue, git),
    openPath: (path) => shell.openPath(path),
    shortcutTarget: (path) => {
      try {
        return shell.readShortcutLink(path).target || null
      } catch {
        return null
      }
    },
    showInExplorer: (path) => shell.showItemInFolder(path),
    writeText: (text) => clipboard.writeText(text),
    openHelp: () => shell.openExternal(HELP_URL)
  })

  registerIpc(ipcMain, handlers.calls, (event) => {
    const e = event as SenderEventLike & { sender: { id: number } }
    const open = windows.get(e.sender.id)
    return open && isTrustedSender(e, open.win.webContents.mainFrame, trustedPage()) ? e.sender.id : null
  })

  started(async (argv, cwd, background) => {
    // argv: the program, in development also the app's folder, then what the user gave
    const given = folderArgument(argv, cwd, app.isPackaged ? 1 : 2)
    let folder = app.getPath('home')
    if (given) {
      try {
        folder = await reader.folder(given)
      } catch {
        /* not there, or a file: the home folder */
      }
    }
    openWindow(folder, settings.get().theme, background, handlers, queue, git)
  })
}

app.on('second-instance', (_e, argv, cwd, data) => {
  void opener.then((open) => open(argv, cwd, sentInBackground(data))) // the sender's wish, not this copy's own
})

app.on('window-all-closed', () => app.quit())

if (primary) {
  main()
    .then(async () => (await opener)(process.argv, process.cwd(), isBackgroundMode()))
    .catch((e) => {
      console.error(`${NAME} could not start:`, e)
      if (!isBackgroundMode()) dialog.showErrorBox(`${NAME} could not start`, e instanceof Error ? e.message : String(e))
      app.quit()
    })
}
