import { randomBytes } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import { app, BrowserWindow, dialog, ipcMain, nativeImage, screen, shell, type WebContents } from 'electron'
import { FLOW_CHANNELS, type FolderPurpose } from '@shared/flow/window'
import type { ThemeName } from '@shared/types'
import { isBackgroundMode, showAtStart } from './backgroundMode'
import type { Flow } from './flow'
import { freeMb, GpuFacts } from './flowFacts'
import { findPicture, ResultCache, RunCache, ThumbCache, type Picture } from './flowFiles'
import { FlowNotices } from './flowNotices'
import { runOptions } from './flowOptions'
import { flowHandlers, FlowService, type JobAppEntry } from './flowService'
import { FlowSettingsStore } from './flowSettings'
import { FlowWatch } from './flowWatch'
import { keepApart } from './ipc'

// The Workflows window of RulZ AI Studio (docs/workflow-pilot-plan.md, "The window"): one at most, with its own page
// (flow.html) and its own preload, which gives it `window.flow` and nothing else. Its IPC, its pictures (rulz://flow/...)
// and the notices of the runs are set up here. Closing it touches no run.

export const FLOW_TITLE = 'RulZ AI Studio: Workflows'
const BACKGROUND: Record<ThemeName, string> = { dark: '#050505', light: '#ffffff' }
const THUMB_PX = 512

export interface WorkflowsOptions {
  isDev: boolean
  userData: string
  documents: string
  flow: Flow
  jobApps(): JobAppEntry[]
  installed: ConstructorParameters<typeof FlowService>[0]['installed']
  isBusy(appId: string): boolean
  launch(appId: string): Promise<void>
  /** A Windows notification; its click opens the Workflows window. */
  notify(title: string, body: string, onClick: () => void): void
  log(line: string): void
}

export interface Workflows {
  open(): Promise<void>
  close(): void
  /** The answer to a rulz://flow/... request. */
  picture(url: string): Promise<Response>
  /** The notices of the runs, from now on until dispose. */
  startNotices(): void
  dispose(): void
}

/** A copy of a picture at most 512 pixels on its longer side, made in main; null when Electron cannot read the file. */
async function makeThumb(file: string, type: string): Promise<{ type: string; body: Buffer } | null> {
  // The shell's thumbnail first: it is made outside this thread, also for WebP where Windows has the codec.
  let image = await nativeImage.createThumbnailFromPath(file, { width: THUMB_PX, height: THUMB_PX }).catch(() => null)
  if (!image || image.isEmpty()) {
    if (type !== 'image/png' && type !== 'image/jpeg') return null
    image = nativeImage.createFromPath(file)
    if (image.isEmpty()) return null
  }
  const { width, height } = image.getSize()
  if (Math.max(width, height) > THUMB_PX) image = image.resize(width >= height ? { width: THUMB_PX, quality: 'good' } : { height: THUMB_PX, quality: 'good' })
  return type === 'image/jpeg' ? { type, body: image.toJPEG(85) } : { type: 'image/png', body: image.toPNG() }
}

export function pictureResponse(p: Picture): Response {
  const headers = { 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'private, max-age=3600' }
  // (a picture that is not there yet may be there a moment later: a 404 is never kept)
  if (p.status === 404) return new Response('Not found', { status: 404, headers: { 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-store', 'Content-Type': 'text/plain' } })
  const typed = { ...headers, 'Content-Type': p.type }
  if (p.body) return new Response(new Uint8Array(p.body), { headers: typed })
  return new Response(Readable.toWeb(createReadStream(p.file)) as ReadableStream, { headers: typed })
}

/** Both addresses are of one origin (scheme, host and port); false when either is not an address. */
export function sameOrigin(url: string, base: string): boolean {
  try {
    return new URL(url).origin === new URL(base).origin
  } catch {
    return false
  }
}

/**
 * Nothing is looked for while the Workflows window is minimized: every change would make its page read everything again and
 * ask nvidia-smi for the cards, for hours while a workflow runs. Electron does not tell the page that it is minimized
 * (its visibilityState stays 'visible' on Windows), so the pause is here. Back on the screen, the page reads everything
 * once. The notices do not depend on this: they have a timer of their own (FlowNotices).
 */
export function restWhileMinimized(w: Pick<BrowserWindow, 'on'>, watch: Pick<FlowWatch, 'running' | 'start' | 'stop'>, readAll: () => void): void {
  const back = (): void => {
    if (watch.running) return
    watch.start()
    readAll()
  }
  w.on('minimize', () => watch.stop())
  w.on('restore', back)
  // (also when a restore was not told)
  w.on('focus', back)
}

const FOLDER_TITLES: Record<FolderPurpose, string> = {
  source: 'Choose the folder with the pictures to collect',
  references: 'Choose a folder of reference photos',
  runs: 'Choose where new workflows are saved'
}

export function setUpWorkflows(o: WorkflowsOptions): Workflows {
  const token = randomBytes(16).toString('hex')
  const settings = new FlowSettingsStore({ userData: o.userData, documents: o.documents })
  const results = new ResultCache()
  const thumbs = new ThumbCache()
  const loaded = new RunCache()
  const gpus = new GpuFacts()
  let win: BrowserWindow | null = null
  const live = (): BrowserWindow | null => (win && !win.isDestroyed() ? win : null)

  const watch = new FlowWatch({
    userData: o.userData,
    runs: () => o.flow.runs(),
    alive: () => o.flow.alive(),
    emit: (change) => live()?.webContents.send(FLOW_CHANNELS.changed, change)
  })

  const service = new FlowService({
    flow: o.flow,
    settings,
    token,
    results,
    loaded,
    gpus: () => gpus.get(),
    freeMb,
    jobApps: o.jobApps,
    installed: o.installed,
    isBusy: o.isBusy,
    options: (job, kind) => runOptions(job, kind),
    pickFolder: async (purpose) => {
      const parent = live()
      const options: Electron.OpenDialogOptions = { title: FOLDER_TITLES[purpose], properties: ['openDirectory', 'createDirectory'] }
      const r = parent ? await dialog.showOpenDialog(parent, options) : await dialog.showOpenDialog(options)
      return r.canceled ? null : (r.filePaths[0] ?? null)
    },
    openPath: (path) => shell.openPath(path),
    launch: o.launch,
    onSettings: (s) => live()?.setBackgroundColor(BACKGROUND[s.theme]),
    log: o.log
  })

  // The window's own page only: its main frame, not a frame inside it.
  const isFlow = (event: { sender: unknown; senderFrame?: unknown }): boolean => {
    const w = live()
    if (!w || event.sender !== (w.webContents as WebContents)) return false
    // (by the frame's numbers: two WebFrameMain objects may stand for one frame, Electron's docs on routingId)
    const f = event.senderFrame as { processId?: number; routingId?: number } | null | undefined
    const main = w.webContents.mainFrame
    return !!f && f.processId === main.processId && f.routingId === main.routingId
  }
  for (const [channel, handler] of flowHandlers(service, isFlow)) ipcMain.handle(channel, (e, ...args) => handler(e, ...args))

  const create = async (): Promise<void> => {
    const { theme } = await settings.view()
    // (another open may have made it while the settings were read)
    if (live()) return
    const area = screen.getPrimaryDisplay().workAreaSize
    const w = new BrowserWindow({
      width: Math.max(1024, Math.min(1280, area.width)),
      height: Math.max(700, Math.min(820, area.height)),
      minWidth: 1024,
      minHeight: 700,
      show: false,
      title: FLOW_TITLE,
      backgroundColor: BACKGROUND[theme],
      autoHideMenuBar: true,
      ...(app.isPackaged ? {} : { icon: join(__dirname, '../../build/icon.png') }),
      webPreferences: {
        preload: join(__dirname, '../preload/flow.js'),
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true
      }
    })
    win = w
    keepApart(w)
    w.removeMenu()
    // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
    w.once('ready-to-show', () => showAtStart(w, { background: isBackgroundMode(), maximized: false }))
    w.on('page-title-updated', (e) => e.preventDefault())
    w.webContents.setWindowOpenHandler(({ url }) => {
      if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
      return { action: 'deny' }
    })
    w.webContents.on('will-navigate', (e, url) => {
      if (!o.isDev || !sameOrigin(url, process.env.ELECTRON_RENDERER_URL!)) e.preventDefault()
    })
    w.webContents.on('before-input-event', (e, input) => {
      if (input.type === 'keyDown' && (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i'))) {
        w.webContents.toggleDevTools()
        e.preventDefault()
      }
    })
    restWhileMinimized(w, watch, () => live()?.webContents.send(FLOW_CHANNELS.changed, { overview: true, run: null }))
    w.on('closed', () => {
      if (win === w) win = null
      watch.stop()
    })
    if (o.isDev) void w.loadURL(`${process.env.ELECTRON_RENDERER_URL!}/flow.html?theme=${theme}`)
    else void w.loadFile(join(__dirname, '../renderer/flow.html'), { query: { theme } })
    watch.start()
  }

  let opening: Promise<void> | null = null
  const open = async (): Promise<void> => {
    const w = live()
    if (w) {
      // A second open brings the first forward (not in front of the user's work in background mode).
      if (isBackgroundMode()) return
      if (w.isMinimized()) w.restore()
      w.show()
      w.focus()
      return
    }
    opening ??= create().finally(() => {
      opening = null
    })
    return opening
  }

  const notices = new FlowNotices({
    runs: () => o.flow.runs(),
    notify: (n) => o.notify(n.title, n.body, () => void open().catch((e: unknown) => o.log(`Workflows window: ${String(e)}`))),
    log: o.log
  })

  return {
    open,
    close: () => live()?.close(),
    picture: async (url) => pictureResponse(await findPicture(new URL(url), { token, runs: () => o.flow.runs(), results, loaded, thumb: (file, type) => thumbs.get(file, () => makeThumb(file, type)) })),
    startNotices: () => notices.start(),
    dispose: () => {
      notices.dispose()
      watch.stop()
    }
  }
}
