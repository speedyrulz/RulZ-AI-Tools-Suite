import { join } from 'node:path'
import { BrowserWindow, screen, shell } from 'electron'
import type { ThemeName } from '@shared/types'
import { setQuietWindow } from './ipc'

/** The box is 600 px wide; the window has a transparent margin around it, so the box's shadow shows. */
export const QUICK_BOX_WIDTH = 600
export const QUICK_MARGIN = 24
/** The box's tallest form (the field and 8 rows, see QuickLaunch.tsx); its top stays put while the list changes. */
export const QUICK_BOX_MAX_HEIGHT = 560
/** The field alone (no list): what the window starts with until the page reports its height. */
export const QUICK_BOX_MIN_HEIGHT = 62

export interface QuickBoxOptions {
  isDev: boolean
  theme(): ThemeName
  /** The launcher is quitting for real: the box may close. Otherwise closing it (Alt+F4) only hides it. */
  realQuit(): boolean
  /** Windows is ending the session: nothing may hold it up. */
  sessionEnding(): void
  /** RULZ_QUICK_KEEP_ON_BLUR=1 (tests over CDP): the box stays when it loses the focus. */
  keepOnBlur: boolean
}

/**
 * The quick-launch box: a second window, made the first time it is needed and then only hidden. It is never the main
 * window, its page never asks for the jump list's refusals, and it gets only the app list of the broadcasts.
 */
export class QuickBox {
  private win: BrowserWindow | null = null
  private boxHeight = QUICK_BOX_MIN_HEIGHT
  private ready = false
  private showWhenReady = false

  constructor(private readonly o: QuickBoxOptions) {}

  isVisible(): boolean {
    return !!this.win && !this.win.isDestroyed() && this.win.isVisible()
  }

  /** The shortcut: shows the box, or hides it when it is showing. */
  toggle(): void {
    // Pressed again while the page is still loading for its first show: that show is called off too.
    if (this.isVisible() || this.showWhenReady) this.hide()
    else this.show()
  }

  show(): void {
    const win = this.ensure()
    if (!this.ready) {
      this.showWhenReady = true
      return
    }
    this.place(win)
    win.webContents.send('quick:shown', { theme: this.o.theme() })
    win.show()
    win.focus()
  }

  hide(): void {
    this.showWhenReady = false
    const win = this.win
    if (win && !win.isDestroyed() && win.isVisible()) win.hide()
  }

  /** The page's box height changed (its list grew or shrank). */
  resize(height: number): void {
    if (!Number.isFinite(height)) return
    this.boxHeight = Math.round(Math.max(QUICK_BOX_MIN_HEIGHT, Math.min(QUICK_BOX_MAX_HEIGHT, height)))
    const win = this.win
    if (!win || win.isDestroyed()) return
    const b = win.getBounds()
    win.setBounds({ x: b.x, y: b.y, width: QUICK_BOX_WIDTH + 2 * QUICK_MARGIN, height: this.boxHeight + 2 * QUICK_MARGIN })
  }

  /** Closes it for good (the main window closed for real with the tray off: nothing may keep the launcher alive). */
  destroy(): void {
    const win = this.win
    this.win = null
    this.ready = false
    this.showWhenReady = false
    setQuietWindow(null)
    if (win && !win.isDestroyed()) win.destroy()
  }

  /** On the screen under the mouse: centred across, and with room for the tallest list centred down. */
  private place(win: BrowserWindow): void {
    const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea
    const width = QUICK_BOX_WIDTH + 2 * QUICK_MARGIN
    const tallest = QUICK_BOX_MAX_HEIGHT + 2 * QUICK_MARGIN
    const x = Math.round(area.x + (area.width - width) / 2)
    const y = Math.round(area.y + Math.max(0, (area.height - tallest) / 2))
    const bounds = { x, y, width, height: this.boxHeight + 2 * QUICK_MARGIN }
    // Twice: moving to a display with another scaling, Windows sizes the first call by the old display's scaling.
    win.setBounds(bounds)
    win.setBounds(bounds)
  }

  private ensure(): BrowserWindow {
    if (this.win && !this.win.isDestroyed()) return this.win
    const win = new BrowserWindow({
      width: QUICK_BOX_WIDTH + 2 * QUICK_MARGIN,
      height: this.boxHeight + 2 * QUICK_MARGIN,
      show: false,
      frame: false,
      transparent: true,
      backgroundColor: '#00000000',
      resizable: false,
      minimizable: false,
      maximizable: false,
      fullscreenable: false,
      skipTaskbar: true,
      alwaysOnTop: true,
      hasShadow: false,
      title: 'RulZ AI Tools Suite',
      webPreferences: {
        preload: join(__dirname, '../preload/index.js'),
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true
      }
    })
    this.win = win
    this.ready = false
    setQuietWindow(win)
    win.setAlwaysOnTop(true, 'pop-up-menu')

    win.once('ready-to-show', () => {
      this.ready = true
      if (this.showWhenReady) {
        this.showWhenReady = false
        this.show()
      }
    })
    win.on('blur', () => {
      if (!this.o.keepOnBlur) this.hide()
    })
    // Alt+F4 hides it, unless the launcher is quitting (then it must not hold the quit up).
    win.on('close', (e) => {
      if (this.o.realQuit()) return
      e.preventDefault()
      this.hide()
    })
    win.on('closed', () => {
      if (this.win === win) {
        this.win = null
        this.ready = false
        setQuietWindow(null)
      }
    })
    // A page that crashed would come up empty at each press: the next one makes a new box.
    win.webContents.on('render-process-gone', () => {
      if (this.win === win) this.destroy()
    })
    // Only the session that really ends (a query can be cancelled by the user; see index.ts).
    win.on('session-end', () => this.o.sessionEnding())

    win.webContents.setWindowOpenHandler(({ url }) => {
      if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
      return { action: 'deny' }
    })
    win.webContents.on('will-navigate', (e, url) => {
      if (!this.o.isDev || !url.startsWith(process.env.ELECTRON_RENDERER_URL!)) e.preventDefault()
    })

    const theme = this.o.theme()
    if (this.o.isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL!}?view=quick&theme=${theme}`)
    else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { view: 'quick', theme } })
    return win
  }
}
