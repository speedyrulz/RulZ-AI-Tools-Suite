import { Menu, nativeImage, Tray, type MenuItemConstructorOptions } from 'electron'
import { updateCount } from '@shared/arrange'
import { trayMenu, trayTooltip, type TrayMenuLine } from '@shared/tray'
import type { AppView } from '@shared/types'

const DEBOUNCE_MS = 500

export interface TrayIconOptions {
  iconPath: string
  /** The views, the saved order and the apps removed from the jump list (the menu leaves them out too). */
  source(): { views: AppView[]; installedOrder?: string[]; removed: string[] }
  onOpen(): void
  onStart(id: string): void
  onCheck(): void
  onQuit(): void
  log(message: string): void
}

/** The launcher's icon next to the clock: a click opens the launcher, its menu starts apps (see shared/tray.ts). */
export class TrayIcon {
  private tray: Tray | null = null
  private timer: ReturnType<typeof setTimeout> | null = null
  /** The tooltip and menu lines the icon shows now (as JSON): an update that would change nothing leaves the native menu alone. */
  private last: string | null = null

  constructor(private readonly o: TrayIconOptions) {}

  get active(): boolean {
    return !!this.tray && !this.tray.isDestroyed()
  }

  /** Makes the icon. False when it can't be made (no icon file, or Windows refused): the caller must not rely on it. */
  create(): boolean {
    if (this.active) return true
    try {
      const image = nativeImage.createFromPath(this.o.iconPath)
      if (image.isEmpty()) {
        this.o.log(`Tray icon not made: ${this.o.iconPath} gave no image.`)
        return false
      }
      const tray = new Tray(image)
      this.tray = tray
      // A new icon has no menu yet.
      this.last = null
      tray.on('click', () => this.o.onOpen())
      this.update()
      return true
    } catch (e) {
      this.o.log(`Tray icon not made: ${e instanceof Error ? e.message : String(e)}`)
      this.destroy()
      return false
    }
  }

  /** Rebuilds the menu and tooltip a short while from now; calls meanwhile are joined. */
  schedule(): void {
    if (!this.active) return
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => {
      this.timer = null
      this.update()
    }, DEBOUNCE_MS)
  }

  update(): void {
    const tray = this.tray
    if (!tray || tray.isDestroyed()) return
    try {
      const { views, installedOrder, removed } = this.o.source()
      const tooltip = trayTooltip(updateCount(views))
      const lines = trayMenu(views, installedOrder, removed)
      // Every click handler is made from its line alone, so the lines are all that can differ.
      const key = JSON.stringify([tooltip, lines])
      if (key === this.last) return
      tray.setToolTip(tooltip)
      tray.setContextMenu(Menu.buildFromTemplate(lines.map((l) => this.item(l))))
      this.last = key
    } catch (e) {
      this.o.log(`Tray menu not updated: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  destroy(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.last = null
    const tray = this.tray
    this.tray = null
    try {
      if (tray && !tray.isDestroyed()) tray.destroy()
    } catch {
      // Gone already.
    }
  }

  private item(line: TrayMenuLine): MenuItemConstructorOptions {
    switch (line.kind) {
      case 'separator':
        return { type: 'separator' }
      case 'group':
        return { label: line.label, enabled: false }
      case 'app':
        // Windows menus read "&" as the underlined-letter marker; "&&" shows one.
        return { label: line.label.replace(/&/g, '&&'), click: () => this.o.onStart(line.id) }
      case 'action':
        return {
          label: line.label,
          click: () => (line.action === 'open' ? this.o.onOpen() : line.action === 'check' ? this.o.onCheck() : this.o.onQuit())
        }
    }
  }
}
