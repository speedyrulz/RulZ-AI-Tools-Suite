// Tests for the speed fixes of the 2026-12-22 launcher audit in the main process:
// M1 (the covered flag of the window), M4 (the tray icon leaves its menu alone when nothing changed).
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG } from '@shared/catalog'
import type { AppView, InstalledInfo } from '@shared/types'
import { createCoverState } from '../src/main/windowState'

const made = vi.hoisted(() => ({ trays: [] as unknown[], menus: 0, tooltips: [] as string[] }))
vi.mock('electron', () => {
  class Tray {
    destroyed = false
    constructor(public image: unknown) {
      made.trays.push(this)
    }
    on(): void {}
    isDestroyed(): boolean {
      return this.destroyed
    }
    setToolTip(t: string): void {
      made.tooltips.push(t)
    }
    setContextMenu(): void {
      made.menus++
    }
    destroy(): void {
      this.destroyed = true
    }
  }
  return {
    Tray,
    Menu: { buildFromTemplate: (t: unknown) => t },
    nativeImage: { createFromPath: () => ({ isEmpty: () => false }) }
  }
})

const { TrayIcon } = await import('../src/main/trayIcon')

describe('M1: the covered state of the window', () => {
  it('starts not covered, and follows the booleans the page sends', () => {
    const c = createCoverState()
    expect(c.get()).toBe(false)
    c.set(true)
    expect(c.get()).toBe(true)
    c.set(false)
    expect(c.get()).toBe(false)
  })

  it('ignores anything that is not a boolean', () => {
    const c = createCoverState()
    c.set(true)
    for (const v of ['false', 0, 1, null, undefined, {}, [], 'true']) {
      c.set(v)
      expect(c.get()).toBe(true)
    }
  })

  it('reset (show, restore, focus, a new or reloaded page) puts it back to not covered', () => {
    const c = createCoverState()
    c.set(true)
    c.reset()
    expect(c.get()).toBe(false)
  })
})

const INSTALLED = { dir: 'C:\\x', launchPath: 'C:\\x\\a.exe' } as InstalledInfo
function views(installed: string[], updates: string[] = []): AppView[] {
  return CATALOG.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: installed.includes(app.id) ? INSTALLED : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: updates.includes(app.id),
    running: false,
    job: null,
    isNew: false,
    lastUsed: null
  }))
}

describe('M4: the tray icon rebuilds its menu only when a line or the tooltip changed', () => {
  let current: AppView[]
  const make = (): InstanceType<typeof TrayIcon> =>
    new TrayIcon({
      iconPath: 'x.png',
      source: () => ({ views: current, installedOrder: undefined, removed: [] }),
      onOpen: () => undefined,
      onStart: () => undefined,
      onCheck: () => undefined,
      onQuit: () => undefined,
      log: () => undefined
    })
  beforeEach(() => {
    made.trays.length = 0
    made.menus = 0
    made.tooltips.length = 0
    current = views([CATALOG[0].id, CATALOG[1].id])
  })

  it('gives a new icon its menu, and leaves it alone while nothing changed', () => {
    const t = make()
    expect(t.create()).toBe(true)
    expect(made.menus).toBe(1)
    // A change somewhere else (a progress tick, another app's job): the same lines.
    t.update()
    t.update()
    expect(made.menus).toBe(1)
    expect(made.tooltips.length).toBe(1)
  })

  it('rebuilds when an app appears, or the update count changes', () => {
    const t = make()
    t.create()
    current = views([CATALOG[0].id, CATALOG[1].id, CATALOG[2].id])
    t.update()
    expect(made.menus).toBe(2)
    current = views([CATALOG[0].id, CATALOG[1].id, CATALOG[2].id], [CATALOG[0].id])
    t.update()
    expect(made.menus).toBe(3)
    expect(made.tooltips.at(-1)).toContain('1 update')
  })

  it('a new Tray object always gets its menu, even for the same lines', () => {
    const t = make()
    t.create()
    t.destroy()
    expect(t.create()).toBe(true)
    expect(made.trays.length).toBe(2)
    expect(made.menus).toBe(2)
  })
})
