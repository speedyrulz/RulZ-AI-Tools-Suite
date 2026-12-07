import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { START_PATHS, showStartHere, startPathRows } from '@shared/startPaths'
import type { AppView, InstalledInfo } from '@shared/types'

const INSTALLED: InstalledInfo = {
  dir: 'C:\\Apps\\x',
  launchPath: 'C:\\Apps\\x\\x.exe',
  launchArgs: [],
  version: 'v1.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-11-01T00:00:00Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false
}

/** The real catalog, with the named apps installed. */
function views(installed: string[] = []): AppView[] {
  return CATALOG.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: installed.includes(app.id) ? INSTALLED : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: false,
    running: false,
    job: null,
    isNew: false,
    lastUsed: null
  }))
}

describe('the start paths', () => {
  it('have their own ids', () => {
    const idList = START_PATHS.map((p) => p.id)
    expect(idList.length).toBeGreaterThan(0)
    expect(new Set(idList).size).toBe(idList.length)
  })

  it('use apps of the catalog, two to four per path, none twice', () => {
    const known = CATALOG.map((a) => a.id)
    for (const path of START_PATHS) {
      const stepIds = path.steps.map((s) => s.id)
      for (const id of stepIds) expect(known, `${path.id} -> ${id}`).toContain(id)
      expect(stepIds.length, path.id).toBeGreaterThanOrEqual(2)
      expect(stepIds.length, path.id).toBeLessThanOrEqual(4)
      expect(new Set(stepIds).size, path.id).toBe(stepIds.length)
    }
  })

  it('have short texts', () => {
    for (const path of START_PATHS) {
      expect(path.title.trim(), path.id).not.toBe('')
      expect(path.title.length, path.id).toBeLessThanOrEqual(28)
      expect(path.line.trim(), path.id).not.toBe('')
      expect(path.line.length, path.id).toBeLessThanOrEqual(70)
      expect(path.line.endsWith('.'), path.id).toBe(true)
      for (const step of path.steps) {
        expect(step.role.trim(), `${path.id} ${step.id}`).not.toBe('')
        expect(step.role.length, `${path.id} ${step.id}`).toBeLessThanOrEqual(18)
        expect(step.role.includes('.'), `${path.id} ${step.id}`).toBe(false)
      }
    }
  })
})

describe('startPathRows', () => {
  it('gives every path with all its steps in order', () => {
    const rows = startPathRows(views())
    expect(rows.map((r) => r.path)).toEqual(START_PATHS)
    for (const row of rows) {
      expect(row.steps.map((s) => s.view.app.id)).toEqual(row.path.steps.map((s) => s.id))
      expect(row.steps.map((s) => s.role)).toEqual(row.path.steps.map((s) => s.role))
    }
  })

  it('leaves out a step whose app is not in the list, and drops a path left with fewer than two', () => {
    for (const path of START_PATHS) {
      for (const gone of path.steps.map((s) => s.id)) {
        const remaining = path.steps.map((s) => s.id).filter((id) => id !== gone)
        const row = startPathRows(views().filter((v) => v.app.id !== gone)).find((r) => r.path.id === path.id)
        if (remaining.length >= 2) expect(row?.steps.map((s) => s.view.app.id), `${path.id} - ${gone}`).toEqual(remaining)
        else expect(row, `${path.id} - ${gone}`).toBeUndefined()
      }
    }
  })

  it('drops a path of which only one app is left in the list', () => {
    for (const path of START_PATHS) {
      for (const only of path.steps.map((s) => s.id)) {
        const left = views().filter((v) => v.app.id === only || !path.steps.some((s) => s.id === v.app.id))
        expect(startPathRows(left).find((r) => r.path.id === path.id), `${path.id} + ${only}`).toBeUndefined()
      }
    }
  })
})

describe('showStartHere', () => {
  it('shows with the whole catalog and nothing installed, a blank search too', () => {
    expect(showStartHere(views(), 'all', '')).toBe(true)
    expect(showStartHere(views(), 'all', '   ')).toBe(true)
  })

  it('does not show once an app is installed', () => {
    expect(showStartHere(views(['image-grid']), 'all', '')).toBe(false)
  })

  it('does not show under another chip', () => {
    expect(showStartHere(views(), 'installed', '')).toBe(false)
    expect(showStartHere(views(), 'updates', '')).toBe(false)
    expect(showStartHere(views(), 'cat:Training', '')).toBe(false)
  })

  it('does not show while searching', () => {
    expect(showStartHere(views(), 'all', 'lora')).toBe(false)
  })

  it('does not show with no apps', () => {
    expect(showStartHere([], 'all', '')).toBe(false)
  })
})
