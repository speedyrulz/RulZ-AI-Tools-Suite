import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { missingNeeded, worksWithRows } from '@shared/worksWith'
import type { AppView, CatalogApp, InstalledInfo } from '@shared/types'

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

/** Views of the given catalog entries, with the named apps installed (and some of them with their files missing). */
function viewsOf(apps: CatalogApp[], installed: string[] = [], missing: string[] = []): AppView[] {
  return apps.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: installed.includes(app.id) ? INSTALLED : null,
    missing: missing.includes(app.id),
    latest: null,
    latestError: null,
    updateAvailable: false,
    running: false,
    job: null,
    isNew: false,
    lastUsed: null
  }))
}

const views = (installed: string[] = [], missing: string[] = []): AppView[] => viewsOf(CATALOG, installed, missing)

function fake(id: string, over: Partial<CatalogApp> = {}): CatalogApp {
  return { ...CATALOG[0], id, name: id, tagline: '', description: '', category: '', highlights: [], keywords: [], ...over }
}

const ids = (list: AppView[]): string[] => list.map((v) => v.app.id)

describe('the links in the catalog', () => {
  const links = CATALOG.flatMap((app) => (app.worksWith ?? []).map((link) => ({ app, link })))

  it('there are some', () => {
    expect(links.length).toBeGreaterThan(0)
  })

  it('every link goes to an app of the catalog', () => {
    const known = CATALOG.map((a) => a.id)
    for (const { app, link } of links) expect(known, `${app.id} -> ${link.id}`).toContain(link.id)
  })

  it('no app lists itself or the same app twice', () => {
    for (const app of CATALOG) {
      const listed = (app.worksWith ?? []).map((l) => l.id)
      expect(listed, app.id).not.toContain(app.id)
      expect(new Set(listed).size, app.id).toBe(listed.length)
    }
  })

  it('every link has its reverse, and needed is never set on both sides', () => {
    for (const { app, link } of links) {
      const other = CATALOG.find((a) => a.id === link.id)!
      const back = (other.worksWith ?? []).find((l) => l.id === app.id)
      expect(back, `${link.id} should list ${app.id}`).toBeDefined()
      expect(Boolean(link.needed && back?.needed), `${app.id} <-> ${link.id}`).toBe(false)
    }
  })

  it('every line is one short sentence', () => {
    for (const { app, link } of links) {
      const label = `${app.id} -> ${link.id}`
      expect(link.why, label).not.toMatch(/[\r\n]/)
      expect(link.why.trim(), label).not.toBe('')
      expect(link.why, label).toBe(link.why.trim())
      expect(link.why.length, label).toBeLessThanOrEqual(80)
      expect(link.why.endsWith('.'), label).toBe(true)
    }
  })

  it('the coding agent cannot work without LLM Suite', () => {
    const link = CATALOG.find((a) => a.id === 'coding-agent')!.worksWith?.find((l) => l.id === 'llm-suite')
    expect(link?.needed).toBe(true)
  })
})

describe('worksWithRows', () => {
  const all = [fake('a'), fake('b'), fake('c'), fake('d')]
  const app = fake('x', {
    worksWith: [
      { id: 'a', why: 'First.' },
      { id: 'b', why: 'Second.' },
      { id: 'c', why: 'Third, needed.', needed: true },
      { id: 'd', why: 'Fourth.' }
    ]
  })

  it('puts a needed row first and keeps the catalog order of the others', () => {
    const rows = worksWithRows(app, viewsOf(all))
    expect(rows.map((r) => r.view.app.id)).toEqual(['c', 'a', 'b', 'd'])
    expect(rows.map((r) => r.needed)).toEqual([true, false, false, false])
    expect(rows[0].why).toBe('Third, needed.')
  })

  it('keeps the catalog order among several needed rows', () => {
    const two = fake('x', {
      worksWith: [
        { id: 'a', why: 'A.' },
        { id: 'b', why: 'B.', needed: true },
        { id: 'c', why: 'C.', needed: true }
      ]
    })
    expect(worksWithRows(two, viewsOf(all)).map((r) => r.view.app.id)).toEqual(['b', 'c', 'a'])
  })

  it('leaves out an id that no view has', () => {
    const rows = worksWithRows(app, viewsOf([fake('a'), fake('d')]))
    expect(rows.map((r) => r.view.app.id)).toEqual(['a', 'd'])
  })

  it('gives an empty list for an app without links', () => {
    expect(worksWithRows(fake('x'), viewsOf(all))).toEqual([])
  })
})

describe('missingNeeded', () => {
  const all = [fake('a'), fake('b')]
  const app = fake('x', {
    worksWith: [
      { id: 'a', why: 'Needed.', needed: true },
      { id: 'b', why: 'Not needed.' }
    ]
  })

  it('lists a needed app that is not installed, and ignores rows that are not needed', () => {
    expect(ids(missingNeeded(app, viewsOf(all)))).toEqual(['a'])
  })

  it('is empty once the needed app is installed, also with its files missing', () => {
    expect(missingNeeded(app, viewsOf(all, ['a']))).toEqual([])
    expect(missingNeeded(app, viewsOf(all, ['a'], ['a']))).toEqual([])
  })

  it('is empty when the needed app has no view', () => {
    expect(missingNeeded(app, viewsOf([fake('b')]))).toEqual([])
  })

  it('is empty for an app without links', () => {
    expect(missingNeeded(fake('x'), viewsOf(all))).toEqual([])
  })

  it('with the real catalog: the coding agent misses LLM Suite until it is installed', () => {
    const agent = CATALOG.find((a) => a.id === 'coding-agent')!
    const none = views()
    expect(missingNeeded(agent, none)).toEqual([none.find((v) => v.app.id === 'llm-suite')])
    expect(missingNeeded(agent, views(['llm-suite']))).toEqual([])
  })
})
