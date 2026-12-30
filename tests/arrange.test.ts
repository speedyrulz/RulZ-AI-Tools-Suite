import { describe, expect, it } from 'vitest'
import { arrangeHome, categoryOrder, cleanOrder, cleanSort, homeCounts, homeOrder, moveInOrder, neighbors } from '@shared/arrange'
import { CATALOG, CATEGORIES } from '@shared/catalog'
import { rankBySearch, searchScore } from '@shared/search'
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

/** The real catalog, with the named apps installed (and some of them behind their latest release). */
function views(installed: string[] = [], updates: string[] = []): AppView[] {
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

const ids = (list: AppView[]): string[] => list.map((v) => v.app.id)

describe('categories', () => {
  it('every app is in a category the home page knows, each with a description', () => {
    const names = CATEGORIES.map((c) => c.name)
    expect(new Set(names).size).toBe(names.length)
    for (const app of CATALOG) expect(names, app.id).toContain(app.category)
    for (const c of CATEGORIES) expect(c.blurb).toBeTruthy()
  })

  it('lists them in the catalog order, an unknown one last, an empty one not at all', () => {
    const all = views()
    expect(categoryOrder(all)).toEqual(CATEGORIES.map((c) => c.name))
    const odd = [{ ...all[0], app: { ...all[0].app, category: 'Audio' } }, ...all.filter((v) => v.app.category === 'LLM')]
    expect(categoryOrder(odd)).toEqual(['LLM', 'Audio'])
  })

  it('counts the apps per chip', () => {
    const c = homeCounts(views(['llm-suite', 'image-grid'], ['image-grid', 'rulz-trainer']))
    expect(c.all).toBe(CATALOG.length)
    expect(c.installed).toBe(2)
    // An update only counts for an app that is installed.
    expect(c.updates).toBe(1)
    expect(c.categories.reduce((n, x) => n + x.count, 0)).toBe(CATALOG.length)
    expect(c.categories.find((x) => x.name === 'Video')?.count).toBe(2)
  })
})

describe('arrangeHome', () => {
  it('with nothing installed, shows one section per category and every app once', () => {
    const sections = arrangeHome(views(), 'all', '')
    expect(sections.map((s) => s.title)).toEqual(CATEGORIES.map((c) => c.name))
    expect(sections.every((s) => !!s.blurb)).toBe(true)
    expect(sections.flatMap((s) => ids(s.views)).sort()).toEqual(CATALOG.map((a) => a.id).sort())
  })

  it('puts the installed apps in their own section first and leaves them out of the categories', () => {
    const sections = arrangeHome(views(['coding-agent', 'rulz-trainer']), 'all', '')
    expect(sections[0].title).toBe('Installed')
    // Catalog order inside a section.
    expect(ids(sections[0].views)).toEqual(['rulz-trainer', 'coding-agent'])
    const rest = sections.slice(1).flatMap((s) => ids(s.views))
    expect(rest).not.toContain('coding-agent')
    expect(rest).not.toContain('rulz-trainer')
    expect(rest.length).toBe(CATALOG.length - 2)
  })

  it('leaves out a category whose apps are all installed', () => {
    const one = arrangeHome(views(['clip-extractor']), 'all', '')
    expect(ids(one.find((s) => s.title === 'Video')!.views)).toEqual(['rulz-video-upscaler'])
    const sections = arrangeHome(views(['clip-extractor', 'rulz-video-upscaler']), 'all', '')
    expect(sections.map((s) => s.title)).not.toContain('Video')
    expect(arrangeHome(views(CATALOG.map((a) => a.id)), 'all', '').map((s) => s.title)).toEqual(['Installed'])
  })

  it('a category filter lists the whole category, installed apps first', () => {
    const [section, ...more] = arrangeHome(views(['image-grid']), 'cat:Images', '')
    expect(more).toEqual([])
    expect(section.title).toBe('Images')
    expect(ids(section.views)[0]).toBe('image-grid')
    expect(section.views.every((v) => v.app.category === 'Images')).toBe(true)
    expect(section.views.length).toBe(CATALOG.filter((a) => a.category === 'Images').length)
  })

  it('the Installed and Updates filters list their apps without a heading', () => {
    const all = views(['llm-suite', 'image-grid'], ['image-grid'])
    expect(arrangeHome(all, 'installed', '')).toMatchObject([{ title: null }])
    expect(ids(arrangeHome(all, 'installed', '')[0].views).sort()).toEqual(['image-grid', 'llm-suite'])
    expect(ids(arrangeHome(all, 'updates', '')[0].views)).toEqual(['image-grid'])
    expect(arrangeHome(views(), 'installed', '')).toEqual([])
    expect(arrangeHome(views(), 'updates', '')).toEqual([])
  })

  it('a search lists its matches in one block, best match first', () => {
    const all = views(['llm-suite'])
    const [section, ...more] = arrangeHome(all, 'all', 'image')
    expect(more).toEqual([])
    expect(section.id).toBe('results')
    expect(section.title).toBeNull()
    // The order is the search module's ranking, whatever is installed.
    expect(ids(section.views)).toEqual(ids(rankBySearch(all, 'image', (v) => v.app)))
    const scores = section.views.map((v) => searchScore(v.app, 'image')!)
    expect(scores).toEqual([...scores].sort((a, b) => a - b))
    // Both kinds are there (Rulz Training Captioner only has "image" in its text), and every name match comes first.
    const inName = section.views.map((v) => v.app.name.toLowerCase().includes('image'))
    expect(inName).toContain(true)
    expect(inName).toContain(false)
    expect(inName.lastIndexOf(true)).toBeLessThan(inName.indexOf(false))
    expect(ids(section.views)).toContain('image-grid')
    expect(ids(section.views)).toContain('training-captioner')
    expect(arrangeHome(views(), 'all', 'no such app anywhere')).toEqual([])
  })

  it('a search ignores the saved order and the sections, and a blank search is no search', () => {
    expect(ids(arrangeHome(views(), 'all', 'lora').flatMap((s) => s.views)).slice(0, 3)).toEqual(['rulz-trainer', 'music-trainer', 'llm-trainer'])
    expect(arrangeHome(views(), 'all', '   ').length).toBeGreaterThan(1)
  })

  it('a search and a filter both apply', () => {
    const found = arrangeHome(views(), 'cat:LLM', 'image').flatMap((s) => s.views)
    expect(found.every((v) => v.app.category === 'LLM')).toBe(true)
    const all = views(['image-grid', 'llm-suite'], ['image-grid'])
    expect(ids(arrangeHome(all, 'installed', 'grid').flatMap((s) => s.views))).toEqual(['image-grid'])
    expect(arrangeHome(all, 'installed', 'tournament')).toEqual([])
    expect(ids(arrangeHome(all, 'updates', 'image').flatMap((s) => s.views))).toEqual(['image-grid'])
    expect(arrangeHome(all, 'updates', 'llm')).toEqual([])
  })

  it('a category nobody is in lists nothing', () => {
    expect(arrangeHome(views(), 'cat:Nope', '')).toEqual([])
    expect(arrangeHome(views(), 'cat:Nope', 'image')).toEqual([])
  })

  it('an update for an app that is not installed is not an update to show', () => {
    const all = views(['llm-suite'], ['llm-suite', 'rulz-trainer'])
    expect(homeCounts(all).updates).toBe(1)
    expect(ids(arrangeHome(all, 'updates', '')[0].views)).toEqual(['llm-suite'])
  })

  it('gives every section its own id, whatever is installed', () => {
    for (const installed of [[], ['llm-suite', 'image-grid'], CATALOG.map((a) => a.id)]) {
      const sectionIds = arrangeHome(views(installed), 'all', '').map((s) => s.id)
      expect(new Set(sectionIds).size).toBe(sectionIds.length)
    }
  })

  it('gives Previous / Next the order of the home page', () => {
    const order = homeOrder(views(['hf-manager']))
    expect(order[0]).toBe('hf-manager')
    expect(new Set(order).size).toBe(order.length)
    expect([...order].sort()).toEqual(CATALOG.map((a) => a.id).sort())
    // With everything installed there is one section, in catalog order.
    expect(homeOrder(views(CATALOG.map((a) => a.id)))).toEqual(CATALOG.map((a) => a.id))
  })
})

describe('neighbors', () => {
  it('steps through the list and goes round at the ends', () => {
    const order = ['a', 'b', 'c']
    expect(neighbors(order, 'b')).toEqual({ previous: 'a', next: 'c' })
    expect(neighbors(order, 'a')).toEqual({ previous: 'c', next: 'b' })
    expect(neighbors(order, 'c')).toEqual({ previous: 'b', next: 'a' })
    expect(neighbors(['a', 'b'], 'a')).toEqual({ previous: 'b', next: 'b' })
  })

  it('has nowhere to go from a single app or an unknown one', () => {
    expect(neighbors(['a'], 'a')).toBeNull()
    expect(neighbors([], 'a')).toBeNull()
    expect(neighbors(['a', 'b'], 'z')).toBeNull()
  })
})

describe('catalog text', () => {
  it('keeps taglines short enough for two lines on a card', () => {
    for (const app of CATALOG) expect(app.tagline.length, `${app.id}: "${app.tagline}"`).toBeLessThanOrEqual(72)
  })
})

describe('saved order of the installed apps', () => {
  const some = ['llm-suite', 'image-grid', 'hf-manager']
  const installedIds = (order?: string[]): string[] => ids(arrangeHome(views(some), 'all', '', order)[0].views)

  it('sorts the installed section by it; apps not in it follow in catalog order', () => {
    const catalogOrder = CATALOG.map((a) => a.id).filter((id) => some.includes(id))
    expect(installedIds()).toEqual(catalogOrder)
    expect(installedIds(['hf-manager', 'llm-suite', 'image-grid'])).toEqual(['hf-manager', 'llm-suite', 'image-grid'])
    // image-grid is newly installed (not listed), ids that are not installed are ignored.
    expect(installedIds(['hf-manager', 'rulz-trainer', 'llm-suite'])).toEqual(['hf-manager', 'llm-suite', 'image-grid'])
    expect(installedIds([])).toEqual(catalogOrder)
  })

  it('applies to the Installed filter, a category filter (installed first) and Previous / Next', () => {
    const order = ['hf-manager', 'image-grid', 'llm-suite']
    expect(ids(arrangeHome(views(some), 'installed', '', order)[0].views)).toEqual(order)
    expect(homeOrder(views(some), order).slice(0, 3)).toEqual(order)
    const cat = CATALOG.find((a) => a.id === 'hf-manager')!.category
    const inCat = ids(arrangeHome(views(some), `cat:${cat}`, '', order)[0].views)
    expect(inCat.filter((id) => some.includes(id))).toEqual(order.filter((id) => inCat.includes(id)))
    expect(inCat.slice(0, inCat.filter((id) => some.includes(id)).length).every((id) => some.includes(id))).toBe(true)
  })

  it('leaves search results alone', () => {
    const plain = ids(arrangeHome(views(some), 'all', 'image', undefined).flatMap((s) => s.views))
    expect(ids(arrangeHome(views(some), 'all', 'image', ['image-grid', 'hf-manager']).flatMap((s) => s.views))).toEqual(plain)
  })
})

describe('moveInOrder', () => {
  it('moves one app to the place it ends up in', () => {
    const shown = ['a', 'b', 'c', 'd']
    expect(moveInOrder(undefined, shown, 'a', 2)).toEqual(['b', 'c', 'a', 'd'])
    expect(moveInOrder(undefined, shown, 'd', 0)).toEqual(['d', 'a', 'b', 'c'])
    expect(moveInOrder(undefined, shown, 'b', 1)).toEqual(shown)
    expect(moveInOrder(undefined, shown, 'a', 99)).toEqual(['b', 'c', 'd', 'a'])
    expect(moveInOrder(undefined, shown, 'a', -3)).toEqual(shown)
  })

  it('saves the whole shown order, including apps that were not in the old one', () => {
    expect(moveInOrder(['c'], ['a', 'b', 'c'], 'b', 0)).toEqual(['b', 'a', 'c'])
  })

  it('keeps ids of apps that are not installed beside the id they followed', () => {
    expect(moveInOrder(['x', 'a', 'y', 'b'], ['a', 'b'], 'b', 0)).toEqual(['x', 'b', 'a', 'y'])
    expect(moveInOrder(['a', 'x', 'b'], ['a', 'b'], 'a', 1)).toEqual(['b', 'a', 'x'])
  })

  it('ignores an id that is not shown', () => {
    expect(moveInOrder(['a', 'b'], ['a', 'b'], 'z', 0)).toEqual(['a', 'b'])
  })
})

describe('cleanOrder', () => {
  it('keeps a list of strings without duplicates and drops anything else', () => {
    expect(cleanOrder(['a', 'b', 'a'])).toEqual(['a', 'b'])
    expect(cleanOrder([])).toBeUndefined()
    expect(cleanOrder('a')).toBeUndefined()
    expect(cleanOrder(['a', 1])).toBeUndefined()
    expect(cleanOrder({ 0: 'a' })).toBeUndefined()
    expect(cleanOrder(null)).toBeUndefined()
  })
})

describe('cleanSort', () => {
  it("keeps 'recent' and 'name' and reads everything else as 'order'", () => {
    expect(cleanSort('recent')).toBe('recent')
    expect(cleanSort('name')).toBe('name')
    expect(cleanSort('order')).toBe('order')
    for (const bad of [undefined, null, 5, 'Recent', '', {}, ['name']]) expect(cleanSort(bad)).toBe('order')
  })
})

describe('the sort of the installed apps', () => {
  const [a, b, c, d] = CATALOG.slice(0, 4).map((x) => x.id)
  const NAMES: Record<string, string> = { [a]: 'Zebra', [b]: 'apple 10', [c]: 'Apple 9', [d]: 'Mango' }
  /** Four installed apps with known names and times, the rest of the catalog not installed. */
  function sample(times: Record<string, number | null> = {}): AppView[] {
    return views([a, b, c, d]).map((v) =>
      NAMES[v.app.id] ? { ...v, app: { ...v.app, name: NAMES[v.app.id] }, lastUsed: times[v.app.id] ?? null } : v
    )
  }
  const installedIds = (sections: ReturnType<typeof arrangeHome>): string[] => ids(sections.find((s) => s.id === 'installed')?.views ?? [])

  it("'order' and no sort are the same, and are the saved order", () => {
    const apps = sample({ [a]: 5 })
    const saved = [d, c, b, a]
    expect(arrangeHome(apps, 'all', '', saved, { by: 'order' })).toEqual(arrangeHome(apps, 'all', '', saved))
    expect(arrangeHome(apps, 'all', '', saved, { by: 'bogus' as never })).toEqual(arrangeHome(apps, 'all', '', saved))
    expect(installedIds(arrangeHome(apps, 'all', '', saved, { by: 'order' }))).toEqual(saved)
  })

  it("'name' orders by name, ignoring case and counting digits as numbers", () => {
    const sections = arrangeHome(sample(), 'all', '', undefined, { by: 'name' })
    expect(installedIds(sections)).toEqual([c, b, d, a])
  })

  it("'name' keeps the saved order for equal names", () => {
    const apps = sample().map((v) => ({ ...v, app: { ...v.app, name: 'Same' } }))
    expect(installedIds(arrangeHome(apps, 'all', '', [c, a, d, b], { by: 'name' }))).toEqual([c, a, d, b])
  })

  it("'recent' puts the latest start first and the never-started after, in saved order", () => {
    const apps = sample({ [b]: 100, [d]: 300 })
    expect(installedIds(arrangeHome(apps, 'all', '', [c, a, b, d], { by: 'recent' }))).toEqual([d, b, c, a])
    // No saved order: the order the apps came in.
    expect(installedIds(arrangeHome(apps, 'all', '', undefined, { by: 'recent' }))).toEqual([d, b, a, c])
  })

  it("'recent' follows a given list instead of lastUsed, and ignores ids that are not installed", () => {
    const apps = sample({ [b]: 100, [d]: 300 })
    const outside = CATALOG[CATALOG.length - 1].id
    const sort = { by: 'recent' as const, recent: [outside, a, d] }
    expect(installedIds(arrangeHome(apps, 'all', '', undefined, sort))).toEqual([a, d, b, c])
    // An empty list holds everything still: no app has moved.
    expect(installedIds(arrangeHome(apps, 'all', '', [d, c, b, a], { by: 'recent', recent: [] }))).toEqual([d, c, b, a])
  })

  it('applies in the Installed filter and in the installed part of a category filter', () => {
    const apps = sample({ [b]: 100, [d]: 300 })
    const sort = { by: 'recent' as const }
    expect(ids(arrangeHome(apps, 'installed', '', undefined, sort)[0].views)).toEqual([d, b, a, c])
    const category = apps.find((v) => v.app.id === a)!.app.category
    const inCategory = arrangeHome(apps, `cat:${category}`, '', undefined, { by: 'name' })[0].views
    const installedPart = ids(inCategory.filter((v) => v.installed))
    expect(installedPart).toEqual(ids(inCategory).slice(0, installedPart.length))
    const names = inCategory.filter((v) => v.installed).map((v) => v.app.name)
    expect(names).toEqual([...names].sort((x, y) => x.localeCompare(y, 'en', { sensitivity: 'base', numeric: true })))
  })

  it('leaves the apps that are not installed, and the Updates filter, as they were', () => {
    const apps = sample({ [b]: 100 })
    const plain = arrangeHome(apps, 'all', '')
    const sorted = arrangeHome(apps, 'all', '', undefined, { by: 'name' })
    expect(sorted.filter((s) => s.id !== 'installed')).toEqual(plain.filter((s) => s.id !== 'installed'))
    expect(arrangeHome(apps, 'updates', '', undefined, { by: 'name' })).toEqual(arrangeHome(apps, 'updates', ''))
  })

  it('does not touch a search, which stays ranked by the match', () => {
    const apps = sample({ [b]: 100 })
    const word = CATALOG[0].name.split(' ').pop()!
    expect(arrangeHome(apps, 'all', word, undefined, { by: 'name' })).toEqual(arrangeHome(apps, 'all', word))
    expect(arrangeHome(apps, 'all', word, undefined, { by: 'recent' })).toEqual(arrangeHome(apps, 'all', word))
  })

  it('homeOrder follows the sort', () => {
    const apps = sample({ [b]: 100, [d]: 300 })
    expect(homeOrder(apps, undefined, { by: 'recent' }).slice(0, 4)).toEqual([d, b, a, c])
    expect(homeOrder(apps, undefined, { by: 'name' }).slice(0, 4)).toEqual([c, b, d, a])
    expect(homeOrder(apps, [d, c, b, a])).toEqual(homeOrder(apps, [d, c, b, a], { by: 'order' }))
  })
})
