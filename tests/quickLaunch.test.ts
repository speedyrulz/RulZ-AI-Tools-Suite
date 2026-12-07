import { describe, expect, it } from 'vitest'
import { homeOrder } from '@shared/arrange'
import { CATALOG } from '@shared/catalog'
import { moveHighlight, QUICK_MAX, quickResults } from '@shared/quickLaunch'
import { enterAction, rankBySearch } from '@shared/search'
import type { AppView, InstalledInfo, JobState } from '@shared/types'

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

function views(installed: string[], used: Record<string, number> = {}): AppView[] {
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
    lastUsed: used[app.id] ?? null
  }))
}

const ALL = CATALOG.map((a) => a.id)
const ids = (list: AppView[]): string[] => list.map((v) => v.app.id)

describe('quickResults with no query', () => {
  it('lists nothing when nothing is installed', () => {
    expect(quickResults(views([]), '')).toEqual([])
  })

  it('lists the recently used installed apps first, most recent first, then the rest in the home order, at most 8', () => {
    const installed = ALL.slice(0, 12)
    const v = views(installed, { [ALL[5]]: 100, [ALL[2]]: 300, [ALL[9]]: 200 })
    const order = [...installed].reverse()
    const got = ids(quickResults(v, '', order))
    expect(got).toHaveLength(QUICK_MAX)
    expect(got.slice(0, 3)).toEqual([ALL[2], ALL[9], ALL[5]])
    const rest = homeOrder(v, order).filter((id) => installed.includes(id) && ![ALL[2], ALL[9], ALL[5]].includes(id))
    expect(got.slice(3)).toEqual(rest.slice(0, QUICK_MAX - 3))
  })

  it('only installed apps, even with history', () => {
    const v = views([ALL[0]], { [ALL[0]]: 1, [ALL[1]]: 2 })
    expect(ids(quickResults(v, ''))).toEqual([ALL[0]])
  })

  it('stops at 8 recent apps', () => {
    const installed = ALL.slice(0, 10)
    const used = Object.fromEntries(installed.map((id, i) => [id, 1000 - i]))
    expect(ids(quickResults(views(installed, used), ''))).toEqual(installed.slice(0, QUICK_MAX))
  })
})

describe('quickResults with a query', () => {
  it('ranks the installed apps by the home search rule, at most 8', () => {
    const installed = ALL.slice(0, 14)
    const v = views(installed)
    const word = CATALOG[3].name.split(/\s+/)[0]
    const got = ids(quickResults(v, word))
    const inHomeOrder = homeOrder(v).filter((id) => installed.includes(id)).map((id) => v.find((x) => x.app.id === id)!)
    expect(got).toEqual(ids(rankBySearch(inHomeOrder, word, (x) => x.app)).slice(0, QUICK_MAX))
    expect(got).toContain(ALL[3])
  })

  it('finds nothing for nonsense, and never an app that is not installed', () => {
    expect(quickResults(views(ALL.slice(0, 3)), 'zzqqxxnothing')).toEqual([])
    const name = CATALOG[5].name
    expect(ids(quickResults(views(ALL.slice(0, 3)), name))).not.toContain(ALL[5])
  })
})

describe('Enter in the quick box', () => {
  it('launches a ready app, and opens the page of one that needs setup, is missing or busy', () => {
    const [ready] = views([ALL[0]]).filter((v) => v.installed)
    expect(enterAction(ready)).toBe('launch')
    expect(enterAction({ ...ready, installed: { ...INSTALLED, needsSetup: true } })).toBe('open')
    expect(enterAction({ ...ready, missing: true })).toBe('open')
    const job: JobState = { appId: ALL[0], action: 'update', phase: 'downloading', label: '', progress: 0.5 }
    expect(enterAction({ ...ready, job })).toBe('open')
    expect(enterAction({ ...ready, job: { ...job, phase: 'done' } })).toBe('launch')
  })

  it('Up and Down stop at the ends', () => {
    expect(moveHighlight(0, 5, -1)).toBe(0)
    expect(moveHighlight(0, 5, 1)).toBe(1)
    expect(moveHighlight(4, 5, 1)).toBe(4)
    expect(moveHighlight(0, 0, 1)).toBe(0)
  })
})
