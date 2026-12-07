import { readFileSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { cleanSeenApps, isNewApp, withSeen } from '@shared/seen'

// A read of a listed file fails (a locked settings.json).
const fail = vi.hoisted(() => ({ readFrom: new Set<string>() }))

vi.mock('node:fs/promises', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs/promises')>()
  return {
    ...real,
    readFile: ((path: string, ...rest: unknown[]) =>
      fail.readFrom.has(String(path))
        ? Promise.reject(Object.assign(new Error('EBUSY: injected'), { code: 'EBUSY' }))
        : (real.readFile as (...a: unknown[]) => unknown)(path, ...rest)) as typeof real.readFile
  }
})

const { Store } = await import('../src/main/store')

const IDS = CATALOG.map((a) => a.id)

describe('isNewApp', () => {
  it('is new when not installed and not in the list', () => {
    expect(isNewApp(false, 'x', ['a', 'b'])).toBe(true)
  })
  it('is not new when installed, or in the list', () => {
    expect(isNewApp(true, 'x', ['a'])).toBe(false)
    expect(isNewApp(false, 'a', ['a'])).toBe(false)
    expect(isNewApp(true, 'a', ['a'])).toBe(false)
  })
  it('marks nothing while there is no list yet', () => {
    expect(isNewApp(false, 'x', undefined)).toBe(false)
  })
})

describe('cleanSeenApps', () => {
  it('keeps a usable list and drops duplicates', () => {
    expect(cleanSeenApps(['b', 'a', 'b'], IDS)).toEqual({ list: ['b', 'a'], seeded: false })
  })
  it.each([[undefined], [null], ['a'], [{}], [[]], [['a', 1]], [[null]]])('seeds from the catalog for %j', (bad) => {
    expect(cleanSeenApps(bad, ['x', 'y'])).toEqual({ list: ['x', 'y'], seeded: true })
  })
})

describe('withSeen', () => {
  it('adds once, removes nothing, and returns the same list when nothing is added', () => {
    const seen = ['a', 'b']
    expect(withSeen(seen, ['c', 'c'])).toEqual(['a', 'b', 'c'])
    expect(withSeen(seen, ['a'])).toBe(seen)
  })
})

describe('Store seenApps', () => {
  let dir: string
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-seen-'))
  })
  afterEach(async () => {
    fail.readFrom.clear()
    await rm(dir, { recursive: true, force: true })
  })
  const file = (): string => join(dir, 'settings.json')
  // Read straight from the disk, also while the mock makes the store's own reads fail.
  const saved = async (): Promise<{ seenApps?: unknown }> => JSON.parse(readFileSync(file(), 'utf8'))

  it.each([
    ['a missing key', {}],
    ['an empty list', { seenApps: [] }],
    ['a value that is not a list', { seenApps: 'rulz-trainer' }],
    ['a list with a non-string entry', { seenApps: ['a', 3] }]
  ])('seeds every catalog app for %s, and saves it at once', async (_name, settings) => {
    await writeFile(file(), JSON.stringify({ closeOnLaunch: true, ...settings }))
    const store = new Store(dir, 10_000, ['a', 'b'])
    await store.init()
    store.dispose()
    expect(store.getSettings().seenApps).toEqual(['a', 'b'])
    expect(await saved()).toMatchObject({ closeOnLaunch: true, seenApps: ['a', 'b'] })
  })

  it('seeds on a fresh install (no settings.json) and saves it', async () => {
    const store = new Store(dir, 10_000, ['a', 'b'])
    await store.init()
    store.dispose()
    expect((await saved()).seenApps).toEqual(['a', 'b'])
  })

  it('seeds with the real catalog by default', async () => {
    const store = new Store(dir)
    await store.init()
    store.dispose()
    expect(store.getSettings().seenApps).toEqual(IDS)
  })

  it('keeps a real list as it is, without duplicates, and does not write when nothing needs seeding', async () => {
    await writeFile(file(), JSON.stringify({ seenApps: ['b', 'a', 'b'] }))
    const store = new Store(dir, 10_000, ['a', 'b', 'c'])
    await store.init()
    store.dispose()
    expect(store.getSettings().seenApps).toEqual(['b', 'a'])
    expect(JSON.parse(await readFile(file(), 'utf8')).seenApps).toEqual(['b', 'a', 'b'])
  })

  it('keeps a real list through a locked-file replay, and adds to it', async () => {
    await writeFile(file(), JSON.stringify({ theme: 'dark', seenApps: ['a'] }))
    fail.readFrom.add(file())
    const store = new Store(dir, 10_000, ['a', 'b', 'c'])
    await store.init()
    // Seeded in memory only: the locked file is not written.
    expect(store.getSettings().seenApps).toEqual(['a', 'b', 'c'])
    expect((await saved()).seenApps).toEqual(['a'])
    await store.markSeen('b')
    fail.readFrom.clear()
    await store.updateSettings({ liveReadme: false })
    store.dispose()
    // 'c' stays new: the seed in memory did not overwrite the real list.
    expect(await saved()).toMatchObject({ theme: 'dark', liveReadme: false, seenApps: ['a', 'b'] })
  })

  it('starts a replayed mark from the seeded list when the locked file had none', async () => {
    await writeFile(file(), JSON.stringify({ theme: 'dark' }))
    fail.readFrom.add(file())
    const store = new Store(dir, 10_000, ['a', 'b'])
    await store.init()
    await store.markSeen('x')
    fail.readFrom.clear()
    await store.updateSettings({ liveReadme: false })
    store.dispose()
    expect((await saved()).seenApps).toEqual(['a', 'b', 'x'])
  })

  it('marks a locked-mode app seen even when the seeded list in memory already holds it', async () => {
    await writeFile(file(), JSON.stringify({ seenApps: ['a'] }))
    fail.readFrom.add(file())
    const store = new Store(dir, 10_000, ['a', 'b'])
    await store.init()
    await store.markSeen('b')
    fail.readFrom.clear()
    await store.updateSettings({ liveReadme: false })
    store.dispose()
    expect((await saved()).seenApps).toEqual(['a', 'b'])
  })

  it('adds an app once and keeps the rest', async () => {
    const store = new Store(dir, 10_000, ['a', 'b'])
    await store.init()
    await store.markSeen('c')
    await store.markSeen('c')
    await store.markSeen('a')
    store.dispose()
    expect(store.getSettings().seenApps).toEqual(['a', 'b', 'c'])
    expect((await saved()).seenApps).toEqual(['a', 'b', 'c'])
  })

  it('keeps both of two marks sent back to back', async () => {
    const store = new Store(dir, 10_000, ['a'])
    await store.init()
    await Promise.all([store.markSeen('x'), store.markSeen('y')])
    store.dispose()
    expect((await saved()).seenApps).toEqual(['a', 'x', 'y'])
  })

  it('marks an app seen when it is installed, by any route', async () => {
    const store = new Store(dir, 10_000, ['a'])
    await store.init()
    await store.setInstalled('b', { dir: 'C:\\b', launchPath: 'C:\\b\\b.exe', launchArgs: [], version: null } as never)
    store.dispose()
    expect(store.getSettings().seenApps).toEqual(['a', 'b'])
    // Removing it does not make it new again.
    const again = new Store(dir, 10_000, ['a', 'b'])
    await again.init()
    await again.setInstalled('b', null)
    again.dispose()
    expect(again.getSettings().seenApps).toEqual(['a', 'b'])
  })

  it('an app added to the catalog later is new until it is marked seen', async () => {
    const first = new Store(dir, 10_000, ['a', 'b'])
    await first.init()
    first.dispose()
    // A later launcher version has a third app; the user changed no setting in between.
    const later = new Store(dir, 10_000, ['a', 'b', 'made-up'])
    await later.init()
    later.dispose()
    const seen = later.getSettings().seenApps
    expect(isNewApp(false, 'made-up', seen)).toBe(true)
    expect(isNewApp(false, 'a', seen)).toBe(false)
    expect(isNewApp(true, 'made-up', seen)).toBe(false)
    await later.markSeen('made-up')
    expect(isNewApp(false, 'made-up', later.getSettings().seenApps)).toBe(false)
    const restarted = new Store(dir, 10_000, ['a', 'b', 'made-up'])
    await restarted.init()
    restarted.dispose()
    expect(isNewApp(false, 'made-up', restarted.getSettings().seenApps)).toBe(false)
  })
})
