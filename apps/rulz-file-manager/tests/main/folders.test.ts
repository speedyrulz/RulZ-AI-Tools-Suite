// Listing, search, watching, thumbnails, settings and the window's place.
import * as fs from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS, type SearchBatch } from '../../src/shared/types'
import { FolderReader } from '../../src/main/listing'
import { nameMatcher, Searches, search } from '../../src/main/search'
import { loadSettings } from '../../src/main/settings'
import { Thumbnails } from '../../src/main/thumbnails'
import { FolderWatchers, type WatcherLike } from '../../src/main/watch'
import { restoreBounds } from '../../src/main/windowBounds'
import { failure, World } from './helpers'

const noneHidden = async (): Promise<Set<string>> => new Set()

describe('listing', () => {
  it('gives every row, with links and hidden files marked', async () => {
    const w = new World()
    w.write(join(w.c, 'a.txt'), '12345')
    w.write(join(w.c, 'secret'))
    fs.mkdirSync(join(w.c, 'dir'))
    fs.symlinkSync(w.d, join(w.c, 'way'), 'junction')
    fs.symlinkSync(join(w.root, 'nowhere'), join(w.c, 'broken'), 'junction')
    const list = await new FolderReader(w.real, async () => new Set(['secret'])).list(`"${w.c.replace(/\\/g, '/')}/"`)
    expect(list.path).toBe(w.c)
    expect(list.parent).toBe(w.root)
    const row = (n: string): object => list.entries.find((e) => e.name === n)!
    expect(row('a.txt')).toEqual({ name: 'a.txt', path: join(w.c, 'a.txt'), isFolder: false, isLink: false, hidden: false, size: 5, modified: expect.any(Number) })
    expect(row('secret')).toMatchObject({ hidden: true })
    expect(row('dir')).toMatchObject({ isFolder: true, isLink: false, size: null })
    expect(row('way')).toMatchObject({ isFolder: true, isLink: true, size: null })
    expect(row('broken')).toMatchObject({ isLink: true, size: null })
  })

  it('one unreadable row does not fail the folder', async () => {
    const w = new World()
    w.write(join(w.c, 'a'))
    w.write(join(w.c, 'locked'))
    const real = w.real
    const r = new FolderReader({ ...real, lstat: async (p) => (p.endsWith('locked') ? Promise.reject(failure('EPERM')) : real.lstat(p)) }, noneHidden)
    expect((await r.list(w.c)).entries.map((e) => [e.name, e.size])).toEqual([
      ['a', 1],
      ['locked', null]
    ])
  })

  it('opens a folder that is called %TEMP%, and says when something is not a folder', async () => {
    const w = new World()
    fs.mkdirSync(join(w.c, '%TEMP%'))
    const file = w.write(join(w.c, 'a'))
    const r = new FolderReader(w.real, noneHidden, { TEMP: 'x', HERE: w.c })
    expect((await r.list(join(w.c, '%TEMP%'))).path).toBe(join(w.c, '%TEMP%'))
    expect((await r.list('%here%')).path).toBe(w.c)
    await expect(r.list(file)).rejects.toThrow('This is a file')
    await expect(r.list(join(w.c, 'none'))).rejects.toThrow('could not be found')
  })
})

describe('search', () => {
  it('matches text anywhere, and patterns on the whole name', () => {
    const hit = (q: string, n: string): boolean => nameMatcher(q)!(n)
    expect(hit(' ANN ', 'Joanna.txt')).toBe(true)
    expect(hit('*.txt', 'a.TXT')).toBe(true)
    expect(hit('*.txt', 'a.txt.bak')).toBe(false)
    expect(hit('a?c*', 'abc')).toBe(true)
    expect(hit('a?c', 'ac')).toBe(false)
    expect(hit('?.png', '🎵.png')).toBe(true)
    expect(hit('a.c', 'abc')).toBe(false)
    expect(hit('*a*b*c*', 'xxaxxbxxcxx')).toBe(true)
    expect(nameMatcher('  ')).toBeNull()
    const start = Date.now()
    expect(hit(`${'*a'.repeat(30)}b`, 'a'.repeat(250))).toBe(false)
    expect(Date.now() - start).toBeLessThan(500)
  })

  async function find(w: World, query: string, limit?: number): Promise<SearchBatch[]> {
    const out: SearchBatch[] = []
    await search({ fs: w.deps.fs, hiddenNames: noneHidden, limit }, { id: 's', folder: w.c, query }, w.stop.signal, (b) => out.push(b))
    return out
  }

  it('looks in all folders but never through a link', async () => {
    const w = new World()
    w.write(join(w.c, 'note 1'))
    w.write(join(w.c, 'a', 'b', 'note 2'))
    w.write(join(w.d, 'note 3'))
    fs.symlinkSync(w.d, join(w.c, 'a', 'note link'), 'junction')
    fs.symlinkSync(w.c, join(w.c, 'a', 'loop'), 'junction')
    const out = await find(w, 'note')
    expect(out.flatMap((b) => b.entries.map((e) => e.name)).sort()).toEqual(['note 1', 'note 2', 'note link'])
    expect(out.at(-1)).toMatchObject({ id: 's', finished: true, limited: false, skippedFolders: 0 })
  })

  it('counts folders it cannot read, and stops at the limit', async () => {
    const w = new World()
    for (let i = 0; i < 20; i++) w.write(join(w.c, `f${i % 3}`, `x${i}`))
    w.patch({ readdir: async (p) => (p.endsWith('f1') ? Promise.reject(failure('EPERM')) : w.real.readdir(p)) })
    expect((await find(w, 'x')).at(-1)).toMatchObject({ skippedFolders: 1, limited: false })
    const few = await find(w, 'x', 5)
    expect(few.flatMap((b) => b.entries)).toHaveLength(5)
    expect(few.at(-1)).toMatchObject({ finished: true, limited: true })
  })

  it('sends nothing more after it was stopped, and a new search ends the old one', async () => {
    const w = new World()
    for (let i = 0; i < 30; i++) w.write(join(w.c, `d${i}`, 'x'))
    const out: [number, SearchBatch][] = []
    const searches = new Searches({ fs: w.deps.fs, hiddenNames: noneHidden }, (owner, b) => out.push([owner, b]))
    searches.start(1, 'old', w.c, 'x')
    searches.start(1, 'new', w.c, 'x')
    searches.start(2, 'other', w.c, 'x')
    searches.stop(2)
    await vi.waitFor(() => expect(out.some(([, b]) => b.finished)).toBe(true))
    await new Promise((r) => setTimeout(r, 50))
    expect([...new Set(out.map(([o, b]) => `${o} ${b.id}`))]).toEqual(['1 new'])
  })
})

describe('watching a folder', () => {
  afterEach(() => vi.useRealTimers())

  class Fake implements WatcherLike {
    closed = false
    fail: (e: Error) => void = () => undefined
    constructor(
      readonly folder: string,
      readonly changed: () => void
    ) {}
    close(): void {
      this.closed = true
    }
    on(_event: 'error', listener: (e: Error) => void): void {
      this.fail = listener
    }
  }

  function setup(): { all: Fake[]; told: string[]; watchers: FolderWatchers; broken: { now: boolean } } {
    vi.useFakeTimers()
    const all: Fake[] = []
    const told: string[] = []
    const broken = { now: false }
    const watchers = new FolderWatchers({
      watch: (folder, changed) => {
        if (broken.now) throw failure('ENOENT')
        all.push(new Fake(folder, changed))
        return all.at(-1)!
      },
      notify: (owner, folder) => told.push(`${owner} ${folder}`)
    })
    return { all, told, watchers, broken }
  }

  it('tells the window once after a burst, and at least once a second', () => {
    const { all, told, watchers } = setup()
    watchers.set(1, 'C:\\a')
    for (let i = 0; i < 5; i++) all[0].changed()
    vi.advanceTimersByTime(249)
    expect(told).toEqual([])
    vi.advanceTimersByTime(1)
    expect(told).toEqual(['1 C:\\a'])
    for (let i = 0; i < 30; i++) {
      all[0].changed()
      vi.advanceTimersByTime(100)
    }
    expect(told.length).toBeGreaterThanOrEqual(3)
  })

  it('does not open a folder that an operation has asked for, until it is done', () => {
    const { all, watchers } = setup()
    const done = watchers.release('C:\\a')
    watchers.set(1, 'C:\\a\\sub')
    expect(all).toHaveLength(0)
    done()
    expect(all).toHaveLength(1)
    watchers.set(1, 'C:\\a')
    expect(all).toHaveLength(2)
  })

  it('survives a folder that is gone and takes it up again when it is back', () => {
    const { all, told, watchers, broken } = setup()
    watchers.set(1, 'C:\\a')
    broken.now = true
    all[0].fail(failure('EPERM'))
    expect(all[0].closed).toBe(true)
    vi.advanceTimersByTime(300)
    expect(told).toHaveLength(1)
    vi.advanceTimersByTime(7000)
    broken.now = false
    vi.advanceTimersByTime(3500)
    expect(all).toHaveLength(2)
    expect(told).toHaveLength(2)
    watchers.set(1, null)
    expect(all[1].closed).toBe(true)
  })

  it('lets go of every window in a folder that is renamed, and of no other', () => {
    const { all, watchers } = setup()
    watchers.set(1, 'C:\\a\\sub')
    watchers.set(2, 'C:\\ab')
    const restore = watchers.release('C:\\A')
    expect(all.map((f) => f.closed)).toEqual([true, false])
    watchers.set(1, 'C:\\other') // the window went on meanwhile
    restore()
    restore()
    expect(all.map((f) => f.folder)).toEqual(['C:\\a\\sub', 'C:\\ab', 'C:\\other'])
    const again = watchers.release('C:\\other')
    again()
    expect(all).toHaveLength(4)
  })

  it('works with fs.watch: a watched folder can be renamed by the app', async () => {
    const w = new World()
    const dir = join(w.c, 'dir')
    w.write(join(dir, 'sub', 'a'))
    const told: string[] = []
    const watchers = new FolderWatchers({ watch: (f, changed) => fs.watch(f, { persistent: false }, changed), notify: (_o, f) => told.push(f) })
    watchers.set(1, join(dir, 'sub'))
    w.write(join(dir, 'sub', 'b'))
    await vi.waitFor(() => expect(told).toEqual([join(dir, 'sub')]), 3000)
    w.deps.releaseFolder = (f) => watchers.release(f)
    expect(await w.engine().rename(dir, 'dir2')).toBe(join(w.c, 'dir2'))
    watchers.set(1, null)
  })
})

describe('thumbnails', () => {
  it('makes four at a time, once per version of a file, only for files', async () => {
    const w = new World()
    const files = Array.from({ length: 12 }, (_, i) => w.write(join(w.c, `${i}.png`)))
    let now = 0
    let most = 0
    let calls = 0
    const t = new Thumbnails({
      fs: w.real,
      make: async (path, size) => {
        calls++
        most = Math.max(most, ++now)
        await new Promise((r) => setTimeout(r, 5))
        now--
        if (path.endsWith('3.png')) throw new Error('no preview')
        return `data:${size}`
      }
    })
    const got = await Promise.all([...files, files[0]].map((f) => t.get(f, 144, 1)))
    expect(got[0]).toBe('data:144')
    expect(got[3]).toBeNull()
    expect([most, calls]).toEqual([4, 12])
    await t.get(files[3], 144, 1)
    expect(calls).toBe(12)
    await t.get(files[0], 144, 2)
    expect(calls).toBe(13)
    expect(await t.get(w.write(join(w.c, 'a.exe')), 144, 1)).toBeNull()
    expect(await t.get(w.c, 144, 1)).toBeNull()
    fs.symlinkSync(w.d, join(w.c, 'way.png'), 'junction')
    expect(await t.get(join(w.c, 'way.png'), 144, 1)).toBeNull()
    expect(calls).toBe(13)
  })

  it('a file Windows never answers about gives its place back', async () => {
    const w = new World()
    const [stuck, fine] = ['a', 'b'].map((n) => w.write(join(w.c, `${n}.png`)))
    const t = new Thumbnails({ fs: w.real, atOnce: 1, timeoutMs: 20, make: (p) => (p === stuck ? new Promise(() => undefined) : Promise.resolve('x')) })
    expect(await Promise.all([t.get(stuck, 100, 1), t.get(fine, 100, 1)])).toEqual([null, 'x'])
  })

  it('forgets the oldest when the memory is full', async () => {
    const w = new World()
    const files = ['a', 'b', 'c'].map((n) => w.write(join(w.c, `${n}.png`)))
    const made: string[] = []
    const t = new Thumbnails({ fs: w.real, maxBytes: 25, make: async (p) => (made.push(p), 'x'.repeat(10)) })
    for (const f of [...files, files[2], files[0]]) await t.get(f, 100, 1)
    expect(made).toEqual([...files, files[0]])
  })
})

describe('settings and window place', () => {
  it('keeps good values, drops bad ones, and survives a damaged file', () => {
    const w = new World()
    const file = join(w.c, 'settings.json')
    const s = loadSettings(file)
    expect(s.get()).toEqual(DEFAULT_SETTINGS)
    expect(s.set({ theme: 'light', zoom: 95, view: 'icons', evil: 1, __proto__: { iconSize: 96 } })).toEqual({ ...DEFAULT_SETTINGS, theme: 'light', view: 'icons' })
    expect(loadSettings(file).get().theme).toBe('light')
    expect(w.names(w.c)).toEqual(['settings.json'])
    fs.writeFileSync(file, '{"theme":"light","iconSize":')
    expect(loadSettings(file).get()).toEqual(DEFAULT_SETTINGS)
    expect(s.set(null).theme).toBe('light')
    expect(s.set({ pinned: ['C:\\a\\', 'c:\\A', 'relative', 5, 'D:\\'] }).pinned).toEqual(['C:\\a', 'D:\\'])
    expect(s.set({ pinned: 'x' }).pinned).toHaveLength(2)
    expect(s.set({ folderViews: { 'C:\\A\\': 'icons', 'D:\\': 'details', 'C:\\b': 'x', rel: 'icons' } }).folderViews).toEqual({ 'c:\\a': 'icons', 'd:\\': 'details' })
    expect(Object.keys(s.set({ folderViews: ['icons'] }).folderViews)).toHaveLength(2)
    const many = Object.fromEntries(Array.from({ length: 2001 }, (_, i) => [`C:\\${i}`, 'icons']))
    const kept = Object.keys(s.set({ folderViews: many }).folderViews)
    expect([kept.length, kept[0]]).toEqual([2000, 'c:\\1'])
    expect([64, 208, 384, 100, 400, '144'].map((iconSize) => s.set({ iconSize }).iconSize)).toEqual([64, 208, 384, 384, 384, 384])
  })

  it('puts a window back only on a screen that exists', () => {
    const screens = [{ x: 0, y: 0, width: 1920, height: 1040 }]
    expect(restoreBounds({ x: 10, y: 20, width: 1000, height: 700, maximized: true }, screens)).toEqual({ x: 10, y: 20, width: 1000, height: 700, maximized: true })
    expect(restoreBounds({ x: 3000, y: 20, width: 100, height: 100 }, screens)).toEqual({ width: 960, height: 620, maximized: false })
    expect(restoreBounds('x', screens)).toEqual({ width: 1280, height: 800, maximized: false })
  })
})
