import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { useApp } from '@renderer/stores/app'
import { useGallery } from '@renderer/stores/gallery'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
const g = () => useGallery.getState()

beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('loading', () => {
  it('shows every picture, newest first, with the total', async () => {
    await g().load()
    expect(g().items).toHaveLength(6)
    expect(g().total).toBe(6)
    const times = g().items.map((i) => i.createdAt)
    expect([...times].sort((a, b) => b - a)).toEqual(times)
  })
  it('pages in 200 at a time without repeating a picture', async () => {
    const base = h.fake.fake.state.items[0]
    for (let i = 0; i < 444; i++) h.fake.fake.state.items.push({ ...base, id: `extra-${i}`, createdAt: base.createdAt - 1000 - i })
    await g().load()
    expect(g().items).toHaveLength(200)
    expect(g().total).toBe(450)
    await g().loadMore()
    await g().loadMore()
    expect(g().items).toHaveLength(450)
    expect(new Set(g().items.map((i) => i.id)).size).toBe(450)
    await g().loadMore()
    expect(h.fake.fake.state.queries.at(-1)?.offset).toBe(400)
  })
})

describe('filters', () => {
  it('send the mapped query and narrow the list', async () => {
    g().setFilters({ minRating: 4, tag: 'keeper', scope: 'family:krea2', text: 'dewdrop' })
    await g().load()
    const q = h.fake.fake.state.queries.at(-1)!
    expect(q).toMatchObject({ minRating: 4, tag: 'keeper', family: 'krea2', text: 'dewdrop', sort: 'newest' })
    expect(g().items.map((i) => i.rating)).toEqual([5])
  })
  it('sort by rating and clear', async () => {
    g().setFilters({ sort: 'rating' })
    await g().load()
    expect(g().items[0].rating).toBe(5)
    g().clearFilters()
    await new Promise((r) => setTimeout(r, 0))
    expect(g().filters.sort).toBe('newest')
    expect(g().items).toHaveLength(6)
  })
  it('a filter change drops the selection', async () => {
    await g().load()
    g().click(g().items[0].id, { ctrl: true, shift: false })
    expect(g().selected).toHaveLength(1)
    g().setFilters({ text: 'x' })
    expect(g().selected).toEqual([])
  })
})

describe('selection and detail', () => {
  it('ctrl and shift select, a plain click opens the detail', async () => {
    await g().load()
    const ids = g().items.map((i) => i.id)
    g().click(ids[1], { ctrl: true, shift: false })
    g().click(ids[3], { ctrl: false, shift: true })
    expect(g().selected).toEqual([ids[1], ids[2], ids[3]])
    g().click(ids[0], { ctrl: false, shift: false })
    await Promise.resolve()
    await new Promise((r) => setTimeout(r, 0))
    expect(g().detailId).toBe(ids[0])
    expect(g().detail?.id).toBe(ids[0])
  })
  it('steps to the next and previous picture', async () => {
    await g().load()
    const ids = g().items.map((i) => i.id)
    await g().openDetail(ids[0])
    g().step(1)
    await new Promise((r) => setTimeout(r, 0))
    expect(g().detailId).toBe(ids[1])
    g().step(-1)
    g().step(-1)
    await new Promise((r) => setTimeout(r, 0))
    expect(g().detailId).toBe(ids[0])
  })
  it('opens a picture that is not in the list yet, and reports one that is gone', async () => {
    await g().openDetail('20261210-120001-ab1c-1')
    expect(g().detail?.id).toBe('20261210-120001-ab1c-1')
    await g().openDetail('nope')
    expect(g().detailId).toBeNull()
    expect(h.errors[0]).toMatch(/not in the library/)
  })
})

describe('rating, tags and the Recycle Bin', () => {
  it('rating and tags update the list and the open picture', async () => {
    await g().load()
    const id = g().items[0].id
    await g().openDetail(id)
    await g().setRating(id, 4)
    await g().setTags(id, ['new tag'])
    expect(g().items[0].rating).toBe(4)
    expect(g().detail?.tags).toEqual(['new tag'])
    expect(g().tags).toContain('new tag')
  })
  it('trash removes the pictures from the list, the selection and the detail', async () => {
    await g().load()
    const [a, b, c] = g().items.map((i) => i.id)
    g().click(a, { ctrl: true, shift: false })
    g().click(b, { ctrl: true, shift: false })
    await g().openDetail(c)
    expect(await g().trash([a, b, c])).toBe(3)
    expect(g().items).toHaveLength(3)
    expect(g().total).toBe(3)
    expect(g().selected).toEqual([])
    expect(g().detailId).toBeNull()
    expect(h.fake.fake.state.trashed).toEqual([a, b, c])
    expect(h.infos[0]).toMatch(/Recycle Bin/)
  })
  it('reports pictures that could not be moved', async () => {
    await g().load()
    await g().trash(['missing'])
    expect(h.errors[0]).toMatch(/could not be moved/)
  })
})

describe('live additions', () => {
  it('reloads when the Gallery is the page in view', async () => {
    await g().load()
    useApp.getState().setPage('gallery')
    const fresh = { ...h.fake.fake.state.items[0], id: 'fresh-1', createdAt: Date.now() }
    h.fake.fake.state.items.unshift(fresh)
    g().onLibraryAdded([fresh])
    await new Promise((r) => setTimeout(r, 600))
    expect(g().items[0].id).toBe('fresh-1')
    expect(g().total).toBe(7)
  })
  it('does nothing on another page', async () => {
    await g().load()
    useApp.getState().setPage('create')
    const before = h.fake.fake.state.queries.length
    g().onLibraryAdded([h.fake.fake.state.items[0]])
    await new Promise((r) => setTimeout(r, 600))
    expect(h.fake.fake.state.queries.length).toBe(before)
  })
})
