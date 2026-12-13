import { describe, expect, it } from 'vitest'
import { PHONE_PAGE_MAX, type PhoneItem, type PhoneJob } from '../src/shared/phone'
import { EMPTY_FILTERS, filtersToQuery, hasActiveFilters, mergeItems, shareFileName, takesNewItem } from '../src/lib/gallery'
import { activeCount, batchTitle, groupBatches } from '../src/lib/jobs'
import { fitWithin, startFrameLimit } from '../src/lib/video'
import { PictureCache } from '../src/lib/thumbs'

const item = (id: string, extra: Partial<PhoneItem> = {}): PhoneItem => ({ id, kind: 'image', width: 1, height: 1, mime: 'image/png', bytes: 1, rating: 0, createdAt: 1, ...extra }) as unknown as PhoneItem

describe('gallery filters', () => {
  it('turns filters into a page query', () => {
    expect(filtersToQuery(EMPTY_FILTERS)).toEqual({ sort: 'newest', offset: 0, limit: PHONE_PAGE_MAX })
    const q = filtersToQuery({ text: ' fox ', kind: 'video', minRating: 3, sort: 'rating' }, 60, 1000)
    expect(q).toMatchObject({ text: 'fox', kind: 'video', minRating: 3, sort: 'rating', offset: 60, limit: PHONE_PAGE_MAX })
  })
  it('knows when a filter is on', () => {
    expect(hasActiveFilters(EMPTY_FILTERS)).toBe(false)
    expect(hasActiveFilters({ ...EMPTY_FILTERS, minRating: 1 })).toBe(true)
  })
  it('does not take a new picture that the filters would hide', () => {
    expect(takesNewItem(EMPTY_FILTERS, item('a'))).toBe(true)
    expect(takesNewItem({ ...EMPTY_FILTERS, kind: 'video' }, item('a'))).toBe(false)
    expect(takesNewItem({ ...EMPTY_FILTERS, minRating: 3 }, item('a', { rating: 1 }))).toBe(false)
  })
  it('a kind filter takes exactly that kind: grids belong in neither list', () => {
    const grid = item('g', { kind: 'grid' } as never)
    expect(takesNewItem({ ...EMPTY_FILTERS, kind: 'image' }, grid)).toBe(false)
    expect(takesNewItem({ ...EMPTY_FILTERS, kind: 'video' }, grid)).toBe(false)
    expect(takesNewItem({ ...EMPTY_FILTERS, kind: 'image' }, item('i'))).toBe(true)
    expect(takesNewItem({ ...EMPTY_FILTERS, kind: 'video' }, item('v', { kind: 'video' }))).toBe(true)
    expect(takesNewItem(EMPTY_FILTERS, grid)).toBe(true)
  })
  it('cuts a search text to what the computer takes', () => {
    expect(filtersToQuery({ ...EMPTY_FILTERS, text: 'a'.repeat(500) }).text).toHaveLength(300)
  })
  it('merges pages without repeats', () => {
    const a = [item('1'), item('2')]
    expect(mergeItems(a, [item('2'), item('3')], 'end').map((i) => i.id)).toEqual(['1', '2', '3'])
    expect(mergeItems(a, [item('0'), item('1')], 'top').map((i) => i.id)).toEqual(['0', '1', '2'])
  })
  it('names a shared file after the item', () => {
    expect(shareFileName(item('abc123'))).toMatch(/abc123.*\.png$/)
    expect(shareFileName(item('v1', { kind: 'video', mime: 'video/mp4' }))).toMatch(/\.mp4$/)
  })
})

describe('jobs', () => {
  const job = (batchId: string, state: PhoneJob['state'], createdAt: number): PhoneJob => ({ id: `${batchId}${createdAt}`, batchId, index: 0, state, recipeId: 'r', prompt: '', createdAt, resultIds: [] })
  it('groups jobs into batches, newest first, and counts the active ones', () => {
    const jobs = [job('a', 'done', 1), job('a', 'running', 2), job('b', 'done', 10), job('b', 'failed', 11)]
    const groups = groupBatches(jobs)
    expect(groups.map((g) => g.batchId)).toEqual(['b', 'a'])
    expect(groups[1]).toMatchObject({ done: 1, active: 1 })
    expect(groups[0]).toMatchObject({ done: 1, failed: 1, active: 0 })
    expect(activeCount(jobs)).toBe(1)
  })
  it('titles a batch', () => {
    expect(batchTitle(1, false)).toBe('Batch of 1 picture')
    expect(batchTitle(4, false)).toBe('Batch of 4 pictures')
    expect(batchTitle(2, true)).toBe('Batch of 2 clips')
  })
})

describe('start frame sizing', () => {
  it('never scales above 2048 and fits inside the limit keeping the shape', () => {
    expect(fitWithin(4000, 2000, 2048)).toEqual({ width: 2048, height: 1024 })
    expect(fitWithin(500, 400, 2048)).toEqual({ width: 500, height: 400 })
    expect(fitWithin(3000, 3000, 1000)).toEqual({ width: 1000, height: 1000 })
  })
  it('uses the largest size of the recipe, capped at 2048', () => {
    expect(startFrameLimit({ sizes: [[768, 512], [1280, 720]] })).toBe(1280)
    expect(startFrameLimit({ sizes: [[4096, 2048]] })).toBe(2048)
    expect(startFrameLimit(undefined)).toBe(2048)
  })
})

describe('PictureCache', () => {
  it('loads each picture once and shares the work', async () => {
    let calls = 0
    const cache = new PictureCache(async (id) => {
      calls++
      return `url-${id}`
    }, 10, 2)
    const [a, b] = await Promise.all([cache.load('x'), cache.load('x')])
    expect(a).toContain('url-x')
    expect(b).toBe(a)
    await cache.load('x')
    expect(calls).toBe(1)
  })
})
