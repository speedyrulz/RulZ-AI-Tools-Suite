import type { Job } from '@shared/types'
import { describe, expect, it } from 'vitest'
import { createFakeStudio } from '@renderer/dev/fakeStudio'
import { EMPTY_FILTERS, detailRows, filtersToQuery, hasActiveFilters, nextSelection } from '@renderer/lib/gallery'
import { activeCount, groupBatches, jobFraction, previewJob } from '@renderer/lib/jobs'
import { newSeedRequest, variationsRequest } from '@renderer/lib/create'

const job = (id: string, batchId: string, index: number, state: Job['state'], createdAt: number, extra: Partial<Job> = {}): Job => ({
  id,
  batchId,
  index,
  state,
  createdAt,
  settings: { recipeId: 'r', recipeVersion: 1, variantId: 'v', values: {}, models: {}, loras: [] },
  sentPrompt: '',
  resultIds: [],
  ...extra
})

describe('jobs grouping', () => {
  const jobs = [
    job('a2', 'A', 1, 'queued', 100),
    job('a1', 'A', 0, 'running', 99),
    job('b1', 'B', 0, 'done', 200),
    job('b2', 'B', 1, 'failed', 201)
  ]
  it('puts the newest batch first and each batch in order', () => {
    const groups = groupBatches(jobs)
    expect(groups.map((g) => g.batchId)).toEqual(['B', 'A'])
    expect(groups[1].jobs.map((j) => j.id)).toEqual(['a1', 'a2'])
    expect(groups[0]).toMatchObject({ done: 1, failed: 1, active: 0 })
    expect(groups[1]).toMatchObject({ active: 2 })
  })
  it('counts active jobs and measures progress', () => {
    expect(activeCount(jobs)).toBe(2)
    expect(jobFraction(job('x', 'A', 0, 'running', 1, { progress: { value: 5, max: 20 } }))).toBe(0.25)
    expect(jobFraction(job('x', 'A', 0, 'done', 1))).toBe(1)
    expect(jobFraction(job('x', 'A', 0, 'queued', 1))).toBe(0)
  })
  it('the preview follows the running job of the batch, else the next, else the last', () => {
    expect(previewJob(jobs, 'A')?.id).toBe('a1')
    expect(previewJob(jobs, 'B')?.id).toBe('b2')
    expect(previewJob(jobs, null)).toBeUndefined()
    expect(previewJob([job('q', 'C', 0, 'queued', 1)], 'C')?.id).toBe('q')
  })
})

describe('gallery filters', () => {
  it('maps the filters to a library query and leaves empty ones out', () => {
    expect(filtersToQuery(EMPTY_FILTERS)).toEqual({ sort: 'newest', offset: 0, limit: 200 })
    const q = filtersToQuery(
      { ...EMPTY_FILTERS, text: ' sailor ', scope: 'family:krea2', lora: 'person', model: 'turbo', tag: 'keeper', minRating: 3, from: '2026-12-01', to: '2026-12-02', sort: 'rating' },
      200,
      50
    )
    expect(q).toMatchObject({ text: 'sailor', family: 'krea2', lora: 'person', model: 'turbo', tag: 'keeper', minRating: 3, sort: 'rating', offset: 200, limit: 50 })
    expect(q.recipeId).toBeUndefined()
    expect(new Date(q.from!).getDate()).toBe(1)
    expect(new Date(q.to!).getDate()).toBe(2)
    expect(new Date(q.to!).getHours()).toBe(23)
  })
  it('a recipe scope sets recipeId, not family', () => {
    const q = filtersToQuery({ ...EMPTY_FILTERS, scope: 'recipe:qwen21-turbo-t2i' })
    expect(q.recipeId).toBe('qwen21-turbo-t2i')
    expect(q.family).toBeUndefined()
  })
  it('ignores a malformed date', () => {
    const q = filtersToQuery({ ...EMPTY_FILTERS, from: 'yesterday' })
    expect(q.from).toBeUndefined()
  })
  it('knows when a filter is on', () => {
    expect(hasActiveFilters(EMPTY_FILTERS)).toBe(false)
    expect(hasActiveFilters({ ...EMPTY_FILTERS, sort: 'oldest' })).toBe(false)
    expect(hasActiveFilters({ ...EMPTY_FILTERS, tag: 'x' })).toBe(true)
  })
})

describe('selection', () => {
  const order = ['a', 'b', 'c', 'd', 'e']
  it('ctrl toggles one picture', () => {
    const one = nextSelection(order, [], null, 'b', { ctrl: true, shift: false })
    expect(one).toEqual({ selected: ['b'], anchor: 'b' })
    expect(nextSelection(order, one.selected, one.anchor, 'b', { ctrl: true, shift: false }).selected).toEqual([])
  })
  it('shift selects the range from the anchor, either direction', () => {
    expect(nextSelection(order, ['b'], 'b', 'd', { ctrl: false, shift: true })).toEqual({ selected: ['b', 'c', 'd'], anchor: 'b' })
    expect(nextSelection(order, ['d'], 'd', 'b', { ctrl: false, shift: true }).selected).toEqual(['b', 'c', 'd'])
  })
  it('ctrl+shift adds the range to what was selected', () => {
    expect(nextSelection(order, ['a'], 'c', 'e', { ctrl: true, shift: true }).selected).toEqual(['a', 'c', 'd', 'e'])
  })
  it('shift without an anchor selects just that one', () => {
    expect(nextSelection(order, [], null, 'c', { ctrl: false, shift: true }).selected).toEqual(['c'])
  })
})

describe('detail rows and rerun requests', () => {
  const state = createFakeStudio().fake.state
  const item = state.items[2]
  it('lists the settings in reading order and skips empty ones', () => {
    const labels = detailRows(item).map((r) => r.label)
    expect(labels.slice(0, 3)).toEqual(['Recipe', 'Prompt', 'Prompt sent'])
    expect(labels).toContain('Seed')
    expect(labels).toContain('Size')
    expect(labels).not.toContain('Negative prompt')
  })
  it('same with a new seed: one picture, a different random seed, same settings, card pinned', () => {
    const req = newSeedRequest(item, [item.server.id], () => 0.25)
    expect(req.count).toBe(1)
    expect(req.gpu).toBe(item.server.id)
    expect(req.settings.values.seed).not.toBe(item.settings.values.seed)
    expect({ ...req.settings.values, seed: 0 }).toEqual({ ...item.settings.values, seed: 0 })
    expect(req.settings.models).toEqual(item.settings.models)
    expect(item.settings.values.seed).toBe(1003)
  })
  it('variations: four pictures with random seeds', () => {
    const req = variationsRequest(item, [], () => 0.5)
    expect(req).toMatchObject({ count: 4, seedMode: 'random', gpu: 'both' })
  })
})
