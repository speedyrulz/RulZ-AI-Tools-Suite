import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { MAX_SEED, TEST_MAX_CELLS } from '@shared/types'
import { stamp } from '../src/main/scheduler/ids'
import { waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

let h: Harness | undefined
afterEach(() => {
  h?.close()
  h = undefined
})

const entries = (n: number): { settings: ReturnType<typeof makeSettings> }[] =>
  Array.from({ length: n }, (_x, i) => ({ settings: makeSettings({ values: { prompt: `p${i}`, seed: i * 10, steps: 4 + i } }) }))

describe('submitJobs', () => {
  it('makes one job per entry with its own settings, one batch, positions as index, test id and tags', () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    const { batchId, jobIds } = h.scheduler.submitJobs({ jobs: entries(3), gpu: 'both', testId: 'T1', tags: ['test', 'test: x'] })
    const jobs = h.scheduler.list()
    expect(jobIds.length).toBe(3)
    expect(jobs.map((j) => j.id)).toEqual(jobIds)
    expect(jobs.every((j) => j.batchId === batchId && j.state === 'waiting' && j.testId === 'T1')).toBe(true)
    expect(jobs.map((j) => j.index)).toEqual([0, 1, 2])
    expect(jobs.map((j) => j.settings.values.seed)).toEqual([0, 10, 20])
    expect(jobs.map((j) => j.settings.values.steps)).toEqual([4, 5, 6])
    expect(jobs.map((j) => j.sentPrompt)).toEqual(['p0', 'p1', 'p2'])
    expect(jobs.every((j) => JSON.stringify(j.tags) === JSON.stringify(['test', 'test: x']))).toBe(true)
    expect(jobs[0].tags).not.toBe(jobs[1].tags)
  })

  it('deep-clones the settings and clamps the seed like submit', () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    const e = entries(2)
    e[1].settings.values.seed = -5
    h.scheduler.submitJobs({ jobs: e, gpu: 'both' })
    e[0].settings.values.prompt = 'changed after'
    const jobs = h.scheduler.list()
    expect(jobs[0].settings.values.prompt).toBe('p0')
    expect(jobs[1].settings.values.seed).toBe(0)
    e[0].settings.values.seed = MAX_SEED + 5000
    h.scheduler.submitJobs({ jobs: [e[0]], gpu: 'both' })
    expect(h.scheduler.list()[2].settings.values.seed).toBe(MAX_SEED)
    expect(jobs[0].testId).toBeUndefined()
    expect(jobs[0].tags).toBeUndefined()
  })

  it('pins a single server and rejects 0 or too many entries', () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    h.scheduler.submitJobs({ jobs: entries(2), gpu: 'test:slow' })
    expect(h.scheduler.list().every((j) => j.pinnedServerId === 'test:slow')).toBe(true)
    expect(() => h?.scheduler.submitJobs({ jobs: [], gpu: 'both' })).toThrow()
    expect(() => h?.scheduler.submitJobs({ jobs: entries(TEST_MAX_CELLS + 1), gpu: 'both' })).toThrow()
    expect(h.scheduler.submitJobs({ jobs: entries(TEST_MAX_CELLS), gpu: 'both' }).jobIds.length).toBe(TEST_MAX_CELLS)
    const ids = h.scheduler.list().map((j) => j.id)
    expect(new Set(ids).size).toBe(ids.length)
  })

  it('saves jobs.json with the test id and tags, and a restart loads them (and old jobs without them)', async () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    h.scheduler.submitJobs({ jobs: entries(1), gpu: 'both', testId: 'T9', tags: ['test'] })
    h.submit({ count: 1 })
    const file = join(h.appData, 'jobs.json')
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { jobs: { testId?: string; tags?: string[] }[] }
    expect(saved.jobs[0].testId).toBe('T9')
    expect(saved.jobs[0].tags).toEqual(['test'])
    expect(saved.jobs[1].testId).toBeUndefined()
    const dirs = { root: h.root, appData: h.appData }
    const fakes = h.fakes
    h.close(true)
    const h2 = createHarness({ dirs, fakes })
    for (const f of fakes) f.online = false
    h = h2
    await h2.scheduler.start()
    const jobs = h2.scheduler.list()
    expect(jobs.length).toBe(2)
    expect(jobs[0].testId).toBe('T9')
    expect(jobs[0].tags).toEqual(['test'])
    expect(jobs[1].testId).toBeUndefined()
  })

  it('runs the jobs and files each picture with the test id and the tags', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    await h.scheduler.start()
    const { jobIds } = h.scheduler.submitJobs({ jobs: entries(2), gpu: 'both', testId: 'T7', tags: ['test', ' test: y ', 'test', ''] })
    await waitFor(() => jobIds.every((id) => h?.job(id).state === 'done'), 6000, 'both jobs done')
    for (const id of jobIds) {
      const item = h.library.get(`${id}-1`)
      expect(item?.testId).toBe('T7')
      expect(item?.kind).toBe('image')
      expect(item?.tags).toEqual(['test', 'test: y'])
    }
    expect(h.library.query({ testId: 'T7' }).total).toBe(2)
    expect(h.library.query({ tag: 'test: y' }).total).toBe(2)
  })
})

describe('submitJobs and the test id', () => {
  it('never gives a job the id of its test (the grid is "<testId>-1")', () => {
    // every random pick is 0, so the first id of a second is "...-0000": the id the test took
    const t = new Date(2026, 11, 10, 9, 8, 7).getTime()
    h = createHarness({ random: () => 0, now: () => t })
    for (const f of h.fakes) f.online = false
    const testId = `${stamp(t)}-0000`
    const { jobIds } = h.scheduler.submitJobs({ jobs: entries(3), gpu: 'both', testId, tags: ['test'] })
    expect(jobIds.length).toBe(3)
    expect(jobIds).not.toContain(testId)
    expect(new Set(jobIds).size).toBe(3)
  })
})
