// How the job list reaches the window: a notice names the jobs that changed, the others keep their object, and the window
// ends up with the same list as the main process, whichever of a notice and an answer comes first.
import { afterEach, describe, expect, it, vi } from 'vitest'
import { applyJobsChange, createJobsFeed, withNotices } from '@shared/jobsFeed'
import type { Job } from '@shared/types'
import { startEvents } from '@renderer/stores/events'
import { useJobs } from '@renderer/stores/jobs'
import { boot, teardown } from './helpers'

const settings = { recipeId: 'r', variantId: 'v', values: { prompt: 'ein Boot 🚣' }, loras: [], models: {} } as unknown as Job['settings']
const job = (id: string, more: Partial<Job> = {}): Job => ({ id, batchId: 'b', index: 0, settings, sentPrompt: '', state: 'waiting', createdAt: 1, resultIds: [], ...more })
/** What the scheduler gives: one frozen copy of an ended job, a new copy of any other each time. */
const ended = (id: string): Job => Object.freeze(job(id, { state: 'done', resultIds: [`${id}-1`] }))
const over = <T>(x: T): T => structuredClone(x) // the way to the window

describe('createJobsFeed', () => {
  it('sends a job only when it is new or not the same as before', () => {
    const feed = createJobsFeed()
    const old = [ended('a'), ended('b')]
    expect(feed([...old, job('c'), job('d')])).toEqual({ ids: ['a', 'b', 'c', 'd'], changed: [...old, job('c'), job('d')] })
    // new copies of the waiting ones with the same content: nothing to say
    expect(feed([...old, job('c'), job('d')])).toBeUndefined()
    const running = job('c', { state: 'running', progress: { value: 1, max: 8 } })
    expect(feed([...old, running, job('d')])).toEqual({ changed: [running] })
    expect(feed([...old, job('c', { state: 'running', progress: { value: 2, max: 8 } }), job('d')])?.changed).toHaveLength(1)
  })

  it('sends the ids when the list got shorter, longer or another order', () => {
    const feed = createJobsFeed()
    feed([ended('a'), job('b')])
    expect(feed([job('b')])).toEqual({ ids: ['b'], changed: [] })
    expect(feed([job('b'), job('c')])).toEqual({ ids: ['b', 'c'], changed: [job('c')] })
    expect(feed([job('c'), job('b')])).toEqual({ ids: ['c', 'b'], changed: [] })
    expect(feed([])).toEqual({ ids: [], changed: [] })
    expect(feed([])).toBeUndefined()
  })

  it('names every job again once the window has read the whole list', () => {
    const feed = createJobsFeed()
    const list = [ended('a'), job('b')]
    feed(list)
    feed.restart()
    expect(feed(list)).toEqual({ ids: ['a', 'b'], changed: list })
    expect(feed(list)).toBeUndefined()
    feed.restart()
    expect(feed([])).toEqual({ ids: [], changed: [] }) // the window may have read jobs that are gone now
  })

  it('a job that comes back after it left is sent again', () => {
    const feed = createJobsFeed()
    const a = ended('a')
    feed([a])
    feed([])
    expect(feed([a])).toEqual({ ids: ['a'], changed: [a] })
  })
})

describe('applyJobsChange', () => {
  it('gives the list of the main process, step by step, and keeps the objects of the others', () => {
    const feed = createJobsFeed()
    const a = ended('a')
    const steps: Job[][] = [
      [a, job('b'), job('c')],
      [a, job('b', { state: 'running' }), job('c')],
      [a, ended('b'), job('c', { state: 'queued' })],
      [a, job('b2'), job('c', { state: 'running' })], // b was retried: a new job in its place
      [job('b2'), job('c', { state: 'running' }), job('d')],
      []
    ]
    let shown: Job[] = []
    for (const list of steps) {
      const before = new Map(shown.map((j) => [j.id, j]))
      const change = feed(list)!
      shown = applyJobsChange(shown, over(change))!
      expect(shown).toEqual(list)
      for (const j of shown) if (before.has(j.id) && !change.changed.some((x) => x.id === j.id)) expect(j).toBe(before.get(j.id))
    }
  })

  it('is null for a job it does not know', () => {
    expect(applyJobsChange([], { changed: [job('a')] })).toBeNull()
    expect(applyJobsChange([job('a')], { ids: ['a', 'b'], changed: [] })).toBeNull()
  })
})

describe('withNotices', () => {
  it('a notice that came while the list was read wins, and brings no job back that has left', () => {
    const list = [job('a'), job('b')]
    expect(withNotices(list, [])).toEqual(list)
    expect(withNotices(list, [{ changed: [job('b', { state: 'running' }), job('gone')] }])).toEqual([job('a'), job('b', { state: 'running' })])
    expect(withNotices(list, [{ ids: ['b', 'c'], changed: [job('c')] }, { changed: [job('c', { state: 'queued' })] }])).toEqual([job('b'), job('c', { state: 'queued' })])
    expect(withNotices(list, [{ ids: [], changed: [] }])).toEqual([])
  })
})

describe('the job store', () => {
  let stop = (): void => undefined
  afterEach(() => {
    stop()
    teardown()
  })

  it('keeps the objects of the jobs a notice does not name', async () => {
    const h = await boot()
    stop = startEvents()
    const before = useJobs.getState().jobs
    expect(before.length).toBeGreaterThan(2)
    const changed = { ...over(before[1]), waitReason: 'RAM' }
    h.fake.fake.state.jobs[1] = over(changed)
    h.fake.fake.sendJobs({ changed: [over(changed)] })
    const after = useJobs.getState().jobs
    expect(after[1]).toEqual(changed)
    expect(after.filter((j, i) => j === before[i])).toHaveLength(before.length - 1)
    expect(after).toEqual(h.fake.fake.state.jobs)
  })

  it('reads the whole list once when a notice names a job it does not know', async () => {
    const h = await boot()
    stop = startEvents()
    const { state } = h.fake.fake
    useJobs.setState({ jobs: [] }) // as if the first read had failed
    const list = vi.spyOn(h.fake.queue, 'list')
    h.fake.fake.sendJobs({ changed: [over(state.jobs[0])] })
    h.fake.fake.sendJobs({ changed: [over(state.jobs[0])] })
    await vi.waitFor(() => expect(useJobs.getState().jobs).toEqual(state.jobs))
    expect(list).toHaveBeenCalledTimes(1)
  })

  it('does not go on showing what it read between two notices when that is over again', async () => {
    const h = await boot()
    stop = startEvents()
    const { state } = h.fake.fake
    const feed = createJobsFeed()
    const tell = (): void => {
      const change = feed(over(state.jobs))
      if (change) h.fake.fake.sendJobs(over(change))
    }
    // as the main process answers the window (index.ts)
    vi.spyOn(h.fake.queue, 'list').mockImplementation(async () => (feed.restart(), over(state.jobs)))
    const first = state.jobs[0]
    state.jobs[0] = { ...first, waitReason: 'one is busy' }
    tell()
    state.jobs[0] = { ...first, waitReason: 'one is offline' }
    await useJobs.getState().load() // after a retry, or a reload of the page
    expect(useJobs.getState().jobs[0].waitReason).toBe('one is offline')
    state.jobs[0] = { ...first, waitReason: 'one is busy' }
    tell()
    expect(useJobs.getState().jobs).toEqual(state.jobs)
  })

  it('a notice that overtakes the answer of queue.list is not lost', async () => {
    const h = await boot()
    stop = startEvents()
    const { state } = h.fake.fake
    const early = over(state.jobs)
    vi.spyOn(h.fake.queue, 'list').mockImplementation(async () => {
      state.jobs[0] = { ...state.jobs[0], error: 'boom' }
      h.fake.fake.sendJobs({ changed: [over(state.jobs[0])] })
      return early
    })
    await useJobs.getState().load()
    expect(useJobs.getState().jobs).toEqual(state.jobs)
    expect(useJobs.getState().jobs[0].error).toBe('boom')
  })
})
