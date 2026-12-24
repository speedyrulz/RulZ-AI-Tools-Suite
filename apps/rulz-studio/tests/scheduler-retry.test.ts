// queue.retry: a failed or cancelled job is replaced in its place, all or nothing; the stop of a cancelled prompt holds;
// the call is checked and the phone does not have it. The rental's counts are in rental-queue.test.ts, workflows in
// workflows-queue.test.ts.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, JobSettings, JobState } from '@shared/types'
import { PHONE_INVOKE } from '@shared/phone'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import type { QueueDone } from '../src/main/scheduler'
import { parseRetryRequest } from '../src/main/validate'
import { makePng, waitFor } from './helpers/fakeClient'
import { createFakeInputs, createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

const open: Harness[] = []
afterEach(() => {
  for (const x of open.splice(0)) x.close()
})

function harness(o: HarnessOptions = {}): Harness {
  const h = createHarness({ servers: [{ name: 'one' }], ...o })
  open.push(h)
  return h
}

const until = (h: Harness, id: string, s: JobState): Promise<void> => waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)
const saved = (h: Harness): { jobs: Job[]; stops?: { promptId: string; jobId: string }[] } => JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8'))

/** Runs one job on the first server to a failure. */
async function fail(h: Harness, id: string, message = 'boom'): Promise<void> {
  await until(h, id, 'queued')
  h.fakes[0].startNext()
  await until(h, id, 'running')
  h.fakes[0].failRunning(message)
  await until(h, id, 'failed')
}

async function done(h: Harness, id: string): Promise<void> {
  await until(h, id, 'queued')
  h.fakes[0].startNext()
  h.fakes[0].finishRunning()
  await until(h, id, 'done')
}

describe('retry', () => {
  it('puts a new job in the place of the old one, with the same settings, seed and extras', async () => {
    const h = harness({ hasTest: () => false })
    await h.scheduler.start()
    const pattern = { prompt: 'a {red|blue} boat', picks: [] } as unknown as Job['promptPattern']
    const first = h.scheduler.submitJobs({
      jobs: [1, 2, 3].map((seed) => ({ settings: makeSettings({ values: { prompt: `p${seed}`, seed, steps: 8 } }), promptPattern: pattern })),
      gpu: 'both',
      tags: ['set']
    })
    const other = h.submit({}).jobIds[0]
    await done(h, first.jobIds[0])
    await fail(h, first.jobIds[1], 'out of memory')
    const old = structuredClone(h.job(first.jobIds[1]))
    expect(old).toMatchObject({ state: 'failed', index: 1, tags: ['set'] })

    const { jobIds } = h.scheduler.retry({ jobIds: [old.id], gpu: 'both' })
    expect(jobIds).toHaveLength(1)
    expect(jobIds[0]).not.toBe(old.id)
    expect(h.scheduler.list().map((j) => j.id)).toEqual([first.jobIds[0], jobIds[0], first.jobIds[2], other])
    const fresh = saved(h).jobs[1]
    expect(fresh).toEqual({
      id: jobIds[0],
      batchId: old.batchId,
      index: 1,
      settings: old.settings,
      sentPrompt: old.sentPrompt,
      state: 'waiting',
      createdAt: fresh.createdAt,
      resultIds: [],
      tags: ['set'],
      promptPattern: pattern
    })
    expect(fresh.createdAt).toBeGreaterThanOrEqual(old.createdAt)

    // its place in the list is also its turn: before the later batch
    for (let i = 0; i < 2; i++) {
      await waitFor(() => h.fakes[0].pending.length === 1)
      h.fakes[0].startNext()
      h.fakes[0].finishRunning()
    }
    await until(h, jobIds[0], 'done')
    await until(h, first.jobIds[2], 'done')
    expect(h.job(other).state).not.toBe('done')
    const item = h.library.get(`${jobIds[0]}-1`)
    expect(item).toMatchObject({ batchId: old.batchId, settings: old.settings })
  })

  it('takes a pinned card, also one that is only offline, and refuses one that is not in use', async () => {
    const h = harness({ servers: [{ name: 'one' }, { name: 'two' }] })
    await h.scheduler.start()
    const [id] = h.submit({ gpu: 'test:one' }).jobIds
    await fail(h, id)
    h.fakes[1].online = false
    await h.scheduler.refresh()
    const [again] = h.scheduler.retry({ jobIds: [id], gpu: 'test:two' }).jobIds
    expect(h.job(again).pinnedServerId).toBe('test:two')
    await h.scheduler.refresh()
    expect(h.job(again)).toMatchObject({ state: 'waiting', waitReason: 'two is offline' })
    await h.scheduler.cancel(again)
    h.handles.splice(1, 1)
    expect(() => h.scheduler.retry({ jobIds: [again], gpu: 'test:two' })).toThrow('switched off or not in the server list')
    expect(() => h.scheduler.retry({ jobIds: [again], gpu: 'rental:rulz-studio-0a1b2c3d' })).toThrow('This rental is gone. You can run it again on your own card.')
    expect(h.job(again).state).toBe('cancelled')
  })

  it('one that cannot be retried refuses them all and changes nothing', async () => {
    const h = harness({ servers: [{ name: 'one' }] })
    await h.scheduler.start()
    const ids = h.submit({ count: 4 }).jobIds
    await fail(h, ids[0])
    await done(h, ids[1])
    const before = structuredClone(h.scheduler.list())
    const seen = h.jobsSeen.length
    const refused = (jobIds: string[], why: string | RegExp): void => expect(() => h.scheduler.retry({ jobIds, gpu: 'both' })).toThrow(why)
    refused([ids[0], ids[1]], 'Nothing was retried, because of number 2: This job is done')
    refused([ids[0], ids[3]], /number 4: This job has not ended yet/)
    refused([ids[0], 'no-such-job'], 'not in the queue any more')
    refused([], 'No job to retry')
    expect(h.scheduler.list().map((j) => j.id)).toEqual(before.map((j) => j.id))
    expect(h.job(ids[0])).toEqual(before[0])
    expect(h.jobsSeen.length).toBe(seen)
  })

  it('a double click queues the job once', async () => {
    const h = harness()
    await h.scheduler.start()
    const [id] = h.submit({}).jobIds
    await fail(h, id)
    const { jobIds } = h.scheduler.retry({ jobIds: [id, id], gpu: 'both' })
    expect(jobIds).toHaveLength(1)
    expect(() => h.scheduler.retry({ jobIds: [id], gpu: 'both' })).toThrow('This job is not in the queue any more. It was retried already, or cleared.')
    expect(h.scheduler.list()).toHaveLength(1)
    // and the retry can be retried
    await fail(h, jobIds[0])
    expect(h.scheduler.retry({ jobIds, gpu: 'both' }).jobIds[0]).not.toBe(id)
  })

  it('refuses a job whose picture is gone, or whose recipe is', async () => {
    const inputs = createFakeInputs()
    const h = harness({ inputs })
    const image = (await inputs.add(makePng(64, 48, 1), 'image')).ref
    const mask = (await inputs.add(makePng(64, 48, 2), 'mask')).ref
    const settings: JobSettings = makeSettings({ recipeId: 'test-edit', values: { prompt: 'p', seed: 1, image, mask } })
    await h.scheduler.start()
    const [id] = h.submit({ settings }).jobIds
    await waitFor(() => !!h.job(id).promptId)
    await fail(h, id)
    inputs.drop(mask)
    expect(() => h.scheduler.retry({ jobIds: [id], gpu: 'both' })).toThrow('The picture to edit is gone')
    const [lost] = h.submit({ settings: makeSettings({ recipeId: 'gone' }) }).jobIds
    await until(h, lost, 'failed')
    expect(() => h.scheduler.retry({ jobIds: [lost], gpu: 'both' })).toThrow('Unknown recipe or variant: gone / turbo')
    expect(h.scheduler.list().map((j) => j.id)).toEqual([id, lost])
  })

  it('leaves the pictures of a listed LoRA test to the test; once it was removed, the new job belongs to none', async () => {
    let listed = true
    const h = harness({ hasTest: (id) => listed && id === 't1' })
    await h.scheduler.start()
    const [id] = h.scheduler.submitJobs({ jobs: [{ settings: makeSettings() }], gpu: 'both', testId: 't1', tags: ['test:a'] }).jobIds
    await fail(h, id)
    expect(() => h.scheduler.retry({ jobIds: [id], gpu: 'both' })).toThrow('This picture belongs to a LoRA test')
    listed = false
    const [again] = h.scheduler.retry({ jobIds: [id], gpu: 'both' }).jobIds
    expect(h.job(again)).toMatchObject({ tags: ['test:a'] })
    expect(h.job(again).testId).toBeUndefined()
    await done(h, again)
    expect(h.library.get(`${again}-1`)?.testId).toBeUndefined()
    // nobody to ask: a test counts as listed
    const quiet = harness()
    await quiet.scheduler.start()
    const [own] = quiet.scheduler.submitJobs({ jobs: [{ settings: makeSettings() }], gpu: 'both', testId: 't1' }).jobIds
    await fail(quiet, own)
    expect(() => quiet.scheduler.retry({ jobIds: [own], gpu: 'both' })).toThrow('LoRA test')
  })

  it('counts each end once for the note of the finished queue', async () => {
    const calls: QueueDone[] = []
    const h = harness({ onQueueDone: (r) => calls.push(r) })
    await h.scheduler.start()
    const ids = h.submit({ count: 2 }).jobIds
    await fail(h, ids[0])
    const [again] = h.scheduler.retry({ jobIds: [ids[0]], gpu: 'both' }).jobIds
    for (let i = 0; i < 2; i++) {
      await waitFor(() => h.fakes[0].pending.length === 1)
      h.fakes[0].startNext()
      h.fakes[0].finishRunning()
    }
    await until(h, again, 'done')
    await until(h, ids[1], 'done')
    await waitFor(() => calls.length === 1)
    expect(calls[0]).toMatchObject({ done: 2, failed: 1 })
  })

  it('finished jobs can be cleared afterwards, and the retry stays through a restart', async () => {
    const h = harness()
    await h.scheduler.start()
    const ids = h.submit({ count: 2 }).jobIds
    await fail(h, ids[0])
    const [again] = h.scheduler.retry({ jobIds: [ids[0]], gpu: 'both' }).jobIds
    await done(h, h.job(ids[1]).promptId ? ids[1] : again)
    h.scheduler.clearFinished()
    const left = h.scheduler.list().map((j) => j.id)
    expect(left).toHaveLength(1)
    h.close(true)
    open.splice(open.indexOf(h), 1)
    const b = harness({ dirs: { root: h.root, appData: h.appData }, fakes: h.fakes })
    await b.scheduler.start()
    expect(b.scheduler.list().map((j) => j.id)).toEqual(left)
    await done(b, left[0])
  })
})

describe('the retry of a job that was cancelled while it ran', () => {
  it('leaves the stop of the old prompt in force, with its memory, also after a restart', async () => {
    const h = harness({ servers: [{ name: 'one' }, { name: 'two' }] })
    // both share this PC's memory; the second load does not fit beside the first
    for (const f of h.fakes) f.stats.ramFreeGiB = 40
    await h.scheduler.start()
    const [id] = h.submit({ gpu: 'test:one' }).jobIds
    await until(h, id, 'queued')
    h.fakes[0].startNext()
    await until(h, id, 'running')
    const prompt = h.job(id).promptId as string
    h.fakes[0].failStops = true
    await h.scheduler.cancel(id)
    const [again] = h.scheduler.retry({ jobIds: [id], gpu: 'test:two' }).jobIds
    expect(saved(h).stops).toMatchObject([{ promptId: prompt, jobId: id }])
    await waitFor(() => /free RAM/.test(h.job(again).waitReason ?? ''), 4000, 'waiting for memory')
    // the prompt still counts as RulZ Render's own, not as another program's
    expect(h.scheduler.others()).toEqual([])
    h.close(true)
    open.splice(open.indexOf(h), 1)

    const b = harness({ servers: [{ name: 'one' }, { name: 'two' }], dirs: { root: h.root, appData: h.appData }, fakes: h.fakes })
    await b.scheduler.start()
    await b.scheduler.refresh()
    expect(b.job(again).waitReason).toMatch(/free RAM/)
    b.fakes[0].failStops = false
    await b.scheduler.refresh()
    expect(b.fakes[0].log.interrupted).toContain(prompt)
    await b.scheduler.refresh()
    await until(b, again, 'queued')
    expect(saved(b).stops ?? []).toEqual([])
    expect(b.fakes[1].log.queued).toHaveLength(1)
  })

  it('on the same card it waits behind the old prompt, whose end does not touch it', async () => {
    const h = harness()
    await h.scheduler.start()
    const [id] = h.submit({}).jobIds
    await until(h, id, 'queued')
    h.fakes[0].startNext()
    await until(h, id, 'running')
    h.fakes[0].failStops = true
    await h.scheduler.cancel(id)
    const [again] = h.scheduler.retry({ jobIds: [id], gpu: 'both' }).jobIds
    h.fakes[0].finishRunning() // it ran to its end after all
    h.fakes[0].failStops = false
    await h.scheduler.refresh()
    await h.scheduler.refresh()
    await done(h, again)
    expect(h.scheduler.list().map((j) => j.id)).toEqual([again])
    expect(h.library.get(`${id}-1`)).toBeNull()
    expect(h.library.get(`${again}-1`)?.jobId).toBe(again)
  })
})

describe('the call', () => {
  it('is checked before the queue sees it', () => {
    const retry = vi.fn(() => ({ jobIds: ['n'] }))
    const h = createHandlers({ scheduler: { retry } } as unknown as IpcDeps)
    expect(h['queue.retry']({ jobIds: ['a-1', 'a-2'], gpu: 'both', more: 1 })).toEqual({ jobIds: ['n'] })
    expect(retry).toHaveBeenCalledWith({ jobIds: ['a-1', 'a-2'], gpu: 'both' })
    const many = Array.from({ length: 401 }, (_x, i) => `j${i}`)
    for (const bad of [undefined, null, 'a-1', ['a-1'], {}, { jobIds: 'a-1', gpu: 'both' }, { jobIds: [], gpu: 'both' }, { jobIds: many, gpu: 'both' }, { jobIds: ['a-1', 'a-1'], gpu: 'both' }, { jobIds: ['../x'], gpu: 'both' }, { jobIds: [7], gpu: 'both' }, { jobIds: ['a-1'] }, { jobIds: ['a-1'], gpu: 5 }, { jobIds: ['a-1'], gpu: 'a b' }]) {
      expect(() => h['queue.retry'](bad), JSON.stringify(bad)).toThrow()
    }
    expect(retry).toHaveBeenCalledTimes(1)
    expect(parseRetryRequest({ jobIds: many.slice(0, 400), gpu: 'manual:http://127.0.0.1:8188' }).jobIds).toHaveLength(400)
  })

  it('is not open to the phone', () => {
    expect(PHONE_INVOKE.has('queue.retry')).toBe(false)
  })
})
