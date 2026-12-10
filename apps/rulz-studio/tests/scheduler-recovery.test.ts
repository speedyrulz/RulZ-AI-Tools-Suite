import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { JobState } from '@shared/types'
import { ComfyHttpError, waitFor, removeDir, type FakeComfy } from './helpers/fakeClient'
import { createHarness, type Harness } from './helpers/fakeRecipes'

const open: Harness[] = []
let rootToClean: string | undefined

afterEach(() => {
  for (const h of open.splice(0)) h.close(true)
  if (rootToClean) removeDir(rootToClean)
  rootToClean = undefined
})

function track(h: Harness): Harness {
  open.push(h)
  rootToClean ??= h.root
  return h
}

/** Starts an app with one running job, then "closes" it, keeping the server and the folders. */
async function runningThenClose(opts: { servers?: { name: string }[] } = {}): Promise<{ fake: FakeComfy; jobId: string; dirs: { root: string; appData: string } }> {
  const h1 = track(createHarness({ servers: opts.servers ?? [{ name: 'only' }] }))
  await h1.scheduler.start()
  const jobId = h1.submit({ count: 1 }).jobIds[0]
  await waitFor(() => h1.job(jobId).state === 'queued', 4000, 'queued')
  h1.fakes[0].startNext()
  await waitFor(() => h1.job(jobId).state === 'running', 4000, 'running')
  h1.close(true)
  open.splice(open.indexOf(h1), 1)
  return { fake: h1.fakes[0], jobId, dirs: { root: h1.root, appData: h1.appData } }
}

function reopen(fake: FakeComfy, dirs: { root: string; appData: string }): Harness {
  return track(createHarness({ servers: [{ name: 'only' }], fakes: [fake], dirs }))
}

const stateOf = (h: Harness, id: string): JobState => h.job(id).state

describe('recovery after a restart', () => {
  it('(a) server up with the finished job in its history: collects it', async () => {
    const { fake, jobId, dirs } = await runningThenClose()
    fake.finishRunning(2500) // finished while Studio was closed
    const h2 = reopen(fake, dirs)
    expect(h2.scheduler.list()).toEqual([]) // nothing loaded before start()
    await h2.scheduler.start()
    await waitFor(() => stateOf(h2, jobId) === 'done', 4000, 'recovered job done')
    expect(h2.job(jobId).resultIds).toEqual([`${jobId}-1`])
    const item = h2.library.get(`${jobId}-1`)
    expect(item?.apiPrompt['9'].inputs.filename_prefix).toBe(`RulZ Studio/${jobId}`)
    expect(existsSync(item?.file ?? '')).toBe(true)
    expect(h2.added.flat().length).toBe(1)
  })

  it('(b) server restarted: the file is found by name', async () => {
    const { fake, jobId, dirs } = await runningThenClose()
    fake.finishQuietly() // the picture is on disk
    fake.restart() // history gone
    expect(fake.history_.size).toBe(0)
    const h2 = reopen(fake, dirs)
    await h2.scheduler.start()
    await waitFor(() => stateOf(h2, jobId) === 'done', 4000, 'recovered by file name')
    expect(fake.log.fetched).toContain(`RulZ Studio/${jobId}_00001_.png`)
    expect(h2.library.has(jobId)).toBe(true)
    expect(h2.scheduler.status()[0].heldModelKey).toBeUndefined()
  })

  it('(c) nothing found: the job fails as lost', async () => {
    const { fake, jobId, dirs } = await runningThenClose()
    fake.restart()
    const h2 = reopen(fake, dirs)
    await h2.scheduler.start()
    await waitFor(() => stateOf(h2, jobId) === 'failed', 4000, 'lost job')
    expect(h2.job(jobId).error).toBe('Lost: the server restarted before this job finished')
    expect(h2.library.has(jobId)).toBe(false)
  })

  it('(d) a server that is still running the job: keeps tracking, then collects on the event', async () => {
    const { fake, jobId, dirs } = await runningThenClose()
    const h2 = reopen(fake, dirs)
    await h2.scheduler.start()
    expect(stateOf(h2, jobId)).toBe('running')
    fake.finishRunning()
    await waitFor(() => stateOf(h2, jobId) === 'done', 4000, 'finished after recovery')
    expect(h2.library.has(jobId)).toBe(true)
  })

  it('(e) a server that is offline: keeps the job, recovers when it comes back', async () => {
    const { fake, jobId, dirs } = await runningThenClose()
    fake.finishRunning()
    fake.online = false
    const h2 = reopen(fake, dirs)
    await h2.scheduler.start()
    expect(stateOf(h2, jobId)).toBe('running')
    expect(h2.scheduler.status()[0].online).toBe(false)
    await h2.scheduler.refresh()
    expect(stateOf(h2, jobId)).toBe('running') // no verdict while the server is silent
    fake.online = true
    await h2.scheduler.refresh()
    await waitFor(() => stateOf(h2, jobId) === 'done', 4000, 'recovered when back')
  })

  it('(f) a job already in the library is marked done without fetching again', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }] }))
    await h1.scheduler.start()
    const jobId = h1.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h1.job(jobId).state === 'queued', 4000, 'queued')
    h1.fakes[0].startNext()
    h1.fakes[0].finishRunning()
    await waitFor(() => h1.job(jobId).state === 'done', 4000, 'done')
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    // as if the app died before it saved the 'done'
    const file = join(h1.appData, 'jobs.json')
    const saved = JSON.parse(readFileSync(file, 'utf8'))
    saved.jobs[0].state = 'collecting'
    saved.jobs[0].resultIds = []
    writeFileSync(file, JSON.stringify(saved))
    const fake = h1.fakes[0]
    fake.log.fetched.length = 0
    fake.log.historyCalls.length = 0
    const h2 = reopen(fake, { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    expect(stateOf(h2, jobId)).toBe('done')
    expect(h2.job(jobId).resultIds).toEqual([`${jobId}-1`])
    expect(fake.log.fetched).toEqual([]) // the history says one output, and it is filed: nothing fetched again
  })

  it('(f2) a job with only some outputs filed collects the rest, and is done only with all of them', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only', outputs: 3 }] }))
    await h1.scheduler.start()
    const jobId = h1.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h1.job(jobId).state === 'queued', 4000, 'queued')
    const realAdd = h1.library.add.bind(h1.library)
    h1.library.add = (r) => (r.outputIndex === 2 ? new Promise(() => undefined) : realAdd(r)) // the app dies here
    h1.fakes[0].startNext()
    h1.fakes[0].finishRunning()
    await waitFor(() => h1.library.has(jobId), 4000, 'first output filed')
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    const fake = h1.fakes[0]
    fake.log.fetched.length = 0
    const h2 = reopen(fake, { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    await waitFor(() => stateOf(h2, jobId) === 'done', 4000, 'recovered job done')
    expect(h2.job(jobId).resultIds).toEqual([`${jobId}-1`, `${jobId}-2`, `${jobId}-3`])
    expect(h2.library.query({}).total).toBe(3)
    expect(fake.log.fetched).toEqual([`RulZ Studio/${jobId}_00002_.png`, `RulZ Studio/${jobId}_00003_.png`])
    expect(h2.added.flat().map((i) => i.id)).toEqual([`${jobId}-2`, `${jobId}-3`])
  })

  it('(i) a job whose POST had no answer when the app closed: followed when the server has it', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }] }))
    await h1.scheduler.start()
    h1.fakes[0].loseAnswerNext = true
    const id = h1.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /did not answer/.test(h1.job(id).waitReason ?? ''), 4000, 'no-answer reason')
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    const saved = JSON.parse(readFileSync(join(h1.appData, 'jobs.json'), 'utf8'))
    expect(saved.unconfirmed).toEqual([id])
    const fake = h1.fakes[0]
    const h2 = reopen(fake, { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    expect(stateOf(h2, id)).toBe('queued')
    fake.startNext()
    fake.finishRunning()
    await waitFor(() => stateOf(h2, id) === 'done', 4000, 'done')
    expect(fake.log.queued.length).toBe(1)
  })

  it('(j) a job whose POST had no answer and never arrived: sent again after the restart', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }] }))
    await h1.scheduler.start()
    h1.fakes[0].rejectNext = new ComfyHttpError('Could not reach http://only.test/prompt: socket hang up', 0, null)
    const id = h1.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /did not answer/.test(h1.job(id).waitReason ?? ''), 4000, 'no-answer reason')
    const first = h1.job(id).promptId
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    const fake = h1.fakes[0]
    const h2 = reopen(fake, { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    await waitFor(() => fake.log.queued.length === 1, 4000, 'sent again')
    expect(stateOf(h2, id)).toBe('queued')
    expect(h2.job(id).promptId).toBe(fake.log.queued[0])
    expect(h2.job(id).promptId).not.toBe(first)
  })

  it('(g) waiting jobs stay waiting, and go out once a server is there', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }] }))
    h1.fakes[0].online = false
    const id = h1.submit({ count: 1 }).jobIds[0]
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    h1.fakes[0].online = false
    const h2 = reopen(h1.fakes[0], { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    expect(stateOf(h2, id)).toBe('waiting')
    h1.fakes[0].online = true
    await h2.scheduler.refresh()
    await waitFor(() => stateOf(h2, id) === 'queued', 4000, 'sent after the restart')
  })

  it('(h) an unreadable jobs.json is kept aside and Studio starts empty', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }] }))
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    const file = join(h1.appData, 'jobs.json')
    writeFileSync(file, '{ not json')
    const h2 = reopen(h1.fakes[0], { root: h1.root, appData: h1.appData })
    await h2.scheduler.start()
    expect(h2.scheduler.list()).toEqual([])
    expect(existsSync(`${file}.bad`)).toBe(true)
  })

  it('keeps new job ids unique against the ones loaded from jobs.json', async () => {
    const h1 = track(createHarness({ servers: [{ name: 'only' }], random: () => 0.5 }))
    h1.fakes[0].online = false
    const first = h1.submit({ count: 2 }).jobIds
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    const h2 = track(createHarness({ servers: [{ name: 'only' }], fakes: h1.fakes, dirs: { root: h1.root, appData: h1.appData }, random: () => 0.5 }))
    await h2.scheduler.start()
    const second = h2.submit({ count: 2 }).jobIds
    expect(new Set([...first, ...second]).size).toBe(4)
  })
})

describe('recovery while Studio runs', () => {
  it('a server restart seen as a socket reconnect fails the job as lost and forgets the held models', async () => {
    const h = track(createHarness({ servers: [{ name: 'only' }] }))
    await h.scheduler.start()
    const warm = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h.job(warm).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => h.job(warm).state === 'done', 4000, 'done')
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h.job(id).state === 'running', 4000, 'running')
    expect(h.scheduler.status()[0].heldModelKey).toBeTruthy()
    h.fakes[0].restart()
    await waitFor(() => h.job(id).state === 'failed', 4000, 'lost after reconnect')
    expect(h.job(id).error).toMatch(/^Lost: the server restarted/)
    expect(h.scheduler.status()[0].heldModelKey).toBeUndefined()
  })

  it('a reconnect without a restart changes nothing', async () => {
    const h = track(createHarness({ servers: [{ name: 'only' }] }))
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h.job(id).state === 'running', 4000, 'running')
    h.fakes[0].emit({ type: 'socket', state: 'closed' })
    h.fakes[0].emit({ type: 'socket', state: 'open' })
    await new Promise((r) => setTimeout(r, 250))
    expect(h.job(id).state).toBe('running')
    h.fakes[0].finishRunning()
    await waitFor(() => h.job(id).state === 'done', 4000, 'done')
  })

  it('events that arrive before the queue answer was handled are replayed', async () => {
    const h = track(createHarness({ servers: [{ name: 'only' }] }))
    await h.scheduler.start()
    const fake = h.fakes[0]
    const original = fake.queuePrompt.bind(fake)
    fake.queuePrompt = async (graph, extra) => {
      const res = await original(graph, extra)
      // the server was quicker than the HTTP answer: start and success before the scheduler knows the id
      fake.startNext()
      fake.finishRunning()
      return res
    }
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h.job(id).state === 'done', 4000, 'done from replayed events')
    expect(h.library.has(id)).toBe(true)
  })
})
