import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { MAX_SEED, type JobState } from '@shared/types'
import { ComfyHttpError } from '../src/main/contracts'
import { pickServer, type PickCandidate } from '../src/main/scheduler/pick'
import { makeId, seedFor } from '../src/main/scheduler/ids'
import { cleanGpuName } from '../src/main/scheduler/util'
import { waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

let h: Harness | undefined

afterEach(() => {
  h?.close()
  h = undefined
})

const state = (id: string): JobState => (h as Harness).job(id).state
const waitState = (id: string, s: JobState): Promise<void> =>
  waitFor(() => state(id) === s, 4000, `job ${id} to be ${s}`)
const sid = (id: string): string | undefined => (h as Harness).job(id).serverId

describe('ids and seeds', () => {
  it('makes unique ids in the yyyyMMdd-HHmmss-xxxx form, even with a constant random and in one second', () => {
    const used = new Set<string>()
    const ms = new Date(2026, 11, 9, 14, 5, 7).getTime()
    const ids = Array.from({ length: 200 }, () => makeId(ms, () => 0.5, used))
    expect(new Set(ids).size).toBe(200)
    for (const id of ids) expect(id).toMatch(/^20261209-140507-[0-9a-z]{4}$/)
  })

  it('numbers seeds for fixed, increment (with wrap) and random', () => {
    const r = (): number => 0.25
    expect([0, 1, 2].map((i) => seedFor('fixed', 42, i, r))).toEqual([42, 42, 42])
    expect([0, 1, 2].map((i) => seedFor('increment', 42, i, r))).toEqual([42, 43, 44])
    expect([0, 1, 2].map((i) => seedFor('increment', MAX_SEED, i, r))).toEqual([MAX_SEED, 0, 1])
    expect(seedFor('increment', MAX_SEED - 1, 3, r)).toBe(1)
    expect(seedFor('random', 5, 0, () => 0)).toBe(0)
    expect(seedFor('random', 5, 0, () => 0.999999999999999)).toBeLessThanOrEqual(MAX_SEED)
    expect(Number.isInteger(seedFor('random', 5, 0, () => 0.123456789))).toBe(true)
    expect(seedFor('fixed', -5, 0, r)).toBe(0)
    expect(seedFor('fixed', 'abc', 0, r)).toBe(0)
  })

  it('submit makes count jobs with their seeds, clamps the count, and pins a single server', () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    const { batchId, jobIds } = h.submit({ count: 3, seedMode: 'increment', settings: makeSettings({ values: { prompt: 'p', seed: MAX_SEED } }) })
    const jobs = h.scheduler.list()
    expect(jobIds.length).toBe(3)
    expect(jobs.map((j) => j.settings.values.seed)).toEqual([MAX_SEED, 0, 1])
    expect(jobs.every((j) => j.batchId === batchId && j.state === 'waiting' && j.pinnedServerId === undefined)).toBe(true)
    expect(jobs.map((j) => j.index)).toEqual([0, 1, 2])
    const fixed = h.submit({ count: 100, seedMode: 'fixed', gpu: 'test:slow', settings: makeSettings({ values: { prompt: 'p', seed: 9 } }) })
    expect(fixed.jobIds.length).toBe(64)
    const more = h.scheduler.list().filter((j) => j.batchId === fixed.batchId)
    expect(more.every((j) => j.settings.values.seed === 9 && j.pinnedServerId === 'test:slow')).toBe(true)
    expect(h.submit({ count: 0 }).jobIds.length).toBe(1)
    const all = h.scheduler.list().map((j) => j.id)
    expect(new Set(all).size).toBe(all.length)
  })

  it('random mode draws every seed from deps.random', () => {
    h = createHarness({ random: seededRandom(3) })
    for (const f of h.fakes) f.online = false
    h.submit({ count: 3, seedMode: 'random' })
    const seeds = h.scheduler.list().map((j) => j.settings.values.seed as number)
    for (const s of seeds) {
      expect(Number.isInteger(s) && s >= 0 && s <= MAX_SEED).toBe(true)
    }
    expect(new Set(seeds).size).toBe(3)
  })
})

describe('pick rules', () => {
  const base = (over: Partial<PickCandidate>): PickCandidate => ({
    id: 'a',
    name: 'A',
    order: 0,
    online: true,
    feedBusy: false,
    holds: false,
    ramFreeGiB: 70,
    vramFreeMiB: 15000,
    reservedGiB: 0,
    ramNeedGiB: 16,
    studioJobs: 0,
    ...over
  })
  const req = { vramNeedMiB: 12000, ramMarginGiB: 12, prefersNvfp4: false }

  it('prefers a holder, then nvfp4 on an RTX 50, then measured speed, then fewer jobs, then order', () => {
    const a = base({ id: 'a', order: 0 })
    const b = base({ id: 'b', name: 'B', order: 1 })
    expect(pickServer([a, b], req)).toEqual({ id: 'a' })
    expect(pickServer([a, { ...b, holds: true }], req)).toEqual({ id: 'b' })
    expect(pickServer([a, { ...b, studioJobs: 0 }, { ...a, id: 'c', order: 2, studioJobs: 1 }], req)).toEqual({ id: 'a' })
    expect(pickServer([{ ...a, studioJobs: 1 }, b], req)).toEqual({ id: 'b' })
    expect(pickServer([{ ...a, secondsPerJob: 15 }, { ...b, secondsPerJob: 9 }], req)).toEqual({ id: 'b' })
    expect(pickServer([{ ...a, gpuName: 'RTX 4060 Ti' }, { ...b, gpuName: 'RTX 5060 Ti' }], { ...req, prefersNvfp4: true })).toEqual({ id: 'b' })
    expect(pickServer([{ ...a, gpuName: 'RTX 4060 Ti' }, { ...b, gpuName: 'RTX 5060 Ti' }], req)).toEqual({ id: 'a' })
    // holding the models beats the nvfp4 card
    expect(pickServer([{ ...a, holds: true, gpuName: 'RTX 4060 Ti' }, { ...b, gpuName: 'RTX 5060 Ti' }], { ...req, prefersNvfp4: true })).toEqual({ id: 'a' })
  })

  it('gives the reasons when nothing fits', () => {
    const r = pickServer([base({ id: 'a', name: '5060 Ti', feedBusy: true }), base({ id: 'b', name: '4060 Ti', ramFreeGiB: 14.1, order: 1 })], req)
    expect(r).toEqual({ reason: 'Waiting: 5060 Ti busy, 4060 Ti needs 28.0 GiB free WSL RAM, has 14.1' })
    expect(pickServer([base({ online: false })], req)).toEqual({ reason: 'A is offline' })
    expect(pickServer([], req)).toEqual({ reason: 'No servers are enabled' })
  })

  it('does not wait on free VRAM: the server frees its own cached models when the next job asks', () => {
    // live 2026-12-10: after one job the card showed 2.4 GiB free, all of it ComfyUI's own cache
    expect(pickServer([base({ vramFreeMiB: 2386 })], req)).toEqual({ id: 'a' })
    expect(pickServer([base({ vramFreeMiB: 0, ramFreeGiB: 14.1 })], req)).toEqual({ reason: 'Waiting: A needs 28.0 GiB free WSL RAM, has 14.1' })
  })

  it('skips the RAM and VRAM rules for a server that holds the models, and counts reserved RAM', () => {
    expect(pickServer([base({ holds: true, ramNeedGiB: 0, ramFreeGiB: 1, vramFreeMiB: 10 })], req)).toEqual({ id: 'a' })
    expect('reason' in pickServer([base({ ramFreeGiB: 40, reservedGiB: 16 })], req)).toBe(true)
    expect(pickServer([base({ ramFreeGiB: 40, reservedGiB: 11 })], req)).toEqual({ id: 'a' })
  })

  it('cleans ComfyUI device names', () => {
    expect(cleanGpuName('cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync')).toBe('RTX 5060 Ti')
    expect(cleanGpuName('NVIDIA GeForce RTX 4060 Ti')).toBe('RTX 4060 Ti')
    expect(cleanGpuName('RTX 4060 Ti')).toBe('RTX 4060 Ti')
    expect(cleanGpuName(undefined)).toBeUndefined()
  })
})

describe('feed rule', () => {
  it('feeds two servers 8 jobs, the fast one more, never with two waiting at one server', async () => {
    // The speeds are far apart on purpose: filing a result (files and a database commit) costs the scheduler tens of ms
    // a job, more on a loaded machine, and with 15 and 45 ms the split came out 4 and 4 there.
    h = createHarness({ servers: [{ name: 'fast', autoMs: 15 }, { name: 'slow', autoMs: 500 }] })
    await h.scheduler.start()
    const { jobIds } = h.submit({ count: 8 })
    await waitFor(() => jobIds.every((id) => state(id) === 'done'), 8000, 'all 8 jobs')
    const onFast = jobIds.filter((id) => sid(id) === 'test:fast').length
    const onSlow = jobIds.filter((id) => sid(id) === 'test:slow').length
    expect(onFast + onSlow).toBe(8)
    expect(onFast).toBeGreaterThan(onSlow)
    expect(onSlow).toBeGreaterThan(0)
    expect(h.fakes[0].maxPending).toBeLessThanOrEqual(1)
    expect(h.fakes[1].maxPending).toBeLessThanOrEqual(1)
    expect(h.library.query({}).total).toBe(8)
    expect(h.added.flat().length).toBe(8)
  })

  it('sends only Studio prompts, with the recipe preview method', async () => {
    h = createHarness({ servers: [{ name: 'fast' }] })
    await h.scheduler.start()
    const { jobIds } = h.submit({ count: 1 })
    await waitState(jobIds[0], 'queued')
    const sent = h.fakes[0].log.extras
    expect(sent.length).toBe(1)
    expect(sent[0].previewMethod).toBe('latent2rgb')
    // Studio picks the prompt id itself: a canonical lowercase UUID, as ComfyUI requires
    expect(sent[0].promptId).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/)
    expect(h.job(jobIds[0]).promptId).toBe(sent[0].promptId)
    expect(h.job(jobIds[0]).promptId).toBe(h.fakes[0].log.queued[0])
  })
})

describe('RAM rule and model affinity', () => {
  it('blocks a second load with a reason, and dispatches when RAM frees', async () => {
    h = createHarness({ servers: [{ name: 'fast', ramFreeGiB: 40 }, { name: 'slow', ramFreeGiB: 40 }] })
    await h.scheduler.start()
    const a = h.submit({ count: 1, settings: makeSettings() }).jobIds[0]
    await waitState(a, 'queued')
    const other = makeSettings({ models: { diffusion: 'other_diffusion.safetensors', textEncoder: 'example_te.safetensors' } })
    const b = h.submit({ count: 1, settings: other }).jobIds[0]
    await h.scheduler.refresh()
    expect(state(b)).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 24\.0/)
    // the first job loads: sampling starts, and the machine really has less RAM free
    h.fakes[0].startNext()
    h.fakes[0].progress(h.job(a).promptId as string, 1, 8)
    for (const f of h.fakes) f.stats.ramFreeGiB = 24
    await h.scheduler.refresh()
    expect(state(b)).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/has 24\.0/)
    for (const f of h.fakes) f.stats.ramFreeGiB = 40
    await h.scheduler.refresh()
    await waitState(b, 'queued')
    expect(sid(b)).toBe('test:slow')
  })

  it('reads the need from the model files, and from the variant when a size is unknown', async () => {
    h = createHarness({ servers: [{ name: 'only', ramFreeGiB: 30 }], fileGiB: 4 })
    await h.scheduler.start()
    // 2 x 4 GiB + 12 margin = 20 <= 30
    const a = h.submit({ count: 1 }).jobIds[0]
    await waitState(a, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(a, 'done')
    // an unknown size falls back to the variant's 17 GiB: 29 <= 30 still fits, 29 > 28 does not
    h.sizes.set('mystery.safetensors', undefined)
    h.fakes[0].stats.ramFreeGiB = 28
    const b = h.submit({ count: 1, settings: makeSettings({ models: { diffusion: 'mystery.safetensors', textEncoder: 'te2.safetensors' } }) }).jobIds[0]
    await h.scheduler.refresh()
    expect(state(b)).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/needs 29\.0 GiB free WSL RAM, has 28\.0/)
    h.fakes[0].stats.ramFreeGiB = 30
    await h.scheduler.refresh()
    await waitState(b, 'queued')
  })

  it('skips the RAM check while the server holds the models, and applies it again after another client ran', async () => {
    h = createHarness({ servers: [{ name: 'fast', ramFreeGiB: 70 }, { name: 'slow', ramFreeGiB: 70 }] })
    await h.scheduler.start()
    const a = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(a, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(a, 'done')
    expect(h.scheduler.status()[0].heldModelKey).toBeTruthy()
    // almost no RAM left on the machine
    for (const f of h.fakes) f.stats.ramFreeGiB = 5
    const same = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(same, 'queued') // held (and proven by the server's history): no RAM check
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(same, 'done')
    // another program runs on the fast server: Studio no longer knows what is loaded
    const foreign = h.fakes[0].addForeign('running')
    await h.scheduler.refresh()
    expect(h.scheduler.status()[0].heldModelKey).toBeUndefined()
    expect(h.scheduler.status()[0].otherJobs).toBe(1)
    expect(h.scheduler.others()).toEqual([{ serverId: 'test:fast', promptId: foreign, state: 'running' }])
    h.fakes[0].finishForeign(foreign)
    const after = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await h.scheduler.refresh()
    expect(state(after)).toBe('waiting')
    expect(h.job(after).waitReason).toMatch(/fast needs 28\.0 GiB free WSL RAM, has 5\.0/)
    for (const f of h.fakes) f.stats.ramFreeGiB = 70
    await h.scheduler.refresh()
    await waitState(after, 'queued')
  })

  it('sends a model-switching job when the fast server is the one that already holds that model', async () => {
    h = createHarness({ servers: [{ name: 'fast' }, { name: 'slow' }] })
    await h.scheduler.start()
    const a = h.submit({ count: 1, gpu: 'test:slow' }).jobIds[0]
    await waitState(a, 'queued')
    h.fakes[1].startNext()
    h.fakes[1].finishRunning()
    await waitState(a, 'done')
    const b = h.submit({ count: 1 }).jobIds[0]
    await waitState(b, 'queued')
    expect(sid(b)).toBe('test:slow') // holds the same models, though 'fast' is first in the list
  })
})

describe('server choice by speed and card', () => {
  it('prefers the server with the lower measured seconds per job', async () => {
    h = createHarness({ servers: [{ name: 'slow' }, { name: 'fast' }] })
    await h.scheduler.start()
    const warm = async (server: number, execMs: number): Promise<void> => {
      for (let n = 0; n < 2; n++) {
        const id = h!.submit({ count: 1, gpu: h!.configs[server].id }).jobIds[0]
        await waitState(id, 'queued')
        h!.fakes[server].startNext()
        h!.fakes[server].finishRunning(execMs)
        await waitState(id, 'done')
      }
    }
    await warm(0, 4000)
    await warm(1, 1000)
    const j = h.submit({ count: 2 }).jobIds
    await waitState(j[0], 'queued')
    expect(sid(j[0])).toBe('test:fast')
    await waitState(j[1], 'queued')
    expect(sid(j[1])).toBe('test:slow') // the feed rule: fast already has one waiting
  })

  it('routes nvfp4 variants to the RTX 50 card', async () => {
    h = createHarness({
      servers: [
        { name: 'old', gpuName: 'cuda:0 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync' },
        { name: 'new', gpuName: 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync' }
      ]
    })
    await h.scheduler.start()
    const fp4 = h.submit({ count: 1, settings: makeSettings({ variantId: 'fp4' }) }).jobIds[0]
    await waitState(fp4, 'queued')
    expect(sid(fp4)).toBe('test:new')
    const normal = h.submit({ count: 1, settings: makeSettings({ variantId: 'turbo' }) }).jobIds[0]
    await waitState(normal, 'queued')
    expect(sid(normal)).toBe('test:old')
    expect(h.scheduler.status().map((s) => s.gpuName)).toEqual(['RTX 4060 Ti', 'RTX 5060 Ti'])
  })
})

describe('pinned jobs', () => {
  it('waits for its own server and never goes elsewhere', async () => {
    h = createHarness({ servers: [{ name: 'fast' }, { name: 'slow' }] })
    h.fakes[1].online = false
    await h.scheduler.start()
    const p = h.submit({ count: 2, gpu: 'test:slow' }).jobIds
    await h.scheduler.refresh()
    expect(p.map(state)).toEqual(['waiting', 'waiting'])
    expect(h.job(p[0]).waitReason).toBe('slow is offline')
    expect(h.fakes[0].log.queued).toEqual([])
    h.fakes[1].online = true
    await h.scheduler.refresh()
    await waitState(p[0], 'queued')
    expect(sid(p[0])).toBe('test:slow')
    expect(h.fakes[0].log.queued).toEqual([])
    expect(h.job(p[1]).waitReason).toBe('Waiting: slow busy')
  })

  it('lets later jobs use a free server while an earlier pinned job waits', async () => {
    h = createHarness({ servers: [{ name: 'fast' }, { name: 'slow' }] })
    h.fakes[1].online = false
    await h.scheduler.start()
    const pinned = h.submit({ count: 1, gpu: 'test:slow' }).jobIds[0]
    const free = h.submit({ count: 1 }).jobIds[0]
    await waitState(free, 'queued')
    expect(sid(free)).toBe('test:fast')
    expect(state(pinned)).toBe('waiting')
  })
})

describe('failures', () => {
  it('fails one job on a 400 with a readable message and carries on', async () => {
    h = createHarness({ servers: [{ name: 'fast' }, { name: 'slow' }] })
    h.fakes[0].rejectNext = new ComfyHttpError('HTTP 400', 400, {
      error: { type: 'prompt_outputs_failed_validation', message: 'Prompt outputs failed validation' },
      node_errors: { '1': { class_type: 'Loader', errors: [{ message: 'Value not in list', details: 'unet_name: x' }] } }
    })
    await h.scheduler.start()
    const ids = h.submit({ count: 3 }).jobIds
    await waitState(ids[0], 'failed')
    expect(h.job(ids[0]).error).toBe('Prompt outputs failed validation; Loader 1: Value not in list (unet_name: x)')
    await waitFor(() => state(ids[1]) === 'queued' && state(ids[2]) === 'queued', 4000, 'the other two')
  })

  it('fails one job when the recipe cannot be built and carries on', async () => {
    h = createHarness()
    h.recipes.failWhen = (s) => (s.values.seed === 101 ? 'LoRA not found' : undefined)
    await h.scheduler.start()
    const ids = h.submit({ count: 3 }).jobIds
    await waitFor(() => state(ids[1]) === 'failed', 4000, 'the build failure')
    expect(h.job(ids[1]).error).toBe('Could not build the job: LoRA not found')
    await waitFor(() => state(ids[0]) === 'queued' && state(ids[2]) === 'queued', 4000, 'the other two')
  })

  it('looks for a job whose POST got no answer, and sends it again once the server shows it never got it', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    h.fakes[0].rejectNext = new ComfyHttpError('Could not reach http://only.test/prompt: fetch failed', 0, null)
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /did not answer/.test(h!.job(id).waitReason ?? ''), 4000, 'no-answer reason')
    const first = h.job(id).promptId
    expect(state(id)).toBe('queued') // not failed: it may have been queued
    expect(first).toBeTruthy()
    for (let n = 0; n < 4 && h.fakes[0].log.queued.length === 0; n++) await h.scheduler.refresh()
    await waitFor(() => h!.fakes[0].log.queued.length === 1, 4000, 'sent again')
    await waitState(id, 'queued')
    expect(h.job(id).promptId).toBe(h.fakes[0].log.queued[0])
    expect(h.job(id).promptId).not.toBe(first) // a new id: a late arrival of the first one is not this job
  })

  it('fails a job that the server reports as an execution error', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].failRunning('out of memory')
    await waitState(id, 'failed')
    expect(h.job(id).error).toBe('out of memory (in KSampler 3)')
  })
})

describe('events, previews and results', () => {
  it('follows a job through running, progress and collecting to done, and files the picture', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    await waitState(id, 'running')
    expect(h.job(id).startedAt).toBeTypeOf('number')
    h.fakes[0].progress(h.job(id).promptId as string, 3, 8)
    await waitFor(() => h!.job(id).progress?.value === 3, 2000, 'progress')
    expect(h.job(id).progress).toEqual({ value: 3, max: 8, node: '3' })
    h.fakes[0].finishRunning(9600)
    await waitState(id, 'done')
    const job = h.job(id)
    expect(job.resultIds).toEqual([`${id}-1`])
    const item = h.library.get(`${id}-1`)
    expect(item?.settings.values.seed).toBe(100)
    expect(item?.server).toEqual({ id: 'test:only', name: 'only', url: 'http://127.0.0.1:8188', gpuName: 'RTX 5060 Ti' })
    expect(item?.recipeLabel).toBe('Test Recipe')
    expect(item?.family).toBe('testfam')
    expect(item?.apiPrompt['9'].inputs.filename_prefix).toBe(`RulZ Studio/${id}`)
    expect(item?.promptId).toBe(job.promptId)
    expect(existsSync(item?.file ?? '')).toBe(true)
    expect(h.added.flat().map((i) => i.id)).toEqual([`${id}-1`])
    await waitFor(() => h!.jobsSeen.length > 0 && h!.jobsSeen[h!.jobsSeen.length - 1].some((j) => j.id === id && j.state === 'done'), 2000, 'last onJobs')
  })

  it('files several outputs of one job', async () => {
    h = createHarness({ servers: [{ name: 'only', outputs: 3 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(id, 'done')
    expect(h.job(id).resultIds).toEqual([`${id}-1`, `${id}-2`, `${id}-3`])
    expect(h.library.query({}).total).toBe(3)
  })

  it('ties preview frames (which carry no prompt id) to the job that server last saw executing', async () => {
    h = createHarness({ servers: [{ name: 'a' }, { name: 'b' }] })
    await h.scheduler.start()
    const [j1, j2] = h.submit({ count: 2 }).jobIds
    await waitFor(() => state(j1) === 'queued' && state(j2) === 'queued', 4000, 'both queued')
    h.fakes[0].emit({ type: 'preview', mime: 'image/jpeg', bytes: new Uint8Array([9]) }) // nothing executing yet
    expect(h.previews).toEqual([])
    h.fakes[0].startNext()
    h.fakes[1].startNext()
    await waitFor(() => state(j1) === 'running' && state(j2) === 'running', 4000, 'both running')
    h.fakes[1].emit({ type: 'preview', mime: 'image/jpeg', bytes: new Uint8Array([1, 2, 3]) })
    h.fakes[0].emit({ type: 'preview', mime: 'image/png', bytes: new Uint8Array([4, 5]) })
    expect(h.previews).toEqual([
      { jobId: j2, serverId: 'test:b', mime: 'image/jpeg', dataUrl: 'data:image/jpeg;base64,AQID' },
      { jobId: j1, serverId: 'test:a', mime: 'image/png', dataUrl: 'data:image/png;base64,BAU=' }
    ])
    h.fakes[0].emit({ type: 'preview', promptId: h.job(j2).promptId, mime: 'image/png', bytes: new Uint8Array([4, 5]) })
    expect(h.previews.length).toBe(2) // a prompt id from the other server is not this job's
  })

  it('collects by file name when the history has nothing, and picks up a job whose event was missed', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    await waitState(id, 'running')
    h.fakes[0].finishQuietly() // finished, but the socket said nothing
    await h.scheduler.refresh()
    await h.scheduler.refresh()
    expect(state(id)).toBe('running')
    await h.scheduler.refresh()
    await waitState(id, 'done')
    expect(h.library.has(id)).toBe(true)
  })

  it('finds the file by name when the finished job is not in the history', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    h.fakes[0].history_.clear()
    await waitState(id, 'done')
    expect(h.fakes[0].log.fetched).toContain(`RulZ Studio/${id}_00001_.png`)
  })
})

describe('cancel', () => {
  it('touches only Studio prompts', async () => {
    h = createHarness({ servers: [{ name: 'fast' }] })
    await h.scheduler.start()
    const [j1, j2, j3] = h.submit({ count: 3 }).jobIds
    await waitState(j1, 'queued')
    h.fakes[0].startNext()
    await waitState(j2, 'queued') // the feed rule hands the next one over once j1 runs
    expect(state(j3)).toBe('waiting')
    const foreignPending = h.fakes[0].addForeign('pending')
    const foreignRunning = h.fakes[0].addForeign('running')
    const p1 = h.job(j1).promptId as string
    const p2 = h.job(j2).promptId as string
    await h.scheduler.cancel(j3)
    expect(h.fakes[0].log.deleted).toEqual([])
    expect(h.fakes[0].log.interrupted).toEqual([])
    await h.scheduler.cancel(j2)
    expect(h.fakes[0].log.deleted).toEqual([p2])
    await h.scheduler.cancel(j1)
    expect(h.fakes[0].log.interrupted).toContain(p1)
    expect([...h.fakes[0].log.deleted, ...h.fakes[0].log.interrupted].some((p) => p.startsWith('foreign'))).toBe(false)
    expect([j1, j2, j3].map(state)).toEqual(['cancelled', 'cancelled', 'cancelled'])
    const q = await h.fakes[0].queue()
    expect(q.pending.map((x) => x.promptId)).toContain(foreignPending)
    expect(q.running.map((x) => x.promptId)).toContain(foreignRunning)
  })

  it('cancels a batch and everything, and clearFinished drops the ended jobs', async () => {
    h = createHarness({ servers: [{ name: 'fast' }] })
    await h.scheduler.start()
    const a = h.submit({ count: 3 })
    const b = h.submit({ count: 2 })
    await waitState(a.jobIds[0], 'queued')
    await h.scheduler.cancelBatch(a.batchId)
    expect(a.jobIds.map(state)).toEqual(['cancelled', 'cancelled', 'cancelled'])
    expect(b.jobIds.some((id) => state(id) === 'cancelled')).toBe(false)
    await h.scheduler.cancelAll()
    expect(b.jobIds.map(state)).toEqual(['cancelled', 'cancelled'])
    expect(h.scheduler.list().length).toBe(5)
    h.scheduler.clearFinished()
    expect(h.scheduler.list().length).toBe(0)
    expect(h.fakes[0].log.deleted.every((p) => h!.fakes[0].log.queued.includes(p))).toBe(true)
  })

  it('does nothing to a finished job', async () => {
    h = createHarness({ servers: [{ name: 'fast' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(id, 'done')
    await h.scheduler.cancel(id)
    await h.scheduler.cancel('nope')
    expect(state(id)).toBe('done')
    expect(h.fakes[0].log.interrupted).toEqual([])
  })
})

describe('status, persistence and notices', () => {
  it('reports server status and offline servers', async () => {
    h = createHarness({ servers: [{ name: 'a', ramFreeGiB: 50 }, { name: 'b' }] })
    h.fakes[1].online = false
    await h.scheduler.start()
    const [a, b] = await h.scheduler.refresh()
    expect(a).toMatchObject({ id: 'test:a', online: true, gpuName: 'RTX 5060 Ti', ramFreeGiB: 50, studioRunning: 0, studioPending: 0, otherJobs: 0 })
    expect(b).toMatchObject({ id: 'test:b', online: false, error: 'fetch failed' })
    h.fakes[1].online = true
    expect((await h.scheduler.refresh())[1].online).toBe(true)
    expect(h.statusSeen.length).toBeGreaterThan(1)
  })

  it('counts Studio and other jobs separately', async () => {
    h = createHarness({ servers: [{ name: 'a' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 2 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].addForeign('pending')
    await waitState(h.scheduler.list()[1].id, 'queued')
    const [s] = await h.scheduler.refresh()
    expect(s).toMatchObject({ queueRunning: 1, queuePending: 2, studioRunning: 1, studioPending: 1, otherJobs: 1 })
  })

  it('saves jobs.json atomically on stop and again with the speed table', async () => {
    h = createHarness({ servers: [{ name: 'a' }] })
    await h.scheduler.start()
    const warmIds: string[] = []
    for (let n = 0; n < 2; n++) {
      const id = h.submit({ count: 1 }).jobIds[0]
      warmIds.push(id)
      await waitState(id, 'queued')
      h.fakes[0].startNext()
      h.fakes[0].finishRunning(2000)
      await waitState(id, 'done')
    }
    const waiting = h.submit({ count: 1, gpu: 'test:nope' }).jobIds[0]
    h.scheduler.stop()
    const file = join(h.appData, 'jobs.json')
    const saved = JSON.parse(readFileSync(file, 'utf8'))
    expect(saved.version).toBe(1)
    expect(saved.jobs.map((j: { id: string }) => j.id)).toEqual([...warmIds, waiting])
    expect(Object.keys(saved.speeds)).toEqual(['test-recipe/turbo@test:a'])
    expect(saved.speeds['test-recipe/turbo@test:a'].s).toBeCloseTo(2, 1)
    expect(saved.speeds['test-recipe/turbo@test:a'].n).toBe(1) // the first run loaded the models: not counted
    expect(existsSync(`${file}.tmp`)).toBe(false)
  })

  it('throttles onJobs to a few a second and delivers the last state', async () => {
    h = createHarness({ servers: [{ name: 'a' }] })
    await h.scheduler.start()
    const before = h.jobsSeen.length
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(id, 'queued')
    h.fakes[0].startNext()
    for (let n = 1; n <= 50; n++) h.fakes[0].progress(h.job(id).promptId as string, n, 50)
    await waitFor(() => (h!.jobsSeen.at(-1)?.[0]?.progress?.value ?? 0) === 50, 2000, 'last progress delivered')
    expect(h.jobsSeen.length - before).toBeLessThan(10)
  })

  it('stops cleanly: no sockets stay connected and no timers run on', async () => {
    h = createHarness({ servers: [{ name: 'a' }], pollMs: 20 })
    await h.scheduler.start()
    const polls = (): number => h!.statusSeen.length
    await waitFor(() => polls() >= 3, 2000, 'polling')
    h.scheduler.stop()
    expect(h.fakes[0].listeners.length).toBe(0)
    const n = polls()
    await new Promise((r) => setTimeout(r, 80))
    expect(polls()).toBe(n)
  })
})
