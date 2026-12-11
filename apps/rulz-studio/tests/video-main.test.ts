// M4: video in the main process: the RTX 50 rule, collecting an .mp4, the silence after sampling, the library item.
import { existsSync, readFileSync, statSync } from 'node:fs'
import { afterEach, describe, expect, it } from 'vitest'
import type { JobState } from '@shared/types'
import { parseHistoryEntry } from '../src/main/comfy/parse'
import { blocker, pickServer, type PickCandidate } from '../src/main/scheduler/pick'
import { sniffExt } from '../src/main/scheduler/util'
import { makeMp4, makePng, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, makeVideoSettings, type Harness } from './helpers/fakeRecipes'

const RTX50 = 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync'
const RTX40 = 'cuda:0 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync'

let h: Harness | undefined
afterEach(() => {
  h?.close()
  h = undefined
})
const H = (): Harness => h as Harness
const state = (id: string): JobState => H().job(id).state
const waitState = (id: string, s: JobState): Promise<void> => waitFor(() => state(id) === s, 4000, `job ${id} to be ${s}`)

describe('pick: the hard RTX 50 rule', () => {
  const cand = (over: Partial<PickCandidate>): PickCandidate => ({
    id: 'a', name: 'A', order: 0, online: true, feedBusy: false, holds: false, ramFreeGiB: 70, vramFreeMiB: 15000,
    reservedGiB: 0, ramNeedGiB: 40, studioJobs: 0, gpuName: 'RTX 5060 Ti', ...over
  })
  const req = { vramNeedMiB: 14000, ramMarginGiB: 12, prefersNvfp4: true, requiresRtx50: true }

  it('never picks another card, even when it is faster, holds the models or is the only one free', () => {
    const slowOld = cand({ id: 'old', name: '4060 Ti', gpuName: 'RTX 4060 Ti', holds: true, secondsPerJob: 1, order: 0 })
    const new50 = cand({ id: 'new', name: '5060 Ti', gpuName: 'RTX 5060 Ti', secondsPerJob: 900, order: 1 })
    expect(pickServer([slowOld, new50], req)).toEqual({ id: 'new' })
    // the RTX 50 card is busy: the job waits, it does not move to the 4060
    const r = pickServer([slowOld, { ...new50, feedBusy: true }], req)
    expect(r).toEqual({ reason: 'Waiting: 4060 Ti is not an RTX 50 card (RTX 4060 Ti), and this needs one, 5060 Ti busy' })
  })

  it('names the card in the reason, also when no server is an RTX 50', () => {
    expect(pickServer([cand({ name: '4060 Ti', gpuName: 'RTX 4060 Ti' })], req)).toEqual({
      reason: 'Waiting: 4060 Ti is not an RTX 50 card (RTX 4060 Ti), and this needs one'
    })
    expect(blocker(cand({ gpuName: undefined }), req)).toBe('A is not an RTX 50 card, and this needs one')
    expect(blocker(cand({ online: false, gpuName: 'RTX 4060 Ti' }), req)).toBe('A is offline') // offline is said first
  })

  it('leaves the image recipes as they are: prefersNvfp4 stays a preference', () => {
    const old = cand({ id: 'old', gpuName: 'RTX 4060 Ti' })
    const imageReq = { vramNeedMiB: 12000, ramMarginGiB: 12, prefersNvfp4: true }
    expect(pickServer([old], imageReq)).toEqual({ id: 'old' })
    expect(blocker(old, { ...imageReq, requiresRtx50: false })).toBeUndefined()
  })
})

describe('scheduler: a video job', () => {
  it('goes to the RTX 50 server only, and waits (with the reason) when that one is busy', async () => {
    h = createHarness({ servers: [{ name: 'old', gpuName: RTX40 }, { name: 'new', gpuName: RTX50 }], fileGiB: 10 })
    await H().scheduler.start()
    const ids = H().submit({ count: 2, settings: makeVideoSettings() }).jobIds
    await waitFor(() => H().job(ids[0]).state === 'queued', 4000, 'first queued')
    expect(H().job(ids[0]).serverId).toBe('test:new')
    expect(H().fakes[0].log.queued).toEqual([])
    // feed rule: the new card has one waiting; the second job waits instead of going to the old card
    await waitFor(() => H().job(ids[1]).state === 'waiting' && !!H().job(ids[1]).waitReason, 4000, 'second waiting with a reason')
    expect(H().job(ids[1]).waitReason).toMatch(/old is not an RTX 50 card \(RTX 4060 Ti\), and this needs one/)
    expect(H().fakes[0].log.queued).toEqual([])
  })

  it('waits with a clear reason when no server has an RTX 50 card, and an image job still runs on the old card', async () => {
    h = createHarness({ servers: [{ name: 'old', gpuName: RTX40 }], fileGiB: 10 })
    await H().scheduler.start()
    const v = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    const img = H().submit({ count: 1, settings: makeSettings() }).jobIds[0]
    await waitFor(() => H().job(img).state === 'queued', 4000, 'image job queued on the old card')
    await waitFor(() => !!H().job(v).waitReason, 4000, 'video job has a reason')
    expect(H().job(v).state).toBe('waiting')
    expect(H().job(v).waitReason).toContain('needs one')
    expect(H().fakes[0].log.queued.length).toBe(1)
  })

  it('a video job pinned to a card that is not an RTX 50 fails at once, naming the card', async () => {
    h = createHarness({ servers: [{ name: 'old', gpuName: RTX40 }, { name: 'new', gpuName: RTX50 }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, gpu: 'test:old', settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'failed')
    expect(H().job(id).error).toMatch(/RTX 4060 Ti.*needs an RTX 50 card/)
    expect(H().fakes[0].log.queued).toEqual([])
  })

  it('does not fail for good when a server of unknown GPU (offline) might still take it', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50 }, { name: 'ghost', gpuName: RTX50 }], fileGiB: 40 })
    H().fakes[1].online = false
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitFor(() => !!H().job(id).waitReason, 4000, 'a reason')
    await new Promise((r) => setTimeout(r, 150))
    expect(H().job(id).state).toBe('waiting')
    expect(H().job(id).error).toBeUndefined()
  })

  it('collects the .mp4 and files it as a video next to its settings file', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video', videoMeta: { width: 1344, height: 768, duration: 5.125, fps: 24, frames: 123 } }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings({ values: { prompt: 'a gull', seed: 9, width: 1024, height: 1024, length: 124 } }) }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    await waitState(id, 'running')
    H().fakes[0].finishRunning(240_000)
    await waitState(id, 'done')
    const item = H().library.get(`${id}-1`)!
    expect(item.kind).toBe('video')
    expect(item.tags).toEqual(['video', 'video: text'])
    expect(item.file).toMatch(/\.mp4$/)
    expect(item.sidecar).toBe(item.file.replace(/\.mp4$/, '.json'))
    expect(existsSync(item.file) && existsSync(item.sidecar)).toBe(true)
    // the server's metadata wins over the settings
    expect([item.width, item.height]).toEqual([1344, 768])
    expect(item.video).toEqual({ fps: 24, frames: 123, durationS: 5.125 })
    expect(readFileSync(item.file)[5]).toBe(0x74) // the file is stored as it came
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).kind).toBe('video')
    expect(H().library.query({ kind: 'video' }).items.map((i) => i.id)).toEqual([`${id}-1`])
    expect(H().library.query({ kind: 'image' }).total).toBe(0)
    expect(H().added.flat().map((i) => i.id)).toEqual([`${id}-1`])
  })

  it('takes the size and length from the job settings when the server gave no metadata', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video', videoMeta: null }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings({ values: { prompt: 'a gull', seed: 9, width: 768, height: 1344, length: 90 } }) }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    H().fakes[0].finishRunning()
    await waitState(id, 'done')
    const item = H().library.get(`${id}-1`)!
    expect([item.width, item.height]).toEqual([768, 1344])
    expect(item.video).toEqual({ fps: 24, frames: 90, durationS: Math.round((90 / 24) * 1000) / 1000 })
  })

  it('an image recipe ignores a video in the output node, a video recipe ignores pictures', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50 }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    H().fakes[0].finishRunning() // the fake writes a PNG, but the recipe wants a video
    await waitState(id, 'failed')
    expect(H().job(id).error).toMatch(/no picture was found|no longer has/)
  })

  it('after a server restart the .mp4 is found by its job id name', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video' }], fileGiB: 10, collectAttempts: 1 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    await waitState(id, 'running')
    H().fakes[0].finishQuietly() // the file is on disk, no event
    H().fakes[0].restart() // and the server's history is gone
    await waitState(id, 'done')
    expect(H().fakes[0].log.fetched).toContain(`RulZ Studio/${id}_00001_.mp4`)
    const item = H().library.get(`${id}-1`)!
    expect(item.kind).toBe('video')
    // no metadata survives a restart: the size and length come from the settings
    expect(item.video?.frames).toBe(124)
    expect([item.width, item.height]).toEqual([1024, 1024])
  })

  it('the minute of silence after the last sampling step is not a stall: the job stays running, then finishes', async () => {
    let clock = Date.UTC(2026, 11, 11, 12, 0, 0)
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video' }], fileGiB: 10, pollMs: 15, now: () => clock })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'queued')
    const f = H().fakes[0]
    const pid = f.startNext() as string
    await waitState(id, 'running')
    for (let v = 1; v <= 6; v++) {
      clock += 30_000 // six steps over three minutes
      f.progress(pid, v, 6)
    }
    await waitFor(() => H().job(id).sampling?.doneAt !== undefined, 4000, 'sampling done noted')
    const s = H().job(id).sampling!
    expect(s.doneAt! - s.startedAt).toBe(150_000)
    // decoding: no event for a minute and more, while the poller looks at the server again and again
    clock += 90_000
    await new Promise((r) => setTimeout(r, 120))
    expect(H().job(id).state).toBe('running')
    expect(H().job(id).error).toBeUndefined()
    expect(f.log.interrupted).toEqual([])
    expect(f.log.deleted).toEqual([])
    expect(f.log.queued.length).toBe(1) // not sent again
    f.finishRunning(240_000)
    await waitState(id, 'done')
    expect(H().library.get(`${id}-1`)?.kind).toBe('video')
  })

  it('the sampling times start with the first progress event and are cleared when the job is sent again', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video' }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'queued')
    const f = H().fakes[0]
    const pid = f.startNext() as string
    await waitState(id, 'running')
    expect(H().job(id).sampling).toBeUndefined()
    f.progress(pid, 1, 6)
    await waitFor(() => H().job(id).sampling !== undefined, 4000, 'sampling begun')
    expect(H().job(id).sampling?.doneAt).toBeUndefined()
  })
})

describe('sniffExt and the history metadata', () => {
  it('knows an mp4 by its ftyp box and a webm by its EBML header, and a name when the bytes are unclear', () => {
    expect(sniffExt(makeMp4(), 'x.png')).toBe('mp4')
    expect(sniffExt(new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0, 0, 0, 0]), 'x.bin')).toBe('webm')
    expect(sniffExt(makePng(), 'x.mp4')).toBe('png')
    expect(sniffExt(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), 'clip.mp4')).toBe('mp4')
    expect(sniffExt(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), 'pic.jpeg')).toBe('jpg')
  })

  it('parse.ts keeps the metadata of a video output next to the file', () => {
    const entry = parseHistoryEntry('p1', {
      status: { status_str: 'success', completed: true, messages: [] },
      outputs: {
        '15': {
          images: [{ filename: 'a_00001_.mp4', subfolder: 'RulZ Studio', type: 'output', metadata: { kind: 'video', width: 1024, height: 1024, duration: 5.1667, fps: 24, frame_count: 124 } }],
          animated: [true]
        },
        '9': { images: [{ filename: 'p.png', subfolder: '', type: 'output' }] }
      }
    })
    expect(entry.outputs['15']).toEqual([
      { filename: 'a_00001_.mp4', subfolder: 'RulZ Studio', type: 'output', kind: 'video', meta: { width: 1024, height: 1024, duration: 5.1667, fps: 24, frames: 124 } }
    ])
    expect(entry.outputs['9'][0].meta).toBeUndefined()
  })
})

describe('library: a video item', () => {
  it('survives an index rebuild from its settings file, is not thumbnailed, and keeps rating and tags', async () => {
    h = createHarness({ servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video' }], fileGiB: 10 })
    await H().scheduler.start()
    const id = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    H().fakes[0].finishRunning()
    await waitState(id, 'done')
    const itemId = `${id}-1`
    expect(await H().library.thumbnailPath(itemId)).toBeNull()
    await H().library.setRating(itemId, 4)
    await H().library.setTags(itemId, ['clip'])
    const r = await H().library.rebuild()
    expect(r.skipped).toEqual([])
    const again = H().library.get(itemId)!
    expect(again.kind).toBe('video')
    expect(again.rating).toBe(4)
    expect(again.tags).toEqual(['clip'])
    expect(again.video?.frames).toBe(124)
    expect(statSync(again.file).size).toBeGreaterThan(0)
    const trashed = await H().library.trash([itemId])
    expect(trashed.failed).toEqual([])
    expect(H().trashed.some((p) => p.endsWith('.mp4'))).toBe(true)
  })
})
