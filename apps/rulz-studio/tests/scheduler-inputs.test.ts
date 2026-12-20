// M3: edit jobs upload their inputs to the chosen server before POST /prompt; per-server upload cache; upload
// failures; cancel during upload; submit checks; sourceItemId and edit tags.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { InputRef, JobSettings, JobState } from '@shared/types'
import { ComfyHttpError } from '../src/main/contracts'
import { makePng, waitFor, type FakeComfy } from './helpers/fakeClient'
import { createFakeInputs, createHarness, makeSettings, type FakeInputStore, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

let h: Harness | undefined
let h2: Harness | undefined

afterEach(() => {
  h2?.close()
  h2 = undefined
  h?.close()
  h = undefined
})

const state = (id: string): JobState => (h as Harness).job(id).state
const waitState = (id: string, s: JobState, hh: Harness = h as Harness): Promise<void> =>
  waitFor(() => hh.job(id).state === s, 4000, `job ${id} to be ${s}`)
const sha = (ref: InputRef): string => ref.slice(6)

async function setup(o: HarnessOptions = {}): Promise<{ inputs: FakeInputStore; image: InputRef; mask: InputRef }> {
  const inputs = (o.inputs as FakeInputStore | undefined) ?? createFakeInputs()
  const image = (await inputs.add(makePng(64, 48, 1), 'image')).ref
  const mask = (await inputs.add(makePng(64, 48, 2), 'mask')).ref
  h = createHarness({ ...o, inputs })
  return { inputs, image, mask }
}

const edit = (image: InputRef, mask: InputRef, over: Partial<JobSettings> = {}): JobSettings =>
  makeSettings({ recipeId: 'test-edit', values: { prompt: 'p', seed: 1, image, mask }, ...over })

/** Runs the queued job on a fake to the end. */
async function runToDone(f: FakeComfy, id: string, hh: Harness = h as Harness): Promise<void> {
  // queued with a prompt id: posted (an edit is 'queued' without one while it uploads)
  await waitFor(() => hh.job(id).state === 'queued' && !!hh.job(id).promptId, 4000, `job ${id} to be posted`)
  f.startNext()
  f.finishRunning()
  await waitState(id, 'done', hh)
}

describe('scheduler: input uploads', () => {
  it('uploads every input to rulz-studio/ before POST /prompt, and the graph reads those names', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    const uploadsAtPost: number[] = []
    const orig = f.queuePrompt.bind(f)
    f.queuePrompt = async (g, e) => {
      uploadsAtPost.push(f.log.uploads.length)
      return orig(g, e)
    }
    await h!.scheduler.start()
    const id = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(id, 'queued')
    expect(uploadsAtPost).toEqual([2])
    expect(f.log.uploads).toEqual([
      { name: `${sha(image)}.png`, subfolder: 'rulz-studio', overwrite: true, bytes: makePng(64, 48, 1).length },
      { name: `${sha(mask)}.png`, subfolder: 'rulz-studio', overwrite: true, bytes: makePng(64, 48, 2).length }
    ])
    const graph = f.pending[0].graph!
    expect(graph['20'].inputs.image).toBe(`rulz-studio/${sha(image)}.png`)
    expect(graph['21'].inputs.image).toBe(`rulz-studio/${sha(mask)}.png`)
  })

  it('text-to-image jobs upload nothing', async () => {
    await setup({ servers: [{ name: 'fast' }] })
    await h!.scheduler.start()
    const id = h!.submit({}).jobIds[0]
    await waitState(id, 'queued')
    expect(h!.fakes[0].log.uploads).toEqual([])
  })

  it('caches per server: a second job skips the upload, another server gets its own, a restart clears it', async () => {
    const { image, mask } = await setup()
    const [fast, slow] = h!.fakes
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask), gpu: 'test:fast' }).jobIds[0]
    await runToDone(fast, a)
    expect(fast.log.uploads.length).toBe(2)
    const b = h!.submit({ settings: edit(image, mask), gpu: 'test:fast' }).jobIds[0]
    await runToDone(fast, b)
    expect(fast.log.uploads.length).toBe(2) // cached
    const c = h!.submit({ settings: edit(image, mask), gpu: 'test:slow' }).jobIds[0]
    await runToDone(slow, c)
    expect(slow.log.uploads.length).toBe(2) // its own copy
    fast.restart()
    const d = h!.submit({ settings: edit(image, mask), gpu: 'test:fast' }).jobIds[0]
    await runToDone(fast, d)
    expect(fast.log.uploads.length).toBe(4) // uploaded again after the restart
    expect(slow.log.uploads.length).toBe(2)
  })

  it('a server that went offline is uploaded to again', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    await h!.scheduler.start()
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    f.online = false
    await h!.scheduler.refresh()
    f.online = true
    await h!.scheduler.refresh() // seen online again
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    expect(f.log.uploads.length).toBe(4)
  })

  it('an upload 5xx puts the job back to waiting with no reservation and no POST, then retries after the pause', async () => {
    // both servers on one machine with room for one load: a reservation left behind would block the second job
    const { image, mask } = await setup({ servers: [{ name: 'fast', ramFreeGiB: 30 }, { name: 'slow', ramFreeGiB: 30 }], uploadRetryMs: 300 })
    const [fast, slow] = h!.fakes
    fast.uploadRejectNext = new ComfyHttpError('The server answered 500', 500, null)
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask), gpu: 'test:fast' }).jobIds[0]
    await waitFor(() => h!.job(a).waitReason !== undefined && /Could not send the picture/.test(h!.job(a).waitReason!), 4000, 'upload failure')
    const ja = h!.job(a)
    expect(ja.state).toBe('waiting')
    expect(ja.serverId).toBeUndefined()
    expect(ja.promptId).toBeUndefined()
    expect(ja.waitReason).toMatch(/Could not send the picture to fast: The server answered 500; trying again/)
    expect(fast.log.queued).toEqual([])
    // no prompt-id search, no resend count: nothing about it was ever sent
    const saved = JSON.parse(readFileSync(join(h!.appData, 'jobs.json'), 'utf8'))
    expect(saved.unconfirmed).toEqual([])
    expect(saved.stops).toEqual([])
    // its RAM is not held back: a t2i job fits on the other server of the same machine
    const b = h!.submit({ gpu: 'test:slow' }).jobIds[0]
    await waitState(b, 'queued')
    // still in its pause: a pass does not try the upload again
    await h!.scheduler.refresh()
    expect(fast.log.uploads.length).toBe(0)
    slow.startNext()
    slow.finishRunning()
    await waitState(b, 'done')
    await waitState(a, 'queued')
    expect(fast.log.uploads.length).toBe(2)
    expect(fast.log.queued.length).toBe(1)
  })

  it('a network error is retried the same way', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }], uploadRetryMs: 50 })
    const f = h!.fakes[0]
    f.uploadRejectNext = new Error('fetch failed')
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'queued')
    expect(f.log.queued.length).toBe(1)
  })

  it('an upload 4xx fails the job with the server message', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    f.uploadRejectNext = new ComfyHttpError('bad', 400, { error: { message: 'Invalid image file' } })
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'failed')
    expect(h!.job(a).error).toBe('fast refused the picture to edit: Invalid image file')
    expect(f.log.queued).toEqual([])
  })

  it('a server that renames the upload fails the job instead of rendering another picture', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    f.uploadRenameTo = 'other (1).png'
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'failed')
    expect(h!.job(a).error).toMatch(/stored the picture to edit as "rulz-studio\/other \(1\)\.png"/)
    expect(f.log.queued).toEqual([])
  })

  it('an input file gone from the store fails the job', async () => {
    const { inputs, image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0] // accepted while the file is there
    inputs.drop(mask)
    await h!.scheduler.start()
    await waitState(a, 'failed')
    expect(h!.job(a).error).toBe("The picture to edit is gone from RulZ Render's input folder")
    expect(h!.fakes[0].log.queued).toEqual([])
  })

  it('cancel while the upload runs: cancelled, nothing posted afterwards', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    let open!: () => void
    f.uploadGate = new Promise((r) => (open = r))
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'queued') // claimed the server, upload in flight
    expect(h!.job(a).promptId).toBeUndefined()
    // another job does not double-book the server meanwhile
    const b = h!.submit({}).jobIds[0]
    await new Promise((r) => setTimeout(r, 30))
    expect(state(b)).toBe('waiting')
    await h!.scheduler.cancel(a)
    expect(state(a)).toBe('cancelled')
    f.uploadGate = undefined
    open()
    await waitState(b, 'queued')
    expect(state(a)).toBe('cancelled')
    expect(f.log.queued.length).toBe(1)
    expect(f.pending[0].graph!['20']).toBeUndefined() // only b's (t2i) prompt went out
    expect(f.log.deleted).toEqual([])
  })

  it('a warm pick whose server restarts during the upload is not posted unchecked: it is decided again', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    await h!.scheduler.start()
    await runToDone(f, h!.submit({}).jobIds[0]) // the server now holds the models
    expect(h!.scheduler.status()[0].heldModelKey).toBeTruthy()
    f.stats.ramFreeGiB = 5 // only a warm send fits
    let open!: () => void
    f.uploadGate = new Promise((r) => (open = r))
    const b = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(b, 'queued') // warm pick, upload in flight
    f.restart() // the models are gone; a cold load was never checked against the RAM line
    f.uploadGate = undefined
    open()
    // rolled back and decided again at once: now a cold load, which does not fit
    await waitFor(() => /needs 28\.0 GiB free WSL RAM, has 5\.0/.test(h!.job(b).waitReason ?? ''), 4000, 'cold RAM wait')
    expect(state(b)).toBe('waiting')
    expect(h!.job(b).promptId).toBeUndefined()
    expect(f.log.uploads.length).toBe(1) // the picture went through, then the change was seen before the mask
    expect(f.log.queued.length).toBe(1) // only the first job was posted
  })

  it('an upload that finishes after a server restart is not cached: the job is decided again and uploads anew', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    let open!: () => void
    f.uploadGate = new Promise((r) => (open = r))
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0] // a cold dispatch
    await waitState(a, 'queued')
    f.restart() // forgets the cache while the first upload is in flight
    f.uploadGate = undefined
    open()
    await runToDone(f, a)
    const imageUploads = (): number => f.log.uploads.filter((u) => u.name === `${sha(image)}.png`).length
    expect(imageUploads()).toBe(2) // the one in flight across the restart did not count
    expect(f.log.queued.length).toBe(1)
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    expect(imageUploads()).toBe(2) // cached from the second, clean upload
  })

  it('a server that is replaced while the second input uploads gets both uploaded again', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    let open!: () => void
    const orig = f.uploadImage.bind(f)
    let calls = 0
    f.uploadImage = async (name, bytes, o) => {
      if (++calls === 2) await new Promise<void>((r) => (open = r)) // hold the mask upload
      return orig(name, bytes, o)
    }
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitFor(() => calls === 2, 4000, 'second upload')
    f.restart()
    open()
    await runToDone(f, a)
    expect(f.log.uploads.map((u) => u.name)).toEqual([`${sha(image)}.png`, `${sha(mask)}.png`, `${sha(image)}.png`, `${sha(mask)}.png`])
  })

  it('a 4xx from POST /prompt for an edit forgets the server cache, so the next edit uploads again', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const f = h!.fakes[0]
    await h!.scheduler.start()
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    expect(f.log.uploads.length).toBe(2)
    f.rejectNext = new ComfyHttpError('bad', 400, { error: { message: 'Invalid image file: rulz-studio/x.png' } })
    const b = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(b, 'failed')
    expect(f.log.uploads.length).toBe(2) // b itself used the cache
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    expect(f.log.uploads.length).toBe(4)
  })

  it('a POST 4xx drops only that job\'s inputs from the cache: other cached pictures stay, the epoch is not bumped', async () => {
    const { inputs, image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const other = (await inputs.add(makePng(64, 48, 3), 'image')).ref
    const f = h!.fakes[0]
    await h!.scheduler.start()
    // 'other' + mask cached first
    await runToDone(f, h!.submit({ settings: edit(other, mask) }).jobIds[0])
    expect(f.log.uploads.length).toBe(2)
    // job A (image + mask): uploads the image, then its POST is refused
    f.rejectNext = new ComfyHttpError('bad', 400, { error: { message: 'Invalid image file' } })
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'failed')
    expect(f.log.uploads.length).toBe(3)
    // a job on the other picture still uses the cache for it (a full forget would upload it again) ...
    const before = f.log.uploads.length
    await runToDone(f, h!.submit({ settings: edit(other, other) }).jobIds[0])
    expect(f.log.uploads.length).toBe(before)
    // ... while A's own picture and mask are uploaded again by the next job that uses them
    await runToDone(f, h!.submit({ settings: edit(image, mask) }).jobIds[0])
    expect(f.log.uploads.slice(before).map((u) => u.name)).toEqual([`${sha(image)}.png`, `${sha(mask)}.png`])
  })

  it('a slow upload does not hold back other servers, and times out back to waiting', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }, { name: 'slow' }], uploadTimeoutMs: 300, uploadRetryMs: 60_000 })
    const [fast, slow] = h!.fakes
    fast.uploadGate = new Promise(() => undefined) // never answers
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask), gpu: 'test:fast' }).jobIds[0]
    await waitState(a, 'queued')
    const b = h!.submit({ gpu: 'test:slow' }).jobIds[0]
    await waitState(b, 'queued') // dispatched while a's upload is still in flight
    expect(slow.log.queued.length).toBe(1)
    expect(h!.job(a).state).toBe('queued')
    await waitFor(() => /took longer than 0 s; trying again/.test(h!.job(a).waitReason ?? ''), 4000, 'upload timeout')
    expect(h!.job(a).state).toBe('waiting')
    expect(h!.job(a).serverId).toBeUndefined()
    expect(fast.log.queued).toEqual([])
  })

  it('while uploading, jobs.json never holds a prompt id; after a Studio restart the job is uploaded again', async () => {
    const { inputs, image, mask } = await setup({ servers: [{ name: 'fast' }], stopWaitMs: 50 })
    const f = h!.fakes[0]
    f.uploadGate = new Promise(() => undefined) // never answers
    await h!.scheduler.start()
    const a = h!.submit({ settings: edit(image, mask) }).jobIds[0]
    await waitState(a, 'queued')
    const dirs = { root: h!.root, appData: h!.appData }
    await h!.scheduler.stop()
    const saved = JSON.parse(readFileSync(join(dirs.appData, 'jobs.json'), 'utf8'))
    const sj = saved.jobs.find((j: { id: string }) => j.id === a)
    expect(sj.promptId).toBeUndefined()
    expect(saved.unconfirmed).toEqual([])
    h!.library.close()
    h = undefined
    h2 = createHarness({ servers: [{ name: 'fast' }], dirs, inputs })
    expect(existsSync(join(dirs.appData, 'jobs.json'))).toBe(true)
    await h2.scheduler.start()
    await runToDone(h2.fakes[0], a, h2)
    expect(h2.fakes[0].log.uploads.length).toBe(2)
  })
})

describe('scheduler: submit checks, tags and source', () => {
  it('refuses a ref that is not in the store, a missing picture or mask, and a store that is not there', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const unknown = `input:${'c'.repeat(64)}`
    expect(() => h!.submit({ settings: edit(unknown, mask) })).toThrow("The picture to edit is gone from RulZ Render's input folder")
    expect(() => h!.submit({ settings: edit('' as InputRef, mask) })).toThrow('Pick a picture to edit first')
    expect(() => h!.submit({ settings: makeSettings({ recipeId: 'test-edit', values: { prompt: 'p', seed: 1, image } }) })).toThrow(
      'Paint a mask first'
    )
    expect(() =>
      h!.scheduler.submitJobs({ jobs: [{ settings: makeSettings() }, { settings: edit(image, unknown) }], gpu: 'both' })
    ).toThrow(/gone from RulZ Render's input folder/)
    expect(h!.scheduler.list()).toEqual([]) // nothing queued by the refusals
    h!.close()
    h = createHarness({ servers: [{ name: 'fast' }] }) // no input store
    expect(() => h!.submit({ settings: edit(image, mask) })).toThrow(/input folder is not available/)
    expect(h!.submit({}).jobIds.length).toBe(1) // t2i needs none
  })

  it('copies sourceItemId and the edit tags to each job and to the library item', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    await h!.scheduler.start()
    const first = h!.submit({}).jobIds[0]
    await runToDone(h!.fakes[0], first)
    const src = h!.job(first).resultIds[0] // a picture in the gallery
    const ids = h!.submit({ settings: edit(image, mask), count: 2, sourceItemId: src }).jobIds
    for (const id of ids) {
      expect(h!.job(id).sourceItemId).toBe(src)
      expect(h!.job(id).tags).toEqual(['edit', 'edit: inpaint'])
    }
    await runToDone(h!.fakes[0], ids[0])
    const item = h!.library.get(h!.job(ids[0]).resultIds[0])!
    expect(item.sourceItemId).toBe(src)
    expect(item.tags).toEqual(['edit', 'edit: inpaint'])
    // a text-to-image job gets neither
    const t = h!.submit({}).jobIds[0]
    expect(h!.job(t).tags).toBeUndefined()
    expect(h!.job(t).sourceItemId).toBeUndefined()
  })

  it('drops a sourceItemId the library does not know (trashed since) and keeps the job', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const id = h!.submit({ settings: edit(image, mask), sourceItemId: '20261210-110000-abcd-1' }).jobIds[0]
    expect(h!.job(id).state).toBe('waiting')
    expect('sourceItemId' in h!.job(id)).toBe(false)
  })

  it('submitJobs merges the edit tags with the given ones', async () => {
    const { image, mask } = await setup({ servers: [{ name: 'fast' }] })
    const r = h!.scheduler.submitJobs({ jobs: [{ settings: edit(image, mask) }, { settings: makeSettings() }], gpu: 'both', tags: ['test', 'Edit'] })
    expect(h!.job(r.jobIds[0]).tags).toEqual(['edit', 'edit: inpaint', 'test'])
    expect(h!.job(r.jobIds[1]).tags).toEqual(['test', 'Edit'])
  })

  it('a recipe without a seed gets no seed written by any seed mode, and builds', async () => {
    const { image } = await setup({ servers: [{ name: 'fast' }] })
    const s = makeSettings({ recipeId: 'test-upscale', values: { image } })
    for (const seedMode of ['random', 'increment', 'fixed'] as const) {
      const id = h!.submit({ settings: s, seedMode }).jobIds[0]
      expect('seed' in h!.job(id).settings.values).toBe(false)
    }
    const r = h!.scheduler.submitJobs({ jobs: [{ settings: s }], gpu: 'both' })
    expect('seed' in h!.job(r.jobIds[0]).settings.values).toBe(false)
    await h!.scheduler.start()
    const first = h!.scheduler.list()[0].id
    await waitState(first, 'queued')
    expect(h!.job(first).tags).toEqual(['edit', 'edit: upscale'])
  })
})
