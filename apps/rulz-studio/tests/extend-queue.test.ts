// Extending a clip: the queue (src/main/scheduler) and the library (src/main/library) over fake servers. What is checked:
// the clip goes up as '<sha>.mp4', the job is refused in plain words when its size or length cannot work, the joined
// clip is filed from its own file (never from the render length), an extended clip can be extended again, and what the
// server's history lists for LoadVideo is not a result.
import { readFileSync, writeFileSync } from 'node:fs'
import { afterEach, describe, expect, it } from 'vitest'
import { clipUploadName, type JobState } from '@shared/types'
import { extendedFrames } from '@shared/video'
import { makeMp4, waitFor } from './helpers/fakeClient'
import { createFakeInputs, createHarness, makeExtendSettings, makeSettings, makeVideoSettings, type FakeInputStore, type Harness } from './helpers/fakeRecipes'
import { makeFactsMp4 } from './helpers/mp4'

const RTX50 = 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync'

let h: Harness | undefined
let inputs: FakeInputStore
afterEach(() => {
  h?.close()
  h = undefined
})
const H = (): Harness => h as Harness
const waitState = (id: string, s: JobState): Promise<void> => waitFor(() => H().job(id).state === s, 4000, `job ${id} to be ${s}`)

/** A clip in the (fake) input store: an mp4 of 1024 x 1024 with this many frames. */
const putClip = (frames: number, joins: number[] = [], size = 1024): string =>
  inputs.putClip(makeFactsMp4({ width: size, height: size, frames, fps: joins.length ? 24.003 : 24, marker: frames % 251 }), { width: size, height: size, frames, joins })

/** The harness with one RTX 50 server whose video job writes `videoBytes`. */
function rig(o: { videoBytes?: Uint8Array; } & Record<string, unknown> = {}): void {
  inputs = createFakeInputs()
  h = createHarness({
    servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video', ...(o.videoBytes ? { videoBytes: o.videoBytes } : {}), ...('meta' in o ? { videoMeta: o.meta as never } : {}), ...('echo' in o ? { echoInput: o.echo as never } : {}) }],
    fileGiB: 10,
    collectAttempts: 1,
    inputs
  })
}

async function runOne(ref: string, over: Partial<Parameters<typeof makeExtendSettings>[1]> = {}, values: Record<string, string | number> = {}): Promise<string> {
  const base = makeExtendSettings(ref, over)
  const id = H().submit({ count: 1, seedMode: 'fixed', settings: { ...base, values: { ...base.values, ...values } } }).jobIds[0]
  await waitState(id, 'queued')
  H().fakes[0].startNext()
  await waitState(id, 'running')
  H().fakes[0].finishRunning(240_000)
  await waitState(id, 'done')
  return id
}

describe('an extension in the queue', () => {
  it('uploads the clip as <sha>.mp4 once, builds with its name, and files the joined clip as a new video', async () => {
    const joined = makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003, marker: 7 })
    rig({ videoBytes: joined })
    await H().scheduler.start()
    const ref = putClip(124)
    const sha = ref.slice('clip:'.length)
    const id = await runOne(ref)
    // up as the file LoadVideo will ask for, in the server's own folder for Studio
    expect(H().fakes[0].log.uploads).toEqual([{ name: `${sha}.mp4`, subfolder: 'rulz-studio', overwrite: false, bytes: (inputs.files.get(ref) as Uint8Array).length }])
    expect(H().recipes.buildCalls).toContain(id)
    const item = H().library.get(`${id}-1`)!
    expect(item.kind).toBe('video')
    expect(item.file).toMatch(/\.mp4$/)
    expect(readFileSync(item.file)).toEqual(Buffer.from(joined))
    // frames from the file (226), not the render length (141); 24 fps, and the length follows from the frames
    expect(item.video).toEqual({ fps: 24, frames: 226, durationS: Math.round((226 / 24) * 1000) / 1000 })
    expect(extendedFrames(124, 141)).toBe(226)
    expect([item.width, item.height]).toEqual([1024, 1024])
    expect(item.clip).toEqual({ joins: [124] })
    expect(item.settings.values.clip).toBe(ref)
    expect(item.tags).toEqual(['video', 'video: extend', 'extended'])
    expect(H().job(id).resultIds).toEqual([`${id}-1`])
    expect(H().library.query({ kind: 'video' }).total).toBe(1)
    // the clip stays in the store for the next job, which does not send it again
    expect(inputs.files.has(ref)).toBe(true)
    const again = await runOne(ref, {}, { seed: 6 })
    expect(H().fakes[0].log.uploads).toHaveLength(1)
    expect(H().library.get(`${again}-1`)?.clip).toEqual({ joins: [124] })
  })

  it('never overwrites a good clip on the server, and replaces a damaged one', async () => {
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003 }) })
    await H().scheduler.start()
    const ref = putClip(124)
    const name = clipUploadName(ref)
    const bytes = inputs.files.get(ref) as Uint8Array
    H().fakes[0].files.set(`input/${name}`, bytes.slice(0, 20)) // cut off by a crash, say
    await runOne(ref)
    expect(H().fakes[0].log.uploads.map((u) => u.overwrite)).toEqual([false, true])
    expect(H().fakes[0].files.get(`input/${name}`)).toEqual(bytes)
  })

  it('does not take the server metadata over the file, nor the render length over both', async () => {
    // a metadata that lies (frames 999, 30 fps) and a file that says 226
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003 }), meta: { width: 512, height: 512, duration: 33.3, fps: 30, frames: 999 } })
    await H().scheduler.start()
    const id = await runOne(putClip(124))
    const item = H().library.get(`${id}-1`)!
    expect(item.video).toMatchObject({ fps: 24, frames: 226 })
    expect([item.width, item.height]).toEqual([1024, 1024])
  })

  it('uses the server metadata when the file tells no frames, and the sum of the join when neither does', async () => {
    rig({ videoBytes: makeMp4(3), meta: { width: 1024, height: 1024, duration: 9.4, fps: 24.003, frames: 226 } })
    await H().scheduler.start()
    const a = await runOne(putClip(124))
    expect(H().library.get(`${a}-1`)?.video).toMatchObject({ fps: 24, frames: 226 })
    h?.close()

    rig({ videoBytes: makeMp4(3), meta: null })
    await H().scheduler.start()
    const b = await runOne(putClip(124), {}, { length: 90 })
    // 124 + 90 - 39: what the join adds up to, not the render length 90
    expect(H().library.get(`${b}-1`)?.video).toMatchObject({ fps: 24, frames: 175 })
    expect(H().library.get(`${b}-1`)?.clip).toEqual({ joins: [124] })
  })

  it('files nothing when the length of the joined clip cannot be told at all', async () => {
    rig({ videoBytes: makeMp4(3), meta: null })
    await H().scheduler.start()
    const ref = putClip(124)
    const base = makeExtendSettings(ref)
    const id = H().submit({ count: 1, settings: base }).jobIds[0]
    await waitState(id, 'queued')
    inputs.clips.delete(ref) // the description is gone: no join to add up
    H().fakes[0].startNext()
    await waitState(id, 'running')
    H().fakes[0].finishRunning()
    await waitFor(() => ['failed', 'missing', 'done'].includes(H().job(id).state), 4000, 'an end')
    expect(H().job(id).state).not.toBe('done')
    expect(H().job(id).error).toMatch(/length of the extended clip/)
    expect(H().library.query({}).total).toBe(0)
  })

  it('ignores the clip that the history lists as an output of LoadVideo (type input)', async () => {
    const ref = (inputs = createFakeInputs()).putClip(makeFactsMp4({ width: 1024, height: 1024, frames: 124 }), { width: 1024, height: 1024, frames: 124 })
    const file = clipUploadName(ref)
    h = createHarness({
      servers: [{ name: 'new', gpuName: RTX50, outputKind: 'video', videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003 }), echoInput: { node: '20', file } }],
      fileGiB: 10,
      collectAttempts: 1,
      inputs
    })
    await H().scheduler.start()
    const id = await runOne(ref)
    const entry = await H().fakes[0].history(H().job(id).promptId as string)
    expect(Object.keys(entry?.outputs ?? {}).sort()).toEqual(['20', '9']) // the server does list it
    expect(entry?.outputs['20'][0]).toMatchObject({ type: 'input', filename: file.slice('rulz-studio/'.length) })
    expect(H().job(id).resultIds).toEqual([`${id}-1`])
    expect(H().library.query({}).total).toBe(1)
    expect(H().library.get(`${id}-1`)?.video?.frames).toBe(226)
    expect(H().fakes[0].log.fetched.some((f) => f.includes('rulz-studio'))).toBe(false)
  })

  it('files the clip after the server was restarted and its history is lost, still with the frames of the file', async () => {
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003 }), meta: null })
    await H().scheduler.start()
    const ref = putClip(124)
    const id = H().submit({ count: 1, settings: makeExtendSettings(ref) }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    await waitState(id, 'running')
    H().fakes[0].finishQuietly()
    H().fakes[0].restart()
    await waitState(id, 'done')
    expect(H().fakes[0].log.fetched).toContain(`RulZ Studio/${id}_00001_.mp4`)
    const item = H().library.get(`${id}-1`)!
    // not the length setting (141), which is what a text or reference video gets in this case
    expect(item.video).toMatchObject({ fps: 24, frames: 226 })
    expect(item.clip).toEqual({ joins: [124] })
    expect(item.tags).toContain('extended')
  })

  it('files a clip extended twice with both joins, and extends the extension', async () => {
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003, marker: 1 }) })
    await H().scheduler.start()
    const first = await runOne(putClip(124))
    const one = H().library.get(`${first}-1`)!
    expect(one.clip).toEqual({ joins: [124] })
    // the second extension goes on from the extended clip: its file, its frames, its joins
    H().fakes[0].videoBytes = makeFactsMp4({ width: 1024, height: 1024, frames: 328, fps: 24.003, marker: 2 })
    const ref2 = putClip(226, [124])
    const second = await runOne(ref2)
    const two = H().library.get(`${second}-1`)!
    expect(two.video).toMatchObject({ fps: 24, frames: 328 })
    expect(two.clip).toEqual({ joins: [124, 226] })
    expect(two.id).not.toBe(one.id)
    // the first one is as it was
    expect(H().library.get(one.id)).toMatchObject({ clip: { joins: [124] }, video: { frames: 226 } })
    expect(H().library.query({ kind: 'video' }).total).toBe(2)
  })

  it('still says where the parts start when the stored clip is gone by the time the job is filed', async () => {
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003, marker: 1 }) })
    await H().scheduler.start()
    const first = await runOne(putClip(124))
    H().fakes[0].videoBytes = makeFactsMp4({ width: 1024, height: 1024, frames: 328, fps: 24.003, marker: 2 })
    const id = H().submit({ count: 1, settings: makeExtendSettings(putClip(226, [124])), sourceItemId: `${first}-1` }).jobIds[0]
    await waitState(id, 'queued')
    H().fakes[0].startNext()
    await waitState(id, 'running')
    inputs.clipInfo = () => null
    H().fakes[0].finishRunning()
    await waitState(id, 'done')
    expect(H().library.get(`${id}-1`)).toMatchObject({ video: { frames: 328 }, clip: { joins: [124, 226] } })
  })

  it('sends the clip wording when the clip cannot be sent or is gone from the store meanwhile', async () => {
    rig()
    await H().scheduler.start()
    const ref = putClip(124)
    H().fakes[0].uploadRejectNext = new Error('disk is full')
    const id = H().submit({ count: 1, settings: makeExtendSettings(ref) }).jobIds[0]
    await waitFor(() => !!H().job(id).waitReason, 4000, 'a reason')
    expect(H().job(id).waitReason).toBe('Could not send the clip to new: disk is full; trying again')

    h?.close()
    rig()
    await H().scheduler.start()
    const ref2 = putClip(124)
    inputs.read = async () => null // the file is gone after the check at submit
    const gone = H().submit({ count: 1, settings: makeExtendSettings(ref2) }).jobIds[0]
    await waitState(gone, 'failed')
    expect(H().job(gone).error).toBe("The clip to extend is gone from RulZ Render's input folder")
    expect(H().fakes[0].log.queued).toEqual([])
  })
})

describe('an extension that cannot work is refused before it is queued', () => {
  const refuse = (settings: ReturnType<typeof makeExtendSettings>, message: RegExp): void => {
    expect(() => H().submit({ count: 1, settings })).toThrow(message)
    expect(() => H().scheduler.submitJobs({ jobs: [{ settings }], gpu: 'both', tags: [] } as never)).toThrow(message)
    expect(H().scheduler.list()).toEqual([])
    expect(H().fakes[0].log.queued).toEqual([])
  }

  it('a size that is not the clip\'s', async () => {
    rig()
    await H().scheduler.start()
    const ref = putClip(124)
    refuse(makeExtendSettings(ref, { values: { prompt: 'x', seed: 1, width: 1344, height: 768, length: 141, clip: ref } }), /set to 1344 x 768, but the clip is 1024 x 1024/)
  })

  it('a clip that is too short, or too long for the length asked for, or at the limit already', async () => {
    rig()
    await H().scheduler.start()
    const short = putClip(55)
    refuse(makeExtendSettings(short), /too short to extend/)
    const nearly = putClip(1400)
    refuse(makeExtendSettings(nearly), /longer than 60 seconds/) // 1400 + 141 - 39 = 1502
    const full = putClip(1440)
    refuse(makeExtendSettings(full), /no room left to extend/)
    // the longest length that still fits is accepted: 1400 + 73 - 39 = 1434
    const ok = H().submit({ count: 1, settings: makeExtendSettings(nearly, { values: { prompt: 'x', seed: 1, width: 1024, height: 1024, length: 73, clip: nearly } }) })
    expect(ok.jobIds).toHaveLength(1)
  })

  it('a length the model cannot make, a missing clip, a clip that left the store and a picture where the clip goes', async () => {
    rig()
    await H().scheduler.start()
    const ref = putClip(124)
    refuse(makeExtendSettings(ref, { values: { prompt: 'x', seed: 1, width: 1024, height: 1024, length: 100, clip: ref } }), /multiple of 17|not a length the model can make/)
    refuse(makeExtendSettings(ref, { values: { prompt: 'x', seed: 1, width: 1024, height: 1024, length: 141, clip: '' } }), /Pick a clip to extend first/)
    refuse(makeExtendSettings(ref, { values: { prompt: 'x', seed: 1, width: 1024, height: 1024, length: 141, clip: `input:${'a'.repeat(64)}` } }), /Pick a clip to extend first/)
    refuse(makeExtendSettings(ref, { values: { prompt: 'x', seed: 1, width: 1024, height: 1024, length: 141, clip: `clip:${'a'.repeat(64)}` } }), /clip to extend is gone/)
    inputs.files.delete(ref)
    refuse(makeExtendSettings(ref), /clip to extend is gone/)
  })

  it('and fails at dispatch when the clip left the store while the job waited', async () => {
    rig()
    H().fakes[0].online = false
    await H().scheduler.start()
    const ref = putClip(124)
    const id = H().submit({ count: 1, settings: makeExtendSettings(ref) }).jobIds[0]
    expect(H().job(id).state).toBe('waiting')
    inputs.files.delete(ref)
    H().fakes[0].online = true
    await H().scheduler.refresh()
    await waitState(id, 'failed')
    expect(H().job(id).error).toBe("The clip to extend is gone from RulZ Render's input folder")
    expect(H().fakes[0].log.queued).toEqual([])
  })

  it('and leaves the other video and picture jobs as they are: no clip needed, no clip tag', async () => {
    rig()
    await H().scheduler.start()
    const v = H().submit({ count: 1, settings: makeVideoSettings() }).jobIds[0]
    const p = H().submit({ count: 1, settings: makeSettings() }).jobIds[0]
    expect(H().job(v).tags).toEqual(['video', 'video: text'])
    expect(H().job(p).tags).toBeUndefined()
  })
})

describe('the library and an extended clip', () => {
  it('writes the join list to its settings file, reads it back, and drops a bad one without losing the clip', async () => {
    rig({ videoBytes: makeFactsMp4({ width: 1024, height: 1024, frames: 226, fps: 24.003 }) })
    await H().scheduler.start()
    const id = await runOne(putClip(124))
    const item = H().library.get(`${id}-1`)!
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8')) as { clip?: unknown }
    expect(side.clip).toEqual({ joins: [124] })
    await H().library.rebuild()
    expect(H().library.get(`${id}-1`)?.clip).toEqual({ joins: [124] })
    for (const bad of [{ joins: [226, 124] }, { joins: [] }, { joins: [1.5] }, { joins: [9999] }, { joins: 'x' }, [124], 'x', null, { joins: [124, 124] }]) {
      writeFileSync(item.sidecar, JSON.stringify({ ...side, ...JSON.parse(readFileSync(item.sidecar, 'utf8')), clip: bad }))
      await H().library.rebuild()
      const back = H().library.get(`${id}-1`)
      expect(back?.kind, JSON.stringify(bad)).toBe('video')
      expect(back?.clip, JSON.stringify(bad)).toBeUndefined()
      expect(back?.video?.frames).toBe(226)
    }
    // a picture or a workflow's clip carries no join list either
    const raw = JSON.parse(readFileSync(item.sidecar, 'utf8')) as Record<string, unknown>
    writeFileSync(item.sidecar, JSON.stringify({ ...raw, kind: 'image', clip: { joins: [124] } }))
    await H().library.rebuild()
    expect(H().library.get(`${id}-1`)?.clip).toBeUndefined()
  })

  it('never fills the frames of an extended clip from the length setting', async () => {
    rig()
    await H().scheduler.start()
    const ref = putClip(124)
    const id = H().submit({ count: 1, settings: makeExtendSettings(ref) }).jobIds[0]
    const job = { ...H().job(id), finishedAt: Date.now() }
    const result = {
      job,
      outputIndex: 1,
      bytes: makeMp4(5),
      ext: 'mp4' as const,
      apiPrompt: {},
      server: { id: 'test:new', name: 'new', url: 'http://x' },
      recipeLabel: 'Test Extend',
      family: 'testvideo'
    }
    await expect(H().library.add({ ...result, clip: { joins: [124] } })).rejects.toThrow(/length of the extended clip/)
    // a text-to-video result without facts still gets the length setting, as before
    const plain = await H().library.add({ ...result, job: { ...job, id: 'other-job', settings: makeVideoSettings() } })
    expect(plain.video?.frames).toBe(124)
  })
})
