import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { NO_SKIN, type Job, type OpenSource, type Photo, type Result, type SkinShot } from '@shared/types'
import { CARD, clip, ENGINE_CODE, installInto, pcWith, put, release, startApp, tempFolder, type TestApp, until } from './helpers'

const disk = vi.hoisted(() => ({ free: 500e9 }))
vi.mock('../../src/main/files', async (load) => ({ ...(await load<typeof import('../../src/main/files')>()), freeBytes: async () => disk.free }))

const source = (a: TestApp): OpenSource => a.state().source!
const settled = (a: TestApp): Promise<unknown> => (release(a), until(() => !source(a).looking && source(a).preview !== 'making'))
const over = (a: TestApp): Promise<Job> => until(() => a.state().job && ['done', 'stopped', 'error'].includes(a.state().job!.state) && a.state().job)
const box = { id: 'b1', name: 'Face', text: '', photo: null, size: 0.2, trust: 1, moves: false, keys: { '0': [640, 360] } }

async function opened(a: TestApp, name = 'clip.mp4'): Promise<string> {
  const path = clip(a.root, name)
  expect(await a.call('openDropped', path)).toEqual({ ok: true, value: null })
  await settled(a)
  return path
}

describe('opening', () => {
  it('shows the file at once, finds its cuts in the background and keeps them', async () => {
    const a = await startApp({ how: { hold: true } })
    const path = clip(a.root)
    a.answers.file = path
    expect(await a.call('openDialog')).toEqual({ ok: true, value: null })
    expect(source(a)).toMatchObject({ info: { path, name: 'clip.mp4', frames: 240 }, url: expect.stringMatching(/^upscaler-media:/), preview: 'none', looking: true, project: { mode: 'upscale', cuts: null } })
    expect(a.seen.some((s) => s.opening === 'clip.mp4')).toBe(true)
    expect(a.state().opening).toBeNull()
    const { revision } = source(a)
    await settled(a)
    expect(source(a).project.cuts).toEqual([0, 120])
    expect(source(a).revision).toBeGreaterThan(revision)
    expect((await a.app.media.answer({ url: source(a).url!, method: 'GET', headers: new Headers() })).status).toBe(200)

    await a.app.shutdown()
    const again = await startApp({ root: a.root })
    await again.call('openDropped', path)
    expect(source(again)).toMatchObject({ looking: false, project: { cuts: [0, 120] } })
  })

  it('takes over the number of frames the engine counted', async () => {
    const a = await startApp({ how: { counted: 260 } })
    await opened(a)
    expect(source(a)).toMatchObject({ info: { frames: 260, seconds: 260 / 24 }, project: { cuts: [0, 120, 235] } })
    // What is there now can be drawn on, and is kept.
    const box = { id: 'a', name: 'Face', text: '', photo: null, size: 0.4, trust: 0.8, moves: true, keys: { 250: [100, 100] } }
    expect((await a.call('saveProject', { ...source(a).project, boxes: [box] })).ok).toBe(true)
    expect(source(a).project.boxes[0].keys).toEqual({ 250: [100, 100] })
  })

  it('looks at a video whose length and speed the file does not tell, also one that seems to be a single frame', async () => {
    const a = await startApp({ how: { told: { frames: 1, fps: 24, seconds: 0.04 }, counted: 300, clock: { fps: 30, start: 0.8 }, known: false } })
    await opened(a)
    expect(source(a)).toMatchObject({ info: { frames: 300, fps: 30, start: 0.8, seconds: 10, counted: true }, project: { cuts: [0, 120, 235] } })
  })

  it('keeps the shots of a known video when its frames are counted once more', async () => {
    const a = await startApp()
    const path = await opened(a)
    await a.call('saveProject', { ...source(a).project, cuts: [0, 60], skipped: [60] })
    await a.app.shutdown()
    const again = await startApp({ root: a.root, how: { known: false, hold: true } })
    await again.call('openDropped', path)
    expect(source(again)).toMatchObject({ looking: true, info: { counted: false }, project: { cuts: [0, 60] } })
    await settled(again)
    expect(source(again)).toMatchObject({ info: { counted: true }, project: { cuts: [0, 60], skipped: [60] } })
  })

  it('keeps everything at its picture when the look finds another clock', async () => {
    const a = await startApp({ how: { known: false, hold: true, told: { frames: 120, fps: 12 }, counted: 240, clock: { fps: 24 } } })
    await a.call('openDropped', clip(a.root))
    const early = { ...source(a).project, mode: 'objects', boxes: [{ ...box, keys: { 60: [640, 360] } }] }
    expect(early.clock).toEqual({ frames: 120, fps: 12, start: 0, counted: false })
    expect((await a.call('saveProject', early)).ok).toBe(true)
    await settled(a)
    expect(source(a)).toMatchObject({ info: { frames: 240, fps: 24 }, project: { clock: { frames: 240, fps: 24, start: 0, counted: true }, cuts: [0, 120], boxes: [{ keys: { 121: [640, 360] } }] } })
    // What the window sent before it knew the new clock comes a little later.
    expect((await a.call('saveProject', { ...early, size: '2k' })).ok).toBe(true)
    expect(source(a).project).toMatchObject({ size: '2k', cuts: [0, 120], boxes: [{ keys: { 121: [640, 360] } }] })
  })

  it('knows the clock of a video it looked at before', async () => {
    const how = { known: false, hold: true, told: { frames: 120, fps: 12 }, counted: 240, clock: { fps: 24 } }
    const a = await startApp({ how })
    const path = await opened(a)
    await a.call('saveProject', { ...source(a).project, cuts: [0, 60], boxes: [{ ...box, keys: { 239: [1, 1] } }] })
    await a.app.shutdown()
    const again = await startApp({ root: a.root, how })
    await again.call('openDropped', path)
    const same = { info: { frames: 240, fps: 24, seconds: 10 }, project: { cuts: [0, 60], boxes: [{ keys: { 239: [1, 1] } }] } }
    expect(source(again)).toMatchObject({ looking: true, ...same })
    await settled(again)
    expect(source(again)).toMatchObject({ looking: false, ...same })
  })

  it('looks once more when the engine ended meanwhile, and says it when that does not help', async () => {
    const a = await startApp({ how: { ends: 1 } })
    await opened(a)
    expect(source(a).project.cuts).toEqual([0, 120])
    const b = await startApp({ how: { ends: 2 } })
    await opened(b)
    expect(source(b)).toMatchObject({ looking: false, project: { cuts: null } })
    expect((await b.call('findCuts')).ok).toBe(true)
    await settled(b)
    expect(source(b).project.cuts).toEqual([0, 120])
  })

  it('makes a copy to play when the window cannot play the file', async () => {
    const a = await startApp({ how: { hold: true } })
    await a.call('openDropped', clip(a.root, 'clip.mkv'))
    expect(source(a)).toMatchObject({ url: null, preview: 'making' })
    await settled(a)
    expect(source(a)).toMatchObject({ url: expect.stringMatching(/^upscaler-media:/), preview: 'ready' })
  })

  it('makes the copy again when the kept parts were deleted', async () => {
    const a = await startApp()
    await opened(a, 'clip.mkv')
    const before = source(a).url
    rmSync(join(a.root, 'engine', 'work', 'preview.mp4'))
    expect((await a.call('clearParts')).ok).toBe(true)
    await until(() => source(a).preview === 'ready')
    expect(source(a).url).toBe(before)
    expect(a.state().engine.partsBytes).toBe(12345)
  })

  it('answers with a sentence when it does not work, and keeps what was open', async () => {
    const a = await startApp()
    await opened(a)
    expect(await a.call('openDropped', clip(a.root, 'broken.mp4'))).toEqual({ ok: false, message: 'Could not open broken.mp4.' })
    expect((await a.call('openDropped', clip(a.root, 'notes.txt'))).message).toMatch(/cannot open notes.txt\. Choose a video/)
    expect((await a.call('openDropped', join(a.root, 'gone.mp4'))).message).toMatch(/not there any more/)
    mkdirSync(join(a.root, 'folder.mp4'))
    expect((await a.call('openDropped', join(a.root, 'folder.mp4'))).message).toMatch(/is a folder/)
    expect((await a.call('openDropped', '')).message).toMatch(/not a file on this PC/)
    expect(source(a).info.name).toBe('clip.mp4')
    expect(a.state().opening).toBeNull()
  })

  it('goes on with the open file when a wrong one is dropped', async () => {
    const a = await startApp({ how: { hold: true } })
    await a.call('openDropped', clip(a.root, 'clip.mkv'))
    expect(source(a)).toMatchObject({ looking: true, preview: 'making' })
    for (const wrong of ['notes.txt', 'broken.mp4']) expect((await a.call('openDropped', clip(a.root, wrong))).ok).toBe(false)
    await settled(a)
    expect(source(a)).toMatchObject({ project: { cuts: [0, 120] }, preview: 'ready' })

    // Also while the good one is still being opened.
    const good = a.call('openDropped', clip(a.root, 'good.mp4'))
    expect((await a.call('openDropped', clip(a.root, 'notes.txt'))).ok).toBe(false)
    expect((await good).ok).toBe(true)
    expect(source(a).info.name).toBe('good.mp4')
    expect(a.state().opening).toBeNull()
  })

  it('tells the engine what nobody waits for any more', async () => {
    const a = await startApp()
    await opened(a, 'one.mkv')
    await opened(a, 'two.mp4')
    await a.call('closeSource')
    await until(() => a.app.host.log().includes('forgets two.mp4'))
    expect(a.app.host.log().filter((line) => line.startsWith('forgets'))).toEqual(['forgets one.mkv', 'forgets two.mp4'])
    await a.app.host.close()
    await a.call('closeSource')
    expect(a.app.host.running).toBe(false)
  })

  it('belongs to the newest file, whatever the engine still answers', async () => {
    const a = await startApp({ how: { hold: true } })
    const first = a.call('openDropped', clip(a.root, 'one.mp4'))
    const second = a.call('openDropped', clip(a.root, 'two.mkv'))
    expect([await first, await second]).toEqual([{ ok: true, value: null }, { ok: true, value: null }])
    expect(source(a).info.name).toBe('two.mkv')
    await a.call('openDropped', clip(a.root, 'three.mp4'))
    await settled(a)
    await new Promise((done) => setTimeout(done, 120))
    expect(source(a)).toMatchObject({ info: { name: 'three.mp4' }, preview: 'none' })
    await a.call('closeSource')
    expect(a.state().source).toBeNull()
  })

  it('gives small pictures of frames', async () => {
    const a = await startApp()
    await opened(a)
    const { value } = (await a.call('thumbs', [0, 13, 60], 160)) as { value: (string | null)[] }
    expect(value).toEqual([expect.stringMatching(/^upscaler-media:/), null, expect.stringMatching(/^upscaler-media:/)])
    for (const bad of [[[240], 160], [[-1], 160], ['0', 160], [[0], 0], [[0], 1e9], [Array(500).fill(0), 160]]) expect((await a.call('thumbs', ...bad)).ok).toBe(false)
  })
})

describe('Real skin', () => {
  const asked = { frame: 20, shot: [0, 120], skin: { ...NO_SKIN, who: 'man-24' }, width: 1920, face: null }
  it('is shown on a face', async () => {
    const a = await startApp()
    await opened(a)
    const answer = (await a.call('skinShot', asked)) as { ok: boolean; value: SkinShot }
    expect(answer.value).toEqual({ before: expect.stringMatching(/^upscaler-media:/), after: expect.stringMatching(/^upscaler-media:/), width: 900, height: 600, faces: [[0.5, 0.4]], face: 0 })
    expect((await a.call('skinShot', { ...asked, frame: 13 })).message).toBe('No face in this picture is big enough.')
    for (const bad of [null, { ...asked, frame: -1 }, { ...asked, frame: 1e6 }, { ...asked, shot: [5] }, { ...asked, shot: [9, 9] }, { ...asked, width: 1e9 }]) expect((await a.call('skinShot', bad)).ok).toBe(false)
  })

  it('needs no license and no model, and is named in the list', async () => {
    const a = await startApp({ settings: { licences: { ltx: null, wangp: '2.0' } } })
    await opened(a)
    const { models } = a.state().engine
    await a.call('saveProject', { ...source(a).project, mode: 'skin' })
    expect((await a.call('start')).ok).toBe(true)
    await over(a)
    expect(a.state().results[0]).toMatchObject({ mode: 'skin', skin: true, faithful: true })
    expect(a.state().engine.models).toBe(models)
  })
})

describe('a box that goes with a face', () => {
  const asked = { box: 'b1', frame: 20, shot: [0, 120], centre: [640, 360], size: 0.2 }

  it('gets the places the engine found, as far as they make sense', async () => {
    const a = await startApp()
    await opened(a)
    const answer = await a.call('followFace', asked)
    expect(answer).toEqual({ ok: true, value: { keys: { '0': [640, 360], '119': [1280, 50] }, size: 0.3, from: 0, to: 119, tooLarge: false, ends: [null, 'near'] } })
    expect(source(a).following).toBeNull()
    expect((await a.call('followFace', { ...asked, frame: 13 })).message).toBe('No face was found in this box.')
    expect(source(a).following).toBeNull()
    for (const bad of [null, { ...asked, frame: -1 }, { ...asked, shot: [5] }, { ...asked, shot: [0, 1e6] }, { ...asked, centre: [1, null] }, { ...asked, size: '1' }]) expect((await a.call('followFace', bad)).ok).toBe(false)
  })

  it('tells how far it is, and ends when it is cancelled or another file is opened', async () => {
    const a = await startApp({ how: { follow: 'hang' } })
    await opened(a, 'one.mp4')
    const first = a.call('followFace', asked)
    await until(() => source(a).following?.share === 0.5)
    expect(source(a).following).toEqual({ box: 'b1', share: 0.5 })
    expect((await a.call('stopFollowing')).ok).toBe(true)
    expect(await first).toEqual({ ok: true, value: null })
    expect(source(a).following).toBeNull()
    await until(() => a.app.host.log().includes('forgets one.mp4 (follow)'))
    const second = a.call('followFace', asked)
    await until(() => source(a).following?.share === 0.5)
    await opened(a, 'two.mp4')
    expect(await second).toEqual({ ok: true, value: null })
    expect(source(a).following).toBeNull()
  })

  it('says when no box is large enough for the face', async () => {
    const a = await startApp({ how: { fits: false } })
    await opened(a)
    expect(await a.call('followFace', asked)).toMatchObject({ ok: true, value: { tooLarge: true } })
  })

  it('asks once more when the engine ended meanwhile', async () => {
    const a = await startApp({ how: { loses: 1 } })
    await opened(a)
    expect(await a.call('followFace', asked)).toMatchObject({ ok: true, value: { size: 0.3 } })
  })
})

describe('the project', () => {
  it('is taken over from the window, also just after another file was opened', async () => {
    const a = await startApp()
    await opened(a, 'one.mp4')
    const one = { ...source(a).project, mode: 'objects', boxes: [box] }
    const { revision } = source(a)
    expect((await a.call('saveProject', one)).ok).toBe(true)
    expect(source(a)).toMatchObject({ project: { mode: 'objects', boxes: [box] }, revision })

    await opened(a, 'second.mp4')
    expect((await a.call('saveProject', { ...one, speed: 'full' })).ok).toBe(true)
    expect(source(a).project).toMatchObject({ speed: 'fast', boxes: [] })
    await opened(a, 'one.mp4')
    expect(source(a).project).toMatchObject({ speed: 'full', boxes: [box] })
    expect((await a.call('saveProject', { ...one, stamp: 'other' })).message).toMatch(/not open/)
  })

  it('does not lose the cuts to a copy the window sent before it knew them', async () => {
    const a = await startApp()
    await opened(a)
    await a.call('saveProject', { ...source(a).project, cuts: null, size: '2k' })
    expect(source(a).project).toMatchObject({ cuts: [0, 120], size: '2k' })
  })

  it('looks for the cuts again when asked', async () => {
    const a = await startApp()
    await opened(a)
    await a.call('saveProject', { ...source(a).project, cuts: [0], skipped: [] })
    const { revision } = source(a)
    expect((await a.call('findCuts')).ok).toBe(true)
    await settled(a)
    expect(source(a).project.cuts).toEqual([0, 120])
    expect(source(a).revision).toBeGreaterThan(revision)
    await opened(a, 'photo.png')
    expect(source(a).project.cuts).toEqual([0])
    expect((await a.call('findCuts')).message).toBe('A picture has no shots.')
  })
})

describe('a render', () => {
  it('says why it cannot start', async () => {
    const a = await startApp({ settings: { licences: { ltx: null, wangp: '2.0' } } })
    const start = async (): Promise<string> => (await a.call('start')).message
    expect(await start()).toMatch(/Open one first/)
    const path = await opened(a)
    expect(await start()).toMatch(/43 GB/)
    await a.call('agree', 'ltx')
    expect(a.state().settings.licences.ltx).toBe('2026-11-11')
    await a.call('saveProject', { ...source(a).project, mode: 'objects' })
    expect(await start()).toMatch(/at least one box/)
    await a.call('saveProject', { ...source(a).project, mode: 'upscale', skipped: [0, 120] })
    expect(await start()).toMatch(/Every shot is left out/)
    await a.call('saveProject', { ...source(a).project, skipped: [] })
    appendFileSync(path, 'changed')
    expect(await start()).toMatch(/was changed since you opened it/)
    disk.free = 1e9
    await opened(a, 'other.mp4')
    expect(await start()).toMatch(/Less than 2 GB are free.* choose another folder for results in Settings\.$/)
    disk.free = 3e9
    expect(await start()).toMatch(/Less than 5 GB are free/)
    disk.free = 500e9
    expect(a.state().job).toBeNull()
    expect(a.used.filter(([what]) => what === 'keepAwake').at(-1)).toEqual(['keepAwake', 'render false'])
  })

  it('with TaoMate needs an answer to the license of MiniMax H3, and not that of the other models', async () => {
    const a = await startApp({ settings: { licences: { ltx: null, wangp: '2.0' } } })
    await opened(a)
    await a.call('checkModels')
    await a.call('saveProject', { ...source(a).project, mode: 'taomate' })
    expect((await a.call('start')).message).toMatch(/Read its license/)
    expect(a.state().job).toBeNull()
    await a.call('agreeH3', 'outside')
    expect((await a.call('start')).ok).toBe(true)
    await over(a)
    expect(a.state().results[0]).toMatchObject({ mode: 'taomate', faithful: true })
    expect(a.state().engine).toMatchObject({ models: 'partial', taomateMissing: [] })
    await a.call('saveProject', { ...source(a).project, mode: 'upscale' })
    expect((await a.call('start')).message).toMatch(/43 GB/)
  })

  it('needs an engine that is set up', async () => {
    const bare = await startApp({ bare: true, deps: { devPython: 'python' } })
    expect(bare.state().engine.status).toBe('missing')
    await opened(bare)
    expect((await bare.call('start')).message).toMatch(/not set up yet/)
    const none = await startApp({ bare: true })
    expect((await none.call('openDropped', clip(none.root))).message).toMatch(/Open the Engine page and install it/)
  })

  it('is marked when it was not kept true to the clip', async () => {
    const a = await startApp()
    await opened(a)
    for (const faithful of [true, false]) {
      await a.call('saveProject', { ...source(a).project, faithful })
      expect(await a.call('start')).toEqual({ ok: true, value: null })
      await over(a)
    }
    expect(a.state().results.map((r: { faithful: boolean }) => r.faithful)).toEqual([false, true])
  })

  it('shows its progress and ends as a result', async () => {
    const a = await startApp()
    const path = await opened(a)
    await a.call('saveProject', { ...source(a).project, boxes: [box] })
    expect(await a.call('start')).toEqual({ ok: true, value: null })
    await over(a)
    const [r] = a.state().results
    expect(a.state().job).toMatchObject({ state: 'done', progress: 1, sourceName: 'clip.mp4', mode: 'upscale', resultId: r.id, error: null, download: null })
    expect(r).toMatchObject({
      name: 'clip_fullhd.mp4',
      kind: 'video',
      seconds: 90,
      width: 1920,
      fps: 24,
      files: [{ path: join(a.root, 'out', 'clip_fullhd.mp4'), exists: true, url: expect.stringMatching(/^upscaler-media:/) }],
      before: { name: 'clip.mp4', exists: true, url: expect.stringMatching(/^upscaler-media:/) },
      spots: [{ name: 'Face', width: 0.2, points: [[0, 0.5, 0.5]] }],
      thumb: expect.stringMatching(/^upscaler-media:/)
    })
    const jobs = a.seen.flatMap((s) => s.job ?? [])
    expect(jobs.every((j, i) => i === 0 || j.id !== jobs[i - 1].id || j.progress >= jobs[i - 1].progress)).toBe(true)
    expect(a.ended.map((j) => j.state)).toEqual(['done'])
    expect(a.state().engine.models).toBe('ready')
    expect(a.used.filter(([what]) => what === 'keepAwake').map(([, v]) => v)).toEqual(['render true', 'render false'])
    expect(readFileSync(path, 'utf8')).toBe('video')
    expect(a.sent.every((s, i) => i === 0 || s.seq > a.sent[i - 1].seq)).toBe(true)
  })

  it('goes on when its source is closed, and is compared with the copy the window can play', async () => {
    const a = await startApp({ how: { job: 'hang' } })
    await opened(a, 'clip.mkv')
    expect((await a.call('start')).ok).toBe(true)
    await a.call('closeSource')
    expect(a.app.busy).toBe('render')
    expect((await a.call('start')).message).toMatch(/running already/)
    expect((await a.call('pickFolder', 'engine')).message).toMatch(/A render is running/)
    expect((await a.call('install')).message).toMatch(/A render is running/)
    expect((await a.call('checkModels')).message).toMatch(/A render is running/)
    expect((await a.call('clearParts')).message).toMatch(/A render is running/)
    await a.call('stop', false)
    await over(a)

    a.how.job = 'done'
    await a.app.host.close()
    await opened(a, 'clip.mkv')
    await a.call('start')
    await a.call('closeSource')
    await until(() => a.state().results.length)
    expect(a.state().results[0].before).toMatchObject({ name: 'clip.mkv', exists: true, url: expect.stringMatching(/^upscaler-media:/) })
    // Without the copy it cannot be shown, but the original is still there.
    rmSync(join(a.root, 'engine', 'work', 'preview.mp4'))
    await a.app.lookAtResults()
    expect(a.state().results[0].before).toEqual({ name: 'clip.mkv', exists: true, url: null })
  })

  it('stops when asked', async () => {
    const a = await startApp({ how: { job: 'hang' } })
    await opened(a)
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    expect((await a.call('stop', false)).ok).toBe(true)
    expect(a.seen.some((s) => s.job?.state === 'stopping')).toBe(true)
    expect((await over(a)).state).toBe('stopped')
    expect(a.ended).toEqual([])
    expect(a.state().engine.running).toBe(true)
    expect(a.state().results).toEqual([])
    expect((await a.call('stop', false)).ok).toBe(true)
  })

  it('ends the engine when it does not answer the stop, or when the person cannot wait', async () => {
    const a = await startApp({ how: { job: 'deaf' }, deps: { stopMs: 100 } })
    await opened(a)
    for (const force of [false, true]) {
      expect((await a.call('start')).ok).toBe(true)
      await until(() => a.state().job?.state === 'running')
      void a.call('stop', force)
      expect((await over(a)).state).toBe('stopped')
      await until(() => !a.state().engine.running)
      expect(a.app.busy).toBeNull()
    }
  })

  it('can be stopped before the engine has it', async () => {
    const a = await startApp()
    await opened(a)
    await a.app.host.close()
    const start = a.call('start')
    await a.call('stop', false)
    expect((await start).ok).toBe(true)
    expect((await over(a)).state).toBe('stopped')
    expect(a.state().results).toEqual([])
  })

  it.each([
    ['error', /^The model file is damaged\.$/],
    ['crash', /stopped unexpectedly during the render.*ValueError: something broke$/],
    ['memory', /graphics card ran out of memory.*choose Full HD instead of 2K/]
  ])('that ends badly says what to do: %s', async (job, message) => {
    const a = await startApp({ how: { job } })
    await opened(a)
    await a.call('start')
    const end = await over(a)
    expect(end.state).toBe('error')
    expect(end.error).toMatch(message)
    expect(a.ended.map((j) => j.state)).toEqual(['error'])
    // The next one works again.
    a.how.job = 'done'
    await a.app.host.close()
    await a.call('start')
    await until(() => a.state().job?.state === 'done')
  })
})

describe('results', () => {
  async function withResult(): Promise<{ a: TestApp; r: Result }> {
    const a = await startApp()
    await opened(a)
    await a.call('start')
    await over(a)
    return { a, r: a.state().results[0] }
  }

  it('can be shown, played, opened as a source and found again after a restart', async () => {
    const { a, r } = await withResult()
    const { path } = r.files[0]
    await a.call('showResult', r.id, 0)
    await a.call('playResult', r.id, 0)
    expect(a.used.slice(-2)).toEqual([['showInFolder', path], ['openPath', path]])
    a.answers.openPath = 'No program is set for this file'
    expect((await a.call('playResult', r.id, 0)).message).toBe('The file could not be opened. No program is set for this file.')
    expect((await a.call('showResult', r.id, 1)).message).toMatch(/not in the list/)
    expect((await a.call('openResultAsSource', r.id)).ok).toBe(true)
    expect(source(a).info.path).toBe(path)
    await a.app.shutdown()
    const again = await startApp({ root: a.root })
    expect(again.state().results).toMatchObject([{ id: r.id, files: [{ path, exists: true }], thumb: expect.any(String) }])
  })

  it('that were deleted elsewhere are marked', async () => {
    const { a, r } = await withResult()
    rmSync(r.files[0].path)
    expect((await a.call('playResult', r.id, 0)).message).toMatch(/moved or deleted outside the app/)
    expect(a.state().results[0].files[0]).toMatchObject({ exists: false, url: null })
  })

  it('leave the list alone, or go to the Recycle Bin', async () => {
    const { a, r } = await withResult()
    expect((await a.call('removeResult', r.id, false)).ok).toBe(true)
    expect(a.state().results).toEqual([])
    expect(existsSync(r.files[0].path)).toBe(true)
    await a.call('start')
    await until(() => a.state().results.length)
    const [second] = a.state().results
    expect((await a.call('removeResult', second.id, true)).ok).toBe(true)
    expect(a.used).toContainEqual(['trashItem', second.files[0].path])
    expect(existsSync(second.files[0].path)).toBe(false)
    expect(existsSync(join(a.root, 'data', 'thumbs', `${second.id}.jpg`))).toBe(false)
    expect((await a.call('removeResult', second.id, true)).message).toMatch(/not in the list/)
  })

  it('stay in the list when Windows does not let go of a file', async () => {
    const { a, r } = await withResult()
    a.answers.binWorks = false
    expect((await a.call('removeResult', r.id, true)).message).toMatch(/could not be moved to the Recycle Bin/)
    expect(a.state().results).toHaveLength(1)
  })
})

describe('the engine page', () => {
  it('knows what is set up', async () => {
    const a = await startApp()
    expect(a.state().engine).toMatchObject({ status: 'ready', source: 'app', version: '24.11', tested: true, problem: null, updateReady: false, gpus: [{ uuid: 'GPU-aaaa', memoryMb: 24564, driver: '591.44' }] })
    expect((await a.call('checkEngine')).ok).toBe(true)
    expect(a.seen.some((s) => s.engine.busy === 'Checking the engine')).toBe(true)
    expect(a.state().engine.busy).toBeNull()
    expect(a.state().engine.checks).toContainEqual({ id: 'cuda', status: 'ok', text: 'PyTorch 2.10.0 works with NVIDIA GeForce RTX 4090.' })
  })

  it('sees a damaged and an outdated install', async () => {
    const root = tempFolder()
    const folder = installInto(join(root, 'engine'))
    rmSync(join(folder, 'wgp.py'))
    const broken = await startApp({ root })
    expect(broken.state().engine).toMatchObject({ status: 'broken', problem: expect.stringMatching(/\.$/) })

    const old = tempFolder()
    renameSync(installInto(join(old, 'engine')), join(old, 'engine', 'wangp-0000000'))
    writeFileSync(join(old, 'engine', 'state.json'), JSON.stringify({ dir: 'wangp-0000000', version: '24.11', commit: 'x', generation: '40', device: 'x' }))
    expect((await startApp({ root: old })).state().engine).toMatchObject({ status: 'ready', updateReady: true })
  })

  it('asks for another install only when the card needs other parts', async () => {
    const root = tempFolder()
    installInto(join(root, 'engine'), { generation: '30' })
    const a = await startApp({ root })
    expect(a.state().engine).toMatchObject({ status: 'ready', updateReady: false })
    expect(a.state().engine.checks.map((c) => c.id)).not.toContain('generation')
    const other = await startApp({ root, deps: { run: pcWith('0, GPU-bbbb, NVIDIA GeForce RTX 5090, 32607, 591.44, 12.0') } })
    expect(other.state().engine.updateReady).toBe(true)
    expect(other.state().engine.checks.map((c) => c.id)).toContain('generation')
  })

  it('says it in words when Windows refuses the program', async () => {
    const refuse = (): never => {
      throw Object.assign(new Error('spawn UNKNOWN'), { code: 'UNKNOWN' })
    }
    const a = await startApp({ deps: { host: { spawn: refuse } } })
    expect((await a.call('openDropped', clip(a.root))).message).toBe('The engine could not be started (UNKNOWN). A virus scanner may have blocked it. Check the engine on the Engine page.')
  })

  it('looks for the models and lists what is missing', async () => {
    const a = await startApp()
    const looking = a.call('checkModels')
    await until(() => a.state().engine.models === 'checking')
    expect((await a.call('checkModels')).message).toMatch(/busy/)
    expect((await looking).ok).toBe(true)
    expect(a.state().engine).toMatchObject({ models: 'partial', busy: null, held: true, modelsMissing: [{ name: 'a.safetensors', bytes: 5 }, { name: 'b.safetensors', bytes: null }], hdrMissing: [{ name: 'h.safetensors', bytes: 3 }], taomateMissing: [{ name: 't.safetensors', bytes: 4 }] })
    expect((await a.call('releaseMemory')).ok).toBe(true)
    expect(a.state().engine.held).toBe(false)
    await a.call('measureParts')
    expect(a.state().engine.partsBytes).toBe(12345)
    expect((await a.call('engineLog')).value).toContain('WanGP says hello')
  })

  it('makes HDR of the whole video, whatever shots are left out, and then has the model for it', async () => {
    const a = await startApp()
    await opened(a)
    await a.call('checkModels')
    await a.call('saveProject', { ...source(a).project, mode: 'hdr', skipped: [0, 120] })
    expect((await a.call('start')).ok).toBe(true)
    await over(a)
    expect(a.state().engine).toMatchObject({ models: 'ready', modelsMissing: [], hdrMissing: [] })

    const long = await startApp({ how: { counted: 2994 } })
    await opened(long)
    await long.call('saveProject', { ...source(long).project, mode: 'hdr' })
    expect((await long.call('start')).message).toMatch(/up to 2993 frames, and this one has 2994/)
  })

  it('gives the graphics memory back after a render, as set', async () => {
    const a = await startApp({ settings: { keepLoaded: 0 } })
    await opened(a)
    await a.call('start')
    await over(a)
    expect(a.seen.some((s) => s.engine.held)).toBe(true)
    await until(() => !a.state().engine.held)
    expect((await a.call('setSettings', { keepLoaded: 60 })).ok).toBe(true)
    await a.call('checkModels')
    await new Promise((done) => setTimeout(done, 50))
    expect(a.state().engine.held).toBe(true)
    await a.call('setSettings', { keepLoaded: 0 })
    await until(() => !a.state().engine.held)
  })

  it('starts the engine with the picked card and the folders of the app', async () => {
    const root = tempFolder()
    const more = join(root, 'more')
    mkdirSync(more)
    const a = await startApp({ settings: { extraModels: more }, deps: { run: async (command) => ({ code: 0, stdout: /nvidia-smi/.test(command) ? `${CARD}\n1, GPU-bbbb, NVIDIA GeForce RTX 5090, 32607, 591.44, 12.0` : '', lines: [], error: null, timedOut: false }) } })
    await a.call('setSettings', { gpu: 'GPU-aaaa' })
    vi.stubEnv('HF_HOME', join(root, 'of another program'))
    await opened(a)
    vi.unstubAllEnvs()
    const { args, hub } = (await a.app.host.request('echo', { text: 'x' })) as { args: string[]; hub: string[] }
    const engine = join(a.root, 'engine')
    // Downloads leave nothing in the Hugging Face folder that another program uses.
    expect(hub).toEqual(['.', 'hub', 'xet'].map((f) => join(engine, 'huggingface', f)))
    expect(args.slice(0, 4)).toEqual(['-I', '-u', '-X', 'utf8'])
    expect(args[4]).toBe(join(ENGINE_CODE, 'service.py'))
    expect(args.slice(5)).toEqual(['--work', join(engine, 'work'), '--wangp', a.state().engine.folder, '--config', join(engine, 'config'), '--models', join(engine, 'models'), '--loras', join(engine, 'loras'), '--shared-models', more])
  })
})

describe('folders', () => {
  it('can be changed, and nothing is moved', async () => {
    const a = await startApp()
    const old = join(a.root, 'engine')
    const next = join(a.root, 'next')
    mkdirSync(next)
    expect(await a.call('pickFolder', 'output')).toEqual({ ok: true, value: null })
    a.answers.folder = next
    expect(await a.call('pickFolder', 'output')).toEqual({ ok: true, value: next })
    expect(a.state().settings.outputDir).toBe(next)
    expect((await a.call('pickFolder', 'engine')).ok).toBe(true)
    expect(a.state().settings.engineDir).toBe(next)
    expect(a.state().engine).toMatchObject({ status: 'missing', outcome: { ok: true, message: expect.stringContaining(`Nothing was moved or deleted: ${old}`) } })
    expect(existsSync(join(old, 'state.json'))).toBe(true)
    expect((await a.call('pickFolder', 'models')).value).toBe(next)
    await a.call('clearFolder', 'models')
    expect(a.state().settings.extraModels).toBeNull()
  })

  it('of a WanGP must hold a WanGP', async () => {
    const a = await startApp()
    a.answers.folder = join(a.root, 'clips')
    mkdirSync(a.answers.folder)
    const answer = await a.call('pickFolder', 'wangp')
    expect(answer.ok).toBe(false)
    expect(a.state().settings).toMatchObject({ engineSource: 'app', ownWangp: null })
  })

  it('are opened in Explorer', async () => {
    const a = await startApp()
    expect((await a.call('openFolder', 'output')).ok).toBe(true)
    expect(a.used.at(-1)).toEqual(['openPath', join(a.root, 'out')])
    expect((await a.call('openFolder', 'models')).message).toMatch(/not there yet/)
    await a.call('openFolder', 'wangp')
    expect(a.used.at(-1)).toEqual(['openPath', a.state().engine.folder])
  })
})

describe('calls', () => {
  it('refuse arguments that make no sense', async () => {
    const a = await startApp()
    const bad: [string, ...unknown[]][] = [
      ['setSettings', { outputDir: 'C:\\' }], ['setSettings', null], ['pickFolder', 'windows'], ['clearFolder', 'engine'], ['agree', 'all'], ['agree', 'h3'], ['agreeH3'], ['agreeH3', 'us'], ['openDropped', 5], ['openDropped', 'clip.mp4'], ['openResultAsSource', '../x'],
      ['saveProject', null], ['saveProject', { stamp: 'x' }], ['stop'], ['stop', 'yes'], ['showResult', 'a', -1], ['showResult', 'a', 0.5], ['playResult', {}, 0], ['removeResult', 'a', 1], ['openLink', 'https://example.com'], ['openLink', 'toString'], ['openLink', '__proto__'], ['openFolder', a.root], ['dropPhoto', '..\\a.png']
    ]
    for (const [name, ...args] of bad) expect(await a.call(name, ...args), name).toMatchObject({ ok: false, message: expect.stringMatching(/\.$/) })
    expect(a.used.filter(([what]) => what !== 'keepAwake')).toEqual([])
  })

  it('keep the H3 license with the reason the person gave', async () => {
    const a = await startApp()
    await a.call('agreeH3', 'us')
    expect(a.state().settings.h3Licence).toBeNull()
    expect((await a.call('agreeH3', 'us-personal')).ok).toBe(true)
    expect(a.state().settings.h3Licence?.basis).toBe('us-personal')
    expect((await a.call('agreeH3', 'permission')).ok).toBe(true)
    expect(a.state().settings.h3Licence).toEqual({ version: '2026-08-02', basis: 'permission' })
  })

  it('open only known links', async () => {
    const a = await startApp()
    for (const link of ['ltx-licence', 'wangp-licence', 'wangp', 'morpho', 'driver', 'vcredist', 'wiki', 'ltx', 'h3-licence', 'h3-permission', 'h3-report', 'taomate', 'skins']) expect((await a.call('openLink', link)).ok, link).toBe(true)
    expect(a.used.every(([what, url]) => what === 'openLink' && String(url).startsWith('https://'))).toBe(true)
  })

  it('take a photo from the dialog or a drop', async () => {
    const a = await startApp()
    expect(await a.call('pickPhoto')).toEqual({ ok: true, value: null })
    a.answers.file = put(join(a.root, 'Anna.png'), Buffer.from('89504e470d0a1a0a', 'hex'))
    const photo = (await a.call('pickPhoto')).value as Photo
    expect(photo.name).toBe('Anna.png')
    expect((await a.call('dropPhoto', a.answers.file)).value).toEqual(photo)
    await opened(a)
    await a.call('saveProject', { ...source(a).project, mode: 'objects', boxes: [{ ...box, photo: { ...photo, url: 'https://example.com', name: 'Anna.png' } }] })
    expect(source(a).project.boxes[0].photo).toEqual(photo)
  })

  it('answer after the state they led to was sent', async () => {
    const a = await startApp()
    await a.call('setSettings', { theme: 'light' })
    expect(a.sent.at(-1)?.settings.theme).toBe('light')
    expect(JSON.parse(readFileSync(join(a.root, 'data', 'settings.json'), 'utf8'))).toMatchObject({ theme: 'light' })
  })
})

describe('closing the app', () => {
  it('stops the render and ends the engine', async () => {
    const a = await startApp({ how: { job: 'hang' } })
    await opened(a)
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    expect(a.app.busy).toBe('render')
    await a.app.shutdown()
    expect(a.state().job?.state).toBe('stopped')
    expect(a.app.host.running).toBe(false)
    expect((await a.call('openDropped', clip(a.root, basename('late.mp4')))).message).toBe('The app is closing.')
  })
})
