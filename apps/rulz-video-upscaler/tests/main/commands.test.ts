// Commands from outside, through the whole app. The window is a stand-in: what it does itself is tested with the window.
import { existsSync, readFileSync, renameSync, rmSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { StatusView } from '@shared/commands'
import { H3_BASES, H3_LICENCE, type Photo } from '@shared/types'
import { toDownload } from '../../src/main/commands'
import type { Photos } from '../../src/main/photos'
import { clip, fakeView, put, release, startApp, type TestApp, type TestAppOptions, until } from './helpers'

vi.mock('../../src/main/files', async (load) => ({ ...(await load<typeof import('../../src/main/files')>()), freeBytes: async () => 500e9 }))

const PNG = Buffer.from('89504e470d0a1a0a0000000049454e44ae426082', 'hex')
const box = { id: 'b1', name: 'Face', text: '', photo: null as Photo | null, size: 0.2, trust: 1, moves: false, keys: { '0': [640, 360] } }
const HERE = { state: 'ready', missing: [], hdr: [], taomate: [] }
const wait = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms))
const asked = (a: TestApp): unknown[] => a.used.filter(([what]) => ['confirm', 'pickFile', 'pickFolder', 'saveFile'].includes(what))

async function opened(o: TestAppOptions = {}): Promise<TestApp> {
  const a = await startApp(o)
  expect((await a.command('open', { path: clip(a.root) })).message).toBeUndefined()
  a.toWindow.length = 0
  return a
}

describe('what comes from outside', () => {
  it('is checked before anything is done', async () => {
    const a = await startApp()
    for (const wrong of [null, 'open', [], {}, { cmd: 5 }]) expect((await a.app.commands.run(wrong)).ok).toBe(false)
    expect((await a.command('constructor')).message).toBe('There is no command "constructor".')
    expect((await a.command('open')).message).toMatch(/needs "path"/)
    expect((await a.command('open', { path: 5 })).message).toMatch(/is a text/)
    expect((await a.command('status', { more: 1 })).message).toMatch(/has no "more"/)
    for (const path of ['clip.mp4', '../clip.mp4', 'file:///clip.mp4']) expect((await a.command('open', { path })).message).toBe('"path" of open has to be a full path.')
    expect((await a.command('start', { out: 'here' })).message).toBe('"out" of start has to be a full path.')
    expect([a.toWindow, a.app.host.running]).toEqual([[], false])
  })

  it('goes one after the other, but status, stop and results never wait', async () => {
    const a = await startApp({ how: { hold: true } })
    const ends: string[] = []
    const first = a.command('open', { path: clip(a.root) }).then((r) => (ends.push('open'), r))
    const second = a.command('show').then((r) => (ends.push('show'), r))
    await until(() => a.state().source?.looking)
    const status = (await a.command('status')).value as StatusView
    expect(status).toMatchObject({ version: '0.1.0', file: { name: 'clip.mp4', path: clip(a.root), looking: true }, engine: { status: 'ready', problem: null, models: 'unknown', busy: null }, job: null })
    expect((await a.command('results')).value).toEqual({ results: [] })
    expect((await a.command('stop')).message).toBe('No render is running.')
    expect(ends).toEqual([])
    release(a)
    expect((await first).value).toMatchObject({ said: 'clip.mp4 is open.', file: { name: 'clip.mp4' } })
    await second
    expect(ends).toEqual(['open', 'show'])
    expect(a.state().source!.project.cuts).toEqual([0, 120])
  })

  it('waits for the first look at the PC', async () => {
    const a = await opened()
    await a.app.shutdown()
    const b = await startApp({ root: a.root })
    const again = b.app.begin()
    expect((await b.command('status')).value.engine.busy).toBe('Looking at the PC and the engine')
    let over = false
    void again.then(() => (over = true))
    await b.command('show')
    expect(over).toBe(true)
  })
})

describe('the window', () => {
  it('gets what it has to do, with the state of now, and its answer comes back', async () => {
    const a = await opened()
    a.window.does = ({ args }, state) => (args.x === 1 ? { ok: false, message: 'This box does not fit.' } : { ok: true, value: { looking: state.source?.looking } })
    expect(await a.command('add-box', { x: 50, y: 50 })).toEqual({ ok: true, value: { looking: false } })
    expect(await a.command('add-box', { x: 1, y: 50 })).toEqual({ ok: false, message: 'This box does not fit.' })
    expect(a.toWindow).toEqual([{ cmd: 'add-box', args: { x: 50, y: 50 } }, { cmd: 'add-box', args: { x: 1, y: 50 } }])
  })

  it('is waited for while it is being loaded, and not for ever', async () => {
    const a = await opened({ deps: { commandLimits: { readyMs: 60 } } })
    a.app.commands.windowLeft()
    expect((await a.command('show')).message).toMatch(/not ready/)
    const show = a.command('show')
    await wait(20)
    expect(a.toWindow).toEqual([])
    await a.call('commandsReady')
    expect((await show).ok).toBe(true)
  })

  it('answers with a sentence when it is gone, was loaded anew or says nothing', async () => {
    const a = await opened({ deps: { commandLimits: { askMs: 60 } } })
    a.window.does = null
    expect((await a.command('show')).message).toMatch(/closed or loaded anew/)
    a.window.does = () => undefined
    expect((await a.command('show')).message).toMatch(/did not answer in time/)
    for (const end of [() => a.app.commands.windowLeft(), () => void a.call('commandsReady')]) {
      const mine = a.command('follow', { box: 'b1' })
      await until(() => a.toWindow.at(-1)?.cmd === 'follow')
      a.toWindow.length = 0
      end()
      expect((await mine).message).toMatch(/loaded anew/)
      await a.call('commandsReady')
    }
  })

  it('may take as long as it likes to follow a face', async () => {
    const a = await opened({ deps: { commandLimits: { askMs: 30 } } })
    a.window.does = async () => (await wait(120), { ok: true, value: 1 })
    expect((await a.command('follow', { box: 'b1' })).ok).toBe(true)
    expect((await a.command('add-box', { x: 5, y: 5, follow: true })).ok).toBe(true)
    expect((await a.command('add-box', { x: 5, y: 5 })).ok).toBe(false)
  })

  it('answers only what makes sense', async () => {
    const a = await opened()
    a.window.does = () => undefined
    const mine = a.command('follow', { box: 'b1' })
    await until(() => a.toWindow.length > 0)
    const id = 3 // `open` asked once before
    for (const wrong of [[], ['1', { ok: true }], [0, { ok: true }], [1.5, { ok: true }], [99, null], [99, { ok: false }], [99, { ok: false, message: 5 }]]) expect((await a.call('commandDone', ...wrong)).ok).toBe(false)
    // Too late, or never asked.
    expect((await a.call('commandDone', 999, { ok: true, value: 1 })).ok).toBe(true)
    for (let i = 1; i <= id; i++) expect((await a.call('commandDone', i, { ok: 'yes' })).ok).toBe(false)
    expect((await mine).message).toBe('The window gave no usable answer.')
  })

  it('lets go of everybody when the app closes', async () => {
    const a = await opened()
    a.window.does = () => undefined
    const mine = a.command('follow', { box: 'b1' })
    await until(() => a.toWindow.length > 0)
    await a.app.shutdown()
    expect((await mine).message).toBe('The app is closing.')
    expect((await a.command('status')).message).toBe('The app is closing.')
  })
})

describe('open and close', () => {
  it('never ask anything: what would have to be asked is refused, and what was open stays', async () => {
    const a = await opened()
    await a.call('saveProject', { ...a.state().source!.project, boxes: [box] })
    const file = join(a.root, 'clips', 'Anna.rulzupscale')
    expect((await a.command('save-project', { path: file })).ok).toBe(true)
    await a.call('saveProject', { ...a.state().source!.project, boxes: [{ ...box, name: 'Mine' }] })
    const refused = await a.command('open', { path: file })
    expect(refused.message).toBe('This video already has a setup with 1 box. Replace it? Allow that with replace (--replace on the command line), or open the project in the window, which asks.')
    expect(a.state()).toMatchObject({ opening: null, source: { project: { boxes: [{ name: 'Mine' }] } } })

    const b = await startApp()
    const alone = join(b.root, 'Anna.rulzupscale')
    renameSync(file, alone)
    expect((await b.command('open', { path: alone })).message).toMatch(/^The video clip\.mp4 is not beside the project\. The app asks/)
    expect([b.state().source, asked(a), asked(b)]).toEqual([null, [], []])
    // The person still gets the question.
    await b.call('openDropped', alone)
    expect(asked(b)).toHaveLength(1)
  })

  it('has the window hand over first, so that nothing it did not save yet is lost', async () => {
    const a = await opened()
    const file = join(a.root, 'clips', 'plain.rulzupscale')
    await a.command('save-project', { path: file })
    const { project } = a.state().source!
    a.window.does = async (command, state) => {
      if (command.cmd === 'show') await a.call('saveProject', { ...project, boxes: [box] })
      return fakeView(command, state)
    }
    expect((await a.command('open', { path: file })).message).toMatch(/with 1 box/)
    expect((await a.command('close')).value).toMatchObject({ said: 'clip.mp4 was closed. Its setup is kept.', file: null })
    expect(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).toContain('"Face"')
    expect((await a.command('close')).message).toMatch(/^No video or picture is open/)
  })

  it('says why a file cannot be opened, and when another one came meanwhile', async () => {
    const a = await startApp({ how: { hold: true } })
    expect((await a.command('open', { path: clip(a.root, 'broken.mp4') })).message).toBe('Could not open broken.mp4.')
    expect((await a.command('open', { path: clip(a.root, 'notes.txt') })).message).toMatch(/cannot open notes\.txt/)
    const mine = a.command('open', { path: clip(a.root) })
    await until(() => a.state().source?.looking)
    await a.call('openDropped', clip(a.root, 'other.mp4'))
    release(a)
    expect((await mine).message).toMatch(/Another file was opened/)
  })

  it('is fine when the cuts cannot be found', async () => {
    const a = await startApp({ how: { ends: 2 } })
    expect((await a.command('open', { path: clip(a.root) })).ok).toBe(true)
    expect(a.state().source!.project.cuts).toBeNull()
  })
})

describe('faces', () => {
  it('are given in percent, from left to right, with a width for a box', async () => {
    const a = await opened()
    expect((await a.command('faces', { frame: 1 })).value).toEqual({
      frame: 1,
      faces: [{ number: 1, x: 25, y: 50, width: 30 }, { number: 2, x: 75, y: 25, width: 100 }, { number: 3, x: 100, y: 100, width: 5 }]
    })
    expect(a.toWindow).toEqual([])
    expect((await a.command('faces')).value.frame).toBe(31)
    await a.command('faces', { second: 5 })
    expect(a.app.host.log().filter((l) => l.startsWith('faces'))).toEqual(['faces clip.mp4 0', 'faces clip.mp4 30', 'faces clip.mp4 120'])
    expect((await a.command('faces', { frame: 241 })).message).toMatch(/no frame 241/)
    expect((await a.command('faces', { frame: 14 })).message).toBe('This frame is not in the video.')
    await a.command('close')
    expect((await a.command('faces', { frame: 1 })).message).toMatch(/Open one first/)
  })
})

describe('a photo for a box', () => {
  it('is kept first, and the window gets it without its path', async () => {
    const a = await opened()
    const path = put(join(a.root, 'Anna.png'), PNG)
    expect((await a.command('box-photo', { box: 'b1', path })).ok).toBe(true)
    expect(a.toWindow).toEqual([{ cmd: 'box-photo', args: { box: 'b1', id: expect.stringMatching(/^[0-9a-f]{64}\.png$/), name: 'Anna.png', url: expect.stringMatching(/^upscaler-media:/) }, only: { open: a.state().source!.turn } }])
    expect(existsSync(join(a.root, 'data', 'photos', String(a.toWindow[0].args.id)))).toBe(true)
    expect((await a.command('box-photo', { box: 'b1', path: put(join(a.root, 'evil.png'), 'text') })).message).toMatch(/damaged or not a picture/)
    expect(a.toWindow).toHaveLength(1)
  })

  it('never goes to another file that was opened while it was read', async () => {
    const a = await opened()
    const { photos } = a.app as unknown as { photos: Photos }
    const add = photos.add.bind(photos)
    photos.add = async (path) => {
      await a.call('openDropped', clip(a.root, 'other.mp4'))
      return add(path)
    }
    expect(await a.command('box-photo', { box: 'b1', path: put(join(a.root, 'Anna.png'), PNG) })).toMatchObject({ ok: false, message: expect.stringMatching(/another one was opened/), why: 'app' })
    expect(a.toWindow).toEqual([])
  })
})

describe('start', () => {
  it('is refused with the same sentences as in the window, and agrees to no license', async () => {
    const a = await startApp({ settings: { licences: { ltx: null, wangp: '2.0' } } })
    expect((await a.command('start')).message).toMatch(/Open one first/)
    await a.command('open', { path: clip(a.root) })
    for (const args of [{}, { download: true }]) expect((await a.command('start', args)).message).toBe((await a.call('start')).message)
    expect((await a.command('start', { download: true })).message).toMatch(/agree to their license/)
    expect(a.state()).toMatchObject({ job: null, settings: { licences: { ltx: null }, h3Licence: null } })
    // The person agreed to an older text: the window would ask again.
    const old = await opened({ settings: { licences: { ltx: '2020-01-01', wangp: '2.0' } } })
    expect((await old.command('start', { download: true })).message).toMatch(/agree to their license/)
    const b = await opened()
    b.window.does = async () => ({ ok: true, value: { problem: 'Every slider of Real skin is at zero.' } })
    expect((await b.command('start', { download: true })).message).toBe('Every slider of Real skin is at zero.')
    b.window.does = null
    expect((await b.command('start', { download: true })).message).toMatch(/closed or loaded anew/)
    expect([b.state().job, asked(a), asked(b)]).toEqual([null, [], []])
  })

  it('says how much would be downloaded and does nothing, unless that is allowed', async () => {
    const a = await opened()
    expect((await a.command('start')).message).toMatch(/models have to be downloaded first, more than 1 MB\. Start once more with download/)
    expect(a.state().job).toBeNull()
    await a.call('saveProject', { ...a.state().source!.project, mode: 'hdr' })
    expect((await a.command('start')).message).toMatch(/downloaded first/)
    await a.call('saveProject', { ...a.state().source!.project, mode: 'upscale' })
    const started = await a.command('start', { download: true })
    expect(started.value).toMatchObject({ said: 'The render has started.', job: { file: 'clip.mp4', files: [] } })
    await until(() => a.state().job?.state === 'done')
    expect((await a.command('status')).value.job).toMatchObject({ state: 'done', percent: 100, error: null, files: [join(a.root, 'out', 'clip_fullhd.mp4')] })
    expect((await a.command('results', { most: 1 })).value.results).toEqual([expect.objectContaining({ name: 'clip_fullhd.mp4', mode: 'upscale', created: expect.stringMatching(/^\d{4}-.*Z$/), exists: true })])
    // Now they are here.
    expect((await a.command('start')).ok).toBe(true)
    await until(() => a.state().job?.state === 'done')
  })

  it('knows what each way of rendering needs', () => {
    const none = { models: 'unknown', modelsMissing: [], hdrMissing: null, taomateMissing: null } as const
    const ready = { models: 'ready', modelsMissing: [], hdrMissing: [{ name: 'h', bytes: 3 }], taomateMissing: [] } as const
    const give = (e: unknown, mode: 'upscale' | 'hdr' | 'taomate' | 'skin'): unknown => toDownload(e as never, mode)?.models.length ?? null
    expect((['upscale', 'hdr', 'taomate', 'skin'] as const).map((m) => give(none, m))).toEqual([null, null, null, 0])
    expect((['upscale', 'hdr', 'taomate', 'skin'] as const).map((m) => give(ready, m))).toEqual([0, 1, 0, 0])
    expect(give({ ...ready, hdrMissing: null }, 'hdr')).toBeNull()
    expect(toDownload({ models: 'partial', modelsMissing: [], hdrMissing: null, taomateMissing: null }, 'upscale')).toEqual({ models: [], all: true })
  })

  it('can go into a folder of its own, and the settings stay', async () => {
    const a = await opened({ how: { models: HERE } })
    const settings = JSON.stringify(a.state().settings)
    const out = join(a.root, 'somewhere', 'else')
    expect((await a.command('start', { out })).ok).toBe(true)
    await until(() => a.state().job?.state === 'done')
    expect(existsSync(join(out, 'clip_fullhd.mp4'))).toBe(true)
    const file = put(join(a.root, 'a file'))
    expect((await a.command('start', { out: file })).message).toMatch(/cannot write to/)
    expect([JSON.stringify(a.state().settings), existsSync(join(a.root, 'out'))]).toEqual([settings, false])
  })

  it('can be stopped, also while it still looks for the models', async () => {
    const a = await opened({ how: { models: HERE, modelMs: 100, job: 'hang' } })
    const early = a.command('start')
    await until(() => a.state().engine.busy)
    expect((await a.command('stop')).ok).toBe(true)
    expect((await early).message).toBe('The render was stopped before it began.')
    expect(a.state().job).toBeNull()
    expect((await a.command('start')).ok).toBe(true)
    expect((await a.command('start')).message).toMatch(/running already/)
    expect((await a.command('quit')).message).toMatch(/^A render is running/)
    expect((await a.command('stop')).value.said).toMatch(/Finished parts are kept/)
    await until(() => a.state().job?.state === 'stopped')
  })

  it('looks again at everything after the wait for the models', async () => {
    const a = await opened({ how: { models: { ...HERE, taomate: [{ name: 't', bytes: 42e9 }] }, modelMs: 100 }, settings: { licences: { ltx: '2026-11-11', wangp: '2.0' }, h3Licence: { version: H3_LICENCE, basis: H3_BASES[0] } } })
    const during = async (run: () => Promise<unknown>): Promise<string> => {
      const mine = a.command('start')
      await until(() => a.state().engine.busy)
      expect((await a.command('status')).value).toMatchObject({ starting: true, job: null })
      await run()
      const { ok, message } = await mine
      expect(ok).toBe(false)
      a.app.store.update({ engine: { ...a.state().engine, models: 'unknown', taomateMissing: null } })
      return message
    }
    // 42 GB that nobody allowed.
    expect(await during(() => a.call('saveProject', { ...a.state().source!.project, mode: 'taomate' }))).toMatch(/^The mode was changed to taomate meanwhile/)
    await a.call('saveProject', { ...a.state().source!.project, mode: 'upscale' })
    expect(await during(async () => void (a.window.does = async () => ({ ok: true, value: { problem: 'All boxes are in shots that are left out.' } })))).toBe('All boxes are in shots that are left out.')
    a.window.does = fakeView
    expect(await during(() => a.call('openDropped', clip(a.root, 'other.mp4')))).toMatch(/another one was opened/)
    expect(await during(() => a.call('closeSource'))).toMatch(/was closed/)
    expect(a.state().job).toBeNull()
    expect((await a.command('status')).value.starting).toBe(false)
  })

  it('is no success when the render ended before it began', async () => {
    const a = await opened({ how: { models: HERE, modelMs: 1 } })
    const begin = a.app.jobs.start.bind(a.app.jobs)
    for (const [end, answer] of [
      [{ state: 'stopped' }, { message: 'The render was stopped before it began.', why: 'stopped' }],
      [{ state: 'error', error: 'The engine ended.' }, { message: 'The engine ended.' }]
    ] as const) {
      a.app.jobs.start = async (into) => {
        await begin(into)
        await until(() => !a.app.jobs.running)
        a.app.store.update({ job: { ...a.state().job!, ...end } })
      }
      expect(await a.command('start')).toEqual({ ok: false, ...answer })
    }
    a.app.jobs.start = begin
  })

  it('that waits behind another command can be stopped too', async () => {
    const a = await opened({ how: { models: HERE, slow: 100 } })
    const open = a.command('open', { path: clip(a.root, 'other.mp4') })
    const start = a.command('start')
    expect((await a.command('stop')).ok).toBe(true)
    expect((await open).ok).toBe(true)
    expect(await start).toMatchObject({ ok: false, why: 'stopped' })
    expect(a.state().job).toBeNull()
  })

  it('says for whom else the reason counts', async () => {
    const a = await opened()
    expect((await a.command('start')).why).toBe('mode')
    const b = await startApp({ bare: true })
    expect((await b.command('open', { path: clip(b.root) })).why).toBe('app')
    const c = await opened({ how: { models: HERE } })
    expect((await c.command('start', { out: join(put(join(c.root, 'a file')), 'x') })).why).toBe('app')
    expect((await c.command('open', { path: clip(c.root, 'broken.mp4') })).why).toBeUndefined()
  })
})

describe('only', () => {
  it('holds a command to the file that was opened for it', async () => {
    const a = await startApp()
    const { turn } = (await a.command('open', { path: clip(a.root) })).value
    a.toWindow.length = 0
    expect((await a.command('set', { size: '2k' }, { open: turn })).ok).toBe(true)
    expect(a.toWindow).toEqual([{ cmd: 'set', args: { size: '2k' }, only: { open: turn } }])
    // The same file once more is another opening: its setup can be another one.
    const next = (await a.command('open', { path: clip(a.root) })).value.turn
    expect(next).not.toBe(turn)
    a.toWindow.length = 0
    for (const cmd of ['set', 'skin', 'start', 'faces', 'close']) expect(await a.command(cmd, {}, { open: turn }), cmd).toMatchObject({ ok: false, why: 'app' })
    expect([a.toWindow, a.state().source?.turn, a.state().job]).toEqual([[], next, null])
    // The person was quicker than the window.
    a.window.does = async () => (await a.call('openDropped', clip(a.root, 'other.mp4')), { ok: false, message: 'Something broke.' })
    expect(await a.command('set', { size: '2k' }, { open: next })).toMatchObject({ ok: false, why: 'app' })
    for (const wrong of [5, { open: '1' }, { stops: 0.5 }, null]) expect((await a.command('show', {}, wrong)).message).toMatch(/whole numbers/)
  })

  it('ends with a stop, also with one that found nothing to stop', async () => {
    const a = await startApp({ how: { hold: true } })
    const { stops } = (await a.command('status')).value as StatusView
    expect((await a.command('stop')).message).toBe('No render is running.')
    expect(await a.command('open', { path: clip(a.root) }, { stops })).toMatchObject({ ok: false, why: 'stopped' })
    expect(a.state().source).toBeNull()
    const mine = a.command('open', { path: clip(a.root) }, { stops: stops + 1 })
    await until(() => a.state().source?.looking)
    expect((await a.command('stop')).ok).toBe(true)
    release(a)
    expect(await mine).toMatchObject({ ok: false, why: 'stopped' })
    expect((await a.command('stop')).ok).toBe(false)
  })
})

describe('results', () => {
  it('say which files are gone', async () => {
    const a = await opened({ how: { models: HERE } })
    await a.command('start')
    await until(() => a.state().job?.state === 'done')
    const [file] = (await a.command('results')).value.results[0].files
    expect((await a.command('results')).value.results[0]).toMatchObject({ exists: true, gone: [] })
    rmSync(file)
    expect((await a.command('results')).value.results[0]).toMatchObject({ exists: false, files: [file], gone: [file] })
  })
})

describe('save-project', () => {
  it('writes over nothing that it was not told to', async () => {
    const a = await opened()
    await a.call('saveProject', { ...a.state().source!.project, boxes: [box] })
    const path = join(a.root, 'kept', 'Anna.rulzupscale')
    expect((await a.command('save-project', { path })).value).toMatchObject({ path, photos: 0, noted: [], missing: [] })
    expect(JSON.parse(readFileSync(path, 'utf8')).project.boxes).toHaveLength(1)
    put(path, 'mine')
    expect((await a.command('save-project', { path })).message).toBe('Anna.rulzupscale is there already. Choose another name, or allow it to be replaced.')
    expect(readFileSync(path, 'utf8')).toBe('mine')
    expect((await a.command('save-project', { path, replace: true })).ok).toBe(true)
    // Never over a video, whatever was allowed.
    for (const ok of [true, false]) expect((await a.command('save-project', { path: clip(a.root), replace: true })).ok).toBe(ok)
    expect([readFileSync(clip(a.root), 'utf8'), existsSync(`${clip(a.root)}.rulzupscale`)]).toEqual(['video', true])
    expect((await a.command('save-project', { path: join(dirname(path), 'a:b.rulzupscale') })).message).toMatch(/is not a name for a file/)
    expect(asked(a)).toEqual([])
  })

  it('says which photos are not in the file', async () => {
    const a = await opened()
    const photo = (await a.call('dropPhoto', put(join(a.root, 'own', 'ana.png'), PNG))).value as Photo
    await a.call('saveProject', { ...a.state().source!.project, boxes: [{ ...box, photo }] })
    const path = join(a.root, 'kept', 'Anna.rulzupscale')
    expect((await a.command('save-project', { path })).value.said).toMatch(/Share it only with people who may see the photos\.$/)
    rmSync(join(a.root, 'data', 'photos', photo.id))
    expect((await a.command('save-project', { path, replace: true })).value).toMatchObject({ photos: 0, missing: ['ana.png'], said: expect.stringMatching(/It was saved without ana\.png, because the app does not have this photo any more\.$/) })
  })
})

describe('release', () => {
  it('gives the graphics memory back after a render, and is refused while one runs', async () => {
    const a = await opened({ how: { models: HERE } })
    expect((await a.command('start')).ok).toBe(true)
    await until(() => a.state().job?.state === 'done')
    expect(a.state().engine.held).toBe(true)
    expect((await a.command('release')).value.said).toBe('The models are out of the memory.')
    expect(a.state().engine.held).toBe(false)
    const b = await opened({ how: { models: HERE, job: 'hang' } })
    expect((await b.command('start')).ok).toBe(true)
    expect((await b.command('release')).message).toMatch(/^A render is running/)
    expect((await b.command('stop')).ok).toBe(true)
  })

  it('has nothing to do when the engine does not run', async () => {
    const a = await startApp()
    expect((await a.command('release')).ok).toBe(true)
    expect(a.app.host.running).toBe(false)
  })
})

describe('quit', () => {
  it('does not wait for a window that crashed', async () => {
    const a = await opened()
    a.app.commands.windowLeft()
    expect((await a.command('quit')).value.said).toBe('The app is closing.')
    expect(a.toWindow).toEqual([])
  })

  it('answers first, then closes the app, also when the window does not answer', async () => {
    const a = await opened()
    a.window.does = null
    expect((await a.command('quit')).value.said).toBe('The app is closing.')
    expect(a.used.some(([what]) => what === 'quit')).toBe(false)
    await until(() => a.used.some(([what]) => what === 'quit'))
  })

  it('lets nothing begin after it was accepted, but takes what the window still saves', async () => {
    const a = await opened({ how: { models: HERE } })
    expect((await a.command('quit')).ok).toBe(true)
    for (const mine of [a.command('start'), a.call('start'), a.call('install'), a.command('open', { path: clip(a.root) })]) expect((await mine).message).toBe('The app is closing.')
    expect([a.app.busy, a.state().job]).toEqual([null, null])
    expect((await a.call('saveProject', { ...a.state().source!.project, boxes: [box] })).ok).toBe(true)
    await a.app.shutdown()
    expect(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).toContain('"Face"')
  })

  it('is refused from the moment Install is pressed', async () => {
    const a = await startApp({ bare: true })
    const mine = a.call('install')
    expect((await a.command('quit')).message).toMatch(/being installed/)
    await mine
    await a.call('cancelInstall')
  })
})
