// Saving and opening project files through the whole app.
import { existsSync, mkdirSync, promises as fs, readdirSync, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { OpenSource, Photo, Project } from '@shared/types'
import { clip, put, release, startApp, type TestApp, until } from './helpers'

afterEach(() => vi.restoreAllMocks())

const PNG = Buffer.from('89504e470d0a1a0a0000000049454e44ae426082', 'hex')
const source = (a: TestApp): OpenSource => a.state().source!
const settled = (a: TestApp): Promise<unknown> => (release(a), until(() => !source(a).looking && source(a).preview !== 'making'))
const asked = (a: TestApp): unknown[] => a.used.filter(([what]) => what === 'confirm').map(([, text]) => text)
const box = { id: 'b1', name: 'Face', text: '', photo: null as Photo | null, size: 0.2, trust: 1, moves: true, keys: { '0': [640, 360], '100': [320, 180] } }
const saved = (a: TestApp): Record<string, any>[] => JSON.parse(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).projects

async function opened(a: TestApp, path = clip(a.root)): Promise<void> {
  expect(await a.call('openDropped', path)).toEqual({ ok: true, value: null })
  await settled(a)
}

/** The project of clip.mp4 with a box and a photo, saved in `folder`. */
async function savedFile(a: TestApp, folder = join(a.root, 'clips')): Promise<string> {
  await opened(a)
  const photo = (await a.call('dropPhoto', put(join(a.root, 'Anna.png'), PNG))).value as Photo
  await a.call('saveProject', { ...source(a).project, mode: 'objects', size: '2k', boxes: [{ ...box, photo }] })
  mkdirSync(folder, { recursive: true })
  a.answers.save = () => join(folder, 'Anna.rulzupscale')
  expect((await a.call('saveProjectFile')).value).toEqual({ name: 'Anna.rulzupscale', photos: 1, noted: [] })
  return join(folder, 'Anna.rulzupscale')
}

/** Another PC: nothing is known there but the files in `clips`. */
async function elsewhere(a: TestApp, how: Record<string, unknown> = {}): Promise<TestApp> {
  const b = await startApp({ how })
  renameSync(join(a.root, 'clips'), join(b.root, 'clips'))
  return b
}

describe('saving a project as a file', () => {
  it('starts beside the video with its name, and the video stays as it is', async () => {
    const a = await startApp()
    expect((await a.call('saveProjectFile')).message).toMatch(/Open one first/)
    await opened(a)
    expect(await a.call('saveProjectFile')).toEqual({ ok: true, value: null })
    expect(a.used).toContainEqual(['saveFile', join(a.root, 'clips', 'clip.rulzupscale')])
    // A dialog can give back the video's own name.
    a.answers.save = () => join(a.root, 'clips', 'clip.mp4')
    expect((await a.call('saveProjectFile')).value).toMatchObject({ name: 'clip.mp4.rulzupscale' })
    expect(readFileSync(clip(a.root), 'utf8')).toBe('video')
    expect((await a.call('saveProjectFile')).message).toBe('clip.mp4.rulzupscale is there already. Choose another name.')
    a.answers.save = () => join(a.root, 'clip.rulzupscale', 'x', 'a.rulzupscale')
    put(join(a.root, 'clip.rulzupscale'))
    expect((await a.call('saveProjectFile')).message).toMatch(/^The file could not be saved: /)
  })

  it('is not done without a photo that cannot be read, and waits a moment for a program that holds it', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    const before = readFileSync(file, 'utf8')
    const read = fs.readFile.bind(fs) as (...all: unknown[]) => Promise<Buffer>
    let codes: string[] = []
    vi.spyOn(fs, 'readFile').mockImplementation((async (path: unknown, ...more: unknown[]) => {
      const code = String(path).includes('photos') && codes.shift()
      if (code) throw Object.assign(new Error(code), { code })
      return read(path, ...more)
    }) as never)
    codes = ['EIO']
    expect((await a.call('saveProjectFile')).message).toBe('The photo Anna.png could not be read: EIO. The file was not saved.')
    expect(readFileSync(file, 'utf8')).toBe(before)
    codes = ['EBUSY', 'EACCES']
    expect((await a.call('saveProjectFile')).value).toMatchObject({ photos: 1 })
    expect([codes, a.state().notice]).toEqual([[], null])
  })

  it('goes on without a photo that is gone, and says so', async () => {
    const a = await startApp()
    await savedFile(a)
    rmSync(join(a.root, 'data', 'photos'), { recursive: true })
    expect((await a.call('saveProjectFile')).value).toEqual({ name: 'Anna.rulzupscale', photos: 0, noted: [] })
    expect(a.state().notice).toMatchObject({ tone: 'error', text: "The file was saved without Anna.png: this photo is not in the app's folder any more. Add it again, then save once more." })
  })

  it('waits for the cuts', async () => {
    const a = await startApp({ how: { hold: true } })
    await a.call('openDropped', clip(a.root))
    expect((await a.call('saveProjectFile')).message).toMatch(/cuts are still being looked for/)
    expect(a.used.some(([what]) => what === 'saveFile')).toBe(false)
    await settled(a)
  })
})

describe('opening a project file', () => {
  it('finds the video beside it on another PC, with its photo, and starts nothing', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a)
    const before = JSON.stringify([b.state().settings, b.state().engine.models])
    expect((await b.call('openDropped', join(b.root, 'clips', 'Anna.rulzupscale'))).ok).toBe(true)
    expect(source(b)).toMatchObject({ info: { path: join(b.root, 'clips', 'clip.mp4') }, looking: false, project: { mode: 'objects', size: '2k', cuts: [0, 120], boxes: [{ name: 'Face', keys: box.keys, photo: { name: 'Anna.png', url: expect.stringMatching(/^upscaler-media:/) } }] } })
    expect(source(b).opened).toEqual({ revision: source(b).revision, before: null })
    expect([asked(b), b.state().job, b.state().notice, b.state().opening]).toEqual([[], null, null, null])
    expect(JSON.stringify([b.state().settings, b.state().engine.models])).toBe(before)

    // The photo is still there after the clean-up of the next start.
    await b.app.shutdown()
    const again = await startApp({ root: b.root })
    await opened(again)
    expect(source(again).project.boxes[0].photo?.name).toBe('Anna.png')
  })

  it('finds it where it was the last time, also after the setup was saved again', async () => {
    const a = await startApp()
    const file = await savedFile(a, join(a.root, 'projects'))
    await a.call('saveProject', { ...source(a).project, boxes: [] })
    await a.call('findCuts')
    await settled(a)
    expect(saved(a)[0].path).toBe(clip(a.root))
    expect(JSON.stringify(a.state())).not.toContain('"path":null')
    await a.call('closeSource')
    expect((await a.call('openDropped', file)).ok).toBe(true)
    expect(source(a).project.boxes).toHaveLength(1)
    expect(asked(a)).toEqual([])
    // It was moved, and opened there once.
    const moved = join(a.root, 'moved', 'clip.mp4')
    mkdirSync(dirname(moved))
    renameSync(clip(a.root), moved)
    await opened(a, moved)
    await a.call('closeSource')
    a.answers.confirm = [true]
    expect((await a.call('openDropped', file)).ok).toBe(true)
    expect(source(a).info.path).toBe(moved)
  })

  it('asks for a video that is not there, and can be cancelled both times', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a)
    const file = join(b.root, 'Anna.rulzupscale')
    renameSync(join(b.root, 'clips', 'Anna.rulzupscale'), file)
    const open = (): Promise<unknown> => b.call('openDropped', file)
    expect(await open()).toEqual({ ok: true, value: null })
    b.answers.confirm = [true]
    expect(await open()).toEqual({ ok: true, value: null })
    expect([b.state().source, b.state().opening, asked(b)]).toEqual([null, null, Array(2).fill('The video clip.mp4 is not beside the project.')])
    b.answers.confirm = [true]
    b.answers.file = join(b.root, 'clips', 'clip.mp4')
    await open()
    expect(source(b).project.boxes).toHaveLength(1)
  })

  it('never looks for a name that leads somewhere else', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    const b = await elsewhere(a)
    const text = readFileSync(join(b.root, 'clips', 'Anna.rulzupscale'), 'utf8')
    put(join(b.root, 'secret.mp4'), 'video')
    mkdirSync(join(b.root, 'clips', 'deep'))
    for (const name of ['../secret.mp4', '..\\secret.mp4', join(b.root, 'secret.mp4'), '\\\\server\\share\\a.mp4', 'clip.mp4:x', 'con.mp4', 'Anna.rulzupscale', 'clips', '']) {
      const v = JSON.parse(text)
      await b.call('openDropped', put(join(b.root, 'clips', 'deep', 'x.rulzupscale'), JSON.stringify({ ...v, source: { ...v.source, name, stamp: 'x', path: join(b.root, 'secret.mp4') } })))
      expect([name, b.state().source, asked(b).at(-1)]).toEqual([name, null, 'The video of this project was not found.'])
    }
    expect(file).toContain(a.root)
  })

  it.skipIf(process.platform === 'win32')('does not follow a link beside it', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a)
    renameSync(join(b.root, 'clips', 'clip.mp4'), join(b.root, 'secret.mp4'))
    symlinkSync(join(b.root, 'secret.mp4'), join(b.root, 'clips', 'clip.mp4'))
    await b.call('openDropped', join(b.root, 'clips', 'Anna.rulzupscale'))
    expect([b.state().source, asked(b)]).toEqual([null, ['The video clip.mp4 is not beside the project.']])
  })

  it('asks before it uses another file of the same shape, and moves the boxes to its size', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a, { told: { width: 640, height: 360 } })
    const file = join(b.root, 'clips', 'Anna.rulzupscale')
    put(join(b.root, 'clips', 'clip.mp4'), 'another video')
    await b.call('openDropped', file)
    expect(b.state().source).toBeNull()
    b.answers.confirm = [true]
    await b.call('openDropped', file)
    expect(asked(b)[1]).toBe('clip.mp4 is not the same file as in the project, but it has the same shape and length. Use it?')
    expect(source(b).project.boxes[0].keys).toEqual({ '0': [320, 180], '100': [160, 90] })
  })

  it('says what does not fit and asks for the right video', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a, { told: { width: 640, height: 480 } })
    put(join(b.root, 'clips', 'clip.mp4'), 'another video')
    await b.call('openDropped', join(b.root, 'clips', 'Anna.rulzupscale'))
    expect([b.state().source, asked(b)]).toEqual([null, ['This project was made for a video of 1280 x 720 and 10 seconds. clip.mp4 has 640 x 480 and 10 seconds, so the boxes would not fit.']])
  })

  it('asks once before it takes the place of work, and keeps that for Undo', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    const mine = { ...source(a).project, mode: 'upscale', skipped: [120], boxes: [{ ...box, name: 'Mine' }] }
    await a.call('saveProject', mine)
    const { revision } = source(a)
    await a.call('openDropped', file)
    expect(asked(a)).toEqual(['This video already has a setup with 1 box and 1 shot left out. Replace it?'])
    expect(source(a)).toMatchObject({ revision, project: { boxes: [{ name: 'Mine' }] } })
    a.answers.confirm = [true]
    await a.call('openDropped', file)
    expect(source(a)).toMatchObject({ project: { mode: 'objects', skipped: [], boxes: [{ name: 'Face' }] }, opened: { revision: revision + 1, before: { skipped: [120], boxes: [{ name: 'Mine' }] } } })
    expect(a.state().notice).toMatchObject({ tone: 'info', text: 'The project was opened. Undo brings back what was here before.' })
    expect(saved(a).map((p) => p.boxes[0].name)).toEqual(['Face'])
  })

  it('asks nothing when the same project is opened again, but does when a photo in it is another one', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    a.answers.confirm = [true]
    await a.call('openDropped', file)
    const before = asked(a).length
    await a.call('openDropped', file)
    await opened(a, clip(a.root, 'other.mp4'))
    await a.call('openDropped', file)
    expect([asked(a).length, source(a).info.name, source(a).project.boxes.length]).toEqual([before, 'clip.mp4', 1])

    const v = JSON.parse(readFileSync(file, 'utf8'))
    const [key] = Object.keys(v.photos)
    v.photos[key].data = Buffer.concat([Buffer.from(v.photos[key].data, 'base64'), Buffer.from('more')]).toString('base64')
    put(file, JSON.stringify(v))
    await a.call('openDropped', file)
    expect(asked(a).length).toBe(before + 1)
  })

  it('asks when only the mode, size and so on were changed since then, and keeps them for Undo', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    await a.call('openDropped', file)
    expect(asked(a)).toEqual([])
    for (const change of [{ mode: 'upscale' }, { size: 'fullhd' }, { speed: 'full' }, { how: 'apart' }, { faithful: false }]) {
      await a.call('saveProject', { ...source(a).project, ...change })
      const before = asked(a).length
      await a.call('openDropped', file)
      expect([asked(a).length, source(a).project]).toEqual([before + 1, expect.objectContaining(change)])
      const refused = await a.command('open', { path: file })
      expect(refused.message).toMatch(/Allow that with replace/)
      expect((await a.command('open', { path: file, replace: true })).ok).toBe(true)
      expect(source(a)).toMatchObject({ project: { mode: 'objects', size: '2k', speed: 'fast', how: 'one', faithful: true }, opened: { before: change } })
      expect(a.state().notice?.text).toMatch(/Undo brings back/)
      expect(asked(a)).toHaveLength(before + 1)
    }
  })

  it('asks about words, Real skin and changed cuts too, but not about cuts the app found itself', async () => {
    const a = await startApp()
    await opened(a)
    const plain = source(a).project
    a.answers.save = (start) => start
    const file = join(a.root, 'clips', 'clip.rulzupscale')
    const save = async (change: Partial<Project>): Promise<void> => {
      expect((await a.call('saveProject', { ...plain, ...change })).ok).toBe(true)
      // What counts is also known when the video is not open any more.
      await opened(a, clip(a.root, 'other.mp4'))
    }
    await a.call('saveProjectFile')
    await save({ cuts: [0, 60, 90, 150] })
    await a.call('openDropped', file)
    await save({ taomate: { ...plain.taomate, text: 'She sings' } })
    await a.call('openDropped', file)
    await save({ skin: { ...plain.skin, on: true }, skipped: [120] })
    await a.call('openDropped', file)
    expect(asked(a)).toEqual(['changed cuts', 'words for TaoMate', '1 shot left out and Real skin'].map((what) => `This video already has a setup with ${what}. Replace it?`))
    expect(a.state().notice).toBeNull()

    // Nothing to ask about, and still not the same as before.
    await save({ skin: { ...plain.skin, pores: 1.7 } })
    await a.call('openDropped', file)
    expect([asked(a).length, a.state().notice?.text]).toEqual([3, 'The project was opened. Undo brings back what was here before.'])
    expect(source(a).opened!.before!.skin.pores).toBe(1.7)
    const first = a.state().notice
    await a.call('openDropped', file)
    expect([source(a).project.skin.pores, a.state().notice]).toEqual([1, first])

    const v = JSON.parse(readFileSync(file, 'utf8'))
    put(file, JSON.stringify({ ...v, project: { ...v.project, cuts: [0, 50] } }))
    await a.call('openDropped', file)
    expect([asked(a).length, source(a).project.cuts]).toEqual([3, [0, 50]])
  })

  it('goes on to the next video, or to the question, when one cannot be read', async () => {
    const a = await startApp()
    const file = await savedFile(a, join(a.root, 'projects'))
    await a.call('saveProject', { ...source(a).project, boxes: [] })
    const v = JSON.parse(readFileSync(file, 'utf8'))
    const broken = put(join(a.root, 'projects', 'broken.mp4'), 'video')
    put(file, JSON.stringify({ ...v, source: { ...v.source, name: 'broken.mp4' } }))
    expect((await a.call('openDropped', file)).ok).toBe(true)
    expect([source(a).info.name, source(a).project.boxes.length, asked(a)]).toEqual(['clip.mp4', 1, []])

    const b = await startApp()
    renameSync(join(a.root, 'projects'), join(b.root, 'projects'))
    const there = join(b.root, 'projects', 'Anna.rulzupscale')
    b.answers.confirm = [true, true]
    b.answers.file = join(b.root, 'projects', 'broken.mp4')
    expect(await b.call('openDropped', there)).toEqual({ ok: true, value: null })
    expect([asked(b), existsSync(broken)]).toEqual([Array(3).fill('Could not open broken.mp4.'), false])

    // Another video would not help here.
    const c = await startApp({ bare: true })
    renameSync(join(b.root, 'projects'), join(c.root, 'projects'))
    expect((await c.call('openDropped', join(c.root, 'projects', 'Anna.rulzupscale'))).message).toMatch(/engine is not set up/)
    expect(asked(c)).toEqual([])
  })

  it('looks for the cuts again when there are thousands that the video has no room for, which could freeze the window', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a, { known: false, hold: true })
    const there = join(b.root, 'clips', 'Anna.rulzupscale')
    const v = JSON.parse(readFileSync(there, 'utf8'))
    v.project.clock = { frames: 1_700_000, fps: 1000, start: 0, counted: true }
    v.project.cuts = Array.from({ length: 99_999 }, (_v, i) => i * 17)
    writeFileSync(there, JSON.stringify(v))
    await b.call('openDropped', there)
    expect(source(b)).toMatchObject({ looking: true, project: { cuts: null } })
    expect(b.state().notice?.text).toBe('The cuts in this project do not fit the length of the video, so the app looks for them again.')
    await settled(b)
    expect(source(b).project.cuts).toEqual([0, 120])
  })

  it('believes the project when the file itself names a wrong length, as recordings of a browser do', async () => {
    const a = await startApp()
    await savedFile(a)
    const b = await elsewhere(a, { known: false, hold: true })
    const there = join(b.root, 'clips', 'Anna.rulzupscale')
    const v = JSON.parse(readFileSync(there, 'utf8'))
    Object.assign(v.project, { clock: { frames: 480, fps: 24, start: 0, counted: true }, cuts: [0, 300] })
    writeFileSync(there, JSON.stringify(v))
    await b.call('openDropped', there)
    expect(source(b)).toMatchObject({ info: { frames: 480 }, project: { cuts: [0, 300] } })
  })

  it('opens the video with the own setup when that is to be kept', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    await a.call('saveProject', { ...source(a).project, boxes: [{ ...box, name: 'Mine' }] })
    await opened(a, clip(a.root, 'other.mp4'))
    await a.call('openDropped', file)
    expect(source(a)).toMatchObject({ info: { name: 'clip.mp4' }, project: { boxes: [{ name: 'Mine' }] }, opened: null })
  })

  it('keeps every place when the first look at the video tells another speed', async () => {
    const a = await startApp()
    await opened(a)
    const keys = Object.fromEntries(Array.from({ length: 64 }, (_v, i) => [i, [i, i]]))
    await a.call('saveProject', { ...source(a).project, boxes: [{ ...box, keys }] })
    a.answers.save = (start) => start
    await a.call('saveProjectFile')
    const b = await elsewhere(a, { known: false, hold: true, told: { fps: 20, frames: 200 }, counted: 240, clock: { fps: 24 } })
    await b.call('openDropped', join(b.root, 'clips', 'clip.rulzupscale'))
    expect(source(b)).toMatchObject({ looking: true, info: { fps: 24, frames: 240, counted: false } })
    await settled(b)
    expect(source(b).project.boxes[0].keys).toEqual(keys)
    // The look for the cuts raised the revision; what was opened still counts for the earlier one.
    expect(source(b).opened!.revision).toBeLessThan(source(b).revision)
  })

  it('refuses a file that is no project, is too large or is gone, and keeps what was open', async () => {
    const a = await startApp()
    await opened(a)
    const at = (name: string, content: string | Buffer): Promise<{ message: string }> => a.call('openDropped', put(join(a.root, name), content))
    expect((await at('a.rulzupscale', 'hello')).message).toMatch(/^This is not a project/)
    expect((await at('b.rulzupscale', Buffer.alloc(100 * 1024 * 1024 + 1))).message).toBe('b.rulzupscale is larger than 100 MB, so it is not a project of this app.')
    rmSync(join(a.root, 'b.rulzupscale'))
    expect((await a.call('openDropped', join(a.root, 'b.rulzupscale'))).message).toMatch(/not there any more/)
    mkdirSync(join(a.root, 'c.rulzupscale'))
    expect((await a.call('openDropped', join(a.root, 'c.rulzupscale'))).ok).toBe(false)
    expect([source(a).info.name, a.state().opening]).toEqual(['clip.mp4', null])
  })

  it('says what was left out, and writes photos only under names it makes itself', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    const b = await elsewhere(a)
    const there = join(b.root, 'clips', 'Anna.rulzupscale')
    const v = JSON.parse(readFileSync(there, 'utf8'))
    v.project.boxes.push({ ...v.project.boxes[0], keys: {} }, { ...v.project.boxes[0], photo: '2' })
    v.photos['2'] = { name: '../../evil.png', type: 'png', data: Buffer.from('<html>').toString('base64'), id: '../../evil.png' }
    writeFileSync(there, JSON.stringify(v))
    await b.call('openDropped', there)
    expect(source(b).project.boxes.map((one) => one.photo?.name)).toEqual(['Anna.png', undefined])
    expect(b.state().notice?.text).toBe('1 box and 1 photo in this project could not be used and were left out.')
    expect(readdirSync(join(b.root, 'data', 'photos'))).toEqual([expect.stringMatching(/^[0-9a-f]{64}\.png$/)])
    expect(existsSync(file)).toBe(false)
  })

  it('belongs to the newest file when another one is opened while a question waits', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    await a.call('saveProject', { ...source(a).project, boxes: [{ ...box, name: 'Mine' }] })
    let answer: (yes: boolean) => void = () => undefined
    const b = await startApp({ root: a.root, deps: { system: { ...fakeSystem, confirm: () => new Promise((done) => (answer = done)) } } })
    const first = b.call('openDropped', file)
    await until(() => b.state().opening === 'Anna.rulzupscale' && answer.length === 1)
    expect((await b.call('openDropped', file)).message).toMatch(/Answer the open question first/)
    await opened(b, clip(a.root, 'other.mp4'))
    answer(true)
    expect((await first).ok).toBe(true)
    expect(source(b).info.name).toBe('other.mp4')
  })
})

const fakeSystem = { pickFile: async () => null, pickFolder: async () => null, saveFile: async () => null, openPath: async () => '', showInFolder: () => undefined, trashItem: async () => undefined, openLink: async () => undefined, keepAwake: () => undefined }

describe('a double click on a project', () => {
  it('opens it, or says in the window why not', async () => {
    const a = await startApp()
    const file = await savedFile(a)
    const b = await elsewhere(a)
    await b.app.openGiven(file)
    expect(b.sent.at(-1)?.notice).toMatchObject({ tone: 'error', text: expect.stringMatching(/not there any more/) })
    await b.app.openGiven(join(b.root, 'clips', 'Anna.rulzupscale'))
    expect(b.sent.at(-1)?.source?.project.boxes).toHaveLength(1)
  })
})

describe('the clean-up of photos at the start', () => {
  it('leaves a photo alone that comes while it runs', async () => {
    const a = await startApp()
    const path = put(join(a.root, 'Anna.png'), PNG)
    await a.call('dropPhoto', path)
    await a.app.shutdown()
    // `begin` cleans up; the window is open meanwhile.
    const { Photos } = await import('../../src/main/photos')
    const photos = new Photos(join(a.root, 'data', 'photos'), a.app.media)
    void photos.tidy(new Set())
    const photo = await photos.add(path)
    await new Promise((done) => setTimeout(done, 30))
    expect(await photos.find(photo.id, 'Anna.png')).toEqual(photo)
  })
})
