import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, truncateSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { MAX_BOXES } from '@shared/geometry'
import { NO_SKIN, NO_TAOMATE, type Photo, type Project, type SourceInfo } from '@shared/types'
import { startCommand } from '../../src/main/jobs'
import { MediaFiles } from '../../src/main/media'
import { Photos } from '../../src/main/photos'
import { cleanProject, Projects } from '../../src/main/projects'
import { put, tempFolder } from './helpers'

const info = (change: Partial<SourceInfo> = {}): SourceInfo => ({
  path: '/a.mp4', name: 'a.mp4', kind: 'video', width: 1280, height: 720, frames: 240, fps: 24, start: 0, seconds: 10, counted: true, audio: true, hdr: false, playable: true, bytes: 5, stamp: 'a.mp4|5|1', ...change
})
const clock = { frames: 240, fps: 24, start: 0, counted: true }
const none = async (): Promise<null> => null
const box = { id: 'b1', name: 'Face', text: 'a face', photo: null, size: 0.2, trust: 1, moves: true, keys: { '0': [640, 200], '96': [700, 210] } }
const PNG = Buffer.from('89504e470d0a1a0a00', 'hex')

describe('a project from the window', () => {
  it('stays as it is when it is fine', async () => {
    const project = { stamp: 'a.mp4|5|1', clock, mode: 'objects', speed: 'full', size: '2k', how: 'apart', faithful: false, cuts: [0, 120], skipped: [120], boxes: [box], taomate: NO_TAOMATE, skin: NO_SKIN }
    expect(await cleanProject(project, info(), none)).toEqual(project)
  })

  it('is read in a moment, however long its lists are, and no box has endless places', async () => {
    const cuts = Array.from({ length: 100_000 }, (_, i) => i * 20)
    const keys = Object.fromEntries(Array.from({ length: 6000 }, (_, i) => [String(i), [640, 200]]))
    const boxes = Array.from({ length: 60 }, (_, i) => ({ ...box, id: `b${i}`, keys }))
    const long = info({ frames: 2_000_000, seconds: 80_000 })
    const began = Date.now()
    const read = await cleanProject({ clock: { ...clock, frames: 2_000_000, fps: 25 }, cuts, skipped: cuts, boxes }, long, none)
    expect(Date.now() - began).toBeLessThan(5000) // one search through all cuts per cut took minutes
    expect(read.skipped.length).toBeGreaterThan(90_000)
    expect(Object.keys(read.boxes[0]!.keys)).toHaveLength(4800) // 5000 at 25 frames a second, now at 24
    expect(read.boxes).toHaveLength(40)
  })

  it('loses what the source does not have', async () => {
    const wild = {
      stamp: 'another',
      mode: 'magic',
      speed: 1,
      faithful: 'no',
      cuts: [500, 120, 0, 125, 239, 'x', Number.NaN],
      skipped: [120, 125, 120],
      boxes: [
        { ...box, size: 9, trust: 0, keys: { '0': [-50, 9999], '240': [1, 1], '1e2': [1, 1], '-1': [1, 1], '7': ['a', 2] }, extra: 'x', name: 'n'.repeat(500) },
        { ...box, name: 'the same id' },
        { ...box, id: 'b2', keys: {} },
        { ...box, id: '../b3' },
        null
      ]
    }
    const clean = await cleanProject(wild, info(), none)
    expect(clean).toMatchObject({ stamp: 'a.mp4|5|1', mode: 'upscale', speed: 'fast', size: 'fullhd', how: 'one', faithful: true, cuts: [0, 120], skipped: [120] })
    expect(clean.boxes).toEqual([{ ...box, name: 'n'.repeat(80), size: 1, trust: 0.4, keys: { '0': [0, 720] } }])
  })

  it('has one shot and no HDR for a picture', async () => {
    const clean = await cleanProject({ mode: 'hdr', how: 'apart', cuts: null }, info({ kind: 'image', frames: 1 }), none)
    expect(clean).toMatchObject({ mode: 'upscale', how: 'one', cuts: [0] })
  })
})

describe('a project in the words of the engine', () => {
  it('says whether the clip is kept where the model lost it, which HDR never does', async () => {
    const told = async (given: object): Promise<unknown> => startCommand(info(), await cleanProject(given, info(), none), 'out', String).faithful
    expect([await told({}), await told({ faithful: false }), await told({ mode: 'objects' }), await told({ mode: 'hdr' })]).toEqual([true, false, true, false])
  })
})

describe('a project by another clock', () => {
  const quick = { frames: 120, fps: 12, start: 0, counted: false }
  it('is worked out for the clock of the source', async () => {
    const given = { stamp: 'a.mp4|5|1', clock: quick, cuts: [0, 60], skipped: [60], boxes: [{ ...box, keys: { '0': [1, 1], '48': [2, 2], '119': [3, 3], '120': [4, 4] } }] }
    const clean = await cleanProject(given, info(), none)
    expect(clean).toMatchObject({ clock, cuts: [0, 120], skipped: [120] })
    expect(clean.boxes[0]!.keys).toEqual({ '0': [1, 1], '97': [2, 2], '239': [3, 3] })
  })
  it('goes by the source when its own clock makes no sense', async () => {
    for (const bad of [null, 5, {}, { ...quick, fps: 0 }, { ...quick, frames: -1 }, { ...quick, start: 'x' }]) expect((await cleanProject({ clock: bad, cuts: [0, 60] }, info(), none)).cuts).toEqual([0, 60])
  })
  it('gives the clock to a file that was looked at before, and keeps it for the next time too', async () => {
    const path = join(tempFolder(), 'projects.json')
    const projects = new Projects(path)
    await projects.save(await cleanProject({ cuts: [0, 120], boxes: [{ ...box, keys: { '235': [1, 1] } }] }, info(), none))
    const told = info({ frames: 100, fps: 12, seconds: 100 / 12, counted: false })
    const opened = await projects.open(told, none)
    expect(opened).toMatchObject({ info: { frames: 240, fps: 24, seconds: 10, counted: false }, project: { clock, cuts: [0, 120], boxes: [{ keys: { '235': [1, 1] } }] } })
    await projects.save(await cleanProject(opened.project, opened.info, none))
    expect(await new Projects(path).open(told, none)).toEqual(opened)
  })
})

describe('the only shot', () => {
  it('is never left out', async () => {
    expect((await cleanProject({ cuts: [0], skipped: [0] }, info(), none)).skipped).toEqual([])
    expect((await cleanProject({ cuts: [0, 235], skipped: [0] }, info(), none)).skipped).toEqual([])
  })
})

it('holds as many boxes as the window lets someone make', async () => {
  const boxes = Array.from({ length: MAX_BOXES + 5 }, (_v, i) => ({ ...box, id: `b${i}` }))
  expect((await cleanProject({ cuts: [0], boxes }, info(), none)).boxes).toHaveLength(MAX_BOXES)
})

describe('what TaoMate is told', () => {
  const find = async (id: unknown, name: unknown): Promise<Photo | null> => (typeof id === 'string' && id.endsWith('.png') ? { id, name: String(name), url: `photo://${id}` } : null)
  const photo = { id: 't1', photo: { id: 'a.png', name: 'Ana.png' }, text: 'Ana', shot: 120 }
  it('is checked field by field', async () => {
    const photos = [photo, { ...photo }, { ...photo, id: 't2', photo: { id: '../b', name: 'b' } }, { ...photo, id: 't3', shot: -4, text: 5 }, null, ...Array.from({ length: 9 }, (_v, i) => ({ ...photo, id: `u${i}` }))]
    const { taomate } = await cleanProject({ mode: 'taomate', taomate: { photos, text: 'x'.repeat(3000), repaint: 7 } }, info(), find)
    expect(taomate.photos.map((p) => [p.id, p.text, p.shot])).toEqual([['t1', 'Ana', 120], ['t3', '', null], ['u0', 'Ana', 120]])
    expect([taomate.text.length, taomate.repaint]).toEqual([2000, 0.9])
  })
  it('keeps its photos from being tidied away, and no address', async () => {
    const path = join(tempFolder(), 'projects.json')
    const projects = new Projects(path)
    await projects.save(await cleanProject({ taomate: { photos: [photo] } }, info(), find))
    expect(projects.usedPhotos()).toEqual(new Set(['a.png']))
    expect(readFileSync(path, 'utf8')).not.toContain('photo://')
    expect((await new Projects(path).open(info(), find)).project.taomate.photos[0]).toMatchObject({ text: 'Ana', shot: 120, photo: { url: 'photo://a.png' } })
  })
  it('goes to the engine only with TaoMate, without boxes', async () => {
    const given = { boxes: [box], taomate: { photos: [photo], text: 'She sings', repaint: 0.5 } }
    const told = async (mode: string): Promise<Record<string, unknown>> => startCommand(info(), await cleanProject({ ...given, mode }, info(), find), 'out', (id) => `kept/${id}`)
    expect(await told('taomate')).toMatchObject({ mode: 'taomate', faithful: false, boxes: [], taomate: { photos: [{ photo: 'kept/a.png', text: 'Ana', shot: 120 }], text: 'She sings', repaint: 0.5 } })
    expect(await told('upscale')).not.toHaveProperty('taomate')
    expect(await told('skin')).toMatchObject({ mode: 'skin', faithful: false, boxes: [] })
  })
  it('is not for a picture', async () => {
    expect((await cleanProject({ mode: 'taomate' }, info({ kind: 'image', frames: 1 }), find)).mode).toBe('upscale')
  })
})

describe('Real skin', () => {
  const wanted = { on: true, who: 'man-50', sharp: 0.5, strength: 1.2, pores: 0.8, lines: 0.1, freckles: 0, shine: 1.5, seed: 7 }
  it('keeps only settings that make sense', async () => {
    expect((await cleanProject({ skin: wanted }, info(), none)).skin).toEqual(wanted)
    expect((await cleanProject({ skin: { on: 'yes', who: 'someone', strength: 9, sharp: -1, pores: NaN, seed: 1.7e9 } }, info(), none)).skin).toEqual({ ...NO_SKIN, strength: 2, sharp: 0, seed: 9999 })
  })
  it('goes to the engine by itself and after every render but HDR, when it is on', async () => {
    const told = async (mode: string, on = true): Promise<unknown> => startCommand(info(), await cleanProject({ mode, skin: { ...wanted, on } }, info(), none), 'out', String).skin
    const { on: _, ...sent } = wanted
    for (const mode of ['upscale', 'objects', 'taomate', 'skin']) expect(await told(mode)).toEqual(sent)
    expect(await told('hdr')).toBeUndefined()
    expect(await told('upscale', false)).toBeUndefined()
    expect(await told('skin', false)).toEqual(sent)
  })
  it('keeps its settings for the next file, but starts switched off', async () => {
    const path = join(tempFolder(), 'projects.json')
    await new Projects(path).save(await cleanProject({ skin: wanted }, info(), none))
    const again = new Projects(path)
    expect((await again.open(info(), none)).project.skin).toEqual(wanted)
    expect((await again.open(info({ stamp: 'b' }), none)).project.skin).toEqual({ ...wanted, on: false })
  })
})

describe('kept projects', () => {
  it('come back for the same file, and a new file starts with the options used last', async () => {
    const path = join(tempFolder(), 'projects.json')
    const project = await cleanProject({ mode: 'objects', size: '2k', faithful: false, cuts: [0, 120], boxes: [box] }, info(), none)
    await new Projects(path).save(project)
    const again = new Projects(path)
    expect(await again.open(info(), none)).toEqual({ info: info(), project })
    expect((await again.open(info({ stamp: 'b' }), none)).project).toEqual({ stamp: 'b', clock, mode: 'objects', speed: 'fast', size: '2k', how: 'one', faithful: true, cuts: null, skipped: [], boxes: [], taomate: NO_TAOMATE, skin: NO_SKIN })
  })

  it('are the last 200', async () => {
    const path = join(tempFolder(), 'projects.json')
    const projects = new Projects(path)
    const one = await cleanProject({}, info(), none)
    for (let i = 0; i < 205; i++) void projects.save({ ...one, stamp: `s${i}` })
    await projects.save({ ...one, stamp: 's10' })
    const kept = (JSON.parse(readFileSync(path, 'utf8')) as { projects: Project[] }).projects.map((p) => p.stamp)
    expect(kept).toHaveLength(200)
    expect([kept[0], kept.at(-1)]).toEqual(['s5', 's10'])
  })

  it('survive a damaged file', async () => {
    const path = put(join(tempFolder(), 'projects.json'), 'nonsense')
    const projects = new Projects(path)
    expect((await projects.open(info(), none)).project.mode).toBe('upscale')
    expect(projects.usedPhotos()).toBeNull() // nobody knows, so none is deleted
    const locked = join(tempFolder(), 'projects.json')
    mkdirSync(locked) // there, but it cannot be read
    expect(new Projects(locked).usedPhotos()).toBeNull()
    expect(new Projects(join(tempFolder(), 'projects.json')).usedPhotos()).toEqual(new Set())
    expect(existsSync(`${path}.bak`)).toBe(true)
  })
})

describe('photos', () => {
  it('are copied once, keep their name and come back by their id', async () => {
    const root = tempFolder()
    const photos = new Photos(join(root, 'photos'), new MediaFiles())
    const photo = await photos.add(put(join(root, 'Anna.PNG'), PNG))
    expect(photo).toMatchObject({ id: expect.stringMatching(/^[0-9a-f]{64}\.png$/), name: 'Anna.PNG', url: expect.stringMatching(/^upscaler-media:/) })
    await photos.add(put(join(root, 'copy.png'), PNG))
    expect(readdirSync(join(root, 'photos'))).toEqual([photo.id])
    expect(await photos.find(photo.id, 'Anna.PNG')).toEqual(photo)
    for (const id of ['../settings.json', `${'0'.repeat(64)}.png`, 7, null]) expect(await photos.find(id, 'x')).toBeNull()
  })

  it('must be pictures, and not too large', async () => {
    const root = tempFolder()
    const photos = new Photos(join(root, 'photos'), new MediaFiles())
    await expect(photos.add(put(join(root, 'a.gif'), PNG))).rejects.toThrow(/Choose a PNG, JPG, WEBP or BMP/)
    await expect(photos.add(put(join(root, 'a.png'), '<html>'))).rejects.toThrow(/damaged or not a picture/)
    await expect(photos.add(join(root, 'gone.png'))).rejects.toThrow(/not there any more/)
    const large = put(join(root, 'large.png'), PNG)
    truncateSync(large, 40 * 1024 * 1024 + 1)
    await expect(photos.add(large)).rejects.toThrow(/larger than 40 MB/)
    expect(statSync(large).size).toBeGreaterThan(40 * 1024 * 1024)
  })

  it('go when no project uses them', async () => {
    const root = tempFolder()
    const media = new MediaFiles()
    const photos = new Photos(join(root, 'photos'), media)
    const used = await photos.add(put(join(root, 'a.png'), PNG))
    await photos.add(put(join(root, 'b.png'), Buffer.concat([PNG, PNG])))
    const projects = new Projects(join(root, 'projects.json'))
    await projects.save(await cleanProject({ boxes: [{ ...box, photo: { id: used.id, name: 'a.png' } }] }, info(), (id, name) => photos.find(id, name)))
    expect(readFileSync(join(root, 'projects.json'), 'utf8')).not.toContain('upscaler-media')
    await photos.tidy(projects.usedPhotos())
    expect(readdirSync(join(root, 'photos'))).toEqual([used.id])
  })
})
