import { describe, expect, it } from 'vitest'
import { NO_TAOMATE, type Photo, type Project, type SourceInfo } from '@shared/types'
import { composeProject, fits, isPlainName, lostIn, parseProject, placed, type FilePhoto } from '../../src/main/projectFile'
import { cleanProject } from '../../src/main/projects'

const info = (change: Partial<SourceInfo> = {}): SourceInfo => ({
  path: '/home/ana/films/a.mp4', name: 'a.mp4', kind: 'video', width: 1920, height: 800, frames: 240, fps: 24, start: 0, seconds: 10, counted: true, audio: true, hdr: false, playable: true, bytes: 5, stamp: 'a.mp4|5|1', ...change
})
const PNG = Buffer.from('89504e470d0a1a0a0000000049454e44ae426082', 'hex')
const id = `${'a'.repeat(64)}.png`
const photo: Photo = { id, name: 'ana.png', url: 'upscaler-media://file/1' }
const box = { id: 'mine', name: 'Ana', text: 'a woman', photo, size: 0.2, trust: 0.8, moves: true, keys: { '0': [1800, 700], '96': [700, 210] } as Record<string, [number, number]> }
const find = async (given: unknown, name: unknown): Promise<Photo | null> => (given === id ? { ...photo, name: String(name) } : null)
const full = (): Promise<Project> =>
  cleanProject({ cuts: [0, 120], skipped: [120], mode: 'taomate', size: '2k', boxes: [box, { ...box, id: 'two', photo: null }], taomate: { ...NO_TAOMATE, photos: [{ id: 'x', photo, text: 'Ana', shot: 120 }] } }, info(), find)
const compose = async (project: Project, read = async (): Promise<Buffer | null> => PNG) => composeProject('0.4.0', info(), project, read)
const parse = (v: unknown) => parseProject(Buffer.from(typeof v === 'string' ? v : JSON.stringify(v)))
const good = async (): Promise<Record<string, any>> => JSON.parse((await compose(await full())).text)
/** Opens it as the app does. */
async function open(v: unknown, to = info()): Promise<{ project: Project; kept: FilePhoto[]; lost: string }> {
  const file = parse(v)
  const kept: FilePhoto[] = []
  const project = await cleanProject(await placed(file, to, async (p) => (kept.push(p), photo)), to, find)
  return { project, kept, lost: lostIn(file, project) }
}
const DAMAGED = 'This is not a project of RulZ Video Upscaler, or it is damaged.'

describe('a project file', () => {
  it('brings everything back, with a photo that is used twice in it once', async () => {
    const project = await full()
    const { text, photos, noted } = await compose(project)
    expect([photos, noted]).toEqual([1, []])
    const back = await open(text)
    expect(back.project).toEqual({ ...project, boxes: project.boxes.map((b, i) => ({ ...b, id: `b${i + 1}` })), taomate: { ...project.taomate, photos: [{ ...project.taomate.photos[0], id: 't1' }] } })
    expect(back.kept).toEqual([{ name: 'ana.png', type: 'png', data: PNG }])
    expect(back.lost).toBe('')
  })

  it('tells no folder, no name of a kept photo and no address', async () => {
    const { text } = await compose(await full())
    for (const secret of ['/home', 'films', id, 'upscaler-media', 'mine', '"path"', '"url"']) expect(text, secret).not.toContain(secret)
  })

  it('can be opened again however slow the video is', async () => {
    const slow = info({ frames: 20, fps: 1 / 120, seconds: 2400 })
    const { text } = await composeProject('0.4.0', slow, await cleanProject({ cuts: [0], boxes: [{ ...box, keys: { '3': [5, 5] } }] }, slow, find), async () => PNG)
    expect((await open(text, slow)).project).toMatchObject({ clock: { fps: 1 / 120 }, boxes: [{ keys: { '3': [5, 5] } }] })
  })

  it('says of which photo the notes could not be taken out', async () => {
    const project = await full()
    expect((await compose(project, async () => Buffer.from('ffd8ffe1', 'hex'))).noted).toEqual(['ana.png'])
    const gone = await compose(project, async () => null)
    expect([gone.photos, gone.missing, (await open(gone.text)).project.boxes[0].photo]).toEqual([0, ['ana.png'], null])
  })

  it('is not written with more than 60 MB of photos', async () => {
    const many = await full()
    many.boxes[1].photo = { ...photo, id: `${'b'.repeat(64)}.bmp` }
    const large = Buffer.alloc(31 * 1024 * 1024)
    large.write('BM')
    await expect(compose(many, async () => large)).rejects.toThrow(/larger than 60 MB together/)
  })

  it('can start with a byte order mark and is refused when it is something else', async () => {
    const v = await good()
    expect(parse(`\uFEFF${JSON.stringify(v)}`).source.name).toBe('a.mp4')
    const wrong: unknown[] = [
      '', '{', 'null', '[]', '"a"', JSON.stringify(v).slice(0, -1), {}, { ...v, app: 'another' }, { ...v, format: '1' }, { ...v, format: 0 }, { ...v, format: 1.5 }, { ...v, source: null }, { ...v, project: [] },
      { ...v, source: { ...v.source, kind: 'sound' } }, { ...v, project: { ...v.project, clock: null } }, { ...v, project: { ...v.project, clock: { frames: 1, fps: 0, start: 0 } } },
      ...['-1', '0', '1e999', '"1920"', 'null', '[1]'].map((n) => JSON.stringify(v).replace('"width":1920', `"width":${n}`)), JSON.stringify(v).replace('"frames":240', '"frames":1e300')
    ]
    for (const one of wrong) expect(() => parse(one), JSON.stringify(one).slice(0, 80)).toThrow(DAMAGED)
    expect(() => parse({ ...v, format: 2, project: 'other' })).toThrow('This project was made with a newer version of the app. Update the app first.')
  })

  it('does not fill the memory with brackets, keys or cuts', async () => {
    const text = JSON.stringify(await good())
    const started = performance.now()
    for (const many of ['['.repeat(5e6), '{"a":'.repeat(1e5), `[${'[],'.repeat(7e6)}0]`, `["${'\\"'.repeat(1e6)}`]) expect(() => parse(text.replace('"format":1', `"format":1,"more":${many}`))).toThrow(DAMAGED)
    expect(performance.now() - started).toBeLessThan(5000)
    const v = await good()
    const keys = Object.fromEntries(Array.from({ length: 200_001 }, (_v, i) => [i, [1, 1]]))
    expect(() => parse({ ...v, project: { ...v.project, boxes: [{ ...v.project.boxes[0], keys }] } })).toThrow(DAMAGED)
    expect(() => parse({ ...v, project: { ...v.project, cuts: Array(100_001).fill(0) } })).toThrow(DAMAGED)
  })

  it('cannot bring anything of its own past the checks', async () => {
    const v = await good()
    const nasty = JSON.stringify({ ...v, project: { ...v.project, stamp: 'other', path: 'C:\\x', skin: { on: 1, sharp: 1e9 }, boxes: [
      { ...v.project.boxes[0], id: '__proto__', photo: { id, name: 'x', url: 'https://example.com' }, name: 7, size: 50, more: 'x' },
      { ...v.project.boxes[0], photo: '__proto__' }, { ...v.project.boxes[0], photo: '../../a.png' }, { ...v.project.boxes[0], keys: 'XX' }, null
    ] } }).replace('"XX"', '{"__proto__":[1,1],"5":[1e999,1],"6":[1,"1"],"7":[-9,1e9],"9999":[1,1]}').replace(/^\{/, '{"__proto__":{"polluted":true},')
    const { project, kept, lost } = await open(nasty)
    expect(project.boxes.map((b) => [b.id, b.name, b.photo, b.size])).toEqual([['b1', '', null, 1], ['b2', 'Ana', null, 0.2], ['b3', 'Ana', null, 0.2], ['b4', 'Ana', photo, 0.2]])
    expect(project.boxes[3].keys).toEqual({ '7': [0, 800] })
    expect(project.stamp).toBe('a.mp4|5|1')
    expect(Object.keys(project)).not.toContain('path')
    expect(project.skin).toMatchObject({ on: false, sharp: 2 })
    expect([kept.length, ({} as Record<string, unknown>).polluted]).toEqual([1, undefined])
    expect(lost).toMatch(/^1 box and 2 photos in this project could not be used and were left out\.$/)
  })

  it('keeps only photos that are pictures, and says how many are missing', async () => {
    const v = await good()
    for (const change of [{ data: 'bm90IGEgcGljdHVyZQ==' }, { data: 5 }, { type: 'exe' }, { type: '../png' }, { type: null }]) {
      const { project, kept, lost } = await open({ ...v, photos: { '1': { ...v.photos['1'], ...change } } })
      expect([kept.length, project.boxes[0].photo, project.taomate.photos.length, lost]).toEqual([0, null, 0, '2 photos in this project could not be used and were left out.'])
    }
  })

  it('moves the boxes with the size and the speed of another version of the video', async () => {
    const small = info({ width: 960, height: 400, fps: 12, frames: 120 })
    const { project } = await open((await compose(await full())).text, small)
    expect(project.boxes[0].keys).toEqual({ '0': [900, 350], '48': [350, 105] })
    expect(project.cuts).toEqual([0, 60])
  })
})

describe('the name of the video in a project file', () => {
  it('is a plain file name or nothing', () => {
    for (const fine of ['a.mp4', 'Ana & Ben (2).mov', 'Ünïcode 映画.mkv', 'console.mp4', '.hidden.mp4']) expect(isPlainName(fine), fine).toBe(true)
    for (const no of ['', '.', '..', '..\\a.mp4', '../a.mp4', 'b/a.mp4', 'C:\\a.mp4', 'C:a.mp4', '\\\\server\\share\\a.mp4', '//server/a.mp4', 'a.mp4:x', 'a.mp4::$DATA', 'con.mp4', 'NUL', 'com1.mp4', 'COM¹.mp4', 'lpt9 .mp4', 'conin$.mp4', 'a.mp4.', 'a.mp4 ', 'a\0.mp4', 'a\n.mp4', 'a?.mp4', `${'a'.repeat(300)}.mp4`, '\ud800.mp4']) expect(isPlainName(no), JSON.stringify(no)).toBe(false)
  })
})

describe('whether a video fits', () => {
  it('goes by its bytes, its shape and its length', async () => {
    const { source } = parse(await good())
    expect(fits(source, info({ name: 'other name.mp4' }))).toBe('same')
    expect(fits(source, info({ bytes: 6, width: 960, height: 402 }))).toBe('alike')
    expect(fits(source, info({ bytes: 6, seconds: 10.1 }))).toBe('alike')
    expect(fits(source, info({ name: 'b.mp4', bytes: 6, seconds: 72.4 }))).toEqual({ no: 'This project was made for a video of 1920 x 800 and 10 seconds. b.mp4 has 1920 x 800 and 1 min 12 s, so the boxes would not fit.' })
    expect(fits(source, info({ bytes: 6, width: 1280, height: 720 }))).toHaveProperty('no')
    expect(fits(source, info({ name: 'b.png', kind: 'image', seconds: 0 }))).toEqual({ no: 'This project was made for a video, and b.png is a picture.' })
  })
  it('does not ask for the length of a picture', async () => {
    const v = await good()
    const { source } = parse({ ...v, source: { ...v.source, kind: 'image' }, project: { ...v.project, clock: { frames: 1, fps: 24, start: 0 } } })
    expect(fits(source, info({ kind: 'image', bytes: 6, seconds: 0 }))).toBe('alike')
  })
})
