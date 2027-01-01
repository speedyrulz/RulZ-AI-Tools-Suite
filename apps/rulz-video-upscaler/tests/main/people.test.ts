// Remembered people and things, and what forgetting leaves behind.
import { existsSync, mkdirSync, promises as fs, readdirSync, readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { MAX_KNOWN, NO_TAOMATE, type Known, type OpenSource, type Photo } from '@shared/types'
import { MediaFiles } from '../../src/main/media'
import { Photos } from '../../src/main/photos'
import { clip, installInto, put, startApp, tempFolder, until, type TestApp } from './helpers'

afterEach(() => vi.restoreAllMocks())

/** Holds up every delete of files whose path holds `part`, until the result is called. */
function holdDeletes(part: string): () => void {
  const rm = fs.rm.bind(fs)
  let go: () => void = () => undefined
  const held = new Promise<void>((done) => (go = done))
  vi.spyOn(fs, 'rm').mockImplementation(async (path, options) => {
    if (String(path).includes(part)) await held
    return rm(path, options)
  })
  return go
}

const PNG = Buffer.from('89504e470d0a1a0a00', 'hex')
const source = (a: TestApp): OpenSource => a.state().source!
const settled = (a: TestApp): Promise<unknown> => until(() => !source(a).looking && source(a).preview !== 'making')
const box = { id: 'b1', name: 'Ana', text: 'a woman', photo: null, size: 0.2, trust: 1, moves: false, keys: { '0': [640, 360] } }
const photosOf = (a: TestApp): string[] => (existsSync(join(a.root, 'data', 'photos')) ? readdirSync(join(a.root, 'data', 'photos')) : [])
const entry = (a: TestApp, name = 'Ana'): Known => a.state().known.find((k) => k.name === name)!

let number = 0
const addPhoto = async (a: TestApp, name = 'ana.png'): Promise<Photo> =>
  (await a.call('dropPhoto', put(join(a.root, 'own', name), Buffer.concat([PNG, Buffer.from([++number])])))).value as Photo
const remember = async (a: TestApp, given: object = {}): Promise<void> =>
  expect(await a.call('remember', { kind: 'person', name: 'Ana', text: 'a woman', photo: null, ...given }, true, null)).toEqual({ ok: true, value: null })
async function opened(a: TestApp, name = 'clip.mp4'): Promise<void> {
  expect((await a.call('openDropped', clip(a.root, name))).ok).toBe(true)
  await settled(a)
}
const setUp = async (a: TestApp, photo: Photo): Promise<void> => {
  const taomate = { ...NO_TAOMATE, photos: [{ id: 't1', photo, text: 'Ana', shot: null }] }
  expect((await a.call('saveProject', { ...source(a).project, boxes: [{ ...box, photo }], taomate })).ok).toBe(true)
}

describe('remembering', () => {
  it('keeps a name, words and a photo over a restart, by name and without the address of the photo', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    await remember(a, { name: 'Zoe' })
    await remember(a, { photo: { ...photo, url: 'https://example.com' } })
    expect(a.state().known).toMatchObject([{ kind: 'person', name: 'Ana', text: 'a woman', photo }, { name: 'Zoe', photo: null }])
    const file = readFileSync(join(a.root, 'data', 'people.json'), 'utf8')
    for (const word of ['example.com', 'upscaler-media', a.root, 'agreed']) expect(file).not.toContain(word)
    await a.app.shutdown()
    const again = await startApp({ root: a.root })
    expect(again.state().known.map((k) => [k.name, k.photo?.id])).toEqual([['Ana', photo.id], ['Zoe', undefined]])
    expect((await again.app.media.answer({ url: entry(again).photo!.url, method: 'GET', headers: new Headers() })).status).toBe(200)
  })

  it('needs a yes for the photo of a person, a name, and something to use', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    const ana = { kind: 'person', name: 'Ana', text: '', photo }
    expect((await a.call('remember', ana, false, null)).message).toBe('Say first that this person agreed.')
    expect((await a.call('remember', { ...ana, kind: 'robot' }, false, null)).message).toBe('Say first that this person agreed.')
    expect((await a.call('remember', { ...ana, name: '  ' }, true, null)).message).toMatch(/name/)
    expect((await a.call('remember', { ...ana, photo: null }, true, null)).message).toMatch(/few words or a photo/)
    expect((await a.call('remember', { ...ana, photo: { id: '../settings.json', name: 'x' } }, true, null)).message).toMatch(/not there any more/)
    for (const bad of [[ana], [ana, 'yes', null], [ana, true, 5], [ana, true, '../x'], [null, true, null]]) expect((await a.call('remember', ...bad)).ok).toBe(false)
    expect(a.state().known).toEqual([])
    expect((await a.call('remember', { ...ana, kind: 'thing' }, false, null)).ok).toBe(true)
    expect((await a.call('remember', { ...ana, name: 'n'.repeat(99), text: 'x'.repeat(3000) }, true, null)).ok).toBe(true)
    expect([entry(a, 'n'.repeat(80)).text.length, entry(a).kind]).toEqual([2000, 'thing'])
  })

  it('puts one in the place of another only when asked', async () => {
    const a = await startApp()
    await remember(a)
    await remember(a, { text: 'another Ana' })
    expect(a.state().known.map((k) => k.text)).toEqual(['a woman', 'another Ana'])
    expect((await a.call('remember', { kind: 'person', name: 'Ana', text: 'in a coat', photo: null }, false, a.state().known[0].id)).ok).toBe(true)
    expect(a.state().known.map((k) => k.text)).toEqual(['another Ana', 'in a coat'])
  })

  it(`stops at ${MAX_KNOWN}, where replacing still works`, async () => {
    const root = tempFolder()
    put(join(root, 'data', 'people.json'), JSON.stringify({ known: Array.from({ length: MAX_KNOWN }, (_v, i) => ({ id: `k${i}`, kind: 'thing', name: `Thing ${i}`, text: 'x', photo: null, added: i })) }))
    const a = await startApp({ root })
    const one = { kind: 'thing', name: 'New', text: 'x', photo: null }
    expect((await a.call('remember', one, false, null)).message).toMatch(/200 people and things are remembered already/)
    expect((await a.call('remember', one, false, 'k7')).ok).toBe(true)
    expect(a.state().known).toHaveLength(MAX_KNOWN)
  })

  it('changes no project, and a later change of the list does not either', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    const { project, revision } = source(a)
    await remember(a, { photo })
    await a.call('forget', entry(a).id, false)
    expect(source(a)).toMatchObject({ project, revision })
  })
})

describe('the photos of remembered ones', () => {
  it('stay while an entry uses them, also when no video does', async () => {
    const a = await startApp()
    const [photo] = [await addPhoto(a), await addPhoto(a, 'nobody.png')]
    await remember(a, { photo })
    expect(photosOf(a)).toHaveLength(2)
    await a.app.shutdown()
    expect(photosOf(a)).toEqual([photo.id])
    await startApp({ root: a.root })
    expect(photosOf(a)).toEqual([photo.id])
  })

  it('are never tidied away when the list or the projects were damaged', async () => {
    for (const [file, content] of [['people.json', 'nonsense'], ['people.json', '[]'], ['projects.json', 'nonsense']]) {
      const root = tempFolder()
      put(join(root, 'data', file), content)
      const photo = put(join(root, 'data', 'photos', `${'a'.repeat(64)}.png`), PNG)
      const a = await startApp({ root })
      await a.app.shutdown()
      expect(existsSync(photo), `${file} ${content}`).toBe(true)
      expect(existsSync(join(root, 'data', `${file}.bak`))).toBe(true)
    }
  })

  it('stay for as long as the kept damaged file names them, and no others', async () => {
    const [named, nobody] = ['a', 'b'].map((c) => `${c.repeat(64)}.png`)
    const contents: [string, string | Buffer][] = ['people.json', 'projects.json'].flatMap((file) => [[file, `{"x": [{"photo": {"id": "${named}"`], [file, Buffer.from(`{"id": "${named}"}`, 'utf16le')], [file, `{"another shape": "${named}"}`]])
    for (const [file, content] of contents) {
      const root = tempFolder()
      installInto(join(root, 'engine'))
      put(join(root, 'data', file), content)
      for (const id of [named, nobody]) put(join(root, 'data', 'photos', id), PNG)
      const a = await startApp({ root })
      await remember(a)
      await opened(a)
      await a.app.shutdown()
      expect(photosOf(a).sort(), `${file}, first time`).toEqual([named, nobody])
      const again = await startApp({ root })
      expect(photosOf(again), `${file} ${content}`).toEqual([named])
      await again.app.shutdown()
      rmSync(join(root, 'data', `${file}.bak`))
      expect(photosOf(await startApp({ root }))).toEqual([])
    }
  })

  it('and the lists leave nothing half written behind after a crash', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    await remember(a, { photo })
    await a.app.shutdown()
    const data = join(a.root, 'data')
    const halves = [`photos/.${photo.id}.1a2b3c4d.new`, `photos/.${'c'.repeat(64)}.jpg.1a2b3c4d.new`, '.people.json.1a2b3c4d.new', '.projects.json.1a2b3c4d.new']
    for (const half of halves) put(join(data, half), 'Ana')
    // Also when nobody knows which photos are used.
    put(join(data, 'projects.json'), 'nonsense')
    const again = await startApp({ root: a.root })
    expect(halves.filter((half) => existsSync(join(data, half)))).toEqual([])
    expect(photosOf(a)).toEqual([photo.id])
    put(join(data, halves[0]), 'Ana')
    await again.call('forget', entry(again).id, true)
    expect(photosOf(a)).toEqual([])
  })

  it('that are added during a slow clean-up stay, also one that it is about to delete', async () => {
    const root = tempFolder()
    const photos = new Photos(join(root, 'photos'), new MediaFiles())
    const path = put(join(root, 'ana.png'), PNG)
    const { id } = await photos.add(path)
    const go = holdDeletes(id)
    const tidied = photos.tidy(new Set())
    const added = photos.add(path)
    setTimeout(go, 30)
    await Promise.all([tidied, added])
    expect(existsSync(photos.path(id))).toBe(true)
  })

  it('are not tidied away when the last change of the projects did not reach the disk', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    const file = join(a.root, 'data', 'projects.json')
    rmSync(file)
    mkdirSync(join(file, 'in the way'), { recursive: true })
    expect((await a.call('saveProject', { ...source(a).project, boxes: [], taomate: NO_TAOMATE })).ok).toBe(false)
    await a.app.shutdown()
    expect(photosOf(a)).toEqual([photo.id])
  }, 20_000)

  it('that somebody deleted leave an entry that can still be forgotten', async () => {
    const a = await startApp()
    await remember(a, { text: '', photo: await addPhoto(a) })
    await a.app.shutdown()
    rmSync(join(a.root, 'data', 'photos'), { recursive: true })
    const again = await startApp({ root: a.root })
    expect(entry(again).photo).toBeNull()
    expect((await again.call('forget', entry(again).id, true)).ok).toBe(true)
    expect(readFileSync(join(a.root, 'data', 'people.json'), 'utf8')).not.toContain('Ana')
  })
})

describe('forgetting one', () => {
  it('leaves the photo until the app closes, because an undo step may still show it', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await remember(a, { photo })
    expect((await a.call('forget', entry(a).id, false)).ok).toBe(true)
    expect(a.state().known).toEqual([])
    await setUp(a, photo) // Undo
    expect(source(a).project.boxes[0].photo).toEqual(photo)
    await a.call('saveProject', { ...source(a).project, boxes: [], taomate: NO_TAOMATE })
    expect(photosOf(a)).toEqual([photo.id])
    await a.app.shutdown()
    expect(photosOf(a)).toEqual([])
  })

  it('keeps the photo for a video that uses it', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    await remember(a, { photo })
    await a.call('forget', entry(a).id, false)
    await a.app.shutdown()
    expect(photosOf(a)).toEqual([photo.id])
  })

  it('everywhere takes the photo out of every video and deletes it at once', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    for (const name of ['first.mp4', 'second.mp4']) {
      await opened(a, name)
      await setUp(a, photo)
    }
    await remember(a, { photo })
    const { revision, project } = source(a)
    expect((await a.call('forget', entry(a).id, true)).ok).toBe(true)
    expect(photosOf(a)).toEqual([])
    expect(source(a).revision).toBeGreaterThan(revision)
    expect(source(a).project).toMatchObject({ boxes: [{ name: 'Ana', text: 'a woman', photo: null }], taomate: { photos: [] } })
    // A copy that the window sent before it knew.
    await a.call('saveProject', project)
    expect(source(a).project).toMatchObject({ boxes: [{ photo: null }], taomate: { photos: [] } })
    await opened(a, 'first.mp4')
    expect(source(a).project).toMatchObject({ boxes: [{ name: 'Ana', photo: null }], taomate: { photos: [] } })
    expect(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).not.toContain(photo.id)
    // The same picture can be added again.
    const own = join(a.root, 'own', 'ana.png')
    expect((await a.call('dropPhoto', own)).value).toMatchObject({ id: photo.id })
    await setUp(a, photo)
    expect(source(a).project.boxes[0].photo?.id).toBe(photo.id)
  })

  it('everywhere finds the same picture that came back without its notes, or under another ending', async () => {
    const a = await startApp()
    const noted = Buffer.concat([PNG.subarray(0, 8), Buffer.from('\0\0\0\x01tEXtS....', 'latin1'), Buffer.from('0000000049454e44ae426082', 'hex')])
    await opened(a)
    const photo = (await a.call('dropPhoto', put(join(a.root, 'own', 'ana.png'), noted))).value as Photo
    await setUp(a, photo)
    a.answers.save = (start) => start
    await a.call('saveProjectFile')
    a.answers.confirm = [true]
    await a.call('openDropped', join(a.root, 'clips', 'clip.rulzupscale'))
    const back = source(a).project.boxes[0].photo!
    await opened(a, 'second.mp4')
    const other = (await a.call('dropPhoto', put(join(a.root, 'own', 'ana.webp'), noted))).value as Photo
    await setUp(a, other)
    const ids = [photo.id, back.id, other.id]
    expect(new Set(ids).size).toBe(3)
    const stays = await addPhoto(a, 'ben.png')
    await remember(a, { photo })
    const gone = await a.call('forget', entry(a).id, true)
    expect([gone.ok, [...(gone.value as string[])].sort()]).toEqual([true, [...ids].sort()])
    expect(photosOf(a)).toEqual([stays.id])
    expect(source(a).project).toMatchObject({ boxes: [{ name: 'Ana', photo: null }], taomate: { photos: [] } })
    const file = readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')
    for (const id of ids) expect(file).not.toContain(id)
    await remember(a, { name: 'Ben', photo: stays })
    expect((await a.call('forget', entry(a, 'Ben').id, false)).value).toEqual([])
  })

  it('everywhere touches nothing when the list cannot be written', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    await remember(a, { photo })
    const file = join(a.root, 'data', 'people.json')
    rmSync(file)
    mkdirSync(join(file, 'in the way'), { recursive: true })
    expect((await a.call('forget', entry(a).id, true)).message).toMatch(/^The entry could not be removed: /)
    expect(entry(a)).toMatchObject({ name: 'Ana', photo })
    expect(source(a).project).toMatchObject({ boxes: [{ photo }], taomate: { photos: [{ photo }] } })
    expect(photosOf(a)).toEqual([photo.id])
    expect(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).toContain(photo.id)
  }, 20_000)

  it('everywhere gives the photos to the window also when one cannot be deleted yet, and says so', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    await remember(a, { photo })
    vi.spyOn(fs, 'rm').mockImplementation(async () => Promise.reject(Object.assign(new Error('held'), { code: 'EIO' })))
    expect(await a.call('forget', entry(a).id, true)).toEqual({ ok: true, value: [photo.id] })
    expect(a.state().notice).toMatchObject({ tone: 'error', text: expect.stringMatching(/^The photo is not used any more, but it could not be deleted yet: .* The app tries again when you close it\.$/) })
  })

  it('everywhere holds up a render that starts meanwhile, and nobody gets the photo from then on', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    await remember(a, { photo })
    const { project } = source(a)
    const go = holdDeletes(photo.id)
    const forgotten = a.call('forget', entry(a).id, true)
    await until(() => source(a).project.boxes[0].photo === null)
    expect(photosOf(a)).toEqual([photo.id])
    await a.call('saveProject', project)
    expect(source(a).project.boxes[0].photo).toBeNull()
    const started = a.call('start')
    await new Promise((done) => setTimeout(done, 30))
    expect(a.state().job).toBeNull()
    go()
    expect([(await forgotten).ok, (await started).ok]).toEqual([true, true])
    expect(a.state().job).not.toBeNull()
  })

  it('everywhere, and closing the app, empties what a render that was ended hard left in the work folder', async () => {
    const a = await startApp({ how: { job: 'hang' } })
    await opened(a)
    const left = join(a.root, 'engine', 'work', 'wangp', 'r1_photo.png')
    const photo = await addPhoto(a)
    await remember(a, { photo })
    await a.call('start')
    put(left, PNG)
    expect((await a.call('forget', entry(a).id, true)).ok).toBe(false)
    expect(existsSync(left)).toBe(true) // the render needs it
    await a.call('stop', true)
    await until(() => a.state().job?.state === 'stopped')
    expect((await a.call('forget', entry(a).id, true)).ok).toBe(true)
    expect(existsSync(left)).toBe(false)
    put(left, PNG)
    await a.app.shutdown()
    expect(existsSync(left)).toBe(false)
  })

  it('everywhere empties the folder of the followed shot too, but not while a face is followed', async () => {
    const a = await startApp({ how: { follow: 'hang' } })
    await opened(a)
    for (const name of ['Ana', 'Ben']) await remember(a, { name, photo: await addPhoto(a) })
    const copy = put(join(a.root, 'engine', 'work', 'follow', 'shot.part.mp4'))
    const followed = a.call('followFace', { box: 'b1', frame: 5, shot: [0, 120], centre: [640, 360], size: 0.2 })
    await until(() => source(a).following)
    expect((await a.call('forget', entry(a).id, true)).ok).toBe(true)
    expect(existsSync(copy)).toBe(true)
    await a.call('stopFollowing')
    await followed
    expect((await a.call('forget', entry(a, 'Ben').id, true)).ok).toBe(true)
    expect(existsSync(copy)).toBe(false)
  })

  it('everywhere leaves the photo to another entry', async () => {
    const a = await startApp()
    const photo = await addPhoto(a)
    await remember(a, { photo })
    await remember(a, { name: 'Ana in a coat', photo })
    expect((await a.call('forget', entry(a).id, true)).ok).toBe(true)
    expect(photosOf(a)).toEqual([photo.id])
    expect(entry(a, 'Ana in a coat').photo).toEqual(photo)
  })

  it('everywhere waits for the end of a render, and the entry alone does not', async () => {
    const a = await startApp({ how: { job: 'hang' } })
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    await remember(a, { photo })
    await a.call('start')
    const no = { ok: false, message: 'A render is running. Remove this when it is finished.' }
    expect(await a.call('forget', entry(a).id, true)).toEqual(no)
    expect(await a.call('forgetEverything')).toEqual(no)
    expect(photosOf(a)).toEqual([photo.id])
    expect(source(a).project.boxes[0].photo).toEqual(photo)
    expect((await a.call('forget', entry(a).id, false)).ok).toBe(true)
    expect(photosOf(a)).toEqual([photo.id])
  })

  it('needs an entry that is there', async () => {
    const a = await startApp()
    expect((await a.call('forget', 'x', false)).message).toMatch(/not in the list any more/)
    for (const bad of [[], ['x'], ['../x', true], [5, true]]) expect((await a.call('forget', ...bad)).message).toBe('This call is not valid.')
  })
})

describe('removing everything', () => {
  it('leaves no photo, no name and no setup behind', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    await setUp(a, photo)
    await remember(a, { photo })
    const own = join(a.root, 'own', 'ana.png')
    const data = join(a.root, 'data')
    for (const old of ['people.json.bak', 'projects.json.bak', 'results.json.bak', '.projects.json.1a2b.new']) put(join(data, old), 'Ana')
    const left = put(join(a.root, 'engine', 'work', 'wangp', 'r1_photo.png'), PNG)
    const part = put(join(a.root, 'engine', 'work', 'parts', 'box_1.mp4'))
    const { project } = source(a)
    expect(await a.call('forgetEverything')).toEqual({ ok: true, value: null })
    expect(a.state()).toMatchObject({ known: [], source: null, job: null })
    expect(photosOf(a)).toEqual([])
    expect([existsSync(own), existsSync(part), existsSync(left)]).toEqual([true, true, false])
    expect((await a.app.media.answer({ url: photo.url, method: 'GET', headers: new Headers() })).status).toBe(404)
    // What the window still had on its way.
    expect((await a.call('saveProject', project)).ok).toBe(false)
    await a.app.shutdown()
    for (const file of readdirSync(data)) if (/\.(json|bak|new)$/.test(file)) expect(readFileSync(join(data, file), 'utf8'), file).not.toMatch(/Ana|a woman/)
    expect(readdirSync(data).filter((f) => /\.(bak|new)$/.test(f))).toEqual([])
    const again = await startApp({ root: a.root })
    await opened(again)
    expect(source(again).project).toMatchObject({ boxes: [], taomate: { photos: [] } })
  })

  it('also counts for a save that was still being checked', async () => {
    const a = await startApp()
    await opened(a)
    const photo = await addPhoto(a)
    // Each photo takes its time, as on a slow disk.
    const photos = (a.app as unknown as { photos: Photos }).photos
    const find = photos.find.bind(photos)
    let looked = 0
    vi.spyOn(photos, 'find').mockImplementation(async (id, name) => {
      const found = await find(id, name)
      looked++
      await new Promise((done) => setTimeout(done, 20))
      return found
    })
    const { project } = source(a)
    const forgotten = a.call('forgetEverything')
    const late = a.call('saveProject', { ...project, boxes: [{ ...box, photo }] })
    expect((await forgotten).ok).toBe(true)
    expect((await late).message).toBe('This project belongs to a file that is not open.')
    expect(looked).toBeGreaterThan(0)
    await a.app.shutdown()
    expect(readFileSync(join(a.root, 'data', 'projects.json'), 'utf8')).not.toContain('Ana')
  })

  it('takes the names of boxes off the results and keeps the results', async () => {
    const root = tempFolder()
    const file = put(join(root, 'out', 'clip.mp4'))
    const before = { name: 'clip.mp4', path: file, source: file }
    const spot = { name: 'Shot 1: Ana', width: 0.2, points: [[0, 0.5, 0.5]] }
    const note = (names: string): string => `In about 20% of the image the model did not match your video, so your video was kept there.${names} To see all that the model made, switch Stay true to the clip off and press Start again: that needs no new render.`
    const results = [
      { id: 'r1', files: [file], before, spots: [spot, { ...spot, name: 'Dr. Ana' }], note: note(' Inside your boxes: Dr. Ana about 40%, Ana about 50%.') },
      { id: 'r2', files: [file], before, spots: [], note: 'The video was HDR. The result has normal colors.' }
    ]
    put(join(root, 'data', 'results.json'), JSON.stringify(results))
    const a = await startApp({ root })
    expect((await a.call('forgetEverything')).ok).toBe(true)
    expect(a.state().results).toMatchObject([
      { id: 'r1', files: [{ exists: true }], spots: [{ name: 'Box 1', points: spot.points }, { name: 'Box 2' }], note: note('') },
      { id: 'r2', note: results[1].note }
    ])
    expect(readFileSync(join(root, 'data', 'results.json'), 'utf8')).not.toContain('Ana')
  })

  it('also works after the files were damaged, and then counts as known again', async () => {
    const root = tempFolder()
    for (const file of ['people.json', 'projects.json']) put(join(root, 'data', file), 'Ana')
    const a = await startApp({ root })
    expect((await a.call('forgetEverything')).ok).toBe(true)
    const photo = await addPhoto(a)
    await remember(a, { photo })
    await addPhoto(a, 'nobody.png')
    await a.app.shutdown()
    expect(photosOf(a)).toEqual([photo.id])
  })
})
