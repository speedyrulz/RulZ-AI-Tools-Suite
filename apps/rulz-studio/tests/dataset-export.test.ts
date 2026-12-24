import { mkdtemp, mkdir, readdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { crc32, deflateSync } from 'node:zlib'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { PHONE_INVOKE } from '../src/shared/phone'
import type { LibraryItem, RecipeTask } from '../src/shared/types'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { cleanPng, createDatasetExport, removeWord } from '../src/main/library/exportDataset'

const SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
function chunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4)
  len.writeUInt32BE(data.length)
  const body = Buffer.concat([Buffer.from(type, 'latin1'), data])
  const crc = Buffer.alloc(4)
  crc.writeUInt32BE(crc32(body))
  return Buffer.concat([len, body, crc])
}
const ihdr = chunk('IHDR', Buffer.from([0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]))
const idat = chunk('IDAT', deflateSync(Buffer.from([0, 255, 0, 0])))
const iend = chunk('IEND', Buffer.alloc(0))
const gama = chunk('gAMA', Buffer.from([0, 0, 177, 143]))
const textChunks = ['tEXt', 'zTXt', 'iTXt', 'eXIf'].map((t) => chunk(t, Buffer.from('prompt\0secret model')))
const PLAIN = Buffer.concat([SIG, ihdr, gama, idat, iend])
const WITH_TEXT = Buffer.concat([SIG, ihdr, textChunks[0], gama, textChunks[1], textChunks[2], idat, textChunks[3], iend])

let root: string
let out: string
let library: string
let items: Map<string, LibraryItem>
let tasks: Record<string, RecipeTask>
let next: string | null
let opened: string[]

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'dataset-'))
  out = join(root, 'out')
  library = join(root, 'lib')
  await mkdir(out)
  await mkdir(join(library, 'Library'), { recursive: true })
  items = new Map()
  tasks = { t2i: 'text-to-image', edit: 'edit', inp: 'inpaint', up: 'upscale' }
  next = out
  opened = []
})
afterEach(() => rm(root, { recursive: true, force: true }))

async function add(id: string, patch: Partial<LibraryItem> & { prompt?: string; recipe?: string; data?: Buffer; ext?: string } = {}): Promise<string> {
  const { prompt = `picture ${id}`, recipe = 't2i', data = WITH_TEXT, ext = 'png', ...rest } = patch
  const file = join(library, 'Library', `${id}.${ext}`)
  await writeFile(file, data)
  items.set(id, {
    id,
    file,
    kind: 'image',
    tags: [],
    apiPrompt: {},
    sentPrompt: `ohwx, ${prompt}`,
    settings: { recipeId: recipe, values: { prompt }, models: {}, loras: [] },
    ...rest
  } as unknown as LibraryItem)
  return id
}

const make = () =>
  createDatasetExport({
    getItem: (id) => items.get(id) ?? null,
    recipeTask: (r) => tasks[r],
    libraryDir: () => library,
    chooseDirectory: async () => next,
    openPath: async (p) => (opened.push(p), '')
  })
const request = (ids: string[], keepText = false, word = '') => ({ ids, keepText, removeWord: word })
const read = (name: string) => readFile(join(out, name), 'utf8')
const list = async () => (await readdir(out)).sort()

async function ready() {
  const d = make()
  await d.chooseFolder()
  return d
}

describe('captions', () => {
  it('uses the typed prompt on one line, none for an instruction, flags inpaint and kept text', async () => {
    await add('a', { prompt: 'a cat\n  on a mat' })
    await add('b', { recipe: 'edit', prompt: 'make it blue' })
    await add('c', { recipe: 'inp' })
    await add('d', { prompt: '  ', ext: 'jpg' })
    const p = await make().preview(['a', 'b', 'c', 'd'], { removeWord: '' })
    expect(p.pictures).toEqual([
      { id: 'a', caption: 'a cat on a mat' },
      { id: 'b', caption: null, noCaption: 'instruction' },
      { id: 'c', caption: 'picture c', inpaint: true },
      { id: 'd', caption: null, noCaption: 'no-prompt', keepsText: true }
    ])
  })

  it('knows the task of a recipe that is gone from the tags, the id and the input picture', async () => {
    await add('tag', { recipe: 'gone', tags: ['edit', 'edit: edit'] })
    await add('name', { recipe: 'old-edit' })
    await add('mask', { recipe: 'gone' })
    await add('from', { recipe: 'gone' })
    await add('text', { recipe: 'gone' })
    items.get('mask')!.settings.values.mask = 'input:x'
    items.get('from')!.settings.values.image = 'input:x'
    const p = await make().preview(['tag', 'name', 'mask', 'from', 'text'], { removeWord: '' })
    expect(p.pictures.map((x) => x.noCaption ?? (x.inpaint ? 'inpaint' : 'caption'))).toEqual(['instruction', 'instruction', 'inpaint', 'instruction', 'caption'])
  })

  it('captions a workflow picture only when no picture went into it', async () => {
    const workflow = { snapshot: 'x', name: 'w', values: {} }
    for (const [id, cls] of [['t', 'CLIPTextEncode'], ['i', 'LoadImage']]) {
      await add(id, { recipe: 'workflow', apiPrompt: { 1: { class_type: cls, inputs: {} } } })
      items.get(id)!.settings.workflow = workflow
    }
    const p = await make().preview(['t', 'i'], { removeWord: '' })
    expect(p.pictures.map((x) => x.caption)).toEqual(['picture t', null])
  })

  it('gives no caption to an upscale that carries an edit instruction along', async () => {
    await add('e', { recipe: 'edit', prompt: 'make it blue' })
    await add('u', { recipe: 'up', prompt: 'make it blue', sourceItemId: 'e' })
    await add('v', { recipe: 'up', prompt: 'a blue car', sourceItemId: 'e' })
    const p = await make().preview(['u', 'v'], { removeWord: '' })
    expect(p.pictures.map((x) => x.caption)).toEqual([null, 'a blue car'])
    items.delete('e') // now nobody can tell: the caption stays, marked for a look
    const after = await make().preview(['u'], { removeWord: '' })
    expect(after.pictures[0]).toMatchObject({ caption: 'make it blue', sourceGone: true })
  })

  it('skips clips, grids and missing pictures', async () => {
    await add('v', { kind: 'video' })
    await add('g', { kind: 'grid' })
    await add('m')
    await rm(items.get('m')!.file)
    const p = await make().preview(['v', 'g', 'm', 'nope'], { removeWord: '' })
    expect(p.skipped.map((s) => s.reason)).toEqual(['clip', 'grid', 'missing', 'missing'])
    expect(p.pictures).toEqual([])
  })
})

describe('removeWord', () => {
  it.each([
    ['ohwx, a man, smiling', 'ohwx', 'a man, smiling'],
    ['a photo of OHWX man, OhWx, outdoors', 'ohwx', 'a photo of man, outdoors'],
    ['a man, ohwx', 'ohwx', 'a man'],
    ['a man-made human, a man, the man\'s hat', 'man', 'a man-made human, a, the man\'s hat'],
    ['ohwxy and ohwx_2 stay', 'ohwx', 'ohwxy and ohwx_2 stay'],
    ['a red  fox jumps, red fox', 'red fox', 'a jumps'],
    ['a.b and axb', 'a.b', 'and axb'],
    ['cost (usd) 5', '(usd)', 'cost 5'],
    ['zoë, zo', 'zo', 'zoë'],
    ['an 85mm lens, f .8 , 1,000 birds', 'nothing', 'an 85mm lens, f .8 , 1,000 birds'],
    ['ohwx', 'ohwx', ''],
    ['a cat', '   ', 'a cat']
  ])('%s without %s', (text, word, want) => {
    expect(removeWord(text, word)).toBe(want)
  })

  it('leaves no caption when nothing but punctuation is left', async () => {
    await add('a', { prompt: 'ohwx.' })
    const d = await ready()
    const r = await d.run(request(['a'], false, 'ohwx'))
    expect(r.captions).toBe(0)
    expect(await list()).toEqual(['001.png'])
  })
})

describe('PNG cleaning', () => {
  it('drops the text chunks and keeps every other byte', () => {
    expect(cleanPng(WITH_TEXT).equals(PLAIN)).toBe(true)
    expect(cleanPng(PLAIN).equals(PLAIN)).toBe(true)
    expect(cleanPng(Buffer.concat([PLAIN, Buffer.from('trailing')])).equals(PLAIN)).toBe(true)
  })

  it('refuses cut off and damaged files', () => {
    const bad = Buffer.from(PLAIN)
    bad[PLAIN.indexOf('IDAT') + 6] ^= 1
    for (const b of [PLAIN.subarray(0, PLAIN.length - 3), PLAIN.subarray(0, 30), bad, Buffer.from('not a png'), Buffer.concat([SIG, ihdr, iend])]) {
      expect(() => cleanPng(b)).toThrow('damaged or cut off')
    }
  })
})

describe('run', () => {
  it('writes pairs, cleans PNG text unless asked to keep it, and copies jpg as it is', async () => {
    await add('a')
    await add('j', { ext: 'jpg', data: Buffer.from('jpeg bytes') })
    const d = await ready()
    const r = await d.run(request(['a', 'j']))
    expect(r).toMatchObject({ written: ['001.png', '002.jpg'], captions: 2, failed: [] })
    expect((await readFile(join(out, '001.png'))).equals(PLAIN)).toBe(true)
    expect(await read('002.jpg')).toBe('jpeg bytes')
    expect(await read('001.txt')).toBe('picture a')
    await d.run(request(['a'], true))
    expect((await readFile(join(out, '003.png'))).equals(WITH_TEXT)).toBe(true)
    await d.openFolder()
    expect(opened).toEqual([out])
  })

  it('numbers after the highest number of any file and replaces nothing', async () => {
    for (const n of ['001.png', '002.txt', '7.caption.txt', 'notes.txt']) await writeFile(join(out, n), 'old')
    await add('a')
    const d = make()
    expect(await d.chooseFolder()).toEqual({ path: out, firstNumber: 8 })
    await writeFile(join(out, '020.txt'), 'late')
    expect((await d.run(request(['a']))).written).toEqual(['021.png'])
    for (const n of ['001.png', '002.txt', '7.caption.txt', 'notes.txt']) expect(await read(n)).toBe('old')
    expect(await read('020.txt')).toBe('late')
  })

  it('goes past three digits', async () => {
    await writeFile(join(out, '999.webp'), 'old')
    await add('a')
    const d = await ready()
    expect((await d.run(request(['a']))).written).toEqual(['1000.png'])
  })

  it('does not mix the numbers of two runs at once', async () => {
    const ids: string[] = []
    for (let i = 0; i < 6; i++) ids.push(await add(`p${i}`))
    const d = await ready()
    const [a, b] = await Promise.all([d.run(request(ids.slice(0, 3))), d.run(request(ids.slice(3)))])
    expect([...a.written, ...b.written]).toEqual(['001.png', '002.png', '003.png', '004.png', '005.png', '006.png'])
    for (let i = 0; i < 6; i++) expect(await read(`00${i + 1}.txt`)).toBe(`picture p${i}`)
  })

  it('lists a damaged picture as failed and goes on', async () => {
    await add('a', { data: PLAIN.subarray(0, 40) })
    await add('b')
    const d = await ready()
    const r = await d.run(request(['a', 'b']))
    expect(r.failed).toEqual([{ id: 'a', error: 'The PNG file is damaged or cut off.' }])
    expect(await list()).toEqual(['001.png', '001.txt'])
    expect(await read('001.txt')).toBe('picture b')
  })

  it('needs a chosen folder, and never one of the library', async () => {
    await add('a')
    const d = make()
    await expect(d.run(request(['a']))).rejects.toThrow('Choose a folder')
    await expect(d.openFolder()).rejects.toThrow('Nothing has been exported')
    await symlink(join(library, 'Library'), join(root, 'link'), 'junction')
    for (const dir of [library, join(library, 'Library'), join(root, 'link')]) {
      next = dir
      await expect(d.chooseFolder()).rejects.toThrow('picture library')
    }
    next = null
    expect(await d.chooseFolder()).toBeNull()
    await expect(d.run(request(['a']))).rejects.toThrow('Choose a folder')
  })
})

describe('the calls', () => {
  it('are checked and not open to the phone', () => {
    const h = createHandlers({ datasets: make() } as unknown as IpcDeps)
    const names = ['datasets.preview', 'datasets.chooseFolder', 'datasets.run', 'datasets.openFolder']
    for (const n of names) {
      expect(h[n]).toBeTypeOf('function')
      expect(PHONE_INVOKE.has(n)).toBe(false)
    }
    expect(() => h['datasets.preview']([], { removeWord: '' })).toThrow()
    expect(() => h['datasets.preview'](['../x'], { removeWord: '' })).toThrow()
    expect(() => h['datasets.run']({ ids: ['a'], removeWord: '', keepText: 'no' })).toThrow()
  })
})
