import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library, NewResult } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { LibraryIndex } from '../src/main/library/db'
import { imageSize } from '../src/main/library/files'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

let root: string
let appData: string
let settings: StudioSettings
let trashLog: string[]
let failTrashFor: string | undefined
let thumbCalls: string[]
let libs: Library[]

function open(): Library {
  const lib = createLibrary({
    appDataDir: appData,
    getSettings: () => settings,
    trash: async (p) => {
      if (failTrashFor && p.includes(failTrashFor)) throw new Error('cannot trash')
      trashLog.push(p)
      rmSync(p, { force: true })
    },
    makeThumbnail: async (src, dest, max) => {
      thumbCalls.push(`${src}|${max}`)
      mkdirSync(join(dest, '..'), { recursive: true })
      writeFileSync(dest, 'thumb')
    }
  })
  libs.push(lib)
  return lib
}

/** A job id in the scheduler's form, from a short name ([0-9a-z], up to 4 characters). */
const jid = (name: string): string => `20261209-140507-${name.padStart(4, '0')}`
/** The library id of output n of that job. */
const iid = (name: string, n = 1): string => `${jid(name)}-${n}`

function job(name: string, over: Partial<Job> = {}): Job {
  const id = jid(name)
  return {
    id,
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat on a roof',
    state: 'collecting',
    promptId: `p-${id}`,
    createdAt: 1,
    queuedAt: 1000,
    startedAt: new Date(2026, 11, 9, 14, 5, 7).getTime() - 1800,
    finishedAt: new Date(2026, 11, 9, 14, 5, 7).getTime(),
    resultIds: [],
    ...over
  }
}

function result(j: Job, n = 1, over: Partial<NewResult> = {}): NewResult {
  return {
    job: j,
    outputIndex: n,
    bytes: makePng(1024, 768, n),
    ext: 'png',
    apiPrompt: { '9': { class_type: 'SaveImage', inputs: { filename_prefix: `RulZ Studio/${j.id}` } } },
    server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188', gpuName: 'RTX 5060 Ti' },
    recipeLabel: 'Test Recipe',
    family: 'testfam',
    ...over
  }
}

beforeEach(() => {
  root = makeTempDir()
  appData = join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  settings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'c',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
  }
  trashLog = []
  failTrashFor = undefined
  thumbCalls = []
  libs = []
})

afterEach(() => {
  for (const l of libs) l.close()
  removeDir(root)
})

describe('library files', () => {
  it('names files by local date and time, recipe and seed, with a settings file next to each', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    expect(item.id).toBe(iid('j1'))
    expect(item.file).toBe(join(root, 'studio', 'Library', '2026-12-09', '140507_test-recipe_100.png'))
    expect(item.sidecar).toBe(join(root, 'studio', 'Library', '2026-12-09', '140507_test-recipe_100.json'))
    expect(existsSync(item.file)).toBe(true)
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    expect(side.id).toBe(iid('j1'))
    expect(side.settings.values.seed).toBe(100)
    expect(item.width).toBe(1024)
    expect(item.height).toBe(768)
    expect(item.timings.execS).toBe(1.8)
    expect(item.rating).toBe(0)
  })

  it('adds _n for the second output and _2, _3 when the name is taken', async () => {
    const lib = open()
    const a = await lib.add(result(job('a')))
    const b = await lib.add(result(job('b'))) // same second, recipe and seed
    const c = await lib.add(result(job('c')))
    const a2 = await lib.add(result(job('a'), 2))
    const names = [a, b, c, a2].map((i) => i.file.split(/[\\/]/).pop())
    expect(names).toEqual([
      '140507_test-recipe_100.png',
      '140507_test-recipe_100_2.png',
      '140507_test-recipe_100_3.png',
      '140507_test-recipe_100_2_2.png'
    ])
    expect(new Set(names).size).toBe(4)
  })

  it('serves parallel adds without two pictures taking one name', async () => {
    const lib = open()
    const items = await Promise.all([1, 2, 3, 4, 5].map((n) => lib.add(result(job(`p${n}`)))))
    expect(new Set(items.map((i) => i.file)).size).toBe(5)
  })

  it('is idempotent per job and output', async () => {
    const lib = open()
    const first = await lib.add(result(job('j1')))
    const again = await lib.add(result(job('j1')))
    expect(again.file).toBe(first.file)
    expect(lib.query({}).total).toBe(1)
    const files = readdirSync(join(root, 'studio', 'Library', '2026-12-09'))
    expect(files.sort()).toEqual(['140507_test-recipe_100.json', '140507_test-recipe_100.png'])
    expect(lib.has(jid('j1'))).toBe(true)
    expect(lib.has('nope')).toBe(false)
  })

  it('writes the bytes ComfyUI gave, leaves no temp files, and reads JPEG and WebP sizes', async () => {
    const lib = open()
    const bytes = makePng(50, 60, 9)
    const item = await lib.add(result(job('j1'), 1, { bytes }))
    expect(new Uint8Array(readFileSync(item.file))).toEqual(bytes)
    const dir = join(root, 'studio', 'Library', '2026-12-09')
    expect(readdirSync(dir).some((f) => f.endsWith('.tmp'))).toBe(false)
    // JPEG: SOI, APP0 (len 16), SOF0 with 480 x 640
    const jpg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 16, ...new Array(14).fill(0), 0xff, 0xc0, 0, 17, 8, 1, 0xe0, 2, 0x80, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1])
    expect(imageSize(jpg)).toEqual({ width: 640, height: 480 })
    // WebP VP8X: canvas 800 x 600 stored minus one
    const webp = new Uint8Array(30)
    webp.set([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58], 0)
    webp.set([799 & 255, 799 >> 8, 0, 599 & 255, 599 >> 8, 0], 24)
    expect(imageSize(webp)).toEqual({ width: 800, height: 600 })
    expect(imageSize(new Uint8Array([1, 2, 3]))).toEqual({ width: 0, height: 0 })
  })
})

describe('library index and sidecars', () => {
  it('rebuilds the index from the settings files when the sqlite file is deleted', async () => {
    const lib = open()
    await lib.add(result(job('j1')))
    await lib.setTags(iid('j1'), ['cat', 'Roof'])
    await lib.setRating(iid('j1'), 4)
    lib.close()
    rmSync(join(appData, 'library.sqlite'))
    const lib2 = open()
    const page = lib2.query({})
    expect(page.total).toBe(1)
    expect(page.items[0].rating).toBe(4)
    expect(page.items[0].tags).toEqual(['cat', 'Roof'])
  })

  it('rebuilds when the index is damaged or of another schema version', async () => {
    const lib = open()
    await lib.add(result(job('j1')))
    lib.close()
    writeFileSync(join(appData, 'library.sqlite'), 'this is not a database at all')
    const lib2 = open()
    expect(lib2.query({}).total).toBe(1)
    lib2.close()
    const { DatabaseSync } = await import('node:sqlite')
    const db = new DatabaseSync(join(appData, 'library.sqlite'))
    db.exec('UPDATE schema_version SET version = 99')
    db.close()
    const lib3 = open()
    expect(lib3.query({}).total).toBe(1)
  })

  it('skips damaged and foreign json files, reports them, and never deletes them', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    const dir = join(root, 'studio', 'Library', '2026-12-09')
    writeFileSync(join(dir, 'broken.json'), '{ nope')
    writeFileSync(join(dir, 'foreign.json'), JSON.stringify({ hello: 'world' }))
    writeFileSync(join(dir, 'orphan.json'), readFileSync(item.sidecar)) // same id, no picture
    const r = await lib.rebuild()
    expect(r.items).toBe(1)
    const reasons = Object.fromEntries(r.skipped.map((s) => [s.file.split(/[\\/]/).pop(), s.reason]))
    expect(Object.keys(reasons).sort()).toEqual(['broken.json', 'foreign.json', 'orphan.json'])
    expect(reasons['broken.json']).toMatch(/JSON/)
    expect(reasons['foreign.json']).toMatch(/settings file/)
    expect(reasons['orphan.json']).toMatch(/missing/)
    for (const f of ['broken.json', 'foreign.json', 'orphan.json']) expect(existsSync(join(dir, f))).toBe(true)
  })

  it('finds the picture next to the settings file when the library folder was moved', async () => {
    const lib = open()
    await lib.add(result(job('j1')))
    lib.close()
    const moved = join(root, 'moved')
    mkdirSync(moved)
    const { renameSync } = await import('node:fs')
    renameSync(join(root, 'studio', 'Library'), join(moved, 'Library'))
    settings.libraryDir = moved
    const lib2 = open()
    const r = await lib2.rebuild()
    expect(r.items).toBe(1)
    const item = lib2.get(iid('j1'))
    expect(item?.file).toBe(join(moved, 'Library', '2026-12-09', '140507_test-recipe_100.png'))
    expect(existsSync(item?.file ?? '')).toBe(true)
    expect(lib2.filePath(iid('j1'))).toBe(item?.file)
    expect(lib2.filePath('nope')).toBeNull()
  })

  it('skips settings files whose ids are not in the scheduler\'s form, and reports them', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    const dir = join(root, 'studio', 'Library', '2026-12-09')
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    const bad = [
      { name: 'traversal', id: '../../../evil-1', jobId: '../../../evil' },
      { name: 'mismatch', id: `${jid('zzzz')}-1`, jobId: jid('yyyy') },
      { name: 'short', id: 'j1-1', jobId: 'j1' }
    ]
    for (const b of bad) {
      writeFileSync(join(dir, `${b.name}.json`), JSON.stringify({ ...side, id: b.id, jobId: b.jobId }))
      writeFileSync(join(dir, `${b.name}.png`), readFileSync(item.file))
    }
    const r = await lib.rebuild()
    expect(r.items).toBe(1)
    const reasons = Object.fromEntries(r.skipped.map((s) => [s.file.split(/[\\/]/).pop(), s.reason]))
    for (const b of bad) expect(reasons[`${b.name}.json`]).toMatch(/Not a valid picture id/)
    expect(lib.get('../../../evil-1')).toBeNull()
  })

  it('keeps both of two edits made at the same time, and a trash waits for an edit in flight', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    await Promise.all([lib.setRating(iid('j1'), 4), lib.setTags(iid('j1'), ['cat']), lib.setRating(iid('j1'), 5)])
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    expect(side.rating).toBe(5)
    expect(side.tags).toEqual(['cat'])
    expect(lib.get(iid('j1'))?.tags).toEqual(['cat'])
    const [, trashed] = await Promise.all([lib.setTags(iid('j1'), ['dog']), lib.trash([iid('j1')])])
    expect(trashed.trashed).toEqual([iid('j1')])
    expect(existsSync(item.sidecar)).toBe(false) // the edit did not write it back after the trash
    expect(lib.get(iid('j1'))).toBeNull()
  })

  it('keeps the index when the library folder cannot be read during a rebuild', async () => {
    const lib = open()
    await lib.add(result(job('j1')))
    const { renameSync } = await import('node:fs')
    renameSync(join(root, 'studio', 'Library'), join(root, 'studio', 'Library-away')) // drive unplugged
    await expect(lib.rebuild()).rejects.toThrow(/cannot be read; the index was kept/)
    expect(lib.query({}).total).toBe(1)
    renameSync(join(root, 'studio', 'Library-away'), join(root, 'studio', 'Library'))
    expect((await lib.rebuild()).items).toBe(1)
  })

  it('tries the index write once more when it fails right after the files were written', async () => {
    const lib = open()
    const spy = vi.spyOn(LibraryIndex.prototype, 'upsert').mockImplementationOnce(() => {
      throw new Error('database is locked')
    })
    try {
      const item = await lib.add(result(job('j1')))
      expect(lib.get(iid('j1'))?.file).toBe(item.file)
      expect(spy).toHaveBeenCalledTimes(2)
    } finally {
      spy.mockRestore()
    }
  })

  it('writes rating and tags to the settings file first', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    const r = await lib.setRating(iid('j1'), 3)
    expect(r.rating).toBe(3)
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).rating).toBe(3)
    const t = await lib.setTags(iid('j1'), ['  Cat ', 'cat', 'CAT', '', 'roof'])
    expect(t.tags).toEqual(['Cat', 'roof'])
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).tags).toEqual(['Cat', 'roof'])
    expect(lib.tags()).toEqual(['Cat', 'roof'])
    await expect(lib.setRating(iid('j1'), 6)).rejects.toThrow()
    await expect(lib.setRating(iid('j1'), 2.5)).rejects.toThrow()
    await expect(lib.setRating('nope', 1)).rejects.toThrow()
    await expect(lib.setTags('nope', [])).rejects.toThrow()
  })
})

describe('library query', () => {
  async function seed(lib: Library): Promise<void> {
    const mk = (id: string, ms: number, over: Partial<ReturnType<typeof makeSettings>>, label = 'Test Recipe', family = 'testfam'): NewResult =>
      result(job(id, { finishedAt: ms, settings: makeSettings(over) }), 1, { recipeLabel: label, family })
    const t0 = new Date(2026, 11, 1, 10, 0, 0).getTime()
    await lib.add(mk('q1', t0, { values: { prompt: '100% pure_cat', seed: 1 }, loras: [{ file: 'styles/Ink_Wash.safetensors', strength: 1, triggers: [] }] }))
    await lib.add(mk('q2', t0 + 1000, { values: { prompt: 'A DOG in the rain', seed: 2 }, models: { diffusion: 'bigmodel.safetensors', textEncoder: 'te.safetensors' } }))
    await lib.add(mk('q3', t0 + 2000, { values: { prompt: 'plain landscape', seed: 3 }, recipeId: 'other-recipe' }, 'Other', 'otherfam'))
    await lib.setRating(iid('q1'), 5)
    await lib.setRating(iid('q2'), 2)
    await lib.setTags(iid('q1'), ['keeper'])
    await lib.setTags(iid('q2'), ['Keeper', 'rain'])
  }

  it('filters by text, case-insensitively and with LIKE characters taken literally', async () => {
    const lib = open()
    await seed(lib)
    expect(lib.query({ text: 'dog' }).items.map((i) => i.id)).toEqual([iid('q2')])
    expect(lib.query({ text: 'RAIN' }).total).toBe(1)
    expect(lib.query({ text: '100%' }).items.map((i) => i.id)).toEqual([iid('q1')])
    expect(lib.query({ text: 'pure_cat' }).total).toBe(1)
    expect(lib.query({ text: 'pure_' }).total).toBe(1)
    expect(lib.query({ text: '%' }).total).toBe(1) // not a wildcard
    expect(lib.query({ text: 'a_c' }).total).toBe(0) // _ is not a wildcard either
  })

  it('filters by family, recipe, lora, model, tag, rating and dates', async () => {
    const lib = open()
    await seed(lib)
    expect(lib.query({ family: 'otherfam' }).items.map((i) => i.id)).toEqual([iid('q3')])
    expect(lib.query({ recipeId: 'other-recipe' }).total).toBe(1)
    expect(lib.query({ lora: 'ink_wash' }).items.map((i) => i.id)).toEqual([iid('q1')])
    expect(lib.query({ model: 'BIGMODEL' }).items.map((i) => i.id)).toEqual([iid('q2')])
    expect(lib.query({ tag: 'keeper' }).items.map((i) => i.id).sort()).toEqual([iid('q1'), iid('q2')])
    expect(lib.query({ tag: 'rain' }).total).toBe(1)
    expect(lib.query({ minRating: 3 }).items.map((i) => i.id)).toEqual([iid('q1')])
    expect(lib.query({ minRating: 1 }).total).toBe(2)
    const t0 = new Date(2026, 11, 1, 10, 0, 0).getTime()
    expect(lib.query({ from: t0 + 1000 }).total).toBe(2)
    expect(lib.query({ to: t0 + 1000 }).total).toBe(2)
    expect(lib.query({ from: t0 + 500, to: t0 + 1500 }).items.map((i) => i.id)).toEqual([iid('q2')])
  })

  it('ANDs the filters together', async () => {
    const lib = open()
    await seed(lib)
    expect(lib.query({ tag: 'keeper', minRating: 3 }).items.map((i) => i.id)).toEqual([iid('q1')])
    expect(lib.query({ tag: 'keeper', text: 'plain' }).total).toBe(0)
    expect(lib.query({ family: 'testfam', lora: 'ink', text: 'cat' }).total).toBe(1)
  })

  it('sorts newest (default), oldest and by rating, and pages with a total', async () => {
    const lib = open()
    await seed(lib)
    expect(lib.query({}).items.map((i) => i.id)).toEqual([iid('q3'), iid('q2'), iid('q1')])
    expect(lib.query({ sort: 'oldest' }).items.map((i) => i.id)).toEqual([iid('q1'), iid('q2'), iid('q3')])
    expect(lib.query({ sort: 'rating' }).items.map((i) => i.id)).toEqual([iid('q1'), iid('q2'), iid('q3')])
    const p = lib.query({ limit: 1, offset: 1 })
    expect(p.items.map((i) => i.id)).toEqual([iid('q2')])
    expect(p.total).toBe(3)
  })

  it('defaults the limit to 200 and reports every match in total', async () => {
    // One picture goes through add(); the other 204 are copies of its two files with their own ids, as a library
    // folder that already holds them. add() costs ~100 ms a picture on Windows (six file operations and a database
    // commit, slower still with a virus scanner), so 205 of them took 20 s alone and over 30 s on a loaded CI runner.
    // The library finds the copies by scanning the folder when it opens, in one transaction.
    const first = open()
    const seed = await first.add(result(job('m0', { finishedAt: 1_700_000_000_000 }), 1, { bytes: makePng(8, 8, 0) }))
    first.close()
    const template = JSON.parse(readFileSync(seed.sidecar, 'utf8'))
    const picture = readFileSync(seed.file)
    for (let n = 1; n < 205; n++) {
      const jobId = jid(`m${n}`)
      const stem = join(dirname(seed.file), `copy_${n}`)
      writeFileSync(`${stem}.png`, picture)
      writeFileSync(`${stem}.json`, JSON.stringify({ ...template, id: `${jobId}-1`, jobId, createdAt: template.createdAt + n * 1000 }))
    }
    rmSync(join(appData, 'library.sqlite')) // the next open indexes the folder
    const lib = open()
    const p = lib.query({})
    expect(p.items.length).toBe(200)
    expect(p.total).toBe(205)
    expect(lib.query({ limit: 500 }).items.length).toBe(205)
  }, 30_000) // ~2 s alone: 410 small file writes
})

describe('library trash and thumbnails', () => {
  it('trashes the picture and the settings file, drops the thumbnail and the index entry', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    const thumb = await lib.thumbnailPath(iid('j1'))
    expect(thumb).toBeTruthy()
    expect(existsSync(thumb as string)).toBe(true)
    const r = await lib.trash([iid('j1')])
    expect(r).toEqual({ trashed: [iid('j1')], failed: [] })
    expect(trashLog).toEqual([item.sidecar, item.file]) // settings file first
    expect(existsSync(thumb as string)).toBe(false)
    expect(lib.get(iid('j1'))).toBeNull()
    expect(lib.query({}).total).toBe(0)
    expect(lib.has(jid('j1'))).toBe(false)
  })

  it('moves nothing when the settings file cannot go to the Recycle Bin', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    failTrashFor = '.json'
    const r = await lib.trash([iid('j1')])
    expect(r.trashed).toEqual([])
    expect(r.failed).toEqual([{ id: iid('j1'), error: 'cannot trash' }])
    expect(trashLog).toEqual([])
    expect(existsSync(item.file) && existsSync(item.sidecar)).toBe(true)
    expect(lib.get(iid('j1'))).not.toBeNull()
  })

  it('puts the settings file back and keeps the item when the picture cannot follow it', async () => {
    const lib = open()
    const item = await lib.add(result(job('j1')))
    await lib.setRating(iid('j1'), 4)
    failTrashFor = '.png'
    const r = await lib.trash([iid('j1')])
    expect(r.trashed).toEqual([])
    expect(r.failed[0].id).toBe(iid('j1'))
    expect(r.failed[0].error).toMatch(/picture could not go to the Recycle Bin \(cannot trash\); its settings file was put back/)
    expect(trashLog).toEqual([item.sidecar])
    expect(existsSync(item.file)).toBe(true)
    // never a picture without its settings: the file is there again, with the edits
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8'))).toMatchObject({ id: iid('j1'), rating: 4 })
    expect(lib.get(iid('j1'))).not.toBeNull()
    lib.close()
    rmSync(join(appData, 'library.sqlite'))
    const lib2 = open()
    expect(lib2.get(iid('j1'))?.rating).toBe(4) // a rebuild still finds it
    // a second try moves the picture
    failTrashFor = undefined
    expect(await lib2.trash([iid('j1')])).toEqual({ trashed: [iid('j1')], failed: [] })
    expect(existsSync(item.file)).toBe(false)
  })

  it('never makes a thumbnail outside the thumbs folder', async () => {
    const lib = open()
    const j = { ...job('j1'), id: '../../outside' }
    await lib.add(result(j))
    expect(lib.get('../../outside-1')).not.toBeNull()
    expect(await lib.thumbnailPath('../../outside-1')).toBeNull()
    expect(thumbCalls).toEqual([])
  })

  it('reports a failed item and carries on with the rest', async () => {
    const lib = open()
    await lib.add(result(job('bad', { finishedAt: new Date(2026, 11, 9, 1, 0, 0).getTime() })))
    await lib.add(result(job('good', { finishedAt: new Date(2026, 11, 9, 2, 0, 0).getTime() })))
    failTrashFor = '010000'
    const r = await lib.trash([iid('bad'), 'missing-1', iid('good')])
    expect(r.trashed).toEqual([iid('good')])
    expect(r.failed.map((f) => f.id)).toEqual([iid('bad'), 'missing-1'])
    expect(r.failed[0].error).toBe('cannot trash')
    expect(lib.get(iid('bad'))).not.toBeNull()
    expect(lib.get(iid('good'))).toBeNull()
  })

  it('makes a thumbnail once and reuses it', async () => {
    const lib = open()
    await lib.add(result(job('j1')))
    const [a, b] = await Promise.all([lib.thumbnailPath(iid('j1')), lib.thumbnailPath(iid('j1'))])
    const c = await lib.thumbnailPath(iid('j1'))
    expect(a).toBe(b)
    expect(c).toBe(a)
    expect(thumbCalls.length).toBe(1)
    expect(thumbCalls[0].endsWith('|384')).toBe(true)
    expect(a).toBe(join(appData, 'thumbs', `${iid('j1')}.jpg`))
    expect(await lib.thumbnailPath('nope')).toBeNull()
  })
})
