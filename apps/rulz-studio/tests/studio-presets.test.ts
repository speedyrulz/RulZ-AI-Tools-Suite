import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { Job, PromptPattern, StudioSettings } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { createLibrary } from '../src/main/library'
import { phoneItem, phoneJob } from '../src/main/phone/host'
import { createPresetHandlers } from '../src/main/presets/handlers'
import { createLooksStore, createWildcardStore } from '../src/main/presets/store'
import { parseLook, parsePromptBatch, parseWildcardList } from '../src/main/validate'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

let root: string
beforeEach(() => {
  root = makeTempDir()
})
afterEach(() => removeDir(root))

const look = (name: string, extra: object = {}) => ({
  name,
  settings: makeSettings({ values: { steps: 8, width: 1024 }, loras: [{ file: 'a.safetensors', strength: 0.8, triggers: ['wd'] }] }),
  before: 'soft light',
  after: '',
  ...extra
})

describe('looks on disk', () => {
  it('saves, lists, round-trips every field and keeps the id on a replace', () => {
    const s = createLooksStore(root)
    const list = s.save(look('Soft'))
    expect(list).toHaveLength(1)
    const saved = list[0]
    expect(saved.id).toMatch(/^look-/)
    expect(saved.settings.loras).toEqual([{ file: 'a.safetensors', strength: 0.8, triggers: ['wd'] }])
    expect(saved.settings.values).toEqual({ steps: 8, width: 1024 })
    expect(saved.before).toBe('soft light')
    const again = createLooksStore(root).list()
    expect(again).toEqual(list)
    const replaced = s.save({ ...look('Soft'), id: saved.id, after: 'sharp' })
    expect(replaced).toHaveLength(1)
    expect(replaced[0].id).toBe(saved.id)
    expect(replaced[0].createdAt).toBe(saved.createdAt)
    expect(replaced[0].after).toBe('sharp')
  })
  it('refuses a name already taken, ignoring case, and one that is empty', () => {
    const s = createLooksStore(root)
    s.save(look('Soft'))
    expect(() => s.save(look('  soft '))).toThrow('There is already a look named "soft"')
    expect(() => s.save(look('   '))).toThrow()
    expect(s.list()).toHaveLength(1)
  })
  it('remove drops it', () => {
    const s = createLooksStore(root)
    const id = s.save(look('A'))[0].id
    expect(s.remove(id)).toEqual([])
    expect(createLooksStore(root).list()).toEqual([])
  })
  it('a failed write changes nothing in memory and throws', () => {
    const s = createLooksStore(root)
    s.save(look('A'))
    // the temp file path is taken by a folder, so the write cannot happen
    mkdirSync(join(root, 'looks.json.tmp'), { recursive: true })
    expect(() => s.save(look('B'))).toThrow()
    expect(s.list().map((l) => l.name)).toEqual(['A'])
    expect(() => s.remove(s.list()[0].id)).toThrow()
    expect(s.list()).toHaveLength(1)
    expect(createLooksStore(root).list().map((l) => l.name)).toEqual(['A'])
  })
  it('a file that is not JSON is set aside and the store starts empty', () => {
    writeFileSync(join(root, 'looks.json'), '{ not json')
    const s = createLooksStore(root)
    expect(s.list()).toEqual([])
    expect(readdirSync(root).some((n) => n.endsWith('.bad'))).toBe(true)
    expect(s.save(look('A'))).toHaveLength(1)
  })
  it('a damaged entry is copied to .bad, the good ones are written back at once, and a second load is the same', () => {
    const s = createLooksStore(root)
    s.save(look('A'))
    s.save(look('B'))
    const file = join(root, 'looks.json')
    const data = JSON.parse(readFileSync(file, 'utf8')) as { looks: unknown[] }
    data.looks.push({ id: 'x', name: 'broken' }, 'nonsense')
    writeFileSync(file, JSON.stringify(data))
    const loaded = createLooksStore(root)
    expect(loaded.list().map((l) => l.name)).toEqual(['A', 'B'])
    const bad = readdirSync(root).filter((n) => n.endsWith('.bad'))
    expect(bad).toHaveLength(1)
    expect((JSON.parse(readFileSync(join(root, bad[0]), 'utf8')) as { looks: unknown[] }).looks).toHaveLength(4)
    // the file on disk holds only the good ones now, with no save between the two loads
    expect((JSON.parse(readFileSync(file, 'utf8')) as { looks: unknown[] }).looks).toHaveLength(2)
    expect(createLooksStore(root).list().map((l) => l.name)).toEqual(['A', 'B'])
    expect(readdirSync(root).filter((n) => n.endsWith('.bad'))).toHaveLength(1)
  })
  it('a damaged entry whose write-back fails: the good ones are listed and the original file still holds everything', () => {
    const s = createLooksStore(root)
    s.save(look('A'))
    s.save(look('B'))
    const file = join(root, 'looks.json')
    const data = JSON.parse(readFileSync(file, 'utf8')) as { looks: unknown[] }
    data.looks.push({ id: 'x', name: 'broken' })
    writeFileSync(file, JSON.stringify(data))
    const before = readFileSync(file, 'utf8')
    mkdirSync(join(root, 'looks.json.tmp'))
    const loaded = createLooksStore(root)
    expect(loaded.list().map((l) => l.name)).toEqual(['A', 'B'])
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect((JSON.parse(readFileSync(file, 'utf8')) as { looks: unknown[] }).looks).toHaveLength(3)
    expect(readdirSync(root).filter((n) => n.endsWith('.bad'))).toHaveLength(1)
  })
  it('refuses more than 200 looks', () => {
    const s = createLooksStore(root)
    for (let i = 0; i < 200; i++) s.save(look(`look ${i}`))
    expect(() => s.save(look('one more'))).toThrow('200')
  })
})

describe('wildcard lists on disk', () => {
  it('saves, trims lines, drops empty ones, and refuses a bad name or line', () => {
    const s = createWildcardStore(root)
    const l = s.save({ name: 'hair', lines: [' red ', '', 'black'] })
    expect(l[0].lines).toEqual(['red', 'black'])
    expect(createWildcardStore(root).list()).toEqual(l)
    expect(() => s.save({ name: 'Hair', lines: ['x'] })).toThrow('already a wildcard list')
    expect(() => s.save({ name: 'bad__name', lines: ['x'] })).toThrow()
    expect(() => s.save({ name: 'ok', lines: ['a {b|c}'] })).toThrow()
    expect(() => s.save({ name: 'ok', lines: [' '] })).toThrow()
    expect(s.list()).toHaveLength(1)
  })
  it('a damaged entry is copied aside and the good ones kept', () => {
    const s = createWildcardStore(root)
    s.save({ name: 'hair', lines: ['red'] })
    const file = join(root, 'wildcards.json')
    const data = JSON.parse(readFileSync(file, 'utf8')) as { lists: unknown[] }
    data.lists.push({ id: 'q', name: 'ok', lines: [5] })
    writeFileSync(file, JSON.stringify(data))
    expect(createWildcardStore(root).list().map((l) => l.name)).toEqual(['hair'])
    expect(readdirSync(root).filter((n) => n.endsWith('.bad'))).toHaveLength(1)
    expect(createWildcardStore(root).list()).toHaveLength(1)
  })
})

describe('validation', () => {
  const job = { settings: makeSettings() }
  const pattern: PromptPattern = { text: '{a|b}', mode: 'random', seed: 5, seedMode: 'increment', count: 12 }
  it('parseLook drops seed, prompt, image and mask and keeps the rest', () => {
    const p = parseLook({ ...look('X'), settings: makeSettings({ values: { prompt: 'p', seed: 4, image: '', mask: '', steps: 6 } }) })
    expect(p.settings.values).toEqual({ steps: 6 })
    expect(p.before).toBe('soft light')
  })
  it('parseLook refuses what is not a look', () => {
    for (const bad of [null, 'x', {}, { ...look('x'), name: '' }, { ...look('x'), name: 'y'.repeat(61) }, { ...look('x'), settings: 5 }, { ...look('x'), id: '../x' }, { ...look('x'), before: 5 }, { ...look('x'), before: 'z'.repeat(4001) }]) {
      expect(() => parseLook(bad), JSON.stringify(bad)?.slice(0, 60)).toThrow()
    }
  })
  it('parseWildcardList checks by the shared rules', () => {
    expect(parseWildcardList({ name: ' hair ', lines: [' a ', '', 'b'] })).toEqual({ name: 'hair', lines: ['a', 'b'] })
    for (const bad of [null, {}, { name: 'a', lines: 'x' }, { name: 'a', lines: [5] }, { name: 'a', lines: [] }, { name: 'a__b', lines: ['x'] }, { name: 'a', lines: ['{x|y}'] }, { id: '../x', name: 'a', lines: ['x'] }]) {
      expect(() => parseWildcardList(bad), JSON.stringify(bad)).toThrow()
    }
  })
  it('parsePromptBatch takes 1 to 64 jobs and a checked pattern', () => {
    expect(parsePromptBatch({ jobs: Array(64).fill(job), gpu: 'both' }).jobs).toHaveLength(64)
    expect(() => parsePromptBatch({ jobs: Array(65).fill(job), gpu: 'both' })).toThrow()
    expect(() => parsePromptBatch({ jobs: [], gpu: 'both' })).toThrow()
    const ok = parsePromptBatch({ jobs: [{ ...job, promptPattern: pattern }, job], gpu: 'both' })
    expect(ok.jobs[0].promptPattern).toEqual(pattern)
    expect('promptPattern' in ok.jobs[1]).toBe(false)
    for (const bad of [{ ...pattern, mode: 'all' }, { ...pattern, seedMode: 'x' }, { ...pattern, count: 65 }, { ...pattern, count: 0 }, { ...pattern, seed: MAX_SEED + 1 }, { ...pattern, text: 5 }, 'x']) {
      expect(() => parsePromptBatch({ jobs: [{ ...job, promptPattern: bad }], gpu: 'both' }), JSON.stringify(bad)).toThrow()
    }
  })
})

describe('handlers', () => {
  it('check their arguments and return the whole list', () => {
    const h = createPresetHandlers({ looks: createLooksStore(root), wildcards: createWildcardStore(root) })
    expect(Object.keys(h).sort()).toEqual(['looks.list', 'looks.remove', 'looks.save', 'wildcards.list', 'wildcards.remove', 'wildcards.save'])
    const saved = h['looks.save'](look('A')) as { id: string }[]
    expect(saved).toHaveLength(1)
    expect(h['looks.list']()).toEqual(saved)
    expect(() => h['looks.save']({ name: '' })).toThrow()
    expect(() => h['looks.remove']('../x')).toThrow()
    expect(h['looks.remove'](saved[0].id)).toEqual([])
    expect((h['wildcards.save']({ name: 'hair', lines: ['a'] }) as unknown[]).length).toBe(1)
    expect(() => h['wildcards.save']({ name: 'hair', lines: ['b'] })).toThrow()
    expect(() => h['wildcards.remove'](5)).toThrow()
  })
  it('are for the window only: not in PHONE_INVOKE, not in the handlers the phone host gets, spread into registerIpc alone', () => {
    for (const ch of PHONE_INVOKE) {
      expect(ch.startsWith('looks.'), ch).toBe(false)
      expect(ch.startsWith('wildcards.'), ch).toBe(false)
      expect(ch).not.toBe('queue.submitList')
    }
    expect(PHONE_EVENTS.has('looks')).toBe(false)
    const base = createHandlers({} as unknown as IpcDeps)
    expect(Object.keys(base).filter((k) => k.startsWith('looks.') || k.startsWith('wildcards.'))).toEqual([])
    const index = readFileSync(resolve(__dirname, '../src/main/index.ts'), 'utf8')
    const uses = index.split(/\r?\n/).filter((l) => l.includes('presetHandlers'))
    expect(uses).toHaveLength(2) // the declaration, and the spread into registerIpc
    expect(uses.some((l) => l.includes('registerIpc'))).toBe(true)
    expect(index).not.toMatch(/createStudioPhoneHost\(\{[^}]*presetHandlers/s)
  })
})

describe('the pattern through the scheduler, the library and the index', () => {
  let h: Harness | undefined
  afterEach(() => {
    h?.close()
    h = undefined
  })
  const pattern: PromptPattern = { text: 'a {cat|dog}', mode: 'random', seed: 77, seedMode: 'increment', count: 2 }

  it('submitJobs copies the pattern onto each job and jobs.json keeps it', () => {
    h = createHarness()
    for (const f of h.fakes) f.online = false
    const p = structuredClone(pattern)
    h.scheduler.submitJobs({
      jobs: [
        { settings: makeSettings({ values: { prompt: 'a cat', seed: 77, steps: 4 } }), promptPattern: p },
        { settings: makeSettings({ values: { prompt: 'a dog', seed: 78, steps: 4 } }), promptPattern: p },
        { settings: makeSettings({ values: { prompt: 'plain', seed: 1, steps: 4 } }) }
      ],
      gpu: 'both'
    })
    p.text = 'changed after'
    const jobs = h.scheduler.list()
    expect(jobs[0].promptPattern).toEqual(pattern)
    expect(jobs[2].promptPattern).toBeUndefined()
    expect(jobs[0].promptPattern).not.toBe(jobs[1].promptPattern)
    h.submit({ count: 1 }) // makes the scheduler save
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')) as { jobs: { promptPattern?: PromptPattern }[] }
    expect(saved.jobs[0].promptPattern).toEqual(pattern)
    expect('promptPattern' in saved.jobs[2]).toBe(false)
    // a restart loads them back
    const dirs = { root: h.root, appData: h.appData }
    const fakes = h.fakes
    h.close(true)
    const h2 = createHarness({ dirs, fakes })
    h = h2
    for (const f of fakes) f.online = false
    return h2.scheduler.start().then(() => {
      const back = h2.scheduler.list()
      expect(back[0].promptPattern).toEqual(pattern)
      expect(back[1].promptPattern).toEqual(pattern)
      expect(back[2].promptPattern).toBeUndefined()
    })
  })

  describe('library', () => {
    let appData: string
    let settings: StudioSettings
    const libs: ReturnType<typeof createLibrary>[] = []
    const open = () => {
      const lib = createLibrary({
        appDataDir: appData,
        getSettings: () => settings,
        trash: async (p) => rmSync(p, { force: true }),
        makeThumbnail: async (_s, dest) => {
          mkdirSync(join(dest, '..'), { recursive: true })
          writeFileSync(dest, 't')
        }
      })
      libs.push(lib)
      return lib
    }
    beforeEach(() => {
      appData = join(root, 'appdata')
      mkdirSync(appData, { recursive: true })
      settings = {
        theme: 'dark', libraryDir: join(root, 'studio'), clientId: 'c', manualServers: [], disabledServerIds: [], ramMarginGiB: 12, defaultGpu: 'both',
        promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
      }
    })
    afterEach(() => {
      for (const l of libs.splice(0)) l.close()
    })
    const job = (id: string, over: Partial<Job> = {}): Job => ({
      id, batchId: 'b1', index: 0, settings: makeSettings(), sentPrompt: 'a cat', state: 'collecting', promptId: `p-${id}`, createdAt: 1, queuedAt: 1000,
      startedAt: new Date(2026, 11, 9, 14, 5, 7).getTime() - 1800, finishedAt: new Date(2026, 11, 9, 14, 5, 7).getTime(), resultIds: [], ...over
    })
    const result = (j: Job) => ({
      job: j, outputIndex: 1, bytes: makePng(64, 64, 1), ext: 'png' as const,
      apiPrompt: { '9': { class_type: 'SaveImage', inputs: { filename_prefix: `RulZ Studio/${j.id}` } } },
      server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188', gpuName: 'RTX 5060 Ti' },
      recipeLabel: 'Test Recipe', family: 'testfam'
    })

    it('files the pattern into the item and its settings file, and a rebuild keeps it', async () => {
      const lib = open()
      const item = await lib.add(result(job('20261209-140507-0001', { promptPattern: pattern })))
      expect(item.promptPattern).toEqual(pattern)
      expect((JSON.parse(readFileSync(item.sidecar, 'utf8')) as { promptPattern?: PromptPattern }).promptPattern).toEqual(pattern)
      lib.close()
      rmSync(join(appData, 'library.sqlite'))
      const lib2 = open()
      expect(lib2.query({}).items[0].promptPattern).toEqual(pattern)
      const r = await lib2.rebuild()
      expect(r.items).toBe(1)
      expect(lib2.query({}).items[0].promptPattern).toEqual(pattern)
    })
    it('an item without a pattern has none', async () => {
      const lib = open()
      const item = await lib.add(result(job('20261209-140507-0002')))
      expect('promptPattern' in item).toBe(false)
      expect('promptPattern' in JSON.parse(readFileSync(item.sidecar, 'utf8'))).toBe(false)
    })
    it('a settings file with a pattern that cannot be used is read without it', async () => {
      const lib = open()
      const item = await lib.add(result(job('20261209-140507-0003', { promptPattern: pattern })))
      const side = JSON.parse(readFileSync(item.sidecar, 'utf8')) as Record<string, unknown>
      side.promptPattern = { text: 5, mode: 'x' }
      writeFileSync(item.sidecar, JSON.stringify(side))
      lib.close()
      rmSync(join(appData, 'library.sqlite'))
      const lib2 = open()
      const got = lib2.query({}).items[0]
      expect(got).toBeDefined()
      expect(got.promptPattern).toBeUndefined()
      expect(existsSync(item.sidecar)).toBe(true)
    })
    it('the phone never sees the pattern', async () => {
      const lib = open()
      const j = job('20261209-140507-0004', { promptPattern: pattern })
      const item = await lib.add(result(j))
      expect(JSON.stringify(phoneJob(j))).not.toContain('promptPattern')
      expect(JSON.stringify(phoneJob(j))).not.toContain('{cat|dog}')
      expect(JSON.stringify(phoneItem(item, 10))).not.toContain('promptPattern')
      expect(JSON.stringify(phoneItem(item, 10))).not.toContain('{cat|dog}')
    })
  })
})
