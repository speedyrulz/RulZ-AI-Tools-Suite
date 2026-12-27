// Audit 2026-12-27: LoRA kinds after a restart, slow downloads, cancelling many jobs, the job notices, rebuilding a large
// library, a damaged people file, the LoRA list, and an input picture that is locked for a moment.
import { mkdirSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, JobState, LoraInfo } from '@shared/types'
import type { ServerHandle } from '../src/main/contracts'
import { makePng, makeTempDir, removeDir, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

const disk = vi.hoisted(() => ({ saves: 0, busy: 0, bad: 0 }))
vi.mock('../src/main/scheduler/jobs', async (original) => {
  const real = await original<typeof import('../src/main/scheduler/jobs')>()
  return {
    ...real,
    saveState: (...a: Parameters<typeof real.saveState>): void => {
      disk.saves++
      real.saveState(...a)
    }
  }
})
vi.mock('node:fs/promises', async (original) => {
  const real = await original<typeof import('node:fs/promises')>()
  return {
    ...real,
    readFile: async (...a: Parameters<typeof real.readFile>) => {
      if (disk.busy > 0 && String(a[0]).endsWith('.png')) {
        disk.busy--
        throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
      }
      return real.readFile(...a)
    }
  }
})
vi.mock('../src/main/likeness/files', async (original) => {
  const real = await original<typeof import('../src/main/likeness/files')>()
  return { ...real, copyAside: (file: string): boolean => (disk.bad > 0 ? (disk.bad--, false) : real.copyAside(file)) }
})

const { createComfyClient } = await import('../src/main/comfy/client')
const { createInputStore } = await import('../src/main/inputs')
const { createLoraCatalog } = await import('../src/main/integrations/loras')
const { readModelLibraryTriggers, readModelLibraryTriggersOf } = await import('../src/main/integrations/modelLibrary')
const { createPeopleStore } = await import('../src/main/likeness/records')

const open: Harness[] = []
const dirs: string[] = []
const web: Server[] = []

afterEach(() => {
  vi.restoreAllMocks()
  disk.busy = 0
  disk.bad = 0
  for (const h of open.splice(0)) h.close(true)
  for (const s of web.splice(0)) {
    s.closeAllConnections()
    s.close()
  }
  for (const d of dirs.splice(0)) removeDir(d)
})

function harness(o: HarnessOptions = {}): Harness {
  const h = createHarness({ servers: [{ name: 'only' }], ...o })
  open.push(h)
  if (!dirs.includes(h.root)) dirs.push(h.root)
  return h
}

function restart(h: Harness, o: HarnessOptions = {}): Harness {
  h.close(true)
  open.splice(open.indexOf(h), 1)
  return harness({ ...o, fakes: h.fakes, dirs: { root: h.root, appData: h.appData } })
}

const temp = (): string => {
  const d = makeTempDir()
  dirs.push(d)
  return d
}
const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const states = (h: Harness, s: JobState): number => h.scheduler.list().filter((j) => j.state === s).length

const LORA = 'person_combined.safetensors'
const withLora = (): ReturnType<typeof makeSettings> => makeSettings({ loras: [{ file: LORA, strength: 1, triggers: [] }] })
const combined = (file: string): LoraInfo => ({ file, adapter: 'rulz-combined', familySource: 'unknown', triggers: [], triggerSource: 'none' })

/** What each build knew about the LoRA. */
function watchBuilds(h: Harness): (string | undefined)[] {
  const out: (string | undefined)[] = []
  const build = h.recipes.build.bind(h.recipes)
  h.recipes.build = (settings, jobId, info) => {
    out.push(info(LORA)?.adapter)
    return build(settings, jobId, info)
  }
  return out
}

describe('the kind of a LoRA on the own servers', () => {
  it('is read before a waiting job of the last run is built', async () => {
    const h1 = harness()
    h1.fakes[0].online = false
    await h1.scheduler.start()
    h1.submit({ count: 3, settings: withLora() })
    h1.fakes[0].online = true
    const known = new Map<string, LoraInfo>()
    const asked: string[] = []
    const h2 = restart(h1, {
      loraInfo: (f) => known.get(f),
      readLoras: async (id) => {
        asked.push(id)
        await wait(20)
        known.set(LORA, combined(LORA))
      }
    })
    const builds = watchBuilds(h2)
    await h2.scheduler.start()
    await waitFor(() => h2.fakes[0].log.queued.length === 1)
    expect(asked).toEqual(['test:only'])
    expect(new Set(builds)).toEqual(new Set(['rulz-combined']))
  })

  it('is not guessed when the list cannot be read: the job waits, and goes when it can', async () => {
    const known = new Map<string, LoraInfo>()
    let fails = true
    const h = harness({
      loraInfo: (f) => known.get(f),
      readLoras: async () => {
        if (fails) throw new Error('timeout')
        known.set(LORA, combined(LORA))
      }
    })
    const builds = watchBuilds(h)
    await h.scheduler.start()
    const id = h.submit({ settings: withLora() }).jobIds[0]
    await waitFor(() => /LoRA list of only could not be read/.test(h.job(id).waitReason ?? ''))
    await h.scheduler.refresh()
    expect(h.job(id).state).toBe('waiting')
    expect(builds).toEqual([])
    fails = false
    await h.scheduler.refresh()
    await waitFor(() => h.job(id).state === 'queued')
    expect(builds).toEqual(['rulz-combined'])
  })

  it('a LoRA no list has is still sent, so the server can say so', async () => {
    let reads = 0
    const h = harness({ readLoras: async () => reads++ })
    await h.scheduler.start()
    const id = h.submit({ settings: withLora() }).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued')
    expect(reads).toBe(1)
  })
})

describe('a LoRA list that always takes longer than the queue waits for it', () => {
  it('is read once for a job, not for ever when it does not have the LoRA', async () => {
    const real = globalThis.setTimeout
    // the 15 s the queue stands still for a list, shortened
    vi.spyOn(globalThis, 'setTimeout').mockImplementation(((f: () => void, ms?: number) => real(f, ms === 15_000 ? 20 : ms)) as typeof setTimeout)
    let reads = 0
    const h = harness({
      readLoras: async () => {
        reads++
        await wait(200)
      }
    })
    await h.scheduler.start()
    const id = h.submit({ settings: withLora() }).jobIds[0]
    await waitFor(() => /Waiting for the LoRA list of only/.test(h.job(id).waitReason ?? ''))
    await waitFor(() => h.job(id).state === 'queued')
    expect(reads).toBe(1)
  })
})

describe('a result over a slow line', () => {
  async function serve(parts: number, everyMs: number, stopAfter = parts): Promise<string> {
    const srv = createServer((_req, res) => {
      res.writeHead(200, { 'Content-Length': parts * 1000 })
      let n = 0
      const t = setInterval(() => {
        if (n < stopAfter) res.write(Buffer.alloc(1000, ++n))
        if (n === parts) {
          clearInterval(t)
          res.end()
        }
      }, everyMs)
      res.on('close', () => clearInterval(t))
    })
    web.push(srv)
    await new Promise<void>((r) => srv.listen(0, '127.0.0.1', r))
    return `http://127.0.0.1:${(srv.address() as AddressInfo).port}`
  }
  const file = { filename: 'x.mp4', subfolder: '', type: 'output' }

  it('arrives whole although it takes longer than the timeout', async () => {
    const client = createComfyClient(await serve(20, 100), { longTimeoutMs: 1000 })
    const bytes = await client.fetchFile(file)
    expect(bytes?.length).toBe(20_000)
    expect([bytes?.[0], bytes?.[19_999]]).toEqual([1, 20])
  })

  it('is given up when nothing more arrives', async () => {
    const client = createComfyClient(await serve(20, 10, 3), { longTimeoutMs: 300 })
    await expect(client.fetchFile(file)).rejects.toThrow(/No answer from/)
  })
})

describe('cancelling many jobs', () => {
  async function running(count: number): Promise<{ h: Harness; batchId: string; jobIds: string[] }> {
    const h = harness()
    await h.scheduler.start()
    const r = h.submit({ count })
    await waitFor(() => h.job(r.jobIds[0]).state === 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h.fakes[0].log.queued.length === 2) // one runs, one is next
    return { h, ...r }
  }
  const ways: [string, (x: Awaited<ReturnType<typeof running>>) => Promise<void>][] = [
    ['cancelAll', ({ h }) => h.scheduler.cancelAll()],
    ['cancelBatch', ({ h, batchId }) => h.scheduler.cancelBatch(batchId)],
    ['a list of jobs', ({ h, jobIds }) => h.scheduler.cancel(jobIds)]
  ]
  it.each(ways)('%s sends nothing more and saves the list once', async (_name, cancel) => {
    const x = await running(30)
    const { h } = x
    await wait(300) // let the saves of the start pass
    disk.saves = 0
    const done = cancel(x)
    expect(states(h, 'cancelled')).toBe(30) // all in one step
    expect(disk.saves).toBe(1)
    expect(JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')).stops).toHaveLength(2)
    await done
    await wait(100)
    expect(h.fakes[0].log.queued).toHaveLength(2)
    expect(h.fakes[0].running).toEqual([])
    expect(h.fakes[0].pending).toEqual([])
  })

  it('goes on with the jobs of another batch', async () => {
    const { h, batchId } = await running(5)
    const other = h.submit({ count: 1 }).jobIds[0]
    await h.scheduler.cancelBatch(batchId)
    await h.scheduler.refresh()
    await waitFor(() => h.job(other).state === 'queued')
  })
})

describe('the notices of the job list', () => {
  it('copies a job that has ended only once', async () => {
    const h = harness()
    h.fakes[0].online = false
    await h.scheduler.start()
    const [a, b] = h.submit({ count: 2 }).jobIds
    const before = h.job(a)
    await h.scheduler.cancel(a)
    expect(before.state).toBe('waiting') // an earlier copy does not change
    expect(h.job(a).state).toBe('cancelled')
    expect(h.job(a)).toBe(h.job(a))
    expect(h.job(b)).not.toBe(h.job(b))
  })

  it('come less often when one takes long, and the last state still arrives', async () => {
    const h = harness()
    const seen: Job[][] = []
    h.jobsSeen.push = (...lists) => {
      const until = Date.now() + 100
      while (Date.now() < until) {
        /* a long list on its way to the window */
      }
      return seen.push(...lists)
    }
    await h.scheduler.start()
    const id = h.submit({}).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued')
    const promptId = h.fakes[0].startNext() as string
    seen.length = 0
    const end = Date.now() + 1800
    let value = 0
    while (Date.now() < end) {
      h.fakes[0].progress(promptId, ++value, 10_000)
      await wait(10)
    }
    expect(seen.length).toBeLessThanOrEqual(3) // five a second would be six or more
    await waitFor(() => seen.at(-1)?.[0].progress?.value === value)
  })
})

describe('the library index', () => {
  /** Files `count` pictures and returns the harness and their ids. */
  async function filled(count: number): Promise<{ h: Harness; ids: string[] }> {
    const h = harness()
    const ids: string[] = []
    for (let i = 0; i < count; i++) ids.push((await h.library.add(result(i))).id)
    return { h, ids }
  }
  const jobOf = (i: number): Job => ({
    id: `20261209-140507-${String(i).padStart(4, '0')}`,
    batchId: 'b',
    index: i,
    settings: makeSettings(),
    sentPrompt: '',
    state: 'collecting',
    createdAt: 1,
    finishedAt: new Date(2026, 11, 9, 14, 5, i).getTime(),
    resultIds: []
  })
  const result = (i: number): Parameters<Harness['library']['add']>[0] => ({
    job: jobOf(i),
    outputIndex: 1,
    bytes: makePng(8, 8, i),
    ext: 'png',
    apiPrompt: {},
    server: { id: 's', name: 's', url: 'http://127.0.0.1:8188' },
    recipeLabel: '',
    family: ''
  })

  it('a rebuild lets the app go on, shows the old list meanwhile, and loses no change made during it', async () => {
    const { h, ids } = await filled(20)
    const items = h.library.query({}).items
    const gone = items.find((it) => it.id === ids[7])!
    rmSync(gone.file)
    rmSync(gone.sidecar)
    let clock = 0
    vi.spyOn(performance, 'now').mockImplementation(() => (clock += 50)) // every file uses its slice up
    let finished = false
    const rebuilt = h.library.rebuild().then((r) => {
      finished = true
      return r
    })
    let turns = 0
    const seen = new Set<number>()
    let rated: Promise<unknown> | undefined
    let added: Promise<unknown> | undefined
    while (!finished) {
      await new Promise((r) => setImmediate(r))
      if (finished) break
      seen.add(h.library.query({}).total)
      if (++turns === 5) {
        rated = h.library.setRating(ids[3], 5)
        added = h.library.add(result(30))
      }
    }
    expect(turns).toBeGreaterThan(15)
    expect(seen).toEqual(new Set([20]))
    expect((await rebuilt).items).toBe(19)
    await Promise.all([rated, added])
    expect(h.library.get(ids[3])?.rating).toBe(5)
    expect(h.library.get(ids[7])).toBeNull()
    expect(h.library.query({}).total).toBe(20) // 19 and the new one
  })

  it('closing during a rebuild ends it with an error, not with a damaged index', async () => {
    const { h } = await filled(5)
    let clock = 0
    vi.spyOn(performance, 'now').mockImplementation(() => (clock += 50))
    const rebuilt = h.library.rebuild()
    const failed = expect(rebuilt).rejects.toThrow(/library is closed/)
    await new Promise((r) => setImmediate(r))
    h.library.close()
    await failed
  })

  it('a rebuild cut off by closing the app is done at the next start: the list of the old folder does not stay', async () => {
    const { h, ids } = await filled(5)
    await h.library.rebuild() // the index counts as current
    const gone = h.library.get(ids[2])!
    let clock = 0
    const slow = vi.spyOn(performance, 'now').mockImplementation(() => (clock += 50))
    const failed = expect(h.library.rebuild()).rejects.toThrow(/library is closed/)
    await new Promise((r) => setImmediate(r))
    h.library.close()
    await failed
    slow.mockRestore()
    rmSync(gone.file)
    rmSync(gone.sidecar)
    const h2 = restart(h)
    expect(h2.library.query({}).total).toBe(4)
  })

  it('a start with a picture half filed looks at that picture only, and keeps a job queued during the start', async () => {
    const { h } = await filled(3)
    await h.library.rebuild() // the index counts as current: the next start does not read the whole folder
    const job = { ...jobOf(1), serverId: 'test:only', promptId: 'p-1' }
    h.close(true)
    open.splice(open.indexOf(h), 1)
    writeFileSync(join(h.appData, 'jobs.json'), JSON.stringify({ version: 1, jobs: [job], speeds: {}, built: {} }))
    const db = new DatabaseSync(join(h.appData, 'library.sqlite'))
    db.exec('DELETE FROM items')
    db.close()
    const h2 = harness({ fakes: h.fakes, dirs: { root: h.root, appData: h.appData } })
    const rebuild = vi.spyOn(h2.library, 'rebuild')
    const started = h2.scheduler.start()
    const mine = h2.submit({}).jobIds[0] // the window is open already
    await started
    expect(rebuild).not.toHaveBeenCalled()
    expect(h2.library.query({}).items.map((i) => i.jobId)).toEqual([job.id])
    expect(h2.job(mine)).toBeTruthy()
  })
})

describe('the people file with one entry that cannot be used', () => {
  const good = (dir: string, n: number): Record<string, unknown> => ({ id: `p${n}`, name: `person ${n}`, photos: [join(dir, `${n}.png`)], bodyPhotos: [] })
  function damaged(): { dir: string; file: string; text: string } {
    const dir = temp()
    const file = join(dir, 'likeness-people.json')
    const text = JSON.stringify({ version: 1, people: [good(dir, 1), { ...good(dir, 2), photos: [] }, good(dir, 3)] })
    writeFileSync(file, text)
    return { dir, file, text }
  }

  it('keeps the others at every start, and a copy of the file', () => {
    const { dir, text } = damaged()
    for (let run = 0; run < 3; run++) expect(createPeopleStore(dir).list().map((p) => p.id)).toEqual(['p1', 'p3'])
    const copies = readdirSync(dir).filter((f) => f.endsWith('.bad'))
    expect(copies).toHaveLength(1)
    expect(readFileSync(join(dir, copies[0]), 'utf8')).toBe(text)
  })

  it('is left as it is while no copy can be made', () => {
    const { dir, file, text } = damaged()
    disk.bad = 2 // at the start, and at the first save
    const store = createPeopleStore(dir)
    expect(store.list()).toHaveLength(2)
    expect(() => store.set([])).toThrow(/nothing was saved/)
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(store.list()).toHaveLength(2)
    store.set([])
    expect(readdirSync(dir).filter((f) => f.endsWith('.bad'))).toHaveLength(1)
  })
})

describe('the LoRA list', () => {
  it('reads a header again only when the file has changed', async () => {
    const comfyRoot = temp()
    const loraDir = join(comfyRoot, 'models', 'loras')
    mkdirSync(loraDir, { recursive: true })
    const names = ['a.safetensors', 'b.safetensors']
    for (const n of names) writeFileSync(join(loraDir, n), 'one')
    const read: string[] = []
    const cat = createLoraCatalog({
      appDataDir: temp(),
      readModelLibrary: () => [],
      readHeader: async (p) => {
        const text = readFileSync(p, 'utf8')
        read.push(text)
        return { keys: [text === 'one' ? 'x.lora_A.weight' : 'x.lokr_w1'], metadata: { ss_base_model: 'krea-2' }, headerHash: text }
      }
    })
    const server = {
      config: { id: 's', name: 's', url: 'http://127.0.0.1:8188', source: 'manual', enabled: true, comfyRoot },
      client: { listModels: async () => names, viewMetadata: async () => null }
    } as unknown as ServerHandle
    const first = await cat.list(server)
    expect(await cat.list(server)).toEqual(first)
    expect(first.map((l) => [l.adapter, l.family, l.familySource])).toEqual([['lora', 'krea2', 'notes'], ['lora', 'krea2', 'notes']])
    expect(read).toEqual(['one', 'one'])
    writeFileSync(join(loraDir, names[1]), 'two')
    const later = new Date(Date.now() + 60_000)
    utimesSync(join(loraDir, names[1]), later, later)
    expect((await cat.list(server)).map((l) => l.adapter)).toEqual(['lora', 'lokr'])
    expect(read).toEqual(['one', 'one', 'two'])
  })

  it('gives the same Model Library words for a whole list as for one file at a time', () => {
    const index = join(temp(), 'index.sqlite')
    const db = new DatabaseSync(index)
    db.exec('CREATE TABLE files (key TEXT PRIMARY KEY, side TEXT, path TEXT, sha256 TEXT, run TEXT); CREATE TABLE civitai (sha256 TEXT PRIMARY KEY, json TEXT)')
    const ins = db.prepare('INSERT INTO files VALUES (?, ?, ?, ?, ?)')
    ins.run('1', 'win', 'C:\\ComfyUI\\Models\\loras\\Ann.safetensors', 'aa', JSON.stringify({ trigger_word: 'ann, style' }))
    ins.run('2', 'wsl', '/c/models/loras/bob.safetensors', 'bb', null)
    ins.run('3', 'wsl', '/c/models/loras/BOB.safetensors', 'cc', JSON.stringify({ trigger_word: 'other' }))
    ins.run('4', 'win', 'C:\\ComfyUI\\Models\\loras\\\u00c4.safetensors', 'dd', JSON.stringify({ trigger_word: 'umlaut' }))
    db.prepare('INSERT INTO civitai VALUES (?, ?)').run('bb', JSON.stringify({ trained_words: ['bob'] }))
    db.close()
    const asked = [
      { winPath: 'c:/comfyui/models/loras/ann.safetensors' },
      { linuxPath: '/c/models/loras/bob.safetensors' },
      { linuxPath: '/c/models/loras/Bob.safetensors' },
      { winPath: 'C:\\ComfyUI\\models\\loras\\\u00e4.safetensors' },
      { sha256: 'CC' }
    ]
    const want = [['ann', 'style'], ['bob'], [], [], ['other']]
    expect(readModelLibraryTriggersOf(index, asked)).toEqual(want)
    expect(asked.map((q) => readModelLibraryTriggers(index, q))).toEqual(want)
    expect(readModelLibraryTriggersOf(join(index, 'none'), asked)).toEqual([[], [], [], [], []])
  })
})

describe('a stored picture that is locked for a moment', () => {
  it('is not taken for a missing one', async () => {
    const dir = temp()
    const store = createInputStore({
      appDataDir: dir,
      getSettings: () => ({ libraryDir: dir }) as never,
      decodeImage: () => ({ width: 64, height: 64 }),
      toPng: () => null
    })
    const png = makePng(64, 64)
    const { ref } = await store.add(png, 'image')
    disk.busy = 1
    await expect(store.read(ref)).rejects.toThrow(/EBUSY/)
    expect((await store.read(ref))?.length).toBe(png.length)
    rmSync(store.path(ref) as string)
    expect(await store.read(ref)).toBeNull()
  })
})
