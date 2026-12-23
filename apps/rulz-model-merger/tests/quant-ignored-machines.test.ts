import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VAST, type QuantMeasureRequest } from '@shared/quant'
import { addFavorite, addIgnored, ignoredFilePath, machineIdOf, readMachines, removeFavorite, removeIgnored } from '../src/main/quant/ignoredMachines'
import { buildJobJson } from '../src/main/quant/measure'
import { parseVastOffer, vastJobBlocks } from '../src/main/quant/vast'

const hooks = vi.hoisted(() => ({
  rename: null as null | ((from: string, to: string) => void),
  failTokenWrite: false,
  /** So many opens of the lock file fail as Windows does while that file is being deleted. */
  denyLock: 0
}))
vi.mock('node:fs/promises', async (orig) => {
  const real = await orig<typeof import('node:fs/promises')>()
  return {
    ...real,
    rename: async (from: string, to: string) => {
      hooks.rename?.(String(from), String(to))
      return real.rename(from, to)
    },
    open: async (...args: Parameters<typeof real.open>) => {
      if (hooks.denyLock > 0 && String(args[0]).endsWith('.lock')) {
        hooks.denyLock--
        throw Object.assign(new Error(`EPERM: operation not permitted, open '${String(args[0])}'`), { code: 'EPERM' })
      }
      const h = await real.open(...args)
      if (hooks.failTokenWrite && String(args[0]).endsWith('.lock')) h.writeFile = (async () => { throw new Error('disk full') }) as typeof h.writeFile
      return h
    }
  }
})

let dir: string
let file: string
let savedEnv: string | undefined
const fast = { retryMs: 5 }
const text = (): string => readFileSync(file, 'utf8')
const ids = (l: Array<{ machineId: number }>): number[] => l.map((m) => m.machineId).sort((a, b) => a - b)
const ignoredIds = (): number[] => ids(readMachines().ignored)
const favoriteIds = (): number[] => ids(readMachines().favorites)

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-ignore-'))
  file = join(dir, 'sub', 'vast-machines.json')
  savedEnv = process.env.RULZ_VAST_MACHINES_FILE
  process.env.RULZ_VAST_MACHINES_FILE = file
})
afterEach(() => {
  if (savedEnv === undefined) delete process.env.RULZ_VAST_MACHINES_FILE
  else process.env.RULZ_VAST_MACHINES_FILE = savedEnv
  rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('ignored vast.ai machines: file', () => {
  it('uses RULZ_VAST_MACHINES_FILE when set', () => {
    expect(ignoredFilePath()).toBe(file)
  })

  it('missing file is an empty list without an error', () => {
    expect(readMachines()).toMatchObject({ ignored: [], favorites: [], error: null })
  })

  it('round trip: add, read, remove; folder is made on first write', async () => {
    const l = await addIgnored({ machineId: 12345, note: ' slow download ', gpu: 'RTX 4090', hostId: 678 })
    expect(l.error).toBeNull()
    expect(l.ignored).toHaveLength(1)
    expect(l.ignored[0]).toMatchObject({ machineId: 12345, note: 'slow download', app: 'model-merger', gpu: 'RTX 4090', hostId: 678 })
    expect(l.ignored[0].added).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/)
    const raw = JSON.parse(text())
    expect(raw.version).toBe(1)
    expect(raw.ignored['12345'].host_id).toBe(678)
    expect(text().startsWith('{\n  "version": 1')).toBe(true)
    expect(text().charCodeAt(0)).not.toBe(0xfeff)
    expect(ignoredIds()).toEqual([12345])
    const r = await removeIgnored(12345)
    expect(r.ignored).toEqual([])
    expect(readdirSync(join(dir, 'sub'))).toEqual(['vast-machines.json'])
  })

  it('keeps unknown fields, unknown top-level keys and entries it does not understand', async () => {
    mkdirSync(join(dir, 'sub'))
    const original = {
      version: 1,
      extra: { a: 1 },
      ignored: { '7': { added: '2026-01-01T00:00:00Z', note: 'x', future: [1, 2] }, abc: { added: 'z' }, '0': { added: 'z' } }
    }
    writeFileSync(file, JSON.stringify(original))
    await addIgnored({ machineId: 8 })
    const raw = JSON.parse(text())
    expect(raw.extra).toEqual({ a: 1 })
    expect(raw.ignored['7']).toEqual(original.ignored['7'])
    expect(raw.ignored.abc).toEqual({ added: 'z' })
    expect(raw.ignored['0']).toEqual({ added: 'z' })
    expect(readMachines().ignored.map((m) => m.machineId).sort()).toEqual([7, 8])
    await removeIgnored(8)
    expect(JSON.parse(text()).ignored['7']).toEqual(original.ignored['7'])
  })

  it('id 0, negative and non-integers are never stored and never match', async () => {
    for (const bad of [0, -3, 1.5, NaN, '12abc', '', null, undefined, Infinity]) {
      await expect(addIgnored({ machineId: bad as never })).rejects.toThrow(/not valid/)
    }
    expect(existsSync(file)).toBe(false)
    expect(machineIdOf('0')).toBeNull()
    expect(machineIdOf(' 5')).toBeNull()
  })

  it('string keys count as integers', () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '12345': { added: '2026-01-01T00:00:00Z' }, '-4': { added: 'x' }, '1.5': { added: 'x' }, '0': { added: 'x' } } }))
    expect(ignoredIds()).toEqual([12345])
  })

  it('adding a listed machine keeps added and other fields; note changes only with a new non-empty note', async () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '5': { added: '2020-02-02T02:02:02Z', note: 'old', app: 'rulz-trainer', gpu: 'RTX 3090' } } }))
    await addIgnored({ machineId: 5, note: '' })
    expect(JSON.parse(text()).ignored['5']).toEqual({ added: '2020-02-02T02:02:02Z', note: 'old', app: 'rulz-trainer', gpu: 'RTX 3090' })
    await addIgnored({ machineId: 5, note: 'new' })
    expect(JSON.parse(text()).ignored['5']).toEqual({ added: '2020-02-02T02:02:02Z', note: 'new', app: 'rulz-trainer', gpu: 'RTX 3090' })
  })

  it('cuts a note at 200 characters', async () => {
    await addIgnored({ machineId: 9, note: 'n'.repeat(300) })
    expect(readMachines().ignored[0].note).toHaveLength(200)
  })

  it('damaged file: empty list plus an error for reading; writes are refused and the file is unchanged', async () => {
    mkdirSync(join(dir, 'sub'))
    for (const bad of ['{not json', '[]', '"x"', '{"version":"1"}', '{"version":1,"ignored":[1]}', '{"version":1,"favorites":"x"}']) {
      writeFileSync(file, bad)
      const r = readMachines()
      expect(r.ignored).toEqual([])
      expect(r.error).toMatch(/could not be read/)
      expect(ignoredIds()).toEqual([])
      await expect(addIgnored({ machineId: 1 })).rejects.toThrow(/nothing was changed/)
      await expect(removeIgnored(1)).rejects.toThrow(/nothing was changed/)
      expect(text()).toBe(bad)
    }
    expect(existsSync(`${file}.lock`)).toBe(false)
    expect(readdirSync(join(dir, 'sub'))).toEqual(['vast-machines.json'])
  })

  it('newer version is refused for writing and empty for reading', async () => {
    mkdirSync(join(dir, 'sub'))
    const newer = JSON.stringify({ version: 2, ignored: { '3': { added: 'x' } } })
    writeFileSync(file, newer)
    expect(readMachines()).toMatchObject({ ignored: [], favorites: [], error: expect.stringMatching(/newer/) })
    await expect(addIgnored({ machineId: 4 })).rejects.toThrow(/newer/)
    expect(text()).toBe(newer)
  })

  it('takes a stale lock', async () => {
    mkdirSync(join(dir, 'sub'))
    const lock = `${file}.lock`
    writeFileSync(lock, '1')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const l = await addIgnored({ machineId: 11 }, fast)
    expect(l.ignored.map((m) => m.machineId)).toEqual([11])
    expect(existsSync(lock)).toBe(false)
  })

  it('a live lock times out, changes nothing and is left alone', async () => {
    mkdirSync(join(dir, 'sub'))
    const lock = `${file}.lock`
    writeFileSync(lock, '1')
    await expect(addIgnored({ machineId: 11 }, { retryMs: 5, lockWaitMs: 60 })).rejects.toThrow(/in use/)
    expect(existsSync(file)).toBe(false)
    expect(existsSync(lock)).toBe(true)
  })

  it('favorite round trip keeps dph; re-starring keeps added and dph', async () => {
    const l = await addFavorite({ machineId: 23456, note: 'fast', gpu: '2x RTX 5090', dph: 0.8234567 })
    expect(l.favorites[0]).toMatchObject({ machineId: 23456, note: 'fast', gpu: '2x RTX 5090', dph: 0.8235, app: 'model-merger' })
    expect(JSON.parse(text()).favorites['23456'].dph).toBe(0.8235)
    const added = l.favorites[0].added
    await addFavorite({ machineId: 23456, note: '', dph: 9 })
    expect(readMachines().favorites[0]).toMatchObject({ added, dph: 0.8235, note: 'fast' })
    expect(favoriteIds()).toEqual([23456])
    expect((await removeFavorite(23456)).favorites).toEqual([])
  })

  it('a machine is on one list only, whichever way it moves', async () => {
    await addFavorite({ machineId: 5, dph: 1 })
    let l = await addIgnored({ machineId: 5 })
    expect(l.favorites).toEqual([])
    expect(l.ignored.map((m) => m.machineId)).toEqual([5])
    l = await addFavorite({ machineId: 5, dph: 1 })
    expect(l.ignored).toEqual([])
    expect(l.favorites.map((m) => m.machineId)).toEqual([5])
    expect(JSON.parse(text()).ignored).toEqual({})
  })

  it('a machine in both lists of the file reads as ignored', () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '5': { added: 'x' } }, favorites: { '5': { added: 'x' }, '6': { added: 'x', dph: 2 } } }))
    expect(ignoredIds()).toEqual([5])
    expect(favoriteIds()).toEqual([6])
  })

  it('the old file name is not used', () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(join(dir, 'sub', 'vast-ignored-machines.json'), JSON.stringify({ version: 1, machines: { '5': { added: 'x' } } }))
    expect(ignoredIds()).toEqual([])
    expect(ignoredFilePath().endsWith('vast-ignored-machines.json')).toBe(false)
    delete process.env.RULZ_VAST_MACHINES_FILE
    expect(ignoredFilePath().endsWith('vast-machines.json')).toBe(true)
    expect(ignoredFilePath().endsWith('vast-ignored-machines.json')).toBe(false)
  })

  it('a stale lock is taken over by rename, not deleted by its own name', async () => {
    mkdirSync(join(dir, 'sub'))
    const lock = `${file}.lock`
    writeFileSync(lock, 'someone-else')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const renames: string[] = []
    hooks.rename = (from, to) => renames.push(`${from}>${to}`)
    try {
      await addIgnored({ machineId: 31 }, fast)
    } finally {
      hooks.rename = null
    }
    expect(ignoredIds()).toEqual([31])
    expect(renames.some((r) => r.startsWith(`${lock}>${lock}.stale-`))).toBe(true)
    expect(readdirSync(join(dir, 'sub'))).toEqual(['vast-machines.json'])
  })

  it('a stale lock that can never be renamed gives up after the wait instead of hanging', async () => {
    mkdirSync(join(dir, 'sub'))
    const lock = `${file}.lock`
    writeFileSync(lock, 'someone-else')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    hooks.rename = () => {
      throw Object.assign(new Error('sharing violation'), { code: 'EBUSY' })
    }
    const started = Date.now()
    try {
      await expect(addIgnored({ machineId: 32 }, { retryMs: 20, lockWaitMs: 300 })).rejects.toThrow(/in use by another program/)
    } finally {
      hooks.rename = null
    }
    expect(Date.now() - started).toBeLessThan(5000)
    expect(readFileSync(lock, 'utf8')).toBe('someone-else')
  })

  it('a fresh lock that replaced the stale one just before our rename is put back, and we wait instead of writing', async () => {
    mkdirSync(join(dir, 'sub'))
    const before = JSON.stringify({ version: 1 })
    writeFileSync(file, before)
    const lock = `${file}.lock`
    writeFileSync(lock, 'dead-app')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    let raced = false
    hooks.rename = (from, to) => {
      if (raced || !to.includes('.stale-')) return
      raced = true
      rmSync(from) // another program took the stale lock over first ...
      writeFileSync(from, 'other-app') // ... and made its own fresh lock
    }
    try {
      await expect(addIgnored({ machineId: 33 }, { retryMs: 5, lockWaitMs: 200 })).rejects.toThrow(/in use by another program/)
    } finally {
      hooks.rename = null
    }
    expect(raced).toBe(true)
    expect(readFileSync(lock, 'utf8')).toBe('other-app')
    expect(text()).toBe(before)
    expect(readdirSync(join(dir, 'sub')).filter((n) => n.includes('.stale-'))).toEqual([])
  })

  it('release does not delete a lock whose token is not ours', async () => {
    const lock = `${file}.lock`
    // while our write is under way another program takes the lock over
    hooks.rename = (_from, to) => {
      if (to === file) writeFileSync(lock, 'other-program-token')
    }
    try {
      await addIgnored({ machineId: 32 }, fast)
    } finally {
      hooks.rename = null
    }
    expect(ignoredIds()).toEqual([32])
    expect(readFileSync(lock, 'utf8')).toBe('other-program-token')
  })

  it('a failed write of the token removes the lock again', async () => {
    hooks.failTokenWrite = true
    try {
      await expect(addIgnored({ machineId: 33 }, fast)).rejects.toThrow(/disk full/)
    } finally {
      hooks.failTokenWrite = false
    }
    expect(existsSync(`${file}.lock`)).toBe(false)
    expect(existsSync(file)).toBe(false)
  })

  it('invalid UTF-8 makes the file damaged: empty read plus error, writes refused, file unchanged', async () => {
    mkdirSync(join(dir, 'sub'))
    const bytes = Buffer.concat([Buffer.from('{"version":1,"ignored":{"5":{"added":"x","note":"a'), Buffer.from([0xff, 0xfe]), Buffer.from('b"}}}')])
    writeFileSync(file, bytes)
    const r = readMachines()
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/UTF-8/)
    await expect(addIgnored({ machineId: 6 })).rejects.toThrow(/UTF-8/)
    await expect(removeFavorite(5)).rejects.toThrow(/UTF-8/)
    expect(readFileSync(file).equals(bytes)).toBe(true)
  })

  it('keys of only digits count ("012" is 12); marking and unmarking change every spelling', async () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '012': { added: 'x', note: 'old' } }, favorites: { '0012': { added: 'y' }, '13': { added: 'z' } } }))
    expect(ignoredIds()).toEqual([12])
    expect(favoriteIds()).toEqual([13])
    let l = await addFavorite({ machineId: 12, dph: 1 })
    expect(l.ignored).toEqual([])
    expect(l.favorites.map((m) => m.machineId).sort()).toEqual([12, 13])
    expect(Object.keys(JSON.parse(text()).ignored)).toEqual([])
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '012': { added: 'x' }, '12': { added: 'x' } } }))
    expect(readMachines().ignored).toHaveLength(1)
    l = await removeIgnored(12)
    expect(l.ignored).toEqual([])
    expect(JSON.parse(text()).ignored).toEqual({})
  })

  it('entries whose value is not an object are skipped by readers and kept by writers', async () => {
    mkdirSync(join(dir, 'sub'))
    writeFileSync(file, JSON.stringify({ version: 1, ignored: { '5': null, '6': 'x', '7': [1] }, favorites: { '5': { added: 'a' } } }))
    expect(ignoredIds()).toEqual([])
    expect(favoriteIds()).toEqual([5]) // a null ignored entry does not decide favorite-vs-ignored
    await addIgnored({ machineId: 99 })
    const raw = JSON.parse(text())
    expect(raw.ignored['5']).toBeNull()
    expect(raw.ignored['6']).toBe('x')
    expect(raw.ignored['7']).toEqual([1])
    // marking that machine replaces its non-object value
    await addIgnored({ machineId: 5 })
    expect(JSON.parse(text()).ignored['5']).toMatchObject({ app: 'model-merger' })
  })

  it('a lock file that is just being deleted ("no permission" on Windows) is waited for; a folder that stays closed says why', async () => {
    hooks.denyLock = 3
    await addIgnored({ machineId: 71 }, { retryMs: 5, lockWaitMs: 2000 })
    expect(hooks.denyLock).toBe(0)
    expect(ignoredIds()).toContain(71)
    hooks.denyLock = Number.MAX_SAFE_INTEGER
    try {
      await expect(addIgnored({ machineId: 72 }, { retryMs: 5, lockWaitMs: 60 })).rejects.toThrow(/could not be locked: EPERM/)
    } finally {
      hooks.denyLock = 0
    }
    expect(ignoredIds()).not.toContain(72)
  })

  it('two adds at once both land', async () => {
    await Promise.all([addIgnored({ machineId: 21 }, fast), addIgnored({ machineId: 22 }, fast), addIgnored({ machineId: 23 }, fast)])
    expect(ignoredIds()).toEqual([21, 22, 23])
  })
})

describe('ignored vast.ai machines: job.json', () => {
  const req: QuantMeasureRequest = {
    ...DEFAULT_MEASURE,
    source: 'x.safetensors',
    workflowPath: 'C:\\w.json',
    prompts: ['a fox'],
    seeds: [1],
    device: { kind: 'gpu', index: 0 },
    target: 'vast',
    vast: { ...DEFAULT_VAST }
  }
  const parts = { name: 'measure-x', modelPath: '/m/x.safetensors', modelNode: '1', extraFiles: [], runDir: '/r', comfyRoot: '' }

  it('a vast job gets ignore_machines (sorted, unique, valid ids only)', () => {
    const job = buildJobJson(req, parts, false, [30, 12345, 30, 0, -1, 1.5])
    expect(job.ignore_machines).toEqual([30, 12345])
    expect(job.target).toBe('vast')
  })

  it('favorite_machines goes into job.json and never holds an ignored id', () => {
    const job = buildJobJson(req, parts, false, [7], [9, 7, 8, 9, 0])
    expect(job.favorite_machines).toEqual([8, 9])
    expect(buildJobJson(req, parts, false).favorite_machines).toEqual([])
  })

  it('no ignored machines gives an empty list; a local job has no key', () => {
    expect(buildJobJson(req, parts, false).ignore_machines).toEqual([])
    expect(vastJobBlocks(req).ignore_machines).toEqual([])
    const local = buildJobJson({ ...req, target: 'local', vast: null }, parts, false, [5])
    expect('ignore_machines' in local).toBe(false)
  })

  it('the offer line carries the machine id and still parses without it', () => {
    const base = 'Offer 99: RTX 5090, $0.412/hour; estimate 1.20 hours, $0.49 (limit $5.00)'
    expect(parseVastOffer(base)?.machineId).toBeUndefined()
    expect(parseVastOffer(`${base}, machine 4321`)).toMatchObject({ offerId: '99', machineId: 4321, gpuName: 'RTX 5090', capUsd: 5 })
  })
})
