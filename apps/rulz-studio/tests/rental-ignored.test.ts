// src/main/rental/ignoredMachines.ts against docs/vast-ignore-contract.md, and the offer search that uses it.
// Adapted from apps/rulz-llm-suite/tests/vast-ignore.test.ts.
import { promises as fsPromises } from 'node:fs'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync, existsSync, readdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RENTAL_OFFER_FILTER, type MachineLists, type RentalOffer } from '@shared/rental'
import { FAVORITE_PRICE_MARGIN, addFavorite, addIgnored, ignoreFilePath, pickWithFavorites, pinFavorites, removeFavorite, machineKey, readMachines, removeIgnored } from '../src/main/rental/ignoredMachines'
import { VastApi, VastApiError, type FetchLike } from '../src/main/rental/vastApi'

let dir = ''
let file = ''
const saved = process.env.RULZ_VAST_MACHINES_FILE
const fast = { lockWaitMs: 400, lockRetryMs: 20 }

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-ignore-'))
  file = join(dir, 'sub', 'vast-machines.json')
  process.env.RULZ_VAST_MACHINES_FILE = file
})
afterEach(() => {
  if (saved === undefined) delete process.env.RULZ_VAST_MACHINES_FILE
  else process.env.RULZ_VAST_MACHINES_FILE = saved
  rmSync(dir, { recursive: true, force: true })
})

describe('ignored machines file', () => {
  it('uses the override path, then the platform default', () => {
    expect(ignoreFilePath()).toBe(file)
    expect(ignoreFilePath({ APPDATA: 'C:\\Users\\x\\AppData\\Roaming' }, 'win32')).toMatch(/RulZ AI Tools Suite[\\/]vast-machines.json$/)
    expect(ignoreFilePath({ XDG_CONFIG_HOME: '/cfg' }, 'linux').replace(/\\/g, '/')).toBe('/cfg/rulz-ai-tools-suite/vast-machines.json')
    expect(ignoreFilePath({ RULZ_VAST_MACHINES_FILE: '  ' , APPDATA: 'C:\\a' }, 'win32')).toMatch(/RulZ AI Tools Suite/)
  })

  it('reads a missing file as empty without an error', async () => {
    expect(await readMachines()).toEqual({ ignored: [], favorites: [], error: null })
  })

  it('round-trips an add and a remove, creating the folder, with 2-space JSON and no BOM', async () => {
    const r = await addIgnored({ machineId: 12345, note: 'slow download', gpu: '2x RTX 4090', hostId: 678 })
    expect(r.error).toBeNull()
    expect(r.ignored).toHaveLength(1)
    expect(r.ignored[0]).toMatchObject({ machineId: 12345, note: 'slow download', app: 'rulz-studio', gpu: '2x RTX 4090', hostId: 678 })
    const text = readFileSync(file, 'utf8')
    expect(text.charCodeAt(0)).not.toBe(0xfeff)
    expect(text).toContain('\n  "version": 1')
    const json = JSON.parse(text)
    expect(json.ignored['12345'].added).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/)
    expect((await readMachines()).ignored.map((m) => m.machineId)).toEqual([12345])
    expect((await removeIgnored(12345)).ignored).toEqual([])
    expect((await readMachines()).ignored).toEqual([])
    expect(existsSync(`${file}.lock`)).toBe(false)
    expect(readdirSync(join(dir, 'sub')).filter((n) => n.includes('.tmp-'))).toEqual([])
  })

  it('keeps unknown fields, unknown top-level keys and other entries when it changes one entry', async () => {
    seed({
      version: 1,
      extra: { keep: true },
      ignored: {
        '7': { added: '2026-01-01T00:00:00Z', note: 'old', future_field: [1, 2], app: 'rulz-trainer' },
        '9': { added: '2026-01-02T00:00:00Z' }
      }
    })
    await addIgnored({ machineId: 11, note: '' })
    await removeIgnored(9)
    const json = JSON.parse(readFileSync(file, 'utf8'))
    expect(json.extra).toEqual({ keep: true })
    expect(json.ignored['7']).toEqual({ added: '2026-01-01T00:00:00Z', note: 'old', future_field: [1, 2], app: 'rulz-trainer' })
    expect(json.ignored['9']).toBeUndefined()
    expect(json.ignored['11'].app).toBe('rulz-studio')
  })

  it('adding a listed machine keeps its date and changes the note only when a new non-empty one is given', async () => {
    seed({ version: 1, ignored: { '7': { added: '2026-01-01T00:00:00Z', note: 'old', future_field: 1 } } })
    await addIgnored({ machineId: 7, note: '' })
    expect(JSON.parse(readFileSync(file, 'utf8')).ignored['7'].note).toBe('old')
    await addIgnored({ machineId: 7, note: 'new' })
    expect(JSON.parse(readFileSync(file, 'utf8')).ignored['7']).toEqual({ added: '2026-01-01T00:00:00Z', note: 'new', future_field: 1 })
  })

  it('never stores or matches machine id 0 or an invalid one, and reads string keys as integers', async () => {
    for (const bad of [0, -3, 1.5, Number.NaN, '12abc', null, undefined, 1e30]) {
      await expect(addIgnored({ machineId: bad as number })).rejects.toThrow(/not valid/)
      expect(machineKey(bad)).toBeNull()
    }
    expect(existsSync(file)).toBe(false)
    seed({ version: 1, ignored: { '0': { added: 'x' }, '-4': { added: 'x' }, abc: { added: 'x' }, '1.5': { added: 'x' }, '12345': { added: '2026-01-01T00:00:00Z' }, '8': 'not an object' } })
    const r = await readMachines()
    expect(r.error).toBeNull()
    expect(r.ignored.map((m) => m.machineId)).toEqual([12345])
    expect(machineKey('12345')).toBe(12345)
    await expect(removeIgnored(0)).rejects.toThrow()
  })

  it('refuses a note over 200 characters', async () => {
    await expect(addIgnored({ machineId: 5, note: 'x'.repeat(201) })).rejects.toThrow(/too long/)
    expect((await addIgnored({ machineId: 5, note: 'x'.repeat(200) })).ignored[0].note).toHaveLength(200)
  })

  it.each([
    ['not JSON', '{oops'],
    ['not an object', '[1,2]'],
    ['no version', '{"ignored":{}}'],
    ['ignored not an object', '{"version":1,"ignored":[]}']
  ])('a damaged file (%s) reads as empty with an error, and a write is refused leaving it unchanged', async (_n, text) => {
    seed(text)
    const r = await readMachines()
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/^The vast.ai machine list could not be read: /)
    await expect(addIgnored({ machineId: 3 })).rejects.toThrow(/left as it is/)
    await expect(removeIgnored(3)).rejects.toThrow(/left as it is/)
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(existsSync(`${file}.lock`)).toBe(false)
  })

  it('a newer version is refused for writing and reads as empty with an error', async () => {
    const text = JSON.stringify({ version: 2, ignored: { '3': { added: 'x' } } })
    seed(text)
    const r = await readMachines()
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/newer/)
    await expect(addIgnored({ machineId: 4 })).rejects.toThrow(/newer/)
    expect(readFileSync(file, 'utf8')).toBe(text)
  })

  it('takes over a stale lock (older than 30 s)', async () => {
    mkdirSync(join(dir, 'sub'), { recursive: true })
    const lock = `${file}.lock`
    writeFileSync(lock, '')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const r = await addIgnored({ machineId: 21 }, file, fast)
    expect(r.ignored.map((m) => m.machineId)).toEqual([21])
    expect(existsSync(lock)).toBe(false)
  })

  it('a live lock times out with a clear error and changes nothing', async () => {
    seed({ version: 1, ignored: {} })
    const before = readFileSync(file, 'utf8')
    const lock = `${file}.lock`
    writeFileSync(lock, '')
    const t0 = Date.now()
    await expect(addIgnored({ machineId: 22 }, file, { lockWaitMs: 250, lockRetryMs: 20 })).rejects.toThrow(/in use by another program/)
    expect(Date.now() - t0).toBeGreaterThanOrEqual(240)
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect(existsSync(lock)).toBe(true)
  })

  it('two adds at once both land', async () => {
    await Promise.all([addIgnored({ machineId: 31 }, file, { lockWaitMs: 3000 }), addIgnored({ machineId: 32 }, file, { lockWaitMs: 3000 })])
    expect((await readMachines()).ignored.map((m) => m.machineId)).toEqual([31, 32])
  })
})

describe('offer search skips ignored machines', () => {
  const raw = (id: number, machine: number): object => ({ id, machine_id: machine, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram: 32607, cpu_ram: 128_000, cuda_max_good: 13.2, dph_total: 0.5, reliability2: 0.99, inet_down: 900 })
  const fetchOf = (offers: object[]): FetchLike => async () => ({ status: 200, text: async () => JSON.stringify({ offers }) })
  const apiOf = (offers: object[], ignored?: VastApiIgnored): VastApi => new VastApi({ key: async () => 'k', fetch: fetchOf(offers), sleep: async () => undefined, ignored })
  type VastApiIgnored = () => Promise<MachineLists>
  const entry = (machineId: number): { machineId: number; added: string; note: string; app: string; gpu: string; hostId: number | null } => ({ machineId, added: '', note: '', app: '', gpu: '', hostId: null })

  it('returns kept and hidden offers separately, comparing machine ids as integers', async () => {
    await addIgnored({ machineId: 100 })
    const a = apiOf([raw(1, 100), raw(2, 101), raw(3, 100), raw(4, 0)], () => readMachines())
    const r = await a.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)
    expect(r.offers.map((o) => o.id)).toEqual([2, 4])
    expect(r.hidden.map((o) => o.id)).toEqual([1, 3])
    expect(r.ignoreError).toBeNull()
  })

  it('reads the list fresh at every search', async () => {
    const a = apiOf([raw(1, 100)], () => readMachines())
    expect((await a.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).offers).toHaveLength(1)
    await addIgnored({ machineId: 100 })
    expect((await a.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).hidden).toHaveLength(1)
    await removeIgnored(100)
    expect((await a.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).offers).toHaveLength(1)
  })

  it('a damaged list hides nothing and reports the error, a throwing reader does not crash the search', async () => {
    seed('{oops')
    const a = apiOf([raw(1, 100)], () => readMachines())
    const r = await a.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)
    expect(r.offers).toHaveLength(1)
    expect(r.ignoreError).toMatch(/could not be read/)
    const b = apiOf([raw(1, 100)], async () => {
      throw new Error('boom')
    })
    expect((await b.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).ignoreError).toMatch(/boom/)
  })

  it('the re-find by id before renting refuses an offer on an ignored machine, and finds others', async () => {
    const a = apiOf([raw(1, 100), raw(2, 101)], async () => ({ ignored: [entry(100)], favorites: [], error: null }))
    await expect(a.findOffer(1, DEFAULT_RENTAL_OFFER_FILTER)).rejects.toThrow(VastApiError)
    await expect(a.findOffer(1, DEFAULT_RENTAL_OFFER_FILTER)).rejects.toThrow('Hidden: this machine is on your ignored list. Un-ignore it to rent it.')
    expect((await a.findOffer(2, DEFAULT_RENTAL_OFFER_FILTER))?.id).toBe(2)
  })
})

function seed(content: unknown): void {
  mkdirSync(join(dir, 'sub'), { recursive: true })
  writeFileSync(file, typeof content === 'string' ? content : JSON.stringify(content, null, 2))
}

describe('favorite machines', () => {
  it('uses the new file name and never the old one', async () => {
    expect(ignoreFilePath({}, 'win32').endsWith('vast-machines.json')).toBe(true)
    expect(ignoreFilePath({ RULZ_VAST_IGNORE_FILE: join(dir, 'old.json') }, 'linux')).not.toContain('old.json')
    const old = join(dir, 'sub', 'vast-ignored-machines.json')
    mkdirSync(join(dir, 'sub'), { recursive: true })
    writeFileSync(old, JSON.stringify({ version: 1, machines: { '5': { added: 'x' } } }))
    expect((await readMachines()).ignored).toEqual([])
    await addIgnored({ machineId: 6 })
    expect(readFileSync(old, 'utf8')).toContain('"machines"')
    expect(readdirSync(join(dir, 'sub')).sort()).toEqual(['vast-ignored-machines.json', 'vast-machines.json'])
  })

  it('round-trips a favorite with dph and keeps its date and dph when starred again', async () => {
    const r = await addFavorite({ machineId: 23456, note: 'fast', gpu: '2x RTX 5090', hostId: 910, dph: 0.82 })
    expect(r.favorites[0]).toMatchObject({ machineId: 23456, note: 'fast', app: 'rulz-studio', gpu: '2x RTX 5090', hostId: 910, dph: 0.82 })
    const json = JSON.parse(readFileSync(file, 'utf8'))
    expect(json.favorites['23456'].dph).toBe(0.82)
    expect(json.ignored).toEqual({})
    const added = json.favorites['23456'].added
    await addFavorite({ machineId: 23456, note: 'faster', dph: 9 })
    const again = JSON.parse(readFileSync(file, 'utf8')).favorites['23456']
    expect(again).toMatchObject({ added, note: 'faster', dph: 0.82 })
    expect((await removeFavorite(23456)).favorites).toEqual([])
  })

  it('a machine is on one list only: each add removes it from the other, in one write', async () => {
    await addFavorite({ machineId: 40, dph: 1 })
    let r = await addIgnored({ machineId: 40 })
    expect(r.ignored.map((m) => m.machineId)).toEqual([40])
    expect(r.favorites).toEqual([])
    r = await addFavorite({ machineId: 40, dph: 1 })
    expect(r.favorites.map((m) => m.machineId)).toEqual([40])
    expect(r.ignored).toEqual([])
    const json = JSON.parse(readFileSync(file, 'utf8'))
    expect(Object.keys(json.ignored)).toEqual([])
  })

  it('a machine found in both lists reads as ignored', async () => {
    seed({ version: 1, ignored: { '8': { added: 'x' } }, favorites: { '8': { added: 'y', dph: 1 }, '9': { added: 'z', dph: 'bad' } } })
    const r = await readMachines()
    expect(r.ignored.map((m) => m.machineId)).toEqual([8])
    expect(r.favorites.map((m) => [m.machineId, m.dph])).toEqual([[9, null]])
  })

  const raw = (id: number, machine: number, dph: number): object => ({ id, machine_id: machine, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram: 32607, cpu_ram: 128_000, cuda_max_good: 13.2, dph_total: dph, reliability2: 0.99, inet_down: 900 })
  const apiOf = (offers: object[]): VastApi =>
    new VastApi({ key: async () => 'k', fetch: async () => ({ status: 200, text: async () => JSON.stringify({ offers }) }), sleep: async () => undefined, ignored: () => readMachines() })

  it('search pins favorites to the top, keeping the order inside each group, and flags them', async () => {
    await addFavorite({ machineId: 102 })
    await addFavorite({ machineId: 104 })
    await addIgnored({ machineId: 103 })
    const r = await apiOf([raw(1, 101, 0.3), raw(2, 102, 0.4), raw(3, 103, 0.5), raw(4, 104, 0.6), raw(5, 105, 0.7)]).searchOffers(DEFAULT_RENTAL_OFFER_FILTER)
    expect(r.offers.map((o) => o.id)).toEqual([2, 4, 1, 5])
    expect(r.offers.map((o) => !!o.favorite)).toEqual([true, true, false, false])
    expect(r.hidden.map((o) => o.id)).toEqual([3])
  })

  const offer = (id: number, machineId: number, dollarsPerHour: number): RentalOffer => ({ id, machineId, dollarsPerHour }) as RentalOffer

  it('pins favorites in a plain list too', () => {
    expect(pinFavorites([offer(1, 1, 1), offer(2, 2, 1)], new Set([2])).map((o) => o.id)).toEqual([2, 1])
  })

  it('the automatic pick takes the cheapest favorite within 15 percent of the normal pick', () => {
    expect(FAVORITE_PRICE_MARGIN).toBe(0.15)
    const base = offer(1, 1, 1.0)
    const fav = new Set([2, 3])
    expect(pickWithFavorites([base, offer(2, 2, 1.1)], base, fav)?.id).toBe(2)
    expect(pickWithFavorites([base, offer(2, 2, 1.2)], base, fav)?.id).toBe(1)
    expect(pickWithFavorites([base, offer(2, 2, 1.15)], base, fav)?.id).toBe(2)
    expect(pickWithFavorites([base, offer(2, 2, 1.1), offer(3, 3, 1.05)], base, fav)?.id).toBe(3)
    expect(pickWithFavorites([base, offer(2, 4, 1.05)], base, fav)?.id).toBe(1)
    expect(pickWithFavorites([], null, fav)).toBeNull()
  })

  it('with a base price of 0 a favorite wins only at an equal or lower price', () => {
    const base = offer(1, 1, 0)
    expect(pickWithFavorites([base, offer(2, 2, 0)], base, new Set([2]))?.id).toBe(2)
    expect(pickWithFavorites([base, offer(2, 2, 0.01)], base, new Set([2]))?.id).toBe(1)
  })
})

describe('review fixes', () => {
  it('takes a stale lock over by renaming it, and never deletes a lock by its own name', async () => {
    mkdirSync(join(dir, 'sub'), { recursive: true })
    const lock = `${file}.lock`
    writeFileSync(lock, 'someone-elses-token')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const names: string[] = []
    const real = fsPromises.rename
    const spy = vi.spyOn(fsPromises, 'rename').mockImplementation(async (a, b) => {
      names.push(`${String(a)} -> ${String(b)}`)
      return real(a, b)
    })
    try {
      await addIgnored({ machineId: 51 }, file, fast)
    } finally {
      spy.mockRestore()
    }
    expect(names.some((n) => n.startsWith(lock) && /\.lock\.stale-\d+-[0-9a-f]+$/.test(n))).toBe(true)
    expect(readdirSync(join(dir, 'sub')).filter((n) => n.includes('.stale-'))).toEqual([])
    expect(existsSync(lock)).toBe(false)
  })

  it('a stale lock that can never be renamed gives up after the wait instead of hanging', async () => {
    mkdirSync(join(dir, 'sub'), { recursive: true })
    const lock = `${file}.lock`
    writeFileSync(lock, 'someone-elses-token')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const spy = vi.spyOn(fsPromises, 'rename').mockImplementation(async () => {
      throw Object.assign(new Error('sharing violation'), { code: 'EBUSY' })
    })
    const started = Date.now()
    try {
      await expect(addIgnored({ machineId: 52 }, file, { lockWaitMs: 300, lockRetryMs: 20 })).rejects.toThrow(/in use by another program/)
    } finally {
      spy.mockRestore()
    }
    expect(Date.now() - started).toBeLessThan(5000)
    expect(readFileSync(lock, 'utf8')).toBe('someone-elses-token')
  })

  it('a fresh lock that replaced the stale one just before our rename is put back, and we wait instead of writing', async () => {
    seed({ version: 1, ignored: {} })
    const before = readFileSync(file, 'utf8')
    const lock = `${file}.lock`
    writeFileSync(lock, 'dead-app')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    let raced = false
    const real = fsPromises.rename
    const spy = vi.spyOn(fsPromises, 'rename').mockImplementation(async (a, b) => {
      if (!raced && String(b).includes('.stale-')) {
        raced = true
        rmSync(String(a)) // another program took the stale lock over first ...
        writeFileSync(String(a), 'other-app') // ... and made its own fresh lock
      }
      return real(a, b)
    })
    try {
      await expect(addIgnored({ machineId: 56 }, file, { lockWaitMs: 250, lockRetryMs: 20 })).rejects.toThrow(/in use by another program/)
    } finally {
      spy.mockRestore()
    }
    expect(raced).toBe(true)
    expect(readFileSync(lock, 'utf8')).toBe('other-app')
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect(readdirSync(join(dir, 'sub')).filter((n) => n.includes('.stale-'))).toEqual([])
  })

  it('release leaves a lock alone when it holds another token', async () => {
    const lock = `${file}.lock`
    await addIgnored({ machineId: 52 }, file, {
      ...fast,
      afterLockCreate: async () => undefined
    })
    expect(existsSync(lock)).toBe(false)
    // Simulate a lock replaced during a slow write: the change itself swaps in a foreign lock.
    const real = fsPromises.rename
    const spy = vi.spyOn(fsPromises, 'rename').mockImplementation(async (a, b) => {
      if (String(b) === file) writeFileSync(lock, 'foreign-token')
      return real(a, b)
    })
    try {
      await addIgnored({ machineId: 53 }, file, fast)
    } finally {
      spy.mockRestore()
    }
    expect(readFileSync(lock, 'utf8')).toBe('foreign-token')
  })

  it('a failed token write deletes the fresh lock and fails', async () => {
    await expect(
      addIgnored({ machineId: 54 }, file, {
        ...fast,
        afterLockCreate: async () => {
          throw new Error('disk full')
        }
      })
    ).rejects.toThrow(/could not be locked: disk full/)
    expect(existsSync(`${file}.lock`)).toBe(false)
  })

  it('invalid UTF-8 inside a JSON string is a damaged file: empty read with error, write refused, file unchanged', async () => {
    mkdirSync(join(dir, 'sub'), { recursive: true })
    const bytes = Buffer.concat([Buffer.from('{"version":1,"ignored":{"7":{"added":"x","note":"a'), Buffer.from([0xff, 0xfe]), Buffer.from('b"}}}')])
    writeFileSync(file, bytes)
    const r = await readMachines()
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/not valid UTF-8/)
    await expect(addIgnored({ machineId: 55 })).rejects.toThrow(/left as it is/)
    await expect(removeFavorite(7)).rejects.toThrow(/left as it is/)
    expect(readFileSync(file).equals(bytes)).toBe(true)
  })

  it('entries whose value is not an object are skipped by readers and kept by writers', async () => {
    seed({ version: 1, ignored: { '123': null, '124': 'x', '125': { added: 'a' } }, favorites: { '123': { added: 'f', dph: 1 }, '126': [] } })
    const r = await readMachines()
    expect(r.ignored.map((m) => m.machineId)).toEqual([125])
    // "123": null in ignored does not decide: the favorite entry stays a favorite.
    expect(r.favorites.map((m) => m.machineId)).toEqual([123])
    await addIgnored({ machineId: 200 })
    const json = JSON.parse(readFileSync(file, 'utf8'))
    expect(json.ignored['123']).toBeNull()
    expect(json.ignored['124']).toBe('x')
    expect(json.favorites['126']).toEqual([])
  })

  it('keys that are only ASCII digits mean that machine, and marking changes every such key', async () => {
    expect(machineKey('012')).toBe(12)
    expect(machineKey(' 12')).toBeNull()
    expect(machineKey('0')).toBeNull()
    seed({ version: 1, ignored: { '012': { added: 'a' }, '12': { added: 'b' } } })
    expect((await readMachines()).ignored.map((m) => m.machineId)).toEqual([12, 12])
    await removeIgnored(12)
    expect(JSON.parse(readFileSync(file, 'utf8')).ignored).toEqual({})
  })

  it('marking a machine folds every key that means it into one, and keeps its date and unknown fields', async () => {
    seed({ version: 1, ignored: { '012': { added: 'a', future: 1 }, '12': null }, favorites: { '0012': { added: 'f' }, '13': { added: 'g' } } })
    await addIgnored({ machineId: 12, note: 'slow' })
    const json = JSON.parse(readFileSync(file, 'utf8'))
    expect(json.ignored).toEqual({ '12': { added: 'a', future: 1, note: 'slow' } })
    expect(json.favorites).toEqual({ '13': { added: 'g' } })
    // A damaged entry for the machine is replaced by a whole one.
    seed({ version: 1, ignored: { '7': 'x' } })
    await addIgnored({ machineId: 7 })
    expect(JSON.parse(readFileSync(file, 'utf8')).ignored['7']).toMatchObject({ app: 'rulz-studio', note: '' })
  })

  it('waits before the retry after it took a stale lock over', async () => {
    mkdirSync(join(dir, 'sub'), { recursive: true })
    const lock = `${file}.lock`
    writeFileSync(lock, 'dead-app')
    const old = new Date(Date.now() - 60_000)
    utimesSync(lock, old, old)
    const t0 = Date.now()
    await addIgnored({ machineId: 57 }, file, { lockWaitMs: 2000, lockRetryMs: 150 })
    expect(Date.now() - t0).toBeGreaterThanOrEqual(140)
  })

  it('reads a file with a byte order mark', async () => {
    seed(`${String.fromCharCode(0xfeff)}{"version":1,"ignored":{"5":{"added":"x"}}}`)
    const r = await readMachines()
    expect([r.error, r.ignored.map((m) => m.machineId)]).toEqual([null, [5]])
  })

  it('exactly +15% wins despite float rounding', () => {
    const o = (id: number, machineId: number, dollarsPerHour: number): RentalOffer => ({ id, machineId, dollarsPerHour }) as RentalOffer
    const base = o(1, 1, 0.1)
    expect(pickWithFavorites([base, o(2, 2, 0.115)], base, new Set([2]))?.id).toBe(2)
    expect(pickWithFavorites([base, o(2, 2, 0.1151)], base, new Set([2]))?.id).toBe(1)
  })
})
