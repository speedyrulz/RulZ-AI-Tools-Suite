// The shared vast.ai machine list (src/main/vastMachines.ts, docs/vast-ignore-contract.md). Every test works in its own
// temporary folder and passes that path in. The file layer is spied on and throws for any path outside that folder, so
// nothing here can reach the real list in the user's profile.
import { promises as fsPromises, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve, sep } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MACHINE_APP_ID, machineKey, machineListPath, MachineListError, readMachines, setIgnored } from '../src/main/vastMachines'

let dir = ''
let sub = ''
let file = ''
let lock = ''
/** Paths the module handed to the file layer (all inside `dir`, or the test throws). */
let touched: string[] = []
type Hook = (path: string) => void
/** Run before the real call, with its path; what they throw is what the module gets. */
const hooks: { rename?: (from: string, to: string) => void; link?: () => void; open?: Hook; mkdir?: Hook; readFile?: Hook; stat?: Hook; rm?: Hook } = {}
/** The text of a failed change: always a MachineListError, and never a path or a file system's own words. */
async function refusal(p: Promise<void>): Promise<string> {
  const e = await p.then(
    () => null,
    (x: unknown) => x
  )
  expect(e).toBeInstanceOf(MachineListError)
  const text = (e as Error).message
  plain(text)
  return text
}
function plain(text: string): void {
  for (const leak of ['rulz-machines-', 'vast-machines.json', '\\', tmpdir(), 'EPERM', 'EISDIR', 'ENOENT', 'secret-detail']) expect(text).not.toContain(leak)
}
const fileError = (code: string): Error => Object.assign(new Error(`${code}: secret-detail, open '${file}'`), { code })
const fast = { lockWaitMs: 400, lockRetryMs: 20 }
const ADD = (machineId: number, gpu = ''): { machineId: number; gpu: string; ignored: boolean } => ({ machineId, gpu, ignored: true })
const REMOVE = (machineId: number): { machineId: number; gpu: string; ignored: boolean } => ({ machineId, gpu: '', ignored: false })

function guard(p: unknown): void {
  const full = resolve(String(p))
  touched.push(full)
  if (full !== dir && !full.startsWith(dir + sep)) throw new Error(`test reached outside its folder: ${full}`)
}

beforeEach(() => {
  dir = resolve(mkdtempSync(join(tmpdir(), 'rulz-machines-')))
  sub = join(dir, 'sub')
  file = join(sub, 'vast-machines.json')
  lock = `${file}.lock`
  touched = []
  for (const k of Object.keys(hooks) as Array<keyof typeof hooks>) delete hooks[k]
  type Fn = (...a: unknown[]) => unknown
  const wrap = (name: 'readFile' | 'open' | 'mkdir' | 'stat' | 'rm'): void => {
    const real = fsPromises[name] as unknown as Fn
    vi.spyOn(fsPromises, name as 'readFile').mockImplementation((async (...a: unknown[]) => {
      guard(a[0])
      hooks[name]?.(String(a[0]))
      return real.apply(fsPromises, a)
    }) as never)
  }
  for (const n of ['readFile', 'open', 'mkdir', 'stat', 'rm'] as const) wrap(n)
  const realRename = fsPromises.rename as unknown as Fn
  vi.spyOn(fsPromises, 'rename').mockImplementation((async (a: unknown, b: unknown) => {
    guard(a)
    guard(b)
    hooks.rename?.(String(a), String(b))
    return realRename.call(fsPromises, a, b)
  }) as never)
  const realLink = fsPromises.link as unknown as Fn
  vi.spyOn(fsPromises, 'link').mockImplementation((async (a: unknown, b: unknown) => {
    guard(a)
    guard(b)
    hooks.link?.()
    return realLink.call(fsPromises, a, b)
  }) as never)
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true })
})

function seed(content: unknown): void {
  mkdirSync(sub, { recursive: true })
  writeFileSync(file, typeof content === 'string' || Buffer.isBuffer(content) ? content : JSON.stringify(content, null, 2))
}
const json = (): Record<string, any> => JSON.parse(readFileSync(file, 'utf8'))
const staleLock = (token: string): void => {
  mkdirSync(sub, { recursive: true })
  writeFileSync(lock, token)
  const old = new Date(Date.now() - 60_000)
  utimesSync(lock, old, old)
}
const leftovers = (): string[] => readdirSync(sub).filter((n) => n.includes('.tmp-') || n.includes('.stale-'))

describe('the file path', () => {
  it('uses the override, else the Windows path under the folder it is given', () => {
    expect(machineListPath({ RULZ_VAST_MACHINES_FILE: 'X:\\own\\list.json' }, 'C:\\Users\\x\\AppData\\Roaming')).toBe('X:\\own\\list.json')
    expect(machineListPath({}, 'C:\\Users\\x\\AppData\\Roaming').replace(/\\/g, '/')).toBe('C:/Users/x/AppData/Roaming/RulZ AI Tools Suite/vast-machines.json'.replace(/\\/g, '/'))
    expect(machineListPath({ RULZ_VAST_MACHINES_FILE: '   ' }, 'C:\\a').replace(/\\/g, '/')).toBe('C:/a/RulZ AI Tools Suite/vast-machines.json')
    expect(machineListPath({ RULZ_VAST_MACHINES_FILE: '' }, 'C:\\a').replace(/\\/g, '/')).toBe('C:/a/RulZ AI Tools Suite/vast-machines.json')
  })

  it('reads a machine id as a positive integer, also from a digit-only key', () => {
    expect(machineKey('12345')).toBe(12345)
    expect(machineKey('012')).toBe(12)
    expect(machineKey(7)).toBe(7)
    for (const bad of [0, -3, 1.5, Number.NaN, '12abc', ' 12', '0', '-4', '1.5', '', null, undefined, 1e30, {}]) expect(machineKey(bad)).toBeNull()
  })
})

describe('reading', () => {
  it('a missing file is two empty lists without an error, and nothing is created', async () => {
    expect(await readMachines(file)).toEqual({ ignored: [], favorites: [], error: null })
    expect(existsSync(sub)).toBe(false)
  })

  it('returns sorted machine ids, skipping bad keys and entries whose value is not an object', async () => {
    seed({ version: 1, ignored: { '9': { added: 'x' }, '0': { added: 'x' }, '-4': { added: 'x' }, abc: { added: 'x' }, '1.5': { added: 'x' }, '12345': { added: 'y' }, '8': 'not an object' }, favorites: { '3': { added: 'z', dph: 1 }, '2': { added: 'z' } } })
    expect(await readMachines(file)).toEqual({ ignored: [9, 12345], favorites: [2, 3], error: null })
  })

  it('a machine in both lists counts as ignored only', async () => {
    seed({ version: 1, ignored: { '8': { added: 'x' } }, favorites: { '8': { added: 'y' }, '9': { added: 'z' } } })
    expect(await readMachines(file)).toEqual({ ignored: [8], favorites: [9], error: null })
  })

  it('an ignored entry that is not an object does not decide, so the favorite stays', async () => {
    seed({ version: 1, ignored: { '123': null, '124': 'x', '125': { added: 'a' } }, favorites: { '123': { added: 'f' }, '126': [] } })
    expect(await readMachines(file)).toEqual({ ignored: [125], favorites: [123], error: null })
  })

  it('digit-only keys mean that machine, two keys for one machine count once', async () => {
    seed({ version: 1, ignored: { '012': { added: 'a' }, '12': { added: 'b' } } })
    expect((await readMachines(file)).ignored).toEqual([12])
  })

  it('either top-level map may be missing, and fields it does not know are ignored', async () => {
    seed({ version: 1, favorites: { '5': { added: 'a', future: { deep: true } } }, extra: 1 })
    expect(await readMachines(file)).toEqual({ ignored: [], favorites: [5], error: null })
  })

  it('reads a file that starts with a BOM', async () => {
    seed(Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(JSON.stringify({ version: 1, ignored: { '4': { added: 'x' } } }))]))
    expect(await readMachines(file)).toEqual({ ignored: [4], favorites: [], error: null })
  })

  it.each([
    ['not JSON', '{oops'],
    ['not an object', '[1,2]'],
    ['a version that is no number', '{"version":"1","ignored":{}}'],
    ['a version that is null', '{"version":null,"ignored":{}}'],
    ['ignored not an object', '{"version":1,"ignored":[]}'],
    ['favorites not an object', '{"version":1,"favorites":"x"}'],
    ['empty', '']
  ])('a damaged file (%s) reads as empty with an error and never throws', async (_n, text) => {
    seed(text)
    const r = await readMachines(file)
    expect(r.ignored).toEqual([])
    expect(r.favorites).toEqual([])
    expect(r.error).toMatch(/^The vast.ai machine list could not be read: /)
  })

  it('a file without a version is read as version 1, as the Python apps do, and gets it with the next change', async () => {
    seed({ ignored: { '3': { added: 'x' } }, favorites: { '4': { added: 'y' } } })
    expect(await readMachines(file)).toEqual({ ignored: [3], favorites: [4], error: null })
    await setIgnored(file, ADD(5))
    expect(json().version).toBe(1)
    expect(await readMachines(file)).toEqual({ ignored: [3, 5], favorites: [4], error: null })
  })

  it('a newer version reads as empty with an error', async () => {
    seed({ version: 2, ignored: { '3': { added: 'x' } } })
    const r = await readMachines(file)
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/newer/)
  })

  it('invalid UTF-8 inside a JSON string makes the file damaged', async () => {
    seed(Buffer.concat([Buffer.from('{"version":1,"ignored":{"7":{"added":"x","note":"a'), Buffer.from([0xff, 0xfe]), Buffer.from('b"}}}')]))
    const r = await readMachines(file)
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/not valid UTF-8/)
  })

  it('a path that cannot be opened (a folder) is an error, not an exception', async () => {
    mkdirSync(file, { recursive: true })
    const r = await readMachines(file)
    expect(r.ignored).toEqual([])
    expect(r.error).toMatch(/could not be read: the file could not be opened/)
    plain(r.error!)
  })

  it('quotes no file system error', async () => {
    seed({ version: 1 })
    hooks.readFile = () => {
      throw fileError('EPERM')
    }
    expect((await readMachines(file)).error).toBe('The vast.ai machine list could not be read: the file could not be opened')
  })
})

describe('ignoring and un-ignoring', () => {
  it('adds an entry (creating the folder) with 2-space JSON, no BOM, app launcher and an empty note, then removes it', async () => {
    await setIgnored(file, ADD(12345, '2x RTX 4090'))
    const text = readFileSync(file, 'utf8')
    expect(text.charCodeAt(0)).not.toBe(0xfeff)
    expect(text).toContain('\n  "version": 1')
    expect(text.endsWith('\n')).toBe(true)
    const e = json().ignored['12345']
    expect(e.added).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/)
    expect(e).toMatchObject({ note: '', app: 'launcher', gpu: '2x RTX 4090' })
    expect(MACHINE_APP_ID).toBe('launcher')
    expect(json().favorites).toEqual({})
    expect(await readMachines(file)).toEqual({ ignored: [12345], favorites: [], error: null })
    await setIgnored(file, REMOVE(12345))
    expect(await readMachines(file)).toEqual({ ignored: [], favorites: [], error: null })
    expect(existsSync(lock)).toBe(false)
    expect(leftovers()).toEqual([])
  })

  it('leaves out an empty gpu, and trims and caps a long one', async () => {
    await setIgnored(file, ADD(1, '   '))
    await setIgnored(file, ADD(2, `  ${'g'.repeat(200)}  `))
    expect('gpu' in json().ignored['1']).toBe(false)
    expect(json().ignored['2'].gpu).toBe('g'.repeat(80))
  })

  it('never stores or matches an id that is not a machine id, and does not even create the file', async () => {
    for (const bad of [0, -3, 1.5, Number.NaN, 1e30, null, undefined, '12abc'] as unknown[]) {
      await expect(setIgnored(file, { machineId: bad as number, gpu: '', ignored: true })).rejects.toThrow(/not valid/)
      await expect(setIgnored(file, { machineId: bad as number, gpu: '', ignored: false })).rejects.toThrow(/not valid/)
    }
    expect(existsSync(sub)).toBe(false)
  })

  it('an entry that is already ignored is left exactly as it is, and the file is not rewritten', async () => {
    const text = JSON.stringify({ version: 1, ignored: { '7': { added: '2026-01-01T00:00:00Z', note: 'slow', app: 'rulz-trainer', gpu: 'RTX 3090', future_field: [1, 2] } } }, null, 4)
    seed(text)
    await setIgnored(file, ADD(7, 'something else'))
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(existsSync(lock)).toBe(false)
  })

  it('an entry that is already ignored under a zero-padded key is not added a second time', async () => {
    seed({ version: 1, ignored: { '012': { added: 'a', note: 'keep' } } })
    await setIgnored(file, ADD(12))
    expect(json().ignored).toEqual({ '012': { added: 'a', note: 'keep' } })
  })

  it('adding takes the machine off the favorites in the same write and keeps the other favorites untouched', async () => {
    seed({ version: 1, ignored: {}, favorites: { '40': { added: 'a', dph: 1, future: 1 }, '41': { added: 'b', dph: 2, future: 2 } } })
    await setIgnored(file, ADD(40, 'RTX 4090'))
    const j = json()
    expect(Object.keys(j.favorites)).toEqual(['41'])
    expect(j.favorites['41']).toEqual({ added: 'b', dph: 2, future: 2 })
    expect(Object.keys(j.ignored)).toEqual(['40'])
    expect(await readMachines(file)).toEqual({ ignored: [40], favorites: [41], error: null })
  })

  it('a machine found on both lists is taken off the favorites when it is ignored again, and the ignored entry stays', async () => {
    seed({ version: 1, ignored: { '8': { added: 'x', note: 'n' } }, favorites: { '8': { added: 'y', dph: 1 } } })
    await setIgnored(file, ADD(8))
    expect(json().ignored['8']).toEqual({ added: 'x', note: 'n' })
    expect(json().favorites).toEqual({})
  })

  it('un-ignoring leaves the favorites alone', async () => {
    seed({ version: 1, ignored: { '5': { added: 'a' } }, favorites: { '6': { added: 'b', dph: 1 } } })
    await setIgnored(file, REMOVE(5))
    expect(json().favorites).toEqual({ '6': { added: 'b', dph: 1 } })
    expect(json().ignored).toEqual({})
  })

  it('un-ignoring a machine that is not listed, or with no file, changes nothing and creates no file', async () => {
    await setIgnored(file, REMOVE(5))
    expect(existsSync(file)).toBe(false)
    const text = JSON.stringify({ version: 1, ignored: { '9': { added: 'a' } } })
    seed(text)
    await setIgnored(file, REMOVE(5))
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(existsSync(lock)).toBe(false)
  })

  it('keeps unknown fields, unknown top-level keys, damaged entries of other machines and other entries when it changes one machine', async () => {
    seed({
      version: 1,
      extra: { keep: true },
      ignored: { '7': { added: '2026-01-01T00:00:00Z', note: 'old', future_field: [1, 2], app: 'rulz-trainer' }, '9': { added: '2026-01-02T00:00:00Z' }, '130': null, bad: 'x' },
      favorites: { '3': { added: 'f', dph: 0.5, more: 1 }, '131': [] }
    })
    await setIgnored(file, ADD(11, 'RTX 4090'))
    await setIgnored(file, REMOVE(9))
    const j = json()
    expect(j.extra).toEqual({ keep: true })
    expect(j.ignored['7']).toEqual({ added: '2026-01-01T00:00:00Z', note: 'old', future_field: [1, 2], app: 'rulz-trainer' })
    expect(j.ignored['9']).toBeUndefined()
    expect(j.ignored['130']).toBeNull()
    expect(j.ignored.bad).toBe('x')
    expect(j.ignored['11'].app).toBe('launcher')
    expect(j.favorites['3']).toEqual({ added: 'f', dph: 0.5, more: 1 })
    expect(j.favorites['131']).toEqual([])
    expect(j.version).toBe(1)
  })

  it('marking a machine replaces a damaged entry for it, and un-ignoring removes every key that means it', async () => {
    seed({ version: 1, ignored: { '123': null, '0124': 'x' }, favorites: { '0123': { added: 'f' } } })
    await setIgnored(file, ADD(123))
    let j = json()
    expect(Object.keys(j.ignored).sort()).toEqual(['0124', '123'])
    expect(j.ignored['123'].app).toBe('launcher')
    expect(j.favorites).toEqual({})
    await setIgnored(file, REMOVE(124))
    j = json()
    expect(Object.keys(j.ignored)).toEqual(['123'])
    seed({ version: 1, ignored: { '012': { added: 'a' }, '12': { added: 'b' } } })
    await setIgnored(file, REMOVE(12))
    expect(json().ignored).toEqual({})
  })

  it('writes a file with no BOM when it changed one that had a BOM', async () => {
    seed(Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(JSON.stringify({ version: 1, ignored: { '4': { added: 'x' } } }))]))
    await setIgnored(file, ADD(5))
    const bytes = readFileSync(file)
    expect([bytes[0], bytes[1], bytes[2]]).not.toEqual([0xef, 0xbb, 0xbf])
    expect((await readMachines(file)).ignored).toEqual([4, 5])
  })

  it('never reaches a path outside its own folder', async () => {
    await setIgnored(file, ADD(1))
    await setIgnored(file, REMOVE(1))
    await readMachines(file)
    expect(touched.length).toBeGreaterThan(5)
    expect(touched.every((p) => p === dir || p.startsWith(dir + sep))).toBe(true)
  })
})

describe('a file that must not be changed', () => {
  it.each([
    ['not JSON', '{oops'],
    ['not an object', '[1,2]'],
    ['a version that is no number', '{"version":"1","ignored":{}}'],
    ['a version that is null', '{"version":null,"ignored":{}}'],
    ['ignored not an object', '{"version":1,"ignored":[]}'],
    ['empty', '']
  ])('a damaged file (%s) is refused for adding and removing, and stays byte for byte', async (_n, text) => {
    seed(text)
    await expect(setIgnored(file, ADD(3))).rejects.toThrow(/could not be read, so it was left as it is/)
    await expect(setIgnored(file, REMOVE(3))).rejects.toThrow(/left as it is/)
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(existsSync(lock)).toBe(false)
    expect(leftovers()).toEqual([])
  })

  it('a newer version is refused and stays byte for byte', async () => {
    const text = JSON.stringify({ version: 2, ignored: { '3': { added: 'x' } } })
    seed(text)
    await expect(setIgnored(file, ADD(4))).rejects.toThrow(/newer/)
    await expect(setIgnored(file, REMOVE(3))).rejects.toThrow(/newer/)
    expect(readFileSync(file, 'utf8')).toBe(text)
    expect(existsSync(lock)).toBe(false)
  })

  it('invalid UTF-8 is refused and the bytes are untouched', async () => {
    const bytes = Buffer.concat([Buffer.from('{"version":1,"ignored":{"7":{"added":"x","note":"a'), Buffer.from([0xff, 0xfe]), Buffer.from('b"}}}')])
    seed(bytes)
    await expect(setIgnored(file, ADD(55))).rejects.toThrow(/not valid UTF-8/)
    await expect(setIgnored(file, REMOVE(7))).rejects.toThrow(/left as it is/)
    expect(readFileSync(file).equals(bytes)).toBe(true)
  })

  it('a file that cannot be opened (a folder in its place) is refused', async () => {
    mkdirSync(file, { recursive: true })
    expect(await refusal(setIgnored(file, ADD(9)))).toMatch(/left as it is/)
    expect(existsSync(lock)).toBe(false)
  })
})

describe('the lock', () => {
  it('a held lock times out with a clear error, changes nothing and stays', async () => {
    seed({ version: 1, ignored: {} })
    const before = readFileSync(file, 'utf8')
    writeFileSync(lock, 'someone-elses-token')
    const t0 = Date.now()
    await expect(setIgnored(file, ADD(22), { lockWaitMs: 250, lockRetryMs: 20 })).rejects.toThrow(/in use by another program.*Nothing was changed/)
    expect(Date.now() - t0).toBeGreaterThanOrEqual(240)
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect(readFileSync(lock, 'utf8')).toBe('someone-elses-token')
  })

  it('waits for a lock that is released in time, then writes', async () => {
    seed({ version: 1, ignored: {} })
    writeFileSync(lock, 'someone-elses-token')
    setTimeout(() => rmSync(lock, { force: true }), 120)
    await setIgnored(file, ADD(23), { lockWaitMs: 2000, lockRetryMs: 20 })
    expect((await readMachines(file)).ignored).toEqual([23])
  })

  it('takes a stale lock (older than 30 s) over by renaming it, never deleting it by its own name', async () => {
    staleLock('dead-app')
    const names: string[] = []
    hooks.rename = (a, b) => names.push(`${a} -> ${b}`)
    await setIgnored(file, ADD(21), fast)
    expect(names.some((n) => n.startsWith(lock) && /\.lock\.stale-\d+-[0-9a-f]+$/.test(n))).toBe(true)
    expect((await readMachines(file)).ignored).toEqual([21])
    expect(existsSync(lock)).toBe(false)
    expect(leftovers()).toEqual([])
  })

  it('a stale lock that can never be renamed gives up after the wait instead of hanging', async () => {
    staleLock('someone-elses-token')
    hooks.rename = () => {
      throw Object.assign(new Error('sharing violation'), { code: 'EBUSY' })
    }
    const started = Date.now()
    await expect(setIgnored(file, ADD(52), { lockWaitMs: 300, lockRetryMs: 20 })).rejects.toThrow(/in use by another program/)
    expect(Date.now() - started).toBeLessThan(5000)
    expect(readFileSync(lock, 'utf8')).toBe('someone-elses-token')
    expect(existsSync(file)).toBe(false)
  })

  it('a fresh lock that replaced the stale one just before our rename is put back, and we wait instead of writing', async () => {
    seed({ version: 1, ignored: {} })
    const before = readFileSync(file, 'utf8')
    staleLock('dead-app')
    let raced = false
    hooks.rename = (a, b) => {
      if (!raced && b.includes('.stale-')) {
        raced = true
        rmSync(a) // another program took the stale lock over first ...
        writeFileSync(a, 'other-app') // ... and made its own fresh lock
      }
    }
    await expect(setIgnored(file, ADD(56), { lockWaitMs: 250, lockRetryMs: 20 })).rejects.toThrow(/in use by another program/)
    expect(raced).toBe(true)
    expect(readFileSync(lock, 'utf8')).toBe('other-app')
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect(leftovers()).toEqual([])
  })

  it('without hard links the moved lock is deleted as before and the write goes on', async () => {
    seed({ version: 1, ignored: {} })
    staleLock('dead-app')
    let raced = false
    hooks.rename = (a, b) => {
      if (!raced && b.includes('.stale-')) {
        raced = true
        rmSync(a)
        writeFileSync(a, 'other-app')
      }
    }
    hooks.link = () => {
      throw Object.assign(new Error('not supported'), { code: 'EPERM' })
    }
    await setIgnored(file, ADD(57), fast)
    expect(raced).toBe(true)
    expect((await readMachines(file)).ignored).toEqual([57])
    expect(leftovers()).toEqual([])
  })

  it('release leaves a lock alone when it holds another token', async () => {
    hooks.rename = (_a, b) => {
      if (b === file) writeFileSync(lock, 'foreign-token')
    }
    await setIgnored(file, ADD(53), fast)
    expect(readFileSync(lock, 'utf8')).toBe('foreign-token')
    expect((await readMachines(file)).ignored).toEqual([53])
  })

  it('a failed token write deletes the fresh lock and fails', async () => {
    await expect(
      setIgnored(file, ADD(54), {
        ...fast,
        afterLockCreate: async () => {
          throw new Error('disk full')
        }
      })
    ).rejects.toThrow('The vast.ai machine list could not be locked. Nothing was changed.')
    expect(existsSync(lock)).toBe(false)
    expect(existsSync(file)).toBe(false)
  })

  it('a folder or a lock that cannot be made is a fixed sentence, not the file system\'s', async () => {
    hooks.mkdir = () => {
      throw fileError('EPERM')
    }
    expect(await refusal(setIgnored(file, ADD(54), fast))).toBe('The vast.ai machine list could not be locked. Nothing was changed.')
    hooks.mkdir = undefined
    hooks.open = (p) => {
      if (p === lock) throw fileError('EPERM')
    }
    expect(await refusal(setIgnored(file, ADD(54), fast))).toBe('The vast.ai machine list could not be locked. Nothing was changed.')
    expect(existsSync(file)).toBe(false)
  })

  it('a lock that Windows is still deleting (a short refusal) is waited out', async () => {
    let refusals = 0
    hooks.open = (p) => {
      if (p === lock && refusals < 3) {
        refusals++
        throw fileError('EPERM')
      }
    }
    await setIgnored(file, ADD(58), { ...fast, lockWaitMs: 5000 })
    expect(refusals).toBe(3)
    expect((await readMachines(file)).ignored).toEqual([58])
    expect(leftovers()).toEqual([])
  })

  it('waits before every retry: after a stale takeover, a failed rename and a lock that is gone', async () => {
    const pause = { lockWaitMs: 2000, lockRetryMs: 60 }
    const opens: number[] = []
    const onOpen = (p: string): void => {
      if (p === lock) opens.push(performance.now())
    }
    const gaps = (): number[] => opens.slice(1).map((t, i) => t - opens[i])
    // The lock was stale, and our rename took it over.
    staleLock('dead-app')
    hooks.open = onOpen
    await setIgnored(file, ADD(70), pause)
    expect(opens).toHaveLength(2)
    expect(gaps()[0]).toBeGreaterThanOrEqual(55)
    // The first rename fails.
    opens.length = 0
    staleLock('dead-app')
    let failed = false
    hooks.rename = (a) => {
      if (a === lock && !failed) {
        failed = true
        throw fileError('EBUSY')
      }
    }
    await setIgnored(file, ADD(71), pause)
    expect(opens).toHaveLength(3)
    for (const g of gaps()) expect(g).toBeGreaterThanOrEqual(55)
    // Released between the create and the look at it.
    hooks.rename = undefined
    opens.length = 0
    writeFileSync(lock, 'other-app')
    hooks.stat = (p) => {
      if (p === lock) rmSync(lock, { force: true })
    }
    await setIgnored(file, ADD(72), pause)
    expect(opens).toHaveLength(2)
    expect(gaps()[0]).toBeGreaterThanOrEqual(55)
    expect((await readMachines(file)).ignored).toEqual([70, 71, 72])
  })

  it('makes no attempt after the time is over, also right after a stale takeover', async () => {
    staleLock('dead-app')
    let opens = 0
    hooks.open = (p) => {
      if (p === lock) opens++
    }
    expect(await refusal(setIgnored(file, ADD(73), { lockWaitMs: 20, lockRetryMs: 60 }))).toMatch(/in use by another program/)
    expect(opens).toBe(1)
    expect(existsSync(file)).toBe(false)
  })

  it('a failed save leaves the file as it was, removes its temp file and releases the lock', async () => {
    seed({ version: 1, ignored: { '1': { added: 'a' } } })
    const before = readFileSync(file, 'utf8')
    hooks.rename = (_a, b) => {
      if (b === file) throw Object.assign(new Error('access denied'), { code: 'EPERM' })
    }
    expect(await refusal(setIgnored(file, ADD(60), { ...fast, renameTries: 2, renameRetryMs: 5 }))).toBe(
      'The vast.ai machine list could not be saved. Nothing was changed.'
    )
    expect(readFileSync(file, 'utf8')).toBe(before)
    expect(existsSync(lock)).toBe(false)
    expect(leftovers()).toEqual([])
  })

  it('a rename that fails once on Windows is retried and then succeeds', async () => {
    let failed = 0
    hooks.rename = (_a, b) => {
      if (b === file && failed < 2) {
        failed++
        throw Object.assign(new Error('file in use'), { code: 'EBUSY' })
      }
    }
    await setIgnored(file, ADD(61), { ...fast, renameRetryMs: 5 })
    expect(failed).toBe(2)
    expect((await readMachines(file)).ignored).toEqual([61])
    expect(leftovers()).toEqual([])
  })

  it('writers at once lose nothing, add or remove, and leave no lock or temp file', async () => {
    seed({ version: 1, ignored: { '900': { added: 'a' } }, favorites: { '901': { added: 'b' } } })
    const t = { lockWaitMs: 8000, lockRetryMs: 10 }
    const ids = [31, 32, 33, 34, 35, 36, 37, 38]
    await Promise.all([...ids.map((id) => setIgnored(file, ADD(id), t)), setIgnored(file, REMOVE(900), t), setIgnored(file, ADD(901), t)])
    expect(await readMachines(file)).toEqual({ ignored: [...ids, 901], favorites: [], error: null })
    expect(existsSync(lock)).toBe(false)
    expect(leftovers()).toEqual([])
  })
})
