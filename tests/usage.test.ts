import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanUsage, holdRecent, mergeUsage, recentIds, recordUse } from '@shared/usage'
import { UsageStore } from '../src/main/usage'

describe('cleanUsage', () => {
  const NOW = 10_000

  it('gives an empty record for anything that is not a plain object', () => {
    for (const bad of [null, undefined, 'x', 5, true, [], [{ last: 1, count: 1 }]]) expect(cleanUsage(bad, NOW)).toEqual({})
  })

  it('keeps good entries and drops bad ones', () => {
    const cleaned = cleanUsage(
      {
        good: { last: 500, count: 3 },
        text: { last: '500', count: 3 },
        nan: { last: NaN, count: 1 },
        inf: { last: Infinity, count: 1 },
        negative: { last: -5, count: 1 },
        zero: { last: 0, count: 1 },
        noCount: { last: 5 },
        low: { last: 5, count: 0 },
        negativeCount: { last: 5, count: -2 },
        nanCount: { last: 5, count: NaN },
        nothing: null,
        list: [],
        number: 4,
        '': { last: 5, count: 1 }
      },
      NOW
    )
    expect(cleaned).toEqual({ good: { last: 500, count: 3 } })
  })

  it('floors a fractional count and keeps unknown ids', () => {
    expect(cleanUsage({ 'some-future-app': { last: 7, count: 2.9 } }, NOW)).toEqual({ 'some-future-app': { last: 7, count: 2 } })
  })

  it('sets a time in the future to now', () => {
    expect(cleanUsage({ a: { last: NOW + 99_999, count: 1 } }, NOW)).toEqual({ a: { last: NOW, count: 1 } })
  })

  it('is safe with ids that name object members', () => {
    const cleaned = cleanUsage(JSON.parse('{"__proto__":{"last":5,"count":1},"constructor":{"last":6,"count":2},"toString":{"last":7,"count":1}}'), NOW)
    expect(Object.getPrototypeOf(cleaned)).toBe(Object.prototype)
    expect(({} as Record<string, unknown>).last).toBeUndefined()
    expect(Object.keys(cleaned).sort()).toEqual(['__proto__', 'constructor', 'toString'])
    expect(cleaned.constructor).toEqual({ last: 6, count: 2 })
    // And the rest of the code copes with them.
    expect(recordUse(cleaned, 'a', 9).a).toEqual({ last: 9, count: 1 })
    expect(Object.keys(mergeUsage(cleaned, cleaned))).toHaveLength(3)
  })
})

describe('recordUse', () => {
  it('adds a first start', () => {
    expect(recordUse({}, 'a', 100)).toEqual({ a: { last: 100, count: 1 } })
  })

  it('adds to a known app and keeps the others', () => {
    expect(recordUse({ a: { last: 50, count: 2 }, b: { last: 10, count: 1 } }, 'a', 100)).toEqual({
      a: { last: 100, count: 3 },
      b: { last: 10, count: 1 }
    })
  })

  it('does not change its input', () => {
    const before = { a: { last: 50, count: 2 } }
    const copy = JSON.parse(JSON.stringify(before))
    const after = recordUse(before, 'a', 100)
    expect(before).toEqual(copy)
    expect(after.a).not.toBe(before.a)
  })

  it('does not take the time back when the clock went back', () => {
    expect(recordUse({ a: { last: 500, count: 1 } }, 'a', 100).a).toEqual({ last: 500, count: 2 })
  })
})

describe('mergeUsage', () => {
  it('takes the later time and adds the counts', () => {
    expect(mergeUsage({ a: { last: 10, count: 2 }, b: { last: 5, count: 1 } }, { a: { last: 20, count: 1 }, c: { last: 1, count: 4 } })).toEqual({
      a: { last: 20, count: 3 },
      b: { last: 5, count: 1 },
      c: { last: 1, count: 4 }
    })
    expect(mergeUsage({ a: { last: 30, count: 1 } }, { a: { last: 20, count: 1 } }).a).toEqual({ last: 30, count: 2 })
  })

  it('does not change its inputs', () => {
    const file = { a: { last: 10, count: 1 } }
    const memory = { a: { last: 20, count: 1 } }
    mergeUsage(file, memory)
    expect(file).toEqual({ a: { last: 10, count: 1 } })
    expect(memory).toEqual({ a: { last: 20, count: 1 } })
  })
})

describe('recentIds', () => {
  it('lists the latest first, keeps the order of equal times, and leaves out null and undefined', () => {
    const list = recentIds([
      ['old', 10],
      ['never', null],
      ['new', 90],
      ['tie1', 50],
      ['unset', undefined],
      ['tie2', 50]
    ])
    expect(list).toEqual(['new', 'tie1', 'tie2', 'old'])
  })

  it('takes any iterable, and an empty one gives an empty list', () => {
    expect(recentIds(new Map([['a', 1], ['b', 2]]))).toEqual(['b', 'a'])
    expect(recentIds([])).toEqual([])
  })
})

describe('UsageStore', () => {
  let dir: string
  let file: string
  let clock: number
  const now = (): number => clock
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-usage-'))
    file = join(dir, 'usage.json')
    clock = 1000
  })
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true })
  })
  const onDisk = async (): Promise<unknown> => JSON.parse(await readFile(file, 'utf8'))

  it('starts empty when there is no file', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    expect(u.all()).toEqual({})
    expect(u.lastUsed('a')).toBeNull()
  })

  it('reads what the file holds, cleaned', async () => {
    await writeFile(file, JSON.stringify({ a: { last: 500, count: 2 }, b: { last: 'x', count: 1 }, c: { last: 99_999, count: 1 } }))
    const u = new UsageStore(file, now)
    await u.init()
    expect(u.all()).toEqual({ a: { last: 500, count: 2 }, c: { last: 1000, count: 1 } })
    expect(u.lastUsed('a')).toBe(500)
  })

  it('treats a damaged file as empty and replaces it with the next write', async () => {
    for (const text of ['{ not json', '[1,2]', 'null', '']) {
      await writeFile(file, text)
      const u = new UsageStore(file, now)
      await u.init()
      expect(u.all()).toEqual({})
      await u.record('a')
      expect(await onDisk()).toEqual({ a: { last: 1000, count: 1 } })
    }
  })

  it('answers lastUsed at once and writes the file', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    const written = u.record('a')
    expect(u.lastUsed('a')).toBe(1000)
    await written
    expect(await onDisk()).toEqual({ a: { last: 1000, count: 1 } })
  })

  it('keeps both of two records made in a row', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    const first = u.record('a')
    clock = 2000
    const second = u.record('b')
    await Promise.all([first, second])
    expect(await onDisk()).toEqual({ a: { last: 1000, count: 1 }, b: { last: 2000, count: 1 } })
    clock = 3000
    await u.record('a')
    expect(await onDisk()).toEqual({ a: { last: 3000, count: 2 }, b: { last: 2000, count: 1 } })
  })

  it('a second store on the file sees the first one’s starts', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    await u.record('a')
    const again = new UsageStore(file, now)
    await again.init()
    expect(again.lastUsed('a')).toBe(1000)
  })

  it('clear empties memory at once and the file', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    await u.record('a')
    const cleared = u.clear()
    expect(u.lastUsed('a')).toBeNull()
    expect(u.all()).toEqual({})
    await cleared
    expect(await onDisk()).toEqual({})
  })

  it('flush waits for the writes started so far', async () => {
    const u = new UsageStore(file, now)
    await u.init()
    void u.record('a')
    void u.record('b')
    await u.flush()
    expect(await onDisk()).toEqual({ a: { last: 1000, count: 1 }, b: { last: 1000, count: 1 } })
    await expect(new UsageStore(file, now).flush()).resolves.toBeUndefined()
  })

  it('record does not reject when the file cannot be written, and the start is still known', async () => {
    const u = new UsageStore(join(dir, 'no-such-folder', 'usage.json'), now)
    await u.init()
    await expect(u.record('a')).resolves.toBe(false)
    expect(u.lastUsed('a')).toBe(1000)
    await expect(u.flush()).resolves.toBeUndefined()
  })

  it('clear rejects when the file cannot be written, with memory empty all the same', async () => {
    const u = new UsageStore(join(dir, 'no-such-folder', 'usage.json'), now)
    await u.init()
    await u.record('a')
    await expect(u.clear()).rejects.toThrow()
    expect(u.all()).toEqual({})
  })

  describe('a file that exists but cannot be read', () => {
    // A folder in the file's place: reading it fails with EISDIR, not ENOENT, as a file held open does.
    beforeEach(async () => {
      await mkdir(file)
    })

    it('is not overwritten: starts stay in memory and nothing is written', async () => {
      const u = new UsageStore(file, now)
      await u.init()
      expect(u.all()).toEqual({})
      await expect(u.record('a')).resolves.toBe(false)
      expect(u.lastUsed('a')).toBe(1000)
      // Still the folder, nothing was put over it.
      await expect(readFile(join(file, 'x'))).rejects.toThrow()
      await rm(file, { recursive: true })
      await mkdir(file)
    })

    it('joins the file’s record with the starts made meanwhile once it can be read', async () => {
      const u = new UsageStore(file, now)
      await u.init()
      await u.record('a')
      await rm(file, { recursive: true })
      await writeFile(file, JSON.stringify({ a: { last: 400, count: 5 }, b: { last: 300, count: 1 } }))
      clock = 2000
      // True: the write brought back starts nobody was shown yet (app b), so the times must be fetched again.
      expect(await u.record('c')).toBe(true)
      expect(await onDisk()).toEqual({
        a: { last: 1000, count: 6 },
        b: { last: 300, count: 1 },
        c: { last: 2000, count: 1 }
      })
      expect(u.lastUsed('b')).toBe(300)
      // Said once: the next write brings nothing back.
      expect(await u.record('c')).toBe(false)
    })

    it('says nothing came back when the file that can be read again holds no starts', async () => {
      const u = new UsageStore(file, now)
      await u.init()
      await u.record('a')
      await rm(file, { recursive: true })
      await writeFile(file, '{}')
      expect(await u.record('c')).toBe(false)
      await rm(file)
      await mkdir(file)
    })

    it('a clear made meanwhile is not undone: the file’s old entries are dropped at the join', async () => {
      const u = new UsageStore(file, now)
      await u.init()
      await u.record('a')
      await expect(u.clear()).rejects.toThrow()
      expect(u.all()).toEqual({})
      await rm(file, { recursive: true })
      await writeFile(file, JSON.stringify({ a: { last: 400, count: 5 }, b: { last: 300, count: 1 } }))
      clock = 2000
      expect(await u.record('c')).toBe(false)
      expect(await onDisk()).toEqual({ c: { last: 2000, count: 1 } })
      expect(u.lastUsed('a')).toBeNull()
    })
  })
})

describe('holdRecent', () => {
  const v = (id: string, lastUsed: number | null) => ({ app: { id }, lastUsed })

  it('keeps the very same array while the order has not changed', () => {
    const held = ['b', 'a']
    expect(holdRecent(held, [v('a', 100), v('b', 200), v('c', null)])).toBe(held)
  })

  it('a launch that changes the order gives a new list; the old one is not touched', () => {
    const held = ['b', 'a']
    const next = holdRecent(held, [v('a', 300), v('b', 200), v('c', null)])
    expect(next).toEqual(['a', 'b'])
    expect(held).toEqual(['b', 'a'])
  })

  it('a time only moves an app up when it is later than the others', () => {
    const held = ['b', 'a']
    expect(holdRecent(held, [v('a', 100), v('b', 250)])).toBe(held)
  })

  it('a cleared record gives an empty list, and an empty list stays the same array', () => {
    expect(holdRecent(['a'], [v('a', null), v('b', null)])).toEqual([])
    const none: string[] = []
    expect(holdRecent(none, [v('a', null)])).toBe(none)
  })
})
