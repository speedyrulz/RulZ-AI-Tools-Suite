import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Reach, REACH_BACKOFF_MS, REACH_LIMIT_MS, REACH_USER_LIMIT_MS, rootOf } from '../src/main/reach'

const DEAD = '\\\\server\\share'
const DEAD_FILE = (n: number): string => `${DEAD}\\apps\\app${n}\\start.bat`

/** A call that only ends when the test says so (a share whose server is off). */
interface Hung {
  path: string
  ok: (value?: string) => void
  fail: (code: string) => void
}

let clock: number
let calls: string[]
let hung: Hung[]
/** What the healthy drive answers: a code to fail with, or undefined for success. */
let answer: (path: string) => string | undefined
/** The share's server is back on: its calls answer like a healthy drive's. */
let serverOn: boolean

function fakes(): { stat: (p: string) => Promise<unknown>; realpath: (p: string) => Promise<string> } {
  const call = <T>(path: string, value: T): Promise<T> => {
    calls.push(path)
    if (rootOf(path) === rootOf(DEAD) && !serverOn) {
      return new Promise<T>((resolve, reject) => {
        hung.push({ path, ok: () => resolve(value), fail: (code) => reject(Object.assign(new Error(code), { code })) })
      })
    }
    const code = answer(path)
    return code ? Promise.reject(Object.assign(new Error(code), { code })) : Promise.resolve(value)
  }
  return { stat: (p) => call(p, {}), realpath: (p) => call(p, p.toUpperCase()) }
}

const make = (): Reach => new Reach({ ...fakes(), now: () => clock })

beforeEach(() => {
  vi.useFakeTimers()
  clock = 1_000_000
  calls = []
  hung = []
  answer = () => undefined
  serverOn = false
})
afterEach(() => {
  vi.useRealTimers()
})

/** Moves both clocks (the timers' and the one Reach is given). */
async function pass(ms: number): Promise<void> {
  clock += ms
  await vi.advanceTimersByTimeAsync(ms)
}

describe('rootOf', () => {
  it('names the drive or share, whatever the spelling', () => {
    expect(rootOf('C:\\Apps\\x.exe')).toBe('c:')
    expect(rootOf('c:/apps/x.exe')).toBe('c:')
    expect(rootOf('\\\\Server\\Share\\a\\b')).toBe('\\\\server\\share')
    expect(rootOf('\\\\?\\UNC\\Server\\Share\\a')).toBe('\\\\server\\share')
    expect(rootOf('\\\\?\\D:\\a')).toBe('d:')
    expect(rootOf('relative\\path')).toBe('')
  })
})

describe('what an answer means', () => {
  it('says gone for a path that is not there, there when it is', async () => {
    const r = make()
    expect(await r.look('C:\\a')).toBe('there')
    answer = () => 'ENOENT'
    expect(await r.look('C:\\b')).toBe('gone')
    answer = () => 'ENOTDIR'
    expect(await r.look('C:\\c')).toBe('gone')
  })

  it('counts a file that is in use or not readable as there, as the callers want to know whether to go on', async () => {
    const r = make()
    for (const code of ['EACCES', 'EPERM', 'EBUSY']) {
      answer = () => code
      expect(await r.look('C:\\locked.exe')).toBe('there')
    }
  })

  it('says silent for any other error', async () => {
    const r = make()
    for (const code of ['UNKNOWN', 'ETIMEDOUT', 'EIO']) {
      answer = () => code
      expect(await r.look(`D:\\${code}`, true)).toBe('silent')
    }
  })

  it('gives the real path, or null for any error', async () => {
    const r = make()
    expect(await r.real('C:\\a')).toBe('C:\\A')
    answer = () => 'ENOENT'
    expect(await r.real('C:\\b')).toBeNull()
    answer = () => 'UNKNOWN'
    expect(await r.real('C:\\c')).toBeNull()
  })

  it('does not throw when the file call throws at once', async () => {
    const r = new Reach({
      stat: () => {
        throw Object.assign(new Error('x'), { code: 'UNKNOWN' })
      },
      now: () => clock
    })
    expect(await r.look('C:\\a')).toBe('silent')
  })
})

describe('a drive that does not answer', () => {
  it('takes one call for twenty questions at first contact, and every one is answered silent after the limit', async () => {
    const r = make()
    const all = Array.from({ length: 20 }, (_, i) => r.look(DEAD_FILE(i)))
    await pass(0)
    expect(calls).toHaveLength(1)
    await pass(REACH_LIMIT_MS)
    expect(await Promise.all(all)).toEqual(Array(20).fill('silent'))
    expect(calls).toHaveLength(1)
  })

  it('is asked nothing more while the call is overdue, not even by the user, and the real path is null', async () => {
    const r = make()
    const first = r.look(DEAD_FILE(1))
    await pass(REACH_LIMIT_MS)
    expect(await first).toBe('silent')
    expect(await r.look(DEAD_FILE(2))).toBe('silent')
    const user = [r.look(DEAD_FILE(3), true), r.real(DEAD_FILE(4), true)]
    await pass(REACH_USER_LIMIT_MS)
    expect(await Promise.all(user)).toEqual(['silent', null])
    expect(calls).toHaveLength(1)
  })

  it('does not hold back a healthy drive', async () => {
    const r = make()
    const dead = r.look(DEAD_FILE(1))
    await pass(0)
    // The healthy root: its first contact goes out at once, then the others in parallel.
    expect(await r.look('C:\\a')).toBe('there')
    const many = await Promise.all([r.look('C:\\b'), r.look('C:\\c'), r.real('E:\\d'), r.look('E:\\e')])
    expect(many).toEqual(['there', 'there', 'E:\\D', 'there'])
    await pass(REACH_LIMIT_MS)
    expect(await dead).toBe('silent')
  })

  it('takes one call, also when it answered a moment ago: a server that goes off can never hold every file thread', async () => {
    const r = make()
    serverOn = true
    expect(await r.look(DEAD_FILE(0))).toBe('there')
    serverOn = false
    calls = []
    const all = Array.from({ length: 20 }, (_, i) => r.look(DEAD_FILE(i)))
    await pass(REACH_LIMIT_MS)
    expect(await Promise.all(all)).toEqual(Array(20).fill('silent'))
    expect(calls).toHaveLength(1)
  })

  it('answers again after the late call ends, but the regular looks leave it alone for a minute', async () => {
    const r = make()
    const first = r.look(DEAD_FILE(1))
    await pass(REACH_LIMIT_MS)
    expect(await first).toBe('silent')
    // The server answers at last (21 s after the start, with an error).
    await pass(18_000)
    hung[0].fail('UNKNOWN')
    await pass(0)
    calls = []
    // Back-off: a regular look is answered silent without a call.
    expect(await r.look(DEAD_FILE(2))).toBe('silent')
    expect(calls).toEqual([])
    // A user's action may ask past it.
    const user = r.look(DEAD_FILE(3), true)
    await pass(0)
    expect(calls).toEqual([DEAD_FILE(3)])
    hung[1].fail('UNKNOWN')
    expect(await user).toBe('silent')
  })

  it('is asked again by the regular looks after the back-off, without making them wait, and then answers when it is back', async () => {
    const r = make()
    const first = r.look(DEAD_FILE(1))
    await pass(REACH_LIMIT_MS)
    await first
    hung[0].fail('UNKNOWN')
    await pass(0)
    await pass(REACH_BACKOFF_MS + 1)
    calls = []
    // The first look after the hold finds out, but is answered at once.
    expect(await r.look(DEAD_FILE(2))).toBe('silent')
    expect(calls).toEqual([DEAD_FILE(2)])
    // Others meanwhile are answered without waiting, and without a new call.
    expect(await r.look(DEAD_FILE(3))).toBe('silent')
    expect(calls).toHaveLength(1)
    // The server is back.
    serverOn = true
    hung[1].ok()
    await pass(0)
    expect(await r.look(DEAD_FILE(4))).toBe('there')
    expect(await r.real(DEAD_FILE(5))).toBe(DEAD_FILE(5).toUpperCase())
  })

  it('is not asked by the regular looks more than about once a minute', async () => {
    const r = make()
    // A look every 10 s for ten minutes; the server answers each call with an error after 21 s.
    const seen: number[] = []
    for (let t = 0; t < 600_000; t += 10_000) {
      void r.look(DEAD_FILE(t))
      await pass(10_000)
      for (const h of hung.splice(0)) {
        seen.push(clock)
        setTimeout(() => h.fail('UNKNOWN'), 11_000)
      }
    }
    // One call at most per hold (the call, its 21 s, then the minute): well under the 60 a look-every-10-s would make.
    expect(calls.length).toBeLessThanOrEqual(10)
    expect(calls.length).toBeGreaterThanOrEqual(3)
  })
})

describe('a hard disk that takes 8 s to spin up', () => {
  it('is not taken for one that is off: the next look finds the file', async () => {
    const r = make()
    const first = r.look(DEAD_FILE(1))
    await pass(REACH_LIMIT_MS)
    expect(await first).toBe('silent')
    await pass(5000)
    serverOn = true
    hung[0].ok()
    await pass(0)
    expect(await r.look(DEAD_FILE(1))).toBe('there')
  })

  it('is waited for by an action of the user, also when a regular look already gave up on it', async () => {
    const r = make()
    const own = r.look(DEAD_FILE(1), true)
    await pass(8000)
    hung[0].ok()
    expect(await own).toBe('there')
    const regular = r.look(DEAD_FILE(1))
    await pass(REACH_LIMIT_MS)
    expect(await regular).toBe('silent')
    const user = r.look(DEAD_FILE(2), true)
    await pass(4000)
    serverOn = true
    hung[1].ok()
    await pass(0)
    expect(await user).toBe('there')
    expect(vi.getTimerCount()).toBe(0)
  })

  it('does not hold a regular look longer than its own limit while the user waits', async () => {
    const r = make()
    const user = r.look(DEAD_FILE(1), true)
    const regular = r.look(DEAD_FILE(2))
    await pass(REACH_LIMIT_MS)
    expect(await regular).toBe('silent')
    await pass(REACH_USER_LIMIT_MS)
    expect(await user).toBe('silent')
    expect(calls).toHaveLength(1)
  })
})

describe('first contact', () => {
  it('sends one call, and the others follow it', async () => {
    const r = make()
    const all = [r.look('C:\\b'), r.look('C:\\c'), r.look('C:\\d')]
    expect(calls).toEqual(['C:\\b'])
    expect(await Promise.all(all)).toEqual(['there', 'there', 'there'])
    expect(calls).toHaveLength(3)
  })

  it('has no timers left over and no unhandled rejection after calls that fail', async () => {
    const r = make()
    answer = () => 'UNKNOWN'
    await Promise.all([r.look('C:\\a'), r.real('C:\\b')])
    expect(vi.getTimerCount()).toBe(0)
  })
})

describe('free space', () => {
  const fail = (code: string): Error => Object.assign(new Error(code), { code })
  /** A statfs where only these folders exist. */
  const only = (...there: string[]) => {
    const asked: string[] = []
    const statfs = async (p: string): Promise<{ bavail: number; bsize: number }> => {
      asked.push(p)
      if (there.includes(p)) return { bavail: 10, bsize: 512 }
      throw fail('ENOENT')
    }
    return { asked, statfs }
  }

  it('walks up to the nearest folder that exists', async () => {
    const { asked, statfs } = only('D:\\Apps')
    expect(await new Reach({ statfs }).free('D:\\Apps\\new\\app')).toBe(5120)
    expect(asked).toEqual(['D:\\Apps\\new\\app', 'D:\\Apps\\new', 'D:\\Apps'])
  })

  it('gives null for a drive that is not there, and does not hold the looks off it', async () => {
    const { statfs } = only()
    const reach = new Reach({ ...fakes(), statfs })
    expect(await reach.free('E:\\Apps\\a')).toBeNull()
    expect(await reach.look('E:\\x')).toBe('there')
  })

  it('does not hold the looks off a drive that cannot tell its free space', async () => {
    const reach = new Reach({ ...fakes(), statfs: () => Promise.reject(fail('ENOSYS')) })
    expect(await reach.free('E:\\a')).toBeNull()
    expect(await reach.look('E:\\x')).toBe('there')
  })

  it('does not ask a share or a relative path', async () => {
    const statfs = vi.fn()
    const reach = new Reach({ statfs })
    for (const p of [`${DEAD}\\a`, '\\\\?\\UNC\\server\\share\\a', 'apps\\a', 'D:a', '']) expect(await reach.free(p), p).toBeNull()
    expect(statfs).not.toHaveBeenCalled()
  })

  it('gives null within the limit for a hanging drive, and adds no second call', async () => {
    const statfs = vi.fn(() => new Promise<never>(() => undefined))
    const reach = new Reach({ statfs, now: () => clock })
    const first = reach.free('D:\\a')
    await pass(REACH_LIMIT_MS)
    expect(await first).toBeNull()
    expect(await reach.free('D:\\b')).toBeNull()
    const user = reach.free('D:\\b', true)
    await pass(REACH_USER_LIMIT_MS)
    expect(await user).toBeNull()
    expect(statfs).toHaveBeenCalledTimes(1)
  })
})
