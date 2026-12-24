import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Reminders, REMIND_RETRY_MS, type ReminderLook } from '../src/lib/reminders'

// When a waiting notification sounds again. The clock is the tests' own, apart from the timers, so a phone that froze
// the app (timers late, the clock not) can be played too.

const MIN = 60_000

let look: ReminderLook
let answer: 'sounded' | 'held' | 'gone'
let confirms: number
let confirm: () => Promise<unknown>
/** Minutes after the start at which something sounded. */
let sounds: number[]
/** How far the clock is ahead of the timers. */
let ahead: number
let start: number
let r: Reminders

const now = (): number => Date.now() + ahead
const at = (): number => Math.round(((now() - start) / MIN) * 100) / 100
const pass = (min: number): Promise<unknown> => vi.advanceTimersByTimeAsync(min * MIN)

beforeEach(() => {
  vi.useFakeTimers()
  look = 'waiting'
  answer = 'sounded'
  confirms = 0
  confirm = async () => undefined
  sounds = []
  ahead = 0
  start = Date.now()
  r = new Reminders({
    now,
    setTimer: (fn, ms) => setTimeout(fn, ms),
    clearTimer: (t) => clearTimeout(t as ReturnType<typeof setTimeout>),
    look: () => look,
    confirm: () => {
      confirms++
      return confirm()
    },
    sound: async (_, still) => {
      if (!still()) return 'held'
      if (answer === 'sounded') sounds.push(at())
      return answer
    }
  })
})
afterEach(() => vi.useRealTimers())

describe('a waiting notification nobody answers', () => {
  it('sounds again after 5 and 15 minutes, then never again', async () => {
    r.posted('a', 'q1', 1)
    await pass(4.9)
    expect(sounds).toEqual([])
    await pass(0.1)
    expect(sounds).toEqual([5])
    await pass(24 * 60)
    r.check('a')
    await pass(60)
    expect(sounds).toEqual([5, 15])
    expect(vi.getTimerCount()).toBe(0)
  })

  it('stops once it is answered, and a new prompt starts its own count', async () => {
    r.posted('a', 'q1', 1)
    await pass(6)
    look = 'gone'
    r.check('a')
    expect(vi.getTimerCount()).toBe(0)
    look = 'waiting'
    await pass(20)
    expect(sounds).toEqual([5])
    r.posted('a', 'q2', 1)
    await pass(60)
    expect(sounds).toEqual([5, 31, 41])
  })

  it('a prompt replaced before its first reminder leaves none behind', async () => {
    r.posted('a', 'q1', 1)
    await pass(4)
    r.posted('a', 'q2', 1)
    await pass(60)
    expect(sounds).toEqual([9, 19])
  })

  it('stops for good once the owner swiped it away or tapped it', async () => {
    r.posted('a', 'q1', 1)
    answer = 'gone'
    await pass(5)
    answer = 'sounded'
    r.check('a')
    await pass(60)
    r.posted('a', 'q1', 1)
    await pass(60)
    expect(sounds).toEqual([])
  })

  it('counts each computer on its own, and a forgotten one no more', async () => {
    r.posted('a', 'q1', 1)
    await pass(2)
    r.posted('b', 'q1', 1001)
    r.forget('a')
    await pass(60)
    expect(sounds).toEqual([7, 17])
  })
})

describe('a reminder that can not sound when it is due', () => {
  it('both missed: one sound, then none', async () => {
    r.posted('a', 'q1', 1)
    look = 'hold'
    await pass(40)
    expect(sounds).toEqual([])
    look = 'waiting'
    r.check('a')
    await pass(120)
    expect(sounds).toEqual([40])
  })

  it('only the first missed: it sounds, and the second at least 10 minutes later', async () => {
    r.posted('a', 'q1', 1)
    look = 'hold'
    await pass(14)
    look = 'waiting'
    r.check('a')
    await pass(9.9)
    expect(sounds).toEqual([14])
    r.check('a')
    await pass(120)
    expect(sounds).toEqual([14, 24])
  })

  it('judges a timer that fires late by the clock: never two sounds in a row', async () => {
    r.posted('a', 'q1', 1)
    await pass(1)
    // Android froze the app for half an hour.
    ahead = 30 * MIN
    await pass(4)
    expect(sounds).toEqual([35])
    await pass(120)
    expect(sounds).toEqual([35])
  })

  it('late by a little: the second still keeps its distance', async () => {
    r.posted('a', 'q1', 1)
    ahead = 7 * MIN
    await pass(5)
    expect(sounds).toEqual([12])
    await pass(120)
    expect(sounds).toEqual([12, 22])
  })

  it('a phone clock set back does not stretch the wait past the usual one', async () => {
    r.posted('a', 'q1', 1)
    ahead = -120 * MIN
    r.check('a')
    await pass(5)
    expect(sounds).toHaveLength(1)
    await pass(10)
    expect(sounds).toHaveLength(2)
  })

  it('makes sure of the connection first, and does not sound when that brings the answer', async () => {
    r.posted('a', 'q1', 1)
    confirm = async () => void (look = 'gone')
    await pass(60)
    expect(confirms).toBe(1)
    expect(sounds).toEqual([])
  })

  it('looks once more right before the sound, and holds it back if the app was opened', async () => {
    r.posted('a', 'q1', 1)
    confirm = async () => void (look = 'hold')
    await pass(6)
    expect(sounds).toEqual([])
    confirm = async () => undefined
    look = 'waiting'
    r.check('a')
    await pass(0)
    expect(sounds).toEqual([6])
  })

  it('one at a time, however often it is looked at', async () => {
    let go = (): void => undefined
    r.posted('a', 'q1', 1)
    confirm = () => new Promise<void>((done) => (go = done))
    await pass(5)
    r.check('a')
    r.check('a')
    expect(confirms).toBe(1)
    go()
    await pass(0)
    expect(sounds).toEqual([5])
  })

  it('waits while a button press is being sent, without going round and round', async () => {
    r.posted('a', 'q1', 1)
    answer = 'held'
    await pass(5)
    expect(confirms).toBe(1)
    answer = 'sounded'
    await vi.advanceTimersByTimeAsync(REMIND_RETRY_MS)
    expect(sounds).toHaveLength(1)
  })
})

describe('a press that answered nothing', () => {
  it('is left alone for 5 minutes, so its reason can be read', async () => {
    r.posted('a', 'q1', 1)
    look = 'hold'
    await pass(5.5)
    look = 'waiting'
    r.attended('a')
    await pass(4.9)
    expect(sounds).toEqual([])
    await pass(60)
    expect(sounds).toEqual([10.5, 20.5])
  })
})

describe('the same prompt posted again', () => {
  it('gets what was left of its two reminders', async () => {
    r.posted('a', 'q1', 1)
    await pass(6)
    // An answer that could not be sent: gone, and back.
    look = 'gone'
    r.check('a')
    look = 'waiting'
    r.posted('a', 'q1', 1)
    await pass(120)
    expect(sounds).toEqual([5, 21])
  })
})

describe('turning reminders off', () => {
  it('stops them at once, and turning them on again brings no old ones back', async () => {
    r.posted('a', 'q1', 1)
    r.posted('b', 'q2', 1001)
    await pass(1)
    r.stopAll()
    expect(vi.getTimerCount()).toBe(0)
    await pass(30)
    r.check('a')
    await pass(30)
    expect(sounds).toEqual([])
    r.posted('a', 'q3', 1)
    await pass(30)
    expect(sounds).toEqual([66, 76])
  })
})
