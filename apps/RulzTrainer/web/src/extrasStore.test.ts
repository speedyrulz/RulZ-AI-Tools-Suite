// The keys of the Compare extras: one per body whose outcome is not known, kept until a clear answer.
import { describe, expect, it } from 'vitest'
import { KeptAttempts } from './extrasStore'

const make = (max = 50) => { let n = 0; return new KeptAttempts(() => `key${++n}`, max) }

describe('KeptAttempts', () => {
  it('A lost, B started, A again: A\'s own key comes back, B\'s is gone', () => {
    const k = make()
    const a = k.begin('A')
    k.settle('lost')
    const b = k.begin('B')
    k.settle('started')
    expect(b).not.toBe(a)
    expect(k.holds('A')).toBe(true)
    expect(k.holds('B')).toBe(false)
    expect(k.begin('A')).toBe(a)
  })
  it('keeps the key for lost, busy and unknown, drops it for any clear answer', () => {
    const k = make()
    for (const kind of ['lost', 'busy', 'unknown']) { k.begin(kind); k.settle(kind); expect(k.holds(kind)).toBe(true) }
    const first = k.begin('lost')
    k.settle('refused')
    expect(k.holds('lost')).toBe(false)
    expect(k.begin('lost')).not.toBe(first)
  })
  it('is bounded: the oldest kept keys go first', () => {
    const k = make(3)
    for (const s of ['a', 'b', 'c', 'd']) { k.begin(s); k.settle('lost') }
    expect(['a', 'b', 'c', 'd'].map((s) => k.holds(s))).toEqual([false, true, true, true])
  })
})
