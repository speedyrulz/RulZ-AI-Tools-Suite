import { describe, expect, it } from 'vitest'
import { creditText, etaText, gbText, groupInt } from './format'

describe('etaText (the classic eta_text)', () => {
  it('shows nothing for none or zero', () => {
    expect(etaText(null)).toBe('')
    expect(etaText(0)).toBe('')
    expect(etaText(undefined)).toBe('')
    expect(etaText(-5)).toBe('')
    expect(etaText(NaN)).toBe('')
    expect(etaText(Infinity)).toBe('')
  })
  it('under a minute, minutes, hours', () => {
    expect(etaText(30)).toBe('under a minute')
    expect(etaText(2520)).toBe('42 min')
    expect(etaText(11100)).toBe('3 h 05 min')
    expect(etaText(3600)).toBe('1 h 00 min')
  })
  it('rounds halves to even like Python', () => {
    expect(etaText(90)).toBe('2 min') // 1.5 -> 2
    expect(etaText(150)).toBe('2 min') // 2.5 -> 2
  })
})

describe('numbers', () => {
  it('groups thousands', () => {
    expect(groupInt(1200)).toBe('1,200')
    expect(gbText(412.3)).toBe('412 GB')
    expect(creditText(12.34, 40.5)).toBe('$12.34 · 41 h')
    expect(creditText(5, null)).toBe('$5.00')
  })
})

import { durationText, fourDecimals, oneDecimal, percentOf, sciText, wholePercent, whenText } from './format'

describe('run page text', () => {
  it('learning rate like the classic .2e', () => {
    expect(sciText(1e-4)).toBe('1.00e-04')
    expect(sciText(0.0000123456)).toBe('1.23e-05')
    expect(sciText(1.5e-10)).toBe('1.50e-10')
    expect(sciText(null)).toBe('-')
    expect(sciText(0)).toBe('0.00e+00')
  })
  it('numbers and spans', () => {
    expect(oneDecimal(51.234, '%')).toBe('51.2%')
    expect(oneDecimal(null)).toBe('n/a')
    expect(fourDecimals(0.08123)).toBe('0.0812')
    expect(fourDecimals(undefined)).toBe('-')
    expect(durationText(40)).toBe('40 s')
    expect(durationText(1260)).toBe('21 min')
    expect(durationText(-1)).toBe('')
    expect(percentOf(1200, 3000)).toBe(40)
    expect(percentOf(5, 0)).toBeNull()
    expect(percentOf(9000, 3000)).toBe(100)
    // 100 only when the whole is reached: the last steps of a run are not "done"
    expect(percentOf(399, 400)).toBe(99)
    expect(percentOf(400, 400)).toBe(100)
    expect(percentOf(1, 400)).toBe(0)
    expect(wholePercent(0.996)).toBe(99)
    expect(wholePercent(1)).toBe(100)
    expect(wholePercent(-1)).toBe(0)
    expect(wholePercent(Number.NaN)).toBe(0)
    expect(whenText(null)).toBe('')
    expect(whenText(1_800_000_000)).toMatch(/\d/)
  })
})
