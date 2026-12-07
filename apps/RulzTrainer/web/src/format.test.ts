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
