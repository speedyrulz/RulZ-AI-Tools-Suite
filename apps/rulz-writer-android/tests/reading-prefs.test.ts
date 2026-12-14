import { describe, expect, it } from 'vitest'
import {
  DEFAULT_LINE_SPACING,
  DEFAULT_TEXT_SIZE,
  LINE_SPACINGS,
  TEXT_SIZES,
  lineHeightOf,
  parseLineSpacing,
  parseTextSize,
  readingStyle,
  textSizePx
} from '../src/lib/readingPrefs'

describe('reading preferences', () => {
  it('has today\'s look as the defaults', () => {
    expect(DEFAULT_TEXT_SIZE).toBe('medium')
    expect(DEFAULT_LINE_SPACING).toBe('normal')
    expect(readingStyle(DEFAULT_TEXT_SIZE, DEFAULT_LINE_SPACING)).toEqual({ fontSize: '16px', lineHeight: 1.7 })
  })

  it('maps every size and spacing to its value', () => {
    expect(TEXT_SIZES.map((s) => textSizePx(s.value))).toEqual([14, 16, 18, 20])
    expect(LINE_SPACINGS.map((s) => lineHeightOf(s.value))).toEqual([1.5, 1.7, 1.9])
  })

  it('accepts every allowed stored value', () => {
    for (const s of TEXT_SIZES) expect(parseTextSize(s.value)).toBe(s.value)
    for (const s of LINE_SPACINGS) expect(parseLineSpacing(s.value)).toBe(s.value)
  })

  it('falls back to the default for missing, corrupt or unknown values', () => {
    for (const bad of [null, undefined, '', 'huge', 16, {}, [], true, 'Large']) {
      expect(parseTextSize(bad)).toBe('medium')
      expect(parseLineSpacing(bad)).toBe('normal')
    }
  })
})
