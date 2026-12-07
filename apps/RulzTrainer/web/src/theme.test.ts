import { describe, expect, it } from 'vitest'
import { otherTheme, readTheme, writeTheme } from './theme'

function fake(initial: Record<string, string> = {}) {
  const m = new Map(Object.entries(initial))
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), m }
}

describe('theme', () => {
  it('is dark by default and for junk', () => {
    expect(readTheme(fake())).toBe('dark')
    expect(readTheme(fake({ 'rulz.theme': 'purple' }))).toBe('dark')
  })
  it('reads the classic UI key', () => {
    expect(readTheme(fake({ 'rulz.theme': 'light' }))).toBe('light')
  })
  it('writes light and dark under rulz.theme', () => {
    const s = fake()
    writeTheme('light', s)
    expect(s.m.get('rulz.theme')).toBe('light')
    writeTheme('dark', s)
    expect(readTheme(s)).toBe('dark')
    expect(otherTheme('dark')).toBe('light')
  })
  it('survives blocked storage', () => {
    const bad = { getItem: () => { throw new Error('blocked') }, setItem: () => { throw new Error('blocked') } }
    expect(readTheme(bad)).toBe('dark')
    expect(() => writeTheme('light', bad)).not.toThrow()
  })
})
