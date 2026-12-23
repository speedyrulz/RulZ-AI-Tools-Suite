import { describe, expect, it } from 'vitest'
import { scrub } from '../src/main/re/traces'

/** The pattern scrub() stands for; too slow for long text without a break. */
const old = (s: string): string => s.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, 'user@example.com')

describe('scrub', () => {
  it('replaces the same text as the plain pattern', () => {
    let seed = 7
    const rnd = (n: number): number => (seed = (seed * 48271) % 2147483647) % n
    const parts = ['a', 'Bc', '7', '.', '..', '-', '_', '%', '+', '@', '@', '@b.com', '.org', 'x@y.co', ' ', '\n', '"', '\u00e9', '\ud83d\ude00', '$&']
    let changed = 0
    for (let i = 0; i < 50_000; i++) {
      let s = ''
      for (let n = rnd(16); n >= 0; n--) s += parts[rnd(parts.length)]
      const want = old(s)
      if (want !== s) changed++
      if (scrub(s) !== want) expect(scrub(s), JSON.stringify(s)).toBe(want)
    }
    expect(changed).toBeGreaterThan(5_000)
  })

  it('finds an address that starts right where the one before it ends', () => {
    expect(scrub('a@b.com1x@d.org')).toBe('user@example.comuser@example.com')
  })

  it('handles megabytes of text without a break', () => {
    const blob = 'iVBORw0KGgo'.repeat(400_000)
    const at = Date.now()
    expect(scrub(blob) === blob).toBe(true)
    expect(scrub(`${blob} me@host.net`) === `${blob} user@example.com`).toBe(true)
    expect(scrub(`${blob}@host.net`)).toBe('user@example.com')
    expect(scrub(`me@${blob}`) === `me@${blob}`).toBe(true)
    expect(scrub('a@'.repeat(1_000_000)).length).toBe(2_000_000)
    expect(Date.now() - at).toBeLessThan(10_000)
  }, 20_000)
})
