// Audit 2026-12-22 (speed, renderer): when the launcher looks up the newest Android releases on GitHub.
import { describe, expect, it } from 'vitest'
import { MIN_GAP_MS, RECHECK_MS, startPhoneChecks } from '../src/renderer/src/lib/phoneChecks'

function setup() {
  let time = 1_000_000
  let hidden = false
  let lookups = 0
  let tick: () => void = () => undefined
  let visible: () => void = () => undefined
  let refreshed: () => void = () => undefined
  startPhoneChecks({
    lookup: () => void lookups++,
    now: () => time,
    every: (fn, ms) => {
      expect(ms).toBe(RECHECK_MS)
      tick = fn
    },
    hidden: () => hidden,
    onVisible: (fn) => void (visible = fn),
    onRefreshed: (fn) => void (refreshed = fn)
  })
  return {
    get lookups() {
      return lookups
    },
    advance: (ms: number) => void (time += ms),
    setHidden: (h: boolean) => void (hidden = h),
    tick: () => tick(),
    visible: () => visible(),
    refreshed: () => refreshed()
  }
}

describe('phone release lookups', () => {
  it('looks up once on first use', () => {
    expect(setup().lookups).toBe(1)
  })

  it('the 30-minute timer looks up while the page shows, not while it is hidden', () => {
    const s = setup()
    s.advance(RECHECK_MS)
    s.setHidden(true)
    s.tick()
    expect(s.lookups).toBe(1)
    s.setHidden(false)
    s.tick()
    expect(s.lookups).toBe(2)
  })

  it('becoming visible looks up after 30 minutes, not after 5', () => {
    const s = setup()
    s.advance(5 * 60_000)
    s.visible()
    expect(s.lookups).toBe(1)
    s.advance(RECHECK_MS - 5 * 60_000)
    s.visible()
    expect(s.lookups).toBe(2)
  })

  it('a finished refresh looks up, but not within a minute of the last lookup', () => {
    const s = setup()
    s.refreshed()
    expect(s.lookups).toBe(1)
    s.advance(MIN_GAP_MS)
    s.refreshed()
    expect(s.lookups).toBe(2)
  })
})
