import { describe, expect, it } from 'vitest'
import { backgroundLockData, isBackgroundMode, sentInBackground, showAtStart, type StartWindow } from '../src/main/backgroundMode'

describe('isBackgroundMode (RULZ_BACKGROUND)', () => {
  it('is on for 1, true, yes and on in any case, with spaces around', () => {
    for (const v of ['1', 'true', 'TRUE', 'Yes', 'on', 'ON', ' 1 ', '\ttrue\n']) {
      expect(isBackgroundMode({ RULZ_BACKGROUND: v }), JSON.stringify(v)).toBe(true)
    }
  })
  it('is off when unset, empty or anything else', () => {
    expect(isBackgroundMode({})).toBe(false)
    for (const v of ['', '0', 'false', 'no', 'off', '2', 'enabled', 'yes please']) {
      expect(isBackgroundMode({ RULZ_BACKGROUND: v }), JSON.stringify(v)).toBe(false)
    }
  })
  it('reads process.env by default', () => {
    const before = process.env.RULZ_BACKGROUND
    try {
      process.env.RULZ_BACKGROUND = 'on'
      expect(isBackgroundMode()).toBe(true)
      delete process.env.RULZ_BACKGROUND
      expect(isBackgroundMode()).toBe(false)
    } finally {
      if (before === undefined) delete process.env.RULZ_BACKGROUND
      else process.env.RULZ_BACKGROUND = before
    }
  })
})

describe('what a second copy hands to the running one', () => {
  it('carries the sender\'s own setting in the lock data', () => {
    expect(backgroundLockData({ RULZ_BACKGROUND: '1' })).toEqual({ rulzBackground: true })
    expect(backgroundLockData({})).toEqual({ rulzBackground: false })
  })
  it('keeps the running window quiet only when the SENDER said background', () => {
    expect(sentInBackground({ rulzBackground: true })).toBe(true)
    expect(sentInBackground({ launch: 'x', rulzBackground: true })).toBe(true)
    for (const d of [undefined, null, {}, { rulzBackground: false }, { rulzBackground: 'true' }, [], 'on', 1]) {
      expect(sentInBackground(d), JSON.stringify(d)).toBe(false)
    }
  })
  it('does not read the running process\'s own environment', () => {
    const before = process.env.RULZ_BACKGROUND
    try {
      process.env.RULZ_BACKGROUND = '1'
      expect(sentInBackground({ rulzBackground: false })).toBe(false)
    } finally {
      if (before === undefined) delete process.env.RULZ_BACKGROUND
      else process.env.RULZ_BACKGROUND = before
    }
  })
})

describe('showAtStart', () => {
  function fake(): StartWindow & { calls: string[]; restore(): void } {
    const calls: string[] = []
    let onRestore: (() => void) | null = null
    return {
      calls,
      show: () => void calls.push('show'),
      focus: () => void calls.push('focus'),
      minimize: () => void calls.push('minimize'),
      maximize: () => void calls.push('maximize'),
      once: (_event, listener) => void (onRestore = listener),
      restore: () => {
        calls.push('restore')
        const l = onRestore
        onRestore = null
        l?.()
      }
    }
  }

  it('shows, maximizes as saved and focuses on a normal start', () => {
    const w = fake()
    showAtStart(w, { background: false, maximized: true })
    expect(w.calls).toEqual(['maximize', 'show', 'focus'])
    const n = fake()
    showAtStart(n, { background: false, maximized: false })
    expect(n.calls).toEqual(['show', 'focus'])
  })

  it('in background mode only minimizes, and maximizes when the user first brings back a window saved as maximized', () => {
    const w = fake()
    showAtStart(w, { background: true, maximized: true })
    expect(w.calls).toEqual(['minimize'])
    w.restore()
    expect(w.calls).toEqual(['minimize', 'restore', 'maximize'])
    w.restore()
    expect(w.calls).toEqual(['minimize', 'restore', 'maximize', 'restore'])
  })

  it('in background mode leaves a window saved at its normal size alone when it is brought back', () => {
    const w = fake()
    showAtStart(w, { background: true, maximized: false })
    w.restore()
    expect(w.calls).toEqual(['minimize', 'restore'])
  })
})
