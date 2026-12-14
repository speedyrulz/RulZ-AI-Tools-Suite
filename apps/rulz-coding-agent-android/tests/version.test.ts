import { describe, expect, it } from 'vitest'
import { computerAtLeast, MESSAGE_ACTIONS_MIN_VERSION, NOTES_MIN_VERSION, parseVersion } from '../src/lib/version'

describe('computerAtLeast', () => {
  it('compares number by number, not as text', () => {
    expect(computerAtLeast('0.27.1', '0.11.0')).toBe(true)
    expect(computerAtLeast('0.9.2', '0.11.0')).toBe(false)
    expect(computerAtLeast('0.10.9', '0.11.0')).toBe(false)
    expect(computerAtLeast('0.11.0', '0.11.0')).toBe(true)
    expect(computerAtLeast('0.12.0', '0.11.0')).toBe(true)
    expect(computerAtLeast('1.0.0', '0.99.99')).toBe(true)
  })
  it('treats a pre-release suffix as that version', () => {
    expect(computerAtLeast('0.28.0-beta', '0.28.0')).toBe(true)
    expect(computerAtLeast('0.11.0-rc.1', '0.12.0')).toBe(false)
    expect(computerAtLeast('0.12.0+build5', '0.12.0')).toBe(true)
  })
  it('pads missing parts and accepts a leading v', () => {
    expect(computerAtLeast('0.12', '0.12.0')).toBe(true)
    expect(computerAtLeast('1', '0.12.0')).toBe(true)
    expect(computerAtLeast('v0.12.0', '0.12.0')).toBe(true)
    expect(computerAtLeast('0.12.0.1', '0.12.0')).toBe(true)
  })
  it('a missing or garbled version is never enough', () => {
    expect(computerAtLeast(undefined, '0.11.0')).toBe(false)
    expect(computerAtLeast(null, '0.11.0')).toBe(false)
    expect(computerAtLeast('', '0.11.0')).toBe(false)
    expect(computerAtLeast('unknown', '0.11.0')).toBe(false)
    expect(computerAtLeast('0.x.1', '0.11.0')).toBe(false)
    expect(computerAtLeast('0.12.0', 'garbled')).toBe(false)
  })
  it('knows the gates of the three features', () => {
    expect(NOTES_MIN_VERSION).toBe('0.11.0')
    expect(MESSAGE_ACTIONS_MIN_VERSION).toBe('0.12.0')
    expect(parseVersion(' 0.27.1 ')).toEqual([0, 27, 1])
  })
})
