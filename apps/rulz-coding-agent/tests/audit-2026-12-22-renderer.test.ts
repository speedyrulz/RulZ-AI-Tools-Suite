// Regression test for the renderer's pure helpers (the rest of that audit is in e2e/audit-renderer.e2e.ts).
import { describe, expect, it } from 'vitest'
import { formatDuration } from '../src/renderer/src/lib/format'

describe('formatDuration', () => {
  it('never reads 60 seconds', () => {
    expect([59_940, 59_970, 60_000, 119_400, 119_600, 3_599_700].map(formatDuration)).toEqual(['59.9 s', '1m 0s', '1m 0s', '1m 59s', '2m 0s', '60m 0s'])
  })
  it('keeps the short forms', () => {
    expect([null, 250, 1500, 12_340, 61_000].map(formatDuration)).toEqual(['—', '250 ms', '1.50 s', '12.3 s', '1m 1s'])
  })
})
