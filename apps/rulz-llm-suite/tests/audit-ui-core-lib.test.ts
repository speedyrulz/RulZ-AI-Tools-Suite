/// <reference lib="dom" />
// Attachments of which one cannot be read, too many pasted dataset lines, and durations and counts just below the next unit.
import { afterEach, describe, expect, it, vi } from 'vitest'
import { filesToAttachments } from '../src/renderer/src/lib/attachments'
import { MAX_DATASET_INPUTS, parsePasted } from '@shared/dataset'
import { fmtMs } from '../src/renderer/src/lib/bench'
import { formatCompact, formatDuration } from '../src/renderer/src/lib/format'

afterEach(() => vi.unstubAllGlobals())

describe('attachments', () => {
  it('keeps the files that could be read when another one cannot', async () => {
    const good = { name: 'a.txt', type: 'text/plain', size: 2, arrayBuffer: async () => new TextEncoder().encode('hi').buffer } as unknown as File
    const gone = { name: 'gone.txt', type: 'text/plain', size: 2, arrayBuffer: () => Promise.reject(new Error('The file could not be found.')) } as unknown as File
    const r = await filesToAttachments([good, gone, good])
    expect(r.attachments.map((a) => a.name)).toEqual(['a.txt', 'a.txt'])
    expect(r.errors).toHaveLength(1)
    expect(r.errors[0]).toContain('gone.txt')
  })
})

describe('pasted dataset inputs', () => {
  it('too many lines are a problem to show, not an error thrown while the form is drawn', () => {
    const line = 'x\n'
    expect(parsePasted(line.repeat(MAX_DATASET_INPUTS))).toMatchObject({ rows: { length: MAX_DATASET_INPUTS }, problem: null })
    expect(parsePasted(line.repeat(MAX_DATASET_INPUTS + 1))).toEqual({ rows: [], problem: 'At most 5,000 inputs per run.' })
  })
})

describe('durations', () => {
  it.each([formatDuration, fmtMs])('never shows 60 seconds', (f) => {
    expect(f(119_700)).toBe('2m 0s')
    expect(f(59_990)).toBe('1m 0s')
    expect(f(59_940)).toBe('59.9 s')
    expect(f(125_000)).toBe('2m 5s')
  })
  it('a count just below a million is not "1000.0K"', () => {
    expect(formatCompact(999_999)).toBe('1.0M')
    expect(formatCompact(999_949)).toBe('999.9K')
  })
})
