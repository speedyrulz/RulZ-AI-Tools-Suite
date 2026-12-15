import { describe, expect, it } from 'vitest'
import { formatSize, formatWhen, historyRows, parseStamp, sameText } from '../src/lib/history'

describe('parseStamp', () => {
  it('reads a plain stamp as UTC', () => {
    expect(parseStamp('20261122T101500')).toBe(Date.UTC(2026, 10, 22, 10, 15, 0))
    expect(new Date(parseStamp('20261122T101500')!).toISOString()).toBe('2026-11-22T10:15:00.000Z')
  })
  it('accepts the same-second suffix', () => {
    expect(parseStamp('20261122T101500-2')).toBe(parseStamp('20261122T101500'))
    expect(parseStamp('20261122T101500-13')).not.toBeNull()
  })
  it('rejects anything malformed', () => {
    for (const s of ['', 'abc', '20261122', '20261122T1015', '20261122T101500-', '20261122T101500-x', '20261322T101500', '20260231T101500', '20261122T256000', ' 20261122T101500']) {
      expect(parseStamp(s), s).toBeNull()
    }
  })
})

describe('formatWhen', () => {
  const now = new Date(2026, 10, 22, 12, 0, 0).getTime()
  it('says Today and Yesterday in local time', () => {
    expect(formatWhen(new Date(2026, 10, 22, 10, 15).getTime(), now)).toBe('Today 10:15')
    expect(formatWhen(new Date(2026, 10, 21, 18, 2).getTime(), now)).toBe('Yesterday 18:02')
  })
  it('uses a short date otherwise, with the year when it differs', () => {
    expect(formatWhen(new Date(2026, 10, 3, 9, 5).getTime(), now)).toBe('3 Nov 09:05')
    expect(formatWhen(new Date(2025, 11, 31, 23, 59).getTime(), now)).toBe('31 Dec 2025 23:59')
  })
  it('handles the first of the month', () => {
    const n = new Date(2026, 11, 1, 8, 0).getTime()
    expect(formatWhen(new Date(2026, 10, 30, 20, 0).getTime(), n)).toBe('Yesterday 20:00')
  })
})

describe('formatSize', () => {
  it('formats bytes, KB and MB', () => {
    expect(formatSize(0)).toBe('0 B')
    expect(formatSize(812)).toBe('812 B')
    expect(formatSize(4300)).toBe('4.2 KB')
    expect(formatSize(1.5 * 1024 * 1024)).toBe('1.5 MB')
    expect(formatSize(-1)).toBe('')
  })
})

describe('sameText', () => {
  it('ignores CRLF versus LF only', () => {
    expect(sameText('a\r\nb', 'a\nb')).toBe(true)
    expect(sameText('a\nb', 'a\nb ')).toBe(false)
  })
})

describe('historyRows', () => {
  it('skips bad stamps and sorts newest first', () => {
    const rows = historyRows(
      [
        { stamp: '20261122T101500', snapshot: 'a', bytes: 100 },
        { stamp: 'junk', snapshot: 'b', bytes: 1 },
        { stamp: '20261122T101500-2', snapshot: 'c', bytes: 2048 },
        { stamp: '20261123T000000', snapshot: 'd', bytes: 5 }
      ],
      new Date(2026, 10, 25).getTime()
    )
    expect(rows.map((r) => r.snapshot)).toEqual(['d', 'c', 'a'])
    expect(rows[1].size).toBe('2.0 KB')
  })
})
