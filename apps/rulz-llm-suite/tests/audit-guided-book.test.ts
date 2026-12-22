// Audit: exporting the book (src/main/guided/bookFiles.ts, src/shared/guidedBook.ts).
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { publishBookFiles } from '../src/main/guided/bookFiles'
import { parseInline } from '@shared/guidedBook'

let root = ''
beforeEach(() => void (root = mkdtempSync(join(tmpdir(), 'rulz-audit-book-'))))
afterEach(() => rmSync(root, { recursive: true, force: true }))

describe('a drive without hard links on Windows (exFAT, FAT32)', () => {
  it('EISDIR from link (how libuv reports ERROR_INVALID_FUNCTION) falls back to an exclusive create', async () => {
    // CreateHardLink on exFAT or FAT32 fails with ERROR_INVALID_FUNCTION, and Node gives it the code EISDIR.
    const link = (): Promise<void> => Promise.reject(Object.assign(new Error('EISDIR: illegal operation on a directory, link'), { code: 'EISDIR' }))
    const r = await publishBookFiles({ dir: root, slug: 'the-long-night', files: [{ format: 'markdown', data: new TextEncoder().encode('# Book\n') }], hooks: { link } })
    expect(r.files).toEqual(['the-long-night.md'])
    expect(readdirSync(root)).toEqual(['the-long-night.md'])
    expect(readFileSync(join(root, 'the-long-night.md'), 'utf8')).toBe('# Book\n')
  })
})

describe('nested emphasis', () => {
  const flat = (s: string): string => parseInline(s).map((r) => `${r.b ? 'B' : ''}${r.i ? 'I' : ''}[${r.t}]`).join('')
  it.each([
    ['*He said **no***', 'I[He said ]BI[no]'],
    ['***No** he said*', 'BI[No]I[ he said]'],
    ['_He said __no___', 'I[He said ]BI[no]'],
    ['___No__ he said_', 'BI[No]I[ he said]'],
    ['***No** he **said***', 'BI[No]I[ he ]BI[said]'],
    ['*He **really** said **no***, twice.', 'I[He ]BI[really]I[ said ]BI[no][, twice.]']
  ])('bold at an edge of italic text: %s', (s, want) => {
    expect(flat(s)).toBe(want)
  })
  it.each([
    ['**He said *no***', 'B[He said ]BI[no]'],
    ['***No* he said**', 'BI[No]B[ he said]'],
    ['***both***', 'BI[both]'],
    ['***No** he said', 'B[*No][ he said]'],
    ['*one* and ***two***', 'I[one][ and ]BI[two]']
  ])('the other nestings read as before: %s', (s, want) => {
    expect(flat(s)).toBe(want)
  })
  it('stays fast on long lines of these markers', () => {
    for (const unit of ['***a** ', '*a **b ', '***a* b** ', '*a **b*** ']) {
      const t0 = Date.now()
      parseInline(unit.repeat(20_000))
      expect(Date.now() - t0, unit).toBeLessThan(2000)
    }
  })
})
