import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

// The design guide's rule: headings and labels are in sentence case, not set in capitals.

describe('headings', () => {
  it('are never set in capitals', () => {
    const src = join(__dirname, '../src')
    const files = (readdirSync(src, { recursive: true }) as string[]).filter((f) => /\.(tsx|css)$/.test(f) && !f.startsWith('shared'))
    expect(files.length).toBeGreaterThan(10)
    expect(files.filter((f) => /\buppercase\b|text-transform/.test(readFileSync(join(src, f), 'utf8')))).toEqual([])
  })
})
