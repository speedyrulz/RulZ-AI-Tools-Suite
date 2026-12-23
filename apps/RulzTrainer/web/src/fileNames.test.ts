// Two modules whose names differ only in letter case (RunBand.tsx and runBand.ts) are one file to Windows: the import
// of one finds the other and the build fails there, while Linux builds it. Keep module names apart by more than case.
import { readdirSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

describe('module file names', () => {
  it('no two modules differ only in letter case', () => {
    const names = readdirSync(new URL('.', import.meta.url)).filter((f) => /\.tsx?$/.test(f) && !/\.test\.tsx?$/.test(f) && !f.endsWith('.d.ts')).map((f) => f.replace(/\.tsx?$/, ''))
    expect(names.length).toBeGreaterThan(100)
    const seen = new Map<string, string>()
    const clashes: string[] = []
    for (const n of names) {
      const k = n.toLowerCase()
      if (seen.has(k)) clashes.push(`${seen.get(k)} / ${n}`)
      else seen.set(k, n)
    }
    expect(clashes).toEqual([])
  })
})
