// The design guide's headings rule: sentence case everywhere, capitals only for the brand label. A heading, table head
// or label must not go back to capitals by a class or a style.
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { describe, expect, it } from 'vitest'

const root = join(__dirname, '..', 'src', 'renderer')

/** The brand labels, by their file and a class of the same line. The copy of the design guide is not checked. */
const BRAND = [
  { file: 'src/components/TopBar.tsx', mark: 'tracking-[0.2em]' },
  { file: 'src/pages/HomePage.tsx', mark: 'tracking-[0.42em]' }
]
const GUIDE = 'src/flow/guide/'

const capitals = readdirSync(root, { recursive: true, encoding: 'utf-8' })
  .map((f) => f.replace(/\\/g, '/'))
  .filter((f) => /\.(tsx?|css|html)$/.test(f) && !f.startsWith(GUIDE))
  .flatMap((file) =>
    readFileSync(join(root, file), 'utf-8')
      .split(/\r?\n/)
      .map((text, i) => ({ file, line: i + 1, text }))
      .filter(({ text }) => /\buppercase\b|small-caps/.test(text))
  )

const isBrand = (brand: (typeof BRAND)[number], at: { file: string; text: string }): boolean => at.file === brand.file && at.text.includes(brand.mark)

describe('headings in sentence case', () => {
  it('writes only the brand labels in capitals', () => {
    const others = capitals.filter((at) => !BRAND.some((b) => isBrand(b, at)))
    expect(others.map((at) => `${relative(join(root, '..', '..'), join(root, at.file)).replace(/\\/g, '/')}:${at.line}`)).toEqual([])
  })

  it('keeps each brand label, once', () => {
    for (const brand of BRAND) expect(capitals.filter((at) => isBrand(brand, at))).toHaveLength(1)
  })
})
