// Colours of the second interface audit (2026-12-30), read from the stylesheet (design guide: text 4.5:1).
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

describe('colours (design guide, text 4.5:1)', () => {
  const css = readFileSync(resolve(__dirname, '../src/renderer/src/styles.css'), 'utf8')
  const theme = (selector: string): ((name: string) => number[]) => {
    const block = css.slice(css.indexOf(`${selector} {`), css.indexOf('}', css.indexOf(`${selector} {`)))
    return (name) => {
      const hex = new RegExp(`--${name}: #([0-9a-f]{6});`).exec(block)?.[1]
      if (!hex) throw new Error(`No --${name} in ${selector}`)
      return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16))
    }
  }
  const lum = (c: number[]): number => {
    const [r, g, b] = c.map((v) => (v / 255 <= 0.03928 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }
  const contrast = (a: number[], b: number[]): number => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05)

  it('white on the dark hover of a primary button', () => {
    const t = theme('.dark')
    expect(contrast(t('accent-fg'), t('accent-hover'))).toBeGreaterThanOrEqual(4.5)
  })
  it('green words on the light surfaces', () => {
    const t = theme(':root')
    for (const surface of ['bg', 'panel', 'panel-2']) expect(contrast(t('ok-text'), t(surface))).toBeGreaterThanOrEqual(4.5)
  })
})
