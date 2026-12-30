// Second interface audit (2026-12-30): the colours that were under 4.5:1. The rest of its tests are in
// renderer/audit-2026-12-30-uiux2.test.tsx.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

const CSS = readFileSync(join(__dirname, '../src/renderer/src/styles.css'), 'utf8')
type Rgb = [number, number, number]
function tokens(selector: ':root' | '.dark'): Record<string, string> {
  const at = CSS.search(new RegExp(`^${selector.replace('.', '\\.')} \\{`, 'm'))
  const block = CSS.slice(at, CSS.indexOf('\n}', at))
  return Object.fromEntries([...block.matchAll(/--([\w-]+): (#[0-9a-f]{6});/g)].map((m) => [m[1], m[2]]))
}
const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Rgb
const over = (top: Rgb, alpha: number, under: Rgb): Rgb => top.map((v, i) => v * alpha + under[i] * (1 - alpha)) as Rgb
const luminance = (c: Rgb): number => {
  const [r, g, b] = c.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
const contrast = (a: Rgb, b: Rgb): number => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (hi + 0.05) / (lo + 0.05)
}

describe('contrast', () => {
  it('green status words reach 4.5:1 on every panel, also on the green tint of a badge', () => {
    for (const theme of [':root', '.dark'] as const) {
      const t = tokens(theme)
      expect(t['ok-text'], theme).toBeDefined()
      for (const under of ['bg', 'panel', 'panel-2']) {
        expect(contrast(rgb(t['ok-text']), over(rgb(t.ok), 0.1, rgb(t[under]))), `${theme} ${under}`).toBeGreaterThanOrEqual(4.5)
        expect(contrast(rgb(t['ok-text']), rgb(t[under])), `${theme} ${under}`).toBeGreaterThanOrEqual(4.5)
      }
    }
  })

  it('white on the hovered primary button reaches 4.5:1 in both themes', () => {
    for (const theme of [':root', '.dark'] as const) {
      // accent-fg is white in both themes
      expect(contrast([255, 255, 255], rgb(tokens(theme)['accent-hover'])), theme).toBeGreaterThanOrEqual(4.5)
    }
  })
})
