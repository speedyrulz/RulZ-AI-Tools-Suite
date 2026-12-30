import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

// UI audit of 30 December 2026: coloured messages ("Saved.", an error) can be read in the light theme. sonner's own
// green, blue and yellow words are under 4.5:1 on their backgrounds, so styles.css gives them the app's text colours.
const root = join(__dirname, '..')
const own = readFileSync(join(root, 'src/renderer/src/styles.css'), 'utf8')
const theirs = readFileSync(join(root, 'node_modules/sonner/dist/styles.css'), 'utf8')

/** The variables of the first rule whose selector ends in this. */
function rule(css: string, selector: string): Record<string, string> {
  const at = css.indexOf(`${selector} {`)
  if (at < 0) return {}
  return Object.fromEntries([...css.slice(at, css.indexOf('}', at)).matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]))
}

function rgb(colour: string): number[] {
  const hsl = /^hsl\(([\d.]+),\s*([\d.]+)%,\s*([\d.]+)%\)$/.exec(colour)
  if (!hsl) return [1, 3, 5].map((i) => parseInt(colour.slice(i, i + 2), 16) / 255)
  const [h, s, l] = [Number(hsl[1]), Number(hsl[2]) / 100, Number(hsl[3]) / 100]
  return [0, 8, 4].map((n) => {
    const k = (n + h / 30) % 12
    return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1))
  })
}
const light = (c: string): number => rgb(c).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0)
const contrast = (a: string, b: string): number => (Math.max(light(a), light(b)) + 0.05) / (Math.min(light(a), light(b)) + 0.05)

describe('coloured messages in the light theme', () => {
  const selector = "[data-sonner-toaster][data-sonner-theme='light']"
  const base = rule(theirs, selector)
  const ours = rule(own, `html ${selector}`)
  const tokens = rule(own, ':root')
  it.each(['success', 'info', 'warning', 'error'])('%s can be read', (kind) => {
    const text = (ours[`--${kind}-text`] ?? base[`--${kind}-text`]).replace(/^var\((.+)\)$/, (_all, name: string) => tokens[name])
    expect(contrast(text, base[`--${kind}-bg`])).toBeGreaterThanOrEqual(4.5)
  })
})
