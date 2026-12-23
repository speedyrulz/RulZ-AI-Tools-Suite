// Phase 6 of the overhaul, the light theme pass (4.143.0): what a sweep of every screen in light found under the
// acceptance rule (text 4.5:1, a field's outline 3:1), fixed in the app's style sheets. This file does the sums from
// the guide's tokens for both themes, with the numbers read out of the rules themselves, so a later change of a rule
// or of a token that breaks one of them fails here.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const dir = new URL('.', import.meta.url)
const sheet = (f: string) => readFileSync(new URL(f, dir), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
const tokens = JSON.parse(readFileSync(new URL('./guide/tokens.json', dir), 'utf8')) as { color: { tokens: { name: string; value: string | Record<string, string> }[] } }

type Rgb = [number, number, number]
const THEMES = ['dark', 'light'] as const

function hex(v: string): Rgb {
  const m = /^#([0-9a-f]{6})$/i.exec(v.trim())
  if (!m) throw new Error(`not a plain colour: ${v}`)
  return [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)) as Rgb
}
/** A token's colour in a theme, as the comfortable density maps it (--text is --comfortable-text, and so on). */
function token(name: string, theme: string): Rgb {
  const find = (n: string) => tokens.color.tokens.find((t) => t.name === n)
  const t = find(`comfortable-${name}`) ?? find(name)
  if (!t) throw new Error(`no token ${name}`)
  return hex(typeof t.value === 'string' ? t.value : t.value[theme])
}
const mix = (a: Rgb, b: Rgb, share: number): Rgb => a.map((v, i) => v * share + b[i] * (1 - share)) as Rgb
function lum(c: Rgb): number {
  const f = (v: number) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4) }
  return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
}
function ratio(a: Rgb, b: Rgb): number {
  const x = lum(a), y = lum(b)
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)
}
/** The declarations of every rule with exactly this selector, joined (`one`: there must be just one such rule). */
function rule(file: string, selector: string, one = true): string {
  const found = [...sheet(file).matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter((m) => m[1].trim() === selector)
  if (one) expect([file, selector, found.length]).toEqual([file, selector, 1])
  else expect(found.length).toBeGreaterThan(0)
  return found.map((m) => m[2]).join(' ')
}

describe('the light theme pass: text and outlines in both themes', () => {
  it('the words in an empty field are the faint text colour, 4.5:1 on every surface a field sits on', () => {
    expect(rule('styles.css', '::placeholder')).toMatch(/color:\s*var\(--faint\);\s*opacity:\s*1/)
    for (const theme of THEMES) for (const under of ['panel', 'panel-2', 'bg']) expect([theme, under, ratio(token('faint', theme), token(under, theme)) >= 4.5]).toEqual([theme, under, true])
  })

  it('a field is outlined with the strong border, 3:1 against a panel, the page and a raised panel', () => {
    expect(rule('runs.css', '.rz-input, .rz-select')).toMatch(/border:\s*1px solid var\(--border-strong\)/)
    expect(rule('datasets.css', '.ds-cap__box')).toMatch(/border:\s*1px solid var\(--border-strong\)/)
    expect(rule('styles.css', '.rz-search input')).toMatch(/border-color:\s*var\(--border-strong\)/)
    for (const theme of THEMES) for (const under of ['panel', 'panel-2', 'bg']) expect([theme, under, ratio(token('border-strong', theme), token(under, theme)) >= 3]).toEqual([theme, under, true])
    // the plain border, which fields had before, is a dividing line and far under 3:1: that was the finding
    expect(ratio(token('border', 'light'), token('panel', 'light'))).toBeLessThan(1.6)
  })

  it('the search box on the rail gets a slightly stronger outline: the rail is darker than a panel in light', () => {
    const m = /border-color:\s*color-mix\(in srgb, var\(--border-strong\) (\d+)%, var\(--text\)\)/.exec(rule('styles.css', '.rz-rail .rz-search input', false))
    expect(m).not.toBeNull()
    const share = Number(m![1]) / 100
    for (const theme of THEMES) expect([theme, ratio(mix(token('border-strong', theme), token('text', theme), share), token('rail', theme)) >= 3]).toEqual([theme, true])
    expect(ratio(token('border-strong', 'light'), token('rail', 'light'))).toBeLessThan(3)
  })

  it('the label of a setting that does not apply now is dimmed, and still 4.5:1', () => {
    const m = /opacity:\s*([\d.]+)/.exec(rule('train.css', '.tf--off .tf__label, .tf--off .tf__ctl, .tf--off .tf__inline'))
    const a = Number(m![1])
    for (const theme of THEMES) for (const under of ['panel', 'panel-2']) expect([theme, under, ratio(mix(token('text', theme), token(under, theme), a), token(under, theme)) >= 4.5]).toEqual([theme, under, true])
    expect(a).toBeLessThan(0.7) // still plainly dimmed
  })

  it('a link under the pointer turns to the accent text colour, 4.5:1 on the hover fill', () => {
    expect(rule('train.css', '.tf__more:hover')).toMatch(/color:\s*var\(--accent-text\)/)
    expect(rule('guided.css', '.gv .gv-rec__more.rz-btn:hover')).toMatch(/color:\s*var\(--accent-text\)/)
    for (const theme of THEMES) expect([theme, ratio(token('accent-text', theme), token('hover', theme)) >= 4.5]).toEqual([theme, true])
    expect(ratio(token('link', 'light'), token('hover', 'light'))).toBeLessThan(4.5)
  })

  it('a greyed menu entry dims its name, never the note that says why it is off', () => {
    const off = rule('runs.css', '.rz-menu__item[aria-disabled="true"]')
    expect(off).not.toMatch(/opacity/)
    expect(off).toMatch(/color:\s*color-mix\(in srgb, var\(--text\) \d+%, transparent\)/)
    expect(rule('runs.css', '.rz-menu__item[aria-disabled="true"] .rz-menu__note')).toMatch(/color:\s*var\(--muted\)/)
    for (const theme of THEMES) for (const under of ['panel', 'panel-2', 'hover']) expect([theme, under, ratio(token('muted', theme), token(under, theme)) >= 4.5]).toEqual([theme, under, true])
  })

  it('a greyed primary button keeps a label that can be read', () => {
    const off = rule('runs.css', '.rz-btn--primary:disabled, .rz-btn--primary[aria-disabled="true"]')
    expect(off).toMatch(/opacity:\s*1;\s*background:\s*var\(--accent-disabled-bg\);\s*color:\s*var\(--accent-disabled-fg\)/)
    for (const theme of THEMES) expect([theme, ratio(token('accent-disabled-fg', theme), token('accent-disabled-bg', theme)) >= 4.5]).toEqual([theme, true])
  })

  it('the primary button under the pointer keeps 4.5:1 under its label in both themes', () => {
    const m = /background:\s*color-mix\(in srgb, var\(--accent\) (\d+)%, var\(--bg\)\)/.exec(rule('runs.css', ':root:not([data-theme="light"]) .rz-btn--primary:hover:not(:disabled):not([aria-disabled="true"])'))
    expect(m).not.toBeNull()
    const dark = mix(token('accent', 'dark'), token('bg', 'dark'), Number(m![1]) / 100)
    expect(ratio(token('accent-fg', 'dark'), dark)).toBeGreaterThanOrEqual(4.5)
    expect(ratio(token('accent-fg', 'light'), token('accent-hover', 'light'))).toBeGreaterThanOrEqual(4.5)
    // the guide's own hover red in dark is the brighter one, and that was under 4.5:1
    expect(ratio(token('accent-fg', 'dark'), token('accent-hover', 'dark'))).toBeLessThan(4.5)
  })
})
