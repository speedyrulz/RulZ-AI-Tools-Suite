import { describe, expect, it, vi } from 'vitest'
import { Badge, Chip } from '../../src/renderer/src/components/ui'

// Open points of the UI audit, 30 December 2026: red words on the red wash can be read on every surface they sit on,
// also on a grey (panel-2) row: the running job in the Queue, a LoRA's row.
// vitest empties a style sheet that is imported, and the renderer's tests have no Node types: read it as a file
const { readFileSync } = await vi.importActual<{ readFileSync: (file: URL, encoding: 'utf8') => string }>('node:fs')
const css = readFileSync(new URL('../../src/renderer/src/styles.css', import.meta.url), 'utf8')

/** The colour variables of the first rule that starts with this selector. */
function tokens(selector: string): Record<string, string> {
  const at = css.search(new RegExp(`^${selector.replace('.', '\\.')} \\{`, 'm'))
  return Object.fromEntries([...css.slice(at, css.indexOf('}', at)).matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]))
}

type Rgba = [number, number, number, number]

function rgba(colour: string): Rgba {
  const hex = /^#([0-9a-f]{6})$/i.exec(colour)
  if (hex) return [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16)).concat(1) as Rgba
  const fn = /^rgb\((\d+) (\d+) (\d+) \/ ([\d.]+)\)$/.exec(colour)
  if (!fn) throw new Error(`not a colour this test reads: ${colour}`)
  return fn.slice(1).map(Number) as Rgba
}

const over = (top: Rgba, under: Rgba): Rgba => [...[0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3])), 1] as Rgba
const light = (c: Rgba): number =>
  c.slice(0, 3).map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0)
const contrast = (a: Rgba, b: Rgba): number => (Math.max(light(a), light(b)) + 0.05) / (Math.min(light(a), light(b)) + 0.05)

/** The word against what these classes paint on that surface: the background colour, then the wash laid on it. */
function onSurface(className: string, theme: Record<string, string>, surface: string): number {
  const classes = className.split(/\s+/)
  let under = rgba(theme[surface])
  for (const c of classes) {
    const name = /^bg-([a-z0-9-]+)$/.exec(c)?.[1]
    if (name && theme[name]) under = over(rgba(theme[name]), under)
  }
  for (const c of classes) {
    const wash = /^bg-\[linear-gradient\(var\(--([\w-]+)\),var\(--\1\)\)\]$/.exec(c)?.[1]
    if (wash) under = over(rgba(theme[wash]), under)
  }
  return contrast(rgba(theme['accent-text']), under)
}

const badge = (): string => Badge({ children: 'Running', tone: 'accent' }).props.className
const chip = (): string => Chip({ active: true, children: 'examplecombo' }).props.className

describe('red words on the red wash', () => {
  const themes = { light: tokens(':root'), dark: tokens('.dark') }

  it.each([
    ['the Running badge', badge],
    ['a chosen chip', chip]
  ])('%s can be read on the window, a card and a grey row, in both themes', (_name, classes) => {
    for (const theme of Object.values(themes)) {
      for (const surface of ['bg', 'panel', 'panel-2']) expect(onSurface(classes(), theme, surface)).toBeGreaterThanOrEqual(4.5)
    }
  })
})
