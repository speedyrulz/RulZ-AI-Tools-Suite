// Every page takes its font sizes from the guide's type tokens (`font: var(--text-...)`): no `font-size` in pixels in
// any style sheet of the app. The sheets joined the list one phase of the overhaul at a time
// (docs/new-ui-overhaul-plan.md); since 4.136.0 it is all of them, read from the folder, so a new sheet is checked too.
// The guide's own copies (src/guide/) are not the app's to change.
import { readdirSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const dir = new URL('.', import.meta.url)
const read = (f: string) => readFileSync(new URL(f, dir), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
const SHEETS = readdirSync(dir).filter((f) => f.endsWith('.css')).sort()

/** [selector, declarations] of every rule, at-rule headers left out. */
function rules(text: string): [string, string][] {
  return [...text.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => [m[1].trim(), m[2]] as [string, string]).filter(([sel]) => !sel.startsWith('@'))
}

describe('the type scale of the pages', () => {
  it('sets no font size in pixels: sizes come from the type tokens', () => {
    const raw = SHEETS.flatMap((f) => rules(read(f)).filter(([, body]) => /font-size:\s*[\d.]+px/.test(body)).map(([sel]) => `${f} ${sel}`))
    expect(raw).toEqual([])
  })

  it('writes a size inside the font shorthand for the drawn marks only, and never under 14 px', () => {
    // a "!" drawn in a round mark of a fixed size: the glyph goes with the circle, not with the text around it
    const MARKS = ['guided.css .gp__flag', 'guided.css .sp-part__m']
    const short = SHEETS.flatMap((f) => rules(read(f)).flatMap(([sel, body]) => [...body.matchAll(/font:\s*[^;]*?\b([\d.]+)px/g)].map((m) => [`${f} ${sel}`, Number(m[1])] as [string, number])))
    expect(short.map(([where]) => where).sort()).toEqual(MARKS)
    expect(short.every(([, px]) => px >= 14)).toBe(true)
  })

  it('reads the files (the check above is not vacuous)', () => {
    expect(SHEETS).toEqual(expect.arrayContaining(['styles.css', 'runs.css', 'runPage.css', 'train.css', 'compare.css', 'datasets.css', 'gpus.css', 'help.css']))
    expect(rules(read('runPage.css')).length).toBeGreaterThan(80)
    expect(rules(read('runs.css')).filter(([sel]) => /^\.(st|md)-/.test(sel)).length).toBeGreaterThan(20)
    expect(rules(read('runPage.css')).some(([, body]) => /font:\s*var\(--text-/.test(body))).toBe(true)
  })

  it('uses only type tokens the guide declares', () => {
    const tokens = readFileSync(new URL('./guide/tokens.css', dir), 'utf8')
    const used = new Set(SHEETS.flatMap((f) => [...read(f).matchAll(/font:\s*var\((--text-[a-z0-9-]+)\)/g)].map((m) => m[1])))
    expect(used.size).toBeGreaterThan(5)
    expect([...used].filter((t) => !tokens.includes(`${t}:`))).toEqual([])
  })
})

describe('the small icon button', () => {
  it('is a control height wherever a sheet sizes it (40 px since 4.136.0, 28 px before): never a size in pixels', () => {
    const sized = SHEETS.flatMap((f) => rules(read(f)).filter(([sel, body]) => /\.rz-iconbtn--sm(?![\w-])(?! \.)/.test(sel) && /(^|[;\s])(width|height):/.test(body)).map(([, body]) => body))
    expect(sized.length).toBeGreaterThan(1)
    for (const body of sized) {
      const values = [...body.matchAll(/(?:^|[;\s])(?:width|height):\s*([^;]+)/g)].map((m) => m[1].trim())
      expect(values.every((v) => /^var\(--control-(sm|md|lg)\)$/.test(v)), body).toBe(true)
    }
  })
})
