// A page's own class belongs to one style sheet. From 4.131.0 to 4.134.0 the GPUs page and the Guided page's path of
// steps were both `.gp`, and the GPUs page wore the path's border and fill. A class whose plain rule (the class alone
// as the selector) stands in two style sheets fails here; the shared `rz-` classes and the listed ones are meant.
import { readdirSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const dir = new URL('.', import.meta.url)
const sheets = readdirSync(dir).filter((f) => f.endsWith('.css')).sort()
/** A second sheet restyles these on purpose (the same thing drawn on another page). */
const MEANT = ['rp-back', 'tp-cols', 'tp-outline']

/** class -> the sheets that hold a rule whose selector is that class alone. */
function plainRules(): Map<string, string[]> {
  const out = new Map<string, string[]>()
  for (const f of sheets) {
    const text = readFileSync(new URL(f, dir), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
    const here = new Set<string>()
    for (const m of text.matchAll(/([^{}]+)\{[^{}]*\}/g)) {
      for (const sel of m[1].split(',')) {
        const one = /^\.([A-Za-z][\w-]*)$/.exec(sel.trim())
        if (one) here.add(one[1])
      }
    }
    for (const c of here) out.set(c, [...(out.get(c) ?? []), f])
  }
  return out
}

describe('class names of the style sheets', () => {
  it('reads the style sheets', () => {
    expect(sheets.length).toBeGreaterThan(15)
    expect(plainRules().get('gp')).toEqual(['guided.css'])
    expect(plainRules().get('gp-page')).toEqual(['gpus.css'])
  })

  it('gives a class its plain rule in one style sheet only', () => {
    const twice = [...plainRules()].filter(([c, files]) => files.length > 1 && !c.startsWith('rz-') && !MEANT.includes(c)).map(([c, files]) => `${c}: ${files.join(', ')}`)
    expect(twice).toEqual([])
  })

  it('still needs its list of meant ones', () => {
    const all = plainRules()
    expect(MEANT.filter((c) => (all.get(c)?.length ?? 0) < 2)).toEqual([])
  })
})
