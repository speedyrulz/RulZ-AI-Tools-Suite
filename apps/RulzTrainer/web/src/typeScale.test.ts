// The redrawn pages take every font size from the guide's type tokens (`font: var(--text-...)`): no `font-size` in
// pixels. A page joins the list when its phase of the overhaul ships (docs/new-ui-overhaul-plan.md); the parts of
// runs.css that belong to the Settings page and its model list are phase 5's.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const read = (f: string) => readFileSync(new URL(f, import.meta.url), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
const DONE = [
  './train.css', './allSettings.css', './trainHelpers.css', './settingExtras.css', './runPage.css', './runs.css',
  // phase 5, the Compare family (4.134.0)
  './compare.css', './tests.css', './extras.css', './intruder.css', './raceExtras.css',
  // phase 5, Datasets, GPUs and vast.ai, the folder browser (4.135.0)
  './datasets.css', './gpus.css', './pathBrowse.css'
]
/** Rules still waiting for their phase: the selector's first class. */
const LATER = /^\.(st|md)-/

/** [selector, declarations] of every rule, at-rule headers left out. */
function rules(text: string): [string, string][] {
  return [...text.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => [m[1].trim(), m[2]] as [string, string]).filter(([sel]) => !sel.startsWith('@'))
}

describe('the type scale of the redrawn pages', () => {
  it('sets no font size in pixels: sizes come from the type tokens', () => {
    const raw = DONE.flatMap((f) => rules(read(f)).filter(([sel, body]) => /font-size:\s*[\d.]+px/.test(body) && !LATER.test(sel)).map(([sel]) => `${f} ${sel}`))
    expect(raw).toEqual([])
  })

  it('reads the files (the check above is not vacuous) and still finds the rules that wait for phase 5', () => {
    expect(rules(read('./runPage.css')).length).toBeGreaterThan(80)
    expect(rules(read('./runs.css')).some(([sel, body]) => LATER.test(sel) && /font-size:\s*[\d.]+px/.test(body))).toBe(true)
    expect(rules(read('./runPage.css')).some(([, body]) => /font:\s*var\(--text-/.test(body))).toBe(true)
  })

  it('uses only type tokens the guide declares', () => {
    const tokens = readFileSync(new URL('./guide/tokens.css', import.meta.url), 'utf8')
    const used = new Set(DONE.flatMap((f) => [...read(f).matchAll(/font:\s*var\((--text-[a-z0-9-]+)\)/g)].map((m) => m[1])))
    expect(used.size).toBeGreaterThan(5)
    expect([...used].filter((t) => !tokens.includes(`${t}:`))).toEqual([])
  })
})
