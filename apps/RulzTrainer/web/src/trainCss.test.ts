// The Train page's stylesheet is imported for the whole app, so what it says about a shared .rz- class must stay under a
// Train class: the other pages (Runs, Settings) look as they did.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

// train.css (the frame, one setting), guided.css (the title, the Guided view, the ticket) and allSettings.css are the Train page's
const css = ['./train.css', './guided.css', './allSettings.css'].map((f) => readFileSync(new URL(f, import.meta.url), 'utf8')).join('\n').replace(/\/\*[\s\S]*?\*\//g, '')

/** Every selector of every rule (a list is split at its top-level commas), with the at-rule headers left out. */
function selectors(text: string): string[] {
  const out: string[] = []
  for (const m of text.matchAll(/([^{}]+)\{[^{}]*\}/g)) {
    const head = m[1].trim()
    if (head.startsWith('@')) continue
    let depth = 0
    let cur = ''
    for (const ch of head) {
      if (ch === '(') depth++
      if (ch === ')') depth--
      if (ch === ',' && depth === 0) {
        out.push(cur.trim())
        cur = ''
      } else cur += ch
    }
    out.push(cur.trim())
  }
  return out
}

describe('train.css, guided.css and allSettings.css', () => {
  it('has no rule that starts at a shared .rz- class without a Train class before it (the switch is the one new shared look)', () => {
    const loose = selectors(css).filter((s) => /^\.rz-/.test(s) && !s.startsWith('.rz-switch'))
    expect(loose).toEqual([])
  })

  it('styles the summary\'s own buttons by child selectors: the dialogs that open inside it keep the dialog look', () => {
    // the Config button's dialogs and the Send dialog are inside .sp in the page's tree; a rule for "every button in the
    // three-button row" once stretched a dialog's Cancel and Save to the row's size and pushed Cancel off the dialog
    const reach = selectors(css).filter((s) => /\.sp(-[\w-]+)?\s+\.rz-(btn|iconbtn|input|select)\b/.test(s))
    expect(reach).toEqual([])
    expect(selectors(css)).toContain('.sp .sp-pair > .rz-btn')
    expect(selectors(css)).toContain('.sp .sp-pair > .sp-cfg > .rz-btn')
  })

  it('reads its rules (the check above is not vacuous)', () => {
    const all = selectors(css)
    expect(all.length).toBeGreaterThan(100)
    expect(all).toContain('.tp .rz-input')
    expect(all.some((s) => s.startsWith('.rz-switch'))).toBe(true)
  })
})
