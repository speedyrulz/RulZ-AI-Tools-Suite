// The keyboard and screen-reader pass (phase 6, part b): rules of the sheets and the markup that a later change must
// not undo. Read from the source, like lightPass.test.ts; what needs a drawn page is in the component tests.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

const SRC = __dirname
// a Windows checkout has CRLF line ends: the rules below are written with LF
const read = (f: string) => readFileSync(join(SRC, f), 'utf8').replace(/\r\n/g, '\n')
const sheets = readdirSync(SRC).filter((f) => f.endsWith('.css'))
const styles = read('styles.css')

describe('the focus ring', () => {
  it('takes its width from the page size in every sheet of the app', () => {
    for (const f of sheets) {
      const css = read(f)
      // a literal 2 px ring is one screen pixel thick at a page size under 100 (the browser rounds 1.8 down)
      expect([f, css.match(/outline:\s*2px/g) ?? []]).toEqual([f, []])
    }
    expect(sheets.map((f) => (read(f).match(/outline: var\(--rz-ring, 2px\) solid var\(--accent\)/g) ?? []).length).reduce((a, b) => a + b, 0)).toBeGreaterThan(15)
    // the guide's own ring has no class to outweigh: this rule comes after it, and the width has a value at 100%
    expect(styles).toMatch(/\n:focus-visible \{ outline-width: var\(--rz-ring, 2px\); \}/)
    expect(styles).toMatch(/:root \{[^}]*--rz-ring: 2px;/)
    expect(styles.indexOf('@import "./guide/components.css"')).toBeLessThan(styles.indexOf(':focus-visible { outline-width'))
  })
})

describe('the way past the rail', () => {
  it('is the first thing on the page, drawn only while it has the focus, and lands on the page', () => {
    const app = read('App.tsx')
    expect(app).toMatch(/<>\s*<a className="rz-skip" href="#rz-main"[^\n]*>Skip to the page<\/a>\s*<Rail/)
    expect(app).toContain("document.getElementById('rz-main')?.focus()")
    expect(app).toContain('<main id="rz-main" tabIndex={-1}')
    expect(styles).toMatch(/\.rz-skip \{[^}]*position: fixed;[^}]*transform: translateY\(-300%\); \}/)
    expect(styles).toContain('.rz-skip:focus { transform: none; }')
    expect(styles).toContain('#rz-main:focus { outline: none; }')
  })
})

describe('reduce motion', () => {
  it('stops every animation and transition of the app, the guide\'s included', () => {
    const rule = styles.match(/@media \(prefers-reduced-motion: reduce\) \{\s*\*, \*::before, \*::after \{([^}]*)\}/)
    expect(rule).not.toBeNull()
    expect(rule![1]).toContain('animation: none !important')
    expect(rule![1]).toContain('transition: none !important')
    expect(rule![1]).toContain('scroll-behavior: auto !important')
    // the one scroll made in script asks first
    expect(read('GuidedPath.tsx')).toMatch(/prefers-reduced-motion: reduce[\s\S]*behavior: calm \? 'auto' : 'smooth'/)
    const scripted = readdirSync(SRC).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f)).filter((f) => /behavior:\s*['"]smooth/.test(read(f)))
    expect(scripted).toEqual([])
  })
})

describe('names and roles', () => {
  it('a phone keeps the page heading for a screen reader', () => {
    const runs = read('runs.css')
    expect(runs).not.toMatch(/\.rn-h1 \{ display: none; \}/)
    expect(runs).toMatch(/\.rn-h1 \{ position: absolute; width: 1px; height: 1px;[^}]*clip-path: inset\(50%\)/)
  })
  it('a dialog is not an aside, and a list of radios keeps its list', () => {
    for (const f of readdirSync(SRC).filter((x) => x.endsWith('.tsx') && !x.includes('.test.'))) {
      expect([f, /<aside[^>]*role="dialog"/.test(read(f))]).toEqual([f, false])
      expect([f, /<ul[^>]*role="radiogroup"/.test(read(f))]).toEqual([f, false])
    }
  })
  it('the words of an empty search are beside the list box, not in it', () => {
    const s = read('Search.tsx')
    expect(s).toContain('<div className="sr__list" id={`${uid}-list`} role="listbox" aria-label="Results" ref={list} hidden={flat.length === 0}>')
    expect(s).toMatch(/\n        <\/div>\n        \{flat\.length === 0 && <p className="sr__none" role="status">/)
    expect(read('help.css')).toContain('.sr__list[hidden] { display: none; }')
  })
  it('the run\'s numbers are terms and answers only', () => {
    for (const f of ['Overview.tsx', 'ClarityParts.tsx']) expect([f, /<p className="rp-plain/.test(read(f))]).toEqual([f, false])
    expect(read('Overview.tsx').match(/<dd className="rp-plain/g)?.length).toBeGreaterThan(4)
    expect(read('runPage.css')).toContain('.rp-plain, .rp-num dd.rp-plain {')
  })
  it('a card on Guided is headed one level under the page, and a group in it one under the card', () => {
    for (const f of ['GuidedView.tsx', 'TrainRunAs.tsx']) expect([f, /<h3 className="gv-card__h"/.test(read(f))]).toEqual([f, false])
    expect(read('GuidedView.tsx')).toContain('<h3 className="gv-group__h">')
    expect(read('DatasetPanels.tsx')).not.toMatch(/<h3 className="ds-h3"/)
  })
  it('what is printed on a picture is in its name, and no column head is empty', () => {
    expect(read('Overview.tsx')).toContain("`, likeness ${s.toFixed(1)}`")
    expect(read('PicturesView.tsx')).toContain("` (${image.media})`")
    expect(read('TestPage.tsx')).toContain('<th className="cv-left"><span className="rz-sr">Result</span></th>')
    for (const f of readdirSync(SRC).filter((x) => x.endsWith('.tsx') && !x.includes('.test.'))) expect([f, /<th(\s[^>]*)?\/>|<th[^>]*><\/th>/.test(read(f))]).toEqual([f, false])
  })
  it('a box that scrolls by itself is drawn by ScrollBox, and named after what it holds', () => {
    const boxes = readdirSync(SRC).filter((x) => x.endsWith('.tsx') && !x.includes('.test.')).flatMap((f) => read(f).match(/<ScrollBox [^>]*>/g) ?? [])
    expect(boxes.length).toBeGreaterThan(8)
    expect(boxes.filter((b) => !/ label=/.test(b))).toEqual([]) // two boxes on a page with one name cannot be told apart
    for (const f of readdirSync(SRC).filter((x) => x.endsWith('.tsx') && !x.includes('.test.'))) {
      expect([f, /<div className="(ex-scroll|cv-tablewrap)"/.test(read(f))]).toEqual([f, false])
    }
  })
})
