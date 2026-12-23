/// <reference types="node" />
// The window takes every colour from the guide's tokens: no raw colour outside src/renderer/src/guide/, and no text under 14px.
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { describe, expect, it } from 'vitest'

const ROOT = join(__dirname, '..', '..', 'src', 'renderer')

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n)
    if (statSync(p).isDirectory()) return n === 'guide' ? [] : files(p)
    return /\.(css|ts|tsx|html)$/.test(n) ? [p] : []
  })
}

const NAMED = 'white|black|red|green|blue|yellow|orange|purple|pink|gray|grey|silver|gold|navy|teal|cyan|magenta|brown|maroon|lime|olive|aqua|fuchsia|crimson|coral|violet|indigo|salmon|tomato'

/** What looks like a raw colour in the text of a file; comments and strings that are not colours are left alone. */
export function rawColours(name: string, text: string): string[] {
  const css = name.endsWith('.css')
  const body = css ? text.replace(/\/\*[\s\S]*?\*\//g, '') : text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '')
  const found: string[] = []
  for (const m of body.matchAll(/#[0-9a-fA-F]{3,8}\b/g)) {
    if (!css || /^[#][0-9a-fA-F]{3,8}$/.test(m[0])) found.push(m[0])
  }
  for (const m of body.matchAll(/\b(?:rgb|rgba|hsl|hsla|hwb|lab|lch|oklab|oklch)\(/g)) found.push(m[0])
  const value = css ? new RegExp(`:\\s*[^;{}]*\\b(?:${NAMED})\\b[^;{}]*;`, 'g') : new RegExp(`(?:fill|stroke|color|background(?:Color)?|stopColor|fillStyle)\\s*[=:]\\s*['"](?:${NAMED})['"]`, 'g')
  for (const m of body.matchAll(value)) {
    if (!css || !/var\(|color-mix\(/.test(m[0]) || new RegExp(`:\\s*(?:${NAMED})\\b`).test(m[0])) found.push(m[0].trim())
  }
  return found
}

/** Font sizes below 14px in a stylesheet. */
export function smallText(text: string): string[] {
  const body = text.replace(/\/\*[\s\S]*?\*\//g, '')
  const out: string[] = []
  for (const m of body.matchAll(/(?<![\w-])font(?:-size)?\s*:\s*([^;}]*)/g)) {
    const px = /(\d+(?:\.\d+)?)px/.exec(m[1] as string)
    if (px && Number(px[1]) < 14) out.push(m[0].trim())
  }
  return out
}

const all = files(ROOT)

describe('the window has no raw colour', () => {
  it('finds the files', () => {
    expect(all.length).toBeGreaterThan(15)
  })
  it('the check itself sees a colour', () => {
    expect(rawColours('a.css', 'a { color: #fff; }')).toEqual(['#fff'])
    expect(rawColours('a.css', 'a { color: rgb(0 0 0); }')).toContain('rgb(')
    expect(rawColours('a.css', 'a { background: red; }').length).toBe(1)
    expect(rawColours('a.css', '#fm-main { color: var(--text); } /* #fff */')).toEqual([])
    expect(rawColours('a.tsx', '<path fill="red" />').length).toBe(1)
    expect(rawColours('a.ts', "g.fillStyle = 'red'").length).toBe(1)
    expect(rawColours('a.tsx', "const x = 'rz-tint--blue'")).toEqual([])
  })
  for (const f of all) {
    it(relative(ROOT, f).replace(/\\/g, '/'), () => {
      expect(rawColours(f, readFileSync(f, 'utf-8'))).toEqual([])
    })
  }
})

describe('no text smaller than 14px', () => {
  it('the check itself sees small text', () => {
    expect(smallText('a { font-size: 12px; }').length).toBe(1)
    expect(smallText('a { font: 400 13px/1.5 x; }').length).toBe(1)
    expect(smallText('a { font: var(--text-body); font-size: 14px; }')).toEqual([])
  })
  for (const f of all.filter((p) => p.endsWith('.css'))) {
    it(relative(ROOT, f).replace(/\\/g, '/'), () => {
      expect(smallText(readFileSync(f, 'utf-8'))).toEqual([])
    })
  }
})
