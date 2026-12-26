// The Workflows window takes every colour from the guide's tokens: no raw colour outside src/renderer/src/flow/guide/.
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { describe, expect, it } from 'vitest'

const ROOT = join(__dirname, '..', 'src', 'renderer', 'src', 'flow')

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n)
    if (statSync(p).isDirectory()) return n === 'guide' ? [] : files(p)
    return /\.(css|ts|tsx)$/.test(n) ? [p] : []
  })
}

const NAMED = 'white|black|red|green|blue|yellow|orange|purple|pink|gray|grey|silver|gold|navy|teal|cyan|magenta|brown|maroon|lime|olive|aqua|fuchsia|crimson|coral|violet|indigo|salmon|tomato'

/** What looks like a raw colour in the text of a file; comments and strings that are not colours are left alone. */
export function rawColours(name: string, text: string): string[] {
  const css = name.endsWith('.css')
  const body = css ? text.replace(/\/\*[\s\S]*?\*\//g, '') : text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '')
  const found: string[] = []
  for (const m of body.matchAll(/#[0-9a-fA-F]{3,8}\b/g)) {
    // an id selector such as #fl-main starts with a letter after the hash too, so only all-hex words count
    if (!css || /^[#][0-9a-fA-F]{3,8}$/.test(m[0])) found.push(m[0])
  }
  for (const m of body.matchAll(/\b(?:rgb|rgba|hsl|hsla|hwb|lab|lch|oklab|oklch)\(/g)) found.push(m[0])
  const value = css ? new RegExp(`:\\s*[^;{}]*\\b(?:${NAMED})\\b[^;{}]*;`, 'g') : new RegExp(`(?:fill|stroke|color|background(?:Color)?|stopColor)\\s*[=:]\\s*['"](?:${NAMED})['"]`, 'g')
  for (const m of body.matchAll(value)) {
    if (!css || !/var\(|color-mix\(/.test(m[0]) || new RegExp(`:\\s*(?:${NAMED})\\b`).test(m[0])) found.push(m[0].trim())
  }
  return found
}

describe('the Workflows window has no raw colour', () => {
  it('finds the files', () => {
    expect(files(ROOT).length).toBeGreaterThan(20)
  })
  it('the check itself sees a colour', () => {
    expect(rawColours('a.css', 'a { color: #fff; }')).toEqual(['#fff'])
    expect(rawColours('a.css', 'a { color: rgb(0 0 0); }')).toContain('rgb(')
    expect(rawColours('a.css', 'a { background: red; }').length).toBe(1)
    expect(rawColours('a.css', '#fl-main { color: var(--text); } /* #fff */')).toEqual([])
    expect(rawColours('a.tsx', '<path fill="red" />').length).toBe(1)
    expect(rawColours('a.tsx', "const x = 'rz-tint--blue'")).toEqual([])
  })
  it('its scroll bars and boxes follow the theme, everywhere and as in the launcher', () => {
    const rule = (css: string, selector: string): string => css.replace(/\/\*[\s\S]*?\*\//g, '').split('}').map((r) => r.split('{')).filter(([s]) => s.trim() === selector).map(([, b]) => b.replace(/\s+/g, ' ')).join(' ')
    const own = readFileSync(join(ROOT, 'flow.css'), 'utf-8')
    const launcher = readFileSync(join(ROOT, '..', 'styles.css'), 'utf-8')
    expect(rule(own, ':root')).toMatch(/color-scheme: dark;/)
    expect(rule(own, '[data-theme="light"]')).toMatch(/color-scheme: light;/)
    expect(rule(own, '*').trim()).toBe('scrollbar-width: thin; scrollbar-color: var(--border-strong) transparent;')
    expect(rule(launcher, '*').trim()).toBe(rule(own, '*').trim())
  })
  for (const f of files(ROOT)) {
    it(relative(ROOT, f).replace(/\\/g, '/'), () => {
      expect(rawColours(f, readFileSync(f, 'utf-8'))).toEqual([])
    })
  }
})
