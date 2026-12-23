// The design guide's copy in src/guide: tokens.css is what the script writes from tokens.json, every token the app
// reads exists (colours in both themes), and the comfortable density maps only names that exist.
import { describe, expect, it } from 'vitest'
import { execFileSync } from 'node:child_process'
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const SRC = dirname(fileURLToPath(import.meta.url))
const WEB = join(SRC, '..')
const read = (...p: string[]) => readFileSync(join(...p), 'utf8').replace(/\r\n/g, '\n')

/** A custom property's name as CSS writes it, with the escape of a dot removed ("--space-1\.5" is "--space-1.5"). */
const plain = (name: string) => name.replace(/\\/g, '')
const NAME = String.raw`--(?:[A-Za-z0-9_-]|\\\.)+`

/** The names declared in one block of tokens.css, found by the selector that opens it. */
function declared(css: string, opener: string): Set<string> {
  const out = new Set<string>()
  let at = 0
  for (;;) {
    const start = css.indexOf(`\n${opener} {`, at)
    if (start < 0) break
    const end = css.indexOf('\n}', start)
    for (const m of css.slice(start, end).matchAll(new RegExp(`^\\s*(${NAME}):`, 'gm'))) out.add(plain(m[1]))
    at = end
  }
  return out
}

const tokensCss = read(SRC, 'guide', 'tokens.css')
const dark = declared(tokensCss, ':root, [data-theme="dark"]')
const light = declared(tokensCss, '[data-theme="light"]')
const sizes = declared(tokensCss, ':root')
const all = new Set([...dark, ...light, ...sizes])

function files(dir: string, out: string[] = []): string[] {
  for (const d of readdirSync(dir, { withFileTypes: true })) {
    if (d.isDirectory()) files(join(dir, d.name), out)
    else if (/\.(css|tsx?)$/.test(d.name) && !/\.test\.tsx?$/.test(d.name)) out.push(join(dir, d.name))
  }
  return out
}

describe('the design guide copy', () => {
  it('tokens.css is what scripts/guide-tokens.mjs writes from tokens.json', () => {
    // exits 1 (and throws here) when the file on disk differs
    execFileSync(process.execPath, [join(WEB, 'scripts', 'guide-tokens.mjs'), '--check'], { stdio: 'pipe' })
  })

  it('has the tokens the overhaul needs', () => {
    for (const n of ['--comfortable-bg', '--comfortable-rail', '--comfortable-panel', '--comfortable-text', '--tint-blue-bg', '--tint-neutral-fg', '--ok-bg', '--warn-bg', '--chart-1']) {
      expect(dark.has(n), n).toBe(true)
    }
    for (const n of ['--comfortable-control-md', '--rail-width', '--rail-width-collapsed', '--rail-row', '--text-comfortable-body', '--text-comfortable-label']) {
      expect(sizes.has(n), n).toBe(true)
    }
  })

  it('gives every colour of the dark theme a light value', () => {
    const colours = [...dark].filter((n) => !n.startsWith('--shadow-'))
    expect(colours.length).toBeGreaterThan(60)
    expect(colours.filter((n) => !light.has(n))).toEqual([])
  })

  it('every token the app reads exists', () => {
    const own = new Set<string>() // custom properties the app declares itself (in CSS, or as an inline style)
    const reads: Array<[string, string]> = []
    for (const f of files(SRC)) {
      if (f.endsWith(join('guide', 'tokens.css'))) continue
      const text = read(f)
      for (const m of text.matchAll(new RegExp(`(${NAME})\\s*:`, 'g'))) own.add(plain(m[1]))
      for (const m of text.matchAll(new RegExp(`['"](${NAME})['"]\\s*(?:as string\\s*)?\\]?\\s*:`, 'g'))) own.add(plain(m[1]))
      // a name built in code ("var(--chart-${n})") is read as a prefix: some token must start with it
      for (const m of text.matchAll(new RegExp(`var\\(\\s*(${NAME})(\\$\\{)?`, 'g'))) reads.push([plain(m[1]) + (m[2] ? '*' : ''), f.slice(SRC.length + 1)])
    }
    const known = (n: string) => (n.endsWith('*') ? [...all].some((t) => t.startsWith(n.slice(0, -1))) : all.has(n) || own.has(n))
    const missing = reads.filter(([n]) => !known(n)).map(([n, f]) => `${n} (${f})`)
    expect([...new Set(missing)]).toEqual([])
    expect(reads.length).toBeGreaterThan(500) // the search found the app's CSS
  })

  it('the comfortable density maps names that exist to tokens that exist', () => {
    const css = read(SRC, 'guide', 'components.css')
    const start = css.indexOf(':root[data-density="comfortable"], [data-density="comfortable"] {')
    expect(start).toBeGreaterThan(0)
    const block = css.slice(start, css.indexOf('\n}', start))
    const pairs = [...block.matchAll(new RegExp(`(${NAME}):\\s*var\\((${NAME})\\)`, 'g'))].map((m) => [plain(m[1]), plain(m[2])])
    expect(pairs.length).toBeGreaterThan(25)
    for (const [name, target] of pairs) {
      expect(all.has(name), `${name} is a guide token`).toBe(true)
      expect(all.has(target), `${target} is a guide token`).toBe(true)
      expect(target.includes('comfortable-'), `${name} maps to a comfortable token`).toBe(true)
    }
    // a colour that is remapped must come from the theme blocks, so it follows the light theme too
    for (const [name, target] of pairs) if (dark.has(name)) expect(light.has(target), target).toBe(true)
  })

  it('the page switches the comfortable density on in one place: the attribute on <html>', () => {
    expect(read(WEB, 'index.html')).toMatch(/<html lang="en" data-theme="dark" data-density="comfortable">/)
    // no script sets or clears it, and no rule outside the guide's copy gives it a second meaning: the one the app adds is
    // the phone's smaller titles in styles.css
    for (const f of files(SRC)) {
      if (f.includes(`${join('src', 'guide')}`) || /\.test\.tsx?$/.test(f)) continue
      const text = read(f)
      if (f.endsWith(join('src', 'styles.css'))) {
        expect(text.match(/\[data-density[^\]]*\]/g)).toEqual(['[data-density="comfortable"]'])
        continue
      }
      expect(text.includes('data-density') || text.includes('dataset.density'), f).toBe(false)
    }
  })
})
