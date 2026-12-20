// Writes src/guide/tokens.css from src/guide/tokens.json, laid out as the RulZ design guide's own export
// (":root, [data-theme=<first>]" with the colours and shadows, one block per further theme, ":root" with spacing,
// radius, sizes, fonts and type, then one class per type style).
//   node scripts/guide-tokens.mjs          write the file
//   node scripts/guide-tokens.mjs --check  exit 1 if the file on disk differs (a test runs this)
// src/guide/tokens.json is a byte-for-byte copy of the guide's tokens.json. To change a token: change the guide,
// copy its tokens.json here, run this script. Never edit tokens.css by hand.
import { readFileSync, writeFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const GUIDE = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'guide')

const esc = (name) => name.replace(/\./g, '\\.')
const alias = (v) => v.replace(/^\{([^}]+)\}$/, (_, n) => `var(--${esc(n)})`)
const note = (t) => (t.usage ? ` /* ${t.usage} */` : '')
const len = (v) => (typeof v === 'number' ? `${v}px` : String(v))

/** A token's value in a theme: a plain string is the same in every theme; a missing theme takes the first one's. */
function valueIn(t, theme, first) {
  if (typeof t.value === 'string') return t.value
  return t.value[theme] ?? t.value[first]
}

export function tokensCss(tokens, header) {
  const themes = tokens.color.themes.map((t) => t.id)
  const first = themes[0]
  const colors = tokens.color.tokens
  const shadows = tokens.shadow?.tokens ?? []
  const out = []
  if (header) out.push(header, '')
  out.push(`/* ${tokens.name} — generated from tokens.json */`)
  out.push(`:root, [data-theme="${first}"] {`)
  for (const t of [...colors, ...shadows]) out.push(`  --${esc(t.name)}: ${alias(valueIn(t, first, first))};${note(t)}`)
  out.push('}')
  for (const theme of themes.slice(1)) {
    out.push(`[data-theme="${theme}"] {`)
    for (const t of colors) out.push(`  --${esc(t.name)}: ${alias(valueIn(t, theme, first))};`)
    for (const t of shadows) if (typeof t.value !== 'string') out.push(`  --${esc(t.name)}: ${valueIn(t, theme, first)};`)
    out.push('}')
  }
  out.push(':root {')
  for (const [key, family] of Object.entries(tokens)) {
    if (key === 'color' || key === 'type' || key === 'shadow' || !family || !Array.isArray(family.tokens)) continue
    for (const t of family.tokens) out.push(`  --${esc(t.name)}: ${len(t.value)};${note(t)}`)
  }
  for (const [key, stack] of Object.entries(tokens.type.families)) out.push(`  --font-${key}: ${stack};`)
  const styles = tokens.type.groups.flatMap((g) => g.styles.map((s) => ({ ...s, family: s.family ?? g.family })))
  for (const s of styles) {
    out.push(`  --text-${esc(s.name)}: ${s.fontWeight} ${len(s.fontSize)}/${len2(s.lineHeight)} var(--font-${s.family});${note(s)}`)
  }
  out.push('}')
  for (const s of styles) {
    out.push(
      `.${esc(s.name)} {`,
      `  font-family: var(--font-${s.family});`,
      `  font-size: ${len(s.fontSize)};`,
      `  line-height: ${len2(s.lineHeight)};`,
      `  font-weight: ${s.fontWeight};`,
      `  letter-spacing: ${s.letterSpacing ?? 0};`,
      '}'
    )
  }
  return out.join('\n') + '\n'
}

/** A line height: a unitless number stays unitless (1.25), a length keeps its unit. */
function len2(v) {
  return String(v)
}

const HEADER =
  `/* Written by scripts/guide-tokens.mjs from tokens.json, a byte-for-byte copy of the RulZ design guide's tokens.json\n` +
  `   (SOURCE.md says when it was copied). Do not edit by hand: change the guide, copy its tokens.json here, run the script.\n` +
  `   This file is exempt from the "no raw colour values" test; nothing else in web/src is. */`

const tokens = JSON.parse(readFileSync(join(GUIDE, 'tokens.json'), 'utf8'))
const css = tokensCss(tokens, HEADER)
const target = join(GUIDE, 'tokens.css')
if (process.argv.includes('--check')) {
  const onDisk = readFileSync(target, 'utf8').replace(/\r\n/g, '\n')
  if (onDisk !== css) {
    console.error('src/guide/tokens.css does not match src/guide/tokens.json: run "node scripts/guide-tokens.mjs"')
    process.exit(1)
  }
} else {
  writeFileSync(target, css)
}
