import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

const SRC = resolve(__dirname, '../src/renderer/src')
const SHARED = resolve(__dirname, '../src/shared')

/** The files and packages loaded at start: everything reached from main.tsx by static, non-type imports. */
function startGraph(): { files: Set<string>; packages: Set<string> } {
  const files = new Set<string>()
  const packages = new Set<string>()
  const visit = (file: string): void => {
    if (files.has(file)) return
    files.add(file)
    if (!/\.tsx?$/.test(file)) return
    for (const m of readFileSync(file, 'utf8').matchAll(/^(?:import|export)\s+(?!type\b)(?:[^'";]*?\sfrom\s+)?'([^']+)'/gm)) {
      const spec = m[1]
      const base = spec.startsWith('.') ? resolve(dirname(file), spec) : spec.startsWith('@shared/') ? join(SHARED, spec.slice(8)) : null
      if (!base) {
        packages.add(spec)
        continue
      }
      const found = [base, `${base}.ts`, `${base}.tsx`, join(base, 'index.ts')].find((f) => /\.\w+$/.test(f) && existsSync(f))
      if (!found) throw new Error(`${spec} in ${file} was not found`)
      visit(found)
    }
  }
  visit(join(SRC, 'main.tsx'))
  return { files, packages }
}

describe('what the window loads at start', () => {
  it('has the chat but not the Writing page and its editor', () => {
    const { files, packages } = startGraph()
    expect(files.has(join(SRC, 'pages/ChatPage.tsx'))).toBe(true)
    expect(files.has(join(SRC, 'stores/novel.ts'))).toBe(true)
    expect(files.has(join(SRC, 'pages/WritingPage.tsx'))).toBe(false)
    expect([...packages].filter((p) => /^(@codemirror|@lezer|codemirror)/.test(p))).toEqual([])
  })

  it('has the Draw button of a diagram but not Mermaid, which only the worker loads', () => {
    const { files, packages } = startGraph()
    expect(files.has(join(SRC, 'lib/mermaidRender.ts'))).toBe(true)
    expect([...files].filter((f) => /mermaidDraw|mermaid\.worker/.test(f))).toEqual([])
    expect([...packages].filter((p) => p.includes('mermaid'))).toEqual([])
  })
})
