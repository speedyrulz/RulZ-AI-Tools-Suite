// The beginning of a very long README (RulZ AI Trainer's has over 800,000 characters) is shown while the rest is parsed.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { renderToStaticMarkup } from 'react-dom/server'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { toJsxRuntime } from 'hast-util-to-jsx-runtime'
import type { Root } from 'hast'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { buildReadmeTree } from '../src/renderer/src/lib/readmeTree'
import { readmeStart, readmeTree, resetReadmeTrees, type ReadmeWorker } from '../src/renderer/src/lib/readmeTrees'
import type { ReadmeDoc } from '../src/shared/types'

vi.setConfig({ testTimeout: 60_000 })

const doc = (markdown: string): ReadmeDoc => ({ markdown, assetBase: 'rulz://catalog/a/repo/', linkBase: 'https://github.com/a/b/', source: 'bundled' })
/** (Without the "preload" links renderToStaticMarkup puts first for every picture.) */
const html = (tree: Root): string =>
  renderToStaticMarkup(toJsxRuntime(tree, { Fragment, jsx, jsxs, ignoreInvalidStyle: true, passKeys: true }) as never).replace(/<link rel="preload"[^>]*>/g, '')
const text = (n: number): string => `${'some words of text '.repeat(10)}\n\n`.repeat(Math.ceil(n / 192))
/** A long README: 25,000 characters, a section, and a lot after it. */
const LONG = `# App\n\n${text(25_000)}\n## Next\n\n${text(300_000)}`

describe('readmeStart', () => {
  it('is only for a long README', () => {
    expect(readmeStart('')).toBeNull()
    expect(readmeStart(`${text(25_000)}\n## Next\n\n${text(100_000)}`)).toBeNull()
    expect(readmeStart(LONG)).toBe(LONG.slice(0, LONG.indexOf('## Next')))
  })

  it('ends at the first heading after 20,000 characters, of any size, also with Windows line ends', () => {
    const early = `# App\r\n\r\n## Early\r\n\r\n${text(21_000)}`.replace(/(?<!\r)\n/g, '\r\n')
    expect(readmeStart(`${early}\r\n#### Small\r\n${text(300_000)}`)).toBe(`${early}\r\n`)
  })

  it('never ends inside a code block', () => {
    for (const [open, inside, close] of [
      ['```bash', '# a comment', '```'],
      ['~~~', '# a comment\n```\n# another', '~~~~'],
      ['````md', '```js\n# a comment\n```\n# another', '````'],
      ['```', '```js\n# a comment', '```  ']
    ]) {
      const before = `${text(22_000)}\n${open}\n${inside}\n${close}\n\n`
      expect(readmeStart(`${before}# Real\n${text(300_000)}`)).toBe(before)
    }
  })

  it('is left out when the first half has no heading to end at', () => {
    expect(readmeStart(text(400_000))).toBeNull()
    expect(readmeStart(`${text(300_000)}\n## Late\n${text(20_000)}`)).toBeNull()
    expect(readmeStart(`${text(22_000)}\n\`\`\`\n# never closed\n${text(300_000)}\n# x\n${text(300_000)}`)).toBeNull()
  })

  const trainer = join(__dirname, '..', 'catalog', 'rulz-trainer', 'README.md')
  it.skipIf(!existsSync(trainer))("RulZ AI Trainer's is a small part, and stays as it is when the rest arrives", () => {
    const markdown = readFileSync(trainer, 'utf8')
    const start = readmeStart(markdown)!
    expect(start.length).toBeLessThan(markdown.length / 5)
    const beginning = html(buildReadmeTree(doc(start))).trimEnd()
    expect(beginning.length).toBeGreaterThan(20_000)
    expect(html(buildReadmeTree(doc(markdown))).startsWith(beginning)).toBe(true)
  }, 120_000)
})

/** A worker that answers only when told to, in order. */
function slowWorker() {
  const asked: { id: number; doc: ReadmeDoc }[] = []
  const w: ReadmeWorker = { postMessage: (m) => void asked.push(m), terminate: vi.fn(), onmessage: null, onerror: null, onmessageerror: null }
  const answer = async (error?: string): Promise<void> => {
    const { id, doc: d } = asked.shift()!
    w.onmessage?.({ data: error ? { id, error } : { id, tree: { type: 'root', children: [{ type: 'text', value: d.markdown }] } } })
    await new Promise((r) => setTimeout(r))
  }
  return { w, asked, answer }
}
const textOf = (t: Root): string => (t.children[0] as { value: string }).value

describe('readmeTree with a long README', () => {
  afterEach(() => resetReadmeTrees())

  it('gives the beginning first, then all of it, also to someone who asks meanwhile', async () => {
    const s = slowWorker()
    resetReadmeTrees(() => s.w)
    const got: string[] = []
    const whole = readmeTree('a', doc(LONG), (t) => got.push(`start ${textOf(t).length}`))
    expect(s.asked.map((a) => a.doc.markdown)).toEqual([readmeStart(LONG), LONG])
    const again = readmeTree('a', doc(LONG), (t) => got.push(`again ${textOf(t).length}`))
    expect(s.asked).toHaveLength(2)
    await s.answer()
    const n = readmeStart(LONG)!.length
    expect(got).toEqual([`start ${n}`, `again ${n}`])
    // Someone who comes after the beginning is there gets it as well.
    const late = readmeTree('a', doc(LONG), (t) => got.push(`late ${textOf(t).length}`))
    await s.answer()
    expect(got).toEqual([`start ${n}`, `again ${n}`, `late ${n}`])
    expect(textOf(await whole)).toBe(LONG)
    expect(await again).toBe(await whole)
    expect(await late).toBe(await whole)
    // Kept: nothing to wait for, so no beginning either.
    await readmeTree('a', doc(LONG), () => got.push('kept'))
    expect(got).toHaveLength(3)
    expect(s.asked).toHaveLength(0)
  })

  it('a short README is parsed once, without a beginning', async () => {
    const s = slowWorker()
    resetReadmeTrees(() => s.w)
    const onStart = vi.fn()
    const tree = readmeTree('a', doc('# Short'), onStart)
    expect(s.asked).toHaveLength(1)
    await s.answer()
    expect(textOf(await tree)).toBe('# Short')
    expect(onStart).not.toHaveBeenCalled()
  })

  it('a beginning that fails is left out, and the whole README still comes', async () => {
    const s = slowWorker()
    resetReadmeTrees(() => s.w)
    const onStart = vi.fn()
    const tree = readmeTree('a', doc(LONG), onStart)
    await s.answer('bad readme')
    await s.answer()
    expect(textOf(await tree)).toBe(LONG)
    expect(onStart).not.toHaveBeenCalled()
  })

  it('without a worker only the whole README is parsed, on the page', async () => {
    resetReadmeTrees(() => {
      throw new Error('no workers')
    })
    const onStart = vi.fn()
    expect(html(await readmeTree('a', doc(LONG), onStart))).toContain('<h2 id="next">Next</h2>')
    expect(onStart).not.toHaveBeenCalled()
  })
})
