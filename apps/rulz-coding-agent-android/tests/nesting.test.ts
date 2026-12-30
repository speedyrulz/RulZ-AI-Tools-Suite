// Text nested so deep that drawing it freezes or blanks the app is shown as plain text (Markdown.tsx).
import { readFileSync, readdirSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { nestsTooDeep, spanDepth } from '../src/lib/nesting'

// Loaded at run time: the type check of the tests knows no JSX, and React's types change those of the other tests.
const load = (name: string): Promise<any> => import(/* @vite-ignore */ name)
const { createElement } = await load('react')
const { renderToString } = await load('react-dom/server')
const { default: ReactMarkdown } = await load('react-markdown')
const { default: remarkGfm } = await load('remark-gfm')
const { Markdown } = await load('../src/components/Markdown.tsx')

const nested = (open: string, end: string, n: number): string => open.repeat(n) + 'x' + end.repeat(n)
const html = (text: string): string => renderToString(createElement(ReactMarkdown, { remarkPlugins: [remarkGfm], children: text }))

/** How deep the drawn page really nests bold, italics, strikethrough and links. */
function drawnDepth(text: string): number {
  let now = 0
  let most = 0
  for (const [, end] of html(text).matchAll(/<(\/?)(?:em|strong|del|a)\b/g)) most = Math.max(most, (now += end ? -1 : 1))
  return most
}

describe('lists and quotes inside each other', () => {
  it.each([
    ['numbers', '1. '],
    ['bullets', '- '],
    ['quotes', '>'],
    ['mixed', '> - 1. ']
  ])('%s: too deep is plain text, at once', (_name, mark) => {
    const text = `${mark.repeat(3000)}a`
    const from = performance.now()
    const out = renderToString(createElement(Markdown, { text }))
    expect(performance.now() - from).toBeLessThan(1000)
    expect(out).not.toMatch(/<(ol|ul|blockquote)\b/)
  })

  it('a few levels, and a dividing line, are drawn', () => {
    for (const text of ['- a\n  - b\n    - c', '1. '.repeat(20) + 'a', '> '.repeat(20) + 'a', '- '.repeat(300)]) expect([text.slice(0, 20), nestsTooDeep(text)]).toEqual([text.slice(0, 20), false])
  })
})

describe('bold, italics, strikethrough, links and pictures inside each other', () => {
  const marks: [string, string, string][] = [
    ['italics', '*a ', ' b*'],
    ['italics with _', '_a ', ' b_'],
    ['bold', '**a ', ' b**'],
    ['strikethrough', '~~a ', ' b~~'],
    ['bold and italics', '**a *b ', ' c* d**'],
    ['pictures', '![', '](u)'],
    ['one run of marks', '**', '**']
  ]
  it.each(marks)('%s: too deep is plain text, at once', (_name, open, end) => {
    const text = nested(open, end, 3000)
    const from = performance.now()
    const out = renderToString(createElement(Markdown, { text }))
    expect(performance.now() - from).toBeLessThan(1000)
    expect(out).not.toMatch(/<(em|strong|del|img)\b/)
    expect(out).toContain(text.slice(0, 200))
  })

  it.each(marks)('%s: a few levels are drawn', (_name, open, end) => {
    expect(nestsTooDeep(nested(open, end, 20))).toBe(false)
  })

  it('counts the levels that are drawn', () => {
    for (const [name, open, end] of marks) if (name !== 'pictures') for (const n of [1, 2, 7, 30]) expect([name, n, spanDepth(nested(open, end, n))]).toEqual([name, n, drawnDepth(nested(open, end, n))])
  })

  it('many next to each other, or without an end, stay formatted', () => {
    for (const text of ['*a* '.repeat(3000), '**a** _b_ ~~c~~ [d](u) '.repeat(1000), '*a '.repeat(3000), '**a '.repeat(3000), 'a*b'.repeat(3000), 'my_file_name '.repeat(3000), '\\*a '.repeat(500) + 'b\\* '.repeat(500), '*a b*\n\n'.repeat(500), '[ '.repeat(500) + ' ]'.repeat(500)]) expect([text.slice(0, 20), nestsTooDeep(text)]).toEqual([text.slice(0, 20), false])
  })

  it('an empty line ends a span, so what is open before it does not count', () => {
    expect(spanDepth(`${'*a '.repeat(200)}\n\n${'b* '.repeat(200)}`)).toBe(0)
    expect(spanDepth(`${'*a '.repeat(200)}\r\n \r\n${'b* '.repeat(200)}`)).toBe(0)
    expect(spanDepth(`${'*a '.repeat(200)}\n${' b*'.repeat(200)}`)).toBe(200)
  })

  it('counts at least half the levels of a loop, whatever is repeated', () => {
    let seed = 11
    const next = (n: number): number => (seed = (seed * 48271) % 2147483647) % n
    const pieces = ['*', '**', '_', '~~', '***', 'a', ' ', ' b', '.', '"', '(', ')']
    const unit = (): string => Array.from({ length: 1 + next(5) }, () => pieces[next(pieces.length)]).join('')
    let deep = 0
    for (let i = 0; i < 1500; i++) {
      const text = unit().repeat(60) + unit().repeat(60)
      const drawn = drawnDepth(text)
      if (drawn < 8) continue
      deep++
      expect(spanDepth(text) * 2, JSON.stringify(text)).toBeGreaterThanOrEqual(drawn)
    }
    expect(deep).toBeGreaterThan(20)
  }, 30_000) // draws 1,500 texts: over 5 s on a busy machine

  it('a long reply costs little, also with marks that never match', () => {
    const texts = ['A sentence with **bold**, `code` and a [link](u).\n'.repeat(8000), '*a _b **c ~~d ['.repeat(25_000), 'a* b_ c** d~~ ] '.repeat(25_000), '*a _b '.repeat(30_000) + 'c* '.repeat(60_000), '\n'.repeat(400_000), '\\'.repeat(400_000), '*'.repeat(400_000), '['.repeat(100_000) + ']('.repeat(100_000), '~~a *b [c '.repeat(20_000) + 'c](d) b* a~~'.repeat(20_000)]
    for (const text of texts) {
      const from = performance.now()
      nestsTooDeep(text)
      expect([text.slice(0, 16), performance.now() - from < 1000]).toEqual([text.slice(0, 16), true])
    }
  })

  it("the app's own documents are all drawn", () => {
    const wiki = resolve(__dirname, '../../../wiki')
    const files = [resolve(__dirname, '../README.md'), ...readdirSync(wiki).filter((f) => f.endsWith('.md')).map((f) => join(wiki, f))]
    for (const f of files) {
      const text = readFileSync(f, 'utf8')
      expect([f, nestsTooDeep(text), spanDepth(text) < 10]).toEqual([f, false, true])
    }
  })
})
