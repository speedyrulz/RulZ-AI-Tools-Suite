// A reply that streams in is drawn block by block (Markdown.tsx): the same page, without drawing the whole text again each
// time (speed audit of 2026-12-28). The phone app has the same rules.
import { describe, expect, it, vi } from 'vitest'

const drawn = vi.hoisted(() => ({ texts: [] as string[] }))
vi.mock('react-markdown', async (original) => {
  const real = (await original()) as { default: (props: { children: string }) => unknown }
  return {
    ...real,
    default: (props: { children: string }) => {
      drawn.texts.push(props.children)
      return real.default(props)
    }
  }
})
const chars = (): number => drawn.texts.reduce((sum, t) => sum + t.length, 0)

// Loaded at run time, as in nesting.test.ts.
const load = (name: string): Promise<any> => import(/* @vite-ignore */ name)
const { createElement } = await load('react')
const { renderToStaticMarkup } = await load('react-dom/server')
const { default: ReactMarkdown } = await load('react-markdown')
const { default: remarkGfm } = await load('remark-gfm')
const { cutBlocks, Markdown } = await load('../src/renderer/src/components/Markdown.tsx')

const html = (text: string): string => renderToStaticMarkup(createElement(ReactMarkdown, { remarkPlugins: [remarkGfm], children: text }))
const pieces = (cut: any): string[] => cut.starts.map((at: number, i: number) => cut.text.slice(at, cut.starts[i + 1]))
const inPieces = (cut: any): string => pieces(cut).map(html).filter(Boolean).join('\n')

const REPLY = `# Plan

I will change the **settings page**.
It keeps \`theme\` now.

- first

  more of the first

  \`\`\`ts
  const a = 1

  const b = 2
  \`\`\`
- second
    - inner

- third

Text
---

1. one

2. two

> a quote
>
> - with a list

lazy

\`\`\`js
# not a heading

- not a list
\`\`\`

| a | b |
|---|---|
| 1 | 2 |

    indented

    code

+ other list

<div>

html

***

The end [link](https://x.y).
`

describe('a reply that streams in', () => {
  it('looks the same as drawn in one go, whatever has come so far', () => {
    for (const [text, steps] of [[REPLY, [1, 40]], [REPLY.replace(/\n/g, '\r\n'), [7]]] as [string, number[]][]) {
      for (const step of steps) {
        let cut: any = null
        for (let n = step; n < text.length + step; n += step) {
          cut = cutBlocks(text.slice(0, n), cut)
          expect(pieces(cut).join('')).toBe(text.slice(0, n))
          expect(inPieces(cut)).toBe(html(text.slice(0, n)))
        }
        expect(cut.starts.length).toBeGreaterThan(8)
      }
    }
  }, 60_000)

  it('stays one piece once it defines a link or a footnote, and is cut again for another text', () => {
    let cut: any = null
    for (const text of ['See [docs].\n\nMore.\n\n', 'See [docs].\n\nMore.\n\n[docs]: https://x.y\n\nEnd.\n\nReally.']) cut = cutBlocks(text, cut)
    expect(cut.starts).toEqual([0])
    expect(cutBlocks(`${cut.text}\n\nOne more.`, cut).starts).toEqual([0])
    expect(cutBlocks('A[^1].\n\nB.\n\n[^1]: note\n\nC.', null).starts).toEqual([0])
    expect(cutBlocks('a\n\nb', cut).starts).toEqual([0, 3])
  })

  it('is plain text once something in it nests too deep', () => {
    const cut = cutBlocks('a\n\nb\n\nc\n\n', null)
    expect(cut.deep).toBe(false)
    expect(cutBlocks(`${cut.text}${'1. '.repeat(3000)}a`, cut).deep).toBe(true)
  })

  it('reads only the end of a long text again', () => {
    const long = REPLY.replaceAll('    indented\n\n    code\n\n', '').repeat(20)
    let cut = cutBlocks(long, null)
    drawn.texts = []
    for (let i = 0; i < 10; i++) cut = cutBlocks(`${cut.text} more`, cut)
    expect(chars()).toBeLessThan(long.length / 5)
  })
})

describe('Markdown', () => {
  const draw = (text: string, live: boolean): string => renderToStaticMarkup(createElement(Markdown, { text, live }))

  it('draws a live reply in blocks and a finished one in one go, with the same page', () => {
    // Code without a language gets its colours only once the reply is done.
    const reply = REPLY.replace('    indented\n\n    code\n\n', '')
    drawn.texts = []
    const live = draw(reply, true)
    // Once for the places of the blocks, then each of them.
    expect(drawn.texts[0]).toBe(reply)
    expect(drawn.texts.length).toBeGreaterThan(8)
    expect(drawn.texts.slice(1).join('')).toBe(reply)
    drawn.texts = []
    const done = draw(reply, false)
    expect(drawn.texts).toEqual([reply])
    const lines = (page: string): string => page.replace(/\n+/g, '\n')
    expect(lines(live)).toBe(lines(done))
  })

  it('shows a live text that nests too deep as it is, and one with a link given at its end with the link', () => {
    expect(draw(`a\n\n${'1. '.repeat(3000)}a`, true)).toMatch(/^<div class="md"><p class="[^"]*">a\n\n1\. 1\. /)
    expect(draw('See [docs].\n\nMore.\n\n[docs]: https://x.y', true)).toContain('<a href="https://x.y"')
  })
})
