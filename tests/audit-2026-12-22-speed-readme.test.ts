// A README is parsed off the window's thread; its HTML must stay exactly what react-markdown made of it.
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown'
import rehypeRaw from 'rehype-raw'
import rehypeSanitize from 'rehype-sanitize'
import remarkGfm from 'remark-gfm'
import { toJsxRuntime } from 'hast-util-to-jsx-runtime'
import type { Root } from 'hast'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { prepareReadme, readmeUrlTransform } from '../src/shared/readme'
import type { ReadmeDoc } from '../src/shared/types'
import { buildReadmeTree, rehypeReadme, schema } from '../src/renderer/src/lib/readmeTree'
import { readmeTree, resetReadmeTrees, type ReadmeWorker } from '../src/renderer/src/lib/readmeTrees'

const components = {
  a: ({ href, children }: { href?: string; children?: unknown }) => createElement('a', { href }, children as never),
  img: ({ src, alt, width, height }: { src?: unknown; alt?: string; width?: unknown; height?: unknown }) =>
    createElement('img', { src: typeof src === 'string' ? src : undefined, alt: alt ?? '', width: width as never, height: height as never, loading: 'lazy' })
}

/** The old way: react-markdown with the plugins Readme.tsx used. */
function oldHtml(doc: ReadmeDoc): string {
  return renderToStaticMarkup(
    createElement(
      ReactMarkdown,
      {
        remarkPlugins: [remarkGfm],
        rehypePlugins: [rehypeRaw, [rehypeSanitize, schema], rehypeReadme(doc)] as never,
        urlTransform: (url: string, key: string) => readmeUrlTransform(url, key, defaultUrlTransform),
        components: components as never
      },
      prepareReadme(doc.markdown)
    )
  )
}

/** The new way: the tree as the worker sends it (a structured clone), then toJsxRuntime. */
function newHtml(tree: Root): string {
  const sent = structuredClone(tree)
  return renderToStaticMarkup(
    toJsxRuntime(sent, { Fragment, jsx, jsxs, ignoreInvalidStyle: true, passKeys: true, passNode: true, components: components as never }) as never
  )
}

const docOf = (id: string, markdown: string): ReadmeDoc => ({
  markdown,
  assetBase: `rulz://catalog/${id}/repo/`,
  assetVersions: { 'docs/shot.png': 'v1', 'assets/logo.png': 'abc' },
  linkBase: `https://github.com/speedyrulz/${id}/blob/main/`,
  source: 'bundled'
})

const catalog = join(__dirname, '..', 'catalog')
const ids = existsSync(catalog) ? readdirSync(catalog).filter((id) => existsSync(join(catalog, id, 'README.md'))) : []

describe('README tree matches the old react-markdown output', () => {
  it('finds the catalog READMEs', () => expect(ids.length).toBeGreaterThan(5))
  for (const id of ids) {
    it(`catalog/${id}/README.md`, () => {
      const doc = docOf(id, readFileSync(join(catalog, id, 'README.md'), 'utf8'))
      expect(newHtml(buildReadmeTree(doc))).toBe(oldHtml(doc))
    }, 60_000)
  }

  it('hostile README gives the same safe output', () => {
    const md = [
      '# Title',
      '<script>alert(1)</script>',
      '<img src="x.png" onerror="alert(2)" width="10">',
      '<IMG SRC="docs/shot.png" ONERROR="alert(3)">',
      '[js](javascript:alert(4)) [JS](JaVaScRiPt:alert(5)) [data](data:text/html,<b>x</b>)',
      '<a HREF="JAVASCRIPT:alert(6)">odd</a> <A hReF="https://example.com/ok">ok</A>',
      '<iframe src="https://evil.example"></iframe>',
      '<style>body{display:none}</style>',
      '<div style="position:fixed" onclick="alert(7)">styled</div>',
      '![d](data:image/png;base64,AAAA)',
      '![r](rulz://catalog/x/repo/a.png) ![rel](docs/shot.png)',
      '<picture><source srcset="docs/shot.png 1x, other.png 2x"><img src="assets/logo.png" alt="x"></picture>',
      '## Section',
      '## Section'
    ].join('\n\n')
    const doc = docOf('hostile', md)
    const html = newHtml(buildReadmeTree(doc))
    expect(html).toBe(oldHtml(doc))
    expect(html).not.toMatch(/<script|<iframe|<style|onerror|onclick|href="javascript:|data:text|position:fixed/i)
    expect(html).toContain('href="https://example.com/ok"')
    expect(html).toContain('id="section-1"')
  })
})

/** A worker that answers like the real one, from `answer`, and counts what it was asked. */
function fakeWorker(answer: (doc: ReadmeDoc) => Root | Error) {
  const posted: ReadmeDoc[] = []
  let terminated = 0
  const w: ReadmeWorker = {
    postMessage: ({ id, doc }) => {
      posted.push(doc)
      const r = answer(doc)
      queueMicrotask(() => w.onmessage?.({ data: r instanceof Error ? { id, error: r.message } : { id, tree: r } }))
    },
    terminate: () => void terminated++,
    onmessage: null,
    onerror: null,
    onmessageerror: null
  }
  return { w, posted, terminated: () => terminated }
}
const treeFor = (doc: ReadmeDoc): Root => ({ type: 'root', children: [{ type: 'text', value: doc.markdown }] })
const doc = (markdown: string, extra: Partial<ReadmeDoc> = {}): ReadmeDoc => ({ markdown, assetBase: 'rulz://catalog/a/repo/', linkBase: null, source: 'bundled', ...extra })

describe('readmeTrees', () => {
  afterEach(() => {
    resetReadmeTrees()
    vi.useRealTimers()
  })

  it('parses once for a second visit', async () => {
    const f = fakeWorker(treeFor)
    resetReadmeTrees(() => f.w)
    const a = await readmeTree('a', doc('one'))
    const b = await readmeTree('a', doc('one'))
    expect(b).toBe(a)
    expect(f.posted).toHaveLength(1)
  })

  it('parses again when the markdown or an image version changes', async () => {
    const f = fakeWorker(treeFor)
    resetReadmeTrees(() => f.w)
    await readmeTree('a', doc('one', { assetVersions: { 'x.png': '1' } }))
    await readmeTree('a', doc('one', { assetVersions: { 'x.png': '2' } }))
    await readmeTree('a', doc('two', { assetVersions: { 'x.png': '2' } }))
    await readmeTree('a', doc('two', { assetVersions: { 'x.png': '2' }, assetBase: 'rulz://catalog/b/repo/' }))
    await readmeTree('a', doc('two', { assetVersions: { 'x.png': '2' }, assetBase: 'rulz://catalog/b/repo/', linkBase: 'https://x/' }))
    expect(f.posted).toHaveLength(5)
  })

  it('shares one parse between callers for the same document', async () => {
    const f = fakeWorker(treeFor)
    resetReadmeTrees(() => f.w)
    const [a, b] = await Promise.all([readmeTree('a', doc('one')), readmeTree('a', doc('one'))])
    expect(b).toBe(a)
    expect(f.posted).toHaveLength(1)
  })

  it('keeps the last 4 trees, least recently used first out', async () => {
    const f = fakeWorker(treeFor)
    resetReadmeTrees(() => f.w)
    for (const id of ['a', 'b', 'c', 'd']) await readmeTree(id, doc(id))
    await readmeTree('a', doc('a')) // a is now the most recently used
    await readmeTree('e', doc('e')) // pushes b out
    expect(f.posted).toHaveLength(5)
    await readmeTree('a', doc('a'))
    await readmeTree('c', doc('c'))
    expect(f.posted).toHaveLength(5)
    await readmeTree('b', doc('b'))
    expect(f.posted).toHaveLength(6)
  })

  it('parses on the page when the worker cannot be made', async () => {
    resetReadmeTrees(() => {
      throw new Error('no workers')
    })
    const tree = await readmeTree('a', doc('# Hi'))
    expect(renderToStaticMarkup(toJsxRuntime(tree, { Fragment, jsx, jsxs }) as never)).toBe('<h1 id="hi">Hi</h1>')
  })

  it('parses on the page when the worker breaks during a parse, for the waiting and later documents', async () => {
    const w: ReadmeWorker = { postMessage: () => undefined, terminate: vi.fn(), onmessage: null, onerror: null, onmessageerror: null }
    resetReadmeTrees(() => w)
    const p1 = readmeTree('a', doc('# One'))
    const p2 = readmeTree('b', doc('# Two'))
    w.onerror?.({})
    const [t1, t2] = await Promise.all([p1, p2])
    expect(renderToStaticMarkup(toJsxRuntime(t1, { Fragment, jsx, jsxs }) as never)).toBe('<h1 id="one">One</h1>')
    expect(renderToStaticMarkup(toJsxRuntime(t2, { Fragment, jsx, jsxs }) as never)).toBe('<h1 id="two">Two</h1>')
    expect(w.terminate).toHaveBeenCalled()
    const t3 = await readmeTree('c', doc('# Three'))
    expect(renderToStaticMarkup(toJsxRuntime(t3, { Fragment, jsx, jsxs }) as never)).toBe('<h1 id="three">Three</h1>')
  })

  it('ends the worker after 30 s without work and makes a new one when needed', async () => {
    vi.useFakeTimers()
    const f = fakeWorker(treeFor)
    const maker = vi.fn(() => f.w)
    resetReadmeTrees(maker)
    await readmeTree('a', doc('one'))
    vi.advanceTimersByTime(29_000)
    expect(f.terminated()).toBe(0)
    vi.advanceTimersByTime(2_000)
    expect(f.terminated()).toBe(1)
    await readmeTree('b', doc('two'))
    expect(maker).toHaveBeenCalledTimes(2)
  })

  it('parses on the page when the worker does not answer, and gives up on workers the second time', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const html = (t: Root): string => renderToStaticMarkup(toJsxRuntime(t, { Fragment, jsx, jsxs }) as never)
    const terminate = vi.fn()
    const maker = vi.fn((): ReadmeWorker => ({ postMessage: () => undefined, terminate, onmessage: null, onerror: null, onmessageerror: null }))
    resetReadmeTrees(maker)
    const one = readmeTree('a', doc('# One'))
    vi.advanceTimersByTime(9_000)
    expect(terminate).not.toHaveBeenCalled()
    vi.advanceTimersByTime(1_000)
    expect(terminate).toHaveBeenCalledTimes(1)
    expect(html(await one)).toBe('<h1 id="one">One</h1>')
    // Once can be a busy PC: the next document gets a new worker. Twice in a row: no more workers.
    const two = readmeTree('b', doc('# Two'))
    expect(maker).toHaveBeenCalledTimes(2)
    vi.advanceTimersByTime(10_000)
    expect(html(await two)).toBe('<h1 id="two">Two</h1>')
    expect(html(await readmeTree('c', doc('# Three')))).toBe('<h1 id="three">Three</h1>')
    expect(maker).toHaveBeenCalledTimes(2)
  })

  it('hands a parse error to the caller and does not cache it', async () => {
    let fail = true
    const f = fakeWorker((d) => (fail ? new Error('bad readme') : treeFor(d)))
    resetReadmeTrees(() => f.w)
    await expect(readmeTree('a', doc('one'))).rejects.toThrow('bad readme')
    fail = false
    await expect(readmeTree('a', doc('one'))).resolves.toBeTruthy()
    expect(f.posted).toHaveLength(2)
  })
})
