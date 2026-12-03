import { describe, expect, it } from 'vitest'
import type { Root, RootContent } from 'hast'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown'
import rehypeRaw from 'rehype-raw'
import { createSlugger, prepareReadme, readmeUrlTransform, resolveReadmeUrl } from '@shared/readme'

describe('prepareReadme', () => {
  it('drops a centered <picture> logo and the leading title', () => {
    const md = [
      '<p align="center">',
      '  <picture>',
      '    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">',
      '    <img src="assets/logo.png" alt="Rulz" width="420">',
      '  </picture>',
      '</p>',
      '',
      '# RulZ AI Trainer',
      '',
      'A simple trainer.'
    ].join('\r\n')
    expect(prepareReadme(md)).toBe('A simple trainer.')
  })

  it('drops a markdown logo image above the title', () => {
    const md = '![RulZ](simplecut/assets/logo_light.png)\n\n# Clip Extractor\n\nTrims video.\n\n![shot](docs/a.png)\n'
    expect(prepareReadme(md)).toBe('Trims video.\n\n![shot](docs/a.png)\n')
  })

  it('keeps pictures that are not the logo and titles further down', () => {
    const md = 'Intro\n\n<picture><img src="x.png" alt="diagram"></picture>\n\n# Later\n'
    expect(prepareReadme(md)).toBe(md)
  })
})

describe('resolveReadmeUrl', () => {
  it('resolves relative paths against the base', () => {
    expect(resolveReadmeUrl('docs/screenshot.png', 'https://raw.githubusercontent.com/o/r/main/')).toBe(
      'https://raw.githubusercontent.com/o/r/main/docs/screenshot.png'
    )
    expect(resolveReadmeUrl('./assets/logo.png', 'rulz://catalog/app/repo/')).toBe('rulz://catalog/app/repo/assets/logo.png')
  })

  it('leaves absolute URLs and anchors alone', () => {
    expect(resolveReadmeUrl('https://x.dev/a.png', 'rulz://catalog/app/repo/')).toBe('https://x.dev/a.png')
    expect(resolveReadmeUrl('#running-on-vastai', 'rulz://catalog/app/repo/')).toBe('#running-on-vastai')
  })
})

describe('createSlugger', () => {
  it('matches GitHub heading anchors', () => {
    const slug = createSlugger()
    expect(slug('FIBO 2.0 (Bria): training on dev, using the LoRA on Edit Turbo')).toBe(
      'fibo-20-bria-training-on-dev-using-the-lora-on-edit-turbo'
    )
    expect(slug('Running on vast.ai')).toBe('running-on-vastai')
    expect(slug('Using two GPUs')).toBe('using-two-gpus')
    expect(slug('Using two GPUs')).toBe('using-two-gpus-1')
  })
})

describe('readmeUrlTransform', () => {
  const blocked = (): string => ''

  it("keeps an image on the launcher's own catalog files", () => {
    const src = 'rulz://catalog/model-merger/repo/docs/screenshots/01-server-dark.png?v=abc'
    expect(readmeUrlTransform(src, 'src', blocked)).toBe(src)
  })

  it('leaves links and other protocols to the default filter', () => {
    expect(readmeUrlTransform('rulz://catalog/x/repo/a.png', 'href', blocked)).toBe('')
    expect(readmeUrlTransform('rulz://other/a.png', 'src', blocked)).toBe('')
    expect(readmeUrlTransform('javascript:alert(1)', 'src', defaultUrlTransform)).toBe('')
    expect(readmeUrlTransform('https://example.com/a.png', 'src', defaultUrlTransform)).toBe('https://example.com/a.png')
  })

  it('lets README images through react-markdown, Markdown and HTML alike', () => {
    const base = 'rulz://catalog/model-merger/repo/'
    const md = '![Server](docs/a.png)\n\n<img src="docs/b.png" alt="B">\n\n![x](javascript:alert(1))\n\n[link](rulz://catalog/x)'
    const html = renderToStaticMarkup(
      createElement(
        ReactMarkdown,
        {
          rehypePlugins: [rehypeRaw, () => (tree: Root) => visitImages(tree, base)],
          urlTransform: (url: string, key: string) => readmeUrlTransform(url, key, defaultUrlTransform)
        },
        md
      )
    )
    expect(html).toContain(`src="${base}docs/a.png"`)
    expect(html).toContain(`src="${base}docs/b.png"`)
    expect(html).not.toContain('javascript:')
    // The link keeps no rulz: href (React's own <link rel="preload"> hints for the images may name them).
    expect(html).toMatch(/<a( href="")?>link<\/a>/)
  })
})

/** Resolves image srcs against the catalog base, as the launcher's own rehype step does. */
function visitImages(node: Root | RootContent, base: string): void {
  if (node.type === 'element' && node.tagName === 'img' && typeof node.properties.src === 'string')
    node.properties.src = resolveReadmeUrl(node.properties.src, base)
  if ('children' in node) node.children.forEach((c) => visitImages(c, base))
}
