import type { Root } from 'hast'
import { defaultUrlTransform } from 'react-markdown'
import rehypeRaw from 'rehype-raw'
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize'
import remarkGfm from 'remark-gfm'
import remarkParse from 'remark-parse'
import remarkRehype from 'remark-rehype'
import { unified } from 'unified'
import { urlAttributes } from 'html-url-attributes'
import { createSlugger, prepareReadme, readmeUrlTransform, resolveReadmeUrl, withAssetVersion } from '@shared/readme'
import type { ReadmeDoc } from '@shared/types'

// The slow part of showing a README: markdown to a clean HTML tree. No React and no DOM in here, so it runs
// in a worker (readme.worker.ts) as well as on the page (the fallback when no worker can be made).

// GitHub-like HTML in READMEs (<p align>, <picture>), without scripts or styles. This is the security boundary
// for README HTML: keep it exactly as strict as the old react-markdown pipeline.
export const schema = {
  ...defaultSchema,
  clobberPrefix: '',
  clobber: [],
  tagNames: [...(defaultSchema.tagNames ?? []), 'picture', 'source'],
  attributes: {
    ...defaultSchema.attributes,
    '*': [...(defaultSchema.attributes?.['*'] ?? []), 'align'],
    img: [...(defaultSchema.attributes?.img ?? []), 'width', 'height', 'align'],
    source: ['srcSet', 'media', 'type']
  }
}

interface HastNode {
  type: string
  tagName?: string
  value?: string
  properties?: Record<string, unknown>
  children?: HastNode[]
  position?: unknown
  data?: unknown
}

export function textOf(node: HastNode): string {
  return node.type === 'text' ? (node.value ?? '') : (node.children ?? []).map(textOf).join('')
}

/** Points relative image paths at the app's files and gives headings GitHub's anchor ids. */
export function rehypeReadme(doc: ReadmeDoc) {
  return () => (tree: HastNode) => {
    const slug = createSlugger()
    const asset = (url: string): string => withAssetVersion(resolveReadmeUrl(url, doc.assetBase), doc.assetBase, doc.assetVersions)
    const walk = (node: HastNode): void => {
      const p = node.properties
      if (p && node.type === 'element') {
        if (typeof p.src === 'string') p.src = asset(p.src)
        if (typeof p.srcSet === 'string') p.srcSet = asset(p.srcSet.split(/\s+/)[0])
        if (Array.isArray(p.srcSet)) p.srcSet = asset(String(p.srcSet[0]).split(/\s+/)[0])
        if (/^h[1-6]$/.test(node.tagName ?? '')) p.id = slug(textOf(node))
      }
      node.children?.forEach(walk)
    }
    walk(tree)
  }
}

/**
 * What react-markdown does to the tree before it makes React elements: raw nodes left over by rehype-raw become
 * text, URL attributes go through the url transform. Parse-only data (positions) is dropped so the tree is small to send.
 */
function finish(node: HastNode): void {
  delete node.position
  delete node.data
  if (node.type === 'element' && node.properties) {
    for (const key in urlAttributes) {
      if (Object.hasOwn(urlAttributes, key) && Object.hasOwn(node.properties, key)) {
        const test = urlAttributes[key as keyof typeof urlAttributes] as string[] | null
        if (test === null || test.includes(node.tagName ?? '')) {
          node.properties[key] = readmeUrlTransform(String(node.properties[key] || ''), key, defaultUrlTransform)
        }
      }
    }
  }
  const kids = node.children
  if (!kids) return
  for (let i = 0; i < kids.length; i++) {
    if (kids[i].type === 'raw') kids[i] = { type: 'text', value: kids[i].value }
    finish(kids[i])
  }
}

/** Parses and sanitizes a README into the HTML tree the page turns into React elements. Pure. */
export function buildReadmeTree(doc: ReadmeDoc): Root {
  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkRehype, { allowDangerousHtml: true })
    .use(rehypeRaw)
    .use(rehypeSanitize, schema)
    .use(rehypeReadme(doc))
  const tree = processor.runSync(processor.parse(prepareReadme(doc.markdown))) as Root
  finish(tree as unknown as HastNode)
  return tree
}
