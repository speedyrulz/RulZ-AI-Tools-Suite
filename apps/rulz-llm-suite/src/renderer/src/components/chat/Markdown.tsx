import hljs from 'highlight.js/lib/common'
import { Check, Copy } from 'lucide-react'
import { Children, isValidElement, memo, useMemo, useState, type ReactElement, type ReactNode } from 'react'
import ReactMarkdown, { type Components, type Options } from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import type { SearchField } from '@shared/chatSearch'
import { cn } from '../../lib/format'
import { liveBlocks, liveCodeHead } from '../../lib/mdBlocks'
import { PageBoundary } from '../PageBoundary'

/**
 * A line that opens 100 or more quotes or lists inside each other. Only a model stuck repeating '>' or '1. ' writes one; each
 * level costs time and stack, and a few thousand crash the renderer.
 */
const TOO_DEEP = /^([ \t]*)(>|[-+*](?=[ \t])|\d{1,9}(?=[.)][ \t]))(?=[.)]?[ \t]*(?:(?:>|(?:[-+*]|\d{1,9}[.)])[ \t])[ \t]*){99})/gm

/** Escapes the first mark of such a line, so it shows as the plain text it is. */
const flattenDeep = (src: string): string => src.replace(TOO_DEEP, (_m, indent: string, mark: string) => (/\d/.test(mark) ? `${indent}${mark}\\` : `${indent}\\${mark}`))

/**
 * Models often write LaTeX as \( … \) and \[ … \]; remark-math only knows $ and $$.
 * Fenced and inline code are left untouched. Lines nested far too deep are made plain text (flattenDeep).
 */
export function normalizeMath(src: string): string {
  return src
    .split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/g)
    .map((part, i) =>
      i % 2 === 1
        ? part
        : flattenDeep(part)
            .replace(/\\\[([\s\S]+?)\\\]/g, (_m, body: string) => `\n$$\n${body.trim()}\n$$\n`)
            .replace(/\\\(([\s\S]+?)\\\)/g, (_m, body: string) => `$${body.trim()}$`)
    )
    .join('')
}

/** `live`: the text is still streaming, so skip language detection (it tries every grammar). */
function highlight(code: string, lang: string | undefined, live = false): string {
  try {
    if (lang && hljs.getLanguage(lang)) return hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
    if (!live && code.length < 4000) return hljs.highlightAuto(code).value
  } catch {
    // fall through to plain text
  }
  return code.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)
}

const CodeHtml = memo(function CodeHtml({ code, lang, live = false }: { code: string; lang?: string; live?: boolean }) {
  const html = useMemo(() => highlight(code, lang, live), [code, lang, live])
  return <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
})

/**
 * Code that is still being written: highlighting all of it again for every few words took longer the longer it got (0.1 s
 * at 900 lines). Only the end is; what comes before it follows a couple of thousand characters at a time (liveCodeHead).
 * The colours of the end can be off meanwhile, inside a long comment say; the finished block is highlighted in one piece.
 */
function LiveCode({ code, lang }: { code: string; lang?: string }) {
  const [head, setHead] = useState('')
  const now = liveCodeHead(code, head)
  if (now !== head) setHead(now)
  if (!now) return <CodeHtml code={code} lang={lang} live />
  // Plain blocks around them: the code itself stays inline, or its lines get another height than in the finished block.
  return (
    <>
      <div>
        <CodeHtml code={now} lang={lang} live />
      </div>
      <div>
        <CodeHtml code={code.slice(now.length)} lang={lang} live />
      </div>
    </>
  )
}

export function CodeBlock({ code, lang, live = false }: { code: string; lang?: string; live?: boolean }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="group/code my-3 overflow-hidden rounded-lg border border-border bg-code">
      <div className="flex items-center justify-between border-b border-border px-3 py-1 text-[11px] text-faint">
        <span className="font-mono">{lang || 'text'}</span>
        <button
          className="flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-hover hover:text-text"
          onClick={() => {
            void navigator.clipboard.writeText(code)
            setCopied(true)
            setTimeout(() => setCopied(false), 1200)
          }}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="m-0 overflow-x-auto p-3 font-mono text-[12.5px] leading-relaxed">
        {live ? <LiveCode code={code} lang={lang} /> : <CodeHtml code={code} lang={lang} />}
      </pre>
    </div>
  )
}

function makePre(live: boolean): Components['pre'] {
  return function Pre({ children }) {
    const child = Children.toArray(children)[0]
    if (!isValidElement(child)) return <pre>{children}</pre>
    const props = (child as ReactElement<{ className?: string; children?: ReactNode }>).props
    const lang = /language-([\w+#.-]+)/.exec(props.className ?? '')?.[1]
    const code = String(Children.toArray(props.children).join('')).replace(/\n$/, '')
    return <CodeBlock code={code} lang={lang} live={live} />
  }
}

const components: Components = {
  pre: makePre(false),
  a({ href, children }) {
    return (
      <a href={href} target="_blank" rel="noreferrer">
        {children}
      </a>
    )
  },
  img({ src, alt }) {
    // Remote images are blocked by the CSP; show the link instead.
    return <span className="text-faint">[image: {alt || String(src ?? '')}]</span>
  }
}

const liveComponents: Components = { ...components, pre: makePre(true) }

const remarkPlugins: Options['remarkPlugins'] = [remarkGfm, [remarkMath, { singleDollarTextMath: true }]]
const rehypePlugins: Options['rehypePlugins'] = [rehypeKatex]

/** Text whose Markdown cannot be drawn (nested too deep, say) shows as it was written, not as an empty window. */
function RawOnError({ text, children }: { text: string; children: ReactNode }) {
  return (
    <PageBoundary name="Markdown" resetKey={text} fallback={<div className="break-words whitespace-pre-wrap">{text}</div>}>
      {children}
    </PageBoundary>
  )
}

/** One block of a streaming reply; unchanged blocks skip re-parsing. */
const LiveBlock = memo(function LiveBlock({ text }: { text: string }) {
  return (
    <RawOnError text={text}>
      <ReactMarkdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins} components={liveComponents}>
        {text}
      </ReactMarkdown>
    </RawOnError>
  )
})

/** `live`: the text is still streaming in; unlabelled code blocks get highlighted once it is done. `find`: the search field it shows (lib/highlight.ts). */
export const Markdown = memo(function Markdown({ text, className, live = false, find }: { text: string; className?: string; live?: boolean; find?: SearchField }) {
  const source = useMemo(() => normalizeMath(text), [text])
  // While streaming, parse block by block: re-parsing the whole reply (with math) on every update
  // costs more the longer it gets. The finished text is rendered in one piece.
  const blocks = useMemo(() => (live ? liveBlocks(source) : null), [live, source])
  return (
    <div className={cn('md', className)} data-find={find}>
      {blocks ? (
        blocks.map((b, i) => <LiveBlock key={i} text={b} />)
      ) : (
        <RawOnError text={source}>
          <ReactMarkdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins} components={components}>
            {source}
          </ReactMarkdown>
        </RawOnError>
      )}
    </div>
  )
})
