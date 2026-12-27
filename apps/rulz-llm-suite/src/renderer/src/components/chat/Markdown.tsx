import hljs from 'highlight.js/lib/common'
import { Check, Code, Copy, LoaderCircle, TriangleAlert, Workflow } from 'lucide-react'
import { Children, createContext, isValidElement, memo, useContext, useMemo, useState, type ReactElement, type ReactNode } from 'react'
import ReactMarkdown, { type Components, type Options } from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkMath from 'remark-math'
import { type PlaceRef, type SearchField, searchPattern } from '@shared/chatSearch'
import { cn } from '../../lib/format'
import { gfm } from '../../lib/gfm'
import { remarkMathRule } from '../../lib/mathRule'
import { liveBlocks, liveCodeHead } from '../../lib/mdBlocks'
import { useFind } from '../../stores/find'
import { PageBoundary } from '../PageBoundary'
import { canDraw, Drawing } from './Drawing'
import { canPreview, PreviewButton, usePreview } from './Preview'

/**
 * A line that opens 100 or more quotes or lists inside each other. Only a model stuck repeating '>' or '1. ' writes one; each
 * level costs time and stack, and a few thousand crash the renderer.
 */
const TOO_DEEP = /^([ \t]*)(>|[-+*](?=[ \t])|\d{1,9}(?=[.)][ \t]))(?=[.)]?[ \t]*(?:(?:>|(?:[-+*]|\d{1,9}[.)])[ \t])[ \t]*){99})/gm

/** Escapes the first mark of such a line, so it shows as the plain text it is. */
const flattenDeep = (src: string): string => src.replace(TOO_DEEP, (_m, indent: string, mark: string) => (/\d/.test(mark) ? `${indent}${mark}\\` : `${indent}\\${mark}`))

/** Code: a ``` or ~~~ fence (also right after a list mark; one still being written runs to the end), and code between double or single backticks. */
const CODE = /(`{3,})[\s\S]*?(?:\1|$)|(?<![^\n])[ \t>]*(?:(?:[-+*]|\d{1,9}[.)])[ \t>]+)*(~{3,})[\s\S]*?(?:\n[ \t>]*\2|$)|``(?:[^`\n]|`(?!`))*``|`[^`\n]*`/g

/** Changes the text between the pieces of code. */
function outsideCode(src: string, change: (text: string) => string): string {
  let out = ''
  let at = 0
  for (const m of src.matchAll(CODE)) {
    out += change(src.slice(at, m.index)) + m[0]
    at = m.index + m[0].length
  }
  return out + change(src.slice(at))
}

/**
 * Models often write LaTeX as \( … \) and \[ … \]; remark-math only knows $ and $$.
 * Fenced and inline code are left untouched. Lines nested far too deep are made plain text (flattenDeep).
 */
export function normalizeMath(src: string): string {
  return outsideCode(src, (part) =>
    flattenDeep(part)
      .replace(/\\\[([\s\S]+?)\\\]/g, (_m, body: string) => `\n$$\n${body.trim()}\n$$\n`)
      .replace(/\\\(([\s\S]+?)\\\)(?=(\w?))/g, (_m, body: string, next: string) => {
        const math = body.trim()
        // Two dollars where one would not count as a formula (lib/mathRule.ts), as in \(n\)2. Not over several lines: that would be a block.
        return next && !math.includes('\n') ? `$$${math}$$` : `$${math}$`
      })
  )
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

/** The place in the text around it a search jumped to, a new object per jump (stores/find.ts, show). Not a prop of Markdown, which would parse the text again for each jump. */
export const JumpContext = createContext<PlaceRef | null>(null)

const codeButton = 'flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-hover hover:text-text'

export function CodeBlock({ code, lang, live = false }: { code: string; lang?: string; live?: boolean }) {
  const [copied, setCopied] = useState(false)
  // The diagram asked for, which goes when the code changes. Not remembered anywhere: nothing is drawn without a click.
  const [asked, setAsked] = useState<{ code: string; shown?: boolean; error?: string } | null>(null)
  const drawing = asked?.code === code ? asked : null
  const on = !!drawing && !drawing.error
  const preview = usePreview(code)
  const error = drawing?.error ?? preview.error

  // A search that jumps to words in here has to show them: a drawing has no text on the page.
  const jump = useContext(JumpContext)
  const [seen, setSeen] = useState(jump)
  if (jump !== seen) {
    setSeen(jump)
    if (jump && on && searchPattern(useFind.getState().query)?.test(code)) setAsked(null)
  }

  return (
    <div className="group/code my-3 overflow-hidden rounded-lg border border-border bg-code">
      <div className="flex items-center border-b border-border px-3 py-1 text-[11px] text-faint">
        <span className="mr-auto font-mono">{lang || 'text'}</span>
        {!live && canDraw(lang) && (
          <button className={codeButton} onClick={() => setAsked(on ? null : { code })}>
            {!on ? <Workflow size={12} /> : drawing.shown ? <Code size={12} /> : <LoaderCircle size={12} className="animate-spin" />}
            {!on ? 'Draw' : drawing.shown ? 'Code' : 'Drawing…'}
          </button>
        )}
        {!live && canPreview(lang, code) && <PreviewButton className={codeButton} opening={preview.opening} onClick={preview.open} />}
        <button
          className={codeButton}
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
      {error && (
        <div role="alert" className="flex items-start gap-2 border-b border-border px-3 py-2 text-xs text-danger-text">
          <TriangleAlert size={14} className="mt-px shrink-0" />
          <span className="min-w-0 break-words">{error}</span>
        </div>
      )}
      {on && <Drawing code={code} onShown={() => setAsked({ code, shown: true })} onFail={(error) => setAsked({ code, error })} />}
      {!(on && drawing.shown) && (
        <pre className="m-0 overflow-x-auto p-3 font-mono text-[12.5px] leading-relaxed">
          {live ? <LiveCode code={code} lang={lang} /> : <CodeHtml code={code} lang={lang} />}
        </pre>
      )}
      {preview.offline && <div role="note" className="border-t border-border px-3 py-1.5 text-[11px] text-faint">This page wanted files from the internet. A preview has no internet, so it may look wrong.</div>}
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

const remarkPlugins: Options['remarkPlugins'] = [gfm, [remarkMath, { singleDollarTextMath: true }], remarkMathRule]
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
