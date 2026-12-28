import hljs from 'highlight.js/lib/common'
import { Check, Copy } from 'lucide-react'
import { Children, Fragment, isValidElement, memo, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import { cn } from '../lib/format'
import { gfm } from '../lib/gfm'
import { nestsTooDeep } from '../lib/nesting'
import { ErrorBoundary } from './ErrorBoundary'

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

export function CodeBlock({ code, lang, live = false }: { code: string; lang?: string; live?: boolean }) {
  const [copied, setCopied] = useState(false)
  const html = useMemo(() => highlight(code, lang, live), [code, lang, live])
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
        <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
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

/** What cutting a text gave, for the next time more of it has come. */
interface Cut {
  text: string
  /** Where each block starts. */
  starts: number[]
  /** Nested too deep to draw (see nestsTooDeep). */
  deep: boolean
  /** Link addresses or footnotes given apart from where they are used: every block may need them, so the text stays one piece. */
  linked: boolean
}

type MdNode = { type: string; position?: { start: { offset?: number } }; children?: MdNode[] }

const definesLinks = (node: MdNode): boolean => node.type === 'definition' || node.type === 'footnoteDefinition' || !!node.children?.some(definesLinks)

/**
 * Where the top-level blocks of a text start, by the Markdown parser itself; null when it defines links or footnotes.
 * Blocks without an empty line between them stay together, and code that is only indented stays with what is around it:
 * the parser reads some things differently right after those.
 */
function blockStarts(text: string): number[] | null {
  let starts: number[] | null = [0]
  const look = () => (tree: MdNode): void => {
    const blocks = tree.children ?? []
    // From the start of its line: the spaces before a list count for what is inside it.
    const lines = blocks.map((b) => text.lastIndexOf('\n', b.position!.start.offset! - 1) + 1)
    const indented = (i: number): boolean => blocks[i].type === 'code' && !/^ {0,3}[`~]/.test(text.slice(lines[i], lines[i] + 4))
    const apart = (i: number): boolean => /\n[ \t]*\r?\n$/.test(text.slice(lines[i - 1], lines[i])) && !indented(i - 1) && !indented(i)
    starts = definesLinks(tree) ? null : [0, ...lines.filter((_, i) => i > 0 && apart(i))]
    // Only the places are wanted: nothing is left to draw.
    tree.children = []
  }
  // A plain function without hooks; it is called for its parser.
  ReactMarkdown({ children: text, remarkPlugins: [gfm, look] })
  return starts
}

/**
 * Cuts a text that streams in into its top-level blocks. Text that is added can only change the last block, or join the
 * last two when their line was not complete yet, so only those are parsed again. (The phone app does it the same way.)
 */
export function cutBlocks(text: string, last: Cut | null): Cut {
  const more = last && text.startsWith(last.text) ? last : null
  if (more && more.text === text) return more
  const kept = more ? more.starts.slice(0, -2) : []
  const from = more?.starts[kept.length] ?? 0
  const rest = text.slice(from)
  if (more?.linked) return { text, starts: [0], linked: true, deep: nestsTooDeep(text) }
  // Checked before parsing, as below. The blocks before were not too deep.
  if (nestsTooDeep(rest)) return { text, starts: [0], linked: false, deep: true }
  const found = blockStarts(rest)
  if (!found) return { text, starts: [0], linked: true, deep: false }
  return { text, starts: [...kept, ...found.map((at) => from + at)], linked: false, deep: false }
}

const LiveBlock = memo(function LiveBlock({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={[gfm]} components={liveComponents}>
      {text}
    </ReactMarkdown>
  )
})

/** A text that streams in, drawn block by block: the blocks that are complete are not parsed and drawn again with every piece. */
function LiveText({ text, plain }: { text: string; plain: ReactNode }): ReactNode {
  const last = useRef<Cut | null>(null)
  const cut = (last.current = cutBlocks(text, last.current))
  if (cut.deep) return plain
  return cut.starts.map((at, i) => (
    <Fragment key={at}>
      {i > 0 && '\n'}
      <LiveBlock text={text.slice(at, cut.starts[i + 1])} />
    </Fragment>
  ))
}

/** `live`: the text is still streaming in; unlabelled code blocks get highlighted once it is done, and it is drawn in one go then. */
export const Markdown = memo(function Markdown({ text, className, live = false }: { text: string; className?: string; live?: boolean }) {
  const plain = <p className="break-words whitespace-pre-wrap">{text}</p>
  return (
    <div className={cn('md', className)}>
      {/* Checked before parsing (LiveText does it itself): very deep text can freeze or crash the whole window, which no boundary can catch. */}
      {!live && nestsTooDeep(text) ? (
        plain
      ) : (
        <ErrorBoundary resetKey={text} fallback={plain}>
          {live ? (
            <LiveText text={text} plain={plain} />
          ) : (
            <ReactMarkdown remarkPlugins={[gfm]} components={components}>
              {text}
            </ReactMarkdown>
          )}
        </ErrorBoundary>
      )}
    </div>
  )
})
