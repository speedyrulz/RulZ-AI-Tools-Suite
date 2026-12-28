import { Check, Copy } from 'lucide-react'
import { Children, Component, createContext, Fragment, isValidElement, memo, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import { toast } from 'sonner'
import { copyToClipboard } from '../lib/clipboard'
import { cn } from '../lib/format'
import { gfm } from '../lib/gfm'
import { highlightBlock, isKnownLanguage } from '../lib/highlight'
import { nestsTooDeep } from '../lib/nesting'
import { openLink } from '../lib/openLink'

/** Whether the text still streams in. A context, not other components: those would make React build every code block again when the reply ends. */
const Streaming = createContext(false)

/** From this length on, a block still being written gets its colours now and then, not with every piece of the reply. */
const LIVE_CHARS = 2000
const LIVE_PAUSE_MS = 400

/**
 * A code block's colours. Colouring a long block takes tens of milliseconds on a phone, so while it streams in, what was
 * added since the last time shows as plain text (`tail`) and gets its colours shortly after, also when nothing more comes.
 */
function useColours(code: string, lang: string | undefined, streaming: boolean): { html: { __html: string }; tail: string } {
  // Only a block without a known language looks different once it is complete.
  const partial = streaming && !isKnownLanguage(lang)
  const done = useRef<{ code: string; lang?: string; partial: boolean; html: { __html: string }; cost: number } | null>(null)
  const latest = useRef(code)
  latest.current = code
  const [, setRound] = useState(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  const colour = (text: string): void => {
    const from = performance.now()
    // The object is kept, not only the text: React writes the block's HTML again for every new object.
    done.current = { code: text, lang, partial, html: { __html: highlightBlock(text, lang, streaming) }, cost: performance.now() - from }
  }
  const d = done.current
  const same = !!d && d.lang === lang && d.partial === partial
  const later = same && streaming && !partial && code.length >= LIVE_CHARS && code.startsWith(d.code)
  if (!later && !(same && d.code === code)) colour(code)
  const { code: coloured, html, cost } = done.current!
  const tail = code.slice(coloured.length)

  useEffect(() => {
    if (!tail || timer.current) return
    timer.current = setTimeout(
      () => {
        timer.current = null
        colour(latest.current)
        setRound((n) => n + 1)
      },
      Math.max(LIVE_PAUSE_MS, 10 * cost)
    )
  })
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current)
      timer.current = null
    },
    []
  )
  return { html, tail }
}

export function CodeBlock({ code, lang, streaming = false }: { code: string; lang?: string; streaming?: boolean }) {
  const [copied, setCopied] = useState(false)
  const { html, tail } = useColours(code, lang, streaming)
  return (
    <div className="my-3 overflow-hidden rounded-lg border border-border bg-code">
      <div className="flex items-center justify-between border-b border-border px-3 py-1 text-[11px] text-faint">
        <span className="font-mono">{lang || 'text'}</span>
        <button
          className="flex items-center gap-1 rounded px-2 py-1 active:bg-hover"
          onClick={() => {
            void copyToClipboard(code).then((ok) => {
              if (!ok) return void toast.error('The phone wouldn’t copy that. Try again.')
              setCopied(true)
              setTimeout(() => setCopied(false), 1200)
            })
          }}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="m-0 overflow-x-auto p-3 font-mono text-[12.5px] leading-relaxed">
        <code className="hljs">
          <span dangerouslySetInnerHTML={html} />
          {tail}
        </code>
      </pre>
    </div>
  )
}

const components: Components = {
  pre({ children }) {
    const streaming = useContext(Streaming)
    const child = Children.toArray(children)[0]
    if (!isValidElement(child)) return <pre>{children}</pre>
    const props = (child as ReactElement<{ className?: string; children?: ReactNode }>).props
    const lang = /language-([\w+#.-]+)/.exec(props.className ?? '')?.[1]
    const code = String(Children.toArray(props.children).join('')).replace(/\n$/, '')
    return <CodeBlock code={code} lang={lang} streaming={streaming} />
  },
  a({ href, children }) {
    return (
      <a
        href={href}
        onClick={(e) => {
          e.preventDefault()
          if (href && /^https?:\/\//i.test(href)) openLink(href)
        }}
      >
        {children}
      </a>
    )
  },
  img({ src, alt }) {
    // Remote images are blocked by the CSP; show the link instead.
    return <span className="text-faint">[image: {alt || String(src ?? '')}]</span>
  }
}

interface PlainState {
  broken: boolean
  /** The text that could not be drawn. */
  failed: string | null
}

const plain = (text: string): ReactNode => <div className="break-words whitespace-pre-wrap">{text}</div>

/**
 * Shows a text as it is when it can't be drawn as Markdown, for what nestsTooDeep misses: drawing very deep text
 * overflows the stack, and without this the whole app would go blank. While more of the same text streams
 * in it stays plain, because every failed try takes long; another text is tried again.
 */
export class PlainOnError extends Component<{ text: string; children: ReactNode }, PlainState> {
  state: PlainState = { broken: false, failed: null }

  static getDerivedStateFromError(): Partial<PlainState> {
    return { broken: true }
  }

  static getDerivedStateFromProps({ text }: { text: string }, { broken, failed }: PlainState): PlainState | null {
    if (!broken) return null
    if (failed === null) return { broken, failed: text }
    return text.startsWith(failed) ? null : { broken: false, failed: null }
  }

  render(): ReactNode {
    return this.state.broken ? plain(this.props.text) : this.props.children
  }
}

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
 * last two when their line was not complete yet, so only those are parsed again.
 */
export function cutBlocks(text: string, last: Cut | null): Cut {
  const more = last && text.startsWith(last.text) ? last : null
  if (more && more.text === text) return more
  const kept = more ? more.starts.slice(0, -2) : []
  const from = more?.starts[kept.length] ?? 0
  const rest = text.slice(from)
  if (more?.linked) return { text, starts: [0], linked: true, deep: nestsTooDeep(text) }
  // Checked before parsing: parsing very deep text freezes the app for seconds. The blocks before were not too deep.
  if (nestsTooDeep(rest)) return { text, starts: [0], linked: false, deep: true }
  const found = blockStarts(rest)
  if (!found) return { text, starts: [0], linked: true, deep: false }
  return { text, starts: [...kept, ...found.map((at) => from + at)], linked: false, deep: false }
}

const Block = memo(function Block({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={[gfm]} components={components}>
      {text}
    </ReactMarkdown>
  )
})

/** A text that streams in, drawn block by block: the blocks that are complete are not parsed and drawn again with every piece. */
function Blocks({ text, streaming }: { text: string; streaming: boolean }): ReactNode {
  const cut = useRef<Cut | null>(null)
  // A text that never streamed is drawn in one go. One that did keeps its blocks: drawing it anew would lose what is selected in it.
  if (streaming || cut.current) cut.current = cutBlocks(text, cut.current)
  if (cut.current ? cut.current.deep : nestsTooDeep(text)) return plain(text)
  const starts = cut.current?.starts ?? [0]
  return starts.map((at, i) => (
    <Fragment key={at}>
      {i > 0 && '\n'}
      <Block text={text.slice(at, starts[i + 1])} />
    </Fragment>
  ))
}

export const Markdown = memo(function Markdown({ text, className, streaming = false }: { text: string; className?: string; streaming?: boolean }) {
  return (
    <div className={cn('md', className)}>
      <Streaming value={streaming}>
        <PlainOnError text={text}>
          <Blocks text={text} streaming={streaming} />
        </PlainOnError>
      </Streaming>
    </div>
  )
})
