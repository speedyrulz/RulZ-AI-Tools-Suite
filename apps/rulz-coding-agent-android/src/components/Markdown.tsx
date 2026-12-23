import { Check, Copy } from 'lucide-react'
import { Children, createContext, isValidElement, memo, useContext, useMemo, useState, type ReactElement, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { toast } from 'sonner'
import { copyToClipboard } from '../lib/clipboard'
import { cn } from '../lib/format'
import { highlightBlock, isKnownLanguage } from '../lib/highlight'
import { openInBrowser } from '../lib/native'

/** Whether the text still streams in. A context, not other components: those would make React build every code block again when the reply ends. */
const Streaming = createContext(false)

export function CodeBlock({ code, lang, streaming = false }: { code: string; lang?: string; streaming?: boolean }) {
  const [copied, setCopied] = useState(false)
  // Only a block without a known language looks different once it is complete.
  const partial = streaming && !isKnownLanguage(lang)
  // The object is kept, not only the text: React writes the block's HTML again for every new object, on each piece of a streaming reply.
  const html = useMemo(() => ({ __html: highlightBlock(code, lang, streaming) }), [code, lang, partial])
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
        <code className="hljs" dangerouslySetInnerHTML={html} />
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
          if (href && /^https?:\/\//i.test(href)) void openInBrowser(href)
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

export const Markdown = memo(function Markdown({ text, className, streaming = false }: { text: string; className?: string; streaming?: boolean }) {
  return (
    <div className={cn('md', className)}>
      <Streaming value={streaming}>
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
          {text}
        </ReactMarkdown>
      </Streaming>
    </div>
  )
})
