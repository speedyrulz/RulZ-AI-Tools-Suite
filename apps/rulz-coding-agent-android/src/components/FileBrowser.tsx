import hljs from 'highlight.js/lib/common'
import { ArrowLeft, ChevronRight, CornerLeftUp, File as FileIcon, Folder, Lock } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import { toast } from 'sonner'
import { contentMessage, crumbs, languageOf, limitLines, LINES_CUT_MESSAGE, parentDir, tapEntry, TRUNCATED_MESSAGE } from '../lib/browseLogic'
import { cn, formatBytes } from '../lib/format'
import { useBrowse } from '../stores/browse'
import { useLink } from '../stores/link'
import { useWorkspace } from '../stores/workspace'
import { Button } from './ui'

const HIGHLIGHT_LIMIT = 200_000

const escapeHtml = (s: string): string => s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)

function highlight(code: string, lang: string | undefined): string {
  try {
    if (lang && code.length <= HIGHLIGHT_LIMIT && hljs.getLanguage(lang)) return hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
  } catch {
    // plain text
  }
  return escapeHtml(code)
}

/** Read-only code view: line numbers (not selectable) and highlighted text (selectable). */
function CodeView({ text, path }: { text: string; path: string }) {
  // At most MAX_SHOWN_LINES lines are rendered (and numbered); the rest of the file is never split.
  const shown = useMemo(() => limitLines(text), [text])
  const html = useMemo(() => highlight(shown.text, languageOf(path)), [shown, path])
  const numbers = useMemo(() => Array.from({ length: shown.lines }, (_, i) => i + 1).join('\n'), [shown])
  if (!text) return <p className="p-3 text-[12px] text-faint">(empty file)</p>
  return (
    <div className="w-max min-w-full">
      <div className="flex font-mono text-[11.5px] leading-relaxed">
        <pre aria-hidden className="m-0 w-10 shrink-0 pr-1.5 text-right text-faint select-none">{numbers}</pre>
        <pre className="m-0 pr-3"><code className="hljs !bg-transparent !p-0" dangerouslySetInnerHTML={{ __html: html }} /></pre>
      </div>
      {shown.cut && <p className="px-3 py-2 text-[12px] text-faint">{LINES_CUT_MESSAGE}</p>}
    </div>
  )
}

export function FileBrowser() {
  const project = useWorkspace((s) => s.project)
  const dir = useBrowse((s) => s.dir)
  const listing = useBrowse((s) => s.listing)
  const loading = useBrowse((s) => s.loading)
  const error = useBrowse((s) => s.error)
  const file = useBrowse((s) => s.file)
  const scopeKey = useBrowse((s) => (s.scope ? `${s.scope.computer}\n${s.scope.project}` : ''))

  const running = useWorkspace((s) => s.running)
  const linked = useLink((s) => s.state.kind === 'connected')

  // Loads the folder when the tab opens, and again for another project or computer, when a task starts or ends, and
  // after a reconnect: the agent changes files, and a list kept from before does not show them.
  useEffect(() => {
    void useBrowse.getState().refresh()
  }, [scopeKey, running, linked])

  if (!project) return null
  const act = useBrowse.getState()

  if (file) {
    return (
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex items-center gap-2 border-b border-border px-2 py-2">
          <button aria-label="Back to the folder" onClick={() => act.closeFile()} className="flex size-9 shrink-0 items-center justify-center rounded-lg text-muted active:bg-hover">
            <ArrowLeft size={18} />
          </button>
          <span className="min-w-0 flex-1 break-all text-[13px]">{file.path}</span>
          {file.state === 'ready' && <span className="shrink-0 text-[12px] text-faint">{formatBytes(file.content.size)}</span>}
        </div>
        {file.state === 'loading' && <p className="px-4 py-4 text-sm text-faint">Loading…</p>}
        {file.state === 'error' && (
          <div className="px-4 py-4">
            <p className="text-sm text-danger-text">{file.error}</p>
            <Button className="mt-3" onClick={() => void act.retryFile()}>Try again</Button>
          </div>
        )}
        {file.state === 'ready' &&
          (file.content.kind === 'text' ? (
            <div className="m-2 min-h-0 flex-1 overflow-auto rounded-lg border border-border bg-code">
              <CodeView text={file.content.text} path={file.path} />
            </div>
          ) : (
            <p className="px-4 py-4 text-sm text-muted">{contentMessage(file.content)}</p>
          ))}
      </div>
    )
  }

  const trail = crumbs(dir, project.name)
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <nav aria-label="Folder" className="flex shrink-0 items-center gap-0.5 overflow-x-auto border-b border-border px-2 py-1.5 text-[13px] whitespace-nowrap">
        {trail.map((c, i) => (
          <span key={c.dir} className="flex items-center gap-0.5">
            {i > 0 && <ChevronRight size={13} className="text-faint" />}
            <button onClick={() => i < trail.length - 1 && void act.go(c.dir)} className={cn('rounded px-1.5 py-1.5', i === trail.length - 1 ? 'font-medium text-text' : 'text-muted active:bg-hover')}>
              {c.label}
            </button>
          </span>
        ))}
      </nav>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
        {loading && !listing && <p className="px-2 py-3 text-sm text-faint">Loading…</p>}
        {error && (
          <div className="px-2 py-3">
            <p className="text-sm text-danger-text">{error}</p>
            <Button className="mt-3" onClick={() => void act.reload()}>Try again</Button>
          </div>
        )}
        {listing && (
          <>
            {dir && (
              <button onClick={() => void act.go(parentDir(dir))} className="flex w-full items-center gap-2.5 rounded-lg px-2 py-3 text-left text-[14px] text-muted active:bg-hover">
                <CornerLeftUp size={17} className="shrink-0" />
                <span>Up one folder</span>
              </button>
            )}
            {listing.entries.length === 0 && <p className="px-2 py-3 text-sm text-faint">This folder is empty.</p>}
            {listing.entries.map((e) => (
              <button
                key={e.name}
                onClick={() => {
                  const t = tapEntry(dir, e)
                  if (t.action === 'enter') void act.go(t.dir)
                  else if (t.action === 'read') void act.openFile(t.path)
                  else toast(t.message)
                }}
                className={cn('flex w-full items-center gap-2.5 rounded-lg px-2 py-3 text-left text-[14px] active:bg-hover', e.skipped && 'opacity-50')}
              >
                {e.blocked ? <Lock size={17} className="shrink-0 text-faint" /> : e.kind === 'folder' ? <Folder size={17} className="shrink-0 text-muted" /> : <FileIcon size={17} className="shrink-0 text-muted" />}
                <span className="min-w-0 flex-1 break-all">{e.name}</span>
                {e.kind === 'file' && e.size !== undefined && <span className="shrink-0 text-[12px] text-faint">{formatBytes(e.size)}</span>}
              </button>
            ))}
            {listing.truncated && <p className="px-2 py-3 text-[12px] text-faint">{TRUNCATED_MESSAGE}</p>}
          </>
        )}
      </div>
    </div>
  )
}
