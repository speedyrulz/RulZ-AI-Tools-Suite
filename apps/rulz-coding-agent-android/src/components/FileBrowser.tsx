import { ArrowLeft, ChevronRight, CornerLeftUp, File as FileIcon, Folder, Lock } from 'lucide-react'
import { memo, useEffect, useMemo } from 'react'
import { toast } from 'sonner'
import { contentMessage, crumbs, languageOf, limitLines, LINES_CUT_MESSAGE, parentDir, tapEntry, TRUNCATED_MESSAGE } from '../lib/browseLogic'
import { cn, formatBytes } from '../lib/format'
import { escapeHtml, highlightKnown } from '../lib/highlight'
import { htmlBlocks } from '../lib/textBlocks'
import { useBrowse } from '../stores/browse'
import { useLink } from '../stores/link'
import { useWorkspace } from '../stores/workspace'
import { AskAboutFile } from './AskAboutFile'
import { useGrowing } from './TextBlocks'
import { Button } from './ui'

const HIGHLIGHT_LIMIT = 200_000

/** Lines of a file built in one go. */
const PIECE_LINES = 400

interface Shown {
  text: string
  path: string
  pieces: string[]
  numbers: string
  cut: boolean
}

/** The file last shown, coloured and cut into pieces: leaving the Browse tab drops it from the page. Kept while it is open. */
let last: Shown | null = null
// Closed: let go of here, not in the component, which is not on the page when another project closes the file from another tab.
useBrowse.subscribe((s) => {
  if (!s.file) last = null
})

/** Exported for the tests. */
export function shownFile(text: string, path: string): Shown {
  if (last?.path === path && last.text === text) return last
  // At most MAX_SHOWN_LINES lines are rendered (and numbered); the rest of the file is never split.
  const shown = limitLines(text)
  const colours = shown.text.length <= HIGHLIGHT_LIMIT ? highlightKnown(shown.text, languageOf(path)) : null
  const numbers = Array.from({ length: shown.lines }, (_, i) => i + 1).join('\n')
  return (last = { text, path, pieces: htmlBlocks(colours ?? escapeHtml(shown.text), PIECE_LINES), numbers, cut: shown.cut })
}

/** Memoized: the lines that are there stay as they are while more are added below. */
const Piece = memo(function Piece({ html }: { html: string }) {
  return <span className="block" dangerouslySetInnerHTML={{ __html: html }} />
})

/** Read-only code view: line numbers (not selectable) and highlighted text (selectable). */
function CodeView({ text, path }: { text: string; path: string }) {
  const { pieces, numbers, cut } = useMemo(() => shownFile(text, path), [text, path])
  // The first lines at once, the others right after, a piece at a time.
  // By path: a file read again while it is open keeps what is there, and the reader's place in it.
  const count = useGrowing(pieces.length, path)
  if (!text) return <p className="p-3 text-[12px] text-faint">(empty file)</p>
  return (
    <div className="w-max min-w-full">
      <div className="flex font-mono text-[11.5px] leading-relaxed">
        <pre aria-hidden className="m-0 w-10 shrink-0 pr-1.5 text-right text-faint select-none">{numbers}</pre>
        <pre className="m-0 pr-3">
          <code className="hljs !bg-transparent !p-0">
            {pieces.slice(0, count).map((html, i) => (
              <Piece key={i} html={html} />
            ))}
          </code>
        </pre>
      </div>
      {cut && <p className="px-3 py-2 text-[12px] text-faint">{LINES_CUT_MESSAGE}</p>}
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
          <AskAboutFile path={file.path} />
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
