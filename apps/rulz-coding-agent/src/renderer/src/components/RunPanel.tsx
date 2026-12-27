import { ChevronDown, Eye, ExternalLink, MousePointerClick, Sparkles, Square, TriangleAlert, Wrench, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { POINTED_LIMITS } from '@shared/pointed'
import { outputLooksLikeError, pageHasProblems } from '@shared/runOutput'
import type { RunPreview } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { cn } from '../lib/format'
import { usePointing } from '../stores/pointed'
import { useBusy, useWorkspace } from '../stores/workspace'
import { Button, IconButton, Input, Tooltip } from './ui'

/** Problems listed one by one; the rest is only mentioned. */
const MAX_LISTED = 5

/** What is wrong with the page in the preview, with "Fix this". */
function PageProblems({ preview, fix }: { preview: RunPreview; fix: ReactNode }) {
  const { problem, problems, moreProblems } = preview
  const rest = problems.length - MAX_LISTED
  return (
    <div role="group" aria-label="Problems of your page" className="flex items-start gap-2 border-b border-border px-3 py-2.5 text-[13px]">
      <TriangleAlert size={15} className="mt-0.5 shrink-0 text-warn-text" />
      <div className="min-w-0 flex-1">
        {problem && <p>{problem}</p>}
        {problems.length > 0 && (
          <>
            <p className={cn(problem && 'mt-1.5')}>{problems.length === 1 ? 'I found a problem on your page:' : `I found ${moreProblems ? 'more than ' : ''}${problems.length} problems on your page:`}</p>
            <ul className="mt-1.5 max-h-40 space-y-1.5 overflow-y-auto text-[12px]">
              {problems.slice(0, MAX_LISTED).map((p, i) => (
                <li key={i}>
                  <span className="text-muted">{p.kind === 'script' ? 'An error in the code of the page' : 'Something the page needs did not load'}</span>
                  {p.count > 1 && <span className="text-faint"> ({p.count >= 100 ? '100 times or more' : `${p.count} times`})</span>}
                  <div className="font-mono text-[11.5px] break-words text-muted">
                    {p.message}
                    {p.kind === 'script' && p.source && (
                      <span className="text-faint">
                        {' '}
                        ({p.source}
                        {p.line ? `, line ${p.line}` : ''})
                      </span>
                    )}
                  </div>
                </li>
              ))}
            </ul>
            {(rest > 0 || moreProblems) && <p className="mt-1.5 text-[12px] text-faint">{moreProblems ? 'And more.' : `And ${rest} more.`}</p>}
          </>
        )}
      </div>
      {fix}
    </div>
  )
}

/** Output of "Run my app", or help when the app doesn't know how to run the project. */
export function RunPanel() {
  const run = useWorkspace((s) => s.run)
  const runStarts = useWorkspace((s) => s.runStarts)
  const running = useBusy()
  const stopRun = useWorkspace((s) => s.stopRun)
  const askHowToRun = useWorkspace((s) => s.askHowToRun)
  const fixRun = useWorkspace((s) => s.fixRun)
  const fixPage = useWorkspace((s) => s.fixPage)
  const openPreview = useWorkspace((s) => s.openPreview)
  const openInBrowser = useWorkspace((s) => s.openInBrowser)
  const setRunCommand = useWorkspace((s) => s.setRunCommand)
  const startRun = useWorkspace((s) => s.startRun)
  const projectPath = useWorkspace((s) => s.project?.path)
  const pointing = usePointing((s) => !!projectPath && s.project === projectPath)
  const togglePoint = usePointing((s) => s.toggle)
  const [hidden, setHidden] = useState(false)
  const [details, setDetails] = useState(false)
  const [typing, setTyping] = useState(false)
  const [command, setCommand] = useState('')
  const outRef = useRef<HTMLPreElement>(null)

  useEffect(() => {
    if (run?.running || run?.opened || run?.unknown || run?.preview?.open) setHidden(false)
  }, [run?.running, run?.opened, run?.unknown, run?.preview?.open, runStarts])
  const crashed = !!run && !run.running && !!run.exitCode && !run.stoppedByOwner
  useEffect(() => {
    if (crashed) setHidden(false)
  }, [crashed])
  useLayoutEffect(() => {
    if (outRef.current) outRef.current.scrollTop = outRef.current.scrollHeight
  }, [run?.output, hidden])

  // While the app runs, a line with Show stays: nothing else brings the panel back.
  if (!run || (hidden && !run.running)) return null
  const nothingYet = !!run.unknown
  const preview = run.preview
  /** A plain page of the project: nothing runs, so there is no output. */
  const plainPage = !run.running && (!!run.opened || preview?.kind === 'file')
  if (!nothingYet && !run.running && !run.output && !plainPage) return null

  const saveAndRun = async (): Promise<void> => {
    if (!command.trim() || !(await setRunCommand(command))) return
    setTyping(false)
    await startRun()
  }

  if (nothingYet) {
    return (
      <div className="mx-auto mb-4 w-full max-w-3xl px-6">
        <div className="rounded-xl border border-border bg-panel p-4">
          <div className="flex items-start justify-between gap-3">
            <p className="text-sm">I don't know how to start this app yet.</p>
            <IconButton label="Close" onClick={() => setHidden(true)}>
              <X size={14} />
            </IconButton>
          </div>
          {typing ? (
            <div className="mt-3 flex gap-2">
              <Input
                autoFocus
                aria-label="Command that starts the app"
                placeholder="PowerShell command, e.g. npm start"
                value={command}
                onChange={(e) => setCommand(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && !e.nativeEvent.isComposing && void saveAndRun()}
              />
              <Button variant="primary" disabled={!command.trim()} onClick={() => void saveAndRun()}>
                Save and run
              </Button>
            </div>
          ) : (
            <div className="mt-3 flex gap-2">
              <Button variant="primary" disabled={running} onClick={() => void askHowToRun()}>
                <Sparkles size={14} /> Ask the AI to work it out
              </Button>
              <Button variant="ghost" onClick={() => setTyping(true)}>
                I know the command
              </Button>
            </div>
          )}
        </div>
      </div>
    )
  }

  const state = plainPage
    ? preview?.open
      ? `${preview.page} is open in the preview window.`
      : run.opened
        ? `Opened ${run.opened} in your web browser.`
        : 'The preview window is closed.'
    : run.running
      ? preview?.open
        ? 'Your app is running, and its page is open in the preview window.'
        : 'Your app is running.'
      : run.stoppedByOwner
        ? 'You stopped your app.'
        : run.exitCode === 0 || run.exitCode === null
          ? 'Your app has closed.'
        : `Your app stopped with an error (code ${run.exitCode}).`

  const canFix = !plainPage && (crashed || (run.running && outputLooksLikeError(run.output)))

  const fixButton = (fix: () => Promise<void>, title: string) => (
    <Tooltip content={running ? 'Wait for the current work to finish' : title}>
      <span>
        <Button size="sm" variant="primary" disabled={running} onClick={() => void fix()}>
          <Wrench size={13} /> Fix this
        </Button>
      </span>
    </Tooltip>
  )

  return (
    <div className="mx-auto mb-4 w-full max-w-3xl px-6">
      <div role="region" aria-label="Your app" className="overflow-hidden rounded-xl border border-border bg-panel">
        <div className={cn('flex gap-2 px-3 py-2', hidden ? 'items-center' : 'items-start border-b border-border')}>
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
            {/* The buttons go below it, together, where they don't fit beside it. */}
            <span className="min-w-52 flex-1 text-[13px] break-words">
              <span className={cn('mr-2 inline-block size-2 rounded-full', run.running || preview?.open ? 'bg-ok' : run.exitCode && !run.stoppedByOwner ? 'bg-danger' : 'bg-faint')} />
              {state}
            </span>
            {!hidden && (
              <div className="flex flex-wrap items-center gap-2">
                {canFix && fixButton(fixRun, 'Ask the AI to find and fix what went wrong')}
                {run.running && run.url && (
                  <Button size="sm" title="Show your app's page in a window of its own" onClick={() => void openPreview()}>
                    <Eye size={13} /> Preview
                  </Button>
                )}
                {(preview?.open || pointing) && (
                  <Button
                    size="sm"
                    title={pointing ? 'Stop waiting for your click' : 'Click a part of your page in the preview, then type what I should do with it'}
                    onClick={() => void togglePoint(projectPath!, POINTED_LIMITS.items)}
                  >
                    {pointing ? <X size={13} /> : <MousePointerClick size={13} />} {pointing ? 'Cancel' : 'Point'}
                  </Button>
                )}
                {plainPage && preview && (
                  <Button size="sm" onClick={() => void openInBrowser()}>
                    <ExternalLink size={13} /> Open in browser
                  </Button>
                )}
                {run.url && (
                  <Button size="sm" onClick={() => void invoke('shell:openUrl', run.url!).catch((e) => toast.error(errorMessage(e)))}>
                    <ExternalLink size={13} /> Open in browser
                  </Button>
                )}
                {run.running && (
                  <Button size="sm" variant="danger" onClick={() => void stopRun()}>
                    <Square size={11} fill="currentColor" /> Stop app
                  </Button>
                )}
              </div>
            )}
          </div>
          {/* One button for both, so it keeps the focus. */}
          <IconButton label={hidden ? 'Show' : 'Hide'} className={hidden ? 'w-auto px-2.5 text-[13px]' : undefined} onClick={() => setHidden(!hidden)}>
            {hidden ? 'Show' : <X size={14} />}
          </IconButton>
        </div>
        {!hidden && (
          <>
            {pointing && (
              <p role="status" className="border-b border-border px-3 py-2.5 text-[13px]">
                Click a part of your page in the preview window. I'll add it to your message. Press Esc to cancel.
              </p>
            )}
            {preview?.instead && <p className="border-b border-border px-3 py-2.5 text-[13px]">{preview.instead}</p>}
            {/* One "Fix this": the one above sends the page's problems, too. */}
            {pageHasProblems(preview) && <PageProblems preview={preview} fix={!canFix && fixButton(fixPage, 'Ask the AI to find and fix these problems')} />}
            {!plainPage && (
              <pre ref={outRef} className="max-h-40 min-h-12 overflow-auto bg-code px-3 py-2 font-mono text-[11.5px] whitespace-pre-wrap text-muted">
                {run.output || 'Starting…'}
              </pre>
            )}
            <div className="flex items-center justify-between border-t border-border px-3 py-1.5">
              <button className="flex items-center gap-1 text-[12px] text-faint hover:text-text" onClick={() => setDetails(!details)}>
                <ChevronDown size={13} className={cn('transition-transform', !details && '-rotate-90')} /> Show details
              </button>
              {details && (
                <button
                  className="text-[12px] text-faint hover:text-text"
                  onClick={() => void setRunCommand(null)}
                  title="Forget the saved command and work it out again next time"
                >
                  Reset how to run
                </button>
              )}
            </div>
            {details && (
              <p className="px-3 pb-2 font-mono text-[11.5px] text-muted">
                {run.source === 'saved' ? 'Saved command' : 'Detected command'}: {run.command}
              </p>
            )}
          </>
        )}
      </div>
    </div>
  )
}
