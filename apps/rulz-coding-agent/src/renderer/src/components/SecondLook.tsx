// "Second look" in the conversation: the button under the latest finished task, the status line while the model reads,
// and the report. An unfinished review never reads like "all fine".
import { ChevronRight, CircleCheck, LoaderCircle, RotateCw, ScanEye, Square, TriangleAlert, Wrench } from 'lucide-react'
import { useState } from 'react'
import { UNLISTED, whyNotFixReview, whyNotReview } from '@shared/history'
import type { LeftOut, ReviewReport } from '@shared/types'
import { cn } from '../lib/format'
import { useApp } from '../stores/app'
import { useQueue } from '../stores/queue'
import { REVIEW_WAIT, useBusy, useWorkspace } from '../stores/workspace'
import { Markdown } from './Markdown'
import { Badge, Button, Tooltip } from './ui'

const LOOK_HINT = 'I read what I changed once more, with fresh eyes. It takes a while and changes nothing.'
const LOOKING = <ScanEye size={13} />

const LEFT_OUT_WHY: Record<LeftOut['why'], string> = {
  binary: 'not a text file',
  sensitive: "may hold passwords or keys, so I didn't send it to the model",
  'lines hidden': 'has a line that may hold a password or key, which I kept from the model',
  'too big': 'too big, so not read in full',
  'no room': "didn't fit, so not read in full",
  unreadable: "couldn't be read"
}
/** More names than this are only counted. */
const MAX_NAMES = 100

/** The model's closing count line is for the app, not for the owner. */
const withoutCount = (text: string): string =>
  text
    .split(/\r?\n/)
    .filter((l) => !/^[\s>*_`#-]*FINDINGS\s*:/i.test(l))
    .join('\n')
    .trim()

/** Why a review can't be started right now although the task is suited for one (null: it can). */
function useNotNow(): string | null {
  const connected = useApp((s) => s.connection.status === 'connected')
  const queueRunning = useQueue((s) => s.queue?.state === 'running')
  const running = useWorkspace((s) => s.running)
  const reviewing = useWorkspace((s) => !!s.reviewing)
  if (reviewing) return REVIEW_WAIT
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  if (queueRunning) return 'The queue is running: wait for it to finish, or pause it first.'
  if (!connected) return "I'm not connected to RulZ LLM Suite."
  return null
}

/** Under the conversation: the button for the latest task that has no report yet, or the status line with its Stop. */
export function SecondLookBar() {
  const reviewing = useWorkspace((s) => s.reviewing)
  const stopReview = useWorkspace((s) => s.stopReview)
  const secondLook = useWorkspace((s) => s.secondLook)
  const taskId = useWorkspace((s) => {
    const task = s.tasks.at(-1)
    return task && !s.running && !task.review && !whyNotReview(s.tasks, task.id, false) ? task.id : null
  })
  const notNow = useNotNow()

  if (reviewing) {
    return (
      <div className="flex flex-wrap items-center gap-2.5 pl-9 text-[13px] text-muted" role="status">
        <LoaderCircle size={15} className="shrink-0 animate-spin text-accent" />
        {reviewing.text}
        <Button size="sm" aria-label="Stop the second look" onClick={stopReview}>
          <Square size={11} fill="currentColor" /> Stop
        </Button>
      </div>
    )
  }
  if (!taskId) return null
  return (
    <div className="flex justify-center">
      <Tooltip content={notNow ?? LOOK_HINT}>
        <span>
          <Button size="sm" disabled={!!notNow} onClick={() => void secondLook(taskId)}>
            {LOOKING} Second look
          </Button>
        </span>
      </Tooltip>
    </div>
  )
}

function Status({ report }: { report: ReviewReport }) {
  if (report.status === 'incomplete') {
    return (
      <Badge tone="warn">
        <TriangleAlert size={12} /> Not finished
      </Badge>
    )
  }
  const part = report.leftOut.length > 0 || !!report.unlisted
  return report.findings ? (
    <Badge tone="warn">
      <TriangleAlert size={12} /> {report.findings === 1 ? '1 possible problem' : `${report.findings} possible problems`}
    </Badge>
  ) : (
    // Green only when everything was looked at.
    <Badge tone={part ? 'neutral' : 'ok'}>
      <CircleCheck size={12} /> {part ? 'Nothing found in what I read' : 'Nothing found'}
    </Badge>
  )
}

/** The report of the task `taskId`, in the place of its notice. */
export function ReviewCard({ taskId, report }: { taskId: string; report: ReviewReport }) {
  const busy = useBusy()
  const secondLook = useWorkspace((s) => s.secondLook)
  const fixReview = useWorkspace((s) => s.fixReview)
  const canFix = useWorkspace((s) => !whyNotFixReview(s.tasks, taskId, false))
  const canLook = useWorkspace((s) => !whyNotReview(s.tasks, taskId, false))
  const notNow = useNotNow()
  const [shown, setShown] = useState(false)
  const body = withoutCount(report.text)
  const incomplete = report.status === 'incomplete'
  // What an unfinished review wrote is shown only when it names problems, or on request: it can sound like all is well.
  const fold = incomplete && !report.findings && !!body

  return (
    <div className={cn('rounded-xl border bg-panel px-4 py-3 text-[13px]', incomplete || report.findings ? 'border-warn/40' : 'border-border')} data-testid="second-look">
      <div className="flex flex-wrap items-center gap-2">
        <ScanEye size={15} className="shrink-0 text-muted" />
        <span className="font-semibold">Second look</span>
        <Status report={report} />
      </div>
      <p className="mt-2 text-muted">
        {incomplete
          ? `${report.why ?? 'The review is not complete.'} So I can't say whether the work is right.`
          : report.findings
            ? "I found these by reading the code. I didn't run the app, so a finding may be wrong."
            : `I found nothing wrong ${report.leftOut.length || report.unlisted ? 'in what I could read of the code' : 'by reading the code'}. I didn't run the app.`}
      </p>
      {fold && (
        <button type="button" className="mt-1.5 flex items-center gap-1 text-[12px] text-muted hover:text-text" aria-expanded={shown} onClick={() => setShown(!shown)}>
          <ChevronRight size={12} className={cn('shrink-0 transition-transform', shown && 'rotate-90')} />
          Show what the model wrote (not a finished review)
        </button>
      )}
      {body && (!fold || shown) && <Markdown text={body} className="mt-2 max-h-96 overflow-y-auto text-[13px]" />}
      {report.leftOut.length > 0 && (
        <div className="mt-2 border-t border-border pt-2">
          <div className="text-muted">Not looked at, or only in part:</div>
          <ul className="mt-1 max-h-32 overflow-y-auto text-[12px]">
            {report.leftOut.slice(0, MAX_NAMES).map((f, i) => (
              <li key={i} className="break-all">
                <span className="font-mono">{f.path}</span>
                <span className="text-faint">: {LEFT_OUT_WHY[f.why]}</span>
              </li>
            ))}
            {report.leftOut.length > MAX_NAMES && <li className="text-faint">and {report.leftOut.length - MAX_NAMES} more</li>}
          </ul>
        </div>
      )}
      {report.unlisted && <p className="mt-2 border-t border-border pt-2 text-muted">{UNLISTED}</p>}
      {(canFix || canLook) && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          {canFix && (
            <Tooltip content={busy ? (notNow ?? REVIEW_WAIT) : 'Ask me to fix what this second look found'}>
              <span>
                <Button size="sm" disabled={busy} onClick={() => void fixReview(taskId)}>
                  <Wrench size={13} /> Fix these
                </Button>
              </span>
            </Tooltip>
          )}
          {canLook && (
            <Tooltip content={notNow ?? LOOK_HINT}>
              <span>
                <Button size="sm" variant="ghost" disabled={!!notNow} onClick={() => void secondLook(taskId)}>
                  <RotateCw size={13} /> Look again
                </Button>
              </span>
            </Tooltip>
          )}
        </div>
      )}
    </div>
  )
}
