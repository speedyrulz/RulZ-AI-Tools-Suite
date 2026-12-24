import { LoaderCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { runningTask } from '../lib/projectState'
import { countSteps, elapsedText, everySecond, stepsText, taskClocks } from '../lib/taskProgress'
import { useLink } from '../stores/link'
import { useWorkspace } from '../stores/workspace'

/**
 * The line under the chat while a task runs: what the agent does, for how long, and its steps ("Editing files · 4:12 ·
 * 12 steps"). `text` is left out while the thoughts streaming above say it already.
 */
export function RunningLine({ text, waiting }: { text?: string; waiting: boolean }) {
  return (
    <div className="flex items-center gap-2.5 pl-7 text-[14px] text-muted">
      {text !== undefined && (waiting ? <span className="size-2 shrink-0 rounded-full bg-warn" /> : <LoaderCircle size={16} className="shrink-0 animate-spin text-accent" />)}
      <span className="min-w-0">
        {text}
        <Progress after={!!text} />
      </span>
    </div>
  )
}

/** Time and steps, on their own: only this is drawn again each second, never the conversation. */
function Progress({ after }: { after: boolean }) {
  const computerId = useLink((s) => s.currentId)
  const startedAt = useWorkspace((s) => runningTask(s.tasks)?.startedAt)
  const count = useWorkspace((s) => {
    const task = runningTask(s.tasks)
    return task ? countSteps(task) : 0
  })
  const [, tick] = useState(0)
  // By this phone's clock; null when it can't be told.
  const start = startedAt === undefined ? null : taskClocks.startOf(computerId ?? undefined, startedAt)
  useEffect(() => (start === null ? undefined : everySecond(document, start, () => tick((n) => n + 1))), [start])

  return <ProgressText time={start === null ? '' : elapsedText(Date.now() - start)} steps={stepsText(count)} after={after} />
}

/** " · 4:12 · 12 steps"; `after`: something stands before it. */
export function ProgressText({ time, steps, after }: { time: string; steps: string; after: boolean }) {
  return (
    <>
      {/* A screen reader would read the clock again and again. */}
      {time && (
        <span aria-hidden className="tabular-nums">
          {after && ' · '}
          {time}
        </span>
      )}
      {steps && `${after || time ? ' · ' : ''}${steps}`}
    </>
  )
}
