// The task queue above the message box: the requests lined up for the open project, their status, and Start / Pause / Stop.
import { Ban, Check, ChevronDown, ChevronUp, CircleAlert, Clock, CornerDownRight, ListOrdered, LoaderCircle, MousePointerClick, Pause, Play, Square, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { CLOUD_NOTE, cloudText, RENTAL_NOTE } from '@shared/modes'
import type { QueueItem } from '@shared/types'
import { SHOW_ALL_EVENT } from '../lib/conversation'
import { whenFocusIsLost } from '../lib/focus'
import { cn } from '../lib/format'
import { activeModelId, useApp } from '../stores/app'
import { queueFinished, queueWaiting, useQueue } from '../stores/queue'
import { FOCUS_EVENT } from '../stores/pointed'
import { REVIEW_WAIT, useWorkspace } from '../stores/workspace'
import { modelLabel, rentalText } from './common'
import { Badge, Button, IconButton, Tooltip } from './ui'

/** `tone` colours the icon, `words` the same state written out (the text tokens keep 4.5:1 in the light theme). */
const STATUS: Record<QueueItem['status'], { label: string; icon: typeof Clock; tone: string; words?: string }> = {
  waiting: { label: 'Waiting', icon: Clock, tone: 'text-faint' },
  'paused-here': { label: 'Paused here: runs again on Start', icon: Pause, tone: 'text-warn', words: 'text-warn-text' },
  running: { label: 'Running now', icon: LoaderCircle, tone: 'text-accent-text' },
  done: { label: 'Done', icon: Check, tone: 'text-ok', words: 'text-ok-text' },
  stopped: { label: 'Stopped', icon: Ban, tone: 'text-muted' },
  failed: { label: 'Failed', icon: CircleAlert, tone: 'text-danger', words: 'text-danger-text' }
}

/** Once the list has been drawn again: the focus to the first of these that can be pressed. */
function focusLater(...selectors: string[]): void {
  whenFocusIsLost(() => {
    for (const s of selectors) {
      const el = document.querySelector<HTMLElement>(s)
      if (el) return el.focus()
    }
  })
}

/** Scrolls the conversation to the request a queued item started, and shows its task in the side panel. */
function showTask(taskId: string): void {
  useWorkspace.getState().selectTask(taskId)
  // A long conversation shows only its newest part until it is scrolled up: the rest is added first.
  window.dispatchEvent(new Event(SHOW_ALL_EVENT))
  document.querySelector(`[data-task-request="${CSS.escape(taskId)}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
}

export function QueuePanel() {
  const queue = useQueue((s) => s.queue)
  const projectPath = useWorkspace((s) => s.project?.path)
  const load = useQueue((s) => s.load)
  const { remove, move, start, pause, stop, clearDone } = useQueue.getState()
  const running = useWorkspace((s) => s.running)
  const reviewing = useWorkspace((s) => !!s.reviewing)
  const modelId = useApp((s) => activeModelId(s.settings, s.connection))
  const rental = useApp((s) => s.connection.models.find((m) => m.id === modelId)?.rental)
  const cloud = useApp((s) => s.connection.models.find((m) => m.id === modelId)?.cloud)
  /** Asking for the yes to run the queue on a model off this computer (asked every time, never remembered). */
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (projectPath && !queue) void load(projectPath)
  }, [projectPath, queue, load])
  useEffect(() => setAsking(false), [modelId])

  if (!queue || !queue.items.length) return null
  const items = queue.items
  const waiting = items.filter(queueWaiting).length
  const done = items.filter((i) => i.status === 'done').length
  const isRunning = queue.state === 'running'
  const offMachine = !!(rental || cloud)

  // The arrow that was pressed, or the other one when the row has reached the end of the list.
  const moveRow = async (id: string, delta: number): Promise<void> => {
    await move(id, delta)
    const arrow = (d: number): string => `[data-queue-move="${id}:${d}"]:not(:disabled)`
    focusLater(arrow(delta), arrow(-delta))
  }
  const removeRow = async (id: string, at: number): Promise<void> => {
    await remove(id)
    const rest = useQueue.getState().queue?.items.filter(queueWaiting) ?? []
    if (rest.some((r) => r.id === id)) return
    // The store holds new objects after the change, so the rows are matched by id.
    const near = rest.find((r) => items.findIndex((x) => x.id === r.id) > at) ?? rest.at(-1)
    if (near) focusLater(`[data-queue-remove="${near.id}"]`)
    else whenFocusIsLost(() => window.dispatchEvent(new Event(FOCUS_EVENT)))
  }

  const doStart = async (yes: boolean): Promise<void> => {
    setBusy(true)
    try {
      if (await start(yes)) setAsking(false)
    } finally {
      setBusy(false)
    }
  }

  const summary = isRunning
    ? queue.pausing
      ? 'Pausing after this task'
      : `Running · ${done} of ${items.length} done`
    : queue.state === 'paused'
      ? 'Paused'
      : waiting
        ? `${waiting} waiting`
        : 'Finished'

  return (
    <section aria-label="Queue" className="mb-2 rounded-xl border border-border bg-panel-2">
      <div className="flex items-center gap-2 px-3 py-1.5">
        <ListOrdered size={15} className="shrink-0 text-muted" />
        <span className="text-[13px] font-medium">Queue</span>
        <span className="min-w-0 flex-1 truncate text-[12px] text-faint" data-testid="queue-summary">
          {summary}
        </span>
        {items.some(queueFinished) && !isRunning && (
          <Button size="sm" variant="ghost" onClick={() => void clearDone()}>
            Clear finished
          </Button>
        )}
        {isRunning ? (
          <>
            {!queue.pausing && (
              <Tooltip content="Pause once the running task has finished">
                <Button size="sm" onClick={() => void pause()}>
                  <Pause size={13} /> Pause
                </Button>
              </Tooltip>
            )}
            <Tooltip content="Stop the running task now and pause the queue">
              <Button size="sm" variant="danger" onClick={() => void stop()}>
                <Square size={12} fill="currentColor" /> Stop queue
              </Button>
            </Tooltip>
          </>
        ) : (
          waiting > 0 && (
            <Tooltip content={reviewing ? REVIEW_WAIT : running ? 'A task is running: start the queue once it has finished' : 'Run the waiting requests one after another'}>
              <span>
                <Button size="sm" variant="primary" disabled={busy || running || reviewing} onClick={() => (offMachine ? setAsking(true) : void doStart(false))}>
                  <Play size={13} /> {queue.state === 'paused' ? 'Start again' : 'Start queue'}
                </Button>
              </span>
            </Tooltip>
          )
        )}
      </div>
      {queue.state === 'paused' && queue.pausedWhy && (
        <div className="flex items-start gap-1.5 border-t border-border px-3 py-1.5 text-[12.5px] text-warn-text" role="status">
          <Pause size={13} className="mt-0.5 shrink-0 text-warn" />
          <span>Paused: {queue.pausedWhy}</span>
        </div>
      )}
      {asking && !isRunning && (
        <div className="space-y-2 border-t border-warn/40 bg-warn/10 px-3 py-2 text-[13px]">
          <div>
            {cloud ? (
              <>
                <Badge tone="warn">{cloudText({ cloud })}</Badge> {modelLabel(modelId)}: {CLOUD_NOTE} The queue sends every waiting request there, one after another.
              </>
            ) : (
              <>
                <Badge tone="warn">{rentalText({ rental })}</Badge> {modelLabel(modelId)}: {RENTAL_NOTE} The queue sends every waiting request there, one after another.
              </>
            )}
          </div>
          <div className="flex justify-end gap-2">
            <Button size="sm" onClick={() => setAsking(false)}>
              Cancel
            </Button>
            <Button size="sm" variant="primary" disabled={busy} onClick={() => void doStart(true)}>
              {cloud ? 'Yes, run the queue on OpenRouter' : 'Yes, run the queue on the rented computer'}
            </Button>
          </div>
        </div>
      )}
      <ol className="max-h-[min(13rem,24vh)] overflow-y-auto border-t border-border py-1">
        {items.map((item, i) => {
          const st = STATUS[item.status]
          const Icon = st.icon
          const movable = queueWaiting(item)
          const firstWaiting = movable && !items.slice(0, i).some(queueWaiting)
          const lastWaiting = movable && !items.slice(i + 1).some(queueWaiting)
          return (
            <li key={item.id} className="group flex items-center gap-2 px-3 py-0.5 text-[13px]" aria-label={`${st.label}: ${item.text}`}>
              <Tooltip content={st.label}>
                <span className={cn('shrink-0', st.tone)}>
                  <Icon size={14} className={item.status === 'running' ? 'animate-spin' : undefined} />
                </span>
              </Tooltip>
              <span className="min-w-0 flex-1">
                <span className={cn('block truncate', queueFinished(item) && 'text-muted')} title={item.text}>
                  {item.text}
                </span>
                {/* A waiting request needs no words; anything else says what became of it, and why. */}
                {item.status !== 'waiting' && (
                  <span className={cn('block text-[11.5px] break-words', st.words ?? st.tone)} data-testid="queue-status">
                    {st.label}
                    {item.note ? `. ${item.note}` : ''}
                  </span>
                )}
              </span>
              {!!item.pointed?.length && (
                <span className="flex max-w-[45%] min-w-0 items-center gap-1 text-[12px] text-faint" title={item.pointed.map((p) => p.label).join(', ')}>
                  <MousePointerClick size={13} className="shrink-0" aria-hidden />
                  <span className="truncate">{item.pointed.map((p) => p.label).join(', ')}</span>
                </span>
              )}
              {item.taskId && (
                <IconButton label="Show this task in the conversation" onClick={() => showTask(item.taskId!)}>
                  <CornerDownRight size={14} />
                </IconButton>
              )}
              {movable && (
                <span className="flex items-center opacity-60 group-hover:opacity-100 focus-within:opacity-100">
                  <IconButton label="Move up" data-queue-move={`${item.id}:-1`} disabled={firstWaiting} onClick={() => void moveRow(item.id, -1)}>
                    <ChevronUp size={14} />
                  </IconButton>
                  <IconButton label="Move down" data-queue-move={`${item.id}:1`} disabled={lastWaiting} onClick={() => void moveRow(item.id, 1)}>
                    <ChevronDown size={14} />
                  </IconButton>
                  <IconButton label="Remove from the queue" data-queue-remove={item.id} onClick={() => void removeRow(item.id, i)}>
                    <Trash2 size={14} />
                  </IconButton>
                </span>
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}
