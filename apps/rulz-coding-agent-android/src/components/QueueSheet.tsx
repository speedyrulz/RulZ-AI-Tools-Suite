// The computer's task queue on the phone: a bar above the message box, and a sheet with the list and Start / Pause / Stop.
import { Ban, Check, ChevronDown, ChevronUp, CircleAlert, Clock, CornerDownRight, ListOrdered, LoaderCircle, Pause, Play, Square, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { QueueItem } from '@shared/types'
import { cn } from '../lib/format'
import { QUEUE_STATUS_LABEL, queueControls, queueFinished, queueOffMachineWarning, queueSummary, queueWaiting } from '../lib/queueLogic'
import { activeModelId, useApp } from '../stores/app'
import { useQueueSupported } from '../stores/computerVersion'
import { useLink } from '../stores/link'
import { useQueue } from '../stores/queue'
import { useUi } from '../stores/ui'
import { useWorkspace } from '../stores/workspace'
import { Button, IconButton, Sheet } from './ui'

const ICON: Record<QueueItem['status'], { icon: typeof Clock; tone: string }> = {
  waiting: { icon: Clock, tone: 'text-faint' },
  'paused-here': { icon: Pause, tone: 'text-warn-text' },
  running: { icon: LoaderCircle, tone: 'text-accent-text' },
  done: { icon: Check, tone: 'text-ok' },
  stopped: { icon: Ban, tone: 'text-muted' },
  failed: { icon: CircleAlert, tone: 'text-danger-text' }
}

/** Keeps the queue of the open project loaded: after opening it and after every reconnect. */
export function useQueueSync(): void {
  const supported = useQueueSupported()
  const path = useWorkspace((s) => s.project?.path)
  const connected = useLink((s) => s.state.kind === 'connected')
  const load = useQueue((s) => s.load)
  useEffect(() => {
    if (supported && connected && path) void load()
    else useQueue.setState({ queue: null })
  }, [supported, connected, path, load])
}

/** The line above the message box while the queue has requests; tapping it opens the sheet. */
export function QueueBar({ onOpen }: { onOpen: () => void }) {
  const queue = useQueue((s) => s.queue)
  if (!queue || !queue.items.length) return null
  return (
    <button
      type="button"
      onClick={onOpen}
      className={cn(
        'mb-2.5 flex w-full items-center gap-2 rounded-lg border bg-panel-2 px-3 py-2 text-left text-[13px] active:bg-hover',
        queue.state === 'paused' ? 'border-warn/40' : 'border-border'
      )}
      aria-label={`Queue: ${queueSummary(queue)}. Open the queue`}
    >
      <ListOrdered size={15} className="shrink-0 text-muted" aria-hidden />
      <span className="font-medium">Queue</span>
      <span className="min-w-0 flex-1 truncate text-faint">{queueSummary(queue)}</span>
      {queue.state === 'running' && <LoaderCircle size={14} className="shrink-0 animate-spin text-accent" aria-hidden />}
    </button>
  )
}

export function QueueSheet({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const queue = useQueue((s) => s.queue)
  const { remove, move, start, pause, stop, clearDone } = useQueue.getState()
  const taskRunning = useWorkspace((s) => s.running)
  const model = useApp((s) => s.connection.models.find((m) => m.id === activeModelId(s.settings, s.connection)))
  const warning = queueOffMachineWarning(model)
  /** The yes for a model off the computer: asked every time Start is pressed, never remembered. */
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  useEffect(() => setAsking(false), [open, warning])

  const items = queue?.items ?? []
  const controls = queue ? queueControls(queue, taskRunning) : null

  const doStart = async (yes: boolean): Promise<void> => {
    setBusy(true)
    try {
      if (await start(yes)) setAsking(false)
    } finally {
      setBusy(false)
    }
  }
  const showTask = (taskId: string): void => {
    useWorkspace.getState().selectTask(taskId)
    useUi.getState().setTab('steps')
    onOpenChange(false)
  }

  return (
    <Sheet
      open={open}
      onOpenChange={onOpenChange}
      title="Queue"
      description={queue ? queueSummary(queue) : undefined}
      footer={
        controls && (
          <>
            {controls.clear && (
              <Button variant="ghost" onClick={() => void clearDone()}>
                Clear finished
              </Button>
            )}
            {controls.pause && (
              <Button onClick={() => void pause()}>
                <Pause size={15} /> Pause
              </Button>
            )}
            {controls.stop && (
              <Button variant="danger" onClick={() => void stop()}>
                <Square size={13} fill="currentColor" /> Stop queue
              </Button>
            )}
            {controls.start && !asking && (
              <Button variant="primary" disabled={busy || controls.startDisabled} onClick={() => (warning ? setAsking(true) : void doStart(false))}>
                <Play size={15} /> {queue!.state === 'paused' ? 'Start again' : 'Start queue'}
              </Button>
            )}
          </>
        )
      }
    >
      <div className="space-y-3 px-4 pb-4">
        {!items.length && (
          <p className="text-[14px] text-muted">
            Nothing in the queue. Type a request and tap the list button beside the message box: queued requests run one after another, each waiting for you on
            approvals and questions.
          </p>
        )}
        {controls?.start && controls.startDisabled && <p className="text-[13px] text-faint">A task is running: start the queue once it has finished.</p>}
        {queue?.state === 'paused' && queue.pausedWhy && (
          <div className="flex items-start gap-2 rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-[13.5px]" role="status">
            <Pause size={15} className="mt-0.5 shrink-0 text-warn-text" aria-hidden />
            <span>Paused: {queue.pausedWhy}</span>
          </div>
        )}
        {asking && warning && (
          <div className="space-y-2.5 rounded-lg border border-warn/40 bg-warn/10 px-3 py-2.5 text-[13.5px]">
            <p>{warning}</p>
            <div className="flex flex-wrap justify-end gap-2">
              <Button size="sm" onClick={() => setAsking(false)}>
                Cancel
              </Button>
              <Button size="sm" variant="primary" disabled={busy} onClick={() => void doStart(true)}>
                {model?.cloud ? 'Yes, run it on OpenRouter' : 'Yes, run it on the rented computer'}
              </Button>
            </div>
          </div>
        )}
        {items.length > 0 && (
        <ol className="divide-y divide-border rounded-lg border border-border">
          {items.map((item, i) => {
            const { icon: Icon, tone } = ICON[item.status]
            const label = QUEUE_STATUS_LABEL[item.status]
            const movable = queueWaiting(item)
            return (
              <li key={item.id} className="flex items-center gap-1 py-1 pr-1 pl-3" aria-label={`${label}: ${item.text}`}>
                <Icon size={16} className={cn('shrink-0', tone, item.status === 'running' && 'animate-spin')} aria-hidden />
                <div className="min-w-0 flex-1 px-1.5 py-1">
                  <div className={cn('line-clamp-2 text-[14px] break-words', queueFinished(item) && 'text-muted')}>{item.text}</div>
                  <div className="text-[11.5px] text-faint">{item.note ? `${label}. ${item.note}` : label}</div>
                </div>
                {item.taskId && (
                  <IconButton className="size-10" label="Show this task’s steps" onClick={() => showTask(item.taskId!)}>
                    <CornerDownRight size={17} />
                  </IconButton>
                )}
                {movable && (
                  <>
                    <IconButton className="size-10" label="Move up" disabled={!items.slice(0, i).some(queueWaiting)} onClick={() => void move(item.id, -1)}>
                      <ChevronUp size={18} />
                    </IconButton>
                    <IconButton className="size-10" label="Move down" disabled={!items.slice(i + 1).some(queueWaiting)} onClick={() => void move(item.id, 1)}>
                      <ChevronDown size={18} />
                    </IconButton>
                    <IconButton className="size-10" label="Remove from the queue" onClick={() => void remove(item.id)}>
                      <Trash2 size={17} />
                    </IconButton>
                  </>
                )}
              </li>
            )
          })}
        </ol>
        )}
      </div>
    </Sheet>
  )
}
