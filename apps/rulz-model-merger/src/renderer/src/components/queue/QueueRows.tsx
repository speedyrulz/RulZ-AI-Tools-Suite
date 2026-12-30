import { runningPercent } from '../../lib/format'
import { AlertTriangle, ArrowDown, ArrowUp, RotateCcw, Trash2 } from 'lucide-react'
import { queueEntryIsBusy, type QueueEntry } from '@shared/queue'
import { QUEUE_KIND_LABEL, QUEUE_STATUS, canRetry, queueEntrySummary, queuePosition } from '../../lib/queue'
import { useCombine } from '../../stores/combine'
import { useExtract } from '../../stores/extract'
import { useGrid } from '../../stores/grid'
import { useLoraMerge } from '../../stores/loraMerge'
import { useMerge } from '../../stores/merge'
import { useQuant } from '../../stores/quant'
import { useQueue } from '../../stores/queue'
import { Badge, Button, CancelButton, StatusChip, Tooltip } from '../ui'

/** Share 0..1 of the job a running entry started, from the page stores that follow every job (a number, so the selector is stable). */
function useEntryFraction(e: QueueEntry): number | null {
  const id = e.status === 'running' ? e.jobId : null
  const merge = useMerge((s) => {
    const p = e.kind === 'merge' && id ? s.jobs.find((j) => j.id === id)?.progress : null
    return p && p.max > 0 ? p.value / p.max : null
  })
  const lora = useLoraMerge((s) => {
    const p = e.kind === 'loraMerge' && id ? s.jobs.find((j) => j.id === id)?.progress : null
    return p && p.total > 0 ? p.done / p.total : null
  })
  const extract = useExtract((s) => {
    const p = e.kind === 'extract' && id ? s.jobs.find((j) => j.id === id)?.progress : null
    return p && p.total > 0 ? p.done / p.total : null
  })
  const combine = useCombine((s) => {
    const p = e.kind === 'combine' && id ? s.jobs.find((j) => j.id === id)?.progress : null
    return p && p.total > 0 ? p.done / p.total : null
  })
  const quant = useQuant((s) => {
    const p = (e.kind === 'quantize' || e.kind === 'quantMix') && id ? s.jobs.find((j) => j.id === id)?.progress : null
    return p && p.total > 0 ? p.done / p.total : null
  })
  const grid = useGrid((s) => {
    const g = e.kind === 'grid' && id ? s.grids.find((j) => j.id === id) : null
    return g && g.cells.length > 0 ? g.cells.filter((c) => c.status === 'done' || c.status === 'error').length / g.cells.length : null
  })
  const f = merge ?? lora ?? extract ?? combine ?? quant ?? grid
  return f === null ? null : Math.min(1, Math.max(0, f))
}

function Progress({ fraction }: { fraction: number }) {
  const pct = runningPercent(fraction)
  return (
    <div className="flex items-center gap-2" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label="Progress of the job">
      <div className="h-1.5 w-40 overflow-hidden rounded-full bg-subtle">
        <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs text-muted tabular-nums">{pct}%</span>
    </div>
  )
}

export function QueueRow({ entry, entries }: { entry: QueueEntry; entries: QueueEntry[] }) {
  const st = QUEUE_STATUS[entry.status]
  const fraction = useEntryFraction(entry)
  const remove = useQueue((s) => s.remove)
  const move = useQueue((s) => s.move)
  const retry = useQueue((s) => s.retry)
  const cancelCurrent = useQueue((s) => s.cancelCurrent)
  const locked = useQueue((s) => s.state?.locked ?? null)
  const position = queuePosition(entries, entry.id)
  const summary = queueEntrySummary(entry)
  const waiting = entry.status === 'waiting'
  const busy = queueEntryIsBusy(entry.status)
  const waitingIds = entries.filter((e) => e.status === 'waiting').map((e) => e.id)
  const first = waitingIds[0] === entry.id
  const last = waitingIds[waitingIds.length - 1] === entry.id

  return (
    <li data-row={entry.id} className="flex items-start gap-4 border-b border-border py-3 last:border-b-0">
      <span className="mt-0.5 w-6 shrink-0 text-right text-[13px] text-muted tabular-nums">
        <span className="sr-only">{position ? 'Position ' : 'Ended'}</span>
        {position ?? ''}
      </span>
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <Badge>{QUEUE_KIND_LABEL[entry.kind]}</Badge>
          <span className="text-[14px] font-medium break-all">{entry.title}</span>
        </div>
        {summary && <p className="text-[13px] text-muted">{summary}</p>}
        <div className="flex flex-wrap items-center gap-3">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          {fraction !== null && <Progress fraction={fraction} />}
        </div>
        {entry.note && (
          <p className="flex items-start gap-1.5 text-[13px] text-warn-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {entry.note}
          </p>
        )}
        {entry.error && <p className="text-[13px] break-words text-danger-text">{entry.error}</p>}
      </div>
      <div className="flex shrink-0 items-center gap-2">
        {busy && <CancelButton onCancel={() => cancelCurrent()} />}
        {waiting && (
          <>
            <Tooltip content="Move up">
              <Button size="sm" data-act="up" aria-label={`Move ${entry.title} up`} disabled={first || !!locked} onClick={() => void move(entry.id, -1)}>
                <ArrowUp size={14} />
              </Button>
            </Tooltip>
            <Tooltip content="Move down">
              <Button size="sm" data-act="down" aria-label={`Move ${entry.title} down`} disabled={last || !!locked} onClick={() => void move(entry.id, 1)}>
                <ArrowDown size={14} />
              </Button>
            </Tooltip>
          </>
        )}
        {canRetry(entry) && (
          <Button size="sm" data-act="retry" aria-label={`${entry.status === 'done' ? 'Run again' : 'Try again'}, ${entry.title}`} disabled={!!locked} onClick={() => void retry(entry.id)}>
            <RotateCcw size={14} />
            {entry.status === 'done' ? 'Run again' : 'Try again'}
          </Button>
        )}
        {!busy && (
          <Button size="sm" data-act="remove" aria-label={`Remove ${entry.title}`} disabled={!!locked} onClick={() => void remove(entry.id)}>
            <Trash2 size={14} />
            Remove
          </Button>
        )}
      </div>
    </li>
  )
}
