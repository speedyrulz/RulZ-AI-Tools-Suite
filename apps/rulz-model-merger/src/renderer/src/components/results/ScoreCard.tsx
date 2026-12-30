import { Gauge, Loader2, RefreshCw } from 'lucide-react'
import { gridPageCount, type GridJob } from '@shared/grid'
import { sameReference } from '@shared/scores'
import { referenceCardsText } from '../../lib/twoGpu'
import { PURE_A_NOTE, SCORE_HELP, choiceReference, jobText, lpipsAbsentText, referenceOptions, scoreAction, serverNote, NO_REFERENCE } from '../../lib/scores'
import { unscoredText } from '../../lib/finish'
import { gridIsActive } from '../../lib/grid'
import { useApp } from '../../stores/app'
import { useGrid } from '../../stores/grid'
import { useLikeness } from '../../stores/likeness'
import { useScores } from '../../stores/scores'
import { Button, CancelButton, Card, Field, SELECT_CLASS, StatusChip } from '../ui'
import { LpipsInstall } from './LpipsInstall'
import { useShownEntry } from './ScoreLine'

/** "Compare with": pick a reference, score the images, see the progress. The numbers appear under the cells. */
export function ScoreCard({ job }: { job: GridJob }) {
  const scores = useScores((s) => s.byGrid[job.id])
  const choice = useScores((s) => s.chosen[job.id] ?? NO_REFERENCE)
  const run = useScores((s) => s.job)
  const calling = useScores((s) => s.calling)
  const choose = useScores((s) => s.choose)
  const start = useScores((s) => s.start)
  const cancel = useScores((s) => s.cancel)
  const sweepRunning = useGrid((s) => s.grids.some((g) => gridIsActive(g.status)))
  const likenessRunning = useLikeness((s) => s.job?.status === 'running' && s.job.kind === 'score')
  const status = useApp((s) => s.status)
  const connected = !!status?.reachable && (status.own || status.sharedQueueAccepted)
  const { entry } = useShownEntry(job)

  const options = referenceOptions(job)
  const ref = choiceReference(job, choice)
  const running = run && run.status === 'running' ? run : null
  const mine = run && run.gridId === job.id ? run : null
  const action = ref ? scoreAction({ job, reference: ref, scores, hasEntry: !!entry, busy: !!running || calling, sweepRunning, connected, likenessRunning }) : null
  const absent = lpipsAbsentText(entry?.lpipsAbsent ?? null)
  const unscored = unscoredText(job, entry)
  const note = serverNote(job, entry?.pureA, scores?.sweepServerVersion)

  return (
    <Card title="Compare with" description="Score every cell against one image, to see where a change starts.">
      <div className="flex flex-wrap items-end gap-4">
        <div className="min-w-[260px] flex-1">
          <Field label="Reference">
            <select aria-label="Compare with" className={SELECT_CLASS} value={ref ? choice : NO_REFERENCE} onChange={(e) => choose(job.id, e.target.value)}>
              {options.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </Field>
        </div>
        {ref && action && !running && (
          <div className="flex flex-wrap items-center gap-2 pb-0.5">
            <Button size="md" disabled={action.disabled !== null || calling} title={action.disabled ?? undefined} onClick={() => void start(job.id, ref, false)}>
              {calling ? <Loader2 size={14} className="animate-spin" /> : <Gauge size={14} />}
              {action.label}
            </Button>
            {action.canRerender && (
              <Button size="md" disabled={action.rerenderDisabled !== null || calling} title={action.rerenderDisabled ?? 'Render Model A alone again, then score'} onClick={() => void start(job.id, ref, true)}>
                <RefreshCw size={14} />
                Render again
              </Button>
            )}
          </div>
        )}
      </div>

      {ref && action && !running && action.disabled && <p className="mt-3 text-xs text-muted">{action.disabled}</p>}
      {ref && action && !running && !action.disabled && action.rerenderDisabled && <p className="mt-3 text-xs text-muted">Render again is off: {action.rerenderDisabled}</p>}
      {ref?.kind === 'pureA' && <p className="mt-3 text-xs text-muted">{PURE_A_NOTE}</p>}
      {ref && action && !running && action.note && <p className="mt-3 text-xs text-muted">{action.note}</p>}

      {running && (
        <div className="mt-4 space-y-2" aria-live="polite">
          <div className="flex flex-wrap items-center gap-3">
            <StatusChip tone="warn" label={jobText(running)} busy />
            {running.gridId === job.id && <CancelButton onCancel={() => cancel(job.id)} />}
          </div>
          <div className="h-1.5 w-full max-w-md overflow-hidden rounded-full bg-track" role="progressbar" aria-label="Progress" aria-valuemin={0} aria-valuemax={running.total} aria-valuenow={running.done}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${running.total > 0 ? Math.round((running.done / running.total) * 100) : 0}%` }} />
          </div>
          {running.gridId !== job.id && <p className="text-xs text-muted">Scores are being made for another grid.</p>}
        </div>
      )}

      {!running && mine && mine.status === 'error' && sameReference(mine.reference, ref) && (
        <p className="mt-3 flex items-start gap-1.5 text-[13px] break-words text-danger-text">
          <StatusChip tone="danger" label="Failed" />
          <span>{mine.error}</span>
        </p>
      )}
      {!running && mine && mine.status === 'cancelled' && sameReference(mine.reference, ref) && (
        <p className="mt-3">
          <StatusChip tone="idle" label="Cancelled. Scores saved before are kept." />
        </p>
      )}

      {entry && (
        <div className="mt-3 space-y-1 text-xs text-muted">
          <p>{SCORE_HELP}</p>
          {unscored && <p>{unscored}</p>}
          {absent && <p>{absent}</p>}
          {(entry.lpipsAbsent?.code === 'notInstalled' || entry.lpipsAbsent?.code === 'noWeights') && <LpipsInstall />}
          {note && <p>{note}</p>}
          {entry.notes.length > 0 && <p className="break-words">{entry.notes.join(' ')}</p>}
          {ref?.kind === 'pureA' && <p>Model A alone: {gridPageCount(job.request)} {gridPageCount(job.request) === 1 ? 'image' : 'images'}, one per page.</p>}
          {ref?.kind === 'pureA' && referenceCardsText(entry.pureA ?? scores?.pureA) && <p>{referenceCardsText(entry.pureA ?? scores?.pureA)}</p>}
        </div>
      )}
    </Card>
  )
}
