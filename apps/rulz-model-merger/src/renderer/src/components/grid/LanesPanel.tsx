import { AlertTriangle } from 'lucide-react'
import type { GridJob } from '@shared/grid'
import { cellFraction } from '../../lib/grid'
import { cn, runningPercent } from '../../lib/format'
import { laneText } from '../../lib/twoGpu'

/** A sweep on two cards: what each card does and how far its running image is, and why Model A alone is missing (when it is).
 *  Nothing is drawn for a sweep on one card. */
export function LanesPanel({ job }: { job: GridJob }) {
  const lanes = job.lanes
  if (!lanes || lanes.length === 0) return null
  return (
    <div className="mb-3 space-y-2 rounded-lg border border-border bg-panel-2 p-3" aria-label="The two cards">
      <p className="text-xs text-muted">This sweep runs on two cards. Each prompt or seed is made whole on one card.</p>
      {lanes.map((lane, i) => {
        const frac = lane.status === 'running' ? cellFraction(lane.progress) : null
        return (
          <div key={`${lane.card.index}`} className="space-y-1">
            <p className="text-[13px] break-words">{laneText(job, i)}</p>
            {lane.status === 'running' && (
              <div
                className="h-1.5 max-w-md overflow-hidden rounded-full bg-border"
                role="progressbar"
                aria-label={`Image progress on GPU ${lane.card.index}`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={frac === null ? undefined : runningPercent(frac)}
              >
                <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
              </div>
            )}
            {lane.error && <p className="text-xs break-words text-danger-text">{lane.error}</p>}
          </div>
        )
      })}
      {job.referencesError && (
        <p className="flex items-start gap-1.5 text-[13px] break-words text-warn-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          <span>Model A alone is missing: {job.referencesError}</span>
        </p>
      )}
    </div>
  )
}
