import { AlertTriangle } from 'lucide-react'
import type { GridJob } from '@shared/grid'
import { cn } from '../../lib/format'
import { sweepWarnings } from '../../lib/grid'

/** What the app has to say about the LoRAs of a sweep. Nothing is drawn when there is nothing. */
export function SweepWarnings({ job, className }: { job: GridJob; className?: string }) {
  const warnings = sweepWarnings(job)
  if (warnings.length === 0) return null
  return (
    <ul className={cn('space-y-1.5 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2', className)}>
      {warnings.map((w) => (
        <li key={w} className="flex items-start gap-2 text-[13px] break-words text-warn-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          <span className="min-w-0">{w}</span>
        </li>
      ))}
    </ul>
  )
}
