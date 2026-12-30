import { Loader2 } from 'lucide-react'
import { cn, runningPercent } from '../../lib/format'
import { jobFraction } from '../../lib/loraMerge'

/** "Computing: layer 3 of 40." with its bar, for the two tables of the LoRA page. */
export function LayerProgress({ progress }: { progress: { done: number; total: number } | null }) {
  const frac = jobFraction(progress)
  return (
    <div className="space-y-2">
      <p className="flex items-center gap-2 text-[13px] text-muted">
        <Loader2 size={14} className="animate-spin" />
        {progress
          ? `Computing: layer ${progress.done.toLocaleString('en-US')} of ${progress.total.toLocaleString('en-US')}.`
          : 'Computing: reading the LoRAs.'}
      </p>
      <div
        className="h-1.5 overflow-hidden rounded-full bg-border"
        role="progressbar"
        aria-label="Layers done"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={frac === null ? undefined : runningPercent(frac)}
      >
        <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
      </div>
    </div>
  )
}
