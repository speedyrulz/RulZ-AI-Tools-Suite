import { AlertTriangle, OctagonAlert } from 'lucide-react'
import type { GridFinishConfirm } from '@shared/gridFinish'
import { Checkbox } from '../ui'

/** What is in the way of making images for a saved sweep, or, when nothing is, what has to be agreed to first. */
export function PlanPoints({ plan, ticks, onTick }: { plan: { blocks: string[]; confirms: GridFinishConfirm[] }; ticks: string[]; onTick: (code: string, on: boolean) => void }) {
  if (plan.blocks.length > 0) {
    return (
      <ul className="space-y-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2" role="alert">
        {plan.blocks.map((b) => (
          <li key={b} className="flex items-start gap-1.5 break-words text-danger-text">
            <OctagonAlert size={16} className="mt-px shrink-0" />
            <span className="min-w-0">{b}</span>
          </li>
        ))}
      </ul>
    )
  }
  if (plan.confirms.length === 0) return null
  return (
    <div className="space-y-2.5 rounded-lg border border-warn/30 bg-warn/10 p-3">
      {plan.confirms.map((c) => (
        <div key={c.code} role="group" aria-labelledby={`finish-${c.code}`} className="space-y-1.5">
          <p id={`finish-${c.code}`} className="flex items-start gap-2 break-words text-warn-text">
            <AlertTriangle size={16} className="mt-px shrink-0" />
            <span className="min-w-0">{c.message}</span>
          </p>
          <div className="pl-6">
            <Checkbox checked={ticks.includes(c.code)} onChange={(on) => onTick(c.code, on)}>
              Make the images anyway
            </Checkbox>
          </div>
        </div>
      ))}
    </div>
  )
}
