import { Cloud } from 'lucide-react'
import { cn } from '../../lib/format'
import { hasLiveRental, headerState, headerText } from '../../lib/rental'
import { useApp } from '../../stores/app'
import { useRental } from '../../stores/rental'
import { StatusChip } from '../ui'

/** In the window header, left of the server summary, while there is a rental that vast.ai still has. */
export function RentalChip() {
  const rental = useRental((s) => s.state?.rental ?? null)
  const setPage = useApp((s) => s.setPage)
  if (!hasLiveRental(rental)) return null
  const state = headerState(rental)
  const text = headerText(rental)
  return (
    <button
      onClick={() => setPage('rental')}
      className={cn('app-no-drag flex h-8 items-center gap-2 rounded-md px-2 text-[13px] tabular-nums transition-colors hover:bg-hover')}
      aria-label={`${text}, ${state.label}. Open the Rental page`}
    >
      <Cloud size={14} className="text-muted" aria-hidden />
      <span className="font-medium">{text}</span>
      <StatusChip tone={state.tone} label={state.label} busy={state.busy} />
    </button>
  )
}
