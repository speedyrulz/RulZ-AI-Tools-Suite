import type { RentalView } from '@shared/rental'
import { AlertTriangle } from 'lucide-react'
import { useRental } from '../../stores/rental'
import { Button } from '../ui'
import { askOutcome } from './Dialogs'
import { useNow } from './useNow'

/** The ask stays here after its dialog was closed: until it is answered, or until it acts. */
export function AskBanner({ rental }: { rental: RentalView }) {
  const now = useNow(1000)
  const open = useRental((s) => s.openAsk)
  if (!rental.ask) return null
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-warn/40 bg-panel p-4">
      <div className="flex min-w-0 flex-1 items-start gap-2 text-[13px]">
        <AlertTriangle size={14} className="mt-0.5 shrink-0 text-warn-text" aria-hidden />
        <div>
          <div className="font-medium">The work on your rental is done</div>
          <div className="text-muted tabular-nums">{askOutcome(rental.ask, rental.storageDollarsPerHour, now)}</div>
        </div>
      </div>
      <Button onClick={open}>Answer</Button>
    </div>
  )
}
