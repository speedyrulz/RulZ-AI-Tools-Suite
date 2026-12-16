import { RENTAL_SERVER_PREFIX, isRentalId, perHour } from '../../lib/rental'
import { useRental } from '../../stores/rental'

/** One line under a card control while the rental is the card in effect. */
export function RentalCardLine({ gpu }: { gpu: string }) {
  const rental = useRental((s) => s.state?.rental ?? null)
  if (!isRentalId(gpu)) return null
  const known = rental && !rental.gone && gpu === RENTAL_SERVER_PREFIX + rental.label
  return (
    <p className="text-xs text-muted tabular-nums">
      {known ? `Runs on your rental, ${perHour(rental.runningDollarsPerHour)} per hour.` : 'Runs on your rental.'} Files it does not have yet are sent or downloaded first.
    </p>
  )
}

/** On the Workflows page: workflows run on the user's own cards, so a rental that exists is not used. */
export function WorkflowRentalNote() {
  const rental = useRental((s) => s.state?.rental ?? null)
  if (!rental || rental.gone) return null
  return <p className="text-xs text-muted">Your rental is not used here. Workflows run on your own cards.</p>
}
