import { useState } from 'react'
import { dismissEarlierRentalsNote, earlierRentalsNoteDismissed, EARLIER_RENTALS_NOTE, freshInstall } from '../../lib/quantNotes'
import { Button } from '../ui'

/** Shown once on the Quantize page, not on a new install: rentals of versions before 0.27.0 ran under WSL and are not known to this version. Dismissed for good with the button. */
export function EarlierRentalsNote() {
  const [shown, setShown] = useState(() => !freshInstall() && !earlierRentalsNoteDismissed())
  if (!shown) return null
  return (
    <div role="note" className="flex items-start gap-3 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
      <p className="min-w-0 flex-1">{EARLIER_RENTALS_NOTE}</p>
      <Button
        size="sm"
        variant="ghost"
        onClick={() => {
          dismissEarlierRentalsNote()
          setShown(false)
        }}
      >
        Dismiss
      </Button>
    </div>
  )
}
