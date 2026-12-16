import type { GpuChoice } from '@shared/types'
import { useMemo } from 'react'
import { cardView, type CardView } from '../lib/create'
import { notifyInfo } from '../lib/notify'
import { isRentalId } from '../lib/rental'
import { useApp } from './app'
import { useRental } from './rental'
import { useServers } from './servers'

/** The card control of a page, from its choice: what is shown, what is in effect, whether Generate has a server. */
export function useCardView(choice: GpuChoice): CardView {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const rental = useRental((s) => s.state?.rental ?? null)
  return useMemo(() => cardView(servers, statuses, choice, rental), [servers, statuses, choice, rental])
}

/** The same for the stores, which read the other stores when a batch is sent. */
export function currentCardView(choice: GpuChoice): CardView {
  const { servers, statuses } = useServers.getState()
  return cardView(servers, statuses, choice, useRental.getState().state?.rental ?? null)
}

export const RENTAL_GONE_MESSAGE = 'Your rental does not run any more, so new jobs go to your own cards.'

/**
 * A rental was chosen and cannot be used or come back any more. A batch is never sent to the own cards in its place
 * without the user seeing it: the page goes back to the default card with a message, and the batch is not sent.
 */
export function lostRental(choice: GpuChoice, view: CardView): boolean {
  return isRentalId(choice) && view.effective !== choice
}

/** The card a page goes back to when its rental is gone: the user's default, an own card, else both. */
export function fallbackCard(): GpuChoice {
  const d = useApp.getState().settings?.defaultGpu ?? 'both'
  return isRentalId(d) ? 'both' : d
}

/** Goes back to the default card, says so, and tells the caller that nothing was sent. */
export function rentalLost(setGpu: (gpu: GpuChoice) => void): false {
  setGpu(fallbackCard())
  notifyInfo(RENTAL_GONE_MESSAGE)
  return false
}
