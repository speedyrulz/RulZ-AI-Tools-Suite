import { isRentalId, rentalAlive } from '../lib/rental'
import { notifyInfo } from '../lib/notify'
import { RENTAL_GONE_MESSAGE, fallbackCard } from './cards'
import { useCreate } from './create'
import { useEdit } from './edit'
import { useRental } from './rental'
import { useServers } from './servers'
import { useTests } from './tests'
import { useVideo } from './video'

/**
 * Whether a chosen rental can still be used or come back. It mirrors the main process (a rental that is only away, or
 * coming up, keeps its jobs waiting; one that is gone, stopped or being ended cannot). Before the state has been read
 * nothing is judged.
 */
export function rentalUsable(id: string): boolean {
  const { loaded } = useServers.getState()
  const { state, loaded: rentalLoaded } = useRental.getState()
  if (!loaded || !rentalLoaded) return true
  // the rental's own state decides: the server list is read again only after a change, so it can be a moment behind
  return rentalAlive(state?.rental, id)
}

/**
 * The one place that turns a rental that is gone into the default card, on every page that has a card choice. It runs after
 * the server list or the rental's state changed, and once after boot (silent: nothing was seen then). It says so once.
 */
export function reconcileRentalChoices(opts: { silent?: boolean } = {}): boolean {
  let changed = false
  const fall = fallbackCard()
  const create = useCreate.getState()
  if (isRentalId(create.gpu) && !rentalUsable(create.gpu)) {
    create.setGpu(fall)
    changed = true
  }
  const edit = useEdit.getState()
  if (isRentalId(edit.gpu) && !rentalUsable(edit.gpu)) {
    edit.setGpu(fall)
    changed = true
  }
  const video = useVideo.getState()
  if (isRentalId(video.gpu) && !rentalUsable(video.gpu)) {
    video.setGpu(fall)
    changed = true
  }
  const tests = useTests.getState()
  if (tests.card && isRentalId(tests.card) && !rentalUsable(tests.card)) {
    tests.setCard(null)
    changed = true
  }
  if (changed && !opts.silent) notifyInfo(RENTAL_GONE_MESSAGE)
  return changed
}
