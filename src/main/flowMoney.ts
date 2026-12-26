import { approvedLimit, vastSteps } from '@shared/flow/approval'
import { exists, foldNotes, gone, joinNotes, openNote, totalsOf, type RentalNote } from '@shared/flow/rentals'
import type { RunState, Workflow } from '@shared/flow/run'
import { leftOfClosed, rentalQuestions, rentalView } from '@shared/flow/view'
import type { MoneyView, RowMachine } from '@shared/flow/window'
import { mayHaveRented, readRentals, readSpend, renterOf, spendLost } from '../runner/ledger'

// What a workflow with steps on vast.ai costs, and which rented machines it still has, for the launcher: worked out from the
// same files and with the same rules as the runner does (src/shared/flow/rentals.ts). Nothing here asks vast.ai.

const LOST = 'What this workflow was doing cannot be read any more. Stop or Close ends the machines that are still known. The Rentals page shows every machine.'

export interface Rented {
  notes: RentalNote[]
  /** Result folders whose `job.json` cannot be read. */
  unread: string[]
  /** The record of what was spent cannot be read, or is lost together with the state: `notes` may not be all there was. */
  lost: boolean
}

/** The rentals of a workflow as its files have them now; null when no step of it is on vast.ai. The state may be damaged. */
export function rentedOf(folder: string, w: Workflow, state: RunState | null, now: number): Rented | null {
  if (!vastSteps(w).length) return null
  const { files, unread } = readRentals(folder, w)
  const spend = readSpend(folder)
  return { notes: foldNotes(joinNotes(state?.rentals ?? [], spend.notes), files, renterOf(w), now), unread, lost: spendLost(folder, w, state, spend) }
}

/** What of its machines the user has to know in the list of runs; undefined when nothing. */
export function machineOf(folder: string, w: Workflow, state: RunState | null, alive: boolean, now: number): RowMachine | undefined {
  if (!vastSteps(w).length) return undefined
  if (alive) return state?.end || state?.after || state?.asked ? 'ending' : undefined
  const over = state?.status === 'done' || state?.status === 'closed'
  // (the files are not read again for each of the old runs)
  if (over && !state.unread?.length && (state.rentals ?? []).every((n) => gone(n.rental)) && !state.look?.left.length) return undefined
  const rented = rentedOf(folder, w, state, now)!
  const there = rented.notes.filter((n) => !gone(n.rental))
  if (there.some((n) => !exists(n.rental))) return 'unclear'
  if (there.length) return 'left'
  // (closed anyway, which leaves `rentalError`: the user saw it and closed it all the same. A plain close gets here too, with a
  // machine that was deleted and that vast.ai still lists: that one nobody was told of.)
  if (state?.look?.left.length) return state.status === 'closed' ? leftOfClosed(state.rentalError ?? null, state.look, now) : 'left'
  if (state?.status === 'closed') return undefined
  if (rented.unread.length || rented.lost) return 'unread'
  return state?.status === 'failed' && state.steps[state.step]?.error?.code === 'no-offer' ? 'none-found' : undefined
}

/** `alive`: a runner works on it, so nothing can be answered now. */
export function moneyOf(folder: string, w: Workflow, state: RunState | null, approval: unknown, copy: unknown, alive: boolean, now: number): MoneyView | null {
  const rented = rentedOf(folder, w, state, now)
  if (!rented) return null
  const { notes, unread, lost } = rented
  const said = approvedLimit(w, approval, copy)
  const { spent, committed, known } = totalsOf(notes, now)
  // (a runner takes it away before it rents; whatever wrote the files, "none left" is never shown beside a machine that is there, or may be)
  const look = state?.look ?? null
  const old = look !== null && look.sure && !look.left.length && (notes.some(openNote) || unread.length > 0 || lost)
  const gone = state === null && mayHaveRented(folder, w)
  const working = state?.status === 'checking' || state?.status === 'working'
  return {
    limit: typeof said === 'string' ? null : said.limit,
    limitError: typeof said === 'string' ? said : null,
    spent, committed, known: known && !unread.length && !lost,
    rentals: notes.map((n) => rentalView(n, now)),
    unread,
    look: old ? null : look,
    ending: alive && !!state?.end,
    error: gone ? LOST : (state?.rentalError ?? null),
    questions: alive || working || !state ? [] : rentalQuestions(w, notes)
  }
}
