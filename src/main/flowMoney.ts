import { approvedLimit, endOf, vastSteps } from '@shared/flow/approval'
import {
  costOf, exists, foldNotes, gone, joinNotes, openNote, perDay, totalsOf, type RentalNote
} from '@shared/flow/rentals'
import type { RunState, Workflow } from '@shared/flow/run'
import type { MoneyView, RentalQuestion, RentalView } from '@shared/flow/window'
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

const view = (n: RentalNote, now: number): RentalView => {
  const r = n.rental
  const cost = costOf(n, now)
  return {
    key: r.key, step: n.step, label: r.label, state: r.state, instance: r.instance, gpu: r.gpu, pricePerHour: n.price, diskPerDay: r.diskPerDay,
    perDay: perDay(r, n.price), spent: cost?.spent ?? null, worst: cost && cost.spent + cost.committed, startedAt: r.startedAt, timerEndsAt: r.timerEndsAt,
    held: r.held === true, vanished: n.vanished === true
  }
}

/** What only the user can decide, while nobody works on the workflow. */
function questionsOf(w: Workflow, notes: RentalNote[]): RentalQuestion[] {
  return notes.flatMap((n): RentalQuestion[] => {
    const r = n.rental
    if (gone(r)) return []
    const what = { key: r.key, label: r.label, instance: r.instance, gpu: r.gpu, perDay: perDay(r, n.price), missing: n.missing ?? null, missingCount: n.missingCount ?? null }
    const again: RentalQuestion[] = openNote(n) || endOf(w, n.step) === 'delete' ? [{ ask: 'end', ...what }] : []
    return [...again, { ask: exists(r) ? 'delete-anyway' : 'dismiss', ...what }]
  })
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
    rentals: notes.map((n) => view(n, now)),
    unread,
    look: old ? null : look,
    ending: alive && !!state?.end,
    error: gone ? LOST : (state?.rentalError ?? null),
    questions: alive || working || !state ? [] : questionsOf(w, notes)
  }
}
