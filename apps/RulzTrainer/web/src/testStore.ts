// What the Test LoRAs panel keeps outside the component (phase 4, release 4c), so closing it, reopening it or leaving
// the page does not lose anything that matters:
//  - the form (the picks, prompts, seeds ... the user typed), restored when the panel is opened again for the same runs
//    and slider step, until a start takes it;
//  - the start key of a press whose outcome is not known (a lost reply, "still on its way", a 502), with the note, so the
//    next press of the same draft repeats the key instead of starting a second test;
//  - a Start in flight: it finishes (toast, move to the test) even if the panel was closed meanwhile.
// Module-level on purpose: it lives as long as the page does (a reload starts clean, as the server's keys also live in its
// process only).
import { sendJson } from './api'
import { navigate } from './nav'
import { toast } from './toast'
import {
  Draft, PanelState, StartAnswer, StartAttempt, StartOutcome, interpretStart, interpretStartError, testHref
} from './testsModel'

export interface SavedForm { ids: string; step: number; target: string; state: PanelState }

let form: SavedForm | null = null
export const savedForm = (): SavedForm | null => form
export const saveForm = (f: SavedForm): void => { form = f }
export const clearForm = (): void => { form = null }
export const formFits = (f: SavedForm | null, ids: string[], step: number): f is SavedForm => !!f && f.ids === ids.join(',') && f.step === step

export interface StartNote {
  /** The draft this note is about. */
  sig: string
  text: string
  tone: 'info' | 'error'
  /** A test to look at (an answer that names one). */
  link: { where: string; id: string } | null
}
export interface StartSnap { inflight: boolean; note: StartNote | null }

let snap: StartSnap = { inflight: false, note: null }
const subs = new Set<() => void>()
const set = (next: StartSnap): void => {
  snap = next
  subs.forEach((f) => f())
}
export const startSnap = (): StartSnap => snap
export const subscribeStart = (f: () => void): (() => void) => {
  subs.add(f)
  return () => { subs.delete(f) }
}

const attempt = new StartAttempt()
/** Does a start of this draft have a key kept (an earlier press whose outcome is not known)? */
export const keyHeld = (sig: string): boolean => attempt.holds(sig)

/** For the tests. */
export function resetTestStore(): void {
  form = null
  attempt.reset()
  snap = { inflight: false, note: null }
  subs.clear()
}

export interface StartResult { outcome: StartOutcome | null; moved: boolean }

/** One Start press. A second press while one is in flight does nothing. The press ends in a toast and a move to the test (started, may have started, failed to launch), or in a note kept for this draft. */
export async function pressStart(draft: Draft, sig: string, search: string): Promise<StartResult> {
  if (snap.inflight) return { outcome: null, moved: false }
  const key = attempt.begin(sig)
  set({ inflight: true, note: null })
  let outcome: StartOutcome
  try {
    outcome = interpretStart(await sendJson<StartAnswer>('POST', '/api/v1/tests', { draft, start_key: key, confirm: true }))
  } catch (e) {
    outcome = interpretStartError(e)
  }
  attempt.settle(outcome.kind)
  if (outcome.kind === 'started' || outcome.kind === 'maybe' || outcome.kind === 'failed') {
    form = null
    set({ inflight: false, note: null })
    toast(outcome.message, outcome.kind === 'started' ? 'ok' : outcome.kind === 'maybe' ? 'info' : 'error')
    navigate(testHref(outcome.where, outcome.id, search))
    return { outcome, moved: true }
  }
  const link = outcome.kind === 'unknown' && outcome.where && outcome.id ? { where: outcome.where, id: outcome.id } : null
  const tone: StartNote['tone'] = outcome.kind === 'refused' || outcome.kind === 'busy' || outcome.kind === 'lost' || outcome.kind === 'unknown' ? 'info' : 'error'
  set({ inflight: false, note: { sig, text: outcome.message, tone, link } })
  return { outcome, moved: false }
}
