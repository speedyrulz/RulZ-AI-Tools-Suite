// What the run page says about how far a run is: one model for the band of the Overview and for the progress line of the
// other views, so the two never disagree (docs/new-ui-contract.md, "The run page").
import { etaText, groupInt, percentOf, wholePercent } from './format'
import { ownCountText } from './statusModel'
import type { DotKind } from './pill'
import type { Run } from './types'

export type BandState = 'queued' | 'running' | 'finished' | 'stopped' | 'failed'

export interface BandInput {
  state: BandState
  interrupted: boolean
  step: number | null
  total: number | null
  /** The `current` topic's run when it is this run and it is running. */
  live: Run | null
  /** Seconds left from the answer, used when the live run carries none. */
  eta?: number | null
  /** Seconds trained so far from the answer (a run on an instance), used when the live run carries none. */
  elapsed?: number | null
}

export interface BandModel {
  /** queued: no ring; busy: the amount is not known (counting, or setup with no share); steps: a share of the whole. */
  kind: 'queued' | 'busy' | 'share'
  /** "Step 1,200 of 3,000", "Caching pictures 3 of 62", "Setting up", "Queued". */
  headline: string
  /** 0..100, or null when it is not known. */
  pct: number | null
  /** The ring's colour. */
  dot: DotKind
  /** The accessible name of the ring and of the bar. */
  label: string
  /** "2 h 01 min left", "Time left unknown", or '' when the run is not running or is at its last step with no time given. */
  left: string
  /** "12 min elapsed" while the run trains (since its training steps began; setup is not counted), else ''. */
  elapsed: string
  /** "Finished", "Stopped", "Interrupted: ...", "Ended by an error", or '' while it runs. */
  ended: string
  /** True while the share is the setup's, not the training steps'. */
  setup: boolean
}

export function bandModel(p: BandInput): BandModel {
  const { state, step, total } = p
  if (state === 'queued') return { kind: 'queued', headline: 'Queued', pct: null, dot: 'neutral', label: 'Progress', left: '', elapsed: '', ended: '', setup: false }
  const live = state === 'running' ? p.live : null
  const counting = live && !live.setup ? ownCountText(live.stage, step, total) : null
  const setup = !!live && !!live.setup
  const frac = live && live.frac != null ? live.frac : null
  const pct = counting ? null : setup ? (live?.setup_frac != null ? Math.round(live.setup_frac * 100) : null) : frac != null ? wholePercent(frac) : percentOf(step, total)
  const eta = etaText(live?.eta_seconds ?? p.eta)
  // at the last step a run still saves: there is no time left to give, and "unknown" would read as a fault
  const atEnd = !counting && !setup && total != null && total > 0 && (step ?? 0) >= total
  const left = state === 'running' ? (eta ? `${eta} left` : atEnd ? '' : 'Time left unknown') : ''
  // counted from the first training step: nothing to say during the setup or a count of its own ("Caching 3 of 62")
  const sec = live?.elapsed_seconds ?? p.elapsed
  const elapsed = state === 'running' && !setup && !counting && sec != null && sec > 0 ? `${etaText(sec)} elapsed` : ''
  const ended = state === 'finished' ? 'Finished' : state === 'stopped' ? (p.interrupted ? 'Interrupted: the WebUI or the PC stopped under it' : 'Stopped') : state === 'failed' ? 'Ended by an error' : ''
  const headline = counting ?? (setup ? (live?.stage || 'Setting up') : `Step ${groupInt(step ?? 0)}${total ? ` of ${groupInt(total)}` : ''}`)
  const busy = !!counting || (setup && pct == null)
  return {
    kind: busy ? 'busy' : 'share',
    headline,
    pct,
    dot: state === 'failed' ? 'failed' : state === 'running' ? 'running' : 'neutral',
    label: setup ? 'Setup progress' : 'Progress',
    left,
    elapsed,
    ended,
    setup
  }
}
