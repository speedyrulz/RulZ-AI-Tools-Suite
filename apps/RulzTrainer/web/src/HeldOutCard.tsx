// The run page's Held-out identity tile (5.24.0): how much of the subject (face, hair and skin together) the LoRA has
// learned on the photos kept out of training, from the region sweeps. The Charts page draws the same score over the run.
import { configLabel, sweepConfigs, type SweepSource } from './chartsModel'
import * as I from './icons'
import { groupInt, oneDecimal } from './format'
import type { RunRecord, RunStatusData, StatusAnswer } from './runTypes'

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export interface HeldOutNow {
  /** Percent of the starting error gone on the held-out photos at the last sweep that read them. */
  score: number
  step: number
  best: number | null
  bestStep: number | null
  /** How many photos are held out; null when only the run's record is left. */
  photos: number | null
  /** The race configuration the numbers are of; null in a plain run. */
  config: string | null
}

function read(s: SweepSource & { held_pictures?: unknown }, config: string | null): HeldOutNow | null {
  const rows = (s.history ?? []).filter((r) => finite(r.held?.subject)).map((r) => ({ step: r.step, score: r.held!.subject as number }))
  const last = rows[rows.length - 1]
  if (!last) return null
  // The run's own best reaches back past the history's window. Without it: the highest after the first sweep, which is the start.
  let best = s.best && finite(s.best[0]) ? { score: s.best[0], step: s.best[1] } : null
  if (!best) for (const r of rows.slice(1)) if (!best || r.score > best.score) best = r
  return {
    score: 100 * last.score, step: last.step, best: best ? 100 * best.score : null, bestStep: best?.step ?? null,
    photos: finite(s.held_pictures) && s.held_pictures > 0 ? s.held_pictures : null, config
  }
}

/** The latest held-out score, or null when the run holds out no photos. In a race: the highest of the configurations still in it. */
export function heldOutNow(st: RunStatusData | null, record: RunRecord | null): HeldOutNow | null {
  const configs = sweepConfigs(st)
  const left = configs.filter((c) => !c.dropped && !c.failed)
  let top: HeldOutNow | null = null
  for (const c of left.length ? left : configs) {
    const n = read(c, configLabel(c))
    if (n && (!top || n.score > top.score)) top = n
  }
  if (top) return top
  const own = st?.region_sweep as SweepSource | null | undefined
  if (own?.history?.length) return read(own, null)
  const kept = record?.sweeps
  return Array.isArray(kept) ? read({ history: kept as SweepSource['history'] }, null) : null
}

export function HeldOutCard({ answer }: { answer: StatusAnswer }) {
  const now = heldOutNow(answer.status, answer.record)
  if (!now) return null
  const photos = now.photos == null ? 'photos' : `${groupInt(now.photos)} ${now.photos === 1 ? 'photo' : 'photos'}`
  return (
    <div className="rp-num rp-num--held" title="How much of the subject (face, hair and skin) the LoRA has learned, measured on the photos kept out of training: the share of their starting error that is gone. Higher is better.">
      <dt><span className="rz-tint rz-tint--pink" aria-hidden><I.UserRound className="rz-icon" /></span>Held-out identity</dt>
      <dd>{oneDecimal(now.score, '%')}</dd>
      {now.best != null && <dd className="rp-plain rp-plain--ok">Best <b>{oneDecimal(now.best, '%')}</b> at step <b>{groupInt(now.bestStep!)}</b></dd>}
      <dd className="rp-plain">{now.config ? `${now.config}, at` : 'at'} step {groupInt(now.step)}</dd>
      <dd className="rp-plain">0% = before training, on {photos} it never trains on</dd>
    </div>
  )
}
