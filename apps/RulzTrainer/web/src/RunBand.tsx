// The run page's progress: the band at the top of the Overview (a ring, the step, the time left, the model line) and the
// one line the other views show under the view pills. Both draw runBandModel.ts's model.
import type { ReactNode } from 'react'
import { Ring } from './Rail'
import * as I from './icons'
import type { BandModel } from './runBandModel'

export interface BandProps {
  m: BandModel
  /** "Krea 2 Raw · Keel r32 · started Dec 18, 17:09" */
  meta: string
  /** A waiting run: "Starts when ... ends". */
  queuedText: string
}

/** The band: what the run is doing now on the left, its key numbers (the children, a <dl>) on the right. */
export function RunBand(props: BandProps & { state: string; stage: string; children: ReactNode }) {
  const { m } = props
  return (
    <section className="rp-band" data-state={props.state} aria-label="Progress">
      <div className="rp-band__now">
        {m.kind === 'queued'
          ? <span className="rz-tint rz-tint--round rp-band__wait" aria-hidden><I.Clock className="rz-icon" /></span>
          : m.kind === 'busy' || m.pct != null
            ? <Ring bar={m.kind === 'busy' ? 'busy' : (m.pct ?? 0) / 100} kind={m.dot} label={m.label} />
            : null}
        <div className="rp-band__text">
          <p className="rp-band__h rz-tnum">{m.headline}</p>
          {m.kind === 'queued' && <p className="rp-band__l">{props.queuedText}</p>}
          {(m.elapsed || m.left) && (
            <p className="rp-band__l" title={m.elapsed ? 'Elapsed: since the training steps began (the setup before them is not counted; after Continue, since it continued).' : undefined}>
              <I.Clock className="rz-icon" aria-hidden />{[m.elapsed, m.left].filter(Boolean).join(' · ')}
            </p>
          )}
          {m.ended && <p className="rp-band__l">{m.ended}</p>}
          {props.stage && <p className="rp-band__meta">{props.stage}</p>}
          {props.meta && <p className="rp-band__meta">{props.meta}</p>}
        </div>
      </div>
      {props.children}
    </section>
  )
}

/** One line for the views that do not show the band: the same words, with a bar in place of the ring. */
export function RunLine({ m, meta, queuedText, state }: BandProps & { state?: string }) {
  if (m.kind === 'queued') {
    return (
      <div className="rp-line">
        <span className="rp-note"><I.Clock className="rz-icon" aria-hidden /><b>Queued.</b> {queuedText}</span>
        <span className="rp-meta">{meta}</span>
      </div>
    )
  }
  return (
    <div className="rp-line" data-state={state}>
      <b className="rz-tnum">{m.headline}</b>
      <div className="rz-progress" role="progressbar" aria-label={m.label} aria-valuenow={m.pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
        {m.kind === 'busy'
          ? <div className="rz-progress__fill rz-progress__fill--busy" />
          : <div className="rz-progress__fill" style={{ width: `${Math.max(2, m.pct ?? 0)}%` }} />}
      </div>
      {m.pct != null && !m.setup && <b className="rz-tnum">{m.pct}%</b>}
      {m.elapsed && <span>{m.elapsed}</span>}
      {m.left && <span>{m.left}</span>}
      {m.ended && <span>{m.ended}</span>}
      <span className="rp-meta">{meta}</span>
    </div>
  )
}
