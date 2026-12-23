// The Clarity parts of the run page and Compare (4.106.0): the Softer badge, the Measure clarity button and the Clarity
// chart panel. The numbers and rules are in clarityModel.ts.
import { useMemo, useState } from 'react'
import { Chart } from './Chart'
import { buildOption } from './chartOptions'
import { type Left, placeSpecs } from './chartsModel'
import { NOT_COMPARABLE, canMeasureClarity, clarityChart, clarityNow, CLARITY_KINDS, clarityText, hasClarity, measureClarity, measureError, measureText, softerHelp } from './clarityModel'
import * as I from './icons'
import { toast } from './toast'
import { groupInt } from './format'
import { basisText, XMode } from './xaxis'
import type { StatusAnswer } from './runTypes'

/** The amber "Softer" badge: the existing warning badge look (--warn). The help line is its tooltip and its accessible text. */
export function Softer({ pct, where }: { pct: number; where?: string }) {
  const help = softerHelp(pct)
  return (
    <span className="rz-badge rz-badge--sm rz-badge--warn cl-softer" title={help} aria-label={`Softer${where ? ` ${where}` : ''}. ${help}`} tabIndex={0}>
      <I.Warn className="rz-icon" aria-hidden />Softer
    </span>
  )
}

/** Not comparable: the runs' pictures were measured at different sizes at this step. */
export function NotComparable({ text }: { text: string }) {
  return <span className="cl-mixed rz-faint" title={text}><I.Info className="rz-icon" aria-hidden />{text}</span>
}

/** Measure clarity: POST /runs/{id}/clarity, then the result text (or the server's message) beside the button, then `onDone` (a refresh). */
export function MeasureClarity({ id, onDone, small }: { id: string; onDone?: () => void; small?: boolean }) {
  const [busy, setBusy] = useState(false)
  const [text, setText] = useState('')
  const [bad, setBad] = useState(false)
  const run = async () => {
    setBusy(true)
    setText('')
    setBad(false)
    try {
      const r = await measureClarity(id)
      const t = measureText(r)
      setText(t)
      toast(t)
      onDone?.()
    } catch (e) {
      setBad(true)
      setText(measureError(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <span className="cl-measure">
      <button type="button" className={`rz-btn rz-btn--secondary${small ? ' rz-btn--sm' : ''}`} disabled={busy} title="Measure how crisp the probe pictures still on disk are. Nothing is changed or dropped." onClick={run}>
        <I.Activity className="rz-icon" aria-hidden />{busy ? 'Measuring' : 'Measure clarity'}
      </button>
      {text && <span className={`cl-measure__t rp-small${bad ? ' cl-measure__t--bad' : ''}`} role={bad ? 'alert' : 'status'}>{text}</span>}
    </span>
  )
}

/** The Clarity chart of a run with its caption, its softer checkpoints and Measure clarity when the run has no numbers. */
export function ClarityPanel({ answer, state, mode, reload, empty }: { answer: StatusAnswer; state: string | null; mode: XMode; reload?: () => void; empty?: string }) {
  const st = answer.status
  const record = answer.record
  const src = (st ?? record ?? {}) as Record<string, unknown>
  // the clock changes at every step: only a chart drawn by time is built again for it
  const clock = mode === 'time' ? st?.clock : null
  const racerClocks = mode === 'time' ? st?.clock_racers : null
  const chart = useMemo(() => clarityChart(st, record), [st?.probes, st?.race?.names, clock, racerClocks, record]) // eslint-disable-line react-hooks/exhaustive-deps
  const specs = useMemo(() => placeSpecs(chart.specs, mode, src, {} as Left), [chart, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const has = hasClarity(st, record)
  const drawn = specs.some((s) => s.data.length > 0)
  const softer = CLARITY_KINDS.flatMap((k) => Object.entries(chart.softer[k] ?? {}).map(([step, pct]) => ({ kind: k, step, pct })))
  const measurable = canMeasureClarity(answer, state)
  const why = empty ?? (state === 'running' ? 'Clarity appears after the first probe.' : 'This run has no clarity numbers.')
  return (
    <>
      {has && (
        <p className="cv-hint">
          How crisp the probe pictures are, by {basisText(mode)}: higher is crisper. The dashed flat line is the step-0 picture, before any training (no LoRA). An amber ring marks a checkpoint that is softer than the crispest at the same picture size.
        </p>
      )}
      {drawn
        ? <Chart className="cv-chart" label="Clarity" deps={[specs, mode]} make={(c) => buildOption({ specs, mode, xFromZero: true, y: { decimals: 1 } }, c)} />
        : <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{has && mode === 'time' ? 'This run has no training time recorded, so it cannot be drawn by time. Switch the charts to Steps.' : why}</span></div>}
      {softer.length > 0 && (
        <ul className="cl-softlist" aria-label="Softer checkpoints">
          {softer.map((s) => (
            <li key={`${s.kind}:${s.step}`}>
              <Softer pct={s.pct} where={`${s.kind} at step ${s.step}`} />
              <span className="rp-small">{s.kind} {s.step.includes('@') ? s.step.replace('@', ' at step ') : `at step ${groupInt(Number(s.step))}`}: {s.pct}% below the crispest</span>
            </li>
          ))}
        </ul>
      )}
      {CLARITY_KINDS.map((k) => (chart.mixed?.[k]?.length ? <p key={`mixed-${k}`} className="rp-small cl-mixedp"><NotComparable text={NOT_COMPARABLE} /> ({k}, step {chart.mixed[k]!.map((s) => groupInt(s)).join(', ')})</p> : null))}
      {!has && measurable && (
        <div className="cl-actions">
          <span className="rp-small rz-muted">The probe pictures on disk can be measured now.</span>
          <MeasureClarity id={answer.canonical} onDone={reload} />
        </div>
      )}
    </>
  )
}

/** The score card of the Overview: the latest Clarity, face and body ("-" when missing). */
export function ClarityCard({ answer }: { answer: StatusAnswer }) {
  const now = clarityNow(answer.status, answer.record)
  return (
    <div className="rp-num rp-num--clarity" title="Clarity: how crisp the probe pictures are, higher is crisper. Logged only; it decides nothing.">
      <dt><span className="rz-tint rz-tint--amber" aria-hidden><I.Eye className="rz-icon" /></span>Clarity face / body</dt>
      <dd>{clarityText(now.face)} <small>/</small> {clarityText(now.body)}</dd>
      {now.step != null && <dd className="rp-plain">at step {groupInt(now.step)}</dd>}
    </div>
  )
}
