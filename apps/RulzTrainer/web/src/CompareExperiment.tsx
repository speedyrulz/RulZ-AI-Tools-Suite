// The Experiment panel of the Compare page (phase 4, release 4d, slice 1): the experiment the compared runs belong to (or
// one chosen from the list), its choices (metric, range, score, baseline arm: saved as they change), the arms' numbers, a
// dot and interval chart with a table view, the verdicts against the baseline, how many runs would settle a gap, and the
// pooled note. The numbers are the classic section's own (`experiment_report`).
import { useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, sendJson } from './api'
import { Chart } from './Chart'
import { experimentOption, experimentTable, expChartHeight } from './extrasChart'
import {
  ExpChoices, ExpList, ExpReport, RangeChoice, choicesBody, copyOf, errMsg, gapsNeeded, howLabel, intervalText, isSettled, metricLabel, one, rangeOf, reportUrl, sharedExperiments, sourceText, startValue
} from './extrasModel'
import * as I from './icons'
import { useJson } from './useExtras'
import { ScrollBox } from './ui'

interface SaveNote { tone: 'ok' | 'error'; text: string }

export function ExperimentSection({ ids }: { ids: string[] }) {
  const list = useJson<ExpList>('/api/v1/experiments')
  const data = list.data
  const shared = useMemo(() => sharedExperiments(data, ids), [data, ids])
  const [picked, setPicked] = useState<string | null>(null)
  const name = picked ?? shared[0]?.name ?? null
  const listed = data?.experiments.find((e) => e.name === name) ?? null
  // what the user chose on this page, per experiment (the list is read once; a saved choice is kept here)
  const [mine, setMine] = useState<Record<string, ExpChoices>>({})
  const choices: ExpChoices | null = name && listed ? mine[name] ?? listed.choices : null
  const [range, setRange] = useState<RangeChoice>({ mode: 'half', step: '' })
  const [note, setNote] = useState<SaveNote | null>(null)
  const [table, setTable] = useState(false)

  useEffect(() => {
    setRange(rangeOf(choices?.start))
    setNote(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [name, !!listed])

  const report = useJson<ExpReport>(name && choices ? reportUrl(name, choices) : null)
  const r = report.data

  // saves go one at a time: while one is on its way, a newer choice waits (and replaces an older waiting one of the same experiment); only the
  // newest answer is shown
  const mineRef = useRef<Record<string, ExpChoices>>({})
  const saving = useRef(false)
  const pending = useRef(new Map<string, ExpChoices>())
  const put = async (name: string, next: ExpChoices): Promise<SaveNote> => {
    try {
      const a = await sendJson<{ moved_aside: string | null }>('PUT', '/api/v1/experiments/choices', choicesBody(name, next))
      return { tone: 'ok', text: a.moved_aside ? `Saved. The choices file could not be read and was moved aside as ${a.moved_aside}.` : 'Saved.' }
    } catch (e) {
      const busy = e instanceof ApiError && e.status === 409
      return { tone: 'error', text: `Not saved: ${errMsg(e)}${busy ? ' Nothing was lost; the numbers below use your choice.' : ' The numbers below use your choice.'}` }
    }
  }
  const save = async (name: string, next: ExpChoices) => {
    mineRef.current = { ...mineRef.current, [name]: next }
    setMine(mineRef.current)
    if (saving.current) { pending.current.set(name, next); return }
    saving.current = true
    let cur: { name: string; next: ExpChoices } | null = { name, next }
    while (cur) {
      const n = await put(cur.name, cur.next)
      const more: [string, ExpChoices] | undefined = pending.current.entries().next().value
      if (!more) setNote(n)
      else pending.current.delete(more[0])
      cur = more ? { name: more[0], next: more[1] } : null
    }
    saving.current = false
  }
  const change = (patch: Partial<ExpChoices>) => {
    if (!name || !choices) return
    void save(name, { ...(mineRef.current[name] ?? choices), ...patch })
  }
  const commitStep = (next: RangeChoice) => {
    setRange(next)
    const v = startValue(next)
    if (v != null && choices && v !== choices.start) change({ start: v })
  }

  if (list.loading && !data) return null
  if (list.error && !data) {
    return (
      <section className="rp-card ex-sec" aria-label="Experiment">
        <div className="rp-card__h"><h2>Experiment</h2></div>
        <p className="cp-err" role="alert">The experiments could not be listed: {list.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={list.reload}>Try again</button></p>
      </section>
    )
  }
  if (!data || data.experiments.length === 0) return null
  const stepBad = range.mode === 'step' && startValue(range) == null
  const gaps = r ? gapsNeeded(r) : []

  return (
    <section className="rp-card ex-sec" aria-label="Experiment">
      <div className="rp-card__h">
        <h2>Experiment</h2>
        <label className="ex-inline">
          <span className="rz-faint rp-small">Experiment</span>
          <select className="rz-select ex-sel" aria-label="Experiment" value={name ?? ''} onChange={(e) => setPicked(e.target.value || null)}>
            {!name && <option value="">Choose an experiment</option>}
            {data.experiments.map((e) => <option key={e.name} value={e.name}>{e.name}{shared.some((s) => s.name === e.name) ? ' (in this comparison)' : ''}</option>)}
          </select>
        </label>
      </div>
      {data.choices_unreadable && <p className="cp-hint" role="note">The saved choices file could not be read. Your changes will be kept aside, not lost.</p>}
      {!name && <p className="cp-hint">None of the compared runs belongs to an experiment. Choose one to see its numbers.</p>}

      {name && choices && (
        <div className="ex-controls" aria-label="Experiment choices">
          <label className="bc-field"><span>Metric</span>
            <select className="rz-select" aria-label="Metric" value={choices.metric} onChange={(e) => change({ metric: e.target.value })}>
              {data.metrics.map((m) => <option key={m} value={m}>{metricLabel(m)}</option>)}
            </select>
          </label>
          <label className="bc-field"><span>Range</span>
            <span className="ex-range">
              <select className="rz-select" aria-label="Range" value={range.mode} onChange={(e) => {
                const mode = e.target.value as 'half' | 'step'
                if (mode === 'half') commitStep({ mode, step: range.step })
                else commitStep({ mode, step: range.step || '0' })
              }}>
                <option value="half">Second half</option>
                <option value="step">From step</option>
              </select>
              {range.mode === 'step' && (
                <input className="rz-input ex-step" inputMode="numeric" aria-label="First step" aria-invalid={stepBad || undefined} value={range.step}
                  onChange={(e) => setRange({ mode: 'step', step: e.target.value })}
                  onBlur={() => commitStep(range)}
                  onKeyDown={(e) => { if (e.key === 'Enter') commitStep(range) }} />
              )}
            </span>
          </label>
          <label className="bc-field"><span>Score</span>
            <select className="rz-select" aria-label="Score" value={choices.how} onChange={(e) => change({ how: e.target.value })}>
              {data.hows.map((h) => <option key={h} value={h}>{howLabel(h)}</option>)}
            </select>
          </label>
          <label className="bc-field"><span>Baseline arm</span>
            <select className="rz-select" aria-label="Baseline arm" value={choices.baseline_arm} onChange={(e) => change({ baseline_arm: e.target.value })}>
              <option value="">First arm</option>
              {(listed?.arms ?? []).map((a) => <option key={a.arm} value={a.arm}>{a.arm}</option>)}
            </select>
          </label>
        </div>
      )}
      {stepBad && <p className="cp-err" role="alert">The first step is a whole number from 0 to 999,999,999.</p>}
      {note && <p className={note.tone === 'error' ? 'cp-err' : 'cp-hint'} role={note.tone === 'error' ? 'alert' : 'status'}>{note.text}</p>}

      {name && report.loading && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Working out the numbers.</p>}
      {name && report.error && (
        <p className="cp-err" role="alert">The numbers could not be worked out: {report.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={report.reload}>Try again</button></p>
      )}

      {r && (
        <>
          <ScrollBox className="ex-scroll" label="Arms, table">
            <table className="cv-table ex-table" aria-label="Arms">
              <thead>
                <tr>
                  <th className="cv-left" scope="col">Arm</th><th scope="col">Runs</th><th scope="col">Mean</th><th scope="col">SD</th><th scope="col">95% interval</th>
                  <th scope="col">Over the copy limit</th><th scope="col">Framing kept</th><th scope="col" className="cv-left">Source</th>
                </tr>
              </thead>
              <tbody>
                {r.rows.map((a) => (
                  <tr key={a.arm} data-baseline={a.arm === r.baseline || undefined}>
                    <th className="cv-left" scope="row">{a.arm}{a.arm === r.baseline && <small className="rz-faint"> baseline</small>}</th>
                    <td className="rz-tnum">{a.runs === a.total ? a.runs : `${a.runs} of ${a.total}`}</td>
                    <td className="rz-tnum">{one(a.mean)}</td>
                    <td className="rz-tnum">{one(a.sd)}</td>
                    <td className="rz-tnum">{intervalText(a)}</td>
                    <td className="rz-tnum">{copyOf(a.copy_over)}</td>
                    <td className="rz-tnum">{copyOf(a.kept)}</td>
                    <td className="cv-left">{sourceText(a.source)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollBox>

          <div className="ex-chartbar">
            <span className="cp-hint">Dots are runs, the diamond is the mean, the line is the 95% interval.</span>
            <button type="button" className="rz-chip" aria-pressed={table} onClick={() => setTable(!table)}>Table</button>
          </div>
          {!table && r.rows.some((a) => a.points.length) && (
            <div className="ex-plotbox" style={{ height: expChartHeight(r.rows.length) }}>
              <Chart label={`Runs, means and 95% intervals of each arm of ${r.name}`} className="ex-plot" make={(c) => experimentOption(r, c)} deps={[r]} />
            </div>
          )}
          {table && (
            <ScrollBox className="ex-scroll" label="Runs and means, table">
              <table className="cv-table ex-table" aria-label="Runs and means">
                <thead><tr>{experimentTable(r).head.map((h, i) => <th key={h} scope="col" className={i < 2 ? 'cv-left' : undefined}>{h}</th>)}</tr></thead>
                <tbody>{experimentTable(r).rows.map((row, i) => <tr key={i}>{row.map((c, j) => <td key={j} className={j < 2 ? 'cv-left' : 'rz-tnum'}>{c}</td>)}</tr>)}</tbody>
              </table>
            </ScrollBox>
          )}

          {r.verdicts.length > 0 && (
            <ul className="ex-verdicts" aria-label="Against the baseline">
              {r.verdicts.map((v, i) => <li key={i} data-settled={isSettled(v) || undefined}>{isSettled(v) ? <I.Check className="rz-icon" aria-hidden /> : <I.Info className="rz-icon" aria-hidden />}<span>{v}</span></li>)}
            </ul>
          )}
          {gaps.length > 0 && (
            <div className="ex-gaps" aria-label="Runs needed">
              <p className="cp-hint">Runs per arm that would settle a gap of 3, 5 or 8 points (95% sure, 80% chance), from the spread of the arms:</p>
              <ul className="cp-notes">
                {gaps.map((g) => <li key={g.arm}>{g.arm} against {g.against}: {g.needed.map((n) => `${n.gap} points: ${n.runs}`).join(', ')}</li>)}
              </ul>
            </div>
          )}
          {r.pool && <p className="cp-hint ex-pool">{r.pool}</p>}
        </>
      )}
    </section>
  )
}
