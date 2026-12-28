// Score sample folders on the Compare page (phase 4, release 4d, slice 2): score the pictures of picked runs and of typed
// folders on this PC against the face and body references, read-only. Check first (what it would score, the estimate, the
// GPU), then Score after a confirm, then follow it, Stop it, and read the results. Earlier scorings are listed.
import { useEffect, useRef, useState } from 'react'
import { sendJson } from './api'
import { Chart } from './Chart'
import { scoreOption } from './extrasChart'
import {
  Keyed, SCORE_LOST, SCORE_UNKNOWN, ScoreCheck, ScoreDraft, ScoreListed, ScoreMetric, ScoreRun, bodySig, errMsg, estimateText, gpuText, hasSteps, keyedError, scoreBadge, scoreBody,
  scoreFinal, scoreMetrics, scoreProblems, scoreSeries, scoreStateText, settleKind
} from './extrasModel'
import { followScore, followedScore, scoreAttempt } from './extrasStore'
import * as I from './icons'
import { PanelRun, Swatch } from './TestLoras'
import { Dialog, ScrollBox, useModal } from './ui'
import { useJson, usePoll } from './useExtras'
import { whenText } from './testsModel'

interface GpuOpt { id: string; label: string }

const num2 = (v: number | null): string => (v == null ? '-' : v.toFixed(2))

function ScoreResult({ run }: { run: ScoreRun }) {
  const [metric, setMetric] = useState<ScoreMetric>('face')
  const [table, setTable] = useState(false)
  const steps = hasSteps(run.by_step)
  return (
    <div className="ex-result">
      {run.summary.length > 0 && <ScrollBox pre className="ex-summary" label="Summary">{run.summary.join('\n')}</ScrollBox>}
      {run.by_step.length > 0 && (
        <>
          <div className="ex-chartbar">
            <span className="ex-metrics" role="group" aria-label="Score shown">
              {scoreMetrics.map((m) => <button key={m} type="button" className="rz-chip" aria-pressed={metric === m} onClick={() => setMetric(m)}>{m}</button>)}
            </span>
            {steps && <button type="button" className="rz-chip" aria-pressed={table} onClick={() => setTable(!table)}>Table</button>}
          </div>
          {steps && !table && !scoreSeries(run.by_step, metric).some((s) => s.data.length) && <p className="cp-hint">No {metric} scores in this result.</p>}
          {steps && !table && scoreSeries(run.by_step, metric).some((s) => s.data.length) && (
            <div className="ex-plotbox ex-plotbox--score">
              <Chart label={`${metric} score by step of the scored runs and folders`} className="ex-plot" make={(c) => scoreOption(run.by_step, metric, c)} deps={[run.by_step, metric]} />
            </div>
          )}
          {(!steps || table) && (
            <ScrollBox className="ex-scroll" label="Scores by step, table">
              <table className="cv-table ex-table" aria-label="Scores by step">
                <thead><tr><th className="cv-left" scope="col">Run</th><th scope="col">Step</th><th scope="col">Face</th><th scope="col">Gold</th><th scope="col">Body</th><th scope="col">Face pictures</th><th scope="col">Body pictures</th></tr></thead>
                <tbody>
                  {run.by_step.map((r, i) => (
                    <tr key={i}><th className="cv-left" scope="row">{r.run}</th><td className="rz-tnum">{r.step}</td><td className="rz-tnum">{num2(r.face)}</td><td className="rz-tnum">{num2(r.gold)}</td><td className="rz-tnum">{num2(r.body)}</td><td className="rz-tnum">{r.n_face}</td><td className="rz-tnum">{r.n_body}</td></tr>
                  ))}
                </tbody>
              </table>
            </ScrollBox>
          )}
        </>
      )}
      {run.workbook && <a className="rz-btn rz-btn--secondary ex-dl" href={run.workbook} download><I.FileSpreadsheet className="rz-icon" aria-hidden />Download the workbook</a>}
    </div>
  )
}

export function ScorePanel({ runs, onClose }: { runs: PanelRun[]; onClose: () => void }) {
  const box = useRef<HTMLElement>(null)
  const [working, setWorking] = useState(false)
  const closeGuard = () => { if (!working) onClose() }
  useModal(box, closeGuard)
  const [draft, setDraft] = useState<ScoreDraft>({ runs: runs.map((r) => r.id), folders: '', refs: '', baseline: '', gpu: 'cpu', faceWeight: '70' })
  const set = (patch: Partial<ScoreDraft>) => setDraft((d) => ({ ...d, ...patch }))
  const gpusGot = useJson<{ gpus: GpuOpt[] }>('/api/v1/train/options')
  const gpus: GpuOpt[] = gpusGot.data?.gpus?.length ? gpusGot.data.gpus : [{ id: 'cpu', label: 'cpu' }]
  const body = scoreBody(draft)
  const problems = scoreProblems(draft)
  const sig = body ? bodySig(body) : null

  const [checked, setChecked] = useState<{ sig: string; answer: ScoreCheck } | null>(null)
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState<string | null>(null)
  const answer = checked && checked.sig === sig ? checked.answer : null
  const check = async () => {
    if (!body || !sig) return
    setChecking(true)
    setCheckError(null)
    try {
      setChecked({ sig, answer: await sendJson<ScoreCheck>('POST', '/api/v1/compare/score-folders/check', body) })
    } catch (e) {
      setCheckError(errMsg(e))
    } finally {
      setChecking(false)
    }
  }

  const [confirm, setConfirm] = useState(false)
  const [note, setNote] = useState<{ sig: string; outcome: Keyed } | null>(null)
  const [follow, setFollow] = useState<string | null>(() => followedScore())
  const earlier = useJson<{ runs: ScoreListed[]; live: string | null }>('/api/v1/compare/score-folders')
  const polled = usePoll<ScoreRun>(follow ? `/api/v1/compare/score-folders/${encodeURIComponent(follow)}` : null, (d) => scoreFinal(d.state), 2000)
  const cur = polled.data
  const reloadEarlier = earlier.reload
  const lastState = useRef('')
  useEffect(() => {
    if (!cur) return
    const k = `${cur.id}:${cur.state}`
    if (lastState.current && lastState.current !== k && scoreFinal(cur.state)) reloadEarlier()
    lastState.current = k
  }, [cur, reloadEarlier])

  const press = async () => {
    if (!body || !sig || working) return
    setWorking(true)
    setStopNote(null)
    const key = scoreAttempt.begin(sig)
    let outcome: Keyed
    try {
      const a = await sendJson<{ id: string; message: string; repeat?: boolean }>('POST', '/api/v1/compare/score-folders', { ...body, start_key: key, confirm: true })
      outcome = { kind: 'started', message: a.message, id: a.id }
    } catch (e) {
      outcome = keyedError(e, { lost: SCORE_LOST, unknown: SCORE_UNKNOWN })
    }
    scoreAttempt.settle(settleKind(outcome.kind))
    setNote({ sig, outcome })
    setConfirm(false)
    setWorking(false)
    if (outcome.id && (outcome.kind === 'started' || outcome.kind === 'unknown')) { followScore(outcome.id); setFollow(outcome.id) }
    reloadEarlier()
  }

  const [stopAsk, setStopAsk] = useState(false)
  const [stopNote, setStopNote] = useState<string | null>(null)
  useEffect(() => { setStopNote(null) }, [follow])
  const stop = async () => {
    if (!follow) return
    setWorking(true)
    try {
      await sendJson('POST', `/api/v1/compare/score-folders/${encodeURIComponent(follow)}/stop`, { confirm: true })
      setStopNote('Stop asked. It ends between pictures; nothing is saved.')
      polled.again()
    } catch (e) {
      setStopNote(errMsg(e))
    } finally {
      setStopAsk(false)
      setWorking(false)
    }
  }

  const noteHere = note && note.sig === sig ? note : null
  const kept = !!sig && scoreAttempt.holds(sig)
  const running = !!cur && !scoreFinal(cur.state)
  const pickedRuns = runs.filter((r) => draft.runs.includes(r.id))
  const toggleRun = (id: string) => set({ runs: draft.runs.includes(id) ? draft.runs.filter((x) => x !== id) : [...draft.runs, id], ...(draft.runs.includes(id) && draft.refs === id ? { refs: '' } : {}) })
  const canScore = !!answer && answer.ok && !checking && !working && !problems.length

  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) closeGuard() }}>
      <section className="cp-panel tl-panel ex-panel" role="dialog" aria-modal="true" aria-label="Score sample folders" ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Score sample folders</h2>
            <p className="cp-panel__sub">Score the pictures of runs and folders against the references. Folders are only read.</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" disabled={working} onClick={closeGuard}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="cp-panel__body tl-body">
          <section className="tl-sec" aria-label="Runs">
            <h3 className="tl-h">Runs</h3>
            {runs.length === 0 && <p className="tl-reason">No runs are on the page. Type folders below.</p>}
            {runs.map((r) => (
              <label key={r.id} className="tl-gpu">
                <input type="checkbox" checked={draft.runs.includes(r.id)} aria-label={`Score ${r.name}`} onChange={() => toggleRun(r.id)} />
                <Swatch slot={r.slot} /><span>{r.name}</span>
              </label>
            ))}
          </section>
          <section className="tl-sec" aria-label="Folders">
            <h3 className="tl-h">Folders</h3>
            <label className="bc-field">
              <span>One full folder path per line</span>
              <textarea className="rz-input tl-text ex-paths" rows={3} aria-label="Folders" spellCheck={false} value={draft.folders} onChange={(e) => set({ folders: e.target.value })} />
            </label>
          </section>
          <section className="tl-sec" aria-label="References and baseline">
            <label className="bc-field">
              <span>References</span>
              <select className="rz-select" aria-label="References" value={draft.refs} onChange={(e) => set({ refs: e.target.value })}>
                <option value="">The first picked run that can be scored</option>
                {pickedRuns.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
              </select>
            </label>
            <label className="bc-field">
              <span>Baseline folder (optional: pictures of the base model)</span>
              <input className="rz-input" aria-label="Baseline folder" spellCheck={false} value={draft.baseline} onChange={(e) => set({ baseline: e.target.value })} />
            </label>
          </section>
          <section className="tl-sec tl-two" aria-label="Device">
            <label className="bc-field">
              <span>Run on</span>
              <select className="rz-select" aria-label="Scoring device" value={draft.gpu} onChange={(e) => set({ gpu: e.target.value })}>
                {gpus.map((g) => <option key={g.id} value={g.id}>{g.id === 'cpu' ? 'CPU (slower, holds no GPU)' : g.label}</option>)}
              </select>
            </label>
            <label className="bc-field">
              <span>Face weight (0 to 100)</span>
              <input className="rz-input" inputMode="numeric" aria-label="Face weight" value={draft.faceWeight} onChange={(e) => set({ faceWeight: e.target.value })} />
            </label>
          </section>
          {problems.map((p) => <p key={p} className="cp-err" role="alert">{p}</p>)}
          <div className="cp-actions">
            <button type="button" className="rz-btn rz-btn--secondary" disabled={!body || checking} onClick={() => { void check() }}><I.ListChecks className="rz-icon" aria-hidden />{checking ? 'Checking...' : 'Check'}</button>
          </div>

          <section className="tl-check" aria-label="Check" aria-live="polite">
            {checkError && <p className="cp-err" role="alert">The check failed: {checkError}</p>}
            {!answer && !checkError && <p className="cp-hint">Press Check to see what would be scored.</p>}
            {answer && (
              <>
                <ul className="ex-rows">
                  {answer.runs.map((r, i) => (
                    <li key={i} data-off={!r.ok || undefined}>
                      <b>{r.name}</b>{' '}
                      {r.ok ? <span className="rz-faint">{r.pictures} pictures ({r.face} face, {r.body} body{r.both ? `, ${r.both} both` : ''})</span> : <span className="cp-err">{r.reason ?? 'Cannot be scored.'}</span>}
                    </li>
                  ))}
                </ul>
                <p className="tl-count"><b>{answer.pictures} pictures{estimateText(answer.estimate_s) ? `, ${estimateText(answer.estimate_s)}` : ''}</b></p>
                <p className="cp-hint tl-driver">References: {answer.refs.face} face, {answer.refs.body} body. {gpuText(answer.gpu)}</p>
                {answer.refusals.map((t) => <p key={t} className="cp-err" role="alert">{t}</p>)}
                {answer.notes.map((t) => <p key={t} className="cp-hint tl-driver">{t}</p>)}
              </>
            )}
          </section>

          {noteHere && (
            <p className={noteHere.outcome.kind === 'started' || noteHere.outcome.kind === 'unknown' || noteHere.outcome.kind === 'lost' || noteHere.outcome.kind === 'busy' ? 'bc-note' : 'cp-err'} role="alert">{noteHere.outcome.message}</p>
          )}
          {kept && !noteHere && <p className="cp-hint">An earlier press of this is waiting for its answer. Pressing Score again repeats it safely: nothing is scored twice.</p>}
          <div className="cp-actions">
            <button type="button" className="rz-btn rz-btn--primary" disabled={!canScore} onClick={() => setConfirm(true)}><I.Play className="rz-icon" aria-hidden />Score</button>
          </div>

          {cur && (
            <section className="tl-check ex-job" aria-label="Scoring">
              <span className="rz-sr" role="status">{scoreStateText(cur.state)}</span>
              <p className="tl-count"><b>{cur.names.join(', ') || cur.id}</b> <span className={`rz-badge ${scoreBadge(cur.state)}`}>{scoreStateText(cur.state)}</span></p>
              {cur.text && <p className="cp-hint tl-driver">{cur.text}</p>}
              {running && (
                <div className="rz-progress" role="progressbar" aria-label="Scoring progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={cur.frac != null ? Math.round(cur.frac * 100) : undefined}>
                  <div className={`rz-progress__fill${cur.frac == null ? ' rz-progress__fill--busy' : ''}`} style={{ width: `${cur.frac == null ? 100 : Math.round(cur.frac * 100)}%` }} />
                </div>
              )}
              {running && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm ex-stop" disabled={cur.stopping || working} onClick={() => setStopAsk(true)}><I.Stop className="rz-icon" aria-hidden />{cur.stopping ? 'Stopping...' : 'Stop'}</button>}
              {stopNote && <p className="cp-hint" role="status">{stopNote}</p>}
              {cur.error && <p className="cp-err" role="alert">{cur.error}</p>}
              {cur.state === 'done' && <ScoreResult run={cur} />}
            </section>
          )}
          {polled.error && <p className="cp-err" role="alert">{polled.error}</p>}

          <section className="tl-sec tl-earlier" aria-label="Earlier scorings">
            <h3 className="tl-h">Earlier scorings</h3>
            {earlier.error && !earlier.data && <p className="cp-err" role="alert">They could not be listed: {earlier.error}</p>}
            {earlier.data && earlier.data.runs.length === 0 && <p className="tl-reason">No scorings yet.</p>}
            <ul className="tl-list">
              {(earlier.data?.runs ?? []).map((r) => (
                <li key={r.id}>
                  <button type="button" className="tl-test ex-earlier" aria-current={follow === r.id || undefined} onClick={() => { followScore(r.id); setFollow(r.id); setStopNote(null) }}>
                    <span className="tl-test__name">{r.names.join(', ') || r.id}</span>
                    <span className={`rz-badge ${scoreBadge(r.state)}`}>{scoreStateText(r.state)}</span>
                    <span className="rz-faint rp-small">{r.device}{r.created ? ` · ${whenText(new Date(r.created * 1000).toISOString())}` : ''}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>
      </section>

      {confirm && answer && (
        <Dialog title="Score these pictures?" desc={`${answer.pictures} pictures from ${answer.runs.filter((r) => r.ok).length} run${answer.runs.filter((r) => r.ok).length === 1 ? '' : 's'} and folders${estimateText(answer.estimate_s) ? `, ${estimateText(answer.estimate_s)}` : ''}. ${gpuText(answer.gpu)}`}
          onClose={() => { if (!working) setConfirm(false) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={working} onClick={() => setConfirm(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={working} onClick={() => { void press() }}>{working ? 'Starting...' : 'Score'}</button>
          </>}>
          <ul className="cp-notes">{answer.runs.filter((r) => r.ok).map((r, i) => <li key={i}>{r.name}</li>)}</ul>
          <p className="cp-hint">Folders are only read: nothing in them is changed. The results are saved in the Trainer's own scoring folder.</p>
        </Dialog>
      )}
      {stopAsk && (
        <Dialog title="Stop the scoring?" desc="It stops between pictures. Nothing is saved from a stopped scoring." onClose={() => { if (!working) setStopAsk(false) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={working} onClick={() => setStopAsk(false)}>Keep scoring</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={working} onClick={() => { void stop() }}>Stop</button>
          </>} />
      )}
    </div>
  )
}
