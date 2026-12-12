// Intruder reduction in the Test LoRAs panel (parity release, slice A): the classic Test LoRAs tab's section. Pick a run's
// LoRA file, start a reduction on the CPU or a free GPU, follow it (found again after a page reload), stop it, and hand
// the original and the new files to the tester above. docs/new-ui-contract.md, "Parity release: Intruder reduction".
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { LOCAL_REASON } from './gpusModel'
import * as I from './icons'
import {
  BASE, Handoff, ItRun, ItState, NOT_HERE, firstPick, keepFile, pct, pollMs, startBody, stateUrl
} from './intruderModel'
import { PC } from './testsModel'
import './intruder.css'

const RUN_KEY = 'rz.intruder.run'
let remembered: string | null = null
function readRun(): string | null {
  if (remembered) return remembered
  try { return sessionStorage.getItem(RUN_KEY) } catch { return null }
}
function keepRun(id: string | null): void {
  remembered = id
  try { if (id) sessionStorage.setItem(RUN_KEY, id); else sessionStorage.removeItem(RUN_KEY) } catch { /* private mode */ }
}
/** Tests: forget the remembered run. */
export function resetIntruderStore(): void { keepRun(null) }

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

export interface HandNote { text: string; tone: 'ok' | 'warn' }

export function IntruderPanel({ target, preferKeys, note, onHandoff }: { target: string; preferKeys: string[]; note: HandNote | null; onHandoff: (h: Handoff) => void }) {
  const [data, setData] = useState<ItState | null>(null)
  const [gone, setGone] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState(false)
  const [runKey, setRunKey] = useState('')
  const [file, setFile] = useState('')
  const [lambdas, setLambdas] = useState('')
  const [topK, setTopK] = useState('')
  const [threshold, setThreshold] = useState('')
  const [lowrank, setLowrank] = useState(true)
  const [device, setDevice] = useState('cpu')
  const [refusal, setRefusal] = useState('')
  const [notice, setNotice] = useState<HandNote | null>(null)
  const [busy, setBusy] = useState<'' | 'start' | 'stop' | 'test'>('')
  const filled = useRef(false)
  const touched = useRef(false)
  const openedFor = useRef<string | null>(null)
  const [tries, setTries] = useState(0)
  const seq = useRef(0)
  const preferRef = useRef(preferKeys)
  preferRef.current = preferKeys

  const load = useCallback(async () => {
    const n = ++seq.current
    try {
      const d = await getJson<ItState>(stateUrl(target, readRun()))
      if (n !== seq.current) return
      setData(d)
      setGone(false)
      setError(null)
      if (d.run) {
        keepRun(d.run.id)
        // opened by itself once per running reduction (closing it by hand stays closed while it runs)
        if (d.run.active && openedFor.current !== d.run.id) { openedFor.current = d.run.id; setOpen(true) }
      }
    } catch (e) {
      if (n !== seq.current) return
      if (e instanceof ApiError && (e.status === 404 || e.status === 503)) setGone(true)
      else setError(msg(e))
    } finally {
      if (n === seq.current) setTries((x) => x + 1) // (the next poll is planned after every answer, a failed one too)
    }
  }, [target])

  useEffect(() => { void load() }, [load])

  // the form's first values: the server's defaults, the first file the tester has picked; then kept while the lists change
  useEffect(() => {
    if (!data) return
    if (!filled.current) {
      filled.current = true
      setLambdas(data.defaults.lambdas)
      setTopK(data.defaults.top_k)
      setThreshold(data.defaults.threshold)
      setLowrank(data.defaults.lowrank)
      setDevice(data.defaults.device)
      return
    }
    setRunKey((r) => (data.runs.some((x) => x.key === r) ? r : ''))
    setDevice((d) => (data.devices.some((x) => x.id === d && !x.busy) ? d : 'cpu'))
  }, [data])
  // the run and file picked first: the tester's first picked file the section lists (also when the tester's options come later), until a run is chosen by hand
  const preferSig = preferKeys.join('\n')
  useEffect(() => {
    if (!data || touched.current || runKey) return
    const p = firstPick(data.runs, preferRef.current)
    if (p.run) { setRunKey(p.run); setFile(p.file) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, preferSig])
  useEffect(() => { if (data) setFile((f) => keepFile(data.runs, runKey, f)) }, [data, runKey])

  const run: ItRun | null = data?.run ?? null
  const wait = pollMs(open, run)
  useEffect(() => {
    if (wait == null) return
    const t = setTimeout(() => { void load() }, wait)
    return () => clearTimeout(t)
  }, [wait, tries, load])

  const remote = target !== PC
  const local = data?.local ?? false
  const live = !!data?.live
  const canStart = !!data && local && !remote && !live && !busy && !!file
  const startWhy = !local ? LOCAL_REASON : live ? 'A reduction is still going: stop it or wait for it to finish.' : !file ? 'Pick a run and a LoRA file first' : undefined

  const start = async () => {
    if (!data || !canStart) return
    setBusy('start')
    setRefusal('')
    setNotice(null)
    try {
      const a = await sendJson<{ started: boolean; message: string; run: ItRun }>('POST', BASE, startBody({ target, file, lambdas, top_k: topK, threshold, lowrank, device }))
      keepRun(a.run.id)
      setData((d) => (d ? { ...d, run: a.run, live: a.run.active ? a.run.id : d.live } : d))
      if (!a.started) setNotice({ text: a.message, tone: 'warn' })
    } catch (e) {
      setRefusal(e instanceof ApiError && e.status === 403 && e.code === 'local_only' ? LOCAL_REASON : msg(e))
    } finally {
      setBusy('')
      void load()
    }
  }

  const stop = async () => {
    if (!run) return
    setBusy('stop')
    try {
      const a = await sendJson<{ message: string }>('POST', `${BASE}/${encodeURIComponent(run.id)}/stop`, { confirm: true })
      setNotice({ text: a.message, tone: 'ok' })
    } catch (e) {
      setNotice({ text: e instanceof ApiError && e.status === 403 ? LOCAL_REASON : msg(e), tone: 'warn' })
    } finally {
      setBusy('')
      void load()
    }
  }

  const test = async () => {
    if (!run) return
    setBusy('test')
    setNotice(null)
    try {
      const h = await getJson<Handoff>(`${BASE}/${encodeURIComponent(run.id)}/handoff`)
      if (h.error) setNotice({ text: h.error, tone: 'warn' })
      else onHandoff(h)
    } catch (e) {
      setNotice({ text: msg(e), tone: 'warn' })
    } finally {
      setBusy('')
    }
  }

  const files = data?.runs.find((r) => r.key === runKey)?.files ?? []
  const shownRefusal = remote && data ? data.remote_hint : refusal

  return (
    <details className="tl-sec it-sec" open={open} onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary>Intruder reduction{run?.active ? ` (${run.word.toLowerCase()})` : ''}</summary>
      <div className="it-body">
        {gone && <p className="tl-reason">{NOT_HERE}</p>}
        {error && !data && <p className="cp-err" role="alert">The reduction could not be read: {error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => { void load() }}>Try again</button></p>}
        {data && (
          <>
            <p className="cp-hint">{data.explain}</p>
            <label className="bc-field">
              <span>Run</span>
              <select className="rz-select" aria-label="Intruder run" value={runKey} disabled={remote} onChange={(e) => { touched.current = true; setRunKey(e.target.value) }}>
                <option value="">{data.runs.length ? 'Choose a run' : 'No runs with LoRA files'}</option>
                {data.runs.map((r) => <option key={r.key} value={r.key}>{r.label}</option>)}
              </select>
            </label>
            <label className="bc-field">
              <span>LoRA file</span>
              <select className="rz-select" aria-label="Intruder LoRA file" value={file} disabled={!files.length} onChange={(e) => setFile(e.target.value)}>
                {!files.length && <option value="">Pick a run first</option>}
                {files.map((f) => <option key={f.key} value={f.key}>{`${f.label} (${f.name})`}</option>)}
              </select>
            </label>
            <div className="it-nums">
              <label className="bc-field" title="One new LoRA per lambda. 0 up to, not including, 1: lower turns the intruders down harder.">
                <span>Lambdas</span>
                <input className="rz-input" aria-label="Lambdas" value={lambdas} onChange={(e) => setLambdas(e.target.value)} />
              </label>
              <label className="bc-field">
                <span>Top k</span>
                <input className="rz-input" aria-label="Top k" inputMode="numeric" value={topK} onChange={(e) => setTopK(e.target.value)} />
              </label>
              <label className="bc-field">
                <span>Threshold</span>
                <input className="rz-input" aria-label="Threshold" inputMode="decimal" value={threshold} onChange={(e) => setThreshold(e.target.value)} />
              </label>
            </div>
            <label className="tl-gpu">
              <input type="checkbox" aria-label="Low-rank pre-filter" checked={lowrank} onChange={(e) => setLowrank(e.target.checked)} />
              <span>Low-rank pre-filter</span>
            </label>
            <label className="bc-field">
              <span>Device</span>
              <select className="rz-select" aria-label="Intruder device" value={device} onChange={(e) => setDevice(e.target.value)}>
                {data.devices.map((d) => <option key={d.id} value={d.id} disabled={!!d.busy}>{d.busy ? `${d.label} (busy: ${d.busy})` : d.label}</option>)}
              </select>
            </label>
            {shownRefusal && <p className="cp-err" role="alert">{shownRefusal}</p>}
            {!local && <p className="tl-reason">{LOCAL_REASON}</p>}
            <div className="it-actions">
              <button type="button" className="rz-btn rz-btn--primary rz-btn--sm" disabled={!canStart} title={canStart ? undefined : startWhy} onClick={() => { void start() }}>
                <I.Play className="rz-icon" aria-hidden />{busy === 'start' ? 'Starting...' : 'Start'}
              </button>
              {run?.can_stop && (
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!local || !!busy} title={local ? undefined : LOCAL_REASON} onClick={() => { void stop() }}>
                  <I.Stop className="rz-icon" aria-hidden />Stop
                </button>
              )}
            </div>
            {run && (
              <section className="it-run" aria-label="Intruder reduction run" aria-live="polite">
                <div className="it-run__row"><b>{run.word}</b><span className="rz-faint rp-small">{run.id}</span></div>
                {(run.active || run.state === 'done') && (
                  <div className="rz-progress" role="progressbar" aria-label="Reduction progress" aria-valuenow={pct(run)} aria-valuemin={0} aria-valuemax={100}>
                    <div className="rz-progress__fill" style={{ width: `${pct(run)}%` }} />
                  </div>
                )}
                {(run.eta || run.line) && <p className="cp-hint">{[run.line, run.eta].filter(Boolean).join(' · ')}</p>}
                {run.error && <pre className="it-log">{run.error}</pre>}
                {run.done.length > 0 && <ul className="it-done">{run.done.map((l, i) => <li key={i}>{l}</li>)}</ul>}
                {run.can_test && (
                  <div className="it-actions">
                    <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!!busy} onClick={() => { void test() }}>
                      <I.FlaskConical className="rz-icon" aria-hidden />Test in LoRA tester
                    </button>
                  </div>
                )}
              </section>
            )}
            {[notice, note].filter((x): x is HandNote => !!x).map((x, i) => <p key={i} className={x.tone === 'warn' ? 'cp-err' : 'bc-note'} role="status">{x.text}</p>)}
          </>
        )}
      </div>
    </details>
  )
}
