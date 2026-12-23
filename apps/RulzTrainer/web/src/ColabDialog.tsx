// Google Colab from the Train page: pack this run into a folder of Google Drive, open the notebook that trains it, and
// bring the results back. The server only packs and copies (rulztrainer/app/colabroutes.py); Colab is used in the
// person's own browser, so nothing here can start or stop a session there.
import { useCallback, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { getJson, sendJson } from './api'
import { Dialog } from './ui'
import { draftRef } from './SendDialog'
import { BrowseButton } from './PathBrowse'
import { blockerText, fmtBytes } from './sendModel'

export type ColabTask = {
  state: 'idle' | 'going' | 'done' | 'cancelled' | 'failed'; kind?: 'pack' | 'bring'; job?: string; done?: number; total?: number
  path?: string; bytes?: number; on_drive?: boolean; error?: string
}
export type ColabResult = { job: string; step: number; total: number; state: 'done' | 'error' | 'unfinished'; updated: number; here: boolean; blocked: boolean }
type Look = { folder: string; on_drive: boolean; runs: string; results: ColabResult[] }
type Info = Look & { drive_found: boolean; notebook: string; task: ColabTask }
type Preview = {
  job: string; can_pack: boolean; warnings: string[]; notes: string[]; zips: string[]; datasets_bytes: number
  datasets: { name: string; files: number; bytes: number; kind: string }[]
  files: { key: string; name: string; bytes: number; kind: string; options: { key: string; label: string }[]; default: string }[]
  blockers: { key: string; path: string; reason: string }[]
}

const BASE = '/api/v1/colab'
const errText = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'The request failed')

export function resultText(r: ColabResult): string {
  const steps = r.total ? `step ${r.step} of ${r.total}` : ''
  const word = r.state === 'done' ? 'Finished' : r.state === 'error' ? 'Ended with an error' : 'Not finished'
  return [word, steps, r.here ? 'already on this PC' : ''].filter(Boolean).join(' · ')
}

export function ColabDialog({ onClose }: { onClose: () => void }) {
  const [info, setInfo] = useState<Info | null>(null)
  const [folder, setFolder] = useState('')
  const [plan, setPlan] = useState<Preview | null>(null)
  const [choices, setChoices] = useState<Record<string, string>>({})
  const [task, setTask] = useState<ColabTask>({ state: 'idle' })
  const [error, setError] = useState('')
  const [planError, setPlanError] = useState('')
  const [busy, setBusy] = useState(false)
  const alive = useRef(true)
  // only what was started while this window is open is reported as done; an older one is history
  const mine = useRef(false)

  const looks = useRef(0) // the newest look wins: a slow Drive folder can answer after the next one

  const look = useCallback(async (where: string) => {
    const n = ++looks.current
    const l = await sendJson<Look>('POST', `${BASE}/results`, { folder: where })
    if (!alive.current || n !== looks.current) return
    setInfo((i) => (i ? { ...i, ...l } : i))
    setFolder((f) => (f === where ? l.folder : f)) // My Drive itself was picked: the server answers its RulzTrainer
  }, [])

  useEffect(() => {
    alive.current = true
    getJson<Info>(BASE).then((i) => {
      if (!alive.current) return
      setInfo(i)
      setFolder(i.folder)
      if (i.task.state === 'going') { mine.current = true; setTask(i.task) }
    }, (e: unknown) => { if (alive.current) setError(errText(e)) })
    void (async () => {
      try {
        const d = await draftRef()
        if (!d) throw new Error('The settings are not loaded yet. Open the Train page once, then try again.')
        const p = await sendJson<Preview>('POST', `${BASE}/preview`, { id: d.id, rev: d.rev })
        if (!alive.current) return
        setPlan(p)
        setChoices(Object.fromEntries(p.files.map((f) => [f.key, f.default])))
      } catch (e) {
        if (alive.current) setPlanError(errText(e))
      }
    })()
    return () => { alive.current = false }
  }, [])

  const going = task.state === 'going'
  useEffect(() => {
    if (!going) return
    let stop = false
    let t: ReturnType<typeof setTimeout>
    const ask = async () => {
      try {
        const v = await getJson<ColabTask>(`${BASE}/task`)
        if (stop) return
        setTask(v)
        if (v.state !== 'going') { void look(folder).catch(() => undefined); return }
      } catch { /* asked again below: one lost answer says nothing about the copying */ }
      if (!stop) t = setTimeout(() => { void ask() }, 700)
    }
    t = setTimeout(() => { void ask() }, 300)
    return () => { stop = true; clearTimeout(t) }
  }, [going, folder, look])

  const run = async (work: () => Promise<void>) => {
    setBusy(true)
    setError('')
    try { await work() } catch (e) { if (alive.current) setError(errText(e)) } finally { if (alive.current) setBusy(false) }
  }
  const pack = () => run(async () => {
    const d = await draftRef()
    if (!d) throw new Error('The settings are not loaded yet.')
    const v = await sendJson<ColabTask>('POST', `${BASE}/pack`, { id: d.id, rev: d.rev, folder, choices })
    mine.current = true
    if (alive.current) setTask(v)
  })
  const bring = (job: string) => run(async () => {
    const v = await sendJson<ColabTask>('POST', `${BASE}/bring`, { folder, job })
    mine.current = true
    if (alive.current) setTask(v)
  })
  const cancel = () => run(async () => { await sendJson('POST', `${BASE}/cancel`) })

  const shown = mine.current ? task : { state: 'idle' as const }
  const packBlocked = !plan ? planError || 'Looking at the run.' : !plan.can_pack ? 'This run cannot be packed yet.' : !folder.trim() ? 'Pick a folder first.' : ''
  return (
    <Dialog
      title="Train on Google Colab"
      desc="This PC packs the run into your Google Drive, and a notebook in your browser trains it on a Google GPU."
      onClose={onClose}
      foot={<button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Close</button>}
    >
      <div className="sd sd-dlg cb-dlg">
        {error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {info && (
          <div className="sd-prev">
            <section aria-label="Google Drive folder">
              <h3 className="sd-h">1. A folder in Google Drive</h3>
              <div className="cb-folder">
                <input className="rz-input" aria-label="Folder for Google Colab" spellCheck={false} autoComplete="off" value={folder} disabled={going} onChange={(e) => setFolder(e.target.value)} onBlur={() => { if (folder.trim() && folder !== info.folder) { setError(''); look(folder).catch((e) => { if (alive.current) setError(errText(e)) }) } }} />
                <BrowseButton kind="dir" label="the Google Drive folder" value={folder} disabled={going} onPick={(v) => { setFolder(v); void run(() => look(v)) }} />
              </div>
              {info.on_drive
                ? <p className="rz-faint sd-small">Google Drive for desktop uploads what is put here.</p>
                : <p className="sd-small" data-colab="not-drive">The notebook reads My Drive, RulzTrainer. If this folder is not that one, upload the package there at drive.google.com, into runs.</p>}
            </section>

            <section aria-label="Pack the run">
              <h3 className="sd-h">2. Pack {plan ? plan.job : 'this run'}</h3>
              {planError && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{planError}</p>}
              {!plan && !planError && <p className="rz-faint" role="status">Looking at the run.</p>}
              {plan && <PlanView p={plan} choices={choices} set={setChoices} off={going} />}
              <div className="sd-acts">
                <button type="button" className="rz-btn rz-btn--primary cb-pack" disabled={busy || going || !!packBlocked} title={packBlocked || undefined} onClick={() => void pack()}><I.Archive className="rz-icon" aria-hidden />Pack the run</button>
              </div>
              {shown.kind === 'pack' && <TaskView t={shown} onCancel={() => void cancel()} />}
            </section>

            <section aria-label="Train in the notebook">
              <h3 className="sd-h">3. Train in the notebook</h3>
              <p className="sd-small">Pick a GPU under Runtime, Change runtime type, then press Runtime, Run all. It trains the newest package in the folder and saves to Drive as it goes. If Colab ends the session, press Run all again: it goes on from the last saved state.</p>
              <div className="sd-acts">
                <a className="rz-btn rz-btn--secondary" href={info.notebook} target="_blank" rel="noopener noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open the notebook</a>
              </div>
            </section>

            <section aria-label="Bring the results back">
              <h3 className="sd-h">4. Bring the results back</h3>
              {!info.on_drive && <p className="sd-small" data-colab="by-hand">Without Google Drive for desktop: download RulzTrainer/output/(your run) at drive.google.com, unpack it into the output folder of {info.folder}, then press Look again.</p>}
              {info.results.length === 0
                ? <p className="rz-faint sd-small">No run is saved in this folder yet.</p>
                : (
                  <ul className="sd-list">
                    {info.results.map((r) => (
                      <li key={r.job} className="sd-inst" data-result={r.job}>
                        <span className="sd-inst__main">
                          <b>{r.job}</b>
                          <span className="rz-faint sd-small">{resultText(r)}</span>
                          {r.blocked && <span className="sd-why">Another run on this PC already has this name.</span>}
                        </span>
                        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy || going || r.blocked} onClick={() => void bring(r.job)}>{r.here ? 'Copy again' : 'Copy to this PC'}</button>
                      </li>
                    ))}
                  </ul>
                )}
              <div className="sd-acts"><button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || going || !folder.trim()} onClick={() => void run(() => look(folder))}><I.RotateCcw className="rz-icon" aria-hidden />Look again</button></div>
              {shown.kind === 'bring' && <TaskView t={shown} onCancel={() => void cancel()} />}
            </section>
          </div>
        )}
        {!info && !error && <p className="rz-faint" role="status">Looking for Google Drive.</p>}
      </div>
    </Dialog>
  )
}

function PlanView({ p, choices, set, off }: { p: Preview; choices: Record<string, string>; set: (c: Record<string, string>) => void; off: boolean }) {
  return (
    <>
      {p.blockers.length > 0 && (
        <div className="sd-block" role="alert">
          <b>This cannot be packed yet</b>
          <ul>{p.blockers.map((b, i) => <li key={i}>{blockerText(b)}{b.path ? <span className="rz-faint"> {b.path}</span> : null}</li>)}</ul>
        </div>
      )}
      {p.warnings.length > 0 && <ul className="sd-warn">{p.warnings.map((w, i) => <li key={i}><I.Warn className="rz-icon" aria-hidden />{w}</li>)}</ul>}
      {p.notes.length > 0 && <ul className="sd-notes">{p.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
      <ul className="sd-list">
        {p.datasets.map((d, i) => (
          <li key={i}><b>{d.name}</b> <span className="rz-faint sd-small">{d.kind === 'hf_zip' ? 'Hugging Face zip, downloaded by Colab' : `${d.files} files, ${fmtBytes(d.bytes)}`}</span></li>
        ))}
        {p.files.map((f) => (
          <li key={f.key} className="sd-file" data-file={f.key}>
            <span className="sd-inst__main"><b>{f.name}</b><span className="rz-faint sd-small">{fmtBytes(f.bytes)}</span></span>
            {f.options.length > 1 && (
              <select className="rz-select" aria-label={`How ${f.name} gets there`} disabled={off} value={choices[f.key] ?? f.default} onChange={(e) => set({ ...choices, [f.key]: e.target.value })}>
                {f.options.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
              </select>
            )}
          </li>
        ))}
      </ul>
      {p.zips.length > 0 && <p className="sd-small">If a Hugging Face dataset is private or has a password, add the Colab secrets HF_TOKEN and RULZ_ZIP_PASSWORD (the key icon in the notebook). They are never put into the package.</p>}
    </>
  )
}

function TaskView({ t, onCancel }: { t: ColabTask; onCancel: () => void }) {
  if (t.state === 'going') {
    const pct = t.total ? Math.min(100, Math.round(((t.done ?? 0) / t.total) * 100)) : null
    return (
      <p className="sd-count" role="status">
        <span className="rz-progress sd-step__bar" role="progressbar" aria-label={t.kind === 'pack' ? 'Packing' : 'Copying'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined}>
          {pct == null ? <span className="rz-progress__fill rz-progress__fill--busy" /> : <span className="rz-progress__fill" style={{ width: `${Math.max(2, pct)}%` }} />}
        </span>
        {t.kind === 'pack' ? 'Packing' : 'Copying'} {t.job}{pct == null ? '' : ` · ${pct}%`}
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={onCancel}>Cancel</button>
      </p>
    )
  }
  if (t.state === 'failed') return <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{t.error || 'It did not work.'}</p>
  if (t.state === 'cancelled') return <p className="sd-small" role="status">Cancelled.</p>
  if (t.state !== 'done') return null
  return (
    <div className="sd-note" role="status">
      {t.kind === 'pack'
        ? <><b>Packed {t.job}</b> ({fmtBytes(t.bytes)}). {t.on_drive ? 'Wait until Google Drive has uploaded it, then open the notebook.' : 'When it is in My Drive, RulzTrainer, runs, open the notebook.'}</>
        : <><b>{t.job} is on this PC.</b> It is on the Runs page.</>}
      {t.path && <div className="rz-faint sd-small">{t.path}</div>}
    </div>
  )
}
