import { useCallback, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import { draftStore } from './trainData'
import { onUserPick } from './pickEvents'
import { deleteModels, fetchChecklist, fetchList, gbOne, initialTicks, lockedReason, pickKey, resultText, saveAsk, shouldAsk, tickedIds, tickedTotal, toggle } from './models'
import type { Checklist, DeleteResult, ModelEntry } from './models'

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')
const noteOf = (e: ModelEntry): string => [e.note, e.status].filter(Boolean).join(' - ')

/** One row per model: tick, label, size, note and status. A model that cannot be ticked is greyed out and says why. */
function Rows({ list, ticks, onToggle, locked }: { list: Checklist; ticks: ReadonlySet<string>; onToggle: (id: string) => void; locked: boolean }) {
  return (
    <ul className="md-list">
      {list.entries.map((e) => {
        const off = locked || !e.selectable
        return (
          <li key={e.id} className={`md-row${off ? ' md-row--off' : ''}`}>
            <CheckBox checked={ticks.has(e.id) && !off} onChange={() => { if (!off) onToggle(e.id) }} label={e.label} />
            <span className="md-label">
              <span className="md-name">{e.label}</span>
              {noteOf(e) && <span className="rz-faint md-note">{noteOf(e)}</span>}
            </span>
            <span className="rz-tnum rz-muted md-size">{gbOne(e.size_bytes)}</span>
          </li>
        )
      })}
    </ul>
  )
}

function Outcome({ result, labels }: { result: DeleteResult; labels: Record<string, string> }) {
  const r = resultText(result, labels)
  return (
    <div className="md-result" role="status">
      <p className={result.deleted.length ? 'md-freed' : 'st-err'}>{r.head}</p>
      {r.problems.map((p, i) => <p key={i} className="st-err"><I.Warn className="rz-icon" aria-hidden />{p}</p>)}
    </div>
  )
}

const labelsOf = (list: Checklist): Record<string, string> => Object.fromEntries(list.entries.map((e) => [e.id, e.label]))

/** The "Free disk space?" dialog a model pick opens. */
function PickDialog({ list, onDone }: { list: Checklist; onDone: (kept: boolean) => void }) {
  const [ticks, setTicks] = useState<Set<string>>(() => initialTicks(list))
  const [never, setNever] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<DeleteResult | null>(null)
  const locked = lockedReason(list)
  const ids = tickedIds(list.entries, ticks)
  const close = (kept: boolean) => {
    if (never) saveAsk(false).catch(() => toast('The setting could not be saved.', 'error'))
    onDone(kept)
  }
  const remove = async () => {
    setBusy(true)
    try {
      const d = draftStore.current()
      setResult(await deleteModels(ids, d ? { id: d.id, rev: d.rev } : undefined))
    } catch (e) {
      setResult({ freed_bytes: 0, deleted: [], refused: [], failed: [], error: errText(e), unresolved: [] })
    } finally {
      setBusy(false)
    }
  }
  return (
    <Dialog
      title="Free disk space?"
      desc="These models are on this rental's disk. Tick the ones you no longer need; a model the new pick or a queued run needs cannot be ticked."
      onClose={() => close(true)}
      foot={result ? (
        <button type="button" className="rz-btn rz-btn--primary" onClick={() => close(false)}>Close</button>
      ) : (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => close(true)}>Keep all</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy || !ids.length || !!locked} onClick={remove}><I.Trash className="rz-icon" aria-hidden />Delete ticked</button>
        </>
      )}
    >
      {locked && <p className="st-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{locked}</p>}
      <Rows list={list} ticks={result ? new Set() : ticks} onToggle={(id) => setTicks((t) => toggle(t, id))} locked={!!locked || busy || !!result} />
      {result ? <Outcome result={result} labels={labelsOf(list)} /> : <p className="md-total rz-tnum">Ticked: {gbOne(tickedTotal(list.entries, ticks))}</p>}
      <div className="rz-check"><CheckBox checked={never} onChange={() => setNever(!never)} label="Don't ask again when I change models" /><span className="rz-check__label">Don't ask again when I change models</span></div>
    </Dialog>
  )
}

/**
 * Mounted once in the app: when the person picks a model on the Train page (pickEvents: only a control they used, never a
 * draft load or restore), and the setting is on, and the rental is not busy, asks which downloaded models to delete.
 */
export function ModelCleanupHost() {
  const [asking, setAsking] = useState<Checklist | null>(null)
  const kept = useRef(new Set<string>()) // picks the person already answered with Keep all (this page session)
  const mine = useRef<{ key: string } | null>(null)
  const seq = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => {
    const run = async () => {
      const n = ++seq.current
      try {
        await draftStore.settle()
        const d = draftStore.current()
        if (!d || n !== seq.current) return
        const key = pickKey(d.values)
        if (kept.current.has(key)) return
        const list = await fetchChecklist({ id: d.id, rev: d.rev })
        if (n !== seq.current || !shouldAsk(list)) return
        mine.current = { key }
        setAsking(list)
      } catch {
        // (the dialog is a help: a stale draft or a failed read just means no question)
      }
    }
    const off = onUserPick((key) => {
      if (timer.current) clearTimeout(timer.current)
      timer.current = setTimeout(run, key === 'model_path' ? 1500 : 300) // (a typed path is a pick once the typing stops)
    })
    return () => { off(); if (timer.current) clearTimeout(timer.current) }
  }, [])
  if (!asking) return null
  return <PickDialog list={asking} onDone={(keep) => { if (keep && mine.current) kept.current.add(mine.current.key); setAsking(null) }} />
}

/** The Settings page's "Downloaded models" card (rental only): the same rows with a total, Delete ticked and Refresh. */
export function ModelsCard() {
  const [list, setList] = useState<Checklist | null>(null)
  const [ticks, setTicks] = useState<Set<string>>(new Set())
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [result, setResult] = useState<{ r: DeleteResult; labels: Record<string, string> } | null>(null)
  const load = useCallback(() => {
    setBusy(true)
    fetchList().then((l) => { setList(l); setTicks(initialTicks(l)); setError('') }, (e: unknown) => setError(errText(e))).finally(() => setBusy(false))
  }, [])
  useEffect(() => { load() }, [load])
  if (!list) return error ? <section className="st-card md-card" id="downloaded-models" aria-label="Downloaded models"><p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p></section> : null
  if (!list.on_rental) return null
  const locked = lockedReason(list)
  const ids = tickedIds(list.entries, ticks)
  const total = tickedTotal(list.entries, ticks)
  const setAsk = async () => {
    try {
      const s = await saveAsk(!list.ask_on_model_change)
      setList({ ...list, ask_on_model_change: s.ask_on_model_change })
    } catch (e) {
      toast(errText(e), 'error')
    }
  }
  const remove = async () => {
    setConfirm(false)
    setBusy(true)
    const labels = labelsOf(list)
    try {
      const r = await deleteModels(ids)
      setResult({ r, labels })
    } catch (e) {
      setResult({ r: { freed_bytes: 0, deleted: [], refused: [], failed: [], error: errText(e), unresolved: [] }, labels })
    }
    fetchList().then((l) => { setList(l); setTicks(initialTicks(l)) }, () => undefined).finally(() => setBusy(false))
  }
  return (
    <section className="st-card md-card" id="downloaded-models" aria-label="Downloaded models">
      <div className="st-card__h"><I.Database className="rz-icon" aria-hidden /><h2>Downloaded models</h2></div>
      <p className="cv-hint">Models downloaded to this rental's disk. Delete the ones you no longer need to free space; one that a queued run needs stays.</p>
      {locked && <p className="st-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{locked}</p>}
      {list.entries.length ? <Rows list={list} ticks={ticks} onToggle={(id) => setTicks((t) => toggle(t, id))} locked={!!locked || busy} /> : <p className="rz-muted">No downloaded models were found.</p>}
      {result && <Outcome result={result.r} labels={result.labels} />}
      <div className="md-foot">
        <span className="md-total rz-tnum">Ticked: {gbOne(total)}</span>
        <span className="grow" />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={load}><I.RotateCcw className="rz-icon" aria-hidden />Refresh</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy || !ids.length || !!locked} onClick={() => setConfirm(true)}><I.Trash className="rz-icon" aria-hidden />Delete ticked</button>
      </div>
      <div className="rz-check"><CheckBox checked={list.ask_on_model_change} onChange={setAsk} label="Ask when I change models" /><span className="rz-check__label">Ask when I change models</span></div>
      {confirm && (
        <Dialog
          title="Delete models?"
          desc={`Delete ${ids.length} ${ids.length === 1 ? 'model' : 'models'} (${gbOne(total)})? They are removed from this rental's disk.`}
          onClose={() => setConfirm(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setConfirm(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--danger" onClick={remove}><I.Trash className="rz-icon" aria-hidden />Delete</button>
          </>}
        />
      )}
    </section>
  )
}
