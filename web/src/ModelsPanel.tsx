import { useCallback, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import { draftStore } from './trainData'
import { refreshMachine } from './store'
import { sameValue } from './trainModel'
import { onUserPick } from './pickEvents'
import { deleteModels, DRAFT_UNREAD, fetchChecklist, fetchList, gbOne, initialTicks, lockedReason, pickKey, relabelOwn, resultText, saveAsk, shouldAsk, tickedIds, tickedTotal, toggle } from './models'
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
function PickDialog({ list, draft, onDone }: { list: Checklist; draft: { id: string; rev: number }; onDone: (kept: boolean) => void }) {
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
      // the draft the checklist was built from: a draft changed meanwhile makes the server refuse (409)
      const r = await deleteModels(ids, draft)
      setResult(r)
      if (r.deleted.length) refreshMachine()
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
      <label className="rz-check"><CheckBox checked={never} onChange={() => setNever(!never)} label="Don't ask again when I change models" /><span className="rz-check__label">Don't ask again when I change models</span></label>
    </Dialog>
  )
}

/**
 * Mounted once in the app: when the person picks a model on the Train page (pickEvents: only a control they used, never a
 * draft load or restore), and the setting is on, and the rental is not busy, asks which downloaded models to delete.
 */
export function ModelCleanupHost() {
  const [asking, setAsking] = useState<{ list: Checklist; draft: { id: string; rev: number } } | null>(null)
  const kept = useRef(new Set<string>()) // picks the person already answered with Keep all (this page session)
  const mine = useRef<{ key: string } | null>(null)
  const seq = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => {
    const run = async (n: number, key: string, picked: unknown) => {
      try {
        const ok = await draftStore.settle()
        const d = draftStore.current()
        // not sent (failed or skipped), or the draft no longer holds what was picked: no question
        if (!ok || !d || n !== seq.current || !sameValue(d.values[key], picked)) return
        const pk = pickKey(d.values)
        if (kept.current.has(pk)) return
        const draft = { id: d.id, rev: d.rev }
        const list = await fetchChecklist(draft)
        if (n !== seq.current || !shouldAsk(list)) return
        mine.current = { key: pk }
        setAsking({ list, draft })
      } catch {
        // (the dialog is a help: a stale draft or a failed read just means no question)
      }
    }
    const off = onUserPick((key) => {
      const n = ++seq.current // (a newer pick drops every older answer at once)
      setAsking(null)
      if (timer.current) clearTimeout(timer.current)
      const picked = draftStore.valueOf(key)
      timer.current = setTimeout(() => { void run(n, key, picked) }, 300)
    })
    return () => { off(); if (timer.current) clearTimeout(timer.current) }
  }, [])
  if (!asking) return null
  return <PickDialog list={asking.list} draft={asking.draft} onDone={(keep) => { if (keep && mine.current) kept.current.add(mine.current.key); setAsking(null) }} />
}

/**
 * The Settings list as the server sees it with the Train page's model protected (the draft's {id, rev}, when there is one).
 * When the draft's settings cannot be read the plain list is shown with `unread` set: nothing is ticked then.
 */
async function read(): Promise<{ list: Checklist; draft: { id: string; rev: number } | null; unread: boolean }> {
  const sent = await draftStore.settle().catch(() => false) // (false: a change of the Train page was not sent)
  const d = draftStore.current()
  if (!d) {
    const l = await fetchList()
    return { list: relabelOwn(l), draft: null, unread: !sent || !!l.draft_unreadable }
  }
  const draft = { id: d.id, rev: d.rev }
  try {
    const l = await fetchChecklist(draft)
    return { list: relabelOwn(l), draft, unread: !sent || !!l.draft_unreadable }
  } catch (e) {
    if (!(e instanceof ApiError) || (e.status !== 400 && e.status !== 409)) throw e
    return { list: relabelOwn(await fetchList()), draft: null, unread: true }
  }
}

/** The Settings page's "Downloaded models" card (rental only): the same rows with a total, Delete ticked and Refresh. */
export function ModelsCard() {
  const [list, setList] = useState<Checklist | null>(null)
  const [unread, setUnread] = useState(false)
  const [ticks, setTicks] = useState<Set<string>>(new Set())
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [result, setResult] = useState<{ r: DeleteResult; labels: Record<string, string> } | null>(null)
  const load = useCallback(() => {
    setBusy(true)
    read().then((r) => { setList(r.list); setUnread(r.unread); setTicks(r.unread ? new Set() : initialTicks(r.list)); setError('') }, (e: unknown) => setError(errText(e))).finally(() => setBusy(false))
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
      // the Train draft as it is now (the server protects its model whatever is sent; a draft that cannot be sent: no deletion)
      if (!(await draftStore.settle().catch(() => false))) throw new ApiError(409, 'refused', DRAFT_UNREAD)
      const d = draftStore.current()
      const r = await deleteModels(ids, d ? { id: d.id, rev: d.rev } : undefined, true)
      setResult({ r, labels })
      if (r.deleted.length) refreshMachine()
    } catch (e) {
      setResult({ r: { freed_bytes: 0, deleted: [], refused: [], failed: [], error: errText(e), unresolved: [] }, labels })
    }
    read().then((r) => { setList(r.list); setUnread(r.unread); setTicks(r.unread ? new Set() : initialTicks(r.list)) }, () => undefined).finally(() => setBusy(false))
  }
  return (
    <section className="st-card md-card" id="downloaded-models" aria-label="Downloaded models">
      <div className="st-card__h"><I.Database className="rz-icon" aria-hidden /><h2>Downloaded models</h2></div>
      <p className="cv-hint">Models downloaded to this rental's disk. Delete the ones you no longer need to free space; one that a queued run needs stays.</p>
      {locked && <p className="st-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{locked}</p>}
      {unread && !locked && <p className="cv-hint">{DRAFT_UNREAD}</p>}
      {list.entries.length ? <Rows list={list} ticks={ticks} onToggle={(id) => setTicks((t) => toggle(t, id))} locked={!!locked || unread || busy} /> : <p className="rz-muted">No downloaded models were found.</p>}
      {result && <Outcome result={result.r} labels={result.labels} />}
      <div className="md-foot">
        <span className="md-total rz-tnum">Ticked: {gbOne(total)}</span>
        <span className="grow" />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={load}><I.RotateCcw className="rz-icon" aria-hidden />Refresh</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy || unread || !ids.length || !!locked} onClick={() => setConfirm(true)}><I.Trash className="rz-icon" aria-hidden />Delete ticked</button>
      </div>
      <label className="rz-check"><CheckBox checked={list.ask_on_model_change} onChange={setAsk} label="Ask when I change models" /><span className="rz-check__label">Ask when I change models</span></label>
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
