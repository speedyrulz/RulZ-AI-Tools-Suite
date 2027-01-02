// Runs > Queued per instance: the Fleet queue (docs/new-ui-contract-p6-fleet.md). Pause and resume, clear (confirmed with
// the count seen), reorder (drag or up and down), remove, and Add to Fleet queue.
import { useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { toast } from './toast'
import { KeyHolder } from './remoteModel'
import { AddFleetDialog, ClearFleetQueueDialog } from './FleetDialogs'
import { RemoveWaitingDialog } from './RunDialogs'
import { clearBlocked, deltaTo, entryLine, entryName, fleetCalls, groupQueue, refusedText, stepDelta, type FleetEntry, type FleetQueue as Queue } from './fleetQueueModel'
import type { FleetQueueState } from './useFleetQueue'

export function FleetQueue(props: { state: FleetQueueState; reload: () => void; apply: (q: Queue) => void }) {
  const q = props.state.data
  const [dialog, setDialog] = useState<'add' | 'clear' | null>(null)
  /** The waiting run whose Remove was pressed (asked first). */
  const [going, setGoing] = useState<FleetEntry | null>(null)
  const [busy, setBusy] = useState(false)
  const [open, setOpen] = useState(true)
  const [dragging, setDragging] = useState<string | null>(null)
  const inFlight = useRef(false)
  // one key holder per entry action: a lost connection sends the same press again with the same key
  const keys = useRef(new Map<string, KeyHolder>())
  const holder = (k: string): KeyHolder => {
    let h = keys.current.get(k)
    if (!h) keys.current.set(k, (h = new KeyHolder()))
    return h
  }
  if (!props.state.available) return null
  const groups = q ? groupQueue(q) : []
  const count = q?.waiting.length ?? 0

  const call = (fn: () => Promise<Queue>, done?: string) => {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    fn().then(
      (r) => {
        props.apply(r)
        if (done) toast(done)
      },
      (e: unknown) => {
        toast(e instanceof Error ? e.message : 'The request failed', 'error')
        if (e instanceof ApiError && e.status === 409) props.reload() // the run left the queue meanwhile: show the queue as it is
      }
    ).finally(() => {
      inFlight.current = false
      setBusy(false)
    })
  }
  const togglePause = () => call(() => (q?.paused ? fleetCalls.resume() : fleetCalls.pause()), q?.paused ? 'The Fleet queue is running again.' : 'The Fleet queue is paused. Runs already sent keep going; nothing new is sent.')
  const move = (e: FleetEntry, delta: number | null) => {
    if (delta) call(() => fleetCalls.move(holder(`move:${e.id}:${delta}`), e.id, delta))
  }
  const remove = (e: FleetEntry) => call(() => fleetCalls.remove(holder(`remove:${e.id}`), e.id), `${entryName(e)} is removed from the Fleet queue.`)
  const why = clearBlocked(q)

  return (
    <section className="fq" aria-label="Fleet queue">
      <div className="fq-head">
        <button type="button" className="rn-grpbtn fq-title" aria-expanded={open} onClick={() => setOpen(!open)}>
          <I.ChevronDown className="rz-icon" aria-hidden /><span>Queued per instance</span>{q && <span className="rn-grp__n">{count}</span>}
        </button>
        <div className="fq-ops">
          {q?.paused && <span className="rz-badge rz-badge--sm rz-badge--warn"><I.Pause className="rz-icon" aria-hidden />Paused</span>}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy || !q} onClick={togglePause}>
            {q?.paused ? <I.Play className="rz-icon" aria-hidden /> : <I.Pause className="rz-icon" aria-hidden />}{q?.paused ? 'Resume' : 'Pause'}
          </button>
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy || !!why} title={why || 'Remove every waiting run from the Fleet queue'} onClick={() => setDialog('clear')}><I.Trash className="rz-icon" aria-hidden />Clear</button>
          <button type="button" className="rz-btn rz-btn--primary rz-btn--sm" disabled={!q} onClick={() => setDialog('add')}><I.ListPlus className="rz-icon" aria-hidden />Add to Fleet queue</button>
        </div>
      </div>
      {open && (
        <div className="fq-body">
          {props.state.error && <p className="rz-faint" role="alert">The Fleet queue could not be read: {props.state.error}</p>}
          {!props.state.loaded && <p className="rz-faint">Reading the Fleet queue.</p>}
          {q && groups.length === 0 && <p className="rz-faint fq-none">Nothing is waiting in the Fleet queue.</p>}
          {groups.map((g) => (
            <div key={g.id} className="fq-group" data-group={g.id}>
              <div className="fq-group__h"><b>{g.title}</b><span className="rz-faint">{g.detail}</span></div>
              {g.note && <p className="fq-note"><I.Warn className="rz-icon" aria-hidden />{g.note}</p>}
              <ol className="fq-list">
                {g.entries.map((e, i) => {
                  const refused = refusedText(e)
                  return (
                    <li
                      key={e.id}
                      className={`fq-row${dragging === e.id ? ' fq-row--drag' : ''}`}
                      data-id={e.id}
                      draggable={!busy}
                      onDragStart={(ev) => { ev.dataTransfer.effectAllowed = 'move'; ev.dataTransfer.setData('text/plain', e.id); setDragging(e.id) }}
                      onDragEnd={() => setDragging(null)}
                      onDragOver={(ev) => { if (dragging && g.entries.some((x) => x.id === dragging)) ev.preventDefault() }}
                      onDrop={(ev) => {
                        ev.preventDefault()
                        const d = dragging
                        setDragging(null)
                        if (d && d !== e.id && q) move(q.waiting.find((x) => x.id === d)!, deltaTo(q.waiting, d, e.id))
                      }}
                    >
                      <span className="rn-grip" title="Drag to reorder" aria-hidden><I.GripVertical className="rz-icon" /></span>
                      <span className="fq-row__main">
                        <b className="fq-row__name">{entryName(e)}</b>
                        <span className="rz-faint fq-row__sub">{entryLine(e)}</span>
                        {refused && <span className="fq-row__warn">{refused}</span>}
                      </span>
                      <span className="rn-qops">
                        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Move ${entryName(e)} up`} title="Move up" disabled={busy || i === 0} onClick={() => q && move(e, stepDelta(q.waiting, g.entries, e.id, -1))}><I.ArrowUp className="rz-icon" aria-hidden /></button>
                        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Move ${entryName(e)} down`} title="Move down" disabled={busy || i === g.entries.length - 1} onClick={() => q && move(e, stepDelta(q.waiting, g.entries, e.id, 1))}><I.ArrowDown className="rz-icon" aria-hidden /></button>
                        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${entryName(e)} from the Fleet queue`} title="Remove from the Fleet queue" disabled={busy} onClick={() => setGoing(e)}><I.Trash className="rz-icon" aria-hidden /></button>
                      </span>
                    </li>
                  )
                })}
              </ol>
            </div>
          ))}
          {q && q.recent.some((r) => r.error) && (
            <div className="fq-recent">
              <p className="rz-faint">Recent problems</p>
              <ul>{q.recent.filter((r) => r.error).slice(-3).map((r, i) => <li key={i}>{r.job ? `${r.job}: ` : ''}{r.error}</li>)}</ul>
            </div>
          )}
        </div>
      )}
      {going && <RemoveWaitingDialog name={entryName(going)} queue="Fleet queue" onClose={() => setGoing(null)} onRemove={() => remove(going)} />}
      {dialog === 'add' && <AddFleetDialog queue={q} onRefresh={props.reload} onClose={() => setDialog(null)} onDone={props.apply} />}
      {dialog === 'clear' && <ClearFleetQueueDialog seen={count} onClose={() => setDialog(null)} onChanged={props.reload} onDone={props.apply} />}
    </section>
  )
}
