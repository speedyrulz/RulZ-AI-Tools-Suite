// The dialogs of the instance cards: stop, start, reboot, update, destroy (check, tick what is lost, type the id), the
// Render on this PC switch, a machine mark and removing from the Fleet. Every dialog says what it does before it does it.
import { useEffect, useReducer, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { CheckBox, Dialog } from './ui'
import { toast } from './toast'
import {
  canDestroy, DESTROY_START, NOT_IN_FLEET_TEXT, destroyBody, destroyReducer, destroyWhyNot, errorText, isRunGoing, leftover, perHour, pressNote, rebootAsk, removeLabel, updateLines, updateNeedsDiscard
} from './gpusModel'
import type { RenderGpu, RenderView, UpdatePlan, VastInstance } from './gpusModel'
import {
  checkDestroy, checkUpdate, destroyInstance, markDestroyed, favoriteMachine, ignoreMachine, listRenderGpus, rebootInstance, removeFromFleet, setRender, startInstance, stopInstance,
  updateInstance
} from './useGpus'

export interface DialogProps {
  inst: VastInstance
  onClose: () => void
  /** Something changed on vast.ai or in the Fleet: read the list again. */
  onDone: () => void
}

const name = (i: VastInstance): string => `instance ${i.id}${i.gpu_name ? ` (${i.gpu_name})` : ''}`

function Err({ text }: { text: string }) {
  return text ? <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{text}</p> : null
}

/** Run one call with a busy flag and an error line under the dialog's text. */
function useCall() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = async (fn: () => Promise<void>) => {
    setBusy(true)
    setError('')
    try {
      await fn()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return { busy, error, setError, run }
}

export function StopDialog({ inst, onClose, onDone }: DialogProps) {
  const c = useCall()
  const disk = inst.storage_per_hour
  const go = () => c.run(async () => {
    const r = await stopInstance(inst.id)
    toast(r.message)
    onDone()
    onClose()
  })
  return (
    <Dialog
      title={`Stop ${name(inst)}?`}
      desc={`It stops billing for the GPU${disk ? `; its disk stays and costs ${perHour(disk)}` : '; its disk stays'}. A run going there ends without a final save. Start it again later from here.`}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Keep it running</button>
        <button type="button" className="rz-btn rz-btn--danger" data-autofocus disabled={c.busy} onClick={go}>Stop it</button>
      </>}
    >
      {inst.fleet?.run?.running && <p className="gp-note"><I.Warn className="rz-icon" aria-hidden />{`"${inst.fleet.run.job}" is running there.`}</p>}
      <Err text={c.error} />
    </Dialog>
  )
}

export function StartDialog({ inst, onClose, onDone }: DialogProps) {
  const c = useCall()
  const [note, setNote] = useState('')
  const go = () => c.run(async () => {
    const p = await startInstance(inst.id, { status: inst.status, dph_total: inst.dph_total })
    if (p.outcome === 'done') {
      toast(p.answer?.message ?? 'Starting.')
      onDone()
      onClose()
      return
    }
    const text = p.error instanceof ApiError ? p.error.message : ''
    setNote(pressNote(p.outcome, text))
    if (p.outcome === 'refused') onDone() // it changed: the list shows what it is now
  })
  return (
    <Dialog
      title={`Start ${name(inst)}?`}
      desc={`It bills again: ${perHour(inst.dph_total)} with its disk. Nothing starts if its status or price changed since you looked.`}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={c.busy} onClick={go}>Start it</button>
      </>}
    >
      {note && <p className="gp-note" role="status"><I.Info className="rz-icon" aria-hidden />{note}</p>}
      <Err text={c.error} />
    </Dialog>
  )
}

export function RebootDialog({ inst, onClose, onDone }: DialogProps) {
  const c = useCall()
  const [runGoing, setRunGoing] = useState(false)
  const ask = rebootAsk(inst, runGoing)
  const go = () => c.run(async () => {
    const p = await rebootInstance(inst.id, runGoing)
    if (p.outcome === 'done') {
      toast(p.answer?.message ?? 'Rebooting.')
      onDone()
      onClose()
    } else if (isRunGoing(p.error)) {
      setRunGoing(true) // the server says a run is going there: offer to end it
    } else {
      c.setError(p.outcome === 'local_only' ? errorText(p.error) : pressNote(p.outcome, errorText(p.error, '')))
    }
  })
  return (
    <Dialog
      title={`Reboot ${name(inst)}?`}
      desc={ask.text}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className={`rz-btn ${ask.kind === 'kill' ? 'rz-btn--danger' : 'rz-btn--secondary'}`} data-autofocus disabled={c.busy} onClick={go}>
          {ask.kind === 'kill' ? 'Reboot and end the run' : 'Reboot'}
        </button>
      </>}
    >
      <Err text={c.error} />
    </Dialog>
  )
}

export function UpdateDialog({ inst, onClose, onDone }: DialogProps) {
  const c = useCall()
  const [plan, setPlan] = useState<UpdatePlan | null>(null)
  const [discard, setDiscard] = useState(false)
  const [checking, setChecking] = useState(true)
  const [checkError, setCheckError] = useState('')
  useEffect(() => {
    let live = true
    checkUpdate(inst.id)
      .then((r) => { if (live) setPlan(r.plan) })
      .catch((e: unknown) => { if (live) setCheckError((e instanceof ApiError && e.code === 'not_in_fleet') ? NOT_IN_FLEET_TEXT : errorText(e, 'The check did not work.')) })
      .finally(() => { if (live) setChecking(false) })
    return () => { live = false }
  }, [inst.id])
  const needs = plan ? updateNeedsDiscard(plan) : false
  const go = () => c.run(async () => {
    try {
      await updateInstance(inst.id, discard)
    } catch (e) {
      if (e instanceof ApiError && e.code === 'not_in_fleet') throw new Error(NOT_IN_FLEET_TEXT)
      throw e
    }
    toast(`Updating instance ${inst.id}. Its card shows how it goes.`)
    onDone()
    onClose()
  })
  return (
    <Dialog
      title={`Update the Trainer on ${name(inst)}`}
      desc="The instance fetches the newest code over ssh, installs what changed and restarts its WebUI. The check changes nothing."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>{plan?.can_update ? 'Cancel' : 'Close'}</button>
        {plan?.can_update && <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={c.busy || (needs && !discard)} onClick={go}>Update</button>}
      </>}
    >
      {checking && <p className="gp-note" role="status">Checking over ssh ...</p>}
      <Err text={checkError} />
      {plan && (
        <ul className="gp-list">
          {updateLines(plan).map((l) => <li key={l}>{l}</li>)}
        </ul>
      )}
      {plan?.can_update && needs && (
        <label className="gp-tick">
          <CheckBox checked={discard} onChange={() => setDiscard(!discard)} label="Replace the files changed there" />
          <span>Replace the files changed there with the newest ones (needed to go on).</span>
        </label>
      )}
      <Err text={c.error} />
    </Dialog>
  )
}

export function DestroyDialog({ inst, onClose, onDone }: DialogProps) {
  const [s, dispatch] = useReducer(destroyReducer, DESTROY_START)
  const input = useRef<HTMLInputElement>(null)
  const check = () => {
    dispatch({ type: 'check' })
    checkDestroy(inst.id)
      .then((r) => dispatch({ type: 'checked', check: r }))
      .catch((e: unknown) => dispatch({ type: 'check_failed', error: errorText(e, 'The check did not work.') }))
  }
  useEffect(check, [inst.id]) // eslint-disable-line react-hooks/exhaustive-deps
  const go = async () => {
    if (!canDestroy(s)) return
    dispatch({ type: 'destroy' })
    const fp = `${s.check?.confirm}:${s.typed.trim()}:${[...s.acked].sort().join(',')}`
    const p = await destroyInstance(inst.id, (key) => destroyBody(s, key), fp)
    if (p.outcome === 'done') {
      markDestroyed(inst.id) // gone from the page at once; vast.ai's list may still name it for a moment
      dispatch({ type: 'destroyed', message: p.answer?.message ?? 'Destroyed.' })
      toast(p.answer?.message ?? 'Destroyed.')
      onDone()
      onClose()
      return
    }
    const e = p.error as ApiError | undefined
    const text = e instanceof ApiError ? e.message : ''
    if (p.outcome === 'refused' && e instanceof ApiError) {
      dispatch({ type: 'failed', error: text, code: e.code })
      return
    }
    dispatch({ type: 'note', error: pressNote(p.outcome, text) })
  }
  const c = s.check
  const why = destroyWhyNot(s)
  const ready = canDestroy(s)
  return (
    <Dialog
      title={`Destroy ${name(inst)}?`}
      desc="Every dataset, model and run on its disk is deleted for good. This cannot be undone."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Keep it</button>
        {(s.stale || (s.phase === 'idle' && s.error)) && <button type="button" className="rz-btn rz-btn--secondary" onClick={check}>Check again</button>}
        <button type="button" className="rz-btn rz-btn--danger" disabled={!ready || s.phase === 'destroying'} title={ready ? undefined : why} onClick={go}>
          <I.Trash className="rz-icon" aria-hidden />Destroy for good
        </button>
      </>}
    >
      <div className="gp-dlg">
        {s.phase === 'checking' && <p className="gp-note" role="status">Reading it from vast.ai ...</p>}
        {c && (
          <>
            <p className="gp-meta">{[c.instance.label, c.instance.gpu_name, perHour(c.instance.per_hour), c.instance.disk_gb ? `${c.instance.disk_gb} GB disk` : ''].filter(Boolean).join(' · ')}</p>
            {c.refusals.map((r) => <p key={r.code} className="gp-err" role="alert"><I.OctagonX className="rz-icon" aria-hidden />{r.text}</p>)}
            {c.warnings.length > 0 && <p className="gp-sub">Tick each thing you accept losing</p>}
            {c.warnings.map((w) => (
              <label key={w.code} className="gp-tick">
                <CheckBox checked={s.acked.includes(w.code)} onChange={() => dispatch({ type: 'ack', code: w.code, on: !s.acked.includes(w.code) })} label={w.text} />
                <span>{w.text}</span>
              </label>
            ))}
            {c.refusals.length === 0 && (
              <label className="gp-f"><span>Type <b>{c.instance.id}</b> to confirm</span>
                <input ref={input} className="rz-input" inputMode="numeric" autoComplete="off" value={s.typed} onChange={(e) => dispatch({ type: 'type', text: e.target.value })} onKeyDown={(e) => { if (e.key === 'Enter') void go() }} />
              </label>
            )}
            {!ready && why && s.phase === 'review' && c.refusals.length === 0 && <p className="rz-faint gp-small">{why}</p>}
          </>
        )}
        <Err text={s.error ?? ''} />
      </div>
    </Dialog>
  )
}

export function RemoveFleetDialog({ inst, onClose, onDone }: DialogProps) {
  const c = useCall()
  const go = () => c.run(async () => {
    const p = await removeFromFleet(inst.id)
    if (p.outcome !== 'done') {
      c.setError(pressNote(p.outcome, errorText(p.error, '')))
      return
    }
    toast(p.answer?.message ?? 'Removed from the Fleet.')
    onDone()
    onClose()
  })
  const old = leftover(inst)
  return (
    <Dialog
      title={old ? `Remove ${name(inst)} from this list?` : `Remove ${name(inst)} from the Fleet?`}
      desc={old
        ? 'It is not on your vast.ai account any more, so nothing changes there: the Fleet just forgets the instance and its card goes. Its runs stay on the Runs page; one that was still listed as running is listed as stopped.'
        : 'Its runs stay on record and nothing changes on vast.ai: the Fleet just stops using it and looking at it. A run still going on it goes on there, but is listed as stopped here, because nothing watches it any more.'}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={c.busy} onClick={go}>{removeLabel(inst)}</button>
      </>}
    >
      <Err text={c.error} />
    </Dialog>
  )
}

export function MarkDialog({ inst, kind, onClose, onDone }: DialogProps & { kind: 'favorite' | 'ignore' }) {
  const c = useCall()
  const [note, setNote] = useState('')
  const mid = inst.machine_id
  const go = () => c.run(async () => {
    if (!mid) return
    const body = { note: note.trim(), gpu: inst.gpu_name, host_id: inst.host_id ?? null }
    if (kind === 'favorite') await favoriteMachine(mid, { ...body, dph: inst.dph_total })
    else await ignoreMachine(mid, body)
    toast(kind === 'favorite' ? `Machine ${mid} is a favorite.` : `Machine ${mid} is ignored.`)
    onDone()
    onClose()
  })
  return (
    <Dialog
      title={kind === 'favorite' ? `Favorite machine ${mid}?` : `Ignore machine ${mid}?`}
      desc={kind === 'favorite'
        ? 'Its offers come first in every RulZ app that rents on vast.ai. Mark only an especially fast machine, with what you measured.'
        : 'Its offers are left out of every search in every RulZ app that rents on vast.ai. Use it for a slow or unresponsive machine. The instance on it is not touched.'}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={c.busy || !mid} onClick={go}>{kind === 'favorite' ? 'Make it a favorite' : 'Ignore it'}</button>
      </>}
    >
      <label className="gp-f"><span>Note (what was fast or slow, the number)</span>
        <input className="rz-input" data-autofocus value={note} maxLength={200} placeholder={inst.gpu_name} onChange={(e) => setNote(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') go() }} />
      </label>
      <Err text={c.error} />
    </Dialog>
  )
}

export function RenderDialog({ inst, view, gpus, quants, onClose, onDone }: DialogProps & { view: RenderView | null; gpus: RenderGpu[]; quants: string[] }) {
  const c = useCall()
  const [list, setList] = useState<RenderGpu[]>(gpus)
  const [picked, setPicked] = useState<number[]>([])
  const [quant, setQuant] = useState('auto')
  const [model, setModel] = useState('')
  const [listing, setListing] = useState(false)
  const reread = async () => {
    setListing(true)
    try {
      const r = await listRenderGpus()
      setList(r.gpus)
      if (r.error) c.setError(r.error)
    } catch (e) {
      c.setError(errorText(e))
    }
    setListing(false)
  }
  const go = () => c.run(async () => {
    await setRender(inst.id, { on: true, confirm: true, gpus: picked, quant, ...(model.trim() ? { model: model.trim() } : {}) })
    toast(`Rendering for instance ${inst.id} on this PC's GPUs.`)
    onDone()
    onClose()
  })
  return (
    <Dialog
      title={`Render on this PC for ${name(inst)}`}
      desc="Its sample pictures and likeness probes are rendered on the GPUs you pick, on this PC, until you turn it off or the WebUI ends. This uses those GPUs."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={c.busy || picked.length === 0 || !!view?.running} onClick={go}>Turn on</button>
      </>}
    >
      <div className="gp-dlg">
        {view?.text && <p className="gp-meta">{view.text}</p>}
        {list.length === 0 && <p className="gp-note"><I.Info className="rz-icon" aria-hidden />No GPU listed yet. Ask this PC for its list.</p>}
        {list.map((g) => (
          <label key={g.index} className="gp-tick">
            <CheckBox checked={picked.includes(g.index)} onChange={() => setPicked(picked.includes(g.index) ? picked.filter((x) => x !== g.index) : [...picked, g.index])} label={`GPU ${g.index} ${g.name}`} />
            <span>GPU {g.index} {g.name}{g.total_gb != null ? <span className="rz-faint">{` · ${Math.round(g.total_gb)} GB${g.free_gb != null ? `, ${g.free_gb.toFixed(1)} free` : ''}`}</span> : null}</span>
          </label>
        ))}
        <div><button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={listing} onClick={reread}><I.RotateCcw className="rz-icon" aria-hidden />Ask this PC again</button></div>
        <label className="gp-f"><span>Quantization</span>
          <select className="rz-select" value={quant} onChange={(e) => setQuant(e.target.value)}>
            {(quants.length ? quants : ['auto']).map((q) => <option key={q} value={q}>{q}</option>)}
          </select>
        </label>
        <label className="gp-f"><span>Sampling model (empty: the run's own)</span>
          <input className="rz-input" value={model} onChange={(e) => setModel(e.target.value)} placeholder="Path or model name" />
        </label>
        <Err text={c.error} />
      </div>
    </Dialog>
  )
}
