// Dialogs of the Fleet queue (docs/new-ui-contract-p6-fleet.md): clear it, add to it (plan, uploads, add), and the
// actions on past Fleet runs (forget, remove with downloaded files). Every post that needs a start key sends one per press.
import { useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { Dialog, CheckBox, useStepFocus } from './ui'
import { toast } from './toast'
import { draftRef } from './SendDialog'
import { KeyHolder } from './remoteModel'
import {
  fleetCalls, planSummary, removePlanSummary, type FleetPastRun, type FleetPlan, type FleetQueue, type PlanSource, type RemovePlan
} from './fleetQueueModel'
import { sizeText } from './FilesView'

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

// ---------------------------------------------------------------- clear

/** Remove every waiting run: confirms with the count the person saw; 409 `changed` reloads and asks again. */
export function ClearFleetQueueDialog({ seen, onClose, onChanged, onDone }: { seen: number; onClose: () => void; onChanged: () => void; onDone: (q: FleetQueue) => void }) {
  const keys = useRef(new KeyHolder())
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const go = async () => {
    setBusy(true)
    setError('')
    try {
      const r = await fleetCalls.clear(keys.current, seen)
      toast(`${r.cleared} waiting ${r.cleared === 1 ? 'run is' : 'runs are'} removed from the Fleet queue.`)
      onDone(r)
      onClose()
    } catch (e) {
      if (e instanceof ApiError && e.code === 'changed') {
        setError(`${e.message} The queue changed while this was open: it is shown again, look at it and press Clear again.`)
        onChanged()
        onClose()
        toast('The Fleet queue changed while you were looking. Check it, then press Clear again.', 'error')
        return
      }
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={`Remove ${seen} waiting ${seen === 1 ? 'run' : 'runs'} from the Fleet queue?`}
      desc="Runs already sent to an instance keep going."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Keep them</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={go}>Remove them</button>
      </>}
    >
      {error && <p className="tc-dlg__err" role="alert">{error}</p>}
    </Dialog>
  )
}

// ---------------------------------------------------------------- add

type SourceKind = 'draft' | 'run' | 'file'

/** Plan, then add: nothing is queued until the entries (and the files of this PC to upload) are confirmed. */
export function AddFleetDialog(props: { queue: FleetQueue | null; pastKey?: string; onClose: () => void; onDone: (q: FleetQueue) => void; onRefresh?: () => void }) {
  const [source, setSource] = useState<SourceKind>(props.pastKey ? 'run' : 'draft')
  const [past, setPast] = useState<FleetPastRun[]>([])
  const [run, setRun] = useState(props.pastKey ?? '')
  const [path, setPath] = useState('')
  const [job, setJob] = useState('')
  const [set, setSet] = useState('')
  const [instance, setInstance] = useState('')
  const [push, setPush] = useState('')
  const [split, setSplit] = useState(false)
  const [parts, setParts] = useState('0')
  const [plan, setPlan] = useState<FleetPlan | null>(null)
  const [okUploads, setOkUploads] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const keys = useRef(new KeyHolder())
  /** An add got no answer: it may have gone through, so only the same add (same key) or a look at the queue is allowed. */
  const [uncertain, setUncertain] = useState(false)
  const instances = (props.queue?.instances ?? []).filter((i) => i.state !== 'gone')

  useEffect(() => {
    if (source !== 'run' || past.length) return
    let dead = false
    fleetCalls.pastRuns().then((r) => { if (!dead) setPast(r.runs) }, (e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [source, past.length])

  const sourceBody = async (): Promise<PlanSource | string> => {
    if (source === 'run') return run ? { source: 'run', run } : 'Pick a past run.'
    if (source === 'file') return path.trim() ? { source: 'file', path: path.trim() } : 'Type the path of a config file.'
    // what was typed on the Train page goes first; it throws the words to show when an edit could not be saved
    const d = await draftRef()
    return d ? { source: 'draft', id: d.id, rev: d.rev } : 'The Train page settings are not loaded yet. Open the Train page once, then try again.'
  }
  const makePlan = async () => {
    setError('')
    setBusy(true)
    try {
      const src = await sourceBody()
      if (typeof src === 'string') {
        setError(src)
        return
      }
      const n = Number(parts)
      const p = await fleetCalls.plan(src, {
        job, set, instance: instance ? Number(instance) : null, push: push.split('\n'), split, parts: split && Number.isInteger(n) && n > 0 ? n : 0
      })
      keys.current = new KeyHolder() // a new plan is a new press: its own start key
      setPlan(p)
      setOkUploads(false)
    } catch (e) {
      setError(e instanceof ApiError && e.code === 'changed' ? `${e.message} The settings on the Train page changed: press Plan again.` : errText(e))
    } finally {
      setBusy(false)
    }
  }
  const add = async () => {
    if (!plan) return
    setError('')
    setBusy(true)
    try {
      const r = await fleetCalls.add(keys.current, plan)
      setUncertain(false)
      toast(`${r.queued.length} ${r.queued.length === 1 ? 'run is' : 'runs are'} added to the Fleet queue.`)
      ;(r.notes ?? []).forEach((n) => toast(n, 'info'))
      props.onDone(r)
      props.onClose()
    } catch (e) {
      if (!(e instanceof ApiError)) {
        setUncertain(true)
        setError('No answer came, so the first add may have gone through. Press Add again to send the same add safely, or close this and look at the Fleet queue.')
      } else if (e.code === 'plan_gone') {
        setPlan(null)
        setError('That plan has expired or was already used. Plan again.')
      } else setError(errText(e)) // 409 refused / confirm_uploads, 502 unreachable: the plan is kept, a new press retries
    } finally {
      setBusy(false)
    }
  }
  const stepBtn = useStepFocus(!!plan)
  const canAdd = !!plan && !busy && (!plan.needs_confirm || okUploads)
  const entryText = useMemo(() => (plan ? planSummary(plan) : ''), [plan])
  return (
    <Dialog
      title="Add to the Fleet queue"
      desc={plan ? 'Nothing is queued yet. Look at what will be added, then confirm.' : 'The runs wait in the Fleet queue until an instance can take them.'}
      onClose={props.onClose}
      foot={plan ? (
        <>
          {uncertain
            ? <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { props.onRefresh?.(); props.onClose() }}>Close and check the queue</button>
            : <button ref={stepBtn} type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setPlan(null); setError('') }}>Back</button>}
          <button type="button" className="rz-btn rz-btn--primary" disabled={!canAdd} onClick={add}><I.ListPlus className="rz-icon" aria-hidden />Add to Fleet queue</button>
        </>
      ) : (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={props.onClose}>Cancel</button>
          <button ref={stepBtn} type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={busy} onClick={makePlan}>Plan</button>
        </>
      )}
    >
      {!plan && (
        <div className="tc-dlg fq-form">
          <label className="tc-dlg__f"><span>Settings from</span>
            <select className="rz-select" value={source} onChange={(e) => setSource(e.target.value as SourceKind)}>
              <option value="draft">The settings on the Train page</option>
              <option value="run">A past Fleet run</option>
              <option value="file">A config file</option>
            </select>
          </label>
          {source === 'run' && (
            <label className="tc-dlg__f"><span>Past run</span>
              <select className="rz-select" value={run} onChange={(e) => setRun(e.target.value)} aria-label="Past run">
                <option value="">Pick a run</option>
                {past.map((r) => <option key={r.key} value={r.key}>{`${r.job}, instance ${r.instance ?? '?'}, ${r.state}`}</option>)}
              </select>
            </label>
          )}
          {source === 'file' && (
            <label className="tc-dlg__f"><span>Config file (YAML or JSON)</span>
              <input className="rz-input" value={path} placeholder="C:\configs\my_run.yaml" spellCheck={false} onChange={(e) => setPath(e.target.value)} />
            </label>
          )}
          <label className="tc-dlg__f"><span>Job name</span>
            <input className="rz-input" value={job} placeholder="Empty: the settings' own name" onChange={(e) => setJob(e.target.value)} />
          </label>
          <label className="tc-dlg__f"><span>Changes, one KEY=VALUE per line</span>
            <textarea className="rz-input tl-text" rows={2} value={set} placeholder="learning_rate=0.0002" spellCheck={false} onChange={(e) => setSet(e.target.value)} />
          </label>
          <label className="tc-dlg__f"><span>Run on</span>
            <select className="rz-select" value={instance} onChange={(e) => setInstance(e.target.value)} aria-label="Run on">
              <option value="">Any instance</option>
              {instances.map((i) => <option key={i.id} value={i.id}>{`Instance ${i.id}${i.label ? `, ${i.label}` : ''}${i.gpu ? ` (${i.gpu})` : ''}`}</option>)}
            </select>
          </label>
          <label className="tc-dlg__f"><span>Dataset folders of this PC to send first, one per line</span>
            <textarea className="rz-input tl-text" rows={2} value={push} placeholder="F:\datasets\my_set" spellCheck={false} onChange={(e) => setPush(e.target.value)} />
          </label>
          <div className="fq-split">
            <CheckBox checked={split} onChange={() => setSplit(!split)} label="Split a race over several instances" />
            <span>Split a race over instances</span>
            {split && (
              <label className="tc-dlg__f fq-parts"><span>Parts (0: one per instance)</span>
                <input className="rz-input" inputMode="numeric" value={parts} onChange={(e) => setParts(e.target.value.replace(/[^0-9]/g, ''))} />
              </label>
            )}
          </div>
          {error && <p className="tc-dlg__err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        </div>
      )}
      {plan && (
        <div className="tc-dlg" role="status">
          <p>{entryText}</p>
          <ul className="fq-plan">
            {plan.entries.map((e) => (
              <li key={e.id}>
                <b>{e.job}</b>
                <span className="rz-faint">{[e.instance ? `instance ${e.instance}` : 'any instance', e.steps ? `${e.steps.toLocaleString('en-US')} steps` : '', e.group ? `part of ${e.group}` : ''].filter(Boolean).join(' · ')}</span>
              </li>
            ))}
          </ul>
          {plan.uploads.length > 0 && (
            <div className="fq-uploads">
              <p><b>Files of this PC that will be uploaded first</b> <span className="rz-faint">({plan.upload_text})</span></p>
              <ul>
                {plan.uploads.map((u) => <li key={u.path}><span className="fq-path">{u.path}</span> <span className="rz-faint">{u.kind}, {sizeText(u.size)}</span></li>)}
              </ul>
              <div className="fq-confirm">
                <CheckBox checked={okUploads} onChange={() => setOkUploads(!okUploads)} label="Upload these files" />
                <span>Upload these files and folders to the instance that takes the run.</span>
              </div>
            </div>
          )}
          {error && <p className="tc-dlg__err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        </div>
      )}
    </Dialog>
  )
}

// ---------------------------------------------------------------- past Fleet runs

/** Forget: the Fleet stops tracking the run; the files stay. */
export function ForgetRunDialog({ keyName, name, onClose, onDone }: { keyName: string; name: string; onClose: () => void; onDone: () => void }) {
  const keys = useRef(new KeyHolder())
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    try {
      await fleetCalls.forget(keys.current, keyName)
      toast(`${name} is forgotten. Its downloaded files stay.`)
      onDone()
      onClose()
    } catch (e) {
      toast(errText(e), 'error')
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={`Forget ${name}?`}
      desc="The Fleet stops keeping this run's record. Files already downloaded to this PC are not touched."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={go}>Forget it</button>
      </>}
    />
  )
}

/** Remove with downloaded files: the plan is read first and its hash is sent with the confirm (409 `changed`: nothing removed). */
export function RemoveFleetRunsDialog({ runKeys, onClose, onDone }: { runKeys: string[]; onClose: () => void; onDone: () => void }) {
  const holder = useRef(new KeyHolder())
  const [plan, setPlan] = useState<RemovePlan | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const readPlan = async () => {
    setError('')
    try {
      setPlan(await fleetCalls.removePlan(runKeys))
    } catch (e) {
      setError(errText(e))
    }
  }
  useEffect(() => {
    void readPlan()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const sum = plan ? removePlanSummary(plan) : null
  const go = async () => {
    if (!plan || !sum) return
    setBusy(true)
    setError('')
    try {
      // the hash covers every run the plan was made for (skipped ones too): send exactly those keys
      const r = await fleetCalls.removeRuns(holder.current, plan.runs.map((x) => x.key), plan.plan_hash)
      toast(`${r.removed.length} ${r.removed.length === 1 ? 'run is' : 'runs are'} removed${r.binned_mb ? `, ${Math.round(r.binned_mb)} MB went to the Recycle Bin` : ''}.`)
      r.failed.forEach((f) => toast(f, 'error'))
      onDone()
      onClose()
    } catch (e) {
      if (e instanceof ApiError && e.code === 'changed') {
        await readPlan()
        setError('The files changed while this was open. Look at the new list, then confirm again.')
      } else setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={`Remove ${runKeys.length} ${runKeys.length === 1 ? 'run' : 'runs'} and ${runKeys.length === 1 ? 'its' : 'their'} downloaded files?`}
      desc="The record goes and the downloaded folder moves to the Recycle Bin. Nothing on the instance is touched."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy || !sum || sum.removable.length === 0} onClick={go}>Remove</button>
      </>}
    >
      <div className="tc-dlg">
        {!plan && !error && <p className="rz-faint">Reading what would be removed.</p>}
        {sum && (
          <>
            {sum.removable.length > 0 && <p>{sum.removable.length} {sum.removable.length === 1 ? 'run' : 'runs'}, about {Math.round(sum.mb)} MB of downloaded files.</p>}
            <ul className="fq-plan">
              {plan?.runs.map((r) => (
                <li key={r.key}><b>{r.job}</b><span className="rz-faint">{r.skip ? `kept: ${r.skip}` : `${Math.round(r.mb)} MB`}</span></li>
              ))}
            </ul>
          </>
        )}
        {error && <p className="tc-dlg__err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}
