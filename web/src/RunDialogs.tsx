import { useEffect, useRef, useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { CheckBox, Dialog } from './ui'
import { toast } from './toast'
import { queueAgain } from './trainActions'
import { sizeText } from './FilesView'
import { KeyHolder } from './remoteModel'
import { againCalls, commitFailure, distinctUploads, LOCAL_ONLY_TEXT, type AgainPlan, type AgainTargets } from './runsParityModel'
import type { QueueAgainAnswer } from './trainTypes'
import { removeBatches, removedText, skippedText, type RemoveAnswer, type RemoveItem } from './runsModel'

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')

/** Name one record ("" gives the job name and date back). */
export function RenameDialog({ id, current, onClose, onDone }: { id: string; current: string; onClose: () => void; onDone: () => void }) {
  const [name, setName] = useState(current)
  const [busy, setBusy] = useState(false)
  const save = async () => {
    setBusy(true)
    try {
      await sendJson('PATCH', runPath(id), { label: name.trim() })
      toast(name.trim() ? 'The run is renamed.' : 'The run has its job name and date back.')
      onDone()
      onClose()
    } catch (e) {
      toast(errText(e), 'error')
      setBusy(false)
    }
  }
  return (
    <Dialog
      title="Name this run"
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={save}>Save</button>
      </>}
    >
      <label className="mv-f"><span className="rz-faint">Name</span>
        <input className="rz-input" data-autofocus value={name} placeholder="Empty: the job name and date" onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') save() }} />
      </label>
    </Dialog>
  )
}

/** Remove runs from the list (records and job folders with no record alike); the job folders and files stay. A run
 *  that is running is not sent: it stays, and the dialog says so. */
export function RemoveDialog({ items, hasVast, onClose, onDone }: { items: RemoveItem[]; hasVast: boolean; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const going = items.filter((it) => !it.running)
  const staying = items.length - going.length
  const go = async () => {
    setBusy(true)
    let removed = 0
    const skipped: { id: string; why: string }[] = []
    try {
      for (const ids of removeBatches(going.map((it) => it.id))) {
        const a = await sendJson<RemoveAnswer>('POST', '/api/v1/runs/remove', { ids })
        removed += a.removed
        skipped.push(...(a.skipped ?? []))
      }
    } catch (e) {
      toast(removed ? `${removedText(removed)} The rest was not: ${errText(e)}` : errText(e), 'error')
      if (removed) { onDone(); onClose() } else setBusy(false)
      return
    }
    toast(removedText(removed))
    if (skipped.length) toast(skippedText(skipped, items), 'error')
    onDone()
    onClose()
  }
  return (
    <Dialog
      title={`Remove ${going.length} ${going.length === 1 ? 'run' : 'runs'} from the list?`}
      desc="The job folders and their files are not touched."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--danger" data-autofocus disabled={busy || !going.length} onClick={go}>{busy ? 'Removing' : 'Remove'}</button>
      </>}
    >
      <p className="cv-hint">A removed run stays out of the list, also after a restart. It shows again when a new run is trained in its folder, and Import old runs brings back every run whose folder is still there.</p>
      {staying > 0 && <p className="cv-hint">{staying === 1 ? '1 ticked run is running now and stays in the list.' : `${staying} ticked runs are running now and stay in the list.`}</p>}
      {hasVast && <p className="cv-hint">Runs from vast.ai are removed from this list only: the vast.ai record of them (shown on GPUs) and the files you downloaded stay.</p>}
    </Dialog>
  )
}

/**
 * Queue again: the runs' settings go to this PC's queue, or (when the Fleet has instances, from a browser on this PC) to
 * the Fleet's. On the Fleet nothing is queued by the first press: it makes a plan, shows each run, the files of this PC
 * it would upload (with sizes) and the runs it refuses, and queues exactly that plan after the confirm. Shows what was
 * queued, what was refused and why.
 */
export function QueueAgainDialog({ ids, names, vast = false, onClose, onDone }: { ids: string[]; names: Record<string, string>; vast?: boolean; onClose: () => void; onDone: () => void }) {
  const [seeds, setSeeds] = useState('')
  const [experiment, setExperiment] = useState('')
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<QueueAgainAnswer | null>(null)
  const [error, setError] = useState('')
  const [targets, setTargets] = useState<AgainTargets | null>(null)
  /** What the person picked; null until they pick (the default: the Fleet for a vast.ai run, else this PC). */
  const [pick, setPick] = useState<'pc' | 'fleet' | null>(null)
  const [plan, setPlan] = useState<AgainPlan | null>(null)
  const [okUploads, setOkUploads] = useState(false)
  const [uncertain, setUncertain] = useState(false)
  const keys = useRef(new KeyHolder())
  useEffect(() => {
    let dead = false
    againCalls.targets().then((t) => { if (!dead) setTargets(t) }, () => undefined) // (no answer: This PC only)
    return () => { dead = true }
  }, [])
  const fleetOffered = !!targets?.fleet
  const fleetOk = fleetOffered && !!targets?.local
  const where: 'pc' | 'fleet' = fleetOk ? (pick ?? (vast ? 'fleet' : 'pc')) : 'pc'
  const go = async () => {
    setBusy(true)
    setError('')
    try {
      const r = await queueAgain(ids, seeds.trim(), experiment.trim())
      setAnswer(r)
      if (r.queued > 0) onDone()
    } catch (e) {
      setError(errText(e))
    }
    setBusy(false)
  }
  const makePlan = async () => {
    setBusy(true)
    setError('')
    try {
      const p = await againCalls.plan(ids, seeds.trim(), experiment.trim())
      keys.current = new KeyHolder() // a new plan is a new press: its own start key
      setPlan(p)
      setOkUploads(false)
      setUncertain(false)
    } catch (e) {
      setError(errText(e))
    }
    setBusy(false)
  }
  const commit = async () => {
    if (!plan || !plan.plan) return
    setBusy(true)
    setError('')
    try {
      const r = await againCalls.commit(keys.current, plan)
      setUncertain(false)
      setAnswer({ ...r, refused: r.refused.map((x) => ({ id: x.id ?? '', message: x.message })) })
      if (r.queued > 0) onDone()
    } catch (e) {
      const f = commitFailure(e)
      setUncertain(f.uncertain)
      if (f.replan) setPlan(null)
      setError(f.text)
    }
    setBusy(false)
  }
  const what = ids.length === 1 ? (names[ids[0]] ?? 'this run') : `${ids.length} runs`
  const label = (id: string | null) => (id && names[id] ? `${names[id]}: ` : '')
  const uploads = plan ? distinctUploads(plan) : []
  const canQueue = !!plan?.plan && !busy && (!plan.needs_confirm || okUploads)
  const fleetRuns = plan?.runs.length ?? 0
  const foot = answer ? (
    <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Close</button>
  ) : plan ? (
    <>
      {uncertain
        ? <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { onDone(); onClose() }}>Close and check the queue</button>
        : <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setPlan(null); setError('') }}>Back</button>}
      {plan.plan && (
        <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={!canQueue} onClick={commit}>
          {plan.needs_confirm ? 'Upload and queue' : 'Queue on the Fleet'}
        </button>
      )}
    </>
  ) : (
    <>
      <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
      <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={busy} onClick={where === 'fleet' ? makePlan : go}>
        {where === 'fleet' ? 'Plan on the Fleet' : 'Queue again'}
      </button>
    </>
  )
  return (
    <Dialog
      title={`Queue ${what} again`}
      desc={plan && !answer
        ? 'Nothing is queued yet. Look at what will be queued on the Fleet, then confirm.'
        : where === 'fleet' ? "A new run waits in the Fleet's queue for each one, with the same settings." : "A new run goes to this PC's queue for each one, with the same settings."}
      onClose={onClose}
      foot={foot}
    >
      {!answer && !plan && (
        <div className="tc-dlg">
          <label className="tc-dlg__f"><span>Seeds</span>
            <input className="rz-input" value={seeds} placeholder="Empty: each run's own seed" onChange={(e) => setSeeds(e.target.value)} />
          </label>
          <label className="tc-dlg__f"><span>Experiment name</span>
            <input className="rz-input" value={experiment} placeholder="Empty: none" onChange={(e) => setExperiment(e.target.value)} />
          </label>
          {fleetOffered && (
            <label className="tc-dlg__f"><span>Queue on</span>
              <select className="rz-select" aria-label="Queue on" value={where} onChange={(e) => setPick(e.target.value === 'fleet' ? 'fleet' : 'pc')}>
                <option value="pc">This PC</option>
                <option value="fleet" disabled={!fleetOk}>{fleetOk ? 'Fleet' : `Fleet (${LOCAL_ONLY_TEXT.replace(/\.$/, '').toLowerCase()})`}</option>
              </select>
            </label>
          )}
          {fleetOffered && where === 'fleet' && (
            <p className="cv-hint">
              On the Fleet the first idle instance takes each run and reads its settings there, so the dataset and model folders in them must exist on the instance.
              A file this computer sent for the run before goes along again only after you confirm the list it asks about.
            </p>
          )}
          {error && <p className="tc-dlg__err" role="alert">{error}</p>}
        </div>
      )}
      {!answer && plan && (
        <div className="tc-dlg" role="status">
          <p>{fleetRuns === 0 ? 'No run can be queued on the Fleet.' : `${fleetRuns} ${fleetRuns === 1 ? 'run' : 'runs'} will be queued on the Fleet${uploads.length ? `, and ${plan.upload_text} of this PC will be uploaded first.` : '.'}`}</p>
          {fleetRuns > 0 && (
            <ul className="fq-plan">
              {plan.runs.map((r, i) => (
                <li key={`${r.job}:${i}`}>
                  <b>{r.job}</b>
                  <span className="rz-faint">{[r.id && names[r.id] ? `from ${names[r.id]}` : '', r.uploads.length ? `${r.upload_text} to upload` : ''].filter(Boolean).join(' · ')}</span>
                </li>
              ))}
            </ul>
          )}
          {uploads.length > 0 && (
            <div className="fq-uploads">
              <p><b>Files of this PC that will be uploaded first</b> <span className="rz-faint">({plan.upload_text})</span></p>
              <ul>
                {uploads.map((u) => <li key={u.path}><span className="fq-path">{u.path}</span> <span className="rz-faint">{u.kind}, {sizeText(u.size)}</span></li>)}
              </ul>
              <div className="fq-confirm">
                <CheckBox checked={okUploads} onChange={() => setOkUploads(!okUploads)} label="Upload these files" />
                <span>Upload these files and folders to the instance that takes each run.</span>
              </div>
            </div>
          )}
          {plan.refused.length > 0 && (
            <>
              <p><b>Not queued</b></p>
              <ul className="tc-dlg__err">
                {plan.refused.map((r, i) => <li key={`${r.id}:${i}`}>{label(r.id)}{r.message}</li>)}
              </ul>
            </>
          )}
          {error && <p className="tc-dlg__err" role="alert">{error}</p>}
        </div>
      )}
      {answer && (
        <div className="tc-dlg" role="status">
          <p>{answer.message}</p>
          <p className="rz-faint">{answer.queued} queued.</p>
          {answer.refused.length > 0 && (
            <ul className="tc-dlg__err">
              {answer.refused.map((r, i) => <li key={`${r.id}:${i}`}>{label(r.id)}{r.message}</li>)}
            </ul>
          )}
        </div>
      )}
    </Dialog>
  )
}

export function ClearQueueDialog({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    try {
      await sendJson('POST', '/api/v1/queue/clear')
      toast('Every waiting run is removed from the queue.')
      onDone()
      onClose()
    } catch (e) {
      toast(errText(e), 'error')
      setBusy(false)
    }
  }
  return (
    <Dialog
      title="Remove every waiting run?"
      desc="The running one keeps going."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Keep them</button>
        <button type="button" className="rz-btn rz-btn--danger" data-autofocus disabled={busy} onClick={go}>Remove them</button>
      </>}
    />
  )
}
