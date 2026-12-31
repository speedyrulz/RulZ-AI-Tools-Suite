import { useEffect, useRef, useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { CheckBox, Dialog, useStepFocus } from './ui'
import { toast } from './toast'
import { queueAgain } from './trainActions'
import { sizeText } from './FilesView'
import { KeyHolder } from './remoteModel'
import { againCalls, commitFailure, distinctUploads, LOCAL_ONLY_TEXT, type AgainPlan, type AgainTargets } from './runsParityModel'
import type { QueueAgainAnswer } from './trainTypes'
import {
  deletedText, disposalText, FLEET_KEYS_MAX, mergePlans, planLines, REMOVE_FILES_BATCH, REMOVE_MAX, removeBatches, removedText, skippedText,
  type RemoveFilesAnswer, type RemoveItem, type RemovePlan
} from './runsModel'
import { fleetCalls, removePlanSummary, type RemovePlan as FleetRemovePlan } from './fleetQueueModel'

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

/** Remove runs from the list (records and job folders with no record alike). The job folders and files stay unless
 *  "Also delete the files" is ticked: then the server's plan is shown first (how many folders, how large, where they go,
 *  which stay and why) and only the folders of that plan are deleted. A run that is running is not sent: it stays.
 *  A run on a vast.ai instance (since 4.149.0) is forgotten by the Fleet, 50 at a time; with the files ticked its
 *  downloaded folder goes too (the Fleet's remove plan, each batch confirmed against its own plan's hash). */
export function RemoveDialog({ items, hasVast, onClose, onDone }: { items: RemoveItem[]; hasVast: boolean; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const [files, setFiles] = useState(false)
  const [plan, setPlan] = useState<RemovePlan | null>(null)
  const [fleetPlans, setFleetPlans] = useState<FleetRemovePlan[] | null>(null)
  const [planError, setPlanError] = useState('')
  const [progress, setProgress] = useState('')
  const asked = useRef(false)
  const going = items.filter((it) => !it.running)
  const staying = items.length - going.length
  const salad = going.filter((it) => it.salad).length
  const ids = going.filter((it) => !it.fleet).map((it) => it.id)
  const fleetKeys = going.flatMap((it) => (it.fleet ? [it.fleet] : []))
  const fleetBatches = removeBatches(fleetKeys, FLEET_KEYS_MAX)
  const noPlan: RemovePlan = { runs: [], folders: 0, bytes: 0, disposal: 'none' }
  // the plans are asked for once, when the box is first ticked: counting the files of many runs takes a moment
  const tick = () => {
    const on = !files
    setFiles(on)
    if (!on || asked.current) return
    asked.current = true
    setPlanError('')
    const local = ids.length
      ? Promise.all(removeBatches(ids).map((part) => sendJson<RemovePlan>('POST', '/api/v1/runs/remove-plan', { ids: part }))).then(mergePlans)
      : Promise.resolve(noPlan)
    const fleet = Promise.all(fleetBatches.map((part) => fleetCalls.removePlan(part)))
    Promise.all([local, fleet]).then(([p, f]) => { setPlan(p); setFleetPlans(f) }, (e: unknown) => { asked.current = false; setPlanError(errText(e)) })
  }
  const fleetSum = fleetPlans ? fleetPlans.map(removePlanSummary).reduce((a, b) => ({ removable: a.removable + b.removable.length, mb: a.mb + b.mb }), { removable: 0, mb: 0 }) : null
  const fleetFolders = fleetPlans ? fleetPlans.flatMap((p) => p.runs).filter((r) => !r.skip && r.folder).length : 0
  const finish = (removed: number, skipped: { id: string; why: string }[], failed: { id: string; why: string }[], deleted: { folders: number; bytes: number; recycled: number }, fleetFailed: string[], fleetMb: number) => {
    toast([removedText(removed), deletedText(deleted, sizeText), fleetMb > 0 ? `${Math.round(fleetMb)} MB of downloaded vast.ai files went to the Recycle Bin.` : ''].filter(Boolean).join(' '))
    const left = [...skipped, ...failed]
    if (left.length) toast(skippedText(left, items), 'error')
    if (fleetFailed.length) toast(`${fleetFailed.length} ${fleetFailed.length === 1 ? 'vast.ai run stays' : 'vast.ai runs stay'} in the list. ${fleetFailed.slice(0, 3).join(' ')}${fleetFailed.length > 3 ? ` And ${fleetFailed.length - 3} more.` : ''}`, 'error')
    onDone()
    onClose()
  }
  const go = async () => {
    setBusy(true)
    let removed = 0
    const skipped: { id: string; why: string }[] = []
    const failed: { id: string; why: string }[] = []
    const deleted = { folders: 0, bytes: 0, recycled: 0 }
    const fleetFailed: string[] = []
    let fleetMb = 0
    const withFiles = files && plan !== null
    const tokens: Record<string, string> = {}
    if (withFiles) for (const r of plan.runs) tokens[r.id] = r.token
    const total = ids.length + fleetKeys.length
    const say = () => setProgress(`${removed + failed.length + skipped.length + fleetFailed.length} of ${total}`)
    try {
      const parts = removeBatches(ids, withFiles ? REMOVE_FILES_BATCH : REMOVE_MAX)
      for (const part of parts) {
        if ((withFiles && parts.length > 1) || fleetBatches.length > 1) say()
        const body = withFiles ? { ids: part, files: true, plan: Object.fromEntries(part.map((id) => [id, tokens[id] ?? ''])) } : { ids: part }
        const a = await sendJson<RemoveFilesAnswer>('POST', '/api/v1/runs/remove', body)
        removed += a.removed
        skipped.push(...(a.skipped ?? []))
        failed.push(...(a.failed ?? []))
        if (a.deleted) { deleted.folders += a.deleted.folders; deleted.bytes += a.deleted.bytes; deleted.recycled += a.deleted.recycled }
      }
      // the vast.ai runs: each batch with a start key of its own (one key for one request, kept over a retry)
      if (withFiles && fleetPlans) {
        for (const p of fleetPlans) {
          if (fleetPlans.length > 1) say()
          const r = await fleetCalls.removeRuns(new KeyHolder(), p.runs.map((x) => x.key), p.plan_hash)
          removed += r.removed.length
          fleetFailed.push(...r.failed)
          fleetMb += r.binned_mb ?? 0
        }
      } else {
        for (const part of fleetBatches) {
          if (fleetBatches.length > 1) say()
          const r = await fleetCalls.forgetMany(new KeyHolder(), part)
          removed += r.forgot.length
          fleetFailed.push(...r.failed)
        }
      }
    } catch (e) {
      const why = e instanceof ApiError && e.code === 'changed' ? 'Some vast.ai runs changed since you looked (one began going or downloading, or its folder changed): open Remove again.' : errText(e)
      if (!removed) { toast(why, 'error'); setBusy(false); setProgress(''); return }
      toast(`${[removedText(removed), deletedText(deleted, sizeText)].filter(Boolean).join(' ')} The rest was not: ${why}`, 'error')
      onDone()
      onClose()
      return
    }
    finish(removed, skipped, failed, deleted, fleetFailed, fleetMb)
  }
  const lines = files && plan ? planLines(plan, sizeText) : null
  const deleting = !!(files && ((plan && plan.folders > 0) || fleetFolders > 0))
  const folderCount = (plan?.folders ?? 0) + fleetFolders
  const waiting = files && (!plan || !fleetPlans) && !planError
  return (
    <Dialog
      title={`Remove ${going.length} ${going.length === 1 ? 'run' : 'runs'} from the list?`}
      desc={deleting ? 'Their job folders and files are deleted too.' : 'The job folders and their files are not touched.'}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy || waiting || !going.length} onClick={go}>
          {busy ? `Removing${progress ? ` ${progress}` : ''}` : deleting ? `Remove and delete ${folderCount} ${folderCount === 1 ? 'folder' : 'folders'}` : 'Remove'}
        </button>
      </>}
    >
      <p className="cv-hint">A removed run stays out of the list, also after a restart.{deleting || ids.length <= salad ? '' : ' It shows again when a new run is trained in its folder, and Import old runs brings back every run whose folder is still there.'}</p>
      {staying > 0 && <p className="cv-hint">{staying === 1 ? '1 ticked run is running now and stays in the list.' : `${staying} ticked runs are running now and stay in the list.`}</p>}
      {fleetKeys.length > 0 && <p className="cv-hint">{fleetKeys.length === 1 ? '1 run is' : `${fleetKeys.length} runs are`} on vast.ai: this PC forgets {fleetKeys.length === 1 ? 'it' : 'them'} (GPUs stops listing {fleetKeys.length === 1 ? 'it' : 'them'} too). Nothing on an instance is touched.</p>}
      {hasVast && ids.length > 0 && <p className="cv-hint">Runs downloaded from vast.ai are removed from this list only: the vast.ai record of them (shown on GPUs) and the files you downloaded stay.</p>}
      {salad > 0 && <p className="cv-hint">What came from SaladCloud stays on this PC, in the folder .rulz_salad of your user. Import old runs does not bring back a run from SaladCloud.</p>}
      {going.length > salad && (
        <div className="fq-confirm rd-files">
          <CheckBox checked={files} onChange={busy ? () => undefined : tick} label="Also delete the files of these runs" />
          <span onClick={busy ? undefined : tick}>Also delete the files of these runs (their job folders, with the trained LoRA files in them{fleetKeys.length ? '; for a vast.ai run, the files downloaded to this PC' : ''}).</span>
        </div>
      )}
      {waiting && <p className="cv-hint" role="status">Counting the files of these runs.</p>}
      {files && planError && <p className="cv-hint rd-files__warn" role="alert">The files could not be looked at: {planError} Remove takes the runs off the list only.</p>}
      {lines && fleetPlans && (
        <div className="rd-files__plan" role="status">
          {ids.length > 0 && <p className={plan!.folders ? 'rd-files__warn' : 'cv-hint'}>{lines.deletes}</p>}
          {plan!.folders > 0 && <p className="cv-hint">{disposalText(plan!.disposal)} A LoRA you copied somewhere else (ComfyUI, an upload) is not touched.</p>}
          {ids.length > 0 && lines.kept.map((k) => <p key={k} className="cv-hint">{k}</p>)}
          {fleetKeys.length > 0 && fleetSum && (
            <p className={fleetFolders ? 'rd-files__warn' : 'cv-hint'}>
              {fleetFolders
                ? `${fleetFolders} downloaded vast.ai ${fleetFolders === 1 ? 'folder' : 'folders'} (${Math.round(fleetSum.mb)} MB) go to the Recycle Bin.`
                : 'None of the vast.ai runs has downloaded files on this PC: only the list entry goes.'}
              {fleetSum.removable < fleetKeys.length ? ` ${fleetKeys.length - fleetSum.removable} of them ${fleetKeys.length - fleetSum.removable === 1 ? 'is' : 'are'} left (still going or downloading).` : ''}
            </p>
          )}
        </div>
      )}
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
  const stepBtn = useStepFocus(answer ? 'answer' : plan ? 'plan' : 'form')
  const canQueue = !!plan?.plan && !busy && (!plan.needs_confirm || okUploads)
  const fleetRuns = plan?.runs.length ?? 0
  const foot = answer ? (
    <button ref={stepBtn} type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Close</button>
  ) : plan ? (
    <>
      {uncertain
        ? <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { onDone(); onClose() }}>Close and check the queue</button>
        : <button ref={stepBtn} type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setPlan(null); setError('') }}>Back</button>}
      {plan.plan && (
        <button type="button" className="rz-btn rz-btn--primary" disabled={!canQueue} onClick={commit}>
          {plan.needs_confirm ? 'Upload and queue' : 'Queue on the Fleet'}
        </button>
      )}
    </>
  ) : (
    <>
      <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
      <button ref={stepBtn} type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={busy} onClick={where === 'fleet' ? makePlan : go}>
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

/** Asked before one waiting run is taken out of a queue: nothing keeps its settings, so it cannot be brought back. */
export function RemoveWaitingDialog({ name, queue = 'queue', onClose, onRemove }: { name: string; queue?: 'queue' | 'Fleet queue'; onClose: () => void; onRemove: () => void }) {
  return (
    <Dialog
      title={`Remove ${name} from the ${queue}?`}
      desc="It has not started. To run it later you have to set it up and queue it again."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Keep it</button>
        <button type="button" className="rz-btn rz-btn--danger" onClick={() => { onClose(); onRemove() }}>Remove it</button>
      </>}
    />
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
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Keep them</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={go}>Remove them</button>
      </>}
    />
  )
}
