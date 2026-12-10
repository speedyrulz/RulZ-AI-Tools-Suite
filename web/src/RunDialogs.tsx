import { useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { Dialog } from './ui'
import { toast } from './toast'
import { queueAgain } from './trainActions'
import type { QueueAgainAnswer } from './trainTypes'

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

/** Remove records from the list; the job folders and files stay. */
export function RemoveDialog({ ids, hasVast, onClose, onDone }: { ids: string[]; hasVast: boolean; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    try {
      await sendJson('POST', '/api/v1/runs/remove', { ids })
      toast(`${ids.length} ${ids.length === 1 ? 'run is' : 'runs are'} removed from the list.`)
      onDone()
      onClose()
    } catch (e) {
      toast(errText(e), 'error')
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={`Remove ${ids.length} ${ids.length === 1 ? 'run' : 'runs'} from the history?`}
      desc="The job folders and their files are not touched."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--danger" data-autofocus disabled={busy} onClick={go}>Remove</button>
      </>}
    >
      {hasVast && <p className="cv-hint">Runs from vast.ai are removed from this list only: the Fleet tab's record of them and the files you downloaded stay.</p>}
    </Dialog>
  )
}

/** Queue again: the runs' settings go to this PC's queue as new runs. Shows what was queued, what was refused and why. */
export function QueueAgainDialog({ ids, names, onClose, onDone }: { ids: string[]; names: Record<string, string>; onClose: () => void; onDone: () => void }) {
  const [seeds, setSeeds] = useState('')
  const [experiment, setExperiment] = useState('')
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<QueueAgainAnswer | null>(null)
  const [error, setError] = useState('')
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
  const what = ids.length === 1 ? (names[ids[0]] ?? 'this run') : `${ids.length} runs`
  return (
    <Dialog
      title={`Queue ${what} again`}
      desc="A new run goes to this PC's queue for each one, with the same settings."
      onClose={onClose}
      foot={answer ? (
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Close</button>
      ) : (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={busy} onClick={go}>Queue again</button>
        </>
      )}
    >
      {!answer && (
        <div className="tc-dlg">
          <label className="tc-dlg__f"><span>Seeds</span>
            <input className="rz-input" value={seeds} placeholder="Empty: each run's own seed" onChange={(e) => setSeeds(e.target.value)} />
          </label>
          <label className="tc-dlg__f"><span>Experiment name</span>
            <input className="rz-input" value={experiment} placeholder="Empty: none" onChange={(e) => setExperiment(e.target.value)} />
          </label>
          {error && <p className="tc-dlg__err" role="alert">{error}</p>}
        </div>
      )}
      {answer && (
        <div className="tc-dlg" role="status">
          <p>{answer.message}</p>
          <p className="rz-faint">{answer.queued} queued.</p>
          {answer.refused.length > 0 && (
            <ul className="tc-dlg__err">
              {answer.refused.map((r) => <li key={r.id}>{names[r.id] ? `${names[r.id]}: ` : ''}{r.message}</li>)}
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
