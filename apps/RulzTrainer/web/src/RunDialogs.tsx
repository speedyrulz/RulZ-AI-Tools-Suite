import { useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { Dialog } from './ui'
import { toast } from './toast'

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
