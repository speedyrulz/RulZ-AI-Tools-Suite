// Dialogs for a run on a vast.ai instance: Stop run (confirmed with the job and instance the page showed; the server answers 202 and the outcome is remote.stop) and Download
// now (which kinds, and where to: this PC or Google Drive). The same kinds dialog serves the Runs list's past Fleet runs.
import { useEffect, useState } from 'react'
import { ApiError, getJson, runPath, sendJson } from './api'
import { CheckBox, Dialog } from './ui'
import { toast } from './toast'
import { DEFAULT_KINDS, DOWNLOAD_KINDS, kindsToSend, onSalad, SALAD_STOP_COST, worded } from './remoteModel'
import { DESTINATION_LABELS, DRIVE_KINDS, STATES_DRIVE_ONLY } from './gpusModel'
import type { Destination, DriveAnswer } from './gpusModel'
import { AppLink } from './components'
import { placeHref } from './router'
import * as I from './icons'

const DESC: Record<Destination, string> = {
  pc: "The files are copied from the instance into the Fleet's downloads folder on this PC.",
  drive: 'The files go from the instance straight to Google Drive, into the folder RulZ AI Trainer. They do not pass through this PC.',
  both: "The files are copied into the Fleet's downloads folder on this PC, and sent from the instance straight to Google Drive."
}

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')

/** Which parts of the run to download, and where to once Google Drive was connected. `send` answers the text to show when
 * it worked, or throws the server's refusal. */
export function DownloadKindsDialog(props: { title: string; send: (kinds: string[], to: Destination) => Promise<string>; onClose: () => void; onDone?: () => void }) {
  const [picked, setPicked] = useState<string[]>(DEFAULT_KINDS)
  const [to, setTo] = useState<Destination>('pc')
  const [drive, setDrive] = useState<DriveAnswer | null>(null)
  useEffect(() => {
    getJson<DriveAnswer>('/api/v1/fleet/drive').then((d) => setDrive(d), () => setDrive(null))
  }, [])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const flip = (id: string) => setPicked((p) => {
    if (p.includes(id)) return p.filter((k) => k !== id)
    return id === 'states' ? ['states'] : [...p.filter((k) => k !== 'states'), id]
  })
  const kinds = kindsToSend(picked)
  // Save to: only once Drive was connected (someone who never does sees no change), only for kinds that can go there
  const used = !!drive && !!drive.state && drive.state !== 'off'
  const canDrive = kinds.length > 0 && kinds.every((k) => DRIVE_KINDS.includes(k))
  const where: Destination = used && canDrive && drive.connected ? to : 'pc'
  const go = async () => {
    setBusy(true)
    setError('')
    try {
      toast(await props.send(kinds, where))
      props.onDone?.()
      props.onClose()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={props.title}
      desc={DESC[where]}
      onClose={props.onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={props.onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={busy || kinds.length === 0} onClick={go}>{where === 'drive' ? 'Send to Google Drive' : 'Download'}</button>
      </>}
    >
      <div className="tc-dlg">
        <div className="rm-kinds" role="group" aria-label="What to download">
          {DOWNLOAD_KINDS.map((k) => (
            <div key={k.id} className="rm-kind">
              <CheckBox checked={picked.includes(k.id)} onChange={() => flip(k.id)} label={k.label} />
              <span><b>{k.label}</b> <span className="rz-faint">{k.help}</span></span>
            </div>
          ))}
        </div>
        {used && canDrive && (
          <>
            <label className="gp-f"><span>Save to</span>
              <select className="rz-select" value={where} disabled={!drive.connected} onChange={(e) => setTo(e.target.value as Destination)}>
                {(Object.keys(DESTINATION_LABELS) as Destination[]).map((v) => <option key={v} value={v}>{DESTINATION_LABELS[v]}</option>)}
              </select>
            </label>
            {!drive.connected && <p className="gp-small rz-muted">Google Drive is not connected. Connect it on the <AppLink href={placeHref('gpus')} className="rz-link">GPUs page</AppLink>, under Automation.</p>}
          </>
        )}
        {used && !canDrive && drive.connected && kinds.length > 0 && <p className="gp-small rz-muted">Logs and probe pictures always go to this PC. Untick them to choose Google Drive.</p>}
        {where === 'drive' && kinds.includes('states') && <p className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden /><span>{STATES_DRIVE_ONLY}</span></p>}
        {error && <p className="tc-dlg__err" role="alert">{error}</p>}
      </div>
    </Dialog>
  )
}

/** Download now for the run page: POST /runs/{id}/fleet/download. */
export function RunDownloadDialog({ id, onClose, onDone }: { id: string; onClose: () => void; onDone: () => void }) {
  return (
    <DownloadKindsDialog
      title="Download from the instance"
      onClose={onClose}
      onDone={onDone}
      send={async (kinds, to) => {
        await sendJson('POST', runPath(id, '/fleet/download'), to === 'pc' ? { kinds } : { kinds, to })
        return to === 'drive' ? 'The upload to Google Drive started. Its progress is on this page.' : 'The download started. Its progress is on this page.'
      }}
    />
  )
}

/** Stop run: the body repeats the job and instance this page showed; the server checks them against a fresh read. */
export function StopRunDialog(props: { id: string; job: string; instance: number | string | null; label: string | null; /** SaladCloud: its machine ends with it. */ ends?: boolean; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const salad = onSalad(props)
  const where = salad ? 'SaladCloud' : props.instance != null ? `instance ${props.instance}${props.label ? ` (${props.label})` : ''}` : 'its instance'
  const go = async () => {
    if (props.instance == null) return
    setBusy(true)
    setError('')
    try {
      const r = await sendJson<{ message?: string } | null>('POST', runPath(props.id, '/fleet/stop'), { confirm: true, job: props.job, instance: props.instance })
      toast(worded(r?.message ?? 'Stop requested. It goes to the instance now; this page shows how it went.', salad))
      props.onDone()
      props.onClose()
    } catch (e) {
      // 409 confirm / state / busy and 502 refused: the server's own text says why; nothing was done
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      title={`Stop ${props.job} on ${where}?`}
      desc={salad ? (props.ends ? SALAD_STOP_COST : 'The run saves and stops. This app did not order the machine, so it goes on and costs money until you stop it on the GPUs page.') : 'The trainer saves the LoRA after the current step, then ends the run.'}
      onClose={props.onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={props.onClose}>Keep running</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy || props.instance == null} onClick={go}>Stop run</button>
      </>}
    >
      {error && <p className="tc-dlg__err" role="alert">{error}</p>}
    </Dialog>
  )
}
