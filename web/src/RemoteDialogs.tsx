// Dialogs for a run on a vast.ai instance: Stop run (confirmed with the job and instance the page showed; the server answers 202 and the outcome is remote.stop) and Download
// now (which kinds). The same kinds dialog serves the Runs list's past Fleet runs.
import { useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { CheckBox, Dialog } from './ui'
import { toast } from './toast'
import { DEFAULT_KINDS, DOWNLOAD_KINDS, kindsToSend } from './remoteModel'

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')

/** Which parts of the run to download. `send` answers the text to show when it worked, or throws the server's refusal. */
export function DownloadKindsDialog(props: { title: string; send: (kinds: string[]) => Promise<string>; onClose: () => void; onDone?: () => void }) {
  const [picked, setPicked] = useState<string[]>(DEFAULT_KINDS)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const flip = (id: string) => setPicked((p) => {
    if (p.includes(id)) return p.filter((k) => k !== id)
    return id === 'states' ? ['states'] : [...p.filter((k) => k !== 'states'), id]
  })
  const kinds = kindsToSend(picked)
  const go = async () => {
    setBusy(true)
    setError('')
    try {
      toast(await props.send(kinds))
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
      desc="The files are copied from the instance into the Fleet's downloads folder on this PC."
      onClose={props.onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={props.onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={busy || kinds.length === 0} onClick={go}>Download</button>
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
      send={async (kinds) => {
        await sendJson('POST', runPath(id, '/fleet/download'), { kinds })
        return 'The download started. Its progress is on this page.'
      }}
    />
  )
}

/** Stop run: the body repeats the job and instance this page showed; the server checks them against a fresh read. */
export function StopRunDialog(props: { id: string; job: string; instance: number | null; label: string | null; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const where = props.instance != null ? `instance ${props.instance}${props.label ? ` (${props.label})` : ''}` : 'its instance'
  const go = async () => {
    if (props.instance == null) return
    setBusy(true)
    setError('')
    try {
      const r = await sendJson<{ message?: string } | null>('POST', runPath(props.id, '/fleet/stop'), { confirm: true, job: props.job, instance: props.instance })
      toast(r?.message ?? 'Stop requested. It goes to the instance now; this page shows how it went.')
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
      desc="The trainer saves the LoRA after the current step, then ends the run."
      onClose={props.onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={props.onClose}>Keep running</button>
        <button type="button" className="rz-btn rz-btn--danger" data-autofocus disabled={busy || props.instance == null} onClick={go}>Stop run</button>
      </>}
    >
      {error && <p className="tc-dlg__err" role="alert">{error}</p>}
    </Dialog>
  )
}
