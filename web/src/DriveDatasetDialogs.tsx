// The dialogs of datasets in Google Drive (docs/drive-to-rentals-contract.md, section 14): Save and Save again, the
// password this PC keeps for a zip, and Remove. A password goes with its request and is never kept or shown.
import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, sendJson } from './api'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import { PlanDialog } from './DatasetParts'
import { driveJobId } from './driveDataset'
import {
  HF_REMOTE_NOTE, bytesText, dsPath, errText, type DatasetDrive, type DriveJobAnswer, type DriveRemoveAnswer, type DriveRemovePlan
} from './datasetModel'

export const LOST_PASSWORD = 'A lost password cannot be recovered.'
export const LINK_READABLE = 'Without a password, anyone who gets the temporary link while an instance downloads the zip can open it.'

type Mode = 'keep' | 'new' | 'none'

const Field = ({ label, value, onChange, onEnter, focus }: { label: string; value: string; onChange: (v: string) => void; onEnter: () => void; focus?: boolean }) => (
  <label className="ds-f"><span>{label}</span>
    <input className="rz-input" type="password" autoComplete="new-password" data-autofocus={focus || undefined} value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') onEnter() }} />
  </label>
)

/** Save (no zip yet: an optional password, typed twice) and Save again (keep, change or remove the password). */
export function DriveSaveDialog({ id, name, drive, same, local, onClose, onStarted }: {
  id: string; name: string; drive: DatasetDrive | null; /** Nothing changed since the zip was made. */ same: boolean; local: boolean; onClose: () => void; onStarted: (jobId: string) => void
}) {
  const first = !drive
  const cannotKeep = !!drive?.missing_password
  const [mode, setMode] = useState<Mode>(first || cannotKeep || same ? 'new' : 'keep')
  const [pw, setPw] = useState('')
  const [again, setAgain] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const going = useRef(false)
  const typing = mode === 'new'
  const open = typing ? first && !pw : mode === 'none' || !drive?.encrypted
  const reason = !typing ? null
    : pw !== again ? (again ? 'The two passwords are not the same.' : 'Type the password a second time.')
      : !first && !pw ? 'Type the new password twice.' : null
  const forget = () => { setPw(''); setAgain('') }
  const close = () => { if (!busy) { forget(); onClose() } }
  const go = async () => {
    if (going.current || reason) return
    going.current = true
    setBusy(true)
    setError(null)
    try {
      // left out: the zip keeps the password it has; "": no password
      const body = mode === 'keep' ? {} : { password: mode === 'none' ? '' : pw }
      const r = await sendJson<DriveJobAnswer>('POST', dsPath(id, '/drive'), body)
      if (r.remote_note) toast(r.remote_note, 'info')
      forget()
      onStarted(driveJobId(r))
    } catch (e) {
      setError(errText(e))
      setBusy(false)
      going.current = false
    }
  }
  const modes: { id: Mode; label: string; off?: boolean }[] = [
    { id: 'keep', label: drive?.encrypted ? 'Keep the password' : 'No password, as now', off: cannotKeep },
    { id: 'new', label: drive?.encrypted ? 'Change the password' : 'Add a password' },
    ...(drive?.encrypted ? [{ id: 'none' as Mode, label: 'Remove the password' }] : [])
  ]
  return (
    <Dialog title={first ? 'Save to Google Drive' : 'Save again to Google Drive'} desc={`Makes a zip of the folder "${name}" and uploads it to your Google Drive.`} onClose={close}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={close}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !!reason} title={reason ?? undefined} onClick={() => { void go() }}>{first ? 'Save to Google Drive' : 'Save again'}</button>
      </>}>
      <div className="dsd-form">
        {!first && (
          <div className="ds-tabs" role="group" aria-label="Password">
            {modes.map((m) => <button key={m.id} type="button" className="rz-chip" aria-pressed={mode === m.id} disabled={m.off} onClick={() => { setMode(m.id); forget() }}>{mode === m.id && <I.Check className="rz-icon" aria-hidden />}{m.label}</button>)}
          </div>
        )}
        {same && mode === 'keep' && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />Nothing changed since the zip was made, so this uploads the same files again. Do that if the file is gone from Google Drive.</p>}
        {cannotKeep && <p className="ds-note ds-note--warn"><I.Warn className="rz-icon" aria-hidden />This PC does not have the zip's password, so it cannot be kept.</p>}
        {typing && (
          <>
            <Field label={first ? 'Password (you can leave it empty)' : 'New password'} value={pw} onChange={setPw} onEnter={() => { void go() }} focus />
            <Field label="The same password again" value={again} onChange={setAgain} onEnter={() => { void go() }} />
            <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{LOST_PASSWORD}</p>
          </>
        )}
        {open && <p className="ds-note ds-note--warn"><I.Warn className="rz-icon" aria-hidden />{LINK_READABLE}</p>}
        {drive?.cache && mode !== 'keep' && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />A change of the password drops the saved cache: it is made again after the next run.</p>}
        {!local && pw && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{HF_REMOTE_NOTE}</p>}
        {reason && <p className="ds-note" role="status"><I.Info className="rz-icon" aria-hidden />{reason}</p>}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}

/** The password this PC keeps to open the zip: asked for when it is missing, or to correct or forget it. */
export function DrivePasswordDialog({ id, name, saved, local, onClose, onSaved }: {
  id: string; name: string; saved: boolean; local: boolean; onClose: () => void; onSaved: () => void
}) {
  const [pw, setPw] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const going = useRef(false)
  const reason = !saved && !pw ? 'Type the password of the zip.' : null
  const close = () => { if (!busy) { setPw(''); onClose() } }
  const go = async () => {
    if (going.current || reason) return
    going.current = true
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ remote_note?: string }>('PUT', dsPath(id, '/drive/password'), { password: pw })
      if (r.remote_note) toast(r.remote_note, 'info')
      toast(pw === '' ? 'The password is forgotten.' : 'The password is saved.')
      setPw('')
      onSaved()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
      going.current = false
    }
  }
  return (
    <Dialog title="The zip's password" desc={`This PC keeps it to open the Google Drive zip of "${name}". The zip itself does not change, and the password is never shown again.${saved ? ' Leave the box empty to forget it.' : ''}`} onClose={close}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={close}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !!reason} title={reason ?? undefined} onClick={() => { void go() }}>{saved && pw === '' ? 'Forget the password' : 'Save the password'}</button>
      </>}>
      <div className="dsd-form">
        <Field label="Password" value={pw} onChange={setPw} onEnter={() => { void go() }} focus />
        {!local && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{HF_REMOTE_NOTE}</p>}
        {reason && <p className="ds-note" role="status"><I.Info className="rz-icon" aria-hidden />{reason}</p>}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}

/** Remove: the plan, then its token. The file in Drive is deleted only when the box is ticked; the folder never. */
export function DriveRemoveDialog({ id, name, noDelete, onClose, onDone }: {
  id: string; name: string; noDelete: string | null; onClose: () => void; onDone: (answer: DriveRemoveAnswer, plan: DriveRemovePlan, askedDelete: boolean) => void
}) {
  const [del, setDel] = useState(false)
  const [got, setGot] = useState<{ plan: DriveRemovePlan; del: boolean } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [changed, setChanged] = useState(false)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    let dead = false
    setGot(null)
    setError(null)
    sendJson<DriveRemovePlan>('POST', dsPath(id, '/drive/remove'), { delete_file: del })
      .then((plan) => { if (!dead) setGot({ plan, del }) })
      .catch((e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [id, del, tick])
  const title = `Remove the Google Drive zip of ${name}?`
  // a plan made for the other choice is never applied
  if (!got || got.del !== del) {
    return (
      <Dialog title={title} onClose={onClose} foot={<button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>}>
        {error ? <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p> : <p className="rz-muted" role="status">Working out what this does.</p>}
      </Dialog>
    )
  }
  const p = got.plan
  const lead = [
    `The zip is ${bytesText(p.size)}.${p.cache_size != null ? ` The saved cache is ${bytesText(p.cache_size)}.` : ''}`,
    ...(p.folder && p.changed_here ? ['The folder changed since that zip was made: those changes are only in the folder.'] : [])
  ]
  return (
    <PlanDialog title={title} plan={p} lead={lead} danger={del || !p.folder} confirm={del ? 'Delete the file and remove it' : 'Remove it'} onClose={onClose}
      onConfirm={async (plan) => {
        let r: DriveRemoveAnswer
        try {
          r = await sendJson<DriveRemoveAnswer>('POST', dsPath(id, '/drive/remove'), { delete_file: got.del, apply: true, token: plan.token })
        } catch (e) {
          if (e instanceof ApiError && e.code === 'changed') {
            // asked for again, and shown before anything is removed
            setChanged(true)
            setGot(null)
            setTick((t) => t + 1)
            return
          }
          throw e
        }
        onDone(r, p, got.del)
      }}>
      {changed && <p className="ds-note ds-note--warn" role="status"><I.Warn className="rz-icon" aria-hidden />The dataset changed. This is what Remove does now.</p>}
      <label className="rz-check"><CheckBox checked={del} onChange={() => { if (del || !noDelete) setDel(!del) }} label="Delete the file too" /><span className="rz-check__label">Delete the file too</span></label>
      {noDelete && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />The file cannot be deleted now. {noDelete}</p>}
    </PlanDialog>
  )
}
