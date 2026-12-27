// The Google Drive part of one dataset's page: its zip there, Save and Save again, the saved cache, the password and
// Remove (docs/drive-to-rentals-contract.md, sections 9 and 14).
import { useEffect, useId, useRef, useState } from 'react'
import * as I from './icons'
import { sendJson } from './api'
import { AppLink } from './components'
import { placeHref } from './router'
import { toast } from './toast'
import { Switch } from './trainCtx'
import { draftStore } from './trainData'
import { JobBar } from './DatasetParts'
import { useJobStore } from './useDatasets'
import { driveStore, followDrive, useDriveView } from './driveDataset'
import { DrivePasswordDialog, DriveRemoveDialog, DriveSaveDialog } from './DriveDatasetDialogs'
import { bytesText, cacheText, dsPath, errText, type DatasetItem, type DriveRemoveAnswer, type DriveRemovePlan } from './datasetModel'
import './driveDataset.css'

/** Why Google Drive cannot be used now, with the way to where it is connected. */
export function DriveOffLine({ line }: { line: string }) {
  return (
    <p className="ds-note ds-note--warn" role="status">
      <I.Warn className="rz-icon" aria-hidden />
      <span>{line} <AppLink href={placeHref('gpus')} className="rz-link">Open the GPUs page</AppLink>, under Automation.</span>
    </p>
  )
}

export function DriveDatasetPanel({ item, local, onChanged, onGone }: { item: DatasetItem; local: boolean; onChanged: () => void; onGone: () => void }) {
  const { view, reload } = useDriveView()
  const job = useJobStore(driveStore(item.id), (j) => {
    if (j.state === 'done') toast(`${item.name} is saved in Google Drive.`)
    onChanged()
    reload()
  })
  const [dialog, setDialog] = useState<'save' | 'password' | 'remove' | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const switching = useRef(false)
  const hint = useId()
  // a save that was started before this page opened
  useEffect(() => {
    const running = view?.jobs.find((j) => j.dataset_id === item.id && j.state === 'running')
    if (running) followDrive(item.id, running.id)
  }, [view, item.id])

  const drive = item.drive ?? null
  const save = item.drive_save ?? null
  if (view && !view.available) return null
  if (!drive && !(save && view)) return null

  const running = job.job?.state === 'running'
  const offline = view && !view.connected ? view.line : null
  const waiting = running ? 'A save to Google Drive is running.' : item.in_use ? `${item.in_use} is running. Wait until it ends.` : null
  const refresh = () => { onChanged(); reload() }
  const toggleCache = async () => {
    if (!drive || switching.current) return
    switching.current = true
    setBusy(true)
    setError(null)
    try {
      await sendJson('PUT', dsPath(item.id, '/drive/save_cache'), { on: !drive.save_cache })
      onChanged()
    } catch (e) {
      setError(errText(e))
    }
    switching.current = false
    setBusy(false)
  }
  const removed = (r: DriveRemoveAnswer, plan: DriveRemovePlan, askedDelete: boolean) => {
    // asked to delete the file and Google did not: that is not a success
    toast(r.message, askedDelete && !r.deleted_file ? 'error' : 'ok')
    setDialog(null)
    if (r.draft_rev != null) void draftStore.load()
    onChanged()
    if (!plan.folder) onGone()
  }
  return (
    <section className="dsd" aria-label="Google Drive">
      <h2 className="ds-h3 dsd__title"><I.Cloud className="rz-icon" aria-hidden />Google Drive</h2>
      {!drive && <p className="dsd__line">Keep a zip of this folder in your Google Drive. An instance then downloads it from there, so this PC does not upload the pictures again.</p>}
      {drive && <p className="dsd__line">Zip in Google Drive: {bytesText(drive.size)}, {drive.encrypted ? 'protected by a password' : 'with no password'}.</p>}
      {drive?.note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{drive.note}</p>}
      {drive?.changed_here && (
        <p className="ds-note ds-note--warn"><I.Warn className="rz-icon" aria-hidden />{save === 'again'
          ? 'The folder changed since the zip was made. Until you save it again, a send to vast.ai uploads the folder from this PC.'
          : 'A send to vast.ai uploads the folder from this PC, not this zip.'}</p>
      )}
      {save === 'same' && <p className="ds-note"><I.Check className="rz-icon" aria-hidden />Nothing changed since the zip was made. Save again only to change its password.</p>}
      {drive?.missing_password && <p className="ds-note ds-note--warn" role="alert"><I.Warn className="rz-icon" aria-hidden />This PC does not have the zip's password. The dataset cannot be sent until you give it.</p>}
      {offline && <DriveOffLine line={offline} />}
      <div className="dsd__row">
        {drive?.missing_password && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setDialog('password')}><I.Pencil className="rz-icon" aria-hidden />Give the password</button>}
        {save && <button type="button" className="rz-btn rz-btn--secondary" disabled={!!offline || !!waiting} title={offline ?? waiting ?? undefined} onClick={() => setDialog('save')}><I.Upload className="rz-icon" aria-hidden />{save === 'save' ? 'Save to Google Drive' : 'Save again'}</button>}
        {drive && drive.encrypted && drive.has_password && <button type="button" className="rz-btn rz-btn--ghost" onClick={() => setDialog('password')}><I.Pencil className="rz-icon" aria-hidden />Change the saved password</button>}
        {drive && <button type="button" className="rz-btn rz-btn--ghost" disabled={!!waiting} title={waiting ?? undefined} onClick={() => setDialog('remove')}><I.X className="rz-icon" aria-hidden />Remove Google Drive zip</button>}
      </div>
      {waiting && !running && <p className="ds-note" role="status"><I.Clock className="rz-icon" aria-hidden />{waiting}</p>}
      {drive && (
        <div className="dsd__cache">
          <div className="dsd__switch">
            <Switch on={drive.save_cache} label="Keep the prepared cache in Google Drive" describedBy={hint} disabled={busy} onChange={() => { void toggleCache() }} />
            <span className="dsd__line">Keep the prepared cache in Google Drive</span>
          </div>
          <p className="ds-note" id={hint}>The next instance downloads the prepared data instead of computing it again.</p>
          {drive.cache
            ? <p className="dsd__line rz-muted" data-testid="drive-cache">{cacheText(drive.cache)}</p>
            : drive.save_cache && <p className="dsd__line rz-muted">No cache is saved yet. It is saved after a run on an instance.</p>}
        </div>
      )}
      {job.job && <JobBar job={job.job} label="Save to Google Drive" onCancel={() => { void job.cancel().then((e) => { if (e) setError(e) }) }} onClear={job.clear} />}
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {dialog === 'save' && <DriveSaveDialog id={item.id} name={item.name} drive={drive} same={save === 'same'} local={local} onClose={() => setDialog(null)}
        onStarted={(jobId) => { setDialog(null); setError(null); followDrive(item.id, jobId); refresh() }} />}
      {dialog === 'password' && drive && <DrivePasswordDialog id={item.id} name={item.name} saved={drive.has_password} local={local} onClose={() => setDialog(null)} onSaved={() => { setDialog(null); onChanged() }} />}
      {dialog === 'remove' && <DriveRemoveDialog id={item.id} name={item.name} noDelete={offline} onClose={() => setDialog(null)} onDone={removed} />}
    </section>
  )
}
