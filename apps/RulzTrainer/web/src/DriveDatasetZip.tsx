// "Zip to Google Drive" on the Datasets page: a .zip of this PC becomes a new dataset in Google Drive (contract,
// section 14). The dataset is in the list when the job is done, so its job is shown on this page. This PC only.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import * as I from './icons'
import { ApiError, sendJson } from './api'
import { toast } from './toast'
import { Dialog } from './ui'
import { JobBar } from './DatasetParts'
import { DriveOffLine } from './DriveDatasetPanel'
import { LOST_PASSWORD } from './DriveDatasetDialogs'
import { useJobStore, type DatasetListState } from './useDatasets'
import { driveJobId, driveStore, followDrive, useDriveView, zipForms } from './driveDataset'
import { chooseValue, errorText, listFolder, type Listing } from './pathBrowseModel'
import { HF_REMOTE_NOTE, errText, type DriveJobAnswer, type Job } from './datasetModel'
import './pathBrowse.css'

export const ZIP_PC_ONLY = 'Zip to Google Drive works only on the PC that runs RulZ AI Trainer: it reads a file there.'
export const ZIP_READABLE = 'If the zip has no password, anyone who gets the temporary link while an instance downloads it can open it.'

/**
 * The server's files, folders and .zip files only. The shared Browse button offers .safetensors files (its routes take
 * no file type), so a zip would be hidden there.
 */
function ZipBrowse({ initial, onPick, onClose }: { initial: string; onPick: (path: string) => void; onClose: () => void }) {
  const [listing, setListing] = useState<Listing | null>(null)
  const [file, setFile] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const seq = useRef(0)
  const go = async (path?: string) => {
    const n = ++seq.current
    try {
      const l = await listFolder({ kind: 'file', path, initial, all: true })
      if (n !== seq.current) return
      setListing(l)
      setFile(null)
      setError(null)
    } catch (e) {
      if (n === seq.current) setError(errorText(e))
    }
  }
  useEffect(() => { void go() }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const finish = async (path: string) => {
    try {
      onPick(await chooseValue('file', path))
    } catch (e) {
      setError(errorText(e))
    }
  }
  const zips = listing?.files.filter((f) => /\.zip$/i.test(f.name)) ?? []
  return (
    <Dialog title="Choose a zip file" onClose={onClose}
      foot={<>
        <span className="pbd__chosen rz-faint">{file ?? 'No file selected'}</span>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={!file} onClick={() => { if (file) void finish(file) }}>Select</button>
      </>}>
      <div className="pbd">
        <div className="pbd__where">
          <button type="button" className="rz-iconbtn" aria-label="Up one folder" title="Up one folder" disabled={!listing?.parent} onClick={() => void go(listing!.parent!)}><I.ArrowUp className="rz-icon" aria-hidden /></button>
          <span className="dsd-where">{listing?.path ?? ''}</span>
        </div>
        {listing && listing.shortcuts.length > 0 && (
          <div className="pbd__short" role="group" aria-label="Places">
            {listing.shortcuts.map((s) => <button key={s.path} type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => void go(s.path)}>{s.name}</button>)}
          </div>
        )}
        {error && <p className="pbd__msg" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        <div className="pbd__list">
          {!listing && !error && <p className="rz-faint">Looking at the folder.</p>}
          {listing?.error && <p className="rz-faint">{listing.error}</p>}
          {listing?.folders.map((d) => <button key={d.path} type="button" className="pbd__row" onClick={() => void go(d.path)}><I.Folder className="rz-icon" aria-hidden /><span className="pbd__name">{d.name}</span></button>)}
          {zips.map((f) => <button key={f.path} type="button" className="pbd__row" aria-pressed={file === f.path} onClick={() => setFile(f.path)} onDoubleClick={() => void finish(f.path)}><I.Archive className="rz-icon" aria-hidden /><span className="pbd__name">{f.name}</span></button>)}
          {listing && !listing.error && listing.folders.length === 0 && zips.length === 0 && <p className="rz-faint">No .zip files here</p>}
          {listing?.limited && <p className="rz-faint">Only the first {listing.limit} entries are listed. A file that is missing here can be typed into the box.</p>}
        </div>
      </div>
    </Dialog>
  )
}

/** The dataset's name a zip's file name suggests. */
export const zipName = (path: string): string => path.split(/[\\/]/).pop()!.replace(/\.zip$/i, '')

interface ZipStart {
  path: string
  name: string
  /** The last try's "wrong or missing password". */
  error?: string
}

function ZipDialog({ start, local, onClose, onStarted }: { start: ZipStart; local: boolean; onClose: () => void; onStarted: (id: string, jobId: string, form: { path: string; name: string }) => void }) {
  const [path, setPath] = useState(start.path)
  const [name, setName] = useState(start.name)
  const [pw, setPw] = useState('')
  const [browsing, setBrowsing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<{ at: 'path' | 'name' | 'password' | null; text: string } | null>(start.error ? { at: 'password', text: start.error } : null)
  const going = useRef(false)
  // the name follows the file until the person types one
  const own = useRef(!!start.name)
  const reason = !path.trim() ? 'Choose a zip file.' : !name.trim() ? 'Give the dataset a name.' : null
  const close = () => { if (!busy) { setPw(''); onClose() } }
  const take = (next: string) => {
    setPath(next)
    setError(null)
    if (!own.current) setName(zipName(next.trim()))
  }
  const go = async () => {
    if (going.current || reason) return
    going.current = true
    setBusy(true)
    setError(null)
    const form = { path: path.trim(), name: name.trim() }
    try {
      const r = await sendJson<DriveJobAnswer & { id: string }>('POST', '/api/v1/datasets/drive-zip', { ...form, ...(pw ? { password: pw } : {}) })
      if (r.remote_note) toast(r.remote_note, 'info')
      setPw('')
      onStarted(r.id, driveJobId(r), form)
    } catch (e) {
      const code = e instanceof ApiError ? e.code : ''
      setError({ at: code === 'name' ? 'name' : code === 'file' ? 'path' : null, text: errText(e) })
      setBusy(false)
      going.current = false
    }
  }
  const under = (at: 'path' | 'name' | 'password' | null): ReactNode => error && error.at === at && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error.text}</p>
  const enter = (e: { key: string }) => { if (e.key === 'Enter') void go() }
  return (
    <Dialog title="Zip to Google Drive" desc="Uploads a .zip of this PC to your Google Drive as a new dataset. The file on this PC is only read." onClose={close}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={close}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !!reason} title={reason ?? undefined} onClick={() => { void go() }}>Zip to Google Drive</button>
      </>}>
      <div className="dsd-form">
        <div className="ds-f">
          <label htmlFor="dsd-zip">Zip file</label>
          <div className="ds-pathrow">
            <input id="dsd-zip" className="rz-input" data-autofocus={!start.error || undefined} value={path} onChange={(e) => take(e.target.value)} onKeyDown={enter} />
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setBrowsing(true)}><I.FolderOpen className="rz-icon" aria-hidden />Browse</button>
          </div>
        </div>
        {under('path')}
        <label className="ds-f"><span>Name</span><input className="rz-input" value={name} onChange={(e) => { own.current = e.target.value !== ''; setName(e.target.value); setError(null) }} onKeyDown={enter} /></label>
        {under('name')}
        <label className="ds-f"><span>Password (only if the zip has one)</span><input className="rz-input" type="password" autoComplete="new-password" data-autofocus={!!start.error || undefined} value={pw} onChange={(e) => setPw(e.target.value)} onKeyDown={enter} /></label>
        {under('password')}
        <p className="ds-note ds-note--warn"><I.Warn className="rz-icon" aria-hidden />{ZIP_READABLE} {LOST_PASSWORD}</p>
        {!local && pw && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{HF_REMOTE_NOTE}</p>}
        {reason && <p className="ds-note" role="status"><I.Info className="rz-icon" aria-hidden />{reason}</p>}
        {under(null)}
      </div>
      {browsing && <ZipBrowse initial={path} onClose={() => setBrowsing(false)} onPick={(v) => { setBrowsing(false); take(v) }} />}
    </Dialog>
  )
}

/** One zip on its way: its progress and Cancel; after a password that did not fit, the way back to the dialog. */
function ZipJob({ id, onDone, onPassword, onHide, onError }: { id: string; onDone: () => void; onPassword: (start: ZipStart) => void; onHide: () => void; onError: (text: string) => void }) {
  const form = zipForms.get(id)
  const retry = (j: Job): ZipStart | null => (j.state === 'failed' && j.error_kind === 'password' && form?.path ? { path: form.path, name: form.name, error: j.error ?? undefined } : null)
  const h = useJobStore(driveStore(id))
  // from what the job says, not from its finish event: a quick job can end before this row is on screen
  useEffect(() => {
    const j = h.job
    if (!j || j.state === 'running' || !form || form.ended === j.id) return
    form.ended = j.id
    if (j.state === 'done') toast(`${j.name ?? form.name} is saved in Google Drive.`)
    const again = retry(j)
    if (again) onPassword(again)
    onDone()
  }, [h.job]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!h.job) return null
  const again = retry(h.job)
  const label = `Zip to Google Drive: ${h.job.name ?? form?.name ?? ''}`
  return (
    <div className="dsd-job">
      <JobBar job={h.job} label={label} onCancel={() => { void h.cancel().then((e) => { if (e) onError(e) }) }} onClear={() => { h.clear(); onHide() }} />
      {again && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => onPassword(again)}><I.Pencil className="rz-icon" aria-hidden />Type the password again</button>}
    </div>
  )
}

/** The button for the Datasets page's row of actions, and what goes under that row. */
export function useDriveZip(lst: DatasetListState, local: boolean): { button: ReactNode; below: ReactNode } {
  const { view, reload } = useDriveView()
  const [dialog, setDialog] = useState<ZipStart | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [, setSeen] = useState(0)
  // a zip that was started before this page was loaded: its dataset is not in the list yet
  useEffect(() => {
    if (!view || !lst.list) return
    let found = false
    for (const j of view.jobs) {
      if (j.state !== 'running' || lst.list.some((d) => d.id === j.dataset_id)) continue
      if (!zipForms.has(j.dataset_id)) zipForms.set(j.dataset_id, { path: null, name: j.name ?? '' })
      followDrive(j.dataset_id, j.id)
      found = true
    }
    if (found) setSeen((n) => n + 1)
  }, [view, lst.list])
  if (!view?.available) return { button: null, below: null }
  const off = !local || !view.connected
  return {
    button: <button type="button" className="rz-btn rz-btn--secondary" disabled={off} title={!local ? ZIP_PC_ONLY : view.connected ? undefined : view.line} onClick={() => { setError(null); setDialog({ path: '', name: '' }) }}><I.Upload className="rz-icon" aria-hidden />Zip to Google Drive</button>,
    below: (
      <>
        {!local && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{ZIP_PC_ONLY}</p>}
        {local && !view.connected && <DriveOffLine line={view.line} />}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {[...zipForms.keys()].map((id) => <ZipJob key={id} id={id} onError={setError}
          onDone={() => { lst.reload(); reload() }}
          // never over another dialog
          onPassword={(start) => setDialog((now) => now ?? start)}
          onHide={() => { zipForms.delete(id); setSeen((n) => n + 1) }} />)}
        {dialog && <ZipDialog start={dialog} local={local} onClose={() => setDialog(null)} onStarted={(id, jobId, form) => {
          zipForms.set(id, form)
          followDrive(id, jobId)
          setDialog(null)
          setSeen((n) => n + 1)
          lst.reload()
        }} />}
      </>
    )
  }
}
