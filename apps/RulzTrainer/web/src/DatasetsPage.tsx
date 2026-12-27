// The Datasets place (phase 5): every dataset as a card, and the ways to make or add one.
import { useEffect, useState } from 'react'
import * as I from './icons'
import { AppLink } from './components'
import { navigate } from './nav'
import { datasetHref } from './route'
import { toast } from './toast'
import { Dialog } from './ui'
import { FolderBox, ItemBadges } from './DatasetPage'
import { DatasetPage } from './DatasetPage'
import { NETWORK_NOTE, bytesText, canOpen, parseDatasetPath, plural, thumbUrl, type DatasetItem } from './datasetModel'
import { useDriveZip } from './DriveDatasetZip'
import { HfDialog } from './HfDialog'
import { useDatasetList, useLocalViewer } from './useDatasets'

/** /app/datasets shows the cards; /app/datasets/<id> shows one dataset. */
export function DatasetsRoute({ path }: { path: string }) {
  const id = parseDatasetPath(path)
  return id ? <div className="rz-page ds-route"><DatasetPage key={id} id={id} /></div> : <DatasetsPage />
}

function CreateDialog({ onClose, onCreate }: { onClose: () => void; onCreate: (name: string) => Promise<{ id?: string; error?: string }> }) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const go = async () => {
    if (!name.trim() || busy) return
    setBusy(true)
    const r = await onCreate(name.trim())
    if (r.error) {
      setError(r.error)
      setBusy(false)
    }
  }
  return (
    <Dialog title="Create dataset" desc="Makes an empty folder with this name in your Datasets folder. Upload pictures into it afterwards." onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !name.trim()} onClick={() => { void go() }}>Create dataset</button>
      </>}>
      <label className="ds-f"><span>Name</span><input className="rz-input" data-autofocus value={name} onChange={(e) => { setName(e.target.value); setError(null) }} onKeyDown={(e) => { if (e.key === 'Enter') void go() }} /></label>
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
    </Dialog>
  )
}

function AddFolderDialog({ onClose, onAdd, local }: { onClose: () => void; onAdd: (path: string) => Promise<{ id?: string; error?: string }>; local: boolean }) {
  const [path, setPath] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const go = async () => {
    if (!path.trim() || busy) return
    setBusy(true)
    const r = await onAdd(path.trim())
    if (r.error) {
      setError(r.error)
      setBusy(false)
    }
  }
  return (
    <Dialog title="Add a folder" desc="A folder that already holds pictures. It stays where it is; it is only added to this list." onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !path.trim()} onClick={() => { void go() }}>Add folder</button>
      </>}>
      <FolderBox label="Folder" value={path} onChange={(v) => { setPath(v); setError(null) }} onEnter={() => { void go() }} local={local} />
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
    </Dialog>
  )
}

function Card({ d, onAdd }: { d: DatasetItem; onAdd: (d: DatasetItem) => void }) {
  const open = canOpen(d)
  const body = (
    <>
      <div className="ds-card__thumbs" aria-hidden>
        {d.thumbs.slice(0, 4).map((t) => <img key={t} src={thumbUrl(d.id, t)} alt="" loading="lazy" />)}
        {d.thumbs.length === 0 && <span className="ds-card__none">{d.source === 'drive' ? <I.Cloud className="rz-icon" aria-hidden /> : <I.Image className="rz-icon" aria-hidden />}</span>}
      </div>
      <b className="ds-card__name">{d.name}</b>
    </>
  )
  return (
    <li className={`ds-card${d.training ? ' ds-card--on' : ''}`}>
      {open
        ? <AppLink href={datasetHref(d.id)} className="ds-card__link" label={`Open ${d.name}`}>{body}</AppLink>
        : <div className="ds-card__link ds-card__link--off">{body}</div>}
      <p className="rz-muted ds-card__counts rz-tnum">{d.exists && d.images != null ? `${plural(d.images, 'picture')}, ${(d.captions ?? 0).toLocaleString('en-US')} captioned` : d.exists ? '' : d.source === 'drive' && d.drive ? `In Google Drive (${bytesText(d.drive.size)}). The folder is not on this PC.` : 'The folder is not on this PC'}</p>
      <div className="ds-badges">
        <ItemBadges d={d} />
        {d.training && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Check className="rz-icon" aria-hidden />Training</span>}
        {d.in_use && <span className="rz-badge rz-badge--sm"><I.Clock className="rz-icon" aria-hidden />{d.in_use}</span>}
      </div>
      {d.drive?.missing_password && <p className="ds-note ds-note--warn"><I.Warn className="rz-icon" aria-hidden />This PC does not have the zip's password: open it and give it.</p>}
      {!open && (
        <div className="ds-card__foot">
          <p className="ds-note">{d.note ?? (d.network ? NETWORK_NOTE : 'Only in the settings: add it to the list to use it.')}</p>
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => onAdd(d)}><I.ListPlus className="rz-icon" aria-hidden />Add to list</button>
        </div>
      )}
    </li>
  )
}

export function DatasetsPage() {
  const lst = useDatasetList()
  const local = useLocalViewer()
  const [dialog, setDialog] = useState<'create' | 'folder' | 'hf' | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { document.title = 'Datasets - RulZ AI Trainer' }, [])
  const zip = useDriveZip(lst, local.local)
  const addDraft = async (d: DatasetItem) => {
    setError(null)
    const r = await lst.add(d.path)
    if (r.error) setError(r.error)
    else toast(`Added ${d.name} to the list.`)
  }
  return (
    <div className="rz-page ds-list">
      <h1 className="rz-h1"><I.Database className="rz-icon rz-icon-lg" aria-hidden />Datasets</h1>
      <p className="rz-lede ds-wrap">Your image sets: captions, checks and what is in them.{lst.root ? ` New datasets are made in ${lst.root}.` : ''}</p>
      <div className="ds-bar">
        <button type="button" className="rz-btn rz-btn--primary" onClick={() => setDialog('create')}><I.Plus className="rz-icon" aria-hidden />Create dataset</button>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setDialog('folder')}><I.FolderOpen className="rz-icon" aria-hidden />Add a folder</button>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setDialog('hf')}><I.Cloud className="rz-icon" aria-hidden />Add from Hugging Face zip</button>
        {zip.button}
      </div>
      {zip.below}
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {lst.error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{lst.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={lst.reload}>Try again</button></p>}
      {lst.loading && !lst.list && <p className="rz-muted" role="status">Looking at your datasets.</p>}
      {lst.list && lst.list.length === 0 && <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>No datasets yet. Create one, or add a folder that already holds pictures.</span></div>}
      <ul className="ds-cards">
        {(lst.list ?? []).map((d) => <Card key={d.id} d={d} onAdd={(x) => { void addDraft(x) }} />)}
      </ul>
      {dialog === 'create' && <CreateDialog onClose={() => setDialog(null)} onCreate={async (name) => {
        const r = await lst.create(name)
        if (r.id) { setDialog(null); navigate(datasetHref(r.id)) }
        return r
      }} />}
      {dialog === 'folder' && <AddFolderDialog local={local.local && local.native_dialog} onClose={() => setDialog(null)} onAdd={async (p) => {
        const r = await lst.add(p)
        if (r.id) { setDialog(null); toast('Added the folder to the list.') }
        return r
      }} />}
      {dialog === 'hf' && <HfDialog local={local.local} onClose={() => setDialog(null)} onChanged={lst.reload} onDone={() => { setDialog(null); lst.reload() }} />}
    </div>
  )
}
