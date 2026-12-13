// The Datasets place (phase 5): every dataset as a card, and the ways to make or add one.
import { useEffect, useState } from 'react'
import * as I from './icons'
import { sendJson } from './api'
import { AppLink } from './components'
import { navigate } from './nav'
import { datasetHref } from './route'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import { FolderBox, ItemBadges } from './DatasetPage'
import { DatasetPage } from './DatasetPage'
import { HF_REMOTE_NOTE, NETWORK_NOTE, canOpen, errText, parseDatasetPath, plural, thumbUrl, type DatasetItem } from './datasetModel'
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

interface HfRow {
  link: string
  name: string
  password: string
}
const emptyRow = (): HfRow => ({ link: '', name: '', password: '' })

function HfDialog({ onClose, onDone, onChanged, local }: { onClose: () => void; onDone: () => void; onChanged: () => void; local: boolean }) {
  const [rows, setRows] = useState<HfRow[]>([emptyRow()])
  const [download, setDownload] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const note = local ? null : HF_REMOTE_NOTE
  const set = (i: number, p: Partial<HfRow>) => setRows(rows.map((r, n) => (n === i ? { ...r, ...p } : r)))
  const ready = rows.some((r) => r.link.trim())
  const go = async () => {
    setBusy(true)
    setError(null)
    try {
      const sent = rows.filter((x) => x.link.trim())
      const r = await sendJson<{ remote_note?: string; added?: unknown[]; failed?: { row: number | null; name?: string; message: string }[] }>('POST', '/api/v1/datasets/hf', { rows: sent.map((x) => ({ link: x.link.trim(), name: x.name.trim(), password: x.password })), download })
      if (r.remote_note) toast(r.remote_note, 'info')
      const failed = r.failed ?? []
      if (failed.length) {
        // a row that failed does not stop the others: what was added is in the list, the failed rows stay here with their reasons
        // a failure with no row names none of them: every row sent stays
        const bad = new Set(failed.map((f) => f.row))
        const general = failed.some((f) => typeof f.row !== 'number')
        setRows(general ? sent : sent.filter((_, n) => bad.has(n)))
        setError(failed.map((f) => `${f.name || (typeof f.row === 'number' ? `Zip ${f.row + 1}` : 'The zips')}: ${f.message}`).join(' '))
        if ((r.added ?? []).length) toast(`Added ${plural((r.added ?? []).length, 'zip')} to the list.`)
        onChanged()
        setBusy(false)
        return
      }
      // the passwords leave the page with the request
      setRows([emptyRow()])
      toast(download ? 'Added. The download has started.' : 'Added to the list. Press Download here on its page when you want the files.')
      onDone()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Add from Hugging Face zip" desc="A link to a zip on Hugging Face that holds a dataset. The zip is not downloaded until you say so." onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !ready} onClick={() => { void go() }}>Add</button>
      </>}>
      <div className="ds-hf">
        {rows.map((r, i) => (
          <fieldset key={i} className="ds-hf__row">
            <legend className="rz-sr">Zip {i + 1}</legend>
            <label className="ds-f"><span>Link</span><input className="rz-input" aria-label={`Link of zip ${i + 1}`} data-autofocus={i === 0 ? true : undefined} value={r.link} onChange={(e) => set(i, { link: e.target.value })} placeholder="https://huggingface.co/datasets/.../file.zip" /></label>
            <label className="ds-f"><span>Name</span><input className="rz-input" aria-label={`Name of zip ${i + 1}`} value={r.name} onChange={(e) => set(i, { name: e.target.value })} placeholder="Taken from the file name" /></label>
            <label className="ds-f"><span>Password</span><input className="rz-input" type="password" autoComplete="new-password" aria-label={`Password of zip ${i + 1}`} value={r.password} onChange={(e) => set(i, { password: e.target.value })} placeholder="Only if the zip has one" /></label>
            {rows.length > 1 && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setRows(rows.filter((_, n) => n !== i))}><I.X className="rz-icon" aria-hidden />Remove this row</button>}
          </fieldset>
        ))}
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setRows([...rows, emptyRow()])}><I.Plus className="rz-icon" aria-hidden />Add another zip</button>
        <label className="rz-check"><CheckBox checked={download} onChange={() => setDownload(!download)} label="Download and unzip on this PC now" /><span className="rz-check__label">Download and unzip on this PC now</span></label>
        {note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{note}</p>}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}

function Card({ d, onAdd }: { d: DatasetItem; onAdd: (d: DatasetItem) => void }) {
  const open = canOpen(d)
  const body = (
    <>
      <div className="ds-card__thumbs" aria-hidden>
        {d.thumbs.slice(0, 4).map((t) => <img key={t} src={thumbUrl(d.id, t)} alt="" loading="lazy" />)}
        {d.thumbs.length === 0 && <span className="ds-card__none"><I.Image className="rz-icon" aria-hidden /></span>}
      </div>
      <b className="ds-card__name">{d.name}</b>
    </>
  )
  return (
    <li className={`ds-card${d.training ? ' ds-card--on' : ''}`}>
      {open
        ? <AppLink href={datasetHref(d.id)} className="ds-card__link" label={`Open ${d.name}`}>{body}</AppLink>
        : <div className="ds-card__link ds-card__link--off">{body}</div>}
      <p className="rz-muted ds-card__counts rz-tnum">{d.exists && d.images != null ? `${plural(d.images, 'picture')}, ${(d.captions ?? 0).toLocaleString('en-US')} captioned` : d.exists ? '' : 'The folder is not on this PC'}</p>
      <div className="ds-badges">
        <ItemBadges d={d} />
        {d.training && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Check className="rz-icon" aria-hidden />Training</span>}
        {d.in_use && <span className="rz-badge rz-badge--sm"><I.Clock className="rz-icon" aria-hidden />{d.in_use}</span>}
      </div>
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
      </div>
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
