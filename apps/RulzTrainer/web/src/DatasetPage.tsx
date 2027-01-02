// One dataset (phase 5): at /app/datasets/<id>, or as a side panel from the Train page. Header actions, the pictures with
// their caption boxes, bulk captions, upload, check and look filter. A phone shows it as a full-screen sheet.
import { useEffect, useId, useMemo, useRef, useState, type CSSProperties } from 'react'
import * as I from './icons'
import { ApiError, getJson, sendJson } from './api'
import { AppLink } from './components'
import { navigate } from './nav'
import { placeHref } from './router'
import { datasetHref } from './route'
import { toast } from './toast'
import { useKept } from './kept'
import { CheckBox, Dialog } from './ui'
import { useMedia, PHONE_QUERY } from './useMedia'
import { useDraft, draftStore } from './trainData'
import { normPath, tickDataset } from './trainModel'
import { Viewer, type ViewerItem } from './Viewer'
import { AsideCard, BulkPanel, JobBar, PictureCard, PlanDialog, UploadList } from './DatasetParts'
import { CheckPanel, LookPanel } from './DatasetPanels'
import { DriveDatasetPanel } from './DriveDatasetPanel'
import { MaskEditor } from './MaskEditor'
import {
  COLUMN_CHOICES, DEFAULT_COLUMNS, HF_REMOTE_NOTE, NETWORK_NOTE, PAGE_SIZE, PHONE_COLUMNS, SHOW_FILTERS, SOURCE_LABEL, canOpen, countOf, dsPath, errText, hfPath, cacheText, imageUrl,
  picturePath, picturesPath, plural, refLineMatches, type DatasetItem, type Plan, type PicturesAnswer, type ShowFilter
} from './datasetModel'
import { pickFolder, useAside, useDatasetList, useJob, useLocalViewer, useLook, usePictures, useUploads } from './useDatasets'
import { asideKey, confirmLeave, leaveWarning, storesFor } from './datasetStore'

type Tool = 'pictures' | 'bulk' | 'check' | 'look'
const TOOLS: { id: Tool; label: string }[] = [
  { id: 'pictures', label: 'Pictures' }, { id: 'bulk', label: 'Captions in bulk' }, { id: 'check', label: 'Check' }, { id: 'look', label: 'Look filter' }
]

/** A job answer: its id, as the server sends `{job: "<id>"}` or `{job: {id}}`. */
const jobId = (r: { job?: string | { id: string } }): string | null => (typeof r.job === 'string' ? r.job : r.job?.id ?? null)

const SAVE_CACHE_TIP = "After a vast.ai run, upload this dataset's cache (face analysis, region maps, latents, text features) next to its zip, with the same password, so new instances skip that work."

const count = (n: number | null | undefined): number => n ?? 0

function ItemBadges({ d }: { d: DatasetItem }) {
  return (
    <>
      <span className="rz-badge rz-badge--sm">{SOURCE_LABEL[d.source]}</span>
      {d.drive && d.source !== 'drive' && <span className="rz-badge rz-badge--sm"><I.Cloud className="rz-icon" aria-hidden />In Google Drive</span>}
      {d.hf && <span className="rz-badge rz-badge--sm">{d.hf.downloaded ? <I.Check className="rz-icon" aria-hidden /> : <I.Cloud className="rz-icon" aria-hidden />}Hugging Face: {d.hf.downloaded ? 'on this PC' : 'not downloaded'}</span>}
      {d.check && (d.check.warnings > 0
        ? <span className="rz-badge rz-badge--sm rz-badge--warn"><I.Warn className="rz-icon" aria-hidden />{plural(d.check.warnings, 'warning')}{d.check.stale ? ', old check' : ''}</span>
        : <span className="rz-badge rz-badge--sm rz-badge--ok"><I.Check className="rz-icon" aria-hidden />Checked{d.check.stale ? ', old check' : ''}</span>)}
    </>
  )
}
export { ItemBadges }

// ---------------------------------------------------------------- small dialogs

/** A path box with the native folder dialog on a viewer on this PC. */
export function FolderBox({ label, value, onChange, onEnter, local }: { label: string; value: string; onChange: (v: string) => void; onEnter?: () => void; local: boolean }) {
  const [err, setErr] = useState<string | null>(null)
  const uid = useId()
  return (
    <div className="ds-f">
      <label htmlFor={uid}>{label}</label>
      <div className="ds-pathrow">
        <input id={uid} className="rz-input" value={value} data-autofocus onChange={(e) => onChange(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') onEnter?.() }} placeholder="D:/datasets/my_set" />
        {local && (
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => {
            void pickFolder(value).then((r) => { if (r.error) setErr(r.error); else if (r.path) { setErr(null); onChange(r.path) } })
          }}><I.FolderOpen className="rz-icon" aria-hidden />Pick folder</button>
        )}
      </div>
      {err && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{err}</p>}
    </div>
  )
}

function CopyDialog({ onClose, onStart, local }: { onClose: () => void; onStart: (path: string) => Promise<void>; local: boolean }) {
  const [path, setPath] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const go = async () => {
    if (!path.trim() || busy) return
    setBusy(true)
    setError(null)
    try {
      await onStart(path.trim())
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Copy from a folder" desc="Copies the pictures, captions and ignored areas of another folder into this dataset. Files that are already here are kept, not replaced." onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !path.trim()} onClick={() => { void go() }}>Copy</button>
      </>}>
      <FolderBox label="Folder to copy from" value={path} onChange={(v) => { setPath(v); setError(null) }} onEnter={() => { void go() }} local={local} />
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
    </Dialog>
  )
}

function PasswordDialog({ name, onClose, local }: { name: string; onClose: () => void; local: boolean }) {
  const [pw, setPw] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const note = local ? null : HF_REMOTE_NOTE
  const go = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ remote_note?: string }>('PUT', hfPath(name, '/password'), { password: pw })
      if (r.remote_note) toast(r.remote_note, 'info')
      toast(pw === '' ? 'The password is removed.' : 'The password is saved.')
      setPw('')
      onClose()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Change the password" desc={`The password of the Hugging Face zip "${name}". It is saved on the PC that runs the Trainer and is never shown again. Leave the box empty to remove it.`} onClose={() => { if (!busy) { setPw(''); onClose() } }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setPw(''); onClose() }}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy} onClick={() => { void go() }}>{pw === '' ? 'Remove the password' : 'Save the password'}</button>
      </>}>
      <label className="ds-f"><span>New password</span><input className="rz-input" type="password" autoComplete="new-password" data-autofocus value={pw} onChange={(e) => setPw(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && pw !== '' && !busy) void go() }} /></label>
      {note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{note}</p>}
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
    </Dialog>
  )
}

function ForgetDialog({ name, onClose, onDone }: { name: string; onClose: () => void; onDone: (deleted: boolean) => void }) {
  const [del, setDel] = useState(false)
  const [plan, setPlan] = useState<Plan | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let dead = false
    setPlan(null)
    sendJson<Plan>('POST', hfPath(name, '/forget'), { delete_folder: del, apply: false })
      .then((p) => { if (!dead) setPlan(p) })
      .catch((e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [name, del])
  if (!plan) {
    return (
      <Dialog title="Forget this Hugging Face zip?" onClose={onClose} foot={<button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>}>
        {error ? <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p> : <p className="rz-muted">Working out what this does.</p>}
      </Dialog>
    )
  }
  return (
    <PlanDialog title="Forget this Hugging Face zip?" plan={del ? plan : { ...plan, disposal: undefined, warning: undefined }} danger confirm={del ? 'Forget it and delete the folder' : 'Forget it'}
      lead={[del ? 'Goes: the saved link and password, and the unzipped folder with its pictures and captions. The folder is deleted for good, not moved to the Recycle Bin.' : 'Goes: only the saved link and password. Stays: the unzipped folder with its pictures and captions, on this PC.']}
      onConfirm={async (p) => {
        try {
          await sendJson('POST', hfPath(name, '/forget'), { delete_folder: del, apply: true, token: p.token })
        } catch (e) {
          if (e instanceof ApiError && e.code === 'changed') throw new ApiError(e.status, e.code, 'The folder changed since this plan. Close this and press Forget again.')
          throw e
        }
        onDone(del)
      }} onClose={onClose}>
      {plan.can_delete_folder !== false && <label className="rz-check"><CheckBox checked={del} onChange={() => setDel(!del)} label="Also delete the unzipped folder" /><span className="rz-check__label">Also delete the unzipped folder</span></label>}
    </PlanDialog>
  )
}

// ---------------------------------------------------------------- the page

export function DatasetPage({ id, panel, onClose }: { id: string; panel?: boolean; onClose?: () => void }) {
  const phone = useMedia(PHONE_QUERY)
  const local = useLocalViewer()
  const lst = useDatasetList()
  const snap = useDraft()
  const item = lst.list?.find((d) => d.id === id) ?? null
  const usable = item != null && canOpen(item) && item.exists !== false
  // which tool is open, which page of pictures, how many columns: kept per dataset for the next visit
  const [tool, setTool] = useKept<Tool>(`ds:${id}:tool`, 'pictures')
  const [offset, setOffset] = useKept(`ds:${id}:offset`, 0)
  const [cols, setCols] = useKept(`ds:${id}:cols`, DEFAULT_COLUMNS)
  const [viewer, setViewer] = useState<{ names: string[]; index: number; moved?: boolean } | null>(null)
  // the filter over the whole dataset: the text is asked for 300 ms after the last key, and the pages start over
  const [show, setShow] = useKept<ShowFilter>(`ds:${id}:show`, 'all')
  const [query, setQuery] = useKept(`ds:${id}:query`, '')
  const [q, setQ] = useState(query.trim())
  const [dialog, setDialog] = useState<'copy' | 'password' | 'forget' | 'remove' | null>(null)
  const [painting, setPainting] = useState<string | null>(null) // the picture open in "Ignore areas"
  const [plan, setPlan] = useState<Plan | null>(null)
  const [hfPlan, setHfPlan] = useState<Plan | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [refOverride, setRefOverride] = useState<Record<string, boolean>>({})
  const [baselines, setBaselines] = useState<Set<string>>(new Set())
  const seeded = useRef(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const pics = usePictures(id, offset, usable, q, show)
  const [lookMode, setLookMode] = useKept<'face' | 'body' | null>(`ds:${id}:lookmode`, null)
  const lookRead = useLook(id, usable, lookMode)
  // the savers, uploads and Check / Look jobs of this dataset live above the page: they are here when the page opens again
  const stores = useMemo(() => storesFor(id, () => draftStore.flush()), [id])
  const registry = stores.savers
  useEffect(() => () => registry.flushAll(), [registry])
  useEffect(() => {
    if (query.trim() === q) return
    const t = setTimeout(() => { registry.flushAll(); setQ(query.trim()); setOffset(0) }, 300)
    return () => clearTimeout(t)
  }, [query, q, registry, setOffset])
  useEffect(() => { seeded.current = false }, [id])
  // a pictures answer is taken by the boxes that are saved and were not saved after it was asked
  useEffect(() => { if (pics.data) registry.sync(pics.data.pictures.filter((p) => !p.moved), pics.askedAt) }, [pics.data, pics.askedAt, registry])
  useEffect(() => {
    const on = (e: BeforeUnloadEvent) => { if (leaveWarning(id)) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', on)
    return () => window.removeEventListener('beforeunload', on)
  }, [id])
  useEffect(() => { setRefOverride({}) }, [pics.data])
  useEffect(() => {
    if (seeded.current || !lookRead.look) return
    seeded.current = true
    // (the answer kept from an earlier visit may still name a picture set aside since)
    const left = stores.aside.getSnapshot().gone
    setBaselines(new Set((lookRead.look.baselines ?? []).filter((n) => !left.has(asideKey(n, false)))))
  }, [lookRead.look, stores])
  // the marks and baselines are the kind's own: a change of kind seeds them again
  useEffect(() => { seeded.current = false; setBaselines(new Set()) }, [lookMode])
  const changed = () => { registry.forget(); pics.reload(); lst.reload(); lookRead.reload() }
  const copyJob = useJob((j) => {
    lst.reload()
    pics.reload()
    if (j.state === 'done') {
      const r = (j.result ?? {}) as { copied?: number; kept?: number; skipped?: number }
      toast(`Copied ${r.copied ?? 0}, kept ${r.kept ?? 0} that were already here, skipped ${r.skipped ?? 0}.`)
    }
  })
  const hfJob = useJob((j) => { lst.reload(); pics.reload(); if (j.state === 'done') toast('The Hugging Face zip is downloaded and unzipped.') })
  const uploads = useUploads(stores.uploads, () => { lst.reload(); pics.reload() })
  const aside = useAside(stores.aside, (refs) => { lst.reload(); pics.reload(); lookRead.reload(); if (refs) void draftStore.load() },
    // a picture set aside is no baseline any more: the next Look scan would be refused for a file that is not there
    (name) => setBaselines((cur) => (cur.has(name) ? new Set([...cur].filter((n) => n !== name)) : cur)))
  // the server's `training` flag says whether a row of the settings counts as this dataset: read again when the draft changes
  const draftRev = snap.draft?.rev
  const lastRev = useRef(draftRev)
  useEffect(() => {
    if (lastRev.current !== draftRev) { lastRev.current = draftRev; lst.reload() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draftRev])

  const training = item ? item.training : false
  const columns = phone ? PHONE_COLUMNS : cols
  const total = pics.data?.total ?? 0
  const matching = pics.data?.matching ?? total
  const filtered = q !== '' || show !== 'all'
  // a kept page of pictures may be past the end now (the dataset shrank): go to the last page that exists
  useEffect(() => {
    if (!pics.data || pics.loading || offset <= 0 || offset < matching) return
    setOffset(matching <= 0 ? 0 : Math.floor((matching - 1) / PAGE_SIZE) * PAGE_SIZE)
  }, [pics.data, pics.loading, matching, offset, setOffset])
  // a picture just moved is not shown from a list read before the move
  const pictures = (pics.data?.pictures ?? []).filter((p) => !((aside.gone.get(asideKey(p.name, !!p.moved)) ?? 0) > pics.askedAt))
  const names = pictures.map((p) => p.name)
  const range = `${(offset + 1).toLocaleString('en-US')} to ${Math.min(offset + PAGE_SIZE, matching).toLocaleString('en-US')} of ${matching.toLocaleString('en-US')}`
  const countLine = !filtered
    ? matching === 0 ? (pics.loading ? 'Loading the pictures.' : count(pics.data?.recordings) > 0 ? `No pictures, ${plural(count(pics.data?.recordings), 'recording')} (a voice trains from these).` : 'No pictures.') : `Pictures ${range}`
    : matching === 0 ? (pics.loading ? 'Loading the pictures.' : show === 'moved' && !q ? 'Nothing is set aside.' : 'No picture matches.')
      : `${show === 'moved' ? 'Set aside' : 'Matches'} ${range}${show === 'moved' ? '' : ` (${plural(total, 'picture')} in the dataset)`}`
  const look = lookRead.look

  const guard = async (fn: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try {
      await fn()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  /** Go (the dataset is gone, or the person said yes to leaving). */
  const close = () => { if (panel) onClose?.(); else navigate(placeHref('datasets')) }
  /** Close by the person's own action: unsaved captions and running uploads ask first. */
  const askClose = () => { if (confirmLeave(id)) close() }

  const toggleTrain = () => {
    if (!item || !snap.draft) return
    const cur = snap.draft.values.datasets
    if (!training) {
      draftStore.set('datasets', tickDataset(cur, item.path, snap.draft.values.resolutions))
    } else {
      // every row the settings hold for this folder goes
      const list = Array.isArray(cur) ? (cur as { path?: string }[]) : []
      const gone = new Set(item.draft_rows ?? [])
      const next = list.filter((_, i) => !gone.has(i))
      if (next.length === list.length) { toast('The settings do not hold a row for this dataset any more. Reload the page.', 'info'); lst.reload(); return }
      draftStore.set('datasets', next)
    }
    void draftStore.flush().then(() => lst.reload())
  }
  const toggleRef = (name: string, kind: 'face' | 'body') => {
    if (!item) return
    const key = kind === 'face' ? 'face_refs' : 'body_refs'
    if (!snap.draft) { toast('The settings are not loaded yet.', 'info'); return }
    // the settings keep the list as text, one path per line
    const raw = draftStore.valueOf(key)
    const list: string[] = Array.isArray(raw) ? raw.map(String) : typeof raw === 'string' ? raw.split(/\r?\n/).filter((l) => l.trim()) : []
    const full = picturePath(item.path, name)
    const pic = pictures.find((p) => p.name === name)
    const on = refOverride[`${kind}:${name}`] ?? (pic ? pic.refs[kind] : false)
    if (on) {
      const next = list.filter((p) => !refLineMatches(p, item.path, name))
      if (next.length === list.length) { toast('This picture counts as a reference through a folder in the settings. Take the folder out in Train.', 'info'); return }
      draftStore.set(key, next.join('\n'))
    } else draftStore.set(key, [...list, full].join('\n'))
    setRefOverride({ ...refOverride, [`${kind}:${name}`]: !on })
  }
  const toggleBaseline = (name: string) => {
    const next = new Set(baselines)
    if (!next.delete(name)) next.add(name)
    setBaselines(next)
  }

  /** Read one picture's caption file again over what its box holds (a refused save of a changed target). */
  const reloadCaption = async (name: string) => {
    try {
      const r = await getJson<PicturesAnswer>(picturesPath(id, offset, PAGE_SIZE, q, show))
      const p = r.pictures.find((x) => x.name === name)
      if (p) registry.resetOne(p)
      else registry.drop(name) // it no longer passes the filter: its box starts from the file at the next read
      pics.reload()
    } catch (e) {
      setError(errText(e))
    }
  }

  // ---- header actions
  const startCopy = async (path: string) => {
    const r = await sendJson<{ job?: string | { id: string } }>('POST', dsPath(id, '/copy-from'), { path })
    const j = jobId(r)
    if (j) copyJob.track(j)
    setDialog(null)
    lst.reload()
  }
  const askDelete = () => guard(async () => { setPlan(await sendJson<Plan>('POST', dsPath(id, '/delete'), { apply: false })) })
  const doDelete = async (p: Plan) => {
    try {
      await sendJson('POST', dsPath(id, '/delete'), { apply: true, token: p.token })
    } catch (e) {
      if (e instanceof ApiError && e.code === 'changed') throw new ApiError(e.status, e.code, 'The dataset changed since this plan. Close this and press Delete again.')
      throw e
    }
    // a dataset with a zip in Google Drive stays in the list: the page stays and shows what is left
    const stays = !!item?.drive
    toast(stays ? `Deleted the folder of ${item.name}. Its zip stays in Google Drive.` : `Deleted ${item?.name ?? 'the dataset'}.`)
    setPlan(null)
    void draftStore.load()
    if (stays) lst.reload()
    else close()
  }
  // the confirms below throw on a refusal: their dialogs show it and stay open
  const doRemove = async () => {
    const e = await lst.unlist(id)
    if (e) throw new Error(e)
    toast(`Removed ${item?.name ?? 'the folder'} from the list. The folder stays where it was.`)
    setDialog(null)
    close()
  }
  const downloadHf = async (token?: string) => {
    if (!item?.hf) return
    // always two calls: the plan (what a download replaces), then the apply with its token
    if (!token) { setHfPlan(await sendJson<Plan>('POST', hfPath(item.hf.name, '/download'), { apply: false })); return }
    const r = await sendJson<{ job?: string | { id: string } }>('POST', hfPath(item.hf.name, '/download'), { apply: true, token })
    setHfPlan(null)
    const j = jobId(r)
    if (j) hfJob.track(j)
    lst.reload()
  }
  const askDownload = () => guard(() => downloadHf())
  const toggleSaveCache = async () => {
    if (!item?.hf) return
    setError(null)
    try {
      await sendJson('PUT', hfPath(item.hf.name, '/save_cache'), { on: !item.hf.save_cache })
      lst.reload()
    } catch (e) { setError(errText(e)) }
  }

  // ---- not usable
  if (lst.loading && !lst.list) return <div className={`ds ds--${panel ? 'panel' : 'page'}`}><p className="rz-muted" role="status">Loading the dataset.</p></div>
  if (!item) {
    return (
      <div className="ds ds--page">
        <PageBar panel={panel} onBack={askClose} title="Dataset" />
        {!panel && <h1 className="ds-h1">{lst.error ? 'Dataset' : 'Dataset not found'}</h1>}
        <div className="rp-empty rp-empty--page" role="alert"><I.Error className="rz-icon" aria-hidden /><span>{lst.error ?? 'No such dataset: it is not in the list.'}</span></div>
      </div>
    )
  }
  const hf = item.hf
  const inUse = item.in_use
  return (
    <div className={`ds ds--${panel ? 'panel' : 'page'}`} data-testid="dataset-page">
      <PageBar panel={panel} onBack={askClose} title={item.name} id={id} />
      <header className="ds-head">
        <div className="ds-head__title">
          <h1 className="ds-h1">{item.name}</h1>
          {item.source !== 'drive' && <p className="ds-path" title={item.path}>{item.path}</p>}
          <div className="ds-badges"><ItemBadges d={item} />{training && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Check className="rz-icon" aria-hidden />Training</span>}</div>
          {item.source !== 'drive' && <p className="rz-muted ds-counts">{plural(count(item.images), 'picture')}, {count(item.captions).toLocaleString('en-US')} captioned{count(item.videos) > 0 ? `, ${plural(count(item.videos), 'video')}` : ''}{count(item.recordings) > 0 ? `, ${plural(count(item.recordings), 'recording')}` : ''}</p>}
          {inUse && <p className="ds-note" role="status"><I.Clock className="rz-icon" aria-hidden />{inUse}</p>}
          {item.note ? <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{item.note}</p> : item.network && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />This is a folder on the network: it can be slow.</p>}
        </div>
        {item.source !== 'draft' ? (
          <div className="ds-actions">
            {usable && <label className="rz-check ds-train"><CheckBox checked={training} onChange={toggleTrain} label="Train on this dataset" /><span className="rz-check__label">Train on this dataset</span></label>}
            <div className="ds-actions__row">
              {usable && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => fileInput.current?.click()}><I.Upload className="rz-icon" aria-hidden />Upload</button>}
              <input ref={fileInput} type="file" multiple hidden aria-label="Choose files to upload" onChange={(e) => { const f = Array.from(e.target.files ?? []); e.target.value = ''; if (f.length) uploads.add(f) }} />
              {usable && <button type="button" className="rz-btn rz-btn--secondary" disabled={!!inUse} onClick={() => setDialog('copy')}><I.Copy className="rz-icon" aria-hidden />Copy from a folder</button>}
              {hf && <button type="button" className="rz-btn rz-btn--secondary" disabled={!!inUse} aria-disabled={busy || undefined} onClick={() => { if (!busy) void askDownload() }}><I.Download className="rz-icon" aria-hidden />{hf.downloaded ? 'Download again' : 'Download here'}</button>}
              {hf && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setDialog('password')}><I.Pencil className="rz-icon" aria-hidden />Change password</button>}
              {hf && <button type="button" className="rz-btn rz-btn--secondary" disabled={!!inUse} onClick={() => setDialog('forget')}><I.X className="rz-icon" aria-hidden />Forget</button>}
              {item.source === 'registry' && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setDialog('remove')}><I.ListX className="rz-icon" aria-hidden />Remove from list</button>}
              {item.deletable && usable && <button type="button" className="rz-btn rz-btn--danger" disabled={!!inUse} aria-disabled={busy || undefined} onClick={() => { if (!busy) void askDelete() }}><I.Trash className="rz-icon" aria-hidden />Delete dataset</button>}
            </div>
            {hf && (
              <div className="ds-cache">
                <label className="rz-check ds-train" title={SAVE_CACHE_TIP}><CheckBox checked={!!hf.save_cache} onChange={() => { void toggleSaveCache() }} label="Save cache for reuse" /><span className="rz-check__label">Save cache for reuse</span></label>
                {hf.cache && <p className="rz-muted ds-counts" data-testid="saved-cache">{cacheText(hf.cache)}</p>}
              </div>
            )}
          </div>
        ) : null}
      </header>
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {(item.drive || item.drive_save) && <DriveDatasetPanel key={item.id} item={item} local={local.local} onChanged={lst.reload} onGone={close} />}
      {!usable && (
        <div className="rp-empty rp-empty--page" role="status">
          <I.Info className="rz-icon" aria-hidden />
          <span>{item.source === 'draft' ? (item.note || (item.network ? NETWORK_NOTE : 'Add this folder to the list first.')) : item.hf && !item.hf.downloaded ? 'Not downloaded yet: press Download here.' : item.source === 'drive' ? 'This dataset is a zip in Google Drive. Its folder is not on this PC, so there are no pictures to show. When you send it to an instance, the instance downloads the zip.' : 'This folder is not on this PC any more.'}</span>
          {item.source === 'draft' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => { void lst.add(item.path).then((r) => { if (r.error) setError(r.error) }) }}><I.ListPlus className="rz-icon" aria-hidden />Add to list</button>}
        </div>
      )}
      {copyJob.job && <JobBar job={copyJob.job} label="Copy" onCancel={() => { void copyJob.cancel() }} onClear={copyJob.clear} />}
      {hfJob.job && <JobBar job={hfJob.job} label="Download" onCancel={() => { void hfJob.cancel() }} onClear={hfJob.clear} />}
      <UploadList items={uploads.items} onResume={uploads.resume} onCancel={uploads.cancel} onCancelAll={uploads.cancelAll} onClear={uploads.clear} />
      {usable && (
        <>
          <div className="ds-tabs" role="group" aria-label="What to do">
            {TOOLS.map((t) => <button key={t.id} type="button" className="rz-chip" aria-pressed={tool === t.id} onClick={() => setTool(t.id)}>{t.label}</button>)}
          </div>
          {tool === 'pictures' && (
            <section aria-label="Pictures">
              <div className="ds-filter">
                <label className="ds-f ds-filter__q">
                  <span>Caption contains</span>
                  <input className="rz-input" type="search" value={query} onChange={(e) => setQuery(e.target.value)} aria-describedby={`${id}-qhint`} />
                  <span className="ds-filter__hint" id={`${id}-qhint`} aria-hidden>Looks in every caption of the dataset. Capitals do not matter.</span>
                </label>
                <div className="ds-f">
                  <span aria-hidden>Show</span>
                  <div className="ds-tabs" role="group" aria-label="Show">
                    {SHOW_FILTERS.map((f) => <button key={f.id} type="button" className="rz-chip" aria-pressed={show === f.id} onClick={() => { registry.flushAll(); setShow(f.id); setOffset(0) }}>{show === f.id && <I.Check className="rz-icon" aria-hidden />}{f.label}</button>)}
                  </div>
                  <span className="ds-filter__hint">{SHOW_FILTERS.find((f) => f.id === show)?.hint}</span>
                </div>
              </div>
              <div className="ds-bar">
                <span className="rz-muted rz-tnum" role="status">{countLine}</span>
                <span className="grow" />
                {!phone && (
                  <label className="ds-cols"><span className="rz-faint">Columns</span>
                    <select className="rz-select" aria-label="Columns" value={cols} onChange={(e) => setCols(Number(e.target.value))}>{COLUMN_CHOICES.map((c) => <option key={c} value={c}>{c}</option>)}</select>
                  </label>
                )}
              </div>
              {pics.data?.control_note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{pics.data.control_note}</p>}
              {pics.data?.control_hint && <p className="ds-note ds-note--warn" data-testid="control-hint"><I.Warn className="rz-icon" aria-hidden />{pics.data.control_hint}</p>}
              {pics.data?.left_out && <p className="ds-note ds-note--warn" data-testid="left-out"><I.Warn className="rz-icon" aria-hidden />{pics.data.left_out}</p>}
              {pics.data?.pairs && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />Control folder {pics.data.pairs.control_dir}: {plural(countOf(pics.data.pairs.missing), 'picture')} without a pair, {plural(countOf(pics.data.pairs.duplicates), 'duplicate')}.</p>}
              {pics.data?.json_captions && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />This model reads JSON captions: the boxes below are .json files.</p>}
              {pics.error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{pics.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={pics.reload}>Try again</button></p>}
              {pictures.length > 0 && <p className="rz-muted ds-filter__hint">{show === 'moved' ? 'Restore puts a picture and its caption back into the dataset.' : 'Set aside moves a picture and its caption to excluded_by_look, which never trains. Nothing is deleted.'}</p>}
              {pictures.length > 0 && show !== 'moved' && (pics.data?.pairs
                ? <p className="ds-note"><I.Info className="rz-icon" aria-hidden />Ignore areas is not offered here: edit training does not use painted areas.</p>
                : <p className="rz-muted ds-filter__hint">Ignore areas lets you paint over parts of a photo that training should ignore.</p>)}
              <ul className="ds-grid" style={{ '--ds-cols': columns } as CSSProperties}>
                {pictures.map((p, i) => p.moved ? (
                  <AsideCard key={`moved:${p.name}`} id={id} pic={p} moving={aside.busy.has(asideKey(p.name, true))}
                    onOpen={() => setViewer({ names, index: i, moved: true })} onRestore={() => stores.aside.restore(p.name)} />
                ) : (
                  <PictureCard key={p.name} id={id} pic={p} saver={registry.get(p)}
                    moving={aside.busy.has(asideKey(p.name, false))} onAside={() => stores.aside.setAside(p.name, p.refs.face || p.refs.body || !!refOverride[`face:${p.name}`] || !!refOverride[`body:${p.name}`])}
                    face={refOverride[`face:${p.name}`] ?? p.refs.face} body={refOverride[`body:${p.name}`] ?? p.refs.body}
                    baseline={baselines.has(p.name)} marked={look ? look.marks.includes(p.name) : p.look?.marked ?? false}
                    score={look && typeof look.scores[p.name] === 'number' ? (look.scores[p.name] as number) : p.look?.score ?? null}
                    onPaint={pics.data?.pairs ? undefined : () => { registry.flushAll(); setPainting(p.name) }} unsavedPaint={painting !== p.name && stores.masks.has(p.name)}
                    onOpen={() => setViewer({ names, index: i })} onRef={(k) => toggleRef(p.name, k)} onBaseline={() => toggleBaseline(p.name)} onReload={() => { void reloadCaption(p.name) }} />
                ))}
              </ul>
              {matching > PAGE_SIZE && (
                <div className="ds-pager">
                  <button type="button" className="rz-btn rz-btn--secondary" disabled={offset === 0} onClick={() => { registry.flushAll(); setOffset(Math.max(0, offset - PAGE_SIZE)) }}><I.ChevronLeft className="rz-icon" aria-hidden />Previous</button>
                  <button type="button" className="rz-btn rz-btn--secondary" disabled={offset + PAGE_SIZE >= matching} onClick={() => { registry.flushAll(); setOffset(offset + PAGE_SIZE) }}>Next<I.ChevronRight className="rz-icon" aria-hidden /></button>
                </div>
              )}
            </section>
          )}
          {tool === 'bulk' && <BulkPanel id={id} savers={registry} onChanged={changed} />}
          {tool === 'check' && <CheckPanel id={id} store={stores.check} inUse={inUse} onShow={(ns) => setViewer({ names: ns, index: 0 })} onNoCaption={() => { setQuery(''); setShow('no_caption'); setOffset(0); setTool('pictures') }} onChanged={() => { lst.reload(); pics.reload() }} />}
          {tool === 'look' && <LookPanel id={id} store={stores.look} inUse={inUse} look={look} mode={lookMode} onMode={setLookMode} readError={lookRead.error} reload={lookRead.reload} baselines={baselines} onChanged={() => { pics.reload(); lst.reload() }} />}
        </>
      )}
      {viewer && (
        <Viewer items={viewer.names.map((n): ViewerItem => ({ url: imageUrl(id, n, viewer.moved), caption: n, score: !viewer.moved && look && typeof look.scores[n] === 'number' ? `Look ${(look.scores[n] as number).toFixed(2)}` : undefined }))}
          index={viewer.index} onIndex={(i) => setViewer({ ...viewer, index: i })} onClose={() => setViewer(null)} />
      )}
      {painting != null && <MaskEditor key={painting} id={id} name={painting} drafts={stores.masks} onSaved={pics.reload} onClose={() => setPainting(null)} />}
      {dialog === 'copy' && <CopyDialog local={local.local && local.native_dialog} onClose={() => setDialog(null)} onStart={startCopy} />}
      {dialog === 'password' && hf && <PasswordDialog name={hf.name} local={local.local} onClose={() => setDialog(null)} />}
      {dialog === 'forget' && hf && <ForgetDialog name={hf.name} onClose={() => setDialog(null)} onDone={(deleted) => { setDialog(null); lst.reload(); toast(deleted ? 'Forgot the zip and deleted its folder.' : 'Forgot the zip. The folder stays.'); if (deleted) { void draftStore.load(); close() } }} />}
      {dialog === 'remove' && (
        <PlanDialog title={`Remove ${item.name} from the list?`} plan={{ token: '' }} confirm="Remove from list"
          lead={['Only the place of this folder in the list is forgotten, and it is unticked for training.', 'The folder, its pictures and its captions stay on disk where they are. Nothing goes to the Recycle Bin.']}
          onConfirm={doRemove} onClose={() => setDialog(null)} />
      )}
      {plan && (
        <PlanDialog title={`Delete ${item.name}?`} plan={plan} danger confirm="Delete dataset"
          lead={[`This deletes the folder ${item.path} and everything in it.`, 'It is also unticked for training.']}
          onConfirm={doDelete} onClose={() => setPlan(null)} />
      )}
      {hfPlan && (
        <PlanDialog title={hf?.downloaded ? 'Download the zip again?' : 'Download the zip?'} plan={hfPlan} confirm="Download" onConfirm={async (p) => { await downloadHf(p.token) }} onClose={() => setHfPlan(null)} />
      )}
    </div>
  )
}

function PageBar({ panel, onBack, title, id }: { panel?: boolean; onBack: () => void; title: string; id?: string }) {
  return (
    <div className="ds-bar ds-bar--top">
      {panel
        ? <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={onBack}><I.X className="rz-icon" aria-hidden />Close</button>
        : <a href={placeHref('datasets')} className="rz-btn rz-btn--ghost rz-btn--sm" aria-label="Back to Datasets" onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); onBack() } }}><I.ArrowLeft className="rz-icon" aria-hidden />Datasets</a>}
      <span className="rz-muted ds-bar__title">{title}</span>
      <span className="grow" />
      {panel && id && <AppLink href={datasetHref(id)} className="rz-btn rz-btn--ghost rz-btn--sm" label="Open as a page"><I.ExternalLink className="rz-icon" aria-hidden />Open as a page</AppLink>}
    </div>
  )
}

// ---------------------------------------------------------------- the side panel of the Train page

/** The dataset of a row of the Train page's list, as a side panel: looked up by its path; a row that is only in the settings is added first. */
export function DatasetSidePanel({ path, onClose }: { path: string; name?: string; onClose: () => void }) {
  const lst = useDatasetList()
  const item = lst.list?.find((d) => normPath(d.path) === normPath(path)) ?? null
  const [error, setError] = useState<string | null>(null)
  const [id, setId] = useState<string | null>(null)
  const shown = id ?? (item && canOpen(item) ? item.id : null)
  const ref = useRef<HTMLElement>(null)
  const phone = typeof window !== 'undefined' && window.innerWidth < 700
  // focus goes in, and back to where it was when the panel closes
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null
    ref.current?.focus()
    return () => { before?.focus?.() }
  }, [])
  const askClose = () => { if (!shown || confirmLeave(shown)) onClose() }
  return (
    <section ref={ref} tabIndex={-1} className="ds-sheet" role="dialog" aria-modal={phone ? true : undefined} aria-label="Dataset"
      onKeyDown={(e) => { if (e.key === 'Escape' && !e.defaultPrevented && !(e.target as HTMLElement).closest?.('[role="dialog"][aria-modal="true"]:not(.ds-sheet)')) { e.stopPropagation(); askClose() } }}>
      {shown ? <DatasetPage key={shown} id={shown} panel onClose={onClose} /> : (
        <div className="ds ds--panel">
          <PageBar panel onBack={onClose} title="Dataset" />
          {lst.loading && !lst.list && <p className="rz-muted" role="status">Looking for the dataset.</p>}
          {lst.error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{lst.error}</p>}
          {lst.list && !item && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />This folder is not in the list of datasets.</p>}
          {item && !canOpen(item) && (
            <div className="ds-note-box">
              <p>{item.note ?? (item.network ? NETWORK_NOTE : 'This folder is only in the settings. Add it to the list to open it.')}</p>
              {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
              <button type="button" className="rz-btn rz-btn--secondary" onClick={() => { void lst.add(item.path).then((r) => { if (r.id) setId(r.id); else if (r.error) setError(r.error) }) }}><I.ListPlus className="rz-icon" aria-hidden />Add to list</button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

