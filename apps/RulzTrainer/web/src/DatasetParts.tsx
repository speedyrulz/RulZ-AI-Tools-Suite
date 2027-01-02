// Parts of the dataset page (phase 5): a job's progress, the two-call confirm, a picture with its caption box, the bulk
// caption panel and the upload list. Styles are in datasets.css.
import { memo, useEffect, useState, useSyncExternalStore } from 'react'
import * as I from './icons'
import { ApiError, getJson, sendJson } from './api'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import {
  EMPTY_BULK, bulkBody, bulkReady, errText, failedText, flagText, plural, planLines, skippedText, thumbUrl, undoText,
  type BulkForm, type BulkPreview, type CaptionSaver, type Job, type Picture, type Plan, type UndoAnswer, type UndoInfo, dsPath
} from './datasetModel'
import { HEAVY, ignoredText } from './maskModel'
import type { UploadItem, SaverRegistry } from './datasetStore'

// ---------------------------------------------------------------- a job

export function JobBar({ job, label, onCancel, onClear }: { job: Job; label: string; onCancel: () => void; onClear: () => void }) {
  const running = job.state === 'running'
  const known = typeof job.progress === 'number'
  const pct = Math.max(0, Math.min(100, Math.round((job.progress ?? 0) * 100)))
  return (
    <div className={`ds-job ds-job--${job.state}`} role="status" aria-label={label}>
      <div className="ds-job__line">
        {running && <><I.Clock className="rz-icon" aria-hidden /><b>{label}: running</b></>}
        {job.state === 'done' && <><I.Check className="rz-icon" aria-hidden /><b>{label}: done</b></>}
        {job.state === 'failed' && <><I.Error className="rz-icon" aria-hidden /><b>{label}: failed</b></>}
        {job.state === 'cancelled' && <><I.Stop className="rz-icon" aria-hidden /><b>{label}: cancelled</b></>}
        <span className="rz-muted ds-job__text">{job.kind === 'drive' && job.state === 'done' ? '' : job.text}</span>
        <span className="grow" />
        {running && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={onCancel}>Cancel</button>}
        {!running && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Hide ${label}`} title={`Hide ${label}`} onClick={onClear}><I.X className="rz-icon" aria-hidden /></button>}
      </div>
      {running && (
        <div className="rz-progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={known ? pct : undefined}>
          <div className={`rz-progress__fill${known ? '' : ' rz-progress__fill--busy'}`} style={known ? { width: `${pct}%` } : undefined} />
        </div>
      )}
      {job.state === 'failed' && job.error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{job.error}</p>}
    </div>
  )
}

// ---------------------------------------------------------------- the two-call confirm

/**
 * The first call (`apply:false`) gave a plan; this dialog says in its words what is deleted, what goes to the Recycle Bin and
 * what is only forgotten, and its button sends the second call with the plan's token. A 409 `changed` says to look again.
 */
export function PlanDialog(props: {
  title: string
  plan: Plan
  /** Lines before the plan's own (what is only forgotten, say). */
  lead?: string[]
  /** Words for the plan's count when it has no pictures (what the count counts). */
  what?: string
  confirm: string
  danger?: boolean
  onConfirm: (plan: Plan) => Promise<void>
  onClose: () => void
  /** The plan's picture names, when it names them (a few are listed). */
  names?: unknown
  children?: React.ReactNode
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const lines = [...(props.lead ?? []), ...planLines(props.plan, props.what)]
  const go = async () => {
    setBusy(true)
    setError(null)
    try {
      await props.onConfirm(props.plan)
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title={props.title} onClose={() => { if (!busy) props.onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={props.onClose}>Cancel</button>
        <button type="button" className={`rz-btn ${props.danger ? 'rz-btn--danger' : 'rz-btn--primary'}`} disabled={busy} onClick={() => { void go() }}>{props.confirm}</button>
      </>}>
      <div className="ds-plan">
        {lines.map((l, i) => <p key={i}>{l}</p>)}
        {Array.isArray(props.names) && props.names.length > 0 && <p className="rz-faint">{props.names.slice(0, 8).map(String).join(', ')}{props.names.length > 8 ? `, and ${props.names.length - 8} more` : ''}</p>}
        {props.children}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}

// ---------------------------------------------------------------- a caption box

function SaveLine({ saver, onReload }: { saver: CaptionSaver; onReload?: () => void }) {
  const v = useSyncExternalStore(saver.subscribe, saver.getSnapshot)
  if (v.state === 'changed') {
    return (
      <div className="ds-cap__line ds-cap__line--warn" role="status">
        <span className="ds-cap__state"><I.Warn className="rz-icon" aria-hidden />Changed elsewhere</span>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => saver.useMine()}>Use mine</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => saver.loadTheirs()}>Load theirs</button>
      </div>
    )
  }
  if (v.state === 'target') {
    return (
      <div className="ds-cap__line ds-cap__line--warn" role="alert">
        <span className="ds-cap__state"><I.Warn className="rz-icon" aria-hidden />{v.message}</span>
        {onReload && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={onReload}>Reload</button>}
      </div>
    )
  }
  if (v.state === 'error') {
    return (
      <div className="ds-cap__line ds-cap__line--bad" role="alert">
        <span className="ds-cap__state"><I.Error className="rz-icon" aria-hidden />Error: {v.message}</span>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => saver.retry()}>Try again</button>
      </div>
    )
  }
  if (v.state === 'saving') return <div className="ds-cap__line" role="status"><span className="ds-cap__state"><I.Clock className="rz-icon" aria-hidden />Saving</span></div>
  if (v.state === 'dirty') return <div className="ds-cap__line" role="status"><span className="ds-cap__state"><I.Clock className="rz-icon" aria-hidden />Saving soon</span></div>
  if (!v.text.trim()) {
    return (
      <div className="ds-cap__line ds-cap__line--warn" role="status">
        <span className="ds-cap__state"><I.Warn className="rz-icon" aria-hidden />No caption</span>
        {v.warning && <span className="ds-cap__warn"><I.Warn className="rz-icon" aria-hidden />{v.warning}</span>}
      </div>
    )
  }
  return (
    <div className="ds-cap__line" role="status">
      <span className="ds-cap__state ds-cap__state--ok"><I.Check className="rz-icon" aria-hidden />Saved</span>
      {v.warning && <span className="ds-cap__warn"><I.Warn className="rz-icon" aria-hidden />{v.warning}</span>}
    </div>
  )
}

export function CaptionBox({ saver, name, json, onReload, error, locked }: { saver: CaptionSaver; name: string; json: boolean; onReload?: () => void; error?: string; locked?: boolean }) {
  const v = useSyncExternalStore(saver.subscribe, saver.getSnapshot)
  return (
    <div className="ds-cap">
      <textarea
        className={`ds-cap__box${json ? ' ds-cap__box--json' : ''}`}
        aria-label={`Caption of ${name}`}
        rows={3}
        spellCheck={false}
        value={v.text}
        readOnly={!!error || !!locked}
        onChange={(e) => { if (!error && !locked) saver.edit(e.target.value) }}
        onBlur={() => saver.flush()}
      />
      {error ? <div className="ds-cap__line ds-cap__line--bad" role="alert"><span className="ds-cap__state"><I.Error className="rz-icon" aria-hidden />{error}</span></div> : <SaveLine saver={saver} onReload={onReload} />}
    </div>
  )
}

// ---------------------------------------------------------------- a picture

export function PictureCard(props: {
  id: string
  pic: Picture
  saver: CaptionSaver
  face: boolean
  body: boolean
  baseline: boolean
  marked: boolean
  score: number | null
  onOpen: () => void
  onRef: (kind: 'face' | 'body') => void
  onBaseline: () => void
  /** Read this picture's caption file again (after a refused save of a changed target). */
  onReload?: () => void
  /** Move this picture out of the dataset; `moving` while that waits or runs. */
  onAside: () => void
  moving: boolean
  /** Open the "Ignore areas" editor; absent where painted areas are not used (edit pairs). */
  onPaint?: () => void
  /** Paint on this picture that was not saved. */
  unsavedPaint?: boolean
}) {
  const { pic } = props
  return (
    <li className={`ds-pic${props.marked ? ' ds-pic--marked' : ''}`}>
      <button type="button" className="ds-pic__thumb" aria-label={`Open ${pic.name} full size`} onClick={props.onOpen}>
        <img src={thumbUrl(props.id, pic.name)} alt="" loading="lazy" />
      </button>
      <div className="ds-pic__meta">
        <b className="ds-pic__name" title={pic.name}>{pic.name}</b>
        <span className="rz-faint rz-tnum">{props.score != null && <>Look {props.score.toFixed(2)}</>}</span>
      </div>
      {props.marked && <span className="rz-badge rz-badge--sm rz-badge--warn ds-pic__mark"><I.EyeOff className="rz-icon" aria-hidden />Marked</span>}
      <IgnoredLines pic={pic} />
      {props.unsavedPaint && <span className="ds-pic__flags"><I.Warn className="rz-icon" aria-hidden /><span>Painted areas not saved</span></span>}
      {!!pic.flags?.length && <span className="ds-pic__flags"><I.Warn className="rz-icon" aria-hidden /><span>Flagged: {flagText(pic.flags)}</span></span>}
      <CaptionBox saver={props.saver} name={pic.name} json={pic.caption.kind === 'json'} onReload={props.onReload} error={pic.caption.error} locked={props.moving} />
      <div className="ds-pic__tog" role="group" aria-label={`Roles of ${pic.name}`}>
        <button type="button" className="rz-chip" disabled={props.moving} aria-pressed={props.face} onClick={() => props.onRef('face')}>Face ref</button>
        <button type="button" className="rz-chip" disabled={props.moving} aria-pressed={props.body} onClick={() => props.onRef('body')}>Body ref</button>
        <button type="button" className="rz-chip" disabled={props.moving} aria-pressed={props.baseline} onClick={props.onBaseline}>Baseline</button>
      </div>
      <div className="ds-pic__acts">
        {props.onPaint && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={props.moving} aria-label={`Ignore areas of ${pic.name}`} onClick={props.onPaint}><I.Brush className="rz-icon" aria-hidden />Ignore areas</button>}
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={props.moving} aria-label={`Set aside ${pic.name}`} onClick={props.onAside}>
          {props.moving ? <><I.Clock className="rz-icon" aria-hidden />Setting aside</> : <><I.Archive className="rz-icon" aria-hidden />Set aside</>}
        </button>
      </div>
    </li>
  )
}

/** How much of a picture is ignored in training, on its card. */
function IgnoredLines({ pic }: { pic: Picture }) {
  const share = pic.ignored
  const heavy = share != null && share > HEAVY
  return (
    <>
      {share != null && <span className={`rz-badge rz-badge--sm ds-pic__mark${heavy ? ' rz-badge--warn' : ''}`}>{heavy ? <I.Warn className="rz-icon" aria-hidden /> : <I.Brush className="rz-icon" aria-hidden />}{ignoredText(share)}</span>}
      {pic.ignored_problem && <span className="ds-pic__flags"><I.Warn className="rz-icon" aria-hidden /><span>{pic.ignored_problem}</span></span>}
    </>
  )
}

/** A set aside picture: what it is and its caption, read only, and the way back. */
export function AsideCard({ id, pic, moving, onOpen, onRestore }: { id: string; pic: Picture; moving: boolean; onOpen: () => void; onRestore: () => void }) {
  return (
    <li className="ds-pic">
      <button type="button" className="ds-pic__thumb" aria-label={`Open ${pic.name} full size`} onClick={onOpen}>
        <img src={thumbUrl(id, pic.name, true)} alt="" loading="lazy" />
      </button>
      <div className="ds-pic__meta"><b className="ds-pic__name" title={pic.name}>{pic.name}</b></div>
      <span className="ds-pic__flags"><I.Archive className="rz-icon" aria-hidden /><span>Set aside</span></span>
      <IgnoredLines pic={pic} />
      <p className="ds-pic__text" tabIndex={0} aria-label={`Caption of ${pic.name}`}>{pic.caption.error ?? (pic.caption.text || 'No caption.')}</p>
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={moving} aria-label={`Restore ${pic.name}`} onClick={onRestore}>
        {moving ? <><I.Clock className="rz-icon" aria-hidden />Restoring</> : <><I.RotateCcw className="rz-icon" aria-hidden />Restore</>}
      </button>
    </li>
  )
}

// ---------------------------------------------------------------- bulk caption changes

/** A bulk change must not run over captions that are still being typed or refused: the words that say which, or null. */
export function unresolvedText(savers: SaverRegistry): string | null {
  const bad = savers.blockers()
  if (!bad.length) return null
  return `The captions of ${bad.slice(0, 3).join(', ')}${bad.length > 3 ? ` and ${bad.length - 3} more` : ''} are not saved. Use mine, load theirs or reload them on the Pictures tab first.`
}

export function BulkPanel({ id, savers, onChanged }: { id: string; savers: SaverRegistry; onChanged: () => void }) {
  const [form, setForm] = useState<BulkForm>(EMPTY_BULK)
  const [preview, setPreview] = useState<BulkPreview | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [undo, setUndo] = useState<UndoInfo | null>(null)
  const [undone, setUndone] = useState<string | null>(null)
  /** Captions another program changed during the pass: left alone. */
  const [left, setLeft] = useState<string[]>([])
  /** Writes that failed in the last apply. */
  const [failed, setFailed] = useState<string[]>([])
  const [undoTick, setUndoTick] = useState(0)
  const base = dsPath(id, '/captions')
  useEffect(() => {
    let dead = false
    getJson<UndoInfo>(`${base}/undo`).then((u) => { if (!dead) setUndo(u) }, () => { if (!dead) setUndo(null) })
    return () => { dead = true }
  }, [base, undoTick])
  const set = (p: Partial<BulkForm>) => { setForm({ ...form, ...p }); setPreview(null); setError(null); setUndone(null) }
  const doPreview = async () => {
    setBusy(true)
    setError(null)
    setUndone(null)
    setLeft([])
    setFailed([])
    try {
      await savers.settle()
      const block = unresolvedText(savers)
      if (block) throw new Error(block)
      setPreview(await sendJson<BulkPreview>('POST', `${base}/bulk`, bulkBody(form, false)))
    } catch (e) {
      setPreview(null)
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const apply = async () => {
    if (!preview) return
    await savers.settle()
    const block = unresolvedText(savers)
    if (block) throw new Error(block)
    try {
      const r = await sendJson<{ count?: number; skipped?: string[]; failed?: string[] }>('POST', `${base}/bulk`, bulkBody(form, true, preview.token))
      toast(`Changed ${plural(r.count ?? preview.count, 'caption')}. You can undo it.`)
      setLeft(r.skipped ?? [])
      setFailed(r.failed ?? [])
      setConfirm(false)
      setPreview(null)
      setUndoTick((t) => t + 1)
      onChanged()
    } catch (e) {
      if (e instanceof ApiError && e.code === 'changed') {
        setConfirm(false)
        setPreview(null)
        setError('The captions changed since the preview. Press Preview again to see what would change now.')
        return
      }
      throw e
    }
  }
  const doUndo = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<UndoAnswer>('POST', `${base}/undo`)
      setUndone(undoText(r))
      setUndoTick((t) => t + 1)
      setPreview(null)
      onChanged()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const ready = bulkReady(form)
  return (
    <section className="ds-bulk" aria-label="Change captions in bulk">
      <p className="rz-muted ds-lede">Find and replace text, or add a trigger word, in every .txt caption of this dataset. JSON captions are left alone. Preview first: nothing is written until you apply.</p>
      <div className="ds-bulk__grid">
        <label className="ds-f"><span>Find</span><input className="rz-input" value={form.find} onChange={(e) => set({ find: e.target.value })} /></label>
        <label className="ds-f"><span>Replace with</span><input className="rz-input" value={form.replace} onChange={(e) => set({ replace: e.target.value })} /></label>
        <div className="ds-bulk__checks">
          <label className="rz-check"><CheckBox checked={form.match_case} onChange={() => set({ match_case: !form.match_case })} label="Match case" /><span className="rz-check__label">Match case</span></label>
          <label className="rz-check"><CheckBox checked={form.whole_word} onChange={() => set({ whole_word: !form.whole_word })} label="Whole word" /><span className="rz-check__label">Whole word</span></label>
        </div>
        <label className="ds-f"><span>Add a trigger word</span><input className="rz-input" value={form.trigger} onChange={(e) => set({ trigger: e.target.value })} placeholder="e.g. ohwx woman" /></label>
        <label className="ds-f"><span>Put it at the</span>
          <select className="rz-select" aria-label="Where the trigger word goes" value={form.where} onChange={(e) => set({ where: e.target.value as 'start' | 'end' })}>
            <option value="start">Start of the caption</option>
            <option value="end">End of the caption</option>
          </select>
        </label>
      </div>
      <div className="ds-bulk__actions">
        <button type="button" className="rz-btn rz-btn--secondary" disabled={!ready || busy} onClick={() => { void doPreview() }}>Preview</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={!preview || preview.count < 1 || busy} onClick={() => setConfirm(true)}>Apply</button>
        {undo?.available && <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => { void doUndo() }}><I.RotateCcw className="rz-icon" aria-hidden />Undo the last bulk change{undo.count ? ` (${plural(undo.count, 'caption')})` : ''}</button>}
      </div>
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {undone && <p className="ds-ok" role="status"><I.Check className="rz-icon" aria-hidden />{undone}</p>}
      {failed.length > 0 && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{failedText(failed)}</p>}
      {left.length > 0 && <p className="ds-note" role="status"><I.Warn className="rz-icon" aria-hidden />{plural(left.length, 'caption')} changed by another program during the change and {left.length === 1 ? 'was' : 'were'} left alone: {left.slice(0, 5).join(', ')}{left.length > 5 ? ', ...' : ''}</p>}
      {preview && (
        <div className="ds-prev" role="region" aria-label="Preview of the bulk change">
          <p className="ds-prev__count"><b>{preview.count === 0 ? 'No caption would change.' : `${plural(preview.count, 'caption')} would change.`}</b> {skippedText(preview)}</p>
          {preview.note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{preview.note}</p>}
          {preview.changes.length > 0 && (
            <>
              <ul className="ds-prev__rows">
                {preview.changes.map((c) => (
                  <li key={c.name} className="ds-prev__row">
                    <b title={c.name}>{c.name}</b>
                    <span className="ds-prev__before"><span className="rz-faint">Before</span>{c.before}</span>
                    <span className="ds-prev__after"><span className="rz-faint">After</span>{c.after}</span>
                  </li>
                ))}
              </ul>
              {preview.count > preview.changes.length && <p className="rz-faint">Showing the first {preview.changes.length} of {preview.count.toLocaleString('en-US')}.</p>}
            </>
          )}
        </div>
      )}
      {confirm && preview && (
        <PlanDialog title={`Change ${plural(preview.count, 'caption')}?`} plan={{ token: preview.token }} lead={[`This writes ${plural(preview.count, 'caption file')} in this dataset. One undo is kept: it takes back this change for every caption that has not changed since.`]}
          confirm={`Change ${plural(preview.count, 'caption')}`} onConfirm={apply} onClose={() => setConfirm(false)} />
      )}
    </section>
  )
}

// ---------------------------------------------------------------- uploads

/** One file of the queue. Only the rows that changed are drawn again: the list may hold thousands. */
const UploadRow = memo(function UploadRow({ i, onResume, onCancel }: { i: UploadItem; onResume: (key: number) => void; onCancel: (key: number) => void }) {
  const pct = i.size > 0 ? Math.round((i.sent / i.size) * 100) : i.state === 'done' ? 100 : 0
  return (
    <li className="ds-up__item">
      <div className="ds-up__line">
        <b className="ds-up__name" title={i.name}>{i.name}</b>
        {i.state === 'waiting' && <span className="rz-muted"><I.Clock className="rz-icon" aria-hidden />Waiting</span>}
        {i.state === 'sending' && <span className="rz-muted rz-tnum"><I.Upload className="rz-icon" aria-hidden />{pct}%</span>}
        {i.state === 'done' && <span className="ds-up__ok"><I.Check className="rz-icon" aria-hidden />Uploaded{i.replaced ? ', replaced a file with the same name' : ''}</span>}
        {i.state === 'failed' && <span className="ds-up__bad"><I.Error className="rz-icon" aria-hidden />Failed: {i.error}</span>}
        {i.state === 'cancelled' && <span className="rz-muted"><I.Stop className="rz-icon" aria-hidden />Cancelled</span>}
        {i.state === 'failed' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => onResume(i.key)}>Resume</button>}
        {(i.state === 'waiting' || i.state === 'sending' || i.state === 'failed') && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Cancel the upload of ${i.name}`} onClick={() => onCancel(i.key)}>Cancel</button>}
      </div>
      {(i.state === 'sending' || i.state === 'failed') && (
        <div className="rz-progress" role="progressbar" aria-label={`Upload of ${i.name}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}><div className="rz-progress__fill" style={{ width: `${pct}%` }} /></div>
      )}
    </li>
  )
})

export function UploadList({ items, onResume, onCancel, onCancelAll, onClear }: { items: UploadItem[]; onResume: (key: number) => void; onCancel: (key: number) => void; onCancelAll: () => void; onClear: () => void }) {
  if (items.length === 0) return null
  const finished = items.some((i) => i.state === 'done' || i.state === 'failed' || i.state === 'cancelled')
  const live = items.filter((i) => i.state === 'waiting' || i.state === 'sending').length
  return (
    <section className="ds-up" aria-label="Uploads">
      <ul className="ds-up__list">
        {items.map((i) => <UploadRow key={i.key} i={i} onResume={onResume} onCancel={onCancel} />)}
      </ul>
      <div className="ds-bar">
        {live > 1 && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={onCancelAll}>Cancel all</button>}
        {finished && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={onClear}>Clear the list</button>}
      </div>
    </section>
  )
}
