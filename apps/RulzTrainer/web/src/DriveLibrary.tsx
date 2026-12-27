// "In Google Drive" below the connection (docs/drive-to-rentals-contract.md, sections 9 and 14): the LoRAs, dataset zips
// and saved caches this app keeps there, what is shared with a rental now, Check, Rebuild, Remove, and a LoRA to Drive
// from this PC and back. Every action that is off prints why.
import { useEffect, useId, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, sendJson } from './api'
import { Dialog } from './ui'
import { toast } from './toast'
import { whenText } from './format'
import { errorText, LOCAL_REASON, type DriveState } from './gpusModel'
import { humanSize } from './pathBrowseModel'
import { BrowseButton } from './PathBrowse'
import { useRoute } from './useGpus'
import { DriveJobLine } from './DriveLibraryJob'
import {
  capital, DRIVE_LORAS, KIND_WORDS, LIBRARY, libraryOf, offerRebuild, REMOVE_LOSES,
  type DriveItem, type DriveJob, type DriveUsedBy, type LibraryAnswer
} from './driveLibraryModel'
import './driveLibrary.css'

const EVERY = 30_000
export const DOWNLOADED = 'is downloaded into the Google Drive folder of your downloads.'

export function DriveLibrary({ state }: { state: DriveState }) {
  const route = useRoute<LibraryAnswer>(LIBRARY, EVERY)
  const data = libraryOf(route.data)
  const [busy, setBusy] = useState<string[]>([])
  const [error, setError] = useState('')
  const [path, setPath] = useState('')
  const [started, setStarted] = useState<DriveJob[]>([])
  const [hidden, setHidden] = useState<string[]>([])
  const [asking, setAsking] = useState<DriveItem | null>(null)
  const [refused, setRefused] = useState<string[]>([])
  const out = useRef(new Set<string>())
  const id = useId()
  const head = useRef<HTMLHeadingElement>(null)
  const [removed, setRemoved] = useState(0)

  // connected or disconnected on this page: the list says something else now
  const was = useRef(state)
  const reload = route.reload
  useEffect(() => {
    if (was.current === state) return
    was.current = state
    reload()
  }, [state, reload])

  // the row of a removed file is gone with its button: the focus goes to the list's heading (after the dialog let go)
  useEffect(() => { if (removed) head.current?.focus() }, [removed])

  /** One press of a kind at a time: a second one while the first is out does nothing. */
  const press = async (key: string, fn: () => Promise<void>, failed: (e: unknown) => void) => {
    if (out.current.has(key)) return
    out.current.add(key)
    setBusy([...out.current])
    try {
      await fn()
    } catch (e) {
      failed(e)
    }
    out.current.delete(key)
    setBusy([...out.current])
  }
  const say = (e: unknown) => {
    setError(errorText(e))
    reload()
  }

  const jobs = [...started, ...(data?.jobs ?? []).filter((j) => (j.state === 'running' || j.state === 'failed') && !started.some((s) => s.id === j.id))]
    .filter((j) => !hidden.includes(j.id))

  if (!data) {
    // a server without the list says nothing here; a list that could not be read while Drive is connected says why
    if (state !== 'ready' || !route.error || route.missing) return null
    return <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{`The list of files in Google Drive could not be read: ${route.error}`}</p>
  }
  if (state !== 'ready' && !data.items.length && !data.problem && !jobs.length) return null

  const off = data.connected ? '' : data.line
  const away = data.local ? '' : LOCAL_REASON
  const offId = `${id}-off`
  const awayId = `${id}-away`
  const why = off ? offId : undefined
  const whyHere = off ? offId : away ? awayId : undefined

  const hide = (job: DriveJob) => setHidden((h) => [...h, job.id])
  const ended = (job: DriveJob) => {
    const name = job.result?.name ?? job.name
    if (job.state === 'done') {
      hide(job)
      if (job.kind === 'upload') toast(job.result?.already ? `${name} is in Google Drive already.` : `${name} is uploaded to Google Drive.`)
      else toast(job.result?.already ? `${name} is on this PC already, in the Google Drive folder of your downloads.` : `${name} ${DOWNLOADED}`)
    } else if (job.state === 'cancelled') {
      hide(job)
      toast(`The ${job.kind} of ${name} was cancelled.`, 'info')
    }
    reload()
  }
  const follow = (job: DriveJob) => {
    setHidden((h) => h.filter((x) => x !== job.id))
    setStarted((list) => [job, ...list.filter((j) => j.id !== job.id)])
  }

  const check = () => press('check', async () => {
    setError('')
    route.setData(await sendJson<LibraryAnswer>('POST', `${LIBRARY}/check`, {}))
  }, say)
  const rebuild = () => press('rebuild', async () => {
    setError('')
    const r = await sendJson<LibraryAnswer>('POST', `${LIBRARY}/rebuild`, {})
    route.setData(r)
    const n = r.added ?? 0
    toast(n === 1 ? '1 file was added to the list.' : `${n} files were added to the list.`)
  }, say)
  const upload = () => press('upload', async () => {
    if (!path.trim()) return
    setError('')
    const r = await sendJson<{ job: DriveJob }>('POST', DRIVE_LORAS, { path: path.trim() })
    follow(r.job)
    setPath('')
  }, say)
  const download = (item: DriveItem) => press(`get:${item.uid}`, async () => {
    setError('')
    const r = await sendJson<{ job: DriveJob }>('POST', `${DRIVE_LORAS}/${encodeURIComponent(item.uid)}/download`, {})
    follow(r.job)
  }, say)

  const ask = (item: DriveItem | null) => {
    setRefused([])
    setAsking(item)
  }
  const remove = (item: DriveItem) => press('remove', async () => {
    setRefused([])
    const r = await sendJson<LibraryAnswer>('DELETE', `${LIBRARY}/${encodeURIComponent(item.uid)}`, { confirm: true })
    route.setData(r)
    setAsking(null)
    setRemoved((n) => n + 1)
    if (r.message) toast(r.message)
  }, (e) => {
    const uses = e instanceof ApiError && e.code === 'in_use' ? (e.body as { uses?: DriveUsedBy[] }).uses : undefined
    setRefused(uses?.length ? uses.map((u) => u.text) : [errorText(e)])
    reload()
  })
  const removing = busy.includes('remove')
  const uploadWhy = off || away ? '' : path.trim() ? '' : 'Choose a LoRA file first.'

  return (
    <div className="drl" role="group" aria-labelledby={`${id}-h`}>
      <div className="drl__h">
        <h4 className="gp-sub" id={`${id}-h`} tabIndex={-1} ref={head}>In Google Drive</h4>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!!off || busy.includes('check')} aria-describedby={why} onClick={() => void check()}>
          <I.ListChecks className="rz-icon" aria-hidden />{busy.includes('check') ? 'Checking...' : 'Check'}
        </button>
        {offerRebuild(data.problem) && (
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!!off || busy.includes('rebuild')} aria-describedby={why} onClick={() => void rebuild()}>
            {busy.includes('rebuild') ? 'Rebuilding...' : 'Rebuild'}
          </button>
        )}
        {data.checked_at != null && <span className="gp-small rz-muted">{`Checked ${whenText(data.checked_at)}`}</span>}
      </div>
      {off && <p className="gp-note" id={offId}><I.Info className="rz-icon" aria-hidden /><span>{off}</span></p>}
      {!off && away && <p className="gp-note" id={awayId}><I.Info className="rz-icon" aria-hidden /><span>{`Upload and Download to this PC: ${away}`}</span></p>}
      {data.problem && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{data.problem}</p>}
      {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}

      {data.lent === null && <p className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden /><span>{`What is shared with a rental now could not be read. ${data.lent_error ?? ''}`.trim()}</span></p>}
      {!!data.lent?.length && (
        <div className="drl__lent" role="group" aria-label="Shared with a rental now">
          <p className="drl__lent-h"><I.Cloud className="rz-icon" aria-hidden />Shared with a rental now</p>
          <ul className="gp-list">
            {data.lent.map((l, i) => <li key={`${l.name}-${i}`}>{`${l.name}, until ${whenText(l.until)} at the latest${l.here ? '' : ' (started on another PC)'}`}</li>)}
          </ul>
          <p className="gp-small rz-muted">A temporary copy is shared by link while a rental downloads it, then deleted.</p>
        </div>
      )}

      {jobs.map((j) => <DriveJobLine key={j.id} job={j} onEnd={ended} onHide={() => hide(j)} />)}

      <div className="drl__up">
        <label className="gp-f drl__path"><span>A LoRA file on this PC</span>
          <span className="drl__pathrow">
            <input className="rz-input tf-mono" spellCheck={false} value={path} disabled={!!off || !!away} onChange={(e) => setPath(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); void upload() } }} />
            <BrowseButton kind="file" label="a LoRA file on this PC" value={path} disabled={!!off || !!away} onPick={setPath} />
          </span>
        </label>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={!!off || !!away || !!uploadWhy || busy.includes('upload')} aria-describedby={uploadWhy ? `${id}-up` : whyHere} onClick={() => void upload()}>
          <I.Upload className="rz-icon" aria-hidden />{busy.includes('upload') ? 'Starting...' : 'Upload to Google Drive'}
        </button>
      </div>
      {uploadWhy && <p className="gp-small rz-muted" id={`${id}-up`}>{uploadWhy}</p>}

      {!data.items.length && !data.problem && <p className="gp-small rz-muted">Nothing is listed yet. LoRAs, dataset zips and saved caches that this app keeps in Google Drive appear here.</p>}
      {!!data.items.length && (
        <ul className="drl__list" aria-label="Files in Google Drive">
          {data.items.map((item, n) => {
            const used = item.used_by.map((u) => u.text)
            const kept = item.removable ? '' : item.reason ?? ''
            const same = kept !== '' && kept === used.join(' ')
            const keptId = `${id}-kept${n}`
            const badId = `${id}-bad${n}`
            const meta = [KIND_WORDS[item.kind] ?? 'File', humanSize(item.size), whenText(item.at), item.from && `from ${item.from}`, item.dataset && `dataset ${item.dataset}`].filter(Boolean).join(' · ')
            const getting = busy.includes(`get:${item.uid}`)
            return (
              <li key={item.uid} className="drl__item">
                <div className="drl__main">
                  <span className="drl__name">{item.name}</span>
                  <span className="drl__meta">{meta}</span>
                  {item.state === 'uploading' && <span className="drl__meta">Being uploaded</span>}
                  {!same && used.map((t, i) => <span key={i} className="drl__meta">{t}</span>)}
                  {item.problem && <span className="drl__bad" id={badId}><I.Warn className="rz-icon" aria-hidden />{capital(item.problem)}</span>}
                  {kept && <span className="drl__meta" id={keptId}>{`Cannot be removed: ${kept}`}</span>}
                </div>
                <div className="drl__acts">
                  {item.kind === 'lora' && (
                    <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" aria-label={`Download to this PC: ${item.name}`}
                      disabled={!!off || !!away || !!item.problem || item.state !== 'ready' || getting}
                      aria-describedby={whyHere ?? (item.problem ? badId : item.state !== 'ready' && kept ? keptId : undefined)}
                      onClick={() => void download(item)}>
                      <I.Download className="rz-icon" aria-hidden />{getting ? 'Starting...' : 'Download to this PC'}
                    </button>
                  )}
                  <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Remove ${item.name}`}
                    disabled={!!off || !item.removable} aria-describedby={why ?? (kept ? keptId : undefined)} onClick={() => ask(item)}>
                    <I.Trash className="rz-icon" aria-hidden />Remove
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}

      {asking && (
        <Dialog
          title={`Remove ${asking.name} from Google Drive?`}
          desc={`It is deleted from Google Drive for good. ${REMOVE_LOSES[asking.kind] ?? ''}`.trim()}
          onClose={() => { if (!out.current.has('remove')) ask(null) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={removing} onClick={() => ask(null)}>Keep it</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={removing} onClick={() => void remove(asking)}>{removing ? 'Deleting...' : 'Delete from Google Drive'}</button>
          </>}
        >
          <div className="gp-dlg">
            <p className="gp-small rz-muted">A file that you renamed or moved in Google Drive stays there and only leaves this list.</p>
            {refused.length > 0 && <div role="alert">{refused.map((t, i) => <p key={i} className="gp-err"><I.Error className="rz-icon" aria-hidden />{t}</p>)}</div>}
          </div>
        </Dialog>
      )}
    </div>
  )
}
