import { Fragment, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, runPath, sendJson } from './api'
import { Dialog, ScrollBox } from './ui'
import { FoldCard, foldSlug } from './FoldCard'
import { toast } from './toast'
import { groupInt, whenText } from './format'
import type { ComfyCopyAnswer, SendStudioAnswer } from './runTypes'
import { PHONE_QUERY, useMedia } from './useMedia'
import { useRunRoute } from './useRuns'
import { ComfyFolderDialog } from './ComfyFolder'
import { RemoteDownload } from './RemoteFile'
import { onSalad, remoteNotes, saladEndedText, saladFilesText, saladGoesOn } from './remoteModel'
import type { SavedAnswer, SavedFile, StatusAnswer, TrimPlan } from './runTypes'

/** The words of a pair's Send to RulZ Render button (the same meaning as the server's refusal, rulztrainer/sendto.py PAIR). */
export const STUDIO_PAIR_REASON = 'This is one of an expert pair, and RulZ Render needs both files. Send to RulZ Render cannot send a pair in this version: use Copy to ComfyUI for both.'

export const NO_FILES_REASON = 'The job folder now holds a later run; only the kept copies are here.'
export const NO_SALAD_FILES = 'They may still be on their way from SaladCloud. Otherwise they did not come, or they were moved.'
/** Why a saved run has no files on this PC. */
export const noFilesReason = (where: StatusAnswer['where']): string => (/salad/i.test(typeof where === 'string' ? where : where?.place ?? '') ? NO_SALAD_FILES : NO_FILES_REASON)

export function sizeText(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '-'
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`
}

const baseName = (p: string): string => p.split(/[\\/]/).filter(Boolean).pop() ?? p
const parentOf = (p: string): string => { const s = p.replace(/[\\/][^\\/]*$/, ''); return s === p ? '' : s }

/** The classic's report_copy / report_copy_many wording. */
export function copyToast(r: ComfyCopyAnswer | null, name: string): { main: string; note: string } {
  if (!r) return { main: `Copied ${name} to ComfyUI`, note: '' }
  const note = r.note ?? ''
  if (r.result === 'same') {
    const t = r.targets ?? []
    return { main: `Already in ComfyUI: ${t.length === 1 ? t[0] : t.map(baseName).join(', ')}`, note }
  }
  const c = r.copied ?? []
  return { main: c.length ? `Copied ${c.map(baseName).join(', ')} to ${parentOf(c[0])}` : `Copied ${name} to ComfyUI`, note }
}

/** What the server said about the info card beside the copy: written, or why not. */
export function cardToast(r: ComfyCopyAnswer | null): void {
  if (r?.card?.note) toast(r.card.note, r.card.written ? 'info' : 'error')
}

export interface FileBlock {
  title: string
  /** `pair`: the server's own group holds several files (an expert pair), not a group the page made by merging singles. */
  groups: { title: string; files: SavedFile[]; pair: boolean }[]
}

/** One "LoRA files" block for every single-file group; a group of several files (an expert pair) is its own block. */
export function lorablocks(groups: { title: string; files: SavedFile[] }[]): FileBlock[] {
  const out: FileBlock[] = []
  const singles = groups.filter((g) => g.files.length === 1)
  const flat: FileBlock = { title: 'LoRA files', groups: [{ title: 'LoRA files', files: singles.flatMap((g) => g.files), pair: false }] }
  let placed = false
  for (const g of groups) {
    if (g.files.length === 1) {
      if (!placed) { out.push(flat); placed = true }
    } else if (g.files.length > 1) out.push({ title: g.title, groups: [{ ...g, pair: true }] })
  }
  return out
}

/** The badge of a best file: which best it is (the four files score different things). */
export function bestWord(kind: string): string {
  return kind === 'best_face' ? 'Best face' : kind === 'best_body' ? 'Best body' : kind === 'holdout_best' ? 'Best held-out' : 'Best'
}

/** The number of the Keep newest box, in its range; null while it holds none. */
function keepNumber(text: string): number | null {
  const n = text.trim() ? Number(text) : NaN
  return Number.isFinite(n) ? Math.max(1, Math.min(999, Math.round(n))) : null
}

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')

/** A file's name, which may break after each - and _ (a line that has to break anywhere cuts words). */
function FileName({ name }: { name: string }) {
  return <b className="fv-name">{(name.match(/[^-_]*[-_]|[^-_]+/g) ?? []).map((part, i) => <Fragment key={i}>{i > 0 && <wbr />}{part}</Fragment>)}</b>
}

function FileRow({ f, phone, comfyui, studio, pair, busy, remote, onCopy, onStudio, onFolder }: { f: SavedFile; /** The name and the buttons on lines of their own: a phone has no room for them beside the numbers. */ phone: boolean; comfyui: boolean; studio: boolean; pair: boolean; busy: boolean; remote: boolean; onCopy: (f: SavedFile) => void; onStudio: (f: SavedFile) => void; onFolder: () => void }) {
  const name = <>
    <FileName name={f.name} />{f.best && <span className="rz-badge rz-badge--sm rz-badge--ok fv-best"><I.Trophy className="rz-icon" aria-hidden />{bestWord(f.kind)}</span>}
  </>
  const numbers = <>
    <td className="rz-tnum">{f.step != null ? groupInt(f.step) : '-'}</td>
    <td className="rz-tnum">{f.likeness != null ? <>{`${f.likeness.toFixed(1)}%`}{f.likeness_of && <small className="fv-of"> {f.likeness_of}</small>}</> : '-'}</td>
    <td className="rz-tnum">{sizeText(f.size)}</td>
    <td className="rz-tnum">{whenText(f.modified) || '-'}</td>
  </>
  const acts = <>
    {remote
      ? <RemoteDownload url={f.url} name={f.name} />
      : <a className="rz-btn rz-btn--secondary rz-btn--sm" href={f.url} download><I.Download className="rz-icon" aria-hidden />Download</a>}
    {comfyui && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => onCopy(f)}><I.Copy className="rz-icon" aria-hidden />Copy to ComfyUI</button>}
    {comfyui && studio && (pair
      ? <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled title={STUDIO_PAIR_REASON}><I.Send className="rz-icon" aria-hidden />Send to RulZ Render</button>
      : <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} title="Copy it into ComfyUI as Copy to ComfyUI does, then ask the launcher to open it in RulZ Render" onClick={() => onStudio(f)}><I.Send className="rz-icon" aria-hidden />Send to RulZ Render</button>)}
    {comfyui && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label="ComfyUI LoRA folder settings" title="ComfyUI LoRA folder settings" onClick={onFolder}><I.Settings className="rz-icon" aria-hidden /></button>}
  </>
  if (phone) {
    return <>
      <tr className="fv-more"><td className="cv-left" colSpan={4}>{name}</td></tr>
      <tr className="fv-more">{numbers}</tr>
      <tr><td className="fv-act" colSpan={4}>{acts}</td></tr>
    </>
  }
  return <tr><td className="cv-left fv-file">{name}</td>{numbers}<td className="fv-act">{acts}</td></tr>
}

export function FilesView({ answer, isLive }: { answer: StatusAnswer; isLive: boolean; job?: string }) {
  const id = answer.canonical
  const saved = useRunRoute<SavedAnswer>(id, '/saved', answer.files)
  const phone = useMedia(PHONE_QUERY)
  /** As typed: an empty box stays empty (it became 1 at once, so clearing 3 and typing 5 gave 15). */
  const [keepText, setKeepText] = useState('3')
  const keep = keepNumber(keepText)
  /** The number as it is now: a plan that comes for another one is not shown (its button moves files by the number now). */
  const keepNow = useRef(keep)
  keepNow.current = keep
  const [plan, setPlan] = useState<TrimPlan | null>(null)
  const [busy, setBusy] = useState(false)
  const [conflict, setConflict] = useState<{ name: string; text: string; studio?: boolean } | null>(null)
  const [folderDlg, setFolderDlg] = useState<{ retry?: { name: string; how?: 'replace' | 'both'; studio?: boolean } } | null>(null)
  const hasLikeness = !!(answer.status?.probes?.length || answer.record?.probes?.combined?.length)
  const d = saved.data
  const blocks = useMemo(() => lorablocks(d?.groups ?? []), [d])

  const remote = !!answer.remote
  const salad = !!answer.remote && onSalad(answer.remote)
  if (!answer.files && !remote) {
    return (
      <div className="rp-empty rp-empty--page">
        <I.Info className="rz-icon" aria-hidden />
        <span>{answer.kind === 'queue' ? 'A waiting run has no files yet.' : `This run's files are not here. ${noFilesReason(answer.where)}`}</span>
      </div>
    )
  }
  if (salad && answer.remote && answer.state !== 'running' && !saladGoesOn(answer.remote)) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>{saladEndedText(answer.remote)}</span></div>
  if (!answer.files && answer.remote) {
    // a run on an instance whose files cannot be listed now (an old Trainer, another run in the folder, out of reach)
    const why = remoteNotes(answer.remote)
    return (
      <div className="rp-empty rp-empty--page">
        <I.Info className="rz-icon" aria-hidden />
        <span>{why.length ? why.join(' ') : `The LoRA files of this run are listed once the ${salad ? 'machine' : 'instance'} has been looked at.`} {salad ? (answer.remote.machine === 'ours' ? 'The files come to this PC by themselves.' : '') : 'Use Download now to copy files to this PC.'}</span>
      </div>
    )
  }
  const loras = (d?.groups ?? []).reduce((n, g) => n + g.files.length, 0)
  const total = (d?.groups ?? []).reduce((n, g) => n + g.files.reduce((m, f) => m + f.size, 0), 0)
  const folder = String(answer.status?.job_dir ?? answer.status?.output_dir ?? '')

  const copy = async (name: string, how?: 'replace' | 'both') => {
    setBusy(true)
    try {
      const r = await sendJson<ComfyCopyAnswer | null>('POST', runPath(id, '/comfyui'), how ? { name, how } : { name })
      const t = copyToast(r, name)
      toast(t.main)
      if (t.note) toast(t.note, 'info')
      cardToast(r)
      setConflict(null)
    } catch (e) {
      if (e instanceof ApiError && e.code === 'comfyui_folder') setFolderDlg({ retry: { name, how } })
      else if (e instanceof ApiError && e.code === 'exists') setConflict({ name, text: e.message })
      else toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  // Send to RulZ Render: the same copy (the same folder, replace question and notes), then a request to the launcher
  const sendStudio = async (name: string, how?: 'replace' | 'both') => {
    setBusy(true)
    try {
      const r = await sendJson<SendStudioAnswer | null>('POST', runPath(id, '/send-to-studio'), how ? { name, how } : { name })
      const t = copyToast(r, name)
      toast(t.main)
      if (t.note) toast(t.note, 'info')
      cardToast(r)
      toast(r?.message ?? 'Asked the launcher to open this in RulZ Render')
      setConflict(null)
    } catch (e) {
      if (e instanceof ApiError && e.code === 'comfyui_folder') setFolderDlg({ retry: { name, how, studio: true } })
      else if (e instanceof ApiError && e.code === 'exists') setConflict({ name, text: e.message, studio: true })
      else if (e instanceof ApiError && e.code === 'send_to') {
        // the copy is in ComfyUI and only the request to the launcher failed (or there is no launcher): another click would only copy again
        setConflict(null)
        toast(errText(e), 'error')
      } else toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const makePlan = async () => {
    setBusy(true)
    try {
      const p = await sendJson<TrimPlan>('POST', runPath(id, '/trim'), { keep, apply: false })
      if (keepNow.current === keep) setPlan(p)
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const applyPlan = async () => {
    setBusy(true)
    try {
      const r = await sendJson<TrimPlan>('POST', runPath(id, '/trim'), { keep, apply: true })
      toast(String(r.summary ?? 'The older files are moved.'))
      setPlan(null)
      saved.reload()
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const report = async () => {
    setBusy(true)
    try {
      await sendJson('POST', runPath(id, '/report'))
      toast('The run report was made in the run folder.')
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const zips: [keyof SavedAnswer['zips'], string][] = [['loras', 'All LoRAs (.zip)'], ['logs', 'Logs and settings (.zip)'], ['probes', 'Probe images (.zip)'], ['samples', 'Sample images (.zip)']]
  return (
    <div className="fv">
      {!saved.loaded && <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>Loading the saved files.</span></div>}
      {saved.error && !d && <div className="rp-empty"><I.Error className="rz-icon" aria-hidden /><span>The saved files could not be read: {saved.error}</span></div>}
      {d && (
        <>
          <p className="cv-sum rz-tnum">{loras ? `${loras} LoRA ${loras === 1 ? 'file' : 'files'}, ${sizeText(total)}${folder ? ` in ${folder}` : ''}` : 'No LoRA saved yet.'}</p>
          {blocks.map((b) => (
            <FoldCard key={b.title} fold={`files:${foldSlug(b.title)}`} title={b.title} className="cv-sec">
              <ScrollBox className="cv-tablewrap" label={`${b.title}, table`}>
                <table className="cv-table" aria-label={b.title}>
                  <thead><tr>{!phone && <th className="cv-left">File</th>}<th>Step</th><th>Likeness</th><th>Size</th><th>Saved</th>{!phone && <th><span className="rz-sr">Actions</span></th>}</tr></thead>
                  <tbody>
                    {b.groups.map((g) => (
                      <Fragment key={g.title}>
                        {g.title !== b.title ? <tr className="fv-grouprow"><th className="cv-left" colSpan={phone ? 4 : 6} scope="colgroup">{g.title}</th></tr> : null}
                        {g.files.map((f) => <FileRow key={f.name} f={f} phone={phone} comfyui={d.comfyui} studio={!!d.send_studio && !remote} pair={g.pair} busy={busy} remote={remote} onCopy={(x) => copy(x.name)} onStudio={(x) => sendStudio(x.name)} onFolder={() => setFolderDlg({})} />)}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </ScrollBox>
            </FoldCard>
          ))}
          {d.states.length > 0 && <p className="cv-sum"><b>Training states:</b> {d.states.map((s) => `${s.name} (${sizeText(s.size)})`).join(', ')}</p>}
        </>
      )}
      {!remote && <FoldCard fold="files:downloads-and-tools" title="Downloads and tools" className="cv-sec">
        <div className="fv-btns">
          {zips.map(([k, label]) => {
            const url = d?.zips[k] ?? null
            return url
              ? <a key={k} className="rz-btn rz-btn--secondary rz-btn--sm" href={url} download><I.Archive className="rz-icon" aria-hidden />{label}</a>
              : <button key={k} type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled title="Nothing to put in this ZIP yet"><I.Archive className="rz-icon" aria-hidden />{label}</button>
          })}
          {hasLikeness && <a className="rz-btn rz-btn--secondary rz-btn--sm" href={runPath(id, '/likeness.xlsx')}><I.FileSpreadsheet className="rz-icon" aria-hidden />Likeness spreadsheet (.xlsx)</a>}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy || isLive} title={isLive ? 'The report is made when the run is not running' : 'Make the run report in the run folder'} onClick={report}><I.FileText className="rz-icon" aria-hidden />Make report</button>
        </div>
      </FoldCard>}
      {!remote && <FoldCard fold="files:keep-newest" title="Keep newest" className="cv-sec">
        <p className="cv-hint">Move the older checkpoint files of this run into a side folder, keeping the newest ones (and the best). You see the plan first; nothing moves until you apply it.</p>
        <div className="fv-btns">
          <label className="mv-f"><span className="rz-faint">Keep the newest</span>
            <input className="rz-input fv-keep" type="number" min={1} max={999} value={keepText} onChange={(e) => { setKeepText(e.target.value); setPlan(null) }} onBlur={() => { if (keep != null) setKeepText(String(keep)) }} />
          </label>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || isLive || keep == null} title={isLive ? 'Not while the run is running' : keep == null ? 'Type how many to keep first' : undefined} onClick={makePlan}>Show the plan</button>
        </div>
        {plan && (
          <div className="fv-plan" role="status">
            <p className="cv-sum">{plan.summary ?? ''}</p>
            {plan.refused ? <p className="cv-sum"><I.Warn className="rz-icon" aria-hidden /> {plan.refused}</p> : null}
            {plan.files && plan.files.length > 0 && <p className="cv-hint">{plan.files.slice(0, 12).join(', ')}{plan.files.length > 12 ? `, and ${plan.files.length - 12} more` : ''}</p>}
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy || !!plan.refused || !plan.count} onClick={applyPlan}>Move these files</button>
          </div>
        )}
      </FoldCard>}
      {salad && <p className="cv-hint">These files are on the SaladCloud machine. {saladFilesText(answer.remote?.machine, answer.state === 'running')}</p>}
      {remote && !salad && <p className="cv-hint">These files are on the instance. Download fetches one into this PC first; Download now on the run page copies the best or all of them into the Fleet's downloads folder.</p>}
      {folderDlg && <ComfyFolderDialog onClose={() => setFolderDlg(null)} onSaved={() => { const r = folderDlg.retry; if (r) (r.studio ? sendStudio : copy)(r.name, r.how) }} />}
      {conflict && (
        <Dialog
          title="A different file is already there"
          desc={`${conflict.text} Replace it, keep both (the new copy gets a number), or cancel.${conflict.studio ? ' The copy is sent to RulZ Render under the name it gets.' : ''}`}
          onClose={() => setConflict(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setConflict(null)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => (conflict.studio ? sendStudio : copy)(conflict.name, 'both')}>Keep both</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => (conflict.studio ? sendStudio : copy)(conflict.name, 'replace')}>Replace</button>
          </>}
        />
      )}
    </div>
  )
}
