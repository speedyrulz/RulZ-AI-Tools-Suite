// "Continue from a LoRA" of the Train page with a LoRA of Google Drive (docs/drive-to-rentals-contract.md, sections 8, 9
// and 14): From Google Drive beside the file button, the chosen one as "name in Google Drive", why this PC cannot use it,
// and Download to this PC, whose path then goes into the setting.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import * as I from './icons'
import { getJson, sendJson } from './api'
import { Dialog } from './ui'
import { toast } from './toast'
import { whenText } from './format'
import { errorText, LOCAL_REASON } from './gpusModel'
import { humanSize } from './pathBrowseModel'
import { BrowseButton } from './PathBrowse'
import { useLocalViewer } from './useDatasets'
import { DriveJobLine } from './DriveLibraryJob'
import { capital, DRIVE_LORAS, LIBRARY, libraryOf, parseDriveLora, type DriveJob, type LibraryAnswer } from './driveLibraryModel'
import './driveLibrary.css'

/** Start and Add to queue run on this PC, which has no such file. */
export const HERE_REASON = 'Start and Add to queue run on this PC, which cannot use a LoRA in Google Drive. Use Send to vast.ai, or download it to this PC first.'
export const NONE_TEXT = 'There is no LoRA in Google Drive that can be continued from. Upload one on the GPUs page, under Google Drive.'
export const PICKED = 'Downloaded. The setting now uses the file on this PC.'

/** `children`: the path box with its Browse button, shown while the value is not a LoRA of Google Drive. */
export function DriveLoraBox({ value, disabled, label, describedBy, onPick, children }: {
  value: string; disabled: boolean; label: string; describedBy?: string; onPick: (value: string) => void; children: ReactNode
}) {
  const chosen = parseDriveLora(value)
  const local = useLocalViewer()
  const [open, setOpen] = useState(false)
  // each belongs to the value it was asked for: with another value it is not shown and changes nothing
  const [asked, setAsked] = useState<{ value: string; job: DriveJob | null; error: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const sending = useRef(false)
  const from = useRef<HTMLButtonElement>(null)
  const job = asked?.value === value ? asked.job : null
  const error = asked?.value === value ? asked.error : ''

  // Clear, Browse and a finished download take the chosen box away with the button that had the focus
  const wasChosen = useRef(!!chosen)
  useEffect(() => {
    if (wasChosen.current && !chosen && (!document.activeElement || document.activeElement === document.body)) from.current?.focus({ preventScroll: true })
    wasChosen.current = !!chosen
  }, [chosen])

  const download = async () => {
    if (!chosen || sending.current) return
    sending.current = true
    setBusy(true)
    setAsked(null)
    try {
      const r = await sendJson<{ job: DriveJob }>('POST', `${DRIVE_LORAS}/${encodeURIComponent(chosen.uid)}/download`, {})
      setAsked({ value, job: r.job, error: '' })
    } catch (e) {
      setAsked({ value, job: null, error: errorText(e) })
    }
    sending.current = false
    setBusy(false)
  }
  // only the line of the value that is shown is drawn, so only its job can end here
  const ended = (done: DriveJob) => {
    if (done.state !== 'done' || !done.result?.path) return
    onPick(done.result.path)
    toast(PICKED)
  }
  const close = useCallback(() => setOpen(false), [])
  const running = job?.state === 'running'

  return (
    <div className="drl-lora">
      {chosen ? (
        <div className="drl-lora__chosen" role="group" aria-label={label} aria-describedby={describedBy}>
          <I.Cloud className="rz-icon" aria-hidden />
          <span className="drl-lora__name">{`${chosen.name} in Google Drive`}</span>
          <BrowseButton kind="file" label={label} value="" disabled={disabled} onPick={onPick} />
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Clear ${label}`} title="Clear" disabled={disabled} onClick={() => onPick('')}><I.X className="rz-icon" aria-hidden /></button>
        </div>
      ) : children}
      <div className="drl-lora__bar">
        <button ref={from} type="button" className="rz-btn rz-btn--secondary rz-btn--sm" aria-haspopup="dialog" disabled={disabled} onClick={() => setOpen(true)}>
          <I.Cloud className="rz-icon" aria-hidden />From Google Drive
        </button>
        {chosen && (
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={disabled || !local.local || busy || running} onClick={() => void download()}>
            <I.Download className="rz-icon" aria-hidden />{busy ? 'Starting...' : running ? 'Downloading...' : 'Download to this PC'}
          </button>
        )}
      </div>
      {chosen && <p className="tf__note"><I.Info className="rz-icon" aria-hidden />{HERE_REASON}</p>}
      {chosen && !local.local && <p className="tf__note"><I.Info className="rz-icon" aria-hidden />{`Download to this PC: ${LOCAL_REASON}`}</p>}
      {job && <DriveJobLine key={job.id} job={job} onEnd={ended} onHide={() => setAsked(null)} />}
      {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {open && <DriveLoraPicker value={value} onClose={close} onPick={(v) => { setOpen(false); onPick(v) }} />}
    </div>
  )
}

/** The LoRAs of Google Drive that a run can continue from; one that Google no longer has so says why and is off. */
function DriveLoraPicker({ value, onPick, onClose }: { value: string; onPick: (value: string) => void; onClose: () => void }) {
  const [data, setData] = useState<LibraryAnswer | null>(null)
  const [error, setError] = useState('')
  const [n, setN] = useState(0)
  const picked = useRef(false)
  useEffect(() => {
    let dead = false
    setError('')
    getJson<unknown>(LIBRARY)
      .then((r) => {
        if (dead) return
        const found = libraryOf(r)
        if (found) setData(found)
        else setError('The list could not be read.')
      })
      .catch((e: unknown) => { if (!dead) setError(errorText(e)) })
    return () => { dead = true }
  }, [n])

  const loras = data?.items.filter((i) => i.kind === 'lora') ?? []
  const rows = loras.filter((i) => i.value)
  const left = loras.length - rows.length
  const off = data && !data.connected ? data.line : ''
  const pick = (v: string) => {
    if (picked.current) return
    picked.current = true
    onPick(v)
  }

  return (
    <Dialog
      title="From Google Drive"
      desc="Pick a LoRA to continue from. When you send the run, the instance downloads it from Google Drive."
      onClose={onClose}
      foot={<button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>}
    >
      <div className="gp-dlg">
        {!data && !error && <p className="gp-small rz-muted" role="status">Reading the list.</p>}
        {error && (
          <>
            <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => setN((v) => v + 1)}>Try again</button>
          </>
        )}
        {off && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>{off}</span></p>}
        {data?.problem && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{data.problem}</p>}
        {data && !rows.length && !off && !data.problem && <p className="gp-small rz-muted">{NONE_TEXT}</p>}
        {rows.length > 0 && (
          <ul className="drl-pick" aria-label="LoRAs in Google Drive">
            {rows.map((i) => (
              <li key={i.uid}>
                <button type="button" className="drl-pick__row" aria-pressed={i.value === value} disabled={!!off || !!i.problem} onClick={() => pick(i.value!)}>
                  <span className="drl__name">{i.name}</span>
                  <span className="drl__meta">{[humanSize(i.size), whenText(i.at), i.from && `from ${i.from}`].filter(Boolean).join(' · ')}</span>
                  {i.problem && <span className="drl__bad"><I.Warn className="rz-icon" aria-hidden />{capital(i.problem)}</span>}
                </button>
              </li>
            ))}
          </ul>
        )}
        {left > 0 && <p className="gp-small rz-muted">{`${left === 1 ? '1 LoRA is' : `${left} LoRAs are`} left out: still being uploaded, or one file of a high / low noise pair, which cannot be continued from yet.`}</p>}
      </div>
    </Dialog>
  )
}
