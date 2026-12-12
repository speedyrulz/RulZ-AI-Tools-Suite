// A Browse button for a path box (the classic page's path_field): a viewer on this PC gets the native dialog, any other
// viewer (a phone, a vast.ai instance's page) an in-page browser of the server's files. The picked path goes into the
// box as the classic page writes it (relative to the app folder when inside it).
import { useEffect, useId, useRef, useState } from 'react'
import * as I from './icons'
import { Dialog } from './ui'
import { toast } from './toast'
import { Switch } from './trainCtx'
import { useLocalViewer } from './useDatasets'
import {
  BROWSE_TIP, chooseValue, chosenText, emptyText, errorText, humanSize, listFolder, pickNative, titleOf,
  type Listing, type PathKind
} from './pathBrowseModel'
import './pathBrowse.css'

/**
 * The button beside a path box. `onPick` gets the text for the box. The native dialog is used for a viewer on this PC
 * with a desktop; when the server cannot open one (no display), or this is another viewer, the in-page browser opens.
 */
export function BrowseButton({ kind, label, value, disabled, onPick }: { kind: PathKind; label: string; value: string; disabled?: boolean; onPick: (value: string) => void }) {
  const local = useLocalViewer()
  const native = local.local && local.native_dialog
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const Icon = kind === 'dir' ? I.FolderOpen : I.FileText
  const click = async () => {
    if (busy || disabled) return
    if (!native) return setOpen(true)
    setBusy(true)
    const r = await pickNative(kind, value)
    setBusy(false)
    if (r.outcome === 'picked') onPick(r.value)
    else if (r.outcome === 'fallback') setOpen(true)
    else if (r.outcome === 'error') toast(r.text, 'error')
  }
  return (
    <>
      <button type="button" className="rz-iconbtn pb__btn" aria-label={`Browse for ${label}`} title={native ? BROWSE_TIP.native : BROWSE_TIP.page} disabled={disabled || busy} onClick={() => void click()}>
        <Icon className="rz-icon" aria-hidden />
      </button>
      {open && <BrowseDialog kind={kind} initial={value} onClose={() => setOpen(false)} onPick={(v) => { setOpen(false); onPick(v) }} />}
    </>
  )
}

/** The in-page browser of the server's files (the classic server_pick): folders to open, files to pick. */
export function BrowseDialog({ kind, initial, onPick, onClose }: { kind: PathKind; initial: string; onPick: (value: string) => void; onClose: () => void }) {
  const uid = useId()
  const [listing, setListing] = useState<Listing | null>(null)
  const [where, setWhere] = useState('')
  const [file, setFile] = useState<string | null>(null)
  const [all, setAll] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const seq = useRef(0)
  const dead = useRef(false)
  // set again on each setup: StrictMode runs setup, cleanup, setup, and the dialog must stay alive after that
  useEffect(() => {
    dead.current = false
    return () => { dead.current = true }
  }, [])

  /** Go to a folder (none: the start folder of the box's text). A folder that cannot be listed leaves the one shown. */
  const go = async (path?: string, showAll = all) => {
    const n = ++seq.current
    setBusy(true)
    try {
      const l = await listFolder({ kind, path, initial, all: showAll })
      if (dead.current || n !== seq.current) return
      setListing(l)
      setWhere(l.path)
      setFile(null)
      setMsg(null)
    } catch (e) {
      if (dead.current || n !== seq.current) return
      setMsg(errorText(e))
    }
    setBusy(false)
  }
  useEffect(() => { void go() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const finish = async (path: string) => {
    if (busy) return
    setBusy(true)
    try {
      const v = await chooseValue(kind, path)
      if (!dead.current) onPick(v)
    } catch (e) {
      if (!dead.current) setMsg(errorText(e))
      setBusy(false)
    }
  }
  const here = listing?.path ?? ''
  const canSelect = !busy && (kind === 'dir' ? !!here : !!file)
  return (
    <Dialog
      title={titleOf(kind)}
      onClose={onClose}
      foot={
        <>
          <span className="pbd__chosen rz-faint" title={chosenText(kind, here, file)}>{chosenText(kind, here, file)}</span>
          {kind === 'file' && listing?.types && (
            <label className="pbd__all">
              <Switch on={all} label="All files" onChange={(v) => { setAll(v); void go(here, v) }} />
              <span>All files</span>
            </label>
          )}
          <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={!canSelect} onClick={() => void finish(kind === 'dir' ? here : file!)}>{kind === 'dir' ? 'Select this folder' : 'Select'}</button>
        </>
      }
    >
      <div className="pbd">
        <div className="pbd__where">
          <button type="button" className="rz-iconbtn" aria-label="Up one folder" title="Up one folder" disabled={!listing?.parent || busy} onClick={() => void go(listing!.parent!)}><I.ArrowUp className="rz-icon" aria-hidden /></button>
          <input
            id={`${uid}-where`}
            className="rz-input tf-mono"
            aria-label="Folder"
            data-autofocus
            spellCheck={false}
            value={where}
            onChange={(e) => setWhere(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); void go(where.trim() || undefined) } }}
          />
        </div>
        {listing && listing.shortcuts.length > 0 && (
          <div className="pbd__short" role="group" aria-label="Places">
            {listing.shortcuts.map((s) => (
              <button key={s.path} type="button" className="rz-btn rz-btn--ghost rz-btn--sm" title={s.path} onClick={() => void go(s.path)}>{s.name}</button>
            ))}
          </div>
        )}
        {msg && <p className="pbd__msg" role="alert"><I.Error className="rz-icon" aria-hidden />{msg}</p>}
        <div className="pbd__list" aria-busy={busy || undefined}>
          {!listing && !msg && <p className="rz-faint">Looking at the folder.</p>}
          {listing?.error && <p className="rz-faint">{listing.error}</p>}
          {listing?.folders.map((d) => (
            <button key={d.path} type="button" className="pbd__row" onClick={() => void go(d.path)}>
              <I.Folder className="rz-icon" aria-hidden /><span className="pbd__name">{d.name}</span>
            </button>
          ))}
          {listing?.files.map((f) => (
            <button key={f.path} type="button" className="pbd__row" aria-pressed={file === f.path} onClick={() => setFile(f.path)} onDoubleClick={() => void finish(f.path)}>
              <I.FileText className="rz-icon" aria-hidden /><span className="pbd__name">{f.name}</span><span className="pbd__size rz-faint">{humanSize(f.size)}</span>
            </button>
          ))}
          {listing && !listing.error && listing.folders.length === 0 && listing.files.length === 0 && <p className="rz-faint">{emptyText(kind, all, listing.types)}</p>}
          {listing?.limited && <p className="rz-faint">Only the first {listing.limit} entries are listed</p>}
        </div>
      </div>
    </Dialog>
  )
}
