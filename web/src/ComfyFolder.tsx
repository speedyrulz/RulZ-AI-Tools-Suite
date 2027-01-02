import { useEffect, useState } from 'react'
import * as I from './icons'
import { getJson, sendJson } from './api'
import { CheckBox, Dialog } from './ui'
import { toast } from './toast'

export interface ComfyFolderState {
  folder: string
  subfolders: boolean
  /** Write an info card beside each copy (on unless switched off). */
  card?: boolean
  available: boolean
}

export const COMFY_HINT = 'The models/loras folder of your ComfyUI, for example \\\\wsl.localhost\\Ubuntu-24.04\\home\\you\\ComfyUI\\models\\loras'
export const COMFY_CARD_LABEL = 'Write an info card beside each copy'
export const COMFY_CARD_HINT = 'Adds name.rulz.json (trigger word, strength, steps, CFG) and name.preview.png, a picture of what the LoRA was trained to make.'
export const COMFY_NONE_FOUND = 'No ComfyUI found through the RulZ ComfyUI Launcher; type the folder.'

const errText = (e: unknown): string => (e instanceof Error ? e.message : 'The request failed')

/** Read the ComfyUI LoRA folder setting. */
export function loadComfyFolder(): Promise<ComfyFolderState> {
  return getJson<ComfyFolderState>('/api/v1/settings/comfyui')
}

/** The one ComfyUI folder form: the Settings page, the Files view's gear and a refused Copy all use it. */
export function ComfyFolderForm({ initial, onCancel, onSaved }: { initial: ComfyFolderState; onCancel: () => void; onSaved: () => void }) {
  const [folder, setFolder] = useState(initial.folder)
  const [subs, setSubs] = useState(initial.subfolders)
  const [card, setCard] = useState(initial.card !== false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const detect = async () => {
    if (busy) return
    setBusy(true)
    setNote('')
    try {
      const r = await sendJson<{ found: string[] }>('POST', '/api/v1/settings/comfyui/detect')
      if (r.found.length) {
        setFolder(r.found[0])
        setNote(r.found.length > 1 ? `Found ${r.found.length} folders; the first is filled in.` : 'Found it.')
      } else setNote(COMFY_NONE_FOUND)
    } catch (e) {
      setNote(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const save = async () => {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const r = await sendJson<{ message?: string }>('PUT', '/api/v1/settings/comfyui', { folder: folder.trim(), subfolders: subs, card })
      toast(r?.message || 'ComfyUI LoRA folder saved')
      onSaved()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      title="ComfyUI LoRA folder"
      desc={COMFY_HINT}
      onClose={onCancel}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onCancel}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" aria-disabled={busy || undefined} onClick={save}>Save</button>
      </>}
    >
      {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      <label className="mv-f"><span className="rz-faint">Folder</span>
        <span className="st-pathrow">
          <input className="rz-input" data-autofocus value={folder} onChange={(e) => setFolder(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') save() }} />
          <button type="button" className="rz-btn rz-btn--secondary" aria-disabled={busy || undefined} title="Find ComfyUI through the RulZ ComfyUI Launcher" onClick={detect}><I.Search className="rz-icon" aria-hidden />Detect</button>
        </span>
      </label>
      {note && <p className="cv-hint" role="status"><I.Info className="rz-icon" aria-hidden /> {note}</p>}
      <label className="rz-check"><CheckBox checked={subs} onChange={() => setSubs(!subs)} label="Put each model family in its own subfolder" /><span className="rz-check__label">Put each model family in its own subfolder</span></label>
      <label className="rz-check"><CheckBox checked={card} onChange={() => setCard(!card)} label={COMFY_CARD_LABEL} /><span className="rz-check__label">{COMFY_CARD_LABEL}</span></label>
      <p className="cv-hint">{COMFY_CARD_HINT}</p>
    </Dialog>
  )
}

/** The dialog around the form: reads the setting first. */
export function ComfyFolderDialog({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const [st, setSt] = useState<ComfyFolderState | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let dead = false
    loadComfyFolder().then((s) => { if (!dead) setSt(s) }, (e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [])
  if (st) return <ComfyFolderForm initial={st} onCancel={onClose} onSaved={() => { onSaved(); onClose() }} />
  return (
    <Dialog title="ComfyUI LoRA folder" desc={error ? `The setting could not be read: ${error}` : 'Loading the setting.'} onClose={onClose} foot={<button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Close</button>} />
  )
}
