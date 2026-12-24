// Copy to ComfyUI for a run's saved file, as the Files view does it (POST /runs/{id}/comfyui): the toast wording, the
// folder dialog when the ComfyUI folder is not set, and the replace / keep both / cancel dialog when a different file is
// already there. Used by Compare's Pick this file.
import { ReactNode, useState } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { ComfyFolderDialog } from './ComfyFolder'
import { cardToast, copyToast } from './FilesView'
import { Dialog } from './ui'
import { toast } from './toast'
import type { ComfyCopyAnswer } from './runTypes'

const errText = (e: unknown): string => (e instanceof ApiError ? e.message : 'The request failed')

export interface ComfyCopy {
  busy: boolean
  /** Copies the files in turn; true when every one went. */
  copy: (names: string[]) => Promise<boolean>
  /** The dialogs this needs (put them in the page). */
  dialogs: ReactNode
}

/** `path`: a route of its own for one file that is not a run's (a file Pick copied from an instance): it takes `{how}` only. */
export function useComfyCopy(id: string, path?: string): ComfyCopy {
  const [busy, setBusy] = useState(false)
  const [conflict, setConflict] = useState<{ names: string[]; at: number; text: string } | null>(null)
  const [folder, setFolder] = useState<{ names: string[]; at: number; how?: 'replace' | 'both' } | null>(null)

  const run = async (names: string[], from = 0, how?: 'replace' | 'both'): Promise<boolean> => {
    setBusy(true)
    try {
      for (let at = from; at < names.length; at++) {
        const name = names[at]
        try {
          const own = at === from && how ? { how } : {}
          const r = await sendJson<ComfyCopyAnswer | null>('POST', path ?? runPath(id, '/comfyui'), path ? own : at === from && how ? { name, how } : { name })
          const t = copyToast(r, name)
          toast(t.main)
          if (t.note) toast(t.note, 'info')
          cardToast(r)
        } catch (e) {
          if (e instanceof ApiError && e.code === 'comfyui_folder') setFolder({ names, at, how: at === from ? how : undefined })
          else if (e instanceof ApiError && e.code === 'exists') setConflict({ names, at, text: e.message })
          else toast(errText(e), 'error')
          return false
        }
      }
      setConflict(null)
      return true
    } finally {
      setBusy(false)
    }
  }

  const dialogs = (
    <>
      {folder && <ComfyFolderDialog onClose={() => setFolder(null)} onSaved={() => { const f = folder; setFolder(null); void run(f.names, f.at, f.how) }} />}
      {conflict && (
        <Dialog
          title="A different file is already there"
          desc={`${conflict.text} Replace it, keep both (the new copy gets a number), or cancel.`}
          onClose={() => setConflict(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setConflict(null)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { const c = conflict; setConflict(null); void run(c.names, c.at, 'both') }}>Keep both</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => { const c = conflict; setConflict(null); void run(c.names, c.at, 'replace') }}>Replace</button>
          </>}
        />
      )}
    </>
  )
  return { busy, copy: (names) => run(names), dialogs }
}
