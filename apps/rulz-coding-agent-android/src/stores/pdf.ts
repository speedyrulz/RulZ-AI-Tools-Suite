import { useEffect } from 'react'
import { toast } from 'sonner'
import { create } from 'zustand'
import { invoke } from '../lib/api'
import { isUnknownChannel } from '../lib/modeLogic'
import { createPdfStore, TOO_OLD_FOR_PDFS, type PdfSource } from '../lib/pdfUpload'
import { link } from '../lib/remote'
import { checkShared, releaseShared, sharedSources, type SharedPdf } from '../lib/share'
import { useLink } from './link'
import { useWorkspace } from './workspace'

export const usePdf = createPdfStore({
  begin: (project, name, bytes) => invoke('pdf:uploadBegin', project, name, bytes),
  chunk: (id, index, base64) => invoke('pdf:uploadChunk', id, index, base64),
  end: (id) => invoke('pdf:uploadEnd', id),
  remove: (project, id) => invoke('pdf:remove', project, id),
  onOlder: () => void toast.error(TOO_OLD_FOR_PDFS)
})

/** A picked File, read one slice at a time (never the whole file in memory). */
export const sourceOf = (f: File): PdfSource => ({
  name: f.name,
  size: f.size,
  type: f.type,
  slice: async (start, end) => new Uint8Array(await f.slice(start, end).arrayBuffer())
})

/**
 * Attaches PDFs shared from another app: the same limits and sentences as the picker. Each file is read
 * from the phone in pieces when its upload asks for the next one. Returns the sentences for files left out.
 */
export function addSharedPdfs(files: SharedPdf[]): string[] {
  const { accepted, problems } = checkShared(files, usePdf.getState().chips.length)
  const left = files.filter((f) => !accepted.includes(f))
  if (accepted.length) usePdf.getState().add(sharedSources(accepted))
  // Native keeps a shared file's address only until it is not needed: the ones left out are forgotten now.
  releaseShared(left)
  return problems
}

/** Keeps the scope current whatever tab is showing (a project or computer switch stops uploads for the old one). */
const syncScope = (): void => {
  const computer = useLink.getState().currentId
  const project = useWorkspace.getState().project?.path ?? null
  usePdf.getState().setScope(computer && project ? { computer, project } : null)
}
useLink.subscribe(syncScope)
useWorkspace.subscribe(syncScope)
syncScope()

/**
 * Whether the project on screen is the computer's open one now. After a drop (or another computer) the store still
 * holds the old project until the next resync, and a share must not go into that one. `since`: the workspace's
 * `synced` when the connection last dropped or the computer last changed; only a higher value is current. (The same
 * rule as selectedReady in stores/alerts.ts.) `checking`: a share just arrived and the connection is being tested, as
 * one that died while the phone slept still counts as connected.
 */
export const useProjectCurrent = create<{ since: number; checking: number }>(() => ({ since: useWorkspace.getState().synced, checking: 0 }))
useLink.subscribe((s, prev) => {
  if (s.currentId !== prev.currentId || s.state.kind !== 'connected') useProjectCurrent.setState({ since: useWorkspace.getState().synced })
})

/** Holds shares back until the connection has shown that it still works (at once when it is known to be down). */
export function checkBeforeShare(): void {
  if (!link.connected) return
  const done = (): void => useProjectCurrent.setState((s) => ({ checking: s.checking - 1 }))
  useProjectCurrent.setState((s) => ({ checking: s.checking + 1 }))
  // Drops a dead connection. It may return at once (one is running already, from the app coming back), so what is
  // waited for is an answer of our own: it fails when the connection is dropped.
  void link.check()
  invoke('server:status').then(done, done)
}

// "Too old" is only sure while connected: its app may be updated before the next connection, which finds out again.
useLink.subscribe((s) => {
  if (s.state.kind !== 'connected' && usePdf.getState().older) usePdf.setState({ older: false })
})

/** Computers that answered the PDF channels (in memory): they are not asked again. */
const known = new Set<string>()

/**
 * Keeps the chips tied to the computer and project they were added in, and finds out before the first
 * try whether the computer knows PDFs: `pdf:remove` with an id that is nothing is harmless, and an older
 * computer answers it with "Unknown request". Only ShareHost uses it: that is always mounted, whatever page shows.
 */
export function usePdfScope(): void {
  const computer = useLink((s) => s.currentId)
  const project = useWorkspace((s) => s.project?.path ?? null)
  const linked = useLink((s) => s.state.kind === 'connected')
  useEffect(() => {
    if (!computer || !project || !linked || known.has(computer)) return
    invoke('pdf:remove', project, '0000000000000000').then(
      () => {
        known.add(computer)
        // Its app may have been updated since it refused the channel.
        if (useLink.getState().currentId === computer) usePdf.setState({ older: false })
      },
      (e: unknown) => {
        if (isUnknownChannel(e)) {
          if (useLink.getState().currentId === computer) usePdf.getState().markOlder()
        } else if (!/connection|Not connected|took too long/i.test(e instanceof Error ? e.message : String(e))) known.add(computer)
      }
    )
  }, [computer, project, linked])
}

