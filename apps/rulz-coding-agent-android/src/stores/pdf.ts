import { useEffect } from 'react'
import { invoke } from '../lib/api'
import { isUnknownChannel } from '../lib/modeLogic'
import { createPdfStore, type PdfSource } from '../lib/pdfUpload'
import { checkShared, releaseShared, sharedSources, type SharedPdf } from '../lib/share'
import { useLink } from './link'
import { useWorkspace } from './workspace'

export const usePdf = createPdfStore({
  begin: (project, name, bytes) => invoke('pdf:uploadBegin', project, name, bytes),
  chunk: (id, index, base64) => invoke('pdf:uploadChunk', id, index, base64),
  end: (id) => invoke('pdf:uploadEnd', id),
  remove: (project, id) => invoke('pdf:remove', project, id)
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

/** Computers that answered the PDF channels (in memory): they are not asked again. */
const known = new Set<string>()

/**
 * Keeps the chips tied to the computer and project they were added in, and finds out before the first
 * try whether the computer knows PDFs: `pdf:remove` with an id that is nothing is harmless, and an older
 * computer answers it with "Unknown request".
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

