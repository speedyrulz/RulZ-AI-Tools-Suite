import { useEffect } from 'react'
import { toast } from 'sonner'
import { create } from 'zustand'
import { invoke } from '../lib/api'
import { isUnknownChannel } from '../lib/modeLogic'
import { createPdfStore, TOO_OLD_FOR_PDFS, type PdfSource } from '../lib/pdfUpload'
import { shrinkPicture } from '../lib/pictureShrink'
import { samePath } from '../lib/projectState'
import { link } from '../lib/remote'
import { computerAtLeast, PICTURES_MIN_VERSION } from '../lib/version'
import { readableShared, releaseShared, sharedSources, type SharedPdf } from '../lib/share'
import { draftOf, useComposer } from './composer'
import { useLink } from './link'
import { useWorkspace } from './workspace'

export const usePdf = createPdfStore({
  begin: (project, name, bytes) => invoke('pdf:uploadBegin', project, name, bytes),
  chunk: (id, index, base64) => invoke('pdf:uploadChunk', id, index, base64),
  end: (id) => invoke('pdf:uploadEnd', id),
  remove: (project, id) => invoke('pdf:remove', project, id),
  onOlder: () => void toast.error(TOO_OLD_FOR_PDFS),
  // The same question as usePicturesSupported, but "not connected" is not an answer.
  pictures: () => {
    const { state } = useLink.getState()
    return state.kind === 'connected' ? computerAtLeast(state.version, PICTURES_MIN_VERSION) : null
  },
  shrink: shrinkPicture,
  onProblem: (text) => void toast.error(text)
})

/** A picked File, read one slice at a time (only a picture is ever read whole, to make it small). */
export const sourceOf = (f: File): PdfSource => ({
  name: f.name,
  size: f.size,
  type: f.type,
  slice: async (start, end) => {
    try {
      return new Uint8Array(await f.slice(start, end).arrayBuffer())
    } catch {
      // The browser's own words for this are no help to anyone.
      throw new Error(`${f.name} could not be read from this phone.`)
    }
  }
})

/**
 * Attaches files shared from another app: the same limits and sentences as the picker. Each file is read from the
 * phone in pieces when it is its turn; the queue lets go of it once it is done with it or doesn't take it. Returns
 * the sentences for files left out at once.
 */
export function addSharedFiles(files: SharedPdf[]): string[] {
  const { readable, problems } = readableShared(files)
  // Native keeps a shared file's address only until it is not needed.
  releaseShared(files.filter((f) => f.unreadable))
  return [...problems, ...(readable.length ? usePdf.getState().add(sharedSources(readable)) : [])]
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
 * A message whose answer was lost (the connection dropped) may have started its task all the same. It shows in the chat
 * then, and what it was made of goes from the message box: sending it again would do the task twice.
 */
useWorkspace.subscribe((s, before) => {
  const { chips, clearSent } = usePdf.getState()
  if (s.timeline === before.timeline || !s.project || !chips.length) return
  const mine = new Set(chips.flatMap((c) => (c.attachment ? [c.attachment.id] : [])))
  const sent = s.timeline.find((i) => i.kind === 'user' && !!i.attachments?.some((a) => mine.has(a.id)))
  if (sent?.kind !== 'user') return
  clearSent((sent.attachments ?? []).map((a) => a.id))
  if (draftOf(s.project.path).trim() === sent.text.trim()) useComposer.getState().setDraft(s.project.path, '')
})

// The same for a message of text alone, known by its words: only one that was not in the chat before it was sent.
useWorkspace.subscribe((s, before) => {
  const sent = s.unsure
  if (!sent || (s.timeline === before.timeline && sent === before.unsure)) return
  if (sent.computerId !== link.target?.id || !samePath(s.project?.path, sent.projectPath)) return
  if (!s.timeline.some((i) => i.kind === 'user' && !i.note && !i.answer && !sent.before.has(i.id) && i.text.trim() === sent.text.trim())) return
  useWorkspace.setState({ unsure: null })
  // Still the same text: what was typed since is something else.
  if (draftOf(sent.projectPath) === sent.text) useComposer.getState().setDraft(sent.projectPath, '')
})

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
  invoke('app:info').then(done, done)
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

