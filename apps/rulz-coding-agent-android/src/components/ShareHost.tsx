import { useEffect } from 'react'
import { Share2, X } from 'lucide-react'
import { toast } from 'sonner'
import { TOO_OLD_FOR_PDFS, TOO_OLD_FOR_PICTURES } from '../lib/pdfUpload'
import { onlyPictures, releaseShared, onShared, takeShared, waitingFor, type SharedItem } from '../lib/share'
import { useComposer } from '../stores/composer'
import { useLink } from '../stores/link'
import { addSharedFiles, checkBeforeShare, usePdf, usePdfScope, useProjectCurrent } from '../stores/pdf'
import { useUi } from '../stores/ui'
import { useWorkspace } from '../stores/workspace'
import { IconButton } from './ui'

const forget = (item: SharedItem | null): void => {
  if (item?.kind === 'pdfs') releaseShared(item.files)
}

/**
 * Takes what other apps share into RulZ Agent (a link or text, or PDFs and pictures) and uses it as soon as a project is
 * open on a connected computer: text goes on a new line in the message box, files go through the same upload
 * as picked ones. Until then it waits, and a strip says what for, with a way to drop it.
 */
export function ShareHost() {
  const pending = useComposer((s) => s.pendingShare)
  const connected = useLink((s) => s.state.kind === 'connected')
  const hasComputer = useLink((s) => !!s.currentId)
  const project = useWorkspace((s) => s.project?.path ?? null)
  const busy = useWorkspace((s) => s.running || !!s.prompt)
  const synced = useWorkspace((s) => s.synced)
  const current = useProjectCurrent((s) => synced > s.since && !s.checking)
  const older = usePdf((s) => s.older)
  usePdfScope()

  // What arrives: the share the app was started with, and every later one.
  useEffect(() => {
    let on = true
    const take = async (): Promise<void> => {
      const item = await takeShared()
      if (!on || !item) return
      if (item.kind === 'error') {
        // Nothing to add; a share still waiting stays.
        toast.error(item.text)
        return
      }
      checkBeforeShare()
      // A newer share replaces one still waiting.
      forget(useComposer.getState().pendingShare)
      useComposer.getState().setPendingShare(item)
    }
    // Listen first, then take: a share arriving in between is announced and found by the take.
    const off = onShared(() => void take())
    void off.ready.then(take)
    return () => {
      on = false
      off.stop()
    }
  }, [])

  // Use it as soon as it can be used.
  useEffect(() => {
    if (!pending || waitingFor(pending, { connected, hasProject: !!project, busy, hasComputer, current }) || !project) return
    useComposer.getState().setPendingShare(null)
    if (pending.kind === 'text') {
      useComposer.getState().appendShared(project, pending.text)
    } else if (older) {
      forget(pending)
      toast.error(onlyPictures(pending.files) ? TOO_OLD_FOR_PICTURES : TOO_OLD_FOR_PDFS)
    } else {
      for (const p of addSharedFiles(pending.files)) toast.error(p)
    }
    useUi.getState().go('workspace')
    useUi.getState().setTab('chat')
  }, [pending, connected, hasComputer, project, busy, older, current])

  if (!pending) return null
  const why = waitingFor(pending, { connected, hasProject: !!project, busy, hasComputer, current })
  if (!why) return null
  const what = pending.kind === 'text' ? pending.text : pending.files.map((f) => f.name).join(', ')
  return (
    <div
      role="status"
      className="fixed inset-x-3 bottom-[calc(var(--safe-area-inset-bottom,0px)+128px)] z-30 flex items-center gap-2 rounded-xl border border-border bg-panel py-1.5 pr-1 pl-3 text-[13px] text-text shadow-lg"
    >
      <Share2 size={15} className="shrink-0 text-muted" aria-hidden />
      <span className="min-w-0 flex-1">
        <span className="block">{why}</span>
        <span className="block truncate text-[12px] text-faint">{what}</span>
      </span>
      <IconButton
        className="size-9"
        label="Drop what was shared"
        onClick={() => {
          forget(pending)
          useComposer.getState().setPendingShare(null)
        }}
      >
        <X size={16} />
      </IconButton>
    </div>
  )
}
