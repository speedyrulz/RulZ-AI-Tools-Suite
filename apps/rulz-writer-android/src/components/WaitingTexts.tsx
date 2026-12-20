import { Copy, FolderOpen, RefreshCw, Smartphone, Trash2, TriangleAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { stampOf } from '../lib/capture'
import { isEntryPath } from '../lib/autosave'
import type { Computer } from '../lib/computers'
import { flatScenes, scenePath } from '../lib/outlineOps'
import {
  draftActions,
  draftName,
  draftProject,
  entryIdOf,
  forgetLine,
  needsLine,
  previewOf,
  reasonOf,
  stateWord,
  summarize,
  THROW_AWAY_QUESTION,
  waitingLine
} from '../lib/waiting'
import { retryDraft, throwAwayDraft, useUnsentCount, useWaitingDrafts, type WaitingDraft } from '../stores/draftSync'
import { useEntry, useScene } from '../stores/editor'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { Badge, Button, Sheet, Spinner } from './ui'

export function copyText(text: string): void {
  const done = navigator.clipboard?.writeText(text)
  if (!done) {
    toast.error('Could not copy.')
    return
  }
  void done.then(
    () => toast.success('Copied.'),
    () => toast.error('Could not copy.')
  )
}

/** The bible entry the Bible tab opens by itself when it is shown (a waiting text of an entry was opened from the list). */
let wantedEntry: string | null = null
export const requestEntry = (id: string): void => {
  wantedEntry = id
}
/** Takes the entry asked for (once). */
export function takeWantedEntry(): string | null {
  const id = wantedEntry
  wantedEntry = null
  return id
}

/**
 * Opens the project and the scene or entry a waiting text belongs to, and goes there (as a search result does). When the
 * project or the file can't be opened the owner is told and stays where they are; a project opened only for this is closed again.
 */
async function openText(d: WaitingDraft): Promise<boolean> {
  const wasOpen = useProject.getState().state?.folder === d.folder
  // (The store tells the owner why a project can't be opened.)
  if (!wasOpen && !(await useProject.getState().open(d.folder))) return false
  const giveUp = async (message: string): Promise<false> => {
    toast.error(message)
    if (!wasOpen) await useProject.getState().close()
    return false
  }
  const state = useProject.getState().state
  if (!state || state.folder !== d.folder) return false
  const entry = isEntryPath(d.path)
  const entryId = entry ? entryIdOf(d.path) : null
  const scene = entry ? undefined : flatScenes(state.outline).find((s) => scenePath(s.scene) === d.path)?.scene
  if (entry ? !entryId : !scene) return giveUp(entry ? 'That entry could not be found.' : 'That scene is not in the project any more.')
  // The file is opened here first, so a file that can't be opened leaves the owner where they are.
  const editor = entry ? useEntry : useScene
  if (!(await editor.getState().open(d.folder, d.path))) return giveUp(editor.getState().loadError || 'It could not be opened. Settle the text that is open first.')
  useUi.getState().go('workspace')
  if (entryId) {
    requestEntry(entryId)
    useUi.getState().setTab('bible')
  } else {
    useUi.getState().setScene(scene!.id)
    useUi.getState().setTab('write')
  }
  return true
}

function StateBadge({ d }: { d: WaitingDraft }) {
  const word = stateWord(d)
  if (d.state === 'sending')
    return (
      <Badge>
        <Spinner className="size-3" /> {word}
      </Badge>
    )
  if (d.state === 'needs')
    return (
      <Badge tone="warn">
        <TriangleAlert size={12} /> {word}
      </Badge>
    )
  return (
    <Badge tone="warn">
      <Smartphone size={12} /> {word}
    </Badge>
  )
}

function WaitingRow({ d, connected, onOpened }: { d: WaitingDraft; connected: boolean; onOpened: () => void }) {
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState<'open' | 'retry' | null>(null)
  const can = draftActions(d, connected)
  const reason = reasonOf(d)
  const preview = previewOf(d.text)
  // The text is being sent now: no asking about it any more.
  useEffect(() => {
    if (d.state === 'sending') setAsking(false)
  }, [d.state])

  return (
    <li className="rounded-xl border border-border bg-panel-2 p-3">
      <p className="text-[15px] font-medium break-words">{draftName(d)}</p>
      <p className="text-[12px] text-faint">
        {draftProject(d)} · written {stampOf(d.savedAt)}
      </p>
      <p className="mt-1.5 line-clamp-4 text-[14px] break-words whitespace-pre-wrap">{preview || <span className="text-faint">(nothing written)</span>}</p>
      <div className="mt-2">
        <StateBadge d={d} />
      </div>
      {reason && <p className="mt-1.5 text-[13px] text-warn">{reason}</p>}
      {asking ? (
        <div className="mt-2 space-y-2">
          <p className="text-[13px] text-muted">{THROW_AWAY_QUESTION}</p>
          <div className="flex gap-2">
            <Button size="sm" onClick={() => setAsking(false)}>
              Keep it
            </Button>
            <Button
              size="sm"
              variant="danger"
              onClick={() => {
                if (throwAwayDraft(d.key)) setAsking(false)
              }}
            >
              <Trash2 size={14} /> Throw away
            </Button>
          </div>
        </div>
      ) : (
        <div className="mt-2 flex flex-wrap gap-2">
          {can.open && (
            <Button
              size="sm"
              disabled={busy !== null}
              onClick={async () => {
                setBusy('open')
                try {
                  if (await openText(d)) onOpened()
                } finally {
                  setBusy(null)
                }
              }}
            >
              {busy === 'open' ? <Spinner /> : <FolderOpen size={14} />} Open
            </Button>
          )}
          {can.retry && (
            <Button
              size="sm"
              disabled={busy !== null}
              onClick={async () => {
                setBusy('retry')
                try {
                  await retryDraft(d.key)
                } finally {
                  setBusy(null)
                }
              }}
            >
              {busy === 'retry' ? <Spinner /> : <RefreshCw size={14} />} Try again
            </Button>
          )}
          {can.copy && (
            <Button size="sm" variant="ghost" onClick={() => copyText(d.text)}>
              <Copy size={14} /> Copy text
            </Button>
          )}
          {can.throwAway && (
            <Button size="sm" variant="ghost" onClick={() => setAsking(true)}>
              <Trash2 size={14} /> Throw away
            </Button>
          )}
        </div>
      )}
    </li>
  )
}

/**
 * "3 texts wait for your computer": the texts written on this phone that the computer does not have yet, with what
 * each needs. Nothing shows when none wait.
 */
export function WaitingTexts() {
  const list = useWaitingDrafts()
  const connected = useLink((s) => s.state.kind === 'connected')
  const [open, setOpen] = useState(false)
  // The list is empty: a sheet left open would show itself again when the next text waits.
  useEffect(() => {
    if (list.length === 0) setOpen(false)
  }, [list.length])
  if (list.length === 0) return null
  const { total, needs } = summarize(list)

  return (
    <>
      <div className="flex items-center gap-2 rounded-2xl border border-border bg-panel px-4 py-2.5">
        {needs > 0 ? <TriangleAlert size={18} className="shrink-0 text-warn" aria-hidden /> : <Smartphone size={18} className="shrink-0 text-warn" aria-hidden />}
        <div className="min-w-0 flex-1">
          <p className="text-[14px]">{waitingLine(total)}</p>
          {needs > 0 && <p className="text-[13px] text-warn">{needsLine(needs)}</p>}
        </div>
        <Button size="sm" onClick={() => setOpen(true)}>
          See them
        </Button>
      </div>
      <Sheet
        open={open}
        onOpenChange={setOpen}
        title={waitingLine(total)}
        description={connected ? 'They are sent by themselves. A text that needs you is not sent until you have looked at it.' : 'They are sent when your computer answers.'}
      >
        <ul className="space-y-2 px-4 pb-4">
          {list.map((d) => (
            <WaitingRow key={d.key} d={d} connected={connected} onOpened={() => setOpen(false)} />
          ))}
        </ul>
      </Sheet>
    </>
  )
}

/** No computer has this id: counts nothing (an empty id would count the texts of the old format). */
const NO_COMPUTER = '\n'

/**
 * The question before a computer is forgotten (Connecting page and Settings share it). Texts written for it that
 * have not been sent can't be sent after this: the question says how many.
 */
export function ForgetComputerSheet({ computer, onClose }: { computer: Computer | null; onClose: () => void }) {
  const remove = useLink((s) => s.remove)
  const unsent = useUnsentCount(computer?.id ?? NO_COMPUTER)
  const warning = forgetLine(unsent)
  return (
    <Sheet
      open={!!computer}
      onOpenChange={(o) => !o && onClose()}
      title={`Forget ${computer?.name ?? 'this computer'}?`}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="danger"
            onClick={() => {
              if (computer) void remove(computer.id)
              onClose()
            }}
          >
            Forget
          </Button>
        </>
      }
    >
      <div className="space-y-3 px-4 pb-4">
        {warning && (
          <p role="alert" className="flex gap-2 rounded-xl border border-warn/40 bg-warn/10 p-3 text-[14px]">
            <TriangleAlert size={16} className="mt-0.5 shrink-0 text-warn" aria-hidden />
            <span>{warning} Let the computer answer first if you want them sent.</span>
          </p>
        )}
        <p className="text-[15px] text-muted">The copies of its projects kept on this phone are deleted too.</p>
        <p className="text-[15px] text-muted">To connect again later, scan the QR code in RulZ LLM Suite's Settings, Phone access, on the computer.</p>
      </div>
    </Sheet>
  )
}
