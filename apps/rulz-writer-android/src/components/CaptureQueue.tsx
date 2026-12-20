import { ArrowRightLeft, Copy, NotebookPen, RefreshCw, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import {
  defaultEntry,
  deleteQuestion,
  findInbox,
  INBOX_NAME,
  isUnconfirmed,
  stampOf,
  unconfirmedLine,
  waitingFor,
  waitingLine,
  type EntryChoice,
  type ProjectChoice,
  type QueuedNote
} from '../lib/capture'
import { useCapture } from '../stores/capture'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { Button, Select, Sheet, Spinner } from './ui'

const NONE: QueuedNote[] = []

function copyText(text: string): void {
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

/** Choosing the project and entry again for a note the computer refused. */
function MoveNote({ note, onDone }: { note: QueuedNote; onDone: () => void }) {
  const computerId = useLink((s) => s.currentId) ?? ''
  const live = useProject((s) => s.projects)
  const cached = useCapture((s) => s.cache.projects[computerId])
  const projects: ProjectChoice[] = useMemo(() => (live.length ? live.map((p) => ({ folder: p.folder, title: p.title })) : (cached ?? [])), [live, cached])
  const [folder, setFolder] = useState(note.folder)
  const [entries, setEntries] = useState<EntryChoice[]>([])
  const [entryId, setEntryId] = useState('')
  const [sending, setSending] = useState(false)

  useEffect(() => {
    let alive = true
    const cached = useCapture.getState().cachedEntries(folder) ?? []
    setEntries(cached)
    setEntryId(defaultEntry(cached))
    void useCapture.getState().loadEntries(folder).then((list) => {
      if (!alive || !list) return
      setEntries(list)
      setEntryId((id) => (id && list.some((e) => e.id === id) ? id : defaultEntry(list)))
    })
    return () => {
      alive = false
    }
  }, [folder])

  const inbox = findInbox(entries)
  const sorted = useMemo(() => [...entries].sort((a, b) => a.name.localeCompare(b.name)), [entries])
  const same = folder === note.folder && (entryId || null) === note.entryId

  const send = async (): Promise<void> => {
    setSending(true)
    try {
      await useCapture.getState().retarget(note.id, {
        folder,
        projectTitle: projects.find((p) => p.folder === folder)?.title ?? note.projectTitle,
        entryId: entryId || null,
        entryName: entryId ? (entries.find((e) => e.id === entryId)?.name ?? INBOX_NAME) : INBOX_NAME,
        inbox: !entryId || entryId === inbox?.id
      })
      onDone()
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="mt-2 space-y-2">
      <Select value={folder} onChange={(e) => setFolder(e.target.value)} aria-label="Project" disabled={sending}>
        {!projects.some((p) => p.folder === note.folder) && <option value={note.folder}>{note.projectTitle || 'Project'}</option>}
        {projects.map((p) => (
          <option key={p.folder} value={p.folder}>
            {p.title}
          </option>
        ))}
      </Select>
      <Select value={entryId} onChange={(e) => setEntryId(e.target.value)} aria-label="Bible entry" disabled={sending}>
        {!inbox && <option value="">{INBOX_NAME} (made when the note is added)</option>}
        {sorted.map((e) => (
          <option key={e.id} value={e.id}>
            {e.name}
          </option>
        ))}
      </Select>
      <div className="flex gap-2">
        <Button size="sm" variant="primary" disabled={sending || same} onClick={() => void send()}>
          {sending ? <Spinner /> : <ArrowRightLeft size={14} />} Send there
        </Button>
        <Button size="sm" disabled={sending} onClick={onDone}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

/** "2 notes waiting to be added", with a way to see them, try again, send one elsewhere, copy or delete one. Nothing shows when none are waiting. */
export function CaptureQueue() {
  const computerId = useLink((s) => s.currentId) ?? ''
  const waiting = useCapture((s) => s.queue[computerId])
  const notes = waiting ?? NONE
  const sendingId = useCapture((s) => s.sendingId)
  const holds = useCapture((s) => s.holds)
  const connected = useLink((s) => s.state.kind === 'connected')
  const [open, setOpen] = useState(false)
  const [asking, setAsking] = useState<string | null>(null)
  const [moving, setMoving] = useState<string | null>(null)

  if (notes.length === 0) return null
  const failed = notes.filter((n) => n.error).length
  const held = (n: QueuedNote): boolean => !!holds[n.id]

  return (
    <>
      <div className="flex items-center gap-2 rounded-2xl border border-border bg-panel px-4 py-2.5">
        <NotebookPen size={18} className="shrink-0 text-accent" />
        <p className="min-w-0 flex-1 text-[14px]">{waitingLine(notes.length)}</p>
        <Button size="sm" onClick={() => setOpen(true)}>
          See them
        </Button>
      </div>
      <Sheet
        open={open}
        onOpenChange={(o) => {
          setOpen(o)
          if (!o) {
            setAsking(null)
            setMoving(null)
          }
        }}
        title={waitingLine(notes.length)}
        description={connected ? 'They are sent in the order you wrote them.' : 'They are added when your computer is reachable.'}
        footer={
          <Button disabled={!connected || sendingId !== null} onClick={() => void useCapture.getState().retry()}>
            <RefreshCw size={16} /> {failed ? 'Try all again' : 'Send now'}
          </Button>
        }
      >
        <ul className="space-y-2 px-4 pb-4">
          {notes.map((n) => {
            const root = waitingFor(notes, n.id, held)
            // Its last save got no answer (or the answer "error"): it may be in the entry already. Not said while it is sent.
            const unknown = unconfirmedLine(n, sendingId === n.id)
            return (
              <li key={n.id} className="rounded-xl border border-border bg-panel-2 p-3">
                <p className="text-[12px] text-faint">
                  {n.projectTitle || 'Project'} · {n.entryName} · {stampOf(n.createdAt)}
                </p>
                <p className="mt-1 line-clamp-4 text-[14px] break-words whitespace-pre-wrap">{n.text}</p>
                {n.error && <p className="mt-1.5 text-[13px] text-danger-text">{n.error}</p>}
                {unknown && <p className="mt-1.5 text-[13px] text-warn">{unknown}</p>}
                {!n.error && holds[n.id] && <p className="mt-1.5 text-[13px] text-warn">{holds[n.id].message}</p>}
                {!n.error && !holds[n.id] && root && (
                  <p className="mt-1.5 text-[13px] text-muted">{root.error ? 'Waits for the refused note above, for the same entry.' : 'Waits for the note above, for the same entry.'}</p>
                )}
                {sendingId === n.id ? (
                  <p className="mt-2 flex items-center gap-2 text-[13px] text-muted">
                    <Spinner className="text-accent" /> Adding…
                  </p>
                ) : moving === n.id ? (
                  <MoveNote note={n} onDone={() => setMoving(null)} />
                ) : asking === n.id ? (
                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    <span className="text-[13px] text-muted">{deleteQuestion(n)}</span>
                    <Button size="sm" onClick={() => setAsking(null)}>
                      Keep it
                    </Button>
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={() => {
                        setAsking(null)
                        void useCapture.getState().remove(n.id)
                      }}
                    >
                      Delete
                    </Button>
                  </div>
                ) : (
                  <div className="mt-2 flex flex-wrap gap-2">
                    {(n.error || holds[n.id] || unknown) && (
                      <Button size="sm" disabled={!connected} onClick={() => void useCapture.getState().retry(n.id)}>
                        <RefreshCw size={14} /> Try again
                      </Button>
                    )}
                    {/* Not while its last save may have been written (its count is unresolved): it could end up in two entries. */}
                    {n.error && !isUnconfirmed(n) && (
                      <Button size="sm" disabled={!connected} onClick={() => setMoving(n.id)}>
                        <ArrowRightLeft size={14} /> Send to another entry
                      </Button>
                    )}
                    <Button size="sm" variant="ghost" onClick={() => copyText(n.text)}>
                      <Copy size={14} /> Copy text
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setAsking(n.id)}>
                      <Trash2 size={14} /> Delete
                    </Button>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      </Sheet>
    </>
  )
}
