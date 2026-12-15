import { NotebookPen, RefreshCw, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { stampOf, waitingLine, type QueuedNote } from '../lib/capture'
import { useCapture } from '../stores/capture'
import { useLink } from '../stores/link'
import { Button, Sheet, Spinner } from './ui'

const NONE: QueuedNote[] = []

/** "2 notes waiting to be added", with a way to see them, try again, or delete one. Nothing shows when none are waiting. */
export function CaptureQueue() {
  const computerId = useLink((s) => s.currentId) ?? ''
  const waiting = useCapture((s) => s.queue[computerId])
  const notes = waiting ?? NONE
  const sendingId = useCapture((s) => s.sendingId)
  const connected = useLink((s) => s.state.kind === 'connected')
  const [open, setOpen] = useState(false)
  const [asking, setAsking] = useState<string | null>(null)

  if (notes.length === 0) return null
  const failed = notes.filter((n) => n.error).length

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
          if (!o) setAsking(null)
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
          {notes.map((n) => (
            <li key={n.id} className="rounded-xl border border-border bg-panel-2 p-3">
              <p className="text-[12px] text-faint">
                {n.projectTitle || 'Project'} · {n.entryName} · {stampOf(n.createdAt)}
              </p>
              <p className="mt-1 line-clamp-4 text-[14px] break-words whitespace-pre-wrap">{n.text}</p>
              {n.error && <p className="mt-1.5 text-[13px] text-danger-text">{n.error}</p>}
              {sendingId === n.id ? (
                <p className="mt-2 flex items-center gap-2 text-[13px] text-muted">
                  <Spinner className="text-accent" /> Adding…
                </p>
              ) : asking === n.id ? (
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <span className="text-[13px] text-muted">Delete this note? It is not added anywhere.</span>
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
                <div className="mt-2 flex gap-2">
                  {n.error && (
                    <Button size="sm" disabled={!connected} onClick={() => void useCapture.getState().retry(n.id)}>
                      <RefreshCw size={14} /> Try again
                    </Button>
                  )}
                  <Button size="sm" variant="ghost" onClick={() => setAsking(n.id)}>
                    <Trash2 size={14} /> Delete
                  </Button>
                </div>
              )}
            </li>
          ))}
        </ul>
      </Sheet>
    </>
  )
}
