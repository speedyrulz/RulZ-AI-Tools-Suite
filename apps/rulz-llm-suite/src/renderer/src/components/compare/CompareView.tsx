import { AlertTriangle, ArrowLeft, Plus, Trash2, Trophy } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useCompare, entryId } from '../../stores/compare'
import { Badge, Button, Dialog, IconButton } from '../ui'
import { Scoreboard } from './Scoreboard'
import { SessionView } from './SessionView'
import { SetupForm } from './SetupForm'
import type { CompareEntry } from '@shared/compare'

function SessionList() {
  const entries = useCompare((s) => s.entries)
  const loaded = useCompare((s) => s.loaded)
  const runningId = useCompare((s) => s.runningId)
  const open = useCompare((s) => s.open)
  const remove = useCompare((s) => s.remove)
  const [confirm, setConfirm] = useState<CompareEntry | null>(null)
  if (!loaded) return <p className="text-[13px] text-faint">Reading your compares…</p>
  if (entries.length === 0) return <p className="text-[13px] text-faint">No compares yet. Start one to put two models, or two settings of one model, side by side.</p>
  return (
    <>
      <div className="space-y-1.5">
        {entries.map((e) => {
          const id = entryId(e)
          if (!e.ok) {
            return (
              <div key={id} className="flex items-center gap-3 rounded-lg border border-danger-border bg-danger-bg px-4 py-3">
                <AlertTriangle size={16} className="shrink-0 text-danger-text" aria-hidden />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium text-danger-text">Damaged compare file</div>
                  <div className="truncate font-mono text-[11px] text-muted" title={e.file}>
                    {e.file}
                  </div>
                  <div className="text-[12px] text-danger-text">{e.problem}</div>
                  <div className="text-[11.5px] text-muted">The app does not change or delete it by itself.</div>
                </div>
                <Button size="sm" variant="danger" onClick={() => setConfirm(e)}>
                  <Trash2 size={13} aria-hidden /> Delete
                </Button>
              </div>
            )
          }
          const s = e.session
          const voted = s.turns.filter((t) => t.vote !== null).length
          // The session whose turn is being answered cannot be deleted, whichever one is open.
          const busy = runningId === id
          return (
            <div key={id} className="flex items-center gap-1 rounded-lg border border-border bg-panel hover:border-border-strong hover:bg-hover">
              <button onClick={() => open(id)} className="flex min-w-0 flex-1 items-center gap-3 px-4 py-3 text-left">
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium">{s.title || 'Compare'}</div>
                  <div className="truncate text-[11.5px] text-faint">
                    {new Date(s.updatedAt).toLocaleString()} · {s.blind ? 'blind' : `${s.a.label} vs ${s.b.label}`}
                  </div>
                </div>
                <div className="shrink-0 text-right text-xs text-muted tabular-nums">
                  <div>{s.turns.length} {s.turns.length === 1 ? 'turn' : 'turns'}</div>
                  <div className="text-faint">{voted} voted</div>
                </div>
              </button>
              <IconButton label={busy ? 'This compare is answering a prompt. Stop it before deleting it.' : 'Delete this compare'} disabled={busy} onClick={() => setConfirm(e)} className="mr-1">
                <Trash2 size={15} aria-hidden />
              </IconButton>
            </div>
          )
        })}
      </div>
      <Dialog
        open={confirm !== null}
        onOpenChange={(o) => !o && setConfirm(null)}
        title="Delete this compare?"
        description="Both columns and the votes are deleted from disk, and its votes leave the scoreboard. This cannot be undone."
        footer={
          <>
            <Button size="sm" onClick={() => setConfirm(null)}>
              Keep it
            </Button>
            <Button
              size="sm"
              variant="danger"
              onClick={() => {
                if (confirm) void remove(entryId(confirm))
                setConfirm(null)
              }}
            >
              Delete
            </Button>
          </>
        }
      >
        <div className="px-5 py-4 text-[13px] text-muted">{confirm?.ok ? confirm.session.title : (confirm?.file ?? '')}</div>
      </Dialog>
    </>
  )
}

/** Compare mode of the Chat page: the saved compares, a new compare's setup, one session, or the scoreboard. */
export function CompareView({ onBack }: { onBack: () => void }) {
  const init = useCompare((s) => s.init)
  const openId = useCompare((s) => s.openId)
  const entries = useCompare((s) => s.entries)
  const running = useCompare((s) => s.running)
  const runningId = useCompare((s) => s.runningId)
  const board = useCompare((s) => s.board)
  const open = useCompare((s) => s.open)
  const showBoard = useCompare((s) => s.showBoard)
  const refusedSetup = useCompare((s) => s.refusedSetup)
  const dismissRefusal = useCompare((s) => s.dismissRefusal)
  const [setup, setSetup] = useState(false)
  useEffect(() => void init(), [init])
  // A new compare the model gate refused: back to the form, with everything entered.
  useEffect(() => {
    if (refusedSetup) setSetup(true)
  }, [refusedSetup])
  // A started compare opens its session.
  useEffect(() => {
    if (openId) setSetup(false)
  }, [openId])

  const opened = entries.find((e) => e.ok && e.session.id === openId)
  if (opened?.ok) {
    return (
      <div className="h-full overflow-y-auto">
        <div className="mx-auto max-w-6xl space-y-4 px-6 py-6">
          <div className="flex items-center gap-3">
            <Button size="sm" variant="ghost" onClick={() => open(null)}>
              <ArrowLeft size={14} aria-hidden /> All compares
            </Button>
            <h1 className="min-w-0 flex-1 truncate font-[family-name:var(--font-display)] text-base font-semibold">{opened.session.title}</h1>
            {runningId === opened.session.id && <Badge tone="accent">Running</Badge>}
          </div>
          {/* Keyed: a clicked notification can switch the session, and a prompt typed for one must not be sent to the other. */}
          <SessionView key={opened.session.id} session={opened.session} />
        </div>
      </div>
    )
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 px-6 py-8">
        <Button size="sm" variant="ghost" onClick={board ? () => showBoard(false) : setup ? () => { dismissRefusal(); setSetup(false) } : onBack}>
          <ArrowLeft size={14} aria-hidden /> {board || setup ? 'All compares' : 'Chat'}
        </Button>
        <div>
          <h1 className="font-[family-name:var(--font-display)] text-lg font-semibold">Compare</h1>
          <p className="mt-1 text-[13px] text-muted">
            Send one prompt to two candidates and read the replies side by side, each with its speed. A candidate is a model with its own sampling, system prompt and adapter strengths. Votes build a rating across all your compares. It uses the model while it runs, so chats and Writing actions wait.
          </p>
        </div>
        {board ? (
          <Scoreboard />
        ) : setup ? (
          <SetupForm onCancel={() => setSetup(false)} />
        ) : (
          <>
            <div className="flex items-center gap-2">
              <Button variant="primary" disabled={running} onClick={() => { dismissRefusal(); setSetup(true) }}>
                <Plus size={15} aria-hidden /> New compare
              </Button>
              <Button onClick={() => showBoard(true)}>
                <Trophy size={15} aria-hidden /> Scoreboard
              </Button>
            </div>
            <section>
              <h2 className="mb-2 text-[11px] font-semibold tracking-wide text-faint uppercase">Your compares</h2>
              <SessionList />
            </section>
          </>
        )}
      </div>
    </div>
  )
}
