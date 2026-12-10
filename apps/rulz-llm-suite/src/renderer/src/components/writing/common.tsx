import { CircleCheck, CircleDashed, CircleDot, Circle, MapPin, ScrollText, StickyNote, UserRound } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { BibleKind, SceneStatus } from '@shared/novel'
import { DraftCore } from '../../lib/draftCore'
import { cn } from '../../lib/format'
import type { PatchResult } from '../../stores/novel'
import { Button, Dialog, Field, Input, Textarea } from '../ui'

export const STATUS_LABELS: Record<SceneStatus, string> = { idea: 'Idea', beats: 'Beats', draft: 'Draft', revised: 'Revised' }

/** Icon for a scene's status; always shown with the word (title and label text), never colour alone. */
export function StatusIcon({ status, size = 14, className }: { status: SceneStatus; size?: number; className?: string }) {
  const props = { size, className: cn(status === 'revised' ? 'text-ok' : 'text-faint', className), 'aria-hidden': true }
  if (status === 'idea') return <CircleDashed {...props} />
  if (status === 'beats') return <Circle {...props} />
  if (status === 'draft') return <CircleDot {...props} />
  return <CircleCheck {...props} />
}

export const KIND_LABELS: Record<BibleKind, string> = { character: 'Character', place: 'Place', lore: 'Lore', other: 'Other' }

export function KindIcon({ kind, size = 14, className }: { kind: BibleKind; size?: number; className?: string }) {
  const props = { size, className: cn('text-faint', className), 'aria-hidden': true }
  if (kind === 'character') return <UserRound {...props} />
  if (kind === 'place') return <MapPin {...props} />
  if (kind === 'lore') return <ScrollText {...props} />
  return <StickyNote {...props} />
}

export function PanelSection({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="space-y-3 border-b border-border px-4 py-4 last:border-b-0">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[11px] font-semibold tracking-wide text-faint uppercase">{title}</h3>
        {action}
      </div>
      {children}
    </section>
  )
}

/** A dialog asking for a short name. */
export function NameDialog({
  open,
  onOpenChange,
  title,
  label,
  initial = '',
  confirm,
  extra,
  onSubmit
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  label: string
  initial?: string
  confirm: string
  /** A second field shown under the name (its value is kept by the caller). */
  extra?: ReactNode
  onSubmit: (value: string) => void
}) {
  const [value, setValue] = useState(initial)
  useEffect(() => {
    if (open) setValue(initial)
  }, [open, initial])
  const submit = (): void => {
    if (!value.trim()) return
    onSubmit(value.trim())
    onOpenChange(false)
  }
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!value.trim()} onClick={submit}>
            {confirm}
          </Button>
        </>
      }
    >
      <div className="space-y-3 p-5">
        <Field label={label}>
          <Input autoFocus value={value} onChange={(e) => setValue(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && submit()} />
        </Field>
        {extra && <Field label="Kind">{extra}</Field>}
      </div>
    </Dialog>
  )
}

/** A dialog that asks before something is deleted or discarded. */
export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  body,
  confirm,
  onConfirm,
  danger = true
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  body: ReactNode
  confirm: string
  onConfirm: () => void
  danger?: boolean
}) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant={danger ? 'danger' : 'primary'}
            onClick={() => {
              onOpenChange(false)
              onConfirm()
            }}
          >
            {confirm}
          </Button>
        </>
      }
    >
      <div className="space-y-2 p-5 text-[13px] text-body">{body}</div>
    </Dialog>
  )
}

/**
 * What a field commit may answer. 'conflict' (an outline field that changed on another screen meanwhile, design 10.2) keeps the
 * typed text in the field and shows Use mine / Discard mine; anything else, or nothing, is the old behaviour.
 */
export type DraftCommit = (v: string, began: string) => unknown

/** "This changed on another screen" with Use mine (sends again, based on the new value) and Discard mine. */
export function ConflictNotice({ onKeep, onDiscard }: { onKeep: () => void; onDiscard: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-2 text-xs text-warn-text">
      <span>This changed on another screen.</span>
      <Button size="sm" onClick={onKeep}>
        Use mine
      </Button>
      <Button size="sm" variant="ghost" onClick={onDiscard}>
        Discard mine
      </Button>
    </div>
  )
}

/**
 * A value edited as text and committed after a pause, on blur and on unmount, so nothing typed is lost
 * when the user clicks elsewhere. Outside changes show up when the field is not being typed in.
 * `commit(value, began)`: `began` is the value the field showed when editing began, for a compare-and-set commit.
 * When it answers 'conflict' the typed text stays in the field (and is not committed again, not even on blur) until
 * `keepMine` (sends again, based on the value shown now) or `discardMine`.
 */
export function useDraft(
  value: string,
  commit: DraftCommit,
  delay = 700
): { draft: string; setDraft: (v: string) => void; flush: () => void; conflict: boolean; keepMine: () => void; discardMine: () => void } {
  const [, bump] = useState(0)
  const core = useRef<DraftCore | null>(null)
  if (!core.current) core.current = new DraftCore(value, commit, () => bump((n) => n + 1))
  const c = core.current
  c.commit = commit
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const flush = (): void => {
    if (timer.current) clearTimeout(timer.current)
    timer.current = null
    void c.flush()
  }
  useEffect(() => {
    c.setValue(value)
  }, [value, c])
  useEffect(() => () => flush(), [])
  const setDraft = (v: string): void => {
    c.type(v)
    if (timer.current) clearTimeout(timer.current)
    timer.current = setTimeout(flush, delay)
  }
  return { draft: c.draft, setDraft, flush, conflict: c.conflict, keepMine: () => c.keepMine(), discardMine: () => c.discardMine() }
}

/**
 * For fields that commit at once (a choice, a list of checkboxes, a number): `send(mine, was)` gets the value the field
 * showed when the choice was made. On a conflict the screen already shows the other value; `notice` offers Use mine
 * (sends the choice again, based on the value shown now) and Discard mine.
 */
export function useChoiceCommit<T>(shown: T, send: (mine: T, was: T) => Promise<PatchResult>): { run: (mine: T) => Promise<void>; notice: ReactNode } {
  const latest = useRef({ shown, send })
  latest.current = { shown, send }
  const [mine, setMine] = useState<{ v: T } | null>(null)
  const run = async (v: T): Promise<void> => {
    const r = await latest.current.send(v, latest.current.shown)
    setMine(r === 'conflict' ? { v } : null)
  }
  const notice = mine ? <ConflictNotice onKeep={() => void run(mine.v)} onDiscard={() => setMine(null)} /> : null
  return { run, notice }
}

export function DraftInput({ value, onCommit, placeholder, className, id }: { value: string; onCommit: DraftCommit; placeholder?: string; className?: string; id?: string }) {
  const { draft, setDraft, flush, conflict, keepMine, discardMine } = useDraft(value, onCommit)
  return (
    <>
      <Input
        id={id}
        className={className}
        value={draft}
        placeholder={placeholder}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={flush}
        onKeyDown={(e) => e.key === 'Enter' && flush()}
      />
      {conflict && <ConflictNotice onKeep={keepMine} onDiscard={discardMine} />}
    </>
  )
}

export function DraftArea({ value, onCommit, placeholder, rows = 4, className }: { value: string; onCommit: DraftCommit; placeholder?: string; rows?: number; className?: string }) {
  const { draft, setDraft, flush, conflict, keepMine, discardMine } = useDraft(value, onCommit)
  return (
    <>
      <Textarea rows={rows} className={className} value={draft} placeholder={placeholder} onChange={(e) => setDraft(e.target.value)} onBlur={flush} />
      {conflict && <ConflictNotice onKeep={keepMine} onDiscard={discardMine} />}
    </>
  )
}

/** "Saved 10:15" style time of an ISO string, for the journal banner. */
export function timeLabel(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
}
