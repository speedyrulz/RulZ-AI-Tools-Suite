import { BookmarkPlus, Pencil, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { cn } from '../lib/format'
import { quickPromptLabel, type QuickPrompt } from '../lib/quickPrompts'
import { useQuickPrompts } from '../stores/quickPrompts'
import { Button, Sheet, Textarea } from './ui'
import { useLongPress } from './useLongPress'

/**
 * One row above the message box: save what is typed as a quick prompt, and tap a saved one to put its text in the box
 * (nothing is sent). Press and hold a chip, or turn on the pencil, to edit or delete it.
 */
export function QuickPrompts({ text, onPick }: { text: string; onPick: (prompt: string) => void }) {
  const items = useQuickPrompts((s) => s.items)
  const add = useQuickPrompts((s) => s.add)
  const [editing, setEditing] = useState<QuickPrompt | null>(null)
  const [editMode, setEditMode] = useState(false)
  useEffect(() => {
    void useQuickPrompts.getState().load()
  }, [])
  useEffect(() => {
    if (!items.length) setEditMode(false)
  }, [items.length])

  const save = (): void => {
    const why = add(text)
    if (why) toast.error(why)
    else toast.success('Saved as a quick prompt.')
  }

  return (
    <div className="-mx-3 mb-2 flex h-8 items-center gap-1.5 overflow-x-auto px-3 [scrollbar-width:none]" role="toolbar" aria-label="Quick prompts">
      <button
        type="button"
        aria-label="Save as quick prompt"
        title="Save what you typed as a quick prompt"
        disabled={!text.trim()}
        onClick={save}
        className="inline-flex h-8 shrink-0 items-center gap-1 rounded-full border border-border bg-panel-2 px-2.5 text-[13px] text-muted active:bg-hover disabled:pointer-events-none disabled:opacity-45"
      >
        <BookmarkPlus size={14} /> Save
      </button>
      {items.map((p) => (
        <Chip key={p.id} prompt={p} editMode={editMode} onPick={() => onPick(p.text)} onEdit={() => setEditing(p)} />
      ))}
      {items.length > 0 && (
        <button
          type="button"
          aria-label={editMode ? 'Done editing quick prompts' : 'Edit quick prompts'}
          aria-pressed={editMode}
          title={editMode ? 'Done editing' : 'Edit quick prompts'}
          onClick={() => setEditMode(!editMode)}
          className={cn('inline-flex size-8 shrink-0 items-center justify-center rounded-full text-muted active:bg-hover', editMode && 'bg-hover text-text')}
        >
          <Pencil size={14} />
        </button>
      )}
      {editing && <EditSheet prompt={editing} onClose={() => setEditing(null)} />}
    </div>
  )
}

function Chip({ prompt, editMode, onPick, onEdit }: { prompt: QuickPrompt; editMode: boolean; onPick: () => void; onEdit: () => void }) {
  const press = useLongPress(onEdit)
  return (
    <button
      type="button"
      data-quick-chip
      title={prompt.text}
      onClick={editMode ? onEdit : onPick}
      className={cn(
        'inline-flex h-8 max-w-[70%] shrink-0 items-center gap-1 rounded-full border px-3 text-[13px] select-none [-webkit-touch-callout:none] active:bg-hover',
        editMode ? 'border-accent/60 bg-accent-soft/50 text-text' : 'border-border bg-panel text-text'
      )}
      {...press}
    >
      {editMode && <Pencil size={12} className="shrink-0 text-accent" aria-hidden />}
      <span className="truncate">{quickPromptLabel(prompt.text)}</span>
    </button>
  )
}

function EditSheet({ prompt, onClose }: { prompt: QuickPrompt; onClose: () => void }) {
  const edit = useQuickPrompts((s) => s.edit)
  const remove = useQuickPrompts((s) => s.remove)
  const [text, setText] = useState(prompt.text)
  const [leaving, setLeaving] = useState(false)
  const changed = text.trim() !== prompt.text
  const leave = (): void => (changed ? setLeaving(true) : onClose())
  const drop = (): void => {
    const index = useQuickPrompts.getState().items.findIndex((p) => p.id === prompt.id)
    remove(prompt.id)
    onClose()
    if (index < 0) return
    // The deleted chip had the focus: the one that moves into its place takes it, once the sheet is gone.
    setTimeout(() => {
      const chips = document.querySelectorAll<HTMLElement>('[data-quick-chip]')
      ;(chips[index] ?? chips[chips.length - 1])?.focus()
    }, 0)
    toast('Quick prompt deleted.', {
      duration: 10_000,
      action: {
        label: 'Undo',
        onClick: (e) => {
          const why = useQuickPrompts.getState().restore(prompt, index)
          if (!why) return
          // The message stays, so Undo can be pressed again once there is room.
          e.preventDefault()
          toast.error(why)
        }
      }
    })
  }

  if (leaving) {
    return (
      <Sheet
        open
        onOpenChange={(o) => !o && setLeaving(false)}
        title="Discard your changes?"
        footer={
          <>
            <Button key="keep" autoFocus onClick={() => setLeaving(false)}>
              Keep editing
            </Button>
            <Button variant="danger" onClick={onClose}>
              Discard
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">The change to this quick prompt is not saved.</p>
      </Sheet>
    )
  }

  return (
    <Sheet
      open
      onOpenChange={(o) => !o && leave()}
      title="Quick prompt"
      description="Tap it above to put its text in the message box. It is not sent."
      footer={
        <>
          <Button variant="danger" className="mr-auto" onClick={drop}>
            <Trash2 size={15} /> Delete
          </Button>
          <Button onClick={leave}>Cancel</Button>
          <Button
            variant="primary"
            disabled={!text.trim() || text.trim() === prompt.text}
            onClick={() => {
              const why = edit(prompt.id, text)
              if (why) toast.error(why)
              else onClose()
            }}
          >
            Save
          </Button>
        </>
      }
    >
      <div className="px-4 pb-4">
        <Textarea value={text} rows={Math.min(10, Math.max(4, text.split('\n').length))} autoFocus onChange={(e) => setText(e.target.value)} aria-label="Quick prompt text" />
      </div>
    </Sheet>
  )
}
