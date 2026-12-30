// Prompt library (0.72.0): the "/" menu above the chat box, the form for a prompt's fields, and the library dialog where
// prompts are written, imported and exported.
import { BookMarked, Download, Plus, Trash2, Upload } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { builtinValues, fillPrompt, promptFields, type PromptField, type SavedPrompt } from '@shared/prompts'
import { errorMessage, invoke } from '../../lib/api'
import { cn } from '../../lib/format'
import { usePrompts } from '../../stores/prompts'
import { ConfirmDialog } from '../remote/ConfirmDialog'
import { Button, Dialog, Field, Input, Textarea } from '../ui'

/** The list shown while the chat box holds "/something". */
export function SlashMenu({ items, active, onPick, onHover }: { items: SavedPrompt[]; active: number; onPick: (p: SavedPrompt) => void; onHover: (i: number) => void }) {
  const openLibrary = usePrompts((s) => s.openLibrary)
  return (
    <div role="listbox" aria-label="Saved prompts" className="mb-2 overflow-hidden rounded-xl border border-border bg-panel shadow-[0_12px_40px_-12px_var(--shadow)]">
      {items.length === 0 ? (
        <div className="flex items-center justify-between gap-2 px-3 py-2 text-xs text-muted">
          <span>No saved prompt matches.</span>
          <button className="text-accent-text hover:underline" onMouseDown={(e) => (e.preventDefault(), openLibrary())}>
            Open the prompt library
          </button>
        </div>
      ) : (
        items.map((p, i) => (
          <div
            key={p.id}
            role="option"
            aria-selected={i === active}
            onMouseEnter={() => onHover(i)}
            // mousedown, so the chat box keeps the focus.
            onMouseDown={(e) => {
              e.preventDefault()
              onPick(p)
            }}
            className={cn('cursor-default px-3 py-1.5 text-[13px]', i === active ? 'bg-accent-soft/60' : 'hover:bg-hover/60')}
          >
            <div className="truncate font-medium">/{p.title}</div>
            <div className="truncate text-[11px] text-faint">{p.text.replace(/\s+/g, ' ')}</div>
          </div>
        ))
      )}
      <div className="border-t border-border px-3 py-1 text-[11px] text-faint">↑ ↓ to choose · Enter or Tab to use · Esc to close</div>
    </div>
  )
}

/** Fills the built-in fields; the user's fields keep their defaults until the form sets them. */
export async function builtins(): Promise<Record<string, string>> {
  const clip = await navigator.clipboard.readText().catch(() => '')
  return builtinValues(new Date(), clip)
}

/** The form for a prompt's own fields; `onDone` gets the finished text. */
export function FillDialog({ prompt, onDone, onCancel }: { prompt: SavedPrompt | null; onDone: (text: string) => void; onCancel: () => void }) {
  const fields = useMemo<PromptField[]>(() => (prompt ? promptFields(prompt.text).filter((f) => !f.builtin) : []), [prompt])
  const [values, setValues] = useState<Record<string, string>>({})
  useEffect(() => setValues(Object.fromEntries(fields.map((f) => [f.name, f.default]))), [fields])
  const finish = async (): Promise<void> => {
    if (!prompt) return
    onDone(fillPrompt(prompt.text, { ...(await builtins()), ...values }))
  }
  return (
    <Dialog
      open={!!prompt}
      onOpenChange={(o) => !o && onCancel()}
      title={prompt ? `/${prompt.title}` : ''}
      description="Fill in the fields. The text goes into the chat box, where you can still change it before sending."
      footer={
        <>
          <Button variant="ghost" onClick={onCancel}>
            Cancel
          </Button>
          <Button variant="primary" onClick={() => void finish()}>
            Insert
          </Button>
        </>
      }
    >
      <form
        className="space-y-3"
        onSubmit={(e) => {
          e.preventDefault()
          void finish()
        }}
      >
        {fields.map((f, i) => (
          <Field key={f.name} label={f.name}>
            <Textarea
              autoFocus={i === 0}
              rows={2}
              value={values[f.name] ?? ''}
              onChange={(e) => setValues((v) => ({ ...v, [f.name]: e.target.value }))}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                  e.preventDefault()
                  void finish()
                }
              }}
            />
          </Field>
        ))}
        <p className="text-[11px] text-faint">Ctrl+Enter inserts.</p>
      </form>
    </Dialog>
  )
}

/** The library: a list on the left, the chosen prompt on the right. */
export function PromptLibraryDialog() {
  const { open, draft } = usePrompts((s) => s.library)
  const list = usePrompts((s) => s.list)
  const close = usePrompts((s) => s.closeLibrary)
  const save = usePrompts((s) => s.save)
  const remove = usePrompts((s) => s.remove)
  const [selected, setSelected] = useState<string | null>(null)
  const [title, setTitle] = useState('')
  const [text, setText] = useState('')
  const [dirty, setDirty] = useState(false)
  /** What goes on once you agree to drop the changed text. */
  const [leaving, setLeaving] = useState<(() => void) | null>(null)
  const [deleting, setDeleting] = useState<{ id: string; title: string } | null>(null)
  const titleRef = useRef<HTMLInputElement>(null)

  const pick = (p: SavedPrompt | null, newText = ''): void => {
    setSelected(p?.id ?? null)
    setTitle(p?.title ?? '')
    setText(p?.text ?? newText)
    setDirty(false)
    if (!p) setTimeout(() => titleRef.current?.focus(), 0)
  }
  useEffect(() => {
    if (!open) return
    if (draft !== null) pick(null, draft)
    else pick(list[0] ?? null)
    // Only when the dialog opens.
  }, [open])

  const leave = (go: () => void): void => (dirty ? setLeaving(() => go) : go())

  const fields = promptFields(text)
  const doSave = async (): Promise<void> => {
    const saved = await save({ id: selected ?? '', title, text })
    if (saved) {
      pick(saved)
      toast.success('Prompt saved.')
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => !o && leave(close)}
      className="w-[min(880px,calc(100vw-32px))]"
      title={
        <span className="flex items-center gap-2">
          <BookMarked size={16} /> Prompt library
        </span>
      }
      description="Type / in the chat box to use a prompt. Write fields as {{name}} or {{name|default}}; {{date}}, {{time}} and {{clipboard}} fill themselves."
      footer={
        <>
          <Button
            variant="ghost"
            onClick={async () => {
              try {
                const r = await invoke('prompts:import')
                if (!r) return
                usePrompts.setState({ list: r.list })
                toast.success(`${r.added} prompt${r.added === 1 ? '' : 's'} added${r.skipped ? `, ${r.skipped} already there or over the limit` : ''}.`)
              } catch (e) {
                toast.error(`Could not import: ${errorMessage(e)}`)
              }
            }}
          >
            <Upload size={14} /> Import
          </Button>
          <Button
            variant="ghost"
            disabled={!list.length}
            onClick={async () => {
              try {
                const r = await invoke('prompts:export')
                if (r) toast.success(`${r.count} prompt${r.count === 1 ? '' : 's'} exported.`)
              } catch (e) {
                toast.error(`Could not export: ${errorMessage(e)}`)
              }
            }}
          >
            <Download size={14} /> Export
          </Button>
          <div className="flex-1" />
          <Button variant="ghost" onClick={() => leave(close)}>
            Close
          </Button>
        </>
      }
    >
      <div className="flex h-[52vh] min-h-72 gap-4 p-5">
        <div className="flex w-56 shrink-0 flex-col gap-2">
          <Button size="sm" onClick={() => leave(() => pick(null))}>
            <Plus size={13} /> New prompt
          </Button>
          <div className="min-h-0 flex-1 overflow-y-auto rounded-md border border-border">
            {list.length === 0 && <div className="p-3 text-xs text-muted">No prompts yet.</div>}
            {list.map((p) => (
              <button
                key={p.id}
                onClick={() => leave(() => pick(p))}
                aria-current={selected === p.id ? 'true' : undefined}
                className={cn('block w-full truncate px-3 py-1.5 text-left text-[13px]', selected === p.id ? 'bg-accent-soft/60' : 'hover:bg-hover/60')}
              >
                {p.title}
              </button>
            ))}
          </div>
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <Field label="Title (the / command)">
            <Input ref={titleRef} value={title} maxLength={80} placeholder="Summarize" onChange={(e) => (setTitle(e.target.value), setDirty(true))} />
          </Field>
          <label className="flex min-h-0 flex-1 flex-col gap-1 text-xs text-muted">
            Text
            <Textarea
              className="min-h-0 flex-1 resize-none font-mono text-[12.5px]"
              value={text}
              placeholder={'Summarize this in {{length|five}} bullet points for {{audience}}:\n\n{{clipboard}}'}
              onChange={(e) => (setText(e.target.value), setDirty(true))}
            />
          </label>
          <div className="flex items-center gap-2">
            <span className="min-w-0 flex-1 truncate text-[11px] text-faint">
              {fields.length ? `Fields: ${fields.map((f) => (f.builtin ? `${f.name} (fills itself)` : f.default ? `${f.name} = ${f.default}` : f.name)).join(', ')}` : 'No fields'}
            </span>
            {selected && (
              <Button size="sm" variant="ghost" onClick={() => setDeleting({ id: selected, title: list.find((p) => p.id === selected)?.title ?? title })}>
                <Trash2 size={13} /> Delete
              </Button>
            )}
            <Button size="sm" variant="primary" disabled={!title.trim() || !text.trim() || (!dirty && !!selected)} onClick={() => void doSave()}>
              {selected ? 'Save changes' : 'Save prompt'}
            </Button>
          </div>
        </div>
      </div>
      <ConfirmDialog
        open={!!leaving}
        title="Discard your changes?"
        lines={['The text you changed is not saved. If you go on, it is lost.']}
        confirmLabel="Discard"
        variant="danger"
        onCancel={() => setLeaving(null)}
        onConfirm={() => {
          setLeaving(null)
          leaving?.()
        }}
      />
      <ConfirmDialog
        open={!!deleting}
        title="Delete this prompt?"
        lines={[`“${deleting?.title}” is deleted for good.`]}
        confirmLabel="Delete"
        variant="danger"
        onCancel={() => setDeleting(null)}
        onConfirm={async () => {
          if (!deleting) return
          setDeleting(null)
          await remove(deleting.id)
          // Still there: it could not be deleted, and the text on the right stays.
          const left = usePrompts.getState().list
          if (!left.some((p) => p.id === deleting.id)) pick(left[0] ?? null)
        }}
      />
    </Dialog>
  )
}
