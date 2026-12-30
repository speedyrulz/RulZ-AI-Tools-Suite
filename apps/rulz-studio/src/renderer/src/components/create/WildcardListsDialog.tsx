import { Plus, Trash2 } from 'lucide-react'
import { useRef, useState, type MutableRefObject } from 'react'
import { WILDCARD_NAME_MAX, wildcardLinesProblem, wildcardNameProblem } from '@shared/wildcards'
import { usePresets } from '../../stores/presets'
import { useDiscard, useDiscardOnClose, useReportDirty } from '../DiscardChanges'
import { Button, ConfirmDialog, Dialog, Field, Input, Textarea } from '../ui'

/** The lines of a list as the text box shows them, and back: one entry per line. */
export const linesToText = (lines: string[]): string => lines.join('\n')
export const textToLines = (text: string): string[] => text.split(/\r?\n/)

/** The list of wildcard lists and the form of the one chosen. */
export function WildcardListsBody({ dirtyRef }: { dirtyRef?: MutableRefObject<boolean> } = {}) {
  const lists = usePresets((s) => s.lists)
  const saveList = usePresets((s) => s.saveList)
  const removeList = usePresets((s) => s.removeList)
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [text, setText] = useState('')
  const [problem, setProblem] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [saving, setSaving] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const saveInFlight = useRef(false)

  const kept = lists.find((l) => l.id === id)
  const dirty = name !== (kept?.name ?? '') || text !== (kept ? linesToText(kept.lines) : '')
  const { ask, question } = useDiscard()
  useReportDirty(dirty, dirtyRef)

  const choose = (listId: string): void => {
    const found = lists.find((l) => l.id === listId)
    setId(found?.id ?? '')
    setName(found?.name ?? '')
    setText(found ? linesToText(found.lines) : '')
    setProblem(null)
  }

  const onSave = async (): Promise<void> => {
    if (saveInFlight.current) return
    const trimmed = name.trim()
    const taken = usePresets.getState().lists.some((l) => l.id !== id && l.name.toLowerCase() === trimmed.toLowerCase())
    const why = wildcardNameProblem(trimmed) ?? (taken ? `There is already a list named "${trimmed}". Choose another name.` : null) ?? wildcardLinesProblem(textToLines(text))
    setProblem(why)
    if (why) return
    saveInFlight.current = true
    setSaving(true)
    try {
      const saved = await saveList({ ...(id ? { id } : {}), name: trimmed, lines: textToLines(text) })
      if (saved) {
        setId(saved.id)
        setName(saved.name)
        setText(linesToText(saved.lines))
      }
    } finally {
      saveInFlight.current = false
      setSaving(false)
    }
  }

  const shownName = name.trim()
  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">
        A list holds one entry per line. Write __name__ in a prompt, with the list's name between two underscores on each side, and RulZ Render picks one
        line for each picture. Lines cannot hold braces or another __name__.
      </p>
      <div className="grid gap-5 md:grid-cols-[220px_1fr]">
        <div className="space-y-2">
          <Button autoFocus size="sm" className="w-full" onClick={() => ask(dirty, () => choose(''))}>
            <Plus size={14} />
            New list
          </Button>
          <ul className="space-y-1" aria-label="Wildcard lists">
            {lists.map((l) => (
              <li key={l.id}>
                <button
                  type="button"
                  aria-current={l.id === id ? 'true' : undefined}
                  onClick={() => ask(dirty, () => choose(l.id))}
                  className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] ${l.id === id ? 'bg-panel-2 shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'hover:bg-hover'}`}
                >
                  <span className="min-w-0 truncate">{l.name}</span>
                  <span className="shrink-0 text-xs text-faint tabular-nums">{l.lines.length}</span>
                </button>
              </li>
            ))}
            {lists.length === 0 && <li className="px-2 text-xs text-faint">No lists yet.</li>}
          </ul>
        </div>
        <div className="space-y-4">
          <Field label="Name" hint={shownName ? `Use it in a prompt as __${shownName}__` : 'Letters, digits, spaces, - and _. At most 40 characters.'}>
            <Input aria-label="List name" maxLength={WILDCARD_NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Entries" hint="One entry per line. Empty lines are left out.">
            <Textarea aria-label="List entries" rows={12} value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
          {problem && (
            <p role="alert" className="text-xs text-danger-text">
              {problem}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={saving} onClick={() => void onSave()}>
              {id ? 'Save changes' : 'Save as a new list'}
            </Button>
            {id && (
              <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
                <Trash2 size={14} />
                Remove this list
              </Button>
            )}
          </div>
        </div>
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Remove this list"
        confirmLabel="Remove"
        danger
        onConfirm={async () => {
          if (await removeList(id)) choose('')
        }}
      >
        {name} is taken off the list. A prompt that writes __{name.trim()}__ then says there is no such list, until you add it again.
      </ConfirmDialog>
      {question}
    </div>
  )
}

/** Add, edit and remove the wildcard lists. */
export function WildcardListsDialog() {
  const open = usePresets((s) => s.listsOpen)
  const setOpen = usePresets((s) => s.setListsOpen)
  const { dirty, close, question } = useDiscardOnClose(() => setOpen(false))
  return (
    <Dialog open={open} onOpenChange={(o) => !o && close()} title="Wildcard lists" size="xl" footer={<Button onClick={close}>Close</Button>}>
      <WildcardListsBody dirtyRef={dirty} />
      {question}
    </Dialog>
  )
}
