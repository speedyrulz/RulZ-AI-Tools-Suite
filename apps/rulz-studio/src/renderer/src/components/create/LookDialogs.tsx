import { Copy, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState, type MutableRefObject } from 'react'
import { LOOK_NAME_MAX, LOOK_TEXT_MAX, lookNameProblem, type Look } from '@shared/looks'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { usePresets } from '../../stores/presets'
import { useDiscard, useDiscardOnClose, useReportDirty } from '../DiscardChanges'
import { Button, ConfirmDialog, Dialog, Field, Input, Textarea } from '../ui'

const BEFORE_HINT = 'Put in front of whatever prompt is on the page, with a comma between. Leave empty for nothing.'
const AFTER_HINT = 'Put after the prompt, with a comma between. Leave empty for nothing.'

/** A name no other look has (ignoring case), as the sentence to show; null when it is free. */
export function nameTaken(name: string, looks: Look[], ownId?: string): string | null {
  const wanted = name.trim().toLowerCase()
  return looks.some((l) => l.id !== ownId && l.name.toLowerCase() === wanted) ? `There is already a look named "${name.trim()}". Choose another name.` : null
}

/** The form of the Save look window: a name, and the text to put before and after the prompt (the page's own to start with). */
export function SaveLookBody({ onDone, onCancel = onDone, dirtyRef }: { onDone: () => void; onCancel?: () => void; dirtyRef?: MutableRefObject<boolean> }) {
  const looks = usePresets((s) => s.looks)
  const saveLookAs = useCreate((s) => s.saveLookAs)
  const [name, setName] = useState('')
  const [start] = useState(() => ({ before: useCreate.getState().before, after: useCreate.getState().after }))
  const [before, setBefore] = useState(start.before)
  const [after, setAfter] = useState(start.after)
  // the two texts start as the page has them: only what was typed here would be lost
  useReportDirty(name !== '' || before !== start.before || after !== start.after, dirtyRef)
  const [problem, setProblem] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const inFlight = useRef(false)

  const onSave = async (): Promise<void> => {
    if (inFlight.current) return
    const why = lookNameProblem(name) ?? nameTaken(name, looks)
    setProblem(why)
    if (why) return
    inFlight.current = true
    setSaving(true)
    try {
      if (await saveLookAs(name.trim(), before, after)) onDone()
    } finally {
      inFlight.current = false
      setSaving(false)
    }
  }

  return (
    <form
      className="space-y-4"
      onSubmit={(e) => {
        e.preventDefault()
        void onSave()
      }}
    >
      <p className="text-xs text-muted">
        A look keeps the model, its variant and files, the settings you see (size and negative prompt too) and the LoRAs with their strengths and
        trigger words. The prompt, the seed and the number of pictures are not part of it.
      </p>
      <Field label="Name">
        <Input autoFocus aria-label="Look name" maxLength={LOOK_NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
      </Field>
      <Field label="Text before the prompt" hint={BEFORE_HINT}>
        <Textarea aria-label="Text before the prompt" rows={2} maxLength={LOOK_TEXT_MAX} value={before} onChange={(e) => setBefore(e.target.value)} />
      </Field>
      <Field label="Text after the prompt" hint={AFTER_HINT}>
        <Textarea aria-label="Text after the prompt" rows={2} maxLength={LOOK_TEXT_MAX} value={after} onChange={(e) => setAfter(e.target.value)} />
      </Field>
      {problem && (
        <p role="alert" className="text-xs text-danger-text">
          {problem}
        </p>
      )}
      <div className="flex flex-wrap justify-end gap-2">
        <Button onClick={onCancel}>Cancel</Button>
        <Button type="submit" disabled={saving}>
          Save look
        </Button>
      </div>
    </form>
  )
}

/** The list of looks and the form of the one chosen: rename, the text around the prompt, duplicate, remove. */
export function ManageLooksBody({ dirtyRef }: { dirtyRef?: MutableRefObject<boolean> } = {}) {
  const looks = usePresets((s) => s.looks)
  const recipes = useCatalog((s) => s.recipes)
  const saveLook = usePresets((s) => s.saveLook)
  const removeLook = usePresets((s) => s.removeLook)
  const duplicateLook = usePresets((s) => s.duplicateLook)
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [before, setBefore] = useState('')
  const [after, setAfter] = useState('')
  const [problem, setProblem] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)
  const inFlight = useRef(false)
  const chosen = looks.find((l) => l.id === id)
  // the window opens on the first look, not on the close button
  const list = useRef<HTMLUListElement>(null)
  useEffect(() => list.current?.querySelectorAll('button')[0]?.focus(), [])

  const dirty = !!chosen && (name !== chosen.name || before !== chosen.before || after !== chosen.after)
  const { ask, question } = useDiscard()
  useReportDirty(dirty, dirtyRef)

  const choose = (lookId: string): void => {
    // Read now: a copy just made is not in the list of this render.
    const found = usePresets.getState().looks.find((l) => l.id === lookId)
    setId(found?.id ?? '')
    setName(found?.name ?? '')
    setBefore(found?.before ?? '')
    setAfter(found?.after ?? '')
    setProblem(null)
  }

  /** One request at a time: a second click while one runs does nothing. */
  const once = async (fn: () => Promise<void>): Promise<void> => {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    try {
      await fn()
    } finally {
      inFlight.current = false
      setBusy(false)
    }
  }

  const onSave = (): Promise<void> =>
    once(async () => {
      if (!chosen) return
      const why = lookNameProblem(name) ?? nameTaken(name, usePresets.getState().looks, chosen.id)
      setProblem(why)
      if (why) return
      const saved = await saveLook({ id: chosen.id, name: name.trim(), settings: chosen.settings, before, after })
      if (saved) {
        setName(saved.name)
        setBefore(saved.before)
        setAfter(saved.after)
      }
    })

  const onDuplicate = (): Promise<void> =>
    once(async () => {
      if (!chosen) return
      const copy = await duplicateLook(chosen.id)
      if (copy) choose(copy.id)
    })

  const label = (look: Look): string => {
    const recipe = recipes.find((r) => r.id === look.settings.recipeId)
    return recipe ? recipe.label : `${look.settings.recipeId} (not installed)`
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-5 md:grid-cols-[260px_1fr]">
        <ul ref={list} className="space-y-1" aria-label="Looks">
          {looks.map((l) => (
            <li key={l.id}>
              <button
                type="button"
                aria-current={l.id === id ? 'true' : undefined}
                onClick={() => ask(dirty, () => choose(l.id))}
                className={`flex w-full flex-col rounded-md px-2 py-1.5 text-left text-[13px] ${l.id === id ? 'bg-panel-2 shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'hover:bg-hover'}`}
              >
                <span className="min-w-0 truncate">{l.name}</span>
                <span className="text-xs text-faint">
                  {label(l)}, {l.settings.loras.length} {l.settings.loras.length === 1 ? 'LoRA' : 'LoRAs'}
                </span>
              </button>
            </li>
          ))}
          {looks.length === 0 && <li className="px-2 text-xs text-faint">No looks yet.</li>}
        </ul>
        {chosen ? (
          <div className="space-y-4">
            <Field label="Name">
              <Input aria-label="Look name" maxLength={LOOK_NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
            </Field>
            <Field label="Text before the prompt" hint={BEFORE_HINT}>
              <Textarea aria-label="Text before the prompt" rows={2} maxLength={LOOK_TEXT_MAX} value={before} onChange={(e) => setBefore(e.target.value)} />
            </Field>
            <Field label="Text after the prompt" hint={AFTER_HINT}>
              <Textarea aria-label="Text after the prompt" rows={2} maxLength={LOOK_TEXT_MAX} value={after} onChange={(e) => setAfter(e.target.value)} />
            </Field>
            {problem && (
              <p role="alert" className="text-xs text-danger-text">
                {problem}
              </p>
            )}
            <div className="flex flex-wrap gap-2">
              <Button size="sm" disabled={busy} onClick={() => void onSave()}>
                Save changes
              </Button>
              <Button size="sm" disabled={busy} onClick={() => ask(dirty, () => void onDuplicate())}>
                <Copy size={14} />
                Duplicate
              </Button>
              <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
                <Trash2 size={14} />
                Remove this look
              </Button>
            </div>
          </div>
        ) : (
          <p className="text-[13px] text-muted">Choose a look to rename it, change the text around the prompt, copy it or remove it.</p>
        )}
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Remove this look"
        confirmLabel="Remove"
        danger
        onConfirm={async () => {
          if (await removeLook(id)) choose('')
        }}
      >
        {name} is taken off the list. The page and the pictures made with it stay as they are.
      </ConfirmDialog>
      {question}
    </div>
  )
}

/** The Save look and Manage looks windows. */
export function LookDialogs() {
  const saveOpen = usePresets((s) => s.saveOpen)
  const setSaveOpen = usePresets((s) => s.setSaveOpen)
  const manageOpen = usePresets((s) => s.manageOpen)
  const setManageOpen = usePresets((s) => s.setManageOpen)
  const { dirty, close, question } = useDiscardOnClose(() => setManageOpen(false))
  const save = useDiscardOnClose(() => setSaveOpen(false))
  return (
    <>
      <Dialog open={saveOpen} onOpenChange={(o) => !o && save.close()} title="Save look">
        <SaveLookBody onDone={() => setSaveOpen(false)} onCancel={save.close} dirtyRef={save.dirty} />
        {save.question}
      </Dialog>
      <Dialog open={manageOpen} onOpenChange={(o) => !o && close()} title="Looks" size="xl" footer={<Button onClick={close}>Close</Button>}>
        <ManageLooksBody dirtyRef={dirty} />
        {question}
      </Dialog>
    </>
  )
}

