import type { LoraInfo } from '@shared/types'
import { AlertTriangle, Pencil, Plus, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  enabledTriggers,
  familyLabel,
  loraNote,
  parseWords,
  type LoraEntry
} from '../../lib/create'
import { splitFile } from '../../lib/format'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { LoraPicker } from '../LoraPicker'
import { RescanButton } from '../RescanButton'
import { Badge, Button, Card, Chip, IconButton, Input, NumberInput } from '../ui'
import { useRecipe } from './useRecipe'

/** A key handler that runs `cancel` on Escape (to cancel an edit or close a small panel). */
export function onEscape(cancel: () => void): (e: { key: string }) => void {
  return (e) => {
    if (e.key === 'Escape') cancel()
  }
}

function LoraRow({ entry, info, family, onRemoved }: { entry: LoraEntry; info: LoraInfo | undefined; family: string; onRemoved: () => void }) {
  const setStrength = useCreate((s) => s.setStrength)
  const remove = useCreate((s) => s.removeLora)
  const toggle = useCreate((s) => s.toggleTrigger)
  const setWords = useCreate((s) => s.setLoraTriggers)
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState('')
  const pencil = useRef<HTMLButtonElement>(null)
  const wasEditing = useRef(false)
  // The pencil is not there while editing: once it is back, it takes over the focus of the box that went away.
  useEffect(() => {
    if (wasEditing.current && !editing) pencil.current?.focus()
    wasEditing.current = editing
  }, [editing])
  const { dir, name } = splitFile(entry.file)
  const note = loraNote(info, family)
  const on = new Set(enabledTriggers(entry).map((w) => w.toLowerCase()))

  return (
    <li className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-[13px] font-medium" title={entry.file}>
            <span className="text-faint">{dir}</span>
            {name}
          </div>
          <div className="mt-1 flex flex-wrap gap-1.5">
            {info?.adapter === 'rulz-combined' && <Badge tone="accent">Combined</Badge>}
            {note?.kind === 'mismatch' && (
              <Badge tone="warn">
                <AlertTriangle size={12} />
                Trained for {familyLabel(note.family)}
              </Badge>
            )}
            {note?.kind === 'unknown' && <span className="text-xs text-faint">family unknown</span>}
          </div>
        </div>
        <IconButton
          label="Remove LoRA"
          className="size-8"
          onClick={() => {
            remove(entry.file)
            onRemoved()
          }}
        >
          <X size={16} />
        </IconButton>
      </div>
      <div className="flex items-center gap-3">
        <input
          type="range"
          aria-label={`Strength of ${name}`}
          className="min-w-0 flex-1"
          min={STRENGTH_MIN}
          max={STRENGTH_MAX}
          step={STRENGTH_STEP}
          value={entry.strength}
          onChange={(e) => setStrength(entry.file, Number(e.target.value))}
        />
        <NumberInput
          ariaLabel={`Strength number of ${name}`}
          className="w-20"
          value={entry.strength}
          min={STRENGTH_MIN}
          max={STRENGTH_MAX}
          step={STRENGTH_STEP}
          onCommit={(v) => setStrength(entry.file, v)}
        />
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        {entry.candidates.map((w) => (
          <Chip key={w} active={on.has(w.toLowerCase())} onClick={() => toggle(entry.file, w)} title="Click to switch off or on">
            {w}
          </Chip>
        ))}
        {entry.candidates.length === 0 && !editing && <span className="text-xs text-faint">No trigger words</span>}
        {!editing && (
          <IconButton
            ref={pencil}
            label="Edit trigger words"
            className="size-7"
            onClick={() => {
              setText(entry.candidates.join(', '))
              setEditing(true)
            }}
          >
            <Pencil size={14} />
          </IconButton>
        )}
      </div>
      {editing && (
        <div className="flex gap-2">
          <Input
            aria-label="Trigger words, separated by commas"
            placeholder="word one, word two"
            value={text}
            autoFocus
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                // The pencil has the focus next, and this Enter must not press it.
                e.preventDefault()
                setEditing(false)
                void setWords(entry.file, parseWords(text))
              } else onEscape(() => setEditing(false))(e)
            }}
          />
          <Button
            size="sm"
            onClick={() => {
              setEditing(false)
              void setWords(entry.file, parseWords(text))
            }}
          >
            Save
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
            Cancel
          </Button>
        </div>
      )}
    </li>
  )
}

export function LoraStack() {
  const cur = useRecipe()
  const stack = useCreate((s) => s.loras)
  const catalog = useCatalog((s) => s.loras)
  const add = useCreate((s) => s.addLora)
  const [adding, setAdding] = useState(false)
  const addButton = useRef<HTMLButtonElement>(null)
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  const closePicker = (): void => {
    setAdding(false)
    // The focus was in the picker, which goes away.
    addButton.current?.focus()
  }
  return (
    <Card
      title="LoRAs"
      actions={
        <div className="flex items-center gap-1">
          <RescanButton onRescanned={() => useCreate.getState().scheduleCheck()} />
          <Button ref={addButton} size="sm" onClick={() => setAdding((a) => !a)} aria-expanded={adding}>
            <Plus size={14} />
            Add LoRA
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {adding && <LoraPicker loras={catalog} taken={stack.map((l) => l.file)} onPick={add} onClose={closePicker} />}
        {stack.length === 0 ? (
          <p className="text-[13px] text-muted">No LoRAs. Add one to apply it to every picture of this batch.</p>
        ) : (
          <ul className="space-y-2">
            {stack.map((e) => (
              <LoraRow key={e.file} onRemoved={() => addButton.current?.focus()} entry={e} info={infoByFile.get(e.file)} family={cur?.recipe.family ?? ''} />
            ))}
          </ul>
        )}
      </div>
    </Card>
  )
}
