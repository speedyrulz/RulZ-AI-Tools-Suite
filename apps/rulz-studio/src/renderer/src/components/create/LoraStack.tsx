import type { LoraInfo } from '@shared/types'
import { AlertTriangle, Pencil, Plus, Search, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import {
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  enabledTriggers,
  familyLabel,
  filterLoras,
  loraNote,
  parseWords,
  type LoraEntry
} from '../../lib/create'
import { splitFile } from '../../lib/format'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { Badge, Button, Card, Chip, IconButton, Input, NumberInput } from '../ui'
import { useRecipe } from './useRecipe'

/** A key handler that runs `cancel` on Escape (to cancel an edit or close a small panel). */
export function onEscape(cancel: () => void): (e: { key: string }) => void {
  return (e) => {
    if (e.key === 'Escape') cancel()
  }
}

function LoraRow({ entry, info, family }: { entry: LoraEntry; info: LoraInfo | undefined; family: string }) {
  const setStrength = useCreate((s) => s.setStrength)
  const remove = useCreate((s) => s.removeLora)
  const toggle = useCreate((s) => s.toggleTrigger)
  const setWords = useCreate((s) => s.setLoraTriggers)
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState('')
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
        <IconButton label="Remove LoRA" className="size-8" onClick={() => remove(entry.file)}>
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

function AddPanel({ onDone }: { onDone: () => void }) {
  const loras = useCatalog((s) => s.loras)
  const stack = useCreate((s) => s.loras)
  const add = useCreate((s) => s.addLora)
  const [search, setSearch] = useState('')
  const list = useMemo(
    () => filterLoras(loras, search, stack.map((l) => l.file)),
    [loras, search, stack]
  )
  return (
    <div className="space-y-2 rounded-lg border border-border bg-sunken p-2" onKeyDown={onEscape(onDone)}>
      <div className="relative">
        <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
        <Input
          aria-label="Search LoRAs"
          placeholder="Search LoRAs"
          className="pl-9"
          value={search}
          autoFocus
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      <ul className="max-h-56 space-y-0.5 overflow-y-auto">
        {list.slice(0, 80).map((l) => {
          const { dir, name } = splitFile(l.file)
          return (
            <li key={l.file}>
              <button
                className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] hover:bg-hover"
                onClick={() => {
                  add(l)
                  onDone()
                }}
              >
                <span className="min-w-0 truncate">
                  <span className="text-faint">{dir}</span>
                  {name}
                </span>
                <span className="shrink-0 text-xs text-faint">{l.family ? familyLabel(l.family) : 'family unknown'}</span>
              </button>
            </li>
          )
        })}
        {list.length === 0 && <li className="px-2 py-2 text-xs text-faint">No LoRA matches.</li>}
      </ul>
    </div>
  )
}

export function LoraStack() {
  const cur = useRecipe()
  const stack = useCreate((s) => s.loras)
  const catalog = useCatalog((s) => s.loras)
  const [adding, setAdding] = useState(false)
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  return (
    <Card
      title="LoRAs"
      actions={
        <Button size="sm" onClick={() => setAdding((a) => !a)} aria-expanded={adding}>
          <Plus size={14} />
          Add LoRA
        </Button>
      }
    >
      <div className="space-y-3">
        {adding && <AddPanel onDone={() => setAdding(false)} />}
        {stack.length === 0 ? (
          <p className="text-[13px] text-muted">No LoRAs. Add one to apply it to every picture of this batch.</p>
        ) : (
          <ul className="space-y-2">
            {stack.map((e) => (
              <LoraRow key={e.file} entry={e} info={infoByFile.get(e.file)} family={cur?.recipe.family ?? ''} />
            ))}
          </ul>
        )}
      </div>
    </Card>
  )
}
