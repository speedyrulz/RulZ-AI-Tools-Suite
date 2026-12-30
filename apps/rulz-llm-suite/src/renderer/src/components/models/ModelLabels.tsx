import { Check, Tag, X } from 'lucide-react'
import { forwardRef, useEffect, useState } from 'react'
import { toast } from 'sonner'
import { LABEL_COLORS, labelEmpty, labelOf, MAX_LABEL_NAME, parseLabel, parseTags, type LabelColor, type ModelLabel } from '@shared/modelLabels'
import type { ModelEntry } from '@shared/types'
import { cn } from '../../lib/format'
import { FILTER_LABELS, filterOptions, LABEL_COLOR_HEX, NONE, useModelFilters, type FilterKey } from '../../lib/modelFilters'
import { useModels } from '../../stores/models'
import { Badge, Button, Input } from '../ui'

/** A label's colour as a small dot. */
export function ColorDot({ color, className }: { color: LabelColor | null | undefined; className?: string }) {
  if (!color) return null
  return <span className={cn('inline-block size-2.5 shrink-0 rounded-full', className)} style={{ background: LABEL_COLOR_HEX[color] }} aria-label={`${color} label`} />
}

/** A label's tags as small badges. */
export function TagBadges({ label, max = 4 }: { label: ModelLabel | undefined; max?: number }) {
  if (!label?.tags.length) return null
  const shown = label.tags.slice(0, max)
  const more = label.tags.length - shown.length
  return (
    <>
      {shown.map((t) => (
        <Badge key={t} className="max-w-28 shrink-0">
          <span className="truncate">{t}</span>
        </Badge>
      ))}
      {more > 0 && (
        <span className="shrink-0 text-[11px] text-faint" title={label.tags.slice(max).join(', ')}>
          +{more}
        </span>
      )}
    </>
  )
}

/** One column's filter: "All" or one of the values the models have. A value no model has any more stays choosable to clear it. */
export function FilterSelect({
  list,
  filterKey,
  models,
  className,
  showName
}: {
  list: 'page' | 'picker'
  filterKey: FilterKey
  models: ModelEntry[]
  className?: string
  /** Puts the column's name in the "All" choice (for a row of filters without column headers). */
  showName?: boolean
}) {
  const labels = useModels((s) => s.labels)
  const value = useModelFilters((s) => s[list][filterKey])
  const setFilter = useModelFilters((s) => s.set)
  const options = filterOptions(models, filterKey, labels)
  const name = FILTER_LABELS[filterKey]
  return (
    <select
      aria-label={`Filter by ${name.toLowerCase()}`}
      title={`Filter by ${name.toLowerCase()}`}
      value={value}
      onChange={(e) => setFilter(list, filterKey, e.target.value)}
      className={cn(
        'h-7 min-w-0 rounded-md border bg-panel px-1.5 text-[11px] font-normal normal-case focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none',
        value ? 'border-accent text-text' : 'border-border text-muted',
        className
      )}
    >
      <option value="">{showName ? `${name}: all` : 'All'}</option>
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {showName ? `${name}: ` : ''}
          {o.label} ({o.count})
        </option>
      ))}
      {value && !options.some((o) => o.value === value) && <option value={value}>{value === NONE ? 'Unknown' : value} (0)</option>}
    </select>
  )
}

/**
 * Edits a model's label: a name shown in place of the file name, tags and a colour. Saved with the Save button; the
 * file and its settings stay as they are.
 */
export const LabelEditor = forwardRef<HTMLInputElement, { model: ModelEntry }>(function LabelEditor({ model }, nameRef) {
  const saved = useModels((s) => labelOf(s.labels, model.id))
  const setLabel = useModels((s) => s.setLabel)
  const [name, setName] = useState(saved?.name ?? '')
  const [tags, setTags] = useState(saved?.tags.join(', ') ?? '')
  const [color, setColor] = useState<LabelColor | null>(saved?.color ?? null)
  const [busy, setBusy] = useState(false)

  // A save from elsewhere (or this one coming back) shows here.
  const savedKey = JSON.stringify(saved ?? null)
  useEffect(() => {
    setName(saved?.name ?? '')
    setTags(saved?.tags.join(', ') ?? '')
    setColor(saved?.color ?? null)
  }, [savedKey])

  const draft = parseLabel({ name, tags: parseTags(tags), color })
  const changed = JSON.stringify(labelEmpty(draft) ? null : draft) !== JSON.stringify(labelEmpty(saved) ? null : saved)

  const save = async (label: ModelLabel | null): Promise<void> => {
    setBusy(true)
    const ok = await setLabel(model.id, label && !labelEmpty(label) ? label : null)
    setBusy(false)
    if (ok) toast.success(label && !labelEmpty(label) ? 'Saved the label' : 'Removed the label')
  }

  return (
    <section aria-labelledby={`label-${model.id}`}>
      <div className="mb-2 flex items-center justify-between">
        <h3 id={`label-${model.id}`} className="flex items-center gap-1.5 text-xs font-semibold text-faint">
          <Tag size={12} /> Label
        </h3>
        {!labelEmpty(saved) && <Badge tone="accent">Labelled</Badge>}
      </div>
      <div className="space-y-2">
        <Input
          ref={nameRef}
          className="h-8"
          placeholder={model.name}
          maxLength={MAX_LABEL_NAME}
          value={name}
          aria-label="Label name"
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && changed && !busy) void save(draft)
          }}
        />
        <Input
          className="h-8"
          placeholder="Tags, separated by commas (e.g. coding, favourite)"
          value={tags}
          aria-label="Label tags"
          onChange={(e) => setTags(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && changed && !busy) void save(draft)
          }}
        />
        <div className="flex items-center gap-1.5" role="radiogroup" aria-label="Label colour">
          <button
            role="radio"
            aria-checked={!color}
            aria-label="No colour"
            title="No colour"
            onClick={() => setColor(null)}
            className={cn('flex size-5 items-center justify-center rounded-full border text-faint', !color ? 'border-text' : 'border-border hover:border-muted')}
          >
            <X size={11} />
          </button>
          {LABEL_COLORS.map((c) => (
            <button
              key={c}
              role="radio"
              aria-checked={color === c}
              aria-label={c}
              title={c}
              onClick={() => setColor(c)}
              className={cn('flex size-5 items-center justify-center rounded-full border-2', color === c ? 'border-text' : 'border-transparent hover:border-border')}
            >
              <span className="flex size-3.5 items-center justify-center rounded-full text-white" style={{ background: LABEL_COLOR_HEX[c] }}>
                {color === c && <Check size={9} strokeWidth={3} />}
              </span>
            </button>
          ))}
        </div>
        <div className="flex items-center justify-end gap-1.5">
          {!labelEmpty(saved) && (
            <Button size="sm" variant="ghost" disabled={busy} onClick={() => void save(null)}>
              Remove
            </Button>
          )}
          <Button size="sm" variant="secondary" disabled={!changed || busy} onClick={() => void save(draft)}>
            Save label
          </Button>
        </div>
        <p className="text-[11px] text-faint">Shown in place of the file name in My Models and the model picker. The file is not renamed.</p>
      </div>
    </section>
  )
})
