import { Check, ChevronDown, Search } from 'lucide-react'
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { filterNames, splitName } from '../../lib/merge'
import { cn } from '../../lib/format'
import { listTarget } from '../../lib/radio'
import { Input, NumberInput } from '../ui'

function ModelName({ name, muted }: { name: string; muted?: boolean }) {
  const { folder, file } = splitName(name)
  return (
    <span className="flex min-w-0 items-baseline gap-2">
      <span className={cn('truncate text-[13px]', muted && 'text-muted')}>{file}</span>
      {folder && <span className="shrink truncate text-xs text-faint">{folder}</span>}
    </span>
  )
}

/** Select with a search box. The file name is prominent and its folder is muted. */
export function ModelSelect({
  value,
  options,
  onChange,
  placeholder,
  label,
  disabled,
  emptyText
}: {
  value: string
  options: string[]
  onChange: (v: string) => void
  placeholder: string
  label: string
  disabled?: boolean
  /** Shown when the list has no files at all (default: the server lists none). */
  emptyText?: string
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  /** Index in `shown` of the highlighted row (-1 = none yet). */
  const [active, setActive] = useState(-1)
  const root = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const listId = useId()
  const shown = useMemo(() => filterNames(options, query), [options, query])

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent): void => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    return () => document.removeEventListener('mousedown', onDown)
  }, [open])

  // The highlighted row stays in view while the arrows move it.
  useEffect(() => {
    if (open && active >= 0) document.getElementById(`${listId}-${active}`)?.scrollIntoView({ block: 'nearest' })
  }, [open, active, listId])

  const close = (): void => {
    setOpen(false)
    setQuery('')
    setActive(-1)
  }

  const pick = (v: string): void => {
    onChange(v)
    close()
    trigger.current?.focus()
  }

  return (
    <div
      ref={root}
      className="relative"
      onKeyDown={(e) => {
        // Escape closes from anywhere inside and gives the focus back to the button.
        if (e.key === 'Escape' && open) {
          e.preventDefault()
          e.stopPropagation()
          close()
          trigger.current?.focus()
        }
      }}
      onBlur={(e) => {
        // Focus moved to something outside (Tab): close. A null target (a click on the scroll bar, the window losing focus)
        // is left to the mouse handler above.
        const to = e.relatedTarget as Node | null
        if (open && to && root.current && !root.current.contains(to)) close()
      }}
    >
      <button
        ref={trigger}
        type="button"
        // The name says which file is picked too: a label here replaces the button's text for a screen reader.
        aria-label={`${label}: ${value || 'none chosen'}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => (open ? close() : setOpen(true))}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown' && !open) {
            e.preventDefault()
            setOpen(true)
          }
        }}
        className="flex h-9 w-full items-center justify-between gap-2 rounded-lg border border-border bg-panel px-3 text-left hover:border-border-strong focus:border-accent disabled:cursor-not-allowed disabled:opacity-45"
      >
        {value ? <ModelName name={value} /> : <span className="text-[13px] text-faint">{placeholder}</span>}
        <ChevronDown size={14} className="shrink-0 text-muted" />
      </button>
      {open && (
        <div className="absolute z-30 mt-1 w-full min-w-[280px] rounded-lg border border-border bg-panel shadow-lg">
          <div className="relative border-b border-border p-2">
            <Search size={14} className="pointer-events-none absolute top-1/2 left-4 -translate-y-1/2 text-faint" />
            <Input
              autoFocus
              role="combobox"
              aria-label={`Filter ${label}`}
              aria-expanded
              aria-controls={listId}
              aria-activedescendant={active >= 0 ? `${listId}-${active}` : undefined}
              value={query}
              placeholder="Type to filter"
              className="pl-8"
              onChange={(e) => {
                setQuery(e.target.value)
                setActive(-1)
              }}
              onKeyDown={(e) => {
                const to = listTarget(e.key, active, shown.length)
                if (to !== null) {
                  e.preventDefault()
                  setActive(to)
                } else if (e.key === 'Enter') {
                  e.preventDefault()
                  const row = shown[active >= 0 ? active : 0]
                  if (row) pick(row)
                }
              }}
            />
          </div>
          <ul id={listId} role="listbox" aria-label={label} className="max-h-64 overflow-y-auto p-1">
            {shown.length === 0 && <li className="px-3 py-2 text-[13px] text-muted">{options.length === 0 ? (emptyText ?? 'The server lists no files here.') : 'No match.'}</li>}
            {shown.map((n, i) => (
              <li
                key={n}
                id={`${listId}-${i}`}
                role="option"
                aria-selected={n === value}
                onClick={() => pick(n)}
                onMouseMove={() => active !== i && setActive(i)}
                className={cn(
                  // Rows out of sight are not laid out; 36px is the height of h-9, so change them together.
                  '[contain-intrinsic-size:auto_36px] [content-visibility:auto]',
                  'flex h-9 w-full cursor-pointer items-center justify-between gap-2 rounded-md px-3 text-left hover:bg-hover',
                  i === active && 'bg-hover',
                  n === value && 'bg-accent-soft text-accent-text'
                )}
              >
                <ModelName name={n} />
                {n === value && <Check size={14} className="shrink-0" />}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/** Slider with a number box next to it. The box shows four decimals, the precision of a sweep: it ignores a typed value that
 *  equals the shown one, so a shown value that is rounded further could not be typed in. */
export function SliderField({
  value,
  onChange,
  min = 0,
  max = 1,
  step = 0.01,
  label,
  compact
}: {
  value: number
  onChange: (v: number) => void
  min?: number
  max?: number
  step?: number
  label: string
  compact?: boolean
}) {
  return (
    <div className="flex items-center gap-3">
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-5 min-w-0 flex-1 cursor-pointer accent-accent"
      />
      <NumberInput ariaLabel={`${label}, number`} value={Number(value.toFixed(4))} onCommit={onChange} min={min} max={max} step={step} className={compact ? 'h-8 w-[88px]' : 'w-[88px]'} />
    </div>
  )
}
