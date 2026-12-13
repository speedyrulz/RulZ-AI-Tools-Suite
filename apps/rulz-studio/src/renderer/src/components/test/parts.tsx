import type { LoraInfo } from '@shared/types'
import { Search, X } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { familyLabel, filterLoras } from '../../lib/create'
import { splitFile } from '../../lib/format'
import { addNumbers, parseNumberList } from '../../lib/test-spec'
import { Badge, Button, Checkbox, Input } from '../ui'

/** What typing numbers into a chip box does: the new list, or a short message that says why nothing was added. */
export function numberAddResult(
  text: string,
  values: number[],
  opts: { min?: number; max?: number; integer?: boolean } = {}
): { values: number[] } | { message: string } {
  const range =
    opts.min !== undefined && opts.max !== undefined ? ` from ${opts.min} to ${opts.max}` : opts.min !== undefined ? ` of ${opts.min} or more` : opts.max !== undefined ? ` up to ${opts.max}` : ''
  const message = `A ${opts.integer ? 'whole number' : 'number'}${range}`
  const raw = text.split(/[\s,;]+/).filter(Boolean).map(Number).filter((n) => Number.isFinite(n))
  // out of range is refused, not quietly moved to the limit
  if (raw.length === 0 || raw.some((n) => (opts.min !== undefined && n < opts.min) || (opts.max !== undefined && n > opts.max))) return { message }
  const nums = parseNumberList(text, opts)
  const next = addNumbers(values, nums)
  if (next.length === values.length) return { message: 'Already in the list' }
  return { values: next }
}

/** Numbers as chips you can remove, with a box to add more (commas or spaces separate several). */
export function NumberChips({
  values,
  onChange,
  label,
  min,
  max,
  integer,
  children
}: {
  values: number[]
  onChange: (values: number[]) => void
  label: string
  min?: number
  max?: number
  integer?: boolean
  children?: ReactNode
}) {
  const [text, setText] = useState('')
  const [message, setMessage] = useState<string | null>(null)
  const add = (): void => {
    const r = numberAddResult(text, values, { min, max, integer })
    if ('message' in r) {
      setMessage(r.message)
      return
    }
    onChange(r.values)
    setMessage(null)
    setText('')
  }
  return (
    <div className="space-y-2">
      <ul className="flex flex-wrap items-center gap-1.5" aria-label={label}>
        {values.map((v) => (
          <li key={v}>
            <Badge className="font-mono tabular-nums">
              {v}
              <button type="button" aria-label={`Remove ${v}`} className="text-faint hover:text-text" onClick={() => onChange(values.filter((x) => x !== v))}>
                <X size={12} />
              </button>
            </Badge>
          </li>
        ))}
        {values.length === 0 && <li className="text-xs text-faint">None yet</li>}
      </ul>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          aria-label={`Add ${label}`}
          placeholder="Type a number, then Enter"
          className="w-56"
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            setMessage(null)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault()
              add()
            }
          }}
        />
        <Button size="sm" onClick={add} disabled={!text.trim()}>
          Add
        </Button>
        {children}
      </div>
      {message && <p className="text-xs text-danger-text">{message}</p>}
    </div>
  )
}

/** A searchable list of the server's LoRA files with a tick box each. */
export function LoraFilePicker({
  selected,
  onToggle,
  loras
}: {
  selected: string[]
  onToggle: (file: string) => void
  loras: LoraInfo[]
}) {
  const [search, setSearch] = useState('')
  const list = useMemo(() => filterLoras(loras, search, []), [loras, search])
  return (
    <div className="space-y-2 rounded-lg border border-border bg-sunken p-2">
      <div className="relative">
        <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
        <Input aria-label="Search LoRA files" placeholder="Search LoRAs" className="pl-9" value={search} onChange={(e) => setSearch(e.target.value)} />
      </div>
      <ul className="max-h-56 space-y-0.5 overflow-y-auto">
        {list.slice(0, 100).map((l) => {
          const { dir, name } = splitFile(l.file)
          return (
            <li key={l.file} className="rounded-md px-2 py-1 hover:bg-hover">
              <Checkbox checked={selected.includes(l.file)} onChange={() => onToggle(l.file)}>
                <span className="min-w-0 flex-1 truncate" title={l.file}>
                  <span className="text-faint">{dir}</span>
                  {name}
                </span>
                <span className="shrink-0 text-xs text-faint">{l.family ? familyLabel(l.family) : 'family unknown'}</span>
              </Checkbox>
            </li>
          )
        })}
        {list.length === 0 && <li className="px-2 py-2 text-xs text-faint">No LoRA matches.</li>}
      </ul>
    </div>
  )
}

/** The chosen files as removable chips ('' shows as "no LoRA"). */
export function FileChips({ files, onRemove }: { files: string[]; onRemove: (file: string) => void }) {
  if (files.length === 0) return <p className="text-xs text-faint">No files chosen yet.</p>
  return (
    <ul className="flex flex-wrap gap-1.5" aria-label="Chosen files">
      {files.map((f) => (
        <li key={f || 'none'}>
          <Badge>
            <span title={f}>{f === '' ? 'no LoRA' : splitFile(f).name.replace(/\.safetensors$/i, '')}</span>
            <button type="button" aria-label={`Remove ${f === '' ? 'no LoRA' : splitFile(f).name}`} className="text-faint hover:text-text" onClick={() => onRemove(f)}>
              <X size={12} />
            </button>
          </Badge>
        </li>
      ))}
    </ul>
  )
}
