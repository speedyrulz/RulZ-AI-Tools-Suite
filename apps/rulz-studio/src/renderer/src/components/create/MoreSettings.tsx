import type { ParamKey, RecipeParam } from '@shared/types'
import { ChevronDown } from 'lucide-react'
import { useState } from 'react'
import { choicesFor, snapToStep } from '../../lib/create'
import { cn } from '../../lib/format'
import { useCreate } from '../../stores/create'
import { Card, Field, Input, NumberInput, Select } from '../ui'
import { useRecipe } from './useRecipe'

const SHOWN: ParamKey[] = ['steps', 'guidance', 'sampler', 'scheduler', 'shift']

function ParamField({ p }: { p: RecipeParam }) {
  const value = useCreate((s) => s.values[p.key])
  const setValue = useCreate((s) => s.setValue)
  const current = value ?? p.default
  if (p.kind === 'choice') {
    const list = choicesFor(p)
    if (list.length === 0) {
      return (
        <Field label={p.label}>
          <Input aria-label={p.label} value={String(current)} onChange={(e) => setValue(p.key, e.target.value)} />
        </Field>
      )
    }
    const options = list.includes(String(current)) ? list : [String(current), ...list]
    return (
      <Field label={p.label}>
        <Select aria-label={p.label} value={String(current)} onChange={(e) => setValue(p.key, e.target.value)}>
          {options.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </Select>
      </Field>
    )
  }
  return (
    <Field label={p.label}>
      <NumberInput
        ariaLabel={p.label}
        value={Number(current)}
        min={p.min ?? 0}
        max={p.max ?? 1000}
        step={p.step}
        onCommit={(v) => setValue(p.key, snapToStep(v, p))}
      />
    </Field>
  )
}

export function MoreSettings() {
  const cur = useRecipe()
  const [open, setOpen] = useState(false)
  if (!cur) return null
  const params = cur.params.filter((p) => SHOWN.includes(p.key))
  if (params.length === 0) return null
  return (
    <Card>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold"
      >
        More settings
        <ChevronDown size={16} className={cn('text-muted transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <div className="mt-4 grid grid-cols-2 gap-3">
          {params.map((p) => (
            <ParamField key={p.key} p={p} />
          ))}
        </div>
      )}
    </Card>
  )
}
