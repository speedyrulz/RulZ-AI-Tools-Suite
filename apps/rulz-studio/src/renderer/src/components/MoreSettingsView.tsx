import type { ParamKey, RecipeParam } from '@shared/types'
import { ChevronDown } from 'lucide-react'
import { useState, type ComponentType } from 'react'
import { choicesFor, snapToStep } from '../lib/create'
import { cn } from '../lib/format'
import { Card, Field, Input, NumberInput, Select } from './ui'

const SHOWN: ParamKey[] = ['steps', 'guidance', 'sampler', 'scheduler', 'shift']

/** The control of one recipe parameter; `value` is undefined while the user has not set it. */
export function ParamField({ p, value, onChange }: { p: RecipeParam; value: string | number | undefined; onChange: (v: string | number) => void }) {
  const current = value ?? p.default
  if (p.kind === 'choice') {
    const list = choicesFor(p)
    if (list.length === 0) {
      return (
        <Field label={p.label}>
          <Input aria-label={p.label} value={String(current)} onChange={(e) => onChange(e.target.value)} />
        </Field>
      )
    }
    const options = list.includes(String(current)) ? list : [String(current), ...list]
    return (
      <Field label={p.label}>
        <Select aria-label={p.label} value={String(current)} onChange={(e) => onChange(e.target.value)}>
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
        onCommit={(v) => onChange(snapToStep(v, p))}
      />
    </Field>
  )
}

/** The "More settings" card (steps, guidance, sampler ...) of the Create and the Edit page. `Param` is the page's own
 *  ParamField on its store: each reads one value, so a change elsewhere on the page does not draw the card again. */
export function MoreSettingsView({ params, Param }: { params: RecipeParam[] | undefined; Param: ComponentType<{ p: RecipeParam }> }) {
  const [open, setOpen] = useState(false)
  const shown = params?.filter((p) => SHOWN.includes(p.key)) ?? []
  if (shown.length === 0) return null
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
          {shown.map((p) => (
            <Param key={p.key} p={p} />
          ))}
        </div>
      )}
    </Card>
  )
}
