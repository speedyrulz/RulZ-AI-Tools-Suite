import { useState } from 'react'
import { snapToStep, validateSize } from '../../lib/create'
import { useCreate } from '../../stores/create'
import { Card, Chip, Field, NumberInput } from '../ui'
import { useRecipe } from './useRecipe'

export function SizeFields() {
  const cur = useRecipe()
  const values = useCreate((s) => s.values)
  const setSize = useCreate((s) => s.setSize)
  const [error, setError] = useState<string | null>(null)
  if (!cur) return null
  const wp = cur.params.find((p) => p.key === 'width')
  const hp = cur.params.find((p) => p.key === 'height')
  if (!wp || !hp) return null
  const w = Number(values.width ?? wp.default)
  const h = Number(values.height ?? hp.default)

  const apply = (nw: number, nh: number): void => {
    const sw = snapToStep(nw, wp)
    const sh = snapToStep(nh, hp)
    setError(validateSize(sw, sh, cur.params)?.message ?? null)
    setSize(sw, sh)
  }

  return (
    <Card title="Size">
      <div className="space-y-4">
        <div className="flex flex-wrap gap-2">
          {cur.recipe.sizes.map(([pw, ph]) => (
            <Chip key={`${pw}x${ph}`} active={pw === w && ph === h} onClick={() => apply(pw, ph)}>
              {pw} x {ph}
            </Chip>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Width" hint={`${wp.min ?? 64} to ${wp.max ?? 4096}, steps of ${wp.step ?? 1}`}>
            <NumberInput
              ariaLabel="Width"
              value={w}
              min={wp.min ?? 64}
              max={wp.max ?? 4096}
              step={wp.step}
              onCommit={(v) => apply(v, h)}
            />
          </Field>
          <Field label="Height" hint={`${hp.min ?? 64} to ${hp.max ?? 4096}, steps of ${hp.step ?? 1}`}>
            <NumberInput
              ariaLabel="Height"
              value={h}
              min={hp.min ?? 64}
              max={hp.max ?? 4096}
              step={hp.step}
              onCommit={(v) => apply(w, v)}
            />
          </Field>
        </div>
        {error && <p className="text-xs text-danger-text">{error}</p>}
      </div>
    </Card>
  )
}
