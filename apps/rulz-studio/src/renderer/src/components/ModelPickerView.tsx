import type { RecipeSummary, RecipeVariant } from '@shared/types'
import type { ReactNode } from 'react'
import { slotFiles, type FamilyGroup } from '../lib/create'
import { splitFile } from '../lib/format'
import { useCatalog } from '../stores/catalog'
import { Chip, Field, Select } from './ui'

/** Family, recipe, variant and model files, in the "Model" card of the Create and the Edit page. */
export function ModelPickerView({
  groups,
  recipe,
  variant,
  models,
  selectRecipe,
  selectVariant,
  setModel,
  oneFamily
}: {
  groups: FamilyGroup[]
  recipe: RecipeSummary
  variant: RecipeVariant
  /** The files the user chose, by slot. */
  models: Record<string, string>
  selectRecipe: (id: string) => void
  selectVariant: (id: string) => void
  setModel: (slot: string, file: string) => void
  /** Shown in place of the family list when there is only one. */
  oneFamily?: ReactNode
}) {
  const files = useCatalog((s) => s.files)
  const group = groups.find((g) => g.family === recipe.family)
  return (
    <>
      {oneFamily && groups.length <= 1 ? (
        oneFamily
      ) : (
        <Field label="Family">
          <Select
            aria-label="Family"
            value={recipe.family}
            onChange={(e) => {
              const g = groups.find((x) => x.family === e.target.value)
              if (g) selectRecipe(g.recipes[0].id)
            }}
          >
            {groups.map((g) => (
              <option key={g.family} value={g.family}>
                {g.label}
              </option>
            ))}
          </Select>
        </Field>
      )}
      {group && group.recipes.length > 1 && (
        <div role="radiogroup" aria-label="Recipe" className="flex flex-wrap gap-2">
          {group.recipes.map((r) => (
            <Chip key={r.id} active={r.id === recipe.id} onClick={() => selectRecipe(r.id)}>
              {r.label}
            </Chip>
          ))}
        </div>
      )}
      {recipe.variants.length > 1 && (
        <Field label="Variant">
          <Select aria-label="Variant" value={variant.id} onChange={(e) => selectVariant(e.target.value)}>
            {recipe.variants.map((v) => (
              <option key={v.id} value={v.id}>
                {v.label}
              </option>
            ))}
          </Select>
        </Field>
      )}
      {recipe.modelSlots.map((slot) => {
        const current = models[slot.slot] ?? variant.models[slot.slot]
        const list = slotFiles(files[slot.folder] ?? [], slot.filter, current)
        return (
          <Field key={slot.slot} label={slot.label}>
            <Select aria-label={slot.label} value={current} onChange={(e) => setModel(slot.slot, e.target.value)}>
              {list.map((f) => (
                <option key={f} value={f}>
                  {splitFile(f).name}
                  {splitFile(f).dir ? `  (${splitFile(f).dir.slice(0, -1)})` : ''}
                </option>
              ))}
            </Select>
          </Field>
        )
      })}
    </>
  )
}
