import { useMemo } from 'react'
import { groupRecipes, slotFiles } from '../../lib/create'
import { splitFile } from '../../lib/format'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { RescanButton } from '../RescanButton'
import { Card, Chip, Field, Select } from '../ui'
import { useRecipe } from './useRecipe'

export function ModelPicker() {
  const cur = useRecipe()
  const recipes = useCatalog((s) => s.recipes)
  const files = useCatalog((s) => s.files)
  const models = useCreate((s) => s.models)
  const selectRecipe = useCreate((s) => s.selectRecipe)
  const selectVariant = useCreate((s) => s.selectVariant)
  const setModel = useCreate((s) => s.setModel)
  const groups = useMemo(() => groupRecipes(recipes), [recipes])

  if (!cur) return <Card title="Model">No recipes found.</Card>
  const { recipe, variant } = cur
  const group = groups.find((g) => g.family === recipe.family)

  return (
    <Card title="Model" actions={<RescanButton onRescanned={() => useCreate.getState().scheduleCheck()} />}>
      <div className="space-y-4">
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
      </div>
    </Card>
  )
}
