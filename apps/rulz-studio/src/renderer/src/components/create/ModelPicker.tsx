import { useMemo } from 'react'
import { groupRecipes } from '../../lib/create'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { ModelPickerView } from '../ModelPickerView'
import { RescanButton } from '../RescanButton'
import { Card } from '../ui'
import { useRecipe } from './useRecipe'

export function ModelPicker() {
  const cur = useRecipe()
  const recipes = useCatalog((s) => s.recipes)
  const models = useCreate((s) => s.models)
  const selectRecipe = useCreate((s) => s.selectRecipe)
  const selectVariant = useCreate((s) => s.selectVariant)
  const setModel = useCreate((s) => s.setModel)
  const groups = useMemo(() => groupRecipes(recipes), [recipes])

  if (!cur) return <Card title="Model">No recipes found.</Card>
  return (
    <Card title="Model" actions={<RescanButton onRescanned={() => useCreate.getState().scheduleCheck()} />}>
      <div className="space-y-4">
        <ModelPickerView groups={groups} recipe={cur.recipe} variant={cur.variant} models={models} selectRecipe={selectRecipe} selectVariant={selectVariant} setModel={setModel} />
      </div>
    </Card>
  )
}
