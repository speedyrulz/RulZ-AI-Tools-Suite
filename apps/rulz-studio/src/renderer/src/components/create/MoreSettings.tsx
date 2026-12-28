import type { RecipeParam } from '@shared/types'
import { useCreate } from '../../stores/create'
import { MoreSettingsView, ParamField } from '../MoreSettingsView'
import { useRecipe } from './useRecipe'

function Param({ p }: { p: RecipeParam }) {
  const value = useCreate((s) => s.values[p.key])
  const setValue = useCreate((s) => s.setValue)
  return <ParamField p={p} value={value} onChange={(v) => setValue(p.key, v)} />
}

export function MoreSettings() {
  return <MoreSettingsView params={useRecipe()?.params} Param={Param} />
}
