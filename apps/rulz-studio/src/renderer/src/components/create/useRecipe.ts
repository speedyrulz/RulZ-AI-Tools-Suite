import type { RecipeParam, RecipeSummary, RecipeVariant } from '@shared/types'
import { findVariant, visibleParams } from '../../lib/create'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'

export interface CurrentRecipe {
  recipe: RecipeSummary
  variant: RecipeVariant
  params: RecipeParam[]
}

/** The recipe, variant and visible parameters the Create page is on; undefined before anything is loaded. */
export function useRecipe(): CurrentRecipe | undefined {
  const recipeId = useCreate((s) => s.recipeId)
  const variantId = useCreate((s) => s.variantId)
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === recipeId))
  if (!recipe) return undefined
  const variant = findVariant(recipe, variantId)
  return { recipe, variant, params: visibleParams(recipe, variant) }
}
