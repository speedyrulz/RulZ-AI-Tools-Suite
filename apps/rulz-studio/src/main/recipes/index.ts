import type { Recipe, RecipeCheck } from '@shared/types'
import type { RecipeService } from '../contracts'
import { buildJob } from './build'
import { checkGraph } from './check'
import { loadRecipes } from './load'

export { buildJob, sentPromptFor } from './build'
export { checkGraph } from './check'
export { loadRecipes, parseRecipe, validateRecipe } from './load'

/** Loads every recipe file in `dir` (throws, naming the file, when one is not valid). */
export function createRecipes(dir: string): RecipeService {
  const recipes: Recipe[] = loadRecipes(dir)
  const byId = new Map(recipes.map((r) => [r.id, r]))
  return {
    list: () => recipes,
    get: (id) => byId.get(id),
    build: (settings, jobId, loraInfo) => buildJob(byId.get(settings.recipeId), settings, jobId, loraInfo),
    check: (graph, objectInfo, modelLists, serverId): RecipeCheck => checkGraph(graph, objectInfo, modelLists, serverId)
  }
}
