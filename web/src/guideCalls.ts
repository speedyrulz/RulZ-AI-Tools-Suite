// The Guided view's calls: the Guide's routes and recipes (docs/new-ui-contract.md, "Phase 3, release 3a: Guided (server
// side)"). Every write goes through draftCall, so what waits is sent first, the answer's draft is taken the way a PATCH
// answer is (Undo, issues, the summary and notices keep working), and a 409 `rev` brings the newer draft.
import { useEffect, useSyncExternalStore } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { draftCall, showNote, type Call } from './trainActions'
import type { Draft, Notice, RecipeInfo, RecipeList } from './trainTypes'

type Answer = { draft: Draft }

export const guideCalls = {
  setup: (goal: string, focus?: string) => draftCall<Answer>('/api/v1/draft/guide/setup', focus ? { goal, focus } : { goal }),
  focus: (focus: string) => draftCall<Answer>('/api/v1/draft/guide/focus', { focus }),
  use: (keys: string[]) => draftCall<Answer>('/api/v1/draft/guide/use', { keys }),
  extras: (yes: boolean) => draftCall<Answer>('/api/v1/draft/guide/extras', { yes }),
  refresh: () => draftCall<Answer>('/api/v1/draft/guide/refresh'),
  applyRecipe: (recipe: string) => draftCall<Answer>('/api/v1/draft/recipe/apply', { recipe })
}

const lineOf = (n: Notice) => n.message

/** What a Guide write answered, as the page's note: what was done (the draft's Undo text), the notices, and Undo. */
export function answerNote(draft: Draft | undefined, fallback: string): void {
  const notices = draft?.notices ?? []
  const warn = notices.some((n) => n.type === 'warning' || n.type === 'negative' || n.level === 'warning')
  showNote({ tone: warn ? 'warn' : 'ok', message: draft?.undo?.what || fallback, lines: notices.map(lineOf), lists: [], undo: true })
}

/** A call that did not work, as the page's note (`keys` of a `no_offer` refusal are named). */
export function refusalNote(r: Extract<Call<unknown>, { ok: false }>): void {
  showNote({ tone: 'error', message: r.message, lines: [], lists: [] })
}

// ---------------------------------------------------------------- recipes

interface RecipesState {
  list: RecipeList | null
  error: string | null
  loading: boolean
}

let recipes: RecipesState = { list: null, error: null, loading: false }
let recipesAsked = false
const recipeListeners = new Set<() => void>()
const setRecipes = (next: RecipesState) => {
  recipes = next
  recipeListeners.forEach((l) => l())
}

/** GET /recipes again: the built-in three, the owner's with their count, the files that are not recipes. */
export async function loadRecipes(): Promise<void> {
  recipesAsked = true
  setRecipes({ ...recipes, loading: true })
  try {
    const l = await getJson<RecipeList>('/api/v1/recipes')
    setRecipes({ list: { recipes: l.recipes ?? [], unreadable: l.unreadable ?? [] }, error: null, loading: false })
  } catch (e) {
    setRecipes({ list: recipes.list, error: e instanceof Error ? e.message : 'The recipes could not be read', loading: false })
  }
}

/** For tests: forget what was read once. */
export function forgetRecipes(): void {
  recipes = { list: null, error: null, loading: false }
  recipesAsked = false
}

export function useRecipes(): RecipesState & { reload: () => Promise<void> } {
  const st = useSyncExternalStore((l) => { recipeListeners.add(l); return () => recipeListeners.delete(l) }, () => recipes)
  useEffect(() => {
    if (!recipesAsked) void loadRecipes()
  }, [])
  return { ...st, reload: loadRecipes }
}

export interface SavedRecipe {
  recipe: RecipeInfo
  message: string
}

/**
 * Save the draft as a recipe. What waits is sent first. 409 `exists` (code 'exists') means the name is taken: ask, then
 * call again with `replace`.
 */
export async function saveRecipe(name: string, replace: boolean): Promise<Call<SavedRecipe>> {
  const r = await draftCall<SavedRecipe>('/api/v1/recipes', replace ? { name, replace: true } : { name })
  if (r.ok) void loadRecipes()
  return r
}

/** DELETE /recipes/{id}: null when it worked, else the server's text. */
export async function deleteRecipe(id: string): Promise<string | null> {
  try {
    await sendJson('DELETE', `/api/v1/recipes/${encodeURIComponent(id)}`)
    void loadRecipes()
    return null
  } catch (e) {
    void loadRecipes()
    return e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The recipe could not be deleted.'
  }
}
