import type { WindowItem } from '@shared/ipc'
import type { RecipeSummary, RecipeTask } from '@shared/types'
import { useEffect, useState } from 'react'
import { api } from '../../lib/api'
import { useCatalog } from '../../stores/catalog'

const EDIT_TASKS: RecipeTask[] = ['image-to-image', 'inpaint', 'upscale', 'edit']

export const NO_ORIGINAL = 'The original and the stored copy of it are both gone, so there is nothing to compare.'
export const NO_ORIGINAL_CLIP = 'The original clip is not in the Gallery any more.'

export interface Original {
  /** What the picture is compared against: the stored input the job really used, else the source picture. null when both are gone. */
  before: string | null
  /** The source picture, while it is still in the Gallery. */
  sourceId: string | null
}

/** Whether a picture was made from another one that it makes sense to compare with. Clips keep a source too, but there is
 *  nothing to compare there; only an upscaled clip leads back to its original. Once its recipe is gone, the tag the queue gave an edit still says what it was. */
export function hasOriginal(item: WindowItem, recipes: RecipeSummary[]): boolean {
  if (item.kind === 'video') return !!item.upscaled
  if (item.kind !== 'image') return false
  const recipe = recipes.find((r) => r.id === item.settings.recipeId)
  return recipe ? EDIT_TASKS.includes(recipe.task) : item.tags.includes('edit')
}

export async function findOriginal(item: WindowItem): Promise<Original> {
  // A clip's settings name the reference picture it was made from, which is not its original.
  const ref = item.kind === 'video' ? undefined : item.settings.values.image
  // A lookup that fails counts as gone: the buttons then say so instead of raising a toast for every picture opened.
  const [source, stored] = await Promise.all([
    item.sourceItemId ? api().library.get(item.sourceItemId).catch(() => null) : null,
    typeof ref === 'string' && ref ? api().inputs.info(ref).catch(() => null) : null
  ])
  const before = stored ? api().inputs.mediaUrl(String(ref)) : source ? api().library.mediaUrl(source.id) : null
  return { before, sourceId: source?.id ?? null }
}

/** null for a picture with nothing to compare, and while the two are being looked up. */
export function useOriginal(item: WindowItem): Original | null {
  const eligible = useCatalog((s) => hasOriginal(item, s.recipes))
  const [found, setFound] = useState<{ id: string; original: Original } | null>(null)
  useEffect(() => {
    if (!eligible) return
    let current = true
    void findOriginal(item).then((original) => {
      if (current) setFound({ id: item.id, original })
    })
    return () => {
      current = false
    }
    // A rating or tag change gives a new object for the same picture: no second lookup.
  }, [eligible, item.id])
  return eligible && found?.id === item.id ? found.original : null
}
