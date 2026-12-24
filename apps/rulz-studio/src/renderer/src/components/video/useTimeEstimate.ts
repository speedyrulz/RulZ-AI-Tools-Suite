import { useEffect, useState } from 'react'
import { api } from '../../lib/api'
import { findVariant } from '../../lib/create'
import { estimateText, medianSeconds } from '../../lib/takes'
import { useCardView } from '../../stores/cards'
import { useCreate } from '../../stores/create'
import { effectiveExtendLength, useVideo } from '../../stores/video'

/** How many of the recipe's newest clips the estimate is taken from. */
const SAMPLE = 60

/** About how long Generate will take, or null when nothing honest can be said. Reads the library in the background. */
export function useTimeEstimate(): string | null {
  const recipe = useVideo((s) => s.recipe())
  const extend = useVideo((s) => s.mode === 'extend')
  const clip = useVideo((s) => s.clip)
  const length = useVideo((s) => (s.mode === 'extend' ? effectiveExtendLength(s) : s.frames))
  const width = useVideo((s) => s.width)
  const height = useVideo((s) => s.height)
  const clips = useVideo((s) => s.clips)
  const view = useCardView(useVideo((s) => s.gpu))
  // A newly filed clip is a new measurement.
  const newest = useCreate((s) => s.recent[0]?.id)
  // "Both" with two cards splits the clips over cards of different speed: no figure then. With one card it is that card.
  const serverId = view.effective !== 'both' ? view.effective : view.online.length === 1 ? view.online[0] : null
  const recipeId = recipe?.id
  const variantId = recipe ? findVariant(recipe, recipe.variants[0].id).id : undefined
  const w = extend ? clip?.width : width
  const h = extend ? clip?.height : height
  const key = recipeId && variantId && serverId && w && h ? { recipeId, variantId, serverId, length, width: w, height: h } : null
  const id = key ? JSON.stringify(key) : ''
  const [found, setFound] = useState<{ id: string; seconds: number | null }>({ id: '', seconds: null })
  useEffect(() => {
    if (!key) return
    let stale = false
    api()
      .library.query({ recipeId: key.recipeId, kind: 'video', limit: SAMPLE })
      .then((page) => {
        if (!stale) setFound({ id, seconds: medianSeconds(page.items, key) })
      })
      // Only a hint: without an answer there is none.
      .catch(() => undefined)
    return () => {
      stale = true
    }
    // `id` stands for `key`.
  }, [id, newest])
  return id && found.id === id && found.seconds !== null ? estimateText(found.seconds, clips) : null
}
