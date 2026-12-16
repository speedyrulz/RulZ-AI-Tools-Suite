import { LOOK_NAME_MAX, type Look } from '@shared/looks'
import type { JobSettings, LoraPick, ParamKey, RecipeSummary } from '@shared/types'
import { clampStrength, dedupeWords, findVariant, placeSetup, visibleParams } from './create'

// Pure logic of looks on the Create page.

/** A look's settings from the page's: everything except the seed and the prompt, which belong to the page. */
export function lookSettings(settings: JobSettings): JobSettings {
  const { seed: _seed, prompt: _prompt, image: _image, mask: _mask, ...values } = settings.values
  void _seed
  void _prompt
  void _image
  void _mask
  return { ...structuredClone(settings), values }
}

type KeyParts = Pick<JobSettings, 'recipeId' | 'variantId' | 'models' | 'values' | 'loras'>

const byKey = (a: [string, unknown], b: [string, unknown]): number => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)

/** What makes a page "as a look left it": recipe, variant, models, shown values (not the prompt or the seed), LoRAs with their
 *  strengths and switched-on trigger words, and the text before and after. Two setups with the same key are the same. */
export function setupKey(s: KeyParts, before: string, after: string): string {
  const values = Object.entries(s.values).filter(([k]) => k !== 'seed' && k !== 'prompt').sort(byKey)
  return JSON.stringify([
    s.recipeId,
    s.variantId,
    Object.entries(s.models).sort(byKey),
    values,
    s.loras.map((l) => [l.file, l.strength, l.triggers]),
    before,
    after
  ])
}

/** The picks a look puts on the page, as the page holds them (strength in range, each trigger word once). */
export function normalizedPicks(picks: LoraPick[]): LoraPick[] {
  return picks.map((p) => ({ file: p.file, strength: clampStrength(p.strength), triggers: dedupeWords(p.triggers) }))
}

/** The key the page has right after the look is applied to it; null when its recipe is not there. */
export function lookKey(look: Look, recipe: RecipeSummary | undefined): string | null {
  if (!recipe || recipe.task !== 'text-to-image') return null
  const placed = placeSetup(recipe, look.settings.variantId, { models: look.settings.models, values: look.settings.values })
  return setupKey({ ...placed, loras: normalizedPicks(look.settings.loras) }, look.before, look.after)
}

/** "<name> copy", then "<name> copy 2", "<name> copy 3"...: the first that no look has (ignoring case), within the name limit. */
export function duplicateName(name: string, taken: string[]): string {
  const used = new Set(taken.map((t) => t.toLowerCase()))
  for (let n = 1; ; n++) {
    const suffix = n === 1 ? ' copy' : ` copy ${n}`
    const candidate = `${Array.from(name).slice(0, LOOK_NAME_MAX - suffix.length).join('').trimEnd()}${suffix}`
    if (!used.has(candidate.toLowerCase())) return candidate
  }
}

/** What applying a look could not do, beyond the missing model files (the lines above Generate name those per server).
 *  `loraFiles` is null when the LoRA list could not be read (no server is running, or it gave none). */
export function lookNotes(look: Look, recipe: RecipeSummary, loraFiles: ReadonlySet<string> | null): string[] {
  const notes: string[] = []
  const wanted = look.settings.variantId
  if (!recipe.variants.some((v) => v.id === wanted)) {
    notes.push(`This look was saved with the model variant "${wanted}", which this recipe does not have any more. The first variant is used.`)
  }
  const variant = findVariant(recipe, wanted)
  const shown = new Set<ParamKey>(visibleParams(recipe, variant).map((p) => p.key))
  const gone = (Object.keys(look.settings.values) as ParamKey[]).filter((k) => !shown.has(k) && k !== 'seed' && k !== 'prompt')
  if (gone.length > 0) notes.push(`The recipe does not have these settings any more, so they were left out: ${gone.join(', ')}.`)
  if (look.settings.loras.length > 0) {
    if (loraFiles === null) notes.push('The look\'s LoRAs could not be checked because no server gave a LoRA list.')
    else {
      const missing = look.settings.loras.map((l) => l.file).filter((f) => !loraFiles.has(f))
      if (missing.length > 0) notes.push(`These LoRAs are not in the server's LoRA list: ${missing.join(', ')}.`)
    }
  }
  return notes
}
