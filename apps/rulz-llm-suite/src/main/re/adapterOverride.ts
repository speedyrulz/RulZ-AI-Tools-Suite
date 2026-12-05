// The per-run adapter override of a batch run started over the API (POST /v1/re/batches): which adapter files a list of
// names means for a model, and what to do with the loaded model when the run ends. The override is held by the pool for
// the run and is never written to the model's saved load settings.
import { adapterChoices, clampScale, MAX_ADAPTER_SCALE, MIN_ADAPTER_SCALE } from '@shared/adapters'
import { batchAdapters, sameBatchAdapters } from '@shared/batch'
import type { AdapterEntry, InstanceAdapter, LoadAdapter, LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'

/** Most adapters one run may name. */
export const MAX_OVERRIDE_ADAPTERS = 4

/** A request's adapter list as the run records it: names from the model's adapter_choices only, strengths in range, none twice. */
export function cleanOverride(raw: unknown, choices: readonly string[]): { ok: true; adapters: { name: string; scale: number }[] } | { ok: false; error: string } {
  if (raw === undefined || raw === null) return { ok: true, adapters: [] }
  if (!Array.isArray(raw)) return { ok: false, error: 'adapters must be a list of {name, scale}.' }
  if (raw.length > MAX_OVERRIDE_ADAPTERS) return { ok: false, error: `At most ${MAX_OVERRIDE_ADAPTERS} adapters.` }
  const out: { name: string; scale: number }[] = []
  for (const x of raw) {
    const a = x as { name?: unknown; scale?: unknown } | null
    if (!a || typeof a !== 'object' || typeof a.name !== 'string' || !a.name) return { ok: false, error: 'Every adapter needs a name (one of the model\'s adapter_choices).' }
    if (!choices.includes(a.name)) {
      const shown = choices.length ? choices.slice(0, 8).join(', ') : 'none'
      return { ok: false, error: `Unknown adapter "${a.name.slice(0, 80)}": it is not one of this model's adapter_choices (${shown}).` }
    }
    if (out.some((o) => o.name === a.name)) return { ok: false, error: `Adapter "${a.name}" is listed twice.` }
    let scale = 1
    if (a.scale !== undefined) {
      if (typeof a.scale !== 'number' || !Number.isFinite(a.scale) || a.scale < MIN_ADAPTER_SCALE || a.scale > MAX_ADAPTER_SCALE) {
        return { ok: false, error: `The strength of "${a.name}" must be a number from ${MIN_ADAPTER_SCALE} to ${MAX_ADAPTER_SCALE}.` }
      }
      scale = clampScale(a.scale)
    }
    out.push({ name: a.name, scale })
  }
  return { ok: true, adapters: out }
}

/** The names of a model's adapter choices (files with its architecture), as the API lists them. */
export function choiceNames(model: ModelEntry, adapters: readonly AdapterEntry[]): string[] {
  return adapterChoices(model, [...adapters]).map((a) => a.name)
}

/**
 * The library adapters the names mean, as load settings. A name that two choices share is refused (it would be a guess),
 * and so is one that is gone from the library.
 */
export function overrideToLoad(
  adapters: { name: string; scale: number }[],
  model: ModelEntry,
  entries: readonly AdapterEntry[]
): { ok: true; load: LoadAdapter[] } | { ok: false; error: string } {
  const choices = adapterChoices(model, [...entries])
  const load: LoadAdapter[] = []
  for (const a of adapters) {
    const hits = choices.filter((c) => c.name === a.name)
    if (!hits.length) return { ok: false, error: `The adapter "${a.name}" is not one of ${model.name}'s adapter choices (any more).` }
    if (hits.length > 1) return { ok: false, error: `Two adapter files are called "${a.name}" (${hits.map((h) => h.id).join(', ')}); rename one so the name is unique.` }
    load.push({ id: hits[0].id, scale: a.scale })
  }
  return { ok: true, load }
}

/** Whether a loaded instance's adapters are exactly the override (names and strengths, in order). */
export const loadedMatches = (loaded: InstanceAdapter[] | undefined, adapters: { name: string; scale: number }[]): boolean =>
  sameBatchAdapters(batchAdapters(loaded), batchAdapters(adapters))

/** What settleAdapters needs of the app. */
export interface SettleDeps {
  /** The model's instances on this PC that are loading or ready. */
  loaded(modelId: string): { instanceId: string; adapters: InstanceAdapter[] }[]
  /** The adapters the model's saved settings (in RE mode) would load. */
  saved(modelId: string): { name: string; scale: number }[]
  unload(instanceId: string): Promise<void>
}

/**
 * After an API run: unloads the model when what it has loaded differs from its saved settings, so a model loaded with
 * the run's adapters never stays up under settings that do not describe it. A model loaded as its settings say stays.
 * Resolves how many instances were unloaded.
 */
export async function settleAdapters(modelId: string, d: SettleDeps): Promise<number> {
  const saved = d.saved(modelId)
  const odd = d.loaded(modelId).filter((i) => !loadedMatches(i.adapters, saved))
  for (const i of odd) await d.unload(i.instanceId)
  return odd.length
}

/** What loadWithOverride needs of the app. */
export interface OverrideDeps {
  /**
   * Loads the model with this config. The instance manager answers with the instance that is already loaded when its
   * config is exactly this one, and reloads the model otherwise.
   */
  load(config: LoadConfig): Promise<LoadedInstance>
  /** The model's saved load settings for the mode the run uses; read, never written. */
  base(): LoadConfig
  adapters(): readonly AdapterEntry[]
}

/**
 * The model ready with the run's adapters ([] = none) on top of its saved settings (plus the parallel/context load a
 * run asks for): always one load of that exact config, so both arms of a comparison run with the same settings
 * whatever was loaded before (a chat's load with another context, say); the instance manager reuses an instance
 * whose config is already exactly this. The saved settings are never changed: the override lives only in the instance
 * and the run. Throws a sentence when an adapter is not usable or the model came up without all of them (the load
 * skips a file it cannot pass to llama-server).
 */
export async function loadWithOverride(
  model: ModelEntry,
  adapters: { name: string; scale: number }[],
  load: { parallel: number; contextLength: number } | null,
  d: OverrideDeps
): Promise<LoadedInstance> {
  const wanted = overrideToLoad(adapters, model, d.adapters())
  if (!wanted.ok) throw new Error(wanted.error)
  const inst = await d.load({ ...d.base(), ...(load ?? {}), adapters: wanted.load })
  if (!loadedMatches(inst.adapters, adapters)) throw new Error('The adapters could not all be loaded (see the model log). The run did not start.')
  return inst
}
