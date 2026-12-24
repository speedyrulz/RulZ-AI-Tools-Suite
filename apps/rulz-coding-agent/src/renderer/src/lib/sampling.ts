import type { AppSettings, SamplingSettings } from '@shared/types'

export type SamplingMap = AppSettings['modelSampling']

/** The settings that only take whole numbers: a value like 40.5 would be thrown away when it is saved. */
const WHOLE = new Set<keyof SamplingSettings>(['topK', 'maxOutputTokens', 'thinkingBudget'])

/** `all` with one model's setting changed; undefined or empty takes the setting out, and a model with none left goes too. */
export function withSampling<K extends keyof SamplingSettings>(all: SamplingMap, model: string, key: K, v: SamplingSettings[K] | undefined): SamplingMap {
  const own: SamplingSettings = { ...all[model] }
  if (v === undefined || v === '') delete own[key]
  else own[key] = typeof v === 'number' && WHOLE.has(key) ? (Math.round(v) as typeof v) : v
  const { [model]: _old, ...rest } = all
  return Object.keys(own).length ? { ...rest, [model]: own } : rest
}

/**
 * Saves changes to the sampling settings. A save replaces the whole map, so each change is built from what the main
 * process has when it is sent, not from the window's copy: that one is old while an earlier change is being written
 * to disk, and after a change made on the phone. The next change waits only until this one is sent, not for the
 * disk: the main process uses new settings at once and writes them afterwards.
 */
export function samplingSaver(
  latest: () => Promise<AppSettings>,
  save: (patch: Partial<AppSettings>) => Promise<unknown>,
  onError: (e: unknown) => void
): (change: (all: SamplingMap) => SamplingMap) => Promise<void> {
  let queue = Promise.resolve()
  return (change) =>
    (queue = queue
      .then(async () => {
        const { modelSampling } = await latest()
        save({ modelSampling: change(modelSampling) }).catch(onError)
      })
      // Caught here, so a failed change never blocks the ones after it.
      .catch(onError))
}
