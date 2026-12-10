// Checks for values that come from the renderer (or from files the user can edit). Each function returns a clean copy
// or throws an Error with a plain message; nothing here trusts a type, a range or a path.
import type { BatchRequest, JobSettings, LibraryQuery, ParamKey, SeedMode } from '@shared/types'

export const PARAM_KEYS: ParamKey[] = [
  'prompt', 'negative', 'seed', 'steps', 'guidance', 'sampler', 'scheduler', 'width', 'height', 'shift'
]
export const MODEL_FOLDERS = ['diffusion_models', 'text_encoders', 'vae', 'checkpoints', 'loras', 'upscale_models']
const SEED_MODES: SeedMode[] = ['random', 'fixed', 'increment']
const MAX_TEXT = 20_000

export function isRecord(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v)
}

export function text(v: unknown, what: string, max = 500, allowEmpty = false): string {
  if (typeof v !== 'string') throw new Error(`${what} must be text.`)
  if (v.length > max) throw new Error(`${what} is too long.`)
  if (!allowEmpty && v.trim() === '') throw new Error(`${what} must not be empty.`)
  return v
}

export function int(v: unknown, what: string, min: number, max: number): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) {
    throw new Error(`${what} must be a whole number from ${min} to ${max}.`)
  }
  return v
}

export function num(v: unknown, what: string, min: number, max: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) {
    throw new Error(`${what} must be a number from ${min} to ${max}.`)
  }
  return v
}

/** An id of a job, picture, batch: letters, digits and . _ - only. */
export function id(v: unknown, what = 'id'): string {
  const s = text(v, what, 120)
  if (!/^[A-Za-z0-9._-]+$/.test(s)) throw new Error(`${what} is not valid.`)
  return s
}

/** A server id: 'launcher:<profile name>' or 'manual:<url>'. */
export function serverId(v: unknown): string {
  const s = text(v, 'The server id', 400)
  if (!/^(launcher|manual):/.test(s)) throw new Error('The server id is not valid.')
  return s
}

export function stringList(v: unknown, what: string, maxItems: number, maxLen: number): string[] {
  if (!Array.isArray(v) || v.length > maxItems) throw new Error(`${what} must be a list of at most ${maxItems} items.`)
  return v.map((x) => text(x, `Each item of ${what}`, maxLen, true))
}

/** A file name relative to a ComfyUI model folder: no absolute path, no `..`, no drive letters. */
export function modelFile(v: unknown, what = 'The model file'): string {
  const s = text(v, what, 500)
  if (/^[\\/]/.test(s) || /^[A-Za-z]:/.test(s) || s.split(/[\\/]/).includes('..') || s.includes('\0')) {
    throw new Error(`${what} is not a valid file name.`)
  }
  return s
}

export function modelFolder(v: unknown): string {
  const s = text(v, 'The model folder', 40)
  if (!MODEL_FOLDERS.includes(s)) throw new Error(`Unknown model folder "${s}".`)
  return s
}

export function parseJobSettings(v: unknown): JobSettings {
  if (!isRecord(v)) throw new Error('The settings are missing.')
  const values: JobSettings['values'] = {}
  if (!isRecord(v.values)) throw new Error('The settings have no values.')
  for (const [k, val] of Object.entries(v.values)) {
    if (!PARAM_KEYS.includes(k as ParamKey)) throw new Error(`Unknown setting "${k}".`)
    if (typeof val === 'string') values[k as ParamKey] = text(val, k, MAX_TEXT, true)
    else if (typeof val === 'number' && Number.isFinite(val)) values[k as ParamKey] = val
    else throw new Error(`The value of ${k} must be text or a number.`)
  }
  const models: Record<string, string> = {}
  if (v.models !== undefined) {
    if (!isRecord(v.models)) throw new Error('The model choices are not valid.')
    for (const [slot, file] of Object.entries(v.models)) {
      models[text(slot, 'A model slot', 60)] = modelFile(file)
    }
  }
  const loras: JobSettings['loras'] = []
  if (v.loras !== undefined) {
    if (!Array.isArray(v.loras) || v.loras.length > 32) throw new Error('At most 32 LoRAs can be used.')
    for (const l of v.loras) {
      if (!isRecord(l)) throw new Error('A LoRA entry is not valid.')
      loras.push({
        file: modelFile(l.file, 'The LoRA file'),
        strength: num(l.strength, 'The LoRA strength', -20, 20),
        triggers: stringList(l.triggers ?? [], 'The trigger words', 50, 200)
      })
    }
  }
  return {
    recipeId: text(v.recipeId, 'The recipe id', 100),
    recipeVersion: int(v.recipeVersion, 'The recipe version', 0, 1_000_000),
    variantId: text(v.variantId, 'The variant id', 100),
    values,
    models,
    loras
  }
}

export function parseGpu(v: unknown): string {
  const s = text(v, 'The GPU choice', 400)
  if (s !== 'both') serverId(s)
  return s
}

export function parseBatchRequest(v: unknown): BatchRequest {
  if (!isRecord(v)) throw new Error('The batch request is missing.')
  const seedMode = v.seedMode
  if (typeof seedMode !== 'string' || !SEED_MODES.includes(seedMode as SeedMode)) throw new Error('Unknown seed mode.')
  return {
    settings: parseJobSettings(v.settings),
    count: int(v.count, 'The picture count', 1, 64),
    seedMode: seedMode as SeedMode,
    gpu: parseGpu(v.gpu)
  }
}

export function parseLibraryQuery(v: unknown): LibraryQuery {
  if (!isRecord(v)) throw new Error('The query is missing.')
  const q: LibraryQuery = {}
  for (const k of ['text', 'family', 'recipeId', 'lora', 'model', 'tag'] as const) {
    if (v[k] !== undefined && v[k] !== '') q[k] = text(v[k], k, 300, true)
  }
  if (v.minRating !== undefined) q.minRating = int(v.minRating, 'minRating', 0, 5)
  if (v.from !== undefined) q.from = num(v.from, 'from', 0, 1e15)
  if (v.to !== undefined) q.to = num(v.to, 'to', 0, 1e15)
  if (v.sort !== undefined) {
    if (v.sort !== 'newest' && v.sort !== 'oldest' && v.sort !== 'rating') throw new Error('Unknown sort order.')
    q.sort = v.sort
  }
  if (v.offset !== undefined) q.offset = int(v.offset, 'offset', 0, 10_000_000)
  if (v.limit !== undefined) q.limit = int(v.limit, 'limit', 1, 2000)
  return q
}
