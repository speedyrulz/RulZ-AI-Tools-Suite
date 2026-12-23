// Which tensors of the base model are combined, with which layers of the fine-tunes, and which are copied. Pure: works on
// the files' headers only.
import type { MergeSourceKind } from '@shared/merge'
import { comfyName, normalizeKeys } from '../merge/inspect'
import type { SafetensorsHeader, SafetensorsTensor } from '../models/safetensors'

/** One tensor of the result, in the base model's data order. This is also how the script gets it (job.json). */
export interface PlanTensor {
  key: string
  /** Its name in the contract (DARE's drops depend on it): ComfyUI's name of a diffusion-model layer, else the key. */
  name: string
  dtype: string
  shape: number[]
  /** The key of this layer in each fine-tune when it is combined; null when the base model's tensor is copied. */
  from: string[] | null
}

/** What does not fit in one fine-tune. */
export interface TuneFit {
  /** Diffusion-model layers (names) it lacks, or has in another shape. */
  missing: string[]
  otherShape: string[]
  /** Diffusion-model layers only it has. */
  extra: number
  /** A layer with a type that cannot be combined. */
  packed: { name: string; dtype: string } | null
  /** A name that two of its keys have. */
  double: string | null
}

export type TextEncoderPlan =
  /** No text encoder in the file, or a diffusion model, or the recipe keeps the base model's. */
  | { use: 'none' }
  | { use: 'combine' }
  /** It should be combined but cannot be: by whom (0 = base model, 1.. = fine-tune) and why. */
  | { use: 'kept'; because: TextEncoderReason[] }

/** One file that keeps the text encoder from being combined: the first tensor that decided it, and what is wrong with it. */
export interface TextEncoderReason {
  file: number
  why: 'missing' | 'otherShape' | 'packed'
  /** The key of that tensor in the base model. */
  tensor: string
  /** A plain phrase, e.g. "x.position_ids is stored as F16 in the base model and as I64 in fine-tune 1". */
  detail: string
}

/** All the reasons in one text; '' when the text encoder is not kept. */
export function textEncoderReason(te: TextEncoderPlan): string {
  return te.use === 'kept' ? te.because.map((b) => b.detail).join('; ') : ''
}

const who = (file: number): string => (file === 0 ? 'the base model' : `fine-tune ${file}`)
const shapeText = (s: number[]): string => `[${s.join(', ')}]`

export interface CombinePlan {
  tensors: PlanTensor[]
  /** How many of them are combined. */
  layers: number
  a: Pick<TuneFit, 'packed' | 'double'> & { tooLarge: string | null }
  tunes: TuneFit[]
  textEncoder: TextEncoderPlan
}

/** Bytes per value of the types that can be combined. */
export const COMBINE_WIDTH: Record<string, number> = { BF16: 2, F16: 2, F32: 4 }
/** A layer needs fewer values than this: DARE numbers them with 32 bits. */
const VALUES_MAX = 2 ** 32

const TEXT_ENCODER = /^(cond_stage_model|conditioner|text_encoders?)\./
// The image encoder and the VAE encoder of the video checkpoints (SVD) sit under "conditioner." too.
const NOT_TEXT = /^conditioner\.embedders\.\d+\.(open_clip|encoder)\./
// Only looked at in a file without a key prefix, where nothing else tells the diffusion model's layers apart.
const NOT_DIFFUSION = /^(first_stage_model|vae|audio_vae|vocoder|model_ema|pretransform|denoiser)\./
const SCHEDULE =
  /^(betas|alphas_cumprod(_prev)?|log_one_minus_alphas_cumprod|sqrt_(one_minus_|recipm1_|recip_)?alphas_cumprod|posterior_(variance|log_variance_clipped|mean_coef[12])|logvar|sigmas|scale_factor)$/

export const numel = (t: { shape: number[] }): number => t.shape.reduce((n, d) => n * d, 1)
const sameShape = (x: SafetensorsTensor, y: SafetensorsTensor): boolean => x.shape.length === y.shape.length && x.shape.every((d, i) => d === y.shape[i])
const isTextEncoder = (key: string): boolean => TEXT_ENCODER.test(key) && !NOT_TEXT.test(key)

/** combine: real numbers. packed: weights in a type that cannot be combined. other: whole numbers, copied. */
function typeOf(key: string, t: SafetensorsTensor): 'combine' | 'packed' | 'other' {
  if (COMBINE_WIDTH[t.dtype]) return 'combine'
  if (/^B?F/.test(t.dtype)) return 'packed'
  return key.endsWith('.weight') && t.shape.length >= 2 && /^[IU][48]$/.test(t.dtype) ? 'packed' : 'other'
}

interface Parts {
  /** ComfyUI's name -> key. */
  diffusion: Map<string, string>
  double: string | null
}

function partsOf(h: SafetensorsHeader): Parts {
  const { prefix, keys } = normalizeKeys(h)
  const out: Parts = { diffusion: new Map(), double: null }
  for (const k of keys.keys()) {
    if (prefix === '' && (TEXT_ENCODER.test(k) || NOT_DIFFUSION.test(k) || SCHEDULE.test(k))) continue
    const name = comfyName(k)
    if (out.diffusion.has(name)) out.double ??= name
    out.diffusion.set(name, prefix + k)
  }
  return out
}

/** The tensors in the order of their data (the order a file is written in). */
export function dataOrder(h: SafetensorsHeader): Array<[string, SafetensorsTensor]> {
  return Object.entries(h.tensors).sort(([, x], [, y]) => x.offsets[0] - y.offsets[0] || x.offsets[1] - y.offsets[1])
}

export function planCombine(kind: MergeSourceKind, textEncoder: 'combine' | 'a', a: SafetensorsHeader, tunes: SafetensorsHeader[]): CombinePlan {
  const partsA = partsOf(a)
  const partsT = tunes.map(partsOf)
  const nameOfKey = new Map([...partsA.diffusion].map(([name, key]) => [key, name]))
  const fits = partsT.map((p): TuneFit => ({
    missing: [],
    otherShape: [],
    extra: [...p.diffusion.keys()].filter((name) => !partsA.diffusion.has(name)).length,
    packed: null,
    double: p.double
  }))
  const out: CombinePlan = { tensors: [], layers: 0, a: { packed: null, double: partsA.double, tooLarge: null }, tunes: fits, textEncoder: { use: 'none' } }

  const order = dataOrder(a)
  const textKeys = kind === 'checkpoint' && textEncoder === 'combine' ? order.filter(([key, t]) => isTextEncoder(key) && !nameOfKey.has(key) && typeOf(key, t) !== 'other') : []
  if (textKeys.length) {
    const because: Extract<TextEncoderPlan, { use: 'kept' }>['because'] = []
    const firstPacked = textKeys.find(([key, t]) => typeOf(key, t) === 'packed')
    if (firstPacked) {
      const [key, t] = firstPacked
      because.push({ file: 0, why: 'packed', tensor: key, detail: `${key} is stored as ${t.dtype} in the base model, which cannot be combined` })
    }
    tunes.forEach((h, i) => {
      const file = i + 1
      const missing = textKeys.find(([key]) => !h.tensors[key])
      if (missing) {
        because.push({ file, why: 'missing', tensor: missing[0], detail: `${missing[0]} is missing in ${who(file)}` })
        return
      }
      const other = textKeys.find(([key, t]) => !sameShape(t, h.tensors[key]))
      if (other) {
        const [key, t] = other
        because.push({ file, why: 'otherShape', tensor: key, detail: `${key} has the shape ${shapeText(t.shape)} in the base model and ${shapeText(h.tensors[key].shape)} in ${who(file)}` })
        return
      }
      const type = textKeys.find(([key]) => typeOf(key, h.tensors[key]) !== 'combine')
      if (type) {
        const [key, t] = type
        because.push({ file, why: 'packed', tensor: key, detail: `${key} is stored as ${t.dtype} in the base model and as ${h.tensors[key].dtype} in ${who(file)}` })
      }
    })
    out.textEncoder = because.length ? { use: 'kept', because } : { use: 'combine' }
  }
  const combineText = new Set(out.textEncoder.use === 'combine' ? textKeys.map(([key]) => key) : [])

  for (const [key, t] of order) {
    const layer = nameOfKey.get(key)
    const item: PlanTensor = { key, name: layer ?? key, dtype: t.dtype, shape: t.shape, from: null }
    out.tensors.push(item)
    if (numel(t) === 0) continue
    if (combineText.has(key)) item.from = tunes.map(() => key)
    else if (layer !== undefined) {
      const type = typeOf(key, t)
      if (type === 'packed') out.a.packed ??= { name: layer, dtype: t.dtype }
      if (type !== 'combine') continue
      item.from = partsT.map((p, i) => {
        const theirs = p.diffusion.get(layer)
        const u = theirs === undefined ? undefined : tunes[i].tensors[theirs]
        if (theirs === undefined || !u) fits[i].missing.push(layer)
        else if (typeOf(theirs, u) !== 'combine') fits[i].packed ??= { name: layer, dtype: u.dtype }
        else if (!sameShape(t, u)) fits[i].otherShape.push(layer)
        return theirs ?? ''
      })
    }
    if (item.from) {
      out.layers++
      if (numel(t) >= VALUES_MAX) out.a.tooLarge ??= layer ?? key
    }
  }
  return out
}
