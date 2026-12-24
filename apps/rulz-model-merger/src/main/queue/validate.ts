// Shape checks for the recipes of queued jobs: data from the renderer and from queue.json is not trusted. Each function
// builds a new recipe from the known fields only (a hostile extra key is dropped, never copied) and throws a plain message
// when a field has the wrong shape. They check shape, not rules: whether a name exists, a rank is in range or a file fits is
// the service's own check when the job starts.
import { COMBINE_MAX_TUNES, type CombineMethod, type CombineRecipe } from '@shared/combine'
import type { ExtractRecipe } from '@shared/extract'
import { GRID_MAX_PROMPTS, GRID_MAX_SEEDS, GRID_MAX_VALUES, GRID_PROMPT_MAX, type GridAxis, type GridAxisKind, type GridCard, type GridRequest, type GridRowKind, type GridTwoGpus } from '@shared/grid'
import type { LoraMergeDtype, LoraMergeMode, LoraMergeRecipe } from '@shared/loraMerge'
import { MAX_LORA_MERGE_INPUTS, loraBlocksField, loraBlocksProblem } from '@shared/loraMerge'
import { MAX_LORAS, type ClipChoice, type LoraEntry, type MergeMode, type MergeRecipe, type MergeSourceKind, type UnetDtype, type VaeChoice } from '@shared/merge'
import { QUANT_QUEUE_NO_RENTAL, QUICK_QUANT_FORMATS, type QuantMixBuildRequest, type QuickQuantRecipe } from '@shared/quant'
import type { QueuePlace, QueueTarget } from '@shared/queue'

const NAME_MAX = 2_000
const LIST_MAX = 64
const KEYS_MAX = 1_000

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

export const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)

function fail(message: string): never {
  throw new Error(message)
}

function obj(v: unknown, what: string): Record<string, unknown> {
  return isObj(v) ? v : fail(`${what} is not valid.`)
}

function text(v: unknown, what: string, max = NAME_MAX): string {
  if (typeof v !== 'string') return fail(`${what} must be text.`)
  if (v.length > max) return fail(`${what} is too long.`)
  if (v.includes('\0')) return fail(`${what} is not valid.`)
  return v
}

function textOrNull(v: unknown, what: string, max = NAME_MAX): string | null {
  return v === null || v === undefined ? null : text(v, what, max)
}

function finite(v: unknown, what: string): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fail(`${what} must be a number.`)
}

function oneOf<T extends string>(v: unknown, list: readonly T[], what: string): T {
  return typeof v === 'string' && (list as readonly string[]).includes(v) ? (v as T) : fail(`${what} is not valid.`)
}

function array(v: unknown, what: string, max = LIST_MAX): unknown[] {
  if (!Array.isArray(v)) return fail(`${what} must be a list.`)
  if (v.length > max) return fail(`${what} is too long.`)
  return v
}

// Each list is a Record over its union type, so a member added to the type later is a compile error here, not a silent refusal.
const keysOf = <T extends string>(r: Record<T, true>): readonly T[] => Object.keys(r) as T[]
const MODES = keysOf<MergeMode>({ weighted: true, addDifference: true, blocks: true, bake: true })
const KINDS = keysOf<MergeSourceKind>({ checkpoint: true, diffusion: true })
const CLIPS = keysOf<ClipChoice>({ merge: true, a: true, b: true })
const VAES = keysOf<VaeChoice>({ a: true, b: true })
const DTYPES = keysOf<UnetDtype>({ default: true, fp8_e4m3fn: true, fp8_e4m3fn_fast: true, fp8_e5m2: true })

export function validateMergeRecipe(v: unknown): MergeRecipe {
  const r = obj(v, 'The merge recipe')
  const blocksIn = obj(r.blocks ?? {}, 'The block values')
  const blocks: Record<string, number> = {}
  const keys = Object.keys(blocksIn)
  if (keys.length > KEYS_MAX) fail('The block values are too many.')
  for (const k of keys) {
    if (FORBIDDEN_KEYS.has(k)) fail('The block values are not valid.')
    blocks[k] = finite(blocksIn[k], 'A block value')
  }
  const loras: LoraEntry[] = array(r.loras ?? [], 'The LoRA list', MAX_LORAS).map((l) => {
    const e = obj(l, 'A LoRA')
    return { name: text(e.name, 'A LoRA name'), strength: finite(e.strength, 'A LoRA strength'), clipStrength: finite(e.clipStrength, 'A LoRA clip strength') }
  })
  return {
    kind: oneOf(r.kind, KINDS, 'The file type'),
    mode: oneOf(r.mode, MODES, 'The merge mode'),
    a: text(r.a, 'Model A'),
    b: text(r.b, 'Model B'),
    c: textOrNull(r.c, 'Model C'),
    ratio: finite(r.ratio, 'The ratio'),
    multiplier: finite(r.multiplier, 'The multiplier'),
    blockNode: textOrNull(r.blockNode, 'The block node'),
    blocks,
    clip: oneOf(r.clip, CLIPS, 'The text encoder choice'),
    vae: oneOf(r.vae, VAES, 'The VAE choice'),
    weightDtype: oneOf(r.weightDtype, DTYPES, 'The weight type'),
    outputName: text(r.outputName, 'The output name'),
    loras
  }
}

const LORA_MODES = keysOf<LoraMergeMode>({ concat: true, shrink: true })
const LORA_DTYPES = keysOf<LoraMergeDtype>({ source: true, bf16: true, fp16: true, fp32: true })

export function validateLoraMergeRecipe(v: unknown): LoraMergeRecipe {
  const r = obj(v, 'The LoRA merge recipe')
  return {
    inputs: array(r.inputs, 'The LoRA list', MAX_LORA_MERGE_INPUTS).map((i) => {
      const e = obj(i, 'A LoRA')
      const input = { name: text(e.name, 'A LoRA name'), weight: finite(e.weight, 'A LoRA weight') }
      const blocks = loraBlocksProblem(e.blocks)
      if (blocks !== null) fail(blocks)
      return { ...input, ...loraBlocksField(e.blocks as Record<string, number> | null | undefined) }
    }),
    mode: oneOf(r.mode, LORA_MODES, 'The merge mode'),
    rank: finite(r.rank, 'The rank'),
    dtype: oneOf(r.dtype, LORA_DTYPES, 'The data type'),
    outputName: text(r.outputName, 'The output name')
  }
}

export function validateExtractRecipe(v: unknown): ExtractRecipe {
  const r = obj(v, 'The extract recipe')
  return {
    kind: oneOf(r.kind, KINDS, 'The file type'),
    a: text(r.a, 'Model A'),
    b: text(r.b, 'Model B'),
    rank: finite(r.rank, 'The rank'),
    outputName: text(r.outputName, 'The output name')
  }
}

const COMBINE_METHODS = keysOf<CombineMethod>({ ties: true, dare: true })
const TEXT_ENCODERS = keysOf<CombineRecipe['textEncoder']>({ combine: true, a: true })

export function validateCombineRecipe(v: unknown): CombineRecipe {
  const r = obj(v, 'The recipe')
  return {
    kind: oneOf(r.kind, KINDS, 'The file type'),
    a: text(r.a, 'The base model'),
    tunes: array(r.tunes, 'The list of fine-tunes', COMBINE_MAX_TUNES).map((t) => {
      const e = obj(t, 'A fine-tune')
      return { name: text(e.name, 'The name of a fine-tune'), weight: finite(e.weight, 'The weight of a fine-tune') }
    }),
    method: oneOf(r.method, COMBINE_METHODS, 'The method'),
    keep: finite(r.keep, 'The share TIES keeps'),
    drop: finite(r.drop, 'The share DARE drops'),
    seed: finite(r.seed, 'The seed'),
    textEncoder: oneOf(r.textEncoder, TEXT_ENCODERS, 'The text encoder choice'),
    outputName: text(r.outputName, 'The output name')
  }
}

/** Quantize jobs in the queue run on this PC. A recipe that asks for a vast.ai rental (target "vast") is refused with the plain text. */
function noVast(r: Record<string, unknown>): void {
  if (r.target === 'vast') fail(QUANT_QUEUE_NO_RENTAL)
}

export function validateQuickQuantRecipe(v: unknown): QuickQuantRecipe {
  const r = obj(v, 'The quantize recipe')
  noVast(r)
  return {
    source: text(r.source, 'The source file'),
    format: oneOf(r.format, QUICK_QUANT_FORMATS, 'The format'),
    outputName: text(r.outputName, 'The output name')
  }
}

export function validateMixBuildRequest(v: unknown): QuantMixBuildRequest {
  const r = obj(v, 'The mix build')
  noVast(r)
  return { reportId: text(r.reportId, 'The report'), mixId: text(r.mixId, 'The mix'), outputName: text(r.outputName, 'The output name') }
}

const AXIS_KINDS = keysOf<GridAxisKind>({ ratio: true, multiplier: true, loraStrength: true, modelFile: true, blockRatio: true, loraFile: true })
const ROW_KINDS = keysOf<GridRowKind>({ prompts: true, seeds: true })

function strings(v: unknown, what: string, max: number): string[] {
  return array(v, what, max).map((s) => {
    const t = text(s, what)
    if (FORBIDDEN_KEYS.has(t)) fail(`${what} is not valid.`)
    return t
  })
}

function validateAxis(v: unknown, what: string): GridAxis {
  const a = obj(v, what)
  const axis: GridAxis = {
    kind: oneOf(a.kind, AXIS_KINDS, `The kind of ${what}`),
    loraIndex: a.loraIndex === null || a.loraIndex === undefined ? null : finite(a.loraIndex, 'The LoRA number'),
    values: array(a.values, `The values of ${what}`, GRID_MAX_VALUES).map((x) => finite(x, 'A value'))
  }
  if (a.models !== undefined) axis.models = array(a.models, 'The model files', GRID_MAX_VALUES).map((m) => text(m, 'A model file'))
  if (a.blockKeys !== undefined) axis.blockKeys = strings(a.blockKeys, 'The blocks', KEYS_MAX)
  if (a.loraFiles !== undefined) axis.loraFiles = array(a.loraFiles, 'The LoRA files', GRID_MAX_VALUES).map((f) => text(f, 'A LoRA file'))
  if (a.extraSlot !== undefined) {
    // Told, not guessed: without it the extra LoRA would be put on the Merge page.
    if (a.extraSlot !== true) return fail('The extra LoRA of the sweep is not valid.')
    axis.extraSlot = true
  }
  return axis
}

function validateCard(v: unknown, what: string): GridCard {
  const c = obj(v, what)
  const index = finite(c.index, `The number of ${what}`)
  if (!Number.isInteger(index) || index < 0) return fail(`The number of ${what} is not valid.`)
  return { index, name: text(c.name, `The name of ${what}`) }
}

function validateTwoGpus(v: unknown): GridTwoGpus {
  const t = obj(v, 'The choice of two cards')
  // Told, not guessed: a sweep must never quietly become another one than the user added.
  if (typeof t.references !== 'boolean') return fail('The choice of two cards is not valid.')
  return {
    first: validateCard(t.first, 'the first card'),
    second: validateCard(t.second, 'the second card'),
    confirmed: strings(t.confirmed, 'The confirmed warnings', 50),
    references: t.references
  }
}

export function validateGridRequest(v: unknown): GridRequest {
  const r = obj(v, 'The sweep')
  const req: GridRequest = {
    recipe: validateMergeRecipe(r.recipe),
    axis: validateAxis(r.axis, 'the first setting'),
    prompts: array(r.prompts, 'The prompts', GRID_MAX_PROMPTS).map((p) => text(p, 'A prompt', GRID_PROMPT_MAX)),
    seed: finite(r.seed, 'The seed'),
    templatePath: text(r.templatePath, 'The workflow path')
  }
  if (r.axisY !== undefined && r.axisY !== null) req.axisY = validateAxis(r.axisY, 'the second setting')
  if (r.rowKind !== undefined) req.rowKind = oneOf(r.rowKind, ROW_KINDS, 'The kind of rows')
  if (r.seeds !== undefined) req.seeds = array(r.seeds, 'The seeds', GRID_MAX_SEEDS).map((s) => finite(s, 'A seed'))
  if (r.twoGpus !== undefined && r.twoGpus !== null) req.twoGpus = validateTwoGpus(r.twoGpus)
  if (r.clips !== undefined) {
    if (typeof r.clips !== 'boolean') fail('The setting for video clips is not valid.')
    req.clips = r.clips as boolean
  }
  return req
}

export function validateTarget(v: unknown): QueueTarget | null {
  if (v === null || v === undefined) return null
  const t = obj(v, 'The target')
  if (t.mode === 'own') return { mode: 'own' }
  if (t.mode === 'url') return { mode: 'url', url: text(t.url, 'The server address', 2000) }
  return fail('The target is not valid.')
}

/** The folders a job was added under. A `distro` field of an old file is ignored (it is not copied). */
export function validatePlace(v: unknown): QueuePlace | null {
  if (v === null || v === undefined) return null
  const w = obj(v, 'The folder settings')
  return { comfyDir: text(w.comfyDir, 'The ComfyUI folder'), modelsDir: text(w.modelsDir, 'The models folder') }
}

/** Text without a leading byte order mark. */
export const withoutBom = (text: string): string => (text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)

/** JSON with every object's keys sorted, so equal data gives equal text whatever the key order. */
export function stableStringify(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(stableStringify).join(',')}]`
  if (isObj(v)) {
    return `{${Object.keys(v)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${stableStringify(v[k])}`)
      .join(',')}}`
  }
  return JSON.stringify(v) ?? 'null'
}
