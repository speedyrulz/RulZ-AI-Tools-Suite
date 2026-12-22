// Sample grids (milestone 6): render a merge at several values of one setting, for 1 to 4 prompts, with the user's own
// ComfyUI workflow as the template. Nothing is saved as a model file: each cell builds the merge inside the prompt
// (loaders -> merge nodes -> LoRAs) and feeds it to the template's sampler in place of the template's own model loader.
// A sweep may vary a second setting (axisY): then every prompt or seed is a page of X across and Y down.
import type { MergeRecipe } from './merge'

export const GRID_MIN_VALUES = 2
export const GRID_MAX_VALUES = 8
export const GRID_MAX_PROMPTS = 4
/** Longest prompt text accepted (characters). */
export const GRID_PROMPT_MAX = 2000
/** Above this many cells the app asks before it starts. The most a sweep can have is 8 x 8 x 4 = 256. */
export const GRID_ASK_CELLS = 64
/** Newest grid.json layout this app reads and writes (see gridRecordVersion). */
export const GRID_VERSION = 2

/**
 * The swept setting.
 * - ratio: MergeRecipe.ratio (weighted, blocks: the default share; values 0..1).
 * - multiplier: MergeRecipe.multiplier (addDifference only; values 0..2).
 * - loraStrength: MergeRecipe.loras[loraIndex].strength (any mode with LoRAs; values -10..10). For checkpoints the
 *   clip strength is left as it is in the recipe.
 * - blockRatio: MergeRecipe.blocks[k] for every k in blockKeys (mode blocks only; values 0..1). The other blocks keep their
 *   own value, or the ratio.
 * - modelFile: one diffusion-model file per column, no merge (e.g. a model and its quantized copies). The template's
 *   UNETLoader is pointed at each file; the recipe's merge, sources and LoRAs are ignored (the request still carries a
 *   recipe for the shape). `values` are the column indexes 0..n-1. Never together with a second setting.
 */
export type GridAxisKind = 'ratio' | 'multiplier' | 'loraStrength' | 'modelFile' | 'blockRatio'

export interface GridAxis {
  kind: GridAxisKind
  /** loraStrength only: index into recipe.loras. */
  loraIndex: number | null
  /** GRID_MIN_VALUES..GRID_MAX_VALUES values, in column order (rounded to 4 decimals by the app). modelFile: 0..n-1. */
  values: number[]
  /** modelFile only: GRID_MIN_VALUES..GRID_MAX_VALUES distinct files relative to <models>/diffusion_models, in column
   *  order (values[i] === i). */
  models?: string[]
  /** blockRatio only: 1 or more distinct inputs of the block merge node that take the value. */
  blockKeys?: string[]
}

/** What the app found in a template workflow (API format, as saved by ComfyUI's "Export (API)"). */
export interface GridTemplateInfo {
  /** Windows path of the JSON file. */
  path: string
  /** File name for display. */
  name: string
  /** null when the template is usable. */
  error: string | null
  warnings: string[]
  /** Node id and class of the model loader the merge replaces (UNETLoader or CheckpointLoaderSimple), or null. */
  modelLoader: { id: string; classType: string } | null
  /** Node id + input name that receives the positive prompt text, or null. */
  promptInput: { id: string; input: string; classType: string } | null
  /** Node ids + input names holding a seed (seed / noise_seed), all set to the grid's seed. */
  seedInputs: Array<{ id: string; input: string }>
  /** Image output nodes (SaveImage / PreviewImage); SaveImage nodes are turned into PreviewImage for grid cells. */
  imageOutputs: string[]
  /** The template's own prompt text (shown as the first prompt by default), or null. */
  defaultPrompt: string | null
}

/**
 * What the rows are (with a second setting: what the pages are, each page holding one row per axisY value).
 * - prompts: one row per prompt (1..GRID_MAX_PROMPTS), every cell uses `seed`.
 * - seeds: one row per seed in `seeds` (1..GRID_MAX_SEEDS), every cell uses `prompts[0]` (exactly one prompt).
 * Grids saved before 0.6.0 have no `rowKind`: read them as 'prompts'.
 */
export type GridRowKind = 'prompts' | 'seeds'

export const GRID_MAX_SEEDS = 4

export interface GridRequest {
  /** The merge (as on the Merge page). mode 'bake' is allowed (A + LoRAs). outputName is ignored. */
  recipe: MergeRecipe
  axis: GridAxis
  /** A second setting to vary, down the page. Absent: one setting (every grid before 0.22.0). Never kind 'modelFile', and
   *  axis is then not 'modelFile' either; axisPairProblem says which pairs work. */
  axisY?: GridAxis
  /** Absent means 'prompts' (grids from 0.5.0). */
  rowKind?: GridRowKind
  /** rowKind 'prompts': 1..GRID_MAX_PROMPTS non-empty prompts, rows in order. rowKind 'seeds': exactly 1 prompt. */
  prompts: string[]
  /** rowKind 'prompts': the seed of every cell. rowKind 'seeds': ignored (kept for display). 0..2^53-1 (integer). */
  seed: number
  /** rowKind 'seeds' only: 1..GRID_MAX_SEEDS distinct seeds, rows in order (integers 0..2^53-1). */
  seeds?: number[]
  /** Windows path of the template JSON (must have loaded without error). */
  templatePath: string
}

export type GridStatus = 'running' | 'done' | 'error' | 'cancelled'

export interface GridCell {
  /** Column (value index) and row. Without axisY the row is the prompt or seed index; with it, row = page * (number of Y
   *  values) + Y index, where page is the prompt or seed index (gridRowParts, gridRowOf). */
  col: number
  row: number
  status: 'pending' | 'running' | 'done' | 'error' | 'cancelled'
  /** File name of the cell image inside the grid folder, once done. */
  file: string | null
  error: string | null
  /** Seconds the cell took on the server (queue to done), once done. */
  seconds: number | null
}

export interface GridJob {
  id: string
  request: GridRequest
  /** Template file name (the template itself is copied into the grid folder as template.json). */
  templateName: string
  status: GridStatus
  serverUrl: string
  own: boolean
  createdAt: number
  finishedAt: number | null
  /** values.length * gridRowCount(request) cells, row-major (row 0 first). */
  cells: GridCell[]
  /** Progress of the running cell from the websocket. */
  progress: { node: string | null; value: number; max: number } | null
  error: string | null
  /** Cells the user starred on the Results page (absent in grids from 0.5.0 = none). Saved in grid.json. */
  favourites?: GridCellRef[]
}

export interface GridCellRef {
  col: number
  row: number
}

/** 'prompts' for requests without rowKind (0.5.0 grids). */
export function gridRowKind(req: GridRequest): GridRowKind {
  return req.rowKind === 'seeds' ? 'seeds' : 'prompts'
}

/** Number of pages: prompts or seeds. Without axisY every page is one row. */
export function gridPageCount(req: GridRequest): number {
  return gridRowKind(req) === 'seeds' ? (req.seeds ?? []).length : req.prompts.length
}

/** Rows per page: the Y values, or 1 without a second setting. */
export function gridYCount(req: GridRequest): number {
  return req.axisY ? req.axisY.values.length : 1
}

/** Number of rows over all pages. */
export function gridRowCount(req: GridRequest): number {
  return gridPageCount(req) * gridYCount(req)
}

/** The page (prompt or seed index) and Y index of a row. */
export function gridRowParts(req: GridRequest, row: number): { page: number; yi: number } {
  const ny = Math.max(1, gridYCount(req))
  return { page: Math.floor(row / ny), yi: row % ny }
}

/** The row of a page and Y index (the inverse of gridRowParts). */
export function gridRowOf(req: GridRequest, page: number, yi: number): number {
  return page * gridYCount(req) + yi
}

/** Prompt of a row. */
export function gridCellPrompt(req: GridRequest, row: number): string {
  return gridRowKind(req) === 'seeds' ? (req.prompts[0] ?? '') : (req.prompts[gridRowParts(req, row).page] ?? '')
}

/** Seed of a row. */
export function gridCellSeed(req: GridRequest, row: number): number {
  return gridRowKind(req) === 'seeds' ? (req.seeds?.[gridRowParts(req, row).page] ?? req.seed) : req.seed
}

/** Label of a page: the prompt, or "Seed 1234". */
export function gridPageLabel(req: GridRequest, page: number): string {
  const row = gridRowOf(req, page, 0)
  return gridRowKind(req) === 'seeds' ? `Seed ${gridCellSeed(req, row)}` : gridCellPrompt(req, row)
}

/** Row label for the grid: the prompt or "Seed 1234"; with a second setting its value, then the page when there are more. */
export function gridRowLabel(req: GridRequest, row: number): string {
  const { page, yi } = gridRowParts(req, row)
  if (!req.axisY) return gridPageLabel(req, page)
  const y = axisLabel(req.axisY, req.recipe, req.axisY.values[yi] ?? Number.NaN)
  return gridPageCount(req) > 1 ? `${y}, ${gridPageLabel(req, page)}` : y
}

/**
 * The `version` of a grid.json: 2 for a request that only an app from 0.22.0 on can show (a second setting, or blockRatio),
 * else undefined (the field is left out, as before). It is only a "too new" gate for readers: what a grid holds is read
 * from the request's own fields.
 */
export function gridRecordVersion(req: GridRequest): number | undefined {
  return req.axisY || req.axis.kind === 'blockRatio' ? GRID_VERSION : undefined
}

/** grid.json in each grid folder: the finished (or stopped) job, kept across sessions. */
export interface GridRecord {
  /** See gridRecordVersion. Absent in every one-setting grid. */
  version?: number
  app: 'RulZ Model Merger'
  appVersion: string
  serverVersion: string | null
  job: GridJob
}

/** Short name of a set of block inputs: "double_blocks.3", "double_blocks 0-9", "double_blocks (4)" or "12 blocks". */
export function blockKeysLabel(keys: string[]): string {
  const clean = keys.map((k) => k.replace(/[._]+$/, ''))
  if (clean.length <= 1) return clean[0] ?? 'no block'
  const parts = clean.map((k) => /^(.*?)[._]?(\d+)$/.exec(k))
  const group = parts[0]?.[1]
  if (!group || !parts.every((p) => p?.[1] === group)) return `${clean.length} blocks`
  const nums = parts.map((p) => Number(p?.[2])).sort((a, b) => a - b)
  const run = nums.every((n, i) => i === 0 || n === nums[i - 1] + 1)
  return run ? `${group} ${nums[0]}-${nums[nums.length - 1]}` : `${group} (${nums.length})`
}

/**
 * Why two settings cannot be varied together, or null. Both the page and the main process use it. It does not check the
 * settings on their own (mode, range, LoRA index).
 */
export function axisPairProblem(x: GridAxis, y: GridAxis): string | null {
  if (x.kind === 'modelFile' || y.kind === 'modelFile') return 'A Model file sweep cannot vary a second setting.'
  if (x.kind === 'loraStrength' && y.kind === 'loraStrength') {
    return x.loraIndex === y.loraIndex ? 'Choose two different LoRAs to vary.' : null
  }
  if (x.kind === 'blockRatio' && y.kind === 'blockRatio') {
    const have = new Set(x.blockKeys ?? [])
    return (y.blockKeys ?? []).some((k) => have.has(k)) ? 'The two settings share a block. Give each its own blocks.' : null
  }
  return x.kind === y.kind ? 'Choose two different settings to vary.' : null
}

/**
 * False when varying the ratio changes nothing: mode blocks, and every one of `inputs` has its own value on the Merge
 * page or is set by a blockRatio axis. Pass the inputs this model really has when they are known, else all of the node's.
 * The ratio also mixes the text encoders of two checkpoints (CLIPMergeSimple, see main/merge/graph.ts), so it always has an
 * effect for a checkpoint whose Text encoder choice is the merged one.
 */
export function ratioHasEffect(recipe: MergeRecipe, axes: GridAxis[], inputs: string[]): boolean {
  if (recipe.mode !== 'blocks' || inputs.length === 0) return true
  if (recipe.kind === 'checkpoint' && recipe.clip === 'merge' && recipe.b) return true
  const set = new Set([...Object.keys(recipe.blocks ?? {}), ...axes.flatMap((a) => (a.kind === 'blockRatio' ? (a.blockKeys ?? []) : []))])
  return inputs.some((k) => !set.has(k))
}

/** Label of an axis for column headers, e.g. "Ratio 0.25", "my_lora strength 0.8", "double_blocks 0-9 ratio 0.5". */
export function axisLabel(axis: GridAxis, recipe: MergeRecipe, value: number): string {
  const v = String(Math.round(value * 10000) / 10000)
  if (axis.kind === 'modelFile') {
    const m = axis.models?.[Math.round(value)] ?? ''
    return (m.split(/[\\/]/).pop() ?? m).replace(/\.safetensors$/i, '') || `Model ${Math.round(value) + 1}`
  }
  if (axis.kind === 'ratio') return `Ratio ${v}`
  if (axis.kind === 'multiplier') return `Multiplier ${v}`
  if (axis.kind === 'blockRatio') return `${blockKeysLabel(axis.blockKeys ?? [])} ratio ${v}`
  const l = axis.loraIndex !== null ? recipe.loras[axis.loraIndex] : undefined
  const name = l ? (l.name.split(/[\\/]/).pop() ?? l.name).replace(/\.safetensors$/i, '') : 'LoRA'
  return `${name} strength ${v}`
}

/** The recipe of one column: the base recipe with the axis value applied. */
export function recipeForValue(recipe: MergeRecipe, axis: GridAxis, value: number): MergeRecipe {
  if (axis.kind === 'modelFile') return recipe // the column's model is axis.models[value]; no merge
  if (axis.kind === 'ratio') return { ...recipe, ratio: value }
  if (axis.kind === 'multiplier') return { ...recipe, multiplier: value }
  if (axis.kind === 'blockRatio') {
    return { ...recipe, blocks: { ...recipe.blocks, ...Object.fromEntries((axis.blockKeys ?? []).map((k) => [k, value])) } }
  }
  return {
    ...recipe,
    loras: recipe.loras.map((l, i) => (i === axis.loraIndex ? { ...l, strength: value } : l))
  }
}

/** The recipe of one cell: the base recipe with the column's value and, with a second setting, the row's Y value. */
export function recipeForCell(req: GridRequest, cell: GridCellRef): MergeRecipe {
  const recipe = recipeForValue(req.recipe, req.axis, req.axis.values[cell.col])
  return req.axisY ? recipeForValue(recipe, req.axisY, req.axisY.values[gridRowParts(req, cell.row).yi]) : recipe
}
