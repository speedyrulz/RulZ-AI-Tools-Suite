// Sample grids (milestone 6): render a merge at several values of one setting, for 1 to 4 prompts, with the user's own
// ComfyUI workflow as the template. Nothing is saved as a model file: each cell builds the merge inside the prompt
// (loaders -> merge nodes -> LoRAs) and feeds it to the template's sampler in place of the template's own model loader.
// A sweep may vary a second setting (axisY): then every prompt or seed is a page of X across and Y down.
import type { MergeRecipe } from './merge'

/** The error for a grid whose folder is gone (deleted outside the app, say). */
export const GRID_UNKNOWN = 'That grid is not known.'

export const GRID_MIN_VALUES = 2
export const GRID_MAX_VALUES = 8
export const GRID_MAX_PROMPTS = 4
/** Longest prompt text accepted (characters). */
export const GRID_PROMPT_MAX = 2000
/** Above this many cells the app asks before it starts. The most a sweep can have is 8 x 8 x 4 = 256. */
export const GRID_ASK_CELLS = 64
/** Newest grid.json layout of a sweep on one card (see gridRecordVersion). */
export const GRID_VERSION = 2
/** The layout of a sweep that ran on two cards. Apps before 0.32.0 hide it: they would render its references on one card. */
export const GRID_TWO_GPU_VERSION = 3
/** The layout of a sweep over LoRA files, on one card or two. Apps before it hide the sweep: they cannot name its columns. */
export const GRID_LORA_FILE_VERSION = 4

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
 * - loraFile: one LoRA file per column in the place of MergeRecipe.loras[loraIndex] (e.g. the epochs of one LoRA); the slot
 *   keeps its strengths. `values` are the column indexes 0..n-1. Only as the first setting. The slot's own name in the
 *   recipe is not used, only kept, so that the merge can be put back as it was.
 */
export type GridAxisKind = 'ratio' | 'multiplier' | 'loraStrength' | 'modelFile' | 'blockRatio' | 'loraFile'

/** A setting whose columns are files, not numbers on a scale: there is nothing in between two of them. */
export function isFileAxis(kind: GridAxisKind): boolean {
  return kind === 'modelFile' || kind === 'loraFile'
}

export interface GridAxis {
  kind: GridAxisKind
  /** loraStrength and loraFile only: index into recipe.loras. */
  loraIndex: number | null
  /** GRID_MIN_VALUES..GRID_MAX_VALUES values, in column order (rounded to 4 decimals by the app). modelFile, loraFile: 0..n-1. */
  values: number[]
  /** modelFile only: GRID_MIN_VALUES..GRID_MAX_VALUES distinct files relative to <models>/diffusion_models, in column
   *  order (values[i] === i). */
  models?: string[]
  /** blockRatio only: 1 or more distinct inputs of the block merge node that take the value. */
  blockKeys?: string[]
  /** loraFile only: GRID_MIN_VALUES..GRID_MAX_VALUES distinct names from the server's LoRA list, in its own spelling and in
   *  column order (values[i] === i). */
  loraFiles?: string[]
  /** loraFile only: the slot (then the last one) is not on the Merge page. The sweep form added it to this request's recipe,
   *  with one strength for both the model and the text encoder. */
  extraSlot?: true
}

/** The video of a workflow that makes more than one frame: what its clip is made from. */
export interface GridClipInfo {
  /** The node output that holds the frames, the ones the still image is the first of. */
  frames: [string, number]
  /** Frames per second, from the workflow's own video node; GRID_CLIP_FPS when that does not say it (`fpsAssumed`). */
  fps: number
  fpsAssumed: boolean
  /** The node output the rate comes from, when that is no number the app can read (`fpsAssumed` then). A server that says it
   *  is one CreateVideo takes gets the link itself. */
  fpsLink?: [string, number]
  /** The node output that holds the sound, or null. */
  audio: [string, number] | null
}

/** The frame rate of a clip whose workflow names none. */
export const GRID_CLIP_FPS = 24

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
  /** Only for a workflow that makes video (more than one frame). */
  clip?: GridClipInfo
}

/**
 * What the rows are (with a second setting: what the pages are, each page holding one row per axisY value).
 * - prompts: one row per prompt (1..GRID_MAX_PROMPTS), every cell uses `seed`.
 * - seeds: one row per seed in `seeds` (1..GRID_MAX_SEEDS), every cell uses `prompts[0]` (exactly one prompt).
 * Grids saved before 0.6.0 have no `rowKind`: read them as 'prompts'.
 */
export type GridRowKind = 'prompts' | 'seeds'

export const GRID_MAX_SEEDS = 4

/** One graphics card, by nvidia-smi's index (PCI bus order) and name. */
export interface GridCard {
  index: number
  name: string
}

/** A sweep on both cards: every page (prompt or seed) is rendered whole on one card. */
export interface GridTwoGpus {
  /** The card of the app's own running server. It must still be that card when the sweep starts. */
  first: GridCard
  /** The other card. The app starts a second server on it for this sweep and stops it afterwards. */
  second: GridCard
  /** Codes of the 'confirm' issues of grid:checkTwoGpus the user agreed to. */
  confirmed: string[]
  /** Also render Model A alone for every page, on the page's own card, at the end (not for a Model file sweep). It cannot be
   *  rendered later. */
  references: boolean
}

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
  /** Render on two cards. Absent: one card (the connected server), as every sweep before 0.32.0. */
  twoGpus?: GridTwoGpus
  /** "Keep video clips": a video workflow also keeps the clip next to each image. Absent: without clips, as every older sweep. */
  clips?: boolean
}

export type GridStatus = 'running' | 'done' | 'error' | 'cancelled'

/** The clip next to a cell's image. An extra: the image is there without it. */
export interface GridCellClip {
  /** File name inside the grid folder, always the cell's own (gridClipName). */
  file: string
  bytes: number
  /** The file has a sound track. */
  sound?: true
}

/** The only name a cell's clip can have. */
export const gridClipName = (cell: { col: number; row: number }): string => `c${cell.col}-r${cell.row}.mp4`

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
  /** When the image was made, only for one that "Finish missing images" made after the sweep's own run. Scores that are
   *  older than this do not count for it. */
  madeAt?: number
  /** The image was copied from an earlier sweep ("Add to this sweep"), with its seconds. */
  reused?: true
  /** The clip of a video workflow. Absent: there is none. */
  clip?: GridCellClip
}

export interface GridProgress {
  node: string | null
  value: number
  max: number
}

/** One card's part of a sweep on two cards. */
export interface GridLane {
  card: GridCard
  /** The pages (prompt or seed indexes) this card renders, all of them and only here. */
  pages: number[]
  /** 'error': its server was lost; its unfinished cells are errors with the reason in `error`. 'cancelled': it was stopped,
   *  also while the other card still goes on (a cancel that reached only this card). */
  status: GridStatus
  /** What the card does now: the cells, then (when asked for) Model A alone for its pages. */
  phase: 'cells' | 'references'
  progress: GridProgress | null
  error: string | null
}

/**
 * A file a sweep on the app's own server read, as it was when the sweep started. "Finish missing images" compares them
 * (main/grid/finish.ts), to refuse to mix images made from files that have changed since (same name, other content).
 */
export interface GridFileRecord {
  kind: 'model' | 'lora' | 'input'
  /** As the sweep names it: below the models kind folder, the loras folder, or the workflow's input file. */
  name: string
  size: number
  mtimeMs: number
  /** model and lora: SHA-256 of the safetensors header (not of the weights). input: SHA-256 of the content. */
  hash: string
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
  /** When the missing images were last started ("Finish missing images"). Absent: never. createdAt stays the first start. */
  resumedAt?: number
  /** values.length * gridRowCount(request) cells, row-major (row 0 first). */
  cells: GridCell[]
  /** Progress of the running cell from the websocket. On two cards: the first card's (lanes[] has both). */
  progress: GridProgress | null
  error: string | null
  /** Two cards only: [the app's own server, the second server]. */
  lanes?: GridLane[]
  /** Two cards with references: why Model A alone was not kept, or null when it was (or is still to come). */
  referencesError?: string | null
  /** Cells the user starred on the Results page (absent in grids from 0.5.0 = none). Saved in grid.json. */
  favourites?: GridCellRef[]
  /** The models, LoRAs and input files of a sweep on the own server (absent in older grids and on other servers). A file
   *  that could not be read has no record. */
  files?: GridFileRecord[]
  /** What the app found before the start that did not stop the sweep, in plain sentences (about its LoRAs). */
  notes?: string[]
  /** LoRA weights ComfyUI said it did not load while the sweep ran (own server only). Absent: no such line was seen, which
   *  does not mean that every weight was applied (ComfyUI keeps a loaded LoRA). */
  loraNotLoaded?: { count: number; sample: string[] }
  /** The sweep this one zoomed in from ("Zoom in"); it may have been deleted since. */
  sourceId?: string
  /** The sweep this one was made from ("Add to this sweep"), and how many images were copied from it (0: the copy was cut off).
   *  It may have been deleted since. This sweep then has the versions and the server of that one: those of its oldest images. */
  continuedFrom?: { id: string; reused: number }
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
  const y = gridYLabel(req, yi) ?? ''
  return gridPageCount(req) > 1 ? `${y}, ${gridPageLabel(req, page)}` : y
}

/** The first and second card's pages: halves in page order; the extra page of an odd number goes to the card with the higher
 *  compute capability, else to the first. */
export function splitPages(pageCount: number, capFirst?: number | null, capSecond?: number | null): [number[], number[]] {
  const half = Math.floor(pageCount / 2)
  const secondIsFaster = typeof capFirst === 'number' && typeof capSecond === 'number' && capSecond > capFirst
  const n = pageCount % 2 === 0 || secondIsFaster ? half : half + 1
  const pages = Array.from({ length: pageCount }, (_, i) => i)
  return [pages.slice(0, n), pages.slice(n)]
}

/** The card that renders (or rendered) a page of a sweep on two cards; null for a sweep on one card. */
export function gridCardOfPage(job: Pick<GridJob, 'lanes'>, page: number): GridCard | null {
  return job.lanes?.find((l) => l.pages.includes(page))?.card ?? null
}

/** The rejection text of a start that was cancelled with grid:cancelStart. */
export const GRID_START_CANCELLED = 'The sweep was cancelled before it started.'

/** Code of the memory issue of grid:checkTwoGpus. The job queue waits for memory itself and then goes on without the tick. */
export const GRID_MEMORY_CODE = 'second-server-memory'

export interface GridTwoGpuIssue {
  /** 'block': the sweep cannot start on two cards. 'confirm': the user must tick it (its code goes into twoGpus.confirmed).
   *  'info': shown only. */
  level: 'block' | 'confirm' | 'info'
  code: string
  message: string
}

/** What grid:checkTwoGpus found. It starts and stops nothing. */
export interface GridTwoGpuCheck {
  /** False: the option is off, for `reason`. */
  possible: boolean
  /** One sentence or more for the user; null when possible. */
  reason: string | null
  /** The card of the app's own server; null when it is not running on a card. */
  first: GridCard | null
  /** The card the second server would use; null when there is none. */
  second: GridCard | null
  /** Every card that can be the second one (more than one only with three or more cards). */
  choices: GridCard[]
  /** Page indexes per card (both empty when the split is not known). */
  pages: { first: number[]; second: number[] }
  issues: GridTwoGpuIssue[]
  /** What the second server's model files may need, and what is free now, in bytes (null: not known). */
  memory: { needBytes: number | null; freeBytes: number | null }
}

/** The second server's part of a sweep that is not in GridJob; null when there is none. */
export interface GridTwoGpuState {
  /** 'checking' and 'starting' belong to a grid:start that has not answered yet (grid:cancelStart stops it). 'stopping': the
   *  sweep has ended and the second server is being stopped; no other sweep starts until it is gone. */
  phase: 'checking' | 'starting' | 'stopping'
  /** The second card. */
  card: GridCard
  /** A sentence for the user. */
  message: string
}

/**
 * The `version` of a grid.json: 4 for a sweep over LoRA files (on two cards too), 3 for a sweep on two cards (apps before 0.32.0 do not show it), 2 for a request that only an app from 0.22.0 on can show (a second setting, or blockRatio),
 * else undefined (the field is left out, as before). It is only a "too new" gate for readers: what a grid holds is read
 * from the request's own fields.
 */
export function gridRecordVersion(req: GridRequest): number | undefined {
  if (req.axis.kind === 'loraFile') return GRID_LORA_FILE_VERSION
  if (req.twoGpus) return GRID_TWO_GPU_VERSION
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
  // The first setting's file and any other setting of the merge go together, also that LoRA's own strength.
  if (y.kind === 'loraFile') return 'LoRA file can only be the first setting.'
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

/** The file name without its folder and LoRA extension. */
const loraStem = (name: string): string => (name.split(/[\\/]/).pop() ?? name).replace(/\.(safetensors|sft|ckpt|pt2?|pth|bin|pkl)$/i, '')

/**
 * Names for the columns of a sweep over LoRA files: the file name without extension. The folder comes with it when two are
 * alike, or when the name is only a number (the epochs "10" and "20"), which would read as a value.
 */
export function loraFileLabels(files: string[]): string[] {
  const stems = files.map(loraStem)
  const same = (list: string[], s: string): boolean => list.filter((x) => x.toLowerCase() === s.toLowerCase()).length > 1
  const long = files.map((f, i) => {
    if (!same(stems, stems[i]) && !/^\d*$/.test(stems[i])) return stems[i]
    const folder = f.split(/[\\/]/).slice(0, -1).join('/')
    return folder ? `${folder}/${stems[i]}` : f
  })
  // Two files that differ only in their extension.
  return long.map((l, i) => (same(long, l) ? files[i].replace(/\\/g, '/') : l))
}

/** Label of an axis for column headers, e.g. "Ratio 0.25", "my_lora strength 0.8", "double_blocks 0-9 ratio 0.5". */
export function axisLabel(axis: GridAxis, recipe: MergeRecipe, value: number): string {
  const v = String(Math.round(value * 10000) / 10000)
  if (axis.kind === 'modelFile') {
    const m = axis.models?.[Math.round(value)] ?? ''
    return (m.split(/[\\/]/).pop() ?? m).replace(/\.safetensors$/i, '') || `Model ${Math.round(value) + 1}`
  }
  // Without a column (a heading, a file name) it is the setting's name.
  if (axis.kind === 'loraFile') return loraFileLabels(axis.loraFiles ?? [])[Math.round(value)] || 'LoRA file'
  if (axis.kind === 'ratio') return `Ratio ${v}`
  if (axis.kind === 'multiplier') return `Multiplier ${v}`
  if (axis.kind === 'blockRatio') return `${blockKeysLabel(axis.blockKeys ?? [])} ratio ${v}`
  const l = axis.loraIndex !== null ? recipe.loras[axis.loraIndex] : undefined
  const name = l ? (l.name.split(/[\\/]/).pop() ?? l.name).replace(/\.safetensors$/i, '') : 'LoRA'
  return `${name} strength ${v}`
}

/** True when the second setting is the strength of the LoRA whose files are the columns: no single file names it. */
function sweptLoraDown(req: GridRequest): boolean {
  return req.axis.kind === 'loraFile' && req.axisY?.kind === 'loraStrength' && req.axisY.loraIndex === req.axis.loraIndex
}

/** Label of a value of the second setting (yi: its index; -1 gives the setting without a value); null without one. */
export function gridYLabel(req: GridRequest, yi: number): string | null {
  const y = req.axisY
  if (!y) return null
  const label = axisLabel(sweptLoraDown(req) ? { ...y, loraIndex: null } : y, req.recipe, y.values[yi] ?? Number.NaN)
  return yi < 0 ? label.replace(/ NaN$/, '') : label
}

/** The merge as it is on the Merge page: without the LoRA slot a sweep over LoRA files added for itself. */
export function mergeOfSweep(req: Pick<GridRequest, 'recipe' | 'axis'>): MergeRecipe {
  const { recipe, axis } = req
  return axis.kind === 'loraFile' && axis.extraSlot ? { ...recipe, loras: recipe.loras.filter((_, i) => i !== axis.loraIndex) } : recipe
}

/** Every LoRA the sweep loads: with LoRA files as columns each of them in the place of the slot's own file. */
export function lorasOfSweep(req: Pick<GridRequest, 'recipe' | 'axis'>): MergeRecipe['loras'] {
  const loras = req.recipe.loras ?? []
  const { kind, loraIndex, loraFiles } = req.axis
  return kind === 'loraFile' ? loras.flatMap((l, i) => (i === loraIndex ? (loraFiles ?? []).map((name) => ({ ...l, name })) : [l])) : loras
}

/** How that warning starts when it is about an earlier sweep. */
export const EARLIER_SWEEP_RAN = 'While the earlier sweep ran that images were copied from'

/**
 * The warning about LoRA weights ComfyUI did not load (GridJob.loraNotLoaded; a saved file may hold anything), or null.
 * `earlier`: it reported them while the sweep ran that images were copied from ("Add to this sweep").
 */
export function loraNotLoadedText(v: unknown, earlier = false): string | null {
  const { count, sample } = (v ?? {}) as { count?: unknown; sample?: unknown }
  if (typeof count !== 'number' || !Number.isInteger(count) || count <= 0) return null
  const names = (Array.isArray(sample) ? sample : []).filter((t) => typeof t === 'string' && t !== '').slice(0, 3)
  const example = names.length ? ` (for example ${names.join(', ')})` : ''
  const [when, which] = earlier
    ? [EARLIER_SWEEP_RAN, 'a LoRA of that sweep (it may be for another model, or no longer in this sweep)']
    : ['While this sweep ran', 'a LoRA of this sweep (it may be for another model)']
  return `${when}, ComfyUI reported ${count} LoRA ${count === 1 ? 'weight' : 'weights'} it did not load${example}. Its log does not say which LoRA or job they belong to: it can be ${which}, a LoRA loader in the workflow, or another job on the same server.`
}

/** The recipe of one column: the base recipe with the axis value applied. */
export function recipeForValue(recipe: MergeRecipe, axis: GridAxis, value: number): MergeRecipe {
  if (axis.kind === 'modelFile') return recipe // the column's model is axis.models[value]; no merge
  if (axis.kind === 'loraFile') {
    const name = axis.loraFiles?.[Math.round(value)]
    return name ? { ...recipe, loras: recipe.loras.map((l, i) => (i === axis.loraIndex ? { ...l, name } : l)) } : recipe
  }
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
  if (!req.axisY) return recipe
  const y = req.axisY.values[gridRowParts(req, cell.row).yi]
  const out = recipeForValue(recipe, req.axisY, y)
  // The slot the sweep added has one strength, so 0 really is "without this LoRA" for a checkpoint's text encoder too.
  return req.axis.extraSlot && sweptLoraDown(req) ? { ...out, loras: out.loras.map((l, i) => (i === req.axis.loraIndex ? { ...l, clipStrength: y } : l)) } : out
}
