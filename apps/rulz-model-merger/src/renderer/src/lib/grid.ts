// Pure helpers for the Sweep page (no React, no IPC): axes, values, prompts, labels, job merging, image cache, layout.
import {
  GRID_MAX_PROMPTS,
  GRID_MAX_SEEDS,
  GRID_MAX_VALUES,
  GRID_MIN_VALUES,
  GRID_PROMPT_MAX,
  axisLabel,
  axisPairProblem,
  blockKeysLabel,
  gridPageCount,
  gridRowCount,
  gridRowKind,
  gridRowParts,
  gridYCount,
  gridYLabel,
  isFileAxis,
  loraFileLabels,
  loraNotLoadedText,
  ratioHasEffect,
  type GridAxis,
  type GridAxisKind,
  type GridCell,
  type GridCellRef,
  type GridJob,
  type GridRequest,
  type GridRowKind,
  type GridStatus,
  type GridTemplateInfo
} from '@shared/grid'
import { resumedAtOf } from '@shared/gridFinish'
import { MAX_LORAS, loraRules, type LoraEntry, type MergeCheck, type MergeRecipe } from '@shared/merge'
import { PER_BLOCK_UNAVAILABLE_TEXT, groupBlockInputs, loraNames, loraSummary, perBlockState, splitName } from './merge'
import { rowKey } from './rowKeys'
import { twoGpuBusyReason, twoGpuKey, twoGpuReason, type TwoGpuSlice } from './twoGpu'

export const TEMPLATE_STORAGE_KEY = 'rulz-merger.grid.template'
/** Widest composed grid image (pixels). */
export const GRID_IMAGE_MAX_WIDTH = 4096
/** Most pixels of a composed grid image: at up to 2.8 bytes per pixel its PNG stays under the 64 MB the app saves. */
export const GRID_IMAGE_MAX_PIXELS = 24_000_000

// ---- axes and values ----

export interface AxisOption {
  /** 'ratio', 'multiplier', 'lora:<index>', 'loraFile:<index>', 'loraFile:new' or 'loraFile:gone:<name>'. */
  key: string
  axis: Omit<GridAxis, 'values'>
  label: string
}

export function axisKeyOf(axis: Pick<GridAxis, 'kind' | 'loraIndex' | 'extraSlot'>): string {
  if (axis.kind === 'loraFile') return axis.extraSlot ? LORA_FILE_EXTRA_KEY : `loraFile:${axis.loraIndex ?? 0}`
  return axis.kind === 'loraStrength' ? `lora:${axis.loraIndex ?? 0}` : axis.kind
}

const stem = (name: string): string => splitName(name).file.replace(/\.safetensors$/i, '')

/** The settings that can be swept for this recipe: only options that change something. */
export function axisOptions(recipe: MergeRecipe): AxisOption[] {
  const out: AxisOption[] = []
  if (recipe.mode === 'weighted' || recipe.mode === 'blocks') out.push({ key: 'ratio', axis: { kind: 'ratio', loraIndex: null }, label: 'Ratio (share of A)' })
  if (recipe.mode === 'blocks' && recipe.blockNode) out.push(BLOCK_RATIO_OPTION)
  if (recipe.mode === 'addDifference') out.push({ key: 'multiplier', axis: { kind: 'multiplier', loraIndex: null }, label: 'Multiplier' })
  recipe.loras.forEach((l, i) => {
    if (l.name) out.push({ key: `lora:${i}`, axis: { kind: 'loraStrength', loraIndex: i }, label: `Strength of ${stem(l.name)}` })
  })
  return out
}

/** The per-block sweep: the value goes into the blocks the user chooses (mode Per block, a block node chosen). */
export const BLOCK_RATIO_OPTION: AxisOption = { key: 'blockRatio', axis: { kind: 'blockRatio', loraIndex: null }, label: 'Block ratio (chosen blocks)' }

/** Key of "no second setting". */
export const NO_AXIS_KEY = 'none'

/** The Model file sweep: one diffusion-model file per column, no merge (works whatever the Merge page holds). */
export const MODEL_FILE_OPTION: AxisOption = { key: 'modelFile', axis: { kind: 'modelFile', loraIndex: null }, label: 'Model file' }

/** The LoRA file sweep as the picker shows it. The form's own key also says which LoRA the files take the place of. */
export const LORA_FILE_OPTION: AxisOption = { key: 'loraFile', axis: { kind: 'loraFile', loraIndex: null }, label: 'LoRA file' }

/** The LoRA files go into an extra slot that only the sweep has. */
export const LORA_FILE_EXTRA_KEY = 'loraFile:new'

/** Key of the second setting that is the strength of the LoRA files, whichever slot they are in. */
export const LORA_FILE_STRENGTH_KEY = 'loraFiles'

export const isLoraFileKey = (key: string): boolean => /^loraFile(:|$)/.test(key)

/** Key of the files when the LoRA they took the place of is gone; its name follows. The user has to choose a slot again. */
const LORA_FILE_GONE_KEY = 'loraFile:gone:'

/** Why the files have no slot any more, or null when they have one. */
export function loraFileGoneText(key: string): string | null {
  if (!key.startsWith(LORA_FILE_GONE_KEY)) return null
  const name = key.slice(LORA_FILE_GONE_KEY.length)
  return `The LoRA the files took the place of${name ? ` (${stem(name)})` : ''} was removed or changed on the Merge page. Choose again where the files go.`
}

/** A LoRA file sweep for a key. The picker's own key becomes the extra slot, unless the merge has no room for one more LoRA.
 *  A LoRA that is not on the Merge page any more is never swapped for another slot. */
function loraFileOption(recipe: MergeRecipe, key: string): AxisOption {
  const slot = (i: number): AxisOption => ({ ...LORA_FILE_OPTION, key: `loraFile:${i}`, axis: { kind: 'loraFile', loraIndex: i } })
  const wanted = /^loraFile:(\d+)$/.exec(key)
  if (wanted && recipe.loras[Number(wanted[1])]?.name) return slot(Number(wanted[1]))
  if (wanted || key.startsWith(LORA_FILE_GONE_KEY)) return { ...LORA_FILE_OPTION, key: wanted ? LORA_FILE_GONE_KEY : key }
  const first = recipe.loras.findIndex((l) => l.name)
  if (key !== LORA_FILE_EXTRA_KEY && recipe.loras.length >= MAX_LORAS && first >= 0) return slot(first)
  return { ...LORA_FILE_OPTION, key: LORA_FILE_EXTRA_KEY, axis: { kind: 'loraFile', loraIndex: recipe.loras.length, extraSlot: true } }
}

/** The place in `after` of the row that is at place i of `before`, or -1. A row keeps its key when it is moved or edited, so
 *  this also tells two rows with the same LoRA apart. */
function rowPlace(before: LoraEntry[], after: LoraEntry[], i: number): number {
  if (!before[i]) return -1
  const key = rowKey(before[i])
  return after[i] && rowKey(after[i]) === key ? i : after.findIndex((l) => rowKey(l) === key)
}

/** Where the LoRA at place i went when the merge's list changed; null when it is gone or it is not certain which one it is. */
function loraPlace(before: LoraEntry[], after: LoraEntry[], i: number): number | null {
  const name = before[i]?.name
  if (!name) return null
  const at = rowPlace(before, after, i)
  if (at >= 0) return after[at].name === name ? at : null
  if (JSON.stringify(before) === JSON.stringify(after)) return i
  // Another merge was put in, so only the name can tell. A row that was there before is another LoRA, whatever its name.
  const old = new Set(before.map(rowKey))
  const same = after.flatMap((l, k) => (l.name === name ? [k] : []))
  return same.length === 1 && !old.has(rowKey(after[same[0]])) ? same[0] : null
}

/** The first setting's key after the merge's LoRA list changed: the files stay with the LoRA whose place they take. */
export function followLoraFileKey(before: LoraEntry[], after: LoraEntry[], key: string): string {
  const slot = /^loraFile:(\d+)$/.exec(key)
  if (!slot) return key
  const at = loraPlace(before, after, Number(slot[1]))
  return at === null ? `${LORA_FILE_GONE_KEY}${before[Number(slot[1])]?.name ?? ''}` : `loraFile:${at}`
}

/** The key of a setting that is the strength of a LoRA, after the rows of the merge were moved. */
export function followRow(before: LoraEntry[], after: LoraEntry[], key: string): string {
  const lora = /^lora:(\d+)$/.exec(key)
  const at = lora ? rowPlace(before, after, Number(lora[1])) : -1
  return at < 0 ? key : `lora:${at}`
}

/** The same for a second setting that is the strength of a LoRA: off when that LoRA is gone. */
export function followStrengthKey(before: LoraEntry[], after: LoraEntry[], key: string): string {
  const lora = /^lora:(\d+)$/.exec(key)
  if (!lora) return key
  const row = rowPlace(before, after, Number(lora[1]))
  const at = row >= 0 ? row : loraPlace(before, after, Number(lora[1]))
  return at === null ? NO_AXIS_KEY : `lora:${at}`
}

/** The slots the LoRA files can take: an extra one, or that of a LoRA of the merge. `problem`: why it cannot be chosen, or null. */
export function loraFileSlots(recipe: MergeRecipe): Array<{ key: string; label: string; problem: string | null }> {
  return [
    { key: LORA_FILE_EXTRA_KEY, label: 'An extra LoRA, only for this sweep', problem: recipe.loras.length >= MAX_LORAS ? LORA_SLOTS_FULL : null },
    ...recipe.loras.flatMap((l, i) => (l.name ? [{ key: `loraFile:${i}`, label: `In place of ${stem(l.name)} (LoRA ${i + 1})`, problem: null }] : []))
  ]
}

export const LORA_SLOTS_FULL = `The merge has ${MAX_LORAS} LoRAs, the most it can have. Choose which one the files take the place of.`

/** Everything the "Setting to vary" picker offers: the merge's settings, then LoRA file and Model file. */
export function axisPickerOptions(recipe: MergeRecipe): AxisOption[] {
  return [...axisOptions(recipe), LORA_FILE_OPTION, MODEL_FILE_OPTION]
}

/** The key the picker shows for a setting: the slots of LoRA file are one choice there. */
export const pickerKeyOf = (key: string): string => (isLoraFileKey(key) ? LORA_FILE_OPTION.key : key)

/** The option for a key, or the first one when the key no longer applies; null when nothing can be swept. */
export function resolveAxisOption(recipe: MergeRecipe, key: string): AxisOption | null {
  if (key === 'modelFile') return MODEL_FILE_OPTION
  if (isLoraFileKey(key)) return loraFileOption(recipe, key)
  const opts = axisOptions(recipe)
  return opts.find((o) => o.key === key) ?? opts[0] ?? null
}

/** The choices of "Second setting (down)": the merge's own settings (never files). With LoRA files across, the strength of the
 *  LoRA they stand for is called that, since no single file has it. */
export function axisPickerOptionsY(recipe: MergeRecipe, xKey?: string): AxisOption[] {
  const opts = axisOptions(recipe)
  if (!xKey || !isLoraFileKey(xKey)) return opts
  const slot = loraFileOption(recipe, xKey).axis.loraIndex
  return [
    { key: LORA_FILE_STRENGTH_KEY, axis: { kind: 'loraStrength', loraIndex: slot }, label: 'Strength of the LoRA files' },
    ...opts.filter((o) => o.axis.kind !== 'loraStrength' || o.axis.loraIndex !== slot)
  ]
}

/**
 * The second setting for a key, or null (no second setting). Unlike resolveAxisOption there is no fallback to the first
 * option: a setting that no longer applies becomes None, so it can never turn into the same setting as the first one or
 * into one the user did not choose. Always null while the first setting is Model file.
 */
export function resolveAxisOptionY(recipe: MergeRecipe, key: string, xKey?: string): AxisOption | null {
  if (!key || key === NO_AXIS_KEY || key === 'modelFile' || xKey === 'modelFile') return null
  const opts = axisPickerOptionsY(recipe, xKey)
  const found = opts.find((o) => o.key === key)
  if (found || !xKey || !isLoraFileKey(xKey)) return found ?? null
  // The strength of a LoRA whose place the files took is the strength of the files now.
  return key === `lora:${loraFileOption(recipe, xKey).axis.loraIndex}` && axisOptions(recipe).some((o) => o.key === key) ? opts[0] : null
}

/** The second setting's key when the first setting changes from `from` to `to`. The strength of the LoRA files and the strength of
 *  the LoRA whose place they take are one setting with two names. */
export function secondKeyFor(recipe: MergeRecipe, yKey: string, from: string, to: string): string {
  if (isLoraFileKey(to)) return resolveAxisOptionY(recipe, yKey, to)?.key ?? yKey
  if (yKey !== LORA_FILE_STRENGTH_KEY || !isLoraFileKey(from)) return yKey
  const { loraIndex, extraSlot } = loraFileOption(recipe, from).axis
  if (extraSlot || loraIndex === null) return yKey
  // Never the same setting twice.
  return to === `lora:${loraIndex}` ? NO_AXIS_KEY : `lora:${loraIndex}`
}

export const AXIS_RANGE: Record<GridAxisKind, { min: number; max: number }> = {
  ratio: { min: 0, max: 1 },
  multiplier: { min: 0, max: 2 },
  loraStrength: { min: -10, max: 10 },
  modelFile: { min: 0, max: GRID_MAX_VALUES - 1 },
  loraFile: { min: 0, max: GRID_MAX_VALUES - 1 },
  blockRatio: { min: 0, max: 1 }
}

/** Starting from / to for a fresh axis. */
export const AXIS_DEFAULT: Record<GridAxisKind, { from: number; to: number }> = {
  ratio: { from: 0, to: 1 },
  multiplier: { from: 0.5, to: 1.5 },
  loraStrength: { from: 0, to: 1 },
  modelFile: { from: 0, to: 1 },
  loraFile: { from: 0, to: 1 },
  blockRatio: { from: 0, to: 1 }
}

export const round4 = (v: number): number => Math.round(v * 10000) / 10000

export function clampSteps(steps: number): number {
  if (!Number.isFinite(steps)) return GRID_MIN_VALUES
  return Math.min(GRID_MAX_VALUES, Math.max(GRID_MIN_VALUES, Math.round(steps)))
}

/** `steps` evenly spaced values from `from` to `to`, rounded to 4 decimals. */
export function generateValues(from: number, to: number, steps: number): number[] {
  const n = clampSteps(steps)
  const out: number[] = []
  for (let i = 0; i < n; i++) out.push(round4(from + ((to - from) * i) / (n - 1)))
  return out
}

export function formatValues(values: number[]): string {
  return values.map((v) => String(round4(v))).join(', ')
}

/** What the app writes into the value list for the current setting: the files' positions for a sweep over files, the range otherwise. */
export function generatedValuesText(s: { axisKey: string; models: string[]; from: number; to: number; steps: number }): string {
  return formatValues(s.axisKey === 'modelFile' || isLoraFileKey(s.axisKey) ? modelFileValues(s.models) : generateValues(s.from, s.to, s.steps))
}

/** True while the value list is still the one the app wrote (so changing the range or the setting may rewrite it);
 *  false once the user typed their own values. */
export function valuesAreGenerated(s: { axisKey: string; models: string[]; from: number; to: number; steps: number; valuesText: string }): boolean {
  return s.valuesText === generatedValuesText(s)
}

/** What the values editor of one setting holds. The first setting and the second one use the same rules on their own copy. */
export interface ValuesForm {
  axisKey: string
  /** The files of a sweep over files: models, or LoRAs. */
  models: string[]
  from: number
  to: number
  steps: number
  valuesText: string
}

/** The change to a values form when another setting is chosen: the range boxes show the new setting's defaults, and the
 *  value list is rewritten only while it is still the one the app wrote (the user's own values stay). */
export function valuesPatchForAxis(f: ValuesForm, opt: AxisOption): Partial<ValuesForm> {
  const d = AXIS_DEFAULT[opt.axis.kind]
  if (isFileAxis(opt.axis.kind)) return { axisKey: opt.key, valuesText: formatValues(modelFileValues(f.models)) }
  const keep = !valuesAreGenerated(f)
  return { axisKey: opt.key, from: d.from, to: d.to, ...(keep ? {} : { valuesText: formatValues(generateValues(d.from, d.to, f.steps)) }) }
}

/** The change to a values form when the range changes (the user's own values are kept). */
export function valuesPatchForRange(f: ValuesForm, patch: Partial<{ from: number; to: number; steps: number }>): Partial<ValuesForm> {
  const from = patch.from ?? f.from
  const to = patch.to ?? f.to
  const steps = clampSteps(patch.steps ?? f.steps)
  const keep = !valuesAreGenerated(f)
  return { from, to, steps, ...(keep ? {} : { valuesText: generatedValuesText({ axisKey: f.axisKey, models: f.models, from, to, steps }) }) }
}

/** The change to a values form when the user types a value list. */
export function valuesPatchForText(valuesText: string): { valuesText: string; steps?: number } {
  const { values, error } = parseValues(valuesText)
  return { valuesText, ...(error === null && values.length >= 2 ? { steps: clampSteps(values.length) } : {}) }
}

/** Parses "0, 0.25 0.5; 1" into numbers (rounded to 4 decimals). error is set when a part is not a number. */
export function parseValues(text: string): { values: number[]; error: string | null } {
  const parts = text.split(/[,;\s]+/).filter(Boolean)
  const values: number[] = []
  for (const p of parts) {
    const n = Number(p.replace(',', '.'))
    if (!Number.isFinite(n)) return { values, error: `"${p.length > 12 ? p.slice(0, 12) + '...' : p}" is not a number.` }
    values.push(round4(n))
  }
  return { values, error: null }
}

/** Why the value list cannot be used, or null. */
export function valuesError(kind: GridAxisKind, text: string): string | null {
  if (isFileAxis(kind)) return null // the columns are the chosen files; see modelsError and loraFilesError
  const { values, error } = parseValues(text)
  if (error) return error
  if (values.length < GRID_MIN_VALUES || values.length > GRID_MAX_VALUES) {
    return `Give ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} values. You have ${values.length}.`
  }
  const r = AXIS_RANGE[kind]
  const bad = values.find((v) => v < r.min || v > r.max)
  if (bad !== undefined) return `${bad} is outside ${r.min} to ${r.max}.`
  return null
}

// ---- model files ----

/** The column values of a sweep over files: 0..n-1. */
export function modelFileValues(models: string[]): number[] {
  return models.map((_, i) => i)
}

/** Why the chosen files cannot be swept, or null. */
export function modelsError(models: string[]): string | null {
  if (models.length < GRID_MIN_VALUES || models.length > GRID_MAX_VALUES) {
    return `Choose ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} model files. You have ${models.length}.`
  }
  if (new Set(models).size !== models.length) return 'Every model file must be different.'
  return null
}

// ---- LoRA files ----

/** Why the chosen LoRA files cannot be swept, or null. */
export function loraFilesError(files: string[]): string | null {
  if (files.length < GRID_MIN_VALUES || files.length > GRID_MAX_VALUES) {
    return `Choose ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} LoRA files. You have ${files.length}.`
  }
  return new Set(files).size !== files.length ? 'Every LoRA file must be different.' : null
}

/** What to know about the chosen files before the start looks at them: one the server does not list (then it is refused), one the
 *  merge has too. */
export function loraFileNotes(files: string[], recipe: MergeRecipe, slot: number | null, listed: string[] | null): string[] {
  const labels = loraFileLabels(files)
  const pick = (fits: (f: string) => boolean): string => labels.filter((_, i) => fits(files[i])).join(', ')
  const gone = listed?.length ? pick((f) => !listed.includes(f)) : ''
  // Without a slot it is not known yet which LoRA stays.
  const twice = slot === null ? [] : labels.filter((_, n) => recipe.loras.some((l, i) => i !== slot && l.name === files[n]))
  return [
    ...(gone ? [`Not in the server's LoRA list: ${gone}.`] : []),
    ...(twice.length === 1 ? [`Already a LoRA of the merge: ${twice[0]}. It stays on in every column, and its own column has it twice.`] : []),
    ...(twice.length > 1 ? [`Already LoRAs of the merge: ${twice.join(', ')}. They stay on in every column, and the column of each has it twice.`] : [])
  ]
}

/** The list with the file added (unchanged when it is there already or the list is full). */
export function addModel(models: string[], name: string): string[] {
  if (!name || models.includes(name) || models.length >= GRID_MAX_VALUES) return models
  return [...models, name]
}

export function removeModel(models: string[], i: number): string[] {
  return i < 0 || i >= models.length ? models : models.filter((_, k) => k !== i)
}

/** Moves file i one place up (dir -1) or down (dir 1). */
export function moveModel(models: string[], i: number, dir: -1 | 1): string[] {
  const j = i + dir
  if (i < 0 || i >= models.length || j < 0 || j >= models.length) return models
  const next = models.slice()
  const t = next[i]
  next[i] = next[j]
  next[j] = t
  return next
}

/** Files of the list that match the search words (all words, any case), at most max. */
export function filterModels(all: string[], search: string, max = 200): string[] {
  const words = search.toLowerCase().split(/\s+/).filter(Boolean)
  return all.filter((n) => words.every((w) => n.toLowerCase().includes(w))).slice(0, max)
}

/** Why a column's value cannot be sent back to the Merge page (Use this value, Save this mix), or null. */
export function columnValueUnavailable(job: Pick<GridJob, 'request'>): string | null {
  return job.request.axis.kind === 'modelFile'
    ? 'This sweep compared model files, so there is no merge to send to the Merge page.'
    : null
}

// ---- blocks (the Block ratio setting) ----

/** The blocks this model really has for the chosen block node, from the Merge page's check; null while that is not known. */
export function activeBlockInputs(check: Pick<MergeCheck, 'blockNodes'> | null | undefined, recipe: MergeRecipe): string[] | null {
  if (recipe.mode !== 'blocks' || !recipe.blockNode || !check) return null
  const node = (check.blockNodes ?? []).find((n) => n.node === recipe.blockNode)
  return node ? node.activeInputs.slice() : null
}

/** True when the block list comes from reading model A's header. On a server whose files the app cannot read (a URL server)
 *  the node's match is null and the list is every block the node knows, so it may hold blocks this model does not have. */
export function blockListVerified(check: Pick<MergeCheck, 'blockNodes'> | null | undefined, recipe: MergeRecipe): boolean {
  if (recipe.mode !== 'blocks' || !recipe.blockNode || !check) return false
  const node = (check.blockNodes ?? []).find((n) => n.node === recipe.blockNode)
  return !!node && node.match !== null
}

/** What the block picker says while the list is not verified. */
export const UNVERIFIED_BLOCKS_TEXT =
  'The app could not read model A here, so this lists every block the merge node knows. A block that this model does not have changes nothing.'

/** One shared empty list: a new [] from a store selector on every draw would redraw the page without end. */
export const NO_KEYS: string[] = []

/** The blocks the other setting takes (the second setting seen from 'x', the first seen from 'y'); the same list while
 *  nothing changes, and one shared empty list when the other setting is not Block ratio. */
export function otherBlockKeys(s: { axisKey: string; axisYKey: string; blockKeys: string[]; blockKeysY: string[] }, side: 'x' | 'y'): string[] {
  if (side === 'x') return s.axisYKey === 'blockRatio' ? s.blockKeysY : NO_KEYS
  return s.axisKey === 'blockRatio' ? s.blockKeys : NO_KEYS
}

/** Groups of the blocks, as the Merge page lists them. */
export function blockGroups(active: string[]): Array<{ name: string; inputs: string[] }> {
  return groupBlockInputs(active)
}

/** Short name of a block inside its group ("double_blocks.3." -> "3"). */
export function blockShortName(input: string, groupName: string): string {
  const rest = input.startsWith(groupName) ? input.slice(groupName.length) : input
  const clean = rest.replace(/^[._]+/, '').replace(/[._]+$/, '')
  return clean || input
}

/** The chosen keys in the order of the model's blocks, without repeats; keys the model does not have come last. */
export function orderBlockKeys(keys: string[], active: string[]): string[] {
  const set = new Set(keys)
  const known = active.filter((k) => set.has(k))
  const rest = keys.filter((k, i) => !active.includes(k) && keys.indexOf(k) === i)
  return [...known, ...rest]
}

/** The chosen keys that the model does not have. */
export function staleBlockKeys(keys: string[], active: string[]): string[] {
  return keys.filter((k) => !active.includes(k))
}

/** The chosen keys the model has. */
export function dropStaleBlockKeys(keys: string[], active: string[]): string[] {
  return keys.filter((k) => active.includes(k))
}

/** Adds or removes one block. */
export function toggleBlockKey(keys: string[], key: string, active: string[]): string[] {
  return orderBlockKeys(keys.includes(key) ? keys.filter((k) => k !== key) : [...keys, key], active)
}

/** Adds all of `inputs` (on) or removes them (off): a whole group with one click. */
export function setBlockKeys(keys: string[], inputs: string[], on: boolean, active: string[], taken: string[] = []): string[] {
  const skip = new Set(taken)
  const next = on ? [...keys, ...inputs.filter((k) => !skip.has(k))] : keys.filter((k) => !inputs.includes(k))
  return orderBlockKeys(next, active)
}

/** The blocks of a group from position `from` to position `to` (both counted from 0, either order). */
export function blockRange(inputs: string[], from: number, to: number): string[] {
  const lo = Math.max(0, Math.min(from, to))
  const hi = Math.min(inputs.length - 1, Math.max(from, to))
  return inputs.slice(lo, hi + 1)
}

/** Why the chosen blocks cannot be used, or null. `active` null: the blocks are not known yet. */
export function blockKeysProblem(keys: string[], active: string[] | null | undefined): string | null {
  if (!active) return 'The blocks of this model are not known yet. Choose A and B on the Merge page and let it check the files.'
  if (keys.length === 0) return 'Choose the blocks to vary.'
  const stale = staleBlockKeys(keys, active)
  if (stale.length > 0) return `${blockKeysLabel(stale)} ${stale.length === 1 ? 'is' : 'are'} not in this model any more. Remove ${stale.length === 1 ? 'it' : 'them'} from the choice.`
  return null
}

// ---- prompts and seed ----

/** Prompt texts that count (trimmed, non-empty). */
export function activePrompts(prompts: string[]): string[] {
  return prompts.map((p) => p.trim()).filter(Boolean)
}

export function promptsError(prompts: string[]): string | null {
  const act = activePrompts(prompts)
  if (act.length === 0) return 'Write at least one prompt.'
  if (act.length > GRID_MAX_PROMPTS) return `Use at most ${GRID_MAX_PROMPTS} prompts.`
  if (act.some((p) => p.length > GRID_PROMPT_MAX)) return `A prompt is longer than ${GRID_PROMPT_MAX} characters.`
  return null
}

export function validSeed(seed: number): boolean {
  return Number.isInteger(seed) && seed >= 0 && seed <= Number.MAX_SAFE_INTEGER
}

export function randomSeed(rand: () => number = Math.random): number {
  return Math.floor(rand() * 2 ** 32)
}

export function cellCount(valueCount: number, promptCount: number): number {
  return valueCount * promptCount
}

export function cellCountText(n: number): string {
  return `${n} image${n === 1 ? '' : 's'}`
}

/** The label of the rows switch: with a second setting each prompt or seed is a page of its own, not a row. */
export function rowsFieldLabel(twoSettings: boolean): string {
  return twoSettings ? 'Pages' : 'Rows'
}

/** What the Prompts card says about its prompts or seeds. With a second setting each one is a PAGE (the first setting across,
 *  the second one down); without it each one is a row. */
export function promptsDescription(kind: GridRowKind, twoSettings: boolean): string {
  if (twoSettings) {
    return kind === 'seeds'
      ? 'One prompt, one page per seed. Each page has the columns of the first setting and the rows of the second one, so the pages show how much the seed matters.'
      : 'Each prompt is one page. Every image uses the same seed, so inside a page the images differ only by the two values.'
  }
  return kind === 'seeds'
    ? 'One prompt, one row per seed. The columns differ only by the value, so the rows show how much the seed matters.'
    : 'Each prompt is one row. Every image uses the same seed, so the columns differ only by the value.'
}

/** "96 images (4 x 6 x 4 prompts)" with a second setting; "20 images (5 columns x 4 rows)" without. */
export function sweepSummaryText(columns: number, ydown: number | null, pages: number, kind: GridRowKind): string {
  const noun = kind === 'seeds' ? 'seed' : 'prompt'
  if (ydown === null) return `${cellCountText(cellCount(columns, pages))} (${columns} columns x ${pages} row${pages === 1 ? '' : 's'})`
  return `${cellCountText(columns * ydown * pages)} (${columns} x ${ydown} x ${pages} ${noun}${pages === 1 ? '' : 's'})`
}

/** "45 s", "12 min" or "1 h 5 min". */
export function durationText(seconds: number): string {
  if (seconds > 0 && seconds < 10) return `${Math.round(seconds * 10) / 10} s`
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return `${s} s`
  const m = Math.round(s / 60)
  if (m < 60) return `${m} min`
  const h = Math.floor(m / 60)
  return `${h} h${m % 60 ? ` ${m % 60} min` : ''}`
}

export interface SweepEstimate {
  /** Median seconds one image took in the sweep the estimate comes from. */
  perCell: number
  /** perCell times the number of images. */
  total: number
  /** The sweep it comes from (its date). */
  from: string
  /** Set (to 2) when the total counts two cards working at the same time. */
  cards?: 2
}

/** The times of a grid's finished images, shortest first. `copied`: also those copied from another sweep. */
function cellTimes(job: GridJob, copied: boolean): number[] {
  return (job.cells ?? [])
    .filter((c) => c.status === 'done' && (copied || !c.reused) && typeof c.seconds === 'number' && Number.isFinite(c.seconds) && c.seconds > 0)
    .map((c) => c.seconds as number)
    .sort((a, b) => a - b)
}

function median(sorted: number[]): number | null {
  if (sorted.length === 0) return null
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/** Median seconds of the images a grid made (done, with a time; not the ones copied from another sweep); null when there are none. */
export function medianCellSeconds(job: GridJob): number | null {
  return median(cellTimes(job, false))
}

/** With fewer images the time to load the models, which the first one includes, would be most of the median. */
const ENOUGH_TIMES = 3

/** How long `cells` images take, from the newest sweep that is no longer running and has times. The times of copied images count
 *  too when it made only a few itself. null when there is none. */
export function estimateSweep(grids: GridJob[], cells: number, busiestCard?: number | null): SweepEstimate | null {
  const finished = grids.filter((g) => g.status !== 'running').sort((a, b) => b.createdAt - a.createdAt)
  for (const g of finished) {
    const perCell = median(cellTimes(g, cellTimes(g, false).length < ENOUGH_TIMES))
    // On two cards the cards work at the same time: the time is that of the card with the most images, not of all of them.
    if (perCell !== null) return { perCell, total: perCell * (busiestCard ?? cells), from: formatDate(g.createdAt), ...(busiestCard != null ? { cards: 2 as const } : {}) }
  }
  return null
}

/** "About 9 min (6 s per image, from the sweep of 2026-12-14 10:31)"; on two cards "About 5 min on two cards (...)". */
export function estimateText(e: SweepEstimate): string {
  return `About ${durationText(e.total)}${e.cards === 2 ? ' on two cards' : ''} (${durationText(e.perCell)} per image, from the sweep of ${e.from})`
}

/** Row header: the first `max` characters of the prompt. */
export function promptHeader(prompt: string, max = 60): string {
  const one = prompt.replace(/\s+/g, ' ').trim()
  return one.length > max ? `${one.slice(0, max - 1)}…` : one
}

// ---- seed rows ----

/** Why the seed list cannot be used (seed rows), or null. */
export function seedsError(seeds: number[]): string | null {
  if (seeds.length === 0) return 'Give at least one seed.'
  if (seeds.length > GRID_MAX_SEEDS) return `Use at most ${GRID_MAX_SEEDS} seeds.`
  if (seeds.some((s) => !validSeed(s))) return 'Every seed must be a whole number from 0 up.'
  if (new Set(seeds).size !== seeds.length) return 'Every seed must be different.'
  return null
}

/** Why the rows cannot be used: prompt rows need 1 to 4 prompts, seed rows need one prompt and 1 to 4 seeds. */
export function rowsError(kind: GridRowKind, prompts: string[], seeds: number[]): string | null {
  if (kind === 'seeds') {
    const pe = promptsError(prompts.slice(0, 1))
    return pe ?? seedsError(seeds)
  }
  return promptsError(prompts)
}

/** Number of rows the form would give: valid prompts, or seeds. */
export function rowCountOf(kind: GridRowKind, prompts: string[], seeds: number[]): number {
  return kind === 'seeds' ? seeds.length : activePrompts(prompts).length
}

/** `count` distinct random seeds that are not in `exclude`. */
export function randomSeeds(count: number, rand: () => number = Math.random, exclude: number[] = []): number[] {
  const used = new Set(exclude)
  const out: number[] = []
  while (out.length < count) {
    const s = randomSeed(rand)
    if (used.has(s)) continue
    used.add(s)
    out.push(s)
  }
  return out
}

/** Adds one new distinct random seed (unchanged at GRID_MAX_SEEDS). */
export function addSeed(seeds: number[], rand: () => number = Math.random): number[] {
  if (seeds.length >= GRID_MAX_SEEDS) return seeds
  return [...seeds, ...randomSeeds(1, rand, seeds)]
}

/** Removes seed i, never the last one. */
export function removeSeed(seeds: number[], i: number): number[] {
  if (seeds.length <= 1 || i < 0 || i >= seeds.length) return seeds
  return seeds.filter((_, k) => k !== i)
}

export function setSeedAt(seeds: number[], i: number, value: number): number[] {
  if (i < 0 || i >= seeds.length) return seeds
  return seeds.map((s, k) => (k === i ? value : s))
}

/** "seed 5" for prompt rows, "seeds 5, 9" for seed rows. */
export function seedText(req: GridRequest): string {
  if (gridRowKind(req) === 'seeds') {
    const seeds = req.seeds ?? []
    return `seed${seeds.length === 1 ? '' : 's'} ${seeds.join(', ')}`
  }
  return `seed ${req.seed}`
}

export interface GridFormState {
  recipe: MergeRecipe
  axis: AxisOption
  valuesText: string
  /** Model file sweeps: the chosen files, one per column. */
  models?: string[]
  /** LoRA file sweeps: the chosen files, and the strength of the slot when it is an extra one. */
  loraFiles?: string[]
  loraFileStrength?: number
  rowKind: GridRowKind
  prompts: string[]
  seeds: number[]
  seed: number
  templatePath: string
  /** Block ratio as the first setting: the blocks that take the value. */
  blockKeys?: string[]
  /** The second setting (down), or null / absent for one setting. Never together with a Model file first setting. */
  axisY?: AxisOption | null
  valuesTextY?: string
  blockKeysY?: string[]
  /** "Keep video clips"; absent when the workflow makes no video. */
  clips?: boolean
}

/** The axis the request carries for a setting and its value list (a sweep over files lists its files instead). */
function requestAxis(opt: AxisOption, valuesText: string, models: string[], blockKeys: string[], loraFiles: string[] = []): GridAxis {
  if (opt.axis.kind === 'loraFile') return { ...opt.axis, values: modelFileValues(loraFiles), loraFiles: loraFiles.slice() }
  if (opt.axis.kind === 'modelFile') return { kind: 'modelFile', loraIndex: null, values: modelFileValues(models), models: models.slice() }
  const axis: GridAxis = { ...opt.axis, values: parseValues(valuesText).values }
  if (opt.axis.kind === 'blockRatio') axis.blockKeys = blockKeys.slice()
  return axis
}

/** The merge of the request: the Merge page's, with one LoRA more when the LoRA files get a slot of their own. */
function requestRecipe(s: GridFormState): MergeRecipe {
  if (!s.axis.axis.extraSlot) return s.recipe
  const strength = s.loraFileStrength ?? 1
  return { ...s.recipe, loras: [...s.recipe.loras, { name: s.loraFiles?.[0] ?? '', strength, clipStrength: strength }] }
}

/** The request the Start button sends (the caller has checked gridBlockReason). Seed rows send one prompt and the seeds. */
export function buildGridRequest(s: GridFormState): GridRequest {
  const axis = requestAxis(s.axis, s.valuesText, s.models ?? [], s.blockKeys ?? [], s.loraFiles)
  const recipe = requestRecipe(s)
  // A Model file sweep never carries a second setting.
  const axisY = s.axisY && s.axis.axis.kind !== 'modelFile' ? requestAxis(s.axisY, s.valuesTextY ?? '', [], s.blockKeysY ?? []) : null
  const second = axisY ? { axisY } : {}
  const clips = s.clips !== undefined ? { clips: s.clips } : {}
  if (s.rowKind === 'seeds') {
    const prompt = (s.prompts[0] ?? '').trim()
    return { recipe, axis, ...second, rowKind: 'seeds', prompts: [prompt], seed: s.seeds[0] ?? s.seed, seeds: s.seeds.slice(), templatePath: s.templatePath, ...clips }
  }
  return { recipe, axis, ...second, rowKind: 'prompts', prompts: activePrompts(s.prompts), seed: s.seed, templatePath: s.templatePath, ...clips }
}

/** What the Sweep form holds after Reopen of a request. `seeds` is null when the request has none (the form keeps its own). */
export interface GridFormFields {
  axisKey: string
  from: number
  to: number
  steps: number
  valuesText: string
  /** Model file sweeps: the files (null for the other settings; the form keeps its own list). */
  models: string[] | null
  /** LoRA file sweeps: the files (null for the other settings), and the strength of an extra slot (null without one). */
  loraFiles: string[] | null
  loraFileStrength: number | null
  /** Block ratio as the first setting: its blocks (null for the other settings; the form keeps its own). */
  blockKeys: string[] | null
  /** The second setting: its key, or NO_AXIS_KEY when the sweep had none (the form then clears it). */
  axisYKey: string
  fromY: number
  toY: number
  stepsY: number
  valuesTextY: string
  /** The blocks of the second setting; empty when it is not Block ratio. */
  blockKeysY: string[]
  rowKind: GridRowKind
  prompts: string[]
  seeds: number[] | null
  seed: number
  /** A sweep that kept no clips keeps none when it is made again, an older one too. */
  clips: boolean
}

/** What a form holds for a second setting that is off: the defaults of a fresh one. */
export const EMPTY_Y_FORM = {
  from: AXIS_DEFAULT.ratio.from,
  to: AXIS_DEFAULT.ratio.to,
  steps: 5,
  valuesText: formatValues(generateValues(AXIS_DEFAULT.ratio.from, AXIS_DEFAULT.ratio.to, 5))
}

export function formFromRequest(req: GridRequest): GridFormFields {
  const values = req.axis.values
  const kind = gridRowKind(req)
  const seeds = kind === 'seeds' ? (req.seeds ?? []).slice(0, GRID_MAX_SEEDS) : null
  const prompts = req.prompts.slice(0, kind === 'seeds' ? 1 : GRID_MAX_PROMPTS)
  const d = AXIS_DEFAULT[req.axis.kind]
  const y = req.axisY
  const yValues = y?.values ?? []
  const yd = y ? AXIS_DEFAULT[y.kind] : null
  const files = req.axis.kind === 'loraFile'
  const filesDown = files && y?.kind === 'loraStrength' && y.loraIndex === req.axis.loraIndex
  return {
    axisKey: axisKeyOf(req.axis),
    from: values[0] ?? d.from,
    to: values[values.length - 1] ?? d.to,
    steps: clampSteps(values.length),
    valuesText: formatValues(values),
    models: req.axis.kind === 'modelFile' ? (req.axis.models ?? []).slice(0, GRID_MAX_VALUES) : null,
    loraFiles: files ? (req.axis.loraFiles ?? []).slice(0, GRID_MAX_VALUES) : null,
    loraFileStrength: files && req.axis.extraSlot ? (req.recipe.loras[req.axis.loraIndex as number]?.strength ?? 1) : null,
    blockKeys: req.axis.kind === 'blockRatio' ? (req.axis.blockKeys ?? []).slice() : null,
    // A sweep with one setting clears the second one: it must not stay from an earlier form.
    axisYKey: y ? (filesDown ? LORA_FILE_STRENGTH_KEY : axisKeyOf(y)) : NO_AXIS_KEY,
    fromY: y ? (yValues[0] ?? yd!.from) : EMPTY_Y_FORM.from,
    toY: y ? (yValues[yValues.length - 1] ?? yd!.to) : EMPTY_Y_FORM.to,
    stepsY: y ? clampSteps(yValues.length) : EMPTY_Y_FORM.steps,
    valuesTextY: y ? formatValues(yValues) : EMPTY_Y_FORM.valuesText,
    blockKeysY: y?.kind === 'blockRatio' ? (y.blockKeys ?? []).slice() : [],
    rowKind: kind,
    prompts: prompts.length > 0 ? prompts : [''],
    seeds: seeds && seeds.length > 0 ? seeds : null,
    seed: kind === 'seeds' ? (seeds?.[0] ?? req.seed) : req.seed,
    clips: req.clips === true
  }
}

/** What Reopen puts in the "Use both cards" choice: on for a two-card sweep (its ticks are never carried over, the check is
 *  made again), off for one made on one card. */
export function twoGpuFormFromRequest(req: GridRequest): { twoGpus: boolean; twoReferences: boolean | null; twoSecond: number | null } {
  const t = req.twoGpus
  // A one-card sweep leaves the remembered Model A alone choice as it is (null), and so does a Model file sweep: it never makes
  // those images, whatever the choice was.
  return { twoGpus: !!t, twoReferences: t && req.axis.kind !== 'modelFile' ? t.references !== false : null, twoSecond: t ? (t.second?.index ?? null) : null }
}

// ---- template and recipe ----

/** Why the template cannot render this recipe, or null. */
export function templateFit(template: GridTemplateInfo | null, recipe: MergeRecipe, kind: GridAxisKind | null = null): string | null {
  if (!template || template.error || !template.modelLoader) return null
  const c = template.modelLoader.classType
  if (kind === 'modelFile') {
    return c === 'UNETLoader'
      ? null
      : 'This workflow loads a checkpoint (CheckpointLoaderSimple), which cannot take a diffusion-model file. Choose a workflow with a Load Diffusion Model node.'
  }
  if (c === 'UNETLoader' && recipe.kind !== 'diffusion') {
    return 'This workflow loads a diffusion model (UNETLoader), but the merge on the Merge page uses checkpoints. Choose a workflow with a checkpoint loader or change the merge.'
  }
  if (c === 'CheckpointLoaderSimple' && recipe.kind !== 'checkpoint') {
    return 'This workflow loads a checkpoint (CheckpointLoaderSimple), but the merge on the Merge page uses diffusion models. Choose a workflow with a diffusion model loader or change the merge.'
  }
  return null
}

/** Why the recipe on the Merge page is not ready for a grid, or null. `extraLora`: the sweep brings a LoRA of its own. */
export function recipeReadiness(recipe: MergeRecipe, extraLora = false): string | null {
  if (recipe.mode === 'bake') {
    if (!recipe.a) return 'Choose A on the Merge page.'
    if (!extraLora && !recipe.loras.some((l) => l.name)) return 'Add at least one LoRA on the Merge page.'
  } else {
    if (!recipe.a || !recipe.b) return 'Choose A and B on the Merge page.'
    if (recipe.mode === 'addDifference' && !recipe.c) return 'Choose C on the Merge page.'
    if (recipe.mode === 'blocks' && !recipe.blockNode) return 'Choose a block node on the Merge page.'
  }
  if (recipe.loras.some((l) => !l.name)) return 'Pick a LoRA in every row on the Merge page, or remove the empty ones.'
  return null
}

const MODE_LABEL: Record<MergeRecipe['mode'], string> = {
  weighted: 'Weighted',
  addDifference: 'Add difference',
  blocks: 'Per block',
  bake: 'Bake LoRAs'
}

export interface RecipeSummaryLine {
  label: string
  value: string
}

/** Read-only lines for the Merge card. */
export function recipeLines(recipe: MergeRecipe): RecipeSummaryLine[] {
  const lines: RecipeSummaryLine[] = [
    { label: 'Kind', value: recipe.kind === 'diffusion' ? 'Diffusion models' : 'Checkpoints' },
    { label: 'Mode', value: MODE_LABEL[recipe.mode] },
    { label: 'A', value: recipe.a ? splitName(recipe.a).file : 'not chosen' }
  ]
  if (recipe.mode !== 'bake') lines.push({ label: 'B', value: recipe.b ? splitName(recipe.b).file : 'not chosen' })
  if (recipe.mode === 'addDifference') lines.push({ label: 'C', value: recipe.c ? splitName(recipe.c).file : 'not chosen' })
  if (recipe.mode === 'weighted' || recipe.mode === 'blocks') lines.push({ label: 'Ratio', value: String(recipe.ratio) })
  if (recipe.mode === 'addDifference') lines.push({ label: 'Multiplier', value: String(recipe.multiplier) })
  const loras = loraSummary(recipe.loras, recipe.kind)
  if (loras) lines.push({ label: 'LoRAs', value: loras })
  return lines
}

// ---- start gating ----

export interface GridBlockState {
  connected: boolean
  template: GridTemplateInfo | null
  recipe: MergeRecipe
  axis: AxisOption | null
  valuesText: string
  prompts: string[]
  seed: number
  /** Absent means prompt rows. */
  rowKind?: GridRowKind
  seeds?: number[]
  grids: GridJob[]
  starting: boolean
  /** Model file sweeps: the chosen files. */
  models?: string[]
  /** LoRA file sweeps: the chosen files. */
  loraFiles?: string[]
  /** The second setting (down), already resolved (null or absent: none). */
  axisY?: AxisOption | null
  valuesTextY?: string
  /** Block ratio: the chosen blocks of the first and of the second setting. */
  blockKeys?: string[]
  blockKeysY?: string[]
  /** The blocks this model has for the chosen block node, from the Merge page's check; null or absent while not known. */
  activeInputs?: string[] | null
  /** The Merge page says Per block is not available for this model (no block node fits it). */
  perBlockUnavailable?: boolean
  /** What the Merge page's check has against the LoRAs of this merge; null or absent when nothing, or not checked. */
  loraProblem?: string | null
  /** Why a sweep on two cards cannot go (the option is on and something is missing), or null/absent. */
  twoGpuReason?: string | null
  /** Why no sweep can start now: the second server is being checked, started or stopped. */
  twoGpuBusy?: string | null
}

/** The fields of the Sweep form that gridBlockReason looks at (the grid store holds all of them). */
export interface GridFormSlice extends TwoGpuSlice {
  /** The second card the user picked (null: the first other one). */
  twoSecond?: number | null
  template: GridTemplateInfo | null
  axisKey: string
  valuesText: string
  models: string[]
  loraFiles?: string[]
  loraFileStrength?: number
  blockKeys: string[]
  axisYKey: string
  valuesTextY: string
  blockKeysY: string[]
  rowKind: GridRowKind
  prompts: string[]
  seed: number
  seeds: number[]
  grids: GridJob[]
  starting: boolean
}

/** What gridBlockReason needs, from the form, the Merge page's recipe and its check. The Sweep page and Re-run both use
 *  it, so neither can leave out a field of the form. */
export function buildBlockState(connected: boolean, f: GridFormSlice, recipe: MergeRecipe, check: (Pick<MergeCheck, 'blockNodes'> & Partial<Pick<MergeCheck, 'a' | 'loras'>>) | null): GridBlockState {
  const axis = resolveAxisOption(recipe, f.axisKey)
  return {
    connected,
    template: f.template,
    recipe,
    axis,
    axisY: resolveAxisOptionY(recipe, f.axisYKey, axis?.key ?? f.axisKey),
    valuesText: f.valuesText,
    valuesTextY: f.valuesTextY,
    models: f.models,
    loraFiles: f.loraFiles,
    blockKeys: f.blockKeys,
    blockKeysY: f.blockKeysY,
    activeInputs: activeBlockInputs(check, recipe),
    loraProblem: sweepLoraProblem(recipe, check, axis?.axis.kind === 'loraFile' ? axis.axis.loraIndex : null),
    perBlockUnavailable: perBlockState(check) === 'unavailable',
    rowKind: f.rowKind,
    prompts: f.prompts,
    seed: f.seed,
    seeds: f.seeds,
    grids: f.grids,
    starting: f.starting,
    // Only when the page has the option (every older caller leaves these out).
    ...(f.twoGpus !== undefined || f.twoState !== undefined
      ? { twoGpuReason: twoGpuReason(f, twoGpuKeyOfForm(f, recipe)), twoGpuBusy: twoGpuBusyReason(f.twoState) }
      : {})
  }
}

/**
 * The Merge page's LoRA problems, as the reason a sweep of this recipe cannot start; null when there is none. The check
 * counts only when it names exactly the recipe's model A and LoRAs (the Merge store drops it when any of them changes).
 * `swept`: the slot LoRA files take the place of; its own file is not used.
 */
export function sweepLoraProblem(recipe: MergeRecipe, check: Partial<Pick<MergeCheck, 'a' | 'loras'>> | null, swept: number | null = null): string | null {
  const names = loraNames(recipe.loras)
  if (!check?.a || check.a.name !== recipe.a || !check.loras?.length || check.loras.length !== names.length) return null
  if (!check.loras.every((l, i) => l.name === names[i])) return null
  const used = swept === null ? check.loras : check.loras.filter((_, i) => i !== swept)
  return loraRules(used, recipe.kind).problems.join(' ') || null
}

/** A request for the two-card check from a form that may be unfinished (no workflow, empty prompts, bad values): the check only
 *  reads how many prompts or seeds there are and which model files the merge loads. */
export function checkRequestOf(f: GridFormSlice, recipe: MergeRecipe): GridRequest {
  const axis = resolveAxisOption(recipe, f.axisKey) ?? { key: 'ratio', axis: { kind: 'ratio' as const, loraIndex: null }, label: '' }
  const opt = resolveAxisOptionY(recipe, f.axisYKey, axis.key)
  return buildGridRequest({
    recipe,
    axis,
    valuesText: f.valuesText,
    models: f.models,
    loraFiles: f.loraFiles,
    loraFileStrength: f.loraFileStrength,
    blockKeys: f.blockKeys,
    axisY: opt,
    valuesTextY: f.valuesTextY,
    blockKeysY: f.blockKeysY,
    rowKind: f.rowKind,
    prompts: f.prompts,
    seeds: f.seeds,
    seed: f.seed,
    templatePath: f.template?.path ?? ''
  })
}

/** The key of the two-card check for a form as it is now. */
export function twoGpuKeyOfForm(f: GridFormSlice, recipe: MergeRecipe): string {
  return twoGpuKey(checkRequestOf(f, recipe), f.twoSecond ?? null)
}

export function gridIsActive(status: GridStatus): boolean {
  return status === 'running'
}

/** The axis of a setting with what the checks need (kind, LoRA index, blocks); values are not needed. */
function checkAxis(opt: AxisOption, blockKeys: string[] | undefined): GridAxis {
  return { ...opt.axis, values: [], ...(opt.axis.kind === 'blockRatio' ? { blockKeys: blockKeys ?? [] } : {}) }
}

/** Why one setting's own values or blocks cannot be used, or null. */
function settingProblem(opt: AxisOption, valuesText: string, blockKeys: string[] | undefined, active: string[] | null | undefined): string | null {
  const ve = valuesError(opt.axis.kind, valuesText)
  if (ve) return ve
  return opt.axis.kind === 'blockRatio' ? blockKeysProblem(blockKeys ?? [], active) : null
}

/** Why Start sweep is off, most useful reason first; null when it can start. */
export function gridBlockReason(s: GridBlockState): string | null {
  if (s.grids.some((g) => gridIsActive(g.status))) return 'A grid is still running. Wait for it or cancel it.'
  // The second server of an earlier or starting sweep holds a card: no sweep starts until it is gone.
  if (s.twoGpuBusy) return s.twoGpuBusy
  if (!s.connected) return 'Connect to ComfyUI on the Server page first.'
  if (!s.template) return 'Choose a workflow first.'
  if (s.template.error) return 'Fix the workflow first.'
  const modelFile = s.axis?.axis.kind === 'modelFile'
  // Whichever setting is swept, the merge is Per block: the Merge page's rule for when that is possible applies.
  if (!modelFile && s.recipe.mode === 'blocks' && s.perBlockUnavailable) return PER_BLOCK_UNAVAILABLE_TEXT
  const loraFile = s.axis?.axis.kind === 'loraFile'
  const extraSlot = s.axis?.axis.extraSlot === true
  const gone = s.axis ? loraFileGoneText(s.axis.key) : null
  const ready = modelFile ? null : recipeReadiness(s.recipe, extraSlot || gone !== null)
  if (ready) return ready
  const fit = templateFit(s.template, s.recipe, modelFile ? 'modelFile' : null)
  if (fit) return modelFile ? 'The workflow needs a Load Diffusion Model node.' : 'The workflow does not fit the merge.'
  if (gone) return gone
  // A sweep of model files uses no LoRA of the Merge page.
  if (!modelFile && s.loraProblem) return s.loraProblem
  if (!s.axis) return 'The merge has nothing to vary. Use a ratio, a multiplier or a LoRA.'
  if (extraSlot && s.recipe.loras.length >= MAX_LORAS) return LORA_SLOTS_FULL
  const ve = modelFile ? modelsError(s.models ?? []) : loraFile ? loraFilesError(s.loraFiles ?? []) : settingProblem(s.axis, s.valuesText, s.blockKeys, s.activeInputs)
  if (ve) return ve
  // A second setting never goes with a Model file sweep.
  const y = modelFile ? null : (s.axisY ?? null)
  if (y) {
    const ye = settingProblem(y, s.valuesTextY ?? '', s.blockKeysY, s.activeInputs)
    if (ye) return `Second setting: ${ye}`
    const pair = axisPairProblem(checkAxis(s.axis, s.blockKeys), checkAxis(y, s.blockKeysY))
    if (pair) return pair
  }
  if (!modelFile) {
    const axes = [checkAxis(s.axis, s.blockKeys), ...(y ? [checkAxis(y, s.blockKeysY)] : [])]
    if (axes.some((a) => a.kind === 'ratio') && !ratioHasEffect(s.recipe, axes, s.activeInputs ?? [])) {
      return 'The ratio changes nothing here: every block has its own value on the Merge page or in the block setting. Choose another setting, or reset the blocks on the Merge page.'
    }
  }
  const kind = s.rowKind ?? 'prompts'
  const pe = rowsError(kind, s.prompts, s.seeds ?? [])
  if (pe) return pe
  if (kind === 'prompts' && !validSeed(s.seed)) return 'The seed must be a whole number from 0 up.'
  // Never quietly on one card: with Use both cards on, a reason here turns Start off.
  if (s.twoGpuReason) return s.twoGpuReason
  if (s.starting) return 'Starting.'
  return null
}

// ---- jobs ----

/**
 * The warnings of a sweep, for its result card and the Results page. A saved file may hold anything, so what is not as
 * expected is left out. Nothing is said when ComfyUI skipped no weight it logged: that does not mean all of them were
 * applied (ComfyUI keeps a loaded LoRA and does not log it again).
 */
export function sweepWarnings(job: Pick<GridJob, 'notes' | 'loraNotLoaded'>): string[] {
  const texts = (v: unknown): string[] => (Array.isArray(v) ? v.filter((t): t is string => typeof t === 'string' && t !== '') : [])
  return [...new Set([...texts(job.notes), ...texts([loraNotLoadedText(job.loraNotLoaded)])])]
}

export const GRID_STATUS: Record<GridStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

/** Which of two versions of the same grid to keep: a finished one is never replaced by a running one, unless its missing images
 *  are being made since then ("Finish missing images" gives the grid a later resumedAt). */
export function newerGrid(old: GridJob, incoming: GridJob): GridJob {
  const later = resumedAtOf(incoming) - resumedAtOf(old)
  if (later !== 0) return later > 0 ? incoming : old
  const oldDone = old.status !== 'running'
  const newDone = incoming.status !== 'running'
  if (oldDone && !newDone) return old
  return incoming
}

/** Replaces or adds a grid by id, newest first. */
export function upsertGrid(grids: GridJob[], job: GridJob): GridJob[] {
  const i = grids.findIndex((g) => g.id === job.id)
  if (i >= 0) {
    const next = grids.slice()
    next[i] = newerGrid(grids[i], job)
    return next
  }
  return [job, ...grids].sort((a, b) => b.createdAt - a.createdAt)
}

/** A full list from grid:list merged with what events already told us. */
export function mergeGridList(current: GridJob[], listed: GridJob[]): GridJob[] {
  let next = current
  for (const j of listed) next = upsertGrid(next, j)
  return next
}

export function removeGrid(grids: GridJob[], id: string): GridJob[] {
  return grids.filter((g) => g.id !== id)
}

/** The grid to show: the picked one if it still exists, else the running one, else the newest. */
export function pickShownGrid(grids: GridJob[], selectedId: string | null): GridJob | null {
  return grids.find((g) => g.id === selectedId) ?? grids.find((g) => g.status === 'running') ?? grids[0] ?? null
}

export function cellAt(job: GridJob, col: number, row: number): GridCell | undefined {
  return job.cells.find((c) => c.col === col && c.row === row)
}

export function gridDims(job: GridJob): { cols: number; rows: number } {
  return { cols: job.request.axis.values.length, rows: gridRowCount(job.request) }
}

/** "4 x 6 x 2" with a second setting (columns x Y rows x pages), "4 x 2" without (columns x rows). */
export function gridDimsText(req: GridRequest): string {
  const cols = req.axis.values.length
  return req.axisY ? `${cols} x ${gridYCount(req)} x ${gridPageCount(req)}` : `${cols} x ${gridRowCount(req)}`
}

/** The first row of a page, and how many rows it holds (the whole grid without a second setting). */
export function pageRowSpan(req: GridRequest, page: number): { first: number; count: number } {
  if (!req.axisY) return { first: 0, count: gridRowCount(req) }
  const ny = gridYCount(req)
  return { first: page * ny, count: ny }
}

/** The page to show: the wanted one kept inside the grid's pages (always 0 without a second setting). */
export function clampPage(req: GridRequest, page: number): number {
  if (!req.axisY) return 0
  return Math.min(Math.max(0, Math.floor(Number.isFinite(page) ? page : 0)), Math.max(0, gridPageCount(req) - 1))
}

/** "page 2, column 3, row 1" for a cell; the page is left out when the grid has one. Without a second setting: "column 3, row 1". */
export function cellPlaceText(req: GridRequest, c: GridCellRef): string {
  if (!req.axisY) return `column ${c.col + 1}, row ${c.row + 1}`
  const { page, yi } = gridRowParts(req, c.row)
  const where = `column ${c.col + 1}, row ${yi + 1}`
  return gridPageCount(req) > 1 ? `page ${page + 1}, ${where}` : where
}

/** Fraction 0..1 of the running cell, null when unknown. */
export function cellFraction(p: GridJob['progress']): number | null {
  if (!p || !(p.max > 0)) return null
  return Math.min(1, Math.max(0, p.value / p.max))
}

export function cellsDone(job: GridJob): number {
  return job.cells.filter((c) => c.status === 'done').length
}

/** "Ratio", "Multiplier" or "<lora> strength" without a value. */
export function axisLabelShort(job: GridJob): string {
  return axisLabel(job.request.axis, job.request.recipe, Number.NaN).replace(/ NaN$/, '')
}

/** The name of the second setting without a value, or null. */
export function axisYLabelShort(job: GridJob): string | null {
  return gridYLabel(job.request, -1)
}

/** "Ratio" or "Ratio and Strength of my_lora": every setting the sweep varies. */
export function axesLabelShort(job: GridJob): string {
  const y = axisYLabelShort(job)
  return y ? `${axisLabelShort(job)} and ${y}` : axisLabelShort(job)
}

/** Where the files of a LoRA file sweep went and the strength they ran at: "in place of cat at strength 0.8". The strength is left
 *  out when the second setting sets it; '' when there is nothing to say. */
export function loraFilesPlace(req: Pick<GridRequest, 'recipe' | 'axis' | 'axisY'>): string {
  const { recipe, axis, axisY } = req
  const own = axis.kind === 'loraFile' ? recipe.loras[axis.loraIndex ?? -1] : undefined
  if (!own) return ''
  // The same LoRA twice in the merge: its number says which one.
  const twice = recipe.loras.filter((l) => l.name === own.name).length > 1
  const place = axis.extraSlot ? [] : [`in place of ${stem(own.name)}${twice ? ` (LoRA ${(axis.loraIndex ?? 0) + 1})` : ''}`]
  const clip = recipe.kind === 'checkpoint' && own.clipStrength !== own.strength ? ` (text ${round4(own.clipStrength)})` : ''
  const swept = axisY?.kind === 'loraStrength' && axisY.loraIndex === axis.loraIndex
  return [...place, ...(swept ? [] : [`at strength ${round4(own.strength)}${clip}`])].join(' ')
}

/** The same as a last part of the line under a sweep's title. */
export function loraFilesNote(req: GridRequest): string {
  const place = loraFilesPlace(req)
  return place ? `, LoRA files ${place}` : ''
}

export function formatDate(ms: number): string {
  const d = new Date(ms)
  const p = (n: number): string => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

// ---- image cache ----

export const imageKey = (gridId: string, file: string): string => `${gridId}/${file}`

/** The cache without images of grids that are gone (deleted or no longer listed). */
export function pruneImages(images: Record<string, string>, grids: GridJob[]): Record<string, string> {
  const ids = new Set(grids.map((g) => g.id))
  const next: Record<string, string> = {}
  for (const [k, v] of Object.entries(images)) if (ids.has(k.slice(0, k.indexOf('/')))) next[k] = v
  return next
}

export function dropGridImages(images: Record<string, string>, gridId: string): Record<string, string> {
  const next: Record<string, string> = {}
  for (const [k, v] of Object.entries(images)) if (!k.startsWith(`${gridId}/`)) next[k] = v
  return next
}

/** The image cache holds at most this many characters (about 400 MB) besides the images in use. */
export const IMAGE_CACHE_MAX_CHARS = 400_000_000

/** The cache cut down to `max` characters: the oldest images go first, one that `keep` says is in use never does, even when
 *  that leaves the cache over the cap. Returns the same object when nothing goes. */
export function capImages(images: Record<string, string>, keep: (key: string) => boolean, max = IMAGE_CACHE_MAX_CHARS): Record<string, string> {
  let total = 0
  for (const v of Object.values(images)) total += v.length
  if (total <= max) return images
  const next: Record<string, string> = {}
  let dropped = false
  for (const [k, v] of Object.entries(images)) {
    if (total > max && !keep(k)) {
      total -= v.length
      dropped = true
    } else next[k] = v
  }
  return dropped ? next : images
}

/** Cache keys of the finished images of `cells` (what a screen shows). */
export function doneImageKeys(job: GridJob, cells: GridCellRef[]): string[] {
  const keep = wanted(cells)
  return job.cells.filter((c) => keep(c) && c.status === 'done' && c.file).map((c) => imageKey(job.id, c.file as string))
}

/** At most this many cell images are fetched at once. */
export const IMAGE_FETCH_LIMIT = 4

/** Lets `max` tasks run at once; the others wait their turn in the order they asked. */
export class Limiter {
  private active = 0
  private waiting: Array<() => void> = []
  constructor(private readonly max: number) {}
  /** Resolves when a slot is free; the caller must call release() when done. */
  acquire(): Promise<void> {
    if (this.active < this.max) {
      this.active++
      return Promise.resolve()
    }
    return new Promise((resolve) => this.waiting.push(resolve))
  }
  release(): void {
    const next = this.waiting.shift()
    // The slot passes straight to the next task.
    if (next) next()
    else this.active = Math.max(0, this.active - 1)
  }
}

/** Image keys whose cell changed between two versions of a grid (another state or another file): a failed fetch of
 *  those may work now. */
export function changedImageKeys(prev: GridJob | undefined, next: GridJob): string[] {
  if (!prev) return []
  const keys: string[] = []
  for (const c of next.cells) {
    const old = cellAt(prev, c.col, c.row)
    if (!old || (old.status === c.status && old.file === c.file)) continue
    if (old.file) keys.push(imageKey(prev.id, old.file))
    if (c.file) keys.push(imageKey(next.id, c.file))
  }
  return keys
}

/** The failed-image marks without the ones of a grid. */
export function dropGridFailures(failed: Record<string, true>, gridId: string): Record<string, true> {
  const next: Record<string, true> = {}
  for (const k of Object.keys(failed)) if (!k.startsWith(`${gridId}/`)) next[k] = true
  return next
}

/** True when some cell image of the grid is marked as failed. */
export function hasFailedImages(failed: Record<string, true>, gridId: string): boolean {
  return Object.keys(failed).some((k) => k.startsWith(`${gridId}/`))
}

/** `only`: the cells that count (absent: every cell). */
const wanted = (only: GridCellRef[] | undefined): ((c: GridCell) => boolean) => {
  if (!only) return () => true
  const set = new Set(only.map((c) => `${c.col}/${c.row}`))
  return (c) => set.has(`${c.col}/${c.row}`)
}

/** Files of a grid that are done and not yet cached (only those of the cells in `only`, when given). */
export function missingImages(job: GridJob, images: Record<string, string>, only?: GridCellRef[]): string[] {
  const keep = wanted(only)
  return job.cells.filter((c) => keep(c) && c.status === 'done' && c.file && !(imageKey(job.id, c.file) in images)).map((c) => c.file as string)
}

/** Done cells whose image is not cached yet (column, row, file), in row-major order (only the cells in `only`, when given). */
export function doneCellsMissing(job: GridJob, images: Record<string, string>, only?: GridCellRef[]): Array<{ col: number; row: number; file: string }> {
  const keep = wanted(only)
  return job.cells
    .filter((c) => keep(c) && c.status === 'done' && c.file && !(imageKey(job.id, c.file) in images))
    .map((c) => ({ col: c.col, row: c.row, file: c.file as string }))
    .sort((a, b) => a.row - b.row || a.col - b.col)
}

/** The cells of one page, in row-major order (all cells without a second setting). */
export function pageCells(req: GridRequest, page: number): GridCellRef[] {
  const { first, count } = pageRowSpan(req, page)
  const out: GridCellRef[] = []
  for (let row = first; row < first + count; row++) for (let col = 0; col < req.axis.values.length; col++) out.push({ col, row })
  return out
}

/**
 * The cells whose images the screen needs: the page shown (or, in stars-only view, the starred cells), plus the cells
 * picked for comparing and the one open at full size. A sweep can have 256 full-size images, kept as base64: the
 * others are not fetched.
 */
export function cellsToFetch(req: GridRequest, view: { page: number; starredOnly?: boolean; stars?: GridCellRef[]; picks?: GridCellRef[]; open?: GridCellRef | null }): GridCellRef[] {
  const base = view.starredOnly ? (view.stars ?? []) : pageCells(req, view.page)
  const seen = new Set<string>()
  const out: GridCellRef[] = []
  for (const c of [...base, ...(view.picks ?? []), ...(view.open ? [view.open] : [])]) {
    const id = `${c.col}/${c.row}`
    if (seen.has(id)) continue
    seen.add(id)
    out.push({ col: c.col, row: c.row })
  }
  return out
}

/** "column 2, row 1; column 3, row 1" for the cells that could not be fetched. With a second setting the cells are named
 *  as the page shows them: "page 2, column 3, row 1". */
export function cellListText(cells: Array<{ col: number; row: number }>, req?: GridRequest): string {
  return cells.map((c) => (req ? cellPlaceText(req, c) : `column ${c.col + 1}, row ${c.row + 1}`)).join('; ')
}

// ---- composed image ----

export interface GridLayout {
  pad: number
  gap: number
  labelW: number
  headerH: number
  /** Height of the title line above the column headers (the page's prompt or seed); 0 when there is none. */
  titleH: number
  cellW: number
  cellH: number
  width: number
  height: number
}

/** Sizes of the composed picture: cells scaled down (never up) so the whole picture is at most `maxWidth` wide and
 *  has at most GRID_IMAGE_MAX_PIXELS pixels.
 *  `titleH`: room for a title above the headers (a sweep page names its prompt or seed there). */
export function layoutGrid(cols: number, rows: number, naturalW: number, naturalH: number, maxWidth = GRID_IMAGE_MAX_WIDTH, titleH = 0): GridLayout {
  const pad = 24
  const gap = 8
  const labelW = 240
  const headerH = 56
  const avail = maxWidth - pad * 2 - labelW - gap * (cols - 1) - gap
  const heightOf = (w: number): number => Math.max(16, Math.round((naturalH * w) / naturalW))
  const fullW = (w: number): number => pad * 2 + labelW + gap + cols * w + gap * (cols - 1)
  const fullH = (h: number): number => pad * 2 + titleH + headerH + rows * h + gap * (rows - 1)
  let cellW = Math.max(16, Math.min(naturalW, Math.floor(avail / cols)))
  while (cellW > 16 && fullW(cellW) * fullH(heightOf(cellW)) > GRID_IMAGE_MAX_PIXELS) cellW--
  const cellH = heightOf(cellW)
  return {
    pad,
    gap,
    labelW,
    headerH,
    titleH,
    cellW,
    cellH,
    width: fullW(cellW),
    height: fullH(cellH)
  }
}

/** The main process cuts a suggested file name (without .png) at this many characters. */
export const FILE_STEM_MAX = 100

/** A setting's name as it goes into a file name. */
export const cleanNamePart = (t: string): string => t.replace(/[^A-Za-z0-9_-]+/g, '_')

/** The names cut (the longest first, one character at a time) until together they are at most `room` characters; names that
 *  already fit stay as they are. Each keeps at least one character. */
export function fitNameParts(parts: string[], room: number): string[] {
  const out = parts.slice()
  let total = out.reduce((n, p) => n + p.length, 0)
  while (total > room) {
    let at = 0
    for (let i = 1; i < out.length; i++) if (out[i].length > out[at].length) at = i
    if (out[at].length <= 1) break
    out[at] = out[at].slice(0, -1)
    total--
  }
  return out
}

/** File name of the saved grid picture. With a second setting both settings and the page (1-based) are in it, so the
 *  pictures of different pages never share a name. The setting names are shortened so the whole name (without .png) is at most
 *  FILE_STEM_MAX characters: the page and the date are never cut off. */
export function gridImageName(job: GridJob, page = 0): string {
  const day = formatDate(job.createdAt).slice(0, 10)
  if (!job.request.axisY) {
    const [x] = fitNameParts([cleanNamePart(axisLabelShort(job))], FILE_STEM_MAX - `grid__${day}`.length)
    return `grid_${x}_${day}.png`
  }
  const tail = `_page${clampPage(job.request, page) + 1}_${day}`
  const [x, y] = fitNameParts([cleanNamePart(axisLabelShort(job)), cleanNamePart(axisYLabelShort(job) ?? '')], FILE_STEM_MAX - `grid__by_`.length - tail.length)
  return `grid_${x}_by_${y}${tail}.png`
}

/** The page of a grid that the screen wants: the page picked for that grid, else the first one (a page picked for another
 *  grid never counts). */
export function pageForGrid(wanted: { id: string | null | undefined; page: number }, gridId: string | null | undefined): number {
  return gridId && wanted.id === gridId ? wanted.page : 0
}

// ---- remembered template ----

export function rememberTemplatePath(path: string | null): void {
  try {
    if (path) localStorage.setItem(TEMPLATE_STORAGE_KEY, path)
    else localStorage.removeItem(TEMPLATE_STORAGE_KEY)
  } catch {
    /* storage may be unavailable */
  }
}

export function recalledTemplatePath(): string | null {
  try {
    return localStorage.getItem(TEMPLATE_STORAGE_KEY) || null
  } catch {
    return null
  }
}

/** Why "Add to queue" is off on the Sweep page: the form's reasons only (a grid running or starting does not matter). */
export function gridQueueReason(s: GridBlockState): string | null {
  // The queue waits for a card that is busy, so only the form's own reasons count (the two-card check does).
  return gridBlockReason({ ...s, grids: [], starting: false, twoGpuBusy: null })
}
