// Pure helpers for the History page (no React, no IPC): labels, summaries, filtering, and what Re-run checks.
import { MAX_LORA_MERGE_INPUTS, loraBlocksField, type LoraMergeRecipe } from '@shared/loraMerge'
import { QUANT_JOB_STATUS, quantFormatLabel, quantJobIsActive, quantRecipeSummary, validQuantName } from './quant'
import { MEASURE_JOB_STATUS, measureJobIsActive, runsText } from './quantMeasure'
import { rentalEndNotice } from './quantVast'
import { formatUsd } from './quantVast'
import { VERIFY_JOB_STATUS, verifyJobIsActive, verifyMeanSsim, seedsText } from './quantVerify'
import type { HistoryEntry } from '@shared/history'
import type { MergeRecipe } from '@shared/merge'
import { combineJobIsActive, combineRecipeSummary, combineStatusView, validCombineName } from './combine'
import { extractJobIsActive, extractRecipeSummary, extractStatusView, validExtractName } from './extract'
import { GRID_STATUS, formatDate, loraFilesPlace, round4 } from './grid'
import { LORA_JOB_STATUS, isReweight, loraJobIsActive, recipeSummary as loraRecipeSummary, validLoraOutputName, type LoraRow } from './loraMerge'
import { JOB_STATUS, jobIsActive, splitName, validOutputName } from './merge'
import { blockKeysLabel, gridRowKind, loraFileLabels, lorasOfSweep, type GridAxis, type GridJob, type GridRequest } from '@shared/grid'
import { twoGpuSummary } from './twoGpu'

export type HistoryFilter = 'all' | 'merges' | 'loraMerges' | 'extracts' | 'quantize' | 'measure' | 'verify' | 'grids'

export const HISTORY_FILTERS: Array<{ value: HistoryFilter; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'merges', label: 'Merges' },
  { value: 'loraMerges', label: 'LoRA merges' },
  { value: 'extracts', label: 'Extracts' },
  { value: 'quantize', label: 'Quantize' },
  { value: 'measure', label: 'Measure' },
  { value: 'verify', label: 'Verify' },
  { value: 'grids', label: 'Grids' }
]

// ---- tolerant readers: one broken entry must never blank the page ----

const asArr = <T>(v: T[] | null | undefined): T[] => (Array.isArray(v) ? v : [])
const finite = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0)
function safe<T>(fn: () => T, fallback: T): T {
  try {
    return fn()
  } catch {
    return fallback
  }
}

const KINDS = ['merge', 'loraMerge', 'extract', 'combine', 'quantize', 'quantMeasure', 'quantVerify', 'grid']

/** True when the entry has the shape the page needs at all: a known kind and a job with an id. */
export function entryReadable(e: HistoryEntry | null | undefined): boolean {
  return safe(() => !!e && typeof e === 'object' && KINDS.includes(e.kind) && !!e.job && typeof e.job === 'object' && typeof e.job.id === 'string' && e.job.id !== '', false)
}

export function entryId(e: HistoryEntry): string {
  return `${e?.kind}:${e?.job?.id}`
}

/** A list key per entry, all different. It does not depend on the position, so a row keeps its key while the list is
 *  filtered; an id that is there twice gets a number. */
export function entryRowKeys(entries: HistoryEntry[]): string[] {
  const seen = new Map<string, number>()
  return entries.map((e) => {
    const id = entryId(e)
    const n = seen.get(id) ?? 0
    seen.set(id, n + 1)
    return `${id}#${n}`
  })
}

/** createdAt as a finite number (0 when missing or not a number). */
export function entryCreatedAt(e: HistoryEntry): number {
  return safe(() => finite(e.job.createdAt), 0)
}

/** Newest first (stable for equal times); values that are not entries are dropped. */
export function sortEntries(entries: HistoryEntry[]): HistoryEntry[] {
  return asArr(entries)
    .filter((e) => !!e && typeof e === 'object')
    .sort((a, b) => entryCreatedAt(b) - entryCreatedAt(a))
}

const MERGE_KIND_LABEL: Record<MergeRecipe['mode'], string> = {
  weighted: 'Merge',
  addDifference: 'Add difference',
  blocks: 'Per block',
  bake: 'Bake'
}

/** Merge / Bake / Add difference / Per block / LoRA merge (LoRA shrink or LoRA re-weight for one LoRA) / Grid. */
export function entryKindLabel(e: HistoryEntry): string {
  return safe(() => {
    if (e.kind === 'merge') return MERGE_KIND_LABEL[e.job.recipe.mode] ?? 'Merge'
    if (e.kind === 'quantMeasure') return 'Measure'
    if (e.kind === 'quantVerify') return 'Verify'
    if (e.kind === 'extract') return 'Extract'
    if (e.kind === 'combine') return 'Combine'
    // One LoRA shrunk to a smaller rank is not a merge: the entry says so.
    if (e.kind === 'loraMerge' && e.job.recipe.inputs.length === 1) return e.job.recipe.mode === 'concat' ? 'LoRA re-weight' : 'LoRA shrink'
    return e.kind === 'loraMerge' ? 'LoRA merge' : e.kind === 'quantize' ? 'Quantize' : e.kind === 'grid' ? 'Grid' : 'Entry'
  }, 'Entry')
}

const UNKNOWN_STATUS = { label: 'Unknown', tone: 'idle' as const, busy: false }

export function entryStatus(e: HistoryEntry): { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean } {
  return safe(() => {
    if (e.kind === 'merge') return JOB_STATUS[e.job.status] ?? UNKNOWN_STATUS
    if (e.kind === 'loraMerge') return LORA_JOB_STATUS[e.job.status] ?? UNKNOWN_STATUS
    if (e.kind === 'extract') return extractStatusView(e.job)
    if (e.kind === 'combine') return combineStatusView(e.job)
    if (e.kind === 'quantize') return QUANT_JOB_STATUS[e.job.status] ?? UNKNOWN_STATUS
    if (e.kind === 'quantMeasure') {
      const status = MEASURE_JOB_STATUS[e.job.status] ?? UNKNOWN_STATUS
      return e.job.request?.target === 'vast' && rentalEndNotice(e.job.rental, true, e.job.error)?.tone === 'danger' ? { ...status, tone: 'danger' } : status
    }
    if (e.kind === 'quantVerify') return VERIFY_JOB_STATUS[e.job.status] ?? UNKNOWN_STATUS
    return GRID_STATUS[e.job.status] ?? UNKNOWN_STATUS
  }, UNKNOWN_STATUS)
}

const stem = (name: string | null | undefined): string =>
  typeof name === 'string' && name ? splitName(name).file.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '') : '?'
const num = (v: unknown): string => String(round4(finite(v)))

/** A setting a grid sweeps; its value is left out of the merge summary because every column (or row) differs. */
export interface SweepOmit {
  kind: GridAxis['kind']
  loraIndex: number | null
  /** blockRatio: the blocks the sweep sets (they are not counted as fixed blocks). */
  blockKeys?: string[]
}

/** `omitIndexes`: without their strength. `left`: a slot that files of the sweep take, left out. */
function loraText(r: MergeRecipe, omitIndexes: number[], left: number | null): string {
  return asArr(r.loras)
    .map((l, i) => ({ l, i }))
    .filter(({ l, i }) => !!l && !!l.name && i !== left)
    .map(({ l, i }) => {
      if (omitIndexes.includes(i)) return stem(l.name)
      const clip = r.kind === 'checkpoint' && l.clipStrength !== l.strength ? ` (text ${num(l.clipStrength)})` : ''
      return `${stem(l.name)} × ${num(l.strength)}${clip}`
    })
    .join(', ')
}

/** One line about a merge recipe: its sources and numbers. `omit` leaves the swept setting (or two settings) out. */
export function mergeRecipeSummary(r: MergeRecipe, omit: SweepOmit | SweepOmit[] | null = null): string {
  if (!r || typeof r !== 'object') return ''
  const swept = omit === null || omit === undefined ? [] : Array.isArray(omit) ? omit : [omit]
  const has = (kind: SweepOmit['kind']): boolean => swept.some((o) => o?.kind === kind)
  const loras = loraText(r, swept.filter((o) => o?.kind === 'loraStrength' && o.loraIndex !== null).map((o) => o.loraIndex as number), swept.find((o) => o?.kind === 'loraFile')?.loraIndex ?? null)
  if (r.mode === 'bake') return loras ? `${stem(r.a)} + ${loras}` : stem(r.a)
  let base: string
  if (r.mode === 'addDifference') base = `${stem(r.a)} + (${stem(r.b)} − ${stem(r.c)})${has('multiplier') ? '' : ` × ${num(r.multiplier)}`}`
  else if (r.mode === 'blocks') {
    const rest = has('ratio') ? '' : `, the rest ${num(r.ratio)}`
    // Blocks a sweep sets are not fixed changes: they are not counted.
    const sweptKeys = new Set(swept.flatMap((o) => (o?.kind === 'blockRatio' ? asArr(o.blockKeys) : [])))
    const changed = Object.keys(r.blocks ?? {}).filter((k) => !sweptKeys.has(k)).length
    base = `${stem(r.a)} / ${stem(r.b)} per block (${changed} changed${rest})`
  } else if (has('ratio')) base = `${stem(r.a)} + ${stem(r.b)}`
  else base = `${stem(r.a)} × ${num(r.ratio)} + ${stem(r.b)} × ${num(1 - finite(r.ratio))}`
  return loras ? `${base}; LoRAs: ${loras}` : base
}

function gridRows(req: GridRequest | undefined): number {
  return gridRowKind(req ?? ({} as GridRequest)) === 'seeds' ? asArr(req?.seeds).length : asArr(req?.prompts).length
}

function axisName(a: GridAxis | undefined, recipe: MergeRecipe | undefined): string {
  if (!a) return 'Setting'
  if (a.kind === 'ratio') return 'Ratio'
  if (a.kind === 'multiplier') return 'Multiplier'
  if (a.kind === 'modelFile') return 'Model file'
  if (a.kind === 'loraFile') return 'LoRA file'
  if (a.kind === 'blockRatio') {
    const keys = asArr(a.blockKeys).filter((k) => typeof k === 'string')
    return keys.length > 0 ? `${blockKeysLabel(keys)} ratio` : 'Block ratio'
  }
  const l = a.loraIndex !== null && a.loraIndex !== undefined ? asArr(recipe?.loras)[a.loraIndex] : undefined
  return `${l ? stem(l.name) : 'LoRA'} strength`
}

/** "Ratio 0 to 1 (5 values)" for one setting of a grid. */
function axisSummary(a: GridAxis | undefined, recipe: MergeRecipe | undefined): string {
  const values = asArr(a?.values)
  if (a?.kind === 'loraFile') {
    const files = asArr(a.loraFiles).filter((f) => typeof f === 'string')
    return `LoRA file (${files.length} files: ${loraFileLabels(files).join(', ')})`
  }
  const range = values.length > 0 ? ` ${num(values[0])} to ${num(values[values.length - 1])}` : ''
  return `${axisName(a, recipe)}${range} (${values.length} values)`
}

/** The second setting; the strength of LoRA files is not that of one file, so it goes without a LoRA's name. */
function downAxis(req: GridRequest): GridAxis | undefined {
  const [x, y] = [req.axis, req.axisY]
  return x?.kind === 'loraFile' && y?.kind === 'loraStrength' && y.loraIndex === x.loraIndex ? { ...y, loraIndex: null } : y
}

function sweepOmit(a: GridAxis | undefined): SweepOmit | null {
  return a ? { kind: a.kind, loraIndex: a.loraIndex ?? null, blockKeys: asArr(a.blockKeys).filter((k) => typeof k === 'string') } : null
}

/** Said of a sweep made with "Add to this sweep". */
function addedSummary(job: GridJob): string {
  const n = job.continuedFrom?.reused
  return typeof n === 'number' && n > 0 ? ` Made from an earlier sweep with Add to this sweep: ${n} ${n === 1 ? 'image was' : 'images were'} copied from it.` : ''
}

/** A short recipe summary (sources and numbers) for any entry; '' when it cannot be read. */
export function entrySummary(e: HistoryEntry): string {
  return safe(() => {
    if (e.kind === 'merge') return mergeRecipeSummary(e.job.recipe)
    if (e.kind === 'loraMerge') return loraRecipeSummary(e.job.recipe)
    if (e.kind === 'extract') return extractRecipeSummary(e.job.recipe)
    if (e.kind === 'combine') return combineRecipeSummary(e.job.recipe, e.job.output)
    if (e.kind === 'quantize') return quantEntrySummary(e.job)
    if (e.kind === 'quantMeasure') return measureEntrySummary(e.job)
    if (e.kind === 'quantVerify') return verifyEntrySummary(e.job)
    const req = e.job.request
    if (req?.axis?.kind === 'modelFile') {
      const rows = gridRows(req)
      const names = asArr(req.axis.models).map((m) => stem(m)).join(', ')
      return `Model file (${asArr(req.axis.models).length} files), ${rows} ${gridRowKind(req) === 'seeds' ? 'seed' : 'prompt'} row${rows === 1 ? '' : 's'}. ${names}${twoGpuSummary(req)}${addedSummary(e.job)}`
    }
    const rows = gridRows(req)
    // With a second setting every prompt or seed is a page of X across and Y down.
    const rowText = `${rows} ${gridRowKind(req) === 'seeds' ? 'seed' : 'prompt'} ${req?.axisY ? 'page' : 'row'}${rows === 1 ? '' : 's'}`
    const place = safe(() => loraFilesPlace(req), '')
    const first = `${axisSummary(req?.axis, req?.recipe)}${place ? ` ${place}` : ''}`
    const settings = req?.axisY ? `${first} by ${axisSummary(downAxis(req), req.recipe)}` : first
    const omit = [sweepOmit(req?.axis), sweepOmit(req?.axisY)].filter((o): o is SweepOmit => o !== null)
    return `${settings}, ${rowText}. ${mergeRecipeSummary(req?.recipe as MergeRecipe, omit)}${twoGpuSummary(req)}${addedSummary(e.job)}`
  }, '')
}

/** What the entry produced: the saved file, or the grid's size; null when it produced nothing. */
export function entryOutput(e: HistoryEntry): string | null {
  return safe(() => {
    if (e.kind === 'merge') {
      const o = e.job.output
      return o ? (o.movedTo ?? o.wslPath ?? o.relPath ?? null) : null
    }
    if (e.kind === 'loraMerge') return e.job.output?.wslPath ?? null
    if (e.kind === 'extract') return e.job.output?.wslPath ?? null
    if (e.kind === 'combine') return e.job.output?.wslPath ?? null
    if (e.kind === 'quantize') return e.job.output?.wslPath ?? null
    if (e.kind === 'quantMeasure' || e.kind === 'quantVerify') return null
    const done = asArr(e.job.cells).filter((c) => c?.status === 'done').length
    if (done === 0) return null
    const req = e.job.request
    const size = req?.axisY ? `${asArr(req.axis?.values).length} x ${asArr(req.axisY.values).length} x ${gridRows(req)}` : `${asArr(req?.axis?.values).length} x ${gridRows(req)}`
    return `${size} grid, ${done} image${done === 1 ? '' : 's'}`
  }, null)
}

/** The text a search looks through: names of sources, LoRAs, output and workflow (lower case). */
export function entrySearchText(e: HistoryEntry): string {
  return safe(() => {
    const parts: string[] = []
    const recipe = (r: MergeRecipe | undefined): void => {
      parts.push(r?.a ?? '', r?.b ?? '', r?.c ?? '', r?.outputName ?? '', ...asArr(r?.loras).map((l) => l?.name ?? ''))
    }
    if (e.kind === 'merge') {
      recipe(e.job.recipe)
      parts.push(e.job.output?.relPath ?? '', e.job.output?.wslPath ?? '', e.job.output?.movedTo ?? '')
    } else if (e.kind === 'loraMerge') {
      parts.push(e.job.recipe?.outputName ?? '', ...asArr(e.job.recipe?.inputs).map((i) => i?.name ?? ''), e.job.output?.wslPath ?? '')
    } else if (e.kind === 'extract') {
      parts.push(e.job.recipe?.a ?? '', e.job.recipe?.b ?? '', e.job.recipe?.outputName ?? '', e.job.output?.loraName ?? '', e.job.output?.wslPath ?? '')
    } else if (e.kind === 'combine') {
      parts.push(
        e.job.recipe?.a ?? '',
        ...asArr(e.job.recipe?.tunes).map((t) => t?.name ?? ''),
        e.job.recipe?.outputName ?? '',
        e.job.output?.modelName ?? '',
        e.job.output?.wslPath ?? ''
      )
    } else if (e.kind === 'quantize') {
      parts.push(e.job.recipe?.source ?? '', e.job.recipe?.outputName ?? '', e.job.output?.modelName ?? '', e.job.output?.wslPath ?? '', quantFormatLabel(e.job.recipe?.format ?? '', e.job.mix), e.job.mix?.mixName ?? '')
    } else if (e.kind === 'quantMeasure') {
      parts.push(e.job.request?.source ?? '', e.job.request?.remoteSource ?? '', e.job.request?.workflowPath ?? '', e.job.rental?.offer?.gpuName ?? '', e.job.request?.target === 'vast' ? 'vast.ai' : '')
    } else if (e.kind === 'quantVerify') {
      parts.push(e.job.request?.target ?? '', e.job.source ?? '', e.job.targetLabel ?? '', e.job.request?.workflowPath ?? '')
    } else {
      const req = e.job.request
      // Only LoRAs that ran: not the one whose place LoRA files took. Their labels are searched too, as the row shows them.
      recipe(safe(() => ({ ...req.recipe, loras: lorasOfSweep(req) }), req?.recipe))
      parts.push(e.job.templateName ?? '', ...asArr(req?.axis?.models), ...safe(() => loraFileLabels(asArr(req.axis.loraFiles)), []))
    }
    parts.push(entryKindLabel(e))
    return parts.filter((p) => typeof p === 'string').join(' ').toLowerCase()
  }, '')
}

export function matchesFilter(e: HistoryEntry, filter: HistoryFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'merges') return e?.kind === 'merge' || e?.kind === 'combine'
  if (filter === 'loraMerges') return e?.kind === 'loraMerge'
  if (filter === 'extracts') return e?.kind === 'extract'
  if (filter === 'quantize') return e?.kind === 'quantize'
  if (filter === 'measure') return e?.kind === 'quantMeasure'
  if (filter === 'verify') return e?.kind === 'quantVerify'
  return e?.kind === 'grid'
}

/** Entries of the chosen kind whose names contain every word of the query (case-insensitive). */
export function filterEntries(entries: HistoryEntry[], filter: HistoryFilter, query: string): HistoryEntry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return entries.filter((e) => matchesFilter(e, filter) && (words.length === 0 || words.every((w) => entrySearchText(e).includes(w))))
}

export const entryDate = (e: HistoryEntry): string => {
  const t = entryCreatedAt(e)
  return t > 0 ? formatDate(t) : 'unknown date'
}

// ---- change detection (Re-run and the history refresh) ----

/** A string that is equal for equal values (what Re-run compares before it starts). */
export function snapshotOf(value: unknown): string {
  return JSON.stringify(value) ?? ''
}

/** True when the form no longer holds what was reopened. */
export function snapshotChanged(before: string, now: unknown): boolean {
  return before !== snapshotOf(now)
}

/** True when `next` is `prev` with at most other favourites (starring a cell must not rescan grid folders). */
export function onlyFavouritesChanged(prev: GridJob, next: GridJob): boolean {
  return safe(() => snapshotOf({ ...prev, favourites: null }) === snapshotOf({ ...next, favourites: null }), false)
}

/** A recipe with nothing chosen yet (the Merge page as it opens). */
export function isEmptyRecipe(r: MergeRecipe): boolean {
  return !r.a && !r.b && !r.c && asArr(r.loras).length === 0
}

/** True when loading `incoming` into the Merge page would replace a recipe the user may care about
 *  (the output name is ignored: the Merge page keeps its own). */
export function mergePageWillChange(current: MergeRecipe, incoming: MergeRecipe): boolean {
  if (isEmptyRecipe(current)) return false
  return snapshotOf({ ...current, outputName: '' }) !== snapshotOf({ ...incoming, outputName: '' })
}

/** The form rows of a saved LoRA merge recipe: one row per input, with its block strengths as they were saved (the check
 *  refuses ones that are not valid). One LoRA that is shrunk or has block strengths gets just its row (an empty row
 *  next to it would block the start); a recipe with no inputs gets two empty rows, the form's usual shape. */
export function loraRowsFromRecipe(recipe: LoraMergeRecipe): LoraRow[] {
  const rows = recipe.inputs.slice(0, MAX_LORA_MERGE_INPUTS).map((i): LoraRow => ({ name: i.name, weight: i.weight, ...loraBlocksField(i.blocks) }))
  const wanted = rows.length === 1 && (recipe.mode === 'shrink' || isReweight(rows)) ? 1 : 2
  while (rows.length < wanted) rows.push({ name: '', weight: 1 })
  return rows
}

const NODES_BY_MODE: Record<MergeRecipe['mode'], string[]> = {
  weighted: ['ModelMergeSimple'],
  addDifference: ['ModelMergeSubtract', 'ModelMergeAdd'],
  blocks: [],
  bake: []
}

export interface MergeStartState {
  recipe: MergeRecipe
  /** ComfyUI reachable, and (own server, or shared queue accepted). */
  connected: boolean
  /** Server capabilities loaded; `nodes[name] === false` means the server lacks that node. */
  nodes: Record<string, boolean> | null
  jobs: Array<{ status: Parameters<typeof jobIsActive>[0] }>
  check: { problems: string[] } | null
  checking: boolean
  checkError: string | null
  starting: boolean
}

/** Why the Merge page's "Merge and save" button is off, or null. Same conditions and order as MergePage. */
export function mergeStartReason(s: MergeStartState): string | null {
  const r = s.recipe
  if (!s.connected || !s.nodes) return 'Connect to ComfyUI on the Server page first.'
  const missing = NODES_BY_MODE[r.mode].filter((n) => s.nodes?.[n] === false)
  if (s.jobs.some((j) => jobIsActive(j.status))) return 'A merge of this app is still running. Wait for it or cancel it.'
  if (r.mode === 'bake' ? !r.a : !r.a || !r.b) return r.mode === 'bake' ? 'Choose A.' : 'Choose A and B.'
  if (r.mode === 'bake' && !r.loras.some((l) => l.name)) return 'Add at least one LoRA to bake.'
  if (r.loras.some((l) => !l.name)) return 'Pick a LoRA in every row or remove the empty ones.'
  if (r.mode === 'addDifference' && !r.c) return 'Choose C.'
  if (r.mode === 'blocks' && !r.blockNode) return 'Choose a block node.'
  if (!validOutputName(r.outputName)) return 'Give the output a valid name.'
  if (missing.length > 0) return `This server has no ${missing.join(' or ')} node.`
  if (s.checking) return 'The files are still being checked.'
  if (s.checkError) return `The files could not be checked: ${s.checkError}. Try again.`
  if (!s.check) return 'The files have not been checked yet.'
  if (s.check.problems.length > 0) return 'Fix the problems in the check first.'
  if (s.starting) return 'Starting.'
  return null
}

/** Summary line of a quantize entry: its recipe, and the size of the file when it finished. */
export function quantEntrySummary(job: Extract<HistoryEntry, { kind: 'quantize' }>['job']): string {
  const base = quantRecipeSummary(job.recipe, job.mix)
  const out = job.output
  return out && typeof out.sizeBytes === 'number' ? `${base}, ${(out.sizeBytes / 1024 ** 3).toFixed(1)} GiB` : base
}

/** Summary line of a measurement entry: the source, its calibration runs and how it ended. A vast.ai run names the GPU and the final spend when that is known. */
export function measureEntrySummary(job: Extract<HistoryEntry, { kind: 'quantMeasure' }>['job']): string {
  const r = job.request
  if (!r || typeof r.source !== 'string') return ''
  const runs = Math.max(asArr(r.prompts).length, asArr(r.seeds).length)
  const status = (MEASURE_JOB_STATUS[job.status] ?? UNKNOWN_STATUS).label.toLowerCase()
  const subject = r.source.trim() ? stem(r.source) : typeof r.remoteSource === 'string' && r.remoteSource.trim() ? r.remoteSource.trim() : 'Remote model'
  if (r.target === 'vast') {
    const gpu = job.rental?.offer?.gpuName
    const where = typeof gpu === 'string' && gpu.trim() ? `on vast.ai (${gpu.trim()})` : 'on vast.ai'
    const spent = job.rental && typeof job.rental.spentUsd === 'number' && Number.isFinite(job.rental.spentUsd) ? `, $${formatUsd(job.rental.spentUsd)}` : ''
    const warning = rentalEndNotice(job.rental, true, job.error)?.tone === 'danger' ? ', rental not confirmed destroyed' : ''
    return `${subject}, ${runsText(runs)}, ${where}, ${status}${spent}${warning}`
  }
  return `${subject}, ${runsText(runs)}, ${status}`
}

/** Summary line of a verification entry: the file and its label, seeds, how it ended and the mean SSIM when done. */
export function verifyEntrySummary(job: Extract<HistoryEntry, { kind: 'quantVerify' }>['job']): string {
  const r = job.request
  if (!r || typeof r.target !== 'string') return ''
  const status = (VERIFY_JOB_STATUS[job.status] ?? UNKNOWN_STATUS).label.toLowerCase()
  const label = job.targetLabel ? ` (${job.targetLabel})` : ''
  const ssim = job.status === 'done' ? verifyMeanSsim(job) : null
  return `${stem(r.target)}${label}, ${seedsText(asArr(r.seeds).length)}, ${status}${ssim ? `, mean SSIM ${ssim}` : ''}`
}

/** True for a quantize entry that built a mix: it cannot be re-run from History. */
export function isMixBuild(e: HistoryEntry): boolean {
  return e?.kind === 'quantize' && e.job?.recipe?.format === 'mix'
}

export const MIX_RERUN_TEXT = 'Build it again from the Mixes section.'

export interface RerunContext {
  /** ComfyUI reachable and (own server, or shared queue accepted). */
  connected: boolean
  merges: Array<{ status: Parameters<typeof jobIsActive>[0] }>
  loraMerges: Array<{ status: Parameters<typeof loraJobIsActive>[0] }>
  /** Extracts of this session (optional so older callers keep working). */
  extracts?: Array<{ status: Parameters<typeof extractJobIsActive>[0] }>
  /** Combines of this session. */
  combines?: Array<{ status: Parameters<typeof combineJobIsActive>[0] }>
  /** Quantize runs of this session (optional so older callers keep working). */
  quantizes?: Array<{ status: Parameters<typeof quantJobIsActive>[0] }>
  /** Measurements of this session. */
  measures?: Array<{ status: Parameters<typeof measureJobIsActive>[0] }>
  /** Verifications of this session. */
  verifies?: Array<{ status: Parameters<typeof verifyJobIsActive>[0] }>
}

/** Why Re-run would be refused before the page's own start action is pressed, or null. Grids are checked on the Sweep
 *  form after Reopen (gridBlockReason), because they need the workflow loaded first. */
export function rerunBlockReason(e: HistoryEntry, ctx: RerunContext): string | null {
  if (e.kind === 'merge') {
    if (ctx.merges.some((j) => jobIsActive(j.status))) return 'A merge of this app is still running. Wait for it or cancel it.'
    if (!ctx.connected) return 'Connect to ComfyUI on the Server page first.'
    if (!validOutputName(e.job.recipe.outputName)) return 'The output name of this merge is not valid. Reopen it and give the output a valid name.'
    return null
  }
  if (e.kind === 'loraMerge') {
    if (ctx.loraMerges.some((j) => loraJobIsActive(j.status))) return 'A LoRA merge is running.'
    if (!validLoraOutputName(e.job.recipe.outputName)) return 'The output name of this merge is not valid. Reopen it and give the output a valid name.'
    return null
  }
  if (e.kind === 'extract') {
    if ((ctx.extracts ?? []).some((j) => extractJobIsActive(j.status))) return 'An extract is running. Wait for it or cancel it.'
    if ((ctx.combines ?? []).some((j) => combineJobIsActive(j.status))) return 'A combine is running. Wait for it or cancel it.'
    if (!validExtractName(e.job.recipe.outputName)) return 'The output name of this extract is not valid. Reopen it and give the output a valid name.'
    return null
  }
  if (e.kind === 'combine') {
    if ((ctx.combines ?? []).some((j) => combineJobIsActive(j.status))) return 'A combine is running. Wait for it or cancel it.'
    if ((ctx.extracts ?? []).some((j) => extractJobIsActive(j.status))) return 'An extract is running. Wait for it or cancel it.'
    const name = e.job.recipe?.outputName
    if (typeof name !== 'string' || !validCombineName(name)) return 'The output name of this combine is not valid. Reopen it and give the output a valid name.'
    return null
  }
  if (e.kind === 'quantVerify') {
    if (
      (ctx.verifies ?? []).some((j) => verifyJobIsActive(j.status)) ||
      (ctx.measures ?? []).some((j) => measureJobIsActive(j.status)) ||
      (ctx.quantizes ?? []).some((j) => quantJobIsActive(j.status))
    )
      return 'A quantize, measure or verify run is going.'
    return null
  }
  if (e.kind === 'quantMeasure') {
    if ((ctx.measures ?? []).some((j) => measureJobIsActive(j.status)) || (ctx.quantizes ?? []).some((j) => quantJobIsActive(j.status))) return 'A quantize or measure run is going.'
    return null
  }
  if (e.kind === 'quantize') {
    if (e.job.recipe.format === 'mix') return MIX_RERUN_TEXT
    if ((ctx.measures ?? []).some((j) => measureJobIsActive(j.status))) return 'A measure run is going.'
    if ((ctx.quantizes ?? []).some((j) => quantJobIsActive(j.status))) return 'A quantize run is going.'
    if (!validQuantName(e.job.recipe.outputName)) return 'The output name of this run is not valid. Reopen it and give the output a valid name.'
    return null
  }
  return null
}

/** Why "Add to queue" is off on the Merge page: the form's reasons only, in the same order and words as the Merge button. A merge
 *  that is running or starting does not matter here, because the queue waits for it. */
export function mergeQueueReason(s: MergeStartState): string | null {
  return mergeStartReason({ ...s, jobs: [], starting: false })
}
