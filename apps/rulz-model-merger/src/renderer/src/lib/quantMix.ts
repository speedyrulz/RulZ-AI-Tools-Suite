// Pure helpers for the Mixes section of the Quantize page (no React, no IPC): heatmap colouring, layer filtering and
// sorting, pins, slider scales, mix names and what a build needs.
import type { QuantFormat, QuantMix, QuantOptimizerSettings, QuantReport, QuantReportLayer, QuantReportMeta } from '@shared/quant'
import { QUANT_NAME_MAX, formatBytes, nameWithSuffix, validQuantName } from './quant'

// ---- formats ----

/** Short label of a cell: the bits of the format. */
export const FORMAT_BITS: Record<QuantFormat, string> = { bf16: '16', int8_convrot: '8', w6a8: '6', nvfp4: '4' }
/** Name of a format as the page says it. */
export const FORMAT_NAME: Record<QuantFormat, string> = { bf16: 'bf16', int8_convrot: 'int8', w6a8: 'w6a8', nvfp4: 'nvfp4' }
export const ALL_FORMATS: QuantFormat[] = ['bf16', 'int8_convrot', 'w6a8', 'nvfp4']

/** Whether any layer of the report lists w6a8. A report without it (older) shows nothing of w6a8. */
export function hasW6a8(report: Pick<QuantReport, 'layers'> | null | undefined): boolean {
  return !!report && report.layers.some((l) => l.allowed.includes('w6a8'))
}

/** The formats the page lists for a report. */
export function reportFormats(report: Pick<QuantReport, 'layers'> | null | undefined): QuantFormat[] {
  return hasW6a8(report) ? ALL_FORMATS : ALL_FORMATS.filter((f) => f !== 'w6a8')
}

/** Tailwind classes of a heatmap cell in the format view (the user's choice, 2026-11-30: existing tokens only). w6a8 uses
 *  the chart token (blue) as fill and border, a mark; its number is in the text colour. */
export const FORMAT_CELL_CLASS: Record<QuantFormat, string> = {
  bf16: 'bg-panel-2 border border-border text-muted',
  int8_convrot: 'bg-border-strong border border-border-strong text-text',
  w6a8: 'bg-chart-1/25 border border-chart-1 text-text',
  nvfp4: 'bg-accent-soft border border-accent/40 text-accent-text'
}

/** Inset ring of a pinned cell: 1.5px in the text colour. */
export const PIN_RING = 'inset 0 0 0 1.5px var(--text)'

/** The nvfp4 error of a layer (its w6a8, then int8 error when nvfp4 is not allowed): what the sensitivity view shows. null = none. */
export function sensitivityOf(layer: Pick<QuantReportLayer, 'error'>): number | null {
  const v = layer.error?.nvfp4?.rel_mse ?? layer.error?.w6a8?.rel_mse ?? layer.error?.int8_convrot?.rel_mse
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null
}

export interface SensitivityScale {
  /** log10 of the smallest and largest error. */
  lo: number
  hi: number
}

export function sensitivityScale(layers: Array<Pick<QuantReportLayer, 'error'>>): SensitivityScale {
  let lo = Infinity
  let hi = -Infinity
  for (const l of layers) {
    const v = sensitivityOf(l)
    if (v === null) continue
    const x = Math.log10(v)
    if (x < lo) lo = x
    if (x > hi) hi = x
  }
  return Number.isFinite(lo) ? { lo, hi } : { lo: 0, hi: 0 }
}

export const SENS_MIN_ALPHA = 0.08
export const SENS_MAX_ALPHA = 0.95

/** Opacity of the accent ramp for a layer: log scale between the scale's ends; layers without an error get the floor. */
export function sensitivityAlpha(layer: Pick<QuantReportLayer, 'error'>, scale: SensitivityScale): number {
  const v = sensitivityOf(layer)
  if (v === null) return SENS_MIN_ALPHA
  if (scale.hi <= scale.lo) return (SENS_MIN_ALPHA + SENS_MAX_ALPHA) / 2
  const t = (Math.log10(v) - scale.lo) / (scale.hi - scale.lo)
  return SENS_MIN_ALPHA + Math.min(1, Math.max(0, t)) * (SENS_MAX_ALPHA - SENS_MIN_ALPHA)
}

/** Background of a cell in the sensitivity view. */
export function sensitivityBackground(alpha: number): string {
  return `color-mix(in srgb, var(--accent) ${Math.round(alpha * 100)}%, transparent)`
}

export interface BlockRow {
  block: string
  /** Indexes into report.layers, in report order. */
  indexes: number[]
}

/** Layers grouped by their `block` field, blocks in order of first appearance, layers in report order. */
export function groupByBlock(layers: Array<Pick<QuantReportLayer, 'block'>>): BlockRow[] {
  const rows: BlockRow[] = []
  const at = new Map<string, BlockRow>()
  layers.forEach((l, i) => {
    const key = l.block ?? ''
    let row = at.get(key)
    if (!row) {
      row = { block: key, indexes: [] }
      at.set(key, row)
      rows.push(row)
    }
    row.indexes.push(i)
  })
  return rows
}

// ---- pins ----

/** The pin after `current` for a click: none, then each allowed format in order, then none again. */
export function nextPin(layer: Pick<QuantReportLayer, 'allowed'>, current: QuantFormat | undefined): QuantFormat | undefined {
  const seq: Array<QuantFormat | undefined> = [undefined, ...layer.allowed]
  const i = seq.indexOf(current)
  return seq[(i + 1) % seq.length]
}

/** pins with `name` set to `format` (removed when undefined). */
export function withPin(pins: Record<string, QuantFormat>, name: string, format: QuantFormat | undefined): Record<string, QuantFormat> {
  const next = { ...pins }
  if (format === undefined) delete next[name]
  else next[name] = format
  return next
}

/** Pins that name a layer of the report with a format that layer allows (what a loaded mix may keep). */
export function validPins(report: QuantReport, pins: Record<string, QuantFormat>): Record<string, QuantFormat> {
  const by = new Map(report.layers.map((l) => [l.name, l]))
  const out: Record<string, QuantFormat> = {}
  for (const [name, f] of Object.entries(pins ?? {})) {
    const l = by.get(name)
    if (l && l.allowed.includes(f)) out[name] = f
  }
  return out
}

// ---- hover text and aria ----

function ms(v: number | undefined): string {
  return typeof v === 'number' ? `${v < 10 ? v.toFixed(2) : v.toFixed(1)} ms` : 'not timed'
}

function err(v: number | undefined): string {
  return typeof v === 'number' ? v.toExponential(2) : 'no error'
}

/** Plain lines about a layer: name, kind and shape, then each allowed format with bytes, error and time. */
export function layerLines(layer: QuantReportLayer, assigned: QuantFormat | undefined, pinned: QuantFormat | undefined): string[] {
  const lines = [layer.name, `${layer.kind}, ${layer.shape ? `${layer.shape[0]} x ${layer.shape[1]}` : 'shape unknown'}`]
  for (const f of layer.allowed) {
    const bytes = layer.bytes[f]
    const e = f === 'bf16' ? 'exact' : err(layer.error[f]?.rel_mse)
    const t = layer.time_ms ? ms(layer.time_ms[f]) : 'not timed'
    lines.push(`${FORMAT_NAME[f]}: ${typeof bytes === 'number' ? formatBytes(bytes) : 'size unknown'}, error ${e}, ${t}`)
  }
  if (assigned) lines.push(`Assigned: ${FORMAT_NAME[assigned]}${pinned ? ' (pinned)' : ''}`)
  return lines
}

export function cellAriaLabel(layer: QuantReportLayer, assigned: QuantFormat | undefined, pinned: QuantFormat | undefined): string {
  const f = assigned ? FORMAT_NAME[assigned] : 'no format'
  return `${layer.name}, ${f}${pinned ? ', pinned' : ''}. Press to change the pin.`
}

// ---- layers table ----

export type LayerSort = 'name' | 'size' | 'int8Error' | 'w6a8Error' | 'nvfp4Error' | 'timeSaved'

export const LAYER_SORTS: Array<{ value: LayerSort; label: string }> = [
  { value: 'name', label: 'Name' },
  { value: 'size', label: 'Size' },
  { value: 'int8Error', label: 'int8 error' },
  { value: 'w6a8Error', label: 'w6a8 error' },
  { value: 'nvfp4Error', label: 'nvfp4 error' },
  { value: 'timeSaved', label: 'Time saved' }
]

export interface LayerFilter {
  /** '' = every kind. */
  kind: string
  /** Case-insensitive; every word must appear in the block name or the layer name. */
  text: string
  pinnedOnly: boolean
}

export const DEFAULT_LAYER_FILTER: LayerFilter = { kind: '', text: '', pinnedOnly: false }

export function layerKinds(layers: Array<Pick<QuantReportLayer, 'kind'>>): string[] {
  return [...new Set(layers.map((l) => l.kind))].sort()
}

/** Time saved per call by the fastest quantized format against bf16 (ms); null when not timed. */
export function timeSavedMs(layer: Pick<QuantReportLayer, 'time_ms'>): number | null {
  const t = layer.time_ms
  if (!t || typeof t.bf16 !== 'number') return null
  const others = [t.int8_convrot, t.w6a8, t.nvfp4].filter((v): v is number => typeof v === 'number')
  return others.length === 0 ? null : t.bf16 - Math.min(...others)
}

export function layerSize(layer: Pick<QuantReportLayer, 'bytes' | 'params'>): number {
  return layer.bytes.bf16 ?? layer.params * 2
}

/** Indexes of the layers that pass the filter, in report order. */
export function filterLayerIndexes(layers: QuantReportLayer[], filter: LayerFilter, pins: Record<string, QuantFormat>): number[] {
  const words = filter.text.toLowerCase().split(/\s+/).filter(Boolean)
  const out: number[] = []
  layers.forEach((l, i) => {
    if (filter.kind && l.kind !== filter.kind) return
    if (filter.pinnedOnly && !(l.name in pins)) return
    if (words.length > 0) {
      const hay = `${l.block} ${l.name}`.toLowerCase()
      if (!words.every((w) => hay.includes(w))) return
    }
    out.push(i)
  })
  return out
}

/** Indexes sorted by the key: name ascending, everything else largest first (layers without a value last). */
export function sortLayerIndexes(layers: QuantReportLayer[], indexes: number[], sort: LayerSort): number[] {
  const value = (i: number): number | null => {
    const l = layers[i]
    switch (sort) {
      case 'size':
        return layerSize(l)
      case 'int8Error':
        return l.error.int8_convrot?.rel_mse ?? null
      case 'w6a8Error':
        return l.error.w6a8?.rel_mse ?? null
      case 'nvfp4Error':
        return l.error.nvfp4?.rel_mse ?? null
      case 'timeSaved':
        return timeSavedMs(l)
      default:
        return null
    }
  }
  const out = indexes.slice()
  if (sort === 'name') return out.sort((a, b) => (layers[a].name < layers[b].name ? -1 : layers[a].name > layers[b].name ? 1 : a - b))
  return out.sort((a, b) => {
    const va = value(a)
    const vb = value(b)
    if (va === null && vb === null) return a - b
    if (va === null) return 1
    if (vb === null) return -1
    return vb - va || a - b
  })
}

// ---- optimizer settings and their sliders ----

export const BUDGET_SLIDER = { min: -2.3, max: 0.7, step: 0.005 }
export const BUDGET_NUMBER = { min: 0.0005, max: 10, step: 0.005 }
export const INT8_SLIDER = { min: -4, max: -1.5, step: 0.01 }
export const INT8_NUMBER = { min: 0.00005, max: 0.05, step: 0.0001 }
export const SPEED_MAX = 0.9

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v))

/** Slider position (log10) of a value, clamped to the slider. */
export function logPosition(value: number, slider: { min: number; max: number }): number {
  return clamp(Math.log10(Math.max(value, 1e-12)), slider.min, slider.max)
}

/** Value at a log slider position. */
export function valueAtLog(position: number, digits: number): number {
  return Number((10 ** position).toFixed(digits))
}

/** Bytes of the report with every layer in int8 where allowed, else in bf16. */
export function allInt8Bytes(report: Pick<QuantReport, 'layers' | 'non_quantizable_bytes'>): number {
  let total = report.non_quantizable_bytes
  for (const l of report.layers) total += l.bytes.int8_convrot ?? l.bytes.bf16 ?? l.params * 2
  return total
}

/** Bytes with every layer in its smallest allowed format, and as stored. */
export function sizeRange(report: Pick<QuantReport, 'layers' | 'non_quantizable_bytes'>): { min: number; max: number } {
  let min = report.non_quantizable_bytes
  let max = report.non_quantizable_bytes
  for (const l of report.layers) {
    const sizes = l.allowed.map((f) => l.bytes[f]).filter((v): v is number => typeof v === 'number')
    const bf = l.bytes.bf16 ?? l.params * 2
    max += bf
    min += sizes.length > 0 ? Math.min(...sizes) : bf
  }
  return { min, max }
}

const GB = 1e9
export const roundGb = (bytes: number): number => Math.round((bytes / GB) * 100) / 100

/** A vram_target mix with no target yet starts at the all-int8 size. */
export function withDefaultTarget(settings: QuantOptimizerSettings, report: QuantReport): QuantOptimizerSettings {
  if (settings.mode === 'vram_target' && !(settings.targetGb > 0)) return { ...settings, targetGb: roundGb(allInt8Bytes(report)) }
  return settings
}

/** Settings values forced into their ranges. */
export function clampSettings(s: QuantOptimizerSettings): QuantOptimizerSettings {
  return {
    ...s,
    budget: clamp(Number.isFinite(s.budget) ? s.budget : BUDGET_NUMBER.min, BUDGET_NUMBER.min, BUDGET_NUMBER.max),
    targetGb: Number.isFinite(s.targetGb) ? Math.max(0, s.targetGb) : 0,
    speedWeight: clamp(Number.isFinite(s.speedWeight) ? s.speedWeight : 0, 0, SPEED_MAX),
    int8Threshold: clamp(Number.isFinite(s.int8Threshold) ? s.int8Threshold : INT8_NUMBER.min, INT8_NUMBER.min, INT8_NUMBER.max)
  }
}

function pinsEqual(a: Record<string, QuantFormat>, b: Record<string, QuantFormat>): boolean {
  const ka = Object.keys(a)
  if (ka.length !== Object.keys(b).length) return false
  return ka.every((k) => a[k] === b[k])
}

/** Same numbers, mode and pins (pin order does not matter). */
export function settingsEqual(a: QuantOptimizerSettings, b: QuantOptimizerSettings): boolean {
  return a.mode === b.mode && a.budget === b.budget && a.targetGb === b.targetGb && a.speedWeight === b.speedWeight && a.int8Threshold === b.int8Threshold && pinsEqual(a.pins, b.pins)
}

/** True when the working settings differ from the saved mix they came from. */
export function mixDirty(working: QuantOptimizerSettings, mix: Pick<QuantMix, 'settings'> | null | undefined): boolean {
  return !!mix && !settingsEqual(working, mix.settings)
}

/** One line about a mix's settings: mode and its main number, pins. */
export function settingsSummary(s: QuantOptimizerSettings): string {
  const main = s.mode === 'error_budget' ? `Error budget ${s.budget}` : `VRAM target ${s.targetGb} GB`
  const pins = Object.keys(s.pins ?? {}).length
  return pins > 0 ? `${main}, ${pins} pinned` : main
}

// ---- mixes ----

export const MIX_NAME_MAX = 80
export const MIX_MAX = 50

/** Case-insensitive match against the other mixes' names. */
export function mixNameTaken(name: string, mixes: Array<Pick<QuantMix, 'id' | 'name'>>, exceptId: string | null = null): boolean {
  const n = name.trim().toLowerCase()
  return mixes.some((m) => m.id !== exceptId && m.name.trim().toLowerCase() === n)
}

/** Why a mix cannot have this name, or null. */
export function mixNameError(name: string, mixes: Array<Pick<QuantMix, 'id' | 'name'>>, exceptId: string | null = null): string | null {
  const n = name.trim()
  if (n === '') return 'Give the mix a name.'
  if (n.length > MIX_NAME_MAX) return `Use at most ${MIX_NAME_MAX} characters.`
  if (mixNameTaken(n, mixes, exceptId)) return 'Another mix already has this name.'
  return null
}

/** "Mix 1", "Mix 2" ...: the first free number. */
export function nextMixName(mixes: Array<Pick<QuantMix, 'name'>>): string {
  const used = new Set(mixes.map((m) => m.name.trim().toLowerCase()))
  for (let i = 1; i <= MIX_MAX + 1; i++) if (!used.has(`mix ${i}`)) return `Mix ${i}`
  return `Mix ${mixes.length + 1}`
}

/** "<name> copy", "<name> copy 2" ...: free and within the length cap. */
export function copyMixName(name: string, mixes: Array<Pick<QuantMix, 'id' | 'name'>>): string {
  const base = name.trim().slice(0, MIX_NAME_MAX - 8).trim()
  let candidate = `${base} copy`
  for (let i = 2; mixNameTaken(candidate, mixes); i++) candidate = `${base} copy ${i}`
  return candidate
}

/** A file-name friendly form of a mix name: lower case, other characters as -, never empty. */
export function mixSlug(name: string): string {
  const s = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
  return s || 'mix'
}

/** "<source stem>_<mix slug>", cleaned and within the length cap. */
export function defaultMixOutputName(source: string, mixName: string): string {
  return nameWithSuffix(source, `_${mixSlug(mixName)}`.slice(0, QUANT_NAME_MAX - 1))
}

/** Why a mix cannot be built now, or null. */
export function mixBuildReason(args: {
  source: string | null
  mixSaved: boolean
  /** This is the loaded mix and the working settings differ from it. */
  dirty: boolean
  /** Any quantize, mix build or measurement is running. */
  busy: boolean
  starting: boolean
  outputName: string
  engine: string | null
}): string | null {
  if (args.busy) return 'A quantize or measure run is going.'
  if (args.starting) return 'Starting.'
  if (!args.source) return 'Pick the source file of this report first.'
  if (args.engine) return args.engine
  if (!args.mixSaved) return 'Save the mix first.'
  if (args.dirty) return 'Update the mix first, or load it again: Build uses the saved mix.'
  if (!validQuantName(args.outputName)) return `Give the output a valid name (letters, digits, spaces and - _ . only, at most ${QUANT_NAME_MAX} characters).`
  return null
}

// ---- heatmap keyboard ----

export interface GridPos {
  row: number
  col: number
}

/** Where a key moves the focus in a grid whose rows have `lengths` cells: Left/Right within the row, Up/Down to the same
 *  column of the neighbouring row (the last cell when that row is shorter), Home/End to the row ends. Clamped at the
 *  edges. null for a key that does not move. */
export function nextFocus(lengths: number[], pos: GridPos, key: string): GridPos | null {
  if (lengths.length === 0) return null
  const row = Math.min(Math.max(pos.row, 0), lengths.length - 1)
  const last = Math.max(0, lengths[row] - 1)
  const col = Math.min(Math.max(pos.col, 0), last)
  const toRow = (r: number): GridPos => {
    const rr = Math.min(Math.max(r, 0), lengths.length - 1)
    return { row: rr, col: Math.min(col, Math.max(0, lengths[rr] - 1)) }
  }
  switch (key) {
    case 'ArrowLeft':
      return { row, col: Math.max(0, col - 1) }
    case 'ArrowRight':
      return { row, col: Math.min(last, col + 1) }
    case 'ArrowUp':
      return toRow(row - 1)
    case 'ArrowDown':
      return toRow(row + 1)
    case 'Home':
      return { row, col: 0 }
    case 'End':
      return { row, col: last }
    default:
      return null
  }
}

// ---- report facts ----

export type SpeedNumbers = 'Yes' | 'No' | 'Per layer only' | 'Some layers' | 'Some formats'

/**
 * What the report card says about speed. `meta.hasTiming` needs every time; without one of them the layers table can
 * still have times, so the card and the summary line say which part is there.
 */
export function speedNumbers(meta: Pick<QuantReportMeta, 'hasTiming'>, report?: Pick<QuantReport, 'layers' | 'baseline_step_ms'> | null): SpeedNumbers {
  if (meta.hasTiming) return 'Yes'
  const layers = report?.layers ?? []
  const timed = layers.filter((l) => timeSavedMs(l) !== null).length
  if (timed === 0) return 'No'
  if (timed < layers.length) return 'Some layers'
  const every = layers.every((l) => l.allowed.every((f) => Number.isFinite(l.time_ms?.[f])))
  if (!every) return 'Some formats'
  // As computeHasTiming in main/quant/reports.ts: a whole step has a time above zero.
  const step = report?.baseline_step_ms
  return typeof step === 'number' && Number.isFinite(step) && step > 0 ? 'Yes' : 'Per layer only'
}

const SPEED_FACTS: Record<SpeedNumbers, string> = {
  Yes: 'with speed numbers',
  No: 'no speed numbers',
  'Per layer only': 'speed numbers per layer only',
  'Some layers': 'speed numbers for some layers',
  'Some formats': 'speed numbers for some formats'
}

/** Report name as listed: the stored name. */
export function reportFacts(meta: QuantReportMeta, report?: Pick<QuantReport, 'layers' | 'baseline_step_ms'> | null): string {
  const origin = meta.origin === 'measured' ? 'Measured here' : 'Imported'
  return `${meta.modelName}, ${meta.layers.toLocaleString('en-US')} layers, ${origin.toLowerCase()}, ${SPEED_FACTS[speedNumbers(meta, report)]}`
}

/** "13.21 GB = 12.3 GiB (62% of bf16)": decimal GB first, the unit the VRAM target is set in (as in mqo). */
export function sizeWithShare(bytes: number, bf16Bytes: number): string {
  const pct = bf16Bytes > 0 ? Math.round((bytes / bf16Bytes) * 100) : 0
  const both = `${(bytes / 1e9).toFixed(2)} GB = ${formatBytes(bytes)}`
  return bf16Bytes > 0 ? `${both} (${pct}% of bf16)` : both
}

/** "420 ms" / "1.2 s". */
export function formatMs(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'unknown'
  return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v.toFixed(v < 10 ? 2 : 0)} ms`
}

/** A layer's own error in the layers table; an imported report may have none, or null. */
export function layerErrorText(layer: Pick<QuantReportLayer, 'error'>, f: QuantFormat): string {
  const v: unknown = layer.error?.[f]?.rel_mse
  return typeof v === 'number' ? formatError(v) : '-'
}

/** The sum of rel_mse the way the page shows it. */
export function formatError(v: number): string {
  if (v === 0) return '0'
  return v < 0.001 || v >= 1000 ? v.toExponential(2) : v.toPrecision(3)
}

/** Next object when `fn` threw: a short message. */
export function messageOf(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Why "Add to queue" is off for a mix build: the form's reasons only (running or starting work does not matter). */
export function mixQueueReason(args: Parameters<typeof mixBuildReason>[0]): string | null {
  return mixBuildReason({ ...args, busy: false, starting: false })
}
