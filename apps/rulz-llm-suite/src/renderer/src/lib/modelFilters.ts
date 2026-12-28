// Column filters for the model lists (My Models and the Load model picker): each filter keeps the models whose column
// has the chosen value, and the choices are the values the models have. Also the text search, which reads labels too.
import { create } from 'zustand'
import { seesImages } from '@shared/basalt'
import { labelOf, type AllModelLabels, type LabelColor } from '@shared/modelLabels'
import type { ModelEntry } from '@shared/types'
import { formatTokens } from './format'

export type FilterKey = 'source' | 'arch' | 'params' | 'quant' | 'context' | 'size' | 'tag' | 'vision'

export const FILTER_KEYS: FilterKey[] = ['source', 'arch', 'params', 'quant', 'context', 'size', 'tag', 'vision']

export const FILTER_LABELS: Record<FilterKey, string> = {
  source: 'Source',
  arch: 'Architecture',
  params: 'Params',
  quant: 'Quant',
  context: 'Context',
  size: 'Size',
  tag: 'Tag',
  vision: 'Vision'
}

/** '' = any value. */
export type ModelFilters = Record<FilterKey, string>

export const NO_FILTERS: ModelFilters = { source: '', arch: '', params: '', quant: '', context: '', size: '', tag: '', vision: '' }

/** The choice for models that have no value in that column. */
export const NONE = '__none__'

const GB = 1024 ** 3
/** Size buckets: [value, label, upper bound in bytes (exclusive)]. */
const SIZE_BUCKETS: [string, string, number][] = [
  ['lt4', 'Under 4 GB', 4 * GB],
  ['4-8', '4–8 GB', 8 * GB],
  ['8-16', '8–16 GB', 16 * GB],
  ['16-32', '16–32 GB', 32 * GB],
  ['32-64', '32–64 GB', 64 * GB],
  ['64+', '64 GB and up', Infinity]
]

const SOURCE_LABELS: Record<string, string> = { local: 'This PC', vast: 'vast.ai', openrouter: 'OpenRouter' }

/** The values one model has in one column; [] = none (it then matches the NONE choice). Tags can be several. */
export function valuesOf(m: ModelEntry, key: FilterKey, labels: AllModelLabels): string[] {
  const one = (v: string | number | null | undefined): string[] => (v === null || v === undefined || v === '' ? [] : [String(v)])
  switch (key) {
    case 'source':
      return [m.cloud ? 'openrouter' : m.remote ? 'vast' : 'local']
    case 'arch':
      return one(m.info?.architecture ?? m.remoteArch?.architecture)
    case 'params':
      return one(m.info?.sizeLabel)
    case 'quant':
      return one(m.info?.quantization)
    case 'context':
      return one(m.cloud ? m.cloud.contextLimit : m.info?.contextLength)
    case 'size': {
      // An OpenRouter model has a price there, not a size.
      if (m.cloud) return []
      return [SIZE_BUCKETS.find(([, , max]) => m.sizeBytes < max)![0]]
    }
    case 'tag':
      return labelOf(labels, m.id)?.tags.map((t) => t.toLowerCase()) ?? []
    case 'vision':
      return [seesImages(m) || m.cloud?.info.vision ? 'yes' : 'no']
  }
}

export interface FilterOption {
  value: string
  label: string
  count: number
}

/** "7B" → 7e9, "30B-A3B" → 30e9, "135M" → 135e6; NaN when it is no number. */
function paramCount(label: string): number {
  const m = /^(\d+(?:\.\d+)?)\s*([KMBT])?/i.exec(label.trim())
  if (!m) return NaN
  const mult = { K: 1e3, M: 1e6, B: 1e9, T: 1e12 }[(m[2] ?? '').toUpperCase() as 'K'] ?? 1
  return parseFloat(m[1]) * mult
}

function sortOptions(key: FilterKey, opts: FilterOption[]): FilterOption[] {
  const order = (o: FilterOption): number => {
    if (key === 'context') return Number(o.value)
    if (key === 'params') return paramCount(o.value)
    if (key === 'size') return SIZE_BUCKETS.findIndex(([v]) => v === o.value)
    if (key === 'source') return ['local', 'vast', 'openrouter'].indexOf(o.value)
    if (key === 'vision') return o.value === 'yes' ? 0 : 1
    return NaN
  }
  return opts.sort((a, b) => {
    const x = order(a)
    const y = order(b)
    if (!Number.isNaN(x) && !Number.isNaN(y) && x !== y) return x - y
    if (Number.isNaN(x) !== Number.isNaN(y)) return Number.isNaN(x) ? 1 : -1
    return a.label.localeCompare(b.label, undefined, { numeric: true, sensitivity: 'base' })
  })
}

function optionLabel(key: FilterKey, value: string, labels: AllModelLabels, models: ModelEntry[]): string {
  switch (key) {
    case 'source':
      return SOURCE_LABELS[value] ?? value
    case 'context':
      return formatTokens(Number(value))
    case 'size':
      return SIZE_BUCKETS.find(([v]) => v === value)?.[1] ?? value
    case 'vision':
      return value === 'yes' ? 'Takes images' : 'Text only'
    case 'tag': {
      // The tag as first written, whatever case the others use.
      for (const m of models) {
        const t = labelOf(labels, m.id)?.tags.find((x) => x.toLowerCase() === value)
        if (t) return t
      }
      return value
    }
    default:
      return value
  }
}

/** The choices of one column, with how many models have each; "Unknown" (NONE) last when some have no value. */
export function filterOptions(models: ModelEntry[], key: FilterKey, labels: AllModelLabels): FilterOption[] {
  const counts = new Map<string, number>()
  let none = 0
  for (const m of models) {
    const vals = valuesOf(m, key, labels)
    if (!vals.length) none++
    for (const v of new Set(vals)) counts.set(v, (counts.get(v) ?? 0) + 1)
  }
  const opts = sortOptions(
    key,
    [...counts].map(([value, count]) => ({ value, count, label: optionLabel(key, value, labels, models) }))
  )
  // A tag filter has no "Unknown": "no tag" is not a useful choice next to the tags.
  if (none && key !== 'tag') opts.push({ value: NONE, label: key === 'size' ? 'No size (OpenRouter)' : 'Unknown', count: none })
  return opts
}

/** Whether a model passes every filter that is set. */
export function passesFilters(m: ModelEntry, filters: ModelFilters, labels: AllModelLabels): boolean {
  for (const key of FILTER_KEYS) {
    const want = filters[key]
    if (!want) continue
    const vals = valuesOf(m, key, labels)
    if (want === NONE ? vals.length > 0 : !vals.includes(want)) return false
  }
  return true
}

export function activeFilterCount(filters: ModelFilters): number {
  return FILTER_KEYS.filter((k) => filters[k]).length
}

/** The text the search box looks in: the file and its name, the label's name and tags, architecture and quant. */
export function searchText(m: ModelEntry, labels: AllModelLabels): string {
  const l = labelOf(labels, m.id)
  return `${m.id} ${m.name} ${l?.name ?? ''} ${l?.tags.join(' ') ?? ''} ${m.info?.architecture ?? m.remoteArch?.architecture ?? ''} ${m.info?.quantization ?? ''}`.toLowerCase()
}

/** Every word of the query must appear somewhere in the model's search text. */
export function matchesSearch(m: ModelEntry, query: string, labels: AllModelLabels): boolean {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return true
  const hay = searchText(m, labels)
  return words.every((w) => hay.includes(w))
}

/** Colours of the label dots: readable on the light and the dark theme. */
export const LABEL_COLOR_HEX: Record<LabelColor, string> = {
  red: '#e5484d',
  orange: '#f76b15',
  yellow: '#e2b203',
  green: '#30a46c',
  teal: '#12a594',
  blue: '#3e63dd',
  purple: '#8e4ec6',
  pink: '#d6409f'
}

export const FILTERS_STORAGE_KEY = 'rulz.llm.modelFilters'

/** One saved list read defensively: anything that is not a string for a known key is "no filter". */
function parseOne(raw: unknown): ModelFilters {
  const out = { ...NO_FILTERS }
  if (!raw || typeof raw !== 'object') return out
  for (const k of FILTER_KEYS) {
    const v = (raw as Record<string, unknown>)[k]
    if (typeof v === 'string') out[k] = v
  }
  return out
}

/** Both saved lists from the stored text; missing, broken or unknown JSON gives no filters. */
export function parseSavedFilters(text: string | null | undefined): { page: ModelFilters; picker: ModelFilters } {
  let raw: unknown = null
  try {
    raw = text ? JSON.parse(text) : null
  } catch {
    raw = null
  }
  const o = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  return { page: parseOne(o.page), picker: parseOne(o.picker) }
}

function readSaved(): { page: ModelFilters; picker: ModelFilters } {
  try {
    return parseSavedFilters(localStorage.getItem(FILTERS_STORAGE_KEY))
  } catch {
    return parseSavedFilters(null)
  }
}

function writeSaved(page: ModelFilters, picker: ModelFilters): void {
  try {
    localStorage.setItem(FILTERS_STORAGE_KEY, JSON.stringify({ page, picker }))
  } catch {
    // Not kept: the filters still work until the app closes.
  }
}

/** The filters of each list. They stay set until the user changes them, also after the app restarts (localStorage). */
export const useModelFilters = create<{
  page: ModelFilters
  picker: ModelFilters
  set: (list: 'page' | 'picker', key: FilterKey, value: string) => void
  clear: (list: 'page' | 'picker') => void
}>((set, get) => ({
  ...readSaved(),
  set: (list, key, value) => {
    set((s) => ({ [list]: { ...s[list], [key]: value } }))
    writeSaved(get().page, get().picker)
  },
  clear: (list) => {
    set({ [list]: NO_FILTERS })
    writeSaved(get().page, get().picker)
  }
}))
