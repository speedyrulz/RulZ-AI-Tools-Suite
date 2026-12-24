import type { GalleryQuery } from '@shared/gallery'
import type { Family, LibraryItem, LibraryQuery } from '@shared/types'

// Pure logic of the Gallery page.

export const PAGE_SIZE = 200

export type Sort = NonNullable<LibraryQuery['sort']>

export interface GalleryFilters {
  text: string
  /** '' (all), 'family:<id>' or 'recipe:<id>' */
  scope: string
  lora: string
  model: string
  tag: string
  /** Only the labelled grid pictures of LoRA tests. */
  gridsOnly: boolean
  /** Only the videos (M4). */
  videosOnly: boolean
  /** Only the pictures (and the grid) of this test; '' for all. */
  testId: string
  /** Only the pictures queued together in this batch; '' for all. */
  batchId: string
  minRating: number
  /** yyyy-mm-dd from a date input, local time; '' for open. */
  from: string
  to: string
  sort: Sort
}

export const EMPTY_FILTERS: GalleryFilters = {
  text: '',
  scope: '',
  lora: '',
  model: '',
  tag: '',
  gridsOnly: false,
  videosOnly: false,
  testId: '',
  batchId: '',
  minRating: 0,
  from: '',
  to: '',
  sort: 'newest'
}

export function hasActiveFilters(f: GalleryFilters): boolean {
  return (Object.keys(EMPTY_FILTERS) as (keyof GalleryFilters)[]).some((k) => k !== 'sort' && f[k] !== EMPTY_FILTERS[k])
}

function startOfDay(ymd: string): number | undefined {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(ymd)
  return m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])).getTime() : undefined
}

function endOfDay(ymd: string): number | undefined {
  const start = startOfDay(ymd)
  return start === undefined ? undefined : start + 24 * 3600 * 1000 - 1
}

export function filtersToQuery(f: GalleryFilters, offset = 0, limit = PAGE_SIZE): GalleryQuery {
  const q: GalleryQuery = { sort: f.sort, offset, limit }
  const text = f.text.trim()
  if (text) q.text = text
  if (f.scope.startsWith('family:')) q.family = f.scope.slice('family:'.length) as Family
  else if (f.scope.startsWith('recipe:')) q.recipeId = f.scope.slice('recipe:'.length)
  if (f.lora.trim()) q.lora = f.lora.trim()
  if (f.model.trim()) q.model = f.model.trim()
  if (f.tag) q.tag = f.tag
  if (f.gridsOnly) q.kind = 'grid'
  else if (f.videosOnly) q.kind = 'video'
  if (f.testId) q.testId = f.testId
  if (f.batchId) q.batchId = f.batchId
  if (f.minRating > 0) q.minRating = f.minRating
  const from = startOfDay(f.from)
  if (from !== undefined) q.from = from
  const to = endOfDay(f.to)
  if (to !== undefined) q.to = to
  return q
}

/** Applies a filter patch; Grids only and Videos only exclude each other: turning one on turns the other off. */
export function exclusiveKinds(current: GalleryFilters, patch: Partial<GalleryFilters>): GalleryFilters {
  const next = { ...current, ...patch }
  if (patch.gridsOnly && patch.videosOnly) next.videosOnly = false
  else if (patch.gridsOnly) next.videosOnly = false
  else if (patch.videosOnly) next.gridsOnly = false
  return next
}

/** Ctrl toggles one, Shift selects the range from the anchor, a plain click is handled by the caller. */
export function nextSelection(
  order: string[],
  selected: string[],
  anchor: string | null,
  id: string,
  mods: { ctrl: boolean; shift: boolean }
): { selected: string[]; anchor: string } {
  if (mods.shift && anchor && order.includes(anchor)) {
    const a = order.indexOf(anchor)
    const b = order.indexOf(id)
    if (b >= 0) {
      const range = order.slice(Math.min(a, b), Math.max(a, b) + 1)
      const merged = mods.ctrl ? [...selected] : []
      for (const r of range) if (!merged.includes(r)) merged.push(r)
      return { selected: merged, anchor }
    }
  }
  const has = selected.includes(id)
  return { selected: has ? selected.filter((s) => s !== id) : [...selected, id], anchor: id }
}

/** "1 picture", "3 pictures". */
export function pictures(n: number): string {
  return `${n} ${n === 1 ? 'picture' : 'pictures'}`
}

/** Distinct family and recipe options for the scope select, from the items' recipes. */
export function scopeOptions(
  recipes: { id: string; family: Family; label: string }[]
): { value: string; label: string }[] {
  const out: { value: string; label: string }[] = [{ value: '', label: 'All models' }]
  const families = [...new Set(recipes.map((r) => r.family))]
  for (const f of families) out.push({ value: `family:${f}`, label: `Family: ${f}` })
  for (const r of recipes) out.push({ value: `recipe:${r.id}`, label: r.label })
  // Pictures of saved ComfyUI workflows (Workflows page) carry the family 'workflow'.
  out.push({ value: 'family:workflow', label: 'Workflows' })
  return out
}

/** One short line for a thumbnail's title. */
export function itemTitle(item: LibraryItem): string {
  const p = item.settings.values.prompt
  // The name of the workflow stands in for a prompt it does not have; a raw id is the last resort.
  return typeof p === 'string' && p ? p : (item.settings.workflow?.name ?? item.id)
}

/** Model files the picture used, for the detail view: the diffusion file first. */
export function modelEntries(item: LibraryItem): { slot: string; file: string }[] {
  return Object.entries(item.settings.models).map(([slot, file]) => ({ slot, file }))
}

export interface DetailRow {
  label: string
  value: string
}

/** An extended clip's parts as "0.0 to 5.2 s": the clip it started from, then each added part (item.clip.joins are the frames
 *  the added parts start at). null for a clip that was never extended or whose numbers do not add up. */
export function clipParts(item: LibraryItem): string[] | null {
  const joins = item.clip?.joins
  if (!joins || joins.length === 0 || !item.video) return null
  const edges = [0, ...joins, item.video.frames]
  if (edges.some((e, i) => !Number.isFinite(e) || (i > 0 && e <= edges[i - 1]))) return null
  const fps = item.video.fps > 0 ? item.video.fps : 24
  return edges.slice(0, -1).map((from, i) => `${(from / fps).toFixed(1)} to ${(edges[i + 1] / fps).toFixed(1)} s`)
}

/** The plain settings of a picture, in reading order; models and LoRAs are listed separately by the view. */
export function detailRows(item: LibraryItem): DetailRow[] {
  const v = item.settings.values
  const rows: DetailRow[] = []
  const add = (label: string, value: string | number | undefined): void => {
    if (value !== undefined && value !== '') rows.push({ label, value: String(value) })
  }
  if (item.settings.workflow) add('Workflow', item.settings.workflow.name)
  else add('Recipe', `${item.recipeLabel} (${item.settings.variantId})`)
  add('Prompt', v.prompt)
  add('Prompt sent', item.sentPrompt)
  add('Prompt pattern', item.promptPattern?.text)
  add('Negative prompt', v.negative)
  add('Seed', v.seed)
  if (v.width !== undefined && v.height !== undefined) add('Size', `${v.width} x ${v.height}`)
  if (item.kind === 'video' && item.video) add('Length', `${item.video.durationS.toFixed(1)} s, ${item.video.frames} frames at ${item.video.fps} fps`)
  const parts = clipParts(item)
  if (parts) add('Parts', `${parts.length}: ${parts.join(', ')}`)
  add('Steps', v.steps)
  add('Guidance', v.guidance)
  add('Sampler', v.sampler)
  add('Scheduler', v.scheduler)
  add('Shift', v.shift)
  add('Server', item.server.gpuName ? `${item.server.name} - ${item.server.gpuName}` : item.server.name)
  return rows
}
