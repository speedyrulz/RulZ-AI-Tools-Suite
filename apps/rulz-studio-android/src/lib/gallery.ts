import { PHONE_PAGE_MAX, type PhoneItem, type PhoneQuery } from '@shared/phone'

// Pure logic of the Gallery tab.

export type KindFilter = 'all' | 'image' | 'video'
export type Sort = NonNullable<PhoneQuery['sort']>

export interface GalleryFilters {
  text: string
  kind: KindFilter
  /** 0 = any. */
  minRating: number
  sort: Sort
}

/** The longest search text the computer takes (it refuses a longer one). */
export const SEARCH_MAX_LENGTH = 300

export const EMPTY_FILTERS: GalleryFilters = { text: '', kind: 'all', minRating: 0, sort: 'newest' }

export function hasActiveFilters(f: GalleryFilters): boolean {
  return f.text.trim() !== '' || f.kind !== 'all' || f.minRating > 0
}

export function filtersToQuery(f: GalleryFilters, offset = 0, limit = PHONE_PAGE_MAX): PhoneQuery {
  const q: PhoneQuery = { sort: f.sort, offset, limit: Math.min(PHONE_PAGE_MAX, Math.max(1, limit)) }
  const text = f.text.trim().slice(0, SEARCH_MAX_LENGTH)
  if (text) q.text = text
  if (f.kind !== 'all') q.kind = f.kind
  if (f.minRating > 0) q.minRating = f.minRating
  return q
}

/** Whether a new picture (the libraryAdded event) belongs in the list as it is now. Only a newest-first list takes new
 *  pictures at the top; the others are left alone until they are refreshed. */
export function takesNewItem(f: GalleryFilters, item: PhoneItem): boolean {
  if (f.sort !== 'newest') return false
  // A kind filter takes exactly that kind (the library also holds grids, which belong in neither list).
  if (f.kind !== 'all' && item.kind !== f.kind) return false
  if (f.minRating > 0 && item.rating < f.minRating) return false
  const t = f.text.trim().toLowerCase()
  if (t) {
    const prompt = typeof item.settings.values.prompt === 'string' ? item.settings.values.prompt : ''
    if (!prompt.toLowerCase().includes(t) && !item.sentPrompt.toLowerCase().includes(t)) return false
  }
  return true
}

/** Adds items to a list: those already in it are replaced in place, new ones go on the end (a page) or the top (new
 *  pictures). */
export function mergeItems(list: PhoneItem[], incoming: PhoneItem[], where: 'end' | 'top'): PhoneItem[] {
  const byId = new Map(incoming.map((i) => [i.id, i]))
  const kept = list.map((i) => byId.get(i.id) ?? i)
  const have = new Set(list.map((i) => i.id))
  const fresh = incoming.filter((i) => !have.has(i.id))
  return where === 'end' ? [...kept, ...fresh] : [...fresh, ...kept]
}

export function itemTitle(item: PhoneItem): string {
  const p = item.settings.values.prompt
  return typeof p === 'string' && p ? p : item.id
}

export interface DetailRow {
  label: string
  value: string
}

/** What the phone says about a clip that was made by extending another one (that is done on the computer only). */
export const EXTENDED_CLIP_NOTE = "This clip was made by extending another clip. That is done on the computer, so its settings can't be used here."

/** A clip that was made by extending another one: its settings hold a stored clip, which only the computer has. */
export function isExtendedClip(item: Pick<PhoneItem, 'settings'>): boolean {
  const clip = item.settings.values.clip
  return typeof clip === 'string' && clip !== ''
}

/** A tile's name for a screen reader: many pictures share a recipe, so the start of the prompt and the rating too. */
export function tileName(item: Pick<PhoneItem, 'kind' | 'recipeLabel' | 'rating' | 'settings'>): string {
  const p = item.settings.values.prompt
  const prompt = typeof p === 'string' ? p.trim().replace(/\s+/g, ' ') : ''
  const start = prompt.length > 40 ? `${prompt.slice(0, 40).replace(/\s+\S*$/, '')}…` : prompt
  return [`Open ${item.kind === 'video' ? 'clip, ' : ''}${item.recipeLabel}`, start, item.rating > 0 ? `rated ${item.rating} ${item.rating === 1 ? 'star' : 'stars'}` : ''].filter(Boolean).join(', ')
}

/** The plain settings of a picture, in reading order; models and LoRAs are listed separately by the view. */
/** `variant`: the name of the recipe variant, when there is more than one to tell apart. */
export function detailRows(item: PhoneItem, variant?: string): DetailRow[] {
  const v = item.settings.values
  const rows: DetailRow[] = []
  const add = (label: string, value: string | number | undefined): void => {
    if (value !== undefined && value !== '') rows.push({ label, value: String(value) })
  }
  add('Recipe', variant ? `${item.recipeLabel} (${variant})` : item.recipeLabel)
  add('Prompt', v.prompt)
  add('Prompt sent', item.sentPrompt !== v.prompt ? item.sentPrompt : undefined)
  add('Negative prompt', v.negative)
  add('Seed', v.seed)
  // An upscaled clip is larger than its settings say: a clip's size is that of its file.
  if (item.kind === 'video' && item.width > 0 && item.height > 0) add('Size', `${item.width} x ${item.height}`)
  else if (v.width !== undefined && v.height !== undefined) add('Size', `${v.width} x ${v.height}`)
  if (item.kind === 'video' && item.video) add('Length', `${item.video.durationS.toFixed(1)} s, ${item.video.frames} frames at ${item.video.fps} fps`)
  add('Steps', v.steps)
  add('Guidance', v.guidance)
  add('Sampler', v.sampler)
  add('Scheduler', v.scheduler)
  add('Shift', v.shift)
  add('Card', item.gpuName ? `${item.serverName} - ${item.gpuName}` : item.serverName)
  return rows
}

/** The name a shared file gets: the item id and the file's type. */
export function shareFileName(item: Pick<PhoneItem, 'id' | 'kind' | 'mime'>): string {
  const ext = /^image\/png$/i.test(item.mime) ? 'png' : /^image\/jpe?g$/i.test(item.mime) ? 'jpg' : /^image\/webp$/i.test(item.mime) ? 'webp' : /^video\/webm$/i.test(item.mime) ? 'webm' : /^video\//i.test(item.mime) || item.kind === 'video' ? 'mp4' : 'png'
  return `${item.id.replace(/[^A-Za-z0-9._-]/g, '_')}.${ext}`
}
