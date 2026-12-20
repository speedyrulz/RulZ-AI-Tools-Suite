import type { GpuChoice, LibraryItem, SeedMode, ServerConfig, ServerStatus } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import {
  EMPTY_WORKFLOW_LAYOUT,
  WORKFLOW_COUNT_MAX,
  WORKFLOW_LABEL_MAX,
  isInputRefValue,
  type WorkflowField,
  type WorkflowFieldKind,
  type WorkflowFieldRole,
  type WorkflowForm,
  type WorkflowLayout,
  type WorkflowListEntry,
  type WorkflowOpenResult,
  type WorkflowRunRequest,
  type WorkflowValue,
  type WorkflowsApi
} from '@shared/workflows'
import { api } from './api'
import { onlineServerIds, randomSeed, serverLabel } from './create'
import { isRentalId } from './rental'
import { splitFile } from './format'

// Pure logic of the Workflows page: kept out of the components so it can be tested without a DOM.

export const workflowsApi = (): WorkflowsApi => api().workflows

// ---------------------------------------------------------------------------------------------
// Words
// ---------------------------------------------------------------------------------------------
export const SEED_LABELS: Record<SeedMode, string> = { random: 'Random', fixed: 'Fixed', increment: 'One higher' }

/** More options than this: a box that searches instead of a plain list. */
export const CHOICE_SEARCH_MIN = 12
/** A list of input files can hold thousands of names: only this many matches are drawn. */
export const CHOICE_SHOWN_MAX = 100

export const REFUSED_TITLES: Record<Extract<WorkflowOpenResult, { ok: false }>['reason'], string> = {
  key: 'This workflow holds a key',
  'no-output': 'This workflow saves no picture or video',
  convert: 'RulZ Render cannot make a form from this workflow'
}

/** 'sampler_name' -> 'Sampler name'. A name the user gave a field is used as typed. */
export function prettyName(raw: string): string {
  const t = raw.replace(/[_]+/g, ' ').trim()
  return t ? t.charAt(0).toUpperCase() + t.slice(1) : raw
}

/** The label of a field: the user's own, else the widget's name made readable. A bare 'text' on a prompt field is "Prompt". */
export function fieldLabel(field: WorkflowField, layout: WorkflowLayout): string {
  const own = layout.labels[field.id]?.trim()
  if (own) return own
  const generic = ['text', 'prompt', 'string', 'value'].includes(field.label.trim().toLowerCase())
  if (field.role === 'prompt' && generic) return 'Prompt'
  if (field.role === 'negative' && generic) return 'Negative prompt'
  if (field.role === 'picture' && ['image', 'upload', 'file'].includes(field.label.trim().toLowerCase())) return 'Picture'
  return prettyName(field.label)
}

// ---------------------------------------------------------------------------------------------
// The list
// ---------------------------------------------------------------------------------------------
/** Folder of a saved workflow ('portraits/Face.json' -> 'portraits'), '' when it sits at the top. */
export function folderOf(path: string): string {
  return splitFile(path).dir.replace(/[\\/]+$/, '')
}

/** Newest change first (those without a date last), then by name; the search matches the name and the folder. */
export function filterList(entries: WorkflowListEntry[], search: string): WorkflowListEntry[] {
  const q = search.trim().toLowerCase()
  const hit = q ? entries.filter((e) => e.path.toLowerCase().includes(q) || e.name.toLowerCase().includes(q)) : [...entries]
  return hit.sort((a, b) => (b.modified ?? -1) - (a.modified ?? -1) || a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }))
}

export function dateText(ms: number | undefined): string {
  return ms ? new Date(ms).toLocaleDateString(undefined, { dateStyle: 'medium' }) : ''
}

// ---------------------------------------------------------------------------------------------
// Choices
// ---------------------------------------------------------------------------------------------
/** The first CHOICE_SHOWN_MAX options that contain the typed text (any case), and how many matched in all. */
export function filterChoices(options: (string | number)[], text: string, limit = CHOICE_SHOWN_MAX): { shown: (string | number)[]; total: number } {
  const q = text.trim().toLowerCase()
  const shown: (string | number)[] = []
  let total = 0
  for (const o of options) {
    if (q && !String(o).toLowerCase().includes(q)) continue
    total++
    if (shown.length < limit) shown.push(o)
  }
  return { shown, total }
}

/** True when the saved value is not one of the server's options (an empty list says nothing about it). */
export function notOnServer(value: WorkflowValue | undefined, options: (string | number)[]): boolean {
  if (value === undefined || value === '' || options.length === 0) return false
  return !options.some((o) => String(o) === String(value))
}

// ---------------------------------------------------------------------------------------------
// Arrangement: which field is shown where
// ---------------------------------------------------------------------------------------------
export type Part = 'prompt' | 'picture' | 'size' | 'model' | 'lora' | 'extra' | 'seed' | 'more'

const BASE_PART: Record<WorkflowFieldRole, Part> = {
  prompt: 'prompt',
  negative: 'prompt',
  picture: 'picture',
  size: 'size',
  model: 'model',
  lora: 'lora',
  loraStrength: 'lora',
  seed: 'seed',
  other: 'more'
}

/** The user's order first; fields it does not name follow in the workflow's order. */
export function sortByOrder<T extends { id: string }>(items: T[], order: string[]): T[] {
  if (order.length === 0) return [...items]
  const rank = new Map(order.map((id, i) => [id, i]))
  const named = items.filter((f) => rank.has(f.id)).sort((a, b) => rank.get(a.id)! - rank.get(b.id)!)
  return [...named, ...items.filter((f) => !rank.has(f.id))]
}

/** Where a field is shown: its role's part, or what the user moved it to. */
export function partOf(field: WorkflowField, layout: WorkflowLayout): Part {
  const placed = layout.place[field.id]
  const base = BASE_PART[field.role]
  if (placed === 'more') return 'more'
  if (placed === 'main') return base === 'more' ? 'extra' : base
  return base
}

/** Where the workflow's own roles put a field when the user has not moved it. */
export function isMainByDefault(field: WorkflowField): boolean {
  return field.role !== 'other'
}

export interface LoraRow {
  /** The node's name: one LoRA and its strengths. */
  group: string
  /** The LoRA choice first, then its strengths. */
  fields: WorkflowField[]
}

export interface MoreGroup {
  group: string
  fields: WorkflowField[]
}

export interface FormView {
  prompts: WorkflowField[]
  pictures: WorkflowField[]
  sizes: WorkflowField[]
  models: WorkflowField[]
  loras: LoraRow[]
  /** Fields of the "other" role that the user moved to the main part. */
  extras: WorkflowField[]
  seeds: WorkflowField[]
  more: MoreGroup[]
}

/** The fields in the parts of the page. `arranging` keeps the hidden ones in (the arrangement mode shows them dimmed). */
export function buildView(fields: WorkflowField[], layout: WorkflowLayout, arranging: boolean): FormView {
  const hidden = new Set(layout.hidden)
  const sorted = sortByOrder(
    fields.filter((f) => arranging || !hidden.has(f.id)),
    layout.order
  )
  const parts: Record<Part, WorkflowField[]> = { prompt: [], picture: [], size: [], model: [], lora: [], extra: [], seed: [], more: [] }
  for (const f of sorted) parts[partOf(f, layout)].push(f)
  // Prompt before negative, unless the user ordered them.
  const ordered = new Set(layout.order)
  if (!parts.prompt.some((f) => ordered.has(f.id))) {
    parts.prompt = [...parts.prompt.filter((f) => f.role !== 'negative'), ...parts.prompt.filter((f) => f.role === 'negative')]
  }
  const rows = new Map<string, LoraRow>()
  for (const f of parts.lora) {
    let row = rows.get(f.group)
    if (!row) {
      row = { group: f.group, fields: [] }
      rows.set(f.group, row)
    }
    row.fields.push(f)
  }
  const loras = [...rows.values()].map((r) => ({ ...r, fields: [...r.fields.filter((f) => f.role === 'lora'), ...r.fields.filter((f) => f.role !== 'lora')] }))
  const groups = new Map<string, MoreGroup>()
  for (const f of parts.more) {
    let g = groups.get(f.group)
    if (!g) {
      g = { group: f.group, fields: [] }
      groups.set(f.group, g)
    }
    g.fields.push(f)
  }
  return { prompts: parts.prompt, pictures: parts.picture, sizes: parts.size, models: parts.model, loras, extras: parts.extra, seeds: parts.seed, more: [...groups.values()] }
}

/** Width and height side by side per node; with several nodes, each pair under its node's name. */
export function sizeGroups(sizes: WorkflowField[]): { group: string; fields: WorkflowField[]; titled: boolean }[] {
  const groups = new Map<string, WorkflowField[]>()
  for (const f of sizes) groups.set(f.group, [...(groups.get(f.group) ?? []), f])
  return [...groups].map(([group, fields]) => ({ group, fields, titled: groups.size > 1 && group !== '' }))
}

/** Every field the page can show, for counting what is hidden. */
export function allViewFields(view: FormView): WorkflowField[] {
  return [
    ...view.prompts,
    ...view.pictures,
    ...view.sizes,
    ...view.models,
    ...view.loras.flatMap((r) => r.fields),
    ...view.extras,
    ...view.seeds,
    ...view.more.flatMap((g) => g.fields)
  ]
}

/** Names that appear twice in one part: the page adds the node's name under them. */
export function duplicateLabels(fields: WorkflowField[], layout: WorkflowLayout): Set<string> {
  const seen = new Set<string>()
  const dup = new Set<string>()
  for (const f of fields) {
    const l = fieldLabel(f, layout)
    if (seen.has(l)) dup.add(l)
    seen.add(l)
  }
  return dup
}

// ---------------------------------------------------------------------------------------------
// Arrangement edits (each returns the new layout; the caller saves it)
// ---------------------------------------------------------------------------------------------
export function renameField(layout: WorkflowLayout, field: WorkflowField, text: string): WorkflowLayout {
  const label = text.trim().slice(0, WORKFLOW_LABEL_MAX)
  const labels = { ...layout.labels }
  if (!label || label === prettyName(field.label)) delete labels[field.id]
  else labels[field.id] = label
  return { ...layout, labels }
}

export function setHidden(layout: WorkflowLayout, id: string, hide: boolean): WorkflowLayout {
  const rest = layout.hidden.filter((x) => x !== id)
  return { ...layout, hidden: hide ? [...rest, id] : rest }
}

/** Moves a field to the main part or under More settings; back to where its role puts it clears the entry. */
export function setPlace(layout: WorkflowLayout, field: WorkflowField, to: 'main' | 'more'): WorkflowLayout {
  const place = { ...layout.place }
  const byDefault = isMainByDefault(field) ? 'main' : 'more'
  if (to === byDefault) delete place[field.id]
  else place[field.id] = to
  return { ...layout, place }
}

/**
 * One step up or down among `siblings` (the fields as drawn together: a part, a group of More settings, the LoRAs).
 * The result is the whole order, with only the sibling places swapped, so other parts stay where they are.
 */
export function moveField(layout: WorkflowLayout, all: WorkflowField[], siblings: string[], id: string, delta: -1 | 1): WorkflowLayout {
  const at = siblings.indexOf(id)
  const to = at + delta
  if (at < 0 || to < 0 || to >= siblings.length) return layout
  const swapped = [...siblings]
  ;[swapped[at], swapped[to]] = [swapped[to], swapped[at]]
  const global = sortByOrder(all, layout.order).map((f) => f.id)
  const slots = global.map((g, i) => (siblings.includes(g) ? i : -1)).filter((i) => i >= 0)
  const next = [...global]
  slots.forEach((slot, k) => {
    next[slot] = swapped[k]
  })
  return { ...layout, order: next }
}

export function emptyLayout(): WorkflowLayout {
  return { labels: { ...EMPTY_WORKFLOW_LAYOUT.labels }, hidden: [...EMPTY_WORKFLOW_LAYOUT.hidden], place: { ...EMPTY_WORKFLOW_LAYOUT.place }, order: [...EMPTY_WORKFLOW_LAYOUT.order] }
}

export function isEmptyLayout(l: WorkflowLayout): boolean {
  return Object.keys(l.labels).length === 0 && l.hidden.length === 0 && Object.keys(l.place).length === 0 && l.order.length === 0
}

// ---------------------------------------------------------------------------------------------
// Values and seeds
// ---------------------------------------------------------------------------------------------
export interface SeedState {
  seed: number
  mode: SeedMode
}

/** A field ComfyUI changes after each run: it has a seed of its own, a mode, and a dice. */
export function isSeedField(f: WorkflowField): boolean {
  return f.seedMode !== undefined
}

export type RunLast = NonNullable<Extract<WorkflowOpenResult, { ok: true }>['last']>

function numberOr(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback
}

/** The values a form starts with: what the workflow was saved with, then what it was last run with. Seeds are kept apart. */
/** The seeds a field can hold: the node's own limits, within what a number can hold exactly. */
export function seedRange(f: WorkflowField): { low: number; top: number } {
  const top = Math.min(MAX_SEED, f.max ?? MAX_SEED)
  return { low: Math.min(top, Math.max(-MAX_SEED, f.min ?? 0)), top }
}

/** A random seed the field accepts; never negative unless the field allows no other, as in the main process. */
export function rollSeedOf(f: WorkflowField, rng?: () => number): number {
  const { low, top } = seedRange(f)
  const from = Math.min(top, Math.max(0, low))
  return from === 0 && top === MAX_SEED ? randomSeed(rng) : Math.min(top, from + Math.floor((rng ?? Math.random)() * (top - from + 1)))
}

/** A typed seed: the number, or null when it is not a whole one the field accepts. */
export function parseSeedOf(f: WorkflowField, text: string): number | null {
  const t = text.trim()
  if (!/^-?\d+$/.test(t)) return null
  const n = Number(t)
  const { low, top } = seedRange(f)
  return Number.isSafeInteger(n) && n >= low && n <= top ? n : null
}

export function startValues(
  form: WorkflowForm,
  last?: Pick<RunLast, 'values' | 'seedModes'>
): { values: Record<string, WorkflowValue>; seeds: Record<string, SeedState> } {
  const values: Record<string, WorkflowValue> = {}
  const seeds: Record<string, SeedState> = {}
  for (const f of form.fields) {
    const typed = last?.values[f.id]
    const start = typed !== undefined ? typed : f.value
    if (isSeedField(f)) {
      const { low, top } = seedRange(f)
      seeds[f.id] = { seed: Math.min(top, Math.max(low, Math.floor(numberOr(start, 0)))), mode: last?.seedModes[f.id] ?? f.seedMode ?? 'fixed' }
    } else if (start !== null && start !== undefined) values[f.id] = start
  }
  return { values, seeds }
}

/** "Update the form": what the user set (differs from what the old form was saved with) stays for every field that is still
 *  there. Every other field starts as the workflow has it now, or the update would undo the change made in ComfyUI. */
export function carryValues(
  before: WorkflowForm,
  next: WorkflowForm,
  values: Record<string, WorkflowValue>,
  seeds: Record<string, SeedState>
): { values: Record<string, WorkflowValue>; seeds: Record<string, SeedState> } {
  const fresh = startValues(next)
  const out = { values: { ...fresh.values }, seeds: { ...fresh.seeds } }
  const saved = new Map(before.fields.map((f) => [f.id, f.value]))
  for (const f of next.fields) {
    if (isSeedField(f)) {
      if (seeds[f.id]) out.seeds[f.id] = { ...seeds[f.id] }
    } else if (saved.has(f.id) && values[f.id] !== undefined && values[f.id] !== saved.get(f.id)) out.values[f.id] = values[f.id]
  }
  return out
}

/** Names of the fields that went away and the ones that came, between two forms of one workflow. */
export function diffFields(before: WorkflowForm, after: WorkflowForm, labelOf: (f: WorkflowField) => string = (f) => prettyName(f.label)): { gone: string[]; added: string[] } {
  const was = new Set(before.fields.map((f) => f.id))
  const is = new Set(after.fields.map((f) => f.id))
  return {
    gone: before.fields.filter((f) => !is.has(f.id)).map(labelOf),
    added: after.fields.filter((f) => !was.has(f.id)).map(labelOf)
  }
}

/** One plain sentence about an update: which fields are new and which are gone. */
export function updateNoteText(d: { gone: string[]; added: string[] }): string {
  const list = (names: string[]): string => (names.length > 6 ? `${names.slice(0, 6).join(', ')} and ${names.length - 6} more` : names.join(', '))
  const parts = ['The form was updated.']
  if (d.added.length > 0) parts.push(`New: ${list(d.added)}.`)
  if (d.gone.length > 0) parts.push(`Gone: ${list(d.gone)}.`)
  if (d.added.length === 0 && d.gone.length === 0) parts.push('No field was added or removed.')
  return parts.join(' ')
}

/** Rolls a new seed for every field in Random mode: the number shown is the first seed of the batch, as on Create. */
export function rollSeeds(fields: WorkflowField[], seeds: Record<string, SeedState>, rng?: () => number): Record<string, SeedState> {
  const out: Record<string, SeedState> = {}
  for (const f of fields) {
    const s = seeds[f.id]
    if (s) out[f.id] = s.mode === 'random' ? { ...s, seed: rollSeedOf(f, rng) } : { ...s }
  }
  return out
}

/** What each seed shows after a batch of `count`: One higher moves past the seeds just used, around at the field's top. */
export function seedsAfterBatch(fields: WorkflowField[], seeds: Record<string, SeedState>, count: number): Record<string, SeedState> {
  const out: Record<string, SeedState> = {}
  for (const f of fields) {
    const s = seeds[f.id]
    if (!s) continue
    const { low, top } = seedRange(f)
    const span = BigInt(top) - BigInt(low) + 1n
    out[f.id] = s.mode === 'increment' ? { ...s, seed: Number(BigInt(low) + ((BigInt(s.seed) - BigInt(low) + BigInt(count)) % span)) } : { ...s }
  }
  return out
}

export function clampRuns(n: number): number {
  if (!Number.isFinite(n)) return 1
  return Math.min(WORKFLOW_COUNT_MAX, Math.max(1, Math.round(n)))
}

/** Values that differ from the ones the workflow was saved with. A hidden field counts too: hiding changes what is drawn,
 *  never what is sent (a picture opened with "Use these settings" may have been made with another value in it). */
export function changedValues(form: WorkflowForm, values: Record<string, WorkflowValue>): Record<string, WorkflowValue> {
  const out: Record<string, WorkflowValue> = {}
  for (const f of form.fields) {
    if (isSeedField(f)) continue
    const v = values[f.id]
    if (v !== undefined && v !== f.value) out[f.id] = v
  }
  return out
}

/** The call to workflows.run: the changed values, every seed with its mode, the number of runs and the card. */
export function buildRunRequest(
  form: WorkflowForm,
  values: Record<string, WorkflowValue>,
  seeds: Record<string, SeedState>,
  count: number,
  gpu: GpuChoice
): WorkflowRunRequest {
  const sent = changedValues(form, values)
  const seedModes: Record<string, SeedMode> = {}
  for (const f of form.fields) {
    const s = seeds[f.id]
    if (!isSeedField(f) || !s) continue
    sent[f.id] = s.seed
    seedModes[f.id] = s.mode
  }
  return { snapshot: form.id, values: sent, seedModes, count: clampRuns(count), gpu }
}

// ---------------------------------------------------------------------------------------------
// Servers
// ---------------------------------------------------------------------------------------------
/** Ids of the online servers that have every node the workflow uses. */
export function okServerIds(form: WorkflowForm, onlineIds: string[]): string[] {
  const online = new Set(onlineIds)
  return form.servers.filter((s) => s.ok && online.has(s.id)).map((s) => s.id)
}

/** "Both" only when two cards can run it. */
export function workflowGpuOptions(form: WorkflowForm, servers: ServerConfig[], statuses: ServerStatus[]): { value: GpuChoice; label: string }[] {
  const ok = new Set(okServerIds(form, onlineServerIds(servers, statuses)))
  const byId = new Map(statuses.map((s) => [s.id, s]))
  const list = servers.filter((s) => ok.has(s.id)).map((s) => ({ value: s.id as GpuChoice, label: serverLabel(s, byId.get(s.id)) }))
  return list.length > 1 ? [{ value: 'both', label: 'Both' }, ...list] : list
}

/** A card that cannot run it counts as Both; with only one card able, that one. */
export function effectiveWorkflowGpu(choice: GpuChoice, okIds: string[]): GpuChoice {
  if (okIds.length === 1) return okIds[0]
  return choice !== 'both' && !okIds.includes(choice) ? 'both' : choice
}

/** One line per online server that lacks nodes, naming them. */
export function missingNodeLines(form: WorkflowForm, servers: ServerConfig[], statuses: ServerStatus[]): string[] {
  const byId = new Map(statuses.map((s) => [s.id, s]))
  const lines: string[] = []
  for (const s of form.servers) {
    // a rented card never runs a workflow: it is not listed as one that lacks nodes
    if (s.ok || isRentalId(s.id)) continue
    const server = servers.find((x) => x.id === s.id)
    const name = server ? serverLabel(server, byId.get(s.id)) : s.id
    const nodes = s.missingNodes.length > 6 ? `${s.missingNodes.slice(0, 6).join(', ')} and ${s.missingNodes.length - 6} more` : s.missingNodes.join(', ')
    lines.push(`${name}: missing ${s.missingNodes.length === 1 ? 'node' : 'nodes'} ${nodes || 'it needs'}`)
  }
  return lines
}

// ---------------------------------------------------------------------------------------------
// Words about the outputs, and the gallery's view of a workflow picture
// ---------------------------------------------------------------------------------------------
/** "Files 2 pictures and 1 video per run". */
export function outputsLine(outputs: WorkflowForm['outputs']): string {
  const pictures = outputs.filter((o) => o.kind === 'image').length
  const videos = outputs.filter((o) => o.kind === 'video').length
  const parts: string[] = []
  if (pictures > 0) parts.push(`${pictures} ${pictures === 1 ? 'picture' : 'pictures'}`)
  if (videos > 0) parts.push(`${videos} ${videos === 1 ? 'video' : 'videos'}`)
  return parts.length > 0 ? `Files ${parts.join(' and ')} per run` : 'Files nothing'
}

export function isWorkflowItem(item: Pick<LibraryItem, 'settings'>): boolean {
  return item.settings.workflow !== undefined
}

/** A value as the gallery shows it: no raw reference, no huge text. */
export function valueText(v: WorkflowValue | undefined, kind?: WorkflowFieldKind): string {
  if (v === undefined || v === null) return ''
  if (typeof v === 'boolean') return v ? 'On' : 'Off'
  if (typeof v === 'string' && isInputRefValue(v)) return "A picture from RulZ Render's own copies"
  const t = String(v)
  const shown = kind === 'choice' || kind === 'image' ? splitFile(t).name || t : t
  return shown.length > 240 ? `${shown.slice(0, 237)}...` : shown
}

/** The values of a workflow picture that differ from what the workflow was saved with, by their field names. */
export function changedRows(
  saved: NonNullable<LibraryItem['settings']['workflow']>,
  form: WorkflowForm,
  layout: WorkflowLayout,
  limit = 30
): { label: string; value: string }[] {
  const seedFields = form.fields.filter(isSeedField)
  const rows: { label: string; value: string }[] = []
  for (const f of form.fields) {
    const v = saved.values[f.id]
    if (v === undefined || v === f.value) continue
    // One seed is shown as "Seed" already.
    if (isSeedField(f) && seedFields.length <= 1) continue
    rows.push({ label: fieldLabel(f, layout), value: valueText(v, f.kind) })
  }
  if (rows.length > limit) {
    const more = rows.length - limit
    return [...rows.slice(0, limit), { label: 'More', value: `${more} more changed ${more === 1 ? 'value' : 'values'}` }]
  }
  return rows
}

// ---------------------------------------------------------------------------------------------
// Pictures from the clipboard or a dropped file
// ---------------------------------------------------------------------------------------------
/** PNG bytes of any picture the browser can decode; Studio's input store takes PNG only. */
export async function blobToPng(blob: Blob): Promise<Uint8Array> {
  if (blob.type === 'image/png') return new Uint8Array(await blob.arrayBuffer())
  const bitmap = await createImageBitmap(blob)
  try {
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('This picture could not be read')
    ctx.drawImage(bitmap, 0, 0)
    const png = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
    if (!png) throw new Error('This picture could not be read')
    return new Uint8Array(await png.arrayBuffer())
  } finally {
    bitmap.close()
  }
}

/** The first picture on the clipboard, or null when there is none. */
export async function clipboardPicture(): Promise<Blob | null> {
  const items = await navigator.clipboard.read()
  for (const item of items) {
    const type = item.types.find((t) => t.startsWith('image/'))
    if (type) return item.getType(type)
  }
  return null
}
