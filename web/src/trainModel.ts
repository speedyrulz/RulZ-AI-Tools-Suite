// The Train page's pure parts: the settings list turned into sections, sub-groups and items; what a level shows;
// how a setting maps to the draft's controls; one-line card summaries; and small helpers the controls share.
// No React and no network here, so every rule has a vitest test beside it (trainModel.test.ts).
import type { ControlKind, Draft, DraftField, OptionPair, Schema, SchemaSetting, SummaryChange, SummaryIssue } from './trainTypes'

// ---------------------------------------------------------------- the address

export const SECTION_IDS = ['goal', 'dataset', 'training', 'adapter', 'likeness', 'previews', 'experiment', 'where'] as const
export type SectionId = (typeof SECTION_IDS)[number]

export const TRAIN_BASE = '/app/train'

export interface TrainRoute {
  /** null: no section in the address (the page opens the first, or on a phone the list of sections). */
  section: SectionId | null
  /** The cards the address names open; null when it says nothing (the page then opens the first card). */
  open: string[] | null
}

/** "/app/train/likeness?open=probes,controller" -> the open section and the open cards. */
export function parseTrainRoute(path: string, search = ''): TrainRoute {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)
  const s = seg[0] === 'train' ? seg[1]?.toLowerCase() : undefined
  const section = (SECTION_IDS as readonly string[]).includes(s ?? '') ? (s as SectionId) : null
  const raw = new URLSearchParams(search).get('open')
  const open = raw == null ? null : raw.split(',').map((x) => x.trim()).filter(Boolean)
  return { section, open }
}

export function trainHref(section: SectionId | null, open: string[] | null = null): string {
  const base = section ? `${TRAIN_BASE}/${section}` : TRAIN_BASE
  const q = open ? `?open=${open.map(encodeURIComponent).join(',')}` : ''
  return base + q
}

// ---------------------------------------------------------------- values

/** Equal as the draft means it: numbers as numbers, an absent optional member like an empty one, lists in order. */
export function sameValue(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (a == null && b == null) return true
  if (typeof a === 'number' && typeof b === 'number') return a === b
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => sameValue(x, b[i]))
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    const clean = (o: object) => Object.entries(o).filter(([, v]) => v != null && v !== '')
    const ea = clean(a)
    const eb = clean(b)
    if (ea.length !== eb.length) return false
    const mb = new Map(eb)
    return ea.every(([k, v]) => mb.has(k) && sameValue(v, mb.get(k)))
  }
  return false
}

export function numText(v: unknown): string {
  if (v == null) return ''
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : ''
  return String(v)
}

/** A number box's text -> what to send: '' is null (an emptied box), a number, or 'bad' for text that is no number. */
export function parseNumberText(text: string): number | null | 'bad' {
  const t = text.trim()
  if (t === '') return null
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(t)) return 'bad'
  const n = Number(t)
  return Number.isFinite(n) ? n : 'bad'
}

/** Only these count as "switched on" for the settings that wait for another (the owner of an experimental extra). */
export function isOn(v: unknown): boolean {
  if (v === true) return true
  if (typeof v === 'number') return v > 0
  if (typeof v === 'string') return v !== '' && v !== 'off' && v !== 'none'
  return false
}

export function shortLabel(label: string): string {
  return label.replace(/\s*\([^)]*\)\s*/g, ' ').replace(/\s+/g, ' ').trim()
}

export function optionLabel(options: OptionPair[] | undefined, value: unknown): string {
  const hit = options?.find((o) => sameValue(o[0], value))
  return hit ? hit[1] : valueText(value)
}

export function valueText(v: unknown): string {
  if (v == null) return 'none'
  if (typeof v === 'boolean') return v ? 'on' : 'off'
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(6)))
  if (typeof v === 'string') return v === '' ? '(empty)' : v
  if (Array.isArray(v)) return `${v.length} item${v.length === 1 ? '' : 's'}`
  return JSON.stringify(v)
}

// ---------------------------------------------------------------- control kinds

const COMPOSITE_KEYS: Record<string, ControlKind> = { datasets: 'datasets', race_configs: 'race_rows', merge_loras: 'merge_rows' }

/**
 * The kind of a control when the schema has no `controls` (the server of draft version 1): worked out from what the
 * draft holds. This goes when every server sends `controls` (draft version 2). A list value with options is a
 * multi-select (a `select` whose value is an array).
 */
export function guessKind(key: string, value: unknown, field: DraftField | undefined): ControlKind {
  if (COMPOSITE_KEYS[key]) return COMPOSITE_KEYS[key]
  if (field?.options?.length) return 'select'
  if (typeof value === 'boolean') return 'switch'
  if (typeof value === 'number' || value == null) return 'number'
  return 'text'
}

export function controlKind(key: string, schema: Schema | null, draft: Draft): ControlKind {
  return schema?.controls?.[key]?.kind ?? guessKind(key, draft.values[key], draft.fields[key])
}

// ---------------------------------------------------------------- the settings model

export type Composite = 'datasets' | 'race' | 'merge' | 'targets'

export interface Item {
  /** The setting's key. */
  id: string
  setting: SchemaSetting
  /** The draft's controls this item draws (the ones no earlier setting drew). */
  controls: string[]
  composite?: Composite
  /** The control that switches this experimental extra on (it is hidden while that is off). */
  owner?: string
  experimental: boolean
}

export interface Group {
  id: string
  name: string
  items: Item[]
}

export interface SectionModel {
  id: SectionId
  name: string
  order: number
  groups: Group[]
}

export interface Layout {
  sections: SectionModel[]
  /** Control key -> the item that draws it. */
  byControl: Map<string, Item>
  /** Control key -> section. */
  sectionOf: Map<string, SectionId>
  /** Setting key (and form key) -> label, for "Follows rank". */
  labels: Map<string, string>
  /** The "Summary panel" settings (the run's name and output folder): drawn at the top of the summary. */
  summaryItems: Item[]
}

/**
 * Release 2 shows "All settings": every level except `config`. `lora_targets` is level `config` in the list but its
 * layer boxes are controls of the form that the page must offer, so it is let in (open point in the report).
 */
const ALWAYS_SHOWN = new Set(['lora_targets'])

export function levelShows(setting: SchemaSetting, mode: 'all' = 'all'): boolean {
  if (mode !== 'all') return false
  return setting.level !== 'config' || ALWAYS_SHOWN.has(setting.key)
}

export function slug(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
}

/**
 * Which setting owns an experimental extra: an experimental extra whose own switch is off is not drawn.
 * 1. a switch (bool setting) in the same section whose key is the extra's key up to an underscore (`element_boost`
 *    owns `element_boost_weight`; the longest such key wins);
 * 2. else the setting that the catalogue's note names ("only with Reward steps"): a setting of the same section
 *    whose label or key words equal or contain the phrase, the lowest `order` first.
 * A guess: the settings list has no owner member. An extra with no owner is drawn always, marked experimental.
 */
export function ownerSetting(s: SchemaSetting, all: SchemaSetting[]): SchemaSetting | null {
  if (s.level !== 'experimental') return null
  const same = all.filter((x) => x.section_order === s.section_order && x.key !== s.key && x.form_keys.length > 0)
  const bySettingKey = new Map(same.map((x) => [x.key, x]))
  const parts = s.key.split('_')
  for (let n = parts.length - 1; n >= 1; n--) {
    const cand = bySettingKey.get(parts.slice(0, n).join('_'))
    if (cand && cand.type === 'bool') return cand
  }
  const m = /only with ([^;]+)/i.exec(s.notes ?? '')
  if (!m) return null
  const phrase = m[1].trim().toLowerCase()
  const words = (x: SchemaSetting) => x.key.replace(/_/g, ' ')
  const exact = same.find((x) => x.label.toLowerCase() === phrase)
  if (exact) return exact
  const hits = same
    .filter((x) => ['bool', 'int', 'float', 'str'].includes(x.type) && (x.label.toLowerCase().includes(phrase) || words(x).includes(phrase)))
    .sort((a, b) => a.order - b.order)
  return hits[0] ?? null
}

/** The sections, sub-groups and items of the settings list, once per schema. */
export function buildLayout(schema: Schema): Layout {
  const settings = [...schema.settings].sort((a, b) => a.section_order - b.section_order || a.order - b.order)
  const claimed = new Set<string>()
  const byControl = new Map<string, Item>()
  const sectionOf = new Map<string, SectionId>()
  const labels = new Map<string, string>()
  const sections: SectionModel[] = SECTION_IDS.map((id, i) => {
    const name = schema.sections.find((s) => s.order === i + 1)?.name ?? id
    return { id, name, order: i + 1, groups: [] }
  })
  for (const s of settings) {
    if (s.label) {
      labels.set(s.key, s.label)
      for (const k of s.form_keys) if (!labels.has(k)) labels.set(k, s.label)
    }
  }
  const summaryItems: Item[] = []
  for (const s of settings) {
    const sec = sections[s.section_order - 1]
    const inSummary = s.section_order === 10
    if ((!sec && !inSummary) || (s.section_order > 8 && !inSummary)) continue
    if (!levelShows(s) || !s.form_keys.length) continue
    const controls = s.form_keys.filter((k) => !claimed.has(k))
    if (!controls.length) continue
    controls.forEach((k) => claimed.add(k))
    const composite: Composite | undefined = s.key === 'lora_targets' ? 'targets' : controls[0] === 'datasets' ? 'datasets' : controls[0] === 'race_configs' ? 'race' : controls[0] === 'merge_loras' ? 'merge' : undefined
    const owner = ownerSetting(s, schema.settings)
    const item: Item = { id: s.key, setting: s, controls, composite, owner: owner?.form_key ?? owner?.form_keys[0], experimental: s.level === 'experimental' }
    if (inSummary) {
      summaryItems.push(item)
      for (const k of controls) byControl.set(k, item)
      continue
    }
    let group = sec.groups.find((g) => g.name === s.subgroup)
    if (!group) {
      group = { id: slug(s.subgroup), name: s.subgroup, items: [] }
      sec.groups.push(group)
    }
    group.items.push(item)
    for (const k of controls) {
      byControl.set(k, item)
      sectionOf.set(k, sec.id)
    }
  }
  return { sections: sections.filter((s) => s.groups.length), byControl, sectionOf, labels, summaryItems }
}

export interface ItemState {
  shown: boolean
  /** Greyed out: every control of the item is disabled. */
  enabled: boolean
  /** The engine's reasons (notes of the controls). */
  notes: string[]
}

/** An item is drawn while one of its controls is visible and, for an experimental extra, its owner is shown and on. */
export function itemState(item: Item, draft: Draft, layout: Layout, depth = 0): ItemState {
  const vis = item.controls.filter((k) => draft.fields[k]?.visible !== false && k in draft.values)
  let shown = vis.length > 0
  if (shown && item.owner && depth < 6) {
    const o = layout.byControl.get(item.owner)
    if (o && o !== item) shown = itemState(o, draft, layout, depth + 1).shown && isOn(draft.values[item.owner])
    else if (!o) shown = isOn(draft.values[item.owner])
  }
  const fields = vis.map((k) => draft.fields[k])
  const enabled = fields.length === 0 ? true : fields.some((f) => f?.enabled !== false)
  const notes = [...new Set(fields.map((f) => f?.note).filter((n): n is string => !!n))]
  return { shown, enabled, notes }
}

export function shownItems(group: Group, draft: Draft, layout: Layout): Item[] {
  return group.items.filter((it) => itemState(it, draft, layout).shown)
}

/** A control's label: the setting's (when the item has one control), else the control's own, else null (show the key). */
export function itemLabel(item: Item, schema: Schema | null): string | null {
  return item.setting.label || schema?.controls?.[item.controls[0]]?.label || null
}

// ---------------------------------------------------------------- the list editors (race rows, Merge LoRAs)

/**
 * Should an editor that keeps local rows take the draft's value now? Yes when the value is not the one it last sent or
 * took, unless a person is typing in it while their own change is still waiting or on its way, or it holds text of its
 * own that was never sent (it is not valid yet).
 */
export function editorShouldTake(value: unknown, last: unknown, focused: boolean, waiting: boolean, unsent = false): boolean {
  if (unsent || sameValue(value, last)) return false
  return !focused || !waiting
}

// ---------------------------------------------------------------- is the summary the draft's?

/** The pair the summary is asked for: the draft's id and rev. */
export const draftKey = (d: { id?: string | null; rev: number } | null | undefined): string => (d ? `${d.id ?? ''}:${d.rev}` : '')

export interface SummaryProgress {
  summary: { id?: string; rev?: number } | null
  /** The draft key of the latest finished request (answered or failed). */
  forKey: string | null
  /** The 300 ms wait before a request is not over. */
  waiting: boolean
  loading: boolean
  /** The latest request failed (text); the 404 of a server with no route is not this. */
  error: string | null
}

/**
 * Why Start and Add to queue must wait, or null when the summary is the draft's: nothing is waiting, being sent or
 * loading, the answer is for this id and rev, and the last request worked.
 */
export function summaryWait(p: SummaryProgress, draft: { id?: string | null; rev: number } | null, busy: boolean): string | null {
  if (!draft) return null
  if (busy) return 'Sending your change...'
  if (p.waiting || p.loading || p.forKey !== draftKey(draft)) return 'Checking the settings...'
  if (p.error) return p.error
  if (!p.summary) return 'Checking the settings...'
  if ((p.summary.id != null && draft.id != null && p.summary.id !== draft.id) || (p.summary.rev != null && p.summary.rev !== draft.rev)) return 'Checking the settings...'
  return null
}

/** Why Start and Add to queue are off while an editor holds text that was never sent ("Fix Race configurations first"), or null. */
export function holdText(unsent: Record<string, string>): string | null {
  const names = Object.values(unsent)
  if (!names.length) return null
  return `Fix ${names.length === 1 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`} first`
}

// ---------------------------------------------------------------- one-line summaries of a closed card

export function followsText(key: string, draft: Draft, layout: Layout): string | null {
  const f = draft.fields[key]
  if (!f?.follows) return null
  const target = layout.labels.get(f.follows) ?? f.follows
  return `follows ${shortLabel(target).replace(/^./, (c) => c.toLowerCase())}`
}

/** "Rank 32, Alpha follows rank, LoRA": up to three of the card's plain settings, the guided ones first. */
export function groupSummary(group: Group, draft: Draft, layout: Layout, schema: Schema | null): string {
  const items = shownItems(group, draft, layout).filter((it) => !it.experimental && !it.composite)
  const rank = (it: Item) => (it.setting.level === 'guided' ? 0 : 1)
  const sorted = [...items].sort((a, b) => rank(a) - rank(b) || a.setting.order - b.setting.order)
  const out: string[] = []
  for (const it of sorted) {
    if (out.length >= 3) break
    const key = it.controls[0]
    const label = shortLabel(itemLabel(it, schema) ?? key)
    const v = draft.values[key]
    const f = draft.fields[key]
    const follows = followsText(key, draft, layout)
    if (follows && f?.yours !== true) {
      out.push(`${label} ${follows}`)
      continue
    }
    if (typeof v === 'boolean') {
      if (v) out.push(label)
      continue
    }
    if (v == null || v === '' || Array.isArray(v)) continue
    const text = f?.options ? shortLabel(optionLabel(f.options, v)) : valueText(v)
    out.push(`${label} ${text.length > 28 ? `${text.slice(0, 27)}...` : text}`)
  }
  if (out.length) return out.join(', ')
  const n = items.length
  return n ? `${n} setting${n === 1 ? '' : 's'}` : ''
}

export function groupYoursCount(group: Group, changed: Set<string>): number {
  return group.items.filter((it) => it.controls.some((k) => changed.has(k))).length
}

// ---------------------------------------------------------------- the summary panel

const LEVEL_ORDER: Record<string, number> = { error: 0, warning: 1, info: 2 }

/** Errors first, then warnings, then notes; the order they came in is kept inside a level; a text is listed once. */
export function sortIssues(list: SummaryIssue[]): SummaryIssue[] {
  const seen = new Set<string>()
  const uniq = list.filter((i) => (seen.has(i.message) ? false : (seen.add(i.message), true)))
  return uniq.map((i, n) => ({ i, n })).sort((a, b) => (LEVEL_ORDER[a.i.level] ?? 3) - (LEVEL_ORDER[b.i.level] ?? 3) || a.n - b.n).map((x) => x.i)
}

export function changedKeys(changes: SummaryChange[] | undefined): Set<string> {
  return new Set((changes ?? []).map((c) => c.key))
}

/** Issues and changes per section for the outline. An issue with no key stays in the summary only. */
export function sectionCounts(draft: Draft | null, changes: SummaryChange[] | undefined, layout: Layout | null, skippedKeys: string[]): Record<string, { changed: number; issues: number }> {
  const out: Record<string, { changed: number; issues: number }> = {}
  if (!layout) return out
  const bump = (sec: string | undefined, what: 'changed' | 'issues') => {
    if (!sec) return
    out[sec] ??= { changed: 0, issues: 0 }
    out[sec][what]++
  }
  for (const c of changes ?? []) bump(layout.sectionOf.get(c.key), 'changed')
  const seen = new Set<string>()
  for (const i of draft?.issues ?? []) {
    const k = i.key ?? i.field
    const sec = k ? layout.sectionOf.get(k) : undefined
    if (sec && !seen.has(i.message)) {
      seen.add(i.message)
      bump(sec, 'issues')
    }
  }
  for (const k of skippedKeys) bump(layout.sectionOf.get(k), 'issues')
  return out
}

// ---------------------------------------------------------------- race configurations: "setting=value, ..." text
// A port of rulztrainer/race.py (_value, _split, parse_overrides, format_overrides), so a row's text means here what it
// means in the classic UI.

function splitTop(text: string): string[] {
  const parts: string[] = []
  let depth = 0
  let cur = ''
  let quote = ''
  for (const ch of text) {
    if (quote) {
      if (ch === quote) quote = ''
    } else if (ch === "'" || ch === '"') quote = ch
    else if (ch === '[') depth++
    else if (ch === ']') depth--
    if (ch === ',' && depth === 0 && !quote) {
      parts.push(cur)
      cur = ''
    } else cur += ch
  }
  if (cur.trim()) parts.push(cur)
  return parts
}

export function parseRaceValue(text: string): unknown {
  const s = text.trim()
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1).trim()
    return inner ? splitTop(inner).map(parseRaceValue) : []
  }
  if (s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === "'" || s[0] === '"')) return s.slice(1, -1)
  const low = s.toLowerCase()
  if (low === 'true' || low === 'yes' || low === 'on') return true
  if (low === 'false' || low === 'no' || low === 'off') return false
  if (/^[+-]?\d+$/.test(s)) return Number(s)
  if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return Number(s)
  return s
}

/** "learning_rate=2e-4, lora_targets=[q, k]" -> {learning_rate: 0.0002, lora_targets: ['q', 'k']}; throws on text that is no setting=value. */
export function parseOverrides(text: string): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const part of splitTop(text || '')) {
    if (!part.trim()) continue
    const at = part.indexOf('=')
    if (at < 0) throw new Error(`'${part.trim()}' is not setting=value`)
    out[part.slice(0, at).trim()] = parseRaceValue(part.slice(at + 1))
  }
  return out
}

function fmtRaceValue(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(fmtRaceValue).join(', ')}]`
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'string' && /[,[\]\s]/.test(v)) return `"${v}"`
  return String(v)
}

export function formatOverrides(o: Record<string, unknown>): string {
  return Object.entries(o).map(([k, v]) => `${k}=${fmtRaceValue(v)}`).join(', ')
}

export function rowOverrides(row: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(row).filter(([k]) => k !== 'name'))
}

export interface RaceDraftRow {
  name: string
  text: string
}

export function raceRowsFromValue(value: unknown): RaceDraftRow[] {
  return (Array.isArray(value) ? value : []).map((r) => {
    const row = (r && typeof r === 'object' ? r : {}) as Record<string, unknown>
    return { name: String(row.name ?? ''), text: formatOverrides(rowOverrides(row)) }
  })
}

export interface RaceParsed {
  value: Record<string, unknown>[]
  /** Per row: the reading error, '' when it reads. */
  errors: string[]
  /** Per row: settings a race shares, which a configuration cannot change ('' when none). */
  shared: string[]
}

/** The rows' text as the draft's list. `allowed` is the settings a configuration may change (train/options race.groups). */
export function raceValueFromRows(rows: RaceDraftRow[], allowed: Set<string> | null): RaceParsed {
  const errors: string[] = []
  const shared: string[] = []
  const value = rows.map((r, i) => {
    let over: Record<string, unknown> = {}
    try {
      over = parseOverrides(r.text)
      errors.push('')
    } catch (e) {
      errors.push(`Cannot read this: ${(e as Error).message}`)
    }
    shared.push(allowed ? Object.keys(over).filter((k) => !allowed.has(k)).join(', ') : '')
    return { name: r.name.trim() || `c${i + 1}`, ...over }
  })
  return { value, errors, shared }
}

// ---------------------------------------------------------------- datasets and merge rows

export function normPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
}

/** Tick a dataset: a new row with the draft's own picture sizes (else 1 MP) and one repeat. */
export function tickDataset(rows: unknown, path: string, defaultSizes: unknown): Record<string, unknown>[] {
  const list = Array.isArray(rows) ? (rows as Record<string, unknown>[]) : []
  if (list.some((r) => normPath(String(r.path ?? '')) === normPath(path))) return list
  const sizes = Array.isArray(defaultSizes) && defaultSizes.length ? (defaultSizes as number[]) : [1.0]
  return [...list, { path, resolutions: sizes, repeats: 1 }]
}

export function untickDataset(rows: unknown, path: string): Record<string, unknown>[] {
  const list = Array.isArray(rows) ? (rows as Record<string, unknown>[]) : []
  return list.filter((r) => normPath(String(r.path ?? '')) !== normPath(path))
}

/** Change one member of a row; an emptied optional member leaves the row (the picker reads a missing one as empty). */
export function setRowMember(rows: unknown, path: string, member: string, value: unknown): Record<string, unknown>[] {
  const list = Array.isArray(rows) ? (rows as Record<string, unknown>[]) : []
  return list.map((r) => {
    if (normPath(String(r.path ?? '')) !== normPath(path)) return r
    const next = { ...r }
    if (value == null || value === '') delete next[member]
    else next[member] = value
    return next
  })
}

export function moveRow<T>(list: T[], from: number, step: number): T[] {
  const to = from + step
  if (from < 0 || from >= list.length || to < 0 || to >= list.length) return list
  const out = [...list]
  ;[out[from], out[to]] = [out[to], out[from]]
  return out
}

export const DEFAULT_EXPERTS: OptionPair[] = [['both', 'Both experts'], ['high', 'High-noise expert'], ['low', 'Low-noise expert']]

/** train/options `merge_experts` as pairs: a list of names, a list of [name, label] or an object name -> label. */
export function expertOptions(v: unknown): OptionPair[] {
  if (Array.isArray(v) && v.length) return v.map((e) => (Array.isArray(e) ? ([e[0], String(e[1] ?? e[0])] as OptionPair) : ([e, String(e)] as OptionPair)))
  if (v && typeof v === 'object' && !Array.isArray(v)) return Object.entries(v).map(([k, l]) => [k, String(l)] as OptionPair)
  return DEFAULT_EXPERTS
}

/** The expert column is for the two-expert Wan 2.2 models only. */
export function hasExperts(modelPreset: unknown): boolean {
  return typeof modelPreset === 'string' && /A14B/i.test(modelPreset)
}

/** A GPU's label: "RTX 5090 (32 GB)". */
export function gpuLabel(g: { id: string; name: string; vram_gb?: number }): string {
  return g.vram_gb ? `${g.name} (${Math.round(g.vram_gb)} GB)` : g.name
}

/** The ids in a comma list ("cuda:0,cuda:1") with one ticked or unticked; the order a person ticked in is kept. */
export function toggleDevice(list: string, id: string, on: boolean): string {
  const ids = list.split(',').map((s) => s.trim()).filter(Boolean)
  const next = on ? (ids.includes(id) ? ids : [...ids, id]) : ids.filter((x) => x !== id)
  return next.join(',')
}
