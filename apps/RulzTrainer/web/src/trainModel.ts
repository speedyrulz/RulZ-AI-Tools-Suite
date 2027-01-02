// The Train page's pure parts: the settings list turned into sections, sub-groups and items; what a level shows;
// how a setting maps to the draft's controls; one-line card summaries; and small helpers the controls share.
// No React and no network here, so every rule has a vitest test beside it (trainModel.test.ts).
import type { ControlKind, ControlSpec, Draft, OptionPair, RaceSettingSpec, Schema, SchemaSetting, SummaryChange, SummaryIssue, TrainOptions } from './trainTypes'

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

/** What a number box takes: a whole number or any, and its lowest value (`above`: more than it). */
export interface NumberRule {
  integer?: boolean
  min?: number
  above?: number
}

/** The lowest values the settings' own checks name where the control carries no `min`. */
const LOWEST: Record<string, NumberRule> = { steps: { min: 0 }, batch_size: { min: 1 }, gradient_accumulation: { min: 1 }, learning_rate: { min: 0 }, lora_alpha: { above: 0 }, timestep_shift: { above: 0 } }

export function numberRule(key: string, setting: SchemaSetting | undefined, spec: ControlSpec | undefined): NumberRule {
  return { integer: setting?.type === 'int', ...LOWEST[key], ...(spec?.min != null ? { min: spec.min } : {}) }
}

/** Why a number is not one the box takes, or null. */
export function numberWhy(n: number, rule: NumberRule): string | null {
  if (rule.integer && !Number.isInteger(n)) return 'Only whole numbers here.'
  if (rule.min != null && n < rule.min) return `It must be ${rule.min} or more.`
  if (rule.above != null && n <= rule.above) return `It must be more than ${rule.above}.`
  return null
}

/**
 * A number box's text as the value to send, or why it is not one. One comma counts as the decimal point; in a box for
 * whole numbers it is refused ("2,000" may be two thousand or two).
 */
export function readNumber(text: string, rule: NumberRule = {}): { value: number | null } | { why: string } {
  const comma = /^\s*[+-]?\d*,\d*([eE][+-]?\d+)?\s*$/.test(text)
  if (comma && rule.integer) return { why: 'Only whole numbers here, without a comma.' }
  const value = parseNumberText(comma ? text.replace(',', '.') : text)
  if (value === 'bad') return { why: 'That is not a number.' }
  const why = value == null ? null : numberWhy(value, rule)
  return why ? { why } : { value }
}

/** What an emptied number box stands for: the setting's own default, which the run then uses; null when it has none. */
export function emptyUses(key: string, schema: Schema | null): number | null {
  const d = schema?.settings.find((s) => s.form_key === key)?.default
  return typeof d === 'number' ? d : null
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
  if (Array.isArray(v)) {
    // a short list of plain values reads as its values ("0.25, 0.5, 1"); an empty one as "none"; rows are counted
    if (v.length === 0) return 'none'
    if (v.length <= 4 && v.every((x) => typeof x === 'number' || typeof x === 'string')) return v.map((x) => valueText(x)).join(', ')
    return `${v.length} item${v.length === 1 ? '' : 's'}`
  }
  return JSON.stringify(v)
}

// ---------------------------------------------------------------- control kinds

/** The kind of a control: the settings list's `controls` describe every control of the form. */
export function controlKind(key: string, schema: Schema | null): ControlKind {
  return schema?.controls?.[key]?.kind ?? 'text'
}

/** A control's label: the draft's own (`fields[key].label`, where it differs from the schema's now) first, then the schema's. */
export function controlLabel(key: string, draft: Draft, schema: Schema | null): string | undefined {
  return draft.fields[key]?.label || schema?.controls?.[key]?.label || undefined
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
  /** The steps-or-epochs control of an "every N" setting (EVERY_UNIT), drawn beside its box, not as a setting of its own. */
  unit?: string
}

/**
 * The "every N" settings and the setting that says what each counts (config.EVERY_KEYS): since 4.149.0 each has its own
 * steps-or-epochs choice, drawn inside the interval's tile.
 */
export const EVERY_UNIT: Record<string, string> = {
  save_every: 'save_every_unit',
  save_state_every: 'save_state_every_unit',
  sample_every: 'sample_every_unit',
  probe_every: 'probe_every_unit',
  training_maps_every: 'training_maps_every_unit',
  region_sweep_every: 'region_sweep_every_unit',
}
const UNIT_OF_SETTING = new Map(Object.entries(EVERY_UNIT).map(([every, unit]) => [unit, every]))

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
    // a steps-or-epochs choice joins its interval's tile (when that is drawn: else it is a setting of its own)
    const interval = UNIT_OF_SETTING.get(s.key)
    const host = interval != null && controls.length === 1 ? byControl.get(interval) : undefined
    if (host && host.controls.length === 1 && host.controls[0] === interval && !host.unit) {
      // (a control of the tile like any other for the counts, resets, jumps and changed lists; ItemView draws it as the toggle)
      host.unit = controls[0]
      host.controls.push(controls[0])
      claimed.add(controls[0])
      byControl.set(controls[0], host)
      const at = sectionOf.get(interval)
      if (at) sectionOf.set(controls[0], at)
      continue
    }
    controls.forEach((k) => claimed.add(k))
    const composite: Composite | undefined = s.key === 'lora_targets' ? 'targets' : controls[0] === 'datasets' ? 'datasets' : controls[0] === 'race_configs' ? 'race' : controls[0] === 'merge_loras' ? 'merge' : undefined
    const owner = ownerSetting(s, schema.settings)
    // a control that several settings write is named by its namesake: the Datasets picker by `datasets` ("Datasets"), not by
    // `dataset_dir` ("Dataset folder: the folder of pictures when only one dataset is used"), which only comes first
    const face = settings.find((t) => t !== s && t.key === controls[0] && t.form_keys.includes(controls[0]) && t.section_order === s.section_order && t.subgroup === s.subgroup && t.level === s.level) ?? s
    const item: Item = { id: s.key, setting: face, controls, composite, owner: owner?.form_key ?? owner?.form_keys[0], experimental: s.level === 'experimental' }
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

/**
 * A setting's label: the draft's own for its first control (a label that follows the model), else the settings list's,
 * else the control's own, else null (show the key).
 */
export function itemLabel(item: Item, schema: Schema | null, draft?: Draft | null): string | null {
  return (draft?.fields[item.controls[0]]?.label) || item.setting.label || schema?.controls?.[item.controls[0]]?.label || null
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
  return itemsSummary(shownItems(group, draft, layout), draft, layout, schema)
}

/**
 * A whole-number setting small enough to step through with a button: the settings list says `int`, the app's own value
 * is a whole number from 1 to 12, and the control steps by 1 (or does not say). Steps and Rank keep their plain box,
 * and so does a setting whose own value is 0: there 0 means "off" and what is typed is a count of steps or pictures.
 */
export function isStepper(setting: SchemaSetting | undefined, spec: ControlSpec | undefined): boolean {
  if (!setting || setting.type !== 'int' || spec?.kind !== 'number') return false
  if (spec.step != null && spec.step !== 1) return false
  const d = setting.default
  return typeof d === 'number' && Number.isInteger(d) && d >= 1 && d <= 12
}

/** Settings without a `min` whose text does not say it, where 0 is a value of its own (a feather of 0 is hard edges). */
const ZERO_IS_A_VALUE = new Set(['region_feather_cells'])

/**
 * The lowest value the stepper's buttons go to: the control's `min`, else 1, unless the setting's own words give 0 a
 * meaning ("0 = all", "0 is off"). A batch size of 0 means nothing; the box can still be typed in.
 */
export function stepFloor(setting: SchemaSetting | undefined, spec: ControlSpec | undefined): number {
  if (spec?.min != null) return spec.min
  if (setting && ZERO_IS_A_VALUE.has(setting.key)) return 0
  return /(^|[^\d.,])0([^\d.,]|$)/.test(`${setting?.label ?? ''} ${setting?.hint ?? ''}`) ? 0 : 1
}

/** One step down or up from `value` (an empty box starts from the lowest), kept from `floor` to the control's `max`. */
export function stepValue(value: unknown, dir: 1 | -1, spec: ControlSpec | undefined, floor: number = spec?.min ?? 0): number {
  const min = floor
  const max = spec?.max ?? Number.POSITIVE_INFINITY
  const from = typeof value === 'number' && Number.isFinite(value) ? Math.round(value) : min - (dir === 1 ? 1 : 0)
  return Math.min(max, Math.max(min, from + dir))
}

/** The same for any shown settings (a folding block's line): experimental ones count only when asked for. */
export function itemsSummary(shown: Item[], draft: Draft, layout: Layout, schema: Schema | null, withExperimental = false): string {
  const items = shown.filter((it) => (withExperimental || !it.experimental) && !it.composite)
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

/** Issues and changes per section for the section strip. An issue with no key stays in the summary only. */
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

// ---------------------------------------------------------------- race configurations: a name and setting / value pairs
// The server serves and takes race rows as parsed rows ({name, <setting>: value}). The editor draws each pair with its
// setting's own control (schema `controls.race_configs.rows_of.settings`). A pair it cannot draw (a key it does not know,
// a value its control cannot hold) is shown as text and sent back exactly as it came.

export type PairKind = 'number' | 'switch' | 'select' | 'text' | 'numbers' | 'names'

export interface PairSpec {
  key: string
  kind: PairKind
  label: string
  /** select and names: the choices. */
  choices: OptionPair[]
  /** number: what its box takes, as the setting's own box does. */
  rule?: NumberRule
}

function pairSpec(key: string, m: RaceSettingSpec, ctl: ControlSpec | undefined, options: OptionPair[] | undefined, setting: SchemaSetting | undefined): PairSpec | null {
  const choices = options ?? []
  if ('control' in m) {
    const label = ctl?.label ?? key
    switch (ctl?.kind) {
      case 'number': return { key, kind: 'number', label, choices: [], rule: numberRule(key, setting, ctl) }
      case 'switch':
      case 'checkbox': return { key, kind: 'switch', label, choices: [] }
      case 'select':
      case 'radio': return { key, kind: ctl.multiple ? 'names' : 'select', label, choices }
      case 'text':
      case 'textarea':
      case 'file':
      case 'folder': return { key, kind: 'text', label, choices: [] }
      default: return null
    }
  }
  const label = m.label ?? key
  if (m.type === 'names') return { key, kind: 'names', label, choices: (m.choices ?? []).map((c) => [c, c] as OptionPair) }
  return { key, kind: m.type, label, choices: [] }
}

/** The settings a race configuration may change, each with the control that draws it. */
export function raceSpecs(schema: Schema | null, draft: Draft): Map<string, PairSpec> {
  const out = new Map<string, PairSpec>()
  const members = schema?.controls?.race_configs?.rows_of?.settings ?? {}
  for (const [key, m] of Object.entries(members)) {
    const s = pairSpec(key, m, schema?.controls?.[key], draft.fields[key]?.options, schema?.settings.find((x) => x.form_key === key))
    if (s) out.set(key, s)
  }
  return out
}

/** The settings the "Add a setting" choice offers: the ones with something to choose from, in the groups of train/options. */
export function raceOffer(specs: Map<string, PairSpec>, groups: TrainOptions['race'] | undefined): { name: string; keys: string[] }[] {
  const usable = (k: string) => {
    const s = specs.get(k)
    return !!s && ((s.kind !== 'select' && s.kind !== 'names') || s.choices.length > 0)
  }
  const out: { name: string; keys: string[] }[] = []
  const seen = new Set<string>()
  for (const g of groups?.groups ?? []) {
    const keys = g.keys.filter((k) => usable(k) && !seen.has(k))
    keys.forEach((k) => seen.add(k))
    if (keys.length) out.push({ name: g.name, keys })
  }
  const rest = [...specs.keys()].filter((k) => usable(k) && !seen.has(k))
  if (rest.length) out.push({ name: out.length ? 'Other' : 'Settings', keys: rest })
  return out
}

export interface RacePair {
  key: string
  /** The value of a switch, a select or a names choice; the whole value of a pair the editor cannot draw. */
  value: unknown
  /** The text of a number, numbers or text box (and the read-only text of a pair the editor cannot draw). */
  text: string
  /** The editor cannot draw this pair: it is shown as text and sent back as it came. */
  odd: boolean
}

export interface RaceRowModel {
  name: string
  pairs: RacePair[]
}

/** How a pair's value reads as text when the editor cannot draw it. */
export function oddText(v: unknown): string {
  if (typeof v === 'string') return v
  try {
    return JSON.stringify(v) ?? String(v)
  } catch {
    return String(v)
  }
}

/** One setting and its value as a pair: drawn when the setting's control can hold the value, else kept as it came. */
export function pairFromValue(spec: PairSpec | undefined, key: string, v: unknown): RacePair {
  const odd: RacePair = { key, value: v, text: oddText(v), odd: true }
  if (!spec) return odd
  switch (spec.kind) {
    case 'number': return typeof v === 'number' && Number.isFinite(v) ? { key, value: v, text: numText(v), odd: false } : odd
    case 'switch': return typeof v === 'boolean' ? { key, value: v, text: '', odd: false } : odd
    case 'select': return spec.choices.some((c) => sameValue(c[0], v)) ? { key, value: v, text: '', odd: false } : odd
    case 'text': return typeof v === 'string' ? { key, value: v, text: v, odd: false } : odd
    case 'numbers': return Array.isArray(v) && v.every((x) => typeof x === 'number' && Number.isFinite(x)) ? { key, value: v, text: v.join(', '), odd: false } : odd
    case 'names': return Array.isArray(v) && v.every((x) => typeof x === 'string' && (!spec.choices.length || spec.choices.some((c) => c[0] === x))) ? { key, value: v, text: '', odd: false } : odd
  }
}

/** A pair for a setting the person just added: the draft's own value for it when the control can hold it, else a plain start. */
export function newPair(spec: PairSpec, current: unknown): RacePair {
  const p = pairFromValue(spec, spec.key, current)
  if (!p.odd) return p
  switch (spec.kind) {
    case 'number': return { key: spec.key, value: 0, text: (spec.rule?.min ?? 0) > 0 ? '' : '0', odd: false }  // (empty: 0 is under its lowest)
    case 'switch': return { key: spec.key, value: false, text: '', odd: false }
    case 'select': return { key: spec.key, value: spec.choices[0]?.[0] ?? '', text: '', odd: false }
    case 'names': return { key: spec.key, value: [], text: '', odd: false }
    default: return { key: spec.key, value: spec.kind === 'numbers' ? [] : '', text: '', odd: false }
  }
}

export type PairValue = { ok: true; value: unknown } | { ok: false; error: string }

/** What a pair sends: its typed value, or why its text cannot be read yet. */
export function pairValue(spec: PairSpec | undefined, p: RacePair): PairValue {
  if (p.odd || !spec) return { ok: true, value: p.value }
  switch (spec.kind) {
    case 'number': {
      // (the value the pair came with is taken as it is: the app's own can sit under the lowest, "0 = off")
      if (typeof p.value === 'number' && p.text === numText(p.value)) return { ok: true, value: p.value }
      const r = readNumber(p.text, spec.rule)
      if ('why' in r) return { ok: false, error: r.why }
      return r.value == null ? { ok: false, error: 'Needs a number.' } : { ok: true, value: r.value }
    }
    case 'numbers': {
      const parts = p.text.split(/[\s,]+/).filter(Boolean)
      const out: number[] = []
      for (const t of parts) {
        const n = parseNumberText(t)
        if (n === 'bad' || n == null) return { ok: false, error: 'Numbers separated by commas.' }
        out.push(n)
      }
      return { ok: true, value: out }
    }
    case 'text': return { ok: true, value: p.text }
    default: return { ok: true, value: p.value }
  }
}

/** The rows of the draft's `race_configs` as the editor holds them. */
export function raceRowsFromValue(value: unknown, specs: Map<string, PairSpec>): RaceRowModel[] {
  return (Array.isArray(value) ? value : []).map((r) => {
    const row = (r && typeof r === 'object' ? r : {}) as Record<string, unknown>
    return {
      name: String(row.name ?? ''),
      pairs: Object.entries(row).filter(([k]) => k !== 'name').map(([k, v]) => pairFromValue(specs.get(k), k, v))
    }
  })
}

export interface RaceParsed {
  value: Record<string, unknown>[]
  /** Per row: what cannot be read yet, '' when the row reads. */
  errors: string[]
}

/** The rows as the draft's list. An empty name is the position's (`c1`, `c2`, ...), as the server names it. */
export function raceValueFromRows(rows: RaceRowModel[], specs: Map<string, PairSpec>): RaceParsed {
  const errors: string[] = []
  const value = rows.map((r, i) => {
    const row: Record<string, unknown> = { name: r.name.trim() || `c${i + 1}` }
    let error = ''
    for (const p of r.pairs) {
      const spec = specs.get(p.key)
      const v = pairValue(spec, p)
      if (v.ok) row[p.key] = v.value
      else error ||= `${spec?.label ?? p.key}: ${v.error}`
    }
    errors.push(error)
    return row
  })
  return { value, errors }
}

// ---------------------------------------------------------------- datasets and merge rows

export function normPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
}

/** A path as the reference list compares it: slashes, no doubled or trailing ones, no "." parts, no case. */
function refKey(p: string): string {
  return p.trim().replace(/\\/g, '/').replace(/\/+/g, '/').replace(/^\.\//, '').replace(/\/\.(?=\/|$)/g, '').replace(/(.)\/$/, '$1').toLowerCase()
}

/**
 * The text of a reference box with `path` added on its own line (the classic page's add_ref_path): unchanged when the path is
 * empty or a line of the text already names it; the blank lines at the end go before the new line is added.
 */
export function addRefPath(text: string, path: string): string {
  const p = path.trim()
  if (!p) return text
  const lines = (text || '').split(/\r\n|\r|\n/)
  if (lines.some((l) => l.trim() !== '' && refKey(l) === refKey(p))) return text
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop()
  lines.push(p)
  return lines.join('\n')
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

/** The Expert choices: train/options `merge_experts` ([{value, label}]), else the editor's own (`rows_of.expert.option_pairs`). */
export function expertOptions(list: TrainOptions['merge_experts'] | undefined, rowPairs?: [string, string][]): OptionPair[] {
  if (list?.length) return list.map((e) => [e.value, e.label] as OptionPair)
  if (rowPairs?.length) return rowPairs.map(([v, l]) => [v, l] as OptionPair)
  return DEFAULT_EXPERTS
}

/** A GPU's label: the choice the Train tab's picker shows (the id itself); a name and memory when the server ever sends them. */
export function gpuLabel(g: { id: string; label?: string; name?: string | null; vram_gb?: number | null }): string {
  const base = g.name || g.label || g.id
  return g.name && g.vram_gb ? `${base} (${Math.round(g.vram_gb)} GB)` : base
}

/** The ids in a comma list ("cuda:0,cuda:1") with one ticked or unticked; the order a person ticked in is kept. */
export function toggleDevice(list: string, id: string, on: boolean): string {
  const ids = list.split(',').map((s) => s.trim()).filter(Boolean)
  const next = on ? (ids.includes(id) ? ids : [...ids, id]) : ids.filter((x) => x !== id)
  return next.join(',')
}
