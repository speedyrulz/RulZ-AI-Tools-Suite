// Test LoRAs on the Compare page (phase 4, release 4c), as plain functions (tested): the panel's state and its defaults,
// the draft sent to the check and to Start, seeds and strengths parsing, the debounced check, the start key of one Start
// press, the answers of Start, and everything the results page works out from a test's answer (rows, columns, colours,
// best strength, winner, the instance's contact line, Pick and the blind column chooser). docs/new-ui-contract.md,
// "Phase 4, release 4c: Test LoRAs". Paths, tokens and config bodies never reach this code: the server sends labels and
// opaque keys only.
import { ApiError } from './api'
import type { Entry } from './compareModel'
import { TEST_ID_RE } from './testRoute'

export { PC, TEST_ID_RE, parseTestPath, testHref, whereLabel } from './testRoute'

// ---------- the server's answers ----------

export type Kind = 'face' | 'body' | 'both'
export const KINDS: Kind[] = ['face', 'body', 'both']

export interface TargetRow { id: string; label: string }
export interface OptFile { key: string; label: string; name: string; step: number | null; size: number | null; unavailable: string | null }
export interface OptRun { id: string; run_id: string | null; label: string; ok: boolean; reason: string | null; job?: string; files: OptFile[]; default: string | null }
export interface OptOther { key: string; label: string; run_id: string | null; reason: string | null; files: OptFile[] | null; job?: string; running?: boolean }
export interface Preset { key: string; label: string; kind: string; text: string }
export interface GpuRow { id: string; label: string; busy: string | null }
export interface TestOptions {
  target: string
  targets: TargetRow[]
  runs: OptRun[]
  others: OptOther[]
  presets: Preset[]
  trigger_found: boolean
  defaults: { name: string; seeds: number[]; strengths: number[]; devices: string[] }
  gpus: GpuRow[]
  live: string | null
  contact: { ok: boolean; error: string | null } | null
  on_instance: boolean
  /** The LoRAs of Google Drive (docs/drive-to-rentals-contract.md, section 14). */
  drive?: DriveOptions
}

/** A LoRA of Google Drive that can be tested on an instance; `ok` false: it cannot be picked and `reason` says why. */
export interface DriveLora { key: string; label: string; name: string; job: string | null; size: number; at: number | null; ok: boolean; reason: string | null; note: string | null }
/** For This PC `loras` is empty and `note` says where they are tested. `error`: none of them can be picked now. */
export interface DriveOptions { loras: DriveLora[]; error: string | null; note: string | null }

export type DriveStartState = 'fetching' | 'starting' | 'started' | 'unknown' | 'failed' | 'cancelled'
/** A start that first has the instance fetch LoRAs from Google Drive (GET /tests/starts/{id}). */
export interface DriveStartJob {
  id: string
  state: DriveStartState
  cancelling: boolean
  can_cancel: boolean
  instance: string
  name: string
  pictures: number
  created: number
  bytes: number
  size: number
  frac: number | null
  file: string
  file_number: number
  files: number
  note: string | null
  error: string | null
  message: string | null
  test_id: string | null
  url: string | null
}

export interface CheckPick { key: string; label: string; reason: string | null; note?: string | null }
export interface CheckDriver {
  contestant: string
  label: string
  model: string | null
  render: { width: number | null; height: number | null; steps: number | null; cfg: number | null } | null
  references: { face: number; body: number } | null
  note: string
}
export interface CheckAnswer {
  ok: boolean
  target: string
  pictures: number
  estimate: string
  refusal: string | null
  picks: CheckPick[]
  driver: CheckDriver | null
  devices: string[]
  live: string | null
}

/** `start`: the job of a test with a LoRA of Google Drive (a 202); `test_id` and `url` are null until it has started. */
export interface StartAnswer { started: boolean | null; test_id: string; where: string; message: string; url: string; repeat: boolean; start?: DriveStartJob | null }

export interface ListedTest { id: string; where: string; instance: string | number | null; name: string; state: string; state_text: string; created: string | null; url: string }

export interface ViewContestant { id: string; label: string; kind: 'file' | 'soup'; of?: string[]; run_id: string | null; source?: 'drive' }
export interface ViewPrompt { index: number; text: string; kind: string }
/** One "Also load" file of a test's results: how much of it the model took. */
export interface Companion { name: string; strength: number; matched?: number | null; missed?: number | null; unread?: number | null; warning?: string | null }
export const COMPANION_NOTE = 'These are on in every picture, strength 0 (no tested LoRA) included. The scores include their effect, so they do not compare with the run\'s probes.'
/** "detail.safetensors at strength 0.60: 120 of 124 layers matched." (the classic page's line) */
export function companionLine(c: Companion): string {
  const head = `${c.name} at strength ${c.strength.toFixed(2)}`
  if (c.matched == null || c.missed == null) return `${head}: how much matched was not recorded.`
  return `${head}: ${c.matched} of ${c.matched + c.missed} layers matched.`
}

export interface ViewResults {
  complete: boolean
  scale: 'run' | 'references' | null
  scale_note: string | null
  best_strength: Record<string, number | null>
  winner: { contestant: string; strength: number; combined: number | null; label: string } | null
  /** The extra measures (framing, clarity, copies) and the advice they give; null or absent for a test of an older Trainer. */
  measures?: Measures | null
  suggested?: Suggested | null
  companions?: Companion[]
  render: { width?: number | null; height?: number | null; steps?: number | null; cfg?: number | null; seconds?: number | null; gpus?: unknown } | null
}
export interface MeasureState { ok: boolean; note: string | null; limit?: number | null; baseline?: number | null }
export interface Measures { clarity: MeasureState; framing: MeasureState; copy: MeasureState }
export interface Suggested { contestant: string | null; strength: number | null; label?: string | null; why: string; not_checked: string[] }
export interface Framing { kept: number; counted: number; base_miss: number }
export interface GridColumn {
  contestant: string; label: string; kind: string; strength: number
  face: number | null; body: number | null; gold: number | null; combined: number | null
  n: number; winner: boolean; best: boolean
  clarity?: number | null; soft?: boolean | null; framing?: Framing | null; copy?: number | null; copied?: number | null; copy_limit?: number | null
}
export interface GridCell {
  face: number | null; body: number | null; gold: number | null; combined: number | null; img: string
  clarity?: number | null; frame?: string | null; kept?: boolean | null; copy?: number | null; copy_of?: string | null
}
export interface GridRow { prompt_index: number; prompt: string; kind: string; seed: number | null; cells: (GridCell | null)[] }
export interface Contact {
  state: 'waiting' | 'checking' | 'ok' | 'no_answer'
  last_answer: number | null
  last_try: number | null
  error: string | null
  retry_in: number | null
  pull_error: string | null
  /** "The instance does not have this test yet; its start may still be on its way." / "The instance does not have this test any more." */
  note?: string | null
}
export interface TestView {
  id: string
  where: string
  instance: string | number | null
  url: string
  name: string
  created: string | null
  state: string
  state_text: string
  active: boolean
  done: number
  total: number
  eta_text: string
  current: string | null
  error: string | null
  reason: string | null
  can_stop: boolean
  unconfirmed?: boolean
  /** Warnings the test runs with (a partial "Also load" match). */
  notes?: string[]
  pulled?: boolean
  contact?: Contact | null
  spec: { contestants: ViewContestant[]; prompts: ViewPrompt[]; seeds: number[]; strengths: number[]; devices: string[]; pictures: number; companions?: Companion[] }
  results: ViewResults | null
  grid: { columns: GridColumn[]; rows: GridRow[] }
  exports: { grid: string[]; scores: boolean; report: boolean }
}

export interface PickInfo {
  /** Null for a LoRA of Google Drive that no run made. */
  run_id: string | null
  source?: 'drive'
  file: string
  label: string
  step: number | null
  strength: number | null
  where: string
  local: boolean
  instance: string | number | null
  job: string
  fetched: { download: string; comfyui: string } | null
}

export interface DownloadState {
  id: string
  state: 'running' | 'done' | 'failed'
  instance: string
  job: string
  file: string
  bytes: number
  size: number | null
  frac: number | null
  error: string | null
  fetched: { download: string; comfyui: string } | null
}

// ---------- numbers: seeds and strengths, as the classic form reads them ----------

/** "1, 2 3;4" -> [1, 2, 3, 4] (commas, semicolons and spaces); a word that is no number names the problem as the classic does. */
export function parseNumbers(text: string, what: string, whole: boolean): { values: number[]; error: string | null } {
  const values: number[] = []
  for (const part of String(text ?? '').trim().split(/[,\s;]+/).filter(Boolean)) {
    const n = whole ? (/^[+-]?\d+$/.test(part) ? Number(part) : NaN) : /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(part) ? Number(part) : NaN
    if (!Number.isFinite(n)) return { values, error: `${what}: '${part}' is not ${whole ? 'a whole number' : 'a number'}` }
    values.push(n)
  }
  return { values, error: null }
}

export const numbersText = (v: number[]): string => v.join(', ')

/** 1 -> "1.0", 0.8 -> "0.8", 1.25 -> "1.25". */
export function strengthText(s: number): string {
  const t = String(Number(s.toFixed(2)))
  return t.includes('.') ? t : `${t}.0`
}

/** A score as the classic table shows it: one decimal, "-" when there is none. */
export const scoreText = (v: number | null | undefined): string => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(1) : '-')

// ---------- the panel's state ----------

export interface PickRow { uid: number; group: string; key: string }
export interface Group { id: string; label: string; slot: number | null; ok: boolean; reason: string | null; files: OptFile[]; extra: boolean; job?: string; loading?: boolean }
export interface PromptRow { uid: number; text: string; kind: Kind }
/** An "Also load" row: another LoRA on at a fixed strength in every picture. The strength is the box's text. */
export interface CompanionRow { uid: number; path: string; strength: string }
export const MAX_COMPANIONS = 4
export interface PanelState {
  target: string
  name: string
  seeds: string
  strengths: string
  rows: PickRow[]
  extras: Group[]
  prompts: PromptRow[]
  /** The rows (by `uid`) each soup mixes. Row uids stay put when rows come and go; the draft turns them into indexes. */
  soups: number[][]
  /** The rows (by `uid`) ticked for the next soup. */
  ticks: number[]
  devices: string[]
  /** "Also render without the LoRA": one column of the base model alone, to compare against. */
  base: boolean
  companions: CompanionRow[]
  uid: number
}

const usable = (f: OptFile): boolean => !f.unavailable

export const DRIVE_GROUP = 'drive'
export const isDriveKey = (key: string): boolean => key.startsWith('drive:')
export const hasDrivePick = (d: Pick<Draft, 'picks'>): boolean => d.picks.some((p) => isDriveKey(p.key))

/** Why a LoRA of Google Drive cannot be picked now (null: it can). */
export const driveReason = (l: DriveLora, o: DriveOptions): string | null => (l.ok && !o.error ? null : l.reason ?? o.error ?? 'It cannot be tested.')

/** The LoRAs of Google Drive as one group of the picker (null when the answer lists none). */
export function driveGroup(o: TestOptions): Group | null {
  const d = o.drive
  if (!d || !d.loras.length) return null
  const files: OptFile[] = d.loras.map((l) => ({ key: l.key, label: l.label, name: l.name, step: null, size: l.size, unavailable: driveReason(l, d) }))
  return { id: DRIVE_GROUP, label: 'Google Drive', slot: null, ok: true, reason: null, files, extra: false }
}

/** The words of a Google Drive LoRA in the select: label and size, the day it was added when two share a label. The reason
 *  it cannot be picked is a sentence and stands in the list below the select. */
export function driveOptionText(l: DriveLora, o: DriveOptions): string {
  const twin = o.loras.filter((x) => x.label === l.label).length > 1
  const added = twin && l.at ? `, added ${whenText(new Date(l.at * 1000).toISOString())}` : ''
  return `${l.label}, ${bytesText(l.size)}${added}${driveReason(l, o) ? ' (cannot be tested)' : ''}`
}

/** The groups the panel shows: one per Compare run (with its slot), then the files added from other runs, then Google Drive. */
export function groupsOf(o: TestOptions, s: PanelState, slots: Record<string, number>): Group[] {
  const runs: Group[] = o.runs.map((r) => ({ id: r.id, label: r.label, slot: slots[r.id] ?? null, ok: r.ok, reason: r.reason, files: r.files, extra: false, job: r.job }))
  const drive = driveGroup(o)
  return [...runs, ...s.extras, ...(drive ? [drive] : [])]
}

function defaultRows(o: TestOptions, uid: number): { rows: PickRow[]; uid: number } {
  const rows: PickRow[] = []
  for (const r of o.runs) {
    if (!r.ok) continue
    const file = r.files.find((f) => f.key === r.default && usable(f)) ?? r.files.find(usable)
    if (file) rows.push({ uid: uid++, group: r.id, key: file.key })
  }
  return { rows, uid }
}

/** The prompts a new test starts with: the first face preset and the first body preset. */
export function defaultPrompts(o: TestOptions, uid: number): { prompts: PromptRow[]; uid: number } {
  const prompts: PromptRow[] = []
  for (const kind of ['face', 'body'] as const) {
    const p = o.presets.find((x) => x.kind === kind)
    if (p) prompts.push({ uid: uid++, text: p.text, kind })
  }
  return { prompts, uid }
}

/** The state of a freshly loaded target: every available Compare run with its default file, the face and body presets, the server's defaults, the first free GPU. */
export function initialState(o: TestOptions): PanelState {
  const a = defaultRows(o, 1)
  const b = defaultPrompts(o, a.uid)
  return {
    target: o.target, name: o.defaults.name, seeds: numbersText(o.defaults.seeds), strengths: numbersText(o.defaults.strengths),
    rows: a.rows, extras: [], prompts: b.prompts, soups: [], ticks: [], devices: [...o.defaults.devices], base: true, companions: [], uid: b.uid
  }
}

/** A form kept from an earlier opening of the panel, made to fit the options just read: picks whose file is gone are dropped (with the soups and ticks that named them), and picked GPUs that are busy now are unticked. */
export function restoreState(saved: PanelState, o: TestOptions): PanelState {
  // an extra group whose files were still being asked for when the panel closed is dropped (its answer went nowhere)
  const extras = saved.extras.filter((g) => !g.loading)
  const known = new Set<string>()
  for (const r of o.runs) for (const f of r.files) known.add(f.key)
  for (const g of extras) for (const f of g.files) known.add(f.key)
  for (const l of o.drive?.loras ?? []) known.add(l.key)
  const rows = saved.rows.filter((r) => known.has(r.key))
  const live = new Set(rows.map((r) => r.uid))
  const soups = saved.soups.map((x) => x.filter((u) => live.has(u))).filter((x) => x.length >= 2)
  const free = new Set(o.gpus.filter((g) => !g.busy).map((g) => g.id))
  return { ...saved, target: o.target, extras, rows, soups, base: saved.base ?? true, companions: saved.companions ?? [], ticks: saved.ticks.filter((u) => live.has(u)), devices: saved.devices.filter((d) => free.has(d)) }
}

/**
 * The form after Run on changed: the picks start over (`next` is the new target's own start), but what the person typed
 * does not depend on the machine and comes along: the name, seeds, strengths, prompts and "Also render without the LoRA".
 * A field still as `from` (the options `saved` was filled in from, null when not known) filled it takes the new target's.
 */
export function carryTyped(saved: PanelState, from: TestOptions | null, next: PanelState): PanelState {
  const was = from && from.target === saved.target ? initialState(from) : null
  const texts = (s: PanelState): string => JSON.stringify(s.prompts.map((p) => [p.kind, p.text]))
  const out = { ...next, base: saved.base ?? true }
  if (saved.name !== was?.name) out.name = saved.name
  if (saved.seeds !== was?.seeds) out.seeds = saved.seeds
  if (saved.strengths !== was?.strengths) out.strengths = saved.strengths
  if (!was || texts(saved) !== texts(was)) out.prompts = saved.prompts.map((p) => ({ ...p, uid: out.uid++ }))
  return out
}

export const rowKeys = (s: PanelState): string[] => s.rows.map((r) => r.key)

export function setFile(s: PanelState, uid: number, key: string): PanelState {
  if (s.rows.some((r) => r.key === key && r.uid !== uid)) return s
  return { ...s, rows: s.rows.map((r) => (r.uid === uid ? { ...r, key } : r)) }
}

/** Another file of a group: the first usable one not picked yet, placed after the group's last row. Nothing changes when there is none. */
export function addFile(s: PanelState, g: Group): PanelState {
  const taken = new Set(rowKeys(s))
  const file = g.files.find((f) => usable(f) && !taken.has(f.key))
  if (!file) return s
  let at = -1
  s.rows.forEach((r, i) => { if (r.group === g.id) at = i })
  const row: PickRow = { uid: s.uid, group: g.id, key: file.key }
  const rows = at < 0 ? [...s.rows, row] : [...s.rows.slice(0, at + 1), row, ...s.rows.slice(at + 1)]
  return { ...s, rows, uid: s.uid + 1 }
}

/** A pick taken off: soups and ticks that named it lose it, and a soup left with fewer than two files goes. */
export function removeRow(s: PanelState, uid: number): PanelState {
  if (!s.rows.some((r) => r.uid === uid)) return s
  const soups = s.soups.map((x) => x.filter((u) => u !== uid)).filter((x) => x.length >= 2)
  return { ...s, rows: s.rows.filter((r) => r.uid !== uid), soups, ticks: s.ticks.filter((u) => u !== uid) }
}

/** A file of another run or folder ("Add a file from ..."): its group is kept and its first usable file becomes a pick. */
export function addExtra(s: PanelState, g: Group): PanelState {
  const extras = s.extras.some((e) => e.id === g.id) ? s.extras.map((e) => (e.id === g.id ? g : e)) : [...s.extras, g]
  return addFile({ ...s, extras }, g)
}

/** The files of an extra group arrived (an instance job's listing). */
export function setExtraFiles(s: PanelState, id: string, files: OptFile[], reason: string | null): PanelState {
  const g = s.extras.find((e) => e.id === id)
  if (!g) return s
  return addFile({ ...s, extras: s.extras.map((e) => (e.id === id ? { ...e, files, reason, ok: !reason, loading: false } : e)) }, { ...g, files, reason, ok: !reason, loading: false })
}

export function setField(s: PanelState, field: 'name' | 'seeds' | 'strengths', value: string): PanelState {
  return { ...s, [field]: value }
}

export function addPrompt(s: PanelState, text: string, kind: Kind): PanelState {
  return { ...s, prompts: [...s.prompts, { uid: s.uid, text, kind }], uid: s.uid + 1 }
}
export function setPrompt(s: PanelState, uid: number, patch: Partial<Pick<PromptRow, 'text' | 'kind'>>): PanelState {
  return { ...s, prompts: s.prompts.map((p) => (p.uid === uid ? { ...p, ...patch } : p)) }
}
export function removePrompt(s: PanelState, uid: number): PanelState {
  return { ...s, prompts: s.prompts.filter((p) => p.uid !== uid) }
}

export const toggleBase = (s: PanelState): PanelState => ({ ...s, base: !s.base })

export function addCompanion(s: PanelState): PanelState {
  if (s.companions.length >= MAX_COMPANIONS) return s
  return { ...s, companions: [...s.companions, { uid: s.uid, path: '', strength: '1.0' }], uid: s.uid + 1 }
}
export function setCompanion(s: PanelState, uid: number, patch: Partial<Pick<CompanionRow, 'path' | 'strength'>>): PanelState {
  return { ...s, companions: s.companions.map((c) => (c.uid === uid ? { ...c, ...patch } : c)) }
}
export function removeCompanion(s: PanelState, uid: number): PanelState {
  return { ...s, companions: s.companions.filter((c) => c.uid !== uid) }
}

export function toggleDevice(s: PanelState, id: string): PanelState {
  return { ...s, devices: s.devices.includes(id) ? s.devices.filter((d) => d !== id) : [...s.devices, id] }
}

export function toggleTick(s: PanelState, uid: number): PanelState {
  if (!s.rows.some((r) => r.uid === uid)) return s
  return { ...s, ticks: s.ticks.includes(uid) ? s.ticks.filter((u) => u !== uid) : [...s.ticks, uid] }
}

/** A soup of two or more different picks (row uids, kept in the rows' order); the same soup twice is not added. Clears the ticks. */
export function addSoup(s: PanelState, uids: number[] = s.ticks): PanelState {
  const want = new Set(uids)
  const uniq = s.rows.filter((r) => want.has(r.uid)).map((r) => r.uid)
  if (uniq.length < 2) return s
  const same = (x: number[]) => x.length === uniq.length && x.every((v, i) => v === uniq[i])
  const known = s.soups.map((x) => s.rows.filter((r) => x.includes(r.uid)).map((r) => r.uid))
  if (known.some(same)) return { ...s, ticks: [] }
  return { ...s, soups: [...s.soups, uniq], ticks: [] }
}
export function removeSoup(s: PanelState, at: number): PanelState {
  return { ...s, soups: s.soups.filter((_, i) => i !== at) }
}

/** The check and Start both take this draft (POST /tests/check, POST /tests). `problems` are the ones found here (a word that is no number): nothing is sent until they are gone. Prompts left empty are not sent. */
export interface Draft {
  target: string
  name: string
  picks: { key: string }[]
  soups: number[][]
  prompts: { text: string; kind: Kind }[]
  seeds: number[]
  strengths: number[]
  devices: string[]
  base: boolean
  /** Left out without an "Also load" file. */
  companions?: { path: string; strength: number }[]
}
/** `wrong`: the two of `problems` that belong to a box, shown under it. */
export function draftOf(s: PanelState): { draft: Draft; problems: string[]; wrong: { seeds: string | null; strengths: string | null } } {
  const seeds = parseNumbers(s.seeds, 'Seeds', true)
  const strengths = parseNumbers(s.strengths, 'Strengths', false)
  const problems = [seeds.error, strengths.error].filter((x): x is string => !!x)
  const companions: { path: string; strength: number }[] = []
  for (const c of s.companions) {
    const path = c.path.trim()
    if (!path) continue
    const strength = Number(c.strength.trim() || Number.NaN)
    if (!Number.isFinite(strength)) problems.push(`Also load: '${c.strength}' is not a number`)
    else companions.push({ path, strength })
  }
  // the server names a soup's picks by their index in `picks`
  const soups = s.soups
    .map((x) => s.rows.map((r, i) => (x.includes(r.uid) ? i : -1)).filter((i) => i >= 0))
    .filter((x) => x.length >= 2)
  return {
    draft: {
      target: s.target, name: s.name.trim() || 'LoRA test', picks: s.rows.map((r) => ({ key: r.key })), soups,
      prompts: s.prompts.filter((p) => p.text.trim()).map((p) => ({ text: p.text.trim(), kind: p.kind })),
      seeds: seeds.values, strengths: strengths.values, devices: s.devices, base: s.base,
      ...(companions.length ? { companions } : {})
    },
    problems,
    wrong: { seeds: seeds.error, strengths: strengths.error }
  }
}
export const draftSig = (d: Draft): string => JSON.stringify(d)

/** What a pick row's file select shows for a file: its label, size and (when it cannot be used) the reason. */
export function fileText(f: OptFile): string {
  const size = f.size != null ? `, ${bytesText(f.size)}` : ''
  return f.unavailable ? `${f.label}${size} (${f.unavailable})` : `${f.label}${size}`
}

/** 12 KB, 150 MB, 1.20 GB. */
export function bytesText(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '-'
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(n < 100 * 1024 ** 2 ? 1 : 0)} MB`
  return `${(n / 1024 ** 3).toFixed(2)} GB`
}

/** "2026-11-30T09:00:00Z" as local "2026-11-30 09:00" (the text itself when it is no date). */
export function whenText(s: string | null | undefined): string {
  if (!s) return ''
  const t = Date.parse(s)
  if (!Number.isFinite(t)) return s
  const d = new Date(t)
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

/** What the panel says about the render: the first pick decides the model, the settings and the references. */
export function driverLines(d: CheckDriver | null): string[] {
  if (!d) return []
  const out: string[] = []
  const bits: string[] = []
  if (d.model) bits.push(d.model)
  const r = d.render
  if (r && r.width != null && r.height != null) bits.push(`${r.width}x${r.height}`)
  if (r && r.steps != null) bits.push(`${r.steps} steps`)
  if (r && r.cfg != null) bits.push(`cfg ${r.cfg}`)
  out.push(bits.length ? `${d.label}: ${bits.join(', ')}` : d.label)
  if (d.references) out.push(`References: ${d.references.face} face, ${d.references.body} body`)
  if (d.note) out.push(d.note)
  return out
}

// ---------- the debounced check ----------

export interface Timers {
  set: (fn: () => void, ms: number) => unknown
  clear: (h: unknown) => void
}
const realTimers: Timers = { set: (fn, ms) => setTimeout(fn, ms), clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) }

export const CHECK_MS = 400

/** Runs `run` with the latest value once `ms` have passed without a newer one. */
export class Debounce<T> {
  private handle: unknown = null
  constructor(private ms: number, private run: (v: T) => void, private timers: Timers = realTimers) {}
  push(v: T): void {
    this.cancel()
    this.handle = this.timers.set(() => {
      this.handle = null
      this.run(v)
    }, this.ms)
  }
  cancel(): void {
    if (this.handle != null) this.timers.clear(this.handle)
    this.handle = null
  }
  get pending(): boolean {
    return this.handle != null
  }
}

// ---------- Start ----------

const KEY_CHARS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
/** 24 letters and digits: inside the server's 8 to 80 of letters, digits, - and _. */
export function randomKey(): string {
  const bytes = new Uint8Array(24)
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) crypto.getRandomValues(bytes)
  else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256)
  return Array.from(bytes, (b) => KEY_CHARS[b % KEY_CHARS.length]).join('')
}

/** One Start press = one key. When the reply of a press was lost (no answer at all), the next press of the same draft reuses the key, so the server answers the first start again instead of starting twice. */
export class StartAttempt {
  private key: string | null = null
  private sig = ''
  constructor(private gen: () => string = randomKey) {}
  begin(sig: string): string {
    if (this.key && this.sig === sig) return this.key
    this.sig = sig
    this.key = this.gen()
    return this.key
  }
  /** 'lost', 'busy' and 'unknown' (the server may have started it, and keeps the answer per key) keep the key; any other answer ends the attempt. */
  settle(outcome: StartOutcome['kind']): void {
    if (outcome !== 'lost' && outcome !== 'busy' && outcome !== 'unknown') this.key = null
  }
  /** Is a key kept for this draft (an earlier press whose outcome is not known)? */
  holds(sig: string): boolean {
    return this.key != null && this.sig === sig
  }
  reset(): void {
    this.key = null
    this.sig = ''
  }
}

export type StartOutcome =
  | { kind: 'started'; where: string; id: string; message: string; repeat: boolean }
  | { kind: 'maybe'; where: string; id: string; message: string }
  | { kind: 'failed'; where: string; id: string; message: string }
  | { kind: 'refused'; message: string }
  | { kind: 'busy'; message: string }
  | { kind: 'unknown'; message: string; where: string | null; id: string | null; started: boolean | null }
  | { kind: 'unavailable'; message: string }
  | { kind: 'lost'; message: string }
  | { kind: 'error'; message: string }

export const MAY_HAVE_STARTED = 'The Trainer did not get an answer. The test may have started: check the list of earlier tests before starting again.'

/** The 200 answer of POST /tests: started true, false (a launch that failed; the test folder says why) or null (may have started). */
export function interpretStart(a: StartAnswer): StartOutcome {
  if (a.started === true) return { kind: 'started', where: a.where, id: a.test_id, message: a.message, repeat: !!a.repeat }
  if (a.started === null) return { kind: 'maybe', where: a.where, id: a.test_id, message: a.message }
  return { kind: 'failed', where: a.where, id: a.test_id, message: a.message }
}

/** An error of POST /tests: 409 not_started and in_progress, 502 unknown, 503 tester; no answer at all is `lost`. */
export function interpretStartError(e: unknown): StartOutcome {
  if (!(e instanceof ApiError)) return { kind: 'lost', message: MAY_HAVE_STARTED }
  if (e.status === 409 && e.code === 'in_progress') return { kind: 'busy', message: 'This start is still on its way. Wait a moment.' }
  if (e.status === 409) return { kind: 'refused', message: e.message }
  if (e.status === 502 && e.code === 'unknown') {
    // the instance may have started the test but there is no folder here to follow: the answer still names the test
    const b = (e.body && typeof e.body === 'object' ? e.body : {}) as { test_id?: unknown; where?: unknown; started?: unknown }
    const id = typeof b.test_id === 'string' && TEST_ID_RE.test(b.test_id) ? b.test_id : null
    const where = typeof b.where === 'string' && /^(pc|\d{1,12})$/.test(b.where) ? b.where : null
    return { kind: 'unknown', message: e.message, where, id, started: b.started === true ? true : b.started === false ? false : null }
  }
  if (e.status === 503) return { kind: 'unavailable', message: e.message }
  // a gateway's own 502/503/504 (no code of ours): the reply may have been lost on the way
  if (e.status >= 500 && /^\d+$/.test(e.code)) return { kind: 'lost', message: MAY_HAVE_STARTED }
  return { kind: 'error', message: e.message }
}

// ---------- the results page ----------

/** An instance test that has ended (or is not running) but is not settled here: its copy has not arrived, or its start is unconfirmed. */
export const waitingForCopy = (v: TestView): boolean => v.instance != null && !v.active && v.state !== 'lost' && (v.unconfirmed === true || v.pulled !== true)

/** How many reads of a test that is waiting for its copy come before the page stops asking (the server tries a broken copy again on its next check; a refused one is not tried again and says so in `contact.pull_error`, which is not told apart, so a copy that has an error is given up sooner). */
export const COPY_TRIES = 12
export const COPY_TRIES_AFTER_ERROR = 4
export const copyTries = (v: TestView): number => (v.contact?.pull_error ? COPY_TRIES_AFTER_ERROR : COPY_TRIES)

/** How soon to read the test again (ms), or null when nothing more will change. This PC: every 2 s while it runs. An instance (its answer comes from disk): every 5 s while it runs (longer while the instance does not answer: `retry_in`); once it ended, 5 s then 15 s while its copy has not arrived or its start is unconfirmed, for `copyTries` reads, then null (`tries` = reads of that kind so far). */
export function pollDelay(v: TestView | null, tries = 0): number | null {
  if (!v) return null
  if (v.instance == null) return v.active ? 2000 : null
  if (v.active) {
    const c = v.contact
    return c && c.state === 'no_answer' && c.retry_in ? Math.max(5000, Math.min(120, c.retry_in) * 1000) : 5000
  }
  if (!waitingForCopy(v)) return null
  if (tries >= copyTries(v)) return null
  return tries < 6 ? 5000 : 15000
}

/** What the page says when it stopped asking about a copy that did not arrive. */
export function gaveUpText(v: TestView): string {
  const why = v.contact?.pull_error ? `: ${v.contact.pull_error}` : ''
  return v.unconfirmed
    ? `This PC stopped asking whether the test started on instance ${v.instance}. Read it again to ask once more.`
    : `The finished test has not been copied here from instance ${v.instance}${why}. This PC stopped asking. Read it again to ask once more.`
}

const clock = (sec: number): string => {
  const d = new Date(sec * 1000)
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

/** The line about the instance of an instance test ("Checking instance 4242", "Instance 4242 did not answer since 12:03"). Null for a test of This PC. */
export function contactText(v: TestView): string | null {
  const c = v.contact
  if (v.instance == null) return null
  const n = String(v.instance)
  if (!c) return `Instance ${n}`
  switch (c.state) {
    case 'checking': return `Checking instance ${n}`
    case 'ok': return c.last_answer != null ? `Instance ${n} answered at ${clock(c.last_answer)}` : `Instance ${n} answered`
    case 'no_answer': {
      const since = c.last_answer ?? c.last_try
      return `Instance ${n} did not answer${since != null ? ` since ${clock(since)}` : ''}${c.retry_in ? `; trying again in ${c.retry_in} s` : ''}`
    }
    default: return `Waiting to ask instance ${n}`
  }
}

export interface StateLook { cls: string; label: string }
/** The badge of a state: running ones in the accent, done in green, stopped in amber, refused, failed and lost (the instance no longer has the test) in red, an unknown state plain. */
export function stateLook(state: string, text: string): StateLook {
  const label = text || state
  if (state === 'done') return { cls: 'rz-badge--ok', label }
  if (state === 'stopped') return { cls: 'rz-badge--warn', label }
  if (state === 'refused' || state === 'failed' || state === 'lost') return { cls: 'rz-badge--danger', label }
  if (state === 'unknown') return { cls: '', label }
  return { cls: 'rz-badge--accent', label }
}

export const progressPct = (v: Pick<TestView, 'done' | 'total'>): number => (v.total > 0 ? Math.max(0, Math.min(100, Math.round((v.done / v.total) * 100))) : 0)

/** The words under the header while there is something to say: a failed test's error, a refused one's reason, an unconfirmed start, a copy that did not work. */
export function headerNotes(v: TestView): string[] {
  const out: string[] = []
  if (v.state === 'failed' && v.error) out.push(v.error)
  if (v.state === 'refused' && (v.reason || v.error)) out.push((v.reason || v.error) as string)
  if (v.unconfirmed) out.push(`This PC could not tell whether the test started on instance ${v.instance}. It follows the test and says so when the instance answers; do not start it again meanwhile.`)
  if (v.contact?.pull_error) out.push(`The finished test could not be copied here: ${v.contact.pull_error}`)
  if (v.contact?.note) out.push(v.contact.note)
  if (v.active) for (const n of v.notes ?? []) out.push(`Warning: ${n}`)
  return out
}

/** A colour and dash for every contestant: the run's own Compare slot when its run is on the page (addresses carry ?runs=), else the next free slot in order. A second file of one run, and a soup, take the next free slot. */
export function assignSlots(contestants: { id: string; run_id: string | null; kind: string }[], entries: Entry[]): Record<string, number> {
  const out: Record<string, number> = {}
  const used = new Set<number>()
  for (const c of contestants) {
    if (c.kind === 'soup' || !c.run_id) continue
    const e = entries.find((x) => x.id === c.run_id || x.id === `history:${c.run_id}`)
    if (e && !used.has(e.slot)) {
      out[c.id] = e.slot
      used.add(e.slot)
    }
  }
  let next = 1
  for (const c of contestants) {
    if (out[c.id] != null) continue
    while (used.has(next) && next < 12) next++
    out[c.id] = next
    used.add(next)
  }
  return out
}

/** One column of the grid as shown: the server's column, its place in the server's `columns` (and so in every row's `cells`), its slot, and whether it opens a contestant's run of columns. */
export interface OrderedCol { col: GridColumn; index: number; slot: number; first: boolean }

/** The one list of columns the page draws from (headers, cells, viewer pictures, scores table): grouped by contestant in the order they first appear, then by strength. A cell is always read with `index`, so a server order that is not grouped cannot put a picture under the wrong header. */
export function orderColumns(columns: GridColumn[], slots: Record<string, number>): OrderedCol[] {
  const order: string[] = []
  for (const c of columns) if (!order.includes(c.contestant)) order.push(c.contestant)
  const items = columns.map((col, index) => ({ col, index }))
  items.sort((a, b) => order.indexOf(a.col.contestant) - order.indexOf(b.col.contestant) || a.col.strength - b.col.strength || a.index - b.index)
  return items.map((it, i) => ({ ...it, slot: slots[it.col.contestant] ?? 1, first: i === 0 || items[i - 1].col.contestant !== it.col.contestant }))
}

export const columnMark = (c: Pick<GridColumn, 'winner' | 'best'>): '' | 'Winner' | 'Best strength' => (c.winner ? 'Winner' : c.best ? 'Best strength' : '')

export function rowTitle(r: Pick<GridRow, 'prompt_index' | 'kind' | 'seed'>): string {
  return `Prompt ${r.prompt_index + 1}, ${r.kind}${r.seed != null ? `, seed ${r.seed}` : ''}`
}
export const shortPrompt = (t: string, n = 70): string => (t.length > n ? `${t.slice(0, n - 1).trimEnd()}...` : t)

// ---------- framing, clarity, copies and the suggestion ----------

/** Strength 0 at the two decimals pictures are named with: the base model without any LoRA. */
export const isBase = (strength: number): boolean => strength.toFixed(2) === '0.00'
/** A column's LoRA name; the strength 0 column is no LoRA's. `extra`: the test had "Also load" files, which are on in that column too. */
export const colName = (c: Pick<GridColumn, 'label' | 'strength'>, extra = false): string => (isBase(c.strength) ? (extra ? 'No tested LoRA' : 'No LoRA') : c.label)
export const framingText = (f: Framing | null | undefined): string => (f && f.counted ? `${f.kept} of ${f.counted}` : '-')

/** The words a picture or a column is marked with. A picture is a copy when its match is over its column's limit. */
export function columnMarks(c: GridColumn): string[] {
  const out: string[] = []
  if (c.soft === true) out.push('Soft')
  if (c.copied) out.push(c.copied === 1 ? '1 copy' : `${c.copied} copies`)
  return out
}
export function cellMarks(c: GridCell | null, col: GridColumn): string[] {
  if (!c) return []
  const out: string[] = []
  if (c.kept === false) out.push('framing lost')
  if (c.copy != null && col.copy_limit != null && c.copy > col.copy_limit) out.push('copy')
  return out
}

export const isSuggested = (r: ViewResults | null, c: ColRef): boolean =>
  !!r?.suggested && r.suggested.contestant === c.contestant && r.suggested.strength === c.strength

/** The advice under the winner, then what was not checked and why a measure is missing; [] for a test without them. */
export function suggestionLines(r: ViewResults | null): string[] {
  const s = r?.suggested
  if (!r || !s) return []
  const out = [s.contestant != null && s.strength != null
    ? `Suggested (advice): ${s.label ?? s.contestant} at strength ${strengthText(s.strength)}. ${s.why}`
    : `No suggestion: ${s.why}`]
  if (s.not_checked.length) out.push(`Not checked: ${s.not_checked.join(', ')}.`)
  for (const m of [r.measures?.framing, r.measures?.clarity, r.measures?.copy]) if (m?.note) out.push(m.note)
  return out
}
export const ADVICE_NOTE = 'The suggestion is advice from framing, softness and copies; its limits are not yet checked against many real tests. The winner is still the highest likeness.'

/** The cell's score text: "72.4" (combined), with face and body in the viewer. */
export function cellScores(c: GridCell | null): string {
  if (!c) return ''
  const parts: string[] = []
  if (c.combined != null) parts.push(`combined ${scoreText(c.combined)}`)
  if (c.face != null) parts.push(`face ${scoreText(c.face)}`)
  if (c.body != null) parts.push(`body ${scoreText(c.body)}`)
  if (c.gold != null) parts.push(`gold ${scoreText(c.gold)}`)
  if (c.clarity != null) parts.push(`clarity ${scoreText(c.clarity)}`)
  if (c.kept != null) parts.push(c.kept ? 'framing kept' : 'framing lost')
  if (c.copy != null) parts.push(`closest photo ${c.copy.toFixed(2)}${c.copy_of ? ` (${c.copy_of})` : ''}`)
  return parts.join(' | ')
}

/** "Winner: <label> at strength 1.0, combined 72.4", or why there is none. */
export function winnerLine(r: ViewResults | null): string | null {
  if (!r) return null
  if (!r.winner) return 'No winner: nothing was scored.'
  if (isBase(r.winner.strength)) {
    // not said of a stopped test: its saves may never have been rendered
    return `Winner: ${r.companions?.length ? 'no tested LoRA' : 'no LoRA'} (strength 0), combined ${scoreText(r.winner.combined)}${r.complete === false ? '' : '. No save scored higher.'}`
  }
  return `Winner: ${r.winner.label} at strength ${strengthText(r.winner.strength)}, combined ${scoreText(r.winner.combined)}`
}

/** "Best strength: <label> 1.0 | <label> 0.8" in the order of the test's LoRAs. */
export function bestLine(r: ViewResults | null, contestants: ViewContestant[]): string | null {
  if (!r) return null
  const parts = contestants.filter((c) => typeof r.best_strength[c.id] === 'number').map((c) => {
    const s = r.best_strength[c.id] as number
    const none = r.complete === false ? 'none' : `none (${r.companions?.length ? 'no tested LoRA' : 'no LoRA'} scored highest)`
    return `${c.label} ${isBase(s) ? none : strengthText(s)}`
  })
  return parts.length ? `Best strength: ${parts.join(' | ')}` : null
}

export const SOUP_NO_PICK = 'A soup is mixed during the test and is not saved as a file, so it cannot be picked.'

/** What "Pick this file" says on a column: the strength the file is picked at ("Best strength 1.0" when the column is the best one). */
export function pickNote(c: Pick<GridColumn, 'strength' | 'best' | 'winner'>): string {
  return `${c.best || c.winner ? 'Best strength' : 'Strength'} ${strengthText(c.strength)}`
}

export type PickPlan =
  | { mode: 'run'; runId: string; file: string }
  | { mode: 'download'; instance: string; job: string; file: string }
  | { mode: 'fetched'; instance: string; file: string; download: string; comfyui: string }

/** Where a pick goes: a test of This PC opens Pick this file of the run (history:<id>) with the file preselected; an instance test whose file is not here yet offers Download from the instance; one that is here offers Download and Copy to ComfyUI. */
export function pickPlan(info: PickInfo): PickPlan {
  if (info.instance == null) return { mode: 'run', runId: `history:${info.run_id}`, file: info.file }
  if (info.local && info.fetched) return { mode: 'fetched', instance: String(info.instance), file: info.file, download: info.fetched.download, comfyui: info.fetched.comfyui }
  return { mode: 'download', instance: String(info.instance), job: info.job, file: info.file }
}

export const LOOSE_NO_PICK = 'This file is not from a run (a loose folder), so there is no run to pick it from.'

/** Why Pick is off for a contestant (null: it can be asked). A soup is mixed, not saved; a file whose answer names no run is a loose folder (the server says 409 cannot_pick for it). `run_id` undefined: not known, ask the server. A LoRA of Google Drive (`source`) can be picked without a run. */
export function pickBlocked(c: { kind: string; run_id?: string | null; source?: 'drive' }): string | null {
  if (c.kind === 'soup') return SOUP_NO_PICK
  if (c.run_id === null && c.source !== 'drive') return LOOSE_NO_PICK
  return null
}

export const downloadPct = (d: Pick<DownloadState, 'frac' | 'state'>): number | null => (d.state === 'done' ? 100 : d.frac != null ? Math.round(d.frac * 100) : null)
export const downloading = (d: DownloadState | null): boolean => !!d && d.state === 'running'

// ---------- Blind compare of two columns ----------

export interface ColRef { contestant: string; strength: number }
/** A column's key: the contestant and the strength as the server sent it (not the 2-decimal text: 0.801 and 0.804 are two columns). */
export const colKey = (c: ColRef): string => `${c.contestant}@${c.strength}`
export const colLabel = (c: Pick<GridColumn, 'label' | 'strength'>, extra = false): string => (isBase(c.strength) ? colName(c, extra) : `${c.label} at ${strengthText(c.strength)}`)

/** The two columns the chooser starts with: the winner (else the first) against the next best-looking other contestant, else another strength of the same one. */
export function blindDefaults(columns: GridColumn[]): [ColRef, ColRef] | null {
  if (columns.length < 2) return null
  const ref = (c: GridColumn): ColRef => ({ contestant: c.contestant, strength: c.strength })
  const x = columns.find((c) => c.winner) ?? columns.find((c) => c.best) ?? columns[0]
  const y = columns.find((c) => c.contestant !== x.contestant && c.best) ?? columns.find((c) => c.contestant !== x.contestant) ?? columns.find((c) => c !== x)
  return y ? [ref(x), ref(y)] : null
}

export function blindProblem(x: ColRef | null, y: ColRef | null, columns: GridColumn[]): string | null {
  const has = (r: ColRef | null) => !!r && columns.some((c) => c.contestant === r.contestant && colKey(c) === colKey(r))
  if (!has(x) || !has(y)) return 'Pick two columns of this test.'
  if (colKey(x!) === colKey(y!)) return 'Pick two different columns.'
  return null
}

export const blindPath = (where: string, id: string): string => `/api/v1/tests/${encodeURIComponent(where)}/${encodeURIComponent(id)}/blind`
export const testPath = (where: string, id: string, rest = ''): string => `/api/v1/tests/${encodeURIComponent(where)}/${encodeURIComponent(id)}${rest}`

export const EXPORTS: { kind: 'grid' | 'scores' | 'report'; label: string; file: string }[] = [
  { kind: 'grid', label: 'Grid picture', file: 'grid.jpg' },
  { kind: 'scores', label: 'Spreadsheet', file: 'scores.xlsx' },
  { kind: 'report', label: 'PDF', file: 'report.pdf' }
]

/** The grid picture's page addresses ("?page=2" ...), one for each page. */
export const gridPages = (where: string, id: string, pages: number): string[] =>
  Array.from({ length: Math.max(1, pages) }, (_, i) => `${testPath(where, id, '/file/grid')}${i === 0 ? '' : `?page=${i + 1}`}`)
