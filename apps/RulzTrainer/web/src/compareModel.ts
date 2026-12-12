// What the Compare page works out from the runs' answers, as plain functions (tested): the runs in the address and their
// slots, the colour and dash of a slot, the step slider's range and default, the picture grid's rows and cells, the note
// about differing probe prompts, and which saved file Pick this file starts on. docs/new-ui-contract.md, "Compare".
import type { Dash } from './chartsModel'
import type { PictureImage, Pictures, SavedAnswer, SavedFile, StatusAnswer } from './runTypes'

export const MAX_RUNS = 12
export const PER_ROW = 6

export const FILES_GONE = 'Files were removed'

// ---------- the runs in the address ----------

export interface Entry {
  id: string
  /** 1 to 12: the run's colour and dash, kept for as long as the run stays on the page. */
  slot: number
}

const KIND_PREFIX = /^[a-z]+:/i

/** "?runs=<id>:<slot>,<id>:<slot>" (an id's own colon is %3A; `history:x:3` and a plain `history:x` also read). A plain id takes the lowest free slot. Duplicates and a slot used twice keep the first; at most 12 runs are kept (`over` says how many were left out). */
export function parseRuns(search: string): { entries: Entry[]; over: number } {
  const query = search.replace(/^\?/, '')
  let raw = ''
  for (const part of query.split('&')) {
    if (part.startsWith('runs=')) {
      raw = part.slice(5)
      break
    }
  }
  const wanted: { id: string; slot: number | null }[] = []
  for (const token of raw.split(',')) {
    if (!token) continue
    let idText = token
    let slot: number | null = null
    const at = token.lastIndexOf(':')
    if (at > 0 && /^\d{1,2}$/.test(token.slice(at + 1))) {
      const before = safeDecode(token.slice(0, at))
      if (KIND_PREFIX.test(before)) {
        idText = token.slice(0, at)
        const n = Number(token.slice(at + 1))
        slot = n >= 1 && n <= MAX_RUNS ? n : null
      }
    }
    const id = safeDecode(idText)
    if (!id || wanted.some((w) => w.id === id)) continue
    wanted.push({ id, slot })
  }
  const kept = wanted.slice(0, MAX_RUNS)
  const used = new Set<number>()
  const slots = new Map<string, number>()
  for (const w of kept) {
    if (w.slot != null && !used.has(w.slot)) {
      used.add(w.slot)
      slots.set(w.id, w.slot)
    }
  }
  for (const w of kept) {
    if (slots.has(w.id)) continue
    const free = lowestFree(used)
    used.add(free)
    slots.set(w.id, free)
  }
  const entries = kept.map((w) => ({ id: w.id, slot: slots.get(w.id)! })).sort((a, b) => a.slot - b.slot)
  return { entries, over: wanted.length - kept.length }
}

function safeDecode(s: string): string {
  try {
    return decodeURIComponent(s)
  } catch {
    return s
  }
}

function lowestFree(used: Set<number>): number {
  for (let n = 1; n <= MAX_RUNS; n++) if (!used.has(n)) return n
  return MAX_RUNS
}

/** "?runs=...", plus "&partsof=<run id>" when the page was opened by Compare all parts (it lists that split's missing parts). */
export function runsSearch(entries: Entry[], partsOf: string | null = null): string {
  const parts: string[] = []
  if (entries.length) parts.push(`runs=${entries.map((e) => `${encodeURIComponent(e.id)}:${e.slot}`).join(',')}`)
  if (partsOf) parts.push(`partsof=${encodeURIComponent(partsOf)}`)
  return parts.length ? `?${parts.join('&')}` : ''
}

export function compareAddress(entries: Entry[], partsOf: string | null = null): string {
  return `/app/compare${runsSearch(entries, partsOf)}`
}

/** The run id after "partsof=" in the address, else null. */
export function parsePartsOf(search: string): string | null {
  for (const part of search.replace(/^\?/, '').split('&')) {
    if (part.startsWith('partsof=')) return safeDecode(part.slice(8)) || null
  }
  return null
}

// ---------- race configurations ----------

const CONFIG_NAME = /^[A-Za-z0-9_.+-]{1,40}$/

/** A race configuration's id is "<race id>~<name>" (names never hold "~"): its parent race and name, else null. */
export function splitConfigId(id: string): { parent: string; name: string } | null {
  const at = id.lastIndexOf('~')
  if (at <= 0) return null
  const name = id.slice(at + 1)
  if (!CONFIG_NAME.test(name)) return null
  return { parent: id.slice(0, at), name }
}

export interface RaceConfigRow {
  id: string
  name: string
  state: 'alive' | 'dropped' | 'winner' | 'stopped' | 'finished' | 'unknown'
  dropped_at: number | null
  winner: boolean
}

export interface RaceConfigs {
  configs: RaceConfigRow[]
  after_race: string | null
  note: string | null
}

/** A configuration's state as a few words for its chip ("dropped at step 300", "winner"); nothing while it is still racing. */
export function configStateText(c: RaceConfigRow | null | undefined): string {
  if (!c) return ''
  if (c.state === 'dropped') return c.dropped_at != null ? `dropped at step ${c.dropped_at.toLocaleString('en-US')}` : 'dropped'
  if (c.state === 'winner' || c.winner) return 'winner'
  if (c.state === 'stopped') return 'stopped'
  if (c.state === 'finished') return 'finished'
  if (c.state === 'unknown') return 'state unknown'
  return ''
}

/** The "<race label>: <name>" a configuration column is called. */
export function configLabel(raceLabel: string, name: string): string {
  return `${raceLabel}: ${name}`
}

/** The configuration that goes on after the race ("joined:<name>"), else null. */
export function joinedName(r: RaceConfigs | null | undefined): string | null {
  const a = r?.after_race
  return typeof a === 'string' && a.startsWith('joined:') ? a.slice(7) || null : null
}

/** What the server says of a configuration in its /status and /runs/{id} answers (`race_config`). */
export interface RaceConfigInfo { key?: string; parent?: string; name?: string; state?: string }

export function raceConfigOf(a: StatusAnswer | null): RaceConfigInfo | null {
  const r = (a as unknown as { race_config?: unknown } | null)?.race_config
  return r && typeof r === 'object' ? (r as RaceConfigInfo) : null
}

/** The key a run's votes are filed under: a configuration's own id (its answer's `record.id` is the PARENT's), else the record's id. */
export function voteKey(id: string, a: StatusAnswer | null): string | null {
  const rc = raceConfigOf(a)
  if (rc) return rc.key || (a as { canonical?: string } | null)?.canonical || id
  if (splitConfigId(id)) return id
  const rid = a?.record?.id
  return typeof rid === 'string' ? rid : null
}

export const AFTER_RACE_NOTE = 'After the race: not split per configuration'

/** The race entry replaced by its configurations' ids, in their order, each in the lowest free slot. Ids already on the page stay as they are; whatever does not fit in 12 columns is counted in `notAdded`. */
export function expandRace(entries: Entry[], raceId: string, configIds: string[]): { entries: Entry[]; notAdded: number } {
  // the configurations take the race's own slot and then the free ones after it (then any below it): the runs already on the
  // page keep their slots, so their colours stay
  const at = entries.find((e) => e.id === raceId)?.slot ?? 1
  let out = entries.filter((e) => e.id !== raceId)
  let notAdded = 0
  for (const id of configIds) {
    if (out.some((e) => e.id === id)) continue
    if (out.length >= MAX_RUNS) {
      notAdded++
      continue
    }
    const used = new Set(out.map((e) => e.slot))
    let slot = 0
    for (let k = 0; k < MAX_RUNS && !slot; k++) {
      const n = ((at - 1 + k) % MAX_RUNS) + 1
      if (!used.has(n)) slot = n
    }
    out = [...out, { id, slot }].sort((a, b) => a.slot - b.slot)
  }
  return { entries: out, notAdded }
}

export function notAddedText(n: number): string {
  return `${n} more not added (${MAX_RUNS} columns at most)`
}

/** A run added to the page takes the lowest free slot; at the limit, or when it is there already, nothing changes. */
export function addEntry(entries: Entry[], id: string): Entry[] {
  if (entries.some((e) => e.id === id) || entries.length >= MAX_RUNS) return entries
  const slot = lowestFree(new Set(entries.map((e) => e.slot)))
  return [...entries, { id, slot }].sort((a, b) => a.slot - b.slot)
}

/** A run taken off frees its slot; the others keep theirs. */
export function removeEntry(entries: Entry[], id: string): Entry[] {
  return entries.filter((e) => e.id !== id)
}

// ---------- the look of a slot ----------

/** Slots 1-6 and 7-12 use the same six patterns (7-12 sit in a second row of charts). */
export const DASHES: Dash[] = ['solid', 'long', 'short', 'dotted', 'dashdot', 'longdashdot']
export const DASH_WORDS = ['solid', 'long dash', 'short dash', 'dotted', 'dash-dot', 'long dash-dot']
/** The same patterns as an SVG stroke-dasharray, for the swatches. */
export const DASH_SVG = ['', '12 5', '5 4', '2 3', '8 4 2 4', '14 5 2 5']

export interface SlotLook {
  /** 0-5: --chart-1 .. --chart-6 and the pattern. */
  index: number
  /** 0: the first chart row (slots 1-6), 1: the second (7-12). */
  row: 0 | 1
  dash: Dash
  dashWord: string
  token: string
}

export function slotLook(slot: number): SlotLook {
  const n = Math.min(MAX_RUNS, Math.max(1, Math.round(slot))) - 1
  const index = n % PER_ROW
  return { index, row: n < PER_ROW ? 0 : 1, dash: DASHES[index], dashWord: DASH_WORDS[index], token: `var(--chart-${index + 1})` }
}

// ---------- steps ----------

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** The newest step a run has reached (its status, else its record, else its last probe or picture). */
export function lastStep(a: StatusAnswer | null, pics: Pictures | null): number {
  const probes = probeSteps(a, pics)
  const own = [a?.status?.step, a?.record?.step].filter(finite)
  return Math.max(0, ...own, ...probes)
}

/** The steps a run was probed at: from its status, else its record's kept series, plus the steps of its probe pictures. */
export function probeSteps(a: StatusAnswer | null, pics: Pictures | null): number[] {
  const out = new Set<number>()
  const rows = a?.status?.probes ?? []
  if (rows.length) rows.forEach((r) => finite(r.step) && out.add(r.step))
  else (a?.record?.probes?.combined ?? a?.record?.probes?.face ?? []).forEach((p) => finite(p[0]) && out.add(p[0]))
  ;(pics?.probes ?? []).forEach((s) => finite(s.step) && out.add(s.step))
  return [...out].sort((x, y) => x - y)
}

export interface StepRun {
  last: number
  probes: number[]
}

export function sliderMax(runs: StepRun[]): number {
  return Math.max(0, ...runs.map((r) => r.last))
}

/** The newest step every run has a probe at; none: the smallest run's last step. A run with no step at all (nothing was kept) does not count. */
export function defaultStep(runs: StepRun[]): number {
  const real = runs.filter((r) => r.last > 0)
  if (!real.length) return 0
  const withProbes = real.filter((r) => r.probes.length)
  const common = withProbes.length === real.length ? real[0].probes.filter((s) => real.every((r) => r.probes.includes(s))) : []
  if (common.length) return Math.max(...common)
  return Math.min(...real.map((r) => r.last))
}

/** The probe step before or after `step` among all runs' probe steps (the slider's arrow buttons); the same when there is none. */
export function neighbourStep(runs: StepRun[], step: number, dir: -1 | 1): number {
  const all = [...new Set(runs.flatMap((r) => r.probes))].sort((a, b) => a - b)
  if (dir < 0) return [...all].reverse().find((s) => s < step) ?? step
  return all.find((s) => s > step) ?? step
}

// ---------- pictures ----------

export interface PicRow {
  key: string
  kind: string
  seed: number | null
  person: string
  label: string
}

const KIND_ORDER: Record<string, number> = { face: 0, body: 1 }

const rowKey = (i: PictureImage): string => `${i.kind ?? ''}|${i.seed ?? ''}|${i.person ?? ''}`

/** One row per probe (kind, seed, person): the union over the runs, face before body, then by seed and person. */
export function pictureRows(all: (Pictures | null)[]): PicRow[] {
  const rows = new Map<string, PicRow>()
  for (const p of all) {
    for (const s of p?.probes ?? []) {
      for (const i of s.images) {
        const key = rowKey(i)
        if (rows.has(key)) continue
        const kind = i.kind ?? 'probe'
        const person = i.person ?? ''
        rows.set(key, {
          key, kind, seed: i.seed ?? null, person,
          label: `${person ? `${person} ` : ''}${kind.charAt(0).toUpperCase()}${kind.slice(1)} probe${i.seed != null ? `, seed ${i.seed}` : ''}`
        })
      }
    }
  }
  return [...rows.values()].sort((a, b) =>
    (KIND_ORDER[a.kind] ?? 9) - (KIND_ORDER[b.kind] ?? 9) || (a.seed ?? 0) - (b.seed ?? 0) || a.person.localeCompare(b.person))
}

export interface PicCell {
  state: 'at' | 'from' | 'none'
  image: PictureImage | null
  /** The step the picture was made at. */
  shown: number | null
  note: string
}

/** The run's picture of this row at the step; else its latest one before it ("from step N"); else none. */
export function cellAt(p: Pictures | null, row: PicRow, step: number): PicCell {
  let best: { step: number; image: PictureImage } | null = null
  for (const s of p?.probes ?? []) {
    if (s.step > step) continue
    const image = s.images.find((i) => rowKey(i) === row.key)
    if (image && (!best || s.step >= best.step)) best = { step: s.step, image }
  }
  if (!best) return { state: 'none', image: null, shown: null, note: 'No picture yet' }
  if (best.step === step) return { state: 'at', image: best.image, shown: best.step, note: '' }
  return { state: 'from', image: best.image, shown: best.step, note: `from step ${best.step.toLocaleString('en-US')}` }
}

export function scoreLine(i: PictureImage | null): string {
  if (!i) return ''
  const parts: string[] = []
  if (i.combined != null) parts.push(`overall ${i.combined.toFixed(0)}%`)
  if (i.face != null) parts.push(`face ${i.face.toFixed(0)}%`)
  if (i.body != null) parts.push(`body ${i.body.toFixed(0)}%`)
  return parts.join(' | ')
}

/** The settings of a run as the record or status keeps them. */
export function configOf(a: StatusAnswer | null): Record<string, unknown> {
  const c = a?.record?.config ?? (a?.status as { config?: unknown } | null | undefined)?.config
  return c && typeof c === 'object' ? (c as Record<string, unknown>) : {}
}

/** Does the run's own answer say it is a race (its settings have `race`)? */
export function isRaceAnswer(a: StatusAnswer | null): boolean {
  return configOf(a).race === true
}

/** A stable key for a picture in the grid (run, probe row, step it was made at): the viewer keeps its place by it across refreshes. */
export function pictureKey(runId: string, rowKey: string, shown: number | null): string {
  return `${runId}|${rowKey}|${shown}`
}

export interface PromptNote {
  differs: boolean
  /** [run name, prompt] for each run that set one. */
  prompts: [string, string][]
}

/** Do the runs that made this probe use different prompt texts (the classic flags it)? An unset prompt says nothing. */
export function promptNote(row: PicRow, runs: { name: string; answer: StatusAnswer | null; pictures: Pictures | null }[]): PromptNote {
  const key = row.kind === 'body' ? 'probe_body_prompt' : 'probe_face_prompt'
  const prompts: [string, string][] = []
  for (const r of runs) {
    if (!(r.pictures?.probes ?? []).some((s) => s.images.some((i) => rowKey(i) === row.key))) continue
    const cfg = configOf(r.answer)
    const text: unknown = personPrompt(cfg, row.person, key) ?? cfg[key]
    if (typeof text === 'string' && text.trim()) prompts.push([r.name, text.trim()])
  }
  // the exact text (the ends trimmed): a changed word, case or space is a real difference
  return { differs: new Set(prompts.map(([, t]) => t)).size > 1, prompts }
}

const baseOf = (p: string): string => p.split(/[\\/]/).filter(Boolean).pop() ?? p

/** A person's own probe prompt (LoRA Isolation: the dataset's `probe_face_prompt` / `probe_body_prompt`), found by the dataset's name, trigger, subject or folder; null when there is none. */
export function personPrompt(cfg: Record<string, unknown>, person: string, key: string): string | null {
  if (!person || !Array.isArray(cfg.datasets)) return null
  const want = person.trim().toLowerCase()
  for (const d of cfg.datasets as unknown[]) {
    if (!d || typeof d !== 'object') continue
    const o = d as Record<string, unknown>
    const names = [o.name, o.person, o.trigger, o.subject_class, typeof o.path === 'string' ? baseOf(o.path) : ''].map((x) => (typeof x === 'string' ? x.trim().toLowerCase() : ''))
    const text = o[key]
    if (names.includes(want) && typeof text === 'string' && text.trim()) return text
  }
  return null
}

// ---------- Pick this file ----------

export interface Checkpoint {
  key: string
  title: string
  step: number | null
  files: SavedFile[]
}

/** The saved files as things to pick: a single file is one; a group of several (an expert pair) is one. Newest step last. */
export function checkpoints(saved: SavedAnswer | null): Checkpoint[] {
  const out: Checkpoint[] = []
  for (const g of saved?.groups ?? []) {
    if (!g.files.length) continue
    if (g.files.length > 1) out.push({ key: `group:${g.title}`, title: g.title, step: g.files[0].step ?? null, files: g.files })
    else out.push({ key: `file:${g.files[0].name}`, title: g.files[0].name, step: g.files[0].step ?? null, files: g.files })
  }
  return out.sort((a, b) => (a.step ?? Infinity) - (b.step ?? Infinity) || a.title.localeCompare(b.title))
}

/** The checkpoint that holds this file (a Test LoRAs pick names its exact file), else null. */
export function checkpointOfFile(list: Checkpoint[], name: string): Checkpoint | null {
  return list.find((c) => c.files.some((f) => f.name === name)) ?? null
}

export interface Preselect {
  pick: Checkpoint | null
  /** The pick was saved at the slider's step. */
  exact: boolean
  /** The step of a pick that was saved earlier ("nearest saved: step N"). */
  nearest: number | null
}

/** The checkpoint saved at the step, else the newest one saved before it, else nothing. */
export function preselect(list: Checkpoint[], step: number): Preselect {
  const stepped = list.filter((c) => c.step != null)
  const exact = stepped.find((c) => c.step === step)
  if (exact) return { pick: exact, exact: true, nearest: null }
  const before = stepped.filter((c) => (c.step as number) < step).sort((a, b) => (b.step as number) - (a.step as number))[0]
  if (before) return { pick: before, exact: false, nearest: before.step }
  return { pick: null, exact: false, nearest: null }
}
