// Clarity (Trainer 4.106.0, logged only: no decision reads it): the index of how crisp a probe picture is, higher = crisper.
// The pure parts the new UI shows it with: the "softer" rule (the same as rulztrainer/clarity.py's soft_below), the run's
// Clarity chart lines, the latest values, Compare's lines and marks, the Measure clarity action's rules and texts.
// docs: _research/clarity-score-plan.md. Missing values are null and show "-" everywhere.
import { ApiError, runPath, sendJson } from './api'
import type { Dash, Spec, Tone } from './chartsModel'
import type { ClarityCompare, ClaritySeries, ProbeRec, RaceClarity, RunRecord, RunStatusData, StatusAnswer } from './runTypes'
import { probeRacer, type Pt } from './statusModel'

/** A checkpoint is softer when its clarity is under this share of the crispest at the same picture size (clarity.SOFT_RATIO). */
export const SOFT_RATIO = 0.7

export type ClarityKind = 'face' | 'body'
export const CLARITY_KINDS: ClarityKind[] = ['face', 'body']

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** The text of the Softer marker (its tooltip and help line). */
export function softerHelp(pct: number): string {
  return `Clarity is ${Math.round(pct)}% below the crispest it is compared with (same picture size). Identical runs differ up to about 20%, so this is above the noise. Nothing is dropped or chosen automatically.`
}

export const NOT_COMPARABLE = 'Not comparable (different picture size)'

/** Two areas are "the same size" when they differ by at most this share of the larger (clarity.AREA_TOLERANCE). */
export const AREA_TOLERANCE = 0.05

/** Were two pictures measured at the same size? Both known (> 0) and within AREA_TOLERANCE of the larger (clarity.same_area). */
export function sameArea(a: unknown, b: unknown): boolean {
  if (!finite(a) || !finite(b) || !a || !b) return false
  return Math.abs(a - b) <= AREA_TOLERANCE * Math.max(a, b)
}

/** The keys grouped by same size (clarity.area_groups): a key without an area is in no group; areas taken ascending, each key joining the first group whose first area it matches. */
export function areaGroups(areas: Record<string, number | null | undefined>): string[][] {
  const groups: { anchor: number; keys: string[] }[] = []
  const known = Object.entries(areas).filter((e): e is [string, number] => finite(e[1]) && e[1] > 0).sort((x, y) => x[1] - y[1])
  for (const [key, a] of known) {
    const g = groups.find((x) => sameArea(x.anchor, a))
    if (g) g.keys.push(key)
    else groups.push({ anchor: a, keys: [key] })
  }
  return groups.map((g) => g.keys)
}

/** Steps compared across keys are "mixed" (not comparable) when the sizes are not one size, or known for some keys and not others. */
export function mixedAreas(areas: Record<string, number | null | undefined>): boolean {
  const n = areaGroups(areas).length
  return n > 1 || (n > 0 && Object.values(areas).some((a) => a == null))
}

/**
 * {key: percent below the crispest} of the keys that are softer: a value under SOFT_RATIO x the best among the keys
 * measured at the same area. A missing value or area, and a key alone at its area, is never in it (clarity.soft_below).
 */
export function softBelow(values: Record<string, number | null | undefined>, areas: Record<string, number | null | undefined>): Record<string, number> {
  const have: Record<string, number | null | undefined> = {}
  for (const [k, v] of Object.entries(values)) if (finite(v)) have[k] = areas[k]
  const out: Record<string, number> = {}
  for (const keys of areaGroups(have)) {
    if (keys.length < 2) continue
    const best = Math.max(...keys.map((k) => values[k] as number))
    for (const k of keys) {
      const v = values[k] as number
      if (best > 0 && v < SOFT_RATIO * best) out[k] = Math.round(100 * (1 - v / best))
    }
  }
  return out
}

/** {key: true where softer} for every key of `values` (clarity.soft_flags). */
export function softFlags(values: Record<string, number | null | undefined>, areas: Record<string, number | null | undefined>): Record<string, boolean> {
  const below = softBelow(values, areas)
  return Object.fromEntries(Object.keys(values).map((k) => [k, k in below]))
}

/** A clarity value as text: one decimal, "-" when missing. */
export function clarityText(v: unknown): string {
  return finite(v) ? v.toFixed(1) : '-'
}

// ---------- one run: the lines ----------

/** The area one probe row's pictures of a kind were measured at, null when they differ or are unknown. */
export function rowArea(rec: ProbeRec, kind: ClarityKind): number | null {
  const list = rec.clarity_detail?.[kind]
  if (!Array.isArray(list)) return null
  const areas = new Set<number>()
  for (const d of list) if (Array.isArray(d) && finite(d[2])) areas.add(d[2])
  return areas.size === 1 ? [...areas][0] : null
}

export interface ClarityLine {
  points: Pt[]
  /** step -> area measured at (null: unknown) */
  areas: Record<string, number | null>
}

const EMPTY: ClarityLine = { points: [], areas: {} }

function fromSeries(values: ClaritySeries | undefined, areas: ClaritySeries | undefined): ClarityLine {
  const points: Pt[] = []
  for (const p of values ?? []) if (Array.isArray(p) && finite(p[0]) && finite(p[1])) points.push([p[0], p[1]])
  const area: Record<string, number | null> = {}
  for (const p of areas ?? []) if (Array.isArray(p) && finite(p[0]) && finite(p[1])) area[String(p[0])] = p[1]
  return { points, areas: area }
}

/**
 * The run's clarity line of a kind (for a race: of one configuration, '' being the winner's probes after the race): from
 * the status's probe rows, else from the record's kept series.
 */
export function clarityLine(st: RunStatusData | null, record: RunRecord | null, kind: ClarityKind, racer: string | null = null): ClarityLine {
  const names = st?.race?.names ?? []
  const rows = (st?.probes ?? []).filter((r) => racer == null || probeRacer(r, names) === racer)
  const points: Pt[] = []
  const areas: Record<string, number | null> = {}
  for (const r of rows) {
    const v = r[`${kind}_clarity`]
    if (!finite(v)) continue
    points.push([r.step, v])
    areas[String(r.step)] = rowArea(r, kind)
  }
  if (points.length) return { points, areas }
  const s = record?.probes
  if (!s) return EMPTY
  if (racer != null) {
    const r = racer ? s.racers?.[racer] : undefined
    return r ? fromSeries(r[`${kind}_clarity`], r.clarity_area?.[kind]) : EMPTY
  }
  return fromSeries(s[`${kind}_clarity`], s.clarity_area?.[kind])
}

/** The configurations of a race whose clarity is drawn: its names, then the winner's own probes ('') when it has some. */
function racers(st: RunStatusData | null, record: RunRecord | null): string[] {
  const names = st?.race?.names ?? []
  if (names.length) {
    const out = names.filter((n) => CLARITY_KINDS.some((k) => clarityLine(st, record, k, n).points.length))
    if (CLARITY_KINDS.some((k) => clarityLine(st, record, k, '').points.length)) out.push('')
    return out
  }
  return Object.keys(record?.probes?.racers ?? {}).filter((n) => CLARITY_KINDS.some((k) => clarityLine(st, record, k, n).points.length))
}

/** Does the run have any clarity number (the live probe rows or the record's series)? */
export function hasClarity(st: RunStatusData | null, record: RunRecord | null): boolean {
  if ((st?.probes ?? []).some((r) => finite(r.face_clarity) || finite(r.body_clarity))) return true
  const s = record?.probes
  if (s && (s.face_clarity?.length || s.body_clarity?.length)) return true
  return Object.values(s?.racers ?? {}).some((r) => r.face_clarity?.length || r.body_clarity?.length)
}

/** The steps of a line that are softer than the run's crispest at the same area, with the percent below it. */
export function lineSofter(line: ClarityLine): Record<string, number> {
  // step 0 is the no-LoRA reference, not a checkpoint: it is neither a candidate nor the best
  return softBelow(
    Object.fromEntries(line.points.filter(([s]) => s > 0).map(([s, v]) => [String(s), v])),
    line.areas
  )
}

const RACER_TONES: Tone[] = ['text', 'warn', 'ok', 'muted']

export interface ClarityChart {
  specs: Spec[]
  /** kind -> step -> percent below the crispest (a race: key "name@step", configurations compared at the same step and area). */
  softer: Partial<Record<ClarityKind, Record<string, number>>>
  /** A race: kind -> steps where the configurations were measured at different picture sizes (not comparable). */
  mixed?: Partial<Record<ClarityKind, number[]>>
}

const round1 = (v: number): number => Math.round(v * 10) / 10

/**
 * The lines of the Clarity chart: face and body (body dashed), and the step-0 value of each drawn dashed as the
 * "no LoRA" reference when the run was probed at step 0. A softer checkpoint gets an amber ring on its line. A race
 * draws a pair of lines per configuration (no reference line).
 */
export function clarityChart(st: RunStatusData | null, record: RunRecord | null): ClarityChart {
  const specs: Spec[] = []
  const softer: ClarityChart['softer'] = {}
  const names = racers(st, record)
  const raced = (st?.race?.names?.length ?? 0) > 0 || Object.keys(record?.probes?.racers ?? {}).length > 0
  if (raced) {
    const mixed: NonNullable<ClarityChart['mixed']> = {}
    for (const kind of CLARITY_KINDS) {
      // the configurations are compared with each other at the same step and picture size (clarity.compare_sets)
      const lines = names.map((n) => ({ n, line: clarityLine(st, record, kind, n) }))
      const steps = [...new Set(lines.flatMap((l) => l.line.points.map((p) => p[0])))].sort((a, b) => a - b)
      for (const s of steps) {
        const at = lines.filter((l) => l.line.points.some((p) => p[0] === s))
        if (at.length < 2) continue
        const key = String(s)
        const values = Object.fromEntries(at.map((l) => [l.n, l.line.points.find((p) => p[0] === s)![1]]))
        const areas = Object.fromEntries(at.map((l) => [l.n, l.line.areas[key] ?? null]))
        if (mixedAreas(areas)) (mixed[kind] ??= []).push(s)
        for (const [n, pct] of Object.entries(softBelow(values, areas))) (softer[kind] ??= {})[`${n || 'winner'}@${s}`] = pct
      }
    }
    names.forEach((n, i) => {
      const label = n || 'winner'
      for (const kind of CLARITY_KINDS) {
        const line = clarityLine(st, record, kind, n)
        if (!line.points.length) continue
        const dash: Dash | undefined = kind === 'body' ? 'dashed' : undefined
        specs.push({
          name: `${label} ${kind}`, data: line.points.map(([s, v]) => [s, round1(v)] as [number, number]), tone: RACER_TONES[i % 4], width: 2, dash, dots: line.points.length <= 40, group: n || 'winner', label,
          soft: line.points.filter(([s]) => (softer[kind] ?? {})[`${label}@${s}`] != null).map(([s, v]) => [s, round1(v)] as [number, number])
        })
      }
    })
    return { specs, softer, mixed }
  }
  for (const kind of CLARITY_KINDS) {
    const line = clarityLine(st, record, kind)
    if (!line.points.length) continue
    const soft = lineSofter(line)
    specs.push({
      name: kind, data: line.points.map(([s, v]) => [s, round1(v)] as [number, number]), tone: kind === 'face' ? 'text' : 'muted', width: 2, dash: kind === 'body' ? 'dashed' : undefined, dots: line.points.length <= 40, label: 'this run',
      soft: line.points.filter(([s]) => String(s) in soft).map(([s, v]) => [s, round1(v)] as [number, number])
    })
    if (Object.keys(soft).length) softer[kind] = soft
  }
  // the step-0 value of each kind (the pictures the model makes before any training) is the "no LoRA" reference
  for (const kind of CLARITY_KINDS) {
    const spec = specs.find((s) => s.name === kind)
    if (!spec || spec.data.length < 2) continue
    const zero = spec.data.find((p) => p[0] === 0)
    if (!zero) continue
    const first = spec.data[0][0]
    const last = spec.data[spec.data.length - 1][0]
    specs.push({ name: `${kind}, no LoRA`, data: [[first, round1(zero[1])], [last, round1(zero[1])]], tone: 'faint', width: 1, dash: 'dashed', flat: true, label: 'this run' })
  }
  return { specs, softer }
}

export interface ClarityNow {
  has: boolean
  face: number | null
  body: number | null
  step: number | null
}

/** The latest clarity (score cards): the newest probe that has one, else the end of the record's series. */
export function clarityNow(st: RunStatusData | null, record: RunRecord | null): ClarityNow {
  const rows = [...(st?.probes ?? [])].reverse()
  const pick = (kind: ClarityKind): [number | null, number | null] => {
    const r = rows.find((x) => finite(x[`${kind}_clarity`]))
    if (r) return [r[`${kind}_clarity`] as number, r.step]
    const s = record?.probes?.[`${kind}_clarity`]
    const last = s?.[s.length - 1]
    return last && finite(last[1]) ? [last[1], last[0]] : [null, null]
  }
  const [face, fs] = pick('face')
  const [body, bs] = pick('body')
  return { has: face != null || body != null, face, body, step: Math.max(fs ?? -1, bs ?? -1) >= 0 ? Math.max(fs ?? -1, bs ?? -1) : null }
}

/** The softer percent of one step of a kind in a run's chart answer, else null. */
export function softerAt(c: ClarityChart, kind: ClarityKind, step: number): number | null {
  return c.softer[kind]?.[String(step)] ?? null
}

// ---------- per-person table ----------

/** The clarity of one person's latest probe record, as table text ("-" when missing). */
export function personClarity(rec: ProbeRec | undefined): { face: string; body: string } {
  return { face: clarityText(rec?.face_clarity), body: clarityText(rec?.body_clarity) }
}

// ---------- pictures ----------

/** A picture's clarity for its caption ("clarity 31.2"), '' when not measured. */
export function pictureClarityText(i: { clarity?: number | null }): string {
  return finite(i.clarity) ? `clarity ${i.clarity.toFixed(1)}` : ''
}

// ---------- Compare ----------

/** The run's clarity series for Compare: its own answer first, else the scale answer's block. */
export function compareSeries(answer: StatusAnswer | null, block: ClarityCompare | null | undefined, id: string, kind: ClarityKind): number[][] {
  const own = clarityLine(answer?.status ?? null, answer?.record ?? null, kind).points
  if (own.length) return own
  const b = block?.runs?.[id]?.[`${kind}_clarity`]
  return Array.isArray(b) ? b.filter((p) => Array.isArray(p) && finite(p[0]) && finite(p[1])).map((p) => [p[0], p[1]]) : []
}

export interface CompareMarks {
  /** step -> run id -> percent below the crispest, by kind */
  soft: Record<ClarityKind, Record<string, Record<string, number>>>
  /** kind -> steps that are not comparable */
  mixed: Record<ClarityKind, number[]>
}

/** The softer and not-comparable marks of the response's `clarity` block (an absent block: none). */
export function compareMarks(block: ClarityCompare | null | undefined): CompareMarks {
  return {
    soft: { face: block?.soft?.face ?? {}, body: block?.soft?.body ?? {} },
    mixed: { face: block?.mixed?.face ?? [], body: block?.mixed?.body ?? [] }
  }
}

/** The steps and runs a chart of a kind marks as softer: [step, run id, percent], in step order. */
export function softerList(marks: CompareMarks, kind: ClarityKind): { step: number; id: string; pct: number }[] {
  const out: { step: number; id: string; pct: number }[] = []
  for (const [step, runs] of Object.entries(marks.soft[kind])) for (const [id, pct] of Object.entries(runs)) out.push({ step: Number(step), id, pct })
  return out.sort((a, b) => a.step - b.step || a.id.localeCompare(b.id))
}

/** The Compare chart kinds and what they read. */
export const CLARITY_COMPARE_KINDS: { id: 'clarity_face' | 'clarity_body'; kind: ClarityKind; title: string }[] = [
  { id: 'clarity_face', kind: 'face', title: 'Clarity (face)' },
  { id: 'clarity_body', kind: 'body', title: 'Clarity (body)' }
]

// ---------- the race table ----------

export interface RaceClarityCell {
  face: string
  body: string
  /** percent below the crispest at the configuration's row step, per kind */
  softer: Partial<Record<ClarityKind, number>>
  /** the row's step is one the configurations were measured at different sizes */
  mixed: Partial<Record<ClarityKind, boolean>>
}

/** One configuration's clarity cells of the race table (`status.race.clarity`): text, softer marks, not-comparable marks. */
export function raceClarityCell(rc: RaceClarity | null | undefined, name: string): RaceClarityCell {
  const row = rc?.rows?.[name]
  const step = row?.step
  const out: RaceClarityCell = { face: clarityText(row?.face), body: clarityText(row?.body), softer: {}, mixed: {} }
  if (step == null) return out
  for (const kind of CLARITY_KINDS) {
    const pct = rc?.soft?.[kind]?.[String(step)]?.[name]
    if (pct != null) out.softer[kind] = pct
    if (rc?.mixed?.[kind]?.includes(step)) out.mixed[kind] = true
  }
  return out
}

// ---------- Measure clarity ----------

export interface MeasureResult {
  ok?: boolean
  steps_measured: number
  pictures_measured: number
  pictures_missing: number
}

export function measureText(r: MeasureResult): string {
  const base = `Measured ${r.pictures_measured} ${r.pictures_measured === 1 ? 'picture' : 'pictures'} over ${r.steps_measured} probe ${r.steps_measured === 1 ? 'step' : 'steps'}`
  return r.pictures_missing > 0 ? `${base}. ${r.pictures_missing} ${r.pictures_missing === 1 ? 'picture was' : 'pictures were'} no longer on disk.` : `${base}.`
}

/** A race configuration's sub-run id is "<race id>~<name>": the server refuses it. */
const isConfigId = (id: string): boolean => /~[A-Za-z0-9_.+-]{1,40}$/.test(id)

/**
 * May the Measure clarity button show? A finished run (or a stopped / failed one) on this PC whose probes have no
 * clarity yet. Never for a running or queued run, a Fleet run (on an instance) or a race configuration's id.
 */
export function canMeasureClarity(answer: StatusAnswer | null, state: string | null): boolean {
  if (!answer || !state) return false
  if (state === 'running' || state === 'queued') return false
  if (answer.kind === 'fleet' || answer.kind === 'queue' || answer.remote || answer.canonical.startsWith('fleet:') || isConfigId(answer.canonical)) return false
  if (!answer.files) return false
  const rp = answer.record?.probes
  const probed = !!(answer.status?.probes?.length || rp?.combined?.length || rp?.face?.length || rp?.body?.length
    || Object.values(rp?.racers ?? {}).some((r) => r.combined?.length || r.face?.length || r.body?.length))
  return probed && !hasClarity(answer.status, answer.record)
}

/** Measure clarity: POST /api/v1/runs/{id}/clarity. A 409 (or any error) throws its own message. */
export async function measureClarity(id: string): Promise<MeasureResult> {
  return sendJson<MeasureResult>('POST', runPath(id, '/clarity'))
}

export function measureError(e: unknown): string {
  return e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed'
}

/** Compare: may this run's Measure clarity show (the same rules, from the slice's answer)? */
export function canMeasureInCompare(answer: StatusAnswer | null): boolean {
  return canMeasureClarity(answer, answer ? (answer.state === 'idle' ? 'stopped' : answer.state) : null)
}
