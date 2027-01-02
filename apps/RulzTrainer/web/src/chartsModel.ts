// The series and tables of the Charts view and the Overview's charts: built against the step, then (in Time mode)
// moved onto the run's clock. Ported from the classic Monitor (webui.py: probe_chart_series, sweep_*_series, poll()).
import type { ProbeRec, RunRecord, RunStatusData } from './runTypes'
import { ema, likenessNow, probeRacer, type Pt } from './statusModel'
import { clockPending, ClockSource, pickClock, remapPoints } from './xaxis'
import type { XMode } from './xaxis'

/** 'c1' and 'c2' are the guide's --chart-1 and --chart-2 (blue and orange): a run's own second and third line. */
export type Tone = 'text' | 'muted' | 'faint' | 'warn' | 'ok' | 'c1' | 'c2'
/** 'solid', 'dashed' and 'dotted' are ECharts' own; the others are Compare's run patterns (chartOptions.dashType). */
export type Dash = 'solid' | 'dashed' | 'dotted' | 'long' | 'short' | 'dashdot' | 'longdashdot'

export interface Spec {
  name: string
  /** [step, y] (or [seconds, y, step] once placed in Time mode). */
  data: number[][]
  tone: Tone
  /** A CSS colour (a token's value) that replaces the tone's: Compare's run colours. */
  color?: string
  width?: number
  dash?: Dash
  /** Dots only (a scatter series). */
  scatter?: boolean
  symbol?: 'circle' | 'diamond'
  /** Show a dot on every point (the classic does it for short series). */
  dots?: boolean
  yAxis?: 0 | 1
  /** The race configuration whose clock draws this line (null: the run's own). */
  group?: string | null
  /** A flat reference line of two points: its x range follows the other lines in Time mode. */
  flat?: boolean
  /** A ring around the best point (the likeness chart) or a pin (the sweep's best). */
  ring?: [number, number] | null
  pin?: [number, number] | null
  /** Amber rings around these points (the Clarity chart's softer checkpoints). */
  soft?: [number, number][] | null
  /** The name used in the "no training time" note when the line cannot be placed. */
  label?: string
}

export type Left = Partial<Record<'no_clock' | 'race_identity' | 'race_unsplit' | 'race_numbering' | 'race_sweeps', string[]>>

function leave(left: Left, kind: keyof Left, label: string): void {
  const l = (left[kind] ??= [])
  if (!l.includes(label)) l.push(label)
}

/** The series as they are drawn: in Time mode each moved onto its clock (lines with no usable clock are left out and named). */
export function placeSpecs(specs: Spec[], mode: XMode, src: ClockSource, left: Left): Spec[] {
  if (mode !== 'time') return specs
  const moved: Spec[] = []
  const xs: number[] = []
  for (const s of specs) {
    if (s.flat) continue
    const clock = pickClock(src, s.group ?? null)
    const data = remapPoints(s.data as Pt[], clock)
    if (s.data.length && !data.length && !clockPending(src, s.group ?? null)) leave(left, 'no_clock', s.label ?? s.name)
    const ring = s.ring ? remapPoints([s.ring], clock)[0] : null
    const pin = s.pin ? remapPoints([s.pin], clock)[0] : null
    const soft = s.soft?.length ? remapPoints(s.soft as Pt[], clock).map((p) => [p[0], p[1]] as [number, number]) : null
    if (data.length) {
      data.forEach((d) => xs.push(d[0]))
      moved.push({ ...s, data, ring: ring ? [ring[0], ring[1]] : null, pin: pin ? [pin[0], pin[1]] : null, soft })
    }
  }
  const flats: Spec[] = []
  for (const s of specs) {
    if (!s.flat) continue
    const ends = remapPoints(s.data as Pt[], pickClock(src, s.group ?? null))
    if (ends.length === 2) flats.push({ ...s, data: ends })
    else if (xs.length && s.data.length) flats.push({ ...s, data: [[Math.min(...xs), s.data[0][1], 0], [Math.max(...xs), s.data[0][1], 0]] })
  }
  return [...moved, ...flats]
}

/** The notes under a Time chart (one per line): what was left out and why. */
export function timeNotes(left: Left, raceKind: '' | 'relay' | 'parallel' | 'turns', raceNames: string): string[] {
  const out: string[] = []
  if (left.no_clock?.length) out.push(`No training time recorded (runs from before 4.10.0, or resumed from an older state): ${left.no_clock.join(', ')}`)
  if (left.race_identity?.length) out.push(`Identity similarity of a race is left out in Time mode (its samples do not say which configuration made them): ${left.race_identity.join(', ')}`)
  if (left.race_unsplit?.length) out.push(`Probes of a race that are not split by configuration are left out in Time mode: ${left.race_unsplit.join(', ')}`)
  if (left.race_numbering?.length) out.push('Loss and gradient norm of this race are left out in Time mode (the status does not say which step of the configuration training now they end at).')
  if (left.race_sweeps?.length) out.push(`Region sweeps of a race are left out in Time mode (their rows carry no configuration name): ${left.race_sweeps.join(', ')}`)
  if (raceKind === 'relay') out.push(`Relay race (${raceNames}): each configuration's time counts only its own turns, but the training behind its score also includes the turns of the leader it continued from.`)
  if (raceKind === 'parallel') out.push(`Parallel race (${raceNames}): every configuration's time is the shared step's time, so it cannot be compared with the time of a race whose configurations take turns.`)
  return out
}

export function raceKindOf(st: RunStatusData | null, record: RunRecord | null): '' | 'relay' | 'parallel' | 'turns' {
  const src = (st ?? record ?? {}) as Record<string, unknown>
  const cfg = ((record?.config ?? st?.config ?? {}) as Record<string, unknown>) ?? {}
  const racers = src.clock_racers
  const has = racers && typeof racers === 'object' && Object.keys(racers as object).length > 0
  if (!(cfg.race || has)) return ''
  if (cfg.race_follow) return 'relay'
  if (cfg.race_parallel || Object.values((racers ?? {}) as Record<string, { shared?: boolean }>).some((c) => c && c.shared)) return 'parallel'
  return 'turns'
}

// ---------- loss and gradient ----------

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** A race whose current configuration's own step is unknown: its loss and gradient cannot be put on a clock. */
export function unnumbered(st: RunStatusData | null): boolean {
  return !!st?.race?.names?.length && st.race_step == null
}

function numbered(values: (number | null)[] | undefined, end: number): Pt[] {
  const list = values ?? []
  const start = Math.max(0, end - list.length)
  const out: Pt[] = []
  list.forEach((v, i) => {
    if (finite(v)) out.push([start + i + 1, v])
  })
  return out
}

/** The step the loss and gradient lists end at: a race's own configuration step only in Time mode with per-configuration clocks (the classic's `race_own`). */
export function seriesEnd(st: RunStatusData | null, mode: XMode): number {
  const racers = st?.clock_racers
  const own = mode === 'time' && !!racers && typeof racers === 'object' && Object.keys(racers as object).length > 0 && Number.isInteger(st?.race_step)
  return (own ? st?.race_step : st?.step) ?? 0
}

export function lossSpecs(st: RunStatusData | null, smoothing: number, mode: XMode): Spec[] {
  const end = seriesEnd(st, mode)
  const raw = mode === 'time' && unnumbered(st) ? [] : numbered(st?.losses, end)
  const idRaw: Pt[] = (st?.id_losses ?? []).filter((p) => Array.isArray(p) && finite(p[1])).map((p) => [p[0], p[1]])
  const hideId = mode === 'time' && (unnumbered(st) || !!(st?.clock_racers && Object.keys(st.clock_racers as object).length))
  const specs: Spec[] = [
    { name: 'raw', data: raw, tone: 'faint', width: 1, label: 'loss' },
    { name: 'smoothed', data: ema(raw, smoothing), tone: 'c1', width: 2.5, label: 'loss' }
  ]
  if (idRaw.length && !hideId) specs.push({ name: 'id loss (smoothed)', data: ema(idRaw, smoothing), tone: 'muted', width: 1.5, dash: 'dashed', yAxis: 1, label: 'id loss' })
  return specs
}

const RATE_TONES: Tone[] = ['c1', 'c2', 'text', 'muted']

/** The learning rates a self-tuning optimizer adapts, one line per rate in a fixed order: by the configuration's own
 *  step in a race. [] until there are two readings. */
export function rateSpecs(st: RunStatusData | null): Spec[] {
  const labels = st?.lr_pools?.labels ?? []
  const rows = (st?.lr_pools?.rows ?? []).filter((r) => Array.isArray(r) && r.length === labels.length + 1 && r.every(finite))
  if (rows.length < 2) return []
  return labels.map((name, i) => ({
    name, data: rows.map((r) => [r[0], r[i + 1]]), tone: RATE_TONES[i % 4], dash: RACER_DASH[Math.floor(i / 4) % 3], width: 2, label: 'learning rate'
  }))
}

export interface GradSummary {
  now: string
  clipped: string
  nonFinite: number
}

export function gradSpecs(st: RunStatusData | null, smoothing: number, mode: XMode): Spec[] {
  const end = seriesEnd(st, mode)
  const list = st?.grad_norms ?? []
  const start = Math.max(0, end - list.length)
  const raw: Pt[] = []
  list.forEach((v, i) => {
    if (finite(v)) raw.push([start + i + 1, v])
  })
  const shown = mode === 'time' && unnumbered(st) ? [] : raw
  const specs: Spec[] = [
    { name: 'raw', data: shown, tone: 'faint', width: 1, label: 'gradient norm' },
    { name: 'smoothed', data: ema(shown, smoothing), tone: 'c1', width: 2.5, label: 'gradient norm' }
  ]
  const clip = st?.grad_clip
  if (finite(clip) && clip > 0 && shown.length) specs.push({ name: 'clip limit', data: [[shown[0][0], clip], [shown[shown.length - 1][0], clip]], tone: 'warn', width: 1, dash: 'dashed', flat: true })
  return specs
}

export function gradSummary(st: RunStatusData | null): GradSummary | null {
  const list = st?.grad_norms ?? []
  if (!list.some(finite)) return null
  const gn = st?.grad_norm
  const clip = st?.grad_clip
  const limit = finite(clip) ? clip : 0
  const hit = list.slice(-100).filter((v) => finite(v) && limit > 0 && limit < v).length
  return {
    now: finite(gn) ? `now ${Number(gn.toPrecision(3))}` : 'now not finite',
    clipped: limit > 0 ? `clipped in ${hit} of the last ${Math.min(100, list.length)} steps` : '',
    nonFinite: list.filter((v) => v == null).length
  }
}

// ---------- likeness ----------

export type Metric = 'combined' | 'face' | 'body'

const probeNum = (r: ProbeRec, ...keys: string[]): number | null => {
  for (const k of keys) {
    const v = r[k]
    if (finite(v)) return v
  }
  return null
}

const probePts = (rows: ProbeRec[], ...keys: string[]): Pt[] => {
  const out: Pt[] = []
  for (const r of rows) {
    const v = probeNum(r, ...keys)
    if (v != null) out.push([r.step, Math.round(v * 10) / 10])
  }
  return out
}

export function probePeople(probes: ProbeRec[], st: RunStatusData | null): string[] {
  const keys = new Set<string>()
  for (const p of probes) {
    const people = p.people
    if (people && typeof people === 'object') Object.keys(people as object).forEach((k) => keys.add(k))
  }
  if (keys.size) Object.keys(((st?.likeness as { people?: Record<string, unknown> } | null)?.people ?? {})).forEach((k) => keys.add(k))
  return [...keys]
}

const RACER_TONES: Tone[] = ['text', 'warn', 'ok', 'muted']
const RACER_DASH: Dash[] = ['solid', 'dashed', 'dotted']

export function likenessSpecs(st: RunStatusData | null, record: RunRecord | null, shown: Set<Metric>, bestRing: boolean): Spec[] {
  const rows = st?.probes ?? []
  const names = st?.race?.names ?? []
  if (rows.length) {
    if (!names.length && probePeople(rows, st).length) {
      const specs: Spec[] = [{ name: 'Run (weakest)', data: probePts(rows, 'combined_ema'), tone: 'text', width: 3, label: 'this run' }]
      probePeople(rows, st).forEach((p, i) => {
        const data: Pt[] = []
        for (const r of rows) {
          const v = ((r.people as Record<string, { combined_ema?: number }> | undefined)?.[p])?.combined_ema
          if (finite(v)) data.push([r.step, Math.round(v * 10) / 10])
        }
        specs.push({ name: p, data, tone: RACER_TONES[(i + 1) % 4], dash: RACER_DASH[Math.floor((i + 1) / 4) % 3], width: 1.5, label: 'this run' })
      })
      return specs
    }
    if (!names.length) {
      const combined = probePts(rows, 'combined_ema')
      let best: [number, number] | null = null
      const lk = st?.likeness
      if (finite(lk?.best) && finite(lk?.best_step)) best = [lk.best_step, lk.best]
      else for (const [s, v] of combined) if (!best || v > best[1]) best = [s, v]
      const specs: Spec[] = [
        { name: 'face (probe)', data: probePts(rows, 'face_norm', 'face'), tone: 'faint', scatter: true, label: 'this run' },
        { name: 'body (probe)', data: probePts(rows, 'body_norm', 'body'), tone: 'faint', scatter: true, symbol: 'diamond', label: 'this run' },
        { name: 'face', data: probePts(rows, 'face_norm_ema', 'face_ema'), tone: 'c1', width: 2, label: 'this run' },
        { name: 'body', data: probePts(rows, 'body_norm_ema', 'body_ema'), tone: 'c2', width: 2, dash: 'dashed', label: 'this run' }
      ]
      const gold = probePts(rows, 'gold_norm_ema', 'gold_ema')
      if (gold.length) specs.push({ name: 'gold face', data: gold, tone: 'ok', width: 1.5, dash: 'dashed', label: 'this run' })
      specs.push({ name: 'combined', data: combined, tone: 'text', width: 3, dots: combined.length <= 60, ring: bestRing ? best : null, label: 'this run' })
      return specs
    }
    // a race: one colour per configuration; combined thick, face solid, body dashed; the winner's probes after the race
    const by = new Map<string, ProbeRec[]>()
    for (const r of rows) {
      const n = probeRacer(r, names)
      by.set(n, [...(by.get(n) ?? []), r])
    }
    const specs: Spec[] = []
    const order = [...names.filter((n) => by.has(n)), ...(by.has('') ? [''] : [])]
    order.forEach((n, i) => {
      const label = n || 'winner'
      const g = by.get(n) ?? []
      const tone = RACER_TONES[i % 4]
      const dash = RACER_DASH[Math.floor(i / 4) % 3]
      const lines: [Metric, string[], number, Dash | undefined][] = [
        ['combined', ['combined_ema'], 3, undefined], ['face', ['face_norm_ema', 'face_ema'], 1.5, undefined], ['body', ['body_norm_ema', 'body_ema'], 1.5, 'dashed']
      ]
      for (const [m, keys, width, d] of lines) {
        if (!shown.has(m)) continue
        specs.push({ name: `${label} ${m}`, data: probePts(g, ...keys), tone, width, dash: d ?? dash, group: n || 'winner', label })
      }
    })
    return specs
  }
  const s = record?.probes
  if (s && (s.combined?.length || s.face?.length)) {
    const tidy = (p?: [number, number][]): Pt[] => (p ?? []).map((x) => [x[0], x[1]] as Pt)
    const specs: Spec[] = []
    if (s.racers && Object.keys(s.racers).length) {
      Object.entries(s.racers).forEach(([name, r], i) => {
        specs.push({ name: `${name} combined`, data: tidy(r.combined), tone: RACER_TONES[i % 4], width: 3, dash: RACER_DASH[Math.floor(i / 4) % 3], group: name, label: name })
      })
      return specs
    }
    let best: [number, number] | null = null
    for (const [st0, v] of tidy(s.combined)) if (!best || v > best[1]) best = [st0, v]
    if (s.face?.length) specs.push({ name: 'face', data: tidy(s.face), tone: 'c1', width: 2, label: 'this run' })
    if (s.body?.length) specs.push({ name: 'body', data: tidy(s.body), tone: 'c2', width: 2, dash: 'dashed', label: 'this run' })
    specs.push({ name: 'combined', data: tidy(s.combined), tone: 'text', width: 3, ring: bestRing ? best : null, label: 'this run' })
    return specs
  }
  return []
}

export interface Chip {
  label: string
  value: string
  warn?: boolean
}

const f1 = (v: number | null | undefined): string => (v == null || !Number.isFinite(v) ? 'n/a' : `${v.toFixed(1)}%`)
const sgn1 = (v: number): string => `${v >= 0 ? '+' : '-'}${Math.abs(v).toFixed(1)}`

/** The chips over the likeness chart: step, scores, best, the controller's state. */
export function probeChips(st: RunStatusData | null): Chip[] {
  const probes = st?.probes ?? []
  const last = probes[probes.length - 1]
  if (!last) return []
  const lk = (st?.likeness ?? {}) as Record<string, unknown>
  const best = likenessNow(st, null) // (the Overview's best: a race has no best of the controller's own)
  const people = probePeople(probes, st).length > 0
  const normed = finite(last.face_norm_ema) || finite(last.body_norm_ema)
  const face = normed ? last.face_norm_ema : last.face_ema
  const body = normed ? last.body_norm_ema : last.body_ema
  const out: Chip[] = [
    { label: 'Step', value: Math.round(last.step).toLocaleString('en-US') },
    { label: people ? 'Combined (weakest)' : 'Combined', value: f1(last.combined_ema as number | null) },
    { label: people ? 'Face (weakest)' : 'Face', value: f1(face as number | null) }
  ]
  const gold = probeNum(last, 'gold_norm_ema', 'gold_ema')
  if (gold != null) out.push({ label: `${String(last.gold_name ?? 'Gold')} face${last.gold_select ? ' (in charge)' : ''}`, value: f1(gold) })
  out.push({ label: people ? 'Body (weakest)' : 'Body', value: f1(body as number | null) })
  out.push({ label: 'Best', value: best.best == null ? 'n/a' : `${best.best.toFixed(1)}%${best.bestStep != null ? ` at step ${Math.round(best.bestStep).toLocaleString('en-US')}` : ''}` })
  if (finite(lk.since_improve)) out.push({ label: 'Since best', value: `${lk.since_improve} ${lk.since_improve === 1 ? 'probe' : 'probes'}` })
  if (finite(lk.lr_factor)) out.push({ label: 'Learning rate', value: `x${(lk.lr_factor as number).toFixed(2)}` })
  if (finite(lk.face_bias)) out.push({ label: 'Face bias', value: `${(lk.face_bias as number) >= 0 ? '+' : '-'}${Math.abs(lk.face_bias as number).toFixed(2)}` })
  if (lk.stopped) out.push({ label: 'Early stop', value: 'stopped', warn: true })
  const rc = st?.reward_change
  if (Array.isArray(rc) && rc.length) {
    const r = rc[rc.length - 1] as (number | null)[]
    if (finite(r[1])) {
      const parts = ([['face', 3], ['body', 4]] as const).filter(([, i]) => finite(r[i])).map(([k, i]) => `${k} ${sgn1(r[i] as number)}`).join(', ')
      out.push({ label: 'Likeness since reward stage began', value: `${sgn1(r[1])} points${parts ? ` (${parts})` : ''}` })
    }
    out.push({ label: 'Pictures changed', value: f1(r[2]) })
  }
  return out
}

export interface PersonRow {
  name: string
  weakest: boolean
  combined: string
  face: string
  body: string
  best: string
  bestStep: string
  file: string
  /** Clarity of the person's latest probe ("-" when not measured). */
  clarityFace: string
  clarityBody: string
}

export function peopleRows(st: RunStatusData | null, job: string): PersonRow[] {
  const probes = st?.probes ?? []
  const keys = probePeople(probes, st)
  if (!keys.length) return []
  const lastWith = [...probes].reverse().find((p) => p.people && typeof p.people === 'object' && Object.keys(p.people as object).length)
  const states = ((st?.likeness as { people?: Record<string, { best?: number; best_step?: number }>; weakest?: string } | null)?.people ?? {})
  const weakest = (lastWith?.weakest as string | undefined) ?? (st?.likeness as { weakest?: string } | null)?.weakest
  const now = (v: unknown): string => (finite(v) ? `${v.toFixed(1)}%` : '-')
  return keys.map((k) => {
    const rec = ((lastWith?.people as Record<string, ProbeRec> | undefined)?.[k]) ?? ({} as ProbeRec)
    const s = states[k] ?? {}
    const normed = finite(rec.face_norm_ema) || finite(rec.body_norm_ema)
    return {
      name: k, weakest: k === weakest, combined: now(rec.combined_ema), face: now(normed ? rec.face_norm_ema : rec.face_ema), body: now(normed ? rec.body_norm_ema : rec.body_ema),
      best: f1(s.best), bestStep: s.best == null || s.best_step == null ? '-' : Math.round(s.best_step).toLocaleString('en-US'),
      file: s.best != null && job ? `${job}_best_${k}.safetensors` : '-',
      clarityFace: finite(rec.face_clarity) ? rec.face_clarity.toFixed(1) : '-',
      clarityBody: finite(rec.body_clarity) ? rec.body_clarity.toFixed(1) : '-'
    }
  })
}

export interface BleedRow {
  pair: string
  raw: string
  change: string
}

export function bleedRows(rec: ProbeRec | undefined): BleedRow[] {
  const bleed = (rec?.bleed ?? {}) as Record<string, unknown>
  return Object.entries(bleed).map(([pair, v]) => {
    const o = (v && typeof v === 'object' ? v : { raw: v }) as { raw?: number | null; step0?: number | null }
    const [a, b] = pair.split('>')
    return {
      pair: `${a} > ${b ?? ''}`,
      raw: finite(o.raw) ? `${o.raw.toFixed(1)}%` : 'n/a',
      change: finite(o.raw) && finite(o.step0) ? `${o.raw - o.step0 >= 0 ? '+' : '-'}${Math.abs(o.raw - o.step0).toFixed(1)} points` : '-'
    }
  })
}

// ---------- identity similarity (face_scores) ----------

interface FaceScore {
  step: number
  prompt_index: number
  combined_norm?: number | null
  combined_percent?: number | null
  face_norm?: number | null
  percent?: number | null
  body_norm?: number | null
  body_percent?: number | null
  skipped?: boolean
}

export function identitySpecs(st: RunStatusData | null): Spec[] {
  const fs = (st?.face_scores ?? []) as FaceScore[]
  if (!fs.length) return []
  const normalized = fs.some((s) => s.combined_norm != null)
  const pick = (s: FaceScore, n: 'combined' | 'face' | 'body'): number | null => {
    const v = n === 'combined' ? (normalized ? s.combined_norm : s.combined_percent) : n === 'face' ? (normalized ? s.face_norm : s.percent) : normalized ? s.body_norm : s.body_percent
    return finite(v) ? v : null
  }
  const perStep = new Map<number, Record<'combined' | 'face' | 'body', number[]>>()
  const byPrompt = new Map<number, Pt[]>()
  for (const s of fs) {
    const d = perStep.get(s.step) ?? { combined: [], face: [], body: [] }
    perStep.set(s.step, d)
    for (const k of ['combined', 'face', 'body'] as const) {
      const v = pick(s, k)
      if (v != null) d[k].push(v)
    }
    const c = pick(s, 'combined')
    if (c != null) byPrompt.set(s.prompt_index, [...(byPrompt.get(s.prompt_index) ?? []), [s.step, Math.round(c * 10) / 10]])
  }
  const specs: Spec[] = []
  const steps = [...perStep.keys()].sort((a, b) => a - b)
  ;([['combined', 'text', 3, undefined], ['face', 'warn', 2, undefined], ['body', 'muted', 2, 'dashed']] as const).forEach(([k, tone, width, dash]) => {
    const data: Pt[] = steps.filter((s) => perStep.get(s)![k].length).map((s) => {
      const v = perStep.get(s)![k]
      return [s, Math.round((v.reduce((a, b) => a + b, 0) / v.length) * 10) / 10] as Pt
    })
    if (data.length) specs.push({ name: `mean ${k}`, data, tone, width, dash, dots: true, label: 'identity similarity' })
  })
  ;[...byPrompt.entries()].sort((a, b) => a[0] - b[0]).forEach(([k, data]) => specs.push({ name: `prompt ${k + 1}`, data, tone: 'faint', width: 1, label: 'identity similarity' }))
  const ref = st?.face_ref_similarity
  const xs = [...byPrompt.values()].flatMap((v) => v.map((p) => p[0]))
  if (specs.length && (normalized || finite(ref))) {
    const level = normalized ? 100 : (ref as number) * 100
    specs.push({ name: normalized ? 'your references' : 'face reference self-similarity', data: [[Math.min(...(xs.length ? xs : [0])), level], [Math.max(...(xs.length ? xs : [1])), level]], tone: 'ok', width: 1, dash: 'dashed', flat: true })
  }
  return specs
}

export function identityChips(st: RunStatusData | null): Chip[] {
  const fs = (st?.face_scores ?? []) as FaceScore[]
  if (!fs.length) return []
  const normalized = fs.some((s) => s.combined_norm != null)
  const latestStep = Math.max(...fs.map((s) => s.step))
  const latest = fs.filter((s) => s.step === latestStep)
  const vals = (n: 'combined' | 'face' | 'body'): number[] =>
    latest.map((s) => (n === 'combined' ? (normalized ? s.combined_norm : s.combined_percent) : n === 'face' ? (normalized ? s.face_norm : s.percent) : normalized ? s.body_norm : s.body_percent)).filter(finite)
  const avg = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length
  const out: Chip[] = [{ label: 'Step', value: Math.round(latestStep).toLocaleString('en-US') }]
  const cv = vals('combined')
  if (cv.length) out.push({ label: 'Combined', value: `${avg(cv).toFixed(1)}%` })
  const fv = vals('face')
  const unscored = latest.filter((s) => s.skipped).length
  let faceTxt = fv.length ? `${avg(fv).toFixed(1)}% (${fv.length} of ${latest.length} with a face)` : `no face in ${latest.length} sample(s)`
  if (unscored) faceTxt += `, ${unscored} left unscored (two faces or a tiny one)`
  out.push({ label: 'Face', value: faceTxt, warn: !fv.length })
  if (st?.body_refs) {
    const bv = vals('body')
    out.push({ label: 'Body', value: bv.length ? `${avg(bv).toFixed(1)}% (${bv.length} of ${latest.length} with a person)` : 'no usable person', warn: !bv.length })
  }
  if (finite(st?.face_ref_similarity)) out.push({ label: 'Face refs alike', value: `${((st?.face_ref_similarity as number) * 100).toFixed(1)}%` })
  if (finite(st?.body_ref_similarity)) out.push({ label: 'Body refs alike', value: `${((st?.body_ref_similarity as number) * 100).toFixed(1)}%` })
  return out
}

// ---------- region sweeps ----------

export const SWEEP_REGIONS = ['subject', 'face', 'hair', 'skin', 'clothes', 'background'] as const
export type SweepRegion = (typeof SWEEP_REGIONS)[number]
export const REGION_LABEL: Record<SweepRegion, string> = {
  subject: 'Subject (face, hair and skin)', face: 'Face', hair: 'Hair', skin: 'Skin', clothes: 'Clothes', background: 'Background'
}
const REGION_TONE: Record<SweepRegion, Tone> = { face: 'warn', hair: 'muted', skin: 'ok', clothes: 'faint', background: 'faint', subject: 'text' }
const REGION_DASH: Record<SweepRegion, Dash> = { face: 'solid', hair: 'solid', skin: 'solid', clothes: 'dashed', background: 'dotted', subject: 'solid' }

interface SweepRow {
  step: number
  train?: Record<string, number | null> | null
  held?: Record<string, number | null> | null
}

export interface SweepSource {
  step?: number
  line?: string
  history?: SweepRow[]
  best?: [number, number] | null
  config?: string
  index?: number
  dropped?: boolean
  finished?: boolean
  failed?: boolean
}

export function sweepConfigs(st: RunStatusData | null): SweepSource[] {
  const configs = ((st?.region_sweep_race as { configs?: SweepSource[] } | null)?.configs ?? []).slice()
  return configs.sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
}

export function configLabel(c: SweepSource): string {
  const flags = (['dropped', 'finished', 'failed'] as const).filter((k) => c[k])
  return `${c.config ?? `Configuration ${c.index ?? 0}`}${flags.length ? ` (${flags.join(', ')})` : ''}`
}

export function sweepGapSpecs(history: SweepRow[]): Spec[] {
  const specs: Spec[] = []
  for (const r of SWEEP_REGIONS) {
    const data: Pt[] = history
      .filter((h) => finite(h.train?.[r]) && finite(h.held?.[r]))
      .map((h) => [h.step, Math.round(100 * ((h.train![r] as number) - (h.held![r] as number)) * 10) / 10] as Pt)
    if (data.length) specs.push({ name: r, data, tone: REGION_TONE[r], dash: REGION_DASH[r], width: r === 'subject' ? 3 : 1.5, dots: data.length < 60, label: 'this run' })
  }
  return specs
}

/** Each racer's subject gap: training minus held-out, in points. */
export function raceGapSpecs(configs: SweepSource[]): Spec[] {
  return raceSweepSpecs(configs, (h) => (finite(h.train?.subject) && finite(h.held?.subject) ? (h.train!.subject as number) - (h.held!.subject as number) : null))
}

/** Each racer's held-out subject score: the share of its starting error gone on the held-out photos, in percent. A dropped
 *  racer keeps its own look here, so every racer can be told apart. */
export function raceHeldSpecs(configs: SweepSource[]): Spec[] {
  return raceSweepSpecs(configs, (h) => (finite(h.held?.subject) ? (h.held!.subject as number) : null), false)
}

function raceSweepSpecs(configs: SweepSource[], value: (row: SweepRow) => number | null, greyDropped = true): Spec[] {
  const specs: Spec[] = []
  configs.forEach((c, i) => {
    const data: Pt[] = []
    for (const h of c.history ?? []) {
      const v = value(h)
      if (v != null) data.push([h.step, Math.round(100 * v * 10) / 10])
    }
    if (data.length) specs.push({ name: configLabel(c), data, tone: greyDropped && c.dropped ? 'faint' : RACER_TONES[i % 4], dash: RACER_DASH[Math.floor(i / 4) % 3], width: 2, dots: true, group: c.config ?? null, label: configLabel(c) })
  })
  return specs
}

export function sweepRegionSpecs(history: SweepRow[], region: SweepRegion, best: [number, number] | null | undefined, group: string | null): Spec[] {
  const specs: Spec[] = []
  for (const [key, name] of [['train', 'training'], ['held', 'held-out']] as const) {
    const data: Pt[] = history.filter((h) => finite(h[key]?.[region])).map((h) => [h.step, Math.round(100 * (h[key]![region] as number) * 10) / 10] as Pt)
    if (!data.length) continue
    specs.push({
      name, data, tone: key === 'train' ? REGION_TONE[region] : 'faint', dash: key === 'held' ? 'dashed' : 'solid', width: 2, dots: data.length < 60, group,
      pin: key === 'held' && region === 'subject' && best ? [best[1], Math.round(100 * best[0] * 10) / 10] : null, label: group ?? 'this run'
    })
  }
  return specs
}

// ---------- tables ----------

export interface Column {
  key: string
  label: string
  align?: 'left' | 'right'
  sortable?: boolean
}

export const LOSS_WATCH_COLUMNS: Column[] = [
  { key: 'image', label: 'image', align: 'left', sortable: true }, { key: 'verdict', label: 'verdict', align: 'left', sortable: true },
  { key: 'residual', label: 'residual (epoch)', sortable: true }, { key: 'ema', label: 'residual EMA', sortable: true },
  { key: 'trend', label: 'trend %', sortable: true }, { key: 'multiplier', label: 'lr x', sortable: true }, { key: 'seen', label: 'seen', sortable: true }
]

export const REGION_WATCH_COLUMNS: Column[] = [
  { key: 'image', label: 'image', align: 'left', sortable: true }, { key: 'background', label: 'background vs subject', sortable: true },
  { key: 'clothes', label: 'clothes vs subject', sortable: true }, { key: 'sweep_background', label: 'background (sweep)', sortable: true },
  { key: 'sweep_clothes', label: 'clothes (sweep)', sortable: true }, { key: 'weights', label: 'steered weights', align: 'left' },
  { key: 'cells', label: 'cells: face / hair / skin / clothes / background', align: 'left' }, { key: 'seen', label: 'seen', sortable: true }
]

export type TableRow = Record<string, unknown>

export function sortRows(rows: TableRow[], key: string | null, desc: boolean): TableRow[] {
  if (!key) return rows
  const num = (v: unknown): number | null => {
    if (typeof v === 'number') return Number.isFinite(v) ? v : null
    if (typeof v === 'string') {
      const n = Number(v.replace(/[^0-9.+-eE]/g, ''))
      return v.trim() !== '' && Number.isFinite(n) && /\d/.test(v) ? n : null
    }
    return null
  }
  const out = rows.slice()
  out.sort((a, b) => {
    const x = a[key]
    const y = b[key]
    const nx = num(x)
    const ny = num(y)
    let c: number
    if (nx != null && ny != null) c = nx - ny
    else if (nx != null) c = -1
    else if (ny != null) c = 1
    else c = String(x ?? '').localeCompare(String(y ?? ''))
    return desc ? -c : c
  })
  return out
}

export const PAGE_SIZE = 15

export function pageOf<T>(rows: T[], page: number): { rows: T[]; pages: number; page: number } {
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const p = Math.min(Math.max(0, page), pages - 1)
  return { rows: rows.slice(p * PAGE_SIZE, (p + 1) * PAGE_SIZE), pages, page: p }
}

/** The line over the loss-watch table. */
export function lossWatchLine(lw: { epoch?: number; step?: number; counts?: Record<string, number>; median?: number | null; active?: number; total?: number } | null | undefined): string {
  if (!lw) return ''
  if (lw.median == null) return `Epoch ${lw.epoch}: waiting for the first epoch`
  const counts = Object.entries(lw.counts ?? {}).map(([k, v]) => `${k} ${v}`).join(', ')
  return `Epoch ${lw.epoch} (step ${lw.step}): ${counts} | median residual ${lw.median.toFixed(3)} | ${lw.active}/${lw.total} images active`
}
