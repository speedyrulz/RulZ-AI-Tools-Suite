// What the run page derives from a status answer: live diffs, chart series, the key numbers, the banners and the
// race strip. Plain functions (tested); the pages only draw them. Ported from the classic Monitor's poll().
import type {
  GpuInfo, GpusData, LikenessState, ProbeRec, RaceState, RecordSeries, RunRecord, RunStatusData, StatusAnswer, StatusDiff, StatusRest
} from './runTypes'
import type { Machine } from './types'
import { durationText, fourDecimals, groupInt, oneDecimal, sciShort, sciText, wholePercent } from './format'

export type Pt = [number, number]

// ---------- live diffs (run.status) ----------

/** The contract's diff over status.json's top-level keys: set, drop, slide (a capped list moved on). */
export function applyDiff(status: RunStatusData | null, diff: StatusDiff): RunStatusData {
  const out: RunStatusData = { ...(status ?? {}) }
  for (const [k, v] of Object.entries(diff.set ?? {})) out[k] = v
  for (const k of diff.drop ?? []) delete out[k]
  for (const [k, s] of Object.entries(diff.slide ?? {})) {
    const old = Array.isArray(out[k]) ? (out[k] as unknown[]) : []
    out[k] = old.slice(Math.max(0, s.drop)).concat(s.append ?? [])
  }
  return out
}

/** A run.status event applied to what the page holds. `ids` are the ids that name this run (the page's and the canonical one). */
export function applyStatusEvent(answer: StatusAnswer | null, data: unknown, ids: Set<string>): StatusAnswer | null {
  if (!data || typeof data !== 'object') return answer
  const d = data as { id?: string; full?: StatusAnswer; diff?: StatusDiff; rest?: StatusRest; missing?: boolean }
  if (d.missing) {
    // An unreadable run: nothing to show from status.json, the record (if any) stays.
    if (answer && d.id && (ids.has(d.id) || d.id === answer.canonical || d.id === answer.id)) return { ...answer, status: null }
    return answer
  }
  if (d.full && typeof d.full === 'object') {
    if (d.id && !ids.has(d.id) && !ids.has(d.full.canonical) && !ids.has(d.full.id)) return answer
    return d.full
  }
  if (d.diff && answer && d.id && (ids.has(d.id) || d.id === answer.canonical || d.id === answer.id)) {
    return { ...answer, ...(d.rest ?? {}), status: applyDiff(answer.status, d.diff) }
  }
  return answer
}

// ---------- loss ----------

export function ema(points: Pt[], alpha: number): Pt[] {
  const out: Pt[] = []
  let e: number | null = null
  for (const [x, v] of points) {
    e = e == null ? v : alpha * e + (1 - alpha) * v
    out.push([x, e])
  }
  return out
}

export interface LossSeries {
  raw: Pt[]
  smooth: Pt[]
  id: Pt[]
}

/** The retained losses numbered backward from the current step, smoothed as the classic does (EMA from the first value). */
export function lossSeries(st: RunStatusData | null, smoothing: number): LossSeries {
  const losses = st?.losses ?? []
  const step = st?.step ?? 0
  const start = Math.max(0, step - losses.length)
  const raw: Pt[] = []
  losses.forEach((v, i) => {
    if (v != null && Number.isFinite(v)) raw.push([start + i + 1, v])
  })
  const idRaw: Pt[] = (st?.id_losses ?? []).filter((p) => Array.isArray(p) && Number.isFinite(p[1])).map((p) => [p[0], p[1]])
  return { raw, smooth: ema(raw, smoothing), id: ema(idRaw, smoothing) }
}

// ---------- likeness ----------

export interface LikenessLines {
  combined: Pt[]
  face: Pt[]
  body: Pt[]
  faceDots: Pt[]
  bodyDots: Pt[]
  gold: Pt[]
}

export interface Racer extends LikenessLines {
  name: string
}

export interface LikenessChart extends LikenessLines {
  racers: Racer[]
  best: { step: number; score: number } | null
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

function pts(rows: ProbeRec[], pick: (r: ProbeRec) => number | null | undefined): Pt[] {
  const out: Pt[] = []
  for (const r of rows) {
    const v = num(pick(r))
    if (v != null) out.push([r.step, v])
  }
  return out
}

function linesOf(rows: ProbeRec[]): LikenessLines {
  return {
    combined: pts(rows, (r) => r.combined_ema),
    face: pts(rows, (r) => r.face_norm_ema ?? r.face_ema),
    body: pts(rows, (r) => r.body_norm_ema ?? r.body_ema),
    faceDots: pts(rows, (r) => r.face_norm ?? r.face),
    bodyDots: pts(rows, (r) => r.body_norm ?? r.body),
    gold: pts(rows, (r) => r.gold_norm_ema ?? r.gold_ema)
  }
}

const RACE_IMAGE = /^(?<name>.+?)_step(?<step>\d{6})_(?<rest>.+)\.png$/

/** Which race configuration a probe belongs to: its images carry the name as a prefix. "" is a probe outside the race. */
export function probeRacer(rec: ProbeRec, names: string[]): string {
  for (const p of rec.images ?? []) {
    const base = p.split(/[\\/]/).pop() ?? ''
    const m = RACE_IMAGE.exec(base)
    if (m?.groups && names.includes(m.groups.name)) return m.groups.name
  }
  return ''
}

const EMPTY_LINES: LikenessLines = { combined: [], face: [], body: [], faceDots: [], bodyDots: [], gold: [] }

function bestOf(points: Pt[]): { step: number; score: number } | null {
  let best: { step: number; score: number } | null = null
  for (const [s, v] of points) if (!best || v > best.score) best = { step: s, score: v }
  return best
}

/** The likeness chart's lines from status.json's probes, or from the record's kept series when the folder is gone. */
export function likenessChart(st: RunStatusData | null, record: RunRecord | null): LikenessChart {
  const rows = st?.probes ?? []
  if (rows.length) {
    const names = st?.race?.names ?? []
    const lines = linesOf(rows)
    const racers: Racer[] = []
    if (names.length) {
      const by = new Map<string, ProbeRec[]>()
      rows.forEach((r) => {
        const n = probeRacer(r, names)
        by.set(n, [...(by.get(n) ?? []), r])
      })
      for (const n of [...names, '']) {
        const g = by.get(n)
        if (g) racers.push({ name: n || 'winner', ...linesOf(g) })
      }
    }
    const lk = st?.likeness
    const best = lk && num(lk.best) != null && num(lk.best_step) != null ? { step: lk.best_step as number, score: lk.best as number } : bestOf(lines.combined)
    return { ...lines, racers, best }
  }
  const series: RecordSeries | undefined = record?.probes
  if (series && (series.combined?.length || series.face?.length)) {
    const tidy = (p?: [number, number][]): Pt[] => (p ?? []).map((x) => [x[0], x[1]] as Pt)
    const racers: Racer[] = Object.entries(series.racers ?? {}).map(([name, s]) => ({
      name, ...EMPTY_LINES, combined: tidy(s.combined), face: tidy(s.face), body: tidy(s.body)
    }))
    const combined = tidy(series.combined)
    return { ...EMPTY_LINES, combined, face: tidy(series.face), body: tidy(series.body), racers, best: bestOf(combined) }
  }
  return { ...EMPTY_LINES, racers: [], best: null }
}

// ---------- the key numbers ----------

export interface LikenessNow {
  has: boolean
  combined: number | null
  face: number | null
  body: number | null
  best: number | null
  bestStep: number | null
  /** The 0-100 scale is the normalized one (0 = a stranger, 100 = the references). */
  normalized: boolean
}

export function likenessNow(st: RunStatusData | null, record: RunRecord | null): LikenessNow {
  const rows = st?.probes ?? []
  const last: ProbeRec | undefined = rows[rows.length - 1]
  const lk: LikenessState = st?.likeness ?? {}
  if (last) {
    const normed = num(last.face_norm_ema) != null || num(last.body_norm_ema) != null
    return {
      has: true,
      combined: num(last.combined_ema),
      face: num(normed ? last.face_norm_ema : last.face_ema),
      body: num(normed ? last.body_norm_ema : last.body_ema),
      best: num(lk.best) ?? bestOf(pts(rows, (r) => r.combined_ema))?.score ?? null,
      bestStep: num(lk.best_step) ?? bestOf(pts(rows, (r) => r.combined_ema))?.step ?? null,
      normalized: normed
    }
  }
  const s = record?.probes
  const lastOf = (p?: [number, number][]): number | null => (p && p.length ? num(p[p.length - 1][1]) : null)
  const best = bestOf((s?.combined ?? []).map((p) => [p[0], p[1]] as Pt))
  if (s && (s.combined?.length || s.face?.length)) {
    return { has: true, combined: lastOf(s.combined), face: lastOf(s.face), body: lastOf(s.body), best: best?.score ?? null, bestStep: best?.step ?? null, normalized: record?.identity?.normalized ?? true }
  }
  return { has: false, combined: null, face: null, body: null, best: null, bestStep: null, normalized: true }
}

export interface Numbers {
  step: string
  of: string
  pct: number | null
  loss: string
  lossSub: string
  lr: string
  lrSub: string
  stage: string
  stageSub: string
}

/** The Monitor's tiles: stage, step, loss, learning rate (time left sits in the progress row). */
/**
 * A stage that counts its own work (pictures cached, prompts encoded): the status's step and total are those counts, not
 * training steps, so no page may call them "Step n of m" or move the training bar by them. Null for any other stage.
 */
export function ownCountLabel(stage: string | null | undefined): string | null {
  const s = (stage ?? '').toLowerCase()
  if (!s.startsWith('caching')) return null
  if (s.includes('latent') || s.includes('picture') || s.includes('image')) return 'Caching pictures'
  if (s.includes('text') || s.includes('prompt') || s.includes('embedding')) return 'Caching prompts'
  return 'Caching'
}

/** "Caching pictures 3 of 62" for a counting stage (with the numbers when it has them), else null. */
export function ownCountText(stage: string | null | undefined, step: number | null | undefined, total: number | null | undefined): string | null {
  const label = ownCountLabel(stage)
  if (!label) return null
  return total ? `${label} ${groupInt(step ?? 0)} of ${groupInt(total)}` : label
}

export function keyNumbers(st: RunStatusData | null, activity: { since?: number | null; frac?: number | null } | null, working: string): Numbers {
  const step = st?.step ?? 0
  const total = st?.total ?? 0
  const own = ownCountText(st?.stage, step, total)
  const stageSub: string[] = own ? [own] : []
  if (activity && activity.since != null) stageSub.push(`for ${durationText(activity.since)}`)
  if (activity && activity.frac != null) stageSub.push(`${Math.round(activity.frac * 100)}% done`)
  if (st?.resolution) stageSub.push(`resolution ${st.resolution}`)
  return {
    step: own ? '-' : groupInt(step),
    of: own ? '' : total ? `of ${groupInt(total)}` : '',
    pct: own ? null : total ? wholePercent(step / total) : null,
    loss: fourDecimals(st?.loss),
    lossSub: st?.loss != null ? `average ${fourDecimals(st.avg_loss ?? 0)}` : '',
    lr: sciText(st?.lr),
    lrSub: working,
    stage: String(st?.stage ?? '-'),
    stageSub: stageSub.join(' · ')
  }
}

/** The separate rates behind the average one, from their last reading (webui.pool_rates_text): "layers 0-88% 2.3e-04 ·
 *  88-100% 1.1e-04", the range of more than two, '' with one rate or none. */
export function poolRates(st: RunStatusData | null): string {
  const labels = st?.lr_pools?.labels ?? []
  const now = (st?.lr_pools?.rows?.at(-1) ?? []).slice(1)
  if (labels.length < 2 || now.length !== labels.length || !now.every((x) => Number.isFinite(x))) return ''
  if (labels.length > 2) return `${now.length} rates, ${sciShort(Math.min(...now))} to ${sciShort(Math.max(...now))}`
  const layers = labels.every((x) => x.startsWith('layers '))
  return labels.map((x, i) => `${layers && i ? x.slice('layers '.length) : x} ${sciShort(now[i])}`).join(' \u00b7 ')
}

/** The line under the learning rate: the separate rates it averages, else the server's note, else (an older run) the
 *  classic's "working 1.2e-04 (18% braked)" (diffs do not carry notes). */
export function workingRate(st: RunStatusData | null, note: string): string {
  const pools = poolRates(st)
  if (pools) return pools
  if (note) return note
  if (st?.lr_working == null || !Number.isFinite(st.lr_working)) return ''
  const braked = st.braked_share != null && Number.isFinite(st.braked_share) ? ` (${Math.round(st.braked_share * 100)}% braked)` : ''
  return `working ${sciText(st.lr_working)}${braked}`
}

// ---------- banners ----------

export type BannerTone = 'error' | 'warn' | 'info'

export interface Banner {
  id: string
  tone: BannerTone
  text: string
}

export interface BannerInput {
  status: RunStatusData | null
  rowError: string | null
  notes: { near_duplicates?: string } | null
  machine: Machine | null
  bucket: GpusData['bucket_download']
  live: boolean
}

export function lowDiskText(m: Machine): string {
  const worst = [...m.rows].sort((a, b) => a.free - b.free)[0]
  if (!worst) return `Low disk space: ${oneDecimalGb(m.free_gb)} free. Remove old runs or keep fewer checkpoints.`
  return `Low disk space: ${oneDecimalGb(worst.free)} free on ${worst.label}${worst.path ? ` (${worst.path})` : ''}. Remove old runs or keep fewer checkpoints.`
}

function oneDecimalGb(v: number | null): string {
  return v == null ? 'unknown' : `${Math.round(v)} GB`
}

/** The Monitor's one line for Keel's timestep stage (status timestep_stage): the noise levels' type, which stage of the
 *  switch chain it is and since when, and what the lookahead's pulls follow; '' without one (webui.timestep_stage_text). */
export function timestepStageText(info: RunStatusData['timestep_stage']): string {
  if (!info || !info.sampling) return ''
  let text = `Timesteps: ${info.sampling}`
  if (Number(info.count ?? 1) > 1) text += ` (type ${Number(info.stage ?? 1)} of ${Number(info.count)}, since step ${Number(info.since ?? 0).toLocaleString('en-US')})`
  if (info.source === 'held-out' || info.source === 'probes') text += ` · pulls follow the ${info.source === 'held-out' ? 'held-out photos' : 'probes'}`
  return text
}

export function banners(i: BannerInput): Banner[] {
  const out: Banner[] = []
  const err = i.status?.error ?? i.rowError
  if (err) out.push({ id: 'error', tone: 'error', text: `Error: ${err}` })
  const resume = String(i.status?.resume_notice ?? '').trim()
  if (resume) out.push({ id: 'resume', tone: 'warn', text: resume })
  const likeness = String(i.status?.likeness_notice ?? '').trim()
  if (likeness) out.push({ id: 'likeness', tone: 'warn', text: likeness })
  const merge = String(i.status?.merge_notice ?? '').trim()
  if (merge) out.push({ id: 'merge', tone: 'warn', text: merge })
  const slow = i.status?.slowdown?.message
  if (slow) out.push({ id: 'slowdown', tone: 'warn', text: String(slow) })
  const stage = timestepStageText(i.status?.timestep_stage)
  if (stage) out.push({ id: 'timestep', tone: 'info', text: stage })
  if (i.live && i.machine && i.machine.level !== 'ok') out.push({ id: 'disk', tone: i.machine.level === 'critical' ? 'error' : 'warn', text: lowDiskText(i.machine) })
  if (i.live && i.bucket) {
    const gb = i.bucket.gb != null ? `${oneDecimal(i.bucket.gb)} GB` : 'some'
    if (/fail/i.test(i.bucket.state)) out.push({ id: 'bucket', tone: 'error', text: 'The model download failed: see models/bucket_download.log, then start the run again.' })
    else if (/done/i.test(i.bucket.state)) { /* finished: no banner, as the Monitor */ } else out.push({ id: 'bucket', tone: 'info', text: `Downloading the model: ${gb} so far. Loading will be slow until it finishes.` })
  }
  if (i.status?.likeness?.stopped) out.push({ id: 'earlystop', tone: 'info', text: 'Early stop: the likeness controller stopped this run.' })
  const dup = i.notes?.near_duplicates?.trim()
  if (dup) out.push({ id: 'dup', tone: 'warn', text: dup })
  return out
}

// ---------- the race strip ----------

export interface RacerRow {
  name: string
  state: string
  tone: 'live' | 'win' | 'out' | 'wait'
  score: number | null
  at: number | null
  canPick: boolean
  canDrop: boolean
  settings: string
}

export function racerRows(race: RaceState | null | undefined, running: boolean): RacerRow[] {
  if (!race) return []
  const names = race.names ?? []
  const dropped = race.dropped ?? {}
  return names.map((n) => {
    const manual = (race.manual ?? []).includes(n)
    const relayDone = race.follow && (race.finished ?? []).includes(n)
    const isDropped = n in dropped
    const training = (race.lanes ?? []).includes(n) || (race.active === n && !race.parallel)
    let state: string =
      race.winner === n ? 'Winner'
        : relayDone ? 'Finished (lost the last round)'
          : isDropped && manual ? `Dropped by you in round ${dropped[n]}`
            : isDropped && (race.drifted ?? []).includes(n) ? `Out after round ${dropped[n]} (left its prompts' frame)`
              : isDropped ? `Out after round ${dropped[n]}`
                : training ? 'Training' : 'Waiting its turn'
    if (race.awaiting && (race.alive ?? []).includes(n)) state = race.awaiting === n ? 'Waiting for your pick (highest score)' : 'Waiting for your pick'
    else if (race.follow && race.leader === n && !race.winner) state += ' (led the last round)'
    const tone: RacerRow['tone'] = race.winner === n ? 'win' : isDropped || relayDone ? 'out' : training ? 'live' : 'wait'
    return {
      name: n, state, tone, score: num(race.scores?.[n]), at: num(race.score_steps?.[n]),
      canPick: !!race.awaiting && (race.alive ?? []).includes(n) && running,
      canDrop: !isDropped && !race.winner && running && !race.awaiting,
      settings: race.settings?.[n] ?? ''
    }
  })
}

/** The line over the race: round, who is left, who won, or what to do at a relay pick. */
export function raceNote(race: RaceState, running = true): string {
  const names = race.names ?? []
  const est = race.estimate?.total
  const last = (race.history ?? [])[(race.history ?? []).length - 1]
  if (race.awaiting) {
    return `Relay round ${last?.round ?? race.round} is over: look at its probe pictures, then press Continue from on the racer everyone goes on from${last?.final ? ' (the last round: your pick is the run\'s LoRA)' : ''}. ${race.awaiting} scored highest and leads if you do not pick in time.`
  }
  if (race.winner && race.follow) return `${race.winner} won the relay's last round; its LoRA is the run's.`
  if (race.winner) return running ? `${race.winner} won; it trains on to the end.` : `${race.winner} won.`
  if (race.follow) return `Relay round ${race.round}: everyone continues from ${race.leader || 'the round winner'} after each round${est ? `, ${groupInt(est)} steps in all` : ''}.`
  return `Round ${race.round}: ${(race.alive ?? []).length} of ${names.length} configurations left${est ? `, about ${groupInt(est)} steps in all` : ''}.`
}

// ---------- GPUs ----------

export interface GpuLine {
  key: string
  label: string
  vram: string
  vramFrac: number | null
  load: string
  loadFrac: number | null
}

/** VRAM arrives in MiB (nvidia-smi), load in percent. */
export function gpuLines(g: GpusData | null): GpuLine[] {
  if (!g) return []
  return (g.gpus ?? []).map((x: GpuInfo) => {
    const k = 1024
    const used = x.vram_used != null ? x.vram_used / k : null
    const total = x.vram_total != null ? x.vram_total / k : null
    return {
      key: String(x.index),
      label: `GPU ${x.index} ${x.name}`.trim(),
      vram: used != null && total != null ? `${used.toFixed(1)} / ${total.toFixed(0)} GB` : '-',
      vramFrac: used != null && total ? Math.min(1, used / total) : null,
      load: x.load != null ? `${Math.round(x.load)}%` : '-',
      loadFrac: x.load != null ? Math.min(1, x.load / 100) : null
    }
  })
}
