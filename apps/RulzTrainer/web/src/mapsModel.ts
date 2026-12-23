// Training maps: the numbers behind the heatmaps, ported from rulztrainer/trainmaps.py (series, scale, colorize).
// A map is a small grid [h, w] of values per picture, noise level and kind; the page draws it over the picture.

export interface Grid {
  h: number
  w: number
  v: number[]
}

export interface LevelMaps {
  loss?: Grid
  effect?: Grid
  effect_off?: Grid
  attn?: Grid
  attn_by?: Record<string, Grid>
}

export interface Capture {
  step: number
  epoch?: number | null
  maps: Record<string, Record<string, LevelMaps>>
  bleed?: number | null
}

export interface MapProbe {
  id: string
  image?: string
  source?: string
  pair?: boolean
  url?: string
}

export interface MapsAnswer {
  steps: number[]
  probes: MapProbe[]
  sigmas: number[]
  words: string[]
  captures: Capture[]
  source: 'folder' | 'kept' | 'none'
  // a model whose levels are not noise names them (level -> name); absent for the others
  sigma_labels?: Record<string, string>
}

export type MapKind = 'learned' | 'loss' | 'effect' | 'effect_off' | 'attn'

export const MAP_KINDS: Record<MapKind, string> = {
  learned: 'Learned since the start',
  loss: 'Not learned yet',
  effect: 'Where the LoRA acts',
  effect_off: 'Where the LoRA acts without the trigger word',
  attn: 'Trigger word'
}

export type LearnedAs = 'amount' | 'share' | 'fixed'
export const LEARNED_AS: Record<LearnedAs, string> = { amount: 'Amount', share: 'Share of its own start', fixed: 'Share, same scale for every run' }

export const MAP_HINTS: Record<MapKind, string> = {
  learned: 'Green: the model got better on this part of the picture since the first capture. Magenta: it got worse. Read this one first; magenta after green means the LoRA is overwriting something it had right (an earlier save may be better).',
  loss: 'Where the model still misses the picture: red most, then yellow, blue least. Fine detail always looks warmer, so watch how it changes. A face that stays warm while the rest cools is slow likeness: check the face is large enough in the photos.',
  effect: 'Where the LoRA changes the prediction. For a person it should sit on the face and body; spreading onto a recurring background, jacket or prop means the LoRA is learning that too (vary it, caption it, or use the region-weighted loss).',
  effect_off: 'The same picture and noise with the trigger word taken out of the caption: where the LoRA still changes the prediction. Little here means the LoRA is tied to its trigger; as much as with the trigger means it acts whatever the caption says (it has bled into the model\'s idea of a person).',
  attn: 'How much attention each area gives the trigger word. It should sit on the subject; on a logo, watermark or object means the trigger is tied to that. The colours count from the quietest area up, so they show where the word gets more attention than elsewhere, not how much it gets in all.'
}

export const LEARNED_AS_HINTS: Partial<Record<LearnedAs, string>> = {
  share: ' Shown as a share of each part\'s own starting error: how far along each part is, whatever it started at. A part with little to learn (a plain wall, a plain sweater) shows here; by amount it stays pale.',
  fixed: ' Shown as a share of each part\'s own starting error on one scale for every run: full colour is half of the starting error gone (or come back). Two runs\' maps compare by eye.'
}

export const FIXED_SHARE_TOP = 0.5
const SHARE_FLOOR_PCT = 10
const ATTN_FLOOR_PCT = 2

export type Field = { h: number; w: number; a: Float32Array }

function toField(g: Grid | undefined): Field | null {
  if (!g || !Array.isArray(g.v) || !(g.h > 0) || !(g.w > 0) || g.v.length !== g.h * g.w) return null
  return { h: g.h, w: g.w, a: Float32Array.from(g.v) }
}

/** numpy.percentile (linear interpolation). */
export function percentile(values: ArrayLike<number>, p: number): number {
  const a = Float32Array.from(values as ArrayLike<number>).sort()
  if (!a.length) return 0
  const k = ((a.length - 1) * p) / 100
  const lo = Math.floor(k)
  const hi = Math.ceil(k)
  return a[lo] + (a[hi] - a[lo]) * (k - lo)
}

const sameShape = (a: Field, b: Field): boolean => a.h === b.h && a.w === b.w

/** One capture's raw map for a picture: kind loss / effect / attn (word: one trigger word's own), at one noise level or the mean of all. */
export function levelMap(cap: Capture, probe: string, kind: 'loss' | 'effect' | 'effect_off' | 'attn', sigma: string, word = ''): Field | null {
  const per = cap.maps?.[probe] ?? {}
  const levels = sigma === 'all' ? Object.keys(per) : [sigma]
  const found: Field[] = []
  for (const lv of levels) {
    const m = per[lv] ?? {}
    let g = m[kind]
    if (kind === 'attn' && word && m.attn_by) g = m.attn_by[word]
    const f = toField(g)
    if (f) found.push(f)
  }
  if (!found.length) return null
  if (found.some((f) => !sameShape(f, found[0]))) return found[0]
  const out = new Float32Array(found[0].a.length)
  for (const f of found) for (let i = 0; i < out.length; i++) out[i] += f.a[i] / found.length
  return { h: found[0].h, w: found[0].w, a: out }
}

function learnedShare(caps: Capture[], probe: string, sigma: string): (Field | null)[] {
  const levels = sigma === 'all' ? [...new Set(caps.flatMap((c) => Object.keys(c.maps?.[probe] ?? {})))].sort() : [sigma]
  const perLevel: (Field | null)[][] = []
  for (const lv of levels) {
    const losses = caps.map((c) => levelMap(c, probe, 'loss', lv))
    const first = losses.find((a) => a != null)
    if (!first) continue
    const floor = Math.max(percentile(first.a, SHARE_FLOOR_PCT), 1e-8)
    const start = first.a.map((x) => Math.max(x, floor))
    perLevel.push(losses.map((a) => {
      if (!a || !sameShape(a, first)) return null
      return { h: first.h, w: first.w, a: first.a.map((x, i) => (x - a.a[i]) / start[i]) }
    }))
  }
  return caps.map((_, i) => {
    const found = perLevel.map((l) => l[i]).filter((x): x is Field => x != null)
    if (!found.length || found.some((f) => !sameShape(f, found[0]))) return null
    const out = new Float32Array(found[0].a.length)
    for (const f of found) for (let k = 0; k < out.length; k++) out[k] += f.a[k] / found.length
    return { h: found[0].h, w: found[0].w, a: out }
  })
}

/** Every capture's map for one view, in capture order (null where it has none). "learned" is the first loss map minus each capture's. */
export function mapSeries(caps: Capture[], probe: string, kind: MapKind, sigma: string, word: string, how: LearnedAs): (Field | null)[] {
  if (kind === 'attn') {
    const maps = caps.map((c) => levelMap(c, probe, 'attn', sigma, word))
    const lows = maps.filter((a): a is Field => a != null).map((a) => percentile(a.a, ATTN_FLOOR_PCT))
    const low = lows.length ? Math.min(...lows) : 0
    return maps.map((a) => (a ? { h: a.h, w: a.w, a: a.a.map((x) => Math.max(x - low, 0)) } : null))
  }
  if (kind !== 'learned') return caps.map((c) => levelMap(c, probe, kind, sigma, word))
  if (how === 'share' || how === 'fixed') return learnedShare(caps, probe, sigma)
  const losses = caps.map((c) => levelMap(c, probe, 'loss', sigma))
  const first = losses.find((a) => a != null) ?? null
  return losses.map((a) => (!a || !first || !sameShape(a, first) ? null : { h: a.h, w: a.w, a: first.a.map((x, i) => x - a.a[i]) }))
}

/** One colour scale for a whole series: the 99th percentile of every value (of the absolute value for "learned"), never 0. */
export function mapScale(maps: (Field | null)[], kind: MapKind, how: LearnedAs): number {
  if (kind === 'learned' && how === 'fixed') return FIXED_SHARE_TOP
  const vals: number[] = []
  for (const f of maps) if (f) for (const x of f.a) vals.push(kind === 'learned' ? Math.abs(x) : x)
  if (!vals.length) return 1
  const top = percentile(vals, 99)
  return top > 0 && Number.isFinite(top) ? top : 1
}

// The data colours of the maps (a ramp that carries values, like the picture itself): blue, yellow, red; and
// green (improved) against magenta (worse). Not interface colours; the guide has no heat ramp yet.
// Source: rulztrainer/trainmaps.py `_HEAT` (the trainer's own data ramp).
const HEAT: [number, [number, number, number]][] = [[0, [40, 80, 220]], [0.5, [250, 215, 40]], [1, [225, 30, 30]]]
const GOOD: [number, number, number] = [40, 210, 90]
const BAD: [number, number, number] = [225, 40, 200]

/** Values to RGBA bytes ([h * w * 4]) for the overlay. */
export function colorize(f: Field, kind: MapKind, top: number, opacity: number): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(f.h * f.w * 4)
  for (let i = 0; i < f.a.length; i++) {
    let rgb: [number, number, number]
    let alpha: number
    if (kind === 'learned') {
      const x = Math.max(-1, Math.min(1, f.a[i] / top))
      rgb = x >= 0 ? GOOD : BAD
      alpha = Math.abs(x) * 0.9
    } else {
      const x = Math.max(0, Math.min(1, f.a[i] / top))
      const j = x <= HEAT[1][0] ? 0 : 1
      const [x0, c0] = HEAT[j]
      const [x1, c1] = HEAT[j + 1]
      const t = (x - x0) / (x1 - x0)
      rgb = [c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t]
      alpha = 0.3 + 0.6 * x
    }
    out[i * 4] = rgb[0]
    out[i * 4 + 1] = rgb[1]
    out[i * 4 + 2] = rgb[2]
    out[i * 4 + 3] = Math.round(alpha * Math.max(0, Math.min(1, opacity)) * 255)
  }
  return out
}

export function captureLabel(c: { step: number; epoch?: number | null }): string {
  const step = Math.round(c.step || 0)
  if (step === 0) return 'before training'
  return `step ${step.toLocaleString('en-US')}${typeof c.epoch === 'number' ? ` (epoch ${Number(c.epoch.toPrecision(6))})` : ''}`
}

export function sigmaLabel(s: string, labels?: Record<string, string>): string {
  if (labels && labels[s] !== undefined) return labels[s]
  const v = Number(s)
  if (!Number.isFinite(v)) return 'All levels'
  return ({ 0.25: 'Low noise (detail)', 0.5: 'Mid noise', 0.75: 'High noise (layout)' } as Record<number, string>)[v] ?? `sigma ${v}`
}

export function noMapNote(kind: MapKind, index: number, has: boolean): string {
  if (has) return ''
  if (kind === 'attn') return 'No trigger-word map for this picture: its caption doesn\'t name the trigger.'
  if (kind === 'effect' && index === 0) return 'Before training the LoRA changes nothing yet; this map starts at the next capture.'
  return ''
}
