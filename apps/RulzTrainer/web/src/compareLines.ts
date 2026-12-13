// One copy of the maths: a Compare line is the run page's own line for that run, taken from the same models
// (chartsModel / statusModel) on the run's own /status answer. This file only picks the line and puts several runs
// into one chart; it computes no score itself. The one exception, the likeness on one common scale, comes from the
// server (GET /api/v1/compare/scale, the classic's rescaled_runs).
import {
  identitySpecs, likenessSpecs, lossSpecs, Metric, Spec, sweepRegionSpecs, SweepSource
} from './chartsModel'
import { compareSeries, softerList, compareMarks } from './clarityModel'
import type { ClarityCompare, StatusAnswer } from './runTypes'

export type ChartKind = 'likeness' | 'loss' | 'identity' | 'regions' | 'clarity_face' | 'clarity_body'

export interface KindInfo {
  id: ChartKind
  title: string
  /** One line under the title. */
  hint: string
  y: { min?: number; max?: number; decimals?: number; suffix?: string }
}

export const KINDS: KindInfo[] = [
  { id: 'likeness', title: 'Likeness', hint: 'Combined score of the probe pictures, 0 to 100, higher is better', y: { min: 0, decimals: 0, suffix: '%' } },
  { id: 'loss', title: 'Loss', hint: 'Smoothed training loss, lower is better', y: {} },
  { id: 'identity', title: 'Identity', hint: 'Mean combined identity similarity of the sample pictures, higher is better', y: { min: 0, decimals: 0, suffix: '%' } },
  { id: 'regions', title: 'Regions', hint: 'Share of the starting error gone on the held-out photos (face, hair and skin), higher is better', y: { min: 0, decimals: 0, suffix: '%' } }
]

/** The two Clarity charts (4.106.0), drawn beside the others but not in KINDS (their marks come from the scale route). */
export const CLARITY_INFO: KindInfo[] = [
  { id: 'clarity_face', title: 'Clarity (face)', hint: 'How crisp the face probe pictures are, higher is crisper. Logged only: nothing is chosen by it', y: { decimals: 1 } },
  { id: 'clarity_body', title: 'Clarity (body)', hint: 'How crisp the body probe pictures are, higher is crisper. Logged only: nothing is chosen by it', y: { decimals: 1 } }
]

export interface LineInput {
  id: string
  name: string
  slot: number
  answer: StatusAnswer | null
  /** The run's likeness rebuilt on the common scale (the scale route), when "On one scale" is on and the run has one. */
  rescored?: { combined?: [number, number][] } | null
  /** The `clarity` block of the scale answer (its series are the fallback when the run's own answer has none). */
  clarity?: ClarityCompare | null
}

export interface RunLine {
  id: string
  name: string
  slot: number
  data: number[][]
  /** Why this run has no line in this chart (shown as a note), else ''. */
  missing: string
  /** Points to ring in amber (Clarity: the checkpoints softer than the crispest). */
  soft?: [number, number][]
}

const SHOWN = new Set<Metric>(['combined'])

const byName = (specs: Spec[], ...names: string[]): Spec | undefined => specs.find((s) => names.includes(s.name))

function sweepHistory(a: StatusAnswer): { history: SweepSource['history']; best: [number, number] | null } {
  const st = a.status
  const own = (st?.region_sweep ?? null) as SweepSource | null
  if (own?.history?.length) return { history: own.history, best: own.best ?? null }
  const kept = (a.record as { sweeps?: unknown } | null)?.sweeps
  return { history: Array.isArray(kept) ? (kept as SweepSource['history']) : [], best: null }
}

/** The run's line in one chart, the very series the run page draws (its likeness 'combined' line, its smoothed loss line, ...). */
export function runLine(kind: ChartKind, i: LineInput, smoothing: number): RunLine {
  const base = { id: i.id, name: i.name, slot: i.slot }
  const a = i.answer
  const st = a?.status ?? null
  const record = a?.record ?? null
  const done = (data: number[][] | undefined, why: string): RunLine => ({ ...base, data: data ?? [], missing: data?.length ? '' : why })
  if (!a) return { ...base, data: [], missing: 'Not loaded' }
  switch (kind) {
    case 'likeness': {
      if (i.rescored?.combined?.length) return done(i.rescored.combined, '')
      const specs = likenessSpecs(st, record, SHOWN, false)
      return done(byName(specs, 'combined', 'Run (weakest)')?.data, 'No likeness probes yet')
    }
    case 'loss': {
      if (!st) return { ...base, data: [], missing: 'No loss line: its folder is gone and the loss was not kept' }
      return done(byName(lossSpecs(st, smoothing, 'step'), 'smoothed')?.data, 'No loss yet')
    }
    case 'identity': {
      if (!st) return { ...base, data: [], missing: 'No identity line: its folder is gone and the sample scores were not kept' }
      return done(byName(identitySpecs(st), 'mean combined')?.data, 'No sample pictures scored yet')
    }
    case 'clarity_face':
    case 'clarity_body': {
      const data = compareSeries(a, i.clarity, i.id, kind === 'clarity_face' ? 'face' : 'body')
      const marks = compareMarks(i.clarity)
      const mine = new Set(softerList(marks, kind === 'clarity_face' ? 'face' : 'body').filter((s) => s.id === i.id).map((s) => s.step))
      return { ...done(data, 'No clarity numbers'), soft: data.filter((p) => mine.has(p[0])).map((p) => [p[0], p[1]] as [number, number]) }
    }
    case 'regions': {
      const { history, best } = sweepHistory(a)
      const spec = byName(sweepRegionSpecs(history ?? [], 'subject', best, null), 'held-out')
      return done(spec?.data, 'No region sweep')
    }
  }
}

export function chartLines(kind: ChartKind, inputs: LineInput[], smoothing: number): RunLine[] {
  return inputs.map((i) => runLine(kind, i, smoothing))
}
