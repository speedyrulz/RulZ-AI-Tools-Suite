// The Steps / Time switch (the classic's `rulz.xaxis`) and the training clock: series are built against the step and, in
// Time mode, moved onto the run's clock at draw time. Ported from rulztrainer/trainclock.py and webui.py's remap helpers.
import { useSyncExternalStore } from 'react'
import type { Pt } from './statusModel'

export type XMode = 'step' | 'time'
export const X_MODE_KEY = 'rulz.xaxis'
export const X_MODE_TIP = 'Draw the charts against training time (the optimizer steps\' own seconds: probes, samples and saves left out) instead of steps'

export interface ClockLike {
  rows?: unknown
  every?: number
  partial?: boolean
  shared?: boolean
}

export interface ClockSource {
  clock?: unknown
  clock_racers?: unknown
  clock_of?: unknown
}

/** [step, train_s, wall_s] rows, checked as trainclock._rows does: whole rising steps, finite numbers. */
export function clockRows(c: unknown): number[][] | null {
  if (!c || typeof c !== 'object') return null
  const rows = (c as ClockLike).rows
  if (!Array.isArray(rows) || !rows.length) return null
  const out: number[][] = []
  let last: number | null = null
  for (const r of rows) {
    if (!Array.isArray(r) || r.length < 3) return null
    if (!r.slice(0, 3).every((v) => typeof v === 'number' && Number.isFinite(v))) return null
    if (r[0] !== Math.trunc(r[0])) return null
    if (last != null && r[0] <= last) return null
    last = r[0]
    out.push([r[0], r[1], r[2]])
  }
  return out
}

/** Whether a run can be drawn by time: at least two rows, not partial. */
export function clockUsable(c: unknown): boolean {
  const rows = clockRows(c)
  return rows != null && rows.length >= 2 && !(c as ClockLike).partial
}

/** Training seconds by `step`; null outside the rows (never extrapolated). */
export function secondsAt(step: number, rows: number[][]): number | null {
  if (!Number.isFinite(step) || step < rows[0][0] || step > rows[rows.length - 1][0]) return null
  let lo = 0
  let hi = rows.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (rows[mid][0] <= step) lo = mid
    else hi = mid
  }
  const a = rows[lo]
  const b = rows[hi]
  if (step === a[0] || b[0] === a[0]) return a[1]
  if (step === b[0]) return b[1]
  return a[1] + ((b[1] - a[1]) * (step - a[0])) / (b[0] - a[0])
}

/** [step, y] as [seconds, y, step]; points with no time are left out, all of them without a usable clock. */
export function remapPoints(points: Pt[], clock: unknown): [number, number, number][] {
  const rows = clockUsable(clock) ? clockRows(clock) : null
  if (!rows) return []
  const out: [number, number, number][] = []
  for (const [s, y] of points) {
    const t = secondsAt(s, rows)
    if (t != null) out.push([t, y, s])
  }
  return out
}

function rawClock(src: ClockSource, group: string | null): unknown {
  const racers = src.clock_racers
  if (racers && typeof racers === 'object' && Object.keys(racers as object).length) {
    const name = group == null || group === 'winner' ? src.clock_of : group
    return typeof name === 'string' ? (racers as Record<string, unknown>)[name] : null
  }
  return group == null || group === 'winner' ? src.clock : null
}

/** The usable clock a line is drawn with: a race's configuration clock (the run's own lines use `clock_of`), else the run's. */
export function pickClock(src: ClockSource, group: string | null = null): unknown {
  const c = rawClock(src, group)
  return clockUsable(c) ? c : null
}

/** A clock that is only not there yet (a valid row or two, not partial): not a missing clock. */
export function clockPending(src: ClockSource, group: string | null = null): boolean {
  const c = rawClock(src, group)
  const rows = clockRows(c)
  return rows != null && rows.length < 2 && !(c as ClockLike).partial
}

/** "45s", "12m", "12m 30s", "1h 05m". */
export function timeText(v: number): string {
  const s = Math.round(v)
  if (s < 60) return `${s}s`
  if (s < 3600) {
    const m = Math.floor(s / 60)
    const r = s % 60
    return `${m}m${r ? ` ${r}s` : ''}`
  }
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  return `${h}h ${String(m).padStart(2, '0')}m`
}

// ---- the browser's choice, shared by every chart on the page ----

function read(): XMode {
  try {
    return localStorage.getItem(X_MODE_KEY) === 'time' ? 'time' : 'step'
  } catch {
    return 'step'
  }
}

let mode: XMode = read()
const listeners = new Set<() => void>()

export function setXMode(m: XMode): void {
  mode = m
  try {
    localStorage.setItem(X_MODE_KEY, m)
  } catch {
    /* blocked storage: the choice lasts for this page only */
  }
  listeners.forEach((l) => l())
}

export function useXMode(): XMode {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    () => mode
  )
}

/** "step" or "training time": what the charts are drawn by. */
export const basisText = (m: XMode): string => (m === 'time' ? 'training time' : 'step')

export const NO_CLOCK_NOTE = 'No training time recorded (runs from before 4.10.0, or resumed from an older state): '
