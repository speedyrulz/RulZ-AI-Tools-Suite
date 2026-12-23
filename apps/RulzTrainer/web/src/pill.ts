import { AppState, Run } from './types'
import { creditText, etaText, gbText, groupInt, wholePercent } from './format'

export type DotKind = 'running' | 'failed' | 'neutral'

export interface PillModel {
  /** Visible words of the state: Running, Finished, Failed, Stopped, Idle. */
  stateLabel: string
  dot: DotKind
  /** The job name, or "No run yet" when idle with no job. */
  name: string
  /** "1,200 / 3,000", or the setup stage name while setting up; "" when there is nothing to show. */
  stepText: string
  /** Bar: a fraction 0..1, "busy" (moving stripes), or null for no bar. */
  bar: number | 'busy' | null
  /** Time left ("42 min"); "" when unknown. */
  etaText: string
  /** "2 queued"; "" when nothing waits. */
  queuedText: string
  /** The activity line shown as the pill's tooltip. */
  tooltip: string
  setup: boolean
}

const LABELS: Record<Run['state'], string> = {
  running: 'Running',
  finished: 'Finished',
  failed: 'Failed',
  stopped: 'Stopped',
  idle: 'Idle'
}

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x))
}

export function stepText(run: Run): string {
  if (run.step == null) return ''
  if (run.total != null && run.total > 0) return `${groupInt(run.step)} / ${groupInt(run.total)}`
  return groupInt(run.step)
}

export function pillModel(state: AppState | null): PillModel {
  const run = state?.run ?? null
  const waiting = state?.queue?.waiting ?? 0
  const queuedText = waiting > 0 ? `${groupInt(waiting)} queued` : ''
  if (!run || run.state === 'idle') {
    const name = run?.job ? run.job : 'No run yet'
    return {
      stateLabel: LABELS.idle, dot: 'neutral', name, stepText: '', bar: null, etaText: '', queuedText,
      tooltip: run?.job ? 'Idle' : 'No run yet', setup: false
    }
  }
  const running = run.state === 'running'
  const setup = running && run.setup
  let text = stepText(run)
  let bar: PillModel['bar'] = null
  if (setup) {
    // Setup: the stage's own progress, or moving stripes when it has none.
    text = run.stage ? run.stage : 'Setting up'
    bar = run.setup_frac == null ? 'busy' : clamp01(run.setup_frac)
  } else if (run.total != null && run.total > 0) {
    // A bar needs a total to mean anything.
    if (run.frac != null) bar = clamp01(run.frac)
    else if (run.step != null) bar = clamp01(run.step / run.total)
    else if (run.state === 'finished') bar = 1
  }
  const parts = [run.activity?.text, run.activity?.line].filter((s): s is string => !!s)
  return {
    stateLabel: LABELS[run.state],
    dot: running ? 'running' : run.state === 'failed' ? 'failed' : 'neutral',
    name: run.job || 'Run',
    stepText: text,
    bar,
    etaText: running ? etaText(run.eta_seconds) : '',
    queuedText,
    tooltip: parts.length ? parts.join('\n') : LABELS[run.state],
    setup
  }
}

export interface ChipModel {
  text: string
  cloud: boolean
  level: 'ok' | 'warning' | 'critical'
  credit: string
}

export function chipModel(state: AppState | null): ChipModel | null {
  const m = state?.machine
  if (!m || m.free_gb == null) return null
  const credit = state?.credit
  return {
    text: gbText(m.free_gb) + ' free',
    cloud: !!state?.instance,
    level: m.level,
    credit: credit ? creditText(credit.dollars, credit.hours_left) : ''
  }
}

/** The pill link's spoken summary: destination, state, job, progress, time left, reconnecting. */
export function pillLabel(m: PillModel, stale: boolean, loading: boolean): string {
  if (loading) return 'Runs. Connecting'
  const parts = ['Runs', m.stateLabel, m.name]
  if (m.stepText) parts.push(m.setup ? `setup, ${m.stepText}` : `step ${m.stepText}`)
  if (m.bar != null && typeof m.bar === 'number') parts.push(`${wholePercent(m.bar)} percent`)
  if (m.etaText) parts.push(`${m.etaText} left`)
  if (m.queuedText) parts.push(m.queuedText)
  if (stale) parts.push('reconnecting')
  return parts.join('. ')
}

export function chipLabel(c: ChipModel, stale: boolean): string {
  const bits = [`${c.cloud ? 'vast.ai ' : ''}${c.text}`]
  if (c.level === 'warning') bits.push('warning, disk space is getting low')
  if (c.level === 'critical') bits.push('critical, disk space is almost gone')
  if (c.credit) bits.push(`credit ${c.credit}`)
  if (stale) bits.push('reconnecting')
  return bits.join(', ')
}

/** Stale only after a real drop of a connection (not while the first connection is still opening). */
export function isStale(hasState: boolean, dropped: boolean): boolean {
  return hasState && dropped
}
