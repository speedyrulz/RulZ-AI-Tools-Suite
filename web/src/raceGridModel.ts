// The pure parts of the racer grid, the race-length summary and Suggest prompts (parity release 4.105.0, slice L;
// docs/new-ui-contract.md, "Parity release: Suggest prompts, the racer grid and the race summary").
import { newPair, type PairSpec, type RacePair } from './trainModel'

export const RACERS_MIN = 2
export const RACERS_MAX = 8

/** The classic racer count box: a whole number from 2 to 8; text that is not a number is the smallest. */
export function clampCount(v: unknown): number {
  const n = typeof v === 'number' ? v : Number.parseInt(String(v ?? ''), 10)
  if (!Number.isFinite(n)) return RACERS_MIN
  return Math.max(RACERS_MIN, Math.min(RACERS_MAX, Math.trunc(n)))
}

export interface GridRow {
  name: string
  pairs: RacePair[]
}

/**
 * The names of `count` new racers: the classic's `base` for the first of a grid with nothing before it, `r<n>` after, and
 * a number that goes up when a name is taken (by `taken`, the rows that stay, or by another new one).
 */
export function gridNames(count: number, taken: string[]): string[] {
  const used = new Set(taken.map((t) => t.trim()).filter(Boolean))
  const out: string[] = []
  for (let i = 0; i < count; i++) {
    let name = taken.length === 0 && i === 0 ? 'base' : `r${taken.length + i + 1}`
    for (let n = taken.length + i + 1; used.has(name); n++) name = `r${n + 1}`
    used.add(name)
    out.push(name)
  }
  return out
}

/**
 * The rows a grid creates: `count` racers, each with a pair for every picked setting holding the base value (the draft's own
 * value for it), in the order of `keys`. A key the editor does not know is left out. Every row is the same until edited.
 */
export function buildGrid(count: number, keys: string[], specs: Map<string, PairSpec>, base: Record<string, unknown>, taken: string[]): GridRow[] {
  const known = keys.filter((k, i) => specs.has(k) && keys.indexOf(k) === i)
  return gridNames(clampCount(count), taken).map((name) => ({
    name,
    pairs: known.map((k) => newPair(specs.get(k)!, base[k]))
  }))
}

// ---------------------------------------------------------------- the race-length summary

export interface SummaryBody {
  rows: number
  steps: number
  probe_every: number
  race_warmup_probes: number
  race_patience: number
  race_drop_lowest: boolean
  race_follow: boolean
  race_pick: boolean
  race_patience_drop: boolean
  race_patience_rising: boolean
}

const whole = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : 0)

/** What POST /race/summary takes: the configuration count and the race settings the draft shows now (a box left empty is 0). */
export function summaryBody(rows: number, get: (key: string) => unknown): SummaryBody {
  return {
    rows,
    steps: whole(get('steps')),
    probe_every: whole(get('probe_every')),
    race_warmup_probes: whole(get('race_warmup_probes')),
    race_patience: whole(get('race_patience')),
    race_drop_lowest: get('race_drop_lowest') === true,
    race_follow: get('race_follow') === true,
    race_pick: get('race_pick') === true,
    race_patience_drop: get('race_patience_drop') === true,
    race_patience_rising: get('race_patience_rising') === true
  }
}

// ---------------------------------------------------------------- Suggest prompts

/** The run's trigger word as the server reads it (triggers.run_trigger): the run's own, else the first one set on a dataset. */
export function runTrigger(own: unknown, datasets: unknown): string {
  const rows = Array.isArray(datasets) ? (datasets as { trigger?: unknown }[]) : []
  const words = [own, ...rows.map((r) => r?.trigger)].map((v) => (typeof v === 'string' ? v.trim().split(/\s+/).join(' ') : ''))
  return words.find((w) => w !== '') ?? ''
}

/** The body of POST /suggested-prompts: the Guide's goal and focus (null when not chosen) and the trigger word. */
export function suggestBody(goal: unknown, focus: unknown, trigger: unknown): { goal: string | null; focus?: string; trigger: string } {
  const out: { goal: string | null; focus?: string; trigger: string } = { goal: typeof goal === 'string' && goal ? goal : null, trigger: typeof trigger === 'string' ? trigger.trim() : '' }
  if (typeof focus === 'string' && focus) out.focus = focus
  return out
}

const promptText = (current: unknown): string => (typeof current === 'string' ? current.trim() : Array.isArray(current) ? current.join('\n').trim() : '')

/** The sample prompts box is not empty. */
export const holdsPrompts = (current: unknown): boolean => promptText(current) !== ''

/** The classic replaces the box without a word; the new page asks first when the person has prompts that differ. */
export function needsAsk(current: unknown, suggested: string): boolean {
  return holdsPrompts(current) && promptText(current) !== suggested.trim()
}
