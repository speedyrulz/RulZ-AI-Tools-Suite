// Settings that do not go together (GET /api/v1/train/conflicts). Pure: what the server answered, made safe to read, and
// the rules for what the page greys out from it. A setting is blocked only when the answer names it AND it is not on or
// chosen now (what is on is never taken away from the person); an answer that is not for the draft's id and rev blocks
// nothing.
import { sameValue } from './trainModel'
import type { OptionPair } from './trainTypes'

export interface Conflict {
  kind: 'not_with' | 'needs'
  /** The form key of the setting that causes it. */
  by: string
  by_label: string
  /** The short reason to show ("Not with Optimizer prodigyplus. Pick another optimizer first."). */
  text: string
  /** The trainer's own message (the tooltip). */
  why: string
}

export interface OptionConflict extends Conflict {
  value: unknown
}

export interface Conflicts {
  conflicts: Record<string, Conflict>
  options: Record<string, OptionConflict[]>
}

export const NO_CONFLICTS: Conflicts = { conflicts: {}, options: {} }

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

function member(v: unknown): Conflict | null {
  if (!isObj(v)) return null
  if (typeof v.text !== 'string' || !v.text.trim()) return null
  return {
    kind: v.kind === 'needs' ? 'needs' : 'not_with',
    by: typeof v.by === 'string' ? v.by : '',
    by_label: typeof v.by_label === 'string' ? v.by_label : '',
    text: v.text,
    why: typeof v.why === 'string' && v.why ? v.why : v.text
  }
}

/** The answer for exactly this id and rev, or null (another draft, another rev, or not an answer at all). */
export function parseConflicts(raw: unknown, id: string, rev: number): Conflicts | null {
  if (!isObj(raw) || raw.id !== id || raw.rev !== rev) return null
  const out: Conflicts = { conflicts: {}, options: {} }
  if (isObj(raw.conflicts)) {
    for (const [k, v] of Object.entries(raw.conflicts)) {
      const m = member(v)
      if (m) out.conflicts[k] = m
    }
  }
  if (isObj(raw.option_conflicts)) {
    for (const [k, list] of Object.entries(raw.option_conflicts)) {
      if (!Array.isArray(list)) continue
      const kept = list.flatMap((e) => {
        const m = member(e)
        return m && isObj(e) && 'value' in e ? [{ ...m, value: e.value }] : []
      })
      if (kept.length) out.options[k] = kept
    }
  }
  return out
}

/** Why a switch cannot be turned on now, or null: not named, or on already (never switched off by an answer). */
export function switchConflict(c: Conflicts | null | undefined, key: string, current: unknown): Conflict | null {
  if (!c || current === true) return null
  return c.conflicts[key] ?? c.options[key]?.find((o) => o.value === true) ?? null
}

/** The choices of a select or radio that cannot be picked now: those the answer names that are in the list and are not the chosen one. */
export function blockedOptions(c: Conflicts | null | undefined, key: string, options: OptionPair[], current: unknown): OptionConflict[] {
  const named = c?.options[key]
  if (!named?.length) return []
  return named.filter((n) => !sameValue(n.value, current) && options.some((o) => sameValue(o[0], n.value)))
}

/** The option's conflict when `value` is one of the blocked choices. */
export const conflictOf = (blocked: OptionConflict[], value: unknown): OptionConflict | undefined => blocked.find((b) => sameValue(b.value, value))

export const NOT_AVAILABLE = ' (not available)'
/** Choices listed under a select (the rest is "and N more"). */
export const MAX_LINES = 3

/** The label with the hint after it left out ("Optimizer (the algorithm)" -> "Optimizer"), as the answer's text says it. */
export const bareName = (label: string): string => label.replace(/\s*\([^)]*\)\s*$/, '').trim() || label

/**
 * The reason cut in three around the name of the setting that causes it, so the name can be the jump: [before, name, after].
 * A text that does not say the name is [text, '', '']: the caller adds the jump after it.
 */
export function splitReason(c: Conflict): [string, string, string] {
  const name = c.by_label ? bareName(c.by_label) : ''
  const i = name ? c.text.indexOf(name) : -1
  if (i < 0) return [c.text, '', '']
  return [c.text.slice(0, i), name, c.text.slice(i + name.length)]
}
