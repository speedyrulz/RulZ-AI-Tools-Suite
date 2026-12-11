import { canonRulesFromText, canonRulesOf, canonRulesProblem, canonRulesText, type GuidedSetup, type GuidedStory } from '@shared/guided'

// The Canon rules screen on the phone (guided-writing-design.md 14): one text area, one rule per line. The computer
// checks and stores the rules (setup key `canonRules`); the phone only sends the list when it changed.

export interface CanonForm {
  /** The text area as typed. */
  text: string
  /** The rules as last loaded or saved (what the typed text is compared with, and what a Save replaces). */
  before: string[]
  /** The rules another screen saved while this text had changes: Save waits until Use these or Keep mine. null = none. */
  elsewhere?: string[] | null
}

export const CANON_HINT = 'One rule per line. Guided planning and writing will be asked to follow every rule.'
export const CANON_PLACEHOLDER = 'Magic always costs blood.'
/** The same words as the computer's Canon rules screen. */
export const CANON_CHANGED_ELSEWHERE = 'The canon rules were changed on another screen. Your text is kept; press Use these to take theirs instead.'

const sameRules = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((r, i) => r === b[i])

export function openCanon(story: GuidedStory | null): CanonForm {
  const rules = canonRulesOf(story?.setup)
  return { text: canonRulesText(rules), before: rules }
}

/** The rules the text stands for. */
export const canonRulesTyped = (f: Pick<CanonForm, 'text'>): string[] => canonRulesFromText(f.text)

export const canonDirty = (f: CanonForm | null): boolean => f !== null && !sameRules(canonRulesTyped(f), f.before)

/** Save waits while another screen's rules are not yet taken or turned down. */
export const canonWaiting = (f: CanonForm | null): boolean => f?.elsewhere != null

/** The sentence that blocks Save while the rules break the limits, else null. */
export function canonProblem(f: Pick<CanonForm, 'text'>): string | null {
  return canonRulesProblem(canonRulesTyped(f))
}

/** The setup patch to send: only `canonRules`, and only when the rules changed (none = null removes them). */
export function canonPatch(f: CanonForm): Pick<GuidedSetup, 'canonRules'> | null {
  if (!canonDirty(f)) return null
  const rules = canonRulesTyped(f)
  return { canonRules: rules.length > 0 ? rules : null }
}

/**
 * The form after the story changed. Text the author has not changed follows the saved rules. Text they changed stays
 * theirs and `before` stays as it was; rules another screen saved meanwhile wait in `elsewhere`, so a Save never
 * deletes them without a word.
 */
export function rebaseCanon(f: CanonForm, story: GuidedStory | null): CanonForm {
  if (!story) return f
  const saved = canonRulesOf(story.setup)
  if (!canonDirty(f)) return { text: canonRulesText(saved), before: saved }
  // The saved rules are what was typed (this phone's own save, or the same change elsewhere): nothing to decide.
  if (sameRules(canonRulesTyped(f), saved)) return { text: f.text, before: saved }
  if (sameRules(saved, f.before)) return { text: f.text, before: f.before }
  return { text: f.text, before: f.before, elsewhere: saved }
}

/** Use these: take the other screen's rules and drop what was typed. */
export function takeCanonTheirs(f: CanonForm): CanonForm {
  const rules = f.elsewhere ?? f.before
  return { text: canonRulesText(rules), before: rules }
}

/** Keep mine: the other screen's rules are the new base, so the next Save replaces them knowingly. */
export function keepCanonMine(f: CanonForm): CanonForm {
  return { text: f.text, before: f.elsewhere ?? f.before }
}

/** After this phone's own save: what was sent is the base; text typed while it ran stays. */
export function canonSaved(f: CanonForm, rules: string[]): CanonForm {
  return { text: f.text, before: rules }
}
