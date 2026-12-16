import { joinPrompt } from '@shared/looks'
import type { PickMode } from '@shared/types'
import { expandEvery, expandFirst, expandRandom, groupCount, parsePattern, type WildcardList, combinationCount } from '@shared/wildcards'
import { clampCount } from './create'

// What a batch of the Create page is: used by the live line under the prompt, by Generate, and by the Test page.

export interface PlanInput {
  prompt: string
  before: string
  after: string
  wildcards: boolean
  pickMode: PickMode
  lists: readonly WildcardList[]
  /** The first seed of the batch (random picks come from it). */
  seed: number
  count: number
}

export interface BatchPlan {
  /** One prompt per picture, in order. */
  prompts: string[]
  /** The joined text the groups were picked from; undefined when the batch is not a wildcard batch. */
  pattern?: string
}

/** What a batch is. Throws one plain sentence when the pattern cannot be used (nothing may be queued then).
 *  Wildcards off, or on with no group in the text: one prompt, the joined text, sent as a normal batch. */
export function planBatch(i: PlanInput): BatchPlan {
  const joined = joinPrompt(i.before, i.prompt, i.after)
  if (!i.wildcards) return { prompts: [joined] }
  const parsed = parsePattern(joined, i.lists)
  if (groupCount(parsed) === 0) return { prompts: [joined] }
  const prompts = i.pickMode === 'every' ? expandEvery(parsed) : expandRandom(parsed, i.seed, clampCount(i.count))
  return { prompts, pattern: joined }
}

/** The one prompt the Test page takes from the Create page: picture 1 of the batch. Throws like planBatch. */
export function firstPrompt(i: Omit<PlanInput, 'count'>): { prompt: string; picked: boolean } {
  const joined = joinPrompt(i.before, i.prompt, i.after)
  if (!i.wildcards) return { prompt: joined, picked: false }
  const parsed = parsePattern(joined, i.lists)
  if (groupCount(parsed) === 0) return { prompt: joined, picked: false }
  return { prompt: i.pickMode === 'every' ? expandFirst(parsed) : expandRandom(parsed, i.seed, 1)[0], picked: true }
}

function shorten(s: string, max: number): string {
  const one = s.replace(/\s+/g, ' ').trim()
  const chars = Array.from(one)
  return chars.length > max ? `${chars.slice(0, max - 3).join('')}...` : one
}

export type LiveLine = { kind: 'none' } | { kind: 'info'; text: string } | { kind: 'error'; text: string }

/** The line under the prompt: how many pictures the batch makes and what the first one says, or the problem.
 *  `seedKnown` is false when the first seed is rolled at Generate (Random seed mode): then the picks shown are only an example. */
export function liveLine(i: PlanInput, seedKnown: boolean): LiveLine {
  if (!i.wildcards) return { kind: 'none' }
  try {
    const parsed = parsePattern(joinPrompt(i.before, i.prompt, i.after), i.lists)
    if (groupCount(parsed) === 0) return { kind: 'info', text: 'Nothing to pick yet: the prompt has no {a|b} and no __name__.' }
    const plan = planBatch(i)
    const n = plan.prompts.length
    const lead = i.pickMode === 'every' || seedKnown ? 'First:' : 'For example:'
    return { kind: 'info', text: `Makes ${n} ${n === 1 ? 'picture' : 'pictures'}. ${lead} ${shorten(plan.prompts[0] ?? '', 90)}` }
  } catch (e) {
    return { kind: 'error', text: e instanceof Error ? e.message : String(e) }
  }
}

/** How many pictures an every-combination batch of this prompt makes (for the Pictures field), or null when the prompt
 *  has no group or cannot be read. */
export function combinationsOf(i: Omit<PlanInput, 'count' | 'seed'>): number | null {
  if (!i.wildcards || i.pickMode !== 'every') return null
  try {
    const parsed = parsePattern(joinPrompt(i.before, i.prompt, i.after), i.lists)
    return groupCount(parsed) === 0 ? null : combinationCount(parsed)
  } catch {
    return null
  }
}
