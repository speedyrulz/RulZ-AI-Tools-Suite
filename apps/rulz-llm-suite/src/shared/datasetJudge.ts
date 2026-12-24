// Dataset runs: which outputs go to the judge model, and which of its suggestions are up to date. Pure, shared by main
// (which judges) and the window (which shows the numbers and accepts suggestions).

import { usable, type DatasetItem, type DatasetRun } from './dataset'
import { datasetFlags } from './datasetFlags'
import { DEFAULT_GRADE_CRITERIA, JUDGE_CRITERIA_MAX } from './judge'
import { hashText } from './novelRun'

/** The criteria as they are used: trimmed and cut, the default ones when empty. */
export const gradeCriteria = (raw: string): string => raw.slice(0, JUDGE_CRITERIA_MAX).trim() || DEFAULT_GRADE_CRITERIA

export const criteriaHash = (criteria: string): string => hashText(gradeCriteria(criteria))

/** Whether an output can take a suggestion now: finished, whole, with text, and not decided by the user. */
export const awaitsVerdict = (i: DatasetItem): boolean => i.verdict === null && usable(i)

/** Whether the suggestion an output has (if any) still stands for a judge with these criteria. */
const stands = (i: DatasetItem, hash: string, req: { modelId: string; again?: boolean }): boolean => i.judged?.criteria === hash && (!req.again || i.judged.model === req.modelId)

/**
 * The outputs to judge: undecided, without a suggestion by these criteria (`again`: by these criteria and this model).
 * Flagged duplicates and refusals are left out, they have their reason already. `items` must be objects that are replaced
 * when they change, not changed in place: the flags remember them.
 */
export function judgeTargets(items: readonly DatasetItem[], req: { modelId: string; criteria: string; again?: boolean }): DatasetItem[] {
  const hash = criteriaHash(req.criteria)
  const flags = datasetFlags(items)
  return items.filter((i) => awaitsVerdict(i) && !stands(i, hash, req) && !flags.duplicate.has(i.id) && !flags.refusal.has(i.id))
}

export interface DatasetSuggestions {
  /** Ids of undecided outputs by their up-to-date suggestion: what bulk accept may change. */
  keep: string[]
  reject: string[]
  /** Undecided outputs whose suggestion was made by other criteria than the run's. */
  outdated: string[]
}

export function suggestions(run: Pick<DatasetRun, 'items' | 'judge'>): DatasetSuggestions {
  const out: DatasetSuggestions = { keep: [], reject: [], outdated: [] }
  const hash = run.judge ? criteriaHash(run.judge.criteria) : null
  for (const i of run.items) if (i.judged && awaitsVerdict(i)) out[i.judged.criteria === hash ? i.judged.pick : 'outdated'].push(i.id)
  return out
}

/** Whether these criteria are not the run's, but some of its suggestions were made by them: going back to them needs no judge. */
export function canGoBackTo(run: Pick<DatasetRun, 'items' | 'judge'>, criteria: string): boolean {
  const hash = criteriaHash(criteria)
  return hash !== (run.judge ? criteriaHash(run.judge.criteria) : null) && run.items.some((i) => i.judged?.criteria === hash && awaitsVerdict(i))
}
