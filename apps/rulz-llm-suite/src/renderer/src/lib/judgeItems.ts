// Judge model (0.76.0): which pairs of a compare session or a benchmark run go to the judge, in candidate terms.
import type { CompareSession } from '@shared/compare'
import type { JudgeItem } from '@shared/judge'
import type { WritingBenchRun } from '@shared/writingBench'

/** Turns whose two replies both finished with text; with `again`, also those the judge already decided. */
export function compareJudgeItems(session: CompareSession, again = false): JudgeItem[] {
  return session.turns
    .filter((t) => (again || !t.judge) && t.a.status === 'done' && t.b.status === 'done' && t.a.text.trim() && t.b.text.trim())
    .map((t) => ({ key: t.id, task: t.prompt, a: t.a.text, b: t.b.text }))
}

/** Pairs of the run; with `again`, also those the judge already decided. 'a' is the output shown as A. */
export function wbenchJudgeItems(run: WritingBenchRun, again = false): JudgeItem[] {
  const outputs = new Map(run.outputs.map((o) => [o.key, o]))
  const prompts = new Map(run.prompts.map((p) => [p.id, p]))
  const out: JudgeItem[] = []
  for (const p of run.pairs) {
    if (!again && p.judge) continue
    const a = outputs.get(p.a)
    const b = outputs.get(p.b)
    const prompt = prompts.get(p.promptId)
    if (!a?.text.trim() || !b?.text.trim() || !prompt) continue
    out.push({ key: p.id, task: prompt.text, a: a.text, b: b.text })
  }
  return out
}

/** How many pairs the judge decided of how many there are. */
export function judgedCount(items: { judge?: unknown }[]): number {
  return items.filter((x) => !!x.judge).length
}
