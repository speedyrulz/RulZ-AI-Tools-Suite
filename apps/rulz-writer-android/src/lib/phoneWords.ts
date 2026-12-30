// Some of the computer's sentences speak of its Editor tab; on the phone that place is the Write tab. Only these whole
// sentences are changed, where the computer's answers come in. "The Editor on the computer" stays as it is.
import { GUIDED_APPROVE_FILE_MESSAGE, GUIDED_SCENE_BAD_ID_MESSAGE } from '@shared/guidedScene'

const SENTENCES: readonly string[] = [GUIDED_SCENE_BAD_ID_MESSAGE, GUIDED_APPROVE_FILE_MESSAGE]
/** planApplyOps in shared/guidedPlan.ts (and the computer's own check before it). */
const WRITTEN_CHAPTER = /^Chapter \d+ already has written scenes; plan the rest in the Editor\.$/

export function phoneWords(text: string): string {
  return SENTENCES.includes(text) || WRITTEN_CHAPTER.test(text) ? text.replace('in the Editor', 'on the Write tab') : text
}

/** A computer's answer with the sentence it carries (`message` or `error`) in the phone's words; else the answer itself. */
export function phoneAnswer(value: unknown): unknown {
  if (!value || typeof value !== 'object') return value
  for (const key of ['message', 'error'] as const) {
    const said = (value as Record<string, unknown>)[key]
    if (typeof said === 'string' && phoneWords(said) !== said) return { ...value, [key]: phoneWords(said) }
  }
  return value
}
