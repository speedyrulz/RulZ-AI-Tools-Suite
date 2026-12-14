// "Get help from another model" on the stuck card: which models to offer, how to mark them, and the answer a choice sends.
import { CLOUD_NOTE, RENTAL_NOTE } from '@shared/modes'
import type { PendingPrompt, PromptAnswer, StuckHelperModel } from '@shared/types'

/**
 * The models the stuck card offers. Only what the computer sent in `others`: a computer older than 0.29.0 never sends it, so
 * the phone never sends it a choice it can't follow. Never offered in notifications (they keep Keep going and Stop).
 */
export function helperChoices(prompt: PendingPrompt | null | undefined): StuckHelperModel[] {
  if (prompt?.kind !== 'stuck' || !Array.isArray(prompt.others)) return []
  return prompt.others.filter((m) => !!m && typeof m.id === 'string' && !!m.id && (m.where === 'local' || m.where === 'rental' || m.where === 'cloud'))
}

/** "Rented computer" / "OpenRouter, costs money" next to a model off this computer; empty for one on it. */
export function helperMarker(m: Pick<StuckHelperModel, 'where'>): string {
  return m.where === 'cloud' ? 'OpenRouter, costs money' : m.where === 'rental' ? 'Rented computer' : ''
}

/** The warning shown before a model off the computer takes over (the same as under the model picker); empty for one on it. */
export function helperWarning(m: Pick<StuckHelperModel, 'where'>): string {
  return m.where === 'cloud' ? CLOUD_NOTE : m.where === 'rental' ? RENTAL_NOTE : ''
}

/** The answer for a chosen model. A model off the computer carries the owner's yes (given by the confirm button). */
export function helperAnswer(m: StuckHelperModel): PromptAnswer {
  return { kind: 'stuck', decision: 'helper', model: m.id, ...(m.where !== 'local' ? { offMachineOk: true } : {}) }
}
