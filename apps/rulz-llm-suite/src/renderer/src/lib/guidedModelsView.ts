// Guided writing, two models (0.61.0): what the Models section of the story settings shows. Pure, so a test can check it
// without rendering. The Planning model is setup.planModelId (null = same as the Writing model); the Writing model is the
// project's modelId (null = the model active on the computer).
import type { GuidedSetup } from '@shared/guided'

export const SAME_AS_WRITING_LABEL = 'Same as the Writing model'
export const ACTIVE_MODEL_LABEL = 'The model that is active on the computer'
export const NOT_IN_MODELS_SUFFIX = '(not in your models)'
export const WRITING_MODEL_NOTE = 'This is also the model Writing mode uses for this project.'
export const MODELS_HELP =
  'The Writing model drafts scenes, writes them again and makes changes that rewrite scene text. The Planning model does the rest: the wizards, planning, questions, the Story check and the updates after Approve. LLM Suite switches between them by itself: it keeps both loaded when they fit in memory together, otherwise it unloads the other one first.'
export const WRITING_MODEL_MISSING = 'Choose a Writing model for this story. With a separate Planning model, the active model could be the Planning model.'

export interface ModelChoice {
  value: string
  label: string
}

export function planModelOf(setup: Pick<GuidedSetup, 'planModelId'>): string | null {
  const id = setup.planModelId ?? null
  return typeof id === 'string' && id !== '' ? id : null
}

/** The options of one picker: the empty choice, the chosen id when the library no longer has it, then the library. */
export function modelChoices(emptyLabel: string, models: ReadonlyArray<{ id: string; name: string }>, chosen: string | null): ModelChoice[] {
  const out: ModelChoice[] = [{ value: '', label: emptyLabel }]
  if (chosen && !models.some((m) => m.id === chosen)) out.push({ value: chosen, label: `${chosen} ${NOT_IN_MODELS_SUFFIX}` })
  for (const m of models) out.push({ value: m.id, label: m.name })
  return out
}

/** The warning next to the Writing picker: a Planning model is chosen and the Writing model is empty. */
export function writingModelWarning(planModelId: string | null, writingModelId: string | null): string | null {
  return planModelId && !writingModelId ? WRITING_MODEL_MISSING : null
}
