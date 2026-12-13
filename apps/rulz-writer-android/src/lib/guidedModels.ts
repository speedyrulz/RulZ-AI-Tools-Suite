import { GUIDED_WRITING_MODEL_MISSING_MESSAGE } from '@shared/guidedScene'
import { isCloudId, missingModelLabel } from './mode'

// The Models section of the guided story's overview (0.61.0): a Planning model (setup.planModelId) and a Writing model (the
// project's modelId). Pure helpers, so the rules are tested without a screen.

export const PLAN_MODEL_PLACEHOLDER = 'Same as the Writing model'
export const WRITE_MODEL_PLACEHOLDER = 'The model that is active on the computer'
export const MODELS_HELP =
  'The Writing model writes scene drafts, writes them again, and makes changes that rewrite scene text. The Planning model does everything else: the bible wizards, planning, scene questions and plans, Story check and the updates after you approve a scene. LLM Suite switches between them by itself: it keeps both loaded when they fit in memory together, and otherwise unloads the other one first.'
export const WRITE_MODEL_NOTE = 'This is also the model for Writing mode.'

/** A chosen id that is no longer in the model list is still shown, not dropped. */
export const missingModelText = (id: string): string => (isCloudId(id) ? missingModelLabel(id) : `${id} (not in your models)`)

/** The warning next to the Writing picker: a Planning model is chosen and the Writing model is empty. */
export function writingModelWarning(planModelId: string | null, writingModelId: string | null): string | null {
  return planModelId && !writingModelId ? GUIDED_WRITING_MODEL_MISSING_MESSAGE : null
}
