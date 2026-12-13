import type { GuidedDraftMethod, GuidedSetup } from '@shared/guided'
import { DRAFT_METHOD_LABELS, QUESTIONS_PER_ROUND_CHOICES, settingsOf } from '../../../lib/guidedBookView'
import { ACTIVE_MODEL_LABEL, MODELS_HELP, SAME_AS_WRITING_LABEL, WRITING_MODEL_NOTE, modelChoices, planModelOf, writingModelWarning } from '../../../lib/guidedModelsView'
import { useGuided } from '../../../stores/guided'
import { useGuidedStory } from '../../../stores/guidedStory'
import { useModels } from '../../../stores/models'
import { useNovel } from '../../../stores/novel'
import { Field, Select, Switch } from '../../ui'

/** The Planning and Writing model pickers (0.61.0). The Writing model is the project's model, saved like ProjectPanel's. */
function ModelsSettings({ planModelId, off, save }: { planModelId: string | null; off: boolean; save: (patch: Partial<GuidedSetup>) => Promise<void> }) {
  const models = useModels((s) => s.models)
  const writingModelId = useNovel((s) => s.state?.project.modelId ?? null)
  const warning = writingModelWarning(planModelId, writingModelId)
  return (
    <div className="space-y-2" role="group" aria-label="Models">
      <Field label="Planning model" hint="Wizards, planning, questions, Story check and the updates after Approve.">
        <Select aria-label="Planning model" value={planModelId ?? ''} disabled={off} onChange={(e) => void save({ planModelId: e.target.value || null })}>
          {modelChoices(SAME_AS_WRITING_LABEL, models, planModelId).map((c) => (
            <option key={c.value} value={c.value}>
              {c.label}
            </option>
          ))}
        </Select>
      </Field>
      <Field label="Writing model" hint={WRITING_MODEL_NOTE}>
        <Select aria-label="Writing model" value={writingModelId ?? ''} disabled={off} onChange={(e) => void useNovel.getState().patchProject({ modelId: e.target.value || null })}>
          {modelChoices(ACTIVE_MODEL_LABEL, models, writingModelId).map((c) => (
            <option key={c.value} value={c.value}>
              {c.label}
            </option>
          ))}
        </Select>
      </Field>
      {warning && (
        <p role="alert" className="text-xs text-danger-text">
          {warning}
        </p>
      )}
      <p className="text-[11px] text-faint">{MODELS_HELP}</p>
    </div>
  )
}

/**
 * The four per-story writing settings (12.9), saved at once with the story's rev. They sit in the Overview's Story settings
 * block, next to the S1 fields. Nothing here needs a model.
 */
export function StorySettings({ locked }: { locked: boolean }) {
  const setup = useGuided((s) => s.story?.setup)
  const saving = useGuidedStory((s) => s.settingsSaving)
  const message = useGuidedStory((s) => s.settingsMessage)
  if (!setup) return null
  const v = settingsOf(setup)
  const save = useGuidedStory.getState().saveSetting
  const off = locked || saving
  return (
    <div className="space-y-2" role="group" aria-label="Writing settings">
      <Field inline label="Start the next scene by itself" hint="After an Approve, the next scene's questions begin.">
        <Switch checked={v.autoQuestions} disabled={off} onCheckedChange={(on) => void save({ autoQuestions: on })} />
      </Field>
      <Field inline label="Skip the questions for every scene" hint="Start this scene goes straight to the plan.">
        <Switch checked={v.skipQuestions} disabled={off} onCheckedChange={(on) => void save({ skipQuestions: on })} />
      </Field>
      <Field label="Questions per round" hint="1 to 8">
        <Select aria-label="Questions per round" value={String(v.questionsPerRound)} disabled={off} onChange={(e) => void save({ questionsPerRound: Number(e.target.value) })}>
          {QUESTIONS_PER_ROUND_CHOICES.map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </Select>
      </Field>
      <Field label="Draft method">
        <Select aria-label="Draft method" value={v.draftMethod} disabled={off} onChange={(e) => void save({ draftMethod: e.target.value as GuidedDraftMethod })}>
          {(Object.keys(DRAFT_METHOD_LABELS) as GuidedDraftMethod[]).map((k) => (
            <option key={k} value={k}>
              {DRAFT_METHOD_LABELS[k]}
            </option>
          ))}
        </Select>
      </Field>
      <ModelsSettings planModelId={planModelOf(setup)} off={off} save={save} />
      {message && (
        <p role="alert" className="text-xs text-danger-text">
          {message}
        </p>
      )}
    </div>
  )
}
