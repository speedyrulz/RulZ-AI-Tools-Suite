import { useEffect, useState } from 'react'
import type { PhoneModel } from '@shared/phone'
import { MODELS_HELP, missingModelText, PLAN_MODEL_PLACEHOLDER, WRITE_MODEL_NOTE, WRITE_MODEL_PLACEHOLDER, writingModelWarning } from '../../lib/guidedModels'
import { link } from '../../lib/remote'
import { useGuided } from '../../stores/guided'
import { useGuidedPlan } from '../../stores/guidedPlan'
import { useProject } from '../../stores/project'
import { ModelPicker } from '../ModelPicker'
import { Row } from './parts'

/** The two pickers with their notes (props only). */
export function ModelsFields({ models, planModelId, writingModelId, disabled, onPlan, onWriting }: {
  models: PhoneModel[]
  planModelId: string | null
  writingModelId: string | null
  disabled: boolean
  onPlan: (id: string | null) => void
  onWriting: (id: string | null) => void
}) {
  const sorted = [...models].sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.name.localeCompare(b.name))
  const warning = writingModelWarning(planModelId, writingModelId)
  return (
    <>
      <Row label="Planning model" hint="Plans the story and answers your questions.">
        <ModelPicker label="Planning model" models={sorted} value={planModelId} onChange={onPlan} placeholder={PLAN_MODEL_PLACEHOLDER} missingLabel={missingModelText} disabled={disabled} />
      </Row>
      <Row label="Writing model" hint={WRITE_MODEL_NOTE}>
        <ModelPicker label="Writing model" models={sorted} value={writingModelId} onChange={onWriting} placeholder={WRITE_MODEL_PLACEHOLDER} missingLabel={missingModelText} disabled={disabled} />
        {warning && <p className="text-[12.5px] text-warn">{warning}</p>}
      </Row>
      <p className="text-[12px] text-faint">{MODELS_HELP}</p>
    </>
  )
}

/**
 * The Models section of the story overview. Shown only when the computer knows the Planning model (guided:get `twoModels`).
 * Each pick is saved at once: the Planning model through the setup path (`planModelId` only), the Writing model as the
 * project's `modelId`. A refused or stale save is reported by the store (toast, story read again).
 */
export function ModelsSection() {
  const twoModels = useGuidedPlan((s) => s.twoModels)
  const story = useGuided((s) => s.story)
  const form = useGuided((s) => s.form)
  const saving = useGuided((s) => s.settingsSaving)
  const savePlanModel = useGuided((s) => s.savePlanModel)
  const project = useProject((s) => s.state?.project)
  const setModel = useProject((s) => s.setModel)
  const [models, setModels] = useState<PhoneModel[] | null>(null)
  const [error, setError] = useState('')
  const open = twoModels && story !== null && project !== undefined
  useEffect(() => {
    if (!open) return
    let live = true
    link.invoke('writing:models').then(
      (m) => live && setModels(m),
      (e) => live && setError(e instanceof Error ? e.message : String(e))
    )
    return () => {
      live = false
    }
  }, [open])

  if (!open) return null
  return (
    <section className="space-y-3 rounded-2xl border border-border bg-panel p-3">
      <h3 className="text-[13px] font-medium tracking-wide text-faint uppercase">Models</h3>
      {error && <p className="text-[14px] text-danger">{error}</p>}
      {!error && !models && <p className="text-[14px] text-faint">Loading…</p>}
      {models && (
        <ModelsFields
          models={models}
          planModelId={story.setup.planModelId ?? null}
          writingModelId={project.modelId ?? null}
          disabled={saving || form?.readOnly === true}
          onPlan={(id) => void savePlanModel(id)}
          onWriting={(id) => void setModel(id)}
        />
      )}
    </section>
  )
}
