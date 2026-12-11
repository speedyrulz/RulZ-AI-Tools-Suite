import { useState } from 'react'
import { RotateCcw } from 'lucide-react'
import type { GuidedScenePlan } from '@shared/guidedScene'
import { GUIDED_SCENE_LIMITS } from '@shared/guidedScene'
import { parsePlanForm, planFormChanged, staleLine, type PlanForm } from '../../../lib/guidedSceneView'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button, Input, Textarea } from '../../ui'
import { Section, TypedArea, TypedNotice } from './SceneParts'

function PlanFacts({ plan }: { plan: GuidedScenePlan }) {
  const rows: [string, string][] = [
    ['Where', plan.where],
    ['Mood', plan.mood],
    ['Must include', plan.mustInclude.join('; ')],
    ['Avoid', plan.avoid.join('; ')],
    ['Target words', plan.targetWords.toLocaleString('en-US')],
    ['Ending', plan.ending]
  ]
  return (
    <div className="space-y-3">
      <ol className="list-decimal space-y-1 pl-5 text-[13px]">
        {plan.beats.map((b, i) => (
          <li key={i}>{b}</li>
        ))}
      </ol>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[13px]">
        {rows
          .filter(([, v]) => v.trim())
          .map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-faint">{k}</dt>
              <dd className="min-w-0 break-words">{v}</dd>
            </div>
          ))}
      </dl>
      {(plan.missingPov || plan.missingPresent.length > 0) && (
        <p className="text-xs text-warn-text">
          Not found in the story bible: {[plan.missingPov, ...plan.missingPresent].filter(Boolean).join(', ')}. Add them as entries, or change the plan.
        </p>
      )}
    </div>
  )
}

/** The edit form: the plan's fields as text boxes, kept in the scene store (so a conflict keeps what was typed). */
function PlanEditForm({ planId, base }: { planId: string; base: GuidedScenePlan }) {
  useGuidedScene((s) => s.tick)
  const store = useGuidedScene.getState()
  const text = store.typed('planEdit', planId)
  const form: PlanForm = parsePlanForm(text, base)
  const write = (patch: Partial<PlanForm>): void => store.setTyped('planEdit', planId, JSON.stringify({ ...form, ...patch }))
  const L = GUIDED_SCENE_LIMITS
  return (
    <div className="space-y-3">
      <div className="space-y-1.5">
        <p className="text-[13px] font-medium">
          Beats ({L.beatsMin} to {L.beatsMax})
        </p>
        {form.beats.map((b, i) => (
          <div key={i} className="flex gap-2">
            <Textarea aria-label={`Beat ${i + 1}`} rows={2} value={b} onChange={(e) => write({ beats: form.beats.map((x, j) => (j === i ? e.target.value : x)) })} />
            <Button size="sm" variant="ghost" disabled={form.beats.length <= L.beatsMin} onClick={() => write({ beats: form.beats.filter((_, j) => j !== i) })}>
              Remove
            </Button>
          </div>
        ))}
        <Button size="sm" disabled={form.beats.length >= L.beatsMax} onClick={() => write({ beats: [...form.beats, ''] })}>
          Add a beat
        </Button>
      </div>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Where</span>
        <Input value={form.where} onChange={(e) => write({ where: e.target.value })} />
      </label>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Mood</span>
        <Input value={form.mood} onChange={(e) => write({ mood: e.target.value })} />
      </label>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Must include (one per line)</span>
        <Textarea rows={2} value={form.mustInclude} onChange={(e) => write({ mustInclude: e.target.value })} />
      </label>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Avoid (one per line)</span>
        <Textarea rows={2} value={form.avoid} onChange={(e) => write({ avoid: e.target.value })} />
      </label>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Target words</span>
        <Input inputMode="numeric" value={form.targetWords} onChange={(e) => write({ targetWords: e.target.value })} />
      </label>
      <label className="block space-y-1 text-[13px]">
        <span className="font-medium">Ending</span>
        <Input value={form.ending} onChange={(e) => write({ ending: e.target.value })} />
      </label>
      <TypedNotice kind="planEdit" id={planId} />
    </div>
  )
}

/** Step 2: the scene plan, Edit, Change something, Ask me more, Write this scene. */
export function PlanCard() {
  const view = useGuidedScene((s) => s.view)
  const calling = useGuidedScene((s) => s.calling)
  useGuidedScene((s) => s.tick)
  const can = useSceneCan()
  const [changing, setChanging] = useState(false)
  const store = useGuidedScene.getState()
  const plan = view?.plan
  if (!view || !plan) return null
  const off = calling > 0
  const editing = store.typedState('planEdit', plan.id).dirty
  const form = parsePlanForm(store.typed('planEdit', plan.id), plan.plan)
  const edited = editing && planFormChanged(form, plan.plan)
  const stale = staleLine(view)
  return (
    <Section title="Scene plan" hint={plan.warnings.length > 0 ? undefined : plan.modelId ? `Made with ${plan.modelId}` : undefined}>
      {stale && (
        <div role="status" className="flex flex-wrap items-center gap-2 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
          <span className="min-w-0 flex-1">{stale}</span>
          {can.redo && (
            <Button size="sm" disabled={off} onClick={() => void store.redo()}>
              <RotateCcw size={14} aria-hidden /> Redo with the change
            </Button>
          )}
        </div>
      )}
      {plan.warnings.map((w, i) => (
        <p key={i} className="text-xs text-warn-text">
          {w}
        </p>
      ))}
      {editing ? <PlanEditForm planId={plan.id} base={plan.plan} /> : <PlanFacts plan={plan.plan} />}
      {changing && !editing && (
        <div className="space-y-2">
          <TypedArea kind="planNote" id={plan.id} label="What should change in the plan?" placeholder="What should change in the plan?" />
          <div className="flex gap-2">
            <Button
              variant="primary"
              size="sm"
              disabled={off || !can.changePlan || store.typed('planNote', plan.id).trim() === ''}
              onClick={() => {
                void store.changePlan().then(() => setChanging(false))
              }}
            >
              Make a new plan
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setChanging(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        {editing ? (
          <>
            <Button variant="primary" disabled={off || !can.savePlan || !edited} onClick={() => void store.savePlanEdit()}>
              Save the plan
            </Button>
            <Button variant="ghost" onClick={() => store.useTheirs('planEdit', plan.id)}>
              Cancel edit
            </Button>
          </>
        ) : (
          <>
            <Button variant="primary" disabled={off || !can.writeScene} onClick={() => void store.writeScene()}>
              Write this scene
            </Button>
            <Button disabled={off || !can.savePlan} onClick={() => store.beginPlanEdit()}>
              Edit
            </Button>
            <Button disabled={off || !can.changePlan} onClick={() => setChanging((v) => !v)}>
              Change something
            </Button>
            <Button variant="ghost" disabled={off || !can.askMoreQuestions} onClick={() => void store.askMoreQuestions()}>
              Ask me more
            </Button>
          </>
        )}
      </div>
    </Section>
  )
}
