import { useMemo } from 'react'
import { toast } from 'sonner'
import type { GuidedScenePlan } from '@shared/guidedScene'
import { characterOptions, togglePresent } from '../../lib/guidedPlan'
import { draftKey, formToPlan, missingInPlan, planFormChanged, planToForm, type PlanForm } from '../../lib/guidedScene'
import { useGuided } from '../../stores/guided'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { Button, Input, Select, Textarea } from '../ui'
import { Card, ConflictNote, DraftArea, Line, useScene } from './SceneSheet'
import { PresentChips, Row } from './parts'

/** The scene plan card: plain rows, names the story bible does not have, Change something, Edit, Ask more questions, Write this scene. */
export function PlanSection() {
  const ctx = useScene()!
  const { view, can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const editing = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'planEdit', 0)])
  const note = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'planNote', 0)])
  const setDraft = useGuidedScene((s) => s.setDraft)
  const removeDraft = useGuidedScene((s) => s.removeDraft)
  const changePlan = useGuidedScene((s) => s.changePlan)
  const askMore = useGuidedScene((s) => s.askMoreQuestions)
  const writeScene = useGuidedScene((s) => s.writeScene)
  const redo = useGuidedScene((s) => s.redo)
  const bible = useProject((s) => s.state?.bible) ?? []
  const planFile = view.plan
  const plan = planFile?.plan ?? null
  const nameOf = (id: string | null): string => (id ? (bible.find((e) => e.id === id)?.name ?? id) : '')
  const missing = useMemo(() => (plan ? missingInPlan(plan) : []), [plan])
  const addCharacter = useGuided((s) => s.addCharacter)
  const close = useGuidedScene((s) => s.close)
  const addMissing = (name: string): void => {
    close()
    addCharacter(name)
  }

  if (!plan) {
    return (
      <Card>
        <Line tone="warn">The plan of this scene could not be read. You can ask for questions again.</Line>
        <Button className="w-full" disabled={!can('askMoreQuestions')} onClick={() => void askMore()}>
          Ask more questions
        </Button>
      </Card>
    )
  }

  return (
    <div className="space-y-4">
      {view.staleBasis.length > 0 && (
        <Card>
          <Line tone="warn">Saved details changed since this plan was written: {view.staleBasis.map((b) => b.label).join(', ')}.</Line>
          {can('redo') && (
            <Button size="sm" onClick={() => void redo()}>
              Redo with the change
            </Button>
          )}
        </Card>
      )}
      {planFile?.warnings.map((w) => (
        <Line key={w} tone="warn">
          {w}
        </Line>
      ))}

      {editing ? (
        <Editor base={plan} />
      ) : (
        <Card>
          <h2 className="text-[15px] font-medium">The scene plan</h2>
          <ol className="list-decimal space-y-1 pl-5 text-[14.5px]">
            {plan.beats.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ol>
          <Facts label="Point of view" value={nameOf(plan.pov)} />
          <Facts label="Who is there" value={plan.present.map(nameOf).join(', ')} />
          <Facts label="Where" value={plan.where} />
          <Facts label="Mood" value={plan.mood} />
          <Facts label="Must include" value={plan.mustInclude.join('; ')} />
          <Facts label="Avoid" value={plan.avoid.join('; ')} />
          <Facts label="Length" value={`${plan.targetWords.toLocaleString('en-US')} words`} />
          <Facts label="Ending" value={plan.ending} />
          {missing.length > 0 && (
            <div className="space-y-1.5">
              <p className="text-[13px] text-warn-text">Not in the story bible: {missing.join(', ')}</p>
              <div className="flex flex-wrap gap-2">
                {missing.map((m) => (
                  <Button key={m} size="sm" onClick={() => addMissing(m)}>
                    Add character: {m}
                  </Button>
                ))}
              </div>
            </div>
          )}
          <Button className="w-full" disabled={!can('savePlan')} onClick={() => setDraft('planEdit', 0, JSON.stringify(planToForm(plan)), { label: 'Your edits to the scene plan' })}>
            Edit
          </Button>
        </Card>
      )}

      <Card>
        <Row label="Change something" hint="Say what to change. The AI writes a new plan from it.">
          <DraftArea field="planNote" label="What to change in the plan" rows={3} placeholder="For example: make the ending quieter" />
        </Row>
        <Button className="w-full" disabled={!can('changePlan') || (note?.text ?? '').trim() === '' || !!note?.conflict} onClick={() => void changePlan(note?.text ?? '')}>
          Change the plan
        </Button>
      </Card>

      {editing && <Line tone="faint">Save or cancel your edits before you write the scene.</Line>}
      <div className="space-y-2">
        <Button
          variant="primary"
          className="w-full"
          disabled={!can('writeScene') || !!editing}
          onClick={() => {
            if (editing) return toast.error('Save or cancel your edits first.')
            void writeScene()
          }}
        >
          Write this scene
        </Button>
        <Button className="w-full" disabled={!can('askMoreQuestions') || !!editing} onClick={() => void askMore()}>
          Ask more questions
        </Button>
        {editing && (
          <Button className="w-full" variant="ghost" onClick={() => removeDraft('planEdit', 0)}>
            Cancel my edits
          </Button>
        )}
      </div>
    </div>
  )
}

function Facts({ label, value }: { label: string; value: string }) {
  if (!value.trim()) return null
  return (
    <div>
      <p className="text-[12.5px] text-faint">{label}</p>
      <p className="text-[14.5px] whitespace-pre-wrap">{value}</p>
    </div>
  )
}

/** The plan's fields as inputs. The form lives in the typed texts, so closing the sheet keeps it. */
function Editor({ base }: { base: GuidedScenePlan }) {
  const ctx = useScene()!
  const { can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const draft = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'planEdit', 0)])
  const setDraft = useGuidedScene((s) => s.setDraft)
  const removeDraft = useGuidedScene((s) => s.removeDraft)
  const savePlan = useGuidedScene((s) => s.savePlan)
  const bible = useProject((s) => s.state?.bible) ?? []
  const people = useMemo(() => characterOptions(bible), [bible])
  const form: PlanForm = useMemo(() => {
    try {
      return draft ? (JSON.parse(draft.text) as PlanForm) : planToForm(base)
    } catch {
      return planToForm(base)
    }
  }, [draft, base])
  const set = (patch: Partial<PlanForm>): void => setDraft('planEdit', 0, JSON.stringify({ ...form, ...patch }), { label: 'Your edits to the scene plan' })
  const built = formToPlan(form, base)
  const changed = planFormChanged(form, base)

  return (
    <Card>
      <h2 className="text-[15px] font-medium">Edit the plan</h2>
      {draft?.conflict && <ConflictNote field="planEdit" />}
      <Row label="Beats" hint="One beat per line, 3 to 7.">
        <Textarea rows={6} value={form.beats} onChange={(e) => set({ beats: e.target.value })} />
      </Row>
      <Row label="Point of view">
        <Select value={form.pov ?? ''} onChange={(e) => set({ pov: e.target.value || null })}>
          <option value="">Not set</option>
          {people.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </Select>
      </Row>
      <Row label="Who is there">
        <PresentChips people={people} present={form.present} onToggle={(id) => set({ present: togglePresent(form.present, id) })} />
      </Row>
      <Row label="Where">
        <Input value={form.where} onChange={(e) => set({ where: e.target.value })} />
      </Row>
      <Row label="Mood">
        <Input value={form.mood} onChange={(e) => set({ mood: e.target.value })} />
      </Row>
      <Row label="Must include" hint="One per line.">
        <Textarea rows={3} value={form.mustInclude} onChange={(e) => set({ mustInclude: e.target.value })} />
      </Row>
      <Row label="Avoid" hint="One per line.">
        <Textarea rows={3} value={form.avoid} onChange={(e) => set({ avoid: e.target.value })} />
      </Row>
      <Row label="Length in words">
        <Input type="text" inputMode="numeric" value={form.targetWords} onChange={(e) => set({ targetWords: e.target.value.replace(/[^0-9]/g, '') })} />
      </Row>
      <Row label="Ending">
        <Input value={form.ending} onChange={(e) => set({ ending: e.target.value })} />
      </Row>
      {'problem' in built && changed && <Line tone="warn">{built.problem}</Line>}
      <div className="flex gap-2">
        <Button
          variant="primary"
          disabled={!can('savePlan') || 'problem' in built || !changed || !!draft?.conflict}
          onClick={() => {
            if ('plan' in built) void savePlan(built.plan)
          }}
        >
          Save
        </Button>
        <Button variant="ghost" onClick={() => removeDraft('planEdit', 0)}>
          Cancel
        </Button>
      </div>
    </Card>
  )
}
