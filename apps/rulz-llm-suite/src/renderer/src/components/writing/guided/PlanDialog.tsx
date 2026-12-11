import { Sparkles } from 'lucide-react'
import { useMemo, useState } from 'react'
import { sceneRangeFromFields } from '@shared/guidedPlan'
import { ACT_TEXT, MODEL_SPLITS_TEXT, planActsInfo, planFixOf, startedSceneIds } from '../../../lib/guidedActsView'
import { sceneTextOfRange, type GuidedSceneText } from '../../../lib/guidedForm'
import { DIALOG_TITLES, PLAN_COUNT_LIMITS, countFromText, dialogPrefill, dialogProblem, planAllScenesText, type PlanDialog as PlanDialogState } from '../../../lib/guidedPlanView'
import { useGuided } from '../../../stores/guided'
import { useGuidedActs } from '../../../stores/guidedActs'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useNovel } from '../../../stores/novel'
import { Button, Dialog, Field, Input, Textarea } from '../../ui'

const GO_LABEL: Record<PlanDialogState['kind'], string> = { chapters: 'Plan chapters', scenes: 'Plan scenes', all: 'Plan all remaining', redo: 'Redo this chapter' }

function Body({ dialog }: { dialog: PlanDialogState }) {
  const setup = useGuided((s) => s.story?.setup)
  const plan = useGuided((s) => s.plan)
  const outline = useNovel((s) => s.state?.outline)
  const words = useNovel((s) => s.state?.words)
  const at = outline && dialog.chapterId ? outline.chapters.findIndex((c) => c.id === dialog.chapterId) : -1
  const planned = outline && at >= 0 ? { no: at + 1, title: outline.chapters[at].title } : null
  const starting = useGuidedPlan((s) => s.starting)
  const prefill = setup && outline && words ? dialogPrefill(dialog, setup, outline, words, plan) : { count: 1 }
  // The numbers are typed text, never clamped: a value out of range shows its sentence and Plan stays off until it is fixed.
  const [countText, setCountText] = useState(String(prefill.count))
  const [scenes, setScenes] = useState<GuidedSceneText>(() => sceneTextOfRange(prefill.range ?? null))
  const [note, setNote] = useState('')
  const count = countFromText(countText)
  const sceneList = useGuidedScene((s) => s.list)
  // 0.59.0: with an act guide the count follows the guide (model: the typed count, split over the acts; author: the acts' remaining chapters).
  const actInfo = useMemo(() => (dialog.kind === 'chapters' ? planActsInfo(plan, setup, outline, words, startedSceneIds(sceneList)) : { mode: 'none' as const }), [dialog.kind, plan, setup, outline, words, sceneList])
  const authorRefused = actInfo.mode === 'author' && !actInfo.check.ok ? actInfo.check : null
  const authorCount = actInfo.mode === 'author' && actInfo.check.ok ? actInfo.check.total : null
  const fix = authorRefused ? planFixOf(authorRefused) : null
  const [fixing, setFixing] = useState(false)
  const [fixError, setFixError] = useState<string | null>(null)
  const runFix = async (): Promise<void> => {
    if (!fix) return
    setFixing(true)
    setFixError(null)
    const error = fix.kind === 'useSum' ? await useGuidedActs.getState().useChapterCount(fix.sum) : await useGuidedActs.getState().matchCounts()
    setFixing(false)
    setFixError(error)
  }
  const baseProblem = dialogProblem(dialog, actInfo.mode === 'author' ? (authorCount ?? prefill.count) : dialog.kind === 'scenes' ? scenes : count, note)
  const problem = authorRefused ? authorRefused.message : baseProblem
  const go = (): void => {
    if (problem) return
    if (dialog.kind === 'scenes') {
      const r = sceneRangeFromFields(scenes.from, scenes.to)
      void useGuidedPlan.getState().planFromDialog('range' in r ? r.range : null, note)
    } else void useGuidedPlan.getState().planFromDialog(authorCount ?? count ?? prefill.count, note)
  }
  return (
    <>
      <div className="space-y-3 p-5">
        {dialog.kind === 'chapters' && <p className="text-[13px] text-muted">The AI plans the whole story from beginning to end, one title, act and synopsis per chapter. Chapters you already have are kept; new ones come after them.</p>}
        {dialog.kind === 'scenes' && <p className="text-[13px] text-muted">The AI plans the scenes of {planned ? `chapter ${planned.no}, ${planned.title}` : 'this chapter'}. If it already has planned scenes, the new list replaces them when you accept it (the old ones go to the project trash).</p>}
        {dialog.kind === 'all' && (
          <>
            <p className="text-[13px] text-muted">The AI plans a scene list for every chapter that has none yet, one chapter at a time. Each list waits for your answer. You can stop at any time; lists already made stay.</p>
            <p className="text-[13px] text-muted">{planAllScenesText(setup)}</p>
          </>
        )}
        {dialog.kind === 'redo' && <p className="text-[13px] text-muted">The AI writes a new title, act and synopsis for {planned ? `chapter ${planned.no}, ${planned.title}` : 'this chapter'}. Its scenes stay as they are.</p>}
        {dialog.kind === 'chapters' && actInfo.mode === 'model' && <p className="text-[13px] text-muted">{MODEL_SPLITS_TEXT}</p>}
        {dialog.kind === 'chapters' && actInfo.mode === 'author' && (
          <div className="space-y-1.5" aria-label="Chapters per act">
            <p className="text-[13px] font-medium">{ACT_TEXT.perAct}</p>
            <ul className="space-y-1">
              {actInfo.guide.list.map((a, i) => (
                <li key={a.id} className="flex items-baseline justify-between gap-3 text-[13px]">
                  <span className="min-w-0 truncate">{a.name}</span>
                  <span className="shrink-0 text-xs text-faint tabular-nums">
                    {Math.max(0, (a.chapters ?? 0) - (actInfo.have[i] ?? 0))} to plan ({actInfo.have[i] ?? 0} of {a.chapters ?? 0} chapters)
                  </span>
                </li>
              ))}
            </ul>
            {authorCount !== null && <p className="text-xs text-body tabular-nums">{`Total: ${authorCount} new chapters`}</p>}
            {authorRefused?.problem === 'sum' && <p className="text-xs text-body tabular-nums">{`Total: the counts add up to ${authorRefused.sum} of ${actInfo.storyChapters} chapters`}</p>}
          </div>
        )}
        {dialog.kind === 'chapters' && actInfo.mode !== 'author' && (
          <Field label="How many chapters" hint={`From your story size. ${PLAN_COUNT_LIMITS.chapters[0]} to ${PLAN_COUNT_LIMITS.chapters[1]}. Changing it here is for this run only.`}>
            <Input
              className="w-24 text-right tabular-nums"
              inputMode="numeric"
              aria-label="How many chapters"
              aria-invalid={problem ? true : undefined}
              value={countText}
              onChange={(e) => setCountText(e.target.value)}
            />
          </Field>
        )}
        {dialog.kind === 'scenes' && (
          <Field label="How many scenes" hint={`From this chapter's range. ${PLAN_COUNT_LIMITS.scenes[0]} to ${PLAN_COUNT_LIMITS.scenes[1]}. One number is an exact count.`}>
            <div className="flex items-center gap-2">
              <Input
                className="w-24 text-right tabular-nums"
                inputMode="numeric"
                aria-label="Scenes, from"
                placeholder="From"
                aria-invalid={problem ? true : undefined}
                value={scenes.from}
                onChange={(e) => setScenes((s) => ({ ...s, from: e.target.value }))}
              />
              <span className="text-[11px] text-faint">to</span>
              <Input
                className="w-24 text-right tabular-nums"
                inputMode="numeric"
                aria-label="Scenes, to"
                placeholder="To"
                aria-invalid={problem ? true : undefined}
                value={scenes.to}
                onChange={(e) => setScenes((s) => ({ ...s, to: e.target.value }))}
              />
            </div>
          </Field>
        )}
        {dialog.kind === 'scenes' && <p className="text-xs text-faint">A change here is for this run only. To keep a range for this chapter, set it in the chapter&apos;s menu.</p>}
        <Field label={dialog.kind === 'redo' ? 'What should change?' : 'Note (optional)'} hint={dialog.kind === 'redo' ? 'Required' : 'Anything the plan should keep in mind'}>
          <Textarea rows={3} aria-label="Note" value={note} onChange={(e) => setNote(e.target.value)} placeholder={dialog.kind === 'redo' ? 'For example: make it darker and move the betrayal here.' : undefined} />
        </Field>
        {problem && dialog.kind !== 'redo' && <p className="text-xs text-danger-text">{problem}</p>}
        {fix && (
          <div>
            <Button size="sm" disabled={fixing} onClick={() => void runFix()}>
              {fix.label}
            </Button>
          </div>
        )}
        {fixError && <p className="text-xs text-danger-text">{fixError}</p>}
      </div>
      <div className="flex justify-end gap-2 border-t border-border px-5 py-3">
        <Button variant="ghost" onClick={() => useGuidedPlan.getState().closeDialog()}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!!problem || starting} onClick={go}>
          <Sparkles size={16} aria-hidden /> {GO_LABEL[dialog.kind]}
        </Button>
      </div>
    </>
  )
}

/** Plan chapters, Plan scenes, Plan all remaining and Redo: the numbers (prefilled from the story size and the chapter) and a note. */
export function PlanDialog() {
  const dialog = useGuidedPlan((s) => s.dialog)
  return (
    <Dialog open={!!dialog} onOpenChange={(o) => !o && useGuidedPlan.getState().closeDialog()} title={dialog ? DIALOG_TITLES[dialog.kind] : 'Plan'}>
      {dialog && <Body key={`${dialog.kind}:${dialog.chapterId ?? ''}`} dialog={dialog} />}
    </Dialog>
  )
}
