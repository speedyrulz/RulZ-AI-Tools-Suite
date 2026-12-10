import { Sparkles } from 'lucide-react'
import { useState } from 'react'
import { storySize } from '@shared/guidedPlan'
import { DIALOG_TITLES, PLAN_COUNT_LIMITS, dialogPrefill, dialogProblem, type PlanDialog as PlanDialogState } from '../../../lib/guidedPlanView'
import { useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useNovel } from '../../../stores/novel'
import { Button, Dialog, Field, NumberInput, Textarea } from '../../ui'

const COUNT_LABEL: Record<string, string> = { chapters: 'How many chapters', scenes: 'How many scenes' }
const GO_LABEL: Record<PlanDialogState['kind'], string> = { chapters: 'Plan chapters', scenes: 'Plan scenes', all: 'Plan all remaining', redo: 'Redo this chapter' }

function Body({ dialog }: { dialog: PlanDialogState }) {
  const setup = useGuided((s) => s.story?.setup)
  const outline = useNovel((s) => s.state?.outline)
  const words = useNovel((s) => s.state?.words)
  const at = outline && dialog.chapterId ? outline.chapters.findIndex((c) => c.id === dialog.chapterId) : -1
  const planned = outline && at >= 0 ? { no: at + 1, title: outline.chapters[at].title } : null
  const starting = useGuidedPlan((s) => s.starting)
  const prefill = setup && outline && words ? dialogPrefill(dialog, setup, outline, words).count : 1
  const [count, setCount] = useState<number | null>(prefill)
  const [note, setNote] = useState('')
  const problem = dialogProblem(dialog, count, note)
  const perChapter = setup ? storySize(setup).scenesPerChapter : null
  const go = (): void => {
    if (problem) return
    void useGuidedPlan.getState().planFromDialog(count ?? prefill, note)
  }
  return (
    <>
      <div className="space-y-3 p-5">
        {dialog.kind === 'chapters' && <p className="text-[13px] text-muted">The AI plans the whole story from beginning to end, one title, act and synopsis per chapter. Chapters you already have are kept; new ones come after them.</p>}
        {dialog.kind === 'scenes' && <p className="text-[13px] text-muted">The AI plans the scenes of {planned ? `chapter ${planned.no}, ${planned.title}` : 'this chapter'}. If it already has planned scenes, the new list replaces them when you accept it (the old ones go to the project trash).</p>}
        {dialog.kind === 'all' && (
          <p className="text-[13px] text-muted">
            The AI plans a scene list for every chapter that has none yet, one chapter at a time, about {perChapter ?? 'a few'} scenes each (from your story size). Each list waits for your answer. You can stop at any time; lists already made stay.
          </p>
        )}
        {dialog.kind === 'redo' && <p className="text-[13px] text-muted">The AI writes a new title, act and synopsis for {planned ? `chapter ${planned.no}, ${planned.title}` : 'this chapter'}. Its scenes stay as they are.</p>}
        {(dialog.kind === 'chapters' || dialog.kind === 'scenes') && (
          <Field label={COUNT_LABEL[dialog.kind]} hint={`From your story size. ${PLAN_COUNT_LIMITS[dialog.kind][0]} to ${PLAN_COUNT_LIMITS[dialog.kind][1]}. Changing it here is for this run only.`}>
            <NumberInput className="w-24" value={count} min={PLAN_COUNT_LIMITS[dialog.kind][0]} max={PLAN_COUNT_LIMITS[dialog.kind][1]} step={1} onChange={setCount} />
          </Field>
        )}
        <Field label={dialog.kind === 'redo' ? 'What should change?' : 'Note (optional)'} hint={dialog.kind === 'redo' ? 'Required' : 'Anything the plan should keep in mind'}>
          <Textarea rows={3} aria-label="Note" value={note} onChange={(e) => setNote(e.target.value)} placeholder={dialog.kind === 'redo' ? 'For example: make it darker and move the betrayal here.' : undefined} />
        </Field>
        {problem && dialog.kind !== 'redo' && <p className="text-xs text-danger-text">{problem}</p>}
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

/** Plan chapters, Plan scenes, Plan all remaining and Redo: the count (prefilled from the story size) and a note. */
export function PlanDialog() {
  const dialog = useGuidedPlan((s) => s.dialog)
  return (
    <Dialog open={!!dialog} onOpenChange={(o) => !o && useGuidedPlan.getState().closeDialog()} title={dialog ? DIALOG_TITLES[dialog.kind] : 'Plan'}>
      {dialog && <Body key={`${dialog.kind}:${dialog.chapterId ?? ''}`} dialog={dialog} />}
    </Dialog>
  )
}
