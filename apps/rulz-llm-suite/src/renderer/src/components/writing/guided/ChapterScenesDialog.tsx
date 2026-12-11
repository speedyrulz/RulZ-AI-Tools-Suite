import { useState } from 'react'
import { chapterOwnRange, sceneRangeFromFields, sceneRangeText } from '@shared/guidedPlan'
import { sceneTextOfRange, type GuidedSceneText } from '../../../lib/guidedForm'
import { chapterScenesStoryRange } from '../../../lib/guidedPlanView'
import { useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { Button, Dialog, Field, Input } from '../../ui'

function Body({ chapterId, chapterNo, title, onClose }: { chapterId: string; chapterNo: number; title: string; onClose: () => void }) {
  const plan = useGuided((s) => s.plan)
  const setup = useGuided((s) => s.story?.setup)
  const own = chapterOwnRange(plan, chapterId)
  const story = chapterScenesStoryRange(setup)
  const [text, setText] = useState<GuidedSceneText>(() => sceneTextOfRange(own))
  const [saving, setSaving] = useState(false)
  const [refused, setRefused] = useState<string | null>(null)
  const read = sceneRangeFromFields(text.from, text.to)
  const problem = 'problem' in read ? read.problem : null
  const save = async (range: ReturnType<typeof chapterOwnRange>): Promise<void> => {
    setSaving(true)
    const error = await useGuidedPlan.getState().setChapterScenes(chapterId, range)
    setSaving(false)
    if (error) setRefused(error)
    else onClose()
  }
  const type = (part: keyof GuidedSceneText, v: string): void => {
    setRefused(null)
    setText((t) => ({ ...t, [part]: v }))
  }
  const shown = problem ?? refused
  return (
    <>
      <div className="space-y-3 p-5">
        <p className="text-[13px] text-muted">
          How many scenes the AI plans for chapter {chapterNo}, {title}. Leave both empty to use the story&apos;s{story ? ` (${sceneRangeText(story)})` : ''}.
        </p>
        <Field label="Scenes per chapter" hint="1 to 12. One number is an exact count.">
          <div className="flex items-center gap-2">
            <Input
              className="w-24 text-right tabular-nums"
              inputMode="numeric"
              aria-label="Scenes, from"
              placeholder={story ? `From ${story.min}` : 'From'}
              aria-invalid={shown ? true : undefined}
              value={text.from}
              onChange={(e) => type('from', e.target.value)}
            />
            <span className="text-[11px] text-faint">to</span>
            <Input
              className="w-24 text-right tabular-nums"
              inputMode="numeric"
              aria-label="Scenes, to"
              placeholder={story ? `To ${story.max}` : 'To'}
              aria-invalid={shown ? true : undefined}
              value={text.to}
              onChange={(e) => type('to', e.target.value)}
            />
          </div>
        </Field>
        {shown && <p className="text-xs text-danger-text">{shown}</p>}
      </div>
      <div className="flex justify-end gap-2 border-t border-border px-5 py-3">
        <Button variant="ghost" disabled={saving || !own} onClick={() => void save(null)}>
          Use the story&apos;s default
        </Button>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!!problem || saving} onClick={() => void save('range' in read ? read.range : null)}>
          Save
        </Button>
      </div>
    </>
  )
}

/** A chapter's own scenes per chapter: From, To, Use the story's default, Save. Saved through guided:setChapterScenes. */
export function ChapterScenesDialog({ open, onOpenChange, chapterId, chapterNo, title }: { open: boolean; onOpenChange: (open: boolean) => void; chapterId: string; chapterNo: number; title: string }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Scenes per chapter">
      {open && <Body chapterId={chapterId} chapterNo={chapterNo} title={title} onClose={() => onOpenChange(false)} />}
    </Dialog>
  )
}
