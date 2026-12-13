import { useState } from 'react'
import { chapterOwnRange, sceneRangeFromFields, sceneRangeLabel } from '@shared/guidedPlan'
import { planDefaults } from '../../lib/guidedPlan'
import { sceneFieldsOf } from '../../lib/guidedForm'
import { useGuided } from '../../stores/guided'
import { useGuidedPlan } from '../../stores/guidedPlan'
import { Button, Field, Input, Sheet } from '../ui'

/** "Scenes per chapter...": the chapter's own scene range (it wins over the story's), or the story's default again. */
export function ChapterScenesSheet({ chapterId, title, onClose }: { chapterId: string; title: string; onClose: () => void }) {
  const plan = useGuidedPlan((s) => s.plan)
  const story = useGuided((s) => s.story)
  const save = useGuidedPlan((s) => s.setChapterScenes)
  const own = chapterOwnRange(plan, chapterId)
  const story_ = planDefaults(story).sceneRange
  const [text, setText] = useState(() => sceneFieldsOf(own))
  const [saving, setSaving] = useState(false)
  const read = sceneRangeFromFields(text.from, text.to)
  const problem = 'problem' in read ? read.problem : null

  const send = async (range: { min: number; max: number } | null): Promise<void> => {
    setSaving(true)
    const ok = await save(chapterId, range)
    setSaving(false)
    if (ok) onClose()
  }

  return (
    <Sheet
      open
      onOpenChange={(o) => !o && onClose()}
      title={`Scenes per chapter for “${title}”`}
      description={own ? `This chapter: ${sceneRangeLabel(own).toLowerCase()}.` : `This chapter uses the story’s default (${sceneRangeLabel(story_).toLowerCase()}).`}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={saving || problem !== null} onClick={() => void send('range' in read ? read.range : null)}>
            Save
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <Field label="Scenes per chapter" hint="1 to 12. One number means exactly that many. The AI picks a number in this range when it plans the chapter’s scenes.">
          <div className="flex items-center gap-2">
            <label className="text-[12.5px] text-faint" htmlFor="chapter-scenes-from">
              From
            </label>
            <Input
              id="chapter-scenes-from"
              className="w-20 text-right"
              type="text"
              inputMode="numeric"
              placeholder={String(story_.min)}
              value={text.from}
              disabled={saving}
              onChange={(e) => setText({ ...text, from: e.target.value })}
            />
            <label className="text-[12.5px] text-faint" htmlFor="chapter-scenes-to">
              To
            </label>
            <Input
              id="chapter-scenes-to"
              className="w-20 text-right"
              type="text"
              inputMode="numeric"
              placeholder={String(story_.max)}
              value={text.to}
              disabled={saving}
              onChange={(e) => setText({ ...text, to: e.target.value })}
            />
          </div>
          {problem && <p className="text-[12.5px] text-warn">{problem}</p>}
        </Field>
        <Button disabled={saving || own === null} onClick={() => void send(null)}>
          Use the story’s default
        </Button>
      </div>
    </Sheet>
  )
}
