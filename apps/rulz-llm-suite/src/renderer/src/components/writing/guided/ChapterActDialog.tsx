import { useState } from 'react'
import type { GuidedActGuide } from '@shared/guided'
import { KEEP_LABEL, actChoices, actPickLabel } from '../../../lib/guidedActsView'
import { useNovel } from '../../../stores/novel'
import { Button, Dialog, Field, Select } from '../../ui'

function Body({ guide, chapterId, chapterNo, title, label, onClose }: { guide: GuidedActGuide; chapterId: string; chapterNo: number; title: string; label: string; onClose: () => void }) {
  const choices = actChoices(guide, label)
  const { names, current, unmatched } = choices
  // A label that names no act starts on "Keep ...", so "No act" is a real change that clears it.
  const [pick, setPick] = useState(unmatched !== null ? KEEP_LABEL : current)
  const value = actPickLabel(pick, choices)
  const same = value === null
  const save = (): void => {
    if (value === null) return
    // The chapter's act label is saved through the Editor's own chapter edit (it checks the label is still what it was).
    void useNovel.getState().setChapter(chapterId, 'act', value, { was: label })
    onClose()
  }
  return (
    <>
      <div className="space-y-3 p-5">
        <p className="text-[13px] text-muted">
          The act of chapter {chapterNo}, {title}.{label.trim() && !current ? ` Its label "${label.trim()}" matches no act of the guide.` : ''}
        </p>
        <Field label="Act">
          <Select aria-label="Act" value={pick} onChange={(e) => setPick(e.target.value)}>
            {unmatched !== null && <option value={KEEP_LABEL}>{`Keep "${unmatched}" (no act of the guide)`}</option>}
            <option value="">No act</option>
            {names.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </Select>
        </Field>
      </div>
      <div className="flex justify-end gap-2 border-t border-border px-5 py-3">
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" disabled={same} onClick={save}>
          Save
        </Button>
      </div>
    </>
  )
}

/** The chapter menu's Act…: pick one of the guide's acts, or none. Saved as the chapter's `act` label. */
export function ChapterActDialog({
  open,
  onOpenChange,
  guide,
  chapterId,
  chapterNo,
  title,
  label
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  guide: GuidedActGuide
  chapterId: string
  chapterNo: number
  title: string
  label: string
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Act">
      {open && <Body guide={guide} chapterId={chapterId} chapterNo={chapterNo} title={title} label={label} onClose={() => onOpenChange(false)} />}
    </Dialog>
  )
}
