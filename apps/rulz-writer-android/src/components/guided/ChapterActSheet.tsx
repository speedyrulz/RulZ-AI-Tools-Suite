import { useState } from 'react'
import type { GuidedActGuide } from '@shared/guided'
import { findChapter } from '@shared/novelOutline'
import { actIndexOf } from '@shared/guidedPlan'
import { chapterActEdit } from '../../lib/guidedPlan'
import { useProject } from '../../stores/project'
import { Button, Field, Select, Sheet } from '../ui'

/** "Act...": gives a chapter one of the guide's acts (or none), through the same chapter edit as the Edit sheet. */
export function ChapterActSheet({ chapterId, guide, onClose }: { chapterId: string; guide: GuidedActGuide; onClose: () => void }) {
  const patch = useProject((s) => s.patchOutlineChecked)
  const [base] = useState<string | null>(() => findChapter(useProject.getState().state!.outline, chapterId)?.chapter.act ?? null)
  const [value, setValue] = useState(() => {
    // A label that names an act is shown as that act, spelled as the guide spells it.
    const i = base === null ? -1 : actIndexOf(guide, base)
    return i >= 0 ? guide.list[i].name : (base ?? '')
  })
  const [busy, setBusy] = useState(false)
  const [conflict, setConflict] = useState(false)
  if (base === null) return null
  const known = actIndexOf(guide, base) >= 0

  const save = async (): Promise<void> => {
    const edit = chapterActEdit(chapterId, base, value)
    if (edit.ops.length === 0) return onClose()
    setBusy(true)
    const result = await patch(edit.ops, edit.expect)
    setBusy(false)
    if (result === 'ok') onClose()
    else if (result === 'conflict') setConflict(true)
  }

  return (
    <Sheet
      open
      onOpenChange={(o) => !o && !busy && onClose()}
      title="Act"
      description={conflict ? 'This chapter changed on another screen. It has been reloaded. Close this and open Act again.' : undefined}
      footer={
        <>
          <Button onClick={onClose}>{conflict ? 'Close' : 'Cancel'}</Button>
          {!conflict && (
            <Button variant="primary" disabled={busy} onClick={() => void save()}>
              Save
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <Field label="Act" hint="The chapter goes under this act in the chapter guide.">
          <Select aria-label="Act" value={value} onChange={(e) => setValue(e.target.value)}>
            <option value="">No act</option>
            {/* A label that is not one of the guide's acts still shows, so it is not lost by accident. */}
            {!known && base.trim() !== '' && <option value={base}>{base}</option>}
            {guide.list.map((a) => (
              <option key={a.id} value={a.name}>
                {a.name}
              </option>
            ))}
          </Select>
        </Field>
      </div>
    </Sheet>
  )
}
