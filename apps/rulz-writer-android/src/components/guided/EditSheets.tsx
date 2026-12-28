import { useState } from 'react'
import { toast } from 'sonner'
import { findChapter, findScene } from '@shared/novelOutline'
import { characterOptions, togglePresent } from '../../lib/guidedPlan'
import { chapterDraftOf, chapterEdit, sceneDraftOf, sceneEdit, type ChapterDraft, type OutlineEdit, type SceneDraft } from '../../lib/outlineOps'
import { useProject } from '../../stores/project'
import { EditSheet } from '../EditSheet'
import { Button, Field, Input, Select, Textarea } from '../ui'
import { PresentChips } from './parts'

// Edit a chapter or a scene of the chapter guide in a bottom sheet. Every changed field is sent with the value it was
// when editing began (design 10.2): if it changed on another screen meanwhile, the sheet keeps the author's text and
// offers Use mine (sends again, based on the new value) and Discard mine.

type Sent = 'ok' | 'conflict' | 'error'

function EditFooter({ conflict, busy, onUseMine, onDiscard, onCancel, onSave, canSave }: { conflict: boolean; busy: boolean; onUseMine: () => void; onDiscard: () => void; onCancel: () => void; onSave: () => void; canSave: boolean }) {
  return conflict ? (
    <>
      <Button disabled={busy} onClick={onDiscard}>
        Discard mine
      </Button>
      <Button variant="primary" disabled={busy} onClick={onUseMine}>
        Use mine
      </Button>
    </>
  ) : (
    <>
      <Button disabled={busy} onClick={onCancel}>Cancel</Button>
      <Button variant="primary" disabled={busy || !canSave} onClick={onSave}>
        Save
      </Button>
    </>
  )
}

const CONFLICT_TEXT = 'This changed on another screen. Your text is still here. Use it to replace what is there now, or discard it.'

export function ChapterEditSheet({ chapterId, onClose }: { chapterId: string; onClose: () => void }) {
  const patch = useProject((s) => s.patchOutlineChecked)
  const [base] = useState<ChapterDraft | null>(() => {
    const found = findChapter(useProject.getState().state!.outline, chapterId)
    return found ? chapterDraftOf(found.chapter) : null
  })
  const [draft, setDraft] = useState<ChapterDraft | null>(base)
  const [conflict, setConflict] = useState(false)
  const [busy, setBusy] = useState(false)
  if (!base || !draft) return null

  const send = async (edit: OutlineEdit): Promise<void> => {
    if (edit.ops.length === 0) return onClose()
    setBusy(true)
    const result: Sent = await patch(edit.ops, edit.expect)
    setBusy(false)
    if (result === 'ok') onClose()
    else if (result === 'conflict') setConflict(true)
  }
  const useMine = (): void => {
    const now = findChapter(useProject.getState().state!.outline, chapterId)
    if (!now) {
      toast.error('This chapter is no longer in the outline.')
      return onClose()
    }
    void send(chapterEdit(chapterId, base, draft, chapterDraftOf(now.chapter)))
  }

  return (
    <EditSheet
      changed={JSON.stringify(draft) !== JSON.stringify(base)}
      busy={busy}
      onClose={onClose}
      title="Edit chapter"
      description={conflict ? CONFLICT_TEXT : undefined}
      footer={(close) => <EditFooter conflict={conflict} busy={busy} canSave onSave={() => void send(chapterEdit(chapterId, base, draft))} onCancel={close} onDiscard={onClose} onUseMine={useMine} />}
    >
      {/* No typing while Save is on its way: the sheet closes when it succeeds and the newer text would be lost. */}
      <fieldset disabled={busy} className="m-0 min-w-0 space-y-4 border-0 px-4 pb-4">
        <Field label="Title">
          <Input value={draft.title} onChange={(e) => setDraft({ ...draft, title: e.target.value })} />
        </Field>
        <Field label="Act" hint="Optional, for example Act I.">
          <Input value={draft.act} onChange={(e) => setDraft({ ...draft, act: e.target.value })} />
        </Field>
        <Field label="Synopsis" hint="Two or three sentences about what this chapter does.">
          <Textarea rows={5} value={draft.summary} onChange={(e) => setDraft({ ...draft, summary: e.target.value })} />
        </Field>
      </fieldset>
    </EditSheet>
  )
}

/** Target length text: empty = none, otherwise a whole number of words. */
function targetProblem(text: string): string | null {
  return text.trim() === '' || /^\d{1,6}$/.test(text.trim()) ? null : 'Target length must be a whole number of words, or empty.'
}

const targetText = (scene: SceneDraft | null): string => (scene === null || scene.targetWords === null ? '' : String(scene.targetWords))

export function SceneEditSheet({ sceneId, onClose }: { sceneId: string; onClose: () => void }) {
  const patch = useProject((s) => s.patchOutlineChecked)
  const bible = useProject((s) => s.state?.bible ?? [])
  const [base] = useState<SceneDraft | null>(() => {
    const found = findScene(useProject.getState().state!.outline, sceneId)
    return found ? sceneDraftOf(found.scene) : null
  })
  const [draft, setDraft] = useState<SceneDraft | null>(base)
  const [target, setTarget] = useState(targetText(base))
  const [conflict, setConflict] = useState(false)
  const [busy, setBusy] = useState(false)
  if (!base || !draft) return null

  const people = characterOptions(bible)
  const povKnown = draft.pov === null || people.some((p) => p.id === draft.pov)
  const chips = [...new Map([...people, ...draft.present.map((id) => ({ id, name: bible.find((e) => e.id === id)?.name ?? id }))].map((p) => [p.id, p])).values()]
  const problem = targetProblem(target)
  const current = (): SceneDraft => ({ ...draft, targetWords: target.trim() === '' ? null : Number(target.trim()) })

  const send = async (edit: OutlineEdit): Promise<void> => {
    if (edit.ops.length === 0) return onClose()
    setBusy(true)
    const result: Sent = await patch(edit.ops, edit.expect)
    setBusy(false)
    if (result === 'ok') onClose()
    else if (result === 'conflict') setConflict(true)
  }
  const useMine = (): void => {
    const now = findScene(useProject.getState().state!.outline, sceneId)
    if (!now) {
      toast.error('This scene is no longer in the outline.')
      return onClose()
    }
    void send(sceneEdit(sceneId, base, current(), sceneDraftOf(now.scene)))
  }

  return (
    <EditSheet
      changed={target !== targetText(base) || JSON.stringify(draft) !== JSON.stringify(base)}
      busy={busy}
      onClose={onClose}
      title="Edit scene"
      description={conflict ? CONFLICT_TEXT : undefined}
      footer={(close) => <EditFooter conflict={conflict} busy={busy} canSave={problem === null} onSave={() => void send(sceneEdit(sceneId, base, current()))} onCancel={close} onDiscard={onClose} onUseMine={useMine} />}
    >
      {/* No typing while Save is on its way: the sheet closes when it succeeds and the newer text would be lost. */}
      <fieldset disabled={busy} className="m-0 min-w-0 space-y-4 border-0 px-4 pb-4">
        <Field label="Title">
          <Input value={draft.title} onChange={(e) => setDraft({ ...draft, title: e.target.value })} />
        </Field>
        <Field label="Beats" hint="What happens in this scene.">
          <Textarea rows={6} value={draft.beats} onChange={(e) => setDraft({ ...draft, beats: e.target.value })} />
        </Field>
        <Field label="Point of view">
          <Select value={draft.pov ?? ''} onChange={(e) => setDraft({ ...draft, pov: e.target.value || null })}>
            <option value="">None chosen</option>
            {!povKnown && draft.pov && <option value={draft.pov}>{bible.find((e) => e.id === draft.pov)?.name ?? draft.pov}</option>}
            {people.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </Select>
        </Field>
        {chips.length > 0 && (
          <Field label="Who is present">
            <PresentChips people={chips} present={draft.present} onToggle={(id) => setDraft({ ...draft, present: togglePresent(draft.present, id) })} />
          </Field>
        )}
        <Field label="Target length" hint="Words. Empty = no target.">
          <Input inputMode="numeric" value={target} onChange={(e) => setTarget(e.target.value)} />
          {problem && <p className="mt-1 text-[12.5px] text-danger">{problem}</p>}
        </Field>
      </fieldset>
    </EditSheet>
  )
}
