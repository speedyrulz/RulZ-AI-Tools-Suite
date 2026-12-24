import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { isGuidedRefusal } from '@shared/guided'
import { findChapter, findScene } from '@shared/novelOutline'
import { isNotSent, isRefused } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { moveProblem, moveToChapterOps } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { useProject } from '../stores/project'
import { isOtherComputer, notYet } from '../stores/projectUse'
import { Button, Field, Select, Sheet } from './ui'

export type MoveResult = { kind: 'moved'; to: string } | { kind: 'ask' } | { kind: 'not'; message: string }

const CHANGED = 'Nothing was moved: another project is open now.'
const NEEDS_COMPUTER = 'Nothing was moved: this needs your computer.'
const LOST = 'The connection was lost while moving, so the scene may or may not have moved. Check the chapters when your computer can be reached again.'

/** As in the project store: nothing is sent while another computer is being paired. */
const invoke: typeof link.invoke = (channel, ...args) => (isOtherComputer() ? Promise.reject(notYet()) : link.invoke(channel, ...args))

/** A story whose guided file can't be read counts as one: asking once too often does no harm. */
async function isGuidedStory(folder: string): Promise<boolean> {
  try {
    const got = await invoke('guided:get', folder)
    return !!(got.story || got.damaged)
  } catch (e) {
    if (isGuidedRefusal(errorMessage(e))) return false
    throw e
  }
}

/**
 * Moves a scene to the end of a chapter, going by the outline as it is now. In a Guided story it first answers `ask`;
 * `confirmed` is the tap on the warning. null: cancelled while the computer was asked, so nothing was sent.
 */
export async function moveToChapter(project: { folder: string; id: string }, sceneId: string, chapterId: string, confirmed: boolean, wanted: () => boolean): Promise<MoveResult | null> {
  const not = (message: string): MoveResult => ({ kind: 'not', message })
  const current = () => {
    const { state, fromCopy } = useProject.getState()
    if (!state || state.folder !== project.folder || state.project.id !== project.id) return CHANGED
    if (fromCopy) return NEEDS_COMPUTER
    const ops = moveToChapterOps(state.outline, sceneId, chapterId)
    const to = findChapter(state.outline, chapterId)
    if (ops && to) return { ops, to: to.chapter.title }
    if (findScene(state.outline, sceneId)?.chapter.id === chapterId) return 'The scene is already in that chapter.'
    return `Nothing was moved. ${moveProblem(state.outline, sceneId) ?? 'That chapter is no longer in the outline.'}`
  }
  let now = current()
  if (typeof now === 'string') return not(now)
  if (!confirmed) {
    let guided: boolean
    try {
      guided = await isGuidedStory(project.folder)
    } catch (e) {
      return wanted() ? not(`Nothing was moved: your computer couldn’t be asked about this story. ${errorMessage(e)}`) : null
    }
    if (!wanted()) return null
    if (guided) return { kind: 'ask' }
    now = current()
    if (typeof now === 'string') return not(now)
  }
  try {
    const state = await invoke('novel:outlinePatch', project.folder, now.ops)
    if (useProject.getState().state?.folder === project.folder) useProject.getState().setState(state)
    return { kind: 'moved', to: now.to }
  } catch (e) {
    if (isNotSent(e)) return not(NEEDS_COMPUTER)
    // The outline on screen has to be the computer's: after a lost answer it may have moved there.
    if (link.connected) void useProject.getState().reopen()
    return not(isRefused(e) ? `Your computer didn’t move it: ${errorMessage(e)}` : LOST)
  }
}

/** Move to chapter: choose one, then tap Move. */
export function MoveSceneSheet({ sceneId, onClose }: { sceneId: string | null; onClose: () => void }) {
  const state = useProject((s) => s.state)
  const [chapterId, setChapterId] = useState('')
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  // Each opening of the sheet has its own number: an answer for a closed one changes nothing on screen.
  const opening = useRef(0)
  useEffect(() => {
    opening.current++
    setChapterId('')
    setAsking(false)
    setBusy(false)
  }, [sceneId])

  const found = state && sceneId ? findScene(state.outline, sceneId) : null

  const move = async (): Promise<void> => {
    if (busy || !state || !sceneId || !chapterId) return
    const mine = opening.current
    const wanted = (): boolean => opening.current === mine
    setBusy(true)
    const result = await moveToChapter({ folder: state.folder, id: state.project.id }, sceneId, chapterId, asking, wanted)
    if (result?.kind === 'moved') toast.success(`Moved to “${result.to}”.`)
    else if (result?.kind === 'not') toast.error(result.message)
    if (!result || !wanted()) return
    setBusy(false)
    if (result.kind === 'ask') setAsking(true)
    else onClose()
  }

  return (
    <Sheet
      open={!!found}
      onOpenChange={(o) => !o && onClose()}
      title={found ? `Move “${found.scene.title}”` : ''}
      description={asking ? 'This is a Guided story. Check this before you move:' : 'The scene goes to the end of the chapter you choose.'}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!chapterId || busy} onClick={() => void move()}>
            Move
          </Button>
        </>
      }
    >
      <div className="px-4 pb-4">
        {asking ? (
          <ul className="list-disc space-y-2 pl-4 text-[14px] leading-snug text-muted">
            <li>The chapters keep their scene ranges, and this scene keeps its own Guided work.</li>
            <li>A proposed scene list waiting for either chapter no longer fits. It has to be planned again.</li>
            <li>Don’t choose Replace anyway on such a list: it can move a planned scene with no text yet, maybe this one, to the trash.</li>
            <li>If this scene has text or a draft, the chapter it moves to counts as written, so its scenes can’t be planned again.</li>
          </ul>
        ) : (
          found && (
            <Field label="Chapter">
              <Select value={chapterId} disabled={busy} onChange={(e) => setChapterId(e.target.value)}>
                <option value="" disabled>
                  Choose a chapter
                </option>
                {state!.outline.chapters.map((c, i) =>
                  c.id === found.chapter.id ? null : (
                    <option key={c.id} value={c.id}>
                      {i + 1}. {c.title}
                    </option>
                  )
                )}
              </Select>
            </Field>
          )
        )}
      </div>
    </Sheet>
  )
}
