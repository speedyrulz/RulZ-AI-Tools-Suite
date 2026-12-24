import { toast } from 'sonner'
import { create } from 'zustand'
import { findChapter, findScene } from '@shared/novelOutline'
import { chapterKey, chapterOfKey, chapterSections, NOTHING_TO_READ, skippedLine, unreadableNames } from '../lib/chapterListen'
import { scenePath } from '../lib/outlineOps'
import { forgetText, NO_VOICE_MESSAGE, startSession, useSpeech } from '../lib/speech'
import { loadDrafts, useScene } from './editor'
import { currentComputer } from './link'
import { scenePicker } from './manuscriptExport'
import { useProject } from './project'

// Listen to a chapter. It only reads: no text is changed, opened, saved or sent, and no scene counts as opened. Each
// scene's text is picked as for Export, when the reading gets near it.

const UNSENT_UNREADABLE = 'The phone can’t read the unsent text it keeps, so listening could read an older text. Try again in a moment.'

interface ListenStore {
  /** The chapter listened to last, and its scenes that could not be read (kept after the reading ends). */
  chapterId: string | null
  skipped: string[]
}
export const useChapterListen = create<ListenStore>(() => ({ chapterId: null, skipped: [] }))

/** Scenes of the reading that were left out because they are only planned: id to label. */
const planned = new Map<string, string>()

/** Counts the taps, so that only the newest one starts a reading. */
let seq = 0

// Followed here, not on a screen, so that a scene skipped after the sheet was closed is named too.
useSpeech.subscribe((now, before) => {
  if (now.skipped === before.skipped || chapterOfKey(now.key) === null) return
  const names = unreadableNames(now.skipped, [...planned.values()])
  const had = useChapterListen.getState().skipped
  if (!names.length || names.join('\n') === had.join('\n')) return
  useChapterListen.setState({ skipped: names })
  // (One notice, which grows: each scene is named once.)
  toast.warning(skippedLine(names), { id: 'chapter-skipped', duration: 6000 })
})

// The names belong to their project; another one starts without them.
useProject.subscribe((now, before) => {
  if (before.state && (now.state?.folder !== before.state.folder || now.state.project.id !== before.state.project.id)) useChapterListen.setState({ chapterId: null, skipped: [] })
})

// A scene ahead is loaded early: what is written in it since is read too.
useScene.subscribe((now, before) => {
  const b = now.buffer
  if (!b || b.text === before.buffer?.text || chapterOfKey(useSpeech.getState().key) === null) return
  const open = useProject.getState().state
  if (open?.folder !== b.folder) return
  for (const chapter of open.outline.chapters) for (const scene of chapter.scenes) if (scenePath(scene) === b.path) forgetText(scene.id)
})

export async function listenToChapter(chapterId: string): Promise<void> {
  const mine = ++seq
  const open = useProject.getState().state
  const found = open && findChapter(open.outline, chapterId)
  if (!open || !found) return
  const computer = currentComputer()?.id
  const same = (): boolean => {
    const now = useProject.getState().state
    return currentComputer()?.id === computer && now?.folder === open.folder && now.project.id === open.project.id
  }
  const readable = await loadDrafts()
  if (mine !== seq || !same()) return
  if (!readable) return void toast.error(UNSENT_UNREADABLE)

  const load = async (sceneId: string): Promise<string> => {
    planned.delete(sceneId)
    const picker = same() ? scenePicker() : null
    const scene = picker && findScene(picker.state.outline, sceneId)?.scene
    if (!picker || !scene) throw new Error('This scene is not there any more.')
    const { text, unwritten } = await picker.pick(scene)
    if (!picker.current()) throw new Error('The project or the computer changed.')
    if (text !== null) return text
    if (unwritten) planned.set(sceneId, scene.title)
    throw new Error('There is no text of this scene.')
  }

  planned.clear()
  toast.dismiss('chapter-skipped')
  useChapterListen.setState({ chapterId, skipped: [] })
  const result = await startSession(chapterSections(found.chapter, load), { key: chapterKey(chapterId) })
  if (mine !== seq) return
  if (result === 'no-voice') toast.error(NO_VOICE_MESSAGE)
  else if (result === 'nothing' && !useChapterListen.getState().skipped.length) toast.info(NOTHING_TO_READ)
}
