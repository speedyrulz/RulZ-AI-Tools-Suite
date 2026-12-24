import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelScene, NovelTextFile } from '@shared/novel'
import { wordCount } from '@shared/novelText'
import { isOwnSave, mustKeep, sameText, type Buffer, type Draft } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { chapterHeading, manuscriptName, manuscriptText, mimeOf, plannedOnly, type ManuscriptChapter, type ManuscriptFormat } from '../lib/manuscript'
import { readFileCopy } from '../lib/offlineDb'
import { scenePath } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { shareFile } from '../lib/share'
import { unsentDraft } from './draftSync'
import { useScene } from './editor'
import { currentComputer, linkedComputerId } from './link'
import { useProject } from './project'

// Collects the text of a manuscript for export (docs/PLAN-ten-features.md, F2). It only reads: nothing is saved, sent,
// changed or forgotten, neither on the computer nor on this phone.
//
// Each scene's text is the first there is of: unsaved text in the open editor, the unsent draft, the computer, the open
// scene, the phone's copy. A scene with none of them is missing, and is named.

/** Scenes read from the computer at a time. */
const AT_ONCE = 3

const UNREADABLE = 'The phone can’t read the unsent text it keeps, so an export could miss some of it. Nothing was exported. Try again in a moment.'
const CHANGED = 'The project or the computer changed meanwhile, so nothing was exported.'
const NO_TEXT = 'There is no text to export.'

/** What was collected, and what the owner should know before it leaves the phone. Scenes are named "Chapter 2: Title". */
export interface Collected {
  title: string
  /** The heading of the one chapter that is exported; null for the whole story. */
  chapter: string | null
  chapters: ManuscriptChapter[]
  words: number
  unsent: string[]
  /** Changed on the phone and on the computer: the phone's text is in the file. */
  both: string[]
  copy: string[]
  /** Not on the computer any more: the phone's text is in the file. */
  gone: string[]
  missing: string[]
  /** Planned only, as far as the phone can tell: nothing of these is in the file. */
  unwritten: string[]
  /** The computer has unsaved changes of these, which are not in the file. */
  journal: string[]
  readOnly: string[]
  /** Unsent texts of these scenes that are not used: older ones, or from another computer format or project. */
  leftOut: number
  orphans: string[]
  /** Still the same computer and project as when it was collected. */
  current: () => boolean
}

export interface Picked {
  /** Null: the scene is not in the file. */
  text: string | null
  unsent?: boolean
  both?: boolean
  copy?: boolean
  gone?: boolean
  missing?: boolean
  unwritten?: boolean
  journal?: boolean
  readOnly?: boolean
  leftOut: number
}

/** The export can't go on; its message is shown in the sheet. */
class Stop extends Error {}

/**
 * Picks one scene's text at a time, by the order above, for the project and the connection that are there now. Null
 * without an open project. `pick` only reads; it rejects once the project or the computer changed (see `current`) and
 * while the unsent texts can't be read. Also used to listen to a chapter (stores/chapterListen.ts).
 */
export function scenePicker() {
  const { state, copyRefused } = useProject.getState()
  if (!state) return null
  const computer = currentComputer()?.id
  const connection = link.state
  const { folder, words } = state
  const projectId = state.project.id
  const current = (): boolean => {
    const now = useProject.getState()
    return currentComputer()?.id === computer && now.state?.folder === folder && now.state.project.id === projectId && (now.copyRefused === '' || now.copyRefused === copyRefused)
  }
  const check = (): void => {
    if (!current()) throw new Stop(CHANGED)
  }
  /** Whether the computer may be asked: the same connection as at the start, and the project is open on it. */
  const canAsk = (): boolean => link.connected && link.state === connection && linkedComputerId() === computer && !useProject.getState().fromCopy

  /** The open editor's buffer of a file, if it is this computer's. */
  const openBuffer = (path: string): Buffer | null => {
    const { buffer: b, computerId } = useScene.getState()
    return b && computerId === computer && b.folder === folder && b.path === path ? b : null
  }
  /** The computer's answer; null when it can't be asked, did not answer, or answered for another connection. */
  const ask = async (path: string): Promise<NovelTextFile | null> => {
    if (!canAsk()) return null
    const file = await link.invoke('novel:readFile', folder, path).catch(() => null)
    check()
    return canAsk() ? file : null
  }
  const unsavedThere = (file: NovelTextFile | null): boolean => !!file?.journal && !sameText(file.journal.text, file.text)

  const pick = async (scene: NovelScene): Promise<Picked> => {
    const path = scenePath(scene)
    const { readable, draft, leftOut } = await unsentDraft(folder, path, projectId)
    check()
    if (!readable) throw new Stop(UNREADABLE)
    // Also asked for a scene with unsent text: the summary says what the computer has beside it.
    const file = await ask(path)
    const journal = unsavedThere(file)
    // A missing file is answered with empty text and no hash, not with an error: it must never count as an empty scene.
    const there = file && file.hash !== '' ? file : null
    /** The computer's text is not the one the phone's was written on (nor an own save whose answer was lost). */
    const changedThere = (mine: Pick<Draft, 'text' | 'baseHash' | 'unanswered'>): boolean =>
      !!there && there.hash !== mine.baseHash && !sameText(there.text, mine.text) && !isOwnSave(mine.unanswered, there.hash, there.text)

    // (Looked at after the wait, so that text typed meanwhile counts.)
    const open = openBuffer(path)
    // (A conflict about a removed file has no other side.)
    if (open && mustKeep(open)) {
      const both = draft?.needs?.why === 'changed' || !!open.conflict?.diskHash || open.changedOnDisk === 'changed' || changedThere(open)
      return { text: open.text, unsent: true, both, journal, readOnly: open.readOnly, leftOut }
    }
    if (draft) {
      const offer = open ? useScene.getState().offer : null
      return { text: draft.text, unsent: true, both: draft.needs?.why === 'changed' || !!offer?.fileChanged || changedThere(draft), journal, leftOut }
    }
    if (there) return { text: there.text, journal, readOnly: there.readOnly, leftOut }
    // From here on the text is the phone's: older than the computer's perhaps, or of a file that is gone there.
    const from = file ? { gone: true } : { copy: true }
    if (open && open.baseHash !== '' && !open.needsReload && open.changedOnDisk === 'none') return { text: open.text, ...from, journal, readOnly: open.readOnly, leftOut }
    const copy = await readFileCopy(computer ?? '', folder, path)
    check()
    if (copy && copy.hash !== '') return { text: copy.text, ...from, journal, readOnly: copy.readOnly, leftOut }
    if (open && open.baseHash !== '') return { text: open.text, ...from, journal, readOnly: open.readOnly, leftOut }
    if (plannedOnly(scene.status, words?.[path]) && !journal) return { text: null, unwritten: true, leftOut }
    return { text: null, missing: true, journal, leftOut }
  }

  return { state, current, check, pick }
}

async function collectManuscript(scope: string | null): Promise<Collected> {
  const picker = scenePicker()
  if (!picker) throw new Stop(CHANGED)
  const { state, current, check, pick } = picker
  const { outline } = state

  const all = outline.chapters.map((chapter, i) => ({ chapter, heading: chapterHeading(i + 1, chapter.title), n: i + 1 }))
  const chosen = scope === null ? all : all.filter((c) => c.chapter.id === scope)
  if (!chosen.length) throw new Stop(scope === null ? NO_TEXT : CHANGED)
  const scenes = chosen.flatMap((c) => c.chapter.scenes.map((scene) => ({ scene, n: c.n })))
  const picked: Picked[] = []
  let next = 0
  let stopped = false
  const worker = async (): Promise<void> => {
    while (!stopped && next < scenes.length) {
      const i = next++
      try {
        picked[i] = await pick(scenes[i].scene)
      } catch (e) {
        stopped = true
        throw e
      }
    }
  }
  await Promise.all(Array.from({ length: AT_ONCE }, worker))
  check()

  const named = (has: (p: Picked) => boolean | undefined): string[] => scenes.flatMap(({ scene, n }, i) => (has(picked[i]) ? [`Chapter ${n}: ${scene.title}`] : []))
  let at = 0
  const chapters = chosen.map(({ chapter, heading }) => ({
    heading,
    scenes: chapter.scenes.flatMap((scene) => {
      const { text } = picked[at++]
      return text === null ? [] : [{ label: scene.title, text }]
    })
  }))
  return {
    title: state.project.title,
    chapter: scope === null ? null : chosen[0].heading,
    chapters,
    words: picked.reduce((sum, p) => sum + (p.text === null ? 0 : wordCount(p.text)), 0),
    unsent: named((p) => p.unsent),
    both: named((p) => p.both),
    copy: named((p) => p.copy),
    gone: named((p) => p.gone),
    missing: named((p) => p.missing),
    unwritten: named((p) => p.unwritten),
    journal: named((p) => p.journal),
    readOnly: named((p) => p.readOnly),
    leftOut: picked.reduce((sum, p) => sum + p.leftOut, 0),
    orphans: scope === null ? state.orphans : [],
    current
  }
}

interface ExportStore {
  open: boolean
  /** The chapter to export; null for the whole story. */
  scope: string | null
  collecting: boolean
  found: Collected | null
  error: string
  sharing: boolean
  openSheet: () => void
  reset: () => void
  collect: (scope: string | null) => Promise<void>
  /** `withoutMissing`: the owner tapped "Export without them". Without that, missing scenes stop the export. */
  share: (format: ManuscriptFormat, withoutMissing?: boolean) => Promise<void>
}

/** Counts collections, so only the newest one is shown. */
let seq = 0

export const useManuscriptExport = create<ExportStore>((set, get) => ({
  open: false,
  scope: null,
  collecting: false,
  found: null,
  error: '',
  sharing: false,

  openSheet: () => {
    set({ open: true })
    void get().collect(null)
  },

  reset: () => {
    seq++
    set({ open: false, scope: null, collecting: false, found: null, error: '', sharing: false })
  },

  collect: async (scope) => {
    const mine = ++seq
    set({ scope, collecting: true, found: null, error: '' })
    try {
      const found = await collectManuscript(scope)
      if (mine === seq) set({ found, collecting: false })
    } catch (e) {
      if (mine === seq) set({ error: e instanceof Stop ? e.message : `The export could not be made: ${errorMessage(e)}`, collecting: false })
    }
  },

  share: async (format, withoutMissing = false) => {
    const { found, sharing } = get()
    if (!found || sharing || (found.missing.length > 0 && !withoutMissing)) return
    if (!found.current()) return set({ found: null, error: CHANGED })
    if (!found.words) return void toast.error(NO_TEXT)
    set({ sharing: true })
    try {
      const result = await shareFile({
        title: found.title,
        name: manuscriptName(found.title, found.chapter, format),
        mime: mimeOf(format),
        text: manuscriptText(found.title, found.chapters, format)
      })
      if (result === 'copied') toast.success('Copied the text.')
    } catch (e) {
      toast.error(`Couldn’t share the file: ${errorMessage(e)}`)
    } finally {
      set({ sharing: false })
    }
  }
}))
