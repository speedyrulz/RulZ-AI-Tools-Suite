import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelProjectState, NovelProjectSummary, NovelStatePatchResult, NovelTrashItem, OutlineExpect, OutlineOp, StateOp } from '@shared/novel'
import type { PhoneProjectState } from '@shared/phone'
import { isForeign, isNotSent, isRefused } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { keepSame } from '../lib/keepSame'
import { listKey, offlineDb, projectKey, projectsPrefix, type ListCopy, type ProjectCopy } from '../lib/offlineDb'
import { link } from '../lib/remote'
import { findChapter, findScene, isOutlineConflict, OUTLINE_CONFLICT_MESSAGE } from '@shared/novelOutline'
import { entryPath, scenePath } from '../lib/outlineOps'
import { holdFile, keepDraftOfDeleted, setProjectHooks, useEntry, useScene, type EditorStore } from './editor'
import { currentComputer } from './link'
import { closeUnused, createProject, holdProject, isOtherComputer, notYet, openProject, setOnScreen } from './projectUse'

interface ProjectStore {
  projects: NovelProjectSummary[]
  listLoading: boolean
  listError: string
  /** The list comes from the phone's copy (no connection when it was asked for). */
  listFromCopy: boolean
  /** Counts the lists the computer sent (the copy is written for each). */
  listSeq: number
  /** The open project, as the computer last sent it. What has not changed in it keeps its object (lib/keepSame.ts). */
  state: PhoneProjectState | null
  /**
   * The open project comes from the phone's copy and is not open on the computer (yet): scenes and the story bible can
   * be read and written, everything else needs the computer. Not set when the connection drops in mid-session.
   */
  fromCopy: boolean
  /**
   * Why the project that is open from the copy can't be used on the computer ('' when it was not asked, or can): it
   * refused to open it, or another project is in its folder now.
   */
  copyRefused: string
  trash: NovelTrashItem[]
  loadList: () => Promise<void>
  create: (title: string) => Promise<boolean>
  open: (folder: string) => Promise<boolean>
  /**
   * After a reconnect: the computer let go of the project with the old connection, so open it again. `newConnection`:
   * the editors ask and send nothing for it until the answer is there, since the folder may hold another project by now.
   */
  reopen: (newConnection?: boolean) => Promise<void>
  close: () => Promise<void>
  /** Another computer was chosen: nothing of the old one stays, and an open() still waiting opens nothing. */
  reset: () => void
  /** Takes what the computer says the open project is now. Refused when that is another project in the same folder. */
  setState: (state: PhoneProjectState) => void
  /** `expect`: what the fields were when editing began; a change on another screen refuses the patch (shows the toast). */
  patchOutline: (ops: OutlineOp[], expect?: OutlineExpect[]) => Promise<boolean>
  /**
   * Like patchOutline, but a refused expectation is reported as 'conflict' (no toast; the project is read again) so the
   * field can keep the author's text and offer Use mine / Discard mine.
   */
  patchOutlineChecked: (ops: OutlineOp[], expect: OutlineExpect[]) => Promise<'ok' | 'conflict' | 'error'>
  statePatch: (ops: StateOp[]) => Promise<NovelStatePatchResult | null>
  deleteScene: (sceneId: string) => Promise<boolean>
  deleteChapter: (chapterId: string) => Promise<boolean>
  deleteEntry: (entryId: string) => Promise<boolean>
  /** False when the trash could not be read (`trash` is then what it was). */
  loadTrash: () => Promise<boolean>
  restore: (id: string) => Promise<boolean>
  setModel: (modelId: string | null) => Promise<void>
  dismissFinding: (sceneId: string, key: string, dismissed: boolean) => Promise<void>
}

/** Bumped whenever a project is opened, reloaded or closed; a late answer of an older one is dropped. */
let epoch = 0

const NEEDS_COMPUTER = 'Deleting needs your computer, which can’t be reached now. Nothing was deleted.'
const NOT_KEPT = 'It was not deleted: your unsent text in it could be kept neither on your computer nor on this phone. Copy the text first.'
const LEFT = 'Nothing was deleted: the project was closed meanwhile.'
const OTHER_PROJECT = 'There is another project in its folder now.'
const computerId = (): string => currentComputer()?.id ?? ''
/**
 * A request to the chosen computer. While a computer is being paired the connection can still be that of the one before
 * it, which would open and change its own project in a folder of the same name: nothing is sent then.
 */
const invoke: typeof link.invoke = (channel, ...args) => (isOtherComputer() ? Promise.reject(notYet()) : link.invoke(channel, ...args))
/** The project on the computer is not the one that is open here (its folder was replaced or renamed). */
const isOther = (open: NovelProjectState, now: NovelProjectState): boolean => isForeign({ projectId: open.project?.id }, now.project?.id)
/**
 * What the computer answered with, over the state that is open here. Always an object of its own, also when nothing in it
 * is new: that the computer has answered is news by itself (search and the copies on this phone go by it).
 */
const answered = (open: PhoneProjectState | null, now: PhoneProjectState): PhoneProjectState => (open?.folder === now.folder ? { ...keepSame(open, now) } : now)
/** The states that came with a change event. */
const news = new WeakSet<object>()
/** The state is one the computer told of by itself, not an answer to this phone. */
export const isNews = (state: PhoneProjectState): boolean => news.has(state)
/** A project is being opened again on a new connection (see reopen). */
let reopening: { folder: string; done: Promise<void> } | null = null
/** A copy for the computer that is chosen now; null when there is none. */
async function copyOf<T>(key: (id: string) => string): Promise<T | null> {
  const id = computerId()
  const copy = await offlineDb()
    .get<T>(key(id))
    .catch(() => null)
  return computerId() === id ? copy : null
}
/**
 * The list of projects this phone has for the chosen computer; null when there is none. Without a stored list it is made
 * of the project copies, so those are never hidden.
 */
async function copiedList(): Promise<NovelProjectSummary[] | null> {
  const list = await copyOf<ListCopy>(listKey)
  if (list) return list.projects
  const id = computerId()
  const copies = await offlineDb()
    .map(projectsPrefix(id), (_key, { state: s }: ProjectCopy): NovelProjectSummary => ({ id: s.project.id, title: s.project.title, folder: s.folder, updatedAt: s.project.updatedAt ?? '', words: Object.values(s.words ?? {}).reduce((n, w) => n + w, 0) }))
    .catch(() => [])
  if (!copies.length || computerId() !== id) return null
  return copies.sort((a, b) => (a.updatedAt < b.updatedAt ? 1 : a.updatedAt > b.updatedAt ? -1 : 0))
}

export const useProject = create<ProjectStore>((set, get) => {
  /** Runs a call that returns the new project state, keeps it, and reports a refusal. */
  const withState = async (call: (folder: string) => Promise<NovelProjectState>): Promise<boolean> => {
    const folder = get().state?.folder
    if (!folder) return false
    try {
      const state = await call(folder)
      if (get().state?.folder === folder) get().setState(state)
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  }

  /**
   * Deletes files. Refused without a connection, before anything else happens. If the file open in the editor is one of
   * them, its unsent text is saved first, so the trash on the computer holds it; then the editor lets go (an autosave
   * would write the file back). What the computer did not take, of that file or of a closed one, stays on this phone and
   * waits for the file to be restored. If the deletion fails the file opens again, with its text.
   */
  const deleteOpen = async (editor: EditorStore, paths: string[], call: (folder: string) => Promise<NovelProjectState>): Promise<boolean> => {
    if (!link.connected || get().fromCopy) {
      toast.error(NEEDS_COMPUTER)
      return false
    }
    const project = get().state
    if (!project) return false
    const { folder } = project
    const computer = computerId()
    /** The file the editor has open now, when it is one of them. */
    const openOne = (): string | null => {
      const b = editor.getState().buffer
      return b && b.folder === folder && paths.includes(b.path) ? b.path : null
    }
    // Their unsent texts are not for the sending of waiting texts until the answer is there.
    const release = paths.map((path) => holdFile(folder, path))
    try {
      if (openOne() !== null) {
        const kept = await editor.getState().saveOrKeep()
        // Looked at again after the wait: the call below goes to the project that is open then.
        const { state, fromCopy } = get()
        if (state?.folder !== folder || computerId() !== computer || isOther(project, state)) {
          toast.error(LEFT)
          return false
        }
        if (!link.connected || fromCopy || !kept) {
          toast.error(kept ? NEEDS_COMPUTER : NOT_KEPT)
          return false
        }
      }
      const hit = openOne()
      if (hit !== null) editor.getState().drop()
      const ok = await withState(call)
      if (ok) for (const path of paths) await keepDraftOfDeleted(computer, folder, path)
      // (Unless something else was opened, or the project left, while the computer answered.)
      else if (hit !== null && get().state?.folder === folder && !editor.getState().buffer && !editor.getState().loading) void editor.getState().open(folder, hit)
      return ok
    } finally {
      for (const done of release) done()
    }
  }

  /**
   * The project open here can't be used on the computer: it stays open from what this phone has, and the editors send
   * nothing. Looked at again at every connection and reload; the owner is told once.
   */
  const refuse = (open: NovelProjectState, why: string): void => {
    const told = get().copyRefused === why
    set({ fromCopy: true, copyRefused: why })
    if (!told) toast.error(`Your computer couldn’t open “${open.project.title}”: ${why} It stays open from the copy on this phone, and what you write in it is kept here.`)
  }
  const refuseOther = (open: NovelProjectState): void => {
    refuse(open, OTHER_PROJECT)
    void closeUnused()
  }

  /**
   * Opens the project that is open from the copy on the computer, as soon as there is a connection. One run at a time;
   * a call during a run makes it look again. While it has not succeeded the editors send nothing (see mayAsk).
   */
  let live: Promise<void> | null = null
  let liveAgain = false
  const goLive = (): Promise<void> => {
    if (live) {
      liveAgain = true
      return live
    }
    const run = (async () => {
      try {
        do {
          liveAgain = false
          await openOnComputer()
        } while (liveAgain)
      } finally {
        // In the same step as the last look at `liveAgain`: a call after it starts a new run.
        live = null
      }
    })()
    // (The run waits at least once before it ends, so this comes before its `live = null`.)
    live = run
    return run
  }
  const openOnComputer = async (): Promise<void> => {
    for (;;) {
      const open = get().state
      if (!open || !get().fromCopy || !link.connected) return
      const mine = epoch
      // (Let go of after the state is set: the project would be closed as it appears.)
      const release = holdProject(open.folder)
      try {
        let state: NovelProjectState
        try {
          state = await openProject(open.folder)
        } catch (e) {
          // Another project was opened (or this one left) meanwhile: look again what is open now.
          if (mine !== epoch) continue
          // No answer: the next connection tries again.
          if (!isRefused(e)) return
          return refuse(open, errorMessage(e))
        }
        if (mine !== epoch) continue
        if (isOther(open, state)) return refuseOther(open)
        set({ state: answered(open, state), fromCopy: false, copyRefused: '' })
        return
      } finally {
        release()
      }
    }
  }

  return {
    projects: [],
    listLoading: false,
    listError: '',
    listFromCopy: false,
    listSeq: 0,
    state: null,
    fromCopy: false,
    copyRefused: '',
    trash: [],

    loadList: async () => {
      set({ listLoading: true })
      try {
        for (let round = 0; ; round++) {
          try {
            const projects = await invoke('novel:listProjects')
            set((s) => ({ projects, listError: '', listFromCopy: false, listSeq: s.listSeq + 1 }))
            return
          } catch (e) {
            const projects = isRefused(e) ? null : await copiedList()
            if (projects) set({ projects, listError: '', listFromCopy: true })
            else set({ listError: errorMessage(e) })
            // A connection made while the copy was being read: ask it, once.
            if (round > 0 || isRefused(e) || !link.connected) return
          }
        }
      } finally {
        set({ listLoading: false })
      }
    },

    create: async (title) => {
      try {
        const { state, release } = await createProject(title.trim())
        try {
          await get().close()
          epoch++
          set({ state, fromCopy: false, copyRefused: '', trash: [] })
        } finally {
          release()
        }
        void get().loadList()
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    open: async (folder) => {
      const mine = ++epoch
      // Let go of after the state is set. Then the project before this one is closed, or this one when it was not waited for.
      const release = holdProject(folder)
      try {
        const state = await openProject(folder)
        if (mine !== epoch) return false
        set({ state, fromCopy: false, copyRefused: '', trash: [] })
        return true
      } catch (e) {
        if (mine !== epoch) return false
        // No connection (or it was lost): the copy, if this project was used on this phone before. A refusal is an
        // answer, and the copy is none to that.
        const copy = isRefused(e) ? null : await copyOf<ProjectCopy>((id) => projectKey(id, folder))
        if (mine !== epoch) return false
        if (!copy) {
          toast.error(isNotSent(e) ? `${errorMessage(e)} This project is not on this phone yet: open it once while your computer can be reached.` : errorMessage(e))
          return false
        }
        set({ state: copy.state, fromCopy: true, copyRefused: '', trash: [] })
        // Looked at again after that wait: a connection made meanwhile found no project open here and opened none.
        if (link.connected) void goLive()
        return true
      } finally {
        release()
      }
    },

    reopen: async (newConnection = false) => {
      const folder = get().state?.folder
      if (!folder) return
      if (get().fromCopy) return goLive()
      const mine = ++epoch
      const release = holdProject(folder)
      const run = (async () => {
        try {
          const state = await openProject(folder)
          // Dropped when another project was opened or closed meanwhile.
          const open = get().state
          if (open?.folder !== folder) return
          // Looked at also when a newer reload started: the editors wait for this very answer, not for that one.
          if (isOther(open, state)) refuseOther(open)
          else if (mine === epoch) set({ state: answered(open, state) })
        } catch (e) {
          // Without a connection there is nothing to tell: the next one opens it again.
          if (mine === epoch && !isNotSent(e)) toast.error(`Couldn’t open the project again: ${errorMessage(e)}`)
        } finally {
          release()
        }
      })()
      if (!newConnection) return run
      const waiting = { folder, done: run }
      reopening = waiting
      await run
      if (reopening === waiting) reopening = null
    },

    close: async () => {
      epoch++
      set({ state: null, fromCopy: false, copyRefused: '', trash: [] })
      // (While something still works in it, it is closed when that has ended.)
      await closeUnused()
    },

    reset: () => {
      epoch++
      set({ state: null, projects: [], listError: '', listFromCopy: false, fromCopy: false, copyRefused: '', trash: [] })
    },

    setState: (state) => {
      const open = get().state
      // Another project was put in its folder: the one open here stays, or the editors would save its text into that one.
      if (open && open.folder === state.folder && isOther(open, state)) refuseOther(open)
      else set({ state: isNews(state) ? state : answered(open, state) })
    },

    patchOutline: async (ops, expect) => {
      const result = await get().patchOutlineChecked(ops, expect ?? [])
      if (result === 'conflict') toast.error(OUTLINE_CONFLICT_MESSAGE)
      return result === 'ok'
    },

    patchOutlineChecked: async (ops, expect) => {
      const folder = get().state?.folder
      if (!folder) return 'error'
      try {
        // Without expectations the call is the one older computers know.
        const state = await (expect.length > 0 ? invoke('novel:outlinePatch', folder, ops, expect) : invoke('novel:outlinePatch', folder, ops))
        if (get().state?.folder === folder) get().setState(state)
        return 'ok'
      } catch (e) {
        const message = errorMessage(e)
        if (isOutlineConflict(message)) {
          await get().reopen()
          return 'conflict'
        }
        toast.error(message)
        return 'error'
      }
    },

    statePatch: async (ops) => {
      const folder = get().state?.folder
      if (!folder) return null
      try {
        const result = await invoke('novel:statePatch', folder, ops)
        if (get().state?.folder === folder) get().setState(result.state)
        for (const r of result.rejected) toast.error(r.reason)
        return result
      } catch (e) {
        toast.error(errorMessage(e))
        return null
      }
    },

    deleteScene: async (sceneId) => {
      const s = get().state
      const found = s && findScene(s.outline, sceneId)
      return deleteOpen(useScene, found ? [scenePath(found.scene)] : [], (folder) => invoke('novel:deleteScene', folder, sceneId))
    },
    deleteChapter: async (chapterId) => {
      const s = get().state
      const found = s && findChapter(s.outline, chapterId)
      return deleteOpen(useScene, found ? found.chapter.scenes.map(scenePath) : [], (folder) => invoke('novel:deleteChapter', folder, chapterId))
    },
    deleteEntry: (entryId) => deleteOpen(useEntry, [entryPath(entryId)], (folder) => invoke('novel:deleteEntry', folder, entryId)),

    loadTrash: async () => {
      const folder = get().state?.folder
      if (!folder) return false
      try {
        const trash = await invoke('novel:trash', folder)
        if (get().state?.folder !== folder) return false
        set({ trash })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    restore: async (id) => {
      const ok = await withState((folder) => invoke('novel:restoreTrash', folder, id))
      if (ok) await get().loadTrash()
      return ok
    },

    setModel: async (modelId) => {
      const folder = get().state?.folder
      if (!folder) return
      try {
        const project = await invoke('novel:projectPatch', folder, { modelId })
        const s = get().state
        // (Put together here, so the computer's mark for the state it sent is not this one's.)
        if (s && s.folder === folder) get().setState({ ...s, project, mark: undefined })
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    dismissFinding: async (sceneId, key, dismissed) => {
      await withState((folder) => invoke('novel:dismissFinding', folder, sceneId, key, dismissed))
    }
  }
})

/** The title of the scene in a file. (Asked for at every key typed, so no list of all scenes is made for it.) */
function sceneTitle(outline: NovelProjectState['outline'], path: string): string | undefined {
  for (const chapter of outline.chapters) for (const scene of chapter.scenes) if (scenePath(scene) === path) return scene.title
  return undefined
}

/** The titles of a project and of one of its scenes or entries (and its id while it is open), as far as this phone knows them now. */
export function titlesOf(folder: string, path: string): { project?: string; name?: string; projectId?: string } {
  const { state, projects } = useProject.getState()
  const open = state?.folder === folder ? state : null
  const project = open?.project.title ?? projects.find((p) => p.folder === folder)?.title
  const name = open ? (sceneTitle(open.outline, path) ?? open.bible.find((e) => entryPath(e.id) === path)?.name) : undefined
  const projectId = open?.project.id
  return { ...(project !== undefined ? { project } : {}), ...(name !== undefined ? { name } : {}), ...(projectId !== undefined ? { projectId } : {}) }
}

setProjectHooks({
  mayAsk: (folder) => {
    const s = useProject.getState()
    return !(s.fromCopy && s.state?.folder === folder)
  },
  titlesOf,
  reopening: (folder) => (reopening?.folder === folder ? reopening.done : null)
})

// One that the computer can't open for this screen (copyRefused) needs not be open there.
setOnScreen(() => {
  const { state, copyRefused } = useProject.getState()
  return state && !copyRefused ? state.folder : null
})

/**
 * The state the computer tells of a project, when that one is open here. (Not while it is open from the copy: the answer
 * to opening it brings the whole state, and the editors follow it.)
 */
function takeNews(folder: string, now: (open: PhoneProjectState) => PhoneProjectState): void {
  const { state: open, fromCopy } = useProject.getState()
  if (!open || open.folder !== folder || fromCopy) return
  const state = keepSame(open, now(open))
  // Nothing in it is new (a save that left the word count as it was): nothing to draw, look through or write.
  if (state === open) return
  news.add(state)
  useProject.getState().setState(state)
}

/** Asks for the whole state of the open project again (one request at a time). */
let asking = false
async function askForState(folder: string): Promise<void> {
  if (asking) return
  asking = true
  const release = holdProject(folder)
  try {
    const state = await openProject(folder)
    const { state: open, fromCopy } = useProject.getState()
    if (open?.folder === folder && !fromCopy) useProject.getState().setState(state)
  } catch {
    // The next change or connection brings it.
  } finally {
    asking = false
    release()
  }
}

/** Applies events from the computer: the project state changed (outline, project, bible, state). */
export function listenForProjectChanges(): void {
  link.on('novel:changed', (change) => {
    if (change.kind === 'state') takeNews(change.folder, () => change.state)
  })
  link.on('novel:words', ({ folder, mark, words }) => {
    const { state: open, fromCopy } = useProject.getState()
    if (!open || open.folder !== folder || fromCopy) return
    if (open.mark === mark) takeNews(folder, () => ({ ...open, words }))
    // These counts go with a state this phone was sent and did not take (it was going to another project, say).
    else void askForState(folder)
  })
}
