import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelProjectState, NovelProjectSummary, NovelStatePatchResult, NovelTrashItem, OutlineExpect, OutlineOp, StateOp } from '@shared/novel'
import { errorMessage } from '../lib/format'
import { link } from '../lib/remote'
import { findChapter, findScene, isOutlineConflict, OUTLINE_CONFLICT_MESSAGE } from '@shared/novelOutline'
import { scenePath } from '../lib/outlineOps'
import { discardDraftFor, useScene } from './editor'

interface ProjectStore {
  projects: NovelProjectSummary[]
  listLoading: boolean
  listError: string
  /** The open project, as the computer last sent it. */
  state: NovelProjectState | null
  trash: NovelTrashItem[]
  loadList: () => Promise<void>
  create: (title: string) => Promise<boolean>
  open: (folder: string) => Promise<boolean>
  /** After a reconnect: the computer let go of the project with the old connection, so open it again. */
  reopen: () => Promise<void>
  close: () => Promise<void>
  setState: (state: NovelProjectState) => void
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
  loadTrash: () => Promise<void>
  restore: (id: string) => Promise<boolean>
  setModel: (modelId: string | null) => Promise<void>
  dismissFinding: (sceneId: string, key: string, dismissed: boolean) => Promise<void>
}

/** Bumped whenever a project is opened, reloaded or closed; a late answer of an older one is dropped. */
let epoch = 0

export const useProject = create<ProjectStore>((set, get) => {
  /** Runs a call that returns the new project state, keeps it, and reports a refusal. */
  const withState = async (call: (folder: string) => Promise<NovelProjectState>): Promise<boolean> => {
    const folder = get().state?.folder
    if (!folder) return false
    try {
      const state = await call(folder)
      if (get().state?.folder === folder) set({ state })
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  }

  /**
   * Deletes scenes. If the open scene is one of them, the editor lets go first, without saving (an autosave
   * would write the file back) and its draft is forgotten; if the delete is refused it opens again.
   */
  const deleteOpen = async (paths: string[], call: (folder: string) => Promise<NovelProjectState>): Promise<boolean> => {
    const folder = get().state?.folder
    const open = useScene.getState().buffer
    const hit = !!folder && !!open && open.folder === folder && paths.includes(open.path)
    if (hit) {
      useScene.getState().drop()
      await discardDraftFor(open!.folder, open!.path)
    }
    const ok = await withState(call)
    if (hit && !ok && folder) void useScene.getState().open(folder, open!.path)
    return ok
  }

  return {
    projects: [],
    listLoading: false,
    listError: '',
    state: null,
    trash: [],

    loadList: async () => {
      set({ listLoading: true })
      try {
        set({ projects: await link.invoke('novel:listProjects'), listError: '' })
      } catch (e) {
        set({ listError: errorMessage(e) })
      } finally {
        set({ listLoading: false })
      }
    },

    create: async (title) => {
      try {
        const state = await link.invoke('novel:createProject', title.trim())
        await get().close()
        epoch++
        set({ state, trash: [] })
        void get().loadList()
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    open: async (folder) => {
      const mine = ++epoch
      try {
        const state = await link.invoke('novel:openProject', folder)
        if (mine !== epoch) return false
        const old = get().state
        if (old && old.folder !== folder) void link.invoke('novel:closeProject', old.folder).catch(() => undefined)
        set({ state, trash: [] })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    reopen: async () => {
      const folder = get().state?.folder
      if (!folder) return
      const mine = ++epoch
      try {
        const state = await link.invoke('novel:openProject', folder)
        // Dropped when another project was opened or closed meanwhile, or a newer reload started.
        if (mine === epoch && get().state?.folder === folder) set({ state })
      } catch (e) {
        if (mine === epoch) toast.error(`Couldn’t open the project again: ${errorMessage(e)}`)
      }
    },

    close: async () => {
      const folder = get().state?.folder
      epoch++
      set({ state: null, trash: [] })
      if (folder) await link.invoke('novel:closeProject', folder).catch(() => undefined)
    },

    setState: (state) => set({ state }),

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
        const state = await (expect.length > 0 ? link.invoke('novel:outlinePatch', folder, ops, expect) : link.invoke('novel:outlinePatch', folder, ops))
        if (get().state?.folder === folder) set({ state })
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
        const result = await link.invoke('novel:statePatch', folder, ops)
        if (get().state?.folder === folder) set({ state: result.state })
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
      return deleteOpen(found ? [scenePath(found.scene)] : [], (folder) => link.invoke('novel:deleteScene', folder, sceneId))
    },
    deleteChapter: async (chapterId) => {
      const s = get().state
      const found = s && findChapter(s.outline, chapterId)
      return deleteOpen(found ? found.chapter.scenes.map(scenePath) : [], (folder) => link.invoke('novel:deleteChapter', folder, chapterId))
    },
    deleteEntry: (entryId) => withState((folder) => link.invoke('novel:deleteEntry', folder, entryId)),

    loadTrash: async () => {
      const folder = get().state?.folder
      if (!folder) return
      try {
        const trash = await link.invoke('novel:trash', folder)
        if (get().state?.folder === folder) set({ trash })
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    restore: async (id) => {
      const ok = await withState((folder) => link.invoke('novel:restoreTrash', folder, id))
      if (ok) await get().loadTrash()
      return ok
    },

    setModel: async (modelId) => {
      const folder = get().state?.folder
      if (!folder) return
      try {
        const project = await link.invoke('novel:projectPatch', folder, { modelId })
        const s = get().state
        if (s && s.folder === folder) set({ state: { ...s, project } })
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    dismissFinding: async (sceneId, key, dismissed) => {
      await withState((folder) => link.invoke('novel:dismissFinding', folder, sceneId, key, dismissed))
    }
  }
})

/** Applies events from the computer: the project state changed (outline, project, bible, state). */
export function listenForProjectChanges(): void {
  link.on('novel:changed', (change) => {
    if (change.kind !== 'state') return
    const s = useProject.getState().state
    if (s && s.folder === change.folder) useProject.getState().setState(change.state)
  })
}
