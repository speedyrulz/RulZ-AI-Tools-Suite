import { toast } from 'sonner'
import { create } from 'zustand'
import type { TestSet, TestSetList } from '@shared/testSets'
import { errText, invoke } from '../lib/api'
import { testSetContent, testSetFormProblem, type TestSetMark } from '../lib/testSets'
import { useGrid } from './grid'

interface TestSetStore {
  sets: TestSet[]
  selectedId: string | null
  /** About the sets file (it was damaged and set aside). */
  notice: string | null
  /** Why the sets cannot be used, or null. */
  locked: string | null
  /** A call to the main process is going. */
  busy: boolean
  /** What the last Load found about the set's workflow. */
  mark: TestSetMark | null
  refresh: () => Promise<void>
  select: (id: string | null) => void
  /** Puts the chosen set in the Sweep form. The Merge page is never touched. */
  load: () => Promise<void>
  /** These resolve true when done, false when the main process refused (a toast says why). */
  saveAs: (name: string) => Promise<boolean>
  update: () => Promise<boolean>
  rename: (name: string) => Promise<boolean>
  remove: () => Promise<boolean>
}

export const useTestSets = create<TestSetStore>((set, get) => {
  const adopt = (list: TestSetList): void => {
    const id = get().selectedId
    set({ sets: list.sets, notice: list.notice, locked: list.locked, selectedId: list.sets.some((s) => s.id === id) ? id : null })
  }

  /** One call at a time: a second press while one is going does nothing. */
  const run = async (job: () => Promise<void>): Promise<boolean> => {
    if (get().busy) return false
    set({ busy: true })
    try {
      await job()
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      set({ busy: false })
    }
  }

  return {
    sets: [],
    selectedId: null,
    notice: null,
    locked: null,
    busy: false,
    mark: null,

    refresh: async () => {
      try {
        adopt(await invoke('testSets:list'))
      } catch (e) {
        toast.error(errText(e))
      }
    },

    select: (selectedId) => set({ selectedId, mark: null }),

    load: async () => {
      const id = get().selectedId
      if (!id) return
      const opened = await run(async () => {
        const { set: found, workflow } = await invoke('testSets:open', id)
        set({ mark: workflow === 'same' ? null : { workflow, path: found.workflowPath } })
        // Not waited for here: the bar is free again while the workflow loads (the form says it is loading).
        void useGrid.getState().loadTestRows(found, workflow === 'missing' ? null : found.workflowPath)
      })
      // The set may be gone (another window of the file, a damaged file): show what is there now.
      if (!opened) await get().refresh()
    },

    saveAs: async (name) => {
      const form = useGrid.getState()
      // The buttons are off for such a form; it can still change while the name is typed.
      const problem = testSetFormProblem(form)
      if (problem) {
        toast.error(problem)
        return false
      }
      const content = testSetContent(form)
      return run(async () => {
        const list = await invoke('testSets:save', name, content)
        const clean = name.trim()
        // The new set is the chosen one (adopt keeps a choice that is in the list).
        set({ selectedId: list.sets.find((s) => s.name === clean)?.id ?? null, mark: null })
        adopt(list)
        toast.success('Test set saved.')
      })
    },

    update: async () => {
      const id = get().selectedId
      const form = useGrid.getState()
      if (!id || testSetFormProblem(form)) return false
      const content = testSetContent(form)
      return run(async () => {
        adopt(await invoke('testSets:update', id, content))
        set({ mark: null })
        toast.success('Test set updated.')
      })
    },

    rename: async (name) => {
      const id = get().selectedId
      if (!id) return false
      return run(async () => adopt(await invoke('testSets:rename', id, name)))
    },

    remove: async () => {
      const id = get().selectedId
      if (!id) return false
      return run(async () => {
        adopt(await invoke('testSets:delete', id))
        set({ mark: null })
      })
    }
  }
})
