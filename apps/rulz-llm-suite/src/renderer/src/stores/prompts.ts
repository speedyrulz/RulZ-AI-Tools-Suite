// Prompt library (0.72.0): the saved prompts and the library dialog's open state. The list lives in main.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { SavedPrompt } from '@shared/prompts'
import { errorMessage, invoke } from '../lib/api'

interface PromptsStore {
  list: SavedPrompt[]
  loaded: boolean
  /** The library dialog; `draft` opens it on a new prompt with this text. */
  library: { open: boolean; draft: string | null }
  load: () => Promise<void>
  save: (p: { id: string; title: string; text: string }) => Promise<SavedPrompt | null>
  remove: (id: string) => Promise<void>
  used: (id: string) => void
  openLibrary: (draft?: string) => void
  closeLibrary: () => void
}

export const usePrompts = create<PromptsStore>((set, get) => ({
  list: [],
  loaded: false,
  library: { open: false, draft: null },

  load: async () => {
    try {
      set({ list: await invoke('prompts:list'), loaded: true })
    } catch (e) {
      toast.error(`Could not read the prompt library: ${errorMessage(e)}`)
    }
  },

  save: async (p) => {
    try {
      const before = new Set(get().list.map((x) => x.id))
      const list = await invoke('prompts:save', p)
      set({ list })
      return list.find((x) => (p.id ? x.id === p.id : !before.has(x.id))) ?? null
    } catch (e) {
      toast.error(errorMessage(e))
      return null
    }
  },

  remove: async (id) => {
    try {
      set({ list: await invoke('prompts:delete', id) })
    } catch (e) {
      toast.error(errorMessage(e))
    }
  },

  used: (id) => {
    set((s) => ({ list: s.list.map((p) => (p.id === id ? { ...p, uses: p.uses + 1 } : p)) }))
    void invoke('prompts:used', id).catch(() => undefined)
  },

  openLibrary: (draft) => {
    if (!get().loaded) void get().load()
    set({ library: { open: true, draft: draft ?? null } })
  },
  closeLibrary: () => set({ library: { open: false, draft: null } })
}))
