import type { LoraInfo, RecipeSummary } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard } from '../lib/notify'

interface CatalogState {
  recipes: RecipeSummary[]
  loras: LoraInfo[]
  files: Record<string, string[]>
  loaded: boolean
  load: () => Promise<void>
  /** Loads a model folder once; a second call is free. */
  ensureFolder: (folder: string) => Promise<void>
  refreshLoras: () => Promise<void>
  setTriggers: (file: string, words: string[]) => Promise<LoraInfo | undefined>
}

export const useCatalog = create<CatalogState>()((set, get) => ({
  recipes: [],
  loras: [],
  files: {},
  loaded: false,
  load: async () => {
    const [recipes, loras] = await Promise.all([guard(() => api().recipes.list()), guard(() => api().models.loras())])
    set((s) => ({ recipes: recipes ?? s.recipes, loras: loras ?? s.loras, loaded: true }))
  },
  ensureFolder: async (folder) => {
    if (get().files[folder]) return
    const list = await guard(() => api().models.list(folder))
    if (list) set((s) => ({ files: { ...s.files, [folder]: list } }))
  },
  refreshLoras: async () => {
    const loras = await guard(() => api().models.loras())
    if (loras) set({ loras })
  },
  setTriggers: async (file, words) => {
    const info = await guard(() => api().models.setTriggers(file, words))
    if (info) set((s) => ({ loras: s.loras.map((l) => (l.file === file ? info : l)) }))
    return info
  }
}))
