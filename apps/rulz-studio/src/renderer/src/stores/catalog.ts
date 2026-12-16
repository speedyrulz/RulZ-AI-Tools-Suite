import type { LoraInfo, RecipeSummary } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { onlineRentalIds, onlineServerIds } from '../lib/create'
import { guard } from '../lib/notify'
import { useServers } from './servers'

interface CatalogState {
  recipes: RecipeSummary[]
  loras: LoraInfo[]
  files: Record<string, string[]>
  loaded: boolean
  load: () => Promise<void>
  /** Loads a model folder once; a second call is free. */
  ensureFolder: (folder: string) => Promise<void>
  refreshLoras: () => Promise<void>
  /** A server came online: asks again for the LoRAs and the folders asked for before (main answers [] while none is up). */
  reloadForServers: () => Promise<void>
  setTriggers: (file: string, words: string[]) => Promise<LoraInfo | undefined>
}

/** Folders ensureFolder was called for, also the ones whose list came back empty. */
const asked = new Set<string>()

/**
 * The server the lists are read from: none given means the first own card. With no own card online but a rental up,
 * the rental's lists are asked for (its LoRAs are the files of this PC; its models are what it has downloaded).
 */
function listServer(): string | undefined {
  const { servers, statuses } = useServers.getState()
  if (onlineServerIds(servers, statuses).length > 0) return undefined
  return onlineRentalIds(servers, statuses)[0]
}

/** Asks for a list; an answer of a server the lists are no longer read from is dropped (the change asks again). */
async function ask<T>(call: (serverId: string | undefined) => Promise<T>): Promise<T | undefined> {
  const from = listServer()
  const list = await guard(() => call(from))
  return listServer() === from ? list : undefined
}

export const useCatalog = create<CatalogState>()((set, get) => ({
  recipes: [],
  loras: [],
  files: {},
  loaded: false,
  load: async () => {
    const [recipes, loras] = await Promise.all([guard(() => api().recipes.list()), ask((id) => api().models.loras(id))])
    // An empty answer (no server up yet) never replaces a list that a server coming online filled meanwhile.
    set((s) => ({ recipes: recipes ?? s.recipes, loras: loras?.length ? loras : s.loras, loaded: true }))
  },
  ensureFolder: async (folder) => {
    // An empty list means no server answered yet: it is not cached, the next call asks again.
    if (get().files[folder]?.length) return
    asked.add(folder)
    const list = await ask((id) => api().models.list(folder, id))
    if (list?.length) set((s) => ({ files: { ...s.files, [folder]: list } }))
  },
  refreshLoras: async () => {
    const loras = await ask((id) => api().models.loras(id))
    if (loras) set({ loras })
  },
  reloadForServers: async () => {
    await Promise.all([get().refreshLoras(), ...[...asked].map(async (folder) => {
      const list = await ask((id) => api().models.list(folder, id))
      if (list?.length) set((s) => ({ files: { ...s.files, [folder]: list } }))
    })])
  },
  setTriggers: async (file, words) => {
    const info = await guard(() => api().models.setTriggers(file, words))
    if (info) set((s) => ({ loras: s.loras.map((l) => (l.file === file ? info : l)) }))
    return info
  }
}))
