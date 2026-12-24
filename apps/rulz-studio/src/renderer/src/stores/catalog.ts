import type { LoraEntry } from '@shared/loraFiles'
import type { LoraInfo, RecipeSummary } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { onlineRentalIds, onlineServerIds } from '../lib/create'
import type { LoraOrder } from '../lib/loras'
import { guard } from '../lib/notify'
import { useServers } from './servers'

interface CatalogState {
  recipes: RecipeSummary[]
  loras: LoraEntry[]
  /** How the LoRA picker lists them; kept here so every picker of this window opens the same way. */
  loraOrder: LoraOrder
  setLoraOrder: (order: LoraOrder) => void
  /** A rescan is running: its buttons spin and do nothing more. */
  rescanning: boolean
  files: Record<string, string[]>
  loaded: boolean
  load: () => Promise<void>
  /** Loads a model folder once; a second call is free. */
  ensureFolder: (folder: string) => Promise<void>
  refreshLoras: () => Promise<void>
  /** A server came online: asks again for the LoRAs and the folders asked for before (main answers [] while none is up). */
  reloadForServers: (rescanned?: boolean) => Promise<void>
  /** Has main forget its lists and reads again what the page shows. False when it did not run or failed. */
  rescan: () => Promise<boolean>
  setTriggers: (file: string, words: string[]) => Promise<LoraInfo | undefined>
}

/** Folders ensureFolder was called for, also the ones whose list came back empty. */
const asked = new Set<string>()

/** Counts rescans: an answer to a question asked before one is out of date. */
let generation = 0

/**
 * The server the lists are read from: none given means the first own card. With no own card online but a rental up,
 * the rental's lists are asked for (its LoRAs are the files of this PC; its models are what it has downloaded).
 */
function listServer(): string | undefined {
  const { servers, statuses } = useServers.getState()
  if (onlineServerIds(servers, statuses).length > 0) return undefined
  return onlineRentalIds(servers, statuses)[0]
}

const anyOnline = (): boolean => {
  const { servers, statuses } = useServers.getState()
  return onlineServerIds(servers, statuses).length > 0 || onlineRentalIds(servers, statuses).length > 0
}

/** Asks for a list; an answer of a server the lists are no longer read from is dropped (the change asks again). */
async function ask<T>(call: (serverId: string | undefined) => Promise<T>): Promise<T | undefined> {
  const from = listServer()
  const asOf = generation
  const list = await guard(() => call(from))
  return listServer() === from && generation === asOf ? list : undefined
}

export const useCatalog = create<CatalogState>()((set, get) => ({
  recipes: [],
  loras: [],
  files: {},
  loaded: false,
  loraOrder: 'newest',
  setLoraOrder: (loraOrder) => set({ loraOrder }),
  rescanning: false,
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
  reloadForServers: async (rescanned = false) => {
    await Promise.all([get().refreshLoras(), ...[...asked].map(async (folder) => {
      const list = await ask((id) => api().models.list(folder, id))
      // No files is an answer too after a rescan (the last one was deleted), but not while no server is up to give it.
      if (list && (list.length > 0 || (rescanned && anyOnline()))) set((s) => ({ files: { ...s.files, [folder]: list } }))
    })])
  },
  rescan: async () => {
    if (get().rescanning) return false
    set({ rescanning: true })
    try {
      const done = await guard(() => api().models.rescan().then(() => true))
      if (!done) return false
      generation++
      await get().reloadForServers(true)
      return true
    } finally {
      set({ rescanning: false })
    }
  },
  setTriggers: async (file, words) => {
    const info = await guard(() => api().models.setTriggers(file, words))
    if (info) set((s) => ({ loras: s.loras.map((l) => (l.file === file ? { ...l, ...info } : l)) }))
    return info
  }
}))
