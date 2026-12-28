import { create } from 'zustand'
import type { GpuChoice, LoraInfo, RecipeSummary, ServerStatus } from '@shared/types'
import type { PhoneServer } from '@shared/phone'
import { onlineServerIds } from '../lib/create'
import { link } from '../lib/remote'

// What the computer offers: recipes, LoRAs, model files per folder, its card list and which cards are up. Read after
// every (re)connection, and the card status follows the `servers` event.

interface CatalogState {
  recipes: RecipeSummary[]
  loras: LoraInfo[]
  files: Record<string, string[]>
  servers: PhoneServer[]
  statuses: ServerStatus[]
  /** The computer's default card choice (a read-only setting). */
  defaultGpu: GpuChoice
  loaded: boolean
  error: string
  /** Asks the computer for everything; a failure keeps what was there and sets `error`. */
  load: () => Promise<void>
  /** Loads a model folder once; a second call is free (an empty list is asked for again). */
  ensureFolder: (folder: string) => Promise<void>
  /** A card came online: asks again for the LoRAs and the folders asked for before (the computer answers [] while none is up). */
  reloadForServers: () => Promise<void>
  setStatuses: (statuses: ServerStatus[]) => void
  clear: () => void
}

/** Folders ensureFolder was called for, also the ones whose list came back empty. */
const asked = new Set<string>()
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** The computer pushes every 2 s: `checkedAt` always moves, so it does not count as a change. */
export function sameStatuses(a: ServerStatus[], b: ServerStatus[]): boolean {
  if (a.length !== b.length) return false
  return a.every((x, i) => JSON.stringify({ ...x, checkedAt: 0 }) === JSON.stringify({ ...b[i], checkedAt: 0 }))
}

/** "Couldn't read the LoRAs and the cards: <the first reason>". */
export function failureText(failed: { part: string; reason: unknown }[]): string {
  const parts = failed.map((f) => f.part)
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0]
  return `Couldn't read ${list}: ${message(failed[0].reason)}`
}

/** Asks again for the folders asked for before. An empty answer (no card up) or a failure keeps the list that was there. */
async function readAskedFolders(set: (f: (s: CatalogState) => Partial<CatalogState>) => void): Promise<void> {
  await Promise.all(
    [...asked].map(async (folder) => {
      try {
        const list = await link.invoke('models.list', folder)
        if (list.length) set((s) => ({ files: { ...s.files, [folder]: list } }))
      } catch {
        // Asked again on the next connection.
      }
    })
  )
}

export const useCatalog = create<CatalogState>()((set, get) => ({
  recipes: [],
  loras: [],
  files: {},
  servers: [],
  statuses: [],
  defaultGpu: 'both',
  loaded: false,
  error: '',

  load: async () => {
    // Each part is asked for on its own: one that fails keeps what was there and is named in `error`; the others show.
    const [recipes, loras, servers, statuses, settings] = await Promise.allSettled([
      link.invoke('recipes.list'),
      link.invoke('models.loras'),
      link.invoke('phone.servers'),
      link.invoke('servers.status'),
      link.invoke('phone.settings')
    ])
    const failed: { part: string; reason: unknown }[] = []
    const take = <T,>(r: PromiseSettledResult<T>, part: string): T | undefined => {
      if (r.status === 'fulfilled') return r.value
      failed.push({ part, reason: r.reason })
      return undefined
    }
    const got = {
      recipes: take(recipes, 'the recipes'),
      loras: take(loras, 'the LoRAs'),
      servers: take(servers, 'the cards'),
      statuses: take(statuses, 'the card status'),
      settings: take(settings, 'the settings')
    }
    set((s) => ({
      recipes: got.recipes ?? s.recipes,
      // An empty LoRA answer (no card up yet) never replaces a list that a card coming online filled meanwhile.
      loras: got.loras?.length ? got.loras : s.loras,
      servers: got.servers ?? s.servers,
      statuses: got.statuses ?? s.statuses,
      defaultGpu: got.settings?.defaultGpu ?? s.defaultGpu,
      // The page can be used once the recipes are known.
      loaded: got.recipes !== undefined || s.loaded,
      error: failed.length ? failureText(failed) : ''
    }))
    // Also the folders that have a list: files may have been added on the computer meanwhile.
    await readAskedFolders(set)
  },

  ensureFolder: async (folder) => {
    // An empty list means no card answered yet: it is not kept, the next call asks again.
    if (get().files[folder]?.length) return
    asked.add(folder)
    try {
      const list = await link.invoke('models.list', folder)
      if (list.length) set((s) => ({ files: { ...s.files, [folder]: list } }))
    } catch {
      // The connection dropped; the folder is asked for again after the next connection.
    }
  },

  reloadForServers: async () => {
    try {
      const loras = await link.invoke('models.loras')
      if (loras.length) set({ loras })
    } catch {
      // Asked again on the next connection.
    }
    await readAskedFolders(set)
  },

  setStatuses: (statuses) => {
    const s = get()
    if (sameStatuses(s.statuses, statuses)) return
    const before = onlineServerIds(s.servers, s.statuses).length
    set({ statuses })
    const after = onlineServerIds(s.servers, statuses).length
    if (before === 0 && after > 0) void get().reloadForServers()
  },

  clear: () => {
    asked.clear()
    set({ recipes: [], loras: [], files: {}, servers: [], statuses: [], loaded: false, error: '' })
  }
}))

export function selectOnlineIds(s: Pick<CatalogState, 'servers' | 'statuses'>): string[] {
  return onlineServerIds(s.servers, s.statuses)
}
