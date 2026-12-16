import type { Look, LookInput } from '@shared/looks'
import type { WildcardList } from '@shared/wildcards'
import { create } from 'zustand'
import { api } from '../lib/api'
import { duplicateName } from '../lib/looks'
import { guard } from '../lib/notify'

interface PresetsState {
  looks: Look[]
  lists: WildcardList[]
  loaded: boolean
  /** The Save look window, the Manage looks window and the Wildcard lists window. */
  saveOpen: boolean
  manageOpen: boolean
  listsOpen: boolean

  load: () => Promise<void>
  setSaveOpen: (open: boolean) => void
  setManageOpen: (open: boolean) => void
  setListsOpen: (open: boolean) => void
  /** Adds (no id) or replaces a look. The look as kept, or null when it was not saved (the reason is shown). */
  saveLook: (input: LookInput) => Promise<Look | null>
  removeLook: (id: string) => Promise<boolean>
  /** A copy named "<name> copy" (then "copy 2"...). */
  duplicateLook: (id: string) => Promise<Look | null>
  saveList: (list: { id?: string; name: string; lines: string[] }) => Promise<WildcardList | null>
  removeList: (id: string) => Promise<boolean>
}

export const usePresets = create<PresetsState>()((set, get) => ({
  looks: [],
  lists: [],
  loaded: false,
  saveOpen: false,
  manageOpen: false,
  listsOpen: false,

  load: async () => {
    const [looks, lists] = await Promise.all([guard(() => api().looks.list()), guard(() => api().wildcards.list())])
    set((s) => ({ looks: looks ?? s.looks, lists: lists ?? s.lists, loaded: true }))
  },

  setSaveOpen: (saveOpen) => set({ saveOpen }),
  setManageOpen: (manageOpen) => set({ manageOpen }),
  setListsOpen: (listsOpen) => set({ listsOpen }),

  saveLook: async (input) => {
    const list = await guard(() => api().looks.save(input))
    if (!list) return null
    set({ looks: list })
    const wanted = input.name.trim().toLowerCase()
    return (input.id ? list.find((l) => l.id === input.id) : undefined) ?? list.find((l) => l.name.toLowerCase() === wanted) ?? null
  },

  removeLook: async (id) => {
    const list = await guard(() => api().looks.remove(id))
    if (!list) return false
    set({ looks: list })
    return true
  },

  duplicateLook: async (id) => {
    const from = get().looks.find((l) => l.id === id)
    if (!from) return null
    const name = duplicateName(from.name, get().looks.map((l) => l.name))
    return get().saveLook({ name, settings: structuredClone(from.settings), before: from.before, after: from.after })
  },

  saveList: async (input) => {
    const list = await guard(() => api().wildcards.save(input))
    if (!list) return null
    set({ lists: list })
    const wanted = input.name.trim().toLowerCase()
    return (input.id ? list.find((l) => l.id === input.id) : undefined) ?? list.find((l) => l.name.toLowerCase() === wanted) ?? null
  },

  removeList: async (id) => {
    const list = await guard(() => api().wildcards.remove(id))
    if (!list) return false
    set({ lists: list })
    return true
  }
}))
