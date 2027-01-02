import type { ClipUpscale, ClipUpscaleSettings, UpscalerState } from '@shared/clipUpscale'
import type { ClipUpscaleHow } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard } from '../lib/notify'

interface ClipUpscaleStore {
  /** Newest first. */
  list: ClipUpscale[]
  /** null until asked. */
  upscaler: UpscalerState | null
  /** null until read. */
  settings: ClipUpscaleSettings | null

  load: () => Promise<void>
  setList: (list: ClipUpscale[]) => void
  /** Looks again whether RulZ Video Upscaler can be used. */
  refreshUpscaler: () => Promise<void>
  saveSettings: (patch: Partial<ClipUpscaleSettings>) => Promise<void>
  /** How many were added. Throws the sentence that says why not. */
  add: (itemIds: string[], how: ClipUpscaleHow) => Promise<number>
  cancel: (id: string) => Promise<void>
  retry: (id: string) => Promise<void>
  clearFinished: () => Promise<void>
}

/** Counts the lists that events delivered. */
let eventStamp = 0
let saveTicket = 0

export const useClipUpscale = create<ClipUpscaleStore>()((set, get) => ({
  list: [],
  upscaler: null,
  settings: null,

  load: async () => {
    const stamp = eventStamp
    await Promise.all([
      guard(() => api().clipUpscale.list()).then((list) => {
        // a list that was asked before an event came is older than what the event brought
        if (list && stamp === eventStamp) set({ list })
      }),
      guard(() => api().clipUpscale.getSettings()).then((settings) => {
        if (settings) set({ settings })
      })
    ])
  },

  setList: (list) => {
    eventStamp++
    set({ list })
  },

  refreshUpscaler: async () => {
    const upscaler = await guard(() => api().clipUpscale.state())
    if (upscaler) set({ upscaler })
  },

  saveSettings: async (patch) => {
    const before = get().settings
    if (!before) return
    const next = { ...before, ...patch }
    const ticket = ++saveTicket
    set({ settings: next })
    const saved = await guard(() => api().clipUpscale.setSettings(next))
    // a later change is on its way and brings its own answer
    if (ticket === saveTicket) set({ settings: saved ?? before })
  },

  add: async (itemIds, how) => (await api().clipUpscale.add(itemIds, how)).added,

  cancel: async (id) => {
    await guard(() => api().clipUpscale.cancel(id))
  },
  retry: async (id) => {
    await guard(() => api().clipUpscale.retry(id))
  },
  clearFinished: async () => {
    await guard(() => api().clipUpscale.clearFinished())
  }
}))
