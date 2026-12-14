import { create } from 'zustand'
import { toast } from 'sonner'
import type { QuantKeyName, QuantKeysStatus } from '@shared/quant'
import { errText, invoke } from '../lib/api'
import { importEnvMessage, newlySetKeys } from '../lib/keys'

interface KeysStore {
  status: QuantKeysStatus | null
  loading: boolean
  busy: boolean
  /** Set when the last keys:status failed. A saved status is kept. */
  error: string | null
  load: () => Promise<void>
  /** Stores one key, or clears it when value is empty. Resolves true when the status came back. The value is not kept. */
  save: (name: QuantKeyName, value: string) => Promise<boolean>
  importEnv: () => Promise<void>
  createSshKey: () => Promise<void>
  addSshKeyToVast: () => Promise<void>
}

export const useKeys = create<KeysStore>((set, get) => ({
  status: null,
  loading: false,
  busy: false,
  error: null,

  load: async () => {
    set({ loading: true })
    try {
      const status = await invoke('keys:status')
      set({ status, loading: false, error: null })
    } catch (e) {
      // No toast: the Measure button and the Settings card say what failed, and the channel may not be ready yet.
      set({ loading: false, error: errText(e) })
    }
  },

  save: async (name, value) => {
    set({ busy: true })
    try {
      const status = await invoke('keys:set', name, value)
      set({ status, busy: false, error: null })
      return true
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
      return false
    }
  },

  importEnv: async () => {
    set({ busy: true })
    try {
      const before = get().status?.set
      const status = await invoke('keys:importEnv')
      set({ status, busy: false, error: null })
      // Names only, never values: the keys that are set now and were not before.
      toast.info(importEnvMessage(newlySetKeys(before, status.set)))
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  },

  createSshKey: async () => {
    set({ busy: true })
    try {
      const status = await invoke('keys:createSshKey')
      set({ status, busy: false, error: null })
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  },

  addSshKeyToVast: async () => {
    set({ busy: true })
    try {
      const status = await invoke('keys:addSshKeyToVast')
      set({ status, busy: false, error: null })
      toast.success('The public key is on the vast.ai account.')
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  }
}))
