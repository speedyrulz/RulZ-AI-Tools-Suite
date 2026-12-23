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

/** Which keys are saved in this app's own store (not merely in use from the environment or the PC files). */
function ownKeys(status: QuantKeysStatus | null): Record<QuantKeyName, boolean> | undefined {
  if (!status) return undefined
  return { VAST_API_KEY: status.from?.VAST_API_KEY === 'app', HF_TOKEN: status.from?.HF_TOKEN === 'app', CIVITAI_TOKEN: status.from?.CIVITAI_TOKEN === 'app' }
}

/** Requests are numbered; only the newest answer is applied, so a slow older one never overwrites a newer status. */
let newest = 0
const fresh = (mine: number, status: QuantKeysStatus): { status?: QuantKeysStatus; error?: null } => (mine === newest ? { status, error: null } : {})

export const useKeys = create<KeysStore>((set, get) => ({
  status: null,
  loading: false,
  busy: false,
  error: null,

  load: async () => {
    const mine = ++newest
    set({ loading: true })
    try {
      const status = await invoke('keys:status')
      set({ ...fresh(mine, status), loading: false })
    } catch (e) {
      // No toast: the Measure button and the Settings card say what failed, and the channel may not be ready yet.
      set({ loading: false, ...(mine === newest ? { error: errText(e) } : {}) })
    }
  },

  save: async (name, value) => {
    const mine = ++newest
    set({ busy: true })
    try {
      const status = await invoke('keys:set', name, value)
      set({ ...fresh(mine, status), busy: false })
      return true
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
      return false
    }
  },

  importEnv: async () => {
    const mine = ++newest
    set({ busy: true })
    try {
      const before = ownKeys(get().status)
      const status = await invoke('keys:importEnv')
      if (!status) {
        // Cancelled: nothing was stored, so nothing is said. The status is read again, since this call may have outrun a load.
        set({ busy: false })
        await get().load()
        return
      }
      set({ ...fresh(mine, status), busy: false })
      // Names only, never values: the keys now saved in this app that were not before (a key the environment or the PC
      // already gave is stored by an import all the same).
      toast.info(importEnvMessage(newlySetKeys(before, ownKeys(status) ?? {})))
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  },

  createSshKey: async () => {
    const mine = ++newest
    set({ busy: true })
    try {
      const status = await invoke('keys:createSshKey')
      set({ ...fresh(mine, status), busy: false })
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  },

  addSshKeyToVast: async () => {
    const mine = ++newest
    set({ busy: true })
    try {
      const status = await invoke('keys:addSshKeyToVast')
      set({ ...fresh(mine, status), busy: false })
      toast.success('The public key is on the vast.ai account.')
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
    }
  }
}))
