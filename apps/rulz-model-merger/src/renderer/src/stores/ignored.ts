import { create } from 'zustand'
import { toast } from 'sonner'
import type { VastMachinesList } from '@shared/quant'
import { errText, invoke } from '../lib/api'

interface MachinesStore {
  list: VastMachinesList | null
  busy: boolean
  load: () => Promise<void>
  /** Ignores a machine (nothing is stopped or destroyed). Resolves true when it was saved. */
  ignore: (machineId: number, note: string, gpu?: string | null) => Promise<boolean>
  unignore: (machineId: number) => Promise<void>
  /** Stars a machine; dph is the total $/hour seen. */
  favorite: (machineId: number, note: string, gpu?: string | null, dph?: number | null) => Promise<boolean>
  unfavorite: (machineId: number) => Promise<void>
}

export const useMachines = create<MachinesStore>((set) => {
  const run = async (what: () => Promise<VastMachinesList>, ok?: string): Promise<boolean> => {
    set({ busy: true })
    try {
      set({ list: await what(), busy: false })
      if (ok) toast.success(ok)
      return true
    } catch (e) {
      toast.error(errText(e))
      set({ busy: false })
      return false
    }
  }
  return {
    list: null,
    busy: false,
    load: async () => {
      try {
        set({ list: await invoke('machines:list') })
      } catch (e) {
        toast.error(errText(e))
      }
    },
    ignore: (id, note, gpu) => run(() => invoke('machines:ignore', id, note, gpu ?? null), `Machine ${id} is on your ignored list.`),
    unignore: async (id) => void (await run(() => invoke('machines:unignore', id))),
    favorite: (id, note, gpu, dph) => run(() => invoke('machines:favorite', id, note, gpu ?? null, dph ?? null), `Machine ${id} is a favorite.`),
    unfavorite: async (id) => void (await run(() => invoke('machines:unfavorite', id)))
  }
})
