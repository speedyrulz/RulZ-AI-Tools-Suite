import { create } from 'zustand'
import { toast } from 'sonner'
import type { QuantRentals } from '@shared/quant'
import { errText, invoke } from '../lib/api'

/** The key of one machine of one rental in `destroying`. */
export const machineKey = (rentalId: string, instanceId: number): string => `${rentalId}:${instanceId}`

interface RentalsStore {
  /** What the main process last said (null = not asked yet). */
  rentals: QuantRentals | null
  /** A "Check again" of this window is going. */
  asking: boolean
  /** Machines (machineKey) a "Destroy it now" of this window is working on. It can take up to ten minutes. */
  destroying: string[]
  /** Rentals a "I checked the vast.ai console" of this window is closing. */
  dismissing: string[]
  /** Asks the main process for what it knows now. Asks vast.ai nobody. */
  load: () => Promise<void>
  /** Asks vast.ai about every open rental now. */
  check: () => Promise<void>
  /** Destroys one machine, after the user confirmed it. Resolves true when it is confirmed destroyed. */
  destroy: (rentalId: string, instanceId: number) => Promise<boolean>
  /** Closes a rental whose state is unknown, after the user confirmed it. Resolves true when the main process did it. */
  dismiss: (rentalId: string) => Promise<boolean>
  /** Loads once and follows quant:rentalsChanged. No polling. */
  init: () => () => void
}

export const useRentals = create<RentalsStore>((set, get) => ({
  rentals: null,
  asking: false,
  destroying: [],
  dismissing: [],
  load: async () => {
    try {
      const r = await invoke('quant:rentals')
      // An event that came while this was out is newer than this answer.
      if (get().rentals === null) set({ rentals: r })
    } catch (e) {
      toast.error(errText(e))
    }
  },
  check: async () => {
    if (get().asking) return
    set({ asking: true })
    try {
      set({ rentals: await invoke('quant:checkRentals') })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ asking: false })
    }
  },
  destroy: async (rentalId, instanceId) => {
    const key = machineKey(rentalId, instanceId)
    if (get().destroying.includes(key)) return false
    set({ destroying: [...get().destroying, key] })
    try {
      const r = await invoke('quant:destroyRental', rentalId, instanceId)
      set({ rentals: r.rentals })
      if (r.ok) toast.success(r.message)
      else toast.error(r.message)
      return r.ok
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      set({ destroying: get().destroying.filter((k) => k !== key) })
    }
  },
  dismiss: async (rentalId) => {
    if (get().dismissing.includes(rentalId)) return false
    set({ dismissing: [...get().dismissing, rentalId] })
    try {
      set({ rentals: await invoke('quant:dismissRental', rentalId) })
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      set({ dismissing: get().dismissing.filter((k) => k !== rentalId) })
    }
  },
  init: () => {
    const off = window.rulz.on('quant:rentalsChanged', (rentals) => set({ rentals }))
    void get().load()
    return off
  }
}))
