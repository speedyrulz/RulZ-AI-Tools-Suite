import { toast } from 'sonner'
import { create } from 'zustand'
import { sameComputer, type Computer } from '../lib/computers'
import { deviceName, loadPref, savePref } from '../lib/native'
import { link, type LinkState } from '../lib/remote'

interface LinkStore {
  loaded: boolean
  computers: Computer[]
  currentId: string | null
  state: LinkState
  /** What this phone is called on the computer. */
  device: string
  load: () => Promise<void>
  /** Saves a paired computer (replacing the same one paired before) and connects to it. */
  add: (computer: Omit<Computer, 'id'>) => Promise<void>
  remove: (id: string) => Promise<void>
  /** Connects to a saved computer, or with null disconnects (back to the list of computers). */
  select: (id: string | null) => void
  setDevice: (name: string) => Promise<void>
}

/**
 * The computer the link's socket belongs to (null when it is told to connect nowhere). Set in the same step as
 * link.connect / link.disconnect, so while currentId already names another computer (add() saves the list before it
 * switches), this still names the computer at the other end of a live connection.
 */
let linkedId: string | null = null
const connectTo = (c: Computer, device: string): void => {
  linkedId = c.id
  link.connect(c, device)
}
const disconnect = (): void => {
  linkedId = null
  link.disconnect()
}

export const useLink = create<LinkStore>((set, get) => {
  link.onState((state) => set({ state }))

  const persist = async (): Promise<void> => {
    const saved = [await savePref('computers', get().computers), await savePref('currentComputer', get().currentId)]
    // Only an explicit false is a failure.
    if (saved.includes(false)) toast.error('Couldn’t save the list of computers on this phone. It will be forgotten when the app closes.')
  }

  return {
    loaded: false,
    computers: [],
    currentId: null,
    state: link.state,
    device: '',

    load: async () => {
      const [computers, currentId, saved] = await Promise.all([
        loadPref<Computer[]>('computers', []),
        loadPref<string | null>('currentComputer', null),
        loadPref<string>('deviceName', '')
      ])
      const device = saved || (await deviceName())
      set({ computers, currentId, device, loaded: true })
      const current = computers.find((c) => c.id === currentId)
      if (current) connectTo(current, device)
    },

    add: async (computer) => {
      const existing = get().computers.find((c) => sameComputer(c, computer))
      const saved: Computer = { ...computer, id: existing?.id ?? crypto.randomUUID() }
      set((s) => ({ computers: [...s.computers.filter((c) => c.id !== saved.id), saved], currentId: saved.id }))
      await persist()
      // Another computer was chosen (or this one forgotten) while the list was written: that choice stands.
      if (get().currentId === saved.id) connectTo(saved, get().device)
    },

    remove: async (id) => {
      if (get().currentId === id) disconnect()
      set((s) => ({ computers: s.computers.filter((c) => c.id !== id), currentId: s.currentId === id ? null : s.currentId }))
      await persist()
    },

    select: (id) => {
      const c = get().computers.find((x) => x.id === id)
      set({ currentId: c?.id ?? null })
      void persist()
      if (c) connectTo(c, get().device)
      else disconnect()
    },

    setDevice: async (name) => {
      const device = name.trim() || (await deviceName())
      set({ device })
      await savePref('deviceName', device)
    }
  }
})

/** The id of the computer the link's connection belongs to (see linkedId), or null. */
export function linkedComputerId(): string | null {
  return linkedId
}

export function currentComputer(): Computer | undefined {
  const { computers, currentId } = useLink.getState()
  return computers.find((c) => c.id === currentId)
}
