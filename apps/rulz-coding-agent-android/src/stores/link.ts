import { create } from 'zustand'
import { freeSlot, sameComputer, savedEntry, usableComputers, withSlots, type Computer } from '../lib/computers'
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
  /** Connects to a saved computer, or with null disconnects (back to the list of computers). The other saved computers are watched (stores/watchers.ts). */
  select: (id: string | null) => void
  setDevice: (name: string) => Promise<void>
  /** Saves (or with null clears) that a computer turned this phone away, so it isn't tried again by itself. */
  setDenied: (id: string, reason: string | null) => void
}

export const useLink = create<LinkStore>((set, get) => {
  const persist = async (): Promise<void> => {
    await savePref('computers', get().computers)
    await savePref('currentComputer', get().currentId)
  }

  const setDenied = (id: string, reason: string | null): void => {
    const c = get().computers.find((x) => x.id === id)
    if (!c || (c.denied ?? null) === reason) return
    set((s) => ({ computers: s.computers.map((x) => (x.id !== id ? x : reason ? { ...x, denied: reason } : withoutDenied(x))) }))
    void persist()
  }

  /** Keeps which of a computer's two addresses worked, so the next start of the app doesn't wait for the other one first. */
  const setNameFirst = (id: string, nameFirst: boolean): void => {
    const c = get().computers.find((x) => x.id === id)
    if (!c || !!c.nameFirst === nameFirst) return
    set((s) => ({ computers: s.computers.map((x) => (x.id === id ? { ...x, nameFirst } : x)) }))
    void persist()
  }

  link.onState((state) => {
    set({ state })
    // A refusal of the computer on screen is kept too: once another computer is chosen, its watcher must not try again by itself.
    const id = get().currentId
    if (!id || link.target?.id !== id) return
    if (state.kind === 'denied') setDenied(id, state.reason)
    else if (state.kind === 'connected') {
      setDenied(id, null)
      setNameFirst(id, link.overName)
    }
  })

  return {
    loaded: false,
    computers: [],
    currentId: null,
    state: link.state,
    device: '',

    load: async () => {
      const [stored, storedId, savedDevice] = await Promise.all([
        loadPref<Computer[]>('computers', []),
        loadPref<string | null>('currentComputer', null),
        loadPref<string>('deviceName', '')
      ])
      const device = savedDevice || (await deviceName())
      // Damaged storage must not keep the app from starting: only entries it can use, and a chosen one that exists.
      const saved = usableComputers(stored)
      const computers = withSlots(saved)
      const currentId = computers.some((c) => c.id === storedId) ? storedId : null
      set({ computers, currentId, device, loaded: true })
      // Subscribers of that set may have chosen another computer already (a tapped notification that started the app).
      const current = currentComputer()
      // One that turned this phone away is not tried by itself (each try counts towards its wrong-code limit):
      // it shows why, and the owner's Try again, choosing it, or pairing again tries.
      if (current && link.target?.id !== current.id) {
        if (current.denied) link.hold(current, device, current.denied)
        else link.connect(current, device)
      }
      if (computers !== saved) await savePref('computers', get().computers)
    },

    add: async (computer) => {
      const existing = savedEntry(get().computers, computer, get().currentId)
      // Paired again: same id and notification slot, and a new code is worth trying (no refusal kept).
      // Any other entry of it (saved twice by an earlier version) goes.
      const others = get().computers.filter((c) => c.id !== existing?.id && !sameComputer(c, computer))
      const saved: Computer = withoutDenied({ ...computer, id: existing?.id ?? crypto.randomUUID(), slot: existing?.slot ?? freeSlot(others) })
      set({ computers: [...others, saved], currentId: saved.id })
      // Connected together with choosing it, before the save: another choice made meanwhile must not be overruled.
      link.connect(saved, get().device)
      await persist()
    },

    remove: async (id) => {
      if (get().currentId === id) link.disconnect()
      set((s) => ({ computers: s.computers.filter((c) => c.id !== id), currentId: s.currentId === id ? null : s.currentId }))
      await persist()
    },

    select: (id) => {
      const c = get().computers.find((x) => x.id === id)
      set({ currentId: c?.id ?? null })
      void persist()
      // Choosing a computer is the owner's own try, also after a refusal.
      if (c) link.connect(withoutDenied(c), get().device)
      else link.disconnect()
    },

    setDevice: async (name) => {
      const device = name.trim() || (await deviceName())
      set({ device })
      link.setDevice(device)
      await savePref('deviceName', device)
    },

    setDenied
  }
})

function withoutDenied<T extends { denied?: string }>(c: T): T {
  if (c.denied === undefined) return c
  const copy = { ...c }
  delete copy.denied
  return copy
}

export function currentComputer(): Computer | undefined {
  const { computers, currentId } = useLink.getState()
  return computers.find((c) => c.id === currentId)
}
