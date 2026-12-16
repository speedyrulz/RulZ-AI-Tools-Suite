import type { LikenessRecord, Person, ScorerState } from '@shared/likeness'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard } from '../lib/notify'

interface LikenessState {
  people: Person[]
  /** By test id. */
  records: Record<string, LikenessRecord>
  /** null until asked. */
  scorer: ScorerState | null
  loaded: boolean
  /** The Score likeness switch on the Test page. */
  enabled: boolean
  /** Who the next test is compared with ('' = nobody chosen). */
  personId: string
  downloading: boolean
  /** The People dialog. */
  dialogOpen: boolean

  load: () => Promise<void>
  setRecords: (records: LikenessRecord[]) => void
  refreshScorer: () => Promise<void>
  downloadModels: () => Promise<void>
  setEnabled: (enabled: boolean) => void
  setPersonId: (id: string) => void
  setDialogOpen: (open: boolean) => void
  /** Adds (no id) or replaces a person. true when it was saved. */
  savePerson: (p: Omit<Person, 'id'> & { id?: string }) => Promise<boolean>
  removePerson: (id: string) => Promise<void>
  pick: (kind: 'files' | 'folder') => Promise<string[]>
  score: (testId: string, personId: string) => Promise<void>
  cancel: (testId: string) => Promise<void>
  /** Moves the saved grid to the Recycle Bin so the page draws it again with the scores. */
  redrawGrid: (testId: string) => Promise<void>
}

const CHOICE_KEY = 'rulz-studio.likeness'

function readChoice(): { enabled: boolean; personId: string } {
  try {
    const raw = typeof localStorage === 'undefined' ? null : localStorage.getItem(CHOICE_KEY)
    if (!raw) return { enabled: false, personId: '' }
    const v = JSON.parse(raw) as { enabled?: unknown; personId?: unknown }
    return { enabled: v.enabled === true, personId: typeof v.personId === 'string' ? v.personId : '' }
  } catch {
    return { enabled: false, personId: '' }
  }
}

function writeChoice(enabled: boolean, personId: string): void {
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(CHOICE_KEY, JSON.stringify({ enabled, personId }))
  } catch {
    // the choice is only remembered for this window
  }
}

/** Counts the record lists that events delivered. */
let eventStamp = 0

function byTest(records: LikenessRecord[]): Record<string, LikenessRecord> {
  return Object.fromEntries(records.map((r) => [r.testId, r]))
}

/** Someone who is no longer in the list cannot stay chosen. */
function validPerson(people: Person[], id: string): string {
  return people.some((p) => p.id === id) ? id : ''
}

export const useLikeness = create<LikenessState>()((set, get) => ({
  people: [],
  records: {},
  scorer: null,
  loaded: false,
  ...readChoice(),
  downloading: false,
  dialogOpen: false,

  load: async () => {
    // each answer is applied as it arrives: the slow scorer check does not hold the others back
    const stamp = eventStamp
    await Promise.all([
      guard(() => api().likeness.people.list()).then((people) => {
        if (people) set((s) => ({ people, personId: validPerson(people, s.personId) }))
      }),
      guard(() => api().likeness.list()).then((records) => {
        // a list that was asked before an event came is older than what the event brought
        if (records && stamp === eventStamp) set({ records: byTest(records) })
      }),
      guard(() => api().likeness.state()).then((scorer) => {
        if (scorer) set({ scorer })
      })
    ])
    set({ loaded: true })
  },

  setRecords: (records) => {
    eventStamp++
    set({ records: byTest(records) })
  },

  refreshScorer: async () => {
    const scorer = await guard(() => api().likeness.state())
    if (scorer) set({ scorer })
  },

  downloadModels: async () => {
    if (get().downloading) return
    set({ downloading: true })
    try {
      const scorer = await guard(() => api().likeness.downloadModels())
      if (scorer) set({ scorer })
    } finally {
      set({ downloading: false })
    }
  },

  setEnabled: (enabled) => {
    // switching on with nobody chosen takes the first person, when there is one
    const personId = enabled && !get().personId ? (get().people[0]?.id ?? '') : get().personId
    set({ enabled, personId })
    writeChoice(enabled, personId)
  },

  setPersonId: (personId) => {
    set({ personId })
    writeChoice(get().enabled, personId)
  },

  setDialogOpen: (dialogOpen) => set({ dialogOpen }),

  savePerson: async (p) => {
    const before = new Set(get().people.map((x) => x.id))
    const list = await guard(() => api().likeness.people.save(p))
    if (!list) return false
    const added = p.id ? undefined : list.find((x) => !before.has(x.id))
    set({ people: list })
    // a person just added is the one the next test uses, when nobody was chosen yet
    if (added && !get().personId) get().setPersonId(added.id)
    return true
  },

  removePerson: async (id) => {
    const list = await guard(() => api().likeness.people.remove(id))
    if (!list) return
    set({ people: list })
    if (get().personId === id) get().setPersonId('')
  },

  pick: async (kind) => (await guard(() => api().likeness.people.pick(kind))) ?? [],

  score: async (testId, personId) => {
    await guard(() => api().likeness.score(testId, personId))
  },

  cancel: async (testId) => {
    await guard(() => api().likeness.cancel(testId))
  },

  redrawGrid: async (testId) => {
    await guard(() => api().likeness.redrawGrid(testId))
  }
}))

/** The person a new test is scored against, or null when scoring is off (or cannot run). */
export function chosenPerson(s: Pick<LikenessState, 'enabled' | 'personId' | 'people' | 'scorer'>): Person | null {
  if (!s.enabled || s.scorer?.state !== 'ready') return null
  return s.people.find((p) => p.id === s.personId) ?? null
}
