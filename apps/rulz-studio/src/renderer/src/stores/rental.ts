import {
  DEFAULT_RENTAL_LIMITS,
  DEFAULT_RENTAL_OFFER_FILTER,
  type MachineLists,
  type RentalChoice,
  type RentalChoiceInfo,
  type RentalEstimate,
  type RentalLimits,
  type RentalOffer,
  type RentalOfferFilter,
  type RentalOfferSearch,
  type RentalState,
  type RentRequest
} from '@shared/rental'
import { create } from 'zustand'
import { api } from '../lib/api'
import { errorMessage, notifyError } from '../lib/notify'
import { VAST_INSTANCES_URL, choiceKey, choiceLabels, isForceQuestion, pickProblem } from '../lib/rental'

// The Rental page's one store. Every call to the main process goes through it: one action that changes something runs
// at a time, and what a dialog asks is held here (not in the component), so the order "ask, then send what was shown"
// is one piece of code. No key or token is ever kept here: the page's input fields hand it over once, and what comes back
// is only whether one is set.

/** Actions whose failure is also shown next to their button. */
const SHOWN_NEXT_TO_BUTTON = new Set(['rent', 'stop', 'destroy'])

export interface RentDialogData {
  kind: 'rent'
  /** The offer as it was on the page when the user pressed Rent: the price sent is this one's. */
  offer: RentalOffer
  choices: RentalChoice[]
  labels: string[]
  limits: RentalLimits
  /** The filter of the search that found the offer. */
  filter: RentalOfferFilter
  estimate: RentalEstimate | null
  estimateError: string | null
}

export type RentalDialog =
  | RentDialogData
  | { kind: 'stop'; label: string }
  | { kind: 'destroy'; label: string }
  /** Main refused because jobs are open or results are missing: its sentence, and a button that goes on anyway. */
  | { kind: 'force'; action: 'stop' | 'destroy'; label: string; message: string }
  | { kind: 'start' }
  | { kind: 'limits' }
  | { kind: 'models' }
  | { kind: 'ignore'; machineId: number; gpu: string; label: string }
  | { kind: 'forget' }
  | { kind: 'dismiss' }
  | { kind: 'log'; lines: string[] | null }

export interface SearchState {
  status: 'idle' | 'searching' | 'done' | 'error'
  result: RentalOfferSearch | null
  /** What was searched: the rent request carries this filter, and these choices. */
  filter: RentalOfferFilter | null
  choices: RentalChoice[]
  error: string | null
}

const EMPTY_SEARCH: SearchState = { status: 'idle', result: null, filter: null, choices: [], error: null }

interface RentalStore {
  loaded: boolean
  state: RentalState | null
  choices: RentalChoiceInfo[]
  choicesLoaded: boolean
  choicesError: string | null
  picked: RentalChoice[]
  filter: RentalOfferFilter
  limits: RentalLimits
  search: SearchState
  selectedOfferId: number | null
  estimates: Record<number, RentalEstimate>
  /** The name of the action that changes something and is under way; null = none. */
  busy: string | null
  actionError: { action: string; text: string } | null
  dialog: RentalDialog | null
  /** "The work is done" is open; closing it leaves the banner. */
  askOpen: boolean
  /** The `since` of the last ask that was opened by itself: an ask opens once. */
  askSeen: number | null
  /** The notice the user closed: the same text is not shown again (the main process repeats it with every update). */
  noticeClosed: string | null

  init: () => Promise<void>
  /** A state from the main process (a call's answer or an event). */
  apply: (next: RentalState) => void
  loadChoices: () => Promise<void>
  toggleChoice: (c: RentalChoice) => void
  setFilter: (patch: Partial<RentalOfferFilter>) => void
  setLimits: (patch: Partial<RentalLimits>) => void
  runSearch: () => Promise<void>
  selectOffer: (offerId: number) => void
  toggleFavorite: (offer: RentalOffer) => Promise<void>
  ignoreOffer: (offer: RentalOffer) => Promise<void>
  unignoreOffer: (offer: RentalOffer) => Promise<void>
  saveVastKey: (key: string) => Promise<boolean>
  saveHfToken: (token: string) => Promise<boolean>
  addSshKey: () => Promise<void>

  openRent: (offerId: number) => void
  confirmRent: () => Promise<void>
  openDialog: (kind: 'stop' | 'destroy' | 'start' | 'limits' | 'models' | 'forget' | 'dismiss') => void
  openIgnore: () => void
  openLog: () => Promise<void>
  closeDialog: () => void
  confirmStop: () => Promise<void>
  confirmDestroy: () => Promise<void>
  confirmForce: () => Promise<void>
  confirmStart: (limits: RentalLimits) => Promise<void>
  confirmLimits: (limits: RentalLimits) => Promise<void>
  confirmAddModels: (choices: RentalChoice[]) => Promise<void>
  confirmIgnore: (note: string) => Promise<void>
  confirmForget: () => Promise<void>
  confirmDismiss: () => Promise<void>
  checkAgain: () => Promise<void>
  retry: () => Promise<void>
  openVast: () => Promise<void>

  closeAsk: () => void
  /** Opens the ask again from the banner. */
  openAsk: () => void
  askKeep: () => Promise<void>
  askStop: () => Promise<void>
  askDestroy: () => void
  clearNotice: () => void
  dismissActionError: () => void
}

// Tickets: a slow answer to an older question never replaces the answer to a newer one.
let searchTicket = 0
let estimateTicket = 0
let choicesTicket = 0
let logTicket = 0

export function resetRentalModule(): void {
  searchTicket = estimateTicket = choicesTicket = logTicket = 0
}

export const useRental = create<RentalStore>()((set, get) => {
  /** Runs a call that changes something. One at a time; its answer is the new state. */
  async function mutate(name: string, call: () => Promise<RentalState>, onRefused?: (text: string) => boolean): Promise<boolean> {
    if (get().busy !== null) return false
    set({ busy: name, actionError: null })
    try {
      get().apply(await call())
      return true
    } catch (e) {
      const text = errorMessage(e)
      // The question "go on anyway?" is not an error: it opens its own dialog.
      if (onRefused?.(text)) return false
      notifyError(new Error(text))
      if (SHOWN_NEXT_TO_BUTTON.has(name)) set({ actionError: { action: name, text } })
      return false
    } finally {
      set({ busy: null })
    }
  }

  /** Runs a call on the machine lists: same lock, and the answer is a list, not the state. */
  async function mutateMachines(name: string, call: () => Promise<MachineLists>): Promise<MachineLists | undefined> {
    if (get().busy !== null) return undefined
    set({ busy: name, actionError: null })
    try {
      const lists = await call()
      if (lists.error) notifyError(new Error(lists.error))
      return lists
    } catch (e) {
      notifyError(new Error(errorMessage(e)))
      return undefined
    } finally {
      set({ busy: null })
    }
  }

  const clearOffers = (): void => {
    searchTicket++
    estimateTicket++
    set({ search: EMPTY_SEARCH, selectedOfferId: null, estimates: {} })
  }

  const patchResult = (fn: (r: RentalOfferSearch) => RentalOfferSearch): void =>
    set((s) => (s.search.result ? { search: { ...s.search, result: fn(s.search.result) } } : s))

  /** Asks for the estimate of one offer (the choices and limits of the search, the limits now on the page). */
  async function estimateOne(offer: RentalOffer): Promise<void> {
    const s = get()
    if (s.estimates[offer.id] || s.search.choices.length === 0) return
    const ticket = estimateTicket
    try {
      const est = await api().rental.estimate(offer, s.search.choices, s.limits)
      if (ticket === estimateTicket) set((cur) => ({ estimates: { ...cur.estimates, [offer.id]: est } }))
    } catch {
      // the table shows no estimate for it; the confirm dialog asks again and says why
    }
  }

  /** Set-up time and first hour of every offer, one after the other (main works them out, vast.ai is not asked). */
  async function estimateSome(offers: RentalOffer[]): Promise<void> {
    const ticket = estimateTicket
    for (const o of offers) {
      if (ticket !== estimateTicket) return
      await estimateOne(o)
    }
  }

  const rentalLabel = (): string => get().state?.rental?.label ?? ''

  return {
    loaded: false,
    state: null,
    choices: [],
    choicesLoaded: false,
    choicesError: null,
    picked: [],
    filter: { ...DEFAULT_RENTAL_OFFER_FILTER },
    limits: { ...DEFAULT_RENTAL_LIMITS },
    search: EMPTY_SEARCH,
    selectedOfferId: null,
    estimates: {},
    busy: null,
    actionError: null,
    dialog: null,
    askOpen: false,
    askSeen: null,
    noticeClosed: null,

    init: async () => {
      try {
        get().apply(await api().rental.state())
      } catch (e) {
        notifyError(new Error(errorMessage(e)))
        set({ loaded: true })
      }
    },

    apply: (next) =>
      set((s) => {
        const r = next.rental
        const ask = r && !r.gone ? r.ask : null
        // once it was gone or another one came, the same sentence is news again
        const noticeClosed = next.notice === s.noticeClosed ? s.noticeClosed : null
        if (!ask) return { state: next, loaded: true, askOpen: false, noticeClosed }
        // An ask opens by itself once; the same one stays closed after the user closed it (the banner stays).
        return ask.since !== s.askSeen ? { state: next, loaded: true, askOpen: true, askSeen: ask.since, noticeClosed } : { state: next, loaded: true, noticeClosed }
      }),

    loadChoices: async () => {
      const ticket = ++choicesTicket
      try {
        const list = await api().rental.choices()
        if (ticket !== choicesTicket) return
        set((s) => {
          // a model that is not offered any more is not kept ticked
          const known = new Set(list.map(choiceKey))
          return { choices: list, choicesLoaded: true, choicesError: null, picked: s.picked.filter((c) => known.has(choiceKey(c))) }
        })
      } catch (e) {
        if (ticket === choicesTicket) set({ choicesLoaded: true, choicesError: errorMessage(e) })
      }
    },

    toggleChoice: (c) => {
      const has = get().picked.some((p) => choiceKey(p) === choiceKey(c))
      set({ picked: has ? get().picked.filter((p) => choiceKey(p) !== choiceKey(c)) : [...get().picked, { recipeId: c.recipeId, variantId: c.variantId }] })
      // The disk to rent is part of the price: offers found for other models are not shown any more.
      clearOffers()
    },

    setFilter: (patch) => set((s) => ({ filter: { ...s.filter, ...patch } })),

    setLimits: (patch) => {
      set((s) => ({ limits: { ...s.limits, ...patch }, estimates: {} }))
      estimateTicket++
      const offer = get().search.result?.offers.find((o) => o.id === get().selectedOfferId)
      if (offer) void estimateOne(offer)
    },

    runSearch: async () => {
      const s = get()
      if (s.search.status === 'searching') return
      const problem = pickProblem(s.choices, s.picked, s.state?.keys.hfTokenSet ?? false)
      if (problem) {
        notifyError(new Error(problem))
        return
      }
      const filter = { ...s.filter, gpus: [...s.filter.gpus] }
      const choices = s.picked.map((c) => ({ ...c }))
      const ticket = ++searchTicket
      estimateTicket++
      set({ search: { status: 'searching', result: null, filter, choices, error: null }, selectedOfferId: null, estimates: {} })
      try {
        const result = await api().rental.searchOffers(filter, choices)
        if (ticket !== searchTicket) return
        set({ search: { status: 'done', result, filter, choices, error: null }, selectedOfferId: result.offers[0]?.id ?? null })
        if (result.ignoreError) notifyError(new Error(result.ignoreError))
        void estimateSome(result.offers)
      } catch (e) {
        if (ticket !== searchTicket) return
        const text = errorMessage(e)
        set({ search: { status: 'error', result: null, filter, choices, error: text } })
        notifyError(new Error(text))
      }
    },

    selectOffer: (offerId) => {
      set({ selectedOfferId: offerId })
      const offer = get().search.result?.offers.find((o) => o.id === offerId)
      if (offer) void estimateOne(offer)
    },

    toggleFavorite: async (offer) => {
      if (offer.machineId <= 0) return
      const lists = await mutateMachines('favorite', () =>
        offer.favorite
          ? api().rental.unfavoriteMachine(offer.machineId)
          : api().rental.favoriteMachine({ machineId: offer.machineId, note: '', gpu: offer.gpuName, hostId: offer.hostId, dph: offer.dollarsPerHour })
      )
      if (!lists) return
      const starred = lists.favorites.some((f) => f.machineId === offer.machineId)
      patchResult((r) => ({
        ...r,
        offers: r.offers.map((o) => (o.machineId === offer.machineId ? { ...o, favorite: starred } : o)),
        hidden: r.hidden.map((o) => (o.machineId === offer.machineId ? { ...o, favorite: starred } : o))
      }))
    },

    ignoreOffer: async (offer) => {
      if (offer.machineId <= 0) return
      const lists = await mutateMachines('ignore', () =>
        api().rental.ignoreMachine({ machineId: offer.machineId, note: '', gpu: offer.gpuName, hostId: offer.hostId, dph: null })
      )
      if (!lists || !lists.ignored.some((m) => m.machineId === offer.machineId)) return
      patchResult((r) => ({
        ...r,
        offers: r.offers.filter((o) => o.machineId !== offer.machineId),
        hidden: [...r.hidden, ...r.offers.filter((o) => o.machineId === offer.machineId)]
      }))
      const sel = get().selectedOfferId
      if (sel !== null && !get().search.result?.offers.some((o) => o.id === sel)) set({ selectedOfferId: null })
    },

    unignoreOffer: async (offer) => {
      const lists = await mutateMachines('unignore', () => api().rental.unignoreMachine(offer.machineId))
      if (!lists || lists.ignored.some((m) => m.machineId === offer.machineId)) return
      patchResult((r) => ({
        ...r,
        hidden: r.hidden.filter((o) => o.machineId !== offer.machineId),
        offers: [...r.offers, ...r.hidden.filter((o) => o.machineId === offer.machineId)]
      }))
    },

    saveVastKey: (key) => mutate('vastKey', () => api().rental.setVastKey(key)),
    saveHfToken: (token) => mutate('hfToken', () => api().rental.setHfToken(token)),
    addSshKey: async () => {
      await mutate('ssh', () => api().rental.addSshKey())
    },

    // ---------- renting ----------

    openRent: (offerId) => {
      const s = get()
      const offer = s.search.result?.offers.find((o) => o.id === offerId)
      const live = s.state?.rental && !s.state.rental.gone
      if (!offer || !s.search.filter || s.busy !== null || live) return
      const choices = s.search.choices.map((c) => ({ ...c }))
      const limits = { ...s.limits }
      const data: RentDialogData = {
        kind: 'rent',
        offer: { ...offer },
        choices,
        labels: choiceLabels(s.choices, choices),
        limits,
        filter: { ...s.search.filter, gpus: [...s.search.filter.gpus] },
        estimate: null,
        estimateError: null
      }
      set({ dialog: data })
      void (async () => {
        try {
          const estimate = await api().rental.estimate(data.offer, choices, limits)
          set((cur) => (cur.dialog === data ? { dialog: { ...data, estimate } } : cur))
        } catch (e) {
          set((cur) => (cur.dialog === data ? { dialog: { ...data, estimateError: errorMessage(e) } } : cur))
        }
      })()
    },

    confirmRent: async () => {
      const d = get().dialog
      // Nothing is rented before the user has seen the estimate, and the price sent is the one the dialog shows.
      if (!d || d.kind !== 'rent' || !d.estimate || get().busy !== null) return
      const req: RentRequest = { offerId: d.offer.id, shownDollarsPerHour: d.offer.dollarsPerHour, filter: d.filter, choices: d.choices, limits: d.limits }
      set({ dialog: null })
      await mutate('rent', () => api().rental.rent(req))
    },

    openDialog: (kind) => {
      const label = rentalLabel()
      if (kind === 'stop' || kind === 'destroy') set({ dialog: { kind, label } })
      else set({ dialog: { kind } })
    },

    openIgnore: () => {
      const r = get().state?.rental
      if (!r || r.machineId <= 0) return
      set({ dialog: { kind: 'ignore', machineId: r.machineId, gpu: r.gpuName, label: r.label } })
    },

    openLog: async () => {
      const ticket = ++logTicket
      set({ dialog: { kind: 'log', lines: null } })
      let lines: string[]
      try {
        lines = await api().rental.log()
      } catch (e) {
        lines = [errorMessage(e)]
      }
      if (ticket === logTicket) set((s) => (s.dialog?.kind === 'log' ? { dialog: { kind: 'log', lines } } : s))
    },

    closeDialog: () => set({ dialog: null }),

    // ---------- ending ----------

    confirmStop: async () => {
      const d = get().dialog
      if (!d || d.kind !== 'stop' || get().busy !== null) return
      set({ dialog: null })
      await mutate('stop', () => api().rental.stop(false), (text) => {
        if (!isForceQuestion(text)) return false
        set({ dialog: { kind: 'force', action: 'stop', label: d.label, message: text } })
        return true
      })
    },

    confirmDestroy: async () => {
      const d = get().dialog
      if (!d || d.kind !== 'destroy' || get().busy !== null) return
      // The label the dialog was opened for: a different rental is never destroyed by this click.
      const label = d.label
      set({ dialog: null })
      await mutate('destroy', () => api().rental.destroy(label, false), (text) => {
        if (!isForceQuestion(text)) return false
        set({ dialog: { kind: 'force', action: 'destroy', label, message: text } })
        return true
      })
    },

    confirmForce: async () => {
      const d = get().dialog
      if (!d || d.kind !== 'force' || get().busy !== null) return
      set({ dialog: null })
      await mutate(d.action, () => (d.action === 'stop' ? api().rental.stop(true) : api().rental.destroy(d.label, true)))
    },

    confirmStart: async (limits) => {
      if (get().dialog?.kind !== 'start' || get().busy !== null) return
      set({ dialog: null })
      await mutate('start', () => api().rental.start({ ...limits }))
    },

    confirmLimits: async (limits) => {
      if (get().dialog?.kind !== 'limits' || get().busy !== null) return
      set({ dialog: null })
      await mutate('limits', () => api().rental.setLimits({ ...limits }))
    },

    confirmAddModels: async (choices) => {
      if (get().dialog?.kind !== 'models' || choices.length === 0 || get().busy !== null) return
      set({ dialog: null })
      await mutate('models', () => api().rental.addChoices(choices.map((c) => ({ ...c }))))
    },

    confirmIgnore: async (note) => {
      const d = get().dialog
      if (!d || d.kind !== 'ignore' || get().busy !== null) return
      set({ dialog: null })
      // Beside the rental: it goes on running and costing; only the machine is not offered again.
      const lists = await mutateMachines('ignore', () => api().rental.ignoreMachine({ machineId: d.machineId, note: note.slice(0, 200), gpu: d.gpu, hostId: null, dph: null }))
      if (lists && lists.ignored.some((m) => m.machineId === d.machineId)) {
        patchResult((r) => ({
          ...r,
          offers: r.offers.filter((o) => o.machineId !== d.machineId),
          hidden: [...r.hidden, ...r.offers.filter((o) => o.machineId === d.machineId)]
        }))
      }
    },

    confirmForget: async () => {
      if (get().dialog?.kind !== 'forget' || get().busy !== null) return
      set({ dialog: null })
      await mutate('forget', () => api().rental.forgetHostKey())
    },

    confirmDismiss: async () => {
      if (get().dialog?.kind !== 'dismiss' || get().busy !== null) return
      set({ dialog: null })
      await mutate('dismiss', () => api().rental.dismissRent())
    },

    checkAgain: async () => {
      await mutate('check', () => api().rental.checkRent())
    },

    retry: async () => {
      await mutate('retry', () => api().rental.retrySetup())
    },

    openVast: async () => {
      try {
        await api().app.openExternal(VAST_INSTANCES_URL)
      } catch (e) {
        notifyError(new Error(errorMessage(e)))
      }
    },

    // ---------- the ask ----------

    closeAsk: () => set({ askOpen: false }),
    openAsk: () => set((s) => (s.state?.rental?.ask ? { askOpen: true } : s)),

    askKeep: async () => {
      const ok = await mutate('keep', () => api().rental.keepOneHour())
      if (ok) set({ askOpen: false })
    },

    askStop: async () => {
      if (get().busy !== null) return
      const label = rentalLabel()
      set({ askOpen: false })
      await mutate('stop', () => api().rental.stop(false), (text) => {
        if (!isForceQuestion(text)) return false
        set({ dialog: { kind: 'force', action: 'stop', label, message: text } })
        return true
      })
    },

    askDestroy: () => {
      const label = rentalLabel()
      if (!label) return
      set({ askOpen: false, dialog: { kind: 'destroy', label } })
    },

    clearNotice: () => set((s) => ({ noticeClosed: s.state?.notice ?? null })),
    dismissActionError: () => set({ actionError: null })
  }
})
