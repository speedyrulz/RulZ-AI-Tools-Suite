// Data hooks and calls of the GPUs place: each route is read when the part is shown and kept current (the instance list
// every 30 s and from the live `fleet` and `vast.credit` topics, the rest when an action changed it).
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { onTopic } from './liveBus'
import { useLiveTopics } from './store'
import { pressOutcome, PressKeys, REMOVED_MAX } from './gpusModel'
import { KeptCache } from './kept'
import type {
  AccountAnswer, CreditTopic, DestroyCheck, DownloadsAnswer, EventsAnswer, FiltersAnswer, FleetTopic, Intent, InstancesAnswer, MachineEntry, Offer, OffersAnswer,
  Outcome, RenderAnswer, RentPreview, SpendAnswer, SpendSettings, UpdatePlan, WatchesAnswer
} from './gpusModel'

const VAST = '/api/v1/vast'
const FLEET = '/api/v1/fleet'

export interface Route<T> {
  data: T | null
  error: string | null
  /** The server has no such route (a vast.ai instance, or no Fleet): the part says so instead of an error. */
  missing: boolean
  loaded: boolean
  reload: () => void
  /** Put an answer in by hand (a read that was asked for with other options). */
  setData: (d: T) => void
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** The last answer of each GPUs route, by address: back on the page it is drawn at once and read again. */
const routeKeep = new KeptCache<unknown>()
let lastFleet: FleetTopic | null = null
let lastCredit: CreditTopic | null = null
/** Tests: forget the kept answers. */
export function forgetGpuRoutes(): void {
  routeKeep.clear()
  lastFleet = null
  lastCredit = null
}

/** One GET kept in state: read on mount (and when `path` changes), again every `every` ms while `enabled`, and on reload(). */
export function useRoute<T>(path: string | null, every = 0): Route<T> {
  const [st, setSt] = useState<{ data: T | null; error: string | null; missing: boolean; loaded: boolean }>(() => {
    const k = path ? (routeKeep.get(path) as T | undefined) : undefined
    return { data: k ?? null, error: null, missing: false, loaded: k != null }
  })
  const seq = useRef(0)
  const load = useCallback(() => {
    if (!path) return
    const n = ++seq.current
    const g = routeKeep.begin(path)
    getJson<T>(path)
      .then((d) => {
        routeKeep.put(path, g, d)
        if (n === seq.current) setSt({ data: d, error: null, missing: false, loaded: true })
      })
      .catch((e: unknown) => {
        const missing = e instanceof ApiError && (e.status === 404 || e.status === 503)
        // the route is gone: the kept answer goes (only if this is still the newest read), and the old answer is not shown any more
        if (missing) routeKeep.dropIf(path, g)
        if (n !== seq.current) return
        setSt((s) => ({ data: missing ? null : s.data, error: msg(e), missing, loaded: true }))
      })
  }, [path])
  useEffect(() => {
    if (!path) return
    // the kept answer of this address (back from another tab) is drawn at once and read again; another address never shows it
    const k = routeKeep.get(path) as T | undefined
    setSt(k != null ? { data: k, error: null, missing: false, loaded: true } : { data: null, error: null, missing: false, loaded: false })
    load()
    if (!every) return
    const t = setInterval(load, every)
    return () => clearInterval(t)
  }, [path, every, load])
  const setData = useCallback((d: T) => {
    seq.current += 1
    if (path) routeKeep.set(path, d)
    setSt({ data: d, error: null, missing: false, loaded: true })
  }, [path])
  return { ...st, reload: load, setData }
}

/** The live `fleet` topic: instances' states and the running runs (their ids give the cards their link). */
export function useFleetTopic(enabled: boolean): FleetTopic | null {
  // the last value is kept: back on the page it is drawn until the next push (every 2 s)
  const [t, setT] = useState<FleetTopic | null>(lastFleet)
  useLiveTopics(enabled ? ['fleet'] : [])
  useEffect(() => {
    if (!enabled) return
    return onTopic('fleet', (d) => {
      if (d && typeof d === 'object') {
        lastFleet = d as FleetTopic
        setT(lastFleet)
      }
    })
  }, [enabled])
  return t
}

/** The live `vast.credit` topic (the account watch's last look, every 10 s). */
export function useCreditTopic(enabled: boolean): CreditTopic | null {
  const [t, setT] = useState<CreditTopic | null>(lastCredit)
  useLiveTopics(enabled ? ['vast.credit'] : [])
  useEffect(() => {
    if (!enabled) return
    return onTopic('vast.credit', (d) => {
      if (d && typeof d === 'object') {
        lastCredit = d as CreditTopic
        setT(lastCredit)
      }
    })
  }, [enabled])
  return t
}

export const useInstances = (enabled: boolean): Route<InstancesAnswer> => useRoute<InstancesAnswer>(enabled ? `${VAST}/instances` : null, 30_000)
/** The instance list after a real account read (the server allows one per 5 s): for a page waiting for a new rental. */
export function freshInstances(): Promise<InstancesAnswer> {
  return getJson<InstancesAnswer>(`${VAST}/instances?fresh=1`)
}
export const useAccount = (enabled: boolean): Route<AccountAnswer> => useRoute<AccountAnswer>(enabled ? `${VAST}/account` : null, 60_000)
export const useSpend = (enabled: boolean): Route<SpendAnswer> => useRoute<SpendAnswer>(enabled ? `${VAST}/spend` : null)
export const useFilters = (enabled: boolean): Route<FiltersAnswer> => useRoute<FiltersAnswer>(enabled ? `${VAST}/filters` : null)
export const useMachines = (enabled: boolean): Route<{ favorites: MachineEntry[]; ignored: MachineEntry[]; error: string | null; note: string }> => useRoute(enabled ? `${VAST}/machines` : null)
export const useRender = (enabled: boolean): Route<RenderAnswer> => useRoute<RenderAnswer>(enabled ? `${FLEET}/render` : null, 30_000)
export const useDownloads = (enabled: boolean): Route<DownloadsAnswer> => useRoute<DownloadsAnswer>(enabled ? `${FLEET}/downloads` : null, 15_000)
export const useWatches = (enabled: boolean): Route<WatchesAnswer> => useRoute<WatchesAnswer>(enabled ? `${FLEET}/watches` : null)
export const useEvents = (enabled: boolean): Route<EventsAnswer> => useRoute<EventsAnswer>(enabled ? `${FLEET}/events?last=60` : null, 20_000)

// ---------------------------------------------------------------- calls (money and destroy ones carry a start key)

let rentLock: string | null = null
const lockListeners = new Set<() => void>()
/** The page-wide rent lock (kept while a rent is sending or unsettled, also when its dialog is closed or the tab changes). */
export function setRentLock(v: string | null): void {
  rentLock = v
  lockListeners.forEach((l) => l())
}
export function getRentLock(): string | null {
  return rentLock
}
export function useRentLock(): string | null {
  return useSyncExternalStore((l) => { lockListeners.add(l); return () => { lockListeners.delete(l) } }, getRentLock)
}

interface Overrides { pending: Record<number, string>; since: Record<number, number>; removed: number[]; removedSince: Record<number, number> }
let overrides: Overrides = { pending: {}, since: {}, removed: [], removedSince: {} }
const overrideListeners = new Set<() => void>()
function setOverrides(o: Overrides): void {
  overrides = o
  overrideListeners.forEach((l) => l())
}
/** An instance was rented: draw it as "starting" and poll the list until vast.ai lists it. */
export function markStarting(id: number, gpu = ''): void {
  setOverrides({ ...overrides, pending: { ...overrides.pending, [id]: gpu }, since: { ...overrides.since, [id]: Date.now() } })
}
/** An instance was destroyed: it leaves the page at once. */
export function markDestroyed(id: number): void {
  const { [id]: _p, ...pending } = overrides.pending
  const { [id]: _s, ...since } = overrides.since
  void _p; void _s
  const removed = [...overrides.removed.filter((r) => r !== id), id].slice(-REMOVED_MAX)
  const removedSince: Record<number, number> = {}
  for (const r of removed) removedSince[r] = r === id ? Date.now() : overrides.removedSince[r] ?? Date.now()
  setOverrides({ pending, since, removed, removedSince })
}
export function forgetOverrides(settle: number[], unremove: number[]): void {
  if (!settle.length && !unremove.length) return
  const pending = { ...overrides.pending }
  const since = { ...overrides.since }
  for (const id of settle) { delete pending[id]; delete since[id] }
  const removed = overrides.removed.filter((id) => !unremove.includes(id))
  const removedSince: Record<number, number> = {}
  for (const r of removed) if (overrides.removedSince[r] !== undefined) removedSince[r] = overrides.removedSince[r]
  setOverrides({ pending, since, removed, removedSince })
}
export function getOverrides(): Overrides {
  return overrides
}
export function useOverrides(): Overrides {
  return useSyncExternalStore((l) => { overrideListeners.add(l); return () => { overrideListeners.delete(l) } }, () => overrides)
}

/** One key keeper for the page: a press that got no answer is repeated with the same key, any other press gets a new one. */
export const pressKeys = new PressKeys()

export interface Pressed<T> {
  outcome: Outcome
  answer: T | null
  error: unknown
}

/** Send one keyed POST and say what it came to. `fp` is what the press is about (the same thing pressed again keeps its key after no answer). */
export async function keyedPost<T extends object>(action: string, fp: string, path: string, body: (key: string) => Record<string, unknown>): Promise<Pressed<T>> {
  const key = pressKeys.take(action, fp)
  try {
    const answer = await sendJson<T>('POST', path, body(key))
    const outcome = pressOutcome(null, answer as { state?: string })
    pressKeys.finish(action, outcome)
    return { outcome, answer, error: null }
  } catch (error) {
    const outcome = pressOutcome(error)
    pressKeys.finish(action, outcome)
    return { outcome, answer: null, error }
  }
}

export interface RentAnswer {
  state: 'rented' | 'pending'
  rental?: { id: number; label: string; price: number | null; real_price: number | null; price_over: boolean; note: string | null }
  label?: string
  message: string
  repeat?: boolean
}

export function rent(offer: Offer, price: number, template: string, bid: number | null, diskGb: number): Promise<Pressed<RentAnswer>> {
  return keyedPost<RentAnswer>('rent', `${offer.id}:${price}:${template}:${bid ?? ''}:${diskGb}`, `${VAST}/rent`, (key) => ({
    confirm: true, start_key: key, offer_id: offer.id, price, disk_gb: diskGb, template, ...(bid != null ? { bid } : {})
  }))
}

export function startInstance(id: number, shown: { status: string; dph_total: number | null }): Promise<Pressed<{ ok: boolean; message: string }>> {
  return keyedPost<{ ok: boolean; message: string }>(`start:${id}`, `${shown.status}:${shown.dph_total}`, `${VAST}/instances/${id}/start`, (key) => ({ confirm: true, start_key: key, shown }))
}

export const stopInstance = (id: number) => sendJson<{ ok: boolean; message: string }>('POST', `${VAST}/instances/${id}/stop`, { confirm: true })
export const rebootInstance = (id: number, kill: boolean) =>
  keyedPost<{ ok: boolean; message: string; killed: string | null }>(`reboot:${id}`, String(kill), `${VAST}/instances/${id}/reboot`, (key) => ({ confirm: true, kill, start_key: key }))
export const checkUpdate = (id: number) => sendJson<{ id: number; plan: UpdatePlan }>('POST', `${VAST}/instances/${id}/update/check`)
export const updateInstance = (id: number, discard: boolean) => sendJson<{ ok: boolean; state: string; message: string }>('POST', `${VAST}/instances/${id}/update`, { confirm: true, discard })
export const removeFromFleet = (id: number) =>
  keyedPost<{ ok: boolean; message: string }>(`fleet-remove:${id}`, '', `${VAST}/instances/${id}/fleet-remove`, (key) => ({ confirm: true, start_key: key }))
export const checkDestroy = (id: number) => sendJson<DestroyCheck>('POST', `${VAST}/instances/${id}/destroy/check`)

export function destroyInstance(id: number, body: (key: string) => Record<string, unknown>, fp: string): Promise<Pressed<{ ok: boolean; message: string }>> {
  return keyedPost<{ ok: boolean; message: string }>(`destroy:${id}`, fp, `${VAST}/instances/${id}/destroy`, body)
}

export const favoriteMachine = (mid: number, body: { note: string; gpu?: string; host_id?: number | null; dph?: number | null }) => sendJson('POST', `${VAST}/machines/${mid}/favorite`, body)
export const ignoreMachine = (mid: number, body: { note: string; gpu?: string; host_id?: number | null }) => sendJson('POST', `${VAST}/machines/${mid}/ignore`, body)
export const unmark = (mid: number, kind: 'favorite' | 'ignore') => sendJson('DELETE', `${VAST}/machines/${mid}/${kind}`)

export const searchOffers = (body: { mode: 'fit' | 'all'; filters?: Record<string, unknown>; offset?: number; limit?: number }) => sendJson<OffersAnswer>('POST', `${VAST}/offers`, body)
export const rentPreview = (offer_id: number, bid?: number | null) => sendJson<RentPreview>('POST', `${VAST}/rent/preview`, { offer_id, ...(bid != null ? { bid } : {}) })
export const savePrefs = (filters: Record<string, unknown>) => sendJson('PUT', `${VAST}/prefs`, { filters })
export const checkIntent = (label: string) => sendJson<{ found: boolean; message: string }>('POST', `${VAST}/rent/intents/${encodeURIComponent(label)}/check`)
export const dismissIntent = (label: string) => sendJson('POST', `${VAST}/rent/intents/${encodeURIComponent(label)}/dismiss`)
export const addSshKey = () =>
  keyedPost<{ added: boolean; state: string | null; message: string }>('ssh-key', '', `${VAST}/ssh-key`, (key) => ({ confirm: true, start_key: key }))
export const refreshAccount = () => sendJson<AccountAnswer>('POST', `${VAST}/account/refresh`)
export const dismissAlert = (iid: number) => sendJson('POST', `${VAST}/alerts/${iid}/dismiss`)
export const saveSpendSettings = (s: Partial<SpendSettings>) => sendJson<{ settings: SpendSettings; alerts_note: string }>('PUT', `${VAST}/spend/settings`, s)
export const readSpend = (refresh: boolean) => getJson<SpendAnswer>(`${VAST}/spend?refresh=${refresh ? 1 : 0}`)

export const setRender = (id: number, body: { on: false } | { on: true; confirm: true; gpus: number[]; model?: string; quant?: string }) => sendJson('POST', `${FLEET}/instances/${id}/render`, body)
export const listRenderGpus = () => sendJson<{ gpus: RenderAnswer['gpus']; error: string }>('POST', `${FLEET}/render/gpus`)
export const setAccept = (id: number, accept: boolean) => sendJson('POST', `${FLEET}/instances/${id}/accept`, { accept })
export const putDownloads = (body: { modes?: Record<string, string>; every?: number }) => sendJson<DownloadsAnswer>('PUT', `${FLEET}/downloads`, body)

export function addWatch(w: { metric: string; op: 'above' | 'below'; value: number; job?: string; instance?: number; repeat?: boolean; note?: string }): Promise<Pressed<{ watch: unknown }>> {
  return keyedPost<{ watch: unknown }>('watch.add', JSON.stringify(w), `${FLEET}/watches`, (key) => ({ ...w, start_key: key }))
}

export function removeWatch(id: string): Promise<Pressed<{ removed: string }>> {
  return keyedPost<{ removed: string }>(`watch.remove:${id}`, id, `${FLEET}/watches/${encodeURIComponent(id)}/remove`, (key) => ({ start_key: key }))
}

export type { Intent }
