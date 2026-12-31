import { useEffect, useSyncExternalStore } from 'react'
import { AppState, EMPTY_STATE } from './types'
import { LiveClient, SocketLike, liveUrl } from './live'
import { reloadOnce } from './reloadGuard'
import { BASE_TOPICS, emitTopic, unionWants, Want } from './liveBus'

export interface Snapshot {
  state: AppState | null
  loaded: boolean
  /** The live socket has said hello and not closed since. */
  connected: boolean
  /** A connection was lost (a close after the page had one, or a failed attempt): the values are old. */
  dropped: boolean
  /** The last GET /api/v1/state failed. */
  error: boolean
  /** The live connection ended for good (token or origin refused and no reload possible): show "Reload the page". */
  fatal: boolean
}

let snap: Snapshot = { state: null, loaded: false, connected: false, dropped: false, error: false, fatal: false }
const listeners = new Set<() => void>()

function set(next: Partial<Snapshot>): void {
  snap = { ...snap, ...next }
  listeners.forEach((l) => l())
}

export function applyEvent(state: AppState | null, topic: string, data: unknown): AppState | null {
  if (!data || typeof data !== 'object') return state
  const d = data as Partial<AppState>
  const base = state ?? EMPTY_STATE
  if (topic === 'current') return { ...base, run: d.run ?? null, queue: d.queue ?? null, autostop: d.autostop ?? null }
  if (topic === 'machine') return { ...base, machine: d.machine ?? null, credit: d.credit ?? null }
  return state
}

export function readToken(): string {
  const t = document.querySelector('meta[name="rulz-token"]')?.getAttribute('content') ?? ''
  return t === '__RULZ_TOKEN__' ? '' : t
}

/**
 * Reload for a new token, at most once per 30 s. Blocked session storage means the guard cannot remember a
 * reload, so no reload is made at all (a loop could not be stopped): the caller shows "Reload the page" instead.
 * Returns true when a reload was started.
 */
function reloadForToken(): boolean {
  let store: Storage | null = null
  try {
    store = sessionStorage
  } catch {
    store = null
  }
  return reloadOnce(Date.now(), store, () => location.reload())
}

const seen = new Set<string>()

/** The first /api/v1/state answer, with whatever a live event already delivered kept (it is newer). */
export function mergeLoaded(loaded: AppState, live: AppState | null, topics: Set<string>): AppState {
  if (!live) return loaded
  let out = loaded
  if (topics.has('current')) out = { ...out, run: live.run, queue: live.queue, autostop: live.autostop }
  if (topics.has('machine')) out = { ...out, machine: live.machine, credit: live.credit }
  return out
}

let client: LiveClient | null = null
const wants = new Map<symbol, Want>()

/** How long the tab stays hidden before its live topics are dropped: a short flip to another tab costs nothing. */
export const HIDDEN_AFTER_MS = 10_000
/** The tab has been hidden for HIDDEN_AFTER_MS: only the frame's own topics (the pill, the title and the machine chip read them) are asked for. */
let paused = false
let pauseTimer: ReturnType<typeof setTimeout> | null = null

function pushSubscription(): void {
  const u = unionWants(wants.values())
  // run.log is lines that were appended, and every subscribe sends it again as the server's last 400 (the page holds up to
  // 600): while a page follows it, the subscription is never narrowed. The other topics are values: a fresh subscribe sends each in full.
  if (paused && !u.topics.includes('run.log')) client?.setSubscription([...BASE_TOPICS].sort(), undefined)
  else client?.setSubscription(u.topics, u.run)
}

/** A tab that is hidden stops getting the live topics once it has stayed hidden a while, and gets them all again at once when shown. */
function onVisibility(): void {
  if (document.hidden) {
    if (!paused && pauseTimer == null) {
      pauseTimer = setTimeout(() => {
        pauseTimer = null
        if (!document.hidden) return
        paused = true
        pushSubscription()
      }, HIDDEN_AFTER_MS)
    }
    return
  }
  if (pauseTimer != null) clearTimeout(pauseTimer)
  pauseTimer = null
  if (paused) {
    paused = false
    pushSubscription()
  }
}

/** Ask for live topics while the calling page is open (the run id is for the run topics). Hidden parts ask for nothing. */
export function useLiveTopics(topics: string[], run?: string): void {
  const key = topics.join(',')
  useEffect(() => {
    const id = Symbol('want')
    wants.set(id, { topics: key ? key.split(',') : [], run })
    pushSubscription()
    return () => {
      wants.delete(id)
      pushSubscription()
    }
  }, [key, run])
}
let retry: ReturnType<typeof setTimeout> | null = null
export const STATE_RETRY_MS = 5000

/** The connection is over for good: the banner, and nothing keeps trying behind it. */
function giveUp(): void {
  set({ fatal: true })
  client?.stop()
  if (retry != null) clearTimeout(retry)
  retry = null
}

function fetchState(token: string): void {
  fetch('/api/v1/state', { headers: { 'X-RulZ-Token': token }, cache: 'no-store' })
    .then(async (r) => {
      if (r.status === 401) {
        if (!reloadForToken()) giveUp()
        throw new Error('token')
      }
      if (!r.ok) throw new Error(String(r.status))
      return (await r.json()) as AppState
    })
    .then((s) => set({ state: mergeLoaded(s, snap.state, seen), loaded: true, error: false }))
    .catch((e: unknown) => {
      set({ loaded: true, error: true })
      // Failed while the socket is up (its hello came first): the next hello may be far away, so try again here,
      // else version and instance stay empty. Not after a 401 (a reload or the banner deals with that).
      if (e instanceof Error && e.message === 'token') return
      if (retry == null && snap.connected && !snap.fatal) {
        retry = setTimeout(() => {
          retry = null
          if (snap.error && snap.connected && !snap.fatal) fetchState(token)
        }, STATE_RETRY_MS)
      }
    })
}

let started = false

export function startData(): void {
  if (started) return
  started = true
  const token = readToken()
  fetchState(token)

  client = new LiveClient({
    url: liveUrl(location),
    token,
    topics: unionWants(wants.values()).topics,
    createSocket: (url) => new WebSocket(url) as unknown as SocketLike,
    setTimer: (fn, ms) => setTimeout(fn, ms),
    clearTimer: (h) => clearTimeout(h as number),
    onEvent: (topic, data) => {
      seen.add(topic)
      if (topic === 'current' || topic === 'machine') set({ state: applyEvent(snap.state, topic, data) })
      emitTopic(topic, data)
    },
    onConnection: (connected) => {
      if (connected) {
        set({ connected: true, dropped: false })
        if (snap.error) fetchState(token) // the first GET failed: version and instance would stay empty
      } else {
        set({ connected: false, dropped: true })
      }
    },
    onFatal: (code) => {
      // 4401: the token is unknown, so a reload gets a new one (guarded). 4403 (origin) is not fixed by a reload.
      if (code === 4401 && reloadForToken()) return
      giveUp()
    }
  })
  pushSubscription()
  client.start()
  document.addEventListener('visibilitychange', onVisibility)
  onVisibility()
}

/** Read the machine chip's numbers now (after a deletion freed disk) instead of waiting for the next live push. */
export function refreshMachine(): void {
  fetch('/api/v1/state', { headers: { 'X-RulZ-Token': readToken() }, cache: 'no-store' })
    .then(async (r) => (r.ok ? ((await r.json()) as AppState) : null))
    .then((s) => { if (s && snap.state) set({ state: applyEvent(snap.state, 'machine', { machine: s.machine, credit: s.credit }) }) })
    .catch(() => undefined)
}

/** The app state held now (null before the first read): the live `current` topic's last value. */
export function currentState(): AppState | null {
  return snap.state
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => { listeners.delete(l) }
}

export function useSnapshot(): Snapshot {
  return useSyncExternalStore(
    subscribe,
    () => snap,
    () => snap // (a part drawn to a text, as some tests do)
  )
}

/** SaladCloud is switched on in this app (nothing of it shows otherwise). A page that asks only for this is not drawn again at every push. */
export function useSaladOn(): boolean {
  const on = () => snap.state?.salad === true
  return useSyncExternalStore(subscribe, on, on)
}
