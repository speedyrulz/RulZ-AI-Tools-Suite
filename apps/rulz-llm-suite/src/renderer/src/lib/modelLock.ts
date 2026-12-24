// The window's side of the one model gate (docs/guided-writing-design.md, section 3). A job that sends requests to a
// model on this PC or a rental holds the gate for the whole job: withModelLock takes it, runs the job with the token
// and gives it back however the job ends. Requests and model loads inside the job carry the token; main refuses them
// without it. A nested call of the same kind inside a job that holds the gate reuses its token (the gate itself refuses
// a second take). This file is the only renderer code that calls gate:take.
import { create } from 'zustand'
import { isCloudModelId } from '@shared/cloud'
import type { GateStatus } from '@shared/ipc'
import { errorMessage, invoke, on } from './api'
import { uid } from './format'

/** chat: a chat turn (with its tool rounds and a hand-off summary); editor: a Writing action; wbench: a writing benchmark run; compare: one prompt sent to both sides of a compare. */
export type LockKind = 'chat' | 'editor' | 'wbench' | 'compare'

/** The gate was not given: `message` is the sentence saying who holds the model. Nothing of the job ran. */
export class ModelLockRefused extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ModelLockRefused'
  }
}

/** The job was stopped while it waited for the gate (its AbortSignal): nothing was taken and nothing of the job ran. */
export class ModelLockCancelled extends Error {
  constructor() {
    super('Stopped.')
    this.name = 'ModelLockCancelled'
  }
}

export interface ModelLockHold {
  /** The token for the job's requests and loads; undefined when the job uses an OpenRouter model (nothing is gated). */
  token: string | undefined
  /** Gives this hold back; the gate is released when the last hold of the kind is. Calling it twice does nothing. */
  release: () => void
}

interface GateView extends GateStatus {
  /** The holder this window took (null when it holds nothing). */
  own: string | null
}

/** Who holds the gate, as the window knows it: from gate:changed, gate:status and this window's own takes and releases. */
export const useGateStatus = create<GateView>(() => ({ heldBy: null, reason: null, own: null }))

let watching = false

/**
 * Holders this window took or is taking. Main sends gate:changed for a take before the take's answer arrives here, so
 * "is this ours" is decided by the name, which the window picks before asking, not by which message came first.
 */
const ownHolders = new Set<string>()

/** Starts following gate:changed (and asks once for the current holder). Safe to call any number of times. */
export function watchGate(): void {
  if (watching || typeof window === 'undefined' || !window.rulz) return
  watching = true
  let seen = false
  on('gate:changed', (s) => {
    seen = true
    useGateStatus.setState({ heldBy: s.heldBy, reason: s.reason })
  })
  // An event that arrived first is newer than this answer.
  void invoke('gate:status').then(
    (s) => {
      if (!seen && s) useGateStatus.setState({ heldBy: s.heldBy, reason: s.reason })
    },
    () => undefined
  )
}

/** The sentence when a job other than this window's own holds the gate, else null. */
export function gateBusyReason(): string | null {
  watchGate()
  const s = useGateStatus.getState()
  if (!s.heldBy || s.heldBy === s.own || ownHolders.has(s.heldBy)) return null
  return s.reason ?? 'LLM Suite is already writing another job on the computer.'
}

interface Held {
  holder: string
  token: string
  count: number
}

const held = new Map<LockKind, Held>()
/**
 * A take in flight per kind: a second hold of the same kind waits for it and shares its token. `waiters` counts the
 * callers still waiting; when the last of them is stopped, `stop` ends the take's wait for a load.
 */
interface Taking {
  promise: Promise<Held>
  waiters: number
  stop: AbortController
  /** Every waiter was stopped: the entry left `taking`, and a gate its take still gets is handed straight back. */
  detached: boolean
}
const taking = new Map<LockKind, Taking>()
/**
 * A detached take per kind that has not settled yet. A new take of that kind starts after it, so the gate it may still
 * get is given back (gate:release sent) before the new one asks.
 */
const detachedTakes = new Map<LockKind, Promise<unknown>>()

/** The token of the hold of `kind` this window has now, if any. */
export function heldToken(kind: LockKind): string | undefined {
  return held.get(kind)?.token
}

/** True when a model id names an OpenRouter model: nothing on this PC or a rental is used, so no gate is taken. */
export const isCloudModel = (modelId: string | null | undefined): boolean => !!modelId && isCloudModelId(modelId)

/** main's sentence while a model load from the window holds the gate (src/main/modelGate.ts, 'load:'). */
const LOADING = 'LLM Suite is loading a model on the computer.'
/** main's sentence while the dataset judge holds the gate. It gives it back after every output, so a job waits for that. */
const JUDGING = 'LLM Suite is already writing suggestions for a dataset on the computer.'
/** How long a job waits for such a load before it gives up and says so. */
const LOAD_WAIT_MS = 30 * 60 * 1000

/** Resolves when gate:changed says the holder changed, or after `ms` (an event that went missing does not hang the job). */
const nextGateChange = (ms: number, stop?: AbortSignal): Promise<void> =>
  new Promise((resolve) => {
    const from = useGateStatus.getState().heldBy
    let done = false
    const finish = (): void => {
      if (done) return
      done = true
      unsub()
      clearTimeout(timer)
      stop?.removeEventListener('abort', finish)
      resolve()
    }
    const unsub = useGateStatus.subscribe((st) => {
      if (st.heldBy !== from) finish()
    })
    const timer = setTimeout(finish, ms)
    stop?.addEventListener('abort', finish)
  })

/** Asks main for the gate (waiting while a load or the dataset judge holds it); the holder and token, not yet recorded as `held`. */
const takeGate = async (kind: LockKind, stop: AbortSignal, after?: Promise<unknown>): Promise<Held> => {
  if (after) await after.catch(() => undefined)
  if (stop.aborted) throw new ModelLockCancelled()
  const holder = `${kind}:${uid()}`
  ownHolders.add(holder)
  let answer: unknown
  try {
    // A load the user started (the picker, the reload bar) holds the gate until it has ended: a job waits for it, as a
    // chat used to wait for a load in progress, instead of being refused. The dataset judge gives the gate back after the
    // output it is reading. Any other holder refuses at once.
    const until = Date.now() + LOAD_WAIT_MS
    for (;;) {
      answer = await invoke('gate:take', holder)
      const refused = (answer as { refused?: unknown } | null | undefined)?.refused
      if ((refused !== LOADING && refused !== JUDGING) || Date.now() > until) break
      await nextGateChange(1000, stop)
      // Everyone waiting was stopped: no further take.
      if (stop.aborted) throw new ModelLockCancelled()
    }
  } catch (e) {
    ownHolders.delete(holder)
    if (e instanceof ModelLockCancelled) throw e
    throw new ModelLockRefused(errorMessage(e))
  }
  const token = (answer as { token?: unknown } | null | undefined)?.token
  if (typeof token !== 'string' || !token) {
    ownHolders.delete(holder)
    const refused = (answer as { refused?: unknown } | null | undefined)?.refused
    throw new ModelLockRefused(typeof refused === 'string' && refused ? refused : 'LLM Suite could not reserve the model. Try again.')
  }
  return { holder, token, count: 0 }
}

/** Records a granted take as the window's hold of `kind`. */
const recordHeld = (kind: LockKind, h: Held): Held => {
  held.set(kind, h)
  // Shown at once: gate:changed can arrive after this window's next click.
  useGateStatus.setState({ heldBy: h.holder, reason: null, own: h.holder })
  return h
}

/** Gives back a gate a detached take got: never recorded as `held`, so nothing newer is touched. */
const giveBack = (h: Held): void => {
  ownHolders.delete(h.holder)
  useGateStatus.setState((s) => (s.heldBy === h.holder ? { heldBy: null, reason: null, own: s.own === h.holder ? null : s.own } : s))
  void invoke('gate:release', h.token).catch(() => undefined)
}

/** Gives the gate back for `h` (when it is still the hold of `kind`). */
const dropHeld = (kind: LockKind, h: Held): void => {
  if (held.get(kind) !== h) return
  held.delete(kind)
  ownHolders.delete(h.holder)
  useGateStatus.setState((s) => (s.own === h.holder ? { heldBy: s.heldBy === h.holder ? null : s.heldBy, reason: s.heldBy === h.holder ? null : s.reason, own: null } : s))
  void invoke('gate:release', h.token).catch(() => undefined)
}

const releaser = (kind: LockKind, h: Held): (() => void) => {
  let done = false
  return () => {
    if (done) return
    done = true
    h.count--
    if (h.count > 0) return
    dropHeld(kind, h)
  }
}

/** Waits for the take `t` as one of its waiters; `signal` stops this caller's wait (ModelLockCancelled). */
const waitForTake = (kind: LockKind, t: Taking, signal?: AbortSignal): Promise<Held> => {
  t.waiters++
  if (!signal) return t.promise
  return new Promise<Held>((resolve, reject) => {
    let settled = false
    const onAbort = (): void => {
      if (settled) return
      settled = true
      reject(new ModelLockCancelled())
      if (--t.waiters > 0) return
      // The last one waiting left: the take leaves `taking` at once (a new job starts its own), its wait for a load
      // stops, and a gate it still gets is handed back (see acquireModelLock). One it already got, before this stop was
      // seen, goes back too unless someone has taken a share of it meanwhile.
      t.detached = true
      if (taking.get(kind) === t) taking.delete(kind)
      t.stop.abort()
      const ended = t.promise.catch(() => undefined)
      detachedTakes.set(kind, ended)
      void ended.then(() => {
        if (detachedTakes.get(kind) === ended) detachedTakes.delete(kind)
      })
      t.promise.then(
        (h) => {
          if (h.count === 0) dropHeld(kind, h)
        },
        () => undefined
      )
    }
    signal.addEventListener('abort', onAbort, { once: true })
    t.promise.then(
      (h) => {
        signal.removeEventListener('abort', onAbort)
        if (settled) return
        settled = true
        resolve(h)
      },
      (e: unknown) => {
        signal.removeEventListener('abort', onAbort)
        if (settled) return
        settled = true
        reject(e)
      }
    )
  })
}

/**
 * Holds the gate for a job of `kind` until `release` is called. `local: false` (the job's model is at OpenRouter): no gate
 * is taken, unless the window already holds one of this kind, which is shared. Rejects with ModelLockRefused (the
 * sentence) when another job holds the model. `signal`: stopping it while the job waits for a model load that holds the
 * gate ends the wait with ModelLockCancelled, and nothing is taken.
 */
export async function acquireModelLock(kind: LockKind, opts: { local?: boolean; signal?: AbortSignal } = {}): Promise<ModelLockHold> {
  watchGate()
  let h = held.get(kind)
  if (!h && opts.local === false) return { token: undefined, release: () => undefined }
  if (!h) {
    if (opts.signal?.aborted) throw new ModelLockCancelled()
    let t = taking.get(kind)
    if (!t) {
      const stop = new AbortController()
      const entry: Taking = { promise: Promise.resolve() as unknown as Promise<Held>, waiters: 0, stop, detached: false }
      entry.promise = takeGate(kind, stop.signal, detachedTakes.get(kind))
        .then((got) => {
          if (!entry.detached) return recordHeld(kind, got)
          // Nobody waits for it any more: hand the gate straight back.
          giveBack(got)
          throw new ModelLockCancelled()
        })
        .finally(() => {
          if (taking.get(kind) === entry) taking.delete(kind)
        })
      // Read by waiters; a take nobody waits for any more must not report an unhandled rejection.
      entry.promise.catch(() => undefined)
      taking.set(kind, entry)
      t = entry
    }
    h = await waitForTake(kind, t, opts.signal)
  }
  h.count++
  return { token: h.token, release: releaser(kind, h) }
}

/**
 * Runs `fn` while holding the gate for a job of `kind` and gives it back however `fn` ends (result, throw, stop). A call
 * inside a job of the same kind that holds the gate reuses its token. Rejects with ModelLockRefused (and runs nothing)
 * when another job holds the model. `local: false`: the job's model is at OpenRouter, so no gate is needed.
 */
export async function withModelLock<T>(
  kind: LockKind,
  fn: (token: string | undefined) => Promise<T>,
  opts: { local?: boolean; signal?: AbortSignal } = {}
): Promise<T> {
  const hold = await acquireModelLock(kind, opts)
  try {
    return await fn(hold.token)
  } finally {
    hold.release()
  }
}
