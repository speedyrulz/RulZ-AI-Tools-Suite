// Side-by-side chat compare: the saved sessions (and damaged files), the open session and the turn being answered. The
// turn itself is lib/compareRunner.ts; this store gives it the model gate, the models, the chat stream and the saved files.
import { create } from 'zustand'
import { isBasalt } from '@shared/basalt'
import type { JudgeVerdict } from '@shared/judge'
import { toast } from 'sonner'
import { adaptersReady, requestAdapters } from '../lib/wbenchRunner'
import {
  adapterCapProblem,
  allRevealed,
  MAX_LOAD_ADAPTERS,
  applyCompareVote,
  columnsOf,
  newSession,
  newTurn,
  sessionTitle,
  sideMessages,
  sideToConversation,
  voteFromColumn,
  type CompareCandidate,
  type CompareEntry,
  type CompareReply,
  type CompareSession,
  type CompareSlot
} from '@shared/compare'
import type { LoadAdapter, LoadedInstance } from '@shared/types'
import type { BenchVote } from '@shared/writingBench'
import { aiBusyReason } from '../lib/aiBusy'
import { errorMessage, invoke } from '../lib/api'
import { setCompareRunning } from '../lib/compareFlag'
import {
  runCompareTurn,
  type CompareReplyHandle,
  type CompareReplyInput,
  type CompareReplyResult,
  type CompareRunDeps,
  type PrepareFailure,
  type PreparedSide
} from '../lib/compareRunner'
import { followChat } from '../lib/chatStream'
import { uid } from '../lib/format'
import { savedLoadConfig } from '../lib/loadDefaults'
import { once } from '../lib/once'
import { acquireModelLock, isCloudModel } from '../lib/modelLock'
import { useApp } from './app'
import { useChat } from './chat'
import { readyInstance, useModels } from './models'

export interface CompareSetup {
  blind: boolean
  a: CompareCandidate
  b: CompareCandidate
}

interface CompareState {
  loaded: boolean
  /** Sessions newest first, then the damaged files. */
  entries: CompareEntry[]
  /** The session opened in the view (null = the list). */
  openId: string | null
  /** A turn is being answered (what aiBusy reads). */
  running: boolean
  /** The session that turn belongs to (null when none runs). It may differ from the open one: you can look at another session meanwhile. */
  runningId: string | null
  /** Lines under a column while it waits ("waits for its model to load"); never saved. */
  notes: Partial<Record<CompareSlot, string>>
  /** A new compare the model gate refused: its setup and first prompt come back in the form, with the refusal sentence. */
  refusedSetup: { setup: CompareSetup; prompt: string; message: string } | null
  /** A side is being turned into a chat; its model may take a while to load. */
  continuing: boolean
  dismissRefusal: () => void
  /** Stop was pressed while a model load was still running: the compare waits for it to end. */
  stoppingLoad: boolean
  /** The scoreboard view is up instead of the list / a session. */
  board: boolean
  /** Chat shows the compare view instead of the chat (kept while you visit another page). */
  active: boolean
  setActive: (on: boolean) => void
  init: () => Promise<void>
  open: (id: string | null) => void
  showBoard: (on: boolean) => void
  /** Starts a session with its first prompt. */
  create: (setup: CompareSetup, prompt: string) => Promise<void>
  /** Sends another prompt to both sides of the open session. */
  /** True when the turn ran; false when it was refused for any reason (the caller keeps the typed text). */
  send: (prompt: string) => Promise<boolean>
  stop: () => void
  /** Keeps the judge's verdict on a turn (saved shortly after, several verdicts in one write). */
  setJudge: (sessionId: string, turnId: string, verdict: JudgeVerdict) => void
  remove: (id: string) => Promise<void>
  /** `vote` is what the columns read ('a' = column A won); it is saved as the candidate that won. */
  vote: (turnId: string, vote: BenchVote) => void
  /** Turns candidate `slot` of the open session into a normal chat (its model loaded with exactly its adapters) and opens it. */
  continueWith: (slot: CompareSlot) => Promise<void>
}

/** Sessions newest first (by last change), damaged files after them. */
export function sortEntries(entries: CompareEntry[]): CompareEntry[] {
  const ok = entries.filter((e): e is Extract<CompareEntry, { ok: true }> => e.ok).sort((a, b) => b.session.updatedAt.localeCompare(a.session.updatedAt))
  return [...ok, ...entries.filter((e) => !e.ok)]
}

export const entryId = (e: CompareEntry): string => (e.ok ? e.session.id : e.id)

export const sessionsOf = (entries: CompareEntry[]): CompareSession[] => entries.filter((e): e is Extract<CompareEntry, { ok: true }> => e.ok).map((e) => e.session)

// ---------------------------------------------------------------------------------------------
// One reply through chat:start
// ---------------------------------------------------------------------------------------------

/** A stop is sent again this often until main says the request ended (the first one can arrive before main knows the request). */
const ABORT_RESEND_MS = 1000
const FLUSH_MS = 90

/** Starts one compare reply as a chat request: the candidate's own sampling and adapter strengths, pinned to its instance. */
function startCompareReply(input: CompareReplyInput, sessionId: string): CompareReplyHandle {
  const requestId = uid()
  let finish: (r: CompareReplyResult) => void = () => undefined
  const done = new Promise<CompareReplyResult>((resolve) => (finish = resolve))
  let text = ''
  let reasoning = ''
  let ended = false
  let lastFlush = 0
  let resend: ReturnType<typeof setInterval> | null = null
  const end = (r: Omit<CompareReplyResult, 'text' | 'reasoning'>): void => {
    if (ended) return
    ended = true
    if (resend) clearInterval(resend)
    unfollow()
    input.onText(text, reasoning)
    finish({ text, reasoning, ...r })
  }
  const unfollow = followChat(requestId, (e) => {
    if (e.type === 'delta') {
      if (e.content) text += e.content
      if (e.reasoning) reasoning += e.reasoning
      // The page repaints on every update: about eleven a second is plenty.
      const now = Date.now()
      if (now - lastFlush >= FLUSH_MS) {
        lastFlush = now
        input.onText(text, reasoning)
      }
    } else if (e.type === 'error') end({ error: e.error, stopped: false, finish: null, stats: e.stats })
    else if (e.type === 'done') {
      const reason = e.stats.stopReason
      if (reason === 'stopped') return end({ error: null, stopped: true, finish: null, stats: e.stats })
      end({ error: null, stopped: false, finish: reason === 'length' ? 'length' : 'stop', stats: e.stats })
    }
  })
  const settings = useApp.getState().settings
  invoke('chat:start', {
    requestId,
    modelId: input.modelId,
    instanceId: input.instanceId,
    resumeKey: `compare:${sessionId}`,
    messages: input.messages,
    sampling: input.sampling,
    adapters: input.adapters,
    overflow: settings?.contextOverflow ?? 'truncateMiddle',
    // The turn holds the model gate from its start to its end (runCompareTurn).
    gateToken: input.token
  }).catch((e) => end({ error: errorMessage(e), stopped: false, finish: null }))
  return {
    done,
    abort: () => {
      const send = (): void => void invoke('chat:abort', requestId).catch(() => undefined)
      send()
      // The reply ends only when main says so (its done or error event): the gate is not given back before, as in chat. The
      // stop is sent again meanwhile, in case the request had not reached main's list the first time.
      if (!resend && !ended) resend = setInterval(send, ABORT_RESEND_MS)
    }
  }
}

/** The adapters a candidate needs loaded: those it runs at a strength above 0 (one at 0 runs like one left out). */
export const adaptersNeeded = (c: CompareCandidate): LoadAdapter[] => c.adapters.filter((a) => a.scale !== 0)

/** The needed adapters the models folder no longer has (nothing is missing before the first scan). */
function missingAdapters(c: CompareCandidate): LoadAdapter[] {
  const m = useModels.getState()
  return m.scanned ? adaptersNeeded(c).filter((a) => !m.adapters.some((x) => x.id === a.id)) : []
}

/**
 * What the model of `c` is loaded with: its own adapters, and for two candidates on one model the other one's too (so the model
 * loads once). The other's missing adapters are left out: they fail that side only, not this one.
 */
export function adaptersToLoad(session: Pick<CompareSession, 'a' | 'b'>, c: CompareCandidate): LoadAdapter[] {
  const other = c === session.a ? session.b : session.a
  if (other.modelId !== c.modelId) return adaptersNeeded(c)
  const gone = new Set(missingAdapters(other).map((a) => a.id))
  return mergeAdapters(adaptersNeeded(c), adaptersNeeded(other).filter((a) => !gone.has(a.id)))
}

/** How long a stop waits for a cancelled load to be gone before it gives the gate back anyway (a load's own unload waits about as long). */
export const cancelWait = { ms: 15_000 }

/**
 * While `signal` is aborted, cancels the loads of `modelId` (as Cancel loading does), over and over until `finish`. A load call
 * that is still pending after a stop is NOT given up on (`wait`): the gate stays held until main answers it, as chat's stop does
 * during its own load; a load that then succeeds is unloaded at once (`unloadLoaded`). Only the cleanup after the load call
 * has settled is bounded by `cancelWait.ms`: `finish` waits until the unload calls have answered and no instance of the model
 * is still loading or stopping, but not longer than that.
 */
function cancelLoadOnAbort(signal: AbortSignal, modelId: string, token: string | undefined) {
  let timer: ReturnType<typeof setInterval> | null = null
  let pending = false
  const asked = new Map<string, Promise<unknown>>()
  const live = (): LoadedInstance[] => useModels.getState().instances.filter((i) => i.modelId === modelId && (i.status === 'loading' || i.status === 'stopping'))
  const cancel = (): void => {
    for (const i of live()) {
      if (i.status !== 'loading' || asked.has(i.instanceId)) continue
      const p = invoke('instances:unload', i.instanceId, token).catch(() => undefined).finally(() => asked.delete(i.instanceId))
      asked.set(i.instanceId, p)
    }
  }
  const start = (): void => {
    cancel()
    timer = setInterval(cancel, 500)
    if (pending) useCompare.setState({ stoppingLoad: true })
  }
  if (signal.aborted) start()
  else signal.addEventListener('abort', start, { once: true })
  const within = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, Math.max(0, ms)))
  return {
    wait: async <T>(p: Promise<T>): Promise<T> => {
      pending = true
      if (signal.aborted) useCompare.setState({ stoppingLoad: true })
      try {
        return await p
      } finally {
        pending = false
      }
    },
    /** A load that finished after the stop: its instance goes at once (the unload call is bounded). */
    unloadLoaded: async (instanceId: string): Promise<void> => {
      await Promise.race([invoke('instances:unload', instanceId, token).catch(() => undefined), within(cancelWait.ms)])
    },
    finish: async (): Promise<void> => {
      signal.removeEventListener('abort', start)
      try {
        if (!signal.aborted) return
        const deadline = Date.now() + cancelWait.ms
        for (;;) {
          cancel()
          // The unload calls race the deadline: one that never answers cannot hold the gate for ever.
          await Promise.race([Promise.all([...asked.values()]), within(deadline - Date.now())])
          if (!live().length || Date.now() >= deadline) return
          await within(50)
        }
      } finally {
        if (timer) clearInterval(timer)
      }
    }
  }
}

/**
 * The model of `c` ready with every adapter in `wanted` loaded: loaded when it is not, reloaded with them added when it lacks
 * some. The reload goes the way the model picker's does (it asks main to check): an instance something else is using is not
 * reloaded, and a reload that needs other models unloaded asks the user. `quiet`: a load failure is not toasted. A failure is a
 * sentence; null when the load was cancelled or failed (and was toasted unless quiet).
 */
export async function readyWith(c: CompareCandidate, wanted: LoadAdapter[], token?: string, signal?: AbortSignal, quiet = false): Promise<LoadedInstance | PrepareFailure | null> {
  // Main refuses a load that would replace an instance something else is using, whatever its other checks say.
  const callOpts = { quiet, refuseReloadInUse: true, signal }
  const models = useModels.getState()
  let inst = readyInstance(c.modelId)
  if (!inst && !models.models.some((m) => m.id === c.modelId)) return { failed: `${c.modelName} is no longer in your models folder.` }
  const watch = signal ? cancelLoadOnAbort(signal, c.modelId, token) : null
  // A load call still pending after a stop is waited for, not given up on; one that succeeds then is unloaded.
  const within = async <T>(p: Promise<T>): Promise<T> => (watch ? watch.wait(p) : p)
  try {
    if (!inst) {
      const got = await within(
        (async () => (wanted.length ? models.load(c.modelId, { ...(await savedLoadConfig(c.modelId)), adapters: wanted }, token, false, callOpts) : models.ensure(c.modelId, 'chat', token, callOpts)))()
      )
      if (got && signal?.aborted) {
        await watch?.unloadLoaded(got.instanceId)
        return null
      }
      inst = got ?? undefined
    }
    if (!inst) return null
    if (!adaptersReady(inst, wanted)) {
      if (inst.host || inst.cloud) return { failed: `${c.modelName} is loaded on a rental or at OpenRouter without the adapters this candidate needs. Set it up there with them first.` }
      // The instance's own adapters stay when they fit with the needed ones; else the reload carries exactly the needed set
      // (main would cut a longer list silently), and a needed set that is itself too long fails this side.
      let merged = isBasalt(inst) ? wanted : mergeAdapters(inst.adapters.map((a) => ({ id: a.id, scale: a.scale })), wanted)
      if (merged.length > MAX_LOAD_ADAPTERS) {
        if (wanted.length > MAX_LOAD_ADAPTERS) return { failed: `${c.label} needs ${wanted.length} adapters; a model can load at most ${MAX_LOAD_ADAPTERS}. Use fewer.` }
        merged = wanted
      }
      const got = await within(models.load(c.modelId, { ...inst.config, adapters: merged }, token, true, callOpts))
      if (got && signal?.aborted) {
        await watch?.unloadLoaded(got.instanceId)
        return null
      }
      inst = got ?? undefined
      if (!inst) return null
    }
  } finally {
    await watch?.finish()
  }
  if (!adaptersReady(inst, wanted)) return { failed: `An adapter of ${c.label} could not be loaded (missing or moved), so its reply would not be its own.` }
  return inst
}

export const BLIND_LOAD_FIRST =
  "A blind compare of two different models needs both loaded first. Load both models (with 'Unload the previous model when loading another' turned off in Settings if it is on), then try again."

/**
 * A blind compare of two DIFFERENT models runs no load at all: a load shows its model's name in the top bar, which would tell
 * which column that model wrote. So both models must already be loaded with the adapters each candidate needs. Null when the
 * session is not blind, uses one model (the top bar then shows the same name for both), or both are ready.
 */
export function blindLoadProblem(blind: boolean, a: CompareCandidate, b: CompareCandidate): string | null {
  if (!blind || a.modelId === b.modelId) return null
  return candidateReady(a) && candidateReady(b) ? null : BLIND_LOAD_FIRST
}

/** The candidate's model is loaded with every adapter it needs. */
function candidateReady(c: CompareCandidate): boolean {
  const inst = readyInstance(c.modelId)
  return !!inst && adaptersReady(inst, adaptersNeeded(c))
}

/** Adapters of two lists in one, the first list's strengths winning. */
export function mergeAdapters(first: LoadAdapter[], second: LoadAdapter[]): LoadAdapter[] {
  return [...first, ...second.filter((s) => !first.some((f) => f.id === s.id))]
}

// ---------------------------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------------------------

/** Judge verdicts that come close together are saved in one write. */
const JUDGE_SAVE_MS = 400
const judgeSaves = new Map<string, ReturnType<typeof setTimeout>>()

export const useCompare = create<CompareState>((set, get) => {
  let stopper: AbortController | null = null
  let saveFailed = false
  /** Why the newest refused turn was refused (nothing ran). */
  let lastRefused: string | null = null

  const sessionOf = (id: string): CompareSession | undefined => {
    const e = get().entries.find((x) => x.ok && x.session.id === id)
    return e?.ok ? e.session : undefined
  }

  /** Changes a session in the list (memory only); undefined if it was removed meanwhile. */
  const patchSession = (id: string, fn: (s: CompareSession) => CompareSession): CompareSession | undefined => {
    const cur = sessionOf(id)
    if (!cur) return undefined
    const next = fn(cur)
    set((s) => ({ entries: s.entries.map((e) => (e.ok && e.session.id === id ? { ok: true as const, session: next } : e)) }))
    return next
  }

  /** Sessions whose last save failed. A retry writes the session as it is in memory then (the newest), never an older copy. */
  const unsaved = new Set<string>()
  let retryTimer: ReturnType<typeof setTimeout> | null = null
  const scheduleRetry = (): void => {
    if (retryTimer) return
    retryTimer = setTimeout(() => {
      retryTimer = null
      for (const id of [...unsaved]) {
        const session = sessionOf(id)
        if (session) void save(session)
        else unsaved.delete(id)
      }
      if (unsaved.size === 0) saveFailed = false
    }, 5000)
  }

  const save = async (session: CompareSession): Promise<void> => {
    try {
      await invoke('compare:save', session)
      // Written as it is in memory now: nothing of it is waiting any more.
      if (sessionOf(session.id) === session) unsaved.delete(session.id)
      if (unsaved.size === 0) saveFailed = false
    } catch (e) {
      // Once per failure streak: the retries would repeat it every few seconds.
      if (!saveFailed) toast.error(`Could not save the compare: ${errorMessage(e)} It is tried again.`)
      saveFailed = true
      unsaved.add(session.id)
      scheduleRetry()
    }
  }

  /**
   * Makes one candidate's model ready with the adapters its requests need (and, for two candidates on one model, the other
   * one's too, so the model is loaded once). One candidate's own missing adapter fails that candidate only: the other side's
   * load leaves that adapter out.
   */
  const prepare = (session: CompareSession) => async (c: CompareCandidate, token: string | undefined, signal: AbortSignal): Promise<PreparedSide | PrepareFailure | null> => {
    // Checked before the gate; if a model went away since, this side fails rather than load during a blind turn.
    // Only this side's own model is checked here (the both-models check was made before the gate); if the other model went
    // away meanwhile, that side fails when its turn comes and this one still answers.
    if (session.blind && session.a.modelId !== session.b.modelId && !candidateReady(c)) return { failed: BLIND_LOAD_FIRST }
    const gone = missingAdapters(c)
    if (gone.length) return { failed: `${gone.length === 1 ? 'An adapter' : 'Adapters'} of ${c.label} (${gone.map((g) => g.id).join(', ')}) ${gone.length === 1 ? 'is' : 'are'} no longer in your models folder, so this side cannot answer as set up.` }
    // A blind turn's load failures are not toasted: the toast would name the model (the column shows a sentence without names).
    // A blind session loads every adapter at strength 0: the real strengths ride on each request, and a load default taken from
    // one candidate (or the order of the list, which follows who is prepared first) would show in Chat's adapter panel which candidate went first.
    const neutral = (l: LoadAdapter[]): LoadAdapter[] => (session.blind ? l.map((a) => ({ id: a.id, scale: 0 })).sort((x, y) => (x.id < y.id ? -1 : x.id > y.id ? 1 : 0)) : l)
    const own = adaptersNeeded(c)
    const union = adaptersToLoad(session, c)
    let r = await readyWith(c, neutral(union), token, signal, session.blind)
    // The union load failed (say the other candidate's adapter does not fit this model): this side goes on with only its own.
    if ((!r || 'failed' in r) && union.length > own.length && !signal.aborted) r = await readyWith(c, neutral(own), token, signal, session.blind)
    if (!r || 'failed' in r) return r
    return { adapters: requestAdapters(r.adapters, c.adapters), instanceId: r.instanceId }
  }

  /** Answers `turnId` of the session on both sides. The flag is set before the gate is asked for, so a second start finds it. */
  const runTurn = async (sessionId: string, turnId: string): Promise<boolean> => {
    const session = sessionOf(sessionId)
    if (!session) return false
    const ctrl = new AbortController()
    stopper = ctrl
    set({ notes: {} })
    const allCloud = isCloudModel(session.a.modelId) && isCloudModel(session.b.modelId)
    const apply = (slot: CompareSlot, p: Partial<CompareReply>): void => {
      patchSession(sessionId, (s) => ({ ...s, turns: s.turns.map((t) => (t.id === turnId ? { ...t, [slot]: { ...t[slot], ...p } } : t)) }))
    }
    // A blind turn shows nothing per column until both sides have finished: no streaming text, no per-column state, no notes
    // (a model's load or answer time would tell which column is which). Its changes are held and applied when the turn ends.
    const blind = sessionOf(sessionId)?.blind === true
    const held: Partial<Record<CompareSlot, Partial<CompareReply>>> = {}
    const patch = (slot: CompareSlot, p: Partial<CompareReply>): void => {
      if (blind) held[slot] = { ...held[slot], ...p }
      else apply(slot, p)
    }
    const current = sessionOf(sessionId) as CompareSession
    const deps: CompareRunDeps = {
      acquire: () => acquireModelLock('compare', { local: !allCloud, signal: ctrl.signal }),
      readyInstanceId: (c) => {
        const inst = readyInstance(c.modelId)
        return inst && adaptersReady(inst, adaptersToLoad(current, c)) ? inst.instanceId : undefined
      },
      prepare: prepare(current),
      startReply: (input) => startCompareReply(input, sessionId),
      patch,
      note: (slot, text) => blind || set((s) => ({ notes: text === null ? Object.fromEntries(Object.entries(s.notes).filter(([k]) => k !== slot)) : { ...s.notes, [slot]: text } })),
      now: () => Date.now()
    }
    let result
    try {
      result = await runCompareTurn(deps, {
        a: current.a,
        b: current.b,
        messages: { a: sideMessages(current, 'a', turnId), b: sideMessages(current, 'b', turnId) },
        signal: ctrl.signal,
        // A blind turn never runs the two sides at once: timing must say nothing.
        sequential: current.blind,
        // Column order, so a blind turn's order follows the flip.
        order: (() => {
          const t = current.turns.find((x) => x.id === turnId)
          const cols = t ? columnsOf(t) : { A: 'a' as const, B: 'b' as const }
          return [cols.A, cols.B] as [CompareSlot, CompareSlot]
        })(),
      })
    } finally {
      if (stopper === ctrl) stopper = null
    }
    for (const slot of ['a', 'b'] as const) if (held[slot]) apply(slot, held[slot] as Partial<CompareReply>)
    const finishRunning = (): void => {
      set({ running: false, runningId: null, stoppingLoad: false, notes: {} })
      setCompareRunning(false)
    }
    if (result.refused) {
      finishRunning()
      lastRefused = result.refused
      // Nothing ran: the turn is taken back, so the prompt can be sent again once the model is free.
      const refused = result.refused
      if (refused !== 'Stopped.') toast.error(`${refused} Wait for it to finish first.`)
      const after = patchSession(sessionId, (s) => ({ ...s, turns: s.turns.filter((t) => t.id !== turnId) }))
      if (after) {
        if (after.turns.length) void save(after)
        else {
          // The first turn of a session nothing was run for: the session is not kept.
          set((s) => ({ entries: s.entries.filter((e) => entryId(e) !== sessionId), openId: s.openId === sessionId ? null : s.openId }))
        }
      }
      return false
    }
    const done = patchSession(sessionId, (s) => ({ ...s, updatedAt: new Date().toISOString() }))
    // The turn counts as running (Send stays off) until the final save has answered.
    try {
      if (done) await save(done)
    } finally {
      finishRunning()
    }
    return true
  }

  /** The checks every start makes; true when it may go on. */
  const mayStart = (candidates: CompareCandidate[]): boolean => {
    if (get().running) return false
    const busy = aiBusyReason('compare', { cloud: candidates.every((c) => isCloudModel(c.modelId)) })
    if (busy) {
      toast.error(`${busy} Wait for it to finish first.`)
      return false
    }
    return true
  }

  return {
    loaded: false,
    entries: [],
    openId: null,
    running: false,
    continuing: false,
    runningId: null,
    stoppingLoad: false,
    refusedSetup: null,
    dismissRefusal: () => set({ refusedSetup: null }),
    notes: {},
    board: false,
    active: false,
    setActive: (active) => set({ active }),

    init: once(async () => {
      try {
        const list = await invoke('compare:list')
        set({ entries: sortEntries(list), loaded: true })
      } catch (e) {
        set({ loaded: true })
        toast.error(`Could not read the compare sessions: ${errorMessage(e)}`)
      }
    }),

    open: (openId) => set({ openId, board: false }),
    showBoard: (board) => set({ board }),

    create: async (setup, prompt) => {
      const text = prompt.trim()
      if (!text || !get().loaded || !mayStart([setup.a, setup.b])) return
      const capProblem = adapterCapProblem(setup.a, setup.b)
      if (capProblem) return void toast.error(capProblem)
      const blindProblem = blindLoadProblem(setup.blind, setup.a, setup.b)
      if (blindProblem) return void toast.error(blindProblem)
      setCompareRunning(true)
      set({ refusedSetup: null })
      lastRefused = null
      const now = new Date().toISOString()
      let session = newSession({ title: sessionTitle(text), blind: setup.blind, a: setup.a, b: setup.b }, now, uid())
      session = { ...session, turns: [newTurn(session, text, now, uid(), Math.random)] }
      set((s) => ({ running: true, runningId: session.id, entries: sortEntries([{ ok: true as const, session }, ...s.entries]), openId: session.id, board: false }))
      const ran = await runTurn(session.id, session.turns[0].id)
      // Nothing ran (the gate was taken, or the wait for it was stopped): no session is kept and the form comes back as it was.
      if (!ran && lastRefused) set({ refusedSetup: { setup, prompt, message: lastRefused === 'Stopped.' ? 'Stopped.' : `${lastRefused} Wait for it to finish first.` } })
    },

    send: async (prompt) => {
      const text = prompt.trim()
      const id = get().openId
      const session = id ? sessionOf(id) : undefined
      if (!text || !session || !mayStart([session.a, session.b])) return false
      const blindProblem = blindLoadProblem(session.blind, session.a, session.b)
      if (blindProblem) {
        toast.error(blindProblem)
        return false
      }
      set({ running: true, runningId: session.id })
      setCompareRunning(true)
      const now = new Date().toISOString()
      const turn = newTurn(session, text, now, uid(), Math.random)
      patchSession(session.id, (s) => ({ ...s, turns: [...s.turns, turn], updatedAt: now }))
      return runTurn(session.id, turn.id)
    },

    stop: () => stopper?.abort(),

    setJudge: (sessionId, turnId, verdict) => {
      const next = patchSession(sessionId, (s) => (s.turns.some((t) => t.id === turnId) ? { ...s, turns: s.turns.map((t) => (t.id === turnId ? { ...t, judge: verdict } : t)) } : s))
      if (!next || judgeSaves.has(sessionId)) return
      judgeSaves.set(
        sessionId,
        setTimeout(() => {
          judgeSaves.delete(sessionId)
          const cur = sessionOf(sessionId)
          if (cur) void save(cur)
        }, JUDGE_SAVE_MS)
      )
    },

    remove: async (id) => {
      // The session being answered stays until its turn has ended.
      if (get().runningId === id) return
      try {
        await invoke('compare:delete', id)
        set((s) => ({ entries: s.entries.filter((e) => entryId(e) !== id), openId: s.openId === id ? null : s.openId }))
      } catch (e) {
        toast.error(`Could not delete the compare: ${errorMessage(e)}`)
      }
    },

    vote: (turnId, vote) => {
      const id = get().openId
      const cur = id ? sessionOf(id) : undefined
      const turn = cur?.turns.find((t) => t.id === turnId)
      if (!id || !cur || !turn) return
      const changed = applyCompareVote(cur, turnId, voteFromColumn(turn, vote), Date.now())
      // A turn is voted once: a second vote (a double key press) changes and saves nothing.
      if (changed === cur) return
      const next = patchSession(id, () => changed)
      if (next) void save(next)
    },

    continueWith: async (slot) => {
      const id = get().openId
      const session = id ? sessionOf(id) : undefined
      if (!session || get().running || get().continuing || !allRevealed(session)) return
      const c = session[slot]
      let conv = sideToConversation(session, slot, uid(), Date.now(), uid)
      set({ continuing: true })
      try {
        // The chat must run this side exactly as the compare did. Chat leaves an adapter it does not name at the loaded default,
        // and an unloaded model loads with its own defaults, so the model is loaded now with exactly this side's adapters, and
        // the chat names every adapter the model has: this side's at their strengths, the rest at 0.
        const gone = missingAdapters(c)
        if (gone.length) return void toast.error(`${c.label}: ${gone.map((g) => g.id).join(', ')} is no longer in your models folder, so this side cannot be continued as set up.`)
        const r = await readyWith(c, adaptersNeeded(c))
        if (!r) return
        if ('failed' in r) return void toast.error(r.failed)
        conv = { ...conv, adapters: requestAdapters(r.adapters, c.adapters) ?? adaptersNeeded(c) }
        const summary = await invoke('conversations:save', conv)
        useChat.setState((s) => ({ summaries: [summary, ...s.summaries.filter((x) => x.id !== summary.id)] }))
        useModels.getState().setActive(conv.modelId ?? useModels.getState().activeModelId ?? '')
        await useChat.getState().open(conv.id)
        set({ openId: null, active: false })
        toast(`Continuing with ${c.label} in a new chat.`)
      } catch (e) {
        toast.error(`Could not start the chat: ${errorMessage(e)}`)
      } finally {
        set({ continuing: false })
      }
    }
  }
})
