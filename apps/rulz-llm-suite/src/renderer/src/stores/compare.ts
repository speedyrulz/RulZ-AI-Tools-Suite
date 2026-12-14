// Side-by-side chat compare: the saved sessions (and damaged files), the open session and the turn being answered. The
// turn itself is lib/compareRunner.ts; this store gives it the model gate, the models, the chat stream and the saved files.
import { create } from 'zustand'
import { toast } from 'sonner'
import { adaptersLoaded, requestAdapters } from '../lib/wbenchRunner'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import {
  applyCompareVote,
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
import type { LoadAdapter, LoadConfig, StreamEvent } from '@shared/types'
import type { BenchVote } from '@shared/writingBench'
import { aiBusyReason } from '../lib/aiBusy'
import { errorMessage, invoke, on } from '../lib/api'
import { setCompareRunning } from '../lib/compareFlag'
import {
  runCompareTurn,
  type CompareReplyHandle,
  type CompareReplyInput,
  type CompareReplyResult,
  type CompareRunDeps,
  type PreparedSide
} from '../lib/compareRunner'
import { uid } from '../lib/format'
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
  /** Lines under a column while it waits ("waits for its model to load"); never saved. */
  notes: Partial<Record<CompareSlot, string>>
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
  send: (prompt: string) => Promise<void>
  stop: () => void
  remove: (id: string) => Promise<void>
  /** `vote` is what the columns read ('a' = column A won); it is saved as the candidate that won. */
  vote: (turnId: string, vote: BenchVote) => void
  /** Turns candidate `slot` of the open session into a normal chat and opens it. */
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

const ABORT_GRACE_MS = 5000
const FLUSH_MS = 90
const streams = new Map<string, (e: StreamEvent) => void>()
let subscribed = false

function ensureSubscribed(): void {
  if (subscribed) return
  subscribed = true
  on('chat:event', (e) => streams.get(e.requestId)?.(e))
}

/** Starts one compare reply as a chat request: the candidate's own sampling and adapter strengths, pinned to its instance. */
function startCompareReply(input: CompareReplyInput): CompareReplyHandle {
  ensureSubscribed()
  const requestId = uid()
  let finish: (r: CompareReplyResult) => void = () => undefined
  const done = new Promise<CompareReplyResult>((resolve) => (finish = resolve))
  let text = ''
  let reasoning = ''
  let ended = false
  let lastFlush = 0
  const end = (r: Omit<CompareReplyResult, 'text' | 'reasoning'>): void => {
    if (ended) return
    ended = true
    streams.delete(requestId)
    input.onText(text, reasoning)
    finish({ text, reasoning, ...r })
  }
  streams.set(requestId, (e) => {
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
      void invoke('chat:abort', requestId).catch(() => undefined)
      // The server normally ends the stream with a 'stopped' event; if none comes, do not wait for ever.
      setTimeout(() => end({ error: null, stopped: true, finish: null }), ABORT_GRACE_MS)
    }
  }
}

/** The model's own saved load settings, else the app default, else the built-in default. */
async function savedLoadConfig(modelId: string): Promise<LoadConfig> {
  const fallback = useApp.getState().settings?.defaultLoadConfig ?? DEFAULT_LOAD_CONFIG
  try {
    return (await invoke('models:getDefaults', modelId))?.config ?? fallback
  } catch {
    return fallback
  }
}

/** Adapters of two lists in one, the first list's strengths winning. */
export function mergeAdapters(first: LoadAdapter[], second: LoadAdapter[]): LoadAdapter[] {
  return [...first, ...second.filter((s) => !first.some((f) => f.id === s.id))]
}

// ---------------------------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------------------------

export const useCompare = create<CompareState>((set, get) => {
  let stopper: AbortController | null = null
  let saveFailed = false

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

  const save = async (session: CompareSession): Promise<void> => {
    try {
      await invoke('compare:save', session)
      saveFailed = false
    } catch (e) {
      if (!saveFailed) toast.error(`Could not save the compare: ${errorMessage(e)}`)
      saveFailed = true
    }
  }

  /**
   * Makes the candidate's model ready with the adapters its requests need (and, for two candidates on one model, the other
   * one's too, so the model is loaded once). Null (after a toast) when it cannot be used.
   */
  const prepare = (session: CompareSession) => async (c: CompareCandidate, token: string | undefined): Promise<PreparedSide | null> => {
    const models = useModels.getState()
    const other = c === session.a ? session.b : session.a
    const wanted = other.modelId === c.modelId ? mergeAdapters(c.adapters, other.adapters) : c.adapters
    let inst = readyInstance(c.modelId)
    if (!inst && !models.models.some((m) => m.id === c.modelId)) {
      toast.error(`${c.modelName} is no longer in your models folder.`)
      return null
    }
    if (!inst) {
      // A model that is not loaded loads once, with the adapters it needs; chat's own load path (no unload question).
      inst = wanted.length
        ? ((await models.load(c.modelId, { ...(await savedLoadConfig(c.modelId)), adapters: wanted }, token)) ?? undefined)
        : ((await models.ensure(c.modelId, 'chat', token)) ?? undefined)
    }
    if (!inst) return null
    if (!adaptersLoaded(inst.adapters, wanted)) {
      if (inst.host || inst.cloud) {
        toast.error(`${c.label}: ${c.modelName} is loaded on a rental or at OpenRouter without the adapters this candidate needs. Set it up there with them first.`)
        return null
      }
      const merged = mergeAdapters(inst.adapters.map((a) => ({ id: a.id, scale: a.scale })), wanted)
      inst = (await models.load(c.modelId, { ...inst.config, adapters: merged }, token)) ?? undefined
      if (!inst) return null
    }
    if (!adaptersLoaded(inst.adapters, wanted)) {
      toast.error(`${c.label}: an adapter could not be loaded (missing or moved), so its reply would not be its own.`)
      return null
    }
    return { adapters: requestAdapters(inst.adapters, c.adapters), instanceId: inst.instanceId }
  }

  /** Answers `turnId` of the session on both sides. The flag is set before the gate is asked for, so a second start finds it. */
  const runTurn = async (sessionId: string, turnId: string): Promise<void> => {
    const session = sessionOf(sessionId)
    if (!session) return
    const ctrl = new AbortController()
    stopper = ctrl
    set({ notes: {} })
    const allCloud = isCloudModel(session.a.modelId) && isCloudModel(session.b.modelId)
    const patch = (slot: CompareSlot, p: Partial<CompareReply>): void => {
      patchSession(sessionId, (s) => ({ ...s, turns: s.turns.map((t) => (t.id === turnId ? { ...t, [slot]: { ...t[slot], ...p } } : t)) }))
    }
    const current = sessionOf(sessionId) as CompareSession
    const deps: CompareRunDeps = {
      acquire: () => acquireModelLock('compare', { local: !allCloud, signal: ctrl.signal }),
      readyInstanceId: (c) => {
        const inst = readyInstance(c.modelId)
        const other = c === current.a ? current.b : current.a
        const wanted = other.modelId === c.modelId ? mergeAdapters(c.adapters, other.adapters) : c.adapters
        return inst && adaptersLoaded(inst.adapters, wanted) ? inst.instanceId : undefined
      },
      prepare: prepare(current),
      startReply: startCompareReply,
      patch,
      note: (slot, text) => set((s) => ({ notes: text === null ? Object.fromEntries(Object.entries(s.notes).filter(([k]) => k !== slot)) : { ...s.notes, [slot]: text } })),
      now: () => Date.now()
    }
    let result
    try {
      result = await runCompareTurn(deps, {
        a: current.a,
        b: current.b,
        messages: { a: sideMessages(current, 'a', turnId), b: sideMessages(current, 'b', turnId) },
        signal: ctrl.signal
      })
    } finally {
      if (stopper === ctrl) stopper = null
    }
    set({ running: false, notes: {} })
    setCompareRunning(false)
    if (result.refused) {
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
      return
    }
    const done = patchSession(sessionId, (s) => ({ ...s, updatedAt: new Date().toISOString() }))
    if (done) await save(done)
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
      set({ running: true })
      setCompareRunning(true)
      const now = new Date().toISOString()
      let session = newSession({ title: sessionTitle(text), blind: setup.blind, a: setup.a, b: setup.b }, now, uid())
      session = { ...session, turns: [newTurn(session, text, now, uid(), Math.random)] }
      set((s) => ({ entries: sortEntries([{ ok: true as const, session }, ...s.entries]), openId: session.id, board: false }))
      await runTurn(session.id, session.turns[0].id)
    },

    send: async (prompt) => {
      const text = prompt.trim()
      const id = get().openId
      const session = id ? sessionOf(id) : undefined
      if (!text || !session || !mayStart([session.a, session.b])) return
      set({ running: true })
      setCompareRunning(true)
      const now = new Date().toISOString()
      const turn = newTurn(session, text, now, uid(), Math.random)
      patchSession(session.id, (s) => ({ ...s, turns: [...s.turns, turn], updatedAt: now }))
      await runTurn(session.id, turn.id)
    },

    stop: () => stopper?.abort(),

    remove: async (id) => {
      if (get().running && get().openId === id) return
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
      if (!session) return
      let conv = sideToConversation(session, slot, uid(), Date.now(), uid)
      // A chat leaves out adapters at their defaults; the compare ran this side with exactly its strengths (the rest at 0), so a loaded model's other adapters are written out at 0.
      const loaded = readyInstance(conv.modelId)
      if (loaded) conv = { ...conv, adapters: requestAdapters(loaded.adapters, session[slot].adapters) ?? conv.adapters }
      try {
        const summary = await invoke('conversations:save', conv)
        useChat.setState((s) => ({ summaries: [summary, ...s.summaries.filter((x) => x.id !== summary.id)] }))
        // The chat loads the model when a message is sent (it follows the active model).
        useModels.getState().setActive(conv.modelId ?? useModels.getState().activeModelId ?? '')
        await useChat.getState().open(conv.id)
        set({ openId: null, active: false })
        toast(`Continuing with ${session[slot].label} in a new chat.`)
      } catch (e) {
        toast.error(`Could not start the chat: ${errorMessage(e)}`)
      }
    }
  }
})
