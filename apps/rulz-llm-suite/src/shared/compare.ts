// Side-by-side chat compare (docs/feature-plan-2026-12.md, feature 3): types and pure logic shared by the main-process
// store and the renderer. One prompt goes to two candidates (a model plus its own sampling, system prompt and adapter
// strengths); the replies show in two columns; votes feed an Elo scoreboard across sessions. Contract: change only with
// both sides.
import type { Conversation, ChatMessage, GenerationStats, LoadAdapter, SamplingParams } from './types'
import { cleanVerdict, type JudgeVerdict } from './judge'
import { applyEloVote, newEloStat, type BenchVote, type EloStat } from './writingBench'

export const COMPARE_FORMAT = 1

/** Which candidate: 'a' is the first one set up, 'b' the second. Not the column it is shown in (see CompareTurn.flip). */
export type CompareSlot = 'a' | 'b'
export const COMPARE_SLOTS: readonly CompareSlot[] = ['a', 'b']

export interface CompareCandidate {
  /** Shown in the columns and on the scoreboard, e.g. "Qwen3 8B, temp 0.2". */
  label: string
  modelId: string
  modelName: string
  sampling: SamplingParams
  /** May be empty. */
  systemPrompt: string
  /**
   * Adapter strengths for this candidate's requests. Exact: an adapter the model loaded but this list leaves out runs at
   * strength 0, so [] means "no adapter" (the plain model).
   */
  adapters: LoadAdapter[]
}

export type CompareReplyStatus = 'pending' | 'running' | 'done' | 'failed' | 'stopped'

export interface CompareReply {
  status: CompareReplyStatus
  text: string
  reasoning: string
  error: string | null
  finish: 'stop' | 'length' | null
  ms: number | null
  tokens: number | null
  /** Generation speed the server measured; null when not measured. */
  tokensPerSecond: number | null
}

export interface CompareTurn {
  id: string
  prompt: string
  createdAt: string
  a: CompareReply
  b: CompareReply
  /** Blind sessions shuffle the sides per turn: true shows candidate b in column A. Always false when the session is not blind. */
  flip: boolean
  /** The vote, in terms of the candidates (not the columns): 'a' = candidate a won. */
  vote: BenchVote | null
  votedAt: string | null
  /** The judge model's verdict, in candidate terms (0.76.0); kept apart from your vote. */
  judge?: JudgeVerdict | null
}

export interface CompareSession {
  format: 1
  id: string
  title: string
  createdAt: string
  updatedAt: string
  /** Names are hidden (columns A and B, shuffled each turn) until a turn is voted. */
  blind: boolean
  a: CompareCandidate
  b: CompareCandidate
  turns: CompareTurn[]
}

/** A session file that could not be read or validated is listed, never rewritten by the app. */
export type CompareEntry =
  | { ok: true; session: CompareSession }
  | { ok: false; id: string; file: string; problem: string }

export interface CompareIpcInvoke {
  'compare:list': () => CompareEntry[]
  /** Validates and writes sessions/<id>.json; returns the session as stored. */
  'compare:save': (session: CompareSession) => CompareSession
  /** Deletes sessions/<id>.json (also a damaged one). */
  'compare:delete': (id: string) => void
}

export const COMPARE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/

// ---------------------------------------------------------------------------------------------
// Building sessions and turns
// ---------------------------------------------------------------------------------------------

export function emptyReply(): CompareReply {
  return { status: 'pending', text: '', reasoning: '', error: null, finish: null, ms: null, tokens: null, tokensPerSecond: null }
}

/** A turn for `prompt`. Blind sessions shuffle which candidate is column A. */
export function newTurn(session: Pick<CompareSession, 'blind'>, prompt: string, now: string, id: string, rand: () => number): CompareTurn {
  return { id, prompt, createdAt: now, a: emptyReply(), b: emptyReply(), flip: session.blind && rand() < 0.5, vote: null, votedAt: null }
}

export function newSession(
  input: { title: string; blind: boolean; a: CompareCandidate; b: CompareCandidate },
  now: string,
  id: string
): CompareSession {
  const copy = structuredClone(input)
  return { format: 1, id, ...copy, createdAt: now, updatedAt: now, turns: [] }
}

/** The title of a new session: the first prompt, shortened. */
export function sessionTitle(prompt: string): string {
  const one = prompt.replace(/\s+/g, ' ').trim()
  return one.length > 60 ? `${one.slice(0, 57)}...` : one || 'Compare'
}

export const otherSlot = (s: CompareSlot): CompareSlot => (s === 'a' ? 'b' : 'a')

/** Which candidate is shown in column A, and which in column B, for a turn. */
export function columnsOf(turn: Pick<CompareTurn, 'flip'>): { A: CompareSlot; B: CompareSlot } {
  return turn.flip ? { A: 'b', B: 'a' } : { A: 'a', B: 'b' }
}

/** The vote as the columns read it ('a' = column A won), for a turn. */
export function voteAsColumn(turn: Pick<CompareTurn, 'flip' | 'vote'>): BenchVote | null {
  if (turn.vote === null || turn.vote === 'tie' || turn.vote === 'skip') return turn.vote
  return turn.flip ? (turn.vote === 'a' ? 'b' : 'a') : turn.vote
}

/** A vote given for a column, as the candidates read it. */
export function voteFromColumn(turn: Pick<CompareTurn, 'flip'>, vote: BenchVote): BenchVote {
  if (vote === 'tie' || vote === 'skip') return vote
  return turn.flip ? (vote === 'a' ? 'b' : 'a') : vote
}

/** True when the candidates' names may be shown for this turn: not a blind session, or the turn is voted (a skip counts). */
export const turnRevealed = (session: Pick<CompareSession, 'blind'>, turn: Pick<CompareTurn, 'vote'>): boolean => !session.blind || turn.vote !== null

/** True when no turn of the session still hides which candidate wrote what: not blind, or every turn voted (a skip counts). */
export const allRevealed = (session: Pick<CompareSession, 'blind' | 'turns'>): boolean => session.turns.every((t) => turnRevealed(session, t))

/** What a blind turn shows in place of a failure text that may name a model or a label. */
export const HIDDEN_ERROR = 'This side failed. The reason is shown once you have voted.'

/** The error line to show under a column: the reply's own text once the turn is revealed, else a sentence without names. */
export function shownError(session: Pick<CompareSession, 'blind'>, turn: Pick<CompareTurn, 'vote'>, reply: Pick<CompareReply, 'error'>): string | null {
  if (!reply.error) return null
  return turnRevealed(session, turn) ? reply.error : HIDDEN_ERROR
}

/** Most adapters one model can load (the same number as MAX_ADAPTERS in main/settings/schema.ts, which a test keeps equal). */
export const MAX_LOAD_ADAPTERS = 16

/**
 * A sentence when the candidates' adapters cannot be loaded: one candidate alone needs more than the cap, or two candidates
 * on one model need more than the cap together (the model is loaded once with both lists). Null when they fit. Checked at setup.
 */
export function adapterCapProblem(a: CompareCandidate, b: CompareCandidate): string | null {
  const need = (c: CompareCandidate): string[] => c.adapters.filter((x) => x.scale !== 0).map((x) => x.id)
  for (const c of [a, b]) {
    const n = new Set(need(c)).size
    if (n > MAX_LOAD_ADAPTERS) return `${c.label} uses ${n} adapters; a model can load at most ${MAX_LOAD_ADAPTERS}. Use fewer.`
  }
  if (a.modelId === b.modelId) {
    const n = new Set([...need(a), ...need(b)]).size
    if (n > MAX_LOAD_ADAPTERS) return `These two candidates use ${n} adapters together; a model can load at most ${MAX_LOAD_ADAPTERS}. Use fewer.`
  }
  return null
}

const iso = (ms: number): string => new Date(ms).toISOString()

/**
 * The session with one vote recorded (`vote` is in candidate terms, see voteFromColumn). A turn is voted once: a second
 * vote, an unknown turn, or a turn whose replies are not both finished changes nothing.
 */
export function applyCompareVote(session: CompareSession, turnId: string, vote: BenchVote, nowMs: number): CompareSession {
  const turn = session.turns.find((t) => t.id === turnId)
  if (!turn || turn.vote !== null) return session
  const settled = (r: CompareReply): boolean => r.status !== 'pending' && r.status !== 'running'
  if (!settled(turn.a) || !settled(turn.b)) return session
  // Votes count in votedAt order across sessions, so each is later than every earlier one of this session.
  const last = session.turns.reduce((m, t) => (t.votedAt ? Math.max(m, Date.parse(t.votedAt) || 0) : m), 0)
  const at = iso(Math.max(nowMs, last + 1))
  return { ...session, updatedAt: at, turns: session.turns.map((t) => (t.id === turnId ? { ...t, vote, votedAt: at } : t)) }
}

// ---------------------------------------------------------------------------------------------
// What each side sees, and "Continue with A/B"
// ---------------------------------------------------------------------------------------------

/** Turns where this candidate wrote something (a stopped reply keeps its text). A turn it failed on without text is left out of its history. */
export function turnsWithReply(session: CompareSession, slot: CompareSlot, before?: string): CompareTurn[] {
  const out: CompareTurn[] = []
  for (const t of session.turns) {
    if (t.id === before) break
    if (t[slot].text.trim()) out.push(t)
  }
  return out
}

/** The messages for candidate `slot`'s next request: its system prompt, its own history, then `prompt`. Each side keeps its own history. */
export function sideMessages(session: CompareSession, slot: CompareSlot, turnId: string): { role: 'system' | 'user' | 'assistant'; content: string }[] {
  const c = session[slot]
  const messages: { role: 'system' | 'user' | 'assistant'; content: string }[] = []
  if (c.systemPrompt.trim()) messages.push({ role: 'system', content: c.systemPrompt })
  for (const t of turnsWithReply(session, slot, turnId)) {
    messages.push({ role: 'user', content: t.prompt }, { role: 'assistant', content: t[slot].text })
  }
  const turn = session.turns.find((t) => t.id === turnId)
  if (turn) messages.push({ role: 'user', content: turn.prompt })
  return messages
}

/** Stats a chat message keeps from a compare reply. */
function statsOf(r: CompareReply, modelName: string): GenerationStats {
  return {
    modelName,
    ...(r.tokensPerSecond !== null ? { tokensPerSecond: r.tokensPerSecond } : {}),
    ...(r.tokens !== null ? { predictedTokens: r.tokens } : {}),
    ...(r.ms !== null ? { totalMs: r.ms } : {}),
    ...(r.finish ? { stopReason: r.finish } : {})
  }
}

/**
 * "Continue with A/B": the side's model and settings as a normal chat, with the shared prompts and that side's replies as its
 * history. A turn this side wrote nothing for is left out. `ids` gives the message ids (the chat's own id is `id`).
 */
export function sideToConversation(session: CompareSession, slot: CompareSlot, id: string, nowMs: number, ids: () => string): Conversation {
  const c = session[slot]
  const messages: ChatMessage[] = []
  let at = Date.parse(session.createdAt) || nowMs
  for (const t of turnsWithReply(session, slot)) {
    const r = t[slot]
    messages.push({ id: ids(), role: 'user', content: t.prompt, createdAt: at++ })
    messages.push({
      id: ids(),
      role: 'assistant',
      content: r.text,
      ...(r.reasoning ? { reasoning: r.reasoning } : {}),
      stats: statsOf(r, c.modelName),
      ...(r.status === 'stopped' ? { interrupted: true } : {}),
      createdAt: at++
    })
  }
  return {
    id,
    title: `${session.title} (${c.label})`.slice(0, 120),
    folder: null,
    pinned: false,
    createdAt: nowMs,
    updatedAt: nowMs,
    modelId: c.modelId,
    systemPrompt: c.systemPrompt,
    sampling: structuredClone(c.sampling),
    presetId: null,
    messages,
    // Exact strengths: [] switches every adapter the model loaded off, as the compare ran it.
    adapters: structuredClone(c.adapters)
  }
}

// ---------------------------------------------------------------------------------------------
// Scoreboard across sessions
// ---------------------------------------------------------------------------------------------

/** Stable text of a value with object keys sorted, so equal settings give equal text. */
function stable(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(stable).join(',')}]`
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>
    return `{${Object.keys(o).sort().filter((k) => o[k] !== undefined).map((k) => `${JSON.stringify(k)}:${stable(o[k])}`).join(',')}}`
  }
  return JSON.stringify(v) ?? 'null'
}

/**
 * What makes two candidates the same one on the scoreboard: the model, the sampling, the system prompt and the adapter
 * strengths (in any order). The label is only a name for it.
 */
export function candidateKey(c: CompareCandidate): string {
  // An adapter at strength 0 runs the same as one left out (the runner sends every loaded adapter, the unlisted at 0).
  const adapters = c.adapters.filter((a) => a.scale !== 0).sort((x, y) => (x.id < y.id ? -1 : x.id > y.id ? 1 : 0))
  return stable({ model: c.modelId, sampling: c.sampling, system: c.systemPrompt, adapters })
}

export interface CompareScore extends EloStat {
  key: string
  /** The label of the newest session this candidate was in. */
  label: string
  modelName: string
  /** Done replies with a generation speed; the speed is tokens / time over them. Null when none was measured. */
  tokensPerSecond: number | null
  sessions: number
}

/**
 * Elo ratings (writingBench's per-vote update) over the votes of every session, oldest vote first. A skip does not count; a
 * vote between two identical candidates does not count either.
 */
export function compareScores(sessions: CompareSession[], by: 'you' | 'judge' = 'you'): CompareScore[] {
  interface Acc { stat: EloStat; label: string; modelName: string; labelAt: string; tokens: number; seconds: number; sessionIds: Set<string> }
  const acc = new Map<string, Acc>()
  const of = (s: CompareSession, c: CompareCandidate): Acc => {
    const key = candidateKey(c)
    let a = acc.get(key)
    if (!a) acc.set(key, (a = { stat: newEloStat(), label: c.label, modelName: c.modelName, labelAt: s.updatedAt, tokens: 0, seconds: 0, sessionIds: new Set() }))
    else if (s.updatedAt > a.labelAt) { a.label = c.label; a.modelName = c.modelName; a.labelAt = s.updatedAt }
    a.sessionIds.add(s.id)
    return a
  }
  const votes: { at: string; s: CompareSession; t: CompareTurn; vote: 'a' | 'b' | 'tie' }[] = []
  for (const s of sessions) {
    // Speeds count for every candidate that ran, voted or not, but a blind turn counts for nothing (no speed, no row, no session)
    // until it is revealed: a named row's speed would tell which column was which.
    const shown = s.turns.filter((t) => turnRevealed(s, t))
    if (s.blind && shown.length === 0) continue
    for (const slot of COMPARE_SLOTS) {
      const a = of(s, s[slot])
      for (const t of shown) {
        const r = t[slot]
        if (r.status === 'done' && r.tokens && r.tokensPerSecond && r.tokensPerSecond > 0) { a.tokens += r.tokens; a.seconds += r.tokens / r.tokensPerSecond }
      }
    }
    for (const t of s.turns) {
      if (by === 'judge') {
        // A blind turn's verdict counts once you have voted on it, like its names.
        if (t.judge && turnRevealed(s, t)) votes.push({ at: t.judge.at, s, t, vote: t.judge.winner })
      } else if (t.vote && t.vote !== 'skip' && t.votedAt) votes.push({ at: t.votedAt, s, t, vote: t.vote })
    }
  }
  votes.sort((x, y) => x.at.localeCompare(y.at))
  for (const { s, vote } of votes) {
    if (candidateKey(s.a) === candidateKey(s.b)) continue
    applyEloVote(of(s, s.a).stat, of(s, s.b).stat, vote)
  }
  return [...acc.entries()]
    // A candidate that only ran, with no vote, is listed too (rating 1000, no votes).
    .map(([key, a]) => ({ key, label: a.label, modelName: a.modelName, ...a.stat, tokensPerSecond: a.seconds > 0 ? a.tokens / a.seconds : null, sessions: a.sessionIds.size }))
    .sort((x, y) => y.rating - x.rating || y.votes - x.votes || x.label.localeCompare(y.label))
}

// ---------------------------------------------------------------------------------------------
// Validation (the main store runs a session through this before it writes or lists it)
// ---------------------------------------------------------------------------------------------

const obj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const str = (v: unknown): v is string => typeof v === 'string'
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const REPLY_STATUSES = ['pending', 'running', 'done', 'failed', 'stopped']

function replyOf(v: unknown): CompareReply | null {
  if (!obj(v) || !str(v.status) || !REPLY_STATUSES.includes(v.status) || !str(v.text)) return null
  if (!(v.reasoning === undefined || str(v.reasoning)) || !(v.error === null || v.error === undefined || str(v.error))) return null
  if (!(v.finish === null || v.finish === undefined || v.finish === 'stop' || v.finish === 'length')) return null
  const speed = (x: unknown): boolean => x === undefined || x === null || (finite(x) && x >= 0)
  if (!speed(v.ms) || !speed(v.tokens) || !speed(v.tokensPerSecond)) return null
  // A reply the file says is still running was cut off (the app closed): it reads as stopped.
  const status = v.status === 'running' || v.status === 'pending' ? 'stopped' : (v.status as CompareReplyStatus)
  return {
    status,
    text: v.text,
    reasoning: (v.reasoning as string | undefined) ?? '',
    error: (v.error as string | null | undefined) ?? null,
    finish: (v.finish as 'stop' | 'length' | null | undefined) ?? null,
    ms: (v.ms as number | null | undefined) ?? null,
    tokens: (v.tokens as number | null | undefined) ?? null,
    tokensPerSecond: (v.tokensPerSecond as number | null | undefined) ?? null
  }
}

function candidateOf(v: unknown): CompareCandidate | null {
  if (!obj(v) || !str(v.label) || !str(v.modelId) || !v.modelId || !str(v.modelName) || !str(v.systemPrompt) || !obj(v.sampling)) return null
  if (!Array.isArray(v.adapters) || !v.adapters.every((a: unknown) => obj(a) && str(a.id) && finite(a.scale))) return null
  return v as unknown as CompareCandidate
}

/**
 * A session as stored: every field checked. The sampling is only checked to be an object here; the store fills in what an
 * older file lacks (settings/schema parseSampling). A turn left pending or running (the app closed) reads as stopped.
 */
export function cleanSession(raw: unknown): { ok: true; session: CompareSession } | { ok: false; problem: string } {
  const bad = (): { ok: false; problem: string } => ({ ok: false, problem: 'Invalid compare session.' })
  if (!obj(raw) || raw.format !== COMPARE_FORMAT || !str(raw.id) || !COMPARE_ID_RE.test(raw.id) || !str(raw.title) || !str(raw.createdAt) || !str(raw.updatedAt) || typeof raw.blind !== 'boolean' || !Array.isArray(raw.turns)) return bad()
  const a = candidateOf(raw.a), b = candidateOf(raw.b)
  if (!a || !b) return bad()
  const ids = new Set<string>()
  const turns: CompareTurn[] = []
  for (const t of raw.turns) {
    if (!obj(t) || !str(t.id) || !t.id || ids.has(t.id) || !str(t.prompt) || !str(t.createdAt) || typeof t.flip !== 'boolean') return bad()
    if (!(t.vote === null || (str(t.vote) && ['a', 'b', 'tie', 'skip'].includes(t.vote))) || !(t.votedAt === null || str(t.votedAt)) || (t.vote === null) !== (t.votedAt === null)) return bad()
    const ra = replyOf(t.a), rb = replyOf(t.b)
    if (!ra || !rb) return bad()
    ids.add(t.id)
    const judge = cleanVerdict(t.judge)
    turns.push({ id: t.id, prompt: t.prompt, createdAt: t.createdAt, a: ra, b: rb, flip: t.flip, vote: t.vote as BenchVote | null, votedAt: t.votedAt as string | null, ...(judge ? { judge } : {}) })
  }
  return { ok: true, session: { format: 1, id: raw.id, title: raw.title, createdAt: raw.createdAt, updatedAt: raw.updatedAt, blind: raw.blind, a, b, turns } }
}
