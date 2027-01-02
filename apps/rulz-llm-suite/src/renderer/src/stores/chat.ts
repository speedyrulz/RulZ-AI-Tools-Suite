import { create } from 'zustand'
import { toast } from 'sonner'
import type {
  Attachment,
  ChatExportScope,
  ChatMessage,
  Conversation,
  FileToolScope,
  FolderProject,
  ReClone,
  ConversationSummary,
  Preset,
  ReOutcome,
  ReSession,
  SamplingParams,
  StreamEvent,
  TokenAlt,
  ToolCall,
  ToolResult,
  WireMessage
} from '@shared/types'
import { continuedReply, editedReply, promptOf, replacedRepliesOf, TOKEN_ALTS, withVersion } from '@shared/types'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { type AllModeDefaults, modePromptExtra, modeSampling, withPromptExtra } from '@shared/modes'
import { errorMessage, invoke, on } from '../lib/api'
import { uid } from '../lib/format'
import { type QueuedNote, takeQueued } from '../lib/interject'
import { editMessages, idsToDelete, removeMessages, restoreMessages } from '../lib/messages'
import { mergeTokenProbs, messageWithPick } from '../lib/tokenProbs'
import { type ChatDefaults, chatDefaultsFor, followChatDefaults, isFollowable, isUntouched, modesFor, projectDefaults } from '../lib/modes'
import { once } from '../lib/once'
import { COMPARE_BUSY, compareRunning } from '../lib/compareFlag'
import { WBENCH_BUSY, wbenchRunning } from '../lib/wbenchFlag'
import { acquireModelLock, isCloudModel, ModelLockCancelled, type ModelLockHold } from '../lib/modelLock'
import { buildWire } from '../lib/wire'
import { isBasalt } from '@shared/basalt'
import { isCloudModelId } from '@shared/cloud'
import { isRemoteModelId } from '@shared/remote'
import { useApp } from './app'
import { availableTools, chatRoomFor, effectiveToolMode, tokensOf, toolBudget, toolRequestFor } from './mcp'
import {
  CLONE_STARTER_TOOLS,
  cloneFirstMessage,
  clonePrompt,
  runsWithoutAsking,
  RE_MIN_CONTEXT,
  RE_SYSTEM_PROMPT,
  reFirstMessage,
  localRoots,
  reStarterTools,
  remoteRoots,
  shouldGradePractice,
  TRIAGE_TOOL,
  unquotePath,
  withTriage
} from '@shared/re'
import { withSkillsSection } from '@shared/skills'
import { modeDefaultsOf, readyInstance, useModels } from './models'
import { describedTools, META_TOOLS, resolveTool } from '@shared/tools'
import { runLoaderTool, useToolName } from '@shared/toolSession'
import { isStaleChatError } from '@shared/batch'
import { benchActive, useBench } from './bench'
import { useVoice } from './voice'

export const NEW_CHAT_TITLE = 'New Chat'

/** Last click wins when chats are opened one after another. */
let chatOpenSeq = 0

/**
 * Why a chat reply cannot start now because of a benchmark, or null. A writing benchmark and a side-by-side compare block every chat; a hardware
 * benchmark unloads the models on this PC, so it blocks all but an OpenRouter model (which uses nothing here).
 * The stores are read at call time only (stores/bench imports lib/aiBusy, which imports this file).
 */
export function chatBenchRefusal(modelId?: string | null): string | null {
  if (wbenchRunning()) return WBENCH_BUSY
  if (compareRunning()) return COMPARE_BUSY
  if (benchActive(useBench.getState()) && !(modelId && isCloudModelId(modelId))) return 'A hardware benchmark is running.'
  return null
}

interface Generation {
  requestId: string
  conversationId: string
  messageId: string
  promptProgress: number | null
  /** 'tools' while the model's tool calls are being approved and run. */
  phase?: 'generating' | 'tools'
}

/** Stops runaway loops where the model keeps calling tools without answering. */
const MAX_TOOL_ROUNDS = 12

export type ToolDecision = 'deny' | 'once' | 'always'

export interface ToolApproval {
  call: ToolCall
  /** The model runs on a rented instance: "always" then means in this chat, until the app closes. */
  remote: boolean
  resolve: (decision: ToolDecision) => void
}

/** Tools the user allowed for one chat with a model on a rented instance ("<chat id> <tool>"); never saved. */
const allowedInChat = new Set<string>()
/** The chat whose program the shared REA process has open; null = not known (nothing yet, an open failed, another open tool or a practice lane ran). */
let reaOpener: string | null = null

/** Share of the context window at which the user is offered a handoff. */
export const HANDOFF_THRESHOLD = 0.85

const HANDOFF_PROMPT = `This conversation is about to continue in a new chat with a fresh context window, and you will not see anything above this message there.

Write a detailed handoff message that will be sent as the first message of the new chat. Write it in the first person, as me (the user), so it can be sent exactly as written. Include:
- the overall goal and the context behind it;
- key facts, decisions, preferences and constraints we have established;
- important specifics verbatim where they matter (names, numbers, code, file names, wording);
- what has been done so far and the current state;
- open questions, and what I want to happen next.

Be thorough but do not pad. Output only the handoff message, with no preamble.`

export interface HandoffState {
  requestId: string
  /** Snapshot of the chat being handed off; the new chat copies its settings. */
  source: Conversation
  modelId: string
  text: string
  status: 'loading' | 'writing' | 'error'
  promptProgress: number | null
  error?: string
}

interface ChatState {
  loaded: boolean
  summaries: ConversationSummary[]
  folders: string[]
  /** The project settings of the folders that have any; a Map, so that any folder name is safe. */
  folderProjects: ReadonlyMap<string, FolderProject>
  /** False until the project settings were read; they are not changed before that. */
  projectsLoaded: boolean
  presets: Preset[]
  current: Conversation | null
  /** Conversation being generated into; can differ from `current` if the user switched chats. */
  genConversation: Conversation | null
  generation: Generation | null
  /** Model being loaded automatically before a send. */
  autoLoadingModelId: string | null
  tokenCount: number | null
  handoff: HandoffState | null
  /** Which handoff confirmation is open: from the button, or the automatic context warning. */
  handoffConfirm: 'manual' | 'auto' | null
  /** Tool call waiting for the user's approval. */
  toolApproval: ToolApproval | null
  /** Notes written while a reply streamed, sent one by one as replies end. */
  queued: QueuedNote[]
  /** Chats the practice pool is running now (the main process writes them; they are read-only here). */
  poolChats: string[]

  init: () => Promise<void>
  /** A new chat, or the empty one on screen when it is in the same place. In a folder it starts with the folder's project settings. */
  newChat: (folder?: string | null) => Promise<Conversation>
  open: (id: string) => Promise<void>
  mutateCurrent: (fn: (c: Conversation) => Conversation) => void
  send: (text: string, attachments: Attachment[]) => Promise<void>
  /** Stops the reply streaming in the current chat, keeps what it had, and sends the note right away. */
  sendNow: (text: string, attachments: Attachment[]) => void
  /** Queues a note to send once the current chat's reply ends. */
  queueNote: (text: string, attachments: Attachment[]) => void
  cancelQueued: (id: string) => void
  /** Sends a queued note now: interrupts the reply if one is streaming. */
  sendQueued: (id: string) => void
  regenerate: (messageId: string) => Promise<void>
  continueMessage: (messageId: string) => Promise<void>
  editMessage: (messageId: string, content: string, resend: boolean) => Promise<void>
  deleteMessage: (messageId: string) => void
  branchFrom: (messageId: string) => Promise<void>
  /** Opens a branch of the chat in which the reply picked `alt` at token `index`, and lets the model write on from there. */
  continueFromPick: (messageId: string, index: number, alt: TokenAlt) => Promise<void>
  /** Thumbs up or down on an assistant reply; the same rating again takes it back. */
  rateMessage: (messageId: string, rating: 'up' | 'down') => void
  /** Makes another version of the chat's last reply (ChatMessage.replacedReplies) the chat's reply; the one it replaces stays as a version. */
  restoreReply: (messageId: string, versionId: string) => void
  /** Exports a chat, a folder of chats or all chats as Markdown or JSON files into a folder the user picks. */
  exportChats: (scope: ChatExportScope, format: 'markdown' | 'json') => Promise<void>
  /** Exports rated, edited and regenerated replies as train.jsonl, pairs.jsonl and manifest.json into a new folder. */
  exportTraining: (scope: ChatExportScope) => Promise<void>
  stop: () => void
  rename: (id: string, title: string) => Promise<void>
  togglePin: (id: string) => Promise<void>
  /** Changes only the folder, except for an empty chat nobody has touched: it takes the settings of its new place. */
  moveToFolder: (id: string, folder: string | null) => Promise<void>
  /** Gives a chat the project settings of its folder. Its messages stay as they are. */
  applyProjectSettings: (id: string) => Promise<void>
  duplicate: (id: string) => Promise<void>
  remove: (id: string) => Promise<void>
  addFolder: (name: string) => Promise<void>
  removeFolder: (name: string) => Promise<void>
  /** Renames a folder and takes its chats and project settings along. False when nothing was changed. */
  renameFolder: (name: string, to: string) => Promise<boolean>
  /** Reads the project settings if that failed before; false (after a toast) when they cannot be read. */
  loadFolderProjects: () => Promise<boolean>
  /** Saves a folder's project settings (null = none) for new chats, and gives them to the open chat if it is empty and untouched. */
  saveFolderProject: (name: string, project: FolderProject | null) => Promise<boolean>
  savePreset: (name: string) => Promise<void>
  applyPreset: (id: string | null) => void
  deletePreset: (id: string) => Promise<void>
  refreshTokenCount: () => void
  setHandoffConfirm: (mode: 'manual' | 'auto' | null) => void
  dismissHandoffPrompt: () => void
  startHandoff: () => Promise<void>
  cancelHandoff: () => void
  /**
   * Starts a reverse-engineering session in a new chat and sends its first message. Returns the
   * chat's id, or null if nothing was started because another reply is still running.
   */
  startRe: (opts: StartReOptions) => Promise<string | null>
  setReOutcome: (id: string, outcome: ReOutcome, notes?: string) => Promise<void>
  setReCollect: (id: string, collect: boolean) => Promise<void>
}

/** Why a folder cannot be renamed to `name`, or null. */
export function folderNameProblem(name: string, folders: string[]): string | null {
  const n = name.trim()
  if (!n) return 'Give the folder a name.'
  return folders.includes(n) ? `There is already a folder named "${n}".` : null
}

/** Is the practice pool writing this chat? (A selector for the UI: `useChat((s) => isPoolChat(s, id))`.) */
export function isPoolChat(s: { poolChats: string[] }, id: string | null | undefined): boolean {
  return !!id && s.poolChats.includes(id)
}

export interface StartReOptions {
  target: string
  /** Rebuild part or all of the target as new code (a clone session). */
  clone?: ReClone
  /** First message; {target} is replaced by the target path. */
  goal: string
  collect: boolean
  /** Model to run it on; null = the loaded model. */
  modelId: string | null
  practice?: ReSession['practice']
  title?: string
  /** Offer skills. Absent: the setting for interactive sessions; practice tasks never unless this says so. */
  skills?: boolean
  /** Function triage (rank_functions). Absent: the setting for interactive sessions; practice tasks never unless this says so. */
  triage?: boolean
}

function makeTitle(text: string): string {
  const line = text.trim().split(/\r?\n/)[0].replace(/\s+/g, ' ')
  return line.length > 48 ? `${line.slice(0, 47)}…` : line || NEW_CHAT_TITLE
}

/** How many recent tool results to keep whole, or null to send every result in full. */
function keepFullToolResults(): number | null {
  const s = useApp.getState().settings
  return s?.compactToolResults ? s.keepFullToolResults : null
}

/** Tokens of the context the chat itself may take; see chatRoomOf. */
function roomFor(conv: Conversation, contextLength: number | null): number | undefined {
  return chatRoomFor(contextLength, conv.sampling.maxTokens, toolOpts(conv))
}

/** Converts chat history to the wire format, compacting old tool results as the settings say. */
export function toWire(
  messages: ChatMessage[],
  systemPrompt: string,
  vision: boolean,
  keepFull: number | null = keepFullToolResults(),
  keepReasoning = false,
  contextTokens?: number
): WireMessage[] {
  return buildWire(messages, systemPrompt, vision, keepFull, keepReasoning, contextTokens)
}

/**
 * A copy of the wire messages with every image's data blanked, for a token count: main only counts the image parts, so
 * the full data URLs need not cross the IPC. The parts stay, and the messages given are not changed.
 */
export function withoutImageData(wire: WireMessage[]): WireMessage[] {
  return wire.map((m) =>
    !Array.isArray(m.content) || !m.content.some((p) => p.type === 'image_url')
      ? m
      : { ...m, content: m.content.map((p) => (p.type === 'image_url' ? { ...p, image_url: { ...p.image_url, url: '' } } : p)) }
  )
}

/** Where a clone session's write/read file tools may work; undefined for other chats. */
export function fileScope(c: Conversation | null | undefined): FileToolScope | undefined {
  const clone = c?.re?.clone
  return clone?.outputDir ? { writeRoot: clone.outputDir, target: c!.re!.target } : undefined
}

/** Tool options for a chat: RE sessions use the RE budget, clone sessions get the file tools. */
function toolOpts(c: Conversation | null | undefined): { re: boolean; files?: FileToolScope; practice?: boolean; skills?: boolean; triage?: boolean } {
  const files = fileScope(c)
  return {
    re: !!c?.re,
    ...(files ? { files } : {}),
    ...(c?.re?.practice ? { practice: true } : {}),
    ...(c?.re?.skills ? { skills: true } : {}),
    ...(c?.re?.triage ? { triage: true } : {})
  }
}

/** A copy of an RE session's details for a new chat (branch, copy, handoff): it needs grading again. */
function reCopy(re: ReSession | undefined): ReSession | undefined {
  return re ? { ...re, outcome: 'unrated', autoGraded: undefined } : undefined
}

/** Last part of a path. */
function baseName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).at(-1) ?? path
}

/** Saves every chat whose save is still waiting; false when one could not be saved. */
export async function saveWaiting(): Promise<boolean> {
  return !(await Promise.all([...unsaved.values()].map((c) => persistNow(c)))).includes(false)
}

/** How long the window may take to save its chats when it closes: under the 3 s the main process waits for chat:flushDone. */
const FLUSH_BUDGET_MS = 2600

/** The window is closing: saves every waiting chat and the reply being written as far as it is. Resolves to the titles of those that could not be saved. */
export async function flushChats(): Promise<string[]> {
  flushPending()
  const { generation, genConversation } = useChat.getState()
  if (generation && genConversation) unsaved.set(genConversation.id, savableCopy(genConversation))
  const todo = [...unsaved.values()]
  const settled = new Set<string>()
  await Promise.race([
    // A refused stale copy is no longer waiting: nothing of it is lost by closing.
    Promise.all(todo.map(async (c) => ((await persistNow(c)) || !unsaved.has(c.id)) && settled.add(c.id))),
    new Promise((resolve) => setTimeout(resolve, FLUSH_BUDGET_MS))
  ])
  return todo.filter((c) => !settled.has(c.id)).map((c) => c.title)
}

/** Saves the chats of an export whose save is still waiting, so it reads what the window shows. */
async function flushUnsaved(scope: ChatExportScope): Promise<void> {
  const todo = [...unsaved.values()].filter((c) => (scope.type === 'chat' ? c.id === scope.id : scope.type === 'folder' ? c.folder === scope.folder : true))
  const saved = await Promise.all(todo.map((c) => persistNow(c)))
  const failed = todo.find((_, i) => !saved[i])
  if (failed) throw new Error(`The chat "${failed.title}" could not be saved, so the export was stopped. Try again once it saves.`)
}

// ---- Persistence (debounced per conversation) ----
const saveTimers = new Map<string, ReturnType<typeof setTimeout>>()
/** Chats deleted this session. A reply or tool call still finishing in one must not save it back. */
const deletedIds = new Set<string>()
/**
 * The newest copy of each chat whose save is waiting (debounced), still being written, or failed and tried again. Reading
 * the chat from disk meanwhile would show an older copy, and the next edit would save that over the newer one.
 */
const unsaved = new Map<string, Conversation>()
const SAVE_RETRY_MS = 5000
/** Chats whose last save failed: one message per streak of failures, not one per try. */
const failing = new Set<string>()

function upsertSummary(list: ConversationSummary[], s: ConversationSummary): ConversationSummary[] {
  return [s, ...list.filter((x) => x.id !== s.id)].sort((a, b) => b.updatedAt - a.updatedAt)
}

function cancelSave(id: string): void {
  const t = saveTimers.get(id)
  if (t) clearTimeout(t)
  saveTimers.delete(id)
}

/** Chats being re-read from disk after a refused save, so one stale copy makes one reload and no toast flood. */
const reloading = new Set<string>()

/** The window's copy of a chat was refused (a batch run wrote it meanwhile): show what is on disk instead. */
async function reloadStale(id: string): Promise<void> {
  if (reloading.has(id)) return
  reloading.add(id)
  try {
    // Never a copy that is still waiting to be saved: that is what was just refused.
    unsaved.delete(id)
    cancelSave(id)
    if (useChat.getState().current?.id !== id) return
    const fresh = await invoke('conversations:get', id).catch(() => null)
    if (fresh && useChat.getState().current?.id === id && !useChat.getState().generation) {
      liveEpoch++
      useChat.setState({ current: fresh, tokenCount: null })
    }
  } finally {
    reloading.delete(id)
  }
}

/** Saves the chat now. Resolves true when it is on disk (or was deleted meanwhile), false when the save failed or was refused as stale. */
async function persistNow(conv: Conversation): Promise<boolean> {
  cancelSave(conv.id)
  if (deletedIds.has(conv.id)) return true
  unsaved.set(conv.id, conv)
  // A newer copy may have been handed over meanwhile; that one is still on its way.
  const settled = (): void => {
    failing.delete(conv.id)
    if (unsaved.get(conv.id) === conv) unsaved.delete(conv.id)
  }
  try {
    const summary = await invoke('conversations:save', conv)
    settled()
    // Deleted while the save was in flight: keep it out of the list.
    if (deletedIds.has(conv.id)) return true
    useChat.setState((s) => ({ summaries: upsertSummary(s.summaries, summary) }))
    return true
  } catch (e) {
    // Main refuses saves of deleted chats; that's the intended outcome, not a failure to report.
    if (deletedIds.has(conv.id)) return true
    // A batch run owns the chat or wrote it after this copy was made: the run's copy wins, quietly.
    if (isStaleChatError(errorMessage(e))) {
      settled()
      void reloadStale(conv.id)
      return false
    }
    // The change stays in memory and is tried again, also after another chat was opened.
    if (unsaved.get(conv.id) === conv) {
      cancelSave(conv.id)
      saveTimers.set(conv.id, setTimeout(() => void persistNow(conv), SAVE_RETRY_MS))
    }
    if (!failing.has(conv.id)) toast.error(`Could not save chat (it is tried again): ${errorMessage(e)}`)
    failing.add(conv.id)
    return false
  }
}

function persistSoon(conv: Conversation): void {
  if (deletedIds.has(conv.id)) return
  cancelSave(conv.id)
  unsaved.set(conv.id, conv)
  saveTimers.set(conv.id, setTimeout(() => void persistNow(conv), 500))
}

// ---- Saves while a reply is written, so a crash or a power cut loses seconds of it and not all ----
const GEN_SAVE_MS = 2000
/** A save may take about a twentieth of the time: a chat with many pictures, or on a slow disk, is saved less often. */
const GEN_SAVE_SHARE = 20
const GEN_SAVE_MAX_MS = 60_000
let genSaveTimer: ReturnType<typeof setTimeout> | null = null
let genSaveCost = 0
/** How the turn under way began: its reply, what that was before (a continued one), and the replaced replies saved as pending until it has text. */
let genStart: { reply: ChatMessage; before: ChatMessage | null; waiting: Conversation['pendingReplaced'] } | null = null

/**
 * A chat as it can be saved while a reply is written in it; any other chat as it is. A reply without anything yet is left
 * out (or stays as it was before Continue), like in the save at the start of the turn. One with something is a stopped
 * reply for whoever reads the file after a crash, and its tools do not run any more.
 */
function savableCopy(conv: Conversation): Conversation {
  const { generation } = useChat.getState()
  if (!generation || !genStart || generation.conversationId !== conv.id || generation.messageId !== genStart.reply.id) return conv
  const { reply, before, waiting } = genStart
  const m = conv.messages.find((x) => x.id === reply.id)
  if (!m) return conv
  const withReply = (next: ChatMessage): Conversation => ({ ...conv, messages: conv.messages.map((x) => (x === m ? next : x)) })
  if (before) {
    if (m === reply) return withReply(before)
  } else if (!m.content && !m.reasoning && !m.toolCalls?.length) {
    return { ...conv, messages: conv.messages.filter((x) => x !== m), ...(waiting ? { pendingReplaced: waiting } : {}) }
  }
  if (generation.phase !== 'tools') return withReply({ ...m, stats: { ...m.stats, stopReason: 'stopped' } })
  return withReply({
    ...m,
    toolCalls: m.toolCalls?.map((c) => (c.status === 'pending' || c.status === 'running' ? { ...c, status: 'error', result: 'Not finished: the app was closed.' } : c))
  })
}

/**
 * Saves the chat being replied to after a while, always as it is at that moment. Text arrives all the time, so waiting
 * for a pause would never save; only one of these saves is on its way at a time.
 */
function saveGenSoon(): void {
  if (genSaveTimer) return
  const wait = Math.min(GEN_SAVE_MAX_MS, Math.max(GEN_SAVE_MS, genSaveCost * GEN_SAVE_SHARE))
  genSaveTimer = setTimeout(async () => {
    const { generation, genConversation: conv } = useChat.getState()
    if (generation && conv) {
      const start = performance.now()
      await persistNow(savableCopy(conv))
      genSaveCost = performance.now() - start
    }
    genSaveTimer = null
    const now = useChat.getState().genConversation
    if (now && now !== conv) saveGenSoon()
  }, wait)
}

/** The pool chat the main process streams to this window (re:watch); null = none. */
let watching: string | null = null

/** Counts the newer copies of the watched chat that reached the window (live updates, reloads); a reply to re:watch older than one is not shown. */
let liveEpoch = 0
/** The newest re:watch request; an answer to an earlier one is dropped. */
let watchSeq = 0

/** Whether a copy of a chat from main may replace what is on screen: it must not be older than it. */
export function isNewerOrSame(incoming: { poolRev?: number }, shown: { poolRev?: number } | null | undefined): boolean {
  return (incoming.poolRev ?? 0) >= (shown?.poolRev ?? 0)
}

/** Tells main which pool chat is on screen: it streams live updates of that one only. */
function syncWatch(): void {
  const { current, poolChats } = useChat.getState()
  const want = current && poolChats.includes(current.id) ? current.id : null
  if (want === watching) return
  watching = want
  const epoch = liveEpoch
  const seq = ++watchSeq
  void invoke('re:watch', want)
    .then((conv) => {
      // The chat as main has it now (the window's copy may be older than the run's last save), unless this
      // answer is stale: another chat is watched since, a live update or reload came first, or it is older.
      if (!want || !conv || watching !== want || seq !== watchSeq || epoch !== liveEpoch) return
      const shown = useChat.getState().current
      if (shown?.id === want && isNewerOrSame(conv, shown)) useChat.setState({ current: conv })
    })
    .catch(() => undefined)
}

/** A reply is streaming, running tools, or waiting for its model to load. */
export function isChatBusy(s: { generation: unknown; autoLoadingModelId: string | null }): boolean {
  return !!s.generation || !!s.autoLoadingModelId
}

/** A reply is being written (or runs tools) in the chat on screen. */
export function isWritingHere(s: Pick<ChatState, 'generation' | 'current'>): boolean {
  return !!s.generation && s.generation.conversationId === s.current?.id
}

// ---- Streaming deltas are batched: every update re-renders the message's Markdown, so ~11 per second ----
const FLUSH_MS = 90
/**
 * How long the last update took to draw. A long list or table is one block, drawn whole on each update, so near its end one
 * takes over 100 ms: the next then waits three times as long as that, which leaves most of the time to typing and clicks.
 */
let drawMs = 0
const flushDelay = (): number => Math.min(1000, Math.max(FLUSH_MS, drawMs * 3))
let pending = { content: '', reasoning: '' }
let flushQueued = false

function applyToGenMessage(fn: (m: ChatMessage) => ChatMessage): void {
  const { genConversation, generation, current } = useChat.getState()
  if (!genConversation || !generation) return
  const next: Conversation = {
    ...genConversation,
    messages: genConversation.messages.map((m) => (m.id === generation.messageId ? fn(m) : m))
  }
  useChat.setState({ genConversation: next, current: current?.id === next.id ? next : current })
}

function flushPending(): void {
  flushQueued = false
  if (!pending.content && !pending.reasoning) return
  const { content, reasoning } = pending
  pending = { content: '', reasoning: '' }
  const start = performance.now()
  applyToGenMessage((m) => ({
    ...m,
    content: m.content + content,
    reasoning: reasoning ? (m.reasoning ?? '') + reasoning : m.reasoning
  }))
  // React draws a store change in a microtask it queued just now, so this one runs after it.
  queueMicrotask(() => (drawMs = performance.now() - start))
}

let tokenTimer: ReturnType<typeof setTimeout> | null = null
let tokenSeq = 0

/** A "Send now" note waiting for its interrupted reply to finish stopping. */
let interject: { requestId: string; text: string; attachments: Attachment[] } | null = null

/** The reply Stop was pressed for: its last event may already be on the way, saying it ended by itself. */
let stopAsked: string | null = null

/**
 * The model gate held for the chat turn under way (lib/modelLock.ts, kind 'chat'): from the send to the turn's done,
 * error or stop, its tool rounds, tool approvals and an interjected note included. Null between turns.
 */
let turnHold: ModelLockHold | null = null
/** The same for a hand-off summary: from its start to its end (into the new chat's first turn, which shares it). */
let handoffHold: ModelLockHold | null = null

/**
 * Steps of a live turn that run between two of its requests (a finished tool round going on to the next request, an
 * interjected note), counted while they run. The safety net at the end of this file never ends the turn while one is
 * under way, even if a step awaits something while no reply or model load shows in the store.
 */
let turnSteps = 0

/** Stops a turn's wait for the model gate (a load from the picker holds it): Stop while it waits. */
let turnWait: AbortController | null = null

/** Runs one step of the turn (see turnSteps); when the last step ends, the safety net looks at the turn again. */
async function turnStep<T>(fn: () => Promise<T>): Promise<T> {
  turnSteps++
  try {
    return await fn()
  } finally {
    turnSteps--
    if (turnSteps === 0) checkTurnIdle()
  }
}

/** Ends the turn's hold on the model gate (nothing when no turn holds it). */
function endTurn(): void {
  const h = turnHold
  turnHold = null
  h?.release()
}

function endHandoffHold(): void {
  const h = handoffHold
  handoffHold = null
  h?.release()
}

/** Gives back one handoff's hold (a later handoff's hold stays). */
function dropHandoffHold(hold: ModelLockHold): void {
  if (handoffHold === hold) handoffHold = null
  hold.release()
}

/**
 * Handoffs cancelled while their request was writing, by request id: the window stopped showing them at once, but each
 * one's hold on the model gate is kept until main says that request has really ended (its done or error event). Each is
 * its own: a later handoff never lets one of them go.
 */
const abortedHandoffs = new Map<string, ModelLockHold>()

function markInterrupted(conv: Conversation, messageId: string): Conversation {
  return { ...conv, messages: conv.messages.map((m) => (m.id === messageId ? { ...m, interrupted: true, error: undefined } : m)) }
}

export const useChat = create<ChatState>((set, get) => {
  const handleHandoffEvent = (ho: HandoffState, e: StreamEvent): void => {
    switch (e.type) {
      case 'progress':
        set({ handoff: { ...ho, promptProgress: e.total ? e.processed / e.total : null } })
        break
      case 'delta':
        if (e.content) set({ handoff: { ...ho, text: ho.text + e.content, promptProgress: null } })
        break
      case 'error':
        endHandoffHold()
        set({ handoff: { ...ho, status: 'error', error: e.error } })
        break
      case 'done': {
        if (e.stats.stopReason === 'stopped') {
          endHandoffHold()
          return set({ handoff: null })
        }
        // Some models put their reasoning inline; keep only the final answer.
        const text = ho.text.replace(/^\s*<think>[\s\S]*?<\/think>/, '').trim()
        if (!text) {
          endHandoffHold()
          return set({ handoff: { ...ho, status: 'error', error: 'The model returned an empty handoff message.' } })
        }
        // This handoff's own hold: a new handoff started before finishHandoff settles keeps its own.
        const hold = handoffHold
        void finishHandoff(ho, text).finally(() => hold && dropHandoffHold(hold))
        break
      }
    }
  }

  /** Opens a new chat with the source chat's settings and sends the handoff message in it. */
  const finishHandoff = async (ho: HandoffState, text: string): Promise<void> => {
    chatOpenSeq++
    const src = ho.source
    const now = Date.now()
    const conv: Conversation = {
      id: uid(),
      title: `Handoff: ${src.title}`.slice(0, 60),
      folder: src.folder,
      pinned: false,
      createdAt: now,
      updatedAt: now,
      modelId: ho.modelId,
      systemPrompt: src.systemPrompt,
      sampling: src.sampling,
      adapters: src.adapters ?? null,
      presetId: src.presetId,
      activeTools: src.activeTools,
      ragFolders: src.ragFolders,
      re: reCopy(src.re),
      messages: []
    }
    await withConversation(src.id, (c) => ({ ...c, handoffPrompted: true }))
    set({ handoff: null, current: conv, tokenCount: null })
    toast.success('Handed off to a new chat')
    // At once, not after a save: the user may open another chat meanwhile, and the message would go there. Sending saves the chat.
    await get().send(text, [])
  }

  const handleEvent = (e: StreamEvent): void => {
    // Main keeps the model in use after a reply that asked for tools; a reply whose tools won't
    // run here lets it go at once.
    const releaseUnused = (): void => {
      if (e.type === 'done' && e.toolCalls?.length) void invoke('chat:releaseTurn', e.requestId)
    }
    const aborted = abortedHandoffs.get(e.requestId)
    if (aborted) {
      releaseUnused()
      if (e.type === 'done' || e.type === 'error') {
        // That cancelled handoff's request has ended in main: its hold goes now.
        abortedHandoffs.delete(e.requestId)
        dropHandoffHold(aborted)
      }
      return
    }
    const ho = get().handoff
    if (ho && e.requestId === ho.requestId) {
      releaseUnused()
      return handleHandoffEvent(ho, e)
    }
    const gen = get().generation
    if (!gen || e.requestId !== gen.requestId) return releaseUnused()
    // A note sent just as the reply ended goes out instead of the tool calls, like one sent during the tool phase.
    const noted = interject?.requestId === gen.requestId
    const stopped = stopAsked === gen.requestId
    if (noted) releaseUnused()
    if (e.type === 'done' && e.toolCalls?.length && e.stats.stopReason !== 'stopped' && !noted) {
      flushPending()
      const calls: ToolCall[] = e.toolCalls.map((c) => ({
        id: c.id,
        name: c.function.name,
        arguments: c.function.arguments,
        status: 'pending'
      }))
      applyToGenMessage((m) => ({ ...m, stats: e.stats, reasoningMs: e.reasoningMs ?? m.reasoningMs, toolCalls: calls }))
      set({ generation: { ...gen, phase: 'tools', promptProgress: null } })
      if (stopped) {
        // Stop was pressed just as the reply ended: its tools do not run.
        releaseUnused()
        return stopTurn()
      }
      void runTools(gen.requestId, calls)
      return
    }
    switch (e.type) {
      case 'progress':
        set({ generation: { ...gen, promptProgress: e.total ? e.processed / e.total : null } })
        break
      case 'delta':
        if (e.content) pending.content += e.content
        if (e.reasoning) pending.reasoning += e.reasoning
        if (gen.promptProgress !== null) set({ generation: { ...gen, promptProgress: null } })
        if (!flushQueued) {
          flushQueued = true
          setTimeout(flushPending, flushDelay())
        }
        break
      case 'done':
      case 'error': {
        flushPending()
        applyToGenMessage((m) => ({
          ...m,
          stats: e.stats,
          reasoningMs: e.type === 'done' ? (e.reasoningMs ?? m.reasoningMs) : m.reasoningMs,
          error: e.type === 'error' ? e.error : undefined,
          tokenProbs: mergeTokenProbs(m.content, m.tokenProbs, e.type === 'done' ? e.tokenProbs : undefined),
          // A reply that goes on after tools keeps the sources of its first round.
          ragSources: (e.type === 'done' ? e.ragSources : undefined) ?? m.ragSources,
          ragNote: (e.type === 'done' ? e.ragNote : undefined) ?? m.ragNote
        }))
        const conv = get().genConversation
        set({ generation: null, genConversation: null })
        // Voice (0.81.0): a finished reply is read aloud when that setting is on.
        if (e.type === 'done' && !e.toolCalls?.length && useApp.getState().settings?.voice?.autoRead) {
          const reply = conv?.messages.find((m) => m.id === gen.messageId)
          if (reply?.content.trim()) void useVoice.getState().speak(reply.id, reply.content)
        }
        const note = interject?.requestId === gen.requestId ? interject : null
        interject = null
        if (conv && note) {
          // The interjected note goes on in the same turn, with the same hold on the model.
          void turnStep(() => appendAndGenerate(markInterrupted(conv, gen.messageId), note.text, note.attachments))
          break
        }
        // The turn is over: the model is free for other jobs (a queued note below starts a new turn).
        endTurn()
        if (conv) void persistNow({ ...conv, updatedAt: Date.now() })
        get().refreshTokenCount()
        if (conv && e.type === 'done' && e.stats.stopReason !== 'stopped') {
          if (conv.re?.practice) void gradePractice(conv, gen.messageId)
          if (!stopped) sendNextQueued(conv.id)
        }
        break
      }
    }
  }

  const updateCall = (id: string, patch: Partial<ToolCall>): void =>
    applyToGenMessage((m) => ({ ...m, toolCalls: m.toolCalls?.map((c) => (c.id === id ? { ...c, ...patch } : c)) }))

  /** Keys (`requestId:callId`) of MCP tool calls in flight, so Stop can cancel them in main. */
  const runningToolCalls = new Set<string>()

  /** True while the tool phase started by `requestId` is still the active one (not stopped). */
  const inToolPhase = (requestId: string): boolean => {
    const g = get().generation
    return g?.requestId === requestId && g.phase === 'tools'
  }

  /** Updates the loaded-tools list of the conversation being generated into. */
  const setActiveTools = (fn: (active: string[]) => string[]): void => {
    const g = get().genConversation
    if (!g) return
    const next = { ...g, activeTools: fn(g.activeTools ?? []) }
    set({ genConversation: next, current: get().current?.id === next.id ? next : get().current })
  }

  /**
   * The tools the chat describes in its load results, when this chat describes loaded tools (every model but an OpenRouter
   * one, in on-demand mode); null otherwise, where loading puts the tool in the list at the start and may unload another.
   */
  const describedInChat = (): ReadonlySet<string> | null => {
    const gen = get().genConversation
    if (!gen || isCloudModelId(gen.modelId ?? '')) return null
    const mode = effectiveToolMode({ re: !!gen.re, files: fileScope(gen), practice: !!gen.re?.practice, skills: !!gen.re?.skills, triage: !!gen.re?.triage })
    return mode === 'dynamic' ? describedTools(gen.messages) : null
  }

  /** Marks a tool the model called as most recently used; one that was never loaded joins the list. Never unloads a listed tool for a described one. */
  const markToolUsed = (name: string): void => {
    const budget = toolBudget({ re: !!get().genConversation?.re })
    const described = describedInChat()
    setActiveTools((active) => useToolName(active, name, described, budget, tokensOf))
  }

  /** Runs one of the built-in loader tools; these change chat state only, so they need no approval. */
  const runMetaTool = (call: ToolCall): ToolResult => {
    const gen = get().genConversation
    const tools = availableTools({ clone: !!fileScope(gen), practice: !!gen?.re?.practice, skills: !!gen?.re?.skills, triage: !!gen?.re?.triage })
    const active = gen?.activeTools ?? []
    const described = describedInChat()
    const r = runLoaderTool(call, tools, active, toolBudget({ re: !!gen?.re }), tokensOf, described ? { described } : undefined)
    if (r.active !== active) setActiveTools(() => r.active)
    return r.result
  }

  /** Approves and runs each tool call, then continues the reply with the results. */
  const runTools = async (requestId: string, calls: ToolCall[]): Promise<void> => {
    try {
      await runToolRound(requestId, calls)
    } catch (e) {
      // A failure in the round must not leave the chat stuck in the tools phase, showing Stop.
      if (inToolPhase(requestId)) {
        const error = errorMessage(e)
        applyToGenMessage((m) => ({
          ...m,
          error,
          toolCalls: m.toolCalls?.map((c) =>
            c.status === 'pending' || c.status === 'running' ? { ...c, status: 'error', result: `Not run: ${error}` } : c
          )
        }))
        const conv = get().genConversation
        set({ generation: null, genConversation: null, toolApproval: null })
        endTurn()
        if (conv) void persistNow(conv)
      } else {
        toast.error(`The tool round failed: ${errorMessage(e)}`)
        endTurnIfIdle()
      }
    } finally {
      // By now the next round has started (and holds the model itself) or the turn has ended.
      void invoke('chat:releaseTurn', requestId)
    }
  }

  const runToolRound = async (requestId: string, calls: ToolCall[]): Promise<void> => {
    for (let call of calls) {
      if (!inToolPhase(requestId)) return endTurnIfIdle()
      if (META_TOOLS.has(call.name)) {
        const r = runMetaTool(call)
        updateCall(call.id, { status: r.isError ? 'error' : 'done', result: r.text })
        continue
      }
      // The model may call a tool by its bare name; map it to the real one.
      const scope = fileScope(get().genConversation)
      const genRe = get().genConversation?.re
      const target = resolveTool(availableTools({ clone: !!scope, practice: !!genRe?.practice, skills: !!genRe?.skills, triage: !!genRe?.triage }), call.name)
      if (!target) {
        updateCall(call.id, { status: 'error', result: `Tool "${call.name}" is not available or is switched off.` })
        continue
      }
      if (target.qualifiedName !== call.name) {
        call = { ...call, name: target.qualifiedName }
        updateCall(call.id, { name: call.name })
      }
      const isRe = !!get().genConversation?.re
      // Calling a tool keeps it loaded and marks it recently used.
      if (effectiveToolMode({ re: isRe, files: scope, practice: !!genRe?.practice, skills: !!genRe?.skills, triage: !!genRe?.triage }) === 'dynamic') markToolUsed(target.qualifiedName)
      const s = useApp.getState().settings
      const gen = get().genConversation
      // A model at OpenRouter gets the same fence as a rental: its text leaves this PC, so tools ask first and REA is private.
      const remote = isRemoteModelId(gen?.modelId ?? '') || isCloudModelId(gen?.modelId ?? '')
      const chatKey = `${gen?.id ?? ''} ${call.name}`
      // RE sessions make dozens of read-only analysis calls; those run without asking.
      let approved =
        (!s && !remote) ||
        (!!s && runsWithoutAsking(s, target, isRe, remote ? { args: call.arguments, roots: remoteRoots(gen?.re), rea: !!gen && reaOpener === gen.id ? 'opened' : 'other' } : undefined, remote ? undefined : { args: call.arguments, roots: localRoots(gen?.re) })) ||
        (remote && allowedInChat.has(chatKey))
      if (!approved) {
        const decision = await new Promise<ToolDecision>((resolve) => set({ toolApproval: { call, remote, resolve } }))
        set({ toolApproval: null })
        if (!inToolPhase(requestId)) return endTurnIfIdle()
        if (decision === 'always' && remote) allowedInChat.add(chatKey)
        else if (decision === 'always' && s) {
          await useApp.getState().updateSettings({ allowedTools: [...new Set([...s.allowedTools, call.name])] })
          // Stop may have been pressed while that saved; the tool must not run after it.
          if (!inToolPhase(requestId)) return endTurnIfIdle()
        }
        approved = decision !== 'deny'
      }
      if (!approved) {
        updateCall(call.id, { status: 'denied', result: 'The user declined to run this tool.' })
        continue
      }
      updateCall(call.id, { status: 'running' })
      const callKey = `${requestId}:${call.id}`
      runningToolCalls.add(callKey)
      const r = await invoke('mcp:callTool', call.name, call.arguments, callKey, scope)
        .catch((e) => ({ text: errorMessage(e), isError: true }))
        .finally(() => runningToolCalls.delete(callKey))
      if (target.server === 'rea' && target.name.startsWith('open_')) reaOpener = target.name === 'open_binary' && !r.isError ? (gen?.id ?? null) : null
      if (!inToolPhase(requestId)) return endTurnIfIdle()
      updateCall(call.id, { status: r.isError ? 'error' : 'done', result: r.text })
    }

    // From here to the next request is one step of the turn (turnStep): the safety net keeps the gate meanwhile.
    await turnStep(async () => {
      const conv = get().genConversation
      set({ generation: null, genConversation: null })
      if (!conv) return endTurn()

      let rounds = 0
      for (let i = conv.messages.length - 1; i >= 0 && conv.messages[i].role === 'assistant'; i--) {
        if (conv.messages[i].toolCalls?.length) rounds++
      }
      const reSettings = useApp.getState().settings?.re
      const maxRounds = conv.re ? ((conv.re.clone ? reSettings?.cloneMaxToolRounds : reSettings?.maxToolRounds) ?? 80) : MAX_TOOL_ROUNDS
      if (rounds >= maxRounds) {
        endTurn()
        void persistNow(conv)
        toast.warning(`Stopped after ${maxRounds} rounds of tool calls without a final answer.`)
        return
      }
      // startGeneration saves the chat with these results (on every path), so it is not saved here
      // too: a long RE chat is several MB, written in full each time.
      await startGeneration(conv, 'new')
    })
  }

  /** Shows `conv` if it is the chat on screen. A chat replying in the background stays there. */
  const showIfCurrent = (conv: Conversation): Partial<ChatState> => (get().current?.id === conv.id ? { current: conv } : {})

  /** The chat as it is after a wait: settings, title and messages can be edited meanwhile, also after going to another chat. */
  const latestOf = async (conv: Conversation): Promise<Conversation> => {
    const shown = (): Conversation | null => {
      const cur = get().current
      return cur?.id === conv.id ? cur : null
    }
    if (shown() || deletedIds.has(conv.id)) return shown() ?? conv
    const saved = await readConversation(conv.id)
    return shown() ?? saved ?? conv
  }

  /** Ensures a model is ready, then streams a reply into `conv`. */
  const startGeneration = async (conv: Conversation, mode: 'new' | 'continue'): Promise<void> => {
    const settings = useApp.getState().settings
    const project = projectOf(conv.folder)
    // A project's preferred model that turned out to be missing (the chat was made before the scan ended) counts as none.
    const own = conv.modelId && conv.modelId === project?.modelId ? preferredModel(project) : conv.modelId
    const modelId = useModels.getState().activeModelId ?? own
    const lastId = conv.messages.at(-1)?.id
    set(showIfCurrent(conv))
    if (!modelId) {
      endTurn()
      void persistNow(conv)
      toast('Load a model to start chatting')
      useApp.getState().openPicker()
      return
    }
    if (conv.sampling.jsonSchema.trim()) {
      try {
        JSON.parse(conv.sampling.jsonSchema)
      } catch {
        endTurn()
        void persistNow(conv)
        toast.error('The structured output schema is not valid JSON.')
        return
      }
    }

    // A new turn holds the model gate until it is done, fails or is stopped; its tool rounds and an interjected note
    // run inside it. A reply from an OpenRouter model uses nothing here, so it takes no gate.
    if (!turnHold) {
      set({ autoLoadingModelId: modelId })
      const wait = new AbortController()
      turnWait = wait
      // The wait can be long: the message must be there if the chat is left and opened again, or the app is closed.
      persistSoon(conv)
      try {
        turnHold = await acquireModelLock('chat', { local: !isCloudModel(modelId), signal: wait.signal })
      } catch (e) {
        conv = await latestOf(conv)
        set({ autoLoadingModelId: null })
        // Refused, or stopped while it waited: no request was sent, and the message stays.
        void persistNow(conv)
        if (!(e instanceof ModelLockCancelled)) toast(errorMessage(e))
        return
      } finally {
        if (turnWait === wait) turnWait = null
      }
      conv = await latestOf(conv)
      set({ autoLoadingModelId: null })
      if (deletedIds.has(conv.id)) return endTurn()
    }

    let inst = readyInstance(modelId)
    if (!inst) {
      void persistNow(conv)
      set({ autoLoadingModelId: modelId })
      // A load still running (from the picker, with its own settings) is waited for, not replaced.
      inst = (await useModels.getState().ensure(modelId, conv.re ? 're' : 'chat', turnHold?.token)) ?? undefined
      conv = await latestOf(conv)
      set({ autoLoadingModelId: null })
      if (!inst || deletedIds.has(conv.id)) return endTurn()
    }
    // The message to answer was deleted during the wait.
    if (conv.messages.at(-1)?.id !== lastId) return endTurn()

    let messageId: string
    let history: ChatMessage[]
    let waiting: Conversation['pendingReplaced']
    const before = mode === 'continue' ? conv.messages.at(-1)! : null
    if (mode === 'continue') {
      const last = conv.messages.at(-1)!
      messageId = last.id
      history = conv.messages
      conv = { ...conv, messages: conv.messages.map((m) => (m.id === last.id ? continuedReply(m) : m)) }
    } else {
      history = conv.messages
      messageId = uid()
      // Replies a regenerate removed go with the new reply to the same prompt; a pending set for another prompt is stale.
      const pending = conv.pendingReplaced
      const samePrompt = pending?.prompt === undefined || pending.prompt.trim() === promptOf(history, history.length - 1)?.content.trim()
      const replaced = pending && pending.afterId === history.at(-1)?.id && samePrompt ? pending.replies : []
      if (replaced.length) waiting = pending
      const { pendingReplaced: _pending, ...rest } = conv
      conv = {
        ...rest,
        messages: [...conv.messages, { id: messageId, role: 'assistant', content: '', ...(replaced.length ? { replacedReplies: replaced } : {}), createdAt: Date.now() }]
      }
    }
    conv = { ...conv, modelId, updatedAt: Date.now() }

    if (conv.re && inst.contextLength && inst.contextLength < RE_MIN_CONTEXT && !history.some((m) => m.role === 'assistant')) {
      toast.warning(
        `${inst.modelName} is loaded with a ${inst.contextLength.toLocaleString()}-token context. RE sessions fill that after a few decompiled functions; ${RE_MIN_CONTEXT.toLocaleString()} or more works much better (Load settings, Context length).`,
        { duration: 12000 }
      )
    }
    const hasImages = history.some((m) => m.attachments?.some((a) => a.kind === 'image'))
    if (hasImages && !inst.hasVision) toast.warning(`${inst.modelName} ${isBasalt(inst) ? 'was loaded without reading images' : 'has no vision projector loaded'}; images are ignored.`)

    // Save the user's message (and new title) now so the chat list is current during long replies.
    // The empty new reply is left out, so the replies it replaces are saved as pending: a crash during the reply keeps them.
    // A reply being continued is saved as it was, also one with only thinking or an error.
    void persistNow({ ...conv, messages: history, ...(waiting ? { pendingReplaced: waiting } : {}) })

    const requestId = uid()
    pending = { content: '', reasoning: '' }
    drawMs = 0
    genStart = { reply: conv.messages.at(-1)!, before, waiting }
    set({ ...showIfCurrent(conv), genConversation: conv, generation: { requestId, conversationId: conv.id, messageId, promptProgress: null } })
    try {
      await invoke('chat:start', {
        requestId,
        modelId,
        sessionKey: conv.id,
        resumeKey: `chat:${conv.id}`,
        messages: toWire(history, conv.systemPrompt, inst.hasVision, undefined, !!conv.re, roomFor(conv, inst.contextLength)),
        sampling: conv.sampling,
        adapters: conv.adapters ?? null,
        overflow: settings?.contextOverflow ?? 'truncateMiddle',
        tools: toolRequestFor(conv.activeTools, toolOpts(conv)),
        record: conv.re?.collect ? { conversationId: conv.id } : undefined,
        gateToken: turnHold?.token,
        // One more than the alternatives kept: the token the model picked is usually among them.
        ...(conv.tokenProbs ? { tokenProbs: TOKEN_ALTS + 1 } : {}),
        ...(conv.ragFolders?.length ? { rag: { folderIds: conv.ragFolders } } : {})
      })
    } catch (e) {
      // A refused request (the gate) ends the turn like any failed one.
      handleEvent({ type: 'error', requestId, error: errorMessage(e) })
    }
  }

  /** Ends the turn's hold when no reply or model load of it is under way (a path that may or may not have gone on). */
  const endTurnIfIdle = (): void => {
    if (turnSteps === 0 && !get().generation && !get().autoLoadingModelId) endTurn()
  }

  /** Adds the user's message to `cur` and streams a reply to it. */
  const appendAndGenerate = async (cur: Conversation, text: string, attachments: Attachment[]): Promise<void> => {
    const msg: ChatMessage = {
      id: uid(),
      role: 'user',
      content: text,
      attachments: attachments.length ? attachments : undefined,
      createdAt: Date.now()
    }
    const conv: Conversation = {
      ...cur,
      title: cur.title === NEW_CHAT_TITLE && cur.messages.length === 0 ? makeTitle(text || attachments[0]?.name || '') : cur.title,
      messages: [...cur.messages, msg]
    }
    await startGeneration(conv, 'new')
  }

  /**
   * Sends the next note queued for a chat whose reply just ended, if the user is still in that chat.
   * True if a note went out (the turn goes on).
   */
  const sendNextQueued = (conversationId: string): boolean => {
    if (get().current?.id !== conversationId) return false
    const { note, rest } = takeQueued(get().queued, conversationId)
    // A refused send would lose the note: it stays queued.
    if (!note || sendRefusal() || get().poolChats.includes(conversationId)) return false
    set({ queued: rest })
    void get().send(note.text, note.attachments)
    return true
  }

  /** Why the chat on screen cannot start a reply now (a benchmark), or null. */
  const sendRefusal = (): string | null => chatBenchRefusal(useModels.getState().activeModelId ?? get().current?.modelId)

  /** Stops the reply in progress. */
  const stopTurn = (): void => {
    if (interject) {
      // A "Send now" note whose reply has not ended yet: it waits above the chat box, like any note when Stop is pressed.
      const { requestId, text, attachments } = interject
      const conversationId = get().generation?.requestId === requestId ? get().generation?.conversationId : undefined
      interject = null
      if (conversationId) set((s) => ({ queued: [{ id: uid(), conversationId, text, attachments }, ...s.queued] }))
    }
    const gen = get().generation
    if (!gen) {
      // Still waiting for the model gate (a load holds it): stop waiting; nothing is taken or sent.
      turnWait?.abort()
      return
    }
    if (gen.phase !== 'tools') {
      stopAsked = gen.requestId
      return void invoke('chat:abort', gen.requestId)
    }
    // Stopping during the tool phase: cancel the running call, skip the rest and end the turn here.
    for (const key of runningToolCalls) void invoke('mcp:cancelTool', key)
    get().toolApproval?.resolve('deny')
    applyToGenMessage((m) => ({
      ...m,
      toolCalls: m.toolCalls?.map((c) =>
        c.status === 'pending' || c.status === 'running' ? { ...c, status: 'denied', result: 'Stopped by the user.' } : c
      )
    }))
    const conv = get().genConversation
    set({ generation: null, genConversation: null, toolApproval: null })
    endTurn()
    if (conv) void persistNow(conv)
  }

  /** True (after a toast) when the practice pool is writing this chat: it is read-only here until the run is done with it. */
  const poolBlocked = (id: string | null | undefined): boolean => {
    if (!id || !get().poolChats.includes(id)) return false
    toast('The batch run is using this chat.')
    return true
  }

  /** The project settings a chat's folder gives; none for a folder that is no longer in the list. */
  const projectOf = (folder: string | null): FolderProject | undefined => (folder !== null && get().folders.includes(folder) ? get().folderProjects.get(folder) : undefined)

  /**
   * What the empty chat on screen was last given from its model's defaults (sampling and prompt followed separately). Always
   * the model's plain defaults: the project settings of the chat's folder are added when they are compared or applied.
   */
  let followed: { id: string; sampling: SamplingParams; systemPrompt: string } | null = null
  const appChatDefaults = (): { defaultSampling: SamplingParams; defaultSystemPrompt: string } => {
    const s = useApp.getState().settings
    return { defaultSampling: s?.defaultSampling ?? DEFAULT_SAMPLING, defaultSystemPrompt: s?.defaultSystemPrompt ?? '' }
  }

  /** The plain model defaults a chat's settings came from. `before`: see followEmptyChat. */
  const plainOf = (c: Conversation, before?: AllModeDefaults): ChatDefaults =>
    followed?.id === c.id ? followed : chatDefaultsFor(modesFor(before ?? useModels.getState().modeDefaults, c.modelId), appChatDefaults())

  /** Is this chat empty and still as its folder and model made it? */
  const isFresh = (c: Conversation, project = projectOf(c.folder)): boolean => isUntouched(c, projectDefaults(plainOf(c), project, get().presets))

  /** The project's preferred model if it can be used: not when it is missing. While the models are still scanned it counts as there. */
  const preferredModel = (project: FolderProject | undefined): string | null => {
    const { models, scanned } = useModels.getState()
    const id = project?.modelId
    return id && (!scanned || models.some((m) => m.id === id)) ? id : null
  }

  /** The preferred model for a chat to start with when none is active. Not one at OpenRouter: sending would connect it unasked, so the composer offers it. */
  const firstModel = (project: FolderProject | undefined): string | null => {
    const id = preferredModel(project)
    return id && !isCloudModelId(id) ? id : null
  }

  /**
   * The chat with a project's settings over the model's defaults (only those without a project); its messages stay. An empty
   * chat also gets the model they are for: the active one, else the preferred one.
   */
  const withProject = (c: Conversation, project: FolderProject | undefined, model?: string | null): Conversation => {
    const empty = c.messages.length === 0
    const modelId = model ?? useModels.getState().activeModelId ?? (empty ? firstModel(project) : null) ?? c.modelId
    const plain = chatDefaultsFor(modeDefaultsOf(modelId), appChatDefaults())
    if (empty && (get().current?.id === c.id || followed?.id === c.id)) followed = { id: c.id, sampling: plain.sampling, systemPrompt: plain.systemPrompt }
    const { sampling, systemPrompt, presetId, ragFolders } = projectDefaults(plain, project, get().presets)
    return { ...c, ...(empty ? { modelId } : {}), sampling: structuredClone(sampling), systemPrompt, presetId, ...(ragFolders ? { ragFolders } : {}) }
  }

  /**
   * An empty chat whose sampling or prompt nobody has touched follows the active model's chat defaults (separately for
   * each); one that was edited, has messages, belongs to the pool or is busy is left alone. `before` = the mode settings
   * as they were when the change happened, for a chat whose starting point was not recorded here.
   */
  const followEmptyChat = (before?: AllModeDefaults): void => {
    const cur = get().current
    if (!cur || !isFollowable(cur) || deletedIds.has(cur.id)) return
    if (get().generation || get().handoff || get().autoLoadingModelId || get().poolChats.includes(cur.id)) return
    // With no model loaded the chat keeps its own: sending a message loads it.
    const activeId = useModels.getState().activeModelId ?? cur.modelId
    const next = chatDefaultsFor(modeDefaultsOf(activeId), appChatDefaults())
    const base = plainOf(cur, before)
    // A chat that follows has no preset, so of its project only the instructions count.
    const project = projectOf(cur.folder)
    const r = followChatDefaults(cur, projectDefaults(base, project, []), projectDefaults(next, project, []))
    if (!r.followed.sampling && !r.followed.prompt) return
    followed = {
      id: cur.id,
      sampling: r.followed.sampling ? next.sampling : base.sampling,
      systemPrompt: r.followed.prompt ? next.systemPrompt : base.systemPrompt
    }
    if (r.conv === cur && cur.modelId === activeId) return
    // Not a change by the user: updatedAt stays.
    const out = { ...r.conv, modelId: activeId }
    set({ current: out, tokenCount: null })
    persistSoon(out)
    get().refreshTokenCount()
  }

  /**
   * Reads a saved chat. null: it no longer exists. undefined: it exists but couldn't be read
   * (locked by another program, say); that is reported here and the chat stays in the list.
   */
  const readConversation = async (id: string): Promise<Conversation | null | undefined> => {
    // A save still on its way holds a newer copy than the disk.
    const waiting = unsaved.get(id)
    if (waiting) return waiting
    return invoke('conversations:get', id).catch((e) => {
      toast.error(`Could not open chat: ${errorMessage(e)}`)
      return undefined
    })
  }

  /** Checks a practice session's final reply against the task's answer and records the outcome. */
  const gradePractice = async (conv: Conversation, messageId: string): Promise<void> => {
    const re = conv.re
    const practice = re?.practice
    const text = conv.messages.find((m) => m.id === messageId)?.content ?? ''
    if (!re || !practice || !shouldGradePractice(re, text)) return
    const kitDir = practice.kitDir || (useApp.getState().settings?.re.kitDir ?? '')
    try {
      const r = await invoke('re:practiceGrade', kitDir, practice.taskId, re.target, text)
      await withConversation(conv.id, (c) =>
        c.re
          ? {
              ...c,
              re: {
                ...c.re,
                outcome: r.passed ? 'solved' : 'failed',
                autoGraded: true,
                practice: { ...practice, answer: r.answer ?? undefined, expected: r.expected }
              }
            }
          : c
      )
      if (r.passed) toast.success(`Practice ${practice.taskId}: solved (${r.answer})`)
      else if (!r.answer) toast.warning(`Practice ${practice.taskId}: no ANSWER line in the final reply, graded as failed.`)
      else toast.warning(`Practice ${practice.taskId}: wrong answer (${r.answer}; expected ${r.expected}).`)
    } catch (e) {
      toast.error(`Could not grade practice ${practice.taskId}: ${errorMessage(e)}`)
    }
  }

  /** Loads a conversation (or reuses `current`), applies `fn`, saves it. False when it could not be read or saved, or belongs to a batch run. */
  const changeConversation = async (id: string, fn: (c: Conversation) => Conversation): Promise<boolean> => {
    if (poolBlocked(id)) return false
    const held = (): Conversation | null => {
      const { current, genConversation } = get()
      return current?.id === id ? current : genConversation?.id === id ? genConversation : null
    }
    const read = held() ?? (await readConversation(id))
    // The chat no longer exists.
    if (read === null) set((s) => ({ summaries: s.summaries.filter((x) => x.id !== id) }))
    if (!read || poolBlocked(id)) return false
    // Opened or changed while it was read: that copy is newer than the one from disk.
    const base = held() ?? unsaved.get(id) ?? read
    const next = fn(base)
    if (next === base) return true
    if (get().current?.id === id) set({ current: next })
    if (get().genConversation?.id === id) set({ genConversation: next })
    return persistNow(savableCopy(next))
  }

  const withConversation = async (id: string, fn: (c: Conversation) => Conversation): Promise<void> => {
    await changeConversation(id, fn)
  }

  /** True while a reply or a handoff is made in this chat. While a model loads for a message, that can be any chat. */
  const isReplying = (id: string): boolean => {
    const { generation, autoLoadingModelId, handoff } = get()
    return !!autoLoadingModelId || generation?.conversationId === id || (handoff?.source.id === id && handoff.status !== 'error')
  }

  // ---- Folders. Changes go one after another: each starts from the list the one before it saved. ----
  let folderChain: Promise<unknown> = Promise.resolve()
  const folderTurn = <T>(fn: () => Promise<T>): Promise<T> => {
    const run = folderChain.then(fn)
    folderChain = run.catch(() => undefined)
    return run
  }

  /** Saves the folder list; false (after a toast, with the old list back) when it could not be saved. */
  const saveFolders = async (folders: string[]): Promise<boolean> => {
    const before = get().folders
    set({ folders })
    try {
      await invoke('folders:save', folders)
      return true
    } catch (e) {
      set({ folders: before })
      toast.error(`Could not save folders: ${errorMessage(e)}`)
      return false
    }
  }

  const sortedFolders = (folders: string[]): string[] => [...folders].sort((a, b) => a.localeCompare(b))

  const loadFolderProjects = async (): Promise<boolean> => {
    if (get().projectsLoaded) return true
    try {
      const entries = await invoke('folders:settings')
      set({ folderProjects: new Map(Array.isArray(entries) ? entries : []), projectsLoaded: true })
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  }

  /** Saves one folder's project settings (null forgets them); false (after a toast) when they could not be saved. `onSaved` still sees the old ones. */
  const storeProject = async (folder: string, project: FolderProject | null, onSaved?: () => void): Promise<boolean> => {
    try {
      await invoke('folders:saveSettings', folder, project)
    } catch (e) {
      toast.error(`Could not save the project settings: ${errorMessage(e)}`)
      return false
    }
    onSaved?.()
    const next = new Map(get().folderProjects)
    if (project && Object.keys(project).length) next.set(folder, project)
    else next.delete(folder)
    set({ folderProjects: next })
    return true
  }

  /** The chats in a folder, saved or still on their way to the disk. */
  const chatsIn = (folder: string): string[] => {
    const { summaries, current, genConversation } = get()
    const held = [current, genConversation, ...unsaved.values()].filter((c) => c?.folder === folder)
    return [...new Set([...summaries.filter((s) => s.folder === folder), ...held].flatMap((c) => (c && !deletedIds.has(c.id) ? [c.id] : [])))]
  }

  return {
    loaded: false,
    summaries: [],
    folders: [],
    folderProjects: new Map(),
    projectsLoaded: false,
    presets: [],
    current: null,
    genConversation: null,
    generation: null,
    autoLoadingModelId: null,
    tokenCount: null,
    handoff: null,
    handoffConfirm: null,
    toolApproval: null,
    queued: [],
    poolChats: [],

    init: once(async () => {
      on('chat:event', handleEvent)
      on('chat:flush', () => void flushChats().then((failed) => invoke('chat:flushDone', failed)).catch(() => undefined))
      on('mcp:reaTaken', () => {
        reaOpener = null
      })
      // The practice pool writes its chats in the main process: list entries, the chats it owns, and the one on screen.
      on('conversations:saved', (summary) => set((st) => ({ summaries: upsertSummary(st.summaries, summary) })))
      on('re:poolChats', (ids) => {
        const before = get().poolChats
        set({ poolChats: ids })
        const cur = get().current?.id
        // A chat on screen that the run has just finished with: read its final state.
        if (cur && before.includes(cur) && !ids.includes(cur)) {
          void invoke('conversations:get', cur)
            .catch(() => null)
            .then((fresh) => {
              if (fresh && get().current?.id === cur && !get().generation) {
                liveEpoch++
                set({ current: fresh, tokenCount: null })
              }
            })
        }
        syncWatch()
      })
      on('re:chatLive', (conv) => {
        if (get().current?.id === conv.id && get().poolChats.includes(conv.id)) {
          liveEpoch++
          set({ current: conv })
        }
      })
      useChat.subscribe((st, prev) => {
        if (st.current?.id !== prev.current?.id) syncWatch()
        // The Stop button of a reply being read aloud goes when the reply leaves the chat or is written further.
        const reading = useVoice.getState().speakingId
        if (!reading || st.current?.id !== prev.current?.id) return
        const has = (c: Conversation | null): boolean => !!c?.messages.some((m) => m.id === reading)
        if (st.generation?.messageId === reading || (st.current !== prev.current && has(prev.current) && !has(st.current))) useVoice.getState().stop()
      })
      useModels.subscribe((st, prev) => {
        if (st.activeModelId !== prev.activeModelId || st.modeDefaults !== prev.modeDefaults) followEmptyChat(prev.modeDefaults)
      })
      const [summaries, folders, presets, poolChats] = await Promise.all([
        invoke('conversations:list'),
        invoke('folders:list'),
        invoke('presets:list'),
        invoke('re:poolChats').catch(() => [] as string[]),
        loadFolderProjects()
      ])
      set({ summaries, folders, presets, poolChats, loaded: true })
      if (summaries[0]) await get().open(summaries[0].id)
    }),

    newChat: async (wanted = null) => {
      if (wanted !== null) await loadFolderProjects()
      // A chat still being opened must not replace this one when its read finishes.
      chatOpenSeq++
      const placeOf = (f: string | null | undefined): string | null => (f && get().folders.includes(f) ? f : null)
      const folder = placeOf(wanted)
      const project = projectOf(folder)
      // Never switches the active model, not even to a preferred one that is loaded: the composer offers that.
      const startModel = useModels.getState().activeModelId ?? firstModel(project)
      const { current } = get()
      if (current && current.messages.length === 0 && placeOf(current.folder) === folder && (folder === null || !current.re)) {
        followEmptyChat()
        const cur = get().current ?? current
        // An empty chat with settings of its own does not have the project's: that one stays, and a new one is made.
        if (!project) return cur
        if (isFresh(cur)) {
          if (startModel && cur.modelId !== startModel) {
            const next = withProject(cur, project, startModel)
            set({ current: next, tokenCount: null })
            persistSoon(next)
          }
          return get().current ?? cur
        }
      }
      const now = Date.now()
      const defaults = chatDefaultsFor(modeDefaultsOf(startModel), appChatDefaults())
      const start = projectDefaults(defaults, project, get().presets)
      const conv: Conversation = {
        id: uid(),
        title: NEW_CHAT_TITLE,
        folder,
        pinned: false,
        createdAt: now,
        updatedAt: now,
        modelId: startModel,
        systemPrompt: start.systemPrompt,
        sampling: start.sampling,
        adapters: null,
        presetId: start.presetId,
        ...(start.ragFolders ? { ragFolders: start.ragFolders } : {}),
        messages: []
      }
      followed = { id: conv.id, sampling: defaults.sampling, systemPrompt: defaults.systemPrompt }
      set({ current: conv, tokenCount: null })
      await persistNow(conv)
      // It may have followed another model's defaults while it was saved.
      const latest = get().current
      return latest?.id === conv.id ? latest : conv
    },

    open: async (id) => {
      // Counted before the early return: going back to the open chat must also cancel a slower open still under way.
      const seq = ++chatOpenSeq
      if (get().current?.id === id) return
      const gen = get().genConversation
      const conv = gen?.id === id ? gen : await readConversation(id)
      if (conv === undefined || seq !== chatOpenSeq) return
      if (!conv) {
        set((s) => ({ summaries: s.summaries.filter((x) => x.id !== id) }))
        return
      }
      set({ current: conv, tokenCount: null })
      get().refreshTokenCount()
    },

    mutateCurrent: (fn) => {
      const cur = get().current
      if (!cur || poolBlocked(cur.id)) return
      const next = { ...fn(cur), updatedAt: Date.now() }
      set({ current: next })
      // A chat being replied to is saved by saveGenSoon.
      if (get().genConversation?.id === next.id) set({ genConversation: next })
      else persistSoon(next)
    },

    send: async (text, attachments) => {
      if (isChatBusy(get())) return
      const refusal = sendRefusal()
      if (refusal) return void toast(refusal)
      const cur = get().current ?? (await get().newChat())
      if (poolBlocked(cur.id)) return
      await appendAndGenerate(cur, text, attachments)
    },

    sendNow: (text, attachments) => {
      const gen = get().generation
      if (!gen) return void get().send(text, attachments)
      if (gen.conversationId !== get().current?.id) return
      // Already stopping for an earlier note: this one waits its turn.
      if (interject) return get().queueNote(text, attachments)
      if (gen.phase === 'tools') {
        // Tool calls stop at once; the turn so far stays, and the note follows it.
        stopTurn()
        const conv = get().current
        if (conv) void appendAndGenerate(markInterrupted(conv, gen.messageId), text, attachments)
        return
      }
      // The note goes out when the stopped reply's final event arrives (see handleEvent).
      interject = { requestId: gen.requestId, text, attachments }
      void invoke('chat:abort', gen.requestId)
    },

    queueNote: (text, attachments) => {
      const cur = get().current
      if (!cur || poolBlocked(cur.id)) return
      if (!get().generation) return void get().send(text, attachments)
      set((s) => ({ queued: [...s.queued, { id: uid(), conversationId: cur.id, text, attachments }] }))
    },

    cancelQueued: (id) => set((s) => ({ queued: s.queued.filter((q) => q.id !== id) })),

    sendQueued: (id) => {
      const note = get().queued.find((q) => q.id === id)
      if (!note || note.conversationId !== get().current?.id || interject || get().autoLoadingModelId) return
      // The note leaves the queue only when it can really go out.
      const gen = get().generation
      if (gen && gen.conversationId !== note.conversationId) return void toast('Another chat is replying. The note stays queued.')
      if (poolBlocked(note.conversationId)) return
      const refusal = gen ? null : sendRefusal()
      if (refusal) return void toast(refusal)
      set((s) => ({ queued: s.queued.filter((q) => q.id !== id) }))
      get().sendNow(note.text, note.attachments)
    },

    regenerate: async (messageId) => {
      const cur = get().current
      if (!cur || isChatBusy(get()) || poolBlocked(cur.id)) return
      const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? cur.modelId)
      if (refusal) return void toast(refusal)
      const idx = cur.messages.findIndex((m) => m.id === messageId)
      if (idx < 0) return
      const keep = cur.messages[idx].role === 'assistant' ? idx : idx + 1
      // The reply this removes becomes the rejected side of a pair for the new one.
      // It is saved with the chat (pendingReplaced), so a failed load or a restart before the new reply keeps it.
      const replies = replacedRepliesOf(cur.messages[keep])
      const afterId = keep > 0 ? cur.messages[keep - 1].id : null
      const { pendingReplaced: old, ...rest } = cur
      // A retry of a regenerate that did not finish removes nothing new: what was pending stays.
      const pendingReplaced = afterId && replies.length ? { afterId, replies } : old && old.afterId === afterId ? old : undefined
      await startGeneration({ ...rest, messages: cur.messages.slice(0, keep), ...(pendingReplaced ? { pendingReplaced } : {}) }, 'new')
    },

    continueMessage: async (messageId) => {
      const cur = get().current
      if (!cur || isChatBusy(get()) || poolBlocked(cur.id)) return
      const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? cur.modelId)
      if (refusal) return void toast(refusal)
      const last = cur.messages.at(-1)
      if (last?.id !== messageId || last.role !== 'assistant') return
      // A turn that called tools is complete; writing more into it would mix new calls with the
      // old results. Continuing means the model's next turn, after those results.
      await startGeneration(cur, last.toolCalls?.length ? 'new' : 'continue')
    },

    editMessage: async (messageId, content, resend) => {
      const cur = get().current
      if (!cur || poolBlocked(cur.id)) return
      const target = cur.messages.find((m) => m.id === messageId)
      if (!target) return
      if (resend && target.role === 'user' && !isChatBusy(get())) {
        const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? cur.modelId)
        if (refusal) return void toast(refusal)
        // The prompt changed, so replies regenerated away from the old one do not belong to the new answer.
        const { pendingReplaced: _stale, ...rest } = cur
        await startGeneration({ ...rest, messages: editMessages(cur.messages, messageId, content, true) }, 'new')
      } else {
        // An assistant reply keeps the model's own text the first time the user changes it (a pair for training data).
        // Replies still waiting for a new answer to this prompt (pendingReplaced) remember the text they answered.
        get().mutateCurrent((c) => {
          const waits = c.pendingReplaced
          const theirs = waits && waits.prompt === undefined && content !== target.content && promptOf(c.messages, c.messages.findIndex((m) => m.id === waits.afterId))?.id === messageId
          return { ...c, messages: c.messages.map((m) => (m.id === messageId ? editedReply(m, content) : m)), ...(theirs ? { pendingReplaced: { ...waits, prompt: target.content } } : {}) }
        })
      }
    },

    deleteMessage: (messageId) => {
      const cur = get().current
      if (!cur || poolBlocked(cur.id)) return
      const ids = idsToDelete(cur.messages, messageId)
      const gen = get().generation
      if (!ids.length || (gen && ids.includes(gen.messageId))) return
      const { kept, removed } = removeMessages(cur.messages, ids)
      get().mutateCurrent((c) => ({ ...c, messages: kept }))
      get().refreshTokenCount()
      toast(removed.length > 1 ? 'Deleted the message and its reply' : 'Deleted the message', {
        action: {
          label: 'Undo',
          onClick: () => {
            if (get().current?.id !== cur.id) return
            get().mutateCurrent((c) => ({ ...c, messages: restoreMessages(c.messages, removed) }))
            get().refreshTokenCount()
          }
        }
      })
    },

    branchFrom: async (messageId) => {
      const cur = get().current
      if (!cur) return
      const seq = ++chatOpenSeq
      const idx = cur.messages.findIndex((m) => m.id === messageId)
      if (idx < 0) return
      const now = Date.now()
      const branch: Conversation = {
        ...cur,
        id: uid(),
        title: `${cur.title} (branch)`,
        pinned: false,
        re: reCopy(cur.re),
        createdAt: now,
        updatedAt: now,
        messages: cur.messages.slice(0, idx + 1).map((m) => ({ ...m, id: uid() }))
      }
      // One that could not be saved (reported there) is opened too: it is in memory, and the save is tried again.
      const saved = await persistNow(branch)
      // Another chat opened meanwhile stays on screen.
      if (seq === chatOpenSeq) {
        set({ current: branch, tokenCount: null })
        get().refreshTokenCount()
      }
      if (saved) toast.success('Branched into a new chat')
    },

    continueFromPick: async (messageId, index, alt) => {
      const cur = get().current
      if (!cur || isChatBusy(get()) || poolBlocked(cur.id)) return
      const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? cur.modelId)
      if (refusal) return void toast(refusal)
      const idx = cur.messages.findIndex((m) => m.id === messageId)
      const picked = idx >= 0 ? messageWithPick(cur.messages[idx], index, alt) : null
      if (!picked) return void toast('This reply was changed after it was written, so it cannot go on from that token.')
      const seq = ++chatOpenSeq
      const now = Date.now()
      const { pendingReplaced: _p, ...rest } = cur
      const branch: Conversation = {
        ...rest,
        id: uid(),
        title: `${cur.title} (branch)`,
        pinned: false,
        re: reCopy(cur.re),
        createdAt: now,
        updatedAt: now,
        messages: [...cur.messages.slice(0, idx).map((m) => ({ ...m, id: uid() })), { ...picked, id: uid(), createdAt: now }]
      }
      if (await persistNow(branch)) toast.success('Branched into a new chat with the other token')
      // Another chat was opened or a message was sent meanwhile: the branch stays in the list, and no second reply starts.
      if (seq !== chatOpenSeq || isChatBusy(get())) return
      set({ current: branch, tokenCount: null })
      await startGeneration(branch, 'continue')
    },

    rateMessage: (messageId, rating) => {
      get().mutateCurrent((c) => ({
        ...c,
        messages: c.messages.map((m) => {
          if (m.id !== messageId || m.role !== 'assistant') return m
          const { rating: _old, ...rest } = m
          return m.rating === rating ? rest : { ...rest, rating }
        })
      }))
    },

    restoreReply: (messageId, versionId) => {
      const cur = get().current
      if (!cur || isChatBusy(get()) || poolBlocked(cur.id)) return
      // Later messages were written after the current text, and a practice chat was graded on it.
      const last = cur.messages.at(-1)
      if (last?.id !== messageId || last.role !== 'assistant' || last.toolCalls?.length || cur.re?.practice) return
      const next = withVersion(last, versionId)
      if (next === last) return
      get().mutateCurrent((c) => ({ ...c, messages: c.messages.map((m) => (m.id === messageId ? next : m)) }))
      get().refreshTokenCount()
    },

    exportChats: async (scope, format) => {
      try {
        await flushUnsaved(scope)
        const r = await invoke('chatExport:docs', { scope, format })
        if (!r) return
        const dir = r.outDir
        toast.success(`Exported ${r.files.length} ${r.files.length === 1 ? 'chat' : 'chats'}`, { action: { label: 'Show folder', onClick: () => void invoke('shell:showItem', dir) } })
        if (r.skipped.length) toast.warning(`${r.skipped.length} ${r.skipped.length === 1 ? 'chat was' : 'chats were'} left out because they could not be read.`)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    exportTraining: async (scope) => {
      try {
        await flushUnsaved(scope)
        const r = await invoke('chatExport:training', { scope })
        if (!r) return
        const dir = r.outDir
        toast.success(`Exported ${r.train} training ${r.train === 1 ? 'row' : 'rows'} and ${r.pairs} ${r.pairs === 1 ? 'pair' : 'pairs'}`, {
          action: { label: 'Show folder', onClick: () => void invoke('shell:showItem', dir) }
        })
        if (r.skipped.length) toast.warning(`${r.skipped.length} ${r.skipped.length === 1 ? 'chat was' : 'chats were'} left out because they could not be read.`)
        if (!r.train && !r.pairs) toast('Nothing was marked for training in these chats yet. Rate replies with the thumbs, edit them or regenerate them first.')
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    stop: () => stopTurn(),

    rename: (id, title) => withConversation(id, (c) => ({ ...c, title: title.trim() || c.title })),
    togglePin: (id) => withConversation(id, (c) => ({ ...c, pinned: !c.pinned })),

    moveToFolder: (id, folder) =>
      folderTurn(async () => {
        if (folder !== null && !get().folders.includes(folder)) return void toast.error(`The folder "${folder}" no longer exists.`)
        let offer = false
        const moved = await changeConversation(id, (c) => {
          if (c.folder === folder) return c
          const [from, to] = [projectOf(c.folder), projectOf(folder)]
          const next = { ...c, folder }
          // Its document folders are the old project's, so they go too.
          if ((from || to) && isFresh(c)) return withProject({ ...next, ragFolders: undefined }, to)
          offer = !!to && !c.re
          return next
        })
        if (get().current?.id === id) get().refreshTokenCount()
        if (moved && offer)
          toast(`Moved to "${folder}". The chat keeps its own settings.`, { action: { label: 'Apply project settings', onClick: () => void get().applyProjectSettings(id) } })
      }),

    applyProjectSettings: async (id) => {
      if (isReplying(id)) return void toast('Wait for the current reply to finish first.')
      const before: Conversation[] = []
      const saved = await changeConversation(id, (c) => {
        const project = projectOf(c.folder)
        if (!project || c.re || isReplying(id)) return c
        before.push(c)
        return withProject(c, project)
      })
      const [old] = before
      if (!saved || !old) return
      const recount = (): void => {
        if (get().current?.id === id) get().refreshTokenCount()
      }
      recount()
      toast.success('Applied the project settings', {
        action: {
          label: 'Undo',
          onClick: () =>
            void withConversation(id, (c) => ({ ...c, systemPrompt: old.systemPrompt, sampling: old.sampling, presetId: old.presetId, ragFolders: old.ragFolders })).then(recount)
        }
      })
    },

    duplicate: async (id) => {
      const src = get().current?.id === id ? get().current : await readConversation(id)
      if (!src) return
      const now = Date.now()
      const copy: Conversation = {
        ...src,
        id: uid(),
        title: `${src.title} (copy)`,
        pinned: false,
        createdAt: now,
        updatedAt: now,
        re: reCopy(src.re)
      }
      await persistNow(copy)
    },

    remove: async (id) => {
      if (poolBlocked(id)) return
      // Mark it first: a reply stopped here still sends a final event, which would save the chat again.
      deletedIds.add(id)
      cancelSave(id)
      if (get().generation?.conversationId === id) get().stop()
      set((s) => ({ queued: s.queued.filter((q) => q.conversationId !== id) }))
      try {
        await invoke('conversations:delete', id)
      } catch (e) {
        deletedIds.delete(id)
        toast.error(errorMessage(e))
        // The chat is still there; keep what was on screen (including a reply that ended meanwhile)
        // or the edit whose save was waiting.
        const cur = get().current
        const keep = cur?.id === id ? cur : unsaved.get(id)
        if (keep) void persistNow(keep)
        return
      }
      unsaved.delete(id)
      const summaries = get().summaries.filter((s) => s.id !== id)
      set({ summaries })
      if (get().current?.id === id) {
        set({ current: null, tokenCount: null })
        if (summaries[0]) await get().open(summaries[0].id)
      }
    },

    addFolder: (name) =>
      folderTurn(async () => {
        const n = name.trim()
        if (!n || get().folders.includes(n)) return
        // Unread settings can hold an entry of this name that the new folder would take later.
        if (!(await loadFolderProjects())) return
        // The list first: when it is refused because it could not be read, the folder still exists and needs its settings.
        if (!(await saveFolders(sortedFolders([...get().folders, n])))) return
        // Settings left over from an older folder of this name are not this one's: without clearing them there is no new folder.
        if (get().folderProjects.has(n) && !(await storeProject(n, null))) await saveFolders(get().folders.filter((f) => f !== n))
      }),

    removeFolder: (name) =>
      folderTurn(async () => {
        // Without its settings, neither they nor the untouched chats made with them could be cleared.
        if (!(await loadFolderProjects())) return
        const project = get().folderProjects.get(name)
        // Saved first: if the list can't be saved, the chats stay in the folder too.
        if (!(await saveFolders(get().folders.filter((f) => f !== name)))) return
        // Only out of the folder: the chats keep the settings they have. An untouched empty one goes back to the plain
        // defaults, as when it is moved out: New chat hands it back as a new chat.
        for (const id of chatsIn(name))
          await withConversation(id, (c) => (project && isFresh(c, project) ? withProject({ ...c, folder: null, ragFolders: undefined }, undefined) : { ...c, folder: null }))
        if (project) await storeProject(name, null)
        get().refreshTokenCount()
      }),

    renameFolder: (name, wanted) =>
      folderTurn(async () => {
        const to = wanted.trim()
        if (to === name) return true
        const refuse = (why: string): false => {
          toast.error(why)
          return false
        }
        if (!get().folders.includes(name)) return refuse(`The folder "${name}" no longer exists.`)
        const problem = folderNameProblem(to, get().folders)
        if (problem) return refuse(problem)
        const inside = chatsIn(name)
        if (inside.some((id) => get().poolChats.includes(id))) return refuse('The batch run is using a chat in this folder.')
        if (inside.some(isReplying)) return refuse('Wait for the current reply to finish first.')
        if (!(await loadFolderProjects())) return false
        // The new name is complete (settings, list, chats) before anything of the old one goes, so stopping at any step loses nothing.
        const project = get().folderProjects.get(name) ?? null
        if ((project || get().folderProjects.has(to)) && !(await storeProject(to, project))) return false
        if (!(await saveFolders(sortedFolders([...get().folders, to])))) {
          if (project) await storeProject(to, null)
          return false
        }
        // Also a chat that comes into the folder meanwhile. One that a reply or a batch run took since stays where it is.
        const tried = new Set<string>()
        for (let id: string | undefined; (id = chatsIn(name).find((x) => !tried.has(x))); ) {
          tried.add(id)
          if (!isReplying(id) && !get().poolChats.includes(id)) await changeConversation(id, (c) => (c.folder === name ? { ...c, folder: to } : c))
        }
        const left = chatsIn(name).length
        if (left) {
          toast.warning(`${left} ${left === 1 ? 'chat' : 'chats'} could not be moved to "${to}", so the folder "${name}" stays with ${left === 1 ? 'it' : 'them'}.`)
          return true
        }
        if ((await saveFolders(get().folders.filter((f) => f !== name))) && project) await storeProject(name, null)
        return true
      }),

    loadFolderProjects,

    saveFolderProject: (name, project) =>
      folderTurn(async () => {
        if (!get().folders.includes(name)) {
          toast.error(`The folder "${name}" no longer exists.`)
          return false
        }
        // Without the saved settings the caller cannot have shown them, so they are not replaced.
        if (!get().projectsLoaded) {
          toast.error('The project settings could not be read, so they were not changed.')
          return false
        }
        // The open chat is compared with the settings it was made with, just before the new ones take their place.
        const fresh: Conversation[] = []
        const saved = await storeProject(name, project, () => {
          const cur = get().current
          if (cur && cur.folder === name && !get().poolChats.includes(cur.id) && !isReplying(cur.id) && isFresh(cur)) fresh.push(cur)
        })
        if (!saved) return false
        const cur = get().current
        if (cur && cur === fresh[0]) {
          // Not a change by the user: updatedAt stays.
          const next = withProject({ ...cur, ragFolders: undefined }, projectOf(name))
          set({ current: next, tokenCount: null })
          persistSoon(next)
          get().refreshTokenCount()
        }
        return true
      }),

    savePreset: async (name) => {
      const cur = get().current
      if (!cur) return
      const existing = get().presets.find((p) => p.name.toLowerCase() === name.trim().toLowerCase())
      const preset: Preset = {
        id: existing?.id ?? uid(),
        name: name.trim(),
        systemPrompt: cur.systemPrompt,
        sampling: cur.sampling,
        updatedAt: Date.now()
      }
      let presets: Preset[]
      try {
        presets = await invoke('presets:save', preset)
      } catch (e) {
        toast.error(`Could not save the preset: ${errorMessage(e)}`)
        return
      }
      set({ presets })
      get().mutateCurrent((c) => ({ ...c, presetId: preset.id }))
      toast.success(`Saved preset "${preset.name}"`)
    },

    applyPreset: (id) => {
      const preset = get().presets.find((p) => p.id === id)
      get().mutateCurrent((c) =>
        preset ? { ...c, presetId: preset.id, systemPrompt: preset.systemPrompt, sampling: preset.sampling } : { ...c, presetId: null }
      )
    },

    deletePreset: async (id) => {
      try {
        set({ presets: await invoke('presets:delete', id) })
      } catch (e) {
        toast.error(`Could not delete the preset: ${errorMessage(e)}`)
        return
      }
      if (get().current?.presetId === id) get().mutateCurrent((c) => ({ ...c, presetId: null }))
    },

    setHandoffConfirm: (handoffConfirm) => set({ handoffConfirm }),

    dismissHandoffPrompt: () => {
      set({ handoffConfirm: null })
      get().mutateCurrent((c) => ({ ...c, handoffPrompted: true }))
    },

    startHandoff: async () => {
      const conv = get().current
      set({ handoffConfirm: null })
      if (!conv || get().generation || get().handoff || get().autoLoadingModelId || poolBlocked(conv.id)) return
      const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? conv.modelId)
      if (refusal) return void toast(refusal)
      if (!conv.messages.length) {
        toast('There is nothing to hand off yet.')
        return
      }
      const modelId = useModels.getState().activeModelId ?? conv.modelId
      if (!modelId) {
        toast('Load a model to write the handoff')
        useApp.getState().openPicker()
        return
      }
      const requestId = uid()
      set({ handoff: { requestId, source: conv, modelId, text: '', status: 'loading', promptProgress: null } })

      // The summary holds the model gate (as a chat job) until it ends; the new chat's first turn shares it.
      let hold: ModelLockHold
      try {
        hold = await acquireModelLock('chat', { local: !isCloudModel(modelId) })
      } catch (e) {
        if (get().handoff?.requestId === requestId) set({ handoff: null })
        return void toast(errorMessage(e))
      }
      if (get().handoff?.requestId !== requestId) return hold.release() // cancelled meanwhile
      endHandoffHold()
      handoffHold = hold

      let inst = readyInstance(modelId)
      if (!inst) inst = (await useModels.getState().ensure(modelId, conv.re ? 're' : 'chat', hold.token)) ?? undefined
      // Cancelled while the model loaded: the hold was kept until the load had ended, which is now.
      if (get().handoff?.requestId !== requestId) return dropHandoffHold(hold)
      if (!inst) {
        dropHandoffHold(hold)
        return set({ handoff: null })
      }

      set((s) => ({ handoff: s.handoff && { ...s.handoff, status: 'writing' } }))
      try {
        await invoke('chat:start', {
          requestId,
          modelId,
          resumeKey: `chat:${conv.id}`,
          messages: [...toWire(conv.messages, conv.systemPrompt, inst.hasVision, undefined, false, roomFor(conv, inst.contextLength)), { role: 'user', content: HANDOFF_PROMPT }],
          sampling: { ...conv.sampling, temperature: Math.min(conv.sampling.temperature, 0.5), maxTokens: null, jsonSchema: '' },
          adapters: conv.adapters ?? null,
          // The chat is near the limit by definition, so always make room rather than refuse.
          overflow: 'truncateMiddle',
          // Little context is left at this point; spend it on the handoff, not on reasoning.
          disableThinking: true,
          gateToken: hold.token
        })
      } catch (e) {
        // Refused or failed to start: no request runs, so no event will end it.
        abortedHandoffs.delete(requestId)
        dropHandoffHold(hold)
        if (get().handoff?.requestId === requestId) set((s) => ({ handoff: s.handoff && { ...s.handoff, status: 'error', error: errorMessage(e) } }))
      }
    },

    cancelHandoff: () => {
      const ho = get().handoff
      if (!ho) return
      set({ handoff: null })
      // The hold leaves handoffHold, so a new handoff (which ends the current handoffHold) cannot let it go.
      const hold = handoffHold
      handoffHold = null
      if (ho.status === 'writing') {
        // The hold goes when main reports the request ended (handleEvent), not before: the model is busy until then.
        if (hold) abortedHandoffs.set(ho.requestId, hold)
        void invoke('chat:abort', ho.requestId)
        return
      }
      // Still loading: startHandoff lets go of its own hold once the gate answer or the model load has come back.
      // Nothing runs after an error, so its hold can go now.
      if (ho.status !== 'loading') hold?.release()
    },

    startRe: async (input) => {
      // The session's own model, not whichever is active now: that is the one it loads.
      const pick = useModels.getState()
      const refusal = chatBenchRefusal(input.modelId && pick.models.some((m) => m.id === input.modelId) ? input.modelId : pick.activeModelId)
      if (refusal) {
        toast(refusal)
        return null
      }
      if (isChatBusy(get()) || get().handoff) {
        toast('Wait for the current reply to finish first.')
        return null
      }
      // Skills: the system prompt lists them, so the list is read first (the session starts only when there is something to list).
      const wantSkills = input.skills ?? (!input.practice && useApp.getState().settings?.re.skills !== false)
      const openedBefore = chatOpenSeq
      const skillsSection = wantSkills ? await invoke('re:skills').then((i) => i?.section ?? '', () => '') : ''
      const skills = skillsSection !== ''
      // Function triage only where its tool is there (it can be switched off on the MCP page): the prompt names it.
      const wantTriage = input.triage ?? (!input.practice && useApp.getState().settings?.re.triage !== false)
      const triage = wantTriage && availableTools({ clone: !!input.clone, practice: !!input.practice, triage: true }).some((t) => t.qualifiedName === TRIAGE_TOOL)
      // Everything checked before the wait is checked again: a batch run or another chat may have started meanwhile.
      if (chatOpenSeq !== openedBefore) return null
      const later = useModels.getState()
      const refusalAfter = chatBenchRefusal(input.modelId && later.models.some((m) => m.id === input.modelId) ? input.modelId : later.activeModelId)
      if (refusalAfter) {
        toast(refusalAfter)
        return null
      }
      if (isChatBusy(get()) || get().handoff) {
        toast('Wait for the current reply to finish first.')
        return null
      }
      chatOpenSeq++
      // Pasted paths may keep their quotes (Explorer's "Copy as path"); the tools need them without.
      const opts = {
        ...input,
        target: unquotePath(input.target),
        ...(input.clone ? { clone: { ...input.clone, outputDir: unquotePath(input.clone.outputDir) } } : {})
      }
      const s = useApp.getState().settings
      const models = useModels.getState()
      const modelId = opts.modelId && models.models.some((m) => m.id === opts.modelId) ? opts.modelId : models.activeModelId
      // Messages go to the active model, so the session's model becomes it (loaded on send if needed).
      if (modelId) models.setActive(modelId)
      const available = availableTools({ clone: !!opts.clone, practice: !!opts.practice, skills, triage })
      const starter = [...reStarterTools(skills, triage), ...(opts.clone ? CLONE_STARTER_TOOLS : [])].flatMap((n) => {
        const t = resolveTool(available, n)
        return t ? [t.qualifiedName] : []
      })
      const now = Date.now()
      const conv: Conversation = {
        id: uid(),
        title: (opts.title ?? `${opts.clone ? 'Clone' : 'RE'}: ${baseName(opts.target)}`).slice(0, 60),
        folder: null,
        pinned: false,
        createdAt: now,
        updatedAt: now,
        modelId,
        systemPrompt: withPromptExtra(
          withSkillsSection(opts.clone ? `${withTriage(RE_SYSTEM_PROMPT, triage)}\n\n${clonePrompt(opts.clone)}` : withTriage(RE_SYSTEM_PROMPT, triage), skillsSection),
          modePromptExtra(modeDefaultsOf(modelId), 're')
        ),
        sampling: modeSampling('re', modeDefaultsOf(modelId), s?.defaultSampling ?? DEFAULT_SAMPLING),
        adapters: null,
        presetId: null,
        activeTools: starter,
        re: { target: opts.target, goal: opts.goal, collect: opts.collect, outcome: 'unrated', practice: opts.practice, clone: opts.clone, ...(skills ? { skills } : {}), ...(triage ? { triage } : {}) },
        messages: []
      }
      set({ current: conv, tokenCount: null })
      useApp.getState().setPage('chat')
      // Nothing is awaited between the busy check above and the reply starting here, so no other
      // reply can start in between. startGeneration saves the new chat on every path.
      await appendAndGenerate(conv, opts.clone ? cloneFirstMessage(opts.clone, opts.target) : reFirstMessage(opts.goal, opts.target), [])
      return conv.id
    },

    setReOutcome: (id, outcome, notes) =>
      withConversation(id, (c) => (c.re ? { ...c, re: { ...c.re, outcome, autoGraded: false, notes: notes ?? c.re.notes } } : c)),

    setReCollect: (id, collect) => withConversation(id, (c) => (c.re ? { ...c, re: { ...c.re, collect } } : c)),

    refreshTokenCount: () => {
      if (tokenTimer) clearTimeout(tokenTimer)
      const seq = ++tokenSeq
      tokenTimer = setTimeout(async () => {
        const conv = get().current
        const modelId = useModels.getState().activeModelId ?? conv?.modelId ?? null
        const inst = readyInstance(modelId)
        if (!conv || !inst) return set({ tokenCount: null })
        const tools = toolRequestFor(conv.activeTools, toolOpts(conv)) ?? null
        const wire = withoutImageData(toWire(conv.messages, conv.systemPrompt, inst.hasVision, undefined, !!conv.re, roomFor(conv, inst.contextLength)))
        const n = await invoke('chat:countTokens', inst.modelId, wire, tools).catch(
          () => null
        )
        // A slow count of an older state must not replace a newer one.
        if (seq === tokenSeq && get().current?.id === conv.id) set({ tokenCount: n })
      }, 600)
    }
  }
})

// A safety net for the turn's hold on the model gate: every way a turn ends lets it go above, but a turn with no reply,
// no tool round and no model load left after the current task (every step of a live turn is started synchronously)
// is over, so the hold goes then too rather than keeping the model from every other job.
function checkTurnIdle(): void {
  const s = useChat.getState()
  if (!turnHold || turnSteps > 0 || s.generation || s.autoLoadingModelId) return
  setTimeout(() => {
    const now = useChat.getState()
    if (turnHold && turnSteps === 0 && !now.generation && !now.autoLoadingModelId) endTurn()
  }, 0)
}
useChat.subscribe(checkTurnIdle)

// Any change of the chat being replied to (text, tool calls, the user's own edits). Its first copy was saved at the start of the turn.
useChat.subscribe((s, prev) => {
  if (s.generation && s.genConversation && prev.genConversation && s.genConversation !== prev.genConversation) saveGenSoon()
})
