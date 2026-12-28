// One open project: its conversation with the model, the agent loop, approvals, undo and diffs.
import { randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import type {
  AgentEvent,
  AgentStatus,
  AppSettings,
  ChangedFile,
  CheckResultKind,
  ContextUsage,
  DistributiveOmit,
  FileDiff,
  AgentMode,
  ModelActivity,
  ModelInfo,
  ModelModes,
  PendingPrompt,
  ProjectState,
  PromptAnswer,
  ReadOnlyMode,
  RunState,
  SavedCheckInfo,
  Step,
  StuckHelperModel,
  ReTaskInfo,
  ReviewProgress,
  ReviewReport,
  TaskRecord,
  TimelineItem,
  UndoInfo,
  WireMessage,
  WireToolCall
} from '@shared/types'
import { DEFAULT_MAX_OUTPUT_TOKENS, MAX_INSTRUCTION_CHARS, MAX_PLAN_CHARS } from '@shared/defaults'
import { appendText, contentText, imageIds } from '@shared/content'
import { dropExchange, dropReply, exchangeRange, forModel, isReadOnlyTask, requestItem, REVIEW_BUSY, undosLostWith, whyNotDelete, whyNotFixReview, whyNotRedo, whyNotReview } from '@shared/history'
import { chooseModel, CLOUD_NEEDS_YES, describeModeUse, isCloudCode, isCloudFatalCode, modeHeaders, modeOfTask, modePrompt, RENTAL_NEEDS_YES, requestSkipsThinking, shortModelName, taskSamplingFields, withApiOverride } from '@shared/modes'
import { splitThink } from '@shared/think'
import { attachedLabelOf, isImageAttachment, MAX_IMAGES_PER_MESSAGE, MAX_PDFS_PER_MESSAGE, MAX_SCREENSHOTS_PER_STEP, NO_VISION_SENTENCE, PDF_ID, type PdfAttachment } from '@shared/pdf'
import { cleanPointedList, pointedForModel, pointedLines, type PointedElement } from '@shared/pointed'
import { friendlyServerError, RE_SESSION_HEADER, ServerError, type RulzClient, type TurnResult } from '../rulz/client'
import { addDraft } from '../rulz/draft'
import { HalfWay, noBringBackText, notStarted } from '../project/bringBack'
import type { Snapshot, Snapshotter, UndonePoint } from '../project/snapshots'
import { shortStepOutput, type ProjectData, type ProjectStore } from '../project/store'
import { BackgroundCommands, commandHints, commandReport, headTail, runCommand } from './commands'
import {
  CHARS_PER_TOKEN,
  CONTEXT_SHARE,
  estimateTokens,
  fallbackSummary,
  fitMessages,
  headChars,
  MAX_TOKEN_SCALE,
  SMALL_CONTEXT,
  SUMMARY_PROMPT,
  summaryCap,
  summaryRange,
  tokenScale,
  totalTokens,
  transcript,
  trimSummary
} from './context'
import { appQuestion, formatDesktopReport, ownerReport, readWindow } from './appCheck'
import * as files from './fileTools'
import type { ToolOutcome } from './fileTools'
import { LoopGuard, type GuardTrip } from './loopGuard'
import { cutTurnContent, NoteQueue, noteMessage } from './notes'
import { describePageAction, formatPageReport, hasPageActions, pageCheckFailed, pageTarget, parsePageActions, practicePageRefusal, type PageAction, type PageReport, type PageTarget } from './pageCheck'
import { PathError, realExisting, resolveInProject, toRel } from './pathGuard'
import { dropPlanNotes, parsePlan, PLAN_TOOL, planInHistory, planNote, planResult } from './plan'
import { checkSyntax } from './syntaxCheck'
import { askTask, backgroundNote, buildPlanTask, CHECK_TASK, FIX_CHECK_SHOWN, fixCheckTask, HOW_TO_RUN_TASK, lastBackgroundNoteIn, MAX_PLAN_QUESTIONS, NO_BACKGROUND_NOTE, parsePlanReply, parseProblemsLine, parseRunLine, parseShareLine, planTask, savedChecksNote, systemPrompt } from './prompt'
import { approvalKey, askedEveryTime, classifyCommand, classifyStartCommand, needsApproval, type ActionKind } from './safety'
import { attachmentBlock, imageBlock, pdfsForPrompt, pointedPictureBlock } from './pdfNotes'
import { selectImages } from './imageMessages'
import { PdfTextCache } from '../pdf/textCache'
import { runReadPdf, type PdfTools } from './readPdf'
import { CHECK_APP_DEF, CHECK_APP_TOOL, describeCommand, describeStep, EXTRA_TOOL_DEFS, EXTRA_TOOL_NAMES, parseToolArgs, PDF_TOOL, PDF_TOOL_DEF, SAVE_CHECK_DEF, SAVE_CHECK_TOOL, serverLabel, SKILL_TOOL, SKILL_TOOL_DEF, TOOL_DEFS, TOOL_NAMES, withScreenshotOption } from './tools'
import { readSkills, runLoadSkill } from './reSkills'
import { changesBudget, collectChanges, FIX_REVIEW_SHOWN, fixReviewTask, nothingToReview, parseReview, reviewMessages, reviewNotice, reviewRequest } from './secondLook'
import { textEncoding } from '../github/secrets'
import { isPrivateByNameOnly, isSensitivePath, maskText, PACKAGE_FOLDER, privateText } from './privateText'
import {
  APP_START_WAIT_MS,
  CHECK_LIMIT_MS,
  CHECK_WAIT_MS,
  CHECKS_TOTAL_MS,
  checkInfo,
  checkTarget,
  describeCheck,
  FIX_SAVED_SHOWN,
  fixSavedChecksTask,
  isActive,
  judgeCheck,
  MAX_ACTIVE_CHECKS,
  MIN_CHECK_MS,
  newCheckId,
  packageScripts,
  pageLabel,
  parseSaveCheck,
  resultsNotice,
  startScriptKey,
  type SavedCheck
} from './savedChecks'
import { findDesktopApp, mainIsThere, savedPlaces, startsApp, usesElectron, type DesktopTarget } from '../project/desktopApp'
import { desktopCheckRunning, type CheckDesktopOptions, type DesktopReport } from '../project/desktopDriver'
import { andLater, dropNotesOf, laterTasks, MAX_UNDOS, takeBackUndo, undoInfos, usableUndos, type Notice, type UndoEntry } from './undos'
import { detectRunCommand, findLocalUrl, OPEN_PREFIX } from '../project/runApp'
import type { ReSkillSummary } from '../rulz/skills'
import { toolSummary } from '../mcp/config'
import type { ToolInfo, ToolServers } from '../mcp/toolServers'

/** Loaded tool-server tools may use at most this share of the context; the oldest are unloaded first. */
const LOADED_TOOLS_SHARE = 0.15
const DEFAULT_CTX = 32768
const MAX_STEP_OUTPUT_LIVE = 40_000
/** A skill is shown in full in its step (it is up to 64 KB), not cut like a command's output. */
const MAX_SKILL_STEP_OUTPUT = 80_000
const MAX_DIFF_BYTES = 400 * 1024
/** How many times a reply may come back as plain-text tool calls before it counts as stuck. */
const MAX_TEXT_CALLS = 3
/** This many checklist updates in a row, with no work between them, is going round in circles. */
const PLAN_ONLY_LIMIT = 4
/** Room kept for the reply below which the notes are tidied up first (or the output cap, if smaller). */
const MIN_REPLY_TOKENS = 1024
/** The smallest reply asked for when nothing more can be tidied up. */
const LAST_RESORT_REPLY_TOKENS = 256
/** How long finding out whether the model sees pictures may take before a message with pictures starts. */
const VISION_WAIT_MS = 5 * 60_000
/** How the note starts that asks the model to carry on after a reply that was too long (see finalReply). */
const CUT_OFF_NOTE = '[Note: Your last reply was cut off because it was too long.'
/** Saves are spaced further apart while a task runs: the whole project state is written each time. */
const SAVE_DELAY_MS = 1500
const SAVE_DELAY_RUNNING_MS = 5000
/** How long nothing must have run (since the last task, or since the project was opened) before its restore points are packed. */
const PACK_DELAY_MS = 60_000

/**
 * Whether a server error says the request didn't fit the model's context. Never for an OpenRouter error (`cloud_` code):
 * the answer to that is the server's own sentence, and trying again costs money.
 */
export function isContextOverflow(e: unknown): boolean {
  return e instanceof ServerError && !isCloudCode(e.code) && /exceeds? the available context|context (size|length|window)|too many tokens|prompt is too long/i.test(e.message)
}

export interface SessionDeps {
  client: RulzClient
  settings: () => AppSettings
  store: ProjectStore
  emit: (e: AgentEvent) => void
  activity: (a: ModelActivity) => void
  /** Last known model list (to tell whether the model is loaded). */
  models: () => ModelInfo[]
  refreshModels: () => void
  /** The restore-point store of the project at `root`: always the calling session's own root, never "the open project". */
  snapshotter: (kind: 'git' | 'copy' | 'auto', root: string) => Promise<Snapshotter>
  trash: (abs: string) => Promise<void>
  /** Opens a page in a hidden window (check_page), and runs its steps when given; missing where there is no Electron. */
  checkPage?: (target: PageTarget, waitMs: number, signal: AbortSignal, actions?: PageAction[], opts?: { limitMs?: number; screenshot?: boolean }) => Promise<PageReport>
  /** Tries out the project's desktop app (check_app); missing where there is no Electron. */
  checkApp?: (target: DesktopTarget, waitMs: number, signal: AbortSignal, actions?: PageAction[], opts?: Pick<CheckDesktopOptions, 'screenshot' | 'window'>) => Promise<DesktopReport>
  /** The owner's own app as "Run my app" runs it (null when it isn't this project's): the saved checks use it when it runs. */
  appRun?: () => RunState | null
  /** Tool servers set up in RulZ LLM Suite (such as REA). */
  toolServers?: Pick<ToolServers, 'configured' | 'start' | 'status' | 'find' | 'search' | 'instructions' | 'call'>
  /** Checks a file the agent has just written for syntax errors; the real check unless a test replaces it. */
  checkSyntax?: typeof checkSyntax
  /** Reads PDFs (read_pdf) and keeps the ones attached to messages; without it there is no read_pdf and no attaching. */
  pdf?: PdfTools
}

const CLOSED_MESSAGE = 'That project was closed.'
export const POINTED_NEEDS_WORDS = 'Type what I should do with the part of the page you pointed at.'
/** The stored pictures of parts of the page. */
const pointedPictures = (pointed: PointedElement[] | undefined): { id: string }[] => (pointed ?? []).flatMap((p) => (p.picture ? [{ id: p.picture }] : []))
/** What the project is busy with (see busyWith) while files and the tasks' marks change together. */
const UNDOING = 'the undo'
const BRINGING_BACK = '"Bring it back"'
/** The status line while "Second look" waits for the model's answer. */
const REVIEW_STATUS = 'Taking a second look…'

/** What can change files that a copying restore point doesn't hear of. */
const COMMAND_TOOLS = new Set(['run_command', 'start_background_command', CHECK_APP_TOOL])
/** After these the project may have become a desktop app that can be tried out (Electron was installed, say). */
const MAY_MAKE_APP = new Set(['run_command', 'check_background_command', 'write_file', 'edit_file'])
/** How long closing the project waits for an app that is being tried out to be gone (the driver itself gives up after 18 seconds). */
const APP_GONE_MS = 20_000

/** What start() takes besides the text. */
type StartOptions = {
  howToRun?: boolean
  share?: boolean
  check?: boolean
  shown?: string
  re?: ReTaskInfo
  batch?: boolean
  rentalOk?: boolean
  attachments?: PdfAttachment[]
  /** A task that only runs saved checks, without the model: their ids, empty for all. */
  savedChecks?: string[]
  /**
   * Checked against the model the task resolves, right where it does (the queue): a sentence refuses that model, and the task
   * ends with it before anything is sent. Closes the gap between the queue's own check and the model the task really uses.
   */
  modelCheck?: (choice: { model: string; rental: boolean; cloud?: true }) => string | null
  /**
   * A coding practice task (with `batch`): only the file tools in the project folder and check_page. Commands and tool
   * servers are refused whatever the approval level, tool servers are not loaded, and any other approval is denied.
   */
  practice?: boolean
  /** "Just ask" or "Plan first": the task may only read the project. The text is then what the owner typed. */
  readOnly?: ReadOnlyMode
  /** "Build this": the plan the owner approved. The text is then what the owner typed when asking for the plan. */
  approvedPlan?: string
  /** Parts of the page in the preview the owner pointed at. */
  pointed?: PointedElement[]
}

/** The mode "task:start" was given: none (build), "ask" or "plan". The phone sends a missing one as null. */
export function readOnlyArgument(value: unknown): ReadOnlyMode | undefined {
  if (value === undefined || value === null) return undefined
  if (value === 'ask' || value === 'plan') return value
  throw new Error('I can only start a normal task, "Just ask" or "Plan first".')
}

/** The only tools a "Just ask" or "Plan first" task gets (read_pdf when it is offered). A list of what is allowed, so a new tool is never in it by accident. */
const READ_ONLY_TOOLS: ReadonlySet<string> = new Set(['list_files', 'find_files', 'search_text', 'read_file', PDF_TOOL, 'ask_user'])
const MODE_NAMES: Record<ReadOnlyMode, string> = { ask: 'Just ask', plan: 'Plan first' }

const ASK_NOTICE = "This answer comes from reading your project's files. I didn't run or change anything."
const PLAN_NOTICE = 'Here is my plan. Press **Review plan** to read or change it, then let me build it.'
const LONG_PLAN_NOTICE = 'My plan was too long to keep, so its end is missing. Press **Review plan** to read or change what is there, or ask me for a shorter plan.'
const NO_PLAN_NOTICE = "I didn't get as far as a plan, so there is nothing to review. Ask me again, or try another model."

/**
 * Takes the read-only rules out of earlier requests before a new one is added. Left in, they could be read as still holding:
 * a request that got no reply is sent joined to the next one, and a summary could keep the rules without their "for this request only".
 */
function liftReadOnlyRules(messages: WireMessage[]): void {
  const rules: [string, string][] = [
    [askTask('x').slice(0, -1), '[An earlier question, which is over now:] '],
    [planTask('x').slice(0, -1), '[An earlier request for a plan, which is over now:] ']
  ]
  const lift = (text: string): string => rules.reduce((out, [rule, short]) => out.replace(rule, short), text)
  for (const m of messages) {
    if (m.role !== 'user' || !m.task) continue
    if (typeof m.content === 'string') m.content = lift(m.content)
    else m.content = m.content.map((part) => (part.type === 'text' ? { ...part, text: lift(part.text) } : part))
  }
}

/** The app's own notes to the model, in front of the text of a request. */
const withNotes = (notes: string[], text: string): string => (notes.length ? `${notes.map((n) => `[Note: ${n}]`).join('\n')}\n\n${text}` : text)

/** Earlier requests that never reached the model are told with the next one: at most this many, and this much text in all. */
const MAX_UNSENT_TOLD = 3
const MAX_UNSENT_CHARS = 4000

/** The start and end of such a note, around the request's text (cut off with a … when it is long). */
const UNSENT_START = 'The owner\'s earlier request "'
const UNSENT_END = '" never reached you, because the task ended before it was sent. It was not carried out. Do it only if the owner\'s message below asks for it.'

/** Whether a note tells of the request with this text. */
function tellsUnsent(note: string, text: string): boolean {
  if (!note.startsWith(UNSENT_START) || !note.endsWith(UNSENT_END)) return false
  const told = note.slice(UNSENT_START.length, -UNSENT_END.length)
  return told === text || (told.endsWith('…') && text.startsWith(told.slice(0, -1)))
}

/** A message's text without one of the notes in front of it (see withNotes). */
function withoutNote(text: string, note: string): string {
  const line = `[Note: ${note}]\n`
  const at = text.indexOf(line)
  if (at < 0) return text
  const before = text.slice(0, at)
  const after = text.slice(at + line.length)
  if (!after.startsWith('\n')) return before + after
  // The last note of its group: the empty line after it goes only when no note is left above it.
  return before === '' || before.endsWith('\n\n') ? before + after.slice(1) : before + after
}

/**
 * A task that only ran the saved checks, or ended before its request was sent, never spoke to the model: there is nothing
 * for it to forget, unless the next request told of it (see forgetUnsent).
 */
const neverSent = (task: TaskRecord): boolean => !!task.request?.savedChecks || !!task.unsent

/** What a coding practice task hears when it reaches for a command or an outside tool. */
export const PRACTICE_REFUSAL = "Practice tasks can't run commands or use outside tools; use the file tools in this folder."
/** The tools a coding practice task never gets: commands (and their background handles). */
const PRACTICE_REFUSED = new Set(['run_command', 'start_background_command', 'check_background_command', 'stop_background_command'])

/** Why the app asks to start the owner's app or try out its pages for the saved checks (the model's last words are not the reason). */
const SAVED_CHECKS_WHY = 'The saved checks try out features that worked before, to see whether they still work after the last change.'
const START_FOR_CHECKS_WHY = `${SAVED_CHECKS_WHY} Your app's pages need the app running, so I start it with the Run my app command and stop it afterwards.`

/** Counts the time the saved checks take, leaving out the waits that are not theirs (an approval question, installing the app's pieces). */
class Budget {
  private readonly started = Date.now()
  private pausedMs = 0
  constructor(private readonly total: number) {}
  left(): number {
    return this.total - (Date.now() - this.started - this.pausedMs)
  }
  async paused<T>(fn: () => Promise<T>): Promise<T> {
    const t = Date.now()
    try {
      return await fn()
    } finally {
      this.pausedMs += Date.now() - t
    }
  }
}

/** Waits `ms`, or less when `signal` aborts. */
function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve()
    const done = (): void => {
      clearTimeout(timer)
      signal.removeEventListener('abort', done)
      resolve()
    }
    const timer = setTimeout(done, ms)
    signal.addEventListener('abort', done, { once: true })
  })
}

/** Whether something answers at a local address (any answer counts, an error page too). */
async function answers(url: string, ms: number, signal: AbortSignal): Promise<boolean> {
  const c = new AbortController()
  const stop = (): void => c.abort()
  const timer = setTimeout(stop, ms)
  signal.addEventListener('abort', stop, { once: true })
  try {
    const r = await fetch(url, { signal: c.signal, redirect: 'manual' })
    await r.body?.cancel().catch(() => undefined)
    return true
  } catch {
    return false
  } finally {
    clearTimeout(timer)
    signal.removeEventListener('abort', stop)
  }
}

/** The owner's app, ready for the saved checks: where it answers, and how to stop it when this run started it. */
type AppForChecks = { origin: string; stop?: () => Promise<void> } | { why: string }

/** One check's verdict, with the page report when the page was opened. */
type CheckOutcome = { result: CheckResultKind; detail: string; report?: PageReport }
type CommandRisk = Extract<ReturnType<typeof classifyCommand>, { verdict: 'ask' }>['risks'][number]

/** Attached PDFs nobody uses any more are swept when a project opens, once they are this old. */
const PDF_SWEEP_AGE_MS = 24 * 60 * 60 * 1000

/** read_pdf and the other tools of the lists the model sees: with the PDF tool only when it is offered. */
const TOOLS_WITH_PDF = [...TOOL_DEFS, PDF_TOOL_DEF]
/** The tools a "Check my app" task is not given. */
const CHECK_REFUSED: ReadonlySet<string> = new Set(['write_file', 'edit_file', 'delete_path'])
/** At most this many changed files are named in the warning after a check. */
const CHECK_NAMED_FILES = 10
/** What goes between CHECK_TASK and the owner's own words when an edited check is run. */
const CHECK_EDITED = 'The owner wants this looked at in this check (it is still a check only: change nothing):'

/** What ask_user gets back in a batch task. */
/** What a model that takes over a stuck task is told first. */
export function helperNote(unloaded: string[] = []): string {
  const tools = unloaded.length ? ` These extra tools were unloaded to fit your working memory (load them again if you need them): ${unloaded.join(', ')}.` : ''
  return `[Another model worked on this task before you and got stuck: read the conversation, then try a different approach.${tools}]`
}

const UNATTENDED_ANSWER = 'Nobody is watching: this task runs unattended as part of a batch run. Decide this yourself and carry on.'

/**
 * Ends the task without counting as an error (owner chose Stop in a prompt, or pressed Stop). Its message is what the
 * model is told of the tool call that was at work then; without one, the call had not started.
 */
class StopTask extends Error {}

/** The result of a tool call that Stop ended while it ran. */
const STOPPED_MIDWAY = 'The owner stopped this while it was running, so part of it may have been done.'

/** `promise`, or a StopTask as soon as `signal` aborts (the promise is left to finish on its own, its result unused). */
function abortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(new StopTask())
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(new StopTask())
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
  })
}

/** An error whose message is already written for the owner. */
class FriendlyError extends Error {
  /** The model could not be used at all (gone, or only rentals): a batch run stops instead of failing every task. */
  constructor(
    message: string,
    readonly rental = false
  ) {
    super(message)
  }
}

/** What a task knows about LLM Suite's modes: read once before its first request and kept, so the prompt stays stable. */
interface TaskMode {
  mode: AgentMode
  /** null: an older LLM Suite (or the read failed): everything as before. */
  modes: ModelModes | null
  /** Sent with every request of the task (chat turns, summaries, /props). */
  headers: Record<string, string>
}

/** A refusal or failure the server worded for the owner: a rental that said no or lost its connection. */
const isRentalTrouble = (e: unknown): boolean =>
  e instanceof ServerError && (e.status === 409 || (e.status >= 500 && /connection to the rental/i.test(e.message)))

/** An OpenRouter error after which the same request would fail again (see CLOUD_FATAL_CODES): the task ends at once and a batch run stops. */
const isCloudFatal = (e: unknown): boolean => e instanceof ServerError && isCloudFatalCode(e.code)

/** Any error the owner has to hear in the server's words and that no request of this task may be repeated for. */
const isModelTrouble = (e: unknown): boolean => isRentalTrouble(e) || isCloudFatal(e)

function cleanContent(text: string): string {
  return splitThink(text).answer
}

function stepDetail(name: string, args: Record<string, unknown>): string | undefined {
  // Tool-server tools: the full name and arguments.
  if (name.includes('__')) return `${name} ${JSON.stringify(args)}`.slice(0, 400)
  if (name === PDF_TOOL && typeof args.path === 'string') {
    const bits = [args.path.slice(0, 200)]
    if (args.pages !== undefined && args.pages !== null && args.pages !== '') bits.push(`pages ${String(args.pages).slice(0, 40)}`)
    if (typeof args.query === 'string' && args.query.trim()) bits.push(`for "${args.query.trim().slice(0, 80)}"`)
    return bits.join(' ')
  }
  if (name === SKILL_TOOL && typeof args.name === 'string') return args.name.slice(0, 80)
  if (typeof args.command === 'string') return args.command
  if (typeof args.page === 'string') return args.page
  if (typeof args.path === 'string') return args.path
  if (typeof args.pattern === 'string') return `${args.pattern}${args.path ? ` in ${String(args.path)}` : ''}`
  if (typeof args.query === 'string') return `"${args.query}"${args.glob ? ` in ${String(args.glob)}` : ''}`
  if (typeof args.id === 'string') return args.id
  return name === 'list_files' ? '(whole project)' : undefined
}

export class ProjectSession {
  readonly background = new BackgroundCommands()
  private running = false
  private abort: AbortController | null = null
  private pending: { request: PendingPrompt; resolve: (a: PromptAnswer | null) => void } | null = null
  private allowed = new Set<string>()
  /** Tasks already described to RulZ LLM Suite as RE sessions. */
  private reDescribed = new Set<string>()
  /** Index in data.messages of the current task's first message. */
  private taskStart = 0
  /** See taskToolRounds. */
  private toolRounds = 0
  private saveTimer: NodeJS.Timeout | null = null
  private packTimer: NodeJS.Timeout | null = null
  /** Has the restore points being packed, or packed last. */
  private packer: Snapshotter | null = null
  /** What read_pdf has read of the last PDFs. */
  private readonly pdfTexts = new PdfTextCache()
  private statusNow: AgentStatus = { phase: 'idle' }
  /** Real tokens per estimated token, learnt from the server's counts (see tokenScale). */
  private scale = 1
  /** The model `scale` was learnt on: a task on another model starts again from 1. */
  private scaleModel: string | null = null
  private warnedSmallContext = false
  /** Tool servers set up in RulZ LLM Suite, read at the start of each task. */
  private extraServers: string[] = []
  /** Tool-server tools the model has loaded, in the order they are sent. */
  private loaded = new Map<string, ToolInfo>()
  /** When each was last asked for (a counter): the one asked for longest ago is unloaded first. */
  private askedFor = new Map<string, number>()
  private askCount = 0
  /** The connected tool servers' advice, as the system prompt has it (see readServerAdvice). */
  private serverAdvice: { server: string; text: string }[] = []
  private nCtx = DEFAULT_CTX
  /** Notes the owner writes while the task runs. */
  private notes = new NoteQueue()
  /** Undos whose saved files are not there now: no button until the project is opened again, but the entry stays. */
  private lostUndos = new Set<string>()
  /** Git was not found when the project was opened: no button either, but nothing is lost. */
  private noGit = false
  /** Set while Undo, Redo or Delete change the project or its history, so nothing else starts meanwhile. */
  private busy: string | null = null
  /** True while "Run again" puts files back (see restoring). */
  private redoUndoing = false
  /** Ends the second look going on (its own Stop; task:stop is for tasks). */
  private reviewAbort: AbortController | null = null
  /** The second look going on, as the window shows it; null between them. */
  private reviewProgress: ReviewProgress | null = null
  /** Set by close(): a closed session refuses every operation (its project may already be another one's). */
  private closed = false
  /** The background-commands note last put into the history (it goes in only when it changes). */
  private lastBackgroundNote = ''
  /** The running task, whose checklist is repeated to the model when the call that held it is tidied away. */
  private current: TaskRecord | null = null
  /** True while a batch run's task runs: nobody is watching, so nothing may wait for a person (see ask). */
  private unattended = false
  /** Batch task started with the owner's yes to use a rental's model. */
  private rentalOk = false
  /** The running task is a coding practice task (StartOptions.practice): no commands, no tool servers. */
  private practiceOnly = false
  /** The running task's mode settings (see TaskMode); null between tasks. */
  private taskMode: TaskMode | null = null
  /**
   * The model the running task uses now: the settings model at the start, another one after "Get help from another model".
   * Task-local: the settings are never changed, so the next task resolves its model as usual. Null between tasks.
   */
  private taskModel: { model: string; rental: boolean; cloud: boolean } | null = null
  /** Set when the running task switched models: its RE recording stopped there, so a training sample never mixes models. */
  private recordingStopped = false
  /** The running task's model check (StartOptions.modelCheck); null between tasks. */
  private modelCheck: StartOptions['modelCheck'] | null = null
  /** See lastErrorRetryable. */
  private errorRetryable = false
  /** See endedStuck. */
  private stuckEnd = false
  /** A save failed and the owner was told; cleared by the next save that works, so each run of failures is told once. */
  private saveFailedTold = false
  /** Set when the server refused the last task's requests for a rental (a batch run stops on it). */
  private refusal: string | null = null
  /** The refusal was a fatal OpenRouter error (a batch run keeps that task pending, since it never got its try). */
  private refusalCloud = false
  /** The project's attached PDFs for the running task's system prompt: read once at the start and kept, so the prompt stays stable. */
  private taskPdfs: PdfAttachment[] = []
  /** The running task's model can see pictures (llama-server's /props, read once at the start with the context length); false between tasks and when unknown. */
  private taskVision = false
  /** Page screenshots taken by the current model step (at most MAX_SCREENSHOTS_PER_STEP). */
  private shotsThisStep = 0
  /** True while a "Check my app" task runs: the tools that change files are not offered and are refused. */
  private checking = false
  /** Set while a "Just ask" or "Plan first" task runs: it gets the reading tools only. */
  private readOnly: ReadOnlyMode | null = null
  /** Questions the running "Plan first" task has asked (at most MAX_PLAN_QUESTIONS). */
  private planQuestions = 0
  /** The RE skills of the running task (its `re.skills` is set): read once at the start and kept, so the prompt and the tools stay stable. Empty: none. */
  private taskSkills: ReSkillSummary[] = []
  /** Background commands started during a "Check my app" task: stopped when it ends, since a check must leave nothing behind. */
  private checkBackgroundIds = new Set<string>()
  /** check_app is in the running task's tools. Only ever turned on during a task: each change makes the server read the whole request again. */
  private appOffered = false
  /** The try-out of the desktop app going on: close() waits for it. */
  private appCheck: Promise<unknown> | null = null
  /** The app is being built for a try-out: a copy of it started now would run on files that are being replaced. */
  buildingApp = false
  /** The saved checks started running in this task (their page steps may change files, and a copy restore point can't see that). */
  private checksStarted = false
  /** The running task ended because the model's replies kept getting cut off (told with task-end, for the queue). */
  private endCutOff = false
  /** What the running task's saved checks found (told with task-end, for the queue); null when none ran. */
  private endChecks: { works: number; broken: number; couldNotRun: number } | null = null

  constructor(
    public data: ProjectData,
    private readonly deps: SessionDeps
  ) {
    if (data.undos !== undefined) data.undos = usableUndos(data)
  }

  get root(): string {
    return this.data.path
  }

  get isRunning(): boolean {
    return this.running
  }

  /** A second look is going: not a task, but the model is at work. Over before the last broadcast about it. */
  get isReviewing(): boolean {
    return this.reviewProgress !== null
  }

  /** What Undo, Redo or Delete is doing now ("the undo"), or null. A project is not closed while this is set. */
  get busyWith(): string | null {
    return this.busy
  }

  /**
   * True while an undo (also the one of "Run again"), or bringing one back, is at work. The files change before the
   * project is saved with it, so the app should not end in between.
   */
  get restoring(): boolean {
    return this.busy === UNDOING || this.busy === BRINGING_BACK || this.redoUndoing
  }

  /** True once close() has been called. */
  get isClosed(): boolean {
    return this.closed
  }

  /** From now on every operation is refused; called as soon as the project is let go, before its app has stopped. */
  markClosed(): void {
    this.closed = true
  }

  /** Why the last task's requests were refused or cut off for a rental, in the server's words (null when they were not). */
  get modelRefusal(): string | null {
    return this.refusal
  }

  /** True when `modelRefusal` is a fatal OpenRouter error: the same request would fail again, so a batch run stops and leaves the task pending. */
  get modelRefusalIsCloud(): boolean {
    return this.refusal !== null && this.refusalCloud
  }

  /**
   * The last task ended in an error that was not the request's doing (the server, the connection, a rental or OpenRouter
   * refusing, the model unusable): the queue runs that request again on Start instead of skipping it.
   */
  get lastErrorRetryable(): boolean {
    return this.errorRetryable
  }

  /** The last task was a batch or practice task that ended because the model got stuck (going round in circles, or the step limit): that is the model's doing. */
  get endedStuck(): boolean {
    return this.stuckEnd
  }

  /** How many replies of the running (or else the last) task called tools, counted as they come: tidying up the history doesn't change it. */
  get taskToolRounds(): number {
    return this.toolRounds
  }

  state(name: string, lastOpened: number): ProjectState {
    return {
      project: { path: this.root, name, lastOpened },
      timeline: this.data.timeline,
      tasks: this.data.tasks,
      running: this.running,
      prompt: this.pending?.request ?? null,
      runCommand: this.data.runCommand,
      memory: this.data.memory,
      context: this.data.context,
      notes: this.notes.pending,
      reviewing: this.reviewProgress,
      undos: this.undosShown()
    }
  }

  /** Saves the owner's "Things to always remember"; the next request includes them. */
  async setMemory(text: string): Promise<void> {
    this.data.memory = text.trim().slice(0, MAX_INSTRUCTION_CHARS)
    await this.saveNow()
  }

  get status(): AgentStatus {
    return this.statusNow
  }

  // ---------- events ----------

  private emit(e: DistributiveOmit<AgentEvent, 'projectPath'>): void {
    this.deps.emit({ ...e, projectPath: this.root } as AgentEvent)
  }

  private setStatus(status: AgentStatus): void {
    this.statusNow = status
    this.emit({ type: 'status', status })
  }

  private addItem(item: TimelineItem): void {
    this.data.timeline.push(item)
    this.emit({ type: 'item', item })
    this.scheduleSave()
  }

  private notice(text: string, tone: 'info' | 'ok' | 'warn' | 'error', taskId?: string, reveal?: string, fixCheck?: boolean): string {
    const id = randomUUID()
    this.addItem({ id, kind: 'notice', text, tone, taskId, ...(reveal ? { reveal } : {}), ...(fixCheck ? { fixCheck } : {}) })
    return id
  }

  private addStep(task: TaskRecord, step: Omit<Step, 'id' | 'taskId'>): Step {
    const full: Step = { ...step, id: randomUUID(), taskId: task.id }
    task.steps.push(full)
    this.emit({ type: 'step', step: full })
    return full
  }

  private updateStep(step: Step, patch: Partial<Step>): void {
    Object.assign(step, patch)
    this.emit({ type: 'step', step: { ...step } })
    this.scheduleSave()
  }

  private scheduleSave(): void {
    if (this.saveTimer) return
    this.saveTimer = setTimeout(
      () => {
        this.saveTimer = null
        void this.saveNow().catch((e) => this.tellSaveFailed(e))
      },
      this.running ? SAVE_DELAY_RUNNING_MS : SAVE_DELAY_MS
    )
  }

  async saveNow(): Promise<void> {
    if (this.saveTimer) clearTimeout(this.saveTimer)
    this.saveTimer = null
    await this.deps.store.save(this.data)
    this.saveFailedTold = false
  }

  /** Packs the restore points once nothing has run for a while; anything that uses them meanwhile goes first (see Snapshotter.pack). */
  packLater(): void {
    if (this.packTimer) clearTimeout(this.packTimer)
    this.packTimer = null
    if (this.closed) return
    this.packTimer = setTimeout(() => {
      this.packTimer = null
      // The end of a task asks again.
      if (this.running) return
      if (this.busy) return this.packLater()
      void this.deps
        .snapshotter('auto', this.root)
        .then((snap) => {
          if (this.closed || this.running || this.busy) return
          this.packer = snap
          return snap.pack?.()
        })
        // It only saves room.
        .catch(() => undefined)
    }, PACK_DELAY_MS)
    this.packTimer.unref()
  }

  /** A save nobody waits for failed: the conversation says so once, until a save works again. */
  tellSaveFailed(e: unknown): void {
    if (this.saveFailedTold || this.closed) return
    // Set first: the notice asks for a save itself.
    this.saveFailedTold = true
    this.notice(
      `I couldn't save this project (${e instanceof Error ? e.message : String(e)}). Check that the disk isn't full. Until saving works again, new messages, tasks and restore points are lost when the app closes.`,
      'warn'
    )
  }

  // ---------- public actions ----------

  /**
   * Runs `fn` with nothing else allowed to start meanwhile: Undo resets the project's files, and a
   * task (from this window or the phone) starting during it would work on files being put back.
   */
  private async exclusive<T>(what: string, fn: () => Promise<T>): Promise<T> {
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    if (this.busy) throw new Error(`Wait for ${this.busy} to finish first.`)
    this.busy = what
    try {
      return await fn()
    } finally {
      this.busy = null
    }
  }

  /** A notice in the conversation from outside a task (the queue): saved with the project. */
  postNotice(text: string, tone: 'info' | 'ok' | 'warn' | 'error', taskId?: string): void {
    if (this.closed) return
    this.notice(text, tone, taskId)
  }

  /** `shown` is what the conversation shows when the model gets a longer text (e.g. "Fix this"). */
  start(text: string, opts: StartOptions = {}): void {
    this.begin(text, opts, false)
  }

  /** `inExclusive`: called from inside exclusive() (Redo), which holds `busy` itself until the task has started. */
  private begin(text: string, opts: StartOptions, inExclusive: boolean): void {
    const trimmed = text.trim()
    // PDFs are only ever attached to the message that starts a task (a note sent while a task runs has none).
    const pdfs = opts.attachments?.length ? opts.attachments : []
    const { readOnly, approvedPlan } = opts
    // What the model gets of a picture is found out anew by each task.
    const pointed = cleanPointedList(opts.pointed).map(({ textOnly: _, ...p }): PointedElement => p)
    if (!trimmed && !pdfs.length && !approvedPlan) {
      if (pointed.length) throw new Error(POINTED_NEEDS_WORDS)
      return
    }
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    if (this.running) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    if (this.busy && !inExclusive) throw new Error(`Wait for ${this.busy} to finish first.`)
    if (pdfs.some((p) => this.removingPdfs.has(p.id))) throw new Error('One of the attached PDFs is being removed. Attach it again.')
    // Checking the attachments takes a moment, and one may have been removed meanwhile. (Redo has done its own checks, and
    // must not fail here: the request it replaces is already out of the history.)
    if (!inExclusive && pdfs.some((p) => this.deps.pdf?.attachments.wasRemoved(this.root, p.id))) throw new Error('One of the attached files was removed. Send the message again without it, or attach it again.')
    const visible = opts.shown?.trim() || trimmed || attachedLabelOf(pdfs)
    const title = visible.split('\n')[0].slice(0, 80) + (visible.split('\n')[0].length > 80 ? '…' : '')
    const task: TaskRecord = { id: randomUUID(), title: opts.howToRun ? 'Finding out how to run the app' : title, startedAt: Date.now(), outcome: 'running', steps: [], files: [], unsent: true }
    // It can't change anything: Undo never has anything to put back for it, even if the app is closed while it runs.
    if (readOnly) task.unchanged = true
    if (opts.howToRun || opts.share || opts.check || opts.savedChecks || readOnly || approvedPlan || visible !== trimmed || pdfs.length || pointed.length) {
      task.request = {
        text: trimmed,
        howToRun: opts.howToRun,
        share: opts.share,
        check: opts.check,
        ...(pdfs.length ? { attachments: pdfs.map((p) => p.id) } : {}),
        ...(opts.savedChecks ? { savedChecks: [...opts.savedChecks] } : {}),
        ...(readOnly ? { readOnly } : {}),
        ...(approvedPlan ? { approvedPlan } : {}),
        ...(pointed.length ? { pointed } : {})
      }
    }
    if (opts.batch) task.unattended = true
    if (opts.re) task.re = { ...opts.re, practice: opts.re.practice && { taskId: opts.re.practice.taskId, family: opts.re.practice.family, tier: opts.re.practice.tier } }
    const item: TimelineItem = {
      id: randomUUID(),
      kind: 'user',
      text: opts.howToRun ? 'How do I run this app?' : visible,
      ...(readOnly ? { mode: readOnly } : approvedPlan ? { mode: 'build' as const } : {}),
      taskId: task.id,
      ...(pdfs.length ? { attachments: pdfs.map((p) => ({ ...p })) } : {}),
      ...(pointed.length ? { pointed } : {})
    }
    // The earlier tasks' step outputs are shortened to what the saved file keeps of them anyway: at full length they
    // piled up for as long as the project stayed open, until a phone could no longer take the project's state.
    for (const t of this.data.tasks) for (const s of t.steps) if (s.output) s.output = shortStepOutput(s.output)
    this.data.tasks.push(task)
    this.data.timeline.push(item)
    if (pdfs.length) this.deps.pdf?.attachments.taken(pdfs.map((p) => p.id))
    this.running = true
    this.toolRounds = 0
    this.unattended = opts.batch === true
    this.practiceOnly = opts.batch === true && opts.practice === true
    this.modelCheck = opts.modelCheck ?? null
    this.errorRetryable = false
    this.stuckEnd = false
    this.rentalOk = opts.batch === true && opts.rentalOk === true
    this.refusal = null
    this.refusalCloud = false
    this.taskMode = null
    this.abort = new AbortController()
    this.emit({ type: 'task-start', task, item })
    if (!readOnly) this.setUndos([])
    void this.run(task, trimmed, opts.howToRun ?? false, opts.share ?? false, pdfs, opts.check ?? false, opts.savedChecks)
  }

  /**
   * "Build this": a normal task with the request of the "Plan first" task `taskId`, its attachments and the plan as the
   * owner approved it (perhaps changed). `ready` is called right before the start, after every wait, and may refuse it.
   */
  async buildPlan(taskId: unknown, plan: unknown, ready?: () => void): Promise<void> {
    // Checked again after the wait below: the project may have moved on meanwhile.
    const find = (): { task: TaskRecord; approved: string } => {
      if (this.closed) throw new Error(CLOSED_MESSAGE)
      const task = this.data.tasks.find((t) => t.id === taskId)
      if (task?.request?.readOnly !== 'plan') throw new Error('That was not a "Plan first" request, so there is no plan to build.')
      if (!task.proposal) throw new Error('That request ended without a plan, so there is nothing to build.')
      // Deleting or redoing a request takes all of it out of the conversation: its plan no longer counts.
      if (!this.data.timeline.some((i) => i.taskId === task.id)) {
        throw new Error('That request was deleted or replaced, so its plan no longer counts. Ask for a new plan.')
      }
      if (typeof plan !== 'string') throw new Error('The plan must be text.')
      const approved = plan.trim()
      if (!approved) throw new Error('The plan is empty. Write what I should build, or close the box.')
      if (approved.length > MAX_PLAN_CHARS) throw new Error(`The plan is too long: it can be ${MAX_PLAN_CHARS.toLocaleString('en-US')} characters at most. Make it shorter.`)
      if (this.running) throw new Error('A task is already running. Wait for it to finish or press Stop.')
      if (this.busy) throw new Error(`Wait for ${this.busy} to finish first.`)
      return { task, approved }
    }
    const { task } = find()
    if (this.pdfsOfTask(task.id).some(isImageAttachment)) await this.requireVision()
    const { approved } = find()
    ready?.()
    this.start(task.request!.text, { approvedPlan: approved, shown: requestItem(this.data.timeline, task.id)?.text, attachments: this.pdfsOfTask(task.id), pointed: requestItem(this.data.timeline, task.id)?.pointed })
  }

  // ---------- attached PDFs ----------

  /**
   * The attachments a message asks for, checked: a list of ids (at most 10), each one an attachment of this project.
   * Duplicates are dropped. Throws a sentence for the owner when anything is wrong.
   */
  async attachmentsFor(ids: unknown): Promise<PdfAttachment[]> {
    if (ids === undefined || ids === null) return []
    if (!Array.isArray(ids) || ids.some((id) => typeof id !== 'string')) throw new Error('The attached files must be sent as a list of ids.')
    const unique = [...new Set(ids as string[])]
    if (!unique.length) return []
    const store = this.deps.pdf?.attachments
    if (!store) throw new Error('Attaching PDFs is not available here.')
    if (unique.length > MAX_PDFS_PER_MESSAGE + MAX_IMAGES_PER_MESSAGE) throw new Error(`At most ${MAX_PDFS_PER_MESSAGE} PDFs and ${MAX_IMAGES_PER_MESSAGE} images can be attached to one message.`)
    if (unique.some((id) => !PDF_ID.test(id))) throw new Error('One of the attached files is not known here. Attach it again.')
    const known = new Map((await store.list(this.root)).map((a) => [a.id, a]))
    const out: PdfAttachment[] = []
    for (const id of unique) {
      const a = known.get(id)
      // A page screenshot belongs to the task that took it: it can not be attached to a message.
      if (!a || a.kind === 'screenshot') throw new Error('One of the attached files is not known here (it may have been removed). Attach it again.')
      out.push(a)
    }
    if (out.filter((a) => !a.kind).length > MAX_PDFS_PER_MESSAGE) throw new Error(`At most ${MAX_PDFS_PER_MESSAGE} PDFs can be attached to one message.`)
    if (out.filter(isImageAttachment).length > MAX_IMAGES_PER_MESSAGE) throw new Error(`At most ${MAX_IMAGES_PER_MESSAGE} images can be attached to one message.`)
    return out
  }

  /** Every attachment id a message of this project uses, waiting in the queue or sent: attached to it, a part of the page, or a picture marker in the history (a page screenshot). */
  private usedPdfIds(): Set<string> {
    const ids = new Set<string>()
    for (const i of this.data.timeline) if (i.kind === 'user') for (const a of [...(i.attachments ?? []), ...pointedPictures(i.pointed)]) ids.add(a.id)
    for (const q of this.data.queue ?? []) for (const a of pointedPictures(q.pointed)) ids.add(a.id)
    for (const id of imageIds(this.data.messages)) ids.add(id)
    return ids
  }

  /**
   * Whether the model in use can see pictures, asked before a message with pictures starts (the model is loaded for it, as the task
   * would). Throws the sentence the owner is told when it cannot. A model whose properties cannot be read now is not refused here:
   * the task itself reports that, and refuses pictures too when it still does not know.
   */
  async requireVision(): Promise<void> {
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    const choice = this.resolveModel()
    const headers = modeHeaders('coding', choice.rental, !!choice.cloud)
    let props: Awaited<ReturnType<RulzClient['modelProps']>>
    try {
      // Always asked anew: the model may have been reloaded with or without a vision projector since the properties were read.
      // The message is not sent yet and nothing can be stopped, so this waits a few minutes at most; the task itself waits longer.
      props = await this.deps.client.modelProps(choice.model, AbortSignal.timeout(VISION_WAIT_MS), headers, true)
    } catch {
      return
    }
    if (!props.vision) throw new Error(NO_VISION_SENTENCE)
  }

  /** Attachments being removed right now: a message that would use one does not start. */
  private removingPdfs = new Set<string>()

  /** Removes an attachment that was never sent. One a message uses is refused. */
  async removePdf(id: unknown): Promise<void> {
    if (typeof id !== 'string' || !PDF_ID.test(id)) throw new Error('That PDF is not known here.')
    if (this.usedPdfIds().has(id)) throw new Error('That PDF belongs to a message. Delete the message to remove it.')
    if (this.removingPdfs.has(id)) throw new Error('That PDF is being removed.')
    this.removingPdfs.add(id)
    try {
      await this.deps.pdf?.attachments.remove(this.root, id)
    } finally {
      this.removingPdfs.delete(id)
    }
  }

  /** The PDFs of a task's request message. */
  private pdfsOfTask(taskId: string): PdfAttachment[] {
    return this.data.timeline.flatMap((i) => (i.kind === 'user' && i.taskId === taskId ? (i.attachments ?? []) : []))
  }

  /** The pictures of the parts of the page that came with a task's request and with the answers to its questions. */
  private pointedPicturesOfTask(taskId: string): { id: string }[] {
    return this.data.timeline.flatMap((i) => (i.kind === 'user' && i.taskId === taskId ? pointedPictures(i.pointed) : []))
  }

  /** The queue let go of a request: the pictures of its parts of the page go, unless a message still uses them. */
  async releasePointed(pointed: PointedElement[]): Promise<void> {
    await this.releasePdfs(pointedPictures(pointed))
  }

  /**
   * Which pictures of the pointed parts go to the model: only when it sees pictures, and only as many as still fit in one
   * message after the owner's own. The others are marked, so the conversation says that only their text went.
   */
  private async picturesOfPointed(task: TaskRecord, room: number): Promise<{ number: number; id: string }[]> {
    const pointed = task.request?.pointed ?? []
    const out: { number: number; id: string }[] = []
    const marked: PointedElement[] = []
    for (const [i, p] of pointed.entries()) {
      const goes = !!p.picture && this.taskVision && out.length < room && !!(await this.deps.pdf?.attachments.readImage(this.root, p.picture))
      if (goes) out.push({ number: i + 1, id: p.picture! })
      marked.push(p.picture && !goes ? { ...p, textOnly: true } : p)
    }
    const item = requestItem(this.data.timeline, task.id)
    if (item && marked.some((p) => p.textOnly)) {
      item.pointed = marked
      this.emit({ type: 'item', item: { ...item } })
    }
    return out
  }

  /** Removes these attachments (PDFs, pictures, screenshots) from disk, except any that a remaining message still uses. */
  private async releasePdfs(list: { id: string }[]): Promise<void> {
    const store = this.deps.pdf?.attachments
    if (!store || !list.length) return
    const used = this.usedPdfIds()
    for (const a of new Set(list.map((p) => p.id))) if (!used.has(a)) await store.remove(this.root, a).catch(() => undefined)
  }

  /** The pictures in a task's part of the history (page screenshots, and the pictures of its request), by id. */
  private imagesOfExchange(taskId: string): { id: string }[] {
    const range = exchangeRange(this.data.messages, taskId)
    return range ? imageIds(this.data.messages.slice(range.from, range.to)).map((id) => ({ id })) : []
  }

  /** Clears out what no message uses and is older than a day, and half-uploaded files; run when the project opens. */
  async sweepPdfs(): Promise<void> {
    await this.deps.pdf?.attachments.sweep(this.root, this.usedPdfIds(), PDF_SWEEP_AGE_MS).catch(() => undefined)
  }

  /** True while check_page and check_app can bring back a screenshot: the model sees pictures, the pictures can be stored, and this is not a "Check my app", read-only or practice task. */
  private screenshotsOffered(): boolean {
    return this.taskVision && !!this.deps.pdf && !this.checking && !this.readOnly && !this.current?.re?.practice
  }

  /** True while the PDF tool is offered: PDF reading is set up and this is not a practice task. */
  private pdfOffered(): boolean {
    return !!this.deps.pdf && !this.current?.re?.practice
  }

  /** True while load_skill is offered: the running task has RE skills (its list was read when it started). */
  private skillsOffered(): boolean {
    return this.taskSkills.length > 0
  }

  /**
   * Reads the RE skills for a task that has them (`re.skills`, decided when it was started and never changed). Kept for
   * the whole task. An analyse or clone task whose skills cannot be read now quietly goes without; a practice task
   * does not run without skills it was started with (its result would not be comparable), so it fails with the reason.
   */
  private async readTaskSkills(task: TaskRecord, signal: AbortSignal): Promise<void> {
    this.taskSkills = []
    if (!task.re?.skills) return
    const r = await abortable(readSkills(this.deps.client), signal)
    if (r.ok && r.skills.length) this.taskSkills = r.skills
    else if (task.re.practice) throw new FriendlyError(`This practice task was started with skills, but they cannot be offered now. ${r.ok ? 'RulZ LLM Suite has no skills.' : r.reason}`)
  }

  stop(): void {
    this.abort?.abort()
  }

  /** A note for the running task; it goes in before the next step, or at once with `interrupt`. */
  addNote(text: string, interrupt = false): void {
    if (!this.running) throw new Error('No task is running, so send this as a new task instead.')
    if (!this.notes.add(text, interrupt)) return
    this.emit({ type: 'notes', notes: this.notes.pending })
  }

  cancelNote(id: string): void {
    if (this.notes.cancel(id)) this.emit({ type: 'notes', notes: this.notes.pending })
  }

  /** Cuts the model's current reply short so waiting notes apply now. */
  interrupt(): void {
    if (this.notes.size) this.notes.interrupt()
  }

  answer(promptId: string, answer: PromptAnswer): void {
    if (this.pending?.request.id === promptId) this.pending.resolve(answer)
  }

  /** Stops every background command the tasks started (coding practice does this before grading a folder). */
  stopBackgroundCommands(): Promise<void> {
    return this.background.stopAll()
  }

  async close(): Promise<void> {
    this.closed = true
    this.stop()
    // Not waited for: its answer is of no use any more, and the model may take minutes.
    this.reviewAbort?.abort()
    if (this.appCheck) {
      let timer: NodeJS.Timeout | undefined
      await Promise.race([this.appCheck, new Promise((r) => (timer = setTimeout(r, APP_GONE_MS)))]).catch(() => undefined)
      clearTimeout(timer)
    }
    if (this.packTimer) clearTimeout(this.packTimer)
    this.pdfTexts.clear()
    const packingEnded = this.packer?.stopPacking?.()
    await this.background.stopAll()
    await this.saveNow()
    // Last: a git that doesn't end takes longer than the app waits when it quits, and the save must not be lost for it.
    await packingEnded
  }

  canUndo(): TaskRecord | undefined {
    // Tasks marked `unchanged` are deliberately not skipped here (the window's button does): the phone app has its own
    // copy of this rule and calls undo without an id, so both must keep picking the same task.
    // The newest task that can still be undone; if it has no restore point there is nothing for this button
    // (going back past it would also wipe its work). History can still go back to an older task.
    // "Just ask" and "Plan first" are passed over: they cannot have changed anything.
    const last = [...this.data.tasks].reverse().find((t) => !t.undone && t.outcome !== 'running' && !isReadOnlyTask(t))
    return last?.snapshot ? last : undefined
  }

  /** "Undo last task" with no id; History's "Go back to before this" with one (that task and every later one are undone). */
  undo(taskId?: string, prepare?: () => Promise<void>): Promise<void> {
    // `prepare` (stopping the running app) runs inside the reservation: a project switch during it is refused.
    return this.exclusive(UNDOING, async () => {
      await prepare?.()
      await this.undoNow(taskId)
    })
  }

  /** `again`: the request is about to be run again, so there is nothing to bring back. */
  private async undoNow(taskId?: string, again = false): Promise<void> {
    if (this.running) throw new Error('Wait for the current task to finish (or press Stop) before undoing.')
    const target = taskId ? this.data.tasks.find((t) => t.id === taskId) : this.canUndo()
    if (!target) throw new Error('There is nothing to undo.')
    if (target.undone) throw new Error(`"${target.title}" is already undone.`)
    if (isReadOnlyTask(target)) throw new Error(`"${target.title}" only read your project, so there is nothing to undo.`)
    if (!target.snapshot) throw new Error(`There is no restore point from before "${target.title}", so the project can't go back to it.`)
    const tasks = this.data.tasks.slice(this.data.tasks.indexOf(target)).filter((t) => !t.undone && t.outcome !== 'running')
    // A git restore point holds the whole project, so going back to it is enough. Copied files only
    // hold what each task changed, so each later task is put back in turn, newest first.
    // Read-only tasks have no restore point and nothing to put back.
    const restores = target.snapshot.kind === 'git' ? [target] : tasks.filter((t) => !isReadOnlyTask(t)).reverse()
    const missing = restores.find((t) => !t.snapshot)
    if (missing) throw new Error(`There is no restore point from before "${missing.title}", so the project can't go back past it.`)
    // Running programs can hold files open.
    await this.background.stopAll()
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    let point: UndonePoint | null = null
    for (const t of restores) {
      const snap = await this.deps.snapshotter(t.snapshot!.kind, this.root)
      point = await snap.restore(t.snapshot!, t.title)
    }
    for (const t of tasks) t.undone = true
    const gone = new Set(tasks.map((t) => t.id))
    const checks = this.undoChecks(gone)
    // A second look was at work that is not there any more.
    const reviews = tasks.flatMap((t) => (t.review ? [{ task: t.id, report: t.review }] : []))
    for (const t of tasks) delete t.review
    const isGone = (i: TimelineItem): i is Notice => i.kind === 'notice' && !!i.review && !!i.taskId && gone.has(i.taskId)
    const notices = this.data.timeline.flatMap((item, k, all) => (isGone(item) ? [{ item, after: all[k - 1]?.id ?? null }] : []))
    this.data.timeline = this.data.timeline.filter((i) => !isGone(i))
    // Tasks that changed nothing are marked undone with the rest, but there is nothing to say about them.
    const later = laterTasks(tasks, target.id)
    const note =
      (taskId && later.length
        ? `The owner used History to go back, so the project files are back to how they were before the task "${target.title}"` +
          ` (the later tasks ${later.join(', ')} were undone too)`
        : `The owner clicked "Undo last task", so the project files are back to how they were before the task "${target.title}"`) +
      '. Everything those tasks created or changed is gone; check the files again before relying on earlier results.'
    this.data.notes.push(note)
    // Without git, only the files the agent changed with its file tools were copied aside.
    const copied = target.snapshot.kind === 'copy' ? " Changes made by commands aren't covered without Git for Windows, so check those files." : ''
    const notice = this.notice(
      `Undone: "${target.title}"${andLater(later)}. The project is back to how it was before that task.${copied}`,
      'ok',
      target.id
    )
    // Without a way back over this undo there is none to the older ones either: the files are not as after those any
    // more. (What git saved of them stays, as it always did, so it can still be recovered by hand.)
    const list: UndoEntry[] =
      point && !again
        ? [...(this.data.undos ?? []), { point, notice, title: target.title, tasks: tasks.map((t) => t.id), last: this.data.tasks.at(-1)!.id, note, ...checks, reviews, notices }]
        : []
    // In this order: with the new button and the old tasks, "Undo last task" would be about the task just undone.
    this.emit({ type: 'tasks', tasks: this.data.tasks })
    this.setUndos(list.slice(-MAX_UNDOS))
    await this.saveNow()
    await this.forgetUndos(list.slice(0, -MAX_UNDOS))
  }

  /** What "Bring it back" can return, for the window: also when that can't be done now, for the warning before a delete. */
  private undosShown(): UndoInfo[] {
    const list = this.data.undos ?? []
    const infos = undoInfos(list, this.data.tasks)
    if (list.length && this.lostUndos.has(list.at(-1)!.point.id)) return infos.map((u) => ({ ...u, lost: true }))
    return this.noGit ? infos.map((u) => ({ ...u, noGit: true })) : infos
  }

  private setUndos(list: UndoEntry[]): void {
    if (!list.length && !this.data.undos?.length) return
    this.data.undos = list
    this.emit({ type: 'undos', undos: this.undosShown() })
  }

  /** Lets git go of undos that are off the list for good. It only keeps them longer if that fails. */
  private async forgetUndos(list: UndoEntry[]): Promise<void> {
    if (!list.length) return
    const snap = await this.deps.snapshotter('git', this.root)
    for (const u of list) await snap.forgetUndone?.(u.point).catch(() => undefined)
  }

  /** The button goes, until the project is opened again (the cause may be gone by then, so the entry stays). */
  private hideUndo(undo: UndoEntry): void {
    this.lostUndos.add(undo.point.id)
    this.emit({ type: 'undos', undos: this.undosShown() })
  }

  /** Takes the button away when git, or what it saved for the newest undo, is not there. Run when the project opens. */
  async checkUndos(): Promise<void> {
    const newest = this.data.undos?.at(-1)
    if (!newest) return
    // When git can't tell, the button stays and a press says why it doesn't work.
    const there = await this.deps
      .snapshotter('auto', this.root)
      .then((snap) => (snap.hasUndone ? snap.hasUndone(newest.point) : null))
      .catch(() => true)
    if (this.closed) return
    if (there === false) this.hideUndo(newest)
    else if (this.noGit !== (there === null)) {
      this.noGit = there === null
      this.emit({ type: 'undos', undos: this.undosShown() })
    }
  }

  /** The undo whose notice this is, when it is the one that can be brought back now. */
  private undoOf(notice: unknown): UndoEntry {
    const list = this.data.undos ?? []
    const undo = list.find((u) => u.notice === notice)
    if (!undo) {
      const at = this.data.timeline.findIndex((i) => i.id === notice)
      const started = at >= 0 && this.data.timeline.slice(at).some((i) => i.kind === 'user' && !i.note && i.mode !== 'ask' && i.mode !== 'plan')
      throw new Error(
        started
          ? "A task that can change your files has started since that undo, so I can't bring its work back safely. Nothing was changed."
          : "That undo can't be brought back any more. Nothing was changed."
      )
    }
    if (this.running) throw new Error('Wait for the current task to finish (or press Stop) first.')
    if (undo !== list.at(-1)) throw new Error('Something else was undone after this. Bring that back first.')
    return undo
  }

  /**
   * "Bring it back" on the notice of the newest undo: the files, and then what the undo did to the tasks, the saved
   * checks and the reports. Refuses whenever something newer could be lost. `prepare` stops the running app.
   */
  bringBack(notice: unknown, prepare?: () => Promise<void>): Promise<void> {
    return this.exclusive(BRINGING_BACK, async () => {
      const undo = this.undoOf(notice)
      const snap = await this.deps.snapshotter('auto', this.root)
      if (!snap.whyNotBringBack || !snap.bringBack) throw new Error("I can't bring this back without Git for Windows, and I can't find that on this computer now. Nothing was changed.")
      // Asked before anything is stopped; bringBack asks again, as the app may still have written files.
      const why = await snap.whyNotBringBack(undo.point).catch((e: unknown) => {
        throw notStarted(e)
      })
      if (why?.reason === 'missing') this.hideUndo(undo)
      if (why) throw new Error(noBringBackText(why))
      await prepare?.()
      await this.background.stopAll()
      if (this.closed) throw new Error(CLOSED_MESSAGE)
      await snap.bringBack(undo.point).catch(async (e: unknown) => {
        // The message in the window goes away; which files it was about must stay readable.
        if (e instanceof HalfWay) {
          this.notice(e.message, 'error')
          await this.saveNow().catch(() => this.scheduleSave())
        }
        throw e
      })
      const later = takeBackUndo(this.data, undo)
      this.notice(`Brought back: "${undo.title}"${andLater(later)}. The project is back to how it was before that undo.`, 'ok', undo.tasks[0])
      // The tasks first: without the undo and with the old tasks, "Undo last task" would be about an older one.
      this.emit({ type: 'tasks', tasks: this.data.tasks })
      this.setUndos(this.data.undos!.filter((u) => u !== undo))
      // The work is back whether or not this can be written now, so it must not read like a failure.
      const saved = await this.saveNow().then(() => true, () => false)
      if (saved) await this.forgetUndos([undo])
      else this.scheduleSave()
      await this.checkUndos()
    })
  }

  /**
   * Deletes a message: a request takes its whole exchange with it (History keeps the task), a reply only itself.
   * `fromPhone`: the phone app doesn't say that an undo can't be brought back after it, so there that is refused.
   */
  deleteItem(itemId: string, fromPhone = false): Promise<void> {
    return this.exclusive('the delete', async () => {
      const why = whyNotDelete(this.data.timeline, this.data.tasks, itemId, this.running)
      if (why) throw new Error(why)
      const item = this.data.timeline.find((i) => i.id === itemId)!
      const shown = this.undosShown()
      if (fromPhone && item.kind === 'user' && undosLostWith(shown, item.taskId)) {
        const now = shown.at(-1)!
        const how = now.noGit || now.lost ? "You undid this request. I can't bring its work back right now. Even if that changes later, it can't come back" : 'You undid this request, and its work can still be brought back, but not'
        throw new Error(`${how} after deleting it. Delete it on your computer if you are sure. Nothing was deleted.`)
      }
      let gone: { id: string }[] = []
      let forgotten: UndoEntry[] = []
      if (item.kind === 'assistant') dropReply(this.data, itemId)
      else if (item.kind === 'user') {
        gone = [...this.pdfsOfTask(item.taskId), ...this.pointedPicturesOfTask(item.taskId), ...this.imagesOfExchange(item.taskId)]
        this.forgetExchange(item.taskId, item.text)
        // Their work could only come back without the request, so the way back goes with it (the window said so before).
        const undos = this.data.undos ?? []
        const lost = undosLostWith(undoInfos(undos, this.data.tasks), item.taskId)
        if (lost) {
          this.setUndos(undos.slice(lost))
          forgotten = undos.slice(0, lost)
        }
      }
      await this.saveNow()
      await this.forgetUndos(forgotten)
      // The request's PDFs go with it, unless another message still uses one.
      await this.releasePdfs(gone)
    })
  }

  /**
   * Runs the latest request again, edited when `text` is given. Its file changes are undone first,
   * then its exchange is replaced by the new run (History keeps the first try, marked undone).
   */
  async redo(taskId: string, text?: string, prepare?: () => Promise<void>): Promise<void> {
    // The reservation is kept until the new task has started: a project switch in between is refused, and nothing
    // else can start a task in the gap. `prepare` (stopping the running app) runs inside it too.
    await this.exclusive('the redo', async () => {
      await prepare?.()
      const item = requestItem(this.data.timeline, taskId)
      const why = whyNotRedo(this.data.timeline, this.data.tasks, item?.id ?? '', this.running)
      if (why || !item) throw new Error(why ?? 'Only a request can be run again.')
      const task = this.data.tasks.find((t) => t.id === taskId)!
      const edited = text?.trim()
      // "Just ask", "Plan first" and "Build this" keep what made them so. Their stored text is the owner's words, which
      // an edit replaces; unedited, the words are taken from there, since the shown text may only name the attached files.
      const { readOnly, approvedPlan } = task.request ?? {}
      const kept: StartOptions | null = readOnly ? { readOnly } : approvedPlan ? { approvedPlan } : null
      const request: { text: string; opts: StartOptions } = kept
        ? edited && edited !== item.text
          ? { text: edited, opts: kept }
          : { text: task.request!.text, opts: { ...kept, shown: item.text } }
        : edited && edited !== item.text
          ? task.request?.check
            ? // Still a check: a fresh CHECK_TASK with the owner's words, never the earlier edited text.
              { text: `${CHECK_TASK}\n\n${CHECK_EDITED}\n${edited}`, opts: { check: true, shown: edited } }
            : { text: edited, opts: {} }
          : task.request
            ? {
                text: task.request.text,
                opts: { howToRun: task.request.howToRun, share: task.request.share, check: task.request.check, savedChecks: task.request.savedChecks, shown: item.text, re: task.re }
              }
            : { text: item.text, opts: task.re ? { re: task.re } : {} }
      // The request's PDFs are kept: the new run of it uses them again.
      const pdfs = [...this.pdfsOfTask(task.id)]
      const attachments = pdfs.length ? pdfs : undefined
      const { pointed } = item
      // The pictures of the exchange that is about to be replaced (screenshots, parts shown in an answer) go with it.
      const shots = [...this.imagesOfExchange(task.id), ...this.pointedPicturesOfTask(task.id)]
      // Whatever would make the start fail is checked before anything is undone or dropped, so the request is never lost.
      if (this.closed) throw new Error(CLOSED_MESSAGE)
      if (pdfs.some((p) => this.removingPdfs.has(p.id))) throw new Error('One of the attached PDFs is being removed. Attach it again.')
      // The pictures of the request need a model that sees them, and that is found out before anything is undone.
      if (pdfs.some(isImageAttachment)) await this.requireVision()
      const changed = task.files.length > 0 && !task.undone
      if (changed) {
        this.redoUndoing = true
        try {
          await this.undoNow(task.id, true)
        } finally {
          this.redoUndoing = false
        }
        // The exchange goes too (or the model never had it), so the model has nothing left to be told about, unless the summary describes part of it.
        const range = exchangeRange(this.data.messages, task.id)
        if (range ? !this.data.messages[range.from].folded : neverSent(task)) dropNotesOf(this.data.notes, task.title)
      }
      this.forgetExchange(task.id, item.text, true)
      if (changed) this.notice(`Put back the files “${task.title}” changed, then ran your request again.`, 'info')
      try {
        this.begin(request.text, { ...request.opts, attachments, pointed }, true)
      } catch (e) {
        // Not expected after the checks above; if it happens anyway the request stays in the conversation as a notice.
        this.notice(`I couldn't run your request again (${(e as Error).message}). Your request was: ${(request.text || item.text).slice(0, 2000)}`, 'warn')
        throw e
      }
      await this.releasePdfs(shots)
    })
  }

  /** `again`: the request is about to be run again (perhaps edited), so the model is not told to leave it alone. */
  private forgetExchange(taskId: string, text: string, again = false): void {
    const task = this.data.tasks.find((t) => t.id === taskId)
    const modelFree = !!task && neverSent(task)
    // Its notice goes with the exchange.
    if (task) delete task.review
    const range = exchangeRange(this.data.messages, taskId)
    const opening = range && this.data.messages[range.from]
    const next = range ? this.data.messages[range.to] : undefined
    const dropped = dropExchange(this.data, taskId)
    if (opening?.notes?.length) {
      // The app's notes that went with the request (an earlier Undo, say) still hold. They stay at their place in the
      // conversation, since later tasks may have changed the files again: with the next request, or the one to come.
      if (next) {
        next.content = typeof next.content === 'string' ? withNotes(opening.notes, next.content) : [{ type: 'text', text: withNotes(opening.notes, '') }, ...next.content]
        next.notes = [...opening.notes, ...(next.notes ?? [])]
      } else this.data.notes.unshift(...opening.notes)
    }
    const summarised = !!task?.unsent && this.forgetUnsent(task, text)
    // Already folded into the summary, as a whole (or saved by an older version) or in part.
    if ((!dropped && !modelFree) || opening?.folded || summarised) {
      this.data.notes.push(
        again
          ? `The owner is running their earlier request "${text.slice(0, 200)}" again (it may be changed, see below). The first try no longer counts, whatever the summary of earlier work says about it.`
          : `The owner deleted their earlier request "${text.slice(0, 200)}" and its replies from the conversation. Don't act on it any more.`
      )
    }
  }

  /** Takes the note about a request the model never got out of the later one that told of it. True: the summary may hold it too. */
  private forgetUnsent(task: TaskRecord, text: string): boolean {
    const waiting = this.data.notes.findIndex((n) => tellsUnsent(n, text))
    if (waiting >= 0) {
      this.data.notes.splice(waiting, 1)
      return false
    }
    for (const m of this.data.messages) {
      const note = m.notes?.find((n) => tellsUnsent(n, text))
      if (!note) continue
      const at = m.notes!.indexOf(note)
      m.notes = m.notes!.filter((_n, i) => i !== at)
      if (!m.notes.length) delete m.notes
      if (typeof m.content === 'string') m.content = withoutNote(m.content, note)
      else {
        const part = m.content.findIndex((p) => p.type === 'text' && p.text.includes(`[Note: ${note}]`))
        m.content = m.content.flatMap((p, i) => {
          if (i !== part || p.type !== 'text') return [p]
          const rest = withoutNote(p.text, note)
          return rest ? [{ ...p, text: rest }] : []
        })
      }
      return !!m.folded
    }
    // The request that would have told of it, when that is no longer in the history itself.
    const sent = this.data.tasks.slice(this.data.tasks.indexOf(task) + 1).find((t) => !neverSent(t))
    return !!this.data.summary.trim() && !!sent && !sent.re?.practice && !task.re?.practice && !exchangeRange(this.data.messages, sent.id) && requestItem(this.data.timeline, sent.id)?.text !== text
  }

  async diff(taskId: string, rel: string): Promise<FileDiff> {
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    const task = this.data.tasks.find((t) => t.id === taskId)
    const target = await resolveInProject(this.root, rel)
    const out: FileDiff = { path: target.rel, before: null, after: null, binary: false, tooLarge: false }
    const decode = (buf: Buffer | null | undefined): string | null => {
      if (!buf) return null
      if (buf.length > MAX_DIFF_BYTES) out.tooLarge = true
      if (buf.subarray(0, 8000).includes(0)) out.binary = true
      return out.binary || out.tooLarge ? null : buf.toString('utf8')
    }
    if (task?.snapshot) {
      const snap = await this.deps.snapshotter(task.snapshot.kind, this.root)
      // One byte more than is shown is enough to know the file is too large (see decode).
      out.before = decode(await snap.fileBefore(task.snapshot, target.rel, MAX_DIFF_BYTES + 1))
    }
    // Size first: a huge file (a video, a model) isn't read into memory just to be refused.
    const size = await fs.stat(target.abs).then((s) => s.size, () => -1)
    if (size > MAX_DIFF_BYTES) {
      out.tooLarge = true
      out.before = null
    } else if (size >= 0) out.after = decode(await fs.readFile(target.abs).catch(() => null))
    return out
  }

  // ---------- the task ----------

  /**
   * Notes about the owner's requests right before this one that never reached the model (it couldn't be loaded, or Stop
   * came first): the conversation shows them, so "try again" must make sense to the model too. Each is told once, since
   * the search ends at the first task that was sent. A practice task's prompt stays as it was measured.
   */
  private unsentRequests(task: TaskRecord, text: string): string[] {
    if (this.unattended || task.re?.practice) return []
    const shown = requestItem(this.data.timeline, task.id)?.text
    const told: string[] = []
    let left = MAX_UNSENT_CHARS
    for (let i = this.data.tasks.indexOf(task) - 1; i >= 0 && told.length < MAX_UNSENT_TOLD && left > 0; i--) {
      const t = this.data.tasks[i]
      if (!neverSent(t)) break
      if (t.request?.savedChecks || t.re?.practice) continue
      const item = requestItem(this.data.timeline, t.id)
      // Deleted or run again; or the same request sent once more.
      if (!item || item.text === shown || item.text === text || t.request?.text === text) continue
      const cut = item.text.slice(0, Math.min(MAX_UNSENT_CHARS / 2, left))
      left -= cut.length
      told.unshift(`${UNSENT_START}${cut}${cut.length < item.text.length ? '…' : ''}${UNSENT_END}`)
    }
    return told
  }

  private async run(
    task: TaskRecord,
    text: string,
    howToRun: boolean,
    share: boolean,
    pdfs: PdfAttachment[] = [],
    check = false,
    savedChecks?: string[]
  ): Promise<void> {
    const signal = this.abort!.signal
    this.checking = check
    const readOnly = task.request?.readOnly ?? null
    this.readOnly = readOnly
    this.planQuestions = 0
    this.allowed = new Set()
    this.current = task
    this.checkBackgroundIds = new Set()
    // The list of attached PDFs in the system prompt is read here, once: it does not change while the task runs.
    this.taskPdfs = this.pdfOffered() && !savedChecks ? pdfsForPrompt(this.data.timeline.filter((i): i is Extract<TimelineItem, { kind: 'user' }> => i.kind === 'user')) : []
    let snap: Snapshotter | null = null
    this.checksStarted = false
    this.endCutOff = false
    this.endChecks = null
    try {
      // A read-only task changes nothing, so there is nothing to go back to.
      if (!readOnly) {
        this.setStatus({ phase: 'working', text: 'Saving a restore point…' })
        try {
          snap = await this.deps.snapshotter('auto', this.root)
          task.snapshot = await snap.begin(task.id, task.title)
        } catch (e) {
          this.notice(`I couldn't save a restore point, so "Undo last task" won't work for this task. (${(e as Error).message})`, 'warn', task.id)
        }
      }
      if (signal.aborted) throw new StopTask()

      // "Run now" in the Checks dialog: a small task of its own (so Steps show it and Undo covers what the app writes
      // meanwhile) that never talks to the model, so it needs none loaded.
      if (savedChecks) {
        await this.ownerChecks(task, savedChecks, signal)
        task.outcome = 'done'
        return
      }

      const choice = this.resolveModel()
      const refused = this.modelCheck?.(choice)
      if (refused) throw new FriendlyError(refused, true)
      const model = choice.model
      this.taskModel = { model, rental: choice.rental, cloud: !!choice.cloud }
      // The token-count correction is the model's own (a task before may have switched to another model).
      if (this.scaleModel !== model) {
        this.scale = 1
        this.scaleModel = model
      }
      // Read before the first request and kept for the whole task, so the system prompt stays stable.
      this.taskMode = await this.readModes(task, model, choice.rental, !!choice.cloud, signal)
      const images = pdfs.filter(isImageAttachment)
      // When pictures may go to the model (this message has some, or check_page could bring back screenshots), whether it sees them
      // is asked now, never taken from the cache: a model reloaded without its vision projector (same context) must not get pictures.
      // prepareModel counts a properties request that fails as "no vision".
      const pointed = task.request?.pointed ?? []
      const picturesPossible = images.length > 0 || pointed.some((p) => p.picture) || (!!this.deps.pdf && !check && !readOnly && !task.re?.practice)
      if (picturesPossible) this.deps.client.forgetProps(model)
      const nCtx = await this.prepareModel(model, signal)
      this.nCtx = nCtx
      // Pictures go only to a model that can see them.
      if (images.length && !this.taskVision) throw new FriendlyError(NO_VISION_SENTENCE)
      // A coding practice task never loads tool servers: its result must not depend on what else is set up.
      // Nor does "Check my app" or a read-only task: an outside tool could change things, and these only look.
      this.extraServers = this.practiceOnly || check || readOnly ? [] : ((await this.deps.toolServers?.configured().catch(() => [])) ?? [])
      // Such a task leaves the loaded tools as they are (none are offered), so the next task still has them.
      if (!check && !readOnly) {
        // Tools loaded from a server the owner has since turned off or removed aren't offered any more.
        for (const [name, tool] of this.loaded) if (!this.extraServers.includes(tool.server)) this.loaded.delete(name)
        // Nor more than fit: this task's context may be smaller than the one they were loaded for (see switchModel).
        this.loadTools([])
        this.readServerAdvice()
      }
      await this.readTaskSkills(task, signal)
      this.appOffered = await this.appCanBeTried()
      // What the history last told the model: commands may have ended since (Undo, a crash, reopening).
      this.lastBackgroundNote = lastBackgroundNoteIn(this.data.messages)

      const notes = [...this.data.notes.splice(0), ...this.unsentRequests(task, text)]
      const plan = task.request?.approvedPlan
      const typed = howToRun ? HOW_TO_RUN_TASK : readOnly === 'ask' ? askTask(text) : readOnly === 'plan' ? planTask(text) : plan ? buildPlanTask(text, plan) : text
      // The model's copy of a message with PDFs starts with a note naming them; the conversation shows only what was typed.
      const shown = await this.picturesOfPointed(task, MAX_IMAGES_PER_MESSAGE - images.length)
      const block = [attachmentBlock(pdfs), imageBlock(images), pointedForModel(pointed), pointedPictureBlock(shown.map((p) => p.number), pointed.length)].filter(Boolean).join('\n')
      const body = block ? `${block}\n\n${typed || (images.length && pdfs.length > images.length ? 'The owner sent these files without a message.' : images.length ? 'The owner sent these pictures without a message.' : 'The owner sent these PDFs without a message.')}` : typed
      const content = withNotes(notes, body)
      liftReadOnlyRules(this.data.messages)
      this.taskStart = this.data.messages.length
      // The history holds a marker for each picture (never its bytes); the request carries the picture itself.
      this.data.messages.push({
        role: 'user',
        content:
          images.length || shown.length
            ? [
                { type: 'text', text: content },
                ...images.map((a) => ({ type: 'image' as const, attachment: a.id, name: a.name })),
                ...shown.map((p) => ({ type: 'image' as const, attachment: p.id, name: 'of a part of the page the owner clicked' }))
              ]
            : content,
        task: task.id,
        ...(notes.length ? { notes } : {})
      })
      delete task.unsent
      this.tellSavedChecks()

      const ended = await this.loop(task, signal, snap)
      if (ended === 'cut-off') this.endCutOff = true
      // Inside the task, before the final look at the files: Stop ends the checks, and Undo covers what the app writes meanwhile.
      if (ended === 'done' && this.savingOffered()) await this.autoChecks(task, signal, snap)
      task.outcome = 'done'
      if (readOnly) this.reportReadOnly(task, readOnly, ended)
      if (howToRun) {
        const cmd = parseRunLine(this.lastReply())
        // "Run my app" runs this line later without asking, so it gets the same check as any command.
        const verdict = cmd ? classifyStartCommand(cmd, this.root) : null
        if (cmd && verdict?.verdict === 'refuse') {
          this.notice(`I won't save \`${cmd}\` as the way to run this app: ${verdict.reason}`, 'warn', task.id)
        } else if (cmd) {
          this.data.runCommand = cmd
          this.data.runCommandByOwner = false
          const careful = verdict?.verdict === 'ask' ? ` Before you do, note: ${verdict.risks.map((r) => r.reason).join(' ')}` : ''
          this.notice(`Saved how to run this app. Click **Run my app** to start it.${careful}`, careful ? 'warn' : 'ok', task.id)
        } else this.notice("I couldn't work out how to run this app.", 'warn', task.id)
      }
      if (share) await this.reportShare(task)
      if (check) this.reportCheck(task)
      if (task.re?.practice) await this.gradePractice(task, signal)
    } catch (e) {
      if (e instanceof StopTask || signal.aborted) {
        task.outcome = 'stopped'
        this.notice(
          readOnly
            ? 'Stopped. Nothing in your project was changed.'
            : `Stopped. What was done so far is kept${task.snapshot ? '. If this task changed files, **Undo last task** puts them back' : ''}.`,
          'info',
          task.id
        )
      } else {
        task.outcome = 'error'
        // Only an error the agent itself decided on (no vision for these pictures, skills missing, stuck in a batch) is the request's own.
        this.errorRetryable = !(e instanceof FriendlyError) || e.rental
        const message = e instanceof FriendlyError ? e.message : friendlyServerError(e)
        if (isCloudFatal(e)) {
          this.refusal = message
          this.refusalCloud = true
        } else if (isRentalTrouble(e) || (e instanceof FriendlyError && e.rental)) this.refusal = message
        this.notice(message, 'error', task.id)
      }
    } finally {
      this.modelCheck = null
      this.practiceOnly = false
      this.taskMode = null
      this.taskModel = null
      this.recordingStopped = false
      this.taskPdfs = []
      this.taskVision = false
      this.taskSkills = []
      this.rentalOk = false
      this.checking = false
      this.readOnly = null
      this.appOffered = false
      const checksRan = this.checksStarted
      try {
        this.closeOpenCalls()
        // A checklist note was for this task only.
        dropPlanNotes(this.data.messages)
        for (const s of task.steps) if (s.status === 'running' || s.status === 'waiting') this.updateStep(s, { status: 'skipped' })
        task.endedAt = Date.now()
        // A check leaves nothing running: what it started in the background is stopped (and waited for) before the files are looked at.
        if (check) await this.stopCheckBackground()
        // Looked at before the files are: what a command still running writes later belongs to this task too.
        const stillWorking = this.background.running().some((b) => b.startedAt >= task.startedAt)
        let verified = true
        if (snap) {
          verified = await this.refreshFiles(task, snap, { rescan: true }).then(
            () => true,
            (e: unknown) => {
              if (check || checksRan) {
                this.notice(`I couldn't verify which files changed while the ${check ? 'check' : 'saved checks'} ran (${(e as Error).message}).`, 'warn', task.id)
              }
              return false
            }
          )
        }
        // Copied files only cover what the file tools changed: what commands or clicks in a page change is not seen.
        if ((check || checksRan) && snap?.kind === 'copy') {
          this.notice(
            `This project has no full restore point (that needs Git for Windows), so I can't tell whether the ${check ? "check's commands" : 'saved checks'} changed any files, and **Undo last task** can't put back such changes.`,
            'warn',
            task.id
          )
        }
        if (check && verified) this.warnCheckChanged(task)
        // Nothing for "Undo last task" to put back. Only a git restore point sees everything, so only then is it certain.
        const touchedChecks = this.data.checks?.some((c) => c.createdBy === task.id || c.retiredBy === task.id)
        if (snap && verified && !task.files.length && task.snapshot?.kind === 'git' && !touchedChecks && !stillWorking) task.unchanged = true
        // Taken last: notes are accepted until `running` goes false, so one written during the final
        // look at the files would otherwise wait unseen and go into the next task.
        const unsent = this.notes.take()
        if (unsent.length) {
          this.notice(`Not sent, because the task ended first: ${unsent.map((n) => `"${n.text}"`).join(', ')}`, 'warn', task.id)
          this.emit({ type: 'notes', notes: [] })
        }
      } catch {
        // A listener that throws must not leave the project "running" for ever (nothing could start in it again).
        // Notes not taken above must not go into the next task.
        this.notes.take()
      } finally {
        task.endedAt ??= Date.now()
        this.running = false
        this.unattended = false
        this.abort = null
        this.current = null
      }
      try {
        this.setStatus({ phase: 'idle' })
        this.deps.activity('idle')
        this.deps.refreshModels()
      } catch {
        // Only the screens' status: task-end below must still go out (a batch run or the queue waits for it).
      }
      try {
        this.emit({
          type: 'task-end',
          task,
          runCommand: this.data.runCommand,
          ...(this.endCutOff ? { cutOff: true as const } : {}),
          ...(this.checksFound() ?? {})
        })
      } catch {
        // Same: the state is already reset; what is left is only telling the screens.
      }
      this.packLater()
      await this.saveNow().catch((e) => this.tellSaveFailed(e))
    }
  }

  /** What the ending task's saved checks found, for task-end (a method: run() set the field to null at its start, and TypeScript keeps that). */
  private checksFound(): { checks: { works: number; broken: number; couldNotRun: number } } | null {
    return this.endChecks ? { checks: { ...this.endChecks } } : null
  }

  /** Gives every tool call without a result a "stopped" result, so the conversation stays valid. */
  private closeOpenCalls(): void {
    const msgs = this.data.messages
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i]
      if (m.role === 'assistant' && m.tool_calls?.length) {
        const answered = new Set(msgs.slice(i + 1).filter((x) => x.role === 'tool').map((x) => x.tool_call_id))
        const missing = m.tool_calls.filter((c) => !answered.has(c.id))
        msgs.push(...missing.map((c) => ({ role: 'tool' as const, tool_call_id: c.id, content: 'Not run: the owner stopped the task.' })))
        return
      }
      // A message made up for a page screenshot is no request of the owner's: the search goes on past it.
      if (m.role === 'user' && !m.synthetic) return
    }
  }

  /** The model for this task: the chosen one, or the default pick (never a rental's). Says so when a rental's model is gone. */
  private resolveModel(): { model: string; rental: boolean; cloud?: true } {
    const s = this.deps.settings()
    const choice = chooseModel(s.model, s.modelRental, this.deps.models(), s.modelCloud)
    if (!choice.ok) throw new FriendlyError(choice.reason, true)
    return choice
  }

  /**
   * Reads LLM Suite's settings for the model in this task's mode, once. A 404 is an older LLM Suite:
   * everything as before, silently. Any other failure: as before too, with a notice in the conversation.
   * Also decides the headers every request of the task carries.
   */
  private async readModes(task: TaskRecord, model: string, rentalChosen: boolean, cloud: boolean, signal: AbortSignal, quiet = false): Promise<TaskMode> {
    const mode = modeOfTask(task)
    // A rental's model is used only when the owner chose it (or, in a batch run, said yes to it). An OpenRouter model is no rental: no rental header.
    const headers = modeHeaders(mode, this.unattended ? this.rentalOk : rentalChosen, cloud)
    let modes: ModelModes | null = null
    try {
      modes = await this.deps.client.modelModes(model, signal, headers)
    } catch (e) {
      if (signal.aborted) throw e
      if (isModelTrouble(e)) throw e
      if (!quiet) this.notice(`I couldn't read RulZ LLM Suite's settings for this model, so I'm using this app's own. (${friendlyServerError(e)})`, 'warn', task.id)
    }
    const line = describeModeUse(mode, modes, this.deps.settings().modelSampling[model])
    if (line && !quiet) this.notice(line, 'info', task.id)
    return { mode, modes, headers }
  }

  /** Headers for a request of the running task: the mode, and a refusal of rentals unless allowed. Without a task, the strictest. */
  private requestHeaders(): Record<string, string> {
    return this.taskMode?.headers ?? modeHeaders('coding', false)
  }

  /** After "Share my app": points the owner at the packaged file the agent named, if it is really there. */
  private async reportShare(task: TaskRecord): Promise<void> {
    const rel = parseShareLine(this.lastReply())
    const target = rel ? await resolveInProject(this.root, rel).catch(() => null) : null
    const st = target ? await fs.stat(target.abs).catch(() => null) : null
    if (target && st?.isFile()) {
      const size = st.size >= 1024 * 1024 ? `${(st.size / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(st.size / 1024))} KB`
      this.notice(`Your app is packaged: **${target.rel}** (${size}). This is the file to give to other people.`, 'ok', task.id, target.abs)
    } else {
      this.notice("I couldn't find a packaged file to share, so it may not have worked. Read my last message for what happened.", 'warn', task.id)
    }
  }

  /** The model's last words in the running task ('' for none): never an earlier task's, whose RUN, SHARE or ANSWER line is not this one's. */
  private lastReply(): string {
    const last = this.data.messages.slice(this.taskStart).reverse().find((m) => m.role === 'assistant' && contentText(m.content).trim())
    return last ? contentText(last.content) : ''
  }

  /** The last thing the agent said in a task: its report. */
  private lastReport(taskId: string): string {
    for (let i = this.data.timeline.length - 1; i >= 0; i--) {
      const it = this.data.timeline[i]
      if (it.kind === 'assistant' && it.taskId === taskId && it.text.trim()) return it.text
    }
    return ''
  }

  /**
   * The model's closing reply in the running task, as the owner sees it ('' for none): the last one without a tool call,
   * with the parts before it when it was cut off and carried on.
   */
  private finalReply(): string {
    const mine = this.data.messages.slice(this.taskStart)
    let i = mine.length - 1
    while (i >= 0 && mine[i].role !== 'assistant') i--
    if (i < 0 || mine[i].tool_calls?.length) return ''
    const parts = [contentText(mine[i].content)]
    while (i >= 2 && mine[i - 1].role === 'user' && contentText(mine[i - 1].content).startsWith(CUT_OFF_NOTE) && mine[i - 2].role === 'assistant') {
      i -= 2
      parts.unshift(contentText(mine[i].content))
    }
    return parts.join('\n').trim()
  }

  /** The end of a "Just ask" or "Plan first" task that got through: where the answer comes from, or the plan to approve. */
  private reportReadOnly(task: TaskRecord, mode: ReadOnlyMode, ended: 'done' | 'cut-off'): void {
    const reply = ended === 'done' ? this.finalReply() : ''
    if (mode === 'ask') {
      if (reply) this.notice(ASK_NOTICE, 'info', task.id)
      return
    }
    // The last reply isn't always the plan: a model may write it along with a tool call and then end with nothing, or a note
    // the owner sent meanwhile gets one more short reply. A reply marked as a plan then still counts, unless the last one is a new list.
    const isMarked = (t: string): boolean => parsePlanReply(t) !== t
    const marked = (): string =>
      this.data.messages
        .slice(this.taskStart)
        .filter((m) => m.role === 'assistant')
        .map((m) => contentText(m.content).trim())
        .reverse()
        .find(isMarked) ?? ''
    const isPlan = isMarked(reply) || (reply.match(/^[ \t]*\d+[.)][ \t]/gm)?.length ?? 0) > 1
    const text = ended !== 'done' ? '' : isPlan ? reply : marked() || reply
    const whole = parsePlanReply(text)
    const proposal = headChars(whole, MAX_PLAN_CHARS).trim()
    if (!proposal) return void this.notice(NO_PLAN_NOTICE, 'warn', task.id)
    task.proposal = proposal
    const cut = whole.length > MAX_PLAN_CHARS
    this.addItem({ id: randomUUID(), kind: 'notice', text: cut ? LONG_PLAN_NOTICE : PLAN_NOTICE, tone: cut ? 'warn' : 'ok', taskId: task.id, reviewPlan: true })
  }

  /** After "Check my app": says how many problems the report names, with a "Fix these" button when there are some. */
  private reportCheck(task: TaskRecord): void {
    const n = parseProblemsLine(this.lastReport(task.id))
    if (n === null) {
      this.notice("The check didn't finish its report, so I can't tell how many problems it found. Read my last message.", 'warn', task.id)
    } else if (n > 0) {
      this.notice(`The check found ${n} ${n === 1 ? 'problem' : 'problems'}.`, 'warn', task.id, undefined, true)
    } else {
      this.notice('The check found no problems.', 'ok', task.id)
    }
  }

  /** A check must change nothing: when the restore point says something changed (a command can do it), say which files and how to put them back. */
  private warnCheckChanged(task: TaskRecord): void {
    if (!task.files.length) return
    const named = task.files.slice(0, CHECK_NAMED_FILES).map((f) => `${f.path} (${f.change})`)
    const more = task.files.length > CHECK_NAMED_FILES ? `, and ${task.files.length - CHECK_NAMED_FILES} more` : ''
    this.notice(
      `The check was meant to change nothing, but ${task.files.length} ${task.files.length === 1 ? 'file changed' : 'files changed'} while it ran: ${named.join(', ')}${more}. **Undo last task** puts ${task.files.length === 1 ? 'it' : 'them'} back.`,
      'warn',
      task.id
    )
  }

  /**
   * "Fix these": starts a normal task from the problem lines of the check `taskId`'s report. The text is built here
   * from the stored report, never taken from the screen.
   */
  startFixCheck(taskId: string): void {
    const task = this.data.tasks.find((t) => t.id === taskId)
    // The other "Fix these": a task whose saved checks found broken ones.
    if (task && !task.request?.check && this.data.checkRuns?.some((r) => r.taskId === taskId)) return this.startFixSavedChecks(task)
    if (task && !task.request?.check && this.savedChecksNotice(taskId)) {
      throw new Error('Those saved-check results are out of date (the task they belong to was undone, or they are too old to keep). Run the checks again from Checks.')
    }
    if (!task?.request?.check) throw new Error('That is not a check of your app.')
    const report = this.lastReport(taskId)
    if (!report) throw new Error("I can't find that check's report any more.")
    this.start(fixCheckTask(report), { shown: FIX_CHECK_SHOWN })
  }

  // ---------- "Second look" ----------

  /**
   * The model selected now reads the latest task's changes again, in a request of its own: no conversation and no tools. The report
   * is kept with that task, so nothing about the task, the history or the next one changes. Resolves once it has ended,
   * with a notice (never an error) when there is no report. Nothing else starts meanwhile.
   */
  secondLook(taskId: string): Promise<void> {
    return this.exclusive(REVIEW_BUSY, async () => {
      const why = whyNotReview(this.data.tasks, taskId, this.running)
      if (why) throw new Error(why)
      const task = this.data.tasks.at(-1)!
      const abort = new AbortController()
      this.reviewAbort = abort
      this.showReview({ taskId: task.id, text: REVIEW_STATUS })
      try {
        // Stop and closing end the wait at once, whatever the server is doing.
        const report = await abortable(this.review(task, abort.signal), abort.signal)
        if (abort.signal.aborted) throw new StopTask()
        this.keepReview(task, report)
        await this.saveNow().catch(() => undefined)
      } catch (e) {
        if (this.closed) return
        if (abort.signal.aborted) this.notice('Second look stopped. Nothing was changed.', 'info', task.id)
        else {
          const problem = e instanceof FriendlyError ? e.message : friendlyServerError(e)
          this.notice(`The second look didn't finish, so there is no ${task.review ? 'new ' : ''}report. ${problem} Nothing was changed, and you can try again.`, 'warn', task.id)
        }
      } finally {
        this.reviewAbort = null
        this.showReview(null)
        this.deps.activity('idle')
        this.deps.refreshModels()
      }
    })
  }

  /** The second look's own Stop. */
  stopReview(): void {
    this.reviewAbort?.abort()
  }

  /** "Fix these" under a report: a normal task, with its normal approvals, built here from the stored problem lines. */
  fixReview(taskId: string): void {
    const why = whyNotFixReview(this.data.tasks, taskId, this.running)
    if (why) throw new Error(why)
    this.start(fixReviewTask(this.data.tasks.find((t) => t.id === taskId)!.review!), { shown: FIX_REVIEW_SHOWN })
  }

  private showReview(review: ReviewProgress | null): void {
    this.reviewProgress = review
    this.emit({ type: 'review', review })
  }

  /** Keeps the report with its task; its notice (one per task) stands for it in the conversation. */
  private keepReview(task: TaskRecord, report: ReviewReport): void {
    task.review = report
    this.emit({ type: 'tasks', tasks: this.data.tasks })
    const text = reviewNotice(report)
    const tone = report.status === 'done' && !report.findings && !report.leftOut.length && !report.unlisted ? ('ok' as const) : ('warn' as const)
    const old = this.data.timeline.find((i): i is Extract<TimelineItem, { kind: 'notice' }> => i.kind === 'notice' && !!i.review && i.taskId === task.id)
    if (old) {
      Object.assign(old, { text, tone })
      this.emit({ type: 'item', item: { ...old } })
    } else this.addItem({ id: randomUUID(), kind: 'notice', text, tone, taskId: task.id, review: true })
  }

  /** Asks the model. Changes nothing but the task's cost: after Stop its late steps do nothing. */
  private async review(task: TaskRecord, signal: AbortSignal): Promise<ReviewReport> {
    const say = (text: string): void => {
      if (!signal.aborted) this.showReview({ taskId: task.id, text })
    }
    // The model, its permission (rental, OpenRouter) and its settings are found as a task finds them.
    const choice = this.resolveModel()
    const model = choice.model
    const { modes, headers } = await this.readModes(task, model, choice.rental, !!choice.cloud, signal, true)
    signal.throwIfAborted()
    const loading = (): void => say('Loading the model for a second look… (this can take a minute)')
    const nCtx = await this.prepareModel(model, signal, { beside: { headers, loading } })
    signal.throwIfAborted()
    say(REVIEW_STATUS)
    const secret = privateText(await this.privateContents(task, signal))
    const input = this.reviewInput(task, (text) => maskText(text, secret))
    // The copying restore point knows only the files the agent's own tools changed, not those of commands and tool servers.
    const unlisted = task.snapshot?.kind === 'copy' && task.steps.some((s) => COMMAND_TOOLS.has(s.tool) || !(TOOL_NAMES.has(s.tool) || EXTRA_TOOL_NAMES.has(s.tool)))
    const known = (r: ReviewReport): ReviewReport => (unlisted ? { ...r, unlisted } : r)
    const sampling = taskSamplingFields(model, this.deps.settings().modelSampling[model], 'coding', modes)
    // The token-count correction learnt on this model is used, never changed.
    let budget = Math.floor(changesBudget(nCtx, input) / (this.scaleModel === model ? Math.max(1, this.scale) : 1))
    for (let retried = false; ; retried = true) {
      const changes = await collectChanges(task.files, (path) => this.reviewDiff(task.id, path), budget, signal, secret)
      if (!changes.shown.length) return known(nothingToReview(changes.leftOut, Date.now()))
      const messages = reviewMessages({ ...input, changes: changes.text, leftOut: changes.leftOut, unlisted })
      signal.throwIfAborted()
      try {
        const result = await this.deps.client.streamTurn(
          reviewRequest(model, sampling, messages, nCtx),
          signal,
          { onProgress: (done, total) => void (total > 4000 && say(`Taking a second look… reading ${Math.round((done / total) * 100)}%`)) },
          headers
        )
        if (result.cost && !this.closed) this.addCost(task, result.cost)
        return known(parseReview(result.content, result.finishReason, changes.leftOut, Date.now()))
      } catch (e) {
        // More tokens than estimated: once more with less of the changes.
        if (signal.aborted || retried || !isContextOverflow(e)) throw e
        budget = Math.floor(budget / 2)
      }
    }
  }

  /** What the reviewer is told besides the changes: the owner's words, what they added, and the builder's last reply. */
  private reviewInput(task: TaskRecord, mask: (text: string) => string): Omit<Parameters<typeof reviewMessages>[0], 'changes' | 'leftOut'> {
    const timeline = this.data.timeline
    const asked = requestItem(timeline, task.id)
    const plan = task.request?.approvedPlan
    const own = timeline.filter((i) => i.taskId === task.id)
    const said = own.flatMap((item, k) => {
      if (item.kind !== 'user' || item.id === asked?.id) return []
      const before = own[k - 1]
      // An answer means little without its question.
      return !item.note && before?.kind === 'assistant' ? [`(asked: ${headChars(before.text, 200)}) ${item.text}`] : [item.text]
    })
    const before = this.data.tasks
      .slice(0, -1)
      .filter((t) => !t.undone)
      .flatMap((t) => requestItem(timeline, t.id)?.text ?? [])
      .slice(-3)
    return {
      // The conversation shows only a button's words for "Fix this" and the like; what was asked is kept on the task.
      request: mask(task.request?.text || asked?.text || task.title),
      ...(plan ? { approvedPlan: mask(plan) } : {}),
      // Those of the request and of the answers.
      pointed: own.flatMap((i) => (i.kind === 'user' ? pointedLines(i.pointed ?? []) : [])).map(mask),
      said: said.map(mask),
      before: before.map(mask),
      memory: mask(this.data.memory),
      finalReply: mask(this.lastReport(task.id))
    }
  }

  /**
   * What stands in the files that hold keys, before and after the task, in the whole project. Never sent: a command may
   * have renamed or copied one, so its values are hidden everywhere (privateText).
   */
  private async privateContents(task: TaskRecord, signal: AbortSignal): Promise<string[]> {
    const MAX_BYTES = 1024 * 1024
    const touched = task.files.map((f) => f.path).filter((p) => isSensitivePath(p) && !isPrivateByNameOnly(p))
    const names = new Set(touched)
    const folders = ['']
    for (let seen = 0; folders.length && seen < 50_000; ) {
      signal.throwIfAborted()
      const dir = folders.shift()!
      for (const e of await fs.readdir(join(this.root, dir), { withFileTypes: true }).catch(() => [])) {
        seen++
        const rel = dir ? `${dir}/${e.name}` : e.name
        if (e.isDirectory()) {
          if (e.name !== '.git' && !PACKAGE_FOLDER.test(e.name)) folders.push(rel)
        } else if (isSensitivePath(rel) && !isPrivateByNameOnly(rel)) names.add(rel)
      }
    }
    const snap = touched.length && task.snapshot ? await this.deps.snapshotter(task.snapshot.kind, this.root) : null
    const out: string[] = []
    for (const rel of [...names].slice(0, 200)) {
      signal.throwIfAborted()
      const before = snap && touched.includes(rel) ? await snap.fileBefore(task.snapshot!, rel, MAX_BYTES).catch(() => null) : null
      // Only read to know what to hide, but still nothing outside the project.
      const abs = await resolveInProject(this.root, rel).then((t) => t.abs, () => null)
      const now = abs && (await fs.stat(abs).then((s) => s.isFile() && s.size <= MAX_BYTES, () => false)) ? await fs.readFile(abs).catch(() => null) : null
      for (const buf of [before, now]) {
        // PowerShell writes UTF-16. What is not text (a database, a key store) could not be shown under another name either.
        const text = buf && textEncoding(buf)
        if (text) out.push(new TextDecoder(text.enc === 'utf8' ? 'utf-8' : text.enc === 'utf16le' ? 'utf-16le' : 'utf-16be').decode(buf.subarray(text.skip)))
      }
    }
    return out
  }

  /**
   * diff() for the reviewer. The file is found on disk first: a link that leads to a sensitive name, out of the project,
   * or nowhere that can be checked is never opened.
   */
  private async reviewDiff(taskId: string, rel: string): Promise<FileDiff | 'sensitive'> {
    let abs: string
    try {
      abs = (await resolveInProject(this.root, rel)).abs
    } catch (e) {
      if (e instanceof PathError) return 'sensitive'
      throw e
    }
    const link = await fs.lstat(abs).then((s) => s.isSymbolicLink(), () => false)
    // A deleted file has no real path of its own: its folder's counts.
    const real = link ? await fs.realpath(abs).catch(() => null) : await realExisting(abs)
    if (real === null || isSensitivePath(toRel(await fs.realpath(this.root), real))) return 'sensitive'
    return this.diff(taskId, rel)
  }

  // ---------- saved checks ("Keep what works working") ----------

  private activeChecks(): SavedCheck[] {
    return (this.data.checks ?? []).filter(isActive)
  }

  /**
   * True while save_check is offered: a normal coding task, not "Check my app", "Share my app", how-to-run, a
   * reverse-engineering or practice task, a batch task, or a task that only runs the saved checks.
   */
  private savingOffered(): boolean {
    const t = this.current
    if (!t || this.checking || this.readOnly || this.unattended || t.re) return false
    const r = t.request
    return !r?.howToRun && !r?.share && !r?.check && !r?.savedChecks
  }

  /** Undo of `gone` tasks: the checks they saved go, the ones they retired come back, and every last result is cleared. Returns what went and how the changed ones were. */
  private undoChecks(gone: Set<string>): Pick<UndoEntry, 'removed' | 'changed' | 'runs'> {
    const removed = (this.data.checks ?? []).filter((c) => gone.has(c.createdBy))
    const runs = (this.data.checkRuns ?? []).filter((r) => gone.has(r.taskId))
    const changed: SavedCheck[] = []
    // Results of the undone tasks' runs no longer apply; those of earlier runs (and their buttons) stay.
    const stale = new Set(runs.flatMap((r) => r.results.map((x) => `${x.id}@${r.at}`)))
    if (!this.data.checks?.length && !this.data.checkRuns?.length) return { removed, changed, runs }
    this.data.checks = (this.data.checks ?? []).filter((c) => !gone.has(c.createdBy))
    for (const c of this.data.checks) {
      const retiredByGone = !!c.retiredBy && gone.has(c.retiredBy)
      const staleResult = !!c.last && (retiredByGone || stale.has(`${c.id}@${c.last.at}`))
      if (retiredByGone || staleResult) changed.push({ ...c })
      if (retiredByGone) {
        delete c.retiredBy
        delete c.retiredAt
      }
      if (staleResult) delete c.last
    }
    this.data.checkRuns = (this.data.checkRuns ?? []).filter((r) => !gone.has(r.taskId))
    return { removed, changed, runs }
  }

  /** True when the conversation has a saved-checks results notice of this task (one with its buttons). */
  private savedChecksNotice(taskId: string): boolean {
    return this.data.timeline.some((i) => i.kind === 'notice' && !i.review && i.taskId === taskId && /saved checks? still works?\./.test(i.text))
  }

  /** The active saved checks, for the Checks dialog. */
  listChecks(): SavedCheckInfo[] {
    if (this.closed) throw new Error(CLOSED_MESSAGE)
    return this.activeChecks().map(checkInfo)
  }

  /** "Run now" / "Run all now" in the Checks dialog: a small task that runs them (the named ones, or all). */
  runChecksNow(ids?: unknown): void {
    const active = this.activeChecks()
    if (!active.length) throw new Error('This project has no saved checks yet.')
    let list = active
    if (ids !== undefined && ids !== null) {
      if (!Array.isArray(ids) || ids.some((i) => typeof i !== 'string')) throw new Error('The checks to run must be sent as a list of ids.')
      list = active.filter((c) => (ids as string[]).includes(c.id))
      if (!list.length) throw new Error('That saved check is not there any more.')
    }
    const all = list.length === active.length
    this.start(all ? 'Run the saved checks' : list.length === 1 ? `Run the saved check “${list[0].name}”` : `Run ${list.length} saved checks`, {
      savedChecks: all ? [] : list.map((c) => c.id)
    })
  }

  /** Delete in the Checks dialog: retires the check (it no longer runs). Undo never brings it back. */
  deleteCheck(id: unknown): Promise<void> {
    return this.exclusive('the delete', async () => {
      if (this.running) throw new Error('Wait for the current task to finish (or press Stop) first.')
      const check = this.activeChecks().find((c) => c.id === id)
      if (!check) throw new Error('That saved check is not there any more.')
      check.retiredAt = Date.now()
      await this.saveNow()
    })
  }

  /** "This changed on purpose": retires the checks the saved-checks run of `taskId` found broken, as that task (Undo of it brings them back). */
  changedOnPurpose(taskId: unknown): Promise<void> {
    return this.exclusive('retiring the checks', async () => {
      if (this.running) throw new Error('Wait for the current task to finish (or press Stop) first.')
      const id = String(taskId)
      const task = this.data.tasks.find((t) => t.id === id)
      const run = this.data.checkRuns?.find((r) => r.taskId === id)
      if (!task || !run || task.undone) throw new Error('Those saved-check results are out of date (the task they belong to was undone, or they are too old to keep). Run the checks again from Checks.')
      // Only checks whose latest result is still this run's "broken" (a later run may have found one working again).
      const broken = new Set(run.results.filter((r) => r.result === 'broken').map((r) => r.id))
      const list = this.activeChecks().filter((c) => broken.has(c.id) && c.last?.at === run.at && c.last.result === 'broken')
      if (!list.length) throw new Error('Those saved-check results are out of date: none of those checks is still broken and saved (a later run, a retire or an undo changed them).')
      const now = Date.now()
      for (const c of list) {
        c.retiredBy = id
        c.retiredAt = now
      }
      // The task has something to undo now.
      if (task.unchanged) {
        delete task.unchanged
        this.emit({ type: 'tasks', tasks: this.data.tasks })
      }
      // The buttons go: there is nothing left to fix or retire.
      for (const item of this.data.timeline) {
        if (item.kind === 'notice' && item.taskId === id && (item.changedOnPurpose || item.fixCheck)) {
          delete item.changedOnPurpose
          delete item.fixCheck
          this.emit({ type: 'item', item: { ...item } })
        }
      }
      const one = list.length === 1
      this.notice(
        `Retired ${one ? 'the saved check' : `${list.length} saved checks`} ${list.map((c) => `“${c.name}”`).join(', ')}, since ${one ? 'it' : 'they'} changed on purpose: ${one ? 'it' : 'they'} won't run any more. Undoing “${task.title}” brings ${one ? 'it' : 'them'} back.`,
        'ok',
        id
      )
      await this.saveNow()
    })
  }

  /** "Fix these" on a saved-checks notice: a normal task built from the stored results and checks, never from the screen. */
  private startFixSavedChecks(task: TaskRecord): void {
    const run = this.data.checkRuns!.find((r) => r.taskId === task.id)!
    if (task.undone) throw new Error('Those saved-check results are out of date (the task they belong to was undone). Run the checks again from Checks.')
    const active = new Map(this.activeChecks().map((c) => [c.id, c]))
    const latest = (c: SavedCheck | undefined): c is SavedCheck => !!c && c.last?.at === run.at && c.last.result === 'broken'
    const items = run.results.flatMap((r) => (r.result === 'broken' && latest(active.get(r.id)) ? [{ check: active.get(r.id)!, detail: r.detail }] : []))
    if (!items.length) throw new Error('Those saved-check results are out of date: none of those checks is still broken and saved (a later run, a retire or an undo changed them).')
    this.start(fixSavedChecksTask(items), { shown: FIX_SAVED_SHOWN })
  }

  /** The automatic run at the end of a normal task that changed files: the checks saved before it. */
  private async autoChecks(task: TaskRecord, signal: AbortSignal, snap: Snapshotter | null): Promise<void> {
    const due = this.activeChecks().filter((c) => c.createdBy !== task.id)
    if (!due.length || !this.deps.checkPage) return
    // Background commands only show their changes to the restore point.
    if (snap) await this.refreshFiles(task, snap, { rescan: false }).catch(() => undefined)
    // A copy restore point sees only what the file tools changed: after any command the changes are unknown, so the checks run.
    const unknown = snap?.kind === 'copy' && task.steps.some((s) => COMMAND_TOOLS.has(s.tool))
    if (!task.files.length && !unknown) return
    // The model's background commands may hold the app's port and files.
    await this.background.stopAll()
    if (signal.aborted) throw new StopTask()
    await this.runSavedChecks(task, due, signal)
  }

  /** A task that only runs saved checks (Checks dialog). */
  private async ownerChecks(task: TaskRecord, ids: string[], signal: AbortSignal): Promise<void> {
    const active = this.activeChecks()
    const list = ids.length ? active.filter((c) => ids.includes(c.id)) : active
    if (!list.length) {
      this.notice('There are no saved checks to run (they may have been deleted).', 'info', task.id)
      return
    }
    if (!this.deps.checkPage) {
      this.notice('Checking pages is not available here, so the saved checks cannot run.', 'warn', task.id)
      return
    }
    await this.runSavedChecks(task, list, signal)
  }

  /**
   * Runs saved checks one at a time (the check window is shared), within CHECKS_TOTAL_MS, and posts one results notice.
   * A failure of the runner itself never fails the task: it is said, and Stop still stops.
   */
  private async runSavedChecks(task: TaskRecord, list: SavedCheck[], signal: AbortSignal): Promise<void> {
    this.checksStarted = true
    const budget = new Budget(CHECKS_TOTAL_MS)
    const n = list.length
    const step = this.addStep(task, {
      title: n === 1 ? 'Checking that what worked before still works' : `Checking that what worked before still works (${n} checks)`,
      tool: 'saved_checks',
      status: 'running',
      detail: list.map((c) => `${c.name} (${pageLabel(c.page)})`).join('\n')
    })
    this.setStatus({ phase: 'working', text: 'Checking that what worked before still works…' })
    const results: { check: SavedCheck; result: CheckResultKind; detail: string }[] = []
    let app: AppForChecks | null = null
    try {
      // At the careful level, one question for trying out the pages of the whole run.
      const ok = await budget.paused(() =>
        this.approve(
          step,
          { type: 'page' },
          { action: `Click and type in your app's pages for ${n === 1 ? 'a saved check' : `${n} saved checks`}`, detail: list.map(describeCheck).join('\n'), why: SAVED_CHECKS_WHY },
          signal,
          { oneTime: true }
        )
      )
      if (!ok) {
        for (const c of list) results.push({ check: c, result: 'could-not-run', detail: 'you did not allow trying out the pages' })
      } else {
        if (list.some((c) => c.page.kind === 'server')) app = await this.appForChecks(task, signal, budget, false)
        for (const [i, c] of list.entries()) {
          if (signal.aborted) throw new StopTask()
          this.setStatus({ phase: 'working', text: `Checking that what worked before still works… (${i + 1} of ${n})` })
          const r: CheckOutcome =
            c.page.kind === 'server' && (!app || 'why' in app)
              ? { result: 'could-not-run', detail: app && 'why' in app ? app.why : 'your app is not running' }
              : await this.runOneCheck(c, app && 'origin' in app ? app.origin : undefined, signal, budget)
          results.push({ check: c, result: r.result, detail: r.detail })
        }
      }
    } catch (e) {
      if (e instanceof StopTask || signal.aborted) throw e
      this.updateStep(step, { status: 'error', note: (e as Error).message })
      this.notice(`I couldn't run the saved checks: ${(e as Error).message}`, 'warn', task.id)
      // None of them ran: for the queue that is "could not run", never a clean result.
      this.endChecks = { works: 0, broken: 0, couldNotRun: n }
      return
    } finally {
      if (app && 'stop' in app && app.stop) await app.stop().catch(() => undefined)
    }
    const at = Date.now()
    for (const r of results) r.check.last = { at, result: r.result, detail: r.detail }
    const count = (kind: CheckResultKind): number => results.filter((r) => r.result === kind).length
    this.endChecks = { works: count('works'), broken: count('broken'), couldNotRun: count('could-not-run') }
    this.data.checkRuns = [...(this.data.checkRuns ?? []).filter((x) => x.taskId !== task.id), { taskId: task.id, at, results: results.map((r) => ({ id: r.check.id, result: r.result, detail: r.detail })) }]
    const notice = resultsNotice(results.map((r) => ({ name: r.check.name, result: r.result, detail: r.detail })))
    const word = { works: 'works', broken: 'broken', 'could-not-run': 'could not run' } as const
    this.updateStep(step, { status: notice.broken ? 'error' : 'done', output: results.map((r) => `${r.check.name}: ${word[r.result]}. ${r.detail}`).join('\n') })
    this.addItem({ id: randomUUID(), kind: 'notice', text: notice.text, tone: notice.tone, taskId: task.id, ...(notice.broken ? { fixCheck: true, changedOnPurpose: true } : {}) })
  }

  /** Runs one check in the hidden window (from a fresh page) and judges it. */
  private async runOneCheck(check: SavedCheck, origin: string | undefined, signal: AbortSignal, budget: Budget): Promise<CheckOutcome> {
    const left = budget.left()
    if (left < MIN_CHECK_MS) return { result: 'could-not-run', detail: 'time ran out' }
    const target = await checkTarget(this.root, check.page, origin).catch((e: Error) => e)
    if (target instanceof Error) {
      return check.page.kind === 'file'
        ? { result: 'broken', detail: `its page ${check.page.path} is not a file in the project any more` }
        : { result: 'could-not-run', detail: target.message }
    }
    let report: PageReport
    const limitMs = Math.min(CHECK_LIMIT_MS, left)
    try {
      report = await this.deps.checkPage!(target, CHECK_WAIT_MS, signal, check.actions, { limitMs })
    } catch (e) {
      if (signal.aborted) throw new StopTask(STOPPED_MIDWAY)
      return { result: 'could-not-run', detail: `the check window could not be set up (${(e as Error).message})` }
    }
    if (signal.aborted) throw new StopTask(STOPPED_MIDWAY)
    // A server page is opened only on an app that answered just before (it was waited for), so an app that then stops
    // answering is broken; a step that used the whole time limit (not one cut short by the run's budget) is too slow.
    return { ...judgeCheck(report, check, target, { appAnswered: check.page.kind === 'server', fullLimit: limitMs >= CHECK_LIMIT_MS }), report }
  }

  /**
   * Gets the owner's app answering for server pages. In order: (save_check only) a background command of the model
   * that shows a local address; the app "Run my app" runs now (left running); else the Run my app command, started
   * here after the same checks and approval as a command, and stopped afterwards.
   */
  private async appForChecks(task: TaskRecord, signal: AbortSignal, budget: Budget, preferModel: boolean, given?: string): Promise<AppForChecks> {
    // Stop and closing the project end this at once: nothing is started after either.
    const live = (): void => {
      if (signal.aborted || this.closed) throw new StopTask()
    }
    live()
    if (preferModel) {
      // save_check's first run: an app this project runs (a background command the model started, or Run my app).
      // The address the model gave picks among them (it may run several servers); it is never used on its own, so no
      // other service on this computer is clicked in.
      const ours: string[] = []
      for (const b of this.background.running()) {
        const url = findLocalUrl(this.background.peek(b.id)?.output ?? '')
        if (url) ours.push(new URL(url).origin)
      }
      const run = this.deps.appRun?.()
      const runUrl = run?.running ? (run.url ?? findLocalUrl(run.output ?? '')) : undefined
      if (runUrl) ours.push(new URL(runUrl).origin)
      const order = given && ours.includes(given) ? [given, ...ours.filter((o) => o !== given)] : ours.filter((o) => !runUrl || o !== new URL(runUrl).origin)
      for (const origin of order) {
        const ok = await answers(`${origin}/`, 3000, signal)
        live()
        if (ok) return { origin }
      }
    }
    const owner = this.deps.appRun?.()
    if (owner?.running) {
      return this.waitForApp(() => {
        const s = this.deps.appRun?.()
        return { url: s?.url ?? findLocalUrl(s?.output ?? ''), running: !!s?.running }
      }, budget, signal)
    }
    const saved = this.data.runCommand
    let command = saved ?? (await detectRunCommand(this.root))
    live()
    if (!command) return { why: 'there is no known way to start your app (click Run my app once, or ask the AI to work it out)' }
    if (command.startsWith(OPEN_PREFIX)) return { why: 'your app is a web page file, not a server' }
    const byOwner = !!saved && this.data.runCommandByOwner === true
    // Installing the app's pieces is part of starting it, asked about together, and run as its own step (it can take minutes).
    let install = false
    const combined = /^npm install; if \(\$LASTEXITCODE -eq 0\) \{ (.+) \}$/.exec(command)
    if (combined) {
      command = combined[1]
      install = true
    } else if (/^\s*npm\s+(?:start|run)\b/i.test(command) && (await fs.stat(`${this.root}/package.json`).then(() => true, () => false)) && !(await fs.stat(`${this.root}/node_modules`).then(() => true, () => false))) {
      install = true
    }
    live()
    // The same rules as "Run my app": a command the owner typed is checked like any command; one the AI wrote also may not hide what it runs.
    const classify = (c: string) => (byOwner ? classifyCommand(c, this.root) : classifyStartCommand(c, this.root))
    const verdicts = install ? [classify('npm install'), classify(command)] : [classify(command)]
    const refused = verdicts.find((v) => v.verdict === 'refuse')
    if (refused?.verdict === 'refuse') return { why: `its start command isn't safe to run (${refused.reason.replace(/\.$/, '')})` }
    // The package.json scripts these run (start's prestart/start/poststart, install's own scripts) are checked the same way.
    const scriptCheck = (): ReturnType<ProjectSession['checkScripts']> => this.checkScripts([...(install ? ['npm install'] : []), command], classify)
    const scripts = await scriptCheck()
    live()
    if (scripts.refused) return { why: `its start script isn't safe to run (${scripts.refused})` }
    const risks = [...verdicts.flatMap((v) => (v.verdict === 'ask' ? v.risks : [])), ...scripts.risks]
    const shown = `${install ? `npm install\n${command}` : command}${scripts.lines.length ? `\n\npackage.json scripts this runs:\n${scripts.lines.join('\n')}` : ''}`
    const step = this.addStep(task, { title: 'Starting your app for the saved checks', tool: 'start_background_command', status: 'running', detail: shown })
    // What the start runs (package.json's scripts, the files the command names), read when asking and again right
    // before starting: a change in between (a background process, npm install's own scripts) means it is not started.
    const script = await startScriptKey(this.root, command)
    live()
    // Asked like any command at the owner's level (risks always), and never kept for the rest of the task.
    const ok = await budget.paused(() =>
      this.approve(
        step,
        risks.length ? risks.map((r): ActionKind => ({ type: 'command', risk: r.kind })) : { type: 'command' },
        {
          action: install ? 'Install the pieces your app needs and start it, to run the saved checks' : 'Start your app to run the saved checks',
          detail: shown,
          risk: risks.length ? risks.map((r) => r.reason).join(' ') : undefined,
          why: START_FOR_CHECKS_WHY
        },
        signal,
        { oneTime: true }
      )
    )
    live()
    if (!ok) {
      this.updateStep(step, { status: 'skipped', note: "You didn't allow this." })
      return { why: 'you did not allow starting your app' }
    }
    const onOutput = this.liveOutput(step)
    if (install) {
      const r = await budget.paused(() => runCommand('npm install', { cwd: this.root, timeoutMs: 10 * 60_000, signal, onOutput }))
      if (r.stopped) throw new StopTask(STOPPED_MIDWAY)
      live()
      if (r.exitCode !== 0) {
        this.updateStep(step, { status: 'error', note: 'Installing failed.' })
        return { why: "installing the pieces your app needs failed" }
      }
    }
    // Read again right before the start: checked again, and it must be what the owner was asked about.
    const again = await scriptCheck()
    const now = await startScriptKey(this.root, command)
    live()
    if (again.refused) {
      this.updateStep(step, { status: 'error', note: `Not started: its start script isn't safe to run (${again.refused}).` })
      return { why: `its start script isn't safe to run (${again.refused})` }
    }
    if (now !== script) {
      this.updateStep(step, { status: 'error', note: 'Not started: its start script changed while starting.' })
      return { why: 'its start script changed while starting' }
    }
    const id = this.background.run(command, this.root, onOutput)
    const stop = async (): Promise<void> => void (await this.background.stop(id))
    try {
      const ready = await this.waitForApp(() => {
        const p = this.background.peek(id)
        return { url: p ? findLocalUrl(p.output) : undefined, running: !!p?.running }
      }, budget, signal)
      if ('why' in ready) {
        await stop()
        this.updateStep(step, { status: 'error', note: `Not ready: ${ready.why}.` })
        return ready
      }
      this.updateStep(step, { status: 'done' })
      return { origin: ready.origin, stop }
    } catch (e) {
      await stop().catch(() => undefined)
      throw e
    }
  }

  /** Waits (up to APP_START_WAIT_MS and the time left) for the app to show a local address and answer there. */
  private async waitForApp(state: () => { url?: string; running: boolean }, budget: Budget, signal: AbortSignal): Promise<{ origin: string } | { why: string }> {
    const until = Date.now() + Math.max(0, Math.min(APP_START_WAIT_MS, budget.left()))
    for (;;) {
      if (signal.aborted) throw new StopTask()
      const s = state()
      if (s.url) {
        while (Date.now() < until) {
          if (await answers(s.url, 2000, signal)) return { origin: new URL(s.url).origin }
          if (signal.aborted) throw new StopTask()
          await sleep(300, signal)
        }
        return { why: 'your app did not answer at its address in time' }
      }
      if (!s.running) return { why: 'your app stopped before it was ready' }
      if (Date.now() >= until) return { why: 'your app did not show a local address in time' }
      await sleep(300, signal)
    }
  }

  /** The package.json scripts these commands run, checked like the commands themselves. */
  private async checkScripts(commands: string[], classify: (c: string) => ReturnType<typeof classifyCommand>): Promise<{ refused?: string; risks: CommandRisk[]; lines: string[] }> {
    const list = (await Promise.all(commands.map((c) => packageScripts(this.root, c)))).flat()
    const found: CommandRisk[] = []
    for (const s of list) {
      const v = classify(s.body)
      if (v.verdict === 'refuse') return { refused: `${s.name}: ${v.reason.replace(/\.$/, '')}`, risks: [], lines: [] }
      if (v.verdict === 'ask') found.push(...v.risks)
    }
    return { risks: found, lines: list.map((s) => `${s.name}: ${s.body}`) }
  }

  /** "Check my app": stops what the check started in the background, and waits for it. */
  private async stopCheckBackground(): Promise<void> {
    const ids = [...this.checkBackgroundIds]
    this.checkBackgroundIds = new Set()
    await Promise.all(ids.map((id) => this.background.stop(id).catch(() => undefined)))
  }

  /** Makes sure the model is loaded and learns its context length and chat template. */
  /**
   * `named`: the loading status names the model. `strict` (a switch to another model mid-task): ANY failure to read the model's
   * properties counts as a failed load, since announcing a switch to a model that can't answer would end the task at its first turn.
   * `beside` (a second look, which is no task): its own headers and loading line; no status, notice or task state is touched.
   */
  private async prepareModel(model: string, signal: AbortSignal, opts: { named?: boolean; strict?: boolean; beside?: { headers: Record<string, string>; loading: () => void } } = {}): Promise<number> {
    const { beside } = opts
    const headers = (): Record<string, string> => beside?.headers ?? this.requestHeaders()
    const info = this.deps.models().find((m) => m.id === model)
    if (!info?.loaded) {
      if (beside) beside.loading()
      else this.setStatus({ phase: 'loading', text: `Loading ${opts.named ? shortModelName(model) : 'the model'}… (this can take a minute)` })
      this.deps.activity('loading')
    }
    let nCtx: number | undefined
    let vision = false
    try {
      const props = await this.deps.client.modelProps(model, signal, headers())
      nCtx = props.nCtx
      vision = props.vision
    } catch (e) {
      if (signal.aborted) throw e
      const status = (e as { status?: number }).status
      // A 503 means loading failed, a 409 that a rental said no; other errors only cost us the extra details (not in a switch).
      if (status === 503 || isModelTrouble(e) || opts.strict) throw e
    }
    this.deps.activity('working')
    this.deps.refreshModels()
    // RulZ LLM Suite may have reloaded the model with another context since the props were cached;
    // its model list says what the model is loaded with now, so that wins (and stale props go).
    const fresh = await this.deps.client
      .listModels()
      .then((list) => list.find((m) => m.id === model))
      .catch(() => undefined)
    if (fresh?.loadedContext && nCtx !== undefined && fresh.loadedContext !== nCtx) {
      this.deps.client.forgetProps(model)
      // Fetched again: the chat template in them decides the tool-argument fix for this task.
      const again = this.deps.client.modelProps(model, signal, headers())
      vision = (await (opts.strict ? again : again.catch(() => undefined)))?.vision ?? vision
    }
    const size = [fresh?.loadedContext, nCtx, info?.loadedContext].find((n): n is number => typeof n === 'number' && n > 0) ?? DEFAULT_CTX
    if (beside) return size
    this.taskVision = vision
    if (size <= SMALL_CONTEXT && !this.warnedSmallContext) {
      this.warnedSmallContext = true
      this.notice(
        `The model is loaded with a small working memory (${Math.round(size / 1024)}K tokens), so in bigger projects I'll have to tidy up my notes often and may forget details. ` +
          (info?.cloud ? "For bigger projects, raise the model's context limit on LLM Suite's OpenRouter page." : 'For bigger projects, load the model in RulZ LLM Suite with a larger context length (32K or more).'),
        'warn'
      )
    }
    return size
  }

  /** Runs the model until it answers without a tool call: 'done', or 'cut-off' when its replies kept getting cut off. */
  private async loop(task: TaskRecord, signal: AbortSignal, snap: Snapshotter | null): Promise<'done' | 'cut-off'> {
    const settings = this.deps.settings()
    let limit = settings.maxSteps
    let steps = 0
    /** Checklist updates in a row with no step of the work between them. */
    let planOnly = 0
    let textCalls = 0
    /** The last reply was the closing words along with ticking off the whole checklist: nothing more has to come (unless a note of the owner's follows). */
    let closed = false
    let cutOffs = 0
    let overflowRetried = false
    const guard = new LoopGuard()

    for (;;) {
      if (signal.aborted) throw new StopTask()
      // Read every turn: "Get help from another model" can switch the model (and its context) mid-task.
      const model = this.taskModel!.model
      const nCtx = this.nCtx
      this.deliverNotes(task)
      const request = await this.buildRequest(model, nCtx, signal)
      // Tidying up can take a minute: a note written meanwhile goes in now, not after a whole reply that doesn't know of it.
      if (this.notes.size) continue
      let turn: Awaited<ReturnType<ProjectSession['streamTurn']>>
      try {
        turn = await this.streamTurn(task, model, request, nCtx, signal)
      } catch (e) {
        // The server counted more tokens than estimated (text in Chinese, minified code): estimate
        // higher, which tidies up the history harder, and try once more.
        if (signal.aborted || overflowRetried || !isContextOverflow(e)) throw e
        overflowRetried = true
        this.scale = Math.min(MAX_TOKEN_SCALE * 1.6, Math.max(this.scale * 1.5, 1.5))
        continue
      }
      overflowRetried = false
      if (turn.cut) {
        // Keep what the model had so far, then hand it the notes along with its thinking.
        this.data.messages.push({ role: 'assistant', content: cutTurnContent(cleanContent(turn.content)), item: turn.itemId })
        this.deliverNotes(task, turn.cut)
        continue
      }
      const content = cleanContent(turn.content)
      const calls = turn.toolCalls
      // Nothing but thinking (some models write their tool call there, or stop right after it): ask for the rest. The empty
      // reply stays out of the history; some chat templates refuse one.
      const empty = !calls.length && !content && turn.finishReason !== 'length' && !(closed && this.data.messages.at(-1)?.role === 'tool')
      if (empty && ++textCalls <= MAX_TEXT_CALLS) {
        this.data.messages.push({
          role: 'user',
          content: '[Note: Your last reply had no answer and no tool call in it. If the work is not finished, call the next tool using the tool-calling format; if it is, write your answer to the owner.]'
        })
        continue
      }
      this.data.messages.push({ role: 'assistant', content, item: turn.itemId, ...(calls.length ? { tool_calls: calls } : {}) })

      if (!calls.length) {
        // Cut off first: a tool call that was cut off comes through as text, and the fix for it is
        // writing in smaller parts, not the tool-calling format.
        if (turn.finishReason === 'length') {
          if (++cutOffs <= MAX_TEXT_CALLS) {
            this.data.messages.push({
              role: 'user',
              content: `${CUT_OFF_NOTE} Continue from where you stopped; write big files in smaller parts.]`
            })
            continue
          }
          this.notice(
            this.deps.models().find((m) => m.id === model)?.cloud
              ? "My replies kept getting cut off before they were finished, so I stopped here. Start a new task or raise the model's context limit on LLM Suite's OpenRouter page."
              : "My replies kept getting cut off before they were finished, so I stopped here. If the model's working memory is nearly full, start a new task or load the model with a larger context length in RulZ LLM Suite.",
            'warn',
            task.id
          )
          return 'cut-off'
        }
        // Tool calls that came through as plain text: ask for a proper call.
        const asText = /<tool_call>|<function=/.test(content)
        if (asText && ++textCalls <= MAX_TEXT_CALLS) {
          this.data.messages.push({
            role: 'user',
            content: '[Note: Your last tool call came through as plain text, so nothing ran. Call the tool again using the tool-calling format.]'
          })
          continue
        }
        // A note that came in during the final reply: the model gets to act on it.
        if (this.notes.size) continue
        // A practice task goes on to its grading (without an answer it counts as failed); any other task that got nowhere is no success.
        const practice = this.practiceOnly || !!task.re?.practice
        if (asText) {
          const message = 'The model kept writing its tool calls as plain text, so they did not run. Try again, or choose another model.'
          if (!practice) throw new FriendlyError(message)
          this.notice(message, 'warn', task.id)
        } else if (empty) {
          if (!practice && !task.steps.length) throw new FriendlyError('The model stopped without an answer and without doing anything. Try again, or choose another model.')
          this.notice('The model stopped without a final answer. Look at the steps and files to see what was done, or ask it to go on.', 'warn', task.id)
        }
        return 'done'
      }
      this.toolRounds++
      textCalls = 0
      cutOffs = 0

      let trip: GuardTrip | null = null
      let planLoop = false
      let lastTitle = ''
      this.shotsThisStep = 0
      /** Screenshots this step took: they go in one message after ALL the tool results (never between them). */
      const shots: { id: string; name: string; tool: string }[] = []
      let shotsKept = false
      try {
        for (const call of calls) {
          if (signal.aborted) break
          const { result, title, quiet } = await this.execute(task, call, signal, snap, turn)
          this.data.messages.push({ role: 'tool', tool_call_id: call.id, content: result.text })
          if (result.screenshot) shots.push({ ...result.screenshot, tool: call.function.name })
          if (quiet) {
            // Keeping the checklist up to date isn't a step of the work: it doesn't use up the step
            // limit, and it is kept from the guard, where a checklist update between two tries of
            // the same failing command would make them look like progress. Nothing but checklist
            // updates is going round in circles too.
            if (++planOnly >= PLAN_ONLY_LIMIT) planLoop = true
            continue
          }
          planOnly = 0
          steps++
          lastTitle = title
          trip = guard.record(call.function.name, call.function.arguments, result.isError, result.text) ?? trip
        }
        if (signal.aborted) throw new StopTask()
        if (shots.length) await this.pushScreenshots(shots)
        shotsKept = true
        closed = !!content && calls.every((c) => c.function.name === PLAN_TOOL) && !!task.plan?.length && task.plan.every((p) => p.status === 'done')
      } finally {
        // Stopped (or failed) before the screenshots got their place in the history: nothing would ever remove their files.
        if (!shotsKept && shots.length) await this.removeAttachments(shots.map((s) => s.id))
      }

      if (trip || planLoop) {
        const message =
          trip === 'repeating'
            ? `I seem to be going round in circles: I've done "${lastTitle}" three times in a row. Should I keep going, try a different approach, or stop?`
            : trip === 'errors'
              ? `I've hit five problems in a row (the last one: ${guard.lastError.split('\n')[0].slice(0, 160)}). Should I keep going, try a different approach, or stop?`
              : "I seem to be going round in circles: I keep updating my checklist without doing any of the work. Should I keep going, try a different approach, or stop?"
        await this.handleStuck(task, message, trip ?? 'repeating', signal)
        guard.reset()
        planOnly = 0
      }
      if (steps >= limit) {
        await this.handleStuck(task, `I've taken ${steps} steps on this task so far. Should I keep going?`, 'limit', signal)
        limit = steps + settings.maxSteps
      }
    }
  }

  /**
   * One message made up for the screenshots of a step, after the step's tool results (a tool result can't carry a picture on
   * many servers). It is marked `synthetic`, so nothing treats it as a request of the owner's. Screenshots of earlier steps of this
   * task are replaced by text for the model from now on (selectImages), so their files are removed here: at most one per task stays.
   */
  private async pushScreenshots(shots: { id: string; name: string; tool: string }[]): Promise<void> {
    const older = this.data.messages.slice(this.taskStart).filter((m) => m.synthetic === 'screenshot')
    this.data.messages.push({
      role: 'user',
      synthetic: 'screenshot',
      content: [
        { type: 'text', text: `[The screenshot${shots.length === 1 ? '' : 's'} from the ${[...new Set(shots.map((s) => s.tool))].join(' and ')} call${shots.length === 1 ? '' : 's'} above.]` },
        ...shots.map((s) => ({ type: 'image' as const, attachment: s.id, name: s.name }))
      ]
    })
    // Only the step's last screenshot is shown to the model (selectImages): the others of this step go too.
    await this.removeAttachments([...imageIds(older), ...shots.slice(0, -1).map((s) => s.id)])
  }

  /** Deletes stored pictures by id (screenshots nothing shows any more); a failure is ignored. */
  private async removeAttachments(ids: string[]): Promise<void> {
    const store = this.deps.pdf?.attachments
    if (store) for (const id of ids) await store.remove(this.root, id).catch(() => undefined)
  }

  /** Puts the waiting notes into the conversation (and the timeline, where they now apply). */
  private deliverNotes(task: TaskRecord, cut?: { thinking: string }): void {
    const notes = this.notes.take()
    if (!notes.length && !cut) return
    for (const n of notes) this.addItem({ id: randomUUID(), kind: 'user', text: n.text, taskId: task.id, note: cut ? 'cut' : 'queued' })
    this.data.messages.push({ role: 'user', content: noteMessage(notes.map((n) => n.text), cut) })
    this.emit({ type: 'notes', notes: this.notes.pending })
  }

  private async handleStuck(task: TaskRecord, message: string, reason: GuardTrip | 'limit', signal: AbortSignal): Promise<void> {
    this.notice(message, 'warn', task.id)
    // Nobody is watching a batch task: stuck ends it as an error instead of waiting for a decision.
    if (this.unattended) {
      this.stuckEnd = true
      throw new FriendlyError('Stopped: the agent got stuck.')
    }
    // Asked again after a refused or failed "Get help from another model".
    for (;;) {
      const others = this.helperModels(task, reason)
      const answer = await this.ask({ kind: 'stuck', message, reason, ...(others.length ? { others } : {}) }, signal)
      if (!answer || answer.kind !== 'stuck' || answer.decision === 'stop') throw new StopTask()
      if (answer.decision === 'helper') {
        // Never trusted: the client may be old, wrong or hostile. Checked against the list as it is now.
        const refusal = this.helperRefusal(task, reason, answer)
        if (refusal) {
          this.notice(refusal, 'warn', task.id)
          continue
        }
        if (await this.switchModel(task, answer.model, signal)) return
        continue
      }
      if (answer.decision === 'change') {
        const said = answer.text?.trim()
        if (said) this.addItem({ id: randomUUID(), kind: 'user', text: said, taskId: task.id, answer: true })
        this.data.messages.push({
          role: 'user',
          content: said
            ? `[The owner paused you because you seemed stuck and says:] ${said}`
            : '[The owner paused you because you seemed stuck and asks you to try a different approach. Think about why the last attempts failed and change course.]'
        })
      }
      return
    }
  }

  /**
   * The models "Get help from another model" offers: every model the model picker shows except the one in use (a rental that is
   * reconnecting can't take over now). None at the step limit (that pause isn't about being stuck), in batch, practice,
   * "Check my app" and read-only tasks, and in a task that only runs saved checks.
   */
  private helperModels(task: TaskRecord, reason: GuardTrip | 'limit'): StuckHelperModel[] {
    const current = this.taskModel
    if (!current || reason === 'limit' || this.unattended || this.checking || this.readOnly || task.re?.practice || task.request?.savedChecks) return []
    return this.deps
      .models()
      .filter((m) => m.id !== current.model && !m.rental?.reconnecting)
      .sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.id.localeCompare(b.id))
      .map((m) => ({ id: m.id, label: shortModelName(m.id), where: m.cloud ? 'cloud' : m.rental ? 'rental' : 'local' }))
  }

  /** Why a "helper" answer can't be followed (null: it can). A rental's or an OpenRouter model needs the owner's explicit yes. */
  private helperRefusal(task: TaskRecord, reason: GuardTrip | 'limit', answer: { model?: unknown; offMachineOk?: unknown }): string | null {
    const offered = this.helperModels(task, reason)
    if (!offered.length) return "Getting help from another model isn't possible in this task."
    const id = answer.model
    if (typeof id !== 'string' || !id) return 'No model was chosen. Choose one of the models in the list.'
    if (id === this.taskModel?.model) return `${shortModelName(id)} is already working on this task. Choose another model.`
    const info = offered.find((m) => m.id === id)
    if (!info) return `${shortModelName(id)} isn't in RulZ LLM Suite's model list now. Choose another model.`
    if (info.where === 'cloud' && answer.offMachineOk !== true) return CLOUD_NEEDS_YES
    if (info.where === 'rental' && answer.offMachineOk !== true) return RENTAL_NEEDS_YES
    return null
  }

  /**
   * Carries on the running task with another model: its mode settings and request headers, its context, whether it sees pictures,
   * and a fresh token-count correction. The settings are not changed. When it can't be loaded, the task goes back to the model it
   * had (loaded again if the Suite unloaded it meanwhile) and false is returned, so the question is asked again.
   */
  private async switchModel(task: TaskRecord, id: string, signal: AbortSignal): Promise<boolean> {
    const info = this.deps.models().find((m) => m.id === id)
    const before = { model: this.taskModel!, mode: this.taskMode, nCtx: this.nCtx, vision: this.taskVision, scale: this.scale, scaleModel: this.scaleModel }
    const name = shortModelName(id)
    this.setStatus({ phase: 'loading', text: `Loading ${name}… (this can take a minute)` })
    try {
      // The mode settings first: they decide the headers prepareModel's requests carry (a rental's model is refused without them).
      this.taskModel = { model: id, rental: !!info?.rental, cloud: !!info?.cloud }
      this.taskMode = await this.readModes(task, id, !!info?.rental, !!info?.cloud, signal)
      // Asked, not taken from the cache: properties cached by an earlier task say nothing about whether it loads now.
      this.deps.client.forgetProps(id)
      this.nCtx = await this.prepareModel(id, signal, { named: true, strict: true })
      // Stop pressed while the model list or the properties were read (not every request there takes the signal): nothing is committed.
      if (signal.aborted) throw new StopTask()
    } catch (e) {
      if (signal.aborted) throw new StopTask()
      this.taskModel = before.model
      this.taskMode = before.mode
      this.taskVision = before.vision
      this.nCtx = before.nCtx
      this.scale = before.scale
      this.scaleModel = before.scaleModel
      const why = e instanceof FriendlyError ? e.message : friendlyServerError(e)
      this.notice(`I couldn't load ${name} (${why}), so this task stays with ${shortModelName(before.model.model)}.`, 'warn', task.id)
      // The Suite may have unloaded the first model to make room: it is asked again (which loads it). Its cached properties (the
      // chat template behind the tool-argument fix, and vision) are replaced only by an answer: a failed request keeps them and the
      // vision flag just restored. A model that fails to load (503) or a rental that says no ends the task as usual.
      const old = before.model.model
      const refreshed = await this.deps.client.modelProps(old, signal, this.requestHeaders(), true).then(
        () => true,
        (err: unknown) => {
          if (signal.aborted || (err as { status?: number }).status === 503 || isModelTrouble(err)) throw err
          return false
        }
      )
      this.nCtx = await this.prepareModel(old, signal, { named: true })
      if (!refreshed) this.taskVision = before.vision
      return false
    }
    // The correction learnt from the old model's token counts says nothing about the new one's.
    this.scale = 1
    this.scaleModel = id
    // Loaded extra tools were capped by the old context: their definitions alone could fill a smaller one, and tidying up the
    // history can't shrink them.
    const unloaded = this.loadTools([])
    if (this.recorded(task) && !this.recordingStopped) {
      this.notice('Recording for training stopped: this task now uses two models.', 'info', task.id)
    }
    this.recordingStopped = true
    this.notice(`Switched to ${name} for the rest of this task.`, 'info', task.id)
    if (unloaded.length) {
      this.notice(`To fit ${name}'s smaller working memory, these extra tools were unloaded: ${unloaded.map((t) => t.qualifiedName).join(', ')}.`, 'info', task.id)
    }
    // The new model is told it takes over (for the model only, not shown as a message of the owner's).
    this.data.messages.push({ role: 'user', content: helperNote(unloaded.map((t) => t.qualifiedName)) })
    return true
  }

  private ask(req: DistributiveOmit<PendingPrompt, 'id'>, signal: AbortSignal): Promise<PromptAnswer | null> {
    // Stop pressed while this step was getting ready (e.g. starting a tool server): its 'abort'
    // event has already fired, so a question now could never be ended by Stop.
    if (signal.aborted) return Promise.resolve(null)
    // A batch task has nobody to ask: approvals are given ("allow for this task", no prompt shown),
    // questions get a note to decide alone. (Refusals by the safety rules never reach here.)
    if (this.unattended) {
      if (req.kind === 'approval') return Promise.resolve({ kind: 'approval', decision: 'allow-task' })
      if (req.kind === 'question') return Promise.resolve({ kind: 'question', text: UNATTENDED_ANSWER })
      return Promise.resolve({ kind: 'stuck', decision: 'stop' })
    }
    const request = { ...req, id: randomUUID() } as PendingPrompt
    const previous = this.statusNow
    return new Promise<PromptAnswer | null>((resolve) => {
      const onAbort = (): void => resolve(null)
      signal.addEventListener('abort', onAbort, { once: true })
      this.pending = {
        request,
        resolve: (a) => {
          signal.removeEventListener('abort', onAbort)
          resolve(a)
        }
      }
      this.emit({ type: 'prompt', prompt: request })
      this.setStatus({ phase: 'waiting', text: request.kind === 'question' ? 'Waiting for your answer' : 'Waiting for you' })
    }).finally(() => {
      this.pending = null
      this.emit({ type: 'prompt', prompt: null })
      this.setStatus(previous.phase === 'idle' ? { phase: 'working', text: 'Working…' } : previous)
    })
  }

  // ---------- talking to the model ----------

  /**
   * With "Record tasks for reverse-engineering training" on, each task is an RE session in RulZ LLM
   * Suite: its model turns carry the session header, and the Suite is told once what it is about.
   */
  /** Tasks from the RE panel are recorded when they ask to be; others when "Record tasks" is on. */
  private recorded(task: TaskRecord): boolean {
    return task.re ? task.re.record : this.deps.settings().reRecording
  }

  private reRecording(task: TaskRecord): Record<string, string> {
    // A task that switched models is recorded no further: a training sample never mixes two models.
    if (this.recordingStopped || !this.recorded(task)) return {}
    const id = `agent-${task.id}`
    if (!this.reDescribed.has(task.id)) {
      this.reDescribed.add(task.id)
      const re = task.re
      const asked = this.data.timeline.find((i) => i.kind === 'user' && i.taskId === task.id)
      // (The stored text is empty when the request was only attached files.)
      const goal = re?.goal ?? (task.request?.text || (asked?.kind === 'user' ? asked.text : task.title))
      void this.deps.client.describeReSession(id, {
        client: 'RulZ Coding Agent',
        title: task.title,
        target: re?.target ?? this.root,
        goal: goal.slice(0, 4000),
        ...(re ? { kind: re.kind } : {}),
        ...(re?.practice ? { practice: { taskId: re.practice.taskId, family: re.practice.family, tier: re.practice.tier } } : {})
      })
    }
    return { [RE_SESSION_HEADER]: id }
  }

  /** Checks a practice task's answer with RulZ LLM Suite and grades the recorded session. */
  private async gradePractice(task: TaskRecord, signal: AbortSignal): Promise<void> {
    const p = task.re!.practice!
    const reply = this.lastReply()
    try {
      // Stop must not wait for the server's answer (up to a minute): the client takes no signal, so the wait is cut here.
      const r = await abortable(this.deps.client.gradePractice(p.taskId, task.re!.target, reply), signal)
      Object.assign(p, { answer: r.answer, expected: r.expected, passed: r.passed })
      if (r.passed) this.notice(`✅ Practice solved: **${r.answer}** is right.`, 'ok', task.id)
      else if (!r.answer) this.notice(`❌ No \`ANSWER:\` line in the reply, so the practice task counts as failed. The answer was **${r.expected}**.`, 'warn', task.id)
      else this.notice(`❌ Practice failed: the answer given was **${r.answer}**, the right one is **${r.expected}**.`, 'warn', task.id)
      if (this.recorded(task)) {
        await this.deps.client.describeReSession(`agent-${task.id}`, {
          outcome: r.passed ? 'solved' : 'failed',
          practice: { taskId: p.taskId, family: p.family, tier: p.tier, ...(r.answer ? { answer: r.answer } : {}), expected: r.expected }
        })
      }
    } catch (e) {
      if (e instanceof StopTask) throw e
      this.notice(`I couldn't check the practice answer with RulZ LLM Suite: ${(e as Error).message}`, 'warn', task.id)
    }
  }

  private async buildRequest(model: string, nCtx: number, signal: AbortSignal): Promise<WireMessage[]> {
    // The budget is in estimated tokens, corrected by what the server counted last time.
    const budget = Math.floor((nCtx * CONTEXT_SHARE) / this.scale)
    const cap = this.deps.settings().modelSampling[model]?.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS
    const minReply = Math.min(MIN_REPLY_TOKENS, cap)
    for (let attempt = 0; ; attempt++) {
      // The system prompt only changes between tasks or when the notes are tidied up, so the
      // server's prompt cache keeps it and the history; what changes from step to step (running
      // background commands) goes in a note at the end instead.
      const system = systemPrompt({
        projectPath: this.root,
        projectName: this.root.split(/[\\/]/).pop() ?? this.root,
        date: new Date().toDateString(),
        // Capped here too: a project saved by an older version may have a summary that alone is too long for the model.
        summary: trimSummary(this.data.summary, summaryCap(nCtx)),
        memory: this.data.memory,
        pdfs: this.taskPdfs,
        skills: this.taskSkills,
        savedChecks: this.savingOffered(),
        instructions: this.deps.settings().instructions,
        extraTools: this.extraServers.length
          ? { servers: this.extraServers.map(serverLabel), advice: this.serverAdvice }
          : undefined,
        vision: this.taskVision,
        screenshots: this.screenshotsOffered(),
        appCheck: this.appOffered,
        // Part of the system string, so the context budget below counts it.
        suitePrompt: this.taskMode ? (modePrompt(this.taskMode.mode, this.taskMode.modes) ?? undefined) : undefined
      })
      this.noteBackground()
      // The pictures that go along (see selectImages) count in the budget; the others are already text.
      const view = selectImages(this.data.messages, this.taskStart, this.taskVision)
      const fit = fitMessages(view, budget, estimateTokens(system) + estimateTokens(JSON.stringify(this.toolDefs())))
      // Fitting the budget isn't enough if the reply would get less room than it needs.
      const roomy = nCtx - Math.ceil(fit.tokens * this.scale) - 256 >= minReply
      const range = (fit.fits && roomy) || attempt >= 3 ? null : summaryRange(this.data.messages, this.taskStart)
      if (!range) return [{ role: 'system' as const, content: system }, ...forModel(fit.messages)]
      await this.summarise(model, range, budget, signal)
    }
  }

  /**
   * Tells the model which background commands are still running, at the end of the history, but
   * only when that changes. The note stays where it was put: a note moved to the end at every step
   * would change an earlier message each time, and the server would have to read everything after
   * it again (including whole files the model wrote) instead of taking it from its prompt cache.
   */
  private noteBackground(): void {
    const note = backgroundNote(this.background.running())
    if (note === this.lastBackgroundNote) return
    // When the last one ends, the model is told so; otherwise the earlier note would still say they run.
    const text = note || NO_BACKGROUND_NOTE
    const last = this.data.messages[this.data.messages.length - 1]
    if (!last || (last.role !== 'user' && last.role !== 'tool')) return
    last.content = appendText(last.content, text)
    this.lastBackgroundNote = note
  }

  private async summarise(model: string, range: { from: number; to: number }, budget: number, signal: AbortSignal): Promise<void> {
    this.setStatus({ phase: 'thinking', text: 'Tidying up my notes to save space…' })
    const part = this.data.messages.slice(range.from, range.to)
    const before = trimSummary(this.data.summary, summaryCap(this.nCtx))
    const earlier = before.trim() ? `Summary of even earlier work:\n${before}\n\nTranscript:\n` : ''
    const maxChars = Math.max(4000, Math.floor((budget - 2500) * CHARS_PER_TOKEN) - earlier.length)
    let summary: string
    try {
      const reply = await this.deps.client.complete(
        model,
        [
          { role: 'system', content: SUMMARY_PROMPT },
          { role: 'user', content: earlier + transcript(part, maxChars) }
        ],
        1500,
        signal,
        this.requestHeaders(),
        (dollars) => this.addCost(this.current, dollars)
      )
      // Checked without the thinking: a reply that was all <think> (cut off while thinking) would
      // otherwise replace the summary, and everything folded into it, with nothing.
      summary = cleanContent(reply).trim()
      if (!summary) throw new Error('empty summary')
    } catch (e) {
      // A rental that said no (or lost its connection) is not a reason to make do with a mechanical summary. Nor is an OpenRouter
      // error: it ends the task, and buildRequest does not ask again.
      if (signal.aborted || isRentalTrouble(e) || (e instanceof ServerError && isCloudCode(e.code))) throw e
      summary = fallbackSummary(this.data.summary, part, summaryCap(this.nCtx))
    }
    this.data.summary = summary
    this.data.messages.splice(range.from, range.to - range.from)
    // Part of the current task: removing its exchange later doesn't remove this part (see forgetExchange).
    if (range.from > 0) this.data.messages[this.taskStart].folded = true
    // Screenshots in what was folded away are of no use any more.
    void this.releasePdfs(imageIds(part.filter((m) => m.synthetic)).map((id) => ({ id })))
    if (range.to <= this.taskStart) this.taskStart -= range.to - range.from
    // The note may have been in what was folded away; it is said again if anything still runs.
    this.lastBackgroundNote = lastBackgroundNoteIn(this.data.messages)
    this.tellSavedChecks()
    this.remindPlan()
  }

  /**
   * Tells the model the project's saved checks when the conversation doesn't say so already, at the end of the task's own
   * message. That is either new (the task starts) or follows a changed summary, so nothing the server has read is lost.
   */
  private tellSavedChecks(): void {
    if (!this.savingOffered()) return
    const note = savedChecksNote(this.activeChecks().map((c) => ({ id: c.id, name: c.name, page: pageLabel(c.page) })), this.data.messages)
    const opening = this.data.messages[this.taskStart]
    if (note && opening) opening.content = appendText(opening.content, note)
  }

  /** Saves the checklist the model sent (set_plan) on the task and shows it. */
  private setPlan(task: TaskRecord, args: Record<string, unknown>): ToolOutcome {
    const parsed = parsePlan(args)
    if ('error' in parsed) return { text: parsed.error, isError: true }
    task.plan = parsed.plan
    this.emit({ type: 'plan', taskId: task.id, plan: parsed.plan })
    this.scheduleSave()
    return { text: planResult(parsed.plan, parsed.dropped), isError: false }
  }

  /**
   * The model's checklist lives in its last set_plan call. When tidying up has folded that call into
   * the summary, the checklist is given again as a note, so a long task keeps its place. It goes in
   * as a message of its own: text added to a tool result is cut away when that result is shortened.
   */
  private remindPlan(): void {
    const plan = this.current?.plan
    if (!plan?.length || plan.every((p) => p.status === 'done')) return
    if (planInHistory(this.data.messages.slice(this.taskStart))) return
    this.data.messages.push({ role: 'user', content: planNote(plan) })
  }

  /** One model turn. `cut` is set when a note cut it short: the result then holds what came so far. */
  private async streamTurn(
    task: TaskRecord,
    model: string,
    messages: WireMessage[],
    nCtx: number,
    signal: AbortSignal
  ): Promise<TurnResult & { cut?: { thinking: string }; itemId?: string }> {
    const own = this.deps.settings().modelSampling[model]
    // The sampling of this task: the recommended values, LLM Suite's mode settings and the owner's own, merged on request fields.
    const mode = this.taskMode?.mode ?? modeOfTask(task)
    const modes = this.taskMode?.modes ?? null
    const sampling = taskSamplingFields(model, own, mode, modes)
    // With thinking skipped no thoughts will stream, so don't promise them.
    this.setStatus({
      phase: 'thinking',
      text: requestSkipsThinking(withApiOverride(sampling, modes)) ? 'Working… (thinking is off in the model settings)' : 'Thinking…'
    })
    this.deps.activity('working')
    let item: Extract<TimelineItem, { kind: 'assistant' }> | null = null
    const tools = this.toolDefs()
    const estimated = totalTokens(messages) + estimateTokens(JSON.stringify(tools))
    const cap = own?.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS
    // buildRequest already tidied up when the reply had too little room; if nothing more could go, ask
    // for what is left rather than more than the context holds.
    const maxTokens = Math.max(Math.min(LAST_RESORT_REPLY_TOKENS, cap), Math.min(cap, nCtx - Math.ceil(estimated * this.scale) - 256))
    const reHeaders = { ...this.reRecording(task), ...this.requestHeaders() }
    let result: TurnResult & { cut?: { thinking: string } }
    const turnSignal = this.notes.beginTurn(signal)
    try {
      // The sampling goes first: nothing in it can replace the model, the messages, the tools or the reply length.
      result = await this.deps.client.streamTurn({ ...sampling, model, messages, tools, max_tokens: maxTokens }, turnSignal, {
        loadImage: async (id) => this.deps.pdf?.attachments.readImage(this.root, id) ?? null,
        onProgress: (done, total) => {
          if (total > 4000) this.setStatus({ phase: 'thinking', text: `Reading the project notes… ${Math.round((done / total) * 100)}%` })
        },
        onReasoning: (text) => {
          if (!item) {
            item = { id: randomUUID(), kind: 'assistant', text: '', taskId: task.id }
            this.addItem(item)
          }
          item.reasoning = (item.reasoning ?? '') + text
          this.emit({ type: 'reasoning', itemId: item.id, text })
        },
        onContent: (text) => {
          if (!item) {
            item = { id: randomUUID(), kind: 'assistant', text: '', taskId: task.id }
            this.addItem(item)
          }
          if (!item.text) this.setStatus({ phase: 'thinking', text: 'Writing…' })
          item.text += text
          this.emit({ type: 'delta', itemId: item.id, text })
        },
        onToolDelta: () => {
          if (this.statusNow.phase !== 'working') this.setStatus({ phase: 'working', text: 'Preparing the next step…' })
        }
      }, reHeaders)
    } catch (e) {
      const cutByNote = this.notes.endTurn()
      // An OpenRouter error is never hidden by a note arriving at the same time: the task ends with it.
      if (!cutByNote || signal.aborted || (e instanceof ServerError && isCloudCode(e.code))) throw e
      // Cut short by a note: half-made tool calls are dropped, the text and thinking so far are kept.
      const partial = item as Extract<TimelineItem, { kind: 'assistant' }> | null
      result = { content: partial?.text ?? '', toolCalls: [], finishReason: 'interrupted', cut: { thinking: '' } }
    }
    this.notes.endTurn()
    const finished = item as Extract<TimelineItem, { kind: 'assistant' }> | null
    if (finished) {
      // Inline <think> text joins the separately sent reasoning.
      const { reasoning, answer } = splitThink(finished.text)
      finished.text = /<tool_call>|<function=/.test(answer) ? '' : answer
      const thinking = [finished.reasoning?.trim(), reasoning].filter(Boolean).join('\n\n')
      if (thinking) finished.reasoning = thinking
      else delete finished.reasoning
      if (result.cut) result.cut.thinking = thinking
      if (!finished.text && !thinking) {
        this.data.timeline = this.data.timeline.filter((i) => i.id !== finished.id)
        this.emit({ type: 'item', item: { ...finished, text: '' } })
      } else this.emit({ type: 'item', item: { ...finished } })
    }
    this.measure(result, estimated, nCtx)
    this.countDrafts(task, model, result)
    if (result.cost) this.addCost(task, result.cost)
    return { ...result, itemId: finished?.id }
  }

  /** Updates the Memory meter, and the estimate's correction, from the server's token counts. */
  private measure(result: TurnResult, estimated: number, nCtx: number): void {
    let context: ContextUsage
    if (result.usage) {
      this.scale = tokenScale(estimated, result.usage.prompt)
      context = { used: result.usage.prompt + result.usage.completion, size: nCtx, exact: true }
    } else {
      const reply = result.content + JSON.stringify(result.toolCalls)
      context = { used: Math.ceil((estimated + estimateTokens(reply)) * this.scale), size: nCtx, exact: false }
    }
    this.data.context = context
    this.emit({ type: 'context', context })
    this.scheduleSave()
  }

  /** Adds what an OpenRouter request cost (dollars, from the server's `usage.cost`) to the task. */
  private addCost(task: TaskRecord | null, dollars: number): void {
    if (!task || !(dollars > 0) || !Number.isFinite(dollars)) return
    task.cost = Math.round(((task.cost ?? 0) + dollars) * 1e8) / 1e8
    this.emit({ type: 'cost', taskId: task.id, cost: task.cost })
    this.scheduleSave()
  }

  /** Adds the turn's speculative-decoding numbers to the task's draft stats. */
  private countDrafts(task: TaskRecord, model: string, result: TurnResult): void {
    if (!result.gen) return
    if (this.deps.models().find((m) => m.id === model)?.cloud) return
    const draft = addDraft(task.draft, result.gen, this.deps.client.noDraftBaseline(model))
    if (!draft || draft === task.draft) return
    task.draft = draft
    this.emit({ type: 'draft', taskId: task.id, draft })
    this.scheduleSave()
  }

  // ---------- running tools ----------

  /** The tools offered in this request: the built-in ones, plus find/load and loaded tool-server tools when there are tool servers. */
  private toolDefs(): unknown[] {
    // read_pdf is read-only like read_file, so it needs no approval; practice tasks never get it.
    // load_skill likewise (it only returns text), and only in an RE task that has skills.
    const all = this.pdfOffered() ? TOOLS_WITH_PDF : TOOL_DEFS
    if (this.readOnly) return all.filter((t) => READ_ONLY_TOOLS.has(t.function.name))
    const files = this.checking ? all.filter((t) => !CHECK_REFUSED.has(t.function.name)) : all
    const withSkills = this.skillsOffered() ? [...files, SKILL_TOOL_DEF] : files
    const saving = this.savingOffered() ? [...withSkills, SAVE_CHECK_DEF] : withSkills
    const withSave = this.practiceOnly ? saving.filter((t) => !PRACTICE_REFUSED.has(t.function.name)) : saving
    const withApp = this.appOffered ? [...withSave, CHECK_APP_DEF] : withSave
    // The screenshot argument (check_page, check_app) is in the schema only for a model that can see pictures.
    const builtIn = this.screenshotsOffered() ? withScreenshotOption(withApp) : withApp
    if (!this.extraServers.length) return builtIn
    const loaded = [...this.loaded.values()].map((t) => ({
      type: 'function' as const,
      function: { name: t.qualifiedName, description: t.description ?? `${t.name} (from ${t.server})`, parameters: t.inputSchema }
    }))
    return [...builtIn, ...EXTRA_TOOL_DEFS, ...loaded]
  }

  /** Why this task can't try out a desktop app whatever the project is: nobody would answer the question. Null when it can. */
  private noAppCheck(): string | null {
    const t = this.current
    if (!this.deps.checkApp) return 'Trying out desktop apps is not available here.'
    if (this.practiceOnly || this.unattended || this.readOnly || !t || t.re) return `${CHECK_APP_TOOL} is not available in this task: it opens the app on the owner's screen, which needs their OK every time.`
    return null
  }

  /** True when check_app can be offered now: a task somebody watches, in an Electron project that is ready to be started. */
  private async appCanBeTried(): Promise<boolean> {
    return !this.noAppCheck() && (await findDesktopApp(this.root).then((a) => a.ok, () => false))
  }

  /** "Reading <file name>" for an attached PDF (by its file name), null for a path in the project or an id that is not known. */
  private async pdfTitle(args: Record<string, unknown>): Promise<string | null> {
    const m = typeof args.path === 'string' ? /^attachment:([0-9a-f]{16})$/.exec(args.path.trim()) : null
    const found = m ? await this.deps.pdf?.attachments.resolve(this.root, m[1]).catch(() => null) : null
    if (!found) return null
    const query = typeof args.query === 'string' ? args.query.trim().slice(0, 40) : ''
    return query ? `Searching ${found.name} for "${query}"` : `Reading ${found.name}`
  }

  /** A tool-server tool by name, starting the servers first if needed (the model may call one it remembers). */
  private async extraTool(name: string, signal: AbortSignal): Promise<ToolInfo | undefined> {
    const servers = this.deps.toolServers
    if (!servers || !this.extraServers.length || !name.includes('__')) return undefined
    const found = this.findTool(name)
    if (found) return found
    await this.startToolServers(signal)
    return this.findTool(name)
  }

  /** A tool from one of the servers set up now (a server turned off keeps running until restarted, but its tools are not used). */
  private findTool(name: string): ToolInfo | undefined {
    const t = this.deps.toolServers?.find(name)
    return t && this.extraServers.includes(t.server) ? t : undefined
  }

  /** Shows a command's output on its step as it comes in. */
  private liveOutput(step: Step): (chunk: string) => void {
    return (chunk) => {
      step.output = ((step.output ?? '') + chunk).slice(-MAX_STEP_OUTPUT_LIVE)
      this.emit({ type: 'output', stepId: step.id, chunk })
    }
  }

  /** Starts the tool servers that aren't running; Stop ends the wait at once (they keep starting, for next time). */
  private async startToolServers(signal: AbortSignal): Promise<void> {
    const servers = this.deps.toolServers!
    const waiting = this.extraServers.filter((n) => servers.status().servers.find((s) => s.name === n)?.state !== 'connected')
    if (!waiting.length) return
    this.setStatus({ phase: 'working', text: `Starting ${waiting.map(serverLabel).join(' and ')}… (the first time can take a minute)` })
    if (signal.aborted) throw new StopTask()
    await abortable(servers.start(), signal)
    // A server that had stopped is back, and its tools were still loaded: nothing else would bring its advice back.
    if ([...this.loaded.values()].some((t) => waiting.includes(t.server))) this.readServerAdvice()
  }

  /**
   * Keeps the tool servers' advice for the system prompt. Read when a task starts and when the loaded tools change: both
   * make the server read the request from its start anyway. Reading it at every step would do that once more for nothing.
   */
  private readServerAdvice(): void {
    this.serverAdvice = this.deps.toolServers?.instructions().map((i) => ({ ...i, server: serverLabel(i.server) })) ?? []
  }

  /**
   * Adds tools to the loaded set, unloading those asked for longest ago while they take more than their share of the context.
   * One that is loaded already keeps its place: the tools stand at the very start of the request, so another order would
   * make the server read the whole conversation again.
   */
  private loadTools(tools: ToolInfo[]): ToolInfo[] {
    const before = [...this.loaded.keys()].join('\n')
    for (const t of tools) {
      this.loaded.set(t.qualifiedName, t)
      this.askedFor.set(t.qualifiedName, ++this.askCount)
    }
    const budget = Math.floor(this.nCtx * LOADED_TOOLS_SHARE)
    const cost = (t: ToolInfo): number => estimateTokens(JSON.stringify({ name: t.qualifiedName, description: t.description, parameters: t.inputSchema }))
    const unloaded: ToolInfo[] = []
    let total = [...this.loaded.values()].reduce((n, t) => n + cost(t), 0)
    const asked = (t: ToolInfo): number => this.askedFor.get(t.qualifiedName) ?? 0
    for (const t of [...this.loaded.values()].sort((a, b) => asked(a) - asked(b))) {
      if (total <= budget || this.loaded.size <= 1) break
      this.loaded.delete(t.qualifiedName)
      unloaded.push(t)
      total -= cost(t)
    }
    if ([...this.loaded.keys()].join('\n') !== before) this.readServerAdvice()
    return unloaded
  }

  private async execute(
    task: TaskRecord,
    call: WireToolCall,
    signal: AbortSignal,
    snap: Snapshotter | null,
    turn: TurnResult
  ): Promise<{ result: ToolOutcome; title: string; quiet?: boolean }> {
    const name = call.function.name
    const parsed = parseToolArgs(call.function.arguments)
    const args = 'args' in parsed ? parsed.args : {}
    let title = describeStep(name, args)
    // An attached PDF is named by its file name in the steps.
    if (name === PDF_TOOL && this.pdfOffered()) title = (await this.pdfTitle(args)) ?? title
    // A read-only task: anything that is not a reading tool is refused here, before it can do (or start) anything.
    if (this.readOnly && !READ_ONLY_TOOLS.has(name)) {
      const why = `"${MODE_NAMES[this.readOnly]}" only reads your project.`
      const can = [...READ_ONLY_TOOLS].filter((n) => n !== 'ask_user' && (n !== PDF_TOOL || this.pdfOffered())).join(', ')
      const later = this.readOnly === 'plan' ? ' Put that work in your plan instead: it can be done after the owner approves it.' : ''
      const text = `Refused: ${name} is not available for this request. ${why} You can use ${can} and ask_user.${later}`
      this.addStep(task, { title, tool: name, status: 'refused', detail: stepDetail(name, args), output: text, note: why })
      return { result: { text, isError: true }, title }
    }
    // The checklist has its own place in the side panel, so updating it isn't listed as a step.
    if (name === PLAN_TOOL) {
      return { result: 'error' in parsed ? { text: parsed.error, isError: true } : this.setPlan(task, args), title, quiet: true }
    }
    const step = this.addStep(task, { title, tool: name, status: 'running', detail: stepDetail(name, args) })
    this.setStatus({ phase: 'working', text: `${title}…` })

    const finish = (result: ToolOutcome, status?: Step['status'], note?: string): { result: ToolOutcome; title: string } => {
      const output = step.output ? step.output : result.text
      this.updateStep(step, { status: status ?? (result.isError ? 'error' : 'done'), output: headTail(output, name === SKILL_TOOL ? MAX_SKILL_STEP_OUTPUT : MAX_STEP_OUTPUT_LIVE), note })
      return { result, title }
    }

    if ('error' in parsed) {
      const cut = turn.finishReason === 'length'
        ? ' Your message was cut off because it was too long, so the arguments are incomplete. Write large files in smaller parts: create the file with the first part, then add the rest with edit_file.'
        : ''
      return finish({ text: parsed.error + cut, isError: true })
    }
    // A coding practice task: commands and outside tools are refused before anything is asked or run.
    if (this.practiceOnly && (PRACTICE_REFUSED.has(name) || EXTRA_TOOL_NAMES.has(name) || name.includes('__'))) {
      return finish({ text: `Refused: ${PRACTICE_REFUSAL}`, isError: true }, 'refused', PRACTICE_REFUSAL)
    }
    if (this.checking && (EXTRA_TOOL_NAMES.has(name) || name.includes('__'))) {
      return finish({ text: `${name} is not available in this task: "Check my app" doesn't use the tool servers. Check with the other tools.`, isError: true })
    }
    const known = TOOL_NAMES.has(name) || (this.extraServers.length > 0 && EXTRA_TOOL_NAMES.has(name))
    const extra = known
      ? undefined
      : await this.extraTool(name, signal).catch(() => {
          if (signal.aborted) {
            this.updateStep(step, { status: 'skipped' })
            throw new StopTask()
          }
          return undefined
        })
    // A check only looks: the tools that change files are not offered, and refused when called anyway.
    if (this.checking && CHECK_REFUSED.has(name)) {
      return finish({ text: `${name} is not available in this task: "Check my app" only looks and never changes files. Describe the problem in your report instead.`, isError: true })
    }
    // Not offered (no PDF reader here, or a practice task): refused even when the model calls it anyway.
    if (name === PDF_TOOL && !this.pdfOffered()) {
      return finish({ text: this.deps.pdf ? 'read_pdf is not available in this task.' : 'PDF reading is not available here.', isError: true })
    }
    // Same for load_skill: only a task that has skills offers it.
    if (name === SKILL_TOOL && !this.skillsOffered()) {
      return finish({ text: 'load_skill is not available in this task.', isError: true })
    }
    if (!known && !extra) {
      const more = this.extraServers.length ? ' Tools from the tool servers are found with find_tools and loaded with load_tools.' : ''
      const names = [...TOOL_NAMES].filter((n) => (n !== PDF_TOOL || this.pdfOffered()) && (n !== SKILL_TOOL || this.skillsOffered()) && (n !== SAVE_CHECK_TOOL || this.savingOffered()) && (n !== CHECK_APP_TOOL || this.appOffered))
      return finish({ text: `There is no tool named "${name}". The tools are: ${names.join(', ')}.${more}`, isError: true })
    }

    try {
      const result = extra ? await this.runExtraTool(step, extra, args, signal) : await this.runTool(task, step, name, args, signal, snap)
      if ('denied' in result) return finish(result.outcome, 'skipped', "You didn't allow this.")
      if ('refused' in result) return finish(result.outcome, 'refused', result.refused)
      // A command can change anything, so ask the restore point; a file tool says what it changed.
      // (A background command has only just started, so there is nothing to see yet; the look at
      // the end of the task covers what it changes.)
      // Trying out a page can change files too: a local server may save what a click sends it.
      if (name === 'run_command' || (name === 'check_page' && hasPageActions(args)) || name === SAVE_CHECK_TOOL || name === CHECK_APP_TOOL) {
        if (snap) await this.refreshFiles(task, snap, { rescan: false }).catch(() => undefined)
      } else if (result.changed?.length && snap) {
        await this.refreshFiles(task, snap, { changed: result.changed }).catch(() => undefined)
      }
      if (!this.appOffered && MAY_MAKE_APP.has(name)) this.appOffered = await this.appCanBeTried()
      return finish(result)
    } catch (e) {
      if (signal.aborted) {
        finish({ text: 'Stopped by the owner.', isError: true }, 'skipped')
        // Told as it is: "not run" (closeOpenCalls) would make the model do a half-done step a second time.
        const midway = e instanceof StopTask ? e.message : STOPPED_MIDWAY
        if (midway) this.data.messages.push({ role: 'tool', tool_call_id: call.id, content: midway })
        throw new StopTask()
      }
      return finish({ text: `The tool failed: ${(e as Error).message}`, isError: true })
    }
  }

  /**
   * Asks the owner when the approval level requires it. A command with several risks passes one
   * action per risk: it is asked about unless every one of them is allowed, and "Allow for this
   * task" then covers all of them.
   */
  private async approve(
    step: Step,
    actions: ActionKind | ActionKind[],
    what: { action: string; detail: string; risk?: string; why?: string },
    signal: AbortSignal,
    /**
     * A question the app asks for itself (starting the app or trying pages for the saved checks): "Allow for this task"
     * then counts once and never covers what the model does later in the task.
     */
    opts: { oneTime?: boolean } = {}
  ): Promise<boolean> {
    const list = Array.isArray(actions) ? actions : [actions]
    // A coding practice task asks nobody: changing files in its own folder and trying its own page are allowed (the file
    // tools never reach outside the folder), anything else is denied.
    if (this.practiceOnly) return list.every((a) => a.type === 'read' || a.type === 'write' || a.type === 'delete' || a.type === 'page')
    // Trying out a desktop app is only ever done with the owner's own yes, and ask() answers for them in a batch task.
    if (this.unattended && list.some((a) => a.type === 'app')) return false
    const level = this.deps.settings().approval
    if (!list.some((a) => needsApproval(level, a, this.allowed))) return true
    this.updateStep(step, { status: 'waiting' })
    const lastText = contentText([...this.data.messages].reverse().find((m) => m.role === 'assistant')?.content ?? '').trim()
    const why = what.why ?? (lastText ? (lastText.length > 500 ? `${lastText.slice(0, 500)}…` : lastText) : `${step.title}.`)
    const answer = await this.ask(
      { kind: 'approval', action: what.action, why, risk: what.risk, detail: what.detail, ...(opts.oneTime || list.some(askedEveryTime) ? { once: true } : {}) },
      signal
    )
    if (!answer) throw new StopTask()
    this.updateStep(step, { status: 'running' })
    if (answer.kind !== 'approval' || (answer.decision !== 'allow' && answer.decision !== 'allow-task')) return false
    if (answer.decision === 'allow-task' && !opts.oneTime) for (const a of list) if (!askedEveryTime(a)) this.allowed.add(approvalKey(a))
    return true
  }

  /** Whether a call asks for a screenshot, and whether it gets one: only when the model sees pictures (the argument is not in its schema otherwise). */
  private screenshotWish(args: Record<string, unknown>): { wanted: boolean; take: boolean } {
    const wanted = args.screenshot === true || args.screenshot === 'true'
    return { wanted, take: wanted && this.screenshotsOffered() && this.shotsThisStep < MAX_SCREENSHOTS_PER_STEP }
  }

  /** Stores a report's picture for the model's next message, and says in the report what became of it. */
  private async keepScreenshot(shot: { wanted: boolean; take: boolean }, report: PageReport, of: string): Promise<{ note: string; screenshot?: ToolOutcome['screenshot'] }> {
    const none = (why: string): { note: string } => ({ note: `\n\nNo screenshot was taken${why}.` })
    const store = this.deps.pdf?.attachments
    if (!shot.wanted) return { note: '' }
    if (!this.screenshotsOffered()) return none(": the model in use can't see images")
    if (!shot.take) return none(`: at most ${MAX_SCREENSHOTS_PER_STEP} screenshots come back from one step. Ask again in your next step`)
    if (!report.screenshot || !store) return none(report.screenshotProblem ? `: ${report.screenshotProblem}` : '')
    const saved = await store.addScreenshot(this.root, report.screenshot, `Screenshot of ${of}`).catch(() => null)
    if (!saved) return none(': it could not be stored')
    this.shotsThisStep++
    return { note: '\n\nScreenshot taken; it is in the next message.', screenshot: { id: saved.id, name: saved.name } }
  }

  /**
   * Another copy of the app that would get in the way of a try-out, or the other way round: both use the same files, or
   * the build would replace files the running one uses. With only its own data folder the app may run twice.
   */
  private async appInTheWay(target: DesktopTarget, builds: boolean): Promise<string | null> {
    if (desktopCheckRunning()) return 'Another app is being tried out right now, and only one can be at a time. Try again when that is done.'
    const run = this.deps.appRun?.()
    const mine: string[] = []
    for (const b of this.background.running()) if (describeCommand(b.command) === 'Starting your app' || (await startsApp(this.root, b.command))) mine.push(b.id)
    if (!run?.running && !mine.length) return null
    const shares = builds || target.movesData || (await savedPlaces(this.root)).places.some((p) => p.kind === 'folder' || p.kind === 'own folder' || p.kind === 'data folder')
    if (!shares) return null
    if (mine.length) return `The app you started yourself is still running (${mine.join(', ')}) and uses the same files. Stop it with stop_background_command first, then try the app out.`
    return 'The owner has the app open with "Run my app", and it uses the same files as the one that would be tried out. Ask them with ask_user to close it, then try again.'
  }

  /** The build before a try-out: a step of its own, checked and asked about like any command. Null when it worked. */
  private async buildApp(
    task: TaskRecord,
    target: DesktopTarget,
    build: { command: string; why: string },
    signal: AbortSignal,
    snap: Snapshotter | null,
    denied: (what: string) => { denied: true; outcome: ToolOutcome }
  ): Promise<ToolOutcome | { denied: true; outcome: ToolOutcome } | { refused: string; outcome: ToolOutcome } | null> {
    const { command, why } = build
    // The command may be several, each after the one before worked (see buildCommand in desktopApp.ts).
    const parts = command.split(/; if \(\$LASTEXITCODE -eq 0\) \{ | \}/).filter(Boolean)
    const classify = (c: string): ReturnType<typeof classifyCommand> => classifyCommand(c, this.root)
    const verdict = classify(command)
    const scripts = await this.checkScripts(parts, classify)
    const refused = verdict.verdict === 'refuse' ? verdict.reason : scripts.refused
    if (refused) {
      return { refused, outcome: { text: `Refused: the app has to be built first, but its build is not safe to run (${refused.replace(/\.$/, '')}). This app never allows that. Explain it to the owner in plain words.`, isError: true } }
    }
    const risks = [...(verdict.verdict === 'ask' ? verdict.risks : []), ...scripts.risks]
    const detail = `${command}${scripts.lines.length ? `\n\npackage.json scripts this runs:\n${scripts.lines.join('\n')}` : ''}`
    const step = this.addStep(task, { title: 'Building your app', tool: 'run_command', status: 'running', detail })
    const keys = (): Promise<string> => Promise.all(parts.map((p) => startScriptKey(this.root, p))).then((k) => k.join('\n'))
    const end = (status: Step['status'], output: string, note?: string): void => this.updateStep(step, { status, output: headTail(output, MAX_STEP_OUTPUT_LIVE), note })
    try {
      const before = await keys()
      const ok = await this.approve(
        step,
        risks.length ? risks.map((r): ActionKind => ({ type: 'command', risk: r.kind })) : { type: 'command' },
        { action: 'Build your app, so it can be tried out', detail, why, risk: risks.length ? risks.map((r) => r.reason).join(' ') : undefined },
        signal
      )
      if (!ok) {
        end('skipped', '', "You didn't allow this.")
        return denied(`build the app with "${command}"`)
      }
      if ((await keys()) !== before) {
        const text = 'The build was not started: package.json changed while the question was open. Try the app out again.'
        end('error', text)
        return { text, isError: true }
      }
      // From here "Run my app" waits; the owner may have started it while the question was open.
      this.buildingApp = true
      const inTheWay = await this.appInTheWay(target, true)
      if (inTheWay) {
        end('error', `The build was not started. ${inTheWay}`)
        return { text: inTheWay, isError: true }
      }
      if (signal.aborted) throw new StopTask()
      const timeoutMs = this.deps.settings().commandTimeoutMin * 60_000
      const r = await runCommand(command, { cwd: this.root, timeoutMs, signal, onOutput: this.liveOutput(step) })
      if (r.stopped) throw new StopTask(`The app was not tried out: it had to be built first (${command}), and the owner stopped that. ${commandReport(r, timeoutMs).text}`)
      if (snap) await this.refreshFiles(task, snap, { rescan: false }).catch(() => undefined)
      const report = commandReport(r, timeoutMs)
      end(report.isError ? 'error' : 'done', r.output || report.text)
      return report.isError ? { text: `The app could not be built, so it was not tried out. The build (${command}) said:\n${report.text}${commandHints(r.output, this.background.running())}`, isError: true } : null
    } catch (e) {
      if (e instanceof StopTask || signal.aborted) end('skipped', step.output ?? '')
      else end('error', (e as Error).message)
      throw e
    } finally {
      this.buildingApp = false
    }
  }

  /** check_app: finds the desktop app, builds it if it must be, asks the owner (every time), runs it and reports. */
  private async tryApp(
    task: TaskRecord,
    step: Step,
    args: Record<string, unknown>,
    signal: AbortSignal,
    snap: Snapshotter | null,
    denied: (what: string) => { denied: true; outcome: ToolOutcome }
  ): Promise<ToolOutcome | { denied: true; outcome: ToolOutcome } | { refused: string; outcome: ToolOutcome }> {
    const fail = (text: string): ToolOutcome => ({ text, isError: true })
    const never = this.noAppCheck()
    if (never || !this.deps.checkApp) return fail(never ?? '')
    const parsed = parsePageActions(args.actions)
    if ('error' in parsed) return fail(parsed.error)
    const { actions } = parsed
    const which = readWindow(args.window)
    if ('error' in which) return fail(which.error)
    const wait = typeof args.wait_seconds === 'number' ? Math.min(30, Math.max(0, args.wait_seconds)) : 2

    let app = await findDesktopApp(this.root)
    if (!app.ok) return fail(app.why)
    const inTheWay = await this.appInTheWay(app.target, !!app.build)
    if (inTheWay) return fail(inTheWay)
    if (app.build) {
      const problem = await this.buildApp(task, app.target, app.build, signal, snap, denied)
      if (problem) return problem
      // Looked at again: the build may have made the main file, or not.
      app = await findDesktopApp(this.root)
      if (!app.ok) return fail(app.why)
    }
    const target = app.target
    const built = !!app.build
    if (!(await mainIsThere(this.root))) return fail("The app was built, but its main file (named in package.json) still isn't there, so the app can't be started. Check where the build puts it.")

    const places = await savedPlaces(this.root, built)
    if (signal.aborted) throw new StopTask()
    const ok = await this.approve(step, { type: 'app' }, appQuestion(target, places, actions, which.window, wait), signal)
    if (!ok) return denied('open the app and try it out')
    // The question may have been open for hours: the owner's yes is for the app as it was described, and for that code only.
    const now = await findDesktopApp(this.root)
    if (!now.ok || JSON.stringify([now.target, await savedPlaces(this.root, built)]) !== JSON.stringify([target, places])) {
      return fail('The app was not started: its code changed while the question was open. Try it out again, so the owner is asked about the app as it is now.')
    }
    const since = await this.appInTheWay(target, false)
    if (since) return fail(since)
    if (signal.aborted || this.closed) throw new StopTask()

    const shot = this.screenshotWish(args)
    const closing = (): void => this.setStatus({ phase: 'working', text: 'Closing your app…' })
    signal.addEventListener('abort', closing, { once: true })
    const check = this.deps.checkApp(target, wait * 1000, signal, actions, { ...(shot.take ? { screenshot: true } : {}), ...which })
    this.appCheck = check
    let report: DesktopReport
    try {
      report = await check
    } finally {
      this.appCheck = null
      signal.removeEventListener('abort', closing)
    }
    if (report.leftRunning) this.notice(report.leftRunning, 'warn', task.id)
    step.output = ownerReport(report, signal.aborted)
    if (signal.aborted) throw new StopTask(STOPPED_MIDWAY)
    const { note, screenshot } = await this.keepScreenshot(shot, report, report.title || 'your app')
    return { text: formatDesktopReport(report) + note, isError: pageCheckFailed(report), ...(screenshot ? { screenshot } : {}) }
  }

  private async runTool(
    task: TaskRecord,
    step: Step,
    name: string,
    args: Record<string, unknown>,
    signal: AbortSignal,
    snap: Snapshotter | null
  ): Promise<ToolOutcome | { denied: true; outcome: ToolOutcome } | { refused: string; outcome: ToolOutcome }> {
    const root = this.root
    const denied = (what: string): { denied: true; outcome: ToolOutcome } => ({
      denied: true,
      outcome: {
        text: this.practiceOnly
          ? `Not allowed (${what}). ${PRACTICE_REFUSAL}`
          : `The owner did not allow this (${what}). Don't try the same thing another way. Continue without it if you can, or use ask_user to ask what they would like instead.`,
        isError: true
      }
    })
    const beforeChange = async (rel: string): Promise<void> => {
      if (snap && task.snapshot) await snap.beforeChange(task.snapshot as Snapshot, rel)
    }

    switch (name) {
      case 'list_files':
        return files.listFiles(root, args)
      case 'find_files':
        return files.findFiles(root, args)
      case 'search_text':
        return files.searchText(root, args)
      case 'read_file':
        return files.readFile(root, args, { pdfHint: this.pdfOffered() })
      case PDF_TOOL:
        return runReadPdf(root, args, this.deps.pdf, signal, this.pdfTexts)
      // Only returns a skill's text: nothing is written or run, so there is nothing to ask the owner, in any mode or on any model.
      case SKILL_TOOL:
        return abortable(runLoadSkill(args, this.taskSkills, this.deps.client), signal)

      case 'write_file':
      case 'edit_file': {
        const target = await resolveInProject(root, args.path, { write: true }).catch((e: Error) => e)
        if (target instanceof Error) return { text: target.message, isError: true }
        const exists = await fs.stat(target.abs).then(() => true, () => false)
        const verb = name === 'edit_file' ? 'Change' : exists ? 'Replace' : 'Create'
        const preview = name === 'write_file' ? (files.fileContentText(args.content) ?? '').slice(0, 3000) : `Replace:\n${String(args.old_text ?? '')}\n\nWith:\n${String(args.new_text ?? '')}`.slice(0, 3000)
        const ok = await this.approve(step, { type: 'write' }, { action: `${verb} the file ${target.rel}`, detail: `${target.rel}\n\n${preview}` }, signal)
        if (!ok) return denied(`${verb.toLowerCase()} ${target.rel}`)
        await beforeChange(target.rel)
        const outcome = await (name === 'write_file' ? files.writeFile(root, args) : files.editFile(root, args))
        if (outcome.isError) return outcome
        // A typo is cheapest to fix now: the model hears of it with the write, not a turn later when the app won't start.
        const problem = await (this.deps.checkSyntax ?? checkSyntax)(target.abs, target.rel, { root, signal }).catch(() => null)
        return problem ? { ...outcome, text: `${outcome.text}\n\n${problem}` } : outcome
      }

      case 'delete_path': {
        const target = await resolveInProject(root, args.path, { write: true }).catch((e: Error) => e)
        if (target instanceof Error) return { text: target.message, isError: true }
        if (!(await fs.stat(target.abs).then(() => true, () => false))) return { text: `"${target.rel}" does not exist.`, isError: true }
        const ok = await this.approve(step, { type: 'delete' }, { action: `Move ${target.rel} to the Recycle Bin`, detail: target.abs, risk: 'This deletes files (you can get them back from the Recycle Bin).' }, signal)
        if (!ok) return denied(`delete ${target.rel}`)
        await beforeChange(target.rel)
        return files.deletePath(root, args, this.deps.trash)
      }

      case 'run_command':
      case 'start_background_command': {
        const command = typeof args.command === 'string' ? args.command.trim() : ''
        if (!command) return { text: 'Give the command to run.', isError: true }
        const verdict = classifyCommand(command, root)
        if (verdict.verdict === 'refuse') {
          this.notice(`I refused to run a command: ${verdict.reason}`, 'warn', task.id)
          return {
            refused: verdict.reason,
            outcome: {
              text: `Refused: ${verdict.reason} This app never allows that. Don't try to do it another way; if it is truly needed, explain to the owner what they would have to do themselves and why.`,
              isError: true
            }
          }
        }
        const risks = verdict.verdict === 'ask' ? verdict.risks : []
        const ok = await this.approve(
          step,
          risks.length ? risks.map((r): ActionKind => ({ type: 'command', risk: r.kind })) : { type: 'command' },
          {
            action: name === 'start_background_command' ? `${step.title} (keeps running in the background)` : step.title,
            detail: command,
            risk: risks.length ? risks.map((r) => r.reason).join(' ') : undefined
          },
          signal
        )
        if (!ok) return denied(`run "${command}"`)
        const onOutput = this.liveOutput(step)
        if (name === 'start_background_command') {
          const id = this.background.run(command, root, onOutput)
          if (this.checking) this.checkBackgroundIds.add(id)
          return { text: `Started in the background with id "${id}". Use check_background_command to see its output.`, isError: false }
        }
        const minutes = this.deps.settings().commandTimeoutMin
        const seconds = typeof args.timeout_seconds === 'number' && args.timeout_seconds > 0 ? args.timeout_seconds : minutes * 60
        const timeoutMs = Math.min(seconds, 60 * 60) * 1000
        const r = await runCommand(command, { cwd: root, timeoutMs, signal, onOutput })
        if (r.stopped) throw new StopTask(commandReport(r, timeoutMs).text)
        const report = commandReport(r, timeoutMs)
        report.text += commandHints(r.output, this.background.running())
        step.output = r.output
        return report
      }

      case 'check_background_command': {
        const wait = typeof args.wait_seconds === 'number' ? Math.min(60, Math.max(0, args.wait_seconds)) : 5
        const checked = await this.background.check(String(args.id ?? ''), wait * 1000, signal)
        return { ...checked, text: checked.text + commandHints(checked.text) }
      }
      case 'stop_background_command':
        return this.background.stop(String(args.id ?? ''))

      case 'check_page': {
        if (!this.deps.checkPage) return { text: 'Checking pages is not available here.', isError: true }
        // A practice task may only open its own files: no address on this computer (another app or server).
        if (this.practiceOnly) {
          const refused = await practicePageRefusal(root, args.page ?? args.url ?? args.path)
          if (refused) return { text: `Refused: ${refused} ${PRACTICE_REFUSAL}`, isError: true }
        }
        const found = await pageTarget(root, args.page ?? args.url ?? args.path).catch((e: Error) => e)
        if (found instanceof Error) return { text: found.message, isError: true }
        // In a practice task the window loads nothing but this folder's files.
        const target: PageTarget = this.practiceOnly ? { ...found, practiceFolder: root } : found
        const parsed = parsePageActions(args.actions)
        if ('error' in parsed) return { text: parsed.error, isError: true }
        const actions = parsed.actions
        // Looking is read-only; clicking and typing in the page is asked about (at the careful level).
        if (actions.length) {
          const ok = await this.approve(
            step,
            { type: 'page' },
            {
              action: `Click and type in your app's page at ${target.url}`,
              detail: `${target.url}\n\n${actions.map((a, i) => `${i + 1}. ${describePageAction(a)}`).join('\n')}`
            },
            signal
          )
          if (!ok) return denied(`try out the page ${target.url}`)
        }
        const wait = typeof args.wait_seconds === 'number' ? Math.min(30, Math.max(0, args.wait_seconds)) : 2
        const shot = this.screenshotWish(args)
        const report = await this.deps.checkPage(target, wait * 1000, signal, actions.length ? actions : undefined, shot.take ? { screenshot: true } : undefined)
        if (signal.aborted) throw new StopTask(STOPPED_MIDWAY)
        const { note, screenshot } = await this.keepScreenshot(shot, report, report.title || target.url)
        return { text: formatPageReport(report) + note, isError: pageCheckFailed(report), ...(screenshot ? { screenshot } : {}) }
      }

      case CHECK_APP_TOOL:
        return this.tryApp(task, step, args, signal, snap, denied)

      case SAVE_CHECK_TOOL: {
        if (!this.savingOffered()) return { text: 'save_check is not available in this task.', isError: true }
        if (!this.deps.checkPage) return { text: 'Checking pages is not available here, so checks cannot be saved.', isError: true }
        // A page of a desktop app opened on its own is not the app. A local address is a web page all the same.
        if (!/^\s*["']?https?:/i.test(String(args.page ?? '')) && (await usesElectron(root))) {
          return { text: "Saved checks can't try out desktop apps, only web pages, so nothing was saved. Try the feature out with check_app when it is offered.", isError: true }
        }
        const parsed = await parseSaveCheck(root, args)
        if ('error' in parsed) return { text: parsed.error, isError: true }
        const d = parsed.draft
        const active = this.activeChecks()
        const old = d.replaces ? active.find((c) => c.id === d.replaces) : undefined
        if (d.replaces && !old) {
          const have = active.length ? `The saved checks are: ${active.map((c) => `${c.id} ("${c.name}")`).join(', ')}.` : 'This project has no saved checks yet.'
          return { text: `There is no saved check with the id "${d.replaces}" (it may have been replaced already). ${have}`, isError: true }
        }
        if (active.length - (old ? 1 : 0) >= MAX_ACTIVE_CHECKS) {
          return { text: `This project already has ${MAX_ACTIVE_CHECKS} saved checks, the most it can have. Replace one that checks something similar (replaces = its id) instead.`, isError: true }
        }
        const check: SavedCheck = {
          v: 1,
          id: newCheckId(),
          name: d.name,
          page: d.page,
          actions: d.actions,
          expectText: d.expectText,
          expectAbsent: d.expectAbsent,
          createdBy: task.id,
          createdAt: Date.now()
        }
        // The first run clicks and types in the page like check_page with actions, so it is asked about the same way (careful only).
        const ok = await this.approve(step, { type: 'page' }, { action: `Click and type in your app's page to try the check "${check.name}"`, detail: describeCheck(check) }, signal)
        if (!ok) return denied(`try out the page for the check "${check.name}"`)
        // The same run as later ones, except that the app the model is running (a fixed port can't be used twice) is used first.
        const budget = new Budget(CHECK_LIMIT_MS + APP_START_WAIT_MS)
        let app: AppForChecks | null = null
        let r: CheckOutcome
        try {
          if (check.page.kind === 'server') {
            app = await this.appForChecks(task, signal, budget, true, d.origin)
            if ('why' in app) {
              return { text: `The check was not saved: it could not run, because ${app.why}. Start the app with start_background_command, then save the check again with its local address.`, isError: true }
            }
          }
          r = await this.runOneCheck(check, app && 'origin' in app ? app.origin : undefined, signal, budget)
        } finally {
          if (app && 'stop' in app && app.stop) await app.stop().catch(() => undefined)
        }
        if (r.result !== 'works') {
          const report = r.report ? `\n\nThe page check's report:\n${formatPageReport(r.report)}` : ''
          return { text: `The check was not saved: ${r.result === 'broken' ? 'it fails now' : 'it could not run'} (${r.detail}). Fix the check (or the app) and save it again.${report}`, isError: true }
        }
        check.last = { at: Date.now(), result: 'works', detail: r.detail }
        if (old) {
          old.retiredBy = task.id
          old.retiredAt = Date.now()
        }
        this.data.checks = [...(this.data.checks ?? []), check]
        this.scheduleSave()
        const detected = check.page.kind === 'server' && !this.data.runCommand ? await detectRunCommand(root) : null
        const noStart =
          check.page.kind === 'server' && !this.data.runCommand && (!detected || detected.startsWith(OPEN_PREFIX))
            ? ' Note: no way to start the app is saved or can be worked out, so this check cannot run on its own later until "Run my app" knows how to start the app.'
            : ''
        return {
          text: `Saved the check "${check.name}" (id ${check.id})${old ? `, replacing "${old.name}" (${old.id}), which is retired` : ''}. It passed just now. The app will run it by itself after every later task that changes files.${noStart}`,
          isError: false
        }
      }

      case 'find_tools': {
        const servers = this.deps.toolServers
        if (!servers) return { text: 'There are no extra tools here.', isError: true }
        const query = typeof args.query === 'string' ? args.query.trim() : ''
        if (!query) return { text: 'Give some keywords to search for, e.g. "decompile function".', isError: true }
        await this.startToolServers(signal)
        const states = servers.status().servers.filter((s) => this.extraServers.includes(s.name))
        const broken = states.filter((s) => s.state === 'error').map((s) => `${serverLabel(s.name)} could not start: ${s.error ?? 'unknown problem'}`)
        const limit = typeof args.limit === 'number' ? Math.min(30, Math.max(1, Math.round(args.limit))) : 10
        const hits = servers
          .search(query, limit * 3)
          .filter((t) => this.extraServers.includes(t.server))
          .slice(0, limit)
        const lines = hits.map((t) => `- ${t.qualifiedName}: ${toolSummary(t.description)}${t.destructive ? ' (can change things: the owner is asked separately)' : ''}${this.loaded.has(t.qualifiedName) ? ' [loaded]' : ''}`)
        const running = states.filter((s) => s.state === 'connected').map((s) => `${serverLabel(s.name)} (${s.tools} tools)`)
        const text = [
          ...broken,
          hits.length ? `Tools matching "${query}":\n${lines.join('\n')}\n\nLoad the ones you need with load_tools, then call them.` : `No tools matched "${query}". Try other words.`,
          running.length ? `Tool servers running: ${running.join(', ')}.` : ''
        ]
          .filter(Boolean)
          .join('\n\n')
        return { text, isError: !hits.length && broken.length > 0 }
      }

      case 'load_tools': {
        const servers = this.deps.toolServers
        if (!servers) return { text: 'There are no extra tools here.', isError: true }
        const names = (Array.isArray(args.names) ? args.names : typeof args.names === 'string' ? args.names.split(/[,\s]+/) : []).map(String).filter(Boolean)
        if (!names.length) return { text: 'Give the tool names to load, e.g. ["rea__open_binary"].', isError: true }
        await this.startToolServers(signal)
        const found = names.map((n) => ({ n, t: this.findTool(n.trim()) }))
        const tools = found.flatMap((f) => (f.t ? [f.t] : []))
        const missing = found.filter((f) => !f.t).map((f) => f.n)
        const unloaded = this.loadTools(tools)
        const now = tools.filter((t) => this.loaded.has(t.qualifiedName))
        const text = [
          now.length ? `Loaded: ${now.map((t) => t.qualifiedName).join(', ')}. You can call them from your next step.` : '',
          unloaded.length ? `Unloaded to make room: ${unloaded.map((t) => t.qualifiedName).join(', ')} (load them again if you need them).` : '',
          missing.length ? `Not found: ${missing.join(', ')}. Use find_tools to get the exact names.` : ''
        ]
          .filter(Boolean)
          .join('\n')
        return { text, isError: !now.length }
      }

      case 'ask_user': {
        const question = typeof args.question === 'string' ? args.question.trim() : ''
        if (!question) return { text: 'Give the question to ask.', isError: true }
        if (this.readOnly === 'plan' && ++this.planQuestions > MAX_PLAN_QUESTIONS) {
          const why = `"Plan first" asks at most ${MAX_PLAN_QUESTIONS} questions.`
          return {
            refused: why,
            outcome: { text: `Not asked: you have already asked ${MAX_PLAN_QUESTIONS} questions, the most for a plan. Write the plan now with your best assumption, and name the assumption in the plan.`, isError: true }
          }
        }
        this.addItem({ id: randomUUID(), kind: 'assistant', text: question, taskId: task.id })
        const answer = await this.ask({ kind: 'question', question }, signal)
        if (!answer || answer.kind !== 'question') throw new StopTask()
        // An answer goes to the model as the result of its call, which holds no pictures.
        const pointed = cleanPointedList(answer.pointed).map((p): PointedElement => (p.picture ? { ...p, textOnly: true } : p))
        this.addItem({ id: randomUUID(), kind: 'user', text: answer.text, taskId: task.id, answer: true, ...(pointed.length ? { pointed } : {}) })
        const text = `The owner answered: ${answer.text}`
        // The step shows the owner's words alone.
        step.output = text
        return { text: [text, pointedForModel(pointed)].filter(Boolean).join('\n\n'), isError: false }
      }
    }
    return { text: `Unknown tool "${name}".`, isError: true }
  }

  /** Runs a tool from a tool server (such as REA) after the owner's OK, loading it if the model hadn't. */
  private async runExtraTool(
    step: Step,
    tool: ToolInfo,
    args: Record<string, unknown>,
    signal: AbortSignal
  ): Promise<ToolOutcome | { denied: true; outcome: ToolOutcome }> {
    const label = serverLabel(tool.server)
    const ok = await this.approve(
      step,
      { type: 'tool', server: tool.server, tool: tool.name, destructive: tool.destructive },
      {
        action: step.title,
        detail: `${tool.qualifiedName}\n${JSON.stringify(args, null, 2)}`.slice(0, 3000),
        risk: tool.destructive ? `${label} marks this tool as one that can change things or run programs.` : undefined
      },
      signal
    )
    if (!ok) {
      return {
        denied: true,
        outcome: {
          text: `The owner did not allow this (${tool.qualifiedName}). Don't try the same thing another way. Continue without it if you can, or use ask_user to ask what they would like instead.`,
          isError: true
        }
      }
    }
    if (!this.loaded.has(tool.qualifiedName)) this.loadTools([tool])
    const result = await this.deps.toolServers!.call(tool, args, signal)
    if (signal.aborted) throw new StopTask(STOPPED_MIDWAY)
    return { text: headTail(result.text), isError: result.isError }
  }

  /**
   * Updates the task's changed-files list. With `changed` (a file tool's own list) and a git restore
   * point, the list is updated from it without asking git; otherwise the restore point is asked.
   * `rescan` also looks for new very large files to leave out (a walk over the whole project), which
   * is only worth it once at the end of a task.
   */
  private async refreshFiles(task: TaskRecord, snap: Snapshotter, opts: { changed?: ChangedFile[]; rescan?: boolean } = {}): Promise<void> {
    const { changed } = opts
    let list: ChangedFile[] | null = null
    const fromTool = !!changed && snap.kind === 'git'
    if (task.snapshot && !fromTool) list = await snap.changedSince(task.snapshot, { rescan: opts.rescan ?? true })
    if (!list) {
      const map = new Map(task.files.map((f) => [f.path, f]))
      for (const c of changed ?? []) {
        const prev = map.get(c.path)
        map.set(c.path, prev?.change === 'created' && c.change === 'changed' ? prev : prev?.change === 'created' && c.change === 'deleted' ? { ...c, change: 'deleted' } : c)
      }
      list = [...map.values()].sort((a, b) => a.path.localeCompare(b.path))
    }
    task.files = list
    this.emit({ type: 'files', taskId: task.id, files: list })
  }
}
