// S3 engine phase 2: the scene jobs (docs/guided-writing-design.md 11.3, 11.4): questions, the scene plan, the draft
// (beat by beat or in one request, Write it again), tracked changes, and continuity (continuity.ts). The window and the
// phone start, watch and stop the same jobs.
//
// Each job marks its scene busy, holds the gate `guided:<jobId>` (after busyReason) and the NovelStore owner
// `job:<jobId>` for its whole run. Its start step (the checks and the writes that go with the request, such as
// submitted answers) is a changing scene step on the ipc queue; the job itself runs off the queue and stores its result
// in a GuidedStore scene step that checks Stop first, so a stopped job stores nothing (a draft keeps its text).
// A job stays live (guided:sceneJob, versionText, the busy mark) until everything it writes is written.
import { join, resolve } from 'node:path'
import {
  canonRulesOf,
  GUIDED_CANON_TOO_LARGE_MESSAGE,
  guidedAutoQuestions,
  guidedDraftMethod,
  guidedQuestionsPerRound,
  guidedSkipQuestions,
  type GuidedSceneResult,
  type GuidedSetup
} from '@shared/guided'
import { findingKey } from '@shared/novelChecks'
import { CHECK_SCHEMA, parseCheckReplyResult } from '@shared/novelPrompts'
import { actGuideOf, storySize } from '@shared/guidedPlan'
import { actPositionLine, looksLikeRefusal } from '@shared/guidedPlanPrompts'
import { canonBlock, SCENE_CHECK_CANON_TASK } from '@shared/guidedPrompts'
import {
  basisFactsHash,
  basisSummaryHash,
  beatsToPlan,
  beatText,
  GUIDED_PROSE_REFUSAL_WARNING,
  GUIDED_REPLY_CUT_WARNING,
  GUIDED_REPLY_TOKENS,
  GUIDED_SCENE_LIMITS,
  GUIDED_SCENE_VERSIONS_FULL_MESSAGE,
  GUIDED_WHOLE_CHANGE_TOO_LONG_MESSAGE,
  guidedModelLoadError,
  guidedTextHash,
  isLiveSceneJob,
  newGuidedId,
  newSceneIndex,
  paragraphSpans,
  perBeatWords,
  validGuidedId,
  validSceneId,
  widenToParagraphs,
  type GuidedAnswer,
  type GuidedBasisItem,
  type GuidedCheck,
  type GuidedRound,
  type GuidedSceneIndex,
  type GuidedSceneJob,
  type GuidedScenePlan,
  type GuidedSubmit,
  type GuidedVersionMeta
} from '@shared/guidedScene'
import {
  CHANGE_SCHEMA,
  changeTask,
  GUIDED_CUT_OFF,
  GUIDED_DECLINED,
  GUIDED_UNUSABLE,
  parseChange,
  parsePlan,
  parseQa,
  planAsText,
  planChangeTask,
  planFromRoundsTask,
  PLAN_SCHEMA,
  QA_SCHEMA,
  qaMoreTask,
  qaReplyTokens,
  qaTask
} from '@shared/guidedScenePrompts'
import { modePromptExtra, type ModelModeDefaults } from '@shared/modes'
import type {
  DeleteEntryGuard,
  DeleteEntryGuardedResult,
  NovelAction,
  NovelOutline,
  NovelProject,
  NovelProjectState,
  NovelStatePatchResult,
  OutlineExpect,
  OutlineOp,
  RecordMessage,
  StateOp
} from '@shared/novel'
import type { SamplingParams } from '@shared/types'
import { findScene } from '@shared/novelOutline'
import { dedupeFindings, finishText, fitRequest, makeIpcCounter, resolveSceneRefs, scenePath, seedsFor, startGeneration, templateOverheadWith, wholeSceneProblem, type FitOutcome, type GenResult, type RunContext } from '@shared/novelRun'
import { stateBefore } from '@shared/novelState'
import { wordCount } from '@shared/novelText'
import type { GuidedEntryUndoSettle } from '@shared/guidedScene'
import type { WireMessage } from '@shared/types'
import type { ModelGateLike } from '../modelGate'
import { decodeBytes, readBytes, sha256 } from '../novel/files'
import type { GuidedEntryRequest, GuidedEntryResult, SceneFileGuard } from '../novel/store'
import { chatBackend } from '../writing/jobEvents'
import type { WritingChat, WritingModels } from '../writing/runs'
import { loadSlotModel, pickSlot, type GuidedModelSlot } from './twoModels'
import { runContinuity, type ContinuityEnd } from './continuity'
import type { GuidedScenes, RecordTried, SceneBusy, StepCtx, StepOutcome } from './scenes'
import { appendPart, canonUnreadWarning, readVersionFile, SCENE_BATCH, type GuidedStore } from './store'
import { finishOf, type Allocated, type GuidedTraining, type SentRequest } from './training'

const errText = (e: unknown): string => {
  const msg = e instanceof Error ? e.message : String(e)
  return msg.replace(/^Error invoking remote method '[^']+':\s*(Error:\s*)?/, '')
}
const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** The NovelStore calls the scene jobs make, each its own step. */
export interface SceneJobNovel {
  hold(folder: string, owner: string): Promise<void>
  release(folder: string, owner: string): Promise<void>
  projectState(folder: string): Promise<NovelProjectState>
  outlinePatch(folder: string, ops: OutlineOp[], expect?: OutlineExpect[]): Promise<NovelProjectState>
  statePatch(folder: string, ops: StateOp[], guard?: SceneFileGuard): Promise<NovelStatePatchResult>
  createGuidedEntry(folder: string, req: GuidedEntryRequest, guard: SceneFileGuard): Promise<GuidedEntryResult>
  deleteEntry(folder: string, entryId: string, guard: DeleteEntryGuard): Promise<DeleteEntryGuardedResult>
  settleGuidedEntryUndo(folder: string, entryId: string | null, trashId: string, afterHash: string, name: string): Promise<GuidedEntryUndoSettle>
}

export interface SceneRunsDeps {
  novel: SceneJobNovel
  store: GuidedStore
  scenes: GuidedScenes
  /** The ipc per-project queue: `then` jobs and replays start on it. */
  queue: <T>(folder: string, fn: () => Promise<T>) => Promise<T>
  busy: SceneBusy
  chat: WritingChat
  models: WritingModels
  gate: ModelGateLike
  emit: (job: GuidedSceneJob) => void
  busyReason?: () => string | null
  holds?: (owner: string, folder: string) => boolean
  modeDefaults?: (modelId: string) => ModelModeDefaults | undefined
  /** 0.61.0: every job notes the pair it runs with as the last pair used (lastModels.ts). */
  lastModels?: { note(pair: { planModelId: string | null; writingModelId: string | null }): void }
  now?: () => number
  newId?: () => string
  /** Least gap between two streaming events; default 250. */
  throttleMs?: number
  /** Least gap between two .part appends; default 500 (or 4 KB, whichever comes first). */
  flushMs?: number
  /** Tests only: a throw here stops the draft's end as a crash would ('draftIndexed': index written, not renamed). */
  crashPoint?: (point: 'draftIndexed') => void
  /** 0.56.0 (12.8): recording for training data; absent = nothing recorded. */
  training?: GuidedTraining | null
  /** 0.56.0: whether the request starting a job comes from the computer's window (read once, at the start). */
  fromWindow?: () => boolean
}

/** Thrown to end a job as stopped. */
export class SceneJobStopped extends Error {
  constructor() {
    super('Stopped.')
    this.name = 'SceneJobStopped'
  }
}

/** A job error with the raw reply the screen shows (Show the reply). */
class ReplyError extends Error {
  constructor(
    message: string,
    readonly raw: string
  ) {
    super(message)
  }
}

/** The gate, passed from a job to its `then` job without being released in between. */
interface GateHold {
  release: () => void
  released: boolean
}

export interface SceneJobRec {
  job: GuidedSceneJob
  stopRequested: boolean
  abort: (() => void) | null
  lastEmit: number
  timer: ReturnType<typeof setTimeout> | null
  gate: GateHold
  /** The gate goes on to the `then` job. */
  passGate: boolean
  /** Drafting: the whole text streamed so far (what versionText answers while the job is live). */
  buffer: string
  /** Offset of the text not yet sent in an event. */
  sentTo: number
  /** Text not yet appended to the .part, and the chain of appends. */
  pendingPart: string
  lastFlush: number
  partChain: Promise<void>
  /** Resolves when the job's run has ended (its last writes done). */
  ended: Promise<void>
  markEnded: () => void
  /** 0.56.0 (12.8): started from the computer's window (a phone's jobs record nothing). */
  fromWindow: boolean
  /** 0.56.0: the prose requests a draft or part change sent, in order, for its request lines. */
  sent: SentRequest[]
  /** A draft's model and finished beats so far, for the version a Stop or an error leaves. */
  draft: { modelId: string; beats: { done: number; of: number } | null } | null
}

/** The job a continuity job starts when it ends saved or partial (11.4 `then`; S4 12.2: the plan with skipQuestions). */
export type NextScene = { kind: 'questions' | 'plan'; sceneId: string }

const ROUNDS_FULL = 'This scene has 30 rounds of questions. Write it, or remove some in its guided folder.'
const PLANS_FULL = 'This scene has 60 plans. Write it, or remove some in its guided folder.'

/** The refusal of a job whose result could not be stored, said before the model is asked. `adding`: rounds this call writes itself. */
function listFull(ix: GuidedSceneIndex | null, kind: 'questions' | 'plan', adding = 0): StepOutcome | null {
  if (!ix) return null
  if (kind === 'plan') return ix.plans.length >= GUIDED_SCENE_LIMITS.plans ? { kind: 'error', error: PLANS_FULL } : null
  return ix.rounds.length + adding >= GUIDED_SCENE_LIMITS.rounds ? { kind: 'error', error: ROUNDS_FULL } : null
}

/** What a start step hands to the job. */
type Prep =
  | { kind: 'check'; versionId: string; text: string; textHash: string }
  | { kind: 'questions'; mode: 'first' | 'more' | 'retry' | 'redo'; replaceRoundId: string | null }
  | { kind: 'plan'; mode: 'answers' | 'retry' | 'redo' | 'skip' | 'change'; note: string; basePlanId: string | null }
  | { kind: 'draft'; versionId: string; planId: string; plan: GuidedScenePlan; again: { note: string } | null; from: 'draft' | 'again' }
  | { kind: 'change'; scope: 'whole' | 'part'; versionId: string; text: string; textHash: string; note: string; range: { from: number; to: number; first: number; last: number } | null; findingKey?: string }
  | { kind: 'continuity'; approvalId: string; then: NextScene | null }

interface Loaded {
  st: NovelProjectState
  hashes: Record<string, string>
  texts: Map<string, string>
}

interface Model {
  modelId: string
  instanceId: string
  contextLength: number
  /** 0.61.0: a separate Planning model; the project's adapter strengths are not sent to it. */
  ownAdapters?: true
}

/** One request of a job, fitted the way WritingRuns fits it (11.4 "Context"). */
export interface SceneRequest {
  action: NovelAction
  /** The task text (RunContext.guided); absent = the action's own task. */
  task?: string
  /** The action whose system text to use (default: `action`). */
  system?: NovelAction
  replyTokens: number
  schema?: object
  over?: Partial<RunContext>
  /** Streaming (drafts): the reply text so far, on every delta. */
  onText?: (text: string) => void
  /**
   * 0.59.0 (14): fixed text around the task (RunContext.guidedFixed): the canon rules and the act position line before
   * it, the Check's canon task after it. `canon`: there are rules, so a request that does not fit is refused with
   * GUIDED_CANON_TOO_LARGE_MESSAGE. Never set for continuity (D7).
   */
  fixed?: { before: string; after: string; canon: boolean }
}

export interface SceneReply {
  fit: FitOutcome
  res: GenResult
  /** What was sent (0.56.0, for the request lines); absent when nothing was sent (the request did not fit). */
  sent?: { messages: RecordMessage[]; sampling: SamplingParams; adapters: { name: string; scale: number }[]; seed: number }
}

const RUNNING = new Set(['queued', 'waiting', 'writing'])

function checkSubmit(raw: unknown): GuidedSubmit {
  if (!isRecord(raw)) throw new Error('The answers are missing.')
  if (!validGuidedId('r', raw.roundId)) throw new Error('The round is missing.')
  if (!Array.isArray(raw.answers) || raw.answers.length > GUIDED_SCENE_LIMITS.questions) throw new Error('The answers must be a list.')
  const answers: GuidedAnswer[] = raw.answers.map((a): GuidedAnswer => {
    if (!isRecord(a)) throw new Error('An answer is not valid.')
    if (a.kind === 'youDecide') return { kind: 'youDecide' }
    if (a.kind === 'blank') return { kind: 'blank' }
    if (a.kind === 'text' && typeof a.text === 'string') {
      if (a.text.length > GUIDED_SCENE_LIMITS.answer) throw new Error('An answer can be at most 4,000 characters.')
      return { kind: 'text', text: a.text }
    }
    throw new Error('An answer is not valid.')
  })
  const extra = raw.extra === undefined ? '' : raw.extra
  if (typeof extra !== 'string' || extra.length > GUIDED_SCENE_LIMITS.answer) throw new Error('"Anything else" can be at most 4,000 characters.')
  return { roundId: raw.roundId, answers, extra, ...(raw.asNewRound === true ? { asNewRound: true } : {}) }
}

function noteOf(v: unknown, need: boolean): string {
  const n = v === undefined || v === null ? '' : v
  if (typeof n !== 'string') throw new Error('The note must be text.')
  if (n.length > GUIDED_SCENE_LIMITS.note) throw new Error('A note can be at most 4,000 characters.')
  if (need && !n.trim()) throw new Error('Say what to change.')
  return n
}

const sameAnswers = (a: GuidedAnswer[] | null, b: GuidedAnswer[]): boolean => JSON.stringify(a ?? []) === JSON.stringify(b)

export class GuidedSceneRuns {
  private readonly jobs = new Map<string, SceneJobRec>()
  /** Jobs that have not ended their run: their scene stays live until everything is written. */
  private readonly running = new Set<SceneJobRec>()
  private readonly now: () => number
  private readonly newId: () => string
  private readonly throttleMs: number
  private readonly flushMs: number
  private readonly countText: ReturnType<typeof makeIpcCounter>

  constructor(private readonly d: SceneRunsDeps) {
    this.now = d.now ?? Date.now
    this.newId = d.newId ?? (() => globalThis.crypto.randomUUID())
    this.throttleMs = d.throttleMs ?? 250
    this.flushMs = d.flushMs ?? 500
    this.countText = makeIpcCounter((m, t) => d.chat.countText(m, t))
  }

  // -------------------------------------------------------------------------------------------
  // Lookups
  // -------------------------------------------------------------------------------------------

  /** The live job of a scene: one in the running set (not ended, or still writing what it stored). */
  live(folder: string, sceneId: string): GuidedSceneJob | null {
    const key = keyOf(folder)
    for (const r of this.running) {
      // A job ends (its status) only after everything it writes is written, so status alone says whether it is live.
      if (keyOf(r.job.folder) === key && r.job.sceneId === sceneId && isLiveSceneJob(r.job)) return this.snapshot(r)
    }
    return null
  }

  /** The scene jobs of a project, oldest first (guided:sceneJobs). */
  list(folder: unknown): GuidedSceneJob[] {
    if (typeof folder !== 'string' || !folder) throw new Error('The project folder is missing.')
    const key = keyOf(folder)
    return [...this.jobs.values()].filter((r) => keyOf(r.job.folder) === key).map((r) => this.snapshot(r))
  }

  /** guided:versionText's live part: the buffer of a draft that is streaming this version, or null. */
  liveText(folder: string, sceneId: string, versionId: string): string | null {
    const key = keyOf(folder)
    for (const r of this.running) {
      if (keyOf(r.job.folder) === key && r.job.sceneId === sceneId && r.job.versionId === versionId && r.job.kind === 'draft') return r.buffer
    }
    return null
  }

  has(jobId: unknown): boolean {
    return typeof jobId === 'string' && this.jobs.has(jobId)
  }

  hasRunning(): boolean {
    return this.running.size > 0
  }

  /** `owner`: a phone may stop only jobs of projects it holds open; undefined = the window. */
  abort(jobId: unknown, owner?: string): boolean {
    const rec = this.owned(jobId, owner)
    if (!rec) return false
    if (RUNNING.has(rec.job.status)) {
      rec.stopRequested = true
      rec.abort?.()
    }
    return true
  }

  dismiss(jobId: unknown, owner?: string): boolean {
    const rec = this.owned(jobId, owner)
    if (!rec) return false
    if (RUNNING.has(rec.job.status)) {
      rec.stopRequested = true
      rec.abort?.()
    }
    if (rec.timer) clearTimeout(rec.timer)
    rec.timer = null
    // Forgotten from the list; a job still running stays live (this.running) until it has written what it writes.
    this.jobs.delete(rec.job.id)
    return true
  }

  private owned(jobId: unknown, owner: string | undefined): SceneJobRec | null {
    if (typeof jobId !== 'string' || !jobId) throw new Error('The job id is missing.')
    const rec = this.jobs.get(jobId)
    if (!rec) return null
    if (owner !== undefined && this.d.holds?.(owner, rec.job.folder) !== true) throw new Error('That project is not open on this phone.')
    return rec
  }

  // -------------------------------------------------------------------------------------------
  // Events
  // -------------------------------------------------------------------------------------------

  private snapshot(r: SceneJobRec): GuidedSceneJob {
    const j = r.job
    return {
      ...j,
      progress: j.progress ? { ...j.progress } : null,
      stream: j.stream ? { ...j.stream } : null,
      warnings: [...j.warnings],
      result: j.result ? { ...j.result } : null,
      then: j.then ? { ...j.then } : null
    }
  }

  private send(r: SceneJobRec): void {
    if (r.timer) clearTimeout(r.timer)
    r.timer = null
    r.lastEmit = this.now()
    // The stream part: only what was added since the previous event.
    if (r.job.kind === 'draft' && r.job.versionId && r.buffer.length > r.sentTo) {
      r.job.stream = { versionId: r.job.versionId, from: r.sentTo, text: r.buffer.slice(r.sentTo) }
      r.sentTo = r.buffer.length
    } else r.job.stream = null
    try {
      this.d.emit(this.snapshot(r))
    } catch (e) {
      console.warn('Guided: a scene job listener failed:', e)
    }
    r.job.stream = null
  }

  private touch(r: SceneJobRec, immediate = false): void {
    const wait = this.throttleMs - (this.now() - r.lastEmit)
    if (immediate || wait <= 0) return this.send(r)
    if (r.timer) return
    r.timer = setTimeout(() => {
      r.timer = null
      this.send(r)
    }, wait)
    r.timer.unref?.()
  }

  private setStatus(r: SceneJobRec, status: GuidedSceneJob['status'], over: Partial<GuidedSceneJob> = {}): void {
    Object.assign(r.job, over, { status })
    this.touch(r, true)
  }

  private releaseGate(r: SceneJobRec): void {
    if (r.passGate || r.gate.released) return
    r.gate.released = true
    r.gate.release()
  }

  /** Ends the job: the gate goes back first (unless it passes to `then`), then the last event. */
  private finish(r: SceneJobRec, status: 'done' | 'stopped' | 'error', over: Partial<GuidedSceneJob> = {}): void {
    if (!RUNNING.has(r.job.status)) return
    r.abort = null
    // 0.56.0: an ended job keeps no prompts (its lines were written by now, or never will be).
    r.sent = []
    this.releaseGate(r)
    this.setStatus(r, status, { endedAt: this.now(), ...over })
  }

  private warn(r: SceneJobRec, text: string): void {
    if (!r.job.warnings.includes(text)) r.job.warnings.push(text)
  }

  private checkStop(r: SceneJobRec): void {
    if (r.stopRequested) throw new SceneJobStopped()
  }

  // -------------------------------------------------------------------------------------------
  // Starting a job (guided:sceneJob, Write this scene step 2, Approve step 5, `then`)
  // -------------------------------------------------------------------------------------------

  /** guided:sceneJob: the request's checks and writes in one scene step, then the job. */
  async request(raw: unknown): Promise<GuidedSceneResult> {
    if (!isRecord(raw)) return { ok: false, reason: 'error', error: 'The request is missing.' }
    const folder = raw.folder as string
    const sceneId = raw.sceneId as string
    let starter: ((c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome>) | null = null
    let before: (() => Promise<void>) | null = null
    try {
      switch (raw.kind) {
        case 'questions': {
          // S4 (12.2): with skipQuestions on, Start this scene on a fresh scene makes the plan straight away.
          let skip = false
          if (raw.mode === 'first') {
            before = async () => {
              const setup = await this.setup(folder).catch(() => null)
              skip = !!setup && guidedSkipQuestions(setup)
            }
          }
          const ask = this.questionsStep(raw)
          starter = async (c, ready) => {
            const ix = c.disk.index
            const fresh = !ix || (ix.step === 'questions' && ix.rounds.length === 0)
            if (skip && fresh) return this.skipStep(c, ready)
            return ask(c, ready)
          }
          break
        }
        case 'check':
          starter = this.checkStep(raw)
          break
        case 'plan':
          starter = this.planStep(raw)
          break
        case 'draft': {
          if (!validGuidedId('p', raw.planId)) throw new Error('The plan is missing.')
          const again = isRecord(raw.again) ? { note: noteOf(raw.again.note, false) } : null
          if (!again) throw new Error('Write this scene is a separate call; this request is Write it again.')
          let outline: NovelOutline | null = null
          before = async () => {
            outline = (await this.d.novel.projectState(folder)).outline
          }
          starter = (c, ready) => this.draftStep(c, ready, raw.planId as string, again, () => outline)
          break
        }
        case 'change':
          starter = this.changeStep(raw)
          break
        case 'continuity':
          if (!validGuidedId('a', raw.approvalId)) throw new Error('The approval is missing.')
          starter = (c, ready) => this.continuityStep(c, ready, raw.approvalId as string, null)
          break
        default:
          throw new Error('That kind of scene job is not known.')
      }
    } catch (e) {
      return { ok: false, reason: 'error', error: errText(e) }
    }
    if (before) {
      try {
        await (before as () => Promise<void>)()
      } catch (e) {
        return { ok: false, reason: 'error', error: errText(e) }
      }
    }
    return this.start(folder, sceneId, starter as NonNullable<typeof starter>, null)
  }

  /** Write this scene, step 2 (11.3): planSaved, step drafting and the .part in one scene step, then the draft job. */
  startDraft(folder: string, sceneId: string, planId: string, values: { beats: string; pov: string | null; present: string[]; targetWords: number | null }, tried?: RecordTried): Promise<GuidedSceneResult> {
    return this.start(folder, sceneId, async (c, ready) => {
      const refused = c.check('writeScene')
      if (refused) return refused
      const ix = c.disk.index as GuidedSceneIndex
      if (planId !== ix.activePlan || !c.disk.plan || c.disk.plan.id !== planId) return { kind: 'stale' }
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const versionId = newGuidedId('v')
      await c.tx.createPart(versionId)
      await c.tx.writeIndex({ ...ix, step: 'drafting', planSaved: { planId, ...values, present: [...values.present] }, fileBase: ix.fileBase ?? c.file.hash })
      ready({ kind: 'draft', versionId, planId, plan: c.disk.plan.plan, again: null, from: 'draft' })
      return { kind: 'ok', warnings: [] }
    }, null, tried)
  }

  /** Approve step 5 (11.5): the continuity job, with the next scene's questions as `then` when the setup asks for them. */
  startContinuity(folder: string, sceneId: string, approvalId: string, then: NextScene | null, tried?: RecordTried): Promise<GuidedSceneResult> {
    return this.start(folder, sceneId, (c, ready) => this.continuityStep(c, ready, approvalId, then), null, tried)
  }

  /**
   * The common start (11.4): busyReason, then the gate (or the gate passed on by the job before), the busy mark, the
   * start step (settle, check, write), then the job runs off the queue. Anything refused gives the gate back.
   */
  private async start(folder: string, sceneId: string, step: (c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome>, inherited: GateHold | null, tried?: RecordTried): Promise<GuidedSceneResult> {
    if (typeof folder !== 'string' || !folder) return { ok: false, reason: 'error', error: 'The project folder is missing.' }
    if (!validSceneId(sceneId)) return { ok: false, reason: 'error', error: 'The scene is missing.' }
    const root = resolve(folder)
    const jobId = this.newId()
    // 0.56.0 (12.8): whose request this is, read once now (a phone's jobs record nothing).
    let fromWindow = false
    try {
      fromWindow = this.d.fromWindow?.() === true
    } catch {
      fromWindow = false
    }
    let gate = inherited
    if (!gate) {
      const why = this.d.busyReason?.() ?? null
      if (why) return { ok: false, reason: 'busy', message: `${why} Try again when it has finished.` }
      const got = this.d.gate.take(`guided:${jobId}`)
      if (typeof got === 'string') return { ok: false, reason: 'busy', message: `${got} Try again when it has finished.` }
      gate = { release: got, released: false }
    }
    const g = gate
    if (!this.d.busy.mark(root, sceneId, jobId)) {
      // Another job owns this scene (its mark stays): refused, the gate given back as any refusal does.
      if (!g.released) {
        g.released = true
        g.release()
      }
      return { ok: false, reason: 'busy', message: 'Another job is running for this scene. Try again when it has finished.' }
    }
    let prep: Prep | null = null
    let result: GuidedSceneResult
    try {
      result = await this.d.scenes.step(root, sceneId, (c) => step(c, (p) => (prep = p)), tried)
    } catch (e) {
      result = { ok: false, reason: 'error', error: errText(e) }
    }
    const p = prep as Prep | null
    if (!result.ok || p === null) {
      this.d.busy.unmark(root, sceneId, jobId)
      if (!g.released) {
        g.released = true
        g.release()
      }
      return result
    }
    const rec: SceneJobRec = {
      job: {
        id: jobId,
        folder: root,
        sceneId,
        kind: p.kind,
        status: 'queued',
        versionId: p.kind === 'draft' ? p.versionId : null,
        progress: null,
        chars: 0,
        stream: null,
        raw: null,
        error: null,
        warnings: [],
        result: null,
        then: p.kind === 'continuity' ? p.then : null,
        startedAt: this.now(),
        endedAt: null
      },
      stopRequested: false,
      abort: null,
      lastEmit: 0,
      timer: null,
      gate: g,
      passGate: false,
      buffer: '',
      sentTo: 0,
      pendingPart: '',
      lastFlush: this.now(),
      partChain: Promise.resolve(),
      ended: Promise.resolve(),
      markEnded: () => undefined,
      fromWindow,
      sent: [],
      draft: null
    }
    rec.ended = new Promise<void>((res) => (rec.markEnded = res))
    this.trim(root)
    this.jobs.set(jobId, rec)
    this.running.add(rec)
    this.send(rec)
    void this.execute(rec, p)
    return { ...result, job: this.snapshot(rec) }
  }

  private trim(folder: string): void {
    const key = keyOf(folder)
    const done = [...this.jobs.values()].filter((r) => keyOf(r.job.folder) === key && !RUNNING.has(r.job.status))
    for (let i = 0; i < done.length - 19; i++) {
      if (done[i].timer) clearTimeout(done[i].timer as ReturnType<typeof setTimeout>)
      this.jobs.delete(done[i].job.id)
    }
  }

  // ---- the start steps of each request (11.3 compare-and-set)

  private questionsStep(raw: Record<string, unknown>): (c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome> {
    const mode = raw.mode
    if (mode === 'first') {
      return async (c, ready) => {
        const ix = c.disk.index
        // A scene at the plan step with no round (Skip questions): Ask me more starts the first round.
        const atPlan = ix?.step === 'plan' && ix.rounds.length === 0
        const refused = c.check(atPlan ? 'askMoreQuestions' : 'startQuestions')
        if (refused) return refused
        const full = listFull(ix, 'questions')
        if (full) return full
        if (!ix) await c.tx.writeIndex(newSceneIndex(c.tx.sceneId, 'questions', c.tx.now()))
        ready({ kind: 'questions', mode: 'first', replaceRoundId: null })
        return { kind: 'ok', warnings: [] }
      }
    }
    if (mode === 'more') {
      const submit = checkSubmit(raw.submit)
      return (c, ready) => this.submitStep(c, ready, submit, 'questions')
    }
    if (mode === 'retry' || mode === 'redo') {
      if (!validGuidedId('r', raw.roundId)) throw new Error('The round is missing.')
      const roundId = raw.roundId
      return async (c, ready) => {
        const refused = c.check(mode)
        if (refused) return refused
        const ix = c.disk.index as GuidedSceneIndex
        const last = ix.rounds[ix.rounds.length - 1]
        if (!last || last.id !== roundId) return { kind: 'stale' }
        if (mode === 'redo') {
          if (last.submitted) return { kind: 'stale' }
          ready({ kind: 'questions', mode: 'redo', replaceRoundId: last.id })
          return { kind: 'ok', warnings: [] }
        }
        if (!last.submitted) return { kind: 'stale' }
        // Retry follows what the answers were sent for (S3 contract: GuidedRound.submittedFor).
        const round = c.disk.rounds.find((r) => r.id === last.id)
        const full = listFull(ix, round?.submittedFor === 'plan' ? 'plan' : 'questions')
        if (full) return full
        if (round?.submittedFor === 'plan') ready({ kind: 'plan', mode: 'retry', note: '', basePlanId: ix.activePlan })
        else ready({ kind: 'questions', mode: 'retry', replaceRoundId: null })
        return { kind: 'ok', warnings: [] }
      }
    }
    throw new Error('That questions request is not known.')
  }

  private planStep(raw: Record<string, unknown>): (c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome> {
    const mode = raw.mode
    if (mode === 'answers') {
      const submit = checkSubmit(raw.submit)
      return (c, ready) => this.submitStep(c, ready, submit, 'plan')
    }
    if (mode === 'skip') return (c, ready) => this.skipStep(c, ready)
    if (mode === 'change') {
      if (!validGuidedId('p', raw.basePlanId)) throw new Error('The plan is missing.')
      const note = noteOf(raw.note, true)
      const basePlanId = raw.basePlanId
      return async (c, ready) => {
        const refused = c.check('changePlan')
        if (refused) return refused
        if ((c.disk.index as GuidedSceneIndex).activePlan !== basePlanId || !c.disk.plan) return { kind: 'stale' }
        const full = listFull(c.disk.index, 'plan')
        if (full) return full
        ready({ kind: 'plan', mode: 'change', note, basePlanId })
        return { kind: 'ok', warnings: [] }
      }
    }
    if (mode === 'retry' || mode === 'redo') {
      const roundId = raw.roundId === null || raw.roundId === undefined ? null : raw.roundId
      const basePlanId = typeof raw.basePlanId === 'string' ? raw.basePlanId : null
      if (roundId !== null && !validGuidedId('r', roundId)) throw new Error('The round is missing.')
      if (raw.basePlanId !== null && raw.basePlanId !== undefined && !validGuidedId('p', raw.basePlanId)) throw new Error('The plan is missing.')
      return async (c, ready) => {
        const ix = c.disk.index
        if (mode === 'redo' && ix?.step === 'plan') {
          const refused = c.check('redo')
          if (refused) return refused
          if (ix.activePlan !== basePlanId) return { kind: 'stale' }
          const full = listFull(ix, 'plan')
          if (full) return full
          ready({ kind: 'plan', mode: 'redo', note: '', basePlanId })
          return { kind: 'ok', warnings: [] }
        }
        const refused = c.check(mode === 'retry' ? 'retry' : 'redo')
        if (refused) return refused
        const last = (ix as GuidedSceneIndex).rounds[(ix as GuidedSceneIndex).rounds.length - 1]
        // roundId null: no round (the plan after Skip questions).
        if ((last?.id ?? null) !== roundId) return { kind: 'stale' }
        if (mode === 'retry' && last && !last.submitted) return { kind: 'stale' }
        const round = last ? c.disk.rounds.find((r) => r.id === last.id) : undefined
        const full = listFull(ix, mode === 'retry' && round?.submittedFor === 'questions' ? 'questions' : 'plan')
        if (full) return full
        if (mode === 'retry' && round?.submittedFor === 'questions') ready({ kind: 'questions', mode: 'retry', replaceRoundId: null })
        else ready({ kind: 'plan', mode, note: '', basePlanId })
        return { kind: 'ok', warnings: [] }
      }
    }
    throw new Error('That plan request is not known.')
  }

  /** Skip questions (11.3): the plan job with no round (also Start this scene with skipQuestions on, and its `then`). */
  private async skipStep(c: StepCtx, ready: (p: Prep) => void): Promise<StepOutcome> {
    const refused = c.check('skipQuestions') ?? listFull(c.disk.index, 'plan')
    if (refused) return refused
    if (!c.disk.index) await c.tx.writeIndex(newSceneIndex(c.tx.sceneId, 'questions', c.tx.now()))
    ready({ kind: 'plan', mode: 'skip', note: '', basePlanId: null })
    return { kind: 'ok', warnings: [] }
  }

  /** Check (12.6): the version under review, by its id and text hash; step review; no job. */
  private checkStep(raw: Record<string, unknown>): (c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome> {
    if (!validGuidedId('v', raw.versionId) || typeof raw.textHash !== 'string') throw new Error('The version is missing.')
    const versionId = raw.versionId
    const textHash = raw.textHash
    return async (c, ready) => {
      const refused = c.check('check')
      if (refused) return refused
      const ix = c.disk.index as GuidedSceneIndex
      const meta = ix.versions.find((v) => v.id === versionId)
      if (!meta || meta.textHash !== textHash || !c.disk.mdVersions.includes(versionId)) return { kind: 'stale' }
      const v = await readVersionFile(c.tx.root, c.tx.sceneId, versionId)
      if (!v || v.part || guidedTextHash(v.text) !== textHash) return { kind: 'stale' }
      ready({ kind: 'check', versionId, text: v.text, textHash })
      return { kind: 'ok', warnings: [], noop: true }
    }
  }

  /**
   * Ask me more and Show the scene plan with the active round's answers (stored, submitted, in this step), Use my
   * answers (a copy of the last round with these answers), and Ask me more from the plan step (the last round's own
   * answers: no new round).
   */
  private async submitStep(c: StepCtx, ready: (p: Prep) => void, submit: GuidedSubmit, forKind: 'questions' | 'plan'): Promise<StepOutcome> {
    const ix0 = c.disk.index
    const fromPlan = forKind === 'questions' && ix0?.step === 'plan'
    const action = fromPlan ? 'askMoreQuestions' : submit.asNewRound ? 'useMyAnswers' : forKind === 'questions' ? 'askMore' : 'showPlan'
    const refused = c.check(action)
    if (refused) return refused
    const ix = ix0 as GuidedSceneIndex
    const lastMeta = ix.rounds[ix.rounds.length - 1]
    if (!lastMeta || lastMeta.id !== submit.roundId) return { kind: 'stale' }
    const last = c.disk.rounds.find((r) => r.id === lastMeta.id)
    if (!last) return { kind: 'damaged', message: 'The last round could not be read.' }
    // The round was open when Skip questions was pressed: it has no answers to send, so a new round is asked beside it.
    if (fromPlan && !lastMeta.submitted && submit.answers.length === 0) {
      const full = listFull(ix, 'questions')
      if (full) return full
      await c.tx.writeIndex({ ...ix, step: 'questions' })
      ready({ kind: 'questions', mode: 'more', replaceRoundId: null })
      return { kind: 'ok', warnings: [] }
    }
    if (submit.answers.length !== last.questions.length) return { kind: 'error', error: 'There must be one answer per question.' }
    if (fromPlan || submit.asNewRound ? !lastMeta.submitted || !submit.asNewRound : lastMeta.submitted) return { kind: 'stale' }
    // Before the answers are stored: answers that were sent can no longer be changed.
    const full = listFull(ix, forKind)
    if (full) return full
    const now = c.tx.now()
    if (fromPlan || submit.asNewRound) {
      const same = sameAnswers(last.answers, submit.answers) && last.extra === submit.extra
      if (!(fromPlan && same)) {
        // The copy below is a round of its own, and a questions job adds one more.
        const noRoom = listFull(ix, 'questions', forKind === 'questions' ? 1 : 0)
        if (noRoom) return noRoom
        const copy: GuidedRound = { ...last, id: newGuidedId('r'), at: now, answers: submit.answers, extra: submit.extra, submittedAt: now, submittedFor: forKind }
        await c.tx.writeRound(copy)
        await c.tx.writeIndex({ ...ix, step: 'questions', rounds: [...ix.rounds, { id: copy.id, at: now, submitted: true }] })
      } else {
        // The answers are now sent for more questions: a failed questions job's Retry must ask for questions again.
        await c.tx.writeRound({ ...last, submittedFor: 'questions' }, true)
        await c.tx.writeIndex({ ...ix, step: 'questions' })
      }
    } else {
      await c.tx.writeRound({ ...last, answers: submit.answers, extra: submit.extra, submittedAt: now, submittedFor: forKind }, true)
      await c.tx.writeIndex({ ...ix, rounds: ix.rounds.map((r) => (r.id === lastMeta.id ? { ...r, submitted: true } : r)) })
    }
    ready(forKind === 'questions' ? { kind: 'questions', mode: 'more', replaceRoundId: null } : { kind: 'plan', mode: 'answers', note: '', basePlanId: null })
    return { kind: 'ok', warnings: [] }
  }

  private async draftStep(c: StepCtx, ready: (p: Prep) => void, planId: string, again: { note: string }, outline: () => NovelOutline | null): Promise<StepOutcome> {
    const refused = c.check('writeAgain')
    if (refused) return refused
    const ix = c.disk.index as GuidedSceneIndex
    const ps = ix.planSaved
    if (!ps || ps.planId !== planId) return { kind: 'stale' }
    const o = outline()
    const s = o ? findScene(o, c.tx.sceneId)?.scene : null
    if (!s || s.beats !== ps.beats || s.pov !== ps.pov || JSON.stringify(s.present) !== JSON.stringify(ps.present) || s.targetWords !== ps.targetWords) {
      return { kind: 'conflict', cause: 'outline', message: "The scene's beats, point of view, characters or length were changed in the outline since it was written.", canForce: false }
    }
    if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
    const plan = c.disk.plan?.id === planId ? c.disk.plan.plan : null
    const versionId = newGuidedId('v')
    await c.tx.createPart(versionId)
    await c.tx.writeIndex({ ...ix, step: 'drafting' })
    ready({ kind: 'draft', versionId, planId, plan: plan ?? beatsOnlyPlan(ps.beats, ps.targetWords), again, from: 'again' })
    return { kind: 'ok', warnings: [] }
  }

  private changeStep(raw: Record<string, unknown>): (c: StepCtx, ready: (p: Prep) => void) => Promise<StepOutcome> {
    if (!validGuidedId('v', raw.versionId) || typeof raw.textHash !== 'string') throw new Error('The version is missing.')
    const scope = raw.scope === 'part' ? 'part' : raw.scope === 'whole' ? 'whole' : null
    if (!scope) throw new Error('Say whether to change the whole scene or a part.')
    const note = noteOf(raw.note, true)
    const range = raw.range
    if (scope === 'part' && !(isRecord(range) && Number.isInteger(range.from) && Number.isInteger(range.to))) throw new Error('Select the part to change.')
    const versionId = raw.versionId
    const textHash = raw.textHash
    // S4 (12.6): a Fix names its finding; kept on the change file ("Fix waiting"). Only a part change carries it.
    const fk = raw.findingKey
    if (fk !== undefined && fk !== null && !(typeof fk === 'string' && fk.length > 0 && fk.length <= 64)) throw new Error('The finding is not valid.')
    const findingKey = scope === 'part' && typeof fk === 'string' ? fk : undefined
    return async (c, ready) => {
      const refused = c.check('askForChanges')
      if (refused) return refused
      const ix = c.disk.index as GuidedSceneIndex
      const meta = ix.versions.find((v) => v.id === versionId)
      if (!meta || meta.textHash !== textHash || !c.disk.mdVersions.includes(versionId)) return { kind: 'stale' }
      const v = await readVersionFile(c.tx.root, c.tx.sceneId, versionId)
      if (!v || v.part || guidedTextHash(v.text) !== textHash) return { kind: 'stale' }
      // Accepting a change adds a version: with the list full, its edits could never be kept, so it does not start.
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      let wide: { from: number; to: number; first: number; last: number } | null = null
      if (scope === 'part') {
        const r = range as { from: number; to: number }
        if (r.from < 0 || r.to > v.text.length) return { kind: 'error', error: 'The selection is outside the text.' }
        wide = widenToParagraphs(v.text, r)
        if (!wide) return { kind: 'error', error: 'Select some text to change.' }
      }
      ready({ kind: 'change', scope, versionId, text: v.text, textHash, note, range: wide, ...(findingKey ? { findingKey } : {}) })
      return { kind: 'ok', warnings: [] }
    }
  }

  private async continuityStep(c: StepCtx, ready: (p: Prep) => void, approvalId: string, then: NextScene | null): Promise<StepOutcome> {
    const ix = c.disk.index
    if (!ix?.approved || ix.approved.id !== approvalId) {
      const refused = c.check('retryContinuity')
      return refused ?? { kind: 'stale' }
    }
    const refused = c.check('retryContinuity')
    if (refused) return refused
    const rec = c.disk.continuity
    if (rec && (rec.status === 'saved' || rec.status === 'ended')) return { kind: 'ok', warnings: [], noop: true }
    ready({ kind: 'continuity', approvalId, then })
    return { kind: 'ok', warnings: [], noop: true }
  }

  // -------------------------------------------------------------------------------------------
  // Running a job
  // -------------------------------------------------------------------------------------------

  private async execute(r: SceneJobRec, p: Prep): Promise<void> {
    const folder = r.job.folder
    const holder = `job:${r.job.id}`
    let held = false
    let thenJob: NextScene | null = null
    try {
      try {
        await this.d.novel.hold(folder, holder)
        held = true
      } catch (e) {
        throw new Error(`The project could not be opened: ${errText(e)}`)
      }
      // 11.5 step 5: an earlier approved scene's `waiting` continuity runs first, in this job chain.
      if (p.kind === 'questions' || p.kind === 'plan' || p.kind === 'draft') {
        await this.earlierContinuityFirst(r)
        this.checkStop(r)
      }
      switch (p.kind) {
        case 'check':
          await this.runCheck(r, p)
          break
        case 'questions':
          await this.runQuestions(r, p)
          break
        case 'plan':
          await this.runPlan(r, p)
          break
        case 'draft':
          await this.runDraft(r, p)
          break
        case 'change':
          await this.runChange(r, p)
          break
        case 'continuity': {
          const end = await this.runContinuityJob(r, p)
          if ((end === 'saved' || end === 'partial') && p.then && !r.stopRequested) thenJob = p.then
          break
        }
      }
    } catch (e) {
      if (e instanceof SceneJobStopped || r.stopRequested) {
        if (p.kind === 'draft') await this.endDraft(r, p, null).catch((x) => this.warn(r, `The draft could not be kept: ${errText(x)}`))
        this.unmark(r)
        this.finish(r, 'stopped')
      } else {
        if (p.kind === 'draft') await this.endDraft(r, p, null).catch(() => undefined)
        this.unmark(r)
        this.finish(r, 'error', { error: errText(e), raw: e instanceof ReplyError ? e.raw.slice(0, GUIDED_SCENE_LIMITS.rawChars) : r.job.raw })
      }
    } finally {
      this.unmark(r)
      if (thenJob) r.passGate = true
      if (RUNNING.has(r.job.status)) this.finish(r, r.stopRequested ? 'stopped' : 'done')
      if (held) await this.d.novel.release(folder, holder).catch(() => undefined)
      this.running.delete(r)
      if (thenJob) this.startThen(r, thenJob)
      else this.releaseGateNow(r)
      r.markEnded()
    }
  }

  /**
   * 11.5 step 5: before a later scene's questions, plan or draft, each earlier approved scene whose continuity is
   * `waiting` (and has no live job) gets its continuity job, one after another, under this job's gate (borrowed: the
   * child never gives it back). A child that cannot run, or ends still waiting, is not tried again in this chain.
   * failed, partial, blocked and ended records do not hold the scene back.
   */
  private async earlierContinuityFirst(r: SceneJobRec): Promise<void> {
    const folder = r.job.folder
    const tried = new Set<string>()
    for (let n = 0; n < 50; n++) {
      if (r.stopRequested) return
      const st = await this.d.novel.projectState(folder)
      const all = st.outline.chapters.flatMap((c) => c.scenes)
      const at = all.findIndex((s) => s.id === r.job.sceneId)
      let next: { sceneId: string; approvalId: string } | null = null
      const earlier = all.slice(0, Math.max(0, at)).map((s) => s.id).filter(validSceneId)
      // A batch at a time, up to the first with a match; in it the earliest scene of the outline is taken.
      for (let i = 0; i < earlier.length && !next; i += SCENE_BATCH) {
        if (r.stopRequested) return
        for (const disk of await this.d.store.readScenesLight(folder, earlier.slice(i, i + SCENE_BATCH)).catch(() => [])) {
          if (tried.has(disk.sceneId) || this.live(folder, disk.sceneId)) continue
          const ap = disk.index?.approved
          const rec = disk.continuityDamaged ? null : disk.continuity
          if (ap && rec && rec.approvalId === ap.id && rec.status === 'waiting') {
            next = { sceneId: disk.sceneId, approvalId: ap.id }
            break
          }
        }
      }
      if (!next) return
      tried.add(next.sceneId)
      const borrowed: GateHold = { release: () => undefined, released: false }
      const target = next
      const res = await this.d.queue(folder, () => this.start(folder, target.sceneId, (c, ready) => this.continuityStep(c, ready, target.approvalId, null), borrowed))
      const child = res.ok && res.job ? this.jobs.get(res.job.id) : undefined
      if (!child) continue
      // Stop of this job stops the continuity it is waiting for, too.
      const watch = setInterval(() => {
        if (r.stopRequested) this.abort(child.job.id)
      }, 50)
      watch.unref?.()
      try {
        await child.ended
      } finally {
        clearInterval(watch)
      }
    }
  }

  private releaseGateNow(r: SceneJobRec): void {
    r.passGate = false
    this.releaseGate(r)
  }

  private unmark(r: SceneJobRec): void {
    this.d.busy.unmark(r.job.folder, r.job.sceneId, r.job.id)
  }

  /** `then` (11.4): the next scene's questions under the same gate, started on the queue (not awaited). */
  private startThen(r: SceneJobRec, then: NextScene): void {
    const folder = r.job.folder
    const gate = r.gate
    void this.d
      .queue(folder, () =>
        this.start(folder, then.sceneId, async (c, ready) => {
          // S4 (12.2): with skipQuestions, the next scene's plan job (mode skip).
          if (then.kind === 'plan') return this.skipStep(c, ready)
          const ix = c.disk.index
          const refused = c.check('startQuestions')
          if (refused) return refused
          if (!ix) await c.tx.writeIndex(newSceneIndex(c.tx.sceneId, 'questions', c.tx.now()))
          ready({ kind: 'questions', mode: 'first', replaceRoundId: null })
          return { kind: 'ok', warnings: [] }
        }, gate)
      )
      .catch((e) => {
        console.warn('Guided: the next scene could not be started:', e)
        if (!gate.released) {
          gate.released = true
          gate.release()
        }
      })
  }

  /**
   * The model a job runs on (11.4 "Models"; 0.61.0 two models, twoModels.ts): the slot's model, loaded with ensure; a
   * failure or Stop during the load ends the job. Scene prose (draft, write again, change) uses the Writing model; the
   * questions, scene plan, Check and continuity use the Planning model (continuity: its own model first). With no
   * Planning model set, every slot is the project's model as before.
   */
  private async model(r: SceneJobRec, slot: GuidedModelSlot, project: Pick<NovelProject, 'modelId'>): Promise<Model> {
    const pick = pickSlot(slot, await this.setup(r.job.folder), project)
    this.checkStop(r)
    const which = slot === 'continuity' ? 'continuity' : pick.two ? slot : 'project'
    const inst = await loadSlotModel(this.d.models, pick, {
      waiting: () => this.setStatus(r, 'waiting'),
      warn: (text) => this.warn(r, text),
      checkStop: () => this.checkStop(r),
      none: () => new Error(guidedModelLoadError(which, 'no model is chosen for the project')),
      loadFailed: (reason) => new Error(guidedModelLoadError(which, reason.replace(/\.$/, '')))
    })
    this.checkStop(r)
    // Noted only now: the model was obtained and the job was not stopped.
    this.d.lastModels?.note(pick.pair)
    return { modelId: inst.modelId, instanceId: inst.instanceId, contextLength: inst.contextLength ?? 8192, ...(pick.ownAdapters ? { ownAdapters: true as const } : {}) }
  }

  /** The project, every scene file's byte hash and text (read from disk, no store side effects). */
  private async load(folder: string): Promise<Loaded> {
    const st = await this.d.novel.projectState(folder)
    const hashes: Record<string, string> = {}
    const texts = new Map<string, string>()
    for (const c of st.outline.chapters) {
      for (const s of c.scenes) {
        const rel = scenePath(s)
        const bytes = await readBytes(st.folder, join(st.folder, ...rel.split('/'))).catch(() => null)
        if (!bytes) continue
        hashes[rel] = sha256(bytes)
        texts.set(rel, decodeBytes(bytes).text)
      }
    }
    return { st, hashes, texts }
  }

  private previousText(l: Loaded, sceneId: string): { text: string; sceneId: string | null } {
    const all = l.st.outline.chapters.flatMap((c) => c.scenes)
    const i = all.findIndex((s) => s.id === sceneId)
    for (let j = i - 1; j >= 0; j--) {
      const t = l.texts.get(scenePath(all[j]))
      if (t?.trim()) return { text: t, sceneId: all[j].id }
    }
    return { text: '', sceneId: null }
  }

  /** One request, built and fitted as WritingRuns does, with the job's own reply budget (11.4). */
  async ask(r: SceneJobRec, l: Loaded, m: Model, q: SceneRequest): Promise<SceneReply> {
    const estimated = { value: false }
    const count = this.countText(m.modelId, () => (estimated.value = true))
    const countTokens = (id: string, msgs: WireMessage[]): Promise<number | null> => this.d.chat.countTokens(id, msgs).catch(() => null)
    const countWhole = (msgs: { role: string; content: string }[]): Promise<number | null> => countTokens(m.modelId, msgs as WireMessage[])
    const overhead = await templateOverheadWith(countTokens, m.instanceId, m.modelId, count)
    this.checkStop(r)
    // The job's budget on a copy: projectState's object is never changed.
    const project = { ...l.st.project, budget: { ...l.st.project.budget, replyTokens: q.replyTokens } }
    const ctx: RunContext = {
      action: q.action,
      project,
      style: l.st.style.text,
      outline: l.st.outline,
      bible: l.st.bible,
      sceneId: r.job.sceneId,
      sceneHashes: l.hashes,
      facts: l.st.state?.facts ?? [],
      text: '',
      cursor: 0,
      selection: null,
      note: '',
      contextLength: m.contextLength,
      templateOverhead: overhead,
      promptExtra: modePromptExtra(this.d.modeDefaults?.(m.modelId), 'writing'),
      ...(q.task !== undefined ? { guided: { task: q.task, system: q.system ?? q.action } } : {}),
      ...(q.fixed ? { guidedFixed: { before: q.fixed.before, after: q.fixed.after } } : {}),
      ...q.over
    }
    const fit = await fitRequest(ctx, count, countWhole, estimated)
    this.checkStop(r)
    if (estimated.value) this.warn(r, 'The model could not count tokens, so sizes are estimates.')
    for (const w of fit.built.result.warnings) this.warn(r, w)
    // 0.59.0 (14): the rules are never cut; what still does not fit is refused as theirs.
    if (fit.tooBig && q.fixed?.canon) throw new Error(GUIDED_CANON_TOO_LARGE_MESSAGE)
    if (fit.tooBig) return { fit, res: { text: '', error: null, stopped: false } }
    const seed = seedsFor(project.sampling.seed, 1)[0]
    const res = await this.generate(r, {
      modelId: m.modelId,
      messages: fit.built.result.messages,
      sampling: project.sampling,
      adapters: m.ownAdapters ? null : project.adapters,
      resumeKey: `writing:${project.id}`,
      action: q.action,
      seed,
      maxTokens: q.replyTokens,
      ...(q.schema ? { schema: q.schema } : {})
    }, q.onText)
    // The project's adapters as asked for (their ids; the line records the name of each and its strength).
    const adapters = m.ownAdapters ? [] : (project.adapters ?? []).map((a) => ({ name: a.id, scale: a.scale }))
    const messages: RecordMessage[] = fit.built.result.messages.map((x) => ({ role: x.role, content: typeof x.content === 'string' ? x.content : JSON.stringify(x.content) }))
    return { fit, res, sent: { messages, sampling: project.sampling, adapters, seed } }
  }

  private async generate(r: SceneJobRec, input: Parameters<typeof startGeneration>[0], onText?: (text: string) => void): Promise<GenResult> {
    this.checkStop(r)
    this.setStatus(r, 'waiting', { chars: 0 })
    const gen = startGeneration(
      {
        ...input,
        onDelta: (text) => {
          r.job.chars = text.length
          onText?.(text)
          if (r.job.status !== 'writing') this.setStatus(r, 'writing')
          else this.touch(r)
        }
      },
      chatBackend(this.d.chat, this.newId)
    )
    r.abort = gen.abort
    if (r.stopRequested) gen.abort()
    try {
      return await gen.done
    } finally {
      r.abort = null
    }
  }

  /** A structured reply: refusal, error, cut or unparsable ends the job `error` with `raw` (nothing is stored). */
  private structured<T>(r: SceneJobRec, res: GenResult, declined: string, parse: (raw: string) => { ok: true; value: T } | { ok: false; error: string }): T {
    if (res.stopped || r.stopRequested) throw new SceneJobStopped()
    if (res.error) throw new ReplyError(res.error, res.text)
    if (res.stopReason === 'length') throw new ReplyError(GUIDED_CUT_OFF, res.text)
    if (looksLikeRefusal(res.text)) throw new ReplyError(declined, res.text)
    const p = parse(res.text)
    if (!p.ok) throw new ReplyError(`${GUIDED_UNUSABLE} ${p.error}`, res.text)
    return p.value
  }

  /** What a Q&A or plan request was built on (11.6): entries it carried, summaries before the scene, facts, previous scene. */
  private basisOf(l: Loaded, sceneId: string, fit: FitOutcome, previous: string | null): GuidedBasisItem[] {
    const out: GuidedBasisItem[] = []
    const st = l.st
    let reached = false
    for (const c of st.outline.chapters) {
      const inChapter = c.scenes.some((s) => s.id === sceneId)
      for (const s of c.scenes) {
        if (s.id === sceneId) {
          reached = true
          break
        }
        if (s.summary.trim()) out.push({ kind: 'sceneSummary', sceneId: s.id, hash: basisSummaryHash(s.summary, s.summaryOf) })
      }
      if (reached) break
      if (!inChapter && c.summary.trim()) out.push({ kind: 'chapterSummary', chapterId: c.id, hash: basisSummaryHash(c.summary, c.summaryOf) })
    }
    for (const id of fit.built.result.includedEntries) {
      const e = st.bible.find((b) => b.id === id)
      if (e) out.push({ kind: 'entry', entryId: id, hash: '' })
    }
    const facts = stateBefore(st.state?.facts ?? [], sceneId, st.outline, st.bible)
    if (facts.length) out.push({ kind: 'facts', hash: basisFactsHash(facts) })
    if (previous) {
      const prev = findScene(st.outline, previous)
      if (prev) out.push({ kind: 'previousScene', sceneId: previous, hash: l.hashes[scenePath(prev.scene)] ?? '' })
    }
    return out
  }

  /** The byte hashes of the entries a basis names (read now; cheap). */
  private async entryHashes(folder: string, basis: GuidedBasisItem[]): Promise<GuidedBasisItem[]> {
    const out: GuidedBasisItem[] = []
    for (const b of basis) {
      if (b.kind !== 'entry') {
        out.push(b)
        continue
      }
      if (!/^[^/\\]+$/.test(b.entryId)) continue
      const bytes = await readBytes(folder, join(folder, 'bible', `${b.entryId}.md`)).catch(() => null)
      if (bytes) out.push({ ...b, hash: sha256(bytes) })
    }
    return out
  }

  /** A job's store step (11.3): on the scene chain; Stop is checked inside it, so a stopped job stores nothing. */
  private async store(r: SceneJobRec, fn: (tx: Parameters<Parameters<GuidedStore['scene']>[2]>[0]) => Promise<void>): Promise<void> {
    await this.d.store.scene(r.job.folder, r.job.sceneId, async (tx) => {
      this.checkStop(r)
      await fn(tx)
    })
    await this.d.scenes.announce(r.job.folder, r.job.sceneId)
  }

  // ---- Questions (11.4)

  private async runQuestions(r: SceneJobRec, p: Extract<Prep, { kind: 'questions' }>): Promise<void> {
    const l = await this.load(r.job.folder)
    const setup = await this.setup(r.job.folder)
    // S4 (12.1): questions per round (1-8, default 5) sets the task, the schema, the parser and the reply budget.
    const n = setup ? guidedQuestionsPerRound(setup) : 5
    const m = await this.model(r, 'planning', l.st.project)
    const disk = await this.d.store.readScene(r.job.folder, r.job.sceneId)
    const submitted = disk.rounds.filter((x) => x.answers !== null)
    const prev = this.previousText(l, r.job.sceneId)
    const task = p.mode === 'first' || p.mode === 'redo' ? (submitted.length ? qaMoreTask(submitted, n) : qaTask(n)) : qaMoreTask(submitted, n)
    const { fit, res } = await this.ask(r, l, m, {
      action: 'draftScene',
      system: 'summarizeScene',
      task,
      replyTokens: n === 5 ? GUIDED_REPLY_TOKENS.questions : qaReplyTokens(n),
      schema: QA_SCHEMA(n),
      over: { previousText: prev.text },
      fixed: await this.fixedFor(r, l, r.job.sceneId)
    })
    if (fit.tooBig) throw new Error('The request does not fit in the context. Shorten the style notes, entries or summaries, or load a model with a longer context.')
    const qa = this.structured(r, res, GUIDED_DECLINED.questions, (raw) => parseQa(raw, n))
    const basis = await this.entryHashes(r.job.folder, this.basisOf(l, r.job.sceneId, fit, prev.sceneId))
    const id = newGuidedId('r')
    await this.store(r, async (tx) => {
      const d = await tx.read()
      const ix = d.index ?? newSceneIndex(tx.sceneId, 'questions', tx.now())
      if (ix.rounds.length >= GUIDED_SCENE_LIMITS.rounds && !p.replaceRoundId) throw new Error(ROUNDS_FULL)
      const now = tx.now()
      const round: GuidedRound = { id, at: now, jobId: r.job.id, modelId: m.modelId, recap: qa.recap, questions: qa.questions, answers: null, extra: '', submittedAt: null, submittedFor: null, basis, warnings: [...r.job.warnings] }
      await tx.writeRound(round)
      let rounds = [...ix.rounds]
      if (p.replaceRoundId && rounds[rounds.length - 1]?.id === p.replaceRoundId) {
        rounds = rounds.slice(0, -1)
        await tx.remove(`rounds/${p.replaceRoundId}.json`)
      }
      await tx.writeIndex({ ...ix, step: 'questions', rounds: [...rounds, { id, at: now, submitted: false }] })
    })
    this.unmark(r)
    this.finish(r, 'done', { result: { roundId: id } })
  }

  // ---- Check before approve (12.6): the Writing consistency check on the version text

  private async runCheck(r: SceneJobRec, p: Extract<Prep, { kind: 'check' }>): Promise<void> {
    const l = await this.load(r.job.folder)
    const m = await this.model(r, 'planning', l.st.project)
    const fixed = await this.fixedFor(r, l, r.job.sceneId, true)
    const { fit, res } = await this.ask(r, l, m, {
      action: 'checkScene',
      replyTokens: Math.max(1024, l.st.project.budget.replyTokens),
      schema: CHECK_SCHEMA,
      over: { text: p.text, cursor: p.text.length, selection: null, note: '' },
      fixed
    })
    if (fit.tooBig) throw new Error('The request does not fit in the context. Shorten the style notes, entries or summaries, or load a model with a longer context.')
    const whole = wholeSceneProblem(fit.built)
    // 0.59.0 (14): the whole scene no longer fits beside the canon rules: refused as theirs.
    if (whole) throw new Error(fixed?.canon ? GUIDED_CANON_TOO_LARGE_MESSAGE : whole)
    const reply = this.structured(r, res, GUIDED_DECLINED.check, parseCheckReplyResult)
    const cut = (s: string, n: number): string => (s.length > n ? s.slice(0, n) : s)
    const findings = dedupeFindings(reply.findings)
      .slice(0, 20)
      .map((f) => {
        const g = { ...f, quote: cut(f.quote, 500), problem: cut(f.problem, 1000), conflictsWith: cut(f.conflictsWith, 1000), suggestion: cut(f.suggestion, 1000) }
        return { ...g, key: findingKey(g) }
      })
    await this.store(r, async (tx) => {
      const d = await tx.read()
      if (!d.index) throw new Error('The scene index is gone.')
      const check: GuidedCheck = { id: newGuidedId('c'), versionId: p.versionId, textHash: p.textHash, at: tx.now(), modelId: m.modelId, findings, warnings: [...r.job.warnings] }
      await tx.writeIndex({ ...d.index, check })
    })
    this.unmark(r)
    this.finish(r, 'done', { result: { versionId: p.versionId } })
  }

  private async setup(folder: string): Promise<GuidedSetup | null> {
    const g = await this.d.store.read(folder)
    return g.story?.setup ?? null
  }

  /**
   * 0.59.0 (14): the fixed text of a scene's request (questions, plan, plan changes, drafts, write again, changes and
   * Check; never continuity): the canon rules block and "This chapter is in act {i} of {n}: ..." before the task, and
   * for the Check its canon task after it. Undefined when there are neither (the request is then what it was).
   */
  private async fixedFor(r: SceneJobRec, l: Loaded, sceneId: string, check = false): Promise<SceneRequest['fixed']> {
    const folder = r.job.folder
    const g = await this.d.store.read(folder)
    if (g.damaged) this.warn(r, canonUnreadWarning(g.damaged))
    const rules = canonRulesOf(g.story?.setup)
    const pr = await this.d.store.readPlan(folder).catch(() => null)
    const chapter = findScene(l.st.outline, sceneId)?.chapter
    const act = chapter ? actPositionLine(pr?.plan ? actGuideOf(pr.plan) : null, chapter.act) : ''
    const before = [canonBlock(rules), act].filter((t) => t !== '').join('\n\n')
    const after = check && rules.length > 0 ? SCENE_CHECK_CANON_TASK : ''
    return before || after ? { before, after, canon: rules.length > 0 } : undefined
  }

  // ---- The scene plan (11.4)

  private async runPlan(r: SceneJobRec, p: Extract<Prep, { kind: 'plan' }>): Promise<void> {
    const l = await this.load(r.job.folder)
    const setup = await this.setup(r.job.folder)
    const m = await this.model(r, 'planning', l.st.project)
    const disk = await this.d.store.readScene(r.job.folder, r.job.sceneId)
    const submitted = disk.rounds.filter((x) => x.answers !== null)
    const prev = this.previousText(l, r.job.sceneId)
    const names = (id: string): string => l.st.bible.find((b) => b.id === id)?.name ?? id
    const task =
      p.mode === 'change' && disk.plan
        ? planChangeTask(planAsText(disk.plan.plan, names), p.note)
        : planFromRoundsTask(p.mode === 'skip' ? [] : submitted)
    const { fit, res } = await this.ask(r, l, m, {
      action: 'draftScene',
      system: 'summarizeScene',
      task,
      replyTokens: GUIDED_REPLY_TOKENS.plan,
      schema: PLAN_SCHEMA,
      over: { previousText: prev.text },
      fixed: await this.fixedFor(r, l, r.job.sceneId)
    })
    if (fit.tooBig) throw new Error('The request does not fit in the context. Shorten the style notes, entries or summaries, or load a model with a longer context.')
    const reply = this.structured(r, res, GUIDED_DECLINED.plan, parsePlan)
    const refs = resolveSceneRefs(l.st.bible, [{ pov: reply.pov, present: reply.present }]).scenes[0]
    const missingPov = refs.pov === null && reply.pov.trim() ? reply.pov.trim() : null
    const missingPresent = reply.present.filter((n) => !resolveSceneRefs(l.st.bible, [{ pov: null, present: [n] }]).scenes[0].present.length)
    const scene = findScene(l.st.outline, r.job.sceneId)?.scene
    // A model's number is ignored (as in S2): the scene's target, else the story size's words per scene.
    const target = scene?.targetWords ?? (setup ? storySize(setup).wordsPerScene : reply.targetWords)
    const plan: GuidedScenePlan = {
      beats: reply.beats.slice(0, GUIDED_SCENE_LIMITS.beatsMax).map((b) => b.slice(0, GUIDED_SCENE_LIMITS.beatChars)),
      pov: refs.pov,
      present: refs.present,
      missingPov,
      missingPresent,
      where: reply.where.slice(0, GUIDED_SCENE_LIMITS.planField),
      mood: reply.mood.slice(0, GUIDED_SCENE_LIMITS.planField),
      mustInclude: reply.mustInclude.slice(0, GUIDED_SCENE_LIMITS.listItems).map((x) => x.slice(0, GUIDED_SCENE_LIMITS.listItemChars)),
      avoid: reply.avoid.slice(0, GUIDED_SCENE_LIMITS.listItems).map((x) => x.slice(0, GUIDED_SCENE_LIMITS.listItemChars)),
      targetWords: Math.min(GUIDED_SCENE_LIMITS.targetWordsMax, Math.max(GUIDED_SCENE_LIMITS.targetWordsMin, target)),
      ending: reply.ending.slice(0, GUIDED_SCENE_LIMITS.planField)
    }
    for (const n of [...(missingPov ? [missingPov] : []), ...missingPresent]) this.warn(r, `Not in the story bible: ${n}`)
    const basis = await this.entryHashes(r.job.folder, this.basisOf(l, r.job.sceneId, fit, prev.sceneId))
    const id = newGuidedId('p')
    await this.store(r, async (tx) => {
      const d = await tx.read()
      const ix = d.index ?? newSceneIndex(tx.sceneId, 'questions', tx.now())
      if (ix.plans.length >= GUIDED_SCENE_LIMITS.plans) throw new Error(PLANS_FULL)
      const now = tx.now()
      const from = p.mode === 'change' ? 'change' : 'ai'
      await tx.writePlan({ id, at: now, from, jobId: r.job.id, modelId: m.modelId, roundIds: submitted.map((x) => x.id), note: p.mode === 'change' ? p.note : '', plan, basis, warnings: [...r.job.warnings] })
      await tx.writeIndex({ ...ix, step: 'plan', plans: [...ix.plans, { id, at: now, from }], activePlan: id })
    })
    this.unmark(r)
    this.finish(r, 'done', { result: { planId: id } })
  }

  // ---- The draft (11.3 streaming, 11.4 beats)

  private flushPart(r: SceneJobRec, all: boolean): void {
    if (!r.pendingPart || !r.job.versionId) return
    if (!all && r.pendingPart.length < 4096 && this.now() - r.lastFlush < this.flushMs) return
    const text = r.pendingPart
    r.pendingPart = ''
    r.lastFlush = this.now()
    const root = r.job.folder
    const sceneId = r.job.sceneId
    const versionId = r.job.versionId
    r.partChain = r.partChain.then(() => appendPart(root, sceneId, versionId, text)).catch((e) => console.warn('Guided: a draft append failed:', e))
  }

  private async runDraft(r: SceneJobRec, p: Extract<Prep, { kind: 'draft' }>): Promise<void> {
    const l = await this.load(r.job.folder)
    const setup = await this.setup(r.job.folder)
    const m = await this.model(r, 'writing', l.st.project)
    const scene = findScene(l.st.outline, r.job.sceneId)
    if (!scene) throw new Error('This scene is no longer in the outline.')
    const method = setup ? guidedDraftMethod(setup) : 'beats'
    const target = scene.scene.targetWords ?? (setup ? storySize(setup).wordsPerScene : p.plan.targetWords)
    const prev = this.previousText(l, r.job.sceneId)
    const note = p.again?.note ?? ''
    const done: string[] = []
    /** Appends streamed text to the buffer and the .part, keeping the parts apart with a blank line. */
    const lead = (): string => (r.buffer.length > 0 ? '\n\n' : '')
    const streamInto = (): ((text: string) => void) => {
      let had = 0
      let led = false
      return (text: string) => {
        if (text.length <= had) return
        let add = text.slice(had)
        had = text.length
        if (!led) {
          add = lead() + add.replace(/^\s+/, '')
          led = true
          if (add.trim() === '') {
            led = false
            had = 0
            return
          }
        }
        r.buffer += add
        r.pendingPart += add
        this.flushPart(r, false)
      }
    }
    let cut = false
    let failed = false
    let refused = false
    // 0.59.0 (14): read once for the whole draft (every beat sends the same fixed text).
    const fixed = await this.fixedFor(r, l, r.job.sceneId)
    const beats = method === 'beats' ? Math.max(1, p.plan.beats.length) : 1
    const per = perBeatWords(target, beats)
    r.draft = { modelId: m.modelId, beats: method === 'beats' ? { done: 0, of: beats } : null }
    for (let k = 0; k < beats; k++) {
      this.checkStop(r)
      if (method === 'beats') {
        r.job.progress = { beat: k + 1, of: beats }
        this.touch(r, true)
      }
      const outline: NovelOutline = structuredClone(l.st.outline)
      const sc = findScene(outline, r.job.sceneId)?.scene
      if (sc && method === 'beats') {
        sc.beats = beatText(p.plan, k)
        sc.targetWords = per
      }
      const action: NovelAction = method === 'beats' && k > 0 ? 'continue' : 'draftScene'
      const so = done.join('\n\n')
      const replyTokens = method === 'beats' ? GUIDED_REPLY_TOKENS.beat(per) : GUIDED_REPLY_TOKENS.whole(target)
      const { fit, res, sent } = await this.ask(r, { ...l, st: { ...l.st, outline } }, m, {
        action,
        replyTokens,
        over: { text: action === 'continue' ? so : '', cursor: action === 'continue' ? so.length : 0, note, previousText: action === 'draftScene' ? prev.text : '' },
        onText: streamInto(),
        fixed
      })
      if (fit.tooBig) throw new Error('The request does not fit in the context. Shorten the style notes, entries or summaries, or load a model with a longer context.')
      if (res.error && !res.text.trim()) throw new Error(res.error)
      const clean = finishText(action, res.text)
      if (clean.trim()) done.push(clean.trim())
      // 0.56.0 (12.8): what this request sent and its own text (one line per beat, or one for the whole draft).
      if (sent && clean.trim()) {
        r.sent.push({ action, ...sent, modelId: m.modelId, generated: clean.trim(), finish: finishOf(res), beat: method === 'beats' ? k : null, at: new Date(this.now()).toISOString(), chapterId: scene.chapter.id })
      }
      if (k === 0 && looksLikeRefusal(res.text)) refused = true
      if (res.stopReason === 'length') cut = true
      if (res.stopped || r.stopRequested) throw new SceneJobStopped()
      if (res.error) {
        // Text came before the error: kept as a stopped version.
        this.warn(r, res.error)
        failed = true
        break
      }
      if (cut || refused) break
      if (r.draft.beats) r.draft.beats = { done: done.length, of: beats }
    }
    if (cut) this.warn(r, GUIDED_REPLY_CUT_WARNING)
    if (refused) this.warn(r, GUIDED_PROSE_REFUSAL_WARNING)
    const text = done.join('\n\n')
    const finished = await this.endDraft(r, p, { text, cut: cut || failed, beats: method === 'beats' ? { done: done.length, of: beats } : null, modelId: m.modelId, note })
    this.unmark(r)
    this.finish(r, finished ? 'done' : 'stopped', { result: finished ? { versionId: p.versionId } : null })
  }

  /**
   * The draft's end (11.3): the text becomes a version (stopped when cut, stopped or failed), made active, step
   * review; no text: the .part is removed and the step goes back (plan, or review with the previous version). With
   * `out` null (Stop or an error) the text is what was streamed. Writes even after Stop (a draft keeps its text).
   */
  private async endDraft(r: SceneJobRec, p: Extract<Prep, { kind: 'draft' }>, out: { text: string; cut: boolean; beats: { done: number; of: number } | null; modelId: string; note: string } | null): Promise<boolean> {
    this.flushPart(r, true)
    await r.partChain
    const text = out ? out.text : finishText('draftScene', r.buffer)
    const stopped = out === null || out.cut || r.stopRequested
    let made = false
    // 0.56.0 (12.8, 12.13 A): a window job with Recording on links its requests in the step that lists the version.
    const training = this.recording(r)
    let allocated: Allocated | null = null
    await this.d.store.scene(r.job.folder, r.job.sceneId, async (tx) => {
      const d = await tx.read()
      const ix = d.index
      if (!ix) return
      if (!d.parts.includes(p.versionId) && !d.mdVersions.includes(p.versionId)) return
      if (d.mdVersions.includes(p.versionId)) return
      // Only a draft with no text is removed. The start refuses a full list, so a draft is never dropped for the limit:
      // its text is kept even then (text is never deleted).
      if (!text.trim()) {
        await tx.remove(`versions/${p.versionId}.part`)
        await tx.writeIndex({ ...ix, step: ix.versions.length > 0 ? 'review' : 'plan' })
        return
      }
      const kept = text.slice(0, GUIDED_SCENE_LIMITS.versionChars)
      // Crash-safe order (11.2): the final text into the .part, then the index lists the version, then the rename. A
      // crash before the index leaves a .part (settled as a stopped version); after it, a listed .part (renamed with
      // this meta by the next changing call). Never a .md the index does not know.
      await tx.rewritePart(p.versionId, kept)
      const meta: GuidedVersionMeta = {
        id: p.versionId,
        from: p.from,
        parent: null,
        planId: p.planId,
        note: out?.note ?? p.again?.note ?? '',
        modelId: out?.modelId ?? r.draft?.modelId ?? null,
        at: tx.now(),
        finish: stopped ? 'stopped' : 'done',
        words: wordCount(kept),
        textHash: guidedTextHash(kept),
        beats: out ? out.beats : (r.draft?.beats ?? null)
      }
      await tx.writeIndex({ ...ix, step: 'review', versions: [...ix.versions.filter((v) => v.id !== p.versionId), meta], activeVersion: p.versionId })
      this.d.crashPoint?.('draftIndexed')
      await tx.finishPart(p.versionId)
      made = true
      // After the index lists the version (a crash before this leaves a version with no ids: never recorded). Never
      // throws: recording does not fail the draft.
      if (training) allocated = await training.allocateDraft(tx, { versionId: p.versionId, planId: p.planId, kept, sent: r.sent })
    })
    // Between steps, while the job is still live (an Approve of this scene is refused busy meanwhile).
    const al = allocated as Allocated | null
    if (training && al) await training.appendAllocated(al)
    // The prompts are not kept once their lines are written (a kept job would hold them).
    r.sent = []
    await this.d.scenes.announce(r.job.folder, r.job.sceneId)
    return made
  }

  /** The recorder for this job's request lines: a window job, with Recording on (12.8); else null. */
  private recording(r: SceneJobRec): GuidedTraining | null {
    const t = this.d.training ?? null
    if (!t || !r.fromWindow || r.sent.length === 0) return null
    return t.on(r.job.folder) ? t : null
  }

  // ---- Tracked changes (11.4)

  private async runChange(r: SceneJobRec, p: Extract<Prep, { kind: 'change' }>): Promise<void> {
    const l = await this.load(r.job.folder)
    const m = await this.model(r, 'writing', l.st.project)
    const spans = paragraphSpans(p.text)
    let edits: { paragraph: number; from: number; to: number; newText: string }[]
    if (p.scope === 'whole') {
      const paragraphs = spans.map((s) => p.text.slice(s.from, s.to))
      const count = this.countText(m.modelId)
      const sceneTokens = await count(p.text)
      const { fit, res } = await this.ask(r, l, m, {
        action: 'draftScene',
        system: 'summarizeScene',
        task: changeTask(paragraphs, p.note),
        replyTokens: GUIDED_REPLY_TOKENS.change(sceneTokens),
        schema: CHANGE_SCHEMA,
        fixed: await this.fixedFor(r, l, r.job.sceneId)
      })
      if (fit.tooBig) throw new Error(GUIDED_WHOLE_CHANGE_TOO_LONG_MESSAGE)
      const reply = this.structured(r, res, GUIDED_DECLINED.change, (raw) => parseChange(raw, paragraphs.length))
      edits = reply.changes
        .map((c) => ({ paragraph: c.paragraph - 1, from: spans[c.paragraph - 1].from, to: spans[c.paragraph - 1].to, newText: c.newText }))
        .filter((e) => e.newText !== p.text.slice(e.from, e.to))
      if (edits.length === 0) this.warn(r, 'The model changed nothing.')
    } else {
      const range = p.range as { from: number; to: number; first: number; last: number }
      const count = this.countText(m.modelId)
      const selTokens = await count(p.text.slice(range.from, range.to))
      const { fit, res, sent } = await this.ask(r, l, m, {
        action: 'rewrite',
        replyTokens: GUIDED_REPLY_TOKENS.part(selTokens),
        over: { text: p.text, cursor: range.to, selection: { from: range.from, to: range.to }, note: p.note, variant: 'custom' },
        fixed: await this.fixedFor(r, l, r.job.sceneId)
      })
      if (fit.tooBig) throw new Error('The request does not fit in the context. Shorten the style notes, entries or summaries, or load a model with a longer context.')
      if (res.stopped || r.stopRequested) throw new SceneJobStopped()
      if (res.error) throw new ReplyError(res.error, res.text)
      const text = finishText('rewrite', res.text)
      if (!text.trim()) throw new Error('The model returned no text.')
      if (res.stopReason === 'length') this.warn(r, GUIDED_REPLY_CUT_WARNING)
      if (looksLikeRefusal(res.text)) this.warn(r, GUIDED_PROSE_REFUSAL_WARNING)
      edits = [{ paragraph: range.first, from: range.from, to: range.to, newText: text }]
      // 0.56.0 (12.8): the selected-part change is recorded (the whole-scene change is not: its reply is a list of edits).
      if (sent) r.sent.push({ action: 'rewrite', ...sent, modelId: m.modelId, generated: text.replace(/\r\n/g, '\n'), finish: finishOf(res), beat: null, at: new Date(this.now()).toISOString(), chapterId: findScene(l.st.outline, r.job.sceneId)?.chapter.id ?? null })
    }
    const id = newGuidedId('x')
    const training = this.recording(r)
    let allocated: Allocated | null = null
    await this.store(r, async (tx) => {
      const d = await tx.read()
      const ix = d.index as GuidedSceneIndex
      if (!ix || ix.activeVersion !== p.versionId) throw new Error('The version was changed meanwhile, so the change was not stored.')
      // A new change replaces the waiting one.
      for (const old of d.changeIds) await tx.remove(`changes/${old}.json`)
      await tx.writeChange({ id, at: tx.now(), jobId: r.job.id, modelId: m.modelId, kind: p.scope, baseVersionId: p.versionId, baseTextHash: p.textHash, note: p.note, edits, warnings: [...r.job.warnings], ...(p.findingKey ? { findingKey: p.findingKey } : {}) })
      await tx.writeIndex(ix)
      // After the change is stored (12.13 A): its request id, in the same step. Never throws.
      if (training && p.scope === 'part' && r.sent.length > 0) allocated = await training.allocateChange(tx, { changeId: id, sent: r.sent[r.sent.length - 1] })
    })
    const al = allocated as Allocated | null
    if (training && al) await training.appendAllocated(al)
    // The prompts are not kept once their lines are written (a kept job would hold them).
    r.sent = []
    this.unmark(r)
    this.finish(r, 'done', { result: { changeId: id } })
  }

  // ---- Continuity (11.5; continuity.ts)

  private async runContinuityJob(r: SceneJobRec, p: Extract<Prep, { kind: 'continuity' }>): Promise<ContinuityEnd> {
    const st = await this.d.novel.projectState(r.job.folder)
    let m: Model | null = null
    const end = await runContinuity({
      folder: r.job.folder,
      sceneId: r.job.sceneId,
      approvalId: p.approvalId,
      runId: r.job.id,
      novel: this.d.novel,
      store: this.d.store,
      announce: () => this.d.scenes.announce(r.job.folder, r.job.sceneId),
      stopped: () => r.stopRequested,
      warn: (t) => this.warn(r, t),
      ask: async (q) => {
        if (!m) m = await this.model(r, 'continuity', st.project)
        const l = await this.load(r.job.folder)
        return this.ask(r, l, m, q)
      },
      countText: async (t) => (m ? this.countText(m.modelId)(t) : Math.ceil(t.length / 3))
    })
    this.unmark(r)
    // The gate goes on to `then` (only after saved or partial, 11.5), so it is not given back in between.
    if ((end === 'saved' || end === 'partial') && p.then && !r.stopRequested) r.passGate = true
    if (end === 'stopped') this.finish(r, 'stopped')
    else if (end === 'failed') this.finish(r, 'error', { error: 'Continuity could not be saved. Retry continuity, or Stop continuity for this scene.' })
    else if (end === 'blocked') this.finish(r, 'error', { error: 'The scene changed after approval, so continuity stopped.' })
    else this.finish(r, 'done', { result: { approvalId: p.approvalId } })
    return end
  }

  /** Whether autoQuestions asks for `then` after continuity (11.4). */
  async thenFor(folder: string, nextSceneId: string | null): Promise<NextScene | null> {
    if (!nextSceneId) return null
    const setup = await this.setup(folder)
    if (!setup || !guidedAutoQuestions(setup)) return null
    const disk = await this.d.store.readScene(folder, nextSceneId)
    if (disk.index && (disk.index.rounds.length > 0 || disk.index.step !== 'questions')) return null
    return { kind: guidedSkipQuestions(setup) ? 'plan' : 'questions', sceneId: nextSceneId }
  }

  /**
   * A record left `running` or `recorded` by a crash (11.5 "Replay"): finished without the model, on the queue, while no
   * job owns the scene. Steps still todo or failed wait for Retry continuity.
   */
  replay(folder: string, sceneId: string, approvalId: string, runId: string | null): Promise<void> {
    return this.d.queue(folder, async () => {
      if (this.live(folder, sceneId)) return
      // Checked again when it runs (S4, 12.4): a call queued before it (Reopen, Update continuity, Approve after
      // Reopen, Stop) may have reconciled or superseded the record. Only the same approval, still approved, with the
      // same runId and still an interrupted run is replayed; anything else is left alone.
      const disk = await this.d.store.readScene(folder, sceneId)
      const rec = disk.continuityDamaged ? null : disk.continuity
      const ix = disk.index
      if (!ix || ix.approving || ix.approved?.id !== approvalId || !rec || rec.approvalId !== approvalId) return
      // An interrupted run: a runId (the same one), and still running or holding planned items. A record without a
      // runId was ended (by a reconcile or a stop) and is never replayed.
      if (runId === null || rec.runId !== runId) return
      if (!(rec.status === 'running' || rec.items.some((i) => i.status === 'planned'))) return
      await runContinuity({
        folder,
        sceneId,
        approvalId,
        // The interrupted run's own runId: a crash during the replay leaves it, so the next read replays again.
        runId,
        novel: this.d.novel,
        store: this.d.store,
        announce: () => this.d.scenes.announce(folder, sceneId),
        stopped: () => false,
        warn: () => undefined,
        ask: null,
        countText: async (t) => Math.ceil(t.length / 3)
      })
    })
  }
}

/** The plan for Write it again when the plan file cannot be read: what the outline's beats text holds (planToBeats). */
function beatsOnlyPlan(beats: string, targetWords: number | null): GuidedScenePlan {
  const read = beatsToPlan(beats)
  return { ...read, beats: read.beats.length ? read.beats : [beats], pov: null, present: [], missingPov: null, missingPresent: [], targetWords: targetWords ?? 1500 }
}
