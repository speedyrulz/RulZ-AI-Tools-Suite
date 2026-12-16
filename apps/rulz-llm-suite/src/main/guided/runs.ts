// Guided writing's AI help as jobs in main (docs/guided-writing-design.md, section 6). The window and the phone start,
// watch and stop the same jobs. A job holds the model gate (`guided:<jobId>`) and keeps its project open in the Writing
// store (owner `job:<jobId>`) for its whole run, sends one request with thinking off (a JSON schema for every kind but
// `sample`) and ends with suggestions only: it never writes a file. Like AdventureRuns, everything it touches is
// injected, so tests run it with fakes and no model.
import { isAbsolute, resolve } from 'node:path'
import {
  canonRulesOf,
  GUIDED_CANON_TOO_LARGE_MESSAGE,
  GUIDED_OVERVIEW_ID,
  isGuidedTemplateId,
  type GuidedAssistKind,
  type GuidedAssistRequest,
  type GuidedExtraBlock,
  type GuidedJob,
  type GuidedJobStatus,
  type GuidedPlanJob,
  type GuidedSetup,
  type GuidedTemplateId,
  type GuidedValues
} from '@shared/guided'
import { buildAssistPrompt, emptyFieldsOf, packStoryContext, parseAssistReply, storyContextParts, takenNames } from '@shared/guidedPrompts'
import { fieldOf } from '@shared/guidedTemplates'
import { seedsFor, startGeneration, type GenBackend, type GenInput, type GenResult } from '@shared/novelRun'
import type { WireMessage } from '@shared/types'
import type { NovelProject } from '@shared/novel'
import type { ModelGateLike } from '../modelGate'
import type { WritingChat, WritingModels, WritingStore } from '../writing/runs'
import { loadSlotModel, pickSlot, type GuidedModelSlot } from './twoModels'
import { JobStopped, preparePlanJob, runPlanJob, type PlanCounters, type PlanCtx, type PlanGuidedStore, type PlanStart } from './planRuns'

export interface GuidedRunsDeps {
  /** The Writing store: the job holds the project open as `job:<id>` and reads the project from it. */
  store: Pick<WritingStore, 'hold' | 'release' | 'projectState'> & Partial<Pick<WritingStore, 'readFile'>>
  chat: WritingChat
  models: WritingModels
  /** One model job at a time on the whole computer (src/main/modelGate.ts); taken for a job from start to end. */
  gate: ModelGateLike
  /** Called with a copy of the job on every status change and, throttled, while text streams. Assist jobs only. */
  emit: (job: GuidedJob) => void
  /**
   * S2 planning jobs: the guided store (plan.json) and the event for plan jobs (guided:planJob). A plan job is never
   * sent to `emit`, so an S1 listener never receives one. Without `guided`, planning is refused.
   */
  guided?: PlanGuidedStore
  /** 0.61.0: every job notes the pair it runs with as the last pair used (lastModels.ts). */
  lastModels?: { note(pair: { planModelId: string | null; writingModelId: string | null }): void }
  emitPlan?: (job: GuidedPlanJob) => void
  /** Why something else holds the model right now, or null (asked before the gate, as Adventure does). */
  busyReason?: () => string | null
  /** Whether an owner ('phone:<clientId>') holds a project open; a phone may only stop or forget jobs of its projects. */
  holds?: (owner: string, folder: string) => boolean
  now?: () => number
  newId?: () => string
  /** Least gap between two streaming emits; default 250. */
  throttleMs?: number
  /** Finished jobs kept per project; default 20. */
  maxFinishedPerFolder?: number
}

const KINDS: readonly GuidedAssistKind[] = ['fill', 'options', 'interview', 'interviewFill', 'suggest', 'sample', 'describeStyle']
const SUGGEST_TEMPLATES: readonly GuidedTemplateId[] = ['character', 'place', 'group', 'item']
const RUNNING: GuidedJobStatus[] = ['queued', 'waiting', 'writing']
const DEFAULT_MAX_FINISHED = 20
/** Limits on what a client may send (the form is small; the pasted text is cut to ~3,000 words by the prompt builder). */
const MAX_VALUE = 20_000
const MAX_VALUES = 40
const MAX_EXTRA = 40
const MAX_QUESTIONS = 5
const MAX_ANSWER = 4_000
const MAX_PASTED = 100_000

const errorMessage = (e: unknown): string => {
  const msg = e instanceof Error ? e.message : String(e)
  return msg.replace(/^Error invoking remote method '[^']+':\s*(Error:\s*)?/, '')
}

const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

const Stopped = JobStopped

function cleanValues(raw: unknown, what: string): GuidedValues {
  if (raw === undefined || raw === null) return {}
  if (!isRecord(raw)) throw new Error(`${what} must be a list of fields.`)
  const entries = Object.entries(raw)
  if (entries.length > MAX_VALUES) throw new Error(`${what} has too many fields.`)
  const out: GuidedValues = {}
  for (const [k, v] of entries) {
    if (typeof v !== 'string') throw new Error(`${what}: the field "${k}" is not text.`)
    if (v.length > MAX_VALUE) throw new Error(`${what}: the field "${k}" is too long.`)
    out[k] = v
  }
  return out
}

function cleanStrings(raw: unknown, what: string, max: number, maxLen: number): string[] {
  if (!Array.isArray(raw)) throw new Error(`${what} must be a list.`)
  if (raw.length > max) throw new Error(`${what} has more than ${max} items.`)
  return raw.map((v) => {
    if (typeof v !== 'string') throw new Error(`${what} must be text.`)
    if (v.length > maxLen) throw new Error(`${what}: an item is too long.`)
    return v
  })
}

/**
 * Checks a request from a client (window or phone) before anything is taken: the kind and template go together, the
 * field of an Options request is on the form, the interview answers match the questions, sizes are sane, and Fill
 * and Interview have an empty field to work on. Returns a clean copy.
 */
export function checkAssistRequest(raw: unknown): GuidedAssistRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  if (typeof raw.folder !== 'string' || !isAbsolute(raw.folder)) throw new Error('The project folder must be a full path.')
  const kind = raw.kind as GuidedAssistKind
  if (!KINDS.includes(kind)) throw new Error('That AI help is not known.')
  if (!isGuidedTemplateId(raw.template)) throw new Error('That wizard is not known.')
  const template = raw.template
  if ((kind === 'sample' || kind === 'describeStyle') && template !== 'style') throw new Error('That AI help is only for the writing style.')
  if (kind === 'suggest' && !SUGGEST_TEMPLATES.includes(template)) throw new Error('Suggest is for characters, places, groups and important items.')
  const req: GuidedAssistRequest = {
    folder: raw.folder,
    kind,
    template,
    values: cleanValues(raw.values, 'The form'),
    before: cleanValues(raw.before, 'The saved form')
  }
  if (raw.name !== undefined && raw.name !== null) {
    if (typeof raw.name !== 'string' || raw.name.length > 500) throw new Error('The name must be text.')
    req.name = raw.name
  }
  if (raw.entryId !== undefined && raw.entryId !== null) {
    if (typeof raw.entryId !== 'string' || raw.entryId.length > 200) throw new Error('The entry id must be text.')
    req.entryId = raw.entryId
  }
  if (raw.extra !== undefined && raw.extra !== null) {
    if (!Array.isArray(raw.extra) || raw.extra.length > MAX_EXTRA) throw new Error('The other sections must be a short list.')
    req.extra = raw.extra.map((b): GuidedExtraBlock => {
      if (!isRecord(b) || typeof b.heading !== 'string' || typeof b.text !== 'string') throw new Error('The other sections must have a heading and text.')
      if (b.heading.length > 500 || b.text.length > MAX_VALUE) throw new Error('One of the other sections is too long.')
      return { heading: b.heading, text: b.text }
    })
  }
  if (kind === 'options') {
    if (typeof raw.fieldId !== 'string' || !fieldOf(template, raw.fieldId)) throw new Error('That field is not on this form.')
    req.fieldId = raw.fieldId
  }
  if (kind === 'interviewFill') {
    const questions = cleanStrings(raw.questions, 'The questions', MAX_QUESTIONS, MAX_ANSWER)
    const answers = cleanStrings(raw.answers, 'The answers', MAX_QUESTIONS, MAX_ANSWER)
    if (questions.length === 0) throw new Error('There are no questions to use.')
    if (questions.length !== answers.length) throw new Error('Every question needs its answer (it may be empty).')
    if (answers.every((a) => a.trim() === '')) throw new Error('Answer at least one question first.')
    req.questions = questions
    req.answers = answers
  }
  if (kind === 'describeStyle') {
    if (typeof raw.pasted !== 'string' || !raw.pasted.trim()) throw new Error('Paste some writing first.')
    if (raw.pasted.length > MAX_PASTED) throw new Error('The pasted text is too long. Paste about 3,000 words at most.')
    req.pasted = raw.pasted
  }
  if ((kind === 'fill' || kind === 'interview' || kind === 'interviewFill') && emptyFieldsOf(req).length === 0) {
    throw new Error('Every field already has text.')
  }
  return req
}

interface JobRec {
  job: GuidedJob | GuidedPlanJob
  /** A planning job (S2): its events go to emitPlan, never to emit. */
  plan: boolean
  stopRequested: boolean
  abort: (() => void) | null
  lastEmit: number
  timer: ReturnType<typeof setTimeout> | null
  /** Gives the model gate back; safe to call more than once. */
  release: () => void
}

export class GuidedRuns {
  private jobs = new Map<string, JobRec>()
  /** Jobs whose execute has not ended, dismissed or not: they keep the gate and the project. */
  private running = new Set<JobRec>()
  private readonly now: () => number
  private readonly newId: () => string
  private readonly throttleMs: number
  private readonly maxFinished: number

  constructor(private readonly deps: GuidedRunsDeps) {
    this.now = deps.now ?? Date.now
    this.newId = deps.newId ?? (() => globalThis.crypto.randomUUID())
    this.throttleMs = deps.throttleMs ?? 250
    this.maxFinished = deps.maxFinishedPerFolder ?? DEFAULT_MAX_FINISHED
  }

  // -------------------------------------------------------------------------------------------
  // The channels
  // -------------------------------------------------------------------------------------------

  /**
   * Starts an AI help job and returns it at once (status 'queued'); progress and the result come as events. Checked
   * first, then busyReason, then the gate (so two starts cannot both pass).
   */
  assist(raw: unknown): GuidedJob {
    const req = checkAssistRequest(raw)
    const why = this.deps.busyReason?.() ?? null
    if (why) throw new Error(`${why} Try again when it has finished.`)
    const jobId = this.newId()
    const got = this.deps.gate.take(`guided:${jobId}`)
    if (typeof got === 'string') throw new Error(`${got} Try again when it has finished.`)
    let started = false
    try {
      const rec: JobRec = {
        job: {
          id: jobId,
          folder: resolve(req.folder),
          kind: req.kind,
          template: req.template,
          fieldId: req.kind === 'options' ? (req.fieldId ?? null) : null,
          status: 'queued',
          text: '',
          result: null,
          error: null,
          warnings: [],
          startedAt: this.now(),
          endedAt: null
        },
        plan: false,
        stopRequested: false,
        abort: null,
        lastEmit: 0,
        timer: null,
        release: got
      }
      this.trim(rec.job.folder)
      this.jobs.set(jobId, rec)
      this.running.add(rec)
      started = true
      this.send(rec)
      void this.execute(rec, req).catch((e) => this.fail(rec, errorMessage(e)))
      return this.snapshot(rec) as GuidedJob
    } finally {
      if (!started) got()
    }
  }

  /** The AI help jobs of a project, oldest first (planning jobs are in planList). */
  list(folder: unknown): GuidedJob[] {
    if (typeof folder !== 'string' || !folder) throw new Error('The project folder is missing.')
    const key = keyOf(folder)
    return [...this.jobs.values()].filter((r) => !r.plan && keyOf(r.job.folder) === key).map((r) => this.snapshot(r) as GuidedJob)
  }

  /** The planning jobs of a project, oldest first. */
  planList(folder: unknown): GuidedPlanJob[] {
    if (typeof folder !== 'string' || !folder) throw new Error('The project folder is missing.')
    const key = keyOf(folder)
    return [...this.jobs.values()].filter((r) => r.plan && keyOf(r.job.folder) === key).map((r) => this.snapshot(r) as GuidedPlanJob)
  }

  /**
   * Starts a planning job (S2) and returns it at once (status 'queued'). The request and the project are checked first
   * (a guided story, a readable plan.json, the chapter), then busyReason, then the gate.
   */
  async planJob(raw: unknown): Promise<GuidedPlanJob> {
    const guided = this.deps.guided
    if (!guided) throw new Error('Planning is not available.')
    const start = await preparePlanJob(this.deps.store, guided, raw)
    const why = this.deps.busyReason?.() ?? null
    if (why) throw new Error(`${why} Try again when it has finished.`)
    const jobId = this.newId()
    const got = this.deps.gate.take(`guided:${jobId}`)
    if (typeof got === 'string') throw new Error(`${got} Try again when it has finished.`)
    let started = false
    try {
      const job: GuidedPlanJob = {
        id: jobId,
        folder: resolve(start.req.folder),
        kind: start.req.kind,
        chapterId: start.chapterId,
        status: 'queued',
        text: '',
        progress: start.req.kind === 'planAll' ? { done: 0, of: start.targets.length, chapterId: start.targets[0] ?? null } : null,
        proposalIds: [],
        failed: [],
        error: null,
        warnings: [],
        startedAt: this.now(),
        endedAt: null
      }
      const rec: JobRec = { job, plan: true, stopRequested: false, abort: null, lastEmit: 0, timer: null, release: got }
      this.trim(job.folder)
      this.jobs.set(jobId, rec)
      this.running.add(rec)
      started = true
      this.send(rec)
      void this.executePlan(rec, start, guided).catch((e) => this.fail(rec, errorMessage(e)))
      return this.snapshot(rec) as GuidedPlanJob
    } finally {
      if (!started) got()
    }
  }

  /** `owner`: a phone ('phone:<id>') may stop only jobs of projects it holds open; undefined = the window. */
  abort(jobId: unknown, owner?: string): void {
    const rec = this.owned(jobId, owner)
    if (!rec || !RUNNING.includes(rec.job.status)) return
    rec.stopRequested = true
    rec.abort?.()
  }

  /** Forgets a job. A running one is stopped first (it keeps the model and the project until it has ended). */
  dismiss(jobId: unknown, owner?: string): void {
    const rec = this.owned(jobId, owner)
    if (!rec) return
    if (RUNNING.includes(rec.job.status)) {
      rec.stopRequested = true
      rec.abort?.()
    }
    if (rec.timer) clearTimeout(rec.timer)
    rec.timer = null
    this.jobs.delete(rec.job.id)
  }

  /** A job is running (tests, diagnostics). */
  hasRunning(): boolean {
    return this.running.size > 0
  }

  private owned(jobId: unknown, owner: string | undefined): JobRec | null {
    if (typeof jobId !== 'string' || !jobId) throw new Error('The job id is missing.')
    const rec = this.jobs.get(jobId)
    if (!rec) return null
    if (owner !== undefined && this.deps.holds?.(owner, rec.job.folder) !== true) throw new Error('That project is not open on this phone.')
    return rec
  }

  // -------------------------------------------------------------------------------------------
  // Bookkeeping and events (as AdventureRuns)
  // -------------------------------------------------------------------------------------------

  private snapshot(rec: JobRec): GuidedJob | GuidedPlanJob {
    if (rec.plan) {
      const j = rec.job as GuidedPlanJob
      return { ...j, warnings: [...j.warnings], proposalIds: [...j.proposalIds], failed: j.failed.map((f) => ({ ...f })), progress: j.progress ? { ...j.progress } : null }
    }
    const j = rec.job as GuidedJob
    return { ...j, warnings: [...j.warnings], result: j.result ? structuredClone(j.result) : null }
  }

  private trim(folder: string): void {
    const key = keyOf(folder)
    const finished = [...this.jobs.values()].filter((r) => keyOf(r.job.folder) === key && !RUNNING.includes(r.job.status))
    for (let i = 0; i < finished.length - this.maxFinished + 1; i++) {
      const r = finished[i]
      if (r.timer) clearTimeout(r.timer)
      this.jobs.delete(r.job.id)
    }
  }

  private send(rec: JobRec): void {
    if (rec.timer) clearTimeout(rec.timer)
    rec.timer = null
    rec.lastEmit = this.now()
    try {
      if (rec.plan) this.deps.emitPlan?.(this.snapshot(rec) as GuidedPlanJob)
      else this.deps.emit(this.snapshot(rec) as GuidedJob)
    } catch (e) {
      console.warn('Guided: a job event listener failed:', e)
    }
  }

  private touch(rec: JobRec, immediate = false): void {
    if (!this.jobs.has(rec.job.id)) return
    const wait = this.throttleMs - (this.now() - rec.lastEmit)
    if (immediate || wait <= 0) return this.send(rec)
    if (rec.timer) return
    rec.timer = setTimeout(() => {
      rec.timer = null
      if (this.jobs.has(rec.job.id)) this.send(rec)
    }, wait)
    rec.timer.unref?.()
  }

  private setStatus(rec: JobRec, status: GuidedJobStatus, over: Partial<GuidedJob> & Partial<GuidedPlanJob> = {}): void {
    Object.assign(rec.job, over, { status })
    this.touch(rec, true)
  }

  /** Ends the job. The reply text is kept (after a reply that did not parse it is the raw reply the screen shows). */
  private finish(rec: JobRec, status: 'done' | 'stopped' | 'error', over: Partial<GuidedJob> & Partial<GuidedPlanJob> = {}): void {
    if (!RUNNING.includes(rec.job.status)) return
    rec.abort = null
    // Back before the last event goes out, so a client that starts the next job on seeing it is not refused.
    rec.release()
    this.setStatus(rec, status, { endedAt: this.now(), ...over })
  }

  private fail(rec: JobRec, error: string, over: Partial<GuidedJob> & Partial<GuidedPlanJob> = {}): void {
    if (!RUNNING.includes(rec.job.status)) return
    if (rec.stopRequested) return this.finish(rec, 'stopped')
    this.finish(rec, 'error', { error, ...over })
  }

  private checkStop(rec: JobRec): void {
    if (rec.stopRequested) throw new Stopped()
  }

  private warn(rec: JobRec, text: string): void {
    if (!rec.job.warnings.includes(text)) rec.job.warnings.push(text)
  }

  // -------------------------------------------------------------------------------------------
  // One job
  // -------------------------------------------------------------------------------------------

  private async execute(rec: JobRec, req: GuidedAssistRequest): Promise<void> {
    const holder = `job:${rec.job.id}`
    let held = false
    try {
      // The job keeps its project open for its whole run, so closing the project (or a phone leaving) waits for it.
      try {
        await this.deps.store.hold(req.folder, holder)
        held = true
      } catch (e) {
        throw new Error(`The project could not be opened: ${errorMessage(e)}`)
      }
      await this.run(rec, req)
    } catch (e) {
      if (e instanceof Stopped || rec.stopRequested) this.finish(rec, 'stopped')
      else this.fail(rec, errorMessage(e))
    } finally {
      if (held) await this.deps.store.release(req.folder, holder).catch(() => undefined)
      rec.release()
      this.running.delete(rec)
    }
  }

  private async executePlan(rec: JobRec, start: PlanStart, guided: PlanGuidedStore): Promise<void> {
    const holder = `job:${rec.job.id}`
    const folder = start.req.folder
    let held = false
    try {
      try {
        await this.deps.store.hold(folder, holder)
        held = true
      } catch (e) {
        throw new Error(`The project could not be opened: ${errorMessage(e)}`)
      }
      const ctx: PlanCtx = {
        job: rec.job as GuidedPlanJob,
        store: this.deps.store,
        guided,
        now: this.now,
        stopped: () => rec.stopRequested || !this.jobs.has(rec.job.id),
        checkStop: () => {
          if (rec.stopRequested || !this.jobs.has(rec.job.id)) throw new Stopped()
        },
        warn: (text) => this.warn(rec, text),
        touch: () => this.touch(rec, true),
        model: (project) => this.loadModel(rec, project),
        counters: (modelId) => this.counters(modelId).counters,
        generate: (input) => this.generate(rec, input)
      }
      const out = await runPlanJob(ctx, start)
      if (out.status === 'error') return this.fail(rec, out.error, { text: out.text })
      this.finish(rec, 'done')
    } catch (e) {
      if (e instanceof Stopped || rec.stopRequested) this.finish(rec, 'stopped')
      else this.fail(rec, errorMessage(e))
    } finally {
      if (held) await this.deps.store.release(folder, holder).catch(() => undefined)
      rec.release()
      this.running.delete(rec)
    }
  }

  /** The story's setup (null without a guided store or story; never throws). */
  private async setupOf(folder: string): Promise<GuidedSetup | null> {
    const guided = this.deps.guided
    if (!guided) return null
    try {
      return (await guided.read(resolve(folder))).story?.setup ?? null
    } catch {
      return null
    }
  }

  /**
   * The model of a job's slot (0.61.0, twoModels.ts): the ready instance, or loaded as phone Writing jobs do. Bible
   * wizards and plan jobs use the story's Planning model (the project's model when the story has one model); only the
   * style wizard's writing sample, which is prose in the story's voice, uses the Writing model.
   * `ownAdapters`: the model is not the project's (Planning model of a two-model story), so the project's adapters are not sent.
   */
  private async loadModel(rec: JobRec, project: NovelProject, slot: GuidedModelSlot = 'planning'): Promise<{ modelId: string; contextLength: number; ownAdapters?: true }> {
    const pick = pickSlot(slot, await this.setupOf(rec.job.folder), project)
    this.checkStop(rec)
    const inst = await loadSlotModel(this.deps.models, pick, {
      warn: (text) => this.warn(rec, text),
      checkStop: () => this.checkStop(rec),
      none: () => new Error("No model is loaded. Load one in LLM Suite, or choose the project's model."),
      loadFailed: (reason) => new Error(`${pick.two ? (slot === 'writing' ? "The story's writing model" : "The story's planning model") : "The project's model"} could not be loaded: ${reason} Load it in LLM Suite first.`)
    })
    this.checkStop(rec)
    // Noted only now: the model was obtained and the job was not stopped.
    this.deps.lastModels?.note(pick.pair)
    return { modelId: inst.modelId, contextLength: inst.contextLength ?? 8192, ...(pick.ownAdapters ? { ownAdapters: true as const } : {}) }
  }

  /** Token counters for a model; when the model cannot count, a rough estimate (and `estimated()` turns true). */
  private counters(modelId: string): { counters: PlanCounters; estimated: () => boolean } {
    const { chat } = this.deps
    let estimated = false
    const estimate = (text: string): number => {
      estimated = true
      return Math.ceil(text.length / 3)
    }
    return {
      estimated: () => estimated,
      counters: {
        countText: async (text) => {
          const n = await chat.countText(modelId, text).catch(() => null)
          return typeof n === 'number' ? n : estimate(text)
        },
        countPrompt: async (system, user) => {
          const messages: WireMessage[] = [
            { role: 'system', content: system },
            { role: 'user', content: user }
          ] as WireMessage[]
          const n = await chat.countTokens(modelId, messages).catch(() => null)
          return typeof n === 'number' ? n : estimate(system + user) + 16
        }
      }
    }
  }

  private backend(): GenBackend {
    const { chat } = this.deps
    return {
      start: (r) => chat.start(r),
      abort: (id) => chat.abort(id),
      subscribe: (id, handler) => chat.subscribe(id, handler),
      newId: this.newId
    }
  }

  private async generate(rec: JobRec, input: Omit<GenInput, 'onDelta' | 'onProgress'>): Promise<GenResult> {
    this.checkStop(rec)
    this.setStatus(rec, 'waiting', { text: '' })
    const gen = startGeneration(
      {
        ...input,
        onDelta: (text) => {
          rec.job.text = text
          if (rec.job.status !== 'writing') this.setStatus(rec, 'writing')
          else this.touch(rec)
        }
      },
      this.backend()
    )
    rec.abort = gen.abort
    // A stop that came in while the request was being set up.
    if (rec.stopRequested) gen.abort()
    try {
      return await gen.done
    } finally {
      rec.abort = null
    }
  }

  /** 0.59.0 (14): the story's canon rules ([] without a guided store, a story or valid rules; never throws). */
  private async canonRules(folder: string): Promise<string[]> {
    const guided = this.deps.guided
    if (!guided) return []
    try {
      const g = await guided.read(resolve(folder))
      return canonRulesOf(g.story?.setup)
    } catch {
      return []
    }
  }

  private async run(rec: JobRec, req: GuidedAssistRequest): Promise<void> {
    const { store } = this.deps
    const st = await store.projectState(req.folder)
    this.checkStop(rec)
    if (st.blocked) throw new Error(`The project is read-only: ${st.blocked}`)

    // ---- the model: the project's, loaded if needed (as phone Writing jobs)
    const project = st.project
    // The writing sample is prose in the story's voice: the Writing model. Every other kind is planning help.
    const { modelId, contextLength, ownAdapters } = await this.loadModel(rec, project, req.kind === 'sample' ? 'writing' : 'planning')

    // ---- the prompt without story notes, to see how much room the notes have
    const counting = this.counters(modelId)
    const { countText, countPrompt } = counting.counters
    const taken = takenNames(st.bible.filter((e) => e.id !== req.entryId))
    // 0.59.0 (14): the canon rules, fixed text in every kind but Describe my style.
    const canon = req.kind === 'describeStyle' ? [] : await this.canonRules(req.folder)
    const tooLarge = canon.length > 0 ? GUIDED_CANON_TOO_LARGE_MESSAGE : null
    const bare = buildAssistPrompt({ req, context: '', taken, canon })
    const margin = Math.max(256, Math.ceil(contextLength * 0.03))
    const room = contextLength - bare.maxTokens - margin - (await countPrompt(bare.system, bare.user))
    this.checkStop(rec)
    if (room <= 0) throw new Error(tooLarge ?? 'The form does not fit in the context with room for the reply. Load a model with a longer context, or shorten the form.')

    // ---- story notes: the overview, the style and the other entries, shortened to fit
    let context = ''
    if (req.kind !== 'describeStyle') {
      const overview = req.template === 'overview' ? null : st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID)
      const parts = storyContextParts({
        overview,
        // The form being edited is in the prompt already.
        style: req.template === 'style' ? '' : st.style.text,
        povTense: req.template === 'style' || req.template === 'overview' ? '' : project.povTense,
        entries: st.bible,
        excludeId: req.template === 'overview' ? GUIDED_OVERVIEW_ID : (req.entryId ?? null)
      })
      const packed = await packStoryContext(parts, countText, room)
      this.checkStop(rec)
      if (!packed.fits) throw new Error(tooLarge ?? 'The story overview and writing style alone do not fit in the context. Load a model with a longer context, or shorten them.')
      if (packed.dropped.length > 0) this.warn(rec, `${packed.dropped.length} story ${packed.dropped.length === 1 ? 'entry was' : 'entries were'} left out to fit the context.`)
      else if (packed.shortened.length > 0) this.warn(rec, 'Some story entries were shortened to fit the context.')
      context = packed.text
    }
    if (counting.estimated()) this.warn(rec, 'The model could not count tokens, so sizes are estimates.')
    const prompt = buildAssistPrompt({ req, context, taken, canon })

    // ---- the request: thinking off; a schema for every kind but the sample, so nothing may bend or cut the JSON
    const base = project.sampling
    const sampling = prompt.schema ? { ...base, stop: [], avoidWords: [], dryMultiplier: 0, xtcProbability: 0 } : base
    const res = await this.generate(rec, {
      modelId,
      messages: [
        { role: 'system', content: prompt.system },
        { role: 'user', content: prompt.user }
      ] as GenInput['messages'],
      sampling,
      adapters: ownAdapters ? null : project.adapters,
      resumeKey: `writing:${project.id}`,
      action: 'interview',
      prose: true,
      seed: seedsFor(base.seed, 1)[0],
      maxTokens: prompt.maxTokens,
      ...(prompt.schema ? { schema: prompt.schema } : {})
    })
    if (res.stopped || rec.stopRequested) return this.finish(rec, 'stopped', { text: res.text })
    if (res.error) throw new Error(res.error)
    if (res.stopReason === 'length') {
      if (prompt.schema) {
        return this.fail(rec, `The reply was cut off at its limit (${prompt.maxTokens} tokens), so it could not be read. Try again.`, { text: res.text })
      }
      this.warn(rec, 'The sample was cut off at the reply limit.')
    }
    const parsed = parseAssistReply(req.kind, res.text, {
      template: req.template,
      current: req.values,
      before: req.before,
      taken,
      fieldId: req.fieldId
    })
    if (!parsed.ok) return this.fail(rec, parsed.error, { text: parsed.raw })
    for (const w of parsed.warnings) this.warn(rec, w)
    this.finish(rec, 'done', { text: res.text, result: parsed.result })
  }
}
