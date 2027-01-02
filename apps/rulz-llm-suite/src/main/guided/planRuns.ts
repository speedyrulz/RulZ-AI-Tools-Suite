// Guided writing S2: the planning jobs (docs/guided-writing-design.md, section 10.3). GuidedRuns (runs.ts) owns the
// bookkeeping (gate, project hold, events, Stop); this file checks a request, builds each request's prompt, reads the
// reply and stores the result in plan.json. A planning job writes only to plan.json, never to the outline or the bible.
// No Electron imports: tests run it with fakes and no model.
import { isAbsolute, resolve } from 'node:path'
import {
  canonRulesOf,
  GUIDED_ACT_LIMITS,
  GUIDED_CANON_TOO_LARGE_MESSAGE,
  GUIDED_CHAPTER_GONE_MESSAGE,
  GUIDED_OVERVIEW_ID,
  GUIDED_PLAN_LIMITS,
  GUIDED_SCENE_BOTH_MESSAGE,
  GUIDED_SCENE_RANGE_MESSAGE,
  isSceneRange,
  sceneRangeOf,
  type GuidedActGuide,
  type GuidedActProposal,
  type GuidedChaptersProposal,
  type GuidedCheckFinding,
  type GuidedDocRef,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedPlanJobKind,
  type GuidedPlannedChapter,
  type GuidedPlannedScene,
  type GuidedProposedAct,
  type GuidedRedoProposal,
  type GuidedSceneRange,
  type GuidedScenesProposal,
  type GuidedStory,
  type GuidedStoryCheck
} from '@shared/guided'
import {
  actCounts,
  actGuideOf,
  actIndexOf,
  actKey,
  actsCanonHash,
  authorPlanCheck,
  chapterKey,
  chapterPlanState,
  chapterSceneRange,
  hasPendingScenes,
  isApplied,
  newActId,
  newProposalId,
  removeProposals,
  replaceBasisOf,
  storySize
} from '@shared/guidedPlan'
import {
  actPositionLine,
  chapterGuideText,
  earlierListParts,
  looksLikeRefusal,
  parseActsReply,
  parseStoryCheck,
  PLAN_REFUSAL_MESSAGE,
  planActsPrompt,
  planChaptersPrompt,
  planScenesPrompt,
  redoChapterPrompt,
  resolveCheckTarget,
  storyCheckPrompt,
  storySoFarPart,
  type ActChapterPlan,
  type PlanPrompt
} from '@shared/guidedPlanPrompts'
import { canonBlock, cutText, packStoryContext, storyContextParts, type ContextPart } from '@shared/guidedPrompts'
import { bodyToForm, templateOfFileText } from '@shared/guidedTemplates'
import type { BibleEntry, NovelChapter, NovelProject, NovelProjectState } from '@shared/novel'
import { findChapter, isBlankChapter, isBlankScene, newId } from '@shared/novelOutline'
import { parseOutlineChapters, parseOutlineScenes, resolveEntryRef } from '@shared/novelPrompts'
import { collectSummaries, entryIdList, scenePath, seedsFor, type GenInput, type GenResult } from '@shared/novelRun'
import type { WritingStore } from '../writing/runs'
import { bibleFileTexts, guidedWorkOf, NOT_GUIDED_MESSAGE, type GuidedStore } from './store'

/**
 * S3 (docs/guided-writing-design.md 11.1): the scenes with guided work, read from disk (no queue). `drafted` locks a
 * chapter as written text does; `started` keeps a scene out of the blank and replace sets.
 */
function workOf(folder: string, st: Pick<NovelProjectState, 'outline'>): Promise<{ started: Set<string>; drafted: Set<string> }> {
  return guidedWorkOf(folder, st.outline.chapters.flatMap((c) => c.scenes.map((x) => x.id)))
}

/** Thrown when the user stopped (or dismissed) the job. */
export class JobStopped extends Error {}

export type PlanJobRequest =
  | { kind: 'planChapters'; folder: string; count: number | null; note: string }
  | { kind: 'redoChapter'; folder: string; chapterId: string; note: string }
  /** 0.58.0 (13): `range` and `count` are never both set (refused); both null = the chapter's range or the story's. */
  | { kind: 'planScenes'; folder: string; chapterId: string; count: number | null; range: GuidedSceneRange | null; note: string }
  | { kind: 'planAll'; folder: string; note: string }
  | { kind: 'storyCheck'; folder: string }
  /** 0.59.0 (14): Suggest acts. */
  | { kind: 'planActs'; folder: string; note: string }

/** The GuidedStore methods a planning job uses. */
export type PlanGuidedStore = Pick<GuidedStore, 'read' | 'readPlan' | 'updatePlan'>

/** The Writing store slice: readFile is optional (without it, Chapters up front plans without the story so far). */
export type PlanNovelStore = Pick<WritingStore, 'projectState'> & Partial<Pick<WritingStore, 'readFile'>>

export interface PlanCounters {
  countText: (text: string) => Promise<number>
  countPrompt: (system: string, user: string) => Promise<number>
}

/** What runs.ts gives a planning job. */
export interface PlanCtx {
  job: GuidedPlanJob
  store: PlanNovelStore
  guided: PlanGuidedStore
  now: () => number
  /** Stop was pressed or the job was dismissed. */
  stopped: () => boolean
  /** Throws JobStopped when stopped. */
  checkStop: () => void
  warn: (text: string) => void
  /** Sends the job now (progress, proposalIds, failed changed). */
  touch: () => void
  /** The project's model, loaded if needed. */
  model: (project: NovelProject) => Promise<{ modelId: string; contextLength: number; ownAdapters?: true }>
  counters: (modelId: string) => PlanCounters
  /** One request (streams into job.text). */
  generate: (input: Omit<GenInput, 'onDelta' | 'onProgress'>) => Promise<GenResult>
}

const KINDS: readonly GuidedPlanJobKind[] = ['planChapters', 'redoChapter', 'planScenes', 'planAll', 'storyCheck', 'planActs']
const L = GUIDED_PLAN_LIMITS
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

function countArg(raw: unknown, max: number, what: string): number | null {
  if (raw === undefined || raw === null) return null
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw < 1 || raw > max) throw new Error(`${what} must be a whole number from 1 to ${max}.`)
  return raw
}

function noteArg(raw: unknown): string {
  if (raw === undefined || raw === null) return ''
  if (typeof raw !== 'string') throw new Error('The note must be text.')
  if (raw.length > L.note) throw new Error(`The note is longer than ${L.note.toLocaleString('en-US')} characters.`)
  return raw
}

function chapterArg(raw: unknown): string {
  if (typeof raw !== 'string' || !raw || raw.length > 200) throw new Error('The chapter is missing.')
  return raw
}

/** Checks a request from a client (window or phone). `count` null = the story size's default (filled in later). */
export function checkPlanJobRequest(raw: unknown): PlanJobRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  if (typeof raw.folder !== 'string' || !isAbsolute(raw.folder)) throw new Error('The project folder must be a full path.')
  const folder = raw.folder
  const kind = raw.kind as GuidedPlanJobKind
  if (!KINDS.includes(kind)) throw new Error('That planning step is not known.')
  switch (kind) {
    case 'planChapters':
      return { kind, folder, count: countArg(raw.count, L.chapters, 'The number of chapters'), note: noteArg(raw.note) }
    case 'redoChapter': {
      const note = noteArg(raw.note)
      if (!note.trim()) throw new Error('Say what to change in a note first.')
      return { kind, folder, chapterId: chapterArg(raw.chapterId), note }
    }
    case 'planScenes': {
      // 0.58.0 (13): a range for this run, or the old exact count; not both.
      if (raw.range !== undefined && raw.range !== null && raw.count !== undefined && raw.count !== null) throw new Error(GUIDED_SCENE_BOTH_MESSAGE)
      const chapterId = chapterArg(raw.chapterId)
      const count = countArg(raw.count, L.scenes, 'The number of scenes')
      if (raw.range !== undefined && raw.range !== null && !isSceneRange(raw.range)) throw new Error(GUIDED_SCENE_RANGE_MESSAGE)
      const range = isSceneRange(raw.range) ? sceneRangeOf(raw.range) : null
      return { kind, folder, chapterId, count, range, note: noteArg(raw.note) }
    }
    case 'planAll':
      return { kind, folder, note: noteArg(raw.note) }
    case 'storyCheck':
      return { kind, folder }
    case 'planActs':
      return { kind, folder, note: noteArg(raw.note) }
  }
}

const sceneWords = (words: Record<string, number>, s: { file: string }): number => words[`manuscript/${s.file}`] ?? 0

/** The chapters Plan all remaining plans, in outline order: not blank, nothing written, not planned, no list waiting. */
export function planAllTargets(st: Pick<NovelProjectState, 'outline' | 'words'>, plan: GuidedPlanFile, drafted?: ReadonlySet<string>): string[] {
  return st.outline.chapters.filter((c) => chapterPlanState(c, st.words, drafted) === 'unplanned' && !hasPendingScenes(plan, c.id)).map((c) => c.id)
}

const writtenSentence = (n: number, what: string): string => `Chapter ${n} already has written scenes; ${what} in the Editor.`

export interface PlanStart {
  req: PlanJobRequest
  story: GuidedStory
  /** planChapters: the count to use. planScenes: the range's min (kept for callers that read one number). */
  count: number
  /** planAll: the chapters to plan. */
  targets: string[]
  chapterId: string | null
  /**
   * 0.58.0 (13): the scene range of each chapter to plan (planScenes: its chapter; planAll: every target), read when
   * the job starts: the request's range, else its count n as n-n, else the chapter's own range, else the story's.
   */
  ranges: Record<string, GuidedSceneRange>
  /** 0.59.0 (14): a warning for the job's start (an author-split guide that overrides the request's count). */
  notice?: string
}

/**
 * 0.59.0 (14): what Plan chapters plans. No guide: `asked` (the request's count) or the story size, as before. Split
 * 'model': the same count, divided by the model. Split 'author': each act's remaining chapters (authorPlanCheck; a
 * refusal throws its sentence), and a notice when the request asked for another number.
 */
function chapterPlanOf(
  guide: GuidedActGuide | null,
  st: Pick<NovelProjectState, 'outline' | 'words'>,
  started: ReadonlySet<string>,
  storyChapters: number,
  asked: number | null
): { count: number; acts: ActChapterPlan | null; notice: string | null } {
  if (!guide) return { count: asked ?? storyChapters, acts: null, notice: null }
  const { have } = actCounts(guide, st.outline, st.words, started)
  if (guide.split === 'model') return { count: asked ?? storyChapters, acts: { guide, have, remaining: null }, notice: null }
  const check = authorPlanCheck(guide, st.outline, st.words, storyChapters, started)
  if (!check.ok) throw new Error(check.message)
  const notice =
    asked !== null && asked !== check.total ? `The act guide's counts leave ${check.total} new ${check.total === 1 ? 'chapter' : 'chapters'} to plan, so the number ${asked} was not used.` : null
  return { count: check.total, acts: { guide, have, remaining: check.remaining }, notice }
}

/**
 * The checks before the gate is taken: the project is writable and a guided story, plan.json is readable, the
 * chapter exists and has nothing written, Plan all remaining is for Everything up front and has work to do.
 * 0.59.0 (14): Plan chapters with an author-split act guide is refused while the counts do not fit (authorPlanCheck).
 */
export async function preparePlanJob(store: PlanNovelStore, guided: PlanGuidedStore, raw: unknown): Promise<PlanStart> {
  const req = checkPlanJobRequest(raw)
  const st = await store.projectState(req.folder)
  if (st.blocked) throw new Error(`The project is read-only: ${st.blocked}`)
  const g = await guided.read(st.folder)
  if (g.damaged) throw new Error(`${g.damaged} Planning is not possible until it is fixed.`)
  if (!g.story) throw new Error(NOT_GUIDED_MESSAGE)
  const p = await guided.readPlan(st.folder)
  if (!p.plan) throw new Error(`${p.damaged} Planning is not possible until it is fixed.`)
  const size = storySize(g.story.setup)
  const out: PlanStart = { req, story: g.story, count: 0, targets: [], chapterId: null, ranges: {} }
  const work = await workOf(st.folder, st)
  if (req.kind === 'redoChapter' || req.kind === 'planScenes') {
    const found = findChapter(st.outline, req.chapterId)
    if (!found) throw new Error(GUIDED_CHAPTER_GONE_MESSAGE)
    if (chapterPlanState(found.chapter, st.words, work.drafted) === 'written') {
      throw new Error(writtenSentence(found.chapterIndex + 1, req.kind === 'planScenes' ? 'plan the rest' : 'change it'))
    }
    out.chapterId = req.chapterId
  }
  // 0.58.0 (13): what a chapter uses when the request names nothing: its own range, else the story's.
  const plan = p.plan
  const setup = g.story.setup
  const rangeOf = (chapterId: string): GuidedSceneRange => chapterSceneRange(plan, setup, chapterId).range
  if (req.kind === 'planChapters') {
    const c = chapterPlanOf(actGuideOf(plan), st, work.started, size.chapters, req.count)
    out.count = c.count
    if (c.notice) out.notice = c.notice
  }
  if (req.kind === 'planScenes') {
    const range = req.range ?? (req.count !== null ? { min: req.count, max: req.count } : rangeOf(req.chapterId))
    out.ranges[req.chapterId] = range
    out.count = range.min
  }
  if (req.kind === 'planAll') {
    if (g.story.setup.planning !== 'full') throw new Error('Plan all remaining is for stories planned with everything up front.')
    out.count = size.scenesPerChapter
    out.targets = planAllTargets(st, p.plan, work.drafted)
    if (out.targets.length === 0) throw new Error('Every chapter already has a scene list, is written, or has a list waiting for approval.')
    for (const id of out.targets) out.ranges[id] = rangeOf(id)
  }
  return out
}

// ---------------------------------------------------------------------------------------------
// One request
// ---------------------------------------------------------------------------------------------

interface Session {
  modelId: string
  contextLength: number
  counters: PlanCounters
  project: NovelProject
  /** 0.61.0: the model is a separate Planning model; the project's adapter strengths are not sent to it. */
  ownAdapters?: true
  /** Text the context could not hold, as warnings (once each). */
}

type Asked = { ok: true; text: string } | { ok: false; error: string; raw: string }

/** The story context parts: the overview (protected) and every other entry; style and pov go in through systemText. */
function storyParts(st: NovelProjectState): ContextPart[] {
  return storyContextParts({ overview: st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID), style: '', povTense: '', entries: st.bible })
}

/**
 * Sends one request: the room check on the prompt without context, the packer, then the request with thinking off and
 * a schema. A reply cut at its limit or an error is a failure with the raw text; Stop throws JobStopped.
 * 0.59.0 (14): `canon` = the prompt has canon rules (fixed text, in the bare prompt): when it does not fit, or the
 * story overview no longer fits beside it, the refusal is GUIDED_CANON_TOO_LARGE_MESSAGE.
 */
async function ask(ctx: PlanCtx, s: Session, build: (context: string) => PlanPrompt, parts: ContextPart[], canon = false): Promise<Asked> {
  const bare = build('')
  const margin = Math.max(256, Math.ceil(s.contextLength * 0.03))
  const room = s.contextLength - bare.maxTokens - margin - (await s.counters.countPrompt(bare.system, bare.user))
  ctx.checkStop()
  if (room <= 0) return { ok: false, error: canon ? GUIDED_CANON_TOO_LARGE_MESSAGE : 'The plan does not fit in the context with room for the reply. Load a model with a longer context.', raw: '' }
  const packed = await packStoryContext(parts, s.counters.countText, room)
  ctx.checkStop()
  if (!packed.fits) return { ok: false, error: canon ? GUIDED_CANON_TOO_LARGE_MESSAGE : 'The story overview alone does not fit in the context. Load a model with a longer context, or shorten it.', raw: '' }
  if (packed.dropped.length > 0) ctx.warn(`${packed.dropped.length} ${packed.dropped.length === 1 ? 'part of the story context was' : 'parts of the story context were'} left out to fit the context.`)
  else if (packed.shortened.length > 0) ctx.warn('Some story entries were shortened to fit the context.')
  const prompt = build(packed.text)
  const base = s.project.sampling
  const res = await ctx.generate({
    modelId: s.modelId,
    messages: [
      { role: 'system', content: prompt.system },
      { role: 'user', content: prompt.user }
    ] as GenInput['messages'],
    // Schema sampling as in S1: nothing may bend or cut the JSON.
    sampling: { ...base, stop: [], avoidWords: [], dryMultiplier: 0, xtcProbability: 0 },
    // 0.61.0: a Planning model that is not the project's loaded its own adapters; the project's strengths are for the Writing model.
    adapters: s.ownAdapters ? null : s.project.adapters,
    resumeKey: `writing:${s.project.id}`,
    action: 'interview',
    prose: true,
    seed: seedsFor(base.seed, 1)[0],
    maxTokens: prompt.maxTokens,
    schema: prompt.schema
  })
  if (res.stopped || ctx.stopped()) throw new JobStopped()
  if (res.error) return { ok: false, error: res.error, raw: res.text }
  if (res.stopReason === 'length') return { ok: false, error: `The reply was cut off at its limit (${prompt.maxTokens} tokens), so it could not be read. Try again.`, raw: res.text }
  return { ok: true, text: res.text }
}

/** A reply that did not parse: a refusal gets its own sentence. */
const unreadable = (raw: string, error: string): { ok: false; error: string; raw: string } => ({ ok: false, error: looksLikeRefusal(raw) ? PLAN_REFUSAL_MESSAGE : error, raw })

function cut(text: string, max: number, what: string, warn: (t: string) => void): string {
  const t = text.trim()
  if (t.length <= max) return t
  warn(`${what} was longer than ${max.toLocaleString('en-US')} characters and was cut.`)
  return cutText(t, max)
}

const base = (ctx: PlanCtx, s: Session, note: string, warnings: string[] = ctx.job.warnings) => ({
  id: newProposalId(),
  jobId: ctx.job.id,
  at: new Date(ctx.now()).toISOString(),
  modelId: s.modelId,
  note,
  warnings: [...warnings]
})

async function session(ctx: PlanCtx, folder: string): Promise<{ st: NovelProjectState; s: Session }> {
  const st = await ctx.store.projectState(folder)
  ctx.checkStop()
  if (st.blocked) throw new Error(`The project is read-only: ${st.blocked}`)
  const m = await ctx.model(st.project)
  ctx.checkStop()
  return { st, s: { modelId: m.modelId, contextLength: m.contextLength, counters: ctx.counters(m.modelId), project: st.project, ...(m.ownAdapters ? { ownAdapters: true as const } : {}) } }
}

/** Stores a proposal or check: refused once the job was stopped (nothing is stored then). */
async function store<T>(ctx: PlanCtx, folder: string, change: (plan: GuidedPlanFile) => T | null): Promise<T | null> {
  const out = await ctx.guided.updatePlan(folder, null, (plan) => {
    if (ctx.stopped()) return { plan: null, result: null }
    const result = change(plan)
    return { plan: result === null ? null : plan, result }
  })
  if (out.result === null && ctx.stopped()) throw new JobStopped()
  return out.result
}

// ---------------------------------------------------------------------------------------------
// The jobs
// ---------------------------------------------------------------------------------------------

export type PlanOutcome = { status: 'done' } | { status: 'error'; error: string; text: string }

/** The range preparePlanJob took for a chapter (start.count as n-n for a start made without one). */
const rangeFor = (start: PlanStart, chapterId: string): GuidedSceneRange => start.ranges[chapterId] ?? { min: start.count, max: start.count }

export async function runPlanJob(ctx: PlanCtx, start: PlanStart): Promise<PlanOutcome> {
  const { req } = start
  const folder = resolve(req.folder)
  if (start.notice) ctx.warn(start.notice)
  switch (req.kind) {
    case 'planChapters':
      return planChapters(ctx, folder, start, req.note)
    case 'redoChapter':
      return redoChapter(ctx, folder, req.chapterId, req.note, start.story)
    case 'planScenes': {
      const { s } = await session(ctx, folder)
      const r = await planScenes(ctx, s, folder, req.chapterId, rangeFor(start, req.chapterId), req.note, start.story, ctx.job.warnings)
      return r.ok ? { status: 'done' } : { status: 'error', error: r.error, text: r.raw }
    }
    case 'planAll':
      return planAll(ctx, folder, start, req.note)
    case 'storyCheck':
      return storyCheck(ctx, folder, start.story)
    case 'planActs':
      return planActs(ctx, folder, start.story, req.note)
  }
}

/** 0.59.0 (14): the accepted act guide, from plan.json as it is now (none when the file cannot be read). */
async function guideNow(ctx: PlanCtx, folder: string): Promise<GuidedActGuide | null> {
  const pr = await ctx.guided.readPlan(folder)
  return pr.plan ? actGuideOf(pr.plan) : null
}

/**
 * 0.59.0 (14): a reply of Plan chapters within the acts, kept leniently: each chapter gets its act's exact name (a name
 * that matches no act: the act of the chapter before it, the first act for the first), and the order, the total and
 * the counts per act are only warned about.
 */
function fitToActs<T extends { act: string }>(items: T[], plan: ActChapterPlan, count: number, warn: (t: string) => void): T[] {
  const { guide } = plan
  const got = guide.list.map(() => 0)
  let prev = 0
  let highest = -1
  let outOfOrder = false
  const out = items.map((c) => {
    let i = actIndexOf(guide, c.act)
    if (i < 0) {
      i = prev
      warn(`A chapter named an act that is not in the act guide (${c.act.trim() ? `"${c.act.trim()}"` : 'none'}), so it was put in "${guide.list[i].name}".`)
    }
    if (i < highest) outOfOrder = true
    highest = Math.max(highest, i)
    prev = i
    got[i]++
    return { ...c, act: guide.list[i].name }
  })
  if (outOfOrder) warn('The model planned the chapters out of act order; Accept puts each chapter in its act.')
  if (items.length !== count) warn(`The model planned ${items.length} new chapters instead of ${count}.`)
  guide.list.forEach((a, i) => {
    if (plan.remaining) {
      if (got[i] !== plan.remaining[i]) warn(`Act "${a.name}": the model planned ${got[i]} new ${got[i] === 1 ? 'chapter' : 'chapters'} instead of ${plan.remaining[i]}.`)
    } else if (got[i] + plan.have[i] === 0) warn(`Act "${a.name}" has no chapters.`)
  })
  return out
}

async function planChapters(ctx: PlanCtx, folder: string, start: PlanStart, note: string): Promise<PlanOutcome> {
  const { st, s } = await session(ctx, folder)
  const { started } = await workOf(folder, st)
  const existing = st.outline.chapters.filter((c) => !isBlankChapter(c, st.words, started))
  const overview = st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID)
  const endingValue = overview ? (bodyToForm(overview.body, 'overview').values.ending ?? '') : ''
  // 0.59.0 (14): the guide and the counts again, as they are now (the job may have waited for the gate).
  const guide = await guideNow(ctx, folder)
  let plan: { count: number; acts: ActChapterPlan | null }
  try {
    plan = guide ? chapterPlanOf(guide, st, started, storySize(start.story.setup).chapters, guide.split === 'author' ? null : start.count) : { count: start.count, acts: null }
  } catch (e) {
    return { status: 'error', error: errText(e), text: '' }
  }
  const { count, acts } = plan
  const rules = canonRulesOf(start.story.setup)
  const canon = canonBlock(rules)
  const build = (context: string): PlanPrompt =>
    planChaptersPrompt({ style: st.style.text, povTense: st.project.povTense, context, note, existing, endingValue, count, canon, ...(acts ? { acts } : {}) })
  const asked = await ask(ctx, s, build, storyParts(st), rules.length > 0)
  if (!asked.ok) return { status: 'error', error: asked.error, text: asked.raw }
  const parsed = parseOutlineChapters(asked.text)
  if (!parsed.ok) {
    const u = unreadable(asked.text, parsed.error)
    return { status: 'error', error: u.error, text: u.raw }
  }
  let items = parsed.value.chapters
  // The limit is for one plan, not for the chapters the story already has.
  const keep = Math.min(count + 2, L.chapters)
  if (items.length > keep) {
    ctx.warn(`The model planned ${items.length} chapters; the first ${keep} were kept.`)
    items = items.slice(0, keep)
  }
  const warn = (t: string): void => ctx.warn(t)
  if (acts) items = fitToActs(items, acts, count, warn)
  const chapters: GuidedPlannedChapter[] = items.map((c) => ({
    key: newId('c'),
    sceneKey: newId('s'),
    title: cut(c.title, L.title, 'A chapter title', warn),
    act: cut(c.act, L.title, 'An act label', warn),
    summary: cut(c.summary, L.synopsis, 'A chapter synopsis', warn)
  }))
  const proposal: GuidedChaptersProposal = { ...base(ctx, s, note), kind: 'chapters', chapters, basisChapterIds: st.outline.chapters.map((c) => c.id) }
  const earlier = proposal.warnings
  let late: string[] = []
  await store(ctx, folder, (plan) => {
    if (acts) {
      // 0.59.0 (14): the guide may have changed while the model wrote (a save does not wait for the job): each card's
      // act follows its act's id to the guide as it is now; an act no longer there keeps its name, with a warning.
      const moved = actsNow(acts.guide, actGuideOf(plan), chapters)
      late = moved.warnings
      proposal.chapters = moved.chapters
      proposal.warnings = [...earlier, ...late]
    }
    plan.chapters = proposal
    return true
  })
  for (const w of late) ctx.warn(w)
  ctx.job.proposalIds.push(proposal.id)
  return { status: 'done' }
}

/**
 * 0.59.0 (14): the act names of a Plan chapters reply made with `used` (the guide read when the job ran), as of `now`
 * (the guide when the cards are stored): an act still in the guide (same id) gets its current name; an act no longer
 * there keeps its name, with a warning (its cards then go at the end on Accept and show under "Other chapters").
 */
export function actsNow<T extends { act: string }>(used: GuidedActGuide, now: GuidedActGuide | null, cards: T[]): { chapters: T[]; warnings: string[] } {
  const warnings: string[] = []
  if (!now) return { chapters: cards, warnings: ['The act guide was removed while the chapters were planned; they keep the act names they were planned with.'] }
  const gone = new Set<string>()
  const chapters = cards.map((c) => {
    const i = actIndexOf(used, c.act)
    if (i < 0) return c
    const id = used.list[i].id
    const current = now.list.find((a) => a.id === id)
    if (current) return current.name === c.act ? c : { ...c, act: current.name }
    gone.add(used.list[i].name)
    return c
  })
  for (const name of gone) warnings.push(`The act "${name}" was removed from the act guide while the chapters were planned; its chapters keep that name.`)
  return { chapters, warnings }
}

async function redoChapter(ctx: PlanCtx, folder: string, chapterId: string, note: string, story: GuidedStory): Promise<PlanOutcome> {
  const { st, s } = await session(ctx, folder)
  const found = findChapter(st.outline, chapterId)
  if (!found) return { status: 'error', error: 'That chapter is no longer in the outline.', text: '' }
  if (chapterPlanState(found.chapter, st.words, (await workOf(folder, st)).drafted) === 'written') {
    return { status: 'error', error: writtenSentence(found.chapterIndex + 1, 'change it'), text: '' }
  }
  const c = found.chapter
  const n = found.chapterIndex + 1
  const guide = chapterGuideText(st.outline, st.words, { mark: { chapterId, text: '(write this one again)' } })
  const sceneList = c.scenes
    .filter((x) => x.beats.trim() || x.summary.trim())
    .map((x) => `- ${x.title.trim()}: ${(x.summary.trim() || x.beats.trim()).replace(/\s*\n\s*/g, ' ')}`)
    .join('\n')
  // 0.59.0 (14): the canon rules and the chapter's act (a chapter in an act keeps its label).
  const rules = canonRulesOf(story.setup)
  const canon = canonBlock(rules)
  const act = actPositionLine(await guideNow(ctx, folder), c.act)
  const build = (context: string): PlanPrompt =>
    redoChapterPrompt({ style: st.style.text, povTense: st.project.povTense, context, note, guide, chapterNumber: n, sceneList, canon, act })
  const asked = await ask(ctx, s, build, storyParts(st), rules.length > 0)
  if (!asked.ok) return { status: 'error', error: asked.error, text: asked.raw }
  const parsed = parseOutlineChapters(asked.text)
  if (!parsed.ok) {
    const u = unreadable(asked.text, parsed.error)
    return { status: 'error', error: u.error, text: u.raw }
  }
  const first = parsed.value.chapters[0]
  if (parsed.value.chapters.length > 1) ctx.warn('The model gave more than one chapter; the first was kept.')
  const warn = (t: string): void => ctx.warn(t)
  const proposal: GuidedRedoProposal = {
    ...base(ctx, s, note),
    kind: 'redo',
    chapterId,
    basis: { title: c.title, act: c.act, summary: c.summary },
    chapter: {
      title: cut(first.title, L.title, 'The chapter title', warn),
      act: act ? c.act : cut(first.act, L.title, 'The act label', warn),
      summary: cut(first.summary, L.synopsis, 'The chapter synopsis', warn)
    }
  }
  const fresh = await ctx.store.projectState(folder)
  if (!findChapter(fresh.outline, chapterId)) return { status: 'error', error: 'The chapter was removed while it was being planned, so the result was not kept.', text: asked.text }
  await store(ctx, folder, (plan) => {
    plan.redo = [...plan.redo.filter((p) => p.chapterId !== chapterId), proposal]
    return true
  })
  ctx.job.proposalIds.push(proposal.id)
  return { status: 'done' }
}

/** Splits model names into bible ids and the names that match no entry. */
function resolveNames(bible: BibleEntry[], pov: string | null, present: string[]): Pick<GuidedPlannedScene, 'pov' | 'present' | 'missingPov' | 'missingPresent'> {
  let povId: string | null = null
  let missingPov: string | null = null
  if (pov && pov.trim()) {
    povId = resolveEntryRef(bible, pov)
    if (!povId) missingPov = pov.trim().slice(0, L.title)
  }
  const ids: string[] = []
  const missing: string[] = []
  for (const ref of present) {
    const id = resolveEntryRef(bible, ref)
    if (id) {
      if (!ids.includes(id)) ids.push(id)
    } else if (ref.trim() && !missing.includes(ref.trim().slice(0, L.title))) missing.push(ref.trim().slice(0, L.title))
  }
  return { pov: povId, present: ids, missingPov, missingPresent: missing }
}

/** The story so far for Chapters up front: collectSummaries up to the chapter, from the earlier scene files' hashes. */
async function storySoFar(ctx: PlanCtx, folder: string, st: NovelProjectState, chapterIndex: number): Promise<ContextPart | null> {
  const readFile = ctx.store.readFile
  if (!readFile || chapterIndex === 0) return null
  const hashes: Record<string, string> = {}
  for (const c of st.outline.chapters.slice(0, chapterIndex)) {
    for (const s of c.scenes) {
      const rel = scenePath(s)
      try {
        hashes[rel] = (await readFile(folder, rel)).hash
      } catch {
        /* a missing or unreadable file: its summary is not called stale on a guess */
      }
    }
  }
  return storySoFarPart(collectSummaries(st.outline, hashes, chapterIndex, null))
}

/**
 * Plans one chapter's scene list and stores it (it replaces a pending list for that chapter). The basis, the list it
 * replaces and the earlier pending lists are taken from one read at the start. Returns the reply as a failure when it
 * cannot be used (Plan all remaining lists it and goes on).
 * 0.58.0 (13): `range` min = max plans exactly as before (prompt, schema, budget, the cut at 12); min < max asks for
 * "between min and max" with a per-request schema, keeps the first max scenes of a longer reply and keeps a shorter
 * one, each with a warning. The proposal records the range so Try again repeats it.
 * `common`: the job's warnings that hold for every list; the proposal gets these and its own, not another chapter's.
 */
async function planScenes(job: PlanCtx, s: Session, folder: string, chapterId: string, range: GuidedSceneRange, note: string, story: GuidedStory, common: string[]): Promise<Asked> {
  const warnings = [...common]
  const ctx: PlanCtx = {
    ...job,
    warn: (t) => {
      if (!warnings.includes(t)) warnings.push(t)
      job.warn(t)
    }
  }
  const st = await ctx.store.projectState(folder)
  ctx.checkStop()
  if (st.blocked) throw new Error(`The project is read-only: ${st.blocked}`)
  const found = findChapter(st.outline, chapterId)
  if (!found) return { ok: false, error: GUIDED_CHAPTER_GONE_MESSAGE, raw: '' }
  const chapter: NovelChapter = found.chapter
  const index = found.chapterIndex
  const work = await workOf(folder, st)
  if (chapterPlanState(chapter, st.words, work.drafted) === 'written') return { ok: false, error: writtenSentence(index + 1, 'plan the rest'), raw: '' }
  const pr = await ctx.guided.readPlan(folder)
  if (!pr.plan) throw new Error(`${pr.damaged} Planning is not possible until it is fixed.`)
  const earlier = new Set(st.outline.chapters.slice(0, index).map((c) => c.id))
  const pending = pr.plan.scenes.filter((p) => earlier.has(p.chapterId))
  const lists = earlierListParts(st.outline, index, pending)
  const parts = [...storyParts(st), ...lists.parts]
  if (story.setup.planning === 'chapters') {
    const sofar = await storySoFar(ctx, folder, st, index)
    if (sofar) parts.push(sofar)
  }
  const guide = chapterGuideText(st.outline, st.words, { mark: { chapterId, text: '(plan the scenes of this one)' } })
  const entryIds = entryIdList(st.bible)
  const exact = range.min >= range.max
  // 0.59.0 (14): the canon rules and the chapter's act.
  const rules = canonRulesOf(story.setup)
  const canon = canonBlock(rules)
  const act = actPositionLine(actGuideOf(pr.plan), chapter.act)
  const build = (context: string): PlanPrompt =>
    planScenesPrompt({
      style: st.style.text,
      povTense: st.project.povTense,
      context,
      note,
      guide,
      chapterNumber: index + 1,
      chapterTitle: chapter.title,
      entryIds,
      canon,
      act,
      ...(exact ? { count: range.min } : { range })
    })
  const asked = await ask(ctx, s, build, parts, rules.length > 0)
  if (!asked.ok) return asked
  const parsed = parseOutlineScenes(asked.text)
  if (!parsed.ok) return unreadable(asked.text, parsed.error)
  let items = parsed.value.scenes
  if (exact) {
    if (items.length > L.scenes) {
      ctx.warn(`The model planned ${items.length} scenes; the first ${L.scenes} were kept.`)
      items = items.slice(0, L.scenes)
    }
  } else if (items.length > range.max) {
    ctx.warn(`The model wrote ${items.length} scenes; the first ${range.max} were kept.`)
    items = items.slice(0, range.max)
  } else if (items.length < range.min) {
    ctx.warn(`The model wrote ${items.length} scenes, fewer than the ${range.min} asked for.`)
  }
  const warn = (t: string): void => ctx.warn(t)
  const wordsPerScene = storySize(story.setup).wordsPerScene
  const scenes: GuidedPlannedScene[] = items.map((x) => ({
    key: newId('s'),
    title: cut(x.title, L.title, 'A scene title', warn),
    beats: cut(x.beats, L.beats, 'The beats of a scene', warn),
    ...resolveNames(st.bible, x.pov, x.present),
    targetWords: wordsPerScene
  }))
  // S3: a scene with guided work (answers, a version or an approval) is never offered for replacing.
  const replaced = chapter.scenes.filter((x) => !work.started.has(x.id) && !isBlankScene(x, sceneWords(st.words, x)) && sceneWords(st.words, x) === 0)
  const proposal: GuidedScenesProposal = {
    ...base(ctx, s, note, warnings),
    kind: 'scenes',
    chapterId,
    basis: { sceneIds: chapter.scenes.map((x) => x.id), chapterKey: chapterKey(chapter) },
    replace: replaced.map((x) => x.id),
    replaceBasis: replaced.map(replaceBasisOf),
    scenes,
    usedPending: lists.usedPending,
    staleBasis: null,
    range: { min: range.min, max: range.max }
  }
  const fresh = await ctx.store.projectState(folder)
  if (!findChapter(fresh.outline, chapterId)) return { ok: false, error: 'The chapter was removed while it was being planned, so the result was not kept.', raw: asked.text }
  await store(ctx, folder, (plan) => {
    // A list this one was planned on that is gone meanwhile: accepted (it is in the outline) or not kept.
    for (const id of [...proposal.usedPending]) {
      if (plan.scenes.some((p) => p.id === id)) continue
      proposal.usedPending = proposal.usedPending.filter((x) => x !== id)
      const was = pending.find((p) => p.id === id)
      if (was && !isApplied(was, fresh.outline)) {
        const at = fresh.outline.chapters.findIndex((c) => c.id === was.chapterId)
        proposal.staleBasis = at >= 0 ? `Chapter ${at + 1}'s scene list it was planned on was not kept.` : 'A scene list it was planned on was not kept.'
      }
    }
    const old = plan.scenes.filter((p) => p.chapterId === chapterId).map((p) => ({ id: p.id, how: 'rejected' as const }))
    const next = old.length ? removeProposals(plan, old, fresh.outline) : plan
    plan.scenes = [...next.scenes, proposal]
    plan.redo = next.redo
    plan.chapters = next.chapters
    return true
  })
  ctx.job.proposalIds.push(proposal.id)
  return { ok: true, text: asked.text }
}

async function planAll(ctx: PlanCtx, folder: string, start: PlanStart, note: string): Promise<PlanOutcome> {
  const { s } = await session(ctx, folder)
  const common = [...ctx.job.warnings]
  const targets = start.targets
  ctx.job.progress = { done: 0, of: targets.length, chapterId: targets[0] ?? null }
  ctx.touch()
  let inARow = 0
  for (let i = 0; i < targets.length; i++) {
    ctx.checkStop()
    const chapterId = targets[i]
    ctx.job.progress = { done: i, of: targets.length, chapterId }
    ctx.touch()
    // Planned, written, gone or given a list meanwhile (on another screen): nothing to do.
    const now = await ctx.store.projectState(folder)
    const pr = await ctx.guided.readPlan(folder)
    if (!pr.plan) throw new Error(`${pr.damaged} Planning stopped.`)
    if (!planAllTargets(now, pr.plan, (await workOf(folder, now)).drafted).includes(chapterId)) continue
    let r: Asked
    try {
      r = await planScenes(ctx, s, folder, chapterId, rangeFor(start, chapterId), note, start.story, common)
    } catch (e) {
      if (e instanceof JobStopped) throw e
      r = { ok: false, error: errText(e), raw: '' }
    }
    if (r.ok) {
      inARow = 0
    } else {
      ctx.job.failed.push({ chapterId, error: r.error, raw: r.raw })
      inARow++
      ctx.touch()
      if (inARow >= 2) return { status: 'error', error: 'Two chapters in a row could not be planned, so planning stopped. The lists made so far are kept.', text: r.raw }
    }
  }
  ctx.job.progress = { done: targets.length, of: targets.length, chapterId: null }
  if (ctx.job.failed.length > 0) ctx.warn(`${ctx.job.failed.length} ${ctx.job.failed.length === 1 ? 'chapter' : 'chapters'} could not be planned.`)
  return { status: 'done' }
}

async function storyCheck(ctx: PlanCtx, folder: string, story: GuidedStory): Promise<PlanOutcome> {
  const { st, s } = await session(ctx, folder)
  const guide = chapterGuideText(st.outline, st.words, { beats: true })
  // 0.59.0 (14): the act guide and the canon rules; the check keeps their hash (storyCheckStale).
  const rules = canonRulesOf(story.setup)
  const acts = await guideNow(ctx, folder)
  const basis = actsCanonHash(acts, rules)
  const build = (context: string): PlanPrompt =>
    storyCheckPrompt({ style: st.style.text, povTense: st.project.povTense, context, guide, canon: canonBlock(rules), acts })
  const asked = await ask(ctx, s, build, storyParts(st), rules.length > 0)
  if (!asked.ok) return { status: 'error', error: asked.error, text: asked.raw }
  const parsed = parseStoryCheck(asked.text)
  if (!parsed.ok) {
    const u = unreadable(asked.text, parsed.error)
    return { status: 'error', error: u.error, text: u.raw }
  }
  const fresh = await ctx.store.projectState(folder)
  const docs: GuidedDocRef[] = []
  for (const f of await bibleFileTexts(fresh.folder, fresh.bible.map((e) => e.id))) {
    const template = templateOfFileText(f.text)
    if (template) docs.push({ entryId: f.id, template })
  }
  const findings: GuidedCheckFinding[] = parsed.value.map((f) => ({ ...f, open: resolveCheckTarget(f.where, { bible: fresh.bible, outline: fresh.outline, docs }) }))
  const check: GuidedStoryCheck = {
    id: newProposalId(),
    jobId: ctx.job.id,
    at: new Date(ctx.now()).toISOString(),
    modelId: s.modelId,
    findings,
    warnings: [...ctx.job.warnings],
    ...(basis ? { basis } : {})
  }
  await store(ctx, folder, (plan) => {
    plan.check = check
    return true
  })
  ctx.job.proposalIds.push(check.id)
  return { status: 'done' }
}

/**
 * 0.59.0 (14): Suggest acts. The reply's acts are cut (a name to one line of 120 characters, a summary to 2,000),
 * unnamed and repeated ones left out and more than min(20, chapters) cut, each with a warning; none is a failure. The
 * proposal replaces the pending one only once it is stored (a failed, stopped or unreadable reply keeps the old one).
 */
async function planActs(ctx: PlanCtx, folder: string, story: GuidedStory, note: string): Promise<PlanOutcome> {
  const { st, s } = await session(ctx, folder)
  const { started } = await workOf(folder, st)
  const existing = st.outline.chapters.filter((c) => !isBlankChapter(c, st.words, started))
  const overview = st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID)
  const endingValue = overview ? (bodyToForm(overview.body, 'overview').values.ending ?? '') : ''
  const pr = await ctx.guided.readPlan(folder)
  if (!pr.plan) return { status: 'error', error: `${pr.damaged} Planning is not possible until it is fixed.`, text: '' }
  const guide = actGuideOf(pr.plan)
  const rules = canonRulesOf(story.setup)
  const storyChapters = storySize(story.setup).chapters
  const build = (context: string): PlanPrompt =>
    planActsPrompt({ style: st.style.text, povTense: st.project.povTense, context, note, canon: canonBlock(rules), existing, endingValue, guide, storyChapters })
  const asked = await ask(ctx, s, build, storyParts(st), rules.length > 0)
  if (!asked.ok) return { status: 'error', error: asked.error, text: asked.raw }
  const parsed = parseActsReply(asked.text)
  if (!parsed.ok) {
    const u = unreadable(asked.text, parsed.error)
    return { status: 'error', error: u.error, text: u.raw }
  }
  const A = GUIDED_ACT_LIMITS
  const warn = (t: string): void => ctx.warn(t)
  const max = Math.max(1, Math.min(A.acts, storyChapters))
  let acts: GuidedProposedAct[] = []
  let unnamed = 0
  for (const a of parsed.value) {
    const name = cut(a.name.replace(/\s*[\r\n]+\s*/g, ' '), A.name, 'An act name', warn)
    if (!name) {
      unnamed++
      continue
    }
    if (acts.some((x) => actKey(x.name) === actKey(name))) {
      warn(`Two acts were called "${name}"; the second was left out.`)
      continue
    }
    const summary = cut(a.summary, A.summary, 'What happens in an act', warn)
    if (!summary) warn(`The act "${name}" has no description yet.`)
    acts.push({ id: newActId(), name, summary })
  }
  if (unnamed > 0) warn(`${unnamed} ${unnamed === 1 ? 'act without a name was' : 'acts without a name were'} left out.`)
  if (acts.length > max) {
    warn(`The model gave ${acts.length} acts; the first ${max} were kept.`)
    acts = acts.slice(0, max)
  }
  if (acts.length === 0) return { status: 'error', error: 'The reply has no acts.', text: asked.text }
  const proposal: GuidedActProposal = { ...base(ctx, s, note), kind: 'acts', basis: { acts: guide }, acts }
  await store(ctx, folder, (plan) => {
    plan.actProposal = proposal
    return true
  })
  ctx.job.proposalIds.push(proposal.id)
  return { status: 'done' }
}
