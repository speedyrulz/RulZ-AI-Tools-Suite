// The guided:* channels, for the window and the phone (contract: src/shared/guided.ts, GuidedIpcInvoke; design:
// docs/guided-writing-design.md, sections 5 to 7). Like adventure/ipc.ts, a handler gets the caller's owner id first
// ('window' or 'phone:<clientId>'), then the channel's arguments; the arguments are checked here. The phone dispatcher
// (phone/registry.ts) has already checked that a phone holds the folder of every folder-first channel; guided:abort and
// guided:dismiss name a job, and GuidedRuns checks the job's folder for a phone. No Electron imports.
import { isAbsolute, resolve } from 'node:path'
import { parseEntry } from '@shared/frontMatter'
import {
  GUIDED_ACT_CONFLICT_MESSAGE,
  GUIDED_ACT_RENAME_SWAP_MESSAGE,
  GUIDED_CHAPTER_GONE_MESSAGE,
  GUIDED_OVERVIEW_ID,
  GUIDED_PLAN_LIMITS,
  GUIDED_SCENE_RANGE_MESSAGE,
  GUIDED_SIZE_KEYS,
  GUIDED_STALE_MESSAGE,
  isGuidedTemplateId,
  isSceneRange,
  sceneRangeOf,
  type GuidedActGuide,
  type GuidedActsApplyRequest,
  type GuidedApplyRequest,
  type GuidedApplyResult,
  type GuidedBookResult,
  type GuidedBookTextResult,
  type GuidedChapterText,
  type GuidedDocRef,
  type GuidedGetResult,
  type GuidedIpcInvoke,
  type GuidedPlannedChapter,
  type GuidedPlannedScene,
  type GuidedPlanFile,
  type GuidedProposal,
  type GuidedSaveActGuideRequest,
  type GuidedSaveActGuideResult,
  type GuidedSaveDocRequest,
  type GuidedSaveDocResult,
  type GuidedSaveTarget,
  type GuidedSceneChange,
  type GuidedSceneRange,
  type GuidedSceneResult,
  type GuidedSetChapterScenesRequest,
  type GuidedSetChapterScenesResult,
  type GuidedSetup,
  type GuidedStory,
  type GuidedTemplateId,
  type GuidedValues
} from '@shared/guided'
import { findEntryByRequest, planEntrySave, planStyleSave } from '@shared/guidedDocs'
import {
  actGuideOf,
  actGuideProblem,
  actProposalOf,
  actRenameClash,
  actRenames,
  chapterPlanState,
  cleanActGuide,
  isApplied,
  isProposalId,
  newActId,
  planApplyOps,
  prunePlan,
  relabelOps,
  relabelPendingProposals,
  removeProposals,
  replaceBasisExpect,
  sameActGuide,
  storySize,
  type PlanApplyOps
} from '@shared/guidedPlan'
import { guidedTextHash, isLiveSceneJob, type GuidedSceneJob } from '@shared/guidedScene'
import { bodyToForm, cleanValue, templateOf, templateOfFileText, templateOfKind } from '@shared/guidedTemplates'
import type { BibleEntry, NovelProject, NovelProjectState, NovelSaveRequest, NovelSaveResult, NovelTextFile, OutlineExpect, OutlineOp, ProjectPatch, RecordLine } from '@shared/novel'
import { checkOutlineExpect, findChapter, findScene, isOutlineConflict, OutlineConflictError, slugify } from '@shared/novelOutline'
import { resolveEntryRef } from '@shared/novelPrompts'
import { currentOrigin, ProjectConflictError, runAs, SceneNotBlankError, WINDOW_OWNER } from '../novel/store'
import type { GuidedRuns } from './runs'
import { GuidedSceneRuns, type SceneJobNovel, type SceneRunsDeps } from './sceneRuns'
import { GuidedScenes, type ApprovePoint } from './scenes'
import { bibleFileTexts, checkSetupPatch, GuidedStaleError, guidedWorkOf, NOT_GUIDED_MESSAGE, readReplyFile, readVersionFile, type GuidedStore } from './store'
import type { GuidedRecorder } from './trainingEntries'
import type { LastGuidedModels } from './lastModels'
import { GuidedTraining } from './training'
import { bookPreview, bookText, exportBook, type BookDeps } from './book'
import type { BookFilesHooks } from './bookFiles'

export type GuidedHandler = (ownerId: string, ...args: unknown[]) => Promise<unknown>

/**
 * The origin a window's guided save is announced with. Not WINDOW_OWNER: the window's own Writing saves come back in
 * their reply and are not announced to it, but a guided save is made in main, so the Writing view must hear about the
 * file, the new entry and project.json like a save from another screen.
 */
export const GUIDED_WINDOW_ORIGIN = 'guided:window'

/** The slice of NovelStore the guided channels use (all public methods, called one after another). */
export interface GuidedNovel {
  projectState(folder: string): Promise<NovelProjectState>
  readFile(folder: string, rel: string): Promise<NovelTextFile>
  saveFile(req: NovelSaveRequest): Promise<NovelSaveResult>
  projectPatch(folder: string, patch: ProjectPatch, expect?: Partial<{ title: string; povTense: string; modelId: string | null }>): Promise<NovelProject>
  /** S2 Accept: the outline ops with their compare-and-set expectations, and Replace's trash (without them, Accept is refused). */
  outlinePatch?(folder: string, ops: OutlineOp[], expect?: OutlineExpect[]): Promise<NovelProjectState>
  /** With `guard`: `expect` checked and (ifUnwritten) words or a journal refused, under the store's lock with the trash. */
  deleteScene?(folder: string, sceneId: string, guard?: { expect?: OutlineExpect[]; ifUnwritten?: boolean }): Promise<NovelProjectState>
  /** S4 (12.8): whether Recording is on (NovelStore.recordingState); read between steps only. */
  recordingState?(folder: string): 'on' | 'off' | 'unavailable'
}

export interface GuidedHandlerDeps {
  novel: GuidedNovel
  store: GuidedStore
  runs: GuidedRuns
  /**
   * S3: the scenes with guided work (11.1). Defaults to reading the scene folders from disk (guidedWorkOf), which
   * takes no queue.
   */
  guidedWork?: (folder: string, sceneIds: string[]) => Promise<GuidedWork>
  /** S3: guided:sceneChanged to the window and the phones that hold the project. */
  emitScene?: (change: GuidedSceneChange) => void
  /** S3 phase 2: the live scene job of a scene. */
  sceneJob?: (folder: string, sceneId: string) => GuidedSceneJob | null
  /** Tests only: Approve's crash points (scenes.ts). */
  crashPoint?: (point: ApprovePoint) => void
  /**
   * 0.56.0 (12.8): recording of guided writing for training data. Given (src/main/index.ts gives NovelStore.record),
   * the handlers build the enabled recorder (training.ts): request lines at a window job's end, outcomes at
   * decideChange, and the lines of every approval made while the project's Recording switch is on. Missing = nothing
   * is recorded (as in 0.55.0).
   */
  recordLines?: { record(folder: string, line: RecordLine): Promise<boolean>; appVersion(): string }
  /**
   * The recorder of approvals' training lines. Tests only: overrides the one built from `recordLines` (a fake, or
   * DISABLED_RECORDER; a recorder that is not enabled also turns off the request lines and outcomes).
   */
  recorder?: GuidedRecorder
  /**
   * 0.61.0 (two models): the last Planning and Writing model pair (lastModels.ts). guided:start fills a new story from it and
   * guided:setSetup remembers a changed Planning model. Missing = no default (a story starts with no Planning model).
   */
  lastModels?: LastGuidedModels
  /** Tests only: the book export's file hooks (bookFiles.ts). */
  bookFileHooks?: BookFilesHooks
  /**
   * S3 phase 2: what the scene jobs need (sceneRuns.ts). Absent: the job channels answer "That is not available yet."
   * and Write this scene stops after the outline step (as in phase 1).
   */
  /**
   * S3 phase 2 (11.6): receives the function index.ts calls for a novel:changed that names a manuscript file; it sends
   * guided:sceneChanged when that file is an approved scene's (Changed since approval).
   */
  sceneFileHook?: (onFile: (folder: string, path: string) => Promise<void>) => void
  sceneJobs?: Omit<SceneRunsDeps, 'store' | 'scenes' | 'queue' | 'novel'> & {
    novel: Pick<SceneJobNovel, 'hold' | 'release' | 'statePatch' | 'createGuidedEntry' | 'deleteEntry' | 'settleGuidedEntryUndo'>
  }
}

/** S3 (11.1): `drafted` = a version or an approval; `started` = drafted, or a submitted round. */
export interface GuidedWork {
  started: Set<string>
  drafted: Set<string>
}

const MAX_NAME = 200
const MAX_VALUE = 50_000
const MAX_FIELDS = 40
const MAX_TITLE = 300
const MAX_POV = 500
/** New entries: how many "-2", "-3" ... names are tried when the file name is taken. */
const MAX_SLUG_TRIES = 50

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))

function sceneIdArg(v: unknown): string {
  if (typeof v !== 'string' || v === '' || v.length > 200) throw new Error('The scene is missing.')
  return v
}

function folderArg(v: unknown): string {
  if (typeof v !== 'string' || !isAbsolute(v)) throw new Error('The project folder must be a full path.')
  return v
}

/** 0.58.0 (docs/guided-writing-design.md 13): checks a guided:setChapterScenes request (window or phone). */
export function checkChapterScenesRequest(raw: unknown): GuidedSetChapterScenesRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  const folder = folderArg(raw.folder)
  if (typeof raw.chapterId !== 'string' || !raw.chapterId || raw.chapterId.length > 200) throw new Error('The chapter is missing.')
  if (raw.range !== null && !isSceneRange(raw.range)) throw new Error(GUIDED_SCENE_RANGE_MESSAGE)
  return { folder, chapterId: raw.chapterId, range: raw.range === null ? null : sceneRangeOf(raw.range) }
}

function valuesArg(raw: unknown, what: string): GuidedValues {
  if (raw === undefined || raw === null) return {}
  if (!isRecord(raw)) throw new Error(`${what} must be a list of fields.`)
  const entries = Object.entries(raw)
  if (entries.length > MAX_FIELDS) throw new Error(`${what} has too many fields.`)
  const out: GuidedValues = {}
  for (const [k, v] of entries) {
    if (typeof v !== 'string') throw new Error(`${what}: the field "${k}" is not text.`)
    if (v.length > MAX_VALUE) throw new Error(`${what}: the field "${k}" is too long.`)
    out[k] = v
  }
  return out
}

function entryIdArg(v: unknown): string {
  if (typeof v !== 'string' || !v || v.length > 200 || !/^[^/\\:*?"<>|]+$/.test(v) || v === '.' || v === '..') throw new Error('That entry id is not valid.')
  return v
}

function targetArg(raw: unknown): GuidedSaveTarget {
  if (!isRecord(raw)) throw new Error('The save does not say what to save.')
  if (raw.kind === 'style') return { kind: 'style' }
  if (raw.kind === 'entry') {
    if (raw.template !== undefined && raw.template !== null && !isGuidedTemplateId(raw.template)) throw new Error('That wizard is not known.')
    const template = isGuidedTemplateId(raw.template) ? raw.template : undefined
    if (template === 'style') throw new Error('The writing style is not a story bible entry.')
    return { kind: 'entry', id: entryIdArg(raw.id), ...(template ? { template } : {}) }
  }
  if (raw.kind === 'new') {
    if (!isGuidedTemplateId(raw.template) || raw.template === 'style') throw new Error('That wizard is not known.')
    if (typeof raw.requestId !== 'string' || !/^[A-Za-z0-9_.-]{6,100}$/.test(raw.requestId)) throw new Error('The new entry has no valid request id.')
    return { kind: 'new', template: raw.template, requestId: raw.requestId }
  }
  throw new Error('The save does not say what to save.')
}

/** A request from a client, checked (shapes, sizes, which keys go with which wizard). */
export function checkSaveDocRequest(raw: unknown): GuidedSaveDocRequest {
  if (!isRecord(raw)) throw new Error('The save request is missing.')
  const target = targetArg(raw.target)
  const req: GuidedSaveDocRequest = {
    folder: folderArg(raw.folder),
    target,
    before: valuesArg(raw.before, 'The saved form'),
    values: valuesArg(raw.values, 'The form'),
    baseHash: typeof raw.baseHash === 'string' ? raw.baseHash : ''
  }
  if (raw.baseHash !== undefined && typeof raw.baseHash !== 'string') throw new Error('The save does not say which version of the file it is based on.')
  if (raw.rev !== undefined && raw.rev !== null) {
    if (typeof raw.rev !== 'number' || !Number.isInteger(raw.rev)) throw new Error('The guided story version is not a number.')
    req.rev = raw.rev
  }
  if (raw.name !== undefined && raw.name !== null) {
    if (typeof raw.name !== 'string' || raw.name.length > MAX_NAME) throw new Error('The name must be text of at most 200 characters.')
    req.name = raw.name
  }
  const isOverview = (target.kind === 'entry' && (target.id === GUIDED_OVERVIEW_ID || target.template === 'overview')) || (target.kind === 'new' && target.template === 'overview')
  if (raw.projectPatch !== undefined && raw.projectPatch !== null) {
    if (!isRecord(raw.projectPatch)) throw new Error('The project settings must be a list of keys.')
    const p: { title?: string; povTense?: string } = {}
    for (const [k, v] of Object.entries(raw.projectPatch)) {
      if (v === undefined) continue
      if (k === 'title') {
        if (!isOverview) throw new Error('Only the story overview sets the title.')
        if (typeof v !== 'string' || !v.trim() || v.length > MAX_TITLE) throw new Error('The title cannot be empty.')
        p.title = v
      } else if (k === 'povTense') {
        if (!isOverview && target.kind !== 'style') throw new Error('Only the story overview and the writing style set the point of view and tense.')
        if (typeof v !== 'string' || v.length > MAX_POV || /[\r\n]/.test(v)) throw new Error('The point of view and tense must be one line.')
        p.povTense = v
      } else throw new Error(`"${k}" cannot be set from a wizard.`)
    }
    if (Object.keys(p).length > 0) req.projectPatch = p
  }
  if (raw.setupPatch !== undefined && raw.setupPatch !== null) {
    if (!isOverview) throw new Error('Only the story overview sets the story length and planning style.')
    const s = checkSetupPatch(raw.setupPatch)
    if (s.continuityModelId !== undefined) throw new Error('The continuity model is set in the story settings, not in the overview.')
    if (s.planModelId !== undefined) throw new Error('The planning model is set in the story settings, not in the overview.')
    const patch: NonNullable<GuidedSaveDocRequest['setupPatch']> = {}
    if (s.length !== undefined) patch.length = s.length
    if (s.planning !== undefined) patch.planning = s.planning
    for (const key of GUIDED_SIZE_KEYS) if (s[key] !== undefined) patch[key] = s[key]
    // 0.58.0 (13): checkSetupPatch refused a patch with both this and scenesPerChapter.
    if (s.sceneRange !== undefined) patch.sceneRange = s.sceneRange
    if (Object.keys(patch).length > 0) {
      if (req.rev === undefined) throw new Error('The save does not say which version of the guided story it is based on.')
      req.setupPatch = patch
    }
  }
  return req
}

const textArg = (v: unknown, what: string, max: number): string => {
  if (typeof v !== 'string') throw new Error(`${what} must be text.`)
  if (v.length > max) throw new Error(`${what} is longer than ${max.toLocaleString('en-US')} characters.`)
  return v
}

const idArg = (v: unknown, what: string): string => {
  if (typeof v !== 'string' || !v || v.length > 200) throw new Error(`${what} is missing.`)
  return v
}

const namesArg = (v: unknown, what: string): string[] => {
  if (v === undefined || v === null) return []
  if (!Array.isArray(v) || v.length > 100) throw new Error(`${what} must be a short list.`)
  return v.map((x) => textArg(x, what, GUIDED_PLAN_LIMITS.title))
}

/** Checks an Accept from a client: shapes and sizes only (planApplyOps checks the keys and the limits). */
export function checkApplyRequest(raw: unknown): GuidedApplyRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  const folder = folderArg(raw.folder)
  if (!isProposalId(raw.proposalId)) throw new Error('That proposal id is not valid.')
  const proposalId = raw.proposalId
  const L = GUIDED_PLAN_LIMITS
  if (raw.kind === 'chapters') {
    if (!Array.isArray(raw.chapters) || raw.chapters.length > L.chapters) throw new Error(`The chapters must be a list of at most ${L.chapters}.`)
    const chapters = raw.chapters.map((c): GuidedPlannedChapter => {
      if (!isRecord(c)) throw new Error('A chapter is not valid.')
      const title = textArg(c.title, 'A chapter title', L.title)
      if (!title.trim()) throw new Error('Every chapter needs a title.')
      return { key: idArg(c.key, 'A chapter key'), sceneKey: idArg(c.sceneKey, 'A scene key'), title, act: textArg(c.act ?? '', 'An act label', L.title), summary: textArg(c.summary ?? '', 'A chapter synopsis', L.synopsis) }
    })
    return { folder, proposalId, kind: 'chapters', chapters }
  }
  if (raw.kind === 'redo') {
    if (!isRecord(raw.chapter)) throw new Error('The chapter is missing.')
    const c = raw.chapter
    const chapter: GuidedChapterText = { title: textArg(c.title, 'The chapter title', L.title), act: textArg(c.act ?? '', 'The act label', L.title), summary: textArg(c.summary ?? '', 'The chapter synopsis', L.synopsis) }
    if (!chapter.title.trim()) throw new Error('The chapter needs a title.')
    return { folder, proposalId, kind: 'redo', chapter }
  }
  if (raw.kind === 'scenes') {
    if (!Array.isArray(raw.scenes) || raw.scenes.length > L.scenes) throw new Error(`The scenes must be a list of at most ${L.scenes}.`)
    const scenes = raw.scenes.map((s): GuidedPlannedScene => {
      if (!isRecord(s)) throw new Error('A scene is not valid.')
      const title = textArg(s.title, 'A scene title', L.title)
      if (!title.trim()) throw new Error('Every scene needs a title.')
      if (s.pov !== null && s.pov !== undefined && typeof s.pov !== 'string') throw new Error('The point of view must be a story bible entry or none.')
      if (s.missingPov !== null && s.missingPov !== undefined && typeof s.missingPov !== 'string') throw new Error('A missing name must be text.')
      return {
        key: idArg(s.key, 'A scene key'),
        title,
        beats: textArg(s.beats ?? '', 'The beats of a scene', L.beats),
        pov: typeof s.pov === 'string' && s.pov ? s.pov.slice(0, 200) : null,
        present: namesArg(s.present, 'Who is present'),
        missingPov: typeof s.missingPov === 'string' && s.missingPov.trim() ? s.missingPov.slice(0, L.title) : null,
        missingPresent: namesArg(s.missingPresent, 'The missing names'),
        targetWords: null
      }
    })
    if (raw.force !== undefined && typeof raw.force !== 'boolean') throw new Error('Replace anyway must be true or false.')
    return { folder, proposalId, kind: 'scenes', scenes, ...(raw.force ? { force: true } : {}) }
  }
  throw new Error('That kind of plan is not known.')
}

/**
 * 0.59.0 (14): an act guide from a client: null (none) when `allowNull`, else checked with actGuideProblem (an act
 * without an id yet has id ""; main gives it one) and returned clean (trimmed; counts null with split 'model').
 */
function actGuideArg(v: unknown, allowNull: boolean, newIds: boolean): GuidedActGuide | null {
  if (v === null && allowNull) return null
  const problem = actGuideProblem(v, { newIds })
  if (problem) throw new Error(problem)
  return cleanActGuide(v as GuidedActGuide)
}

/** 0.59.0 (14): checks an Accept of an act suggestion (guided:applyProposal with kind 'acts'). */
export function checkActsApplyRequest(raw: unknown): GuidedActsApplyRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  const folder = folderArg(raw.folder)
  if (!isProposalId(raw.proposalId)) throw new Error('That proposal id is not valid.')
  if (raw.kind !== 'acts') throw new Error('That kind of plan is not known.')
  const guide = actGuideArg(raw.guide, false, true) as GuidedActGuide
  return { folder, proposalId: raw.proposalId, kind: 'acts', guide }
}

/** 0.59.0 (14): checks guided:saveActGuide's request: `basis` = the guide the screen showed, `guide` = the new one. */
export function checkSaveActGuideRequest(raw: unknown): GuidedSaveActGuideRequest {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  const folder = folderArg(raw.folder)
  if (raw.basis === undefined) throw new Error('The request does not say which act guide it is based on.')
  if (raw.guide === undefined) throw new Error('The act guide is missing.')
  const basis = actGuideArg(raw.basis, true, false)
  const guide = actGuideArg(raw.guide, true, true)
  // A kept act keeps its id; any other id must be "" (a new act).
  const known = new Set((basis?.list ?? []).map((a) => a.id))
  if (guide && guide.list.some((a) => a.id !== '' && !known.has(a.id))) throw new Error(GUIDED_ACT_CONFLICT_MESSAGE)
  return { folder, basis, guide }
}

/** The guide to store: every act without an id ("") gets a new one. */
function withActIds(guide: GuidedActGuide): GuidedActGuide {
  return { ...guide, list: guide.list.map((a) => (a.id === '' ? { ...a, id: newActId() } : { ...a })) }
}

/**
 * Step 2 of Accept: point-of-view and present ids must be in the bible (unknown ones are left out with a warning), and
 * the names the model used that matched no entry are looked up again (a character added meanwhile is linked).
 */
function resolveSceneNames(scenes: GuidedPlannedScene[], bible: BibleEntry[], warn: (t: string) => void): GuidedPlannedScene[] {
  const ids = new Set(bible.map((e) => e.id))
  return scenes.map((s) => {
    let pov = s.pov
    if (pov !== null && !ids.has(pov)) {
      warn('A point of view that is not in the story bible was left out.')
      pov = null
    }
    if (pov === null && s.missingPov) {
      pov = resolveEntryRef(bible, s.missingPov)
      if (!pov) warn(`Not in the story bible, so left out: ${s.missingPov}.`)
    }
    const present: string[] = []
    for (const id of s.present) {
      if (!ids.has(id)) warn('Someone present who is not in the story bible was left out.')
      else if (!present.includes(id)) present.push(id)
    }
    for (const name of s.missingPresent) {
      const id = resolveEntryRef(bible, name)
      if (!id) warn(`Not in the story bible, so left out: ${name}.`)
      else if (!present.includes(id)) present.push(id)
    }
    return { ...s, pov, present, missingPov: null, missingPresent: [] }
  })
}

function findProposal(plan: GuidedPlanFile, id: string): GuidedProposal | null {
  if (plan.chapters?.id === id) return plan.chapters
  return plan.redo.find((p) => p.id === id) ?? plan.scenes.find((p) => p.id === id) ?? null
}

const isRemoveBlank = (op: OutlineOp): boolean => op.op === 'removeBlankScene' || op.op === 'removeBlankChapter'
const conflictOf = (e: unknown): boolean => e instanceof OutlineConflictError || isOutlineConflict(errText(e))

/** A scene has text: from then on the planning style is fixed (section 4). */
function sceneWritten(st: NovelProjectState): boolean {
  return Object.values(st.words).some((n) => n > 0)
}

const PLANNING_FIXED = 'The planning style can only be changed before the first scene is written.'

/** The wizard an existing entry is saved in; throws when it cannot tell or the request names another one. */
function templateForEntry(id: string, fileText: string, kind: NovelProjectState['bible'][number]['kind'], asked: GuidedTemplateId | undefined): GuidedTemplateId {
  const key = templateOfFileText(fileText)
  if (id === GUIDED_OVERVIEW_ID) {
    if (asked && asked !== 'overview') throw new Error('The story overview is saved in the Story overview wizard.')
    return 'overview'
  }
  if (key === 'style' || asked === 'overview' || key === 'overview') throw new Error('Only the entry story-overview is the story overview.')
  if (key) {
    if (asked && asked !== key) throw new Error(`This entry belongs to the ${templateOf(key).label} wizard.`)
    return key
  }
  const t = asked ?? templateOfKind(kind)
  if (!t) throw new Error('Choose a wizard for this entry first (World and rules, Groups or Important items).')
  return t
}

type Prepared =
  | { kind: 'conflict'; result: GuidedSaveDocResult }
  | {
      kind: 'write'
      /** style.md, an existing entry or a reused new entry: one path. A new entry: the text, and its id is chosen while writing. */
      rel: string | null
      entryId: string | null
      text: string
      baseHash: string
      /** The file's text as it is on disk now ('' for a new file), for a conflict found after the plan. */
      diskText: string
      /** New entry: the name its id is made from. */
      slugFrom?: string
    }

/** One handler per channel (the window and the phone use the same). */
export function guidedHandlers(d: GuidedHandlerDeps): Record<keyof GuidedIpcInvoke, GuidedHandler> {
  const { novel, store, runs } = d
  const guidedWork = d.guidedWork ?? guidedWorkOf
  const workOf = (folder: string, st: NovelProjectState): Promise<GuidedWork> =>
    guidedWork(folder, st.outline.chapters.flatMap((c) => c.scenes.map((x) => x.id)))
  /**
   * One queue per project for everything that writes guided.json or, from a wizard, project.json (start, setSetup,
   * saveDoc): a retry that races the first call cannot make "name-2", and a setSetup cannot land between saveDoc's rev
   * check and its writes. (The Editor's own novel:projectPatch is not on it; saveDoc's compare-and-set covers it.)
   */
  const saving = new Map<string, Promise<unknown>>()
  const serial = <T>(folder: string, fn: () => Promise<T>): Promise<T> => {
    const key = keyOf(folder)
    const next = (saving.get(key) ?? Promise.resolve()).catch(() => undefined).then(fn)
    saving.set(key, next)
    const cleanup = (): void => {
      if (saving.get(key) === next) saving.delete(key)
    }
    next.then(cleanup, cleanup)
    return next
  }
  /** A phone's id, or undefined for the window (GuidedRuns checks a phone's hold on the job's folder). */
  const asker = (owner: string): string | undefined => (owner === WINDOW_OWNER ? undefined : owner)
  const origin = (owner: string): string => (owner === WINDOW_OWNER ? GUIDED_WINDOW_ORIGIN : owner)

  // ---- S3: the scene loop (docs/guided-writing-design.md 11.2, 11.3, 11.5)
  const outlinePatchOf = novel.outlinePatch?.bind(novel)
  const outlinePatch = (folder: string, ops: OutlineOp[], expect?: OutlineExpect[]): Promise<NovelProjectState> => {
    if (!outlinePatchOf) throw new Error('Guided scenes are not available.')
    return outlinePatchOf(folder, ops, expect)
  }
  let sceneRuns: GuidedSceneRuns | null = null
  const sj = d.sceneJobs
  // 0.56.0 (12.8): the enabled recorder, when the app records (and no test recorder that is not enabled is given).
  const recordingStateOf = novel.recordingState?.bind(novel)
  const lines = d.recordLines
  const training =
    lines && recordingStateOf && (d.recorder === undefined || d.recorder.enabled)
      ? new GuidedTraining({
          store,
          record: (folder, line) => lines.record(folder, line),
          recordingState: (folder) => recordingStateOf(folder),
          appVersion: () => lines.appVersion(),
          // The scene jobs' registry (12.13 A, the sweep): a live job's pending request ids are never swept.
          live: (folder, sceneId) => isLiveSceneJob(sceneRuns?.live(folder, sceneId) ?? d.sceneJob?.(folder, sceneId) ?? null)
        })
      : null
  const recorder = d.recorder ?? training ?? undefined
  /** A job's request comes from the computer's window (12.8: a phone's jobs record nothing). */
  const fromWindow = (): boolean => {
    const o = currentOrigin()
    return o === undefined || o === GUIDED_WINDOW_ORIGIN || o === WINDOW_OWNER
  }
  const scenes = new GuidedScenes({
    novel: {
      projectState: (folder) => novel.projectState(folder),
      saveFile: (req) => novel.saveFile(req),
      outlinePatch
    },
    store,
    queue: serial,
    sceneJob: (folder, sceneId) => sceneRuns?.live(folder, sceneId) ?? d.sceneJob?.(folder, sceneId) ?? null,
    emit: d.emitScene,
    crashPoint: d.crashPoint,
    jobs: () => sceneRuns,
    ...(recorder ? { recorder } : {}),
    ...(recordingStateOf ? { recordingState: (folder: string) => recordingStateOf(folder) } : {}),
    training,
    ...(sj ? { items: sj.novel, announceScenes: (folder: string) => store.announceScenes(folder) } : {})
  })
  if (sj) {
    sceneRuns = new GuidedSceneRuns({
      ...sj,
      ...(d.lastModels ? { lastModels: d.lastModels } : {}),
      // Bound one by one: sj.novel may be a class instance, whose methods a spread would drop.
      novel: {
        hold: (folder, owner) => sj.novel.hold(folder, owner),
        release: (folder, owner) => sj.novel.release(folder, owner),
        statePatch: (folder, ops, guard) => sj.novel.statePatch(folder, ops, guard),
        createGuidedEntry: (folder, req, guard) => sj.novel.createGuidedEntry(folder, req, guard),
        deleteEntry: (folder, entryId, guard) => sj.novel.deleteEntry(folder, entryId, guard),
        settleGuidedEntryUndo: (folder, entryId, trashId, afterHash, name) => sj.novel.settleGuidedEntryUndo(folder, entryId, trashId, afterHash, name),
        projectState: (folder) => novel.projectState(folder),
        outlinePatch
      },
      store,
      scenes,
      queue: serial,
      training,
      fromWindow
    })
  }
  d.sceneFileHook?.(async (folder, path) => {
    const st = await novel.projectState(folder)
    for (const c of st.outline.chapters) {
      for (const s of c.scenes) {
        if (`manuscript/${s.file}` !== path) continue
        const disk = await store.readScene(st.folder, s.id).catch(() => null)
        if (disk?.index?.approved) await scenes.announce(st.folder, s.id)
        return
      }
    }
  })
  const jobsOrRefuse = (): GuidedSceneRuns => {
    if (!sceneRuns) throw new Error('That is not available yet.')
    return sceneRuns
  }
  /** A changing scene call: the request's shape, then the call on the project's queue as the caller's origin. */
  const sceneCall = async (owner: string, raw: unknown, fn: (r: Record<string, unknown> & { folder: string; sceneId: string }) => Promise<GuidedSceneResult>): Promise<GuidedSceneResult> => {
    if (!isRecord(raw)) return { ok: false, reason: 'error', error: 'The request is missing.' }
    let folder: string
    let sceneId: string
    try {
      folder = folderArg(raw.folder)
      sceneId = sceneIdArg(raw.sceneId)
    } catch (e) {
      return { ok: false, reason: 'error', error: errText(e) }
    }
    return serial(folder, () => runAs(origin(owner), () => fn({ ...raw, folder, sceneId })))
  }

  // S4 (12.7): the book channels.
  const bookDeps: BookDeps = { novel, store, list: (folder) => scenes.list(folder), ...(d.bookFileHooks ? { fileHooks: d.bookFileHooks } : {}) }
  const bookCall = async <T extends GuidedBookResult | GuidedBookTextResult>(owner: string, raw: unknown, fn: (root: string) => Promise<T>): Promise<T | GuidedBookResult> => {
    let folder: string
    try {
      folder = folderArg(isRecord(raw) ? raw.folder : undefined)
    } catch (e) {
      return { ok: false, reason: 'error', error: errText(e), saved: null }
    }
    return serial(folder, () =>
      runAs(origin(owner), async () => {
        const st = await novel.projectState(folder)
        return fn(st.folder)
      })
    )
  }

  const writable = async (folder: string): Promise<NovelProjectState> => {
    const st = await novel.projectState(folder)
    if (st.blocked) throw new Error(`${st.blocked} The project is read-only until that file is fixed.`)
    return st
  }

  const get = async (folder: string): Promise<GuidedGetResult> => {
    const st = await novel.projectState(folder)
    const g = await store.read(st.folder)
    const docs: GuidedDocRef[] = []
    for (const f of await bibleFileTexts(st.folder, st.bible.map((e) => e.id))) {
      const template = templateOfFileText(f.text)
      if (template) docs.push({ entryId: f.id, template })
    }
    // plan.json, pruned in memory only (the pruned form is written with the next plan write).
    let plan: GuidedPlanFile | null = null
    let planDamaged: string | null = null
    if (g.story) {
      const p = await store.readPlan(st.folder)
      plan = p.plan ? prunePlan(p.plan, st.outline) : null
      planDamaged = p.damaged
    }
    // sceneRanges (0.58.0, 13): this computer knows scene ranges; a phone checks it before showing them.
    // actsCanon (0.59.0, 14): this computer knows the act guide and canon rules.
    // twoModels (0.61.0): this computer knows the story's Planning model (setup key planModelId).
    return { story: g.story, damaged: g.damaged, docs, plan, planDamaged, sceneRanges: true, actsCanon: true, twoModels: true }
  }

  /**
   * 0.59.0 (14): Accept of an act suggestion. One plan.json write sets the accepted guide (the edited acts; an act
   * without an id gets one) and removes the suggestion. Refused (a conflict that cannot be forced) when the accepted
   * guide is no longer the one the suggestion was made on; 'gone' when the suggestion is no longer pending.
   */
  const applyActs = async (req: GuidedActsApplyRequest): Promise<GuidedApplyResult> => {
    const fail = (error: string): GuidedApplyResult => ({ ok: false, reason: 'error', error })
    let st: NovelProjectState
    try {
      st = await writable(req.folder)
    } catch (e) {
      return fail(errText(e))
    }
    const known = new Set<string>()
    let out: { result: 'ok' | 'gone' | 'conflict' | 'ids' }
    try {
      out = await store.updatePlan(st.folder, st.outline, (plan) => {
        const p = actProposalOf(plan)
        if (!p || p.id !== req.proposalId) return { plan: null, result: 'gone' as const }
        for (const a of p.acts) known.add(a.id)
        if (req.guide.list.some((a) => a.id !== '' && !known.has(a.id))) return { plan: null, result: 'ids' as const }
        if (!sameActGuide(p.basis.acts, actGuideOf(plan))) return { plan: null, result: 'conflict' as const }
        const { actProposal: _old, ...rest } = plan
        void _old
        return { plan: { ...(rest as GuidedPlanFile), actGuide: withActIds(req.guide) }, result: 'ok' as const }
      })
    } catch (e) {
      return fail(errText(e))
    }
    if (out.result === 'gone') return { ok: false, reason: 'gone' }
    if (out.result === 'ids') return fail('The request does not match this proposal.')
    if (out.result === 'conflict') return { ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false }
    return { ok: true, warnings: [] }
  }

  /**
   * 0.59.0 (14): saves (or with null removes) the act guide. `basis` must still be the stored guide (else a conflict).
   * Renamed acts are relabelled in the outline first (every chapter with the old name, each expected unchanged), then
   * one plan.json write stores the guide and relabels the pending proposals: the cards' and redos' proposed acts, and
   * the redo and scene bases of the chapters relabelled in step 1 only. Either step failing leaves a state that saving
   * the same request again finishes (after a failed plan write, the bases of the chapters relabelled then stay old: those
   * proposals are stale); a rename to another renamed act's old name is refused so the retry never relabels twice.
   */
  const saveActGuide = async (req: GuidedSaveActGuideRequest): Promise<GuidedSaveActGuideResult> => {
    const conflict: GuidedSaveActGuideResult = { ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE }
    const st = await writable(req.folder)
    const folder = st.folder
    const g = await store.read(folder)
    if (g.damaged) throw new Error(`${g.damaged} Nothing was changed.`)
    if (!g.story) throw new Error(NOT_GUIDED_MESSAGE)
    const pr = await store.readPlan(folder)
    if (!pr.plan) throw new Error(`${pr.damaged} Nothing was changed.`)
    if (!sameActGuide(req.basis, actGuideOf(pr.plan))) return conflict
    const renames = actRenames(req.basis, req.guide)
    if (actRenameClash(renames)) throw new Error(GUIDED_ACT_RENAME_SWAP_MESSAGE)
    // ---- 1. the outline: every chapter labelled with a renamed act's old name gets the new name
    const relabel = relabelOps(st.outline, renames)
    // The chapters this save relabels: only their proposals' bases follow the rename (a stale one stays stale).
    const relabeled = new Set(relabel.ops.flatMap((op) => (op.op === 'setChapter' ? [op.chapterId] : [])))
    if (relabel.ops.length > 0) {
      const outlinePatch = novel.outlinePatch?.bind(novel)
      if (!outlinePatch) throw new Error('Saving the act guide is not available.')
      try {
        await outlinePatch(folder, relabel.ops, relabel.expect)
      } catch (e) {
        if (conflictOf(e)) return conflict
        throw e
      }
    }
    // ---- 2. plan.json: the guide (basis checked again on the chain) and the pending proposals' labels
    const after = relabel.ops.length > 0 ? (await novel.projectState(folder)).outline : st.outline
    const out = await store.updatePlan(folder, after, (plan) => {
      if (!sameActGuide(req.basis, actGuideOf(plan))) return { plan: null, result: false }
      // The same guide again (no new act, nothing renamed): nothing to write.
      if (renames.size === 0 && !(req.guide?.list ?? []).some((a) => a.id === '') && sameActGuide(req.guide, actGuideOf(plan))) {
        return { plan: null, result: true }
      }
      const { actGuide: _old, ...rest } = relabelPendingProposals(plan, renames, relabeled)
      void _old
      return { plan: req.guide ? { ...(rest as GuidedPlanFile), actGuide: withActIds(req.guide) } : (rest as GuidedPlanFile), result: true }
    })
    if (!out.result) return conflict
    return { ok: true, plan: prunePlan(out.plan, after), relabeled: relabel.ops.length }
  }

  /** Accept, steps 1-6 of docs/guided-writing-design.md 10.2 (on the project's queue, as the caller's origin). */
  const applyProposal = async (req: GuidedApplyRequest): Promise<GuidedApplyResult> => {
    const fail = (error: string): GuidedApplyResult => ({ ok: false, reason: 'error', error })
    const outlinePatch = novel.outlinePatch?.bind(novel)
    const deleteScene = novel.deleteScene?.bind(novel)
    if (!outlinePatch || !deleteScene) return fail('Accepting a plan is not available.')
    let st: NovelProjectState
    try {
      st = await writable(req.folder)
    } catch (e) {
      return fail(errText(e))
    }
    const folder = st.folder
    // ---- 1. the proposal, from plan.json as on disk (not pruned: a retry after a crash still finds it)
    const g = await store.read(folder)
    if (g.damaged) return fail(`${g.damaged} Nothing was changed.`)
    if (!g.story) return fail(NOT_GUIDED_MESSAGE)
    const pr = await store.readPlan(folder)
    if (!pr.plan) return fail(`${pr.damaged} Nothing was changed.`)
    const proposal = findProposal(pr.plan, req.proposalId)
    if (!proposal) return { ok: false, reason: 'gone' }
    if (proposal.kind !== req.kind) return fail('The request does not match this proposal.')
    const warnings: string[] = []
    const warn = (t: string): void => {
      if (!warnings.includes(t)) warnings.push(t)
    }
    // ---- 2. the edited content: names resolved again against the bible as it is now
    if (req.kind === 'scenes') req = { ...req, scenes: resolveSceneNames(req.scenes, st.bible, warn) }
    const wordsPerScene = storySize(g.story.setup).wordsPerScene
    // S3 (11.1): the scenes with guided work, read from disk for the outline each check runs on. `started` keeps a
    // scene out of the blank and replace sets; `drafted` locks its chapter as written text does.
    let work: GuidedWork = await workOf(folder, st)
    // 0.59.0 (14): new chapters go into their acts (the guide as accepted now).
    const actGuide = actGuideOf(pr.plan)
    const opsFor = (s: NovelProjectState): PlanApplyOps =>
      planApplyOps({ outline: s.outline, words: s.words, proposal, request: req, wordsPerScene, actGuide }, work.started, work.drafted)
    const written = (s: NovelProjectState): number | null => {
      if (proposal.kind !== 'scenes') return null
      const f = findChapter(s.outline, proposal.chapterId)
      return f && chapterPlanState(f.chapter, s.words, work.drafted) === 'written' ? f.chapterIndex + 1 : null
    }
    const conflict = async (message: string): Promise<GuidedApplyResult> => {
      // canForce from a fresh read: scene lists only, the chapter still there and unwritten, and not already forced.
      const now = await novel.projectState(folder).catch(() => null)
      const f = now && proposal.kind === 'scenes' ? findChapter(now.outline, proposal.chapterId) : null
      const nowWork = now ? await workOf(folder, now).catch(() => work) : work
      const canForce = req.kind === 'scenes' && !req.force && !!now && !!f && chapterPlanState(f.chapter, now.words, nowWork.drafted) !== 'written'
      return { ok: false, reason: 'conflict', message, canForce }
    }
    // ---- 3. an earlier try that already wrote the outline skips the write
    const applied = isApplied(proposal, st.outline, req)
    let replace: string[] = []
    // Step 5's expectations per replaced scene: what the patch expected of it (non-applied path) or its planning-time
    // basis (applied path). A scene without one is never trashed.
    const sceneExpect = new Map<string, OutlineExpect[]>()
    const expectsOf = (expect: OutlineExpect[]): void => {
      for (const e of expect) {
        if (!('scene' in e)) continue
        sceneExpect.set(e.scene, [...(sceneExpect.get(e.scene) ?? []), e])
      }
    }
    if (!applied) {
      const n = written(st)
      if (n !== null) return { ok: false, reason: 'conflict', message: `Chapter ${n} already has written scenes; plan the rest in the Editor.`, canForce: false }
      // ---- 4. the ops, with the expectations they were planned on
      let built: PlanApplyOps
      try {
        built = opsFor(st)
      } catch (e) {
        if (e instanceof OutlineConflictError) return { ok: false, reason: 'conflict', message: e.message, canForce: false }
        return fail(errText(e))
      }
      replace = built.replace
      expectsOf(built.expect)
      try {
        await outlinePatch(folder, built.ops, built.expect)
      } catch (e) {
        if (!conflictOf(e)) return fail(errText(e))
        // The expectations hold on fresh data, so a placeholder the patch would remove has text now (saved or
        // unsaved): try once more on fresh data without removing placeholders.
        const fresh = await novel.projectState(folder)
        work = await workOf(folder, fresh)
        let retry: PlanApplyOps
        try {
          checkOutlineExpect(fresh.outline, built.expect)
          if (written(fresh) !== null) return conflict(errText(e))
          retry = opsFor(fresh)
        } catch (e2) {
          return conflict(conflictOf(e2) ? errText(e2) : errText(e))
        }
        if (!retry.ops.some(isRemoveBlank) && !built.ops.some(isRemoveBlank)) return conflict(errText(e))
        try {
          await outlinePatch(folder, retry.ops.filter((op) => !isRemoveBlank(op)), retry.expect)
        } catch (e3) {
          if (conflictOf(e3)) return conflict(errText(e3))
          return fail(errText(e3))
        }
        warn('An empty placeholder was kept because it has text now.')
        replace = retry.replace
        sceneExpect.clear()
        expectsOf(retry.expect)
      }
    } else if (proposal.kind === 'scenes') {
      // The outline write of an earlier try landed; finish its trash step. A scene goes only while it still has its
      // planning-time basis (an edit made after the crash keeps it); with force, the scenes force would replace now
      // that have a basis too.
      let forced: string[] = []
      if (req.kind === 'scenes' && req.force) {
        try {
          forced = opsFor(st).replace
        } catch {
          forced = []
        }
      }
      replace = [...new Set([...proposal.replace, ...forced])]
      for (const id of replace) {
        const basis = proposal.replaceBasis?.find((r) => r.id === id)
        if (basis) sceneExpect.set(id, replaceBasisExpect(basis))
      }
    }
    // ---- 5. scene lists: the replaced scenes go to the project trash. Each check (unchanged since it was planned or
    //         expected, no words, no unsaved edits) and its trash are one step under the store's lock.
    if (proposal.kind === 'scenes' && replace.length > 0) {
      const now = await novel.projectState(folder)
      for (const id of replace) {
        const f = findScene(now.outline, id)
        if (!f) {
          if (!applied) warn('A scene it was to replace was already gone.')
          continue
        }
        const expect = sceneExpect.get(id)
        if (!expect) {
          warn(`The scene "${f.scene.title}" was kept: it could not be checked against the plan.`)
          continue
        }
        try {
          await deleteScene(folder, id, { expect, ifUnwritten: true })
        } catch (e) {
          if (e instanceof SceneNotBlankError || (e instanceof Error && e.name === 'SceneNotBlankError')) warn(e.message)
          else if (conflictOf(e)) warn(`The scene "${f.scene.title}" was changed after the list was planned, so it was kept.`)
          else warn(`The scene "${f.scene.title}" could not be moved to the trash: ${errText(e)}`)
        }
      }
    }
    // ---- 6. the proposal leaves plan.json (later lists drop it from usedPending)
    try {
      const after = await novel.projectState(folder)
      await store.updatePlan(folder, after.outline, (plan) => ({
        plan: findProposal(plan, proposal.id) ? removeProposals(plan, [{ id: proposal.id, how: 'accepted' }], after.outline) : null,
        result: undefined
      }))
    } catch (e) {
      warn(`The outline was changed, but the plan file was not: ${errText(e)}`)
    }
    return { ok: true, warnings }
  }

  /** Reject (idempotent) and Clear: plan.json changes only. */
  const dropProposal = async (folder: string, proposalId: unknown): Promise<void> => {
    if (!isProposalId(proposalId)) throw new Error('That proposal id is not valid.')
    const st = await writable(folder)
    await store.updatePlan(st.folder, st.outline, (plan) => {
      // 0.59.0 (14): Discard of the act suggestion.
      if (actProposalOf(plan)?.id === proposalId) {
        const { actProposal: _old, ...rest } = plan
        void _old
        return { plan: rest as GuidedPlanFile, result: undefined }
      }
      return { plan: findProposal(plan, proposalId) ? removeProposals(plan, [{ id: proposalId, how: 'rejected' }], st.outline) : null, result: undefined }
    })
  }

  const clearCheck = async (folder: string): Promise<void> => {
    const st = await writable(folder)
    await store.updatePlan(st.folder, st.outline, (plan) => (plan.check ? { plan: { ...plan, check: null }, result: undefined } : { plan: null, result: undefined }))
  }

  /**
   * 0.58.0 (docs/guided-writing-design.md 13): sets (or with null clears) a chapter's own scene range in plan.json.
   * The chapter must be in the outline; last write wins. Writes nothing when the range is already the one asked for.
   */
  const setChapterScenes = async (req: GuidedSetChapterScenesRequest): Promise<GuidedSetChapterScenesResult> => {
    const st = await writable(req.folder)
    if (!findChapter(st.outline, req.chapterId)) throw new Error(GUIDED_CHAPTER_GONE_MESSAGE)
    const out = await store.updatePlan(st.folder, st.outline, (plan) => {
      const old: GuidedSceneRange | undefined = plan.chapterScenes?.[req.chapterId]
      if (req.range === null ? old === undefined : old !== undefined && old.min === req.range.min && old.max === req.range.max) {
        return { plan: null, result: undefined }
      }
      const ranges: Record<string, GuidedSceneRange> = { ...(plan.chapterScenes ?? {}) }
      if (req.range === null) delete ranges[req.chapterId]
      else ranges[req.chapterId] = req.range
      const { chapterScenes: _old, ...rest } = plan
      void _old
      return { plan: Object.keys(ranges).length > 0 ? { ...rest, chapterScenes: ranges } : (rest as GuidedPlanFile), result: undefined }
    })
    return { plan: prunePlan(out.plan, st.outline) }
  }

  /** All checks, before anything is written. */
  const prepare = async (req: GuidedSaveDocRequest, st: NovelProjectState): Promise<Prepared> => {
    const folder = st.folder
    const { target } = req
    if (target.kind === 'style') {
      const file = await novel.readFile(folder, 'style.md')
      if (file.readOnly) throw new Error('style.md is not valid UTF-8, so it is shown read-only and was not saved.')
      if (file.hash !== req.baseHash) return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: null, diskHash: file.hash, diskText: file.text } }
      const plan = planStyleSave(file.text, req.before, req.values)
      if ('refused' in plan) throw new Error(plan.refused)
      return { kind: 'write', rel: 'style.md', entryId: null, text: plan.text, baseHash: file.hash, diskText: file.text }
    }
    if (target.kind === 'entry') {
      const entry = st.bible.find((e) => e.id === target.id)
      if (!entry) throw new Error('That entry is not in the story bible any more.')
      const rel = `bible/${entry.id}.md`
      const file = await novel.readFile(folder, rel)
      if (file.readOnly) throw new Error('This entry is not valid UTF-8, so it is shown read-only and was not saved.')
      if (file.hash !== req.baseHash) return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: entry.id, diskHash: file.hash, diskText: file.text } }
      const template = templateForEntry(entry.id, file.text, entry.kind, target.template)
      const plan = planEntrySave({ originalFileText: file.text, template, before: req.before, values: req.values, name: req.name ?? '' })
      if ('refused' in plan) throw new Error(plan.refused)
      return { kind: 'write', rel, entryId: entry.id, text: plan.text, baseHash: file.hash, diskText: file.text }
    }
    // ---- a new entry: the whole file this request writes
    if (req.baseHash !== '') throw new Error('A new entry has no file to be based on.')
    const name = (req.name ?? '').trim() || (target.template === 'overview' ? 'Story overview' : '')
    const plan = planEntrySave({ originalFileText: null, template: target.template, before: req.before, values: req.values, name, requestId: target.requestId })
    if ('refused' in plan) throw new Error(plan.refused)
    // An earlier try of this request made the entry already (its reply was lost). It is reused only while it is still
    // exactly what that try wrote; an entry edited since keeps its edits: the save is done when it already holds this
    // request's values, else it is a conflict. The retry never writes its old values over newer ones.
    const texts = await bibleFileTexts(folder, st.bible.map((e) => e.id))
    const found = findEntryByRequest(texts, target.requestId)
    if (found) {
      const rel = `bible/${found}.md`
      const file = await novel.readFile(folder, rel)
      if (file.readOnly) throw new Error('This entry is not valid UTF-8, so it is shown read-only and was not saved.')
      // saveFile writes nothing when the text is the disk's: the save goes on with project.json and guided.json.
      const unchanged: Prepared = { kind: 'write', rel, entryId: found, text: file.text, baseHash: file.hash, diskText: file.text }
      if (file.text === plan.text) return unchanged
      const now = bodyToForm(parseEntry(found, file.text).body, target.template).values
      // The name counts too: an entry renamed since (or a request naming it otherwise) is a conflict, not done.
      const holds = parseEntry(found, file.text).name.trim() === name && templateOfFileText(file.text) === target.template && templateOf(target.template).fields.every((f) => req.values[f.id] === undefined || cleanValue(req.values[f.id]) === cleanValue(now[f.id] ?? ''))
      if (holds) return unchanged
      return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: found, diskHash: file.hash, diskText: file.text } }
    }
    if (target.template === 'overview') {
      // The overview's id is fixed; an overview made elsewhere meanwhile is a conflict, not a second overview.
      const existing = st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID)
      if (existing) {
        const file = await novel.readFile(folder, `bible/${GUIDED_OVERVIEW_ID}.md`)
        return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: GUIDED_OVERVIEW_ID, diskHash: file.hash, diskText: file.text } }
      }
      return { kind: 'write', rel: `bible/${GUIDED_OVERVIEW_ID}.md`, entryId: GUIDED_OVERVIEW_ID, text: plan.text, baseHash: '', diskText: '' }
    }
    return { kind: 'write', rel: null, entryId: null, text: plan.text, baseHash: '', diskText: '', slugFrom: name }
  }

  /** Writes the Markdown file: one conflict-checked saveFile. A new entry's id is the first free one of its name. */
  const writeFile = async (folder: string, p: Extract<Prepared, { kind: 'write' }>, st: NovelProjectState): Promise<{ result: NovelSaveResult; entryId: string | null }> => {
    if (p.rel !== null) return { result: await novel.saveFile({ folder, path: p.rel, text: p.text, baseHash: p.baseHash }), entryId: p.entryId }
    const base = slugify(p.slugFrom ?? '')
    const taken = new Set(st.bible.map((e) => e.id.toLowerCase()))
    taken.add(GUIDED_OVERVIEW_ID)
    let n = 1
    for (let tries = 0; tries < MAX_SLUG_TRIES; tries++) {
      let id = n === 1 ? base : `${base}-${n}`
      while (taken.has(id.toLowerCase())) id = `${base}-${++n}`
      const result = await novel.saveFile({ folder, path: `bible/${id}.md`, text: p.text, baseHash: '' })
      // A file of that name appeared meanwhile (not in the bible list yet): take the next name.
      if (!result.ok && result.reason === 'conflict') {
        taken.add(id.toLowerCase())
        continue
      }
      return { result, entryId: id }
    }
    return { result: { ok: false, reason: 'error', error: 'No free file name was found for the new entry.' }, entryId: null }
  }

  const saveDoc = async (owner: string, raw: unknown): Promise<GuidedSaveDocResult> => {
    const req = checkSaveDocRequest(raw)
    return serial(req.folder, () =>
      runAs(origin(owner), async (): Promise<GuidedSaveDocResult> => {
        // ---- every check first
        let st: NovelProjectState
        try {
          st = await writable(req.folder)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        const folder = st.folder
        let story: GuidedStory | null = null
        if (req.setupPatch) {
          const g = await store.read(folder)
          if (g.damaged) return { ok: false, reason: 'error', error: `${g.damaged} Nothing was saved.` }
          if (!g.story) return { ok: false, reason: 'error', error: NOT_GUIDED_MESSAGE }
          if (g.story.rev !== req.rev) return { ok: false, reason: 'stale', message: GUIDED_STALE_MESSAGE }
          if (req.setupPatch.planning !== undefined && req.setupPatch.planning !== g.story.setup.planning && sceneWritten(st)) {
            return { ok: false, reason: 'error', error: PLANNING_FIXED }
          }
          story = g.story
        }
        let prepared: Prepared
        try {
          prepared = await prepare(req, st)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        if (prepared.kind === 'conflict') return prepared.result
        // project.json keys are compare-and-set: a key this save changes must still hold the value the form was based
        // on (`before.title`, `before.povTense`), else another screen changed it and the save is a conflict.
        const pp = req.projectPatch ?? {}
        const patch: ProjectPatch = {}
        const expect: Partial<Record<'title' | 'povTense', string>> = {}
        for (const key of ['title', 'povTense'] as const) {
          const wanted = pp[key]
          if (wanted === undefined) continue
          const next = key === 'title' ? wanted.trim() : wanted
          const current = st.project[key]
          if (next === current) continue
          const based = req.before[key]
          if (based === undefined) {
            return { ok: false, reason: 'error', error: `The save does not say which ${key === 'title' ? 'title' : 'point of view and tense'} it was based on.` }
          }
          if ((key === 'title' ? based.trim() : based) !== current) {
            return { ok: false, reason: 'conflict', cause: 'project', entryId: prepared.baseHash === '' ? null : prepared.entryId, diskHash: prepared.baseHash, diskText: prepared.diskText }
          }
          patch[key] = next
          expect[key] = current
        }

        // ---- then the writes: the file, project.json, guided.json
        let written: { result: NovelSaveResult; entryId: string | null }
        try {
          written = await writeFile(folder, prepared, st)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        const r = written.result
        if (!r.ok) {
          if (r.reason === 'conflict') return { ok: false, reason: 'conflict', cause: 'file', entryId: written.entryId, diskHash: r.diskHash, diskText: r.diskText }
          if (r.reason === 'blocked') return { ok: false, reason: 'error', error: 'The project is read-only, so nothing was saved.' }
          if (r.reason === 'readOnly') return { ok: false, reason: 'error', error: 'The file is not valid UTF-8, so it was not saved.' }
          return { ok: false, reason: 'error', error: 'error' in r ? r.error : 'The file was not saved.' }
        }
        const hash = r.hash
        const entryId = written.entryId
        const left = (what: ('project' | 'setup')[], error: string): GuidedSaveDocResult => ({ ok: false, reason: 'error', error, hash, entryId, notSaved: what })

        if (Object.keys(patch).length > 0) {
          try {
            // The same check again inside project.json's own exclusive section: an Editor or phone change that landed
            // while the file was written is not overwritten.
            await novel.projectPatch(folder, patch, expect)
          } catch (e) {
            if (e instanceof ProjectConflictError) {
              return left(req.setupPatch ? ['project', 'setup'] : ['project'], `The file was saved, but the project settings were not: ${e.message} Reload them and save again.`)
            }
            return left(req.setupPatch ? ['project', 'setup'] : ['project'], `The file was saved, but the project settings were not: ${errText(e)}`)
          }
        }
        let rev: number | null = null
        if (req.setupPatch && story) {
          try {
            const next = await store.setSetup(folder, req.rev, req.setupPatch, (now, p) => {
              if (p.planning !== undefined && p.planning !== now.setup.planning && sceneWritten(st)) throw new Error(PLANNING_FIXED)
            })
            rev = next.rev
          } catch (e) {
            const msg = e instanceof GuidedStaleError ? GUIDED_STALE_MESSAGE : errText(e)
            return left(['setup'], `The file was saved, but the story length and planning style were not: ${msg}`)
          }
        }
        return { ok: true, hash, entryId, rev }
      })
    )
  }

  return {
    'guided:get': async (_owner, folder) => get(folderArg(folder)),
    // start, setSetup and saveDoc share one queue per project: none lands between another's checks and its writes.
    'guided:start': async (owner, folder, setup) =>
      serial(folderArg(folder), async () => {
        const st = await writable(folderArg(folder))
        const given = (setup ?? {}) as Partial<GuidedSetup>
        // 0.61.0: a story starts from the last Planning and Writing pair (a request that gives no Planning model, or none;
        // a project that has a Writing model keeps it). Phone-started stories get it too.
        const last = d.lastModels
        let startSetup = given
        // The request is checked first, as store.start checks it, so an invalid one changes nothing.
        checkSetupPatch(given)
        let filledWriting: string | null = null
        if (last) {
          // One snapshot of the remembered pair: both halves of the new story come from the same pair.
          const snap = last.pair()
          // Nothing is filled into a project that is already a story (the start below refuses it).
          const existing = await store.read(st.folder)
          if (!existing.story && !existing.damaged) {
            // The Writing model first, as a compare-and-set: the patch applies only while the project still has no model, so a
            // model chosen meanwhile is never overwritten (a conflict is not a failure: the project has a model then).
            let filled = true
            const writing = last.writingToFill(snap, st.project.modelId)
            if (writing !== null) {
              try {
                await runAs(origin(owner), () => novel.projectPatch(st.folder, { modelId: writing }, { modelId: null }))
                filledWriting = writing
              } catch (e) {
                if (!(e instanceof ProjectConflictError)) {
                  filled = false
                  console.warn('Guided: the remembered Writing model could not be applied, so the story starts without the remembered Planning model:', errText(e))
                }
              }
            }
            // Only now, from a fresh read, the remembered Planning model.
            if (filled) {
              const now = await novel.projectState(st.folder)
              const plan = last.planToFill(snap, given.planModelId, now.project.modelId)
              if (plan !== null) startSetup = { ...given, planModelId: plan }
            }
          }
        }
        try {
          return await runAs(origin(owner), () => store.start(st.folder, startSetup))
        } catch (e) {
          // No story was made: undo the fill, only while the project still has the model this start set.
          if (filledWriting !== null) {
            const was = filledWriting
            await runAs(origin(owner), () => novel.projectPatch(st.folder, { modelId: null }, { modelId: was })).catch(() => undefined)
          }
          throw e
        }
      }),
    'guided:setSetup': async (owner, folder, rev, patch) =>
      serial(folderArg(folder), async () => {
        const st = await writable(folderArg(folder))
        const next = await runAs(origin(owner), () =>
          store.setSetup(st.folder, rev, patch, (now, p) => {
            if (p.planning !== undefined && p.planning !== now.setup.planning && sceneWritten(st)) throw new Error(PLANNING_FIXED)
          })
        )
        return next
      }),
    'guided:saveDoc': async (owner, req) => saveDoc(owner, req),
    'guided:assist': async (_owner, req) => {
      // The project must be open (for a phone the dispatcher checked it is open on that phone).
      if (isRecord(req) && typeof req.folder === 'string' && isAbsolute(req.folder)) await novel.projectState(req.folder)
      return runs.assist(req)
    },
    'guided:jobs': async (_owner, folder) => runs.list(folderArg(folder)),
    // Scene job ids (S3) are unique across all guided jobs: a scene job is stopped or dismissed here, any other by runs.
    'guided:abort': async (owner, jobId) => void (sceneRuns?.has(jobId) ? sceneRuns.abort(jobId, asker(owner)) : runs.abort(jobId, asker(owner))),
    'guided:dismiss': async (owner, jobId) => void (sceneRuns?.has(jobId) ? sceneRuns.dismiss(jobId, asker(owner)) : runs.dismiss(jobId, asker(owner))),
    // ---- S2 (docs/guided-writing-design.md, 10.2)
    'guided:planJob': async (_owner, req) => {
      if (isRecord(req) && typeof req.folder === 'string' && isAbsolute(req.folder)) await novel.projectState(req.folder)
      return runs.planJob(req)
    },
    'guided:planJobs': async (_owner, folder) => runs.planList(folderArg(folder)),
    'guided:applyProposal': async (owner, raw) => {
      // 0.59.0 (14): an act suggestion's Accept is plan.json only.
      if (isRecord(raw) && raw.kind === 'acts') {
        let acts: GuidedActsApplyRequest
        try {
          acts = checkActsApplyRequest(raw)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) } satisfies GuidedApplyResult
        }
        return serial(acts.folder, () => runAs(origin(owner), () => applyActs(acts)))
      }
      let req: GuidedApplyRequest
      try {
        req = checkApplyRequest(raw)
      } catch (e) {
        return { ok: false, reason: 'error', error: errText(e) } satisfies GuidedApplyResult
      }
      return serial(req.folder, () => runAs(origin(owner), () => applyProposal(req)))
    },
    'guided:dropProposal': async (owner, folder, proposalId) => serial(folderArg(folder), () => runAs(origin(owner), () => dropProposal(folderArg(folder), proposalId))),
    'guided:clearCheck': async (owner, folder) => serial(folderArg(folder), () => runAs(origin(owner), () => clearCheck(folderArg(folder)))),
    // ---- 0.58.0 (docs/guided-writing-design.md 13)
    'guided:setChapterScenes': async (owner, raw) => {
      const req = checkChapterScenesRequest(raw)
      return serial(req.folder, () => runAs(origin(owner), () => setChapterScenes(req)))
    },
    // ---- 0.59.0 (docs/guided-writing-design.md 14)
    'guided:saveActGuide': async (owner, raw) => {
      const req = checkSaveActGuideRequest(raw)
      return serial(req.folder, () => runAs(origin(owner), () => saveActGuide(req)))
    },
    // ---- S3 (docs/guided-writing-design.md 11.3)
    // Reads write nothing and take no queue (11.2); every changing call runs on the per-project queue, as the caller.
    'guided:scenes': async (_owner, folder) => scenes.list(folderArg(folder)),
    'guided:scene': async (_owner, folder, sceneId) => scenes.view(folderArg(folder), sceneIdArg(sceneId)),
    'guided:writeScene': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.writeScene(r.folder, r.sceneId, r.planId, r.shown)),
    'guided:savePlan': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.savePlan(r.folder, r.sceneId, r.basePlanId, r.plan)),
    'guided:saveVersion': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.saveVersion(r.folder, r.sceneId, r.baseVersionId, r.text)),
    'guided:selectVersion': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.selectVersion(r.folder, r.sceneId, r.versionId)),
    'guided:decideChange': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.decideChange(r.folder, r.sceneId, r.changeId, r.accepted)),
    'guided:importFile': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.importFile(r.folder, r.sceneId, r.fileHash)),
    'guided:backToPlan': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.backToPlan(r.folder, r.sceneId, r.versionId)),
    'guided:approve': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.approve(r.folder, r.sceneId, r.versionId, r.textHash, r.force === true)),
    'guided:stopContinuity': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.stopContinuity(r.folder, r.sceneId, r.approvalId)),
    // ---- S4 phase 1 (docs/guided-writing-design.md 12.3, 12.4)
    'guided:reopen': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.reopen(r.folder, r.sceneId, r.approvalId, r.fileHash)),
    'guided:cancelReopen': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.cancelReopen(r.folder, r.sceneId, r.approvalId)),
    'guided:updateContinuity': async (owner, raw) => sceneCall(owner, raw, (r) => scenes.updateContinuity(r.folder, r.sceneId, r.approvalId, r.fileHash)),
    'guided:supersededRecord': async (_owner, folder, sceneId, approvalId) => scenes.supersededRecord(folderArg(folder), sceneIdArg(sceneId), approvalId),
    // ---- S4 phase 2: the book (docs/guided-writing-design.md 12.7). guided:book reads; exportBook and bookText run on
    // the project's serial queue (no Reopen or Approve of the project lands halfway through their read of the scenes).
    'guided:book': async (_owner, folder) => bookPreview(bookDeps, folderArg(folder)),
    'guided:exportBook': async (owner, raw) => bookCall(owner, raw, (root) => exportBook(bookDeps, root, raw, owner !== WINDOW_OWNER)),
    'guided:bookText': async (owner, raw) => bookCall(owner, raw, (root) => bookText(bookDeps, root, raw, owner !== WINDOW_OWNER)),
    // Phase 2 (docs/guided-writing-design.md 11.9): the jobs, streaming catch-up, and Undo and Edit of items.
    'guided:versionText': async (_owner, folder, sceneId, versionId, from) => {
      const f = resolve(folderArg(folder))
      const s = sceneIdArg(sceneId)
      if (typeof versionId !== 'string' || !/^v-[a-z0-9]{10}$/.test(versionId)) throw new Error('The version is missing.')
      const start = from === undefined || from === null ? 0 : from
      if (typeof start !== 'number' || !Number.isInteger(start) || start < 0) throw new Error('The offset is not valid.')
      await novel.projectState(f)
      // A draft streaming this version answers from its buffer (live); else the file (.md, or a leftover .part).
      const live = sceneRuns?.liveText(f, s, versionId) ?? null
      if (live !== null) return { text: live.slice(Math.min(start, live.length)), from: Math.min(start, live.length), length: live.length, live: true, textHash: null }
      const v = await readVersionFile(f, s, versionId)
      if (!v) throw new Error('That version is not there.')
      const at = Math.min(start, v.text.length)
      return { text: v.text.slice(at), from: at, length: v.text.length, live: false, textHash: v.part ? null : guidedTextHash(v.text) }
    },
    'guided:sceneJob': async (owner, req) => {
      const jobs = jobsOrRefuse()
      if (!isRecord(req)) return { ok: false, reason: 'error', error: 'The request is missing.' } satisfies GuidedSceneResult
      let folder: string
      try {
        folder = folderArg(req.folder)
        sceneIdArg(req.sceneId)
      } catch (e) {
        return { ok: false, reason: 'error', error: errText(e) } satisfies GuidedSceneResult
      }
      return serial(folder, () => runAs(origin(owner), () => jobs.request({ ...req, folder })))
    },
    'guided:sceneJobs': async (_owner, folder) => jobsOrRefuse().list(folderArg(folder)),
    'guided:replyText': async (_owner, folder, sceneId, replyId) => {
      const f = resolve(folderArg(folder))
      const s = sceneIdArg(sceneId)
      if (typeof replyId !== 'string' || !/^r-[a-z0-9]{10}$/.test(replyId)) throw new Error('The reply is missing.')
      await novel.projectState(f)
      const r = await readReplyFile(f, s, replyId)
      if (!r) throw new Error('That reply is not kept any more.')
      return r
    },
    'guided:undoItem': async (owner, raw) => {
      jobsOrRefuse()
      return sceneCall(owner, raw, (r) => scenes.undoItem(r.folder, r.sceneId, r.approvalId, r.itemId, r.itemRev))
    },
    'guided:editItem': async (owner, raw) => {
      jobsOrRefuse()
      return sceneCall(owner, raw, (r) => scenes.editItem(r.folder, r.sceneId, r.approvalId, r.itemId, r.itemRev, r.value))
    }
  }
}
