import type { BibleEntry, NovelChapter, NovelOutline, NovelProjectState } from '@shared/novel'
import { findChapter } from '@shared/novelOutline'
import {
  GUIDED_PLAN_LIMITS,
  guidedSizeProblem,
  isGuidedRefusal,
  type GuidedApplyRequest,
  type GuidedChaptersProposal,
  type GuidedOpenTarget,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedPlanJobRequest,
  type GuidedPlannedChapter,
  type GuidedPlannedScene,
  type GuidedProposal,
  type GuidedRedoProposal,
  type GuidedSceneRange,
  type GuidedScenesProposal,
  type GuidedStory,
  type GuidedTemplateId
} from '@shared/guided'
import { chapterKey, chapterPlanState, chapterSceneRange, sceneRangeFromFields, sceneRangeLabel, storySize, type GuidedChapterState, type GuidedStorySize } from '@shared/guidedPlan'
import { errorMessage } from './format'

// The pure part of the phone's chapter guide (guided writing S2, design section 10): proposal card edits, the Accept
// requests, chapter actions, job text, Fix it routing. The phone never builds plan ops: the computer does that when it
// gets an Accept (guided:applyProposal).

export const PLAN_UPDATE_MESSAGE = 'Update RulZ LLM Suite on the computer to plan chapters.'

/** What the phone shows for a refusal of a plan channel: an S1 computer does not know them. */
export function planError(e: unknown): string {
  const message = errorMessage(e)
  return isGuidedRefusal(message) ? PLAN_UPDATE_MESSAGE : message
}

/** An S1 computer sends neither `plan` nor `planDamaged` in guided:get. */
export function planUnsupported(got: { plan?: unknown; planDamaged?: unknown }): boolean {
  return got.plan === undefined && got.planDamaged === undefined
}

export const sameFolder = (a: string, b: string): boolean => a.replace(/\\/g, '/').toLowerCase() === b.replace(/\\/g, '/').toLowerCase()

// ---------------------------------------------------------------------------------------------
// Card edits (they stay on the phone until Accept)
// ---------------------------------------------------------------------------------------------

export type ProposalEdit = { kind: 'chapters'; chapters: GuidedPlannedChapter[] } | { kind: 'scenes'; scenes: GuidedPlannedScene[] }

/** A copy of the list with the item at `index` moved one place; the same order when it cannot move. */
export function moveItem<T>(list: readonly T[], index: number, step: -1 | 1): T[] {
  const to = index + step
  const out = [...list]
  if (index < 0 || index >= out.length || to < 0 || to >= out.length) return out
  const [item] = out.splice(index, 1)
  out.splice(to, 0, item)
  return out
}

export function removeItem<T>(list: readonly T[], index: number): T[] {
  return list.filter((_, i) => i !== index)
}

export function patchItem<T>(list: readonly T[], index: number, patch: Partial<T>): T[] {
  return list.map((item, i) => (i === index ? { ...item, ...patch } : item))
}

/** Ticks or unticks a bible entry in a scene's "present" list. */
export function togglePresent(present: readonly string[], id: string): string[] {
  return present.includes(id) ? present.filter((p) => p !== id) : [...present, id]
}

/** The proposal in the plan with this id, whatever its kind. */
export function findProposal(plan: GuidedPlanFile | null, id: string): GuidedProposal | null {
  if (!plan) return null
  if (plan.chapters?.id === id) return plan.chapters
  return plan.redo.find((p) => p.id === id) ?? plan.scenes.find((p) => p.id === id) ?? null
}

/** Whether the edited cards differ from the proposal as the model wrote it. */
export function isEdited(proposal: GuidedProposal | null, edit: ProposalEdit | undefined): boolean {
  if (!proposal || !edit) return false
  if (proposal.kind === 'chapters' && edit.kind === 'chapters') return JSON.stringify(proposal.chapters) !== JSON.stringify(edit.chapters)
  if (proposal.kind === 'scenes' && edit.kind === 'scenes') return JSON.stringify(proposal.scenes) !== JSON.stringify(edit.scenes)
  return false
}

export function chaptersProblem(chapters: readonly GuidedPlannedChapter[]): string | null {
  const L = GUIDED_PLAN_LIMITS
  if (chapters.length === 0) return 'Keep at least one chapter, or reject the plan.'
  if (chapters.length > L.chapters) return `A plan can add at most ${L.chapters} chapters.`
  for (const c of chapters) {
    if (c.title.trim() === '') return 'Every chapter needs a title.'
    if (c.title.length > L.title) return `A chapter title can be at most ${L.title} characters.`
    if (c.act.length > L.title) return `An act label can be at most ${L.title} characters.`
    if (c.summary.length > L.synopsis) return `A synopsis can be at most ${L.synopsis.toLocaleString('en-US')} characters.`
  }
  return null
}

export function scenesProblem(scenes: readonly GuidedPlannedScene[]): string | null {
  const L = GUIDED_PLAN_LIMITS
  if (scenes.length === 0) return 'Keep at least one scene, or reject the list.'
  if (scenes.length > L.scenes) return `A chapter's list can have at most ${L.scenes} scenes.`
  for (const s of scenes) {
    if (s.title.trim() === '') return 'Every scene needs a title.'
    if (s.title.length > L.title) return `A scene title can be at most ${L.title} characters.`
    if (s.beats.length > L.beats) return `The beats of a scene can be at most ${L.beats.toLocaleString('en-US')} characters.`
  }
  return null
}

/** The Accept request for a chapters proposal: the edited cards, in order; removed ones are left out. */
export function chaptersApply(folder: string, proposal: GuidedChaptersProposal, chapters: readonly GuidedPlannedChapter[]): GuidedApplyRequest {
  return { folder, proposalId: proposal.id, kind: 'chapters', chapters: chapters.map((c) => ({ ...c })) }
}

export function redoApply(folder: string, proposal: GuidedRedoProposal): GuidedApplyRequest {
  return { folder, proposalId: proposal.id, kind: 'redo', chapter: { ...proposal.chapter } }
}

/** `force` is "Replace anyway", sent only after a conflict answer that had canForce. */
export function scenesApply(folder: string, proposal: GuidedScenesProposal, scenes: readonly GuidedPlannedScene[], force = false): GuidedApplyRequest {
  const req: GuidedApplyRequest = { folder, proposalId: proposal.id, kind: 'scenes', scenes: scenes.map((s) => ({ ...s, present: [...s.present], missingPresent: [...s.missingPresent] })) }
  if (force) req.force = true
  return req
}

/** The Accept request for a proposal with the author's edits, or the reason it cannot be sent. */
export function applyRequest(folder: string, proposal: GuidedProposal, edit: ProposalEdit | undefined, force = false): { request: GuidedApplyRequest } | { problem: string } {
  if (proposal.kind === 'chapters') {
    const list = edit?.kind === 'chapters' ? edit.chapters : proposal.chapters
    const problem = chaptersProblem(list)
    return problem ? { problem } : { request: chaptersApply(folder, proposal, list) }
  }
  if (proposal.kind === 'scenes') {
    const list = edit?.kind === 'scenes' ? edit.scenes : proposal.scenes
    const problem = scenesProblem(list)
    return problem ? { problem } : { request: scenesApply(folder, proposal, list, force) }
  }
  return { request: redoApply(folder, proposal) }
}

/** Names the model used that match no bible entry, each once (the card offers Add character for them). */
export function missingNames(scene: Pick<GuidedPlannedScene, 'missingPov' | 'missingPresent'>): string[] {
  const out: string[] = []
  for (const name of [scene.missingPov, ...scene.missingPresent]) {
    const n = (name ?? '').trim()
    if (n && !out.includes(n)) out.push(n)
  }
  return out
}

/** The characters of the bible, for the point-of-view picker and the "present" chips. */
export function characterOptions(bible: readonly BibleEntry[]): { id: string; name: string }[] {
  return bible.filter((e) => e.kind === 'character').map((e) => ({ id: e.id, name: e.name }))
}

/** The notes a scene-list card shows (design 10.4). */
export function sceneListNotes(proposal: GuidedScenesProposal, outline: NovelOutline): { replaces: string | null; changed: boolean; stale: string | null } {
  const n = proposal.replace.length
  const found = findChapter(outline, proposal.chapterId)
  return {
    replaces: n > 0 ? `Replaces ${n} planned scene${n === 1 ? '' : 's'} (they go to the project trash).` : null,
    changed: found !== null && chapterKey(found.chapter) !== proposal.basis.chapterKey,
    stale: proposal.staleBasis
  }
}

// ---------------------------------------------------------------------------------------------
// Chapters and what can be done with them
// ---------------------------------------------------------------------------------------------

export interface ChapterInfo {
  chapter: NovelChapter
  index: number
  state: GuidedChapterState
  /** Scene lists wait for approval (the "List waiting" chip); never changes the state. */
  pending: GuidedScenesProposal | null
  redo: GuidedRedoProposal | null
  /** Words in the written scenes. */
  words: number
}

export const STATE_LABELS: Record<GuidedChapterState, string> = { written: 'Written', blank: 'Empty', planned: 'Planned', unplanned: 'Not planned' }

export function chapterInfos(state: Pick<NovelProjectState, 'outline' | 'words'>, plan: GuidedPlanFile | null, drafted?: ReadonlySet<string>): ChapterInfo[] {
  return state.outline.chapters.map((chapter, index) => ({
    chapter,
    index,
    // S3: a scene with a version or an approval counts as written for the chapter lock (summary.drafted).
    state: chapterPlanState(chapter, state.words, drafted),
    pending: plan?.scenes.find((p) => p.chapterId === chapter.id) ?? null,
    redo: plan?.redo.find((p) => p.chapterId === chapter.id) ?? null,
    words: chapter.scenes.reduce((sum, s) => sum + (state.words[`manuscript/${s.file}`] ?? 0), 0)
  }))
}

/** A chapter with written scenes is changed in the Editor: no redo, no scene planning (owner's rule). */
export const canRedo = (info: Pick<ChapterInfo, 'state'>): boolean => info.state !== 'written'
export const canPlanScenes = (info: Pick<ChapterInfo, 'state'>): boolean => info.state !== 'written'

export function writtenNote(info: ChapterInfo): string {
  return `Chapter ${info.index + 1} already has written scenes; plan the rest in the Editor.`
}

/** The chapters Plan all remaining would plan: not blank, nothing written, no planned scenes, no waiting list. */
export function remainingChapters(infos: readonly ChapterInfo[]): ChapterInfo[] {
  return infos.filter((i) => i.state === 'unplanned' && i.pending === null)
}

export function removeAsk(info: ChapterInfo): string {
  const scenes = info.chapter.scenes.length
  const words = info.words > 0 ? ` It has ${info.words.toLocaleString('en-US')} written words.` : ''
  return `The chapter and its ${scenes} scene${scenes === 1 ? '' : 's'} go to the project trash on the computer. You can restore them from Trash.${words}`
}

export function pendingMessage(n: number): string | null {
  if (n <= 0) return null
  return n === 1 ? '1 proposal waits for your approval.' : `${n} proposals wait for your approval.`
}

// ---------------------------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------------------------

export const isPlanJobRunning = (job: GuidedPlanJob): boolean => ['queued', 'waiting', 'writing'].includes(job.status)

export function planJobTitle(job: GuidedPlanJob): string {
  if (job.status === 'queued') return 'Waiting for the computer…'
  if (job.status === 'waiting') return 'Waiting for the model…'
  if (job.kind === 'planAll' && job.progress && job.progress.of > 0) return `Chapter ${Math.min(job.progress.done + 1, job.progress.of)} of ${job.progress.of}`
  if (job.kind === 'planChapters') return 'Planning chapters…'
  if (job.kind === 'redoChapter') return 'Redoing the chapter…'
  if (job.kind === 'storyCheck') return 'Checking your story…'
  return 'Planning scenes…'
}

const clampInt = (n: number, min: number, max: number): number => Math.max(min, Math.min(max, Math.round(Number.isFinite(n) ? n : min)))
export const clampNote = (note: string): string => note.trim().slice(0, GUIDED_PLAN_LIMITS.note)

export function planChaptersRequest(folder: string, count: number, note: string): GuidedPlanJobRequest {
  return { kind: 'planChapters', folder, count: clampInt(count, 1, GUIDED_PLAN_LIMITS.chapters), note: clampNote(note) }
}
export function planScenesRequest(folder: string, chapterId: string, count: number, note: string): GuidedPlanJobRequest {
  return { kind: 'planScenes', folder, chapterId, count: clampInt(count, 1, GUIDED_PLAN_LIMITS.scenes), note: clampNote(note) }
}
export function planAllRequest(folder: string, note: string): GuidedPlanJobRequest {
  return { kind: 'planAll', folder, note: clampNote(note) }
}
/** The note is required; null when it is empty. */
export function redoRequest(folder: string, chapterId: string, note: string): GuidedPlanJobRequest | null {
  const n = clampNote(note)
  return n === '' ? null : { kind: 'redoChapter', folder, chapterId, note: n }
}
export const checkRequest = (folder: string): GuidedPlanJobRequest => ({ kind: 'storyCheck', folder })

/**
 * A chapter's scene range for the chapter guide: its own, else the story's. Null (no line) on a computer without scene
 * ranges, and while the plan is missing or damaged (the chapter's own range may be in the unreadable file).
 */
export function chapterRangeView(
  sceneRanges: boolean,
  plan: GuidedPlanFile | null,
  damaged: string | null,
  story: GuidedStory | null,
  chapterId: string
): ReturnType<typeof chapterSceneRange> | null {
  return sceneRanges && plan !== null && !damaged ? chapterSceneRange(plan, story?.setup ?? { length: 'novel' }, chapterId) : null
}

/**
 * The count typed in a Plan sheet: a whole number within the size limits, or the sentence that names them. Never
 * clamped: a number out of range disables the Plan button instead.
 */
export function planCountFromText(key: 'chapters' | 'scenesPerChapter', text: string): { count: number } | { problem: string } {
  const t = text.trim()
  const n = /^\d{1,9}$/.test(t) ? Number(t) : null
  const problem = guidedSizeProblem(key, n === null ? Number.NaN : n)
  return problem || n === null ? { problem: problem ?? guidedSizeProblem(key, Number.NaN)! } : { count: n }
}

/** Plan scenes for one run with a range (computers that know `sceneRanges`). The range is sent as it is, never clamped. */
export function planScenesRangeRequest(folder: string, chapterId: string, range: GuidedSceneRange, note: string): GuidedPlanJobRequest {
  return { kind: 'planScenes', folder, chapterId, range: { min: range.min, max: range.max }, note: clampNote(note) }
}

/** Plan scenes with neither count nor range: the computer uses the chapter's own range or the story's. */
export function planScenesDefaultRequest(folder: string, chapterId: string, note: string): GuidedPlanJobRequest {
  return { kind: 'planScenes', folder, chapterId, note: clampNote(note) }
}

/**
 * Try again / Plan again for a scenes proposal: the range it was asked with when it has one and the computer knows
 * `sceneRanges`; else today's exact count (the list's length, or `listLength` when the list was edited).
 */
export function scenesRetryRequest(folder: string, proposal: GuidedScenesProposal, sceneRanges: boolean, listLength = proposal.scenes.length): GuidedPlanJobRequest {
  if (sceneRanges && proposal.range) return planScenesRangeRequest(folder, proposal.chapterId, proposal.range, proposal.note)
  return planScenesRequest(folder, proposal.chapterId, Math.max(1, listLength), proposal.note)
}

/** Try again: the same job with the same count (or range) and note. */
export function repeatRequest(folder: string, proposal: GuidedProposal, sceneRanges = false): GuidedPlanJobRequest | null {
  if (proposal.kind === 'chapters') return planChaptersRequest(folder, Math.max(1, proposal.chapters.length), proposal.note)
  if (proposal.kind === 'scenes') return scenesRetryRequest(folder, proposal, sceneRanges)
  return redoRequest(folder, proposal.chapterId, proposal.note)
}

/** The line under Plan all remaining when the computer knows scene ranges: each chapter's own range, else the story's. */
export function planAllRangeLine(story: GuidedStory | null): string {
  return `Each chapter uses its own scene range, or the story's (${sceneRangeLabel(planDefaults(story).sceneRange).toLowerCase()}).`
}

/** Plan scenes sheet, range mode: what the request carries for the From / To text. Both empty sends neither (chapter's or story's). */
export function planScenesFromFields(folder: string, chapterId: string, from: string, to: string, note: string): GuidedPlanJobRequest | { problem: string } {
  const r = sceneRangeFromFields(from, to)
  if ('problem' in r) return r
  return r.range ? planScenesRangeRequest(folder, chapterId, r.range, note) : planScenesDefaultRequest(folder, chapterId, note)
}

/** The numbers the Plan sheets start with: the story size (the sheet may change them for one run). */
export function planDefaults(story: GuidedStory | null): GuidedStorySize {
  return storySize(story?.setup ?? { length: 'novel' })
}

// ---------------------------------------------------------------------------------------------
// Fix it and Open
// ---------------------------------------------------------------------------------------------

export type GuidedRoute =
  | { screen: 'overview'; fieldId: string | null }
  | { screen: 'style'; fieldId: string | null }
  | { screen: 'entry'; template: GuidedTemplateId; entryId: string; fieldId: string | null }
  | { screen: 'list'; template: GuidedTemplateId }
  | { screen: 'guide'; chapterId: string | null; sceneId: string | null; action: 'planChapters' | 'planScenes' | null }

/** Where a Fix it or Open button goes. */
export function routeFor(target: GuidedOpenTarget): GuidedRoute {
  if (target.kind === 'wizard') {
    if (target.template === 'overview') return { screen: 'overview', fieldId: target.fieldId }
    if (target.template === 'style') return { screen: 'style', fieldId: target.fieldId }
    if (target.entryId) return { screen: 'entry', template: target.template, entryId: target.entryId, fieldId: target.fieldId }
    return { screen: 'list', template: target.template }
  }
  if (target.kind === 'list') return { screen: 'list', template: target.template }
  if (target.kind === 'chapter') return { screen: 'guide', chapterId: target.chapterId, sceneId: null, action: target.action }
  return { screen: 'guide', chapterId: target.chapterId, sceneId: target.sceneId, action: null }
}

export function findingLabel(kind: 'gap' | 'contradiction'): string {
  return kind === 'gap' ? 'Gap' : 'Contradiction'
}

export const START_BLOCKED_MESSAGE = 'Finish the items above first.'
