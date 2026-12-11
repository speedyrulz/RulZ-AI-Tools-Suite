// Guided writing S2, desktop: the pure rules behind the chapter guide screens (card edits, Accept requests, what an answer
// means, row states, Fix it routing, Plan dialog defaults). No IPC, no React, so the stores and the tests share them.
// Design: docs/guided-writing-design.md, sections 10.2 to 10.5.
import type { NovelChapter, NovelOutline, NovelScene } from '@shared/novel'
import {
  GUIDED_PLAN_LIMITS,
  type GuidedApplyRequest,
  type GuidedApplyResult,
  type GuidedChapterText,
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
  type GuidedSetup,
  type GuidedTemplateId
} from '@shared/guided'
import {
  chapterKey,
  chapterPlanState,
  chapterSceneRange,
  sceneRangeFromFields,
  sceneRangeLabel,
  sceneRangeText,
  storySize,
  type GuidedChapterState,
  type GuidedReadiness
} from '@shared/guidedPlan'
import { isBlankChapter } from '@shared/novelOutline'
import type { GuidedSceneText } from './guidedForm'

// ---------------------------------------------------------------------------------------------
// Card edits (10.4): the edits live on the screen until Accept; plan.json keeps the proposal as the model wrote it
// ---------------------------------------------------------------------------------------------

/** What a card shows once the author has changed it. No entry for a proposal = shown as written. */
export type ProposalEdit =
  | { kind: 'chapters'; items: GuidedPlannedChapter[] }
  | { kind: 'scenes'; items: GuidedPlannedScene[] }
  | { kind: 'redo'; chapter: GuidedChapterText }

/** The proposal as the model wrote it, as an edit. */
export function editOf(p: GuidedProposal): ProposalEdit {
  if (p.kind === 'chapters') return { kind: 'chapters', items: p.chapters.map((c) => ({ ...c })) }
  if (p.kind === 'scenes') return { kind: 'scenes', items: p.scenes.map((s) => ({ ...s, present: [...s.present], missingPresent: [...s.missingPresent] })) }
  return { kind: 'redo', chapter: { ...p.chapter } }
}

/** What a card shows: the author's edit if there is one, else the proposal. */
export function shownEdit(p: GuidedProposal, edit: ProposalEdit | undefined): ProposalEdit {
  return edit && edit.kind === p.kind ? edit : editOf(p)
}

/** True when the edit differs from the proposal (a change that would be lost on leaving). */
export function isEdited(p: GuidedProposal, edit: ProposalEdit | undefined): boolean {
  return !!edit && edit.kind === p.kind && JSON.stringify(edit) !== JSON.stringify(editOf(p))
}

/** A copy of the list with the item at `index` moved one place (dir -1 up, 1 down). Out of range: unchanged. */
export function moveCard<T>(items: T[], index: number, dir: -1 | 1): T[] {
  const to = index + dir
  if (index < 0 || index >= items.length || to < 0 || to >= items.length) return items
  const out = [...items]
  ;[out[index], out[to]] = [out[to], out[index]]
  return out
}

/** A copy of the list without the item at `index`. */
export function removeCard<T>(items: T[], index: number): T[] {
  return index < 0 || index >= items.length ? items : items.filter((_, i) => i !== index)
}

export function editChapterCard(items: GuidedPlannedChapter[], key: string, patch: Partial<Pick<GuidedPlannedChapter, 'title' | 'act' | 'summary'>>): GuidedPlannedChapter[] {
  return items.map((c) => (c.key === key ? { ...c, ...patch } : c))
}

export function editSceneCard(items: GuidedPlannedScene[], key: string, patch: Partial<Pick<GuidedPlannedScene, 'title' | 'beats' | 'pov' | 'present' | 'targetWords'>>): GuidedPlannedScene[] {
  return items.map((s) => (s.key === key ? { ...s, ...patch } : s))
}

/** Picking a point of view clears the "not in the story bible" name for it. */
export function setScenePov(items: GuidedPlannedScene[], key: string, pov: string | null): GuidedPlannedScene[] {
  return items.map((s) => (s.key === key ? { ...s, pov, missingPov: null } : s))
}

/** Adds or removes one character from who is present. */
export function togglePresent(items: GuidedPlannedScene[], key: string, entryId: string): GuidedPlannedScene[] {
  return items.map((s) => {
    if (s.key !== key) return s
    return { ...s, present: s.present.includes(entryId) ? s.present.filter((id) => id !== entryId) : [...s.present, entryId] }
  })
}

/** The names a scene card says are not in the story bible, each once. */
export function missingNames(scene: Pick<GuidedPlannedScene, 'missingPov' | 'missingPresent'>): string[] {
  const out: string[] = []
  for (const n of [scene.missingPov, ...scene.missingPresent]) {
    const name = (n ?? '').trim()
    if (name && !out.some((o) => o.toLowerCase() === name.toLowerCase())) out.push(name)
  }
  return out
}

// ---------------------------------------------------------------------------------------------
// Accept (10.2)
// ---------------------------------------------------------------------------------------------

/** A sentence when the edited card cannot be accepted yet, else null. Main checks the same limits again. */
export function applyProblem(p: GuidedProposal, edit: ProposalEdit | undefined): string | null {
  const e = shownEdit(p, edit)
  const L = GUIDED_PLAN_LIMITS
  if (e.kind === 'chapters') {
    if (e.items.length === 0) return 'Keep at least one chapter, or reject the plan.'
    if (e.items.length > L.chapters) return `A plan can add at most ${L.chapters} chapters.`
    if (e.items.some((c) => c.title.trim() === '')) return 'Every chapter needs a title.'
    if (e.items.some((c) => c.title.length > L.title || c.act.length > L.title)) return `A title or act is longer than ${L.title} characters.`
    if (e.items.some((c) => c.summary.length > L.synopsis)) return `A synopsis is longer than ${L.synopsis.toLocaleString('en-US')} characters.`
    return null
  }
  if (e.kind === 'scenes') {
    if (e.items.length === 0) return 'Keep at least one scene, or reject the list.'
    if (e.items.length > L.scenes) return `A chapter's list can have at most ${L.scenes} scenes.`
    if (e.items.some((s) => s.title.trim() === '')) return 'Every scene needs a title.'
    if (e.items.some((s) => s.title.length > L.title)) return `A scene title is longer than ${L.title} characters.`
    if (e.items.some((s) => s.beats.length > L.beats)) return `The beats of a scene are longer than ${L.beats.toLocaleString('en-US')} characters.`
    return null
  }
  if (e.chapter.title.trim() === '') return 'The chapter needs a title.'
  if (e.chapter.title.length > L.title || e.chapter.act.length > L.title) return `A title or act is longer than ${L.title} characters.`
  if (e.chapter.summary.length > L.synopsis) return `The synopsis is longer than ${L.synopsis.toLocaleString('en-US')} characters.`
  return null
}

/** The `guided:applyProposal` request for a card: the edited content, in order, removed cards left out. `force` = Replace anyway. */
export function applyRequest(folder: string, p: GuidedProposal, edit: ProposalEdit | undefined, opts: { force?: boolean } = {}): GuidedApplyRequest {
  const e = shownEdit(p, edit)
  if (e.kind === 'chapters') return { folder, proposalId: p.id, kind: 'chapters', chapters: e.items.map((c) => ({ ...c, title: c.title.trim(), act: c.act.trim() })) }
  if (e.kind === 'scenes') {
    const req: GuidedApplyRequest = { folder, proposalId: p.id, kind: 'scenes', scenes: e.items.map((s) => ({ ...s, title: s.title.trim() })) }
    if (opts.force) req.force = true
    return req
  }
  return { folder, proposalId: p.id, kind: 'redo', chapter: { title: e.chapter.title.trim(), act: e.chapter.act.trim(), summary: e.chapter.summary } }
}

export interface ApplyNote {
  tone: 'danger' | 'warn' | 'info'
  text: string
  /** Replace anyway is possible (scene lists only). */
  canForce: boolean
}

export interface ApplyOutcome {
  /** The proposal is gone from the plan (accepted, or already dealt with elsewhere): drop the card's edits. */
  done: boolean
  /** Read the plan and the outline again. */
  reload: boolean
  /** Shown on the card; null when there is nothing to say. */
  note: ApplyNote | null
  /** Notes worth showing after an accepted plan (names left out, scenes kept because they have words now). */
  warnings: string[]
}

/** What an Accept answer means for the card. A conflict keeps the card (and its edits) and offers Replace anyway only when canForce. */
export function applyOutcome(r: GuidedApplyResult): ApplyOutcome {
  if (r.ok) return { done: true, reload: true, note: null, warnings: r.warnings }
  if (r.reason === 'gone') return { done: true, reload: true, note: { tone: 'info', text: 'This plan was already accepted or rejected on another screen.', canForce: false }, warnings: [] }
  if (r.reason === 'conflict') return { done: false, reload: true, note: { tone: 'warn', text: r.message, canForce: r.canForce }, warnings: [] }
  return { done: false, reload: false, note: { tone: 'danger', text: r.error, canForce: false }, warnings: [] }
}

/** Card sentences of a scene list: what it replaces, a changed chapter, a stale basis. */
export function scenesCardNotes(p: GuidedScenesProposal, chapter: NovelChapter | null): string[] {
  const out: string[] = []
  if (p.replace.length > 0) {
    out.push(p.replace.length === 1 ? 'Replaces 1 planned scene (it goes to the project trash).' : `Replaces ${p.replace.length} planned scenes (they go to the project trash).`)
  }
  if (chapter && chapterKey(chapter) !== p.basis.chapterKey) out.push('The chapter changed after this list was made.')
  if (p.staleBasis) out.push(p.staleBasis)
  return out
}

// ---------------------------------------------------------------------------------------------
// Chapter rows (10.4)
// ---------------------------------------------------------------------------------------------

export interface ChapterRowInfo {
  chapter: NovelChapter
  /** 0-based. */
  index: number
  state: GuidedChapterState
  /** Words written in the chapter's scenes. */
  words: number
  /** A scene list waits for approval ("List waiting"). */
  pending: GuidedScenesProposal | null
  redo: GuidedRedoProposal | null
  /** Redo with a note and Plan scenes are offered only while no scene of the chapter has words. */
  canRedo: boolean
  canPlanScenes: boolean
  /** Why they are not offered, for a tooltip; null when they are. */
  lockedReason: string | null
}

export function sceneWords(scene: Pick<NovelScene, 'file'>, words: Record<string, number>): number {
  return words[`manuscript/${scene.file}`] ?? 0
}

export function chapterWords(chapter: NovelChapter, words: Record<string, number>): number {
  return chapter.scenes.reduce((n, s) => n + sceneWords(s, words), 0)
}

export function chapterRows(outline: NovelOutline, words: Record<string, number>, plan: GuidedPlanFile | null): ChapterRowInfo[] {
  return outline.chapters.map((chapter, index) => {
    const state = chapterPlanState(chapter, words)
    const written = state === 'written'
    return {
      chapter,
      index,
      state,
      words: chapterWords(chapter, words),
      pending: plan?.scenes.find((p) => p.chapterId === chapter.id) ?? null,
      redo: plan?.redo.find((p) => p.chapterId === chapter.id) ?? null,
      canRedo: !written,
      canPlanScenes: !written,
      lockedReason: written ? `Chapter ${index + 1} already has written scenes; plan the rest in the Editor.` : null
    }
  })
}

/** The chapters Plan all remaining would plan: not blank, nothing written, no planned scenes, no scene list waiting. */
export function remainingToPlan(outline: NovelOutline, words: Record<string, number>, plan: GuidedPlanFile | null): NovelChapter[] {
  return outline.chapters.filter((c) => chapterPlanState(c, words) === 'unplanned' && !plan?.scenes.some((p) => p.chapterId === c.id))
}

export const STATE_LABELS: Record<GuidedChapterState, string> = {
  written: 'Written',
  blank: 'Empty',
  planned: 'Planned',
  unplanned: 'Not planned'
}

/** The sentences of the confirm dialog before a chapter or scene goes to the project trash; names the written words. */
export function removeText(kind: 'chapter' | 'scene', label: string, writtenWords: number): string[] {
  const out = [`"${label}" moves to the project trash. You can bring it back from Trash in the project menu.`]
  if (writtenWords > 0) out.push(`It has ${writtenWords.toLocaleString('en-US')} written ${writtenWords === 1 ? 'word' : 'words'}.`)
  if (kind === 'chapter') out.push('Its scenes go with it.')
  return out
}

// ---------------------------------------------------------------------------------------------
// Plan dialogs (10.3)
// ---------------------------------------------------------------------------------------------

export type PlanDialogKind = 'chapters' | 'scenes' | 'all' | 'redo'

export interface PlanDialog {
  kind: PlanDialogKind
  chapterId: string | null
}

export const PLAN_COUNT_LIMITS = { chapters: [1, 100], scenes: [1, 12] } as const

/**
 * The numbers a Plan dialog starts with. Plan chapters: the story size's chapters, or what is still missing when there are
 * chapters already (at least 1). Plan scenes: the chapter's scene range (its own, else the story's), and Plan all remaining:
 * the story's; `count` is that range's min. The author may change a number for that one run; it is not saved to the setup.
 * `plan` is plan.json (the chapters' own ranges); without it a chapter reads as using the story's.
 */
export function dialogPrefill(
  dialog: PlanDialog,
  setup: GuidedSetup,
  outline: NovelOutline,
  words: Record<string, number>,
  plan: Pick<GuidedPlanFile, 'chapterScenes'> | null = null
): { count: number; range?: GuidedSceneRange } {
  const size = storySize(setup)
  if (dialog.kind === 'chapters') {
    const have = outline.chapters.filter((c) => !isBlankChapter(c, words)).length
    return { count: Math.max(1, Math.min(PLAN_COUNT_LIMITS.chapters[1], have > 0 ? size.chapters - have : size.chapters)) }
  }
  const range = dialog.kind === 'scenes' && dialog.chapterId ? chapterSceneRange(plan, setup, dialog.chapterId).range : size.sceneRange
  return { count: range.min, range }
}

/** The whole number a count field's text means, or null when it is empty or not one (never clamped). */
export function countFromText(text: string): number | null {
  const t = text.trim()
  return /^\d+$/.test(t) ? Number(t) : null
}

/**
 * A sentence when the dialog cannot start yet, else null. `value` is the typed count (Plan chapters; null = not a whole
 * number) or, for Plan scenes, the From / To text. The number is never clamped: out of range gives the sentence.
 */
export function dialogProblem(dialog: PlanDialog, value: number | null | GuidedSceneText, note: string): string | null {
  const tooLong = note.length > GUIDED_PLAN_LIMITS.note ? `The note is longer than ${GUIDED_PLAN_LIMITS.note.toLocaleString('en-US')} characters.` : null
  if (dialog.kind === 'redo') return note.trim() === '' ? 'Say what to change about this chapter.' : tooLong
  if (dialog.kind === 'all') return tooLong
  if (dialog.kind === 'scenes') {
    const r = typeof value === 'object' && value !== null ? sceneRangeFromFields(value.from, value.to) : sceneRangeFromFields(value === null ? 'x' : String(value), '')
    if ('problem' in r) return r.problem
    return tooLong
  }
  const [min, max] = PLAN_COUNT_LIMITS.chapters
  const count = typeof value === 'object' ? null : value
  if (count === null || !Number.isInteger(count) || count < min || count > max) return `The number must be a whole number from ${min} to ${max}.`
  return tooLong
}

/**
 * The request to repeat for a job that ended with an error. This window's own request when it has one; otherwise rebuilt
 * from the job. A job carries neither its note nor its count, so only Story check and Plan all remaining (no note) can be
 * rebuilt; for the others null means Retry is not offered.
 */
export function retryRequestOf(job: GuidedPlanJob, known: GuidedPlanJobRequest | undefined): GuidedPlanJobRequest | null {
  if (known) return known
  if (job.kind === 'storyCheck') return { kind: 'storyCheck', folder: job.folder }
  if (job.kind === 'planAll') return { kind: 'planAll', folder: job.folder, note: '' }
  return null
}

/**
 * The planning job a dialog starts. Plan all remaining takes its numbers from the story size on the PC. `value` is the
 * chapter count (Plan chapters) or, for Plan scenes, the range for this run: this client sends `range`, never `count`
 * (a plain number is the exact range n to n); null sends neither, so the PC uses the chapter's or the story's range.
 */
export function dialogRequest(folder: string, dialog: PlanDialog, value: number | GuidedSceneRange | null, note: string): GuidedPlanJobRequest | null {
  const n = note.trim()
  if (dialog.kind === 'chapters') return typeof value === 'number' ? { kind: 'planChapters', folder, count: value, note: n } : null
  if (dialog.kind === 'all') return { kind: 'planAll', folder, note: n }
  if (!dialog.chapterId) return null
  if (dialog.kind === 'scenes') {
    const range = typeof value === 'number' ? { min: value, max: value } : value
    return { kind: 'planScenes', folder, chapterId: dialog.chapterId, note: n, ...(range ? { range: { min: range.min, max: range.max } } : {}) }
  }
  return { kind: 'redoChapter', folder, chapterId: dialog.chapterId, note: n }
}

/** What the Plan all remaining dialog says about the scenes: each chapter uses its own range, else the story's. */
export function planAllScenesText(setup: GuidedSetup | null | undefined): string {
  const story = setup ? sceneRangeText(storySize(setup).sceneRange) : null
  return `Each chapter uses its own scene range, or the story's${story ? ` (${story} scenes)` : ''} when it has none.`
}

/** The chapter row's scenes setting: "Scenes 3-6", marked as the story's when the chapter has no entry of its own. */
export function chapterScenesLine(plan: Pick<GuidedPlanFile, 'chapterScenes'> | null | undefined, setup: GuidedSetup | null | undefined, chapterId: string): { text: string; own: boolean } | null {
  // No plan (missing or damaged): a chapter's own range may sit in the unreadable file, so say nothing.
  if (!setup || !plan) return null
  const { range, own } = chapterSceneRange(plan, setup, chapterId)
  return { text: own ? sceneRangeLabel(range) : `${sceneRangeLabel(range)} (story default)`, own }
}

/** The hint of the chapter's Scenes per chapter form: the range the chapter uses when it has none of its own. */
export function chapterScenesStoryRange(setup: GuidedSetup | null | undefined): GuidedSceneRange | null {
  return setup ? storySize(setup).sceneRange : null
}

export const DIALOG_TITLES: Record<PlanDialogKind, string> = {
  chapters: 'Plan chapters',
  scenes: 'Plan scenes',
  all: 'Plan all remaining',
  redo: 'Redo this chapter'
}

/**
 * Try again repeats the job with the same note and about the same count (the count is not stored with a chapter list).
 * A scene list that records the range it was asked with repeats that `range`; an older one (no `range`) sends `count`.
 */
export function tryAgainRequest(folder: string, p: GuidedProposal): GuidedPlanJobRequest {
  if (p.kind === 'chapters') return { kind: 'planChapters', folder, count: Math.max(1, Math.min(PLAN_COUNT_LIMITS.chapters[1], p.chapters.length)), note: p.note }
  if (p.kind === 'scenes') {
    if (p.range) return { kind: 'planScenes', folder, chapterId: p.chapterId, range: { min: p.range.min, max: p.range.max }, note: p.note }
    return { kind: 'planScenes', folder, chapterId: p.chapterId, count: Math.max(1, Math.min(PLAN_COUNT_LIMITS.scenes[1], p.scenes.length)), note: p.note }
  }
  return { kind: 'redoChapter', folder, chapterId: p.chapterId, note: p.note }
}

// ---------------------------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------------------------

const RUNNING = ['queued', 'waiting', 'writing']
export const isPlanRunning = (job: GuidedPlanJob | null | undefined): boolean => !!job && RUNNING.includes(job.status)

export function activePlanJob(jobs: Record<string, GuidedPlanJob>, folder: string | null, same: (a: string, b: string | null) => boolean): GuidedPlanJob | null {
  return Object.values(jobs).find((j) => isPlanRunning(j) && same(j.folder, folder)) ?? null
}

/** The line shown while a planning job runs: what it does, and for Plan all remaining "Chapter 3 of 8". */
export function planJobLabel(job: GuidedPlanJob, outline: NovelOutline | null): string {
  const waiting = job.status === 'queued' || job.status === 'waiting'
  const chapterNo = (id: string | null): string => {
    const i = id && outline ? outline.chapters.findIndex((c) => c.id === id) : -1
    return i >= 0 ? `chapter ${i + 1}` : 'a chapter'
  }
  // 0.59.0: Suggest acts has its own title (an ellipsis, like the phone's job titles).
  if (job.kind === 'planActs') return `Suggesting acts…${waiting ? ' Waiting for the model.' : ''}`
  let what: string
  if (job.kind === 'planChapters') what = 'Planning the chapters'
  else if (job.kind === 'redoChapter') what = `Redoing ${chapterNo(job.chapterId)}`
  else if (job.kind === 'planScenes') what = `Planning the scenes of ${chapterNo(job.chapterId)}`
  else if (job.kind === 'planAll') {
    what = job.progress ? `Planning scenes: chapter ${Math.min(job.progress.done + 1, job.progress.of)} of ${job.progress.of}` : 'Planning the scenes of the remaining chapters'
  } else what = 'Checking the story'
  return `${what}${waiting ? '. Waiting for the model.' : '.'}`
}

// ---------------------------------------------------------------------------------------------
// Where Fix it and Open go (10.5, 10.3)
// ---------------------------------------------------------------------------------------------

/** Where an open target leads on the screen. */
export type GuidedRoute =
  | { pane: 'wizard'; template: GuidedTemplateId; entryId: string | null; fieldId: string | null }
  | { pane: 'list'; template: GuidedTemplateId }
  | { pane: 'chapters'; chapterId: string | null; sceneId: string | null; dialog: PlanDialog | null }

export function routeOf(target: GuidedOpenTarget): GuidedRoute {
  if (target.kind === 'wizard') return { pane: 'wizard', template: target.template, entryId: target.entryId, fieldId: target.fieldId }
  if (target.kind === 'list') return { pane: 'list', template: target.template }
  if (target.kind === 'scene') return { pane: 'chapters', chapterId: target.chapterId, sceneId: target.sceneId, dialog: null }
  if (target.action === 'planChapters') return { pane: 'chapters', chapterId: null, sceneId: null, dialog: { kind: 'chapters', chapterId: null } }
  if (target.action === 'planScenes' && target.chapterId) return { pane: 'chapters', chapterId: target.chapterId, sceneId: null, dialog: { kind: 'scenes', chapterId: target.chapterId } }
  return { pane: 'chapters', chapterId: target.chapterId, sceneId: null, dialog: null }
}

// ---------------------------------------------------------------------------------------------
// Ready to write (10.5)
// ---------------------------------------------------------------------------------------------

export const START_BLOCKED_TEXT = 'Finish the items above first'

/** Start writing is enabled only when every item is done and there is a first scene to start at. */
export function canStartWriting(r: GuidedReadiness): boolean {
  return r.ready && r.start !== null
}

/** "2 plans wait for your answer" (chapter lists, scene lists and redos together). Null when nothing waits. */
export function pendingText(count: number): string | null {
  if (count <= 0) return null
  return count === 1 ? '1 plan waits for your answer.' : `${count} plans wait for your answer.`
}

/** The names of cards that have edits not applied yet, for the leave guard. */
export function editedLabels(plan: GuidedPlanFile | null, edits: Record<string, ProposalEdit>, outline: NovelOutline | null): string[] {
  if (!plan) return []
  const out: string[] = []
  const chapterName = (id: string): string => {
    const i = outline ? outline.chapters.findIndex((c) => c.id === id) : -1
    return i >= 0 ? `Chapter ${i + 1}` : 'a chapter'
  }
  if (plan.chapters && isEdited(plan.chapters, edits[plan.chapters.id])) out.push('Planned chapters')
  for (const p of plan.scenes) if (isEdited(p, edits[p.id])) out.push(`Scenes for ${chapterName(p.chapterId)}`)
  for (const p of plan.redo) if (isEdited(p, edits[p.id])) out.push(`New text for ${chapterName(p.chapterId)}`)
  return out
}
