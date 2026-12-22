import type { NovelOutline, NovelProjectState, NovelScene, StateFact } from '@shared/novel'
import { findScene } from '@shared/novelOutline'
import {
  GUIDED_BOOK_AUTHOR_MAX,
  GUIDED_BOOK_AUTHOR_MESSAGE,
  GUIDED_BOOK_LANGUAGE_MESSAGE,
  GUIDED_LANGUAGE_TAG,
  GUIDED_PHONE_UPDATE_MESSAGE,
  GUIDED_QUESTIONS_PER_ROUND,
  guidedAutoQuestions,
  guidedDraftMethod,
  guidedQuestionsPerRound,
  guidedSkipQuestions,
  isGuidedRefusal,
  type GuidedBookPreview,
  type GuidedBookShown,
  type GuidedDraftMethod,
  type GuidedSetup,
  type GuidedStory
} from '@shared/guided'
import { locateQuote } from '@shared/novelChecks'
import {
  GUIDED_SCENE_LIMITS,
  GUIDED_SUPERSEDED_PLANNED_LABEL,
  isNoOpItemChange,
  nextScene,
  paragraphSpans,
  sceneCheckOf,
  storyFinished,
  validSceneId,
  type GuidedAnswer,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedCheck,
  type GuidedSceneCheckFinding,
  type GuidedItemEdit,
  type GuidedOutlineShown,
  type GuidedRound,
  type GuidedSceneJob,
  type GuidedSceneList,
  type GuidedScenePlan,
  type GuidedSceneStep,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedStepName,
  type GuidedTrackedChange
} from '@shared/guidedScene'
import { errorMessage } from './format'
import { sameFolder } from './guidedPlan'

// The pure part of the phone's scene loop (guided writing S3, design section 11.7): marks, stream rules, typed texts
// that survive a conflict, request building, the paragraph selection, tracked changes and the continuity panel. The
// step rules themselves (sceneActions) come from the synced shared/guidedScene.ts, so a button is only offered when
// the computer's own table allows it.

export { sameFolder }

/** What the phone shows for a refusal of a scene channel: a 0.53.0 computer does not know them (11.8). */
export function sceneError(e: unknown): string {
  const message = errorMessage(e)
  return isGuidedRefusal(message) ? GUIDED_PHONE_UPDATE_MESSAGE : message
}

export const isSceneRefusal = (message: string): boolean => message === GUIDED_PHONE_UPDATE_MESSAGE || isGuidedRefusal(message)

// ---------------------------------------------------------------------------------------------
// Step marks and the next scene
// ---------------------------------------------------------------------------------------------

export type MarkTone = 'neutral' | 'accent' | 'warn' | 'ok' | 'danger'
export interface StepMark {
  label: string
  tone: MarkTone
}

const STEP_LABEL: Record<GuidedSceneStep, string> = { questions: 'Questions', plan: 'Plan', drafting: 'Drafting', review: 'Review', approved: 'Approved' }

/** The mark on a scene's row in the chapter guide (design 11.7): Not started, Questions, Plan, Drafting, Review, Approved, Changed since approval, Damaged. */
export function stepMark(s: GuidedSceneSummary | undefined): StepMark {
  if (!s || s.step === 'none') return s?.damaged ? { label: 'Damaged', tone: 'danger' } : { label: 'Not started', tone: 'neutral' }
  if (s.damaged) return { label: 'Damaged', tone: 'danger' }
  if (s.step === 'approved') return s.changedSinceApproval ? { label: 'Changed since approval', tone: 'warn' } : { label: 'Approved', tone: 'ok' }
  // S4: a reopened scene is at review; its mark says so. A step this phone does not know shows as its name.
  if (s.reopened) return { label: 'Reopened', tone: 'warn' }
  return { label: (STEP_LABEL as Record<string, string>)[s.step] ?? String(s.step), tone: s.step === 'drafting' ? 'accent' : 'neutral' }
}

/** A line about the continuity of an approved scene's row, or null when it needs no mention. */
export function continuityMark(s: GuidedSceneSummary | undefined): StepMark | null {
  if (!s || !s.approved) return null
  switch (s.continuity) {
    case 'waiting':
      return { label: 'Continuity waiting', tone: 'neutral' }
    case 'running':
      return { label: 'Saving continuity', tone: 'accent' }
    case 'partial':
      return { label: 'Continuity partly saved', tone: 'warn' }
    case 'failed':
      return { label: 'Continuity failed', tone: 'warn' }
    case 'blocked':
      return { label: 'Continuity blocked', tone: 'warn' }
    case 'damaged':
      return { label: 'Continuity damaged', tone: 'danger' }
    default:
      return null
  }
}

/** The five steps in order, with the one the scene is at (or -1 when not started). */
export const FLOW_STEPS: readonly { step: GuidedSceneStep; label: string }[] = [
  { step: 'questions', label: 'Questions' },
  { step: 'plan', label: 'Plan' },
  { step: 'drafting', label: 'Draft' },
  { step: 'review', label: 'Review' },
  { step: 'approved', label: 'Approved' }
]

export function flowIndex(view: GuidedSceneView | null): number {
  const step = view?.index?.step
  return step ? FLOW_STEPS.findIndex((f) => f.step === step) : -1
}

/** "Chapter 3, Scene 2" for a scene id (1-based), or null when the scene is not in the outline. */
export function sceneWhere(outline: NovelOutline, sceneId: string): string | null {
  const found = findScene(outline, sceneId)
  return found ? `Chapter ${found.chapterIndex + 1}, Scene ${found.sceneIndex + 1}` : null
}

/** The next scene to write, worked out here from the outline and the list (never stored): null when none or a damaged scene stops it. */
export function nextOf(state: Pick<NovelProjectState, 'outline' | 'words'> | null, list: GuidedSceneList | null): { chapterId: string; sceneId: string } | null {
  if (!state || !list) return null
  return nextScene(state.outline, state.words, list.scenes)
}

export function finishedOf(state: Pick<NovelProjectState, 'outline' | 'words'> | null, list: GuidedSceneList | null): boolean {
  if (!state || !list) return false
  return storyFinished(state.outline, state.words, list.scenes)
}

/** An event for a scene row is applied only when it is not older than the row (a screen drops an older rev, 11.3). */
export function newerSummary(have: GuidedSceneSummary | undefined, incoming: GuidedSceneSummary): boolean {
  if (!have) return true
  if (incoming.rev !== have.rev) return incoming.rev > have.rev
  return incoming.continuityRev >= have.continuityRev
}

/** The rev of what a view shows: index.json's, then continuity.json's. */
export function viewRevs(view: GuidedSceneView | null): { rev: number; continuityRev: number } {
  return { rev: view?.index?.rev ?? -1, continuityRev: view?.continuity?.rev ?? -1 }
}

/** A view that is older than the one shown is dropped; an equal one is taken (a stale answer's fresh view is equal or newer). */
export function viewNotOlder(have: GuidedSceneView | null, incoming: GuidedSceneView): boolean {
  if (!have || have.sceneId !== incoming.sceneId) return true
  // A damaged index has no rev to compare, and the author has to see it.
  if (incoming.damaged) return true
  const a = viewRevs(have)
  const b = viewRevs(incoming)
  // Not started (-1) and approved scenes can both be reloaded: a lower rev than shown is the only thing refused.
  if (b.rev !== a.rev) return b.rev > a.rev
  return b.continuityRev >= a.continuityRev
}

/**
 * The scene's guided files are gone since the shown view: no index any more, or no continuity record at the same index
 * rev. Only a fresh read may say so (viewNotOlder refuses it, as an old answer looks the same).
 */
export function viewLostFile(have: GuidedSceneView | null, incoming: GuidedSceneView): boolean {
  if (!have?.index) return false
  return incoming.index === null || (incoming.index.rev === have.index.rev && have.continuity !== null && incoming.continuity === null)
}

/** Whether an event or a result for this scene and folder is the one the screen shows (S2's late-answer rule). */
export function isHere(shown: { folder: string | null; sceneId: string | null }, folder: string, sceneId: string): boolean {
  return shown.folder !== null && shown.sceneId === sceneId && sameFolder(shown.folder, folder)
}

// ---------------------------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------------------------

export const isSceneJobLive = (job: Pick<GuidedSceneJob, 'status'> | null | undefined): boolean => !!job && (job.status === 'queued' || job.status === 'waiting' || job.status === 'writing')

export function sceneJobTitle(job: GuidedSceneJob): string {
  if (job.status === 'queued') return 'Waiting for the computer…'
  if (job.status === 'waiting') return 'Waiting for the model…'
  switch (job.kind) {
    case 'questions':
      return 'Writing questions…'
    case 'plan':
      return 'Writing the scene plan…'
    case 'draft':
      return job.progress && job.progress.of > 0 ? `Beat ${job.progress.beat} of ${job.progress.of}` : 'Writing the scene…'
    case 'change':
      return 'Working on the changes…'
    case 'continuity':
      return 'Saving for continuity…'
    case 'check':
      return 'Checking the scene…'
    default:
      // A kind this phone does not know (a newer computer): a plain line, never an empty strip.
      return 'Working…'
  }
}

/** The job of this scene the screen follows: a live one first, else the newest one it knows. */
export function jobOfScene(jobs: Record<string, GuidedSceneJob>, folder: string | null, sceneId: string | null, view: GuidedSceneView | null): GuidedSceneJob | null {
  if (!folder || !sceneId) return null
  const mine = Object.values(jobs).filter((j) => j.sceneId === sceneId && sameFolder(j.folder, folder))
  const live = mine.filter(isSceneJobLive).sort((a, b) => b.startedAt - a.startedAt)[0]
  if (live) return live
  if (view?.job && isSceneJobLive(view.job)) return view.job
  return mine.sort((a, b) => b.startedAt - a.startedAt)[0] ?? null
}

// ---------------------------------------------------------------------------------------------
// Streaming (design 11.3): append, catch up after a gap, keep only what is new
// ---------------------------------------------------------------------------------------------

export interface LiveText {
  versionId: string
  text: string
}

export type StreamStep = { kind: 'append'; text: string } | { kind: 'ignore' } | { kind: 'gap' }

/**
 * One streamed chunk of `stream.text` at offset `from`. When `from` equals the length it appends; when it is larger an
 * event was missed (a gap: call guided:versionText); when it is smaller only the part beyond what is held is kept.
 */
export function streamStep(have: LiveText | null, stream: { versionId: string; from: number; text: string }): StreamStep {
  const held = have && have.versionId === stream.versionId ? have.text : ''
  if (stream.from === held.length) return stream.text === '' ? { kind: 'ignore' } : { kind: 'append', text: held + stream.text }
  if (stream.from > held.length) return { kind: 'gap' }
  const skip = held.length - stream.from
  if (skip >= stream.text.length) return { kind: 'ignore' }
  return { kind: 'append', text: held + stream.text.slice(skip) }
}

/** What guided:versionText(from) brought, joined to what is held; null when it does not join (read the whole text again). */
export function catchUpText(held: string, got: { text: string; from: number }): string | null {
  if (got.from > held.length) return null
  return held.slice(0, got.from) + got.text
}

// ---------------------------------------------------------------------------------------------
// Typed text that is never lost (design 11.7 "Typed text"; the phone's version of the computer's DraftCore)
// ---------------------------------------------------------------------------------------------

export type DraftField = 'answer' | 'extra' | 'planNote' | 'planEdit' | 'changeNote' | 'againNote' | 'versionEdit' | 'itemEdit' | 'fixNote' | 'bookAuthor' | 'bookLanguage' | 'settingsDraft'

/**
 * What the author typed, with the id of the round, plan, version or item it was typed for. `conflict` is set when what it
 * belongs to changed on another screen: the box then shows "Changed on another screen" with Keep mine / Use theirs.
 */
export interface SceneDraft {
  field: DraftField
  index: number
  ownerId: string
  text: string
  /** Answers only: "You decide". */
  youDecide: boolean
  conflict: boolean
  /** "Your answer to question 2", for the Not sent note. */
  label: string
  /** A Fix note the author has not changed: the finding's own suggestion, which needs no Not sent note. */
  suggested?: boolean
}

export interface NotSent {
  id: string
  label: string
  text: string
}

export const draftKey = (folder: string, sceneId: string, field: DraftField, index = 0): string => `${folder.replace(/\\/g, '/').toLowerCase()}|${sceneId}|${field}|${index}`
/** The book sheet's typed author and language belong to the project, not to a scene: the scene part of the key is empty. */
export const bookDraftKey = (folder: string, field: 'bookAuthor' | 'bookLanguage'): string => draftKey(folder, '', field, 0)
/** The unsaved scene settings of the story (JSON of SettingsDraft), kept per project. */
export const settingsDraftKey = (folder: string): string => draftKey(folder, '', 'settingsDraft', 0)
export interface SettingsDraft extends SceneSettings {
  /** The questions-per-round box as typed. */
  count: string
}
/** Only the settings the author touched: the others follow the story, so a save never puts back what another screen changed. */
export const draftOfSettings = (text: string): Partial<SettingsDraft> | null => {
  try {
    const v = JSON.parse(text) as Partial<SettingsDraft>
    return typeof v === 'object' && v !== null && (v.count === undefined || typeof v.count === 'string') ? v : null
  } catch {
    return null
  }
}
export const draftPrefix = (folder: string, sceneId: string): string => `${folder.replace(/\\/g, '/').toLowerCase()}|${sceneId}|`

/** A round the author (or another screen) has answered. */
export const roundSubmitted = (round: Pick<GuidedRound, 'submittedAt'>): boolean => round.submittedAt !== null

/** The active round: the last one. */
export function activeRound(view: GuidedSceneView | null): GuidedRound | null {
  return view && view.rounds.length > 0 ? view.rounds[view.rounds.length - 1] : null
}

let notSentCounter = 1

/** The owner id a Fix note is typed for: the version and the finding (a new check can put another finding in the same place). */
const fixOwnerId = (versionId: string, findingKey: string): string => `${versionId}:${findingKey}`

/** The id the field belongs to now, or null when the step no longer has such a box. `index` counts for a Fix note only. */
export function ownerNow(view: GuidedSceneView, field: DraftField, index = 0): string | null {
  const ix = view.index
  if (!ix) return null
  switch (field) {
    case 'answer':
    case 'extra':
      return ix.step === 'questions' ? (activeRound(view)?.id ?? null) : null
    case 'planNote':
    case 'planEdit':
      return ix.step === 'plan' ? ix.activePlan : null
    case 'changeNote':
    case 'againNote':
    case 'versionEdit':
      return ix.step === 'review' ? ix.activeVersion : null
    case 'fixNote': {
      const finding = checkOf(view)?.findings[index]
      return ix.step === 'review' && ix.activeVersion && finding ? fixOwnerId(ix.activeVersion, finding.key) : null
    }
    case 'bookAuthor':
    case 'bookLanguage':
    case 'settingsDraft':
      // Project-level (no scene): never settled with a scene view.
      return null
    case 'itemEdit':
      // Items are found by id (ownerNowForItem), not by place in the list.
      return null
  }
}

/** The owner id an item edit is typed for: the approval, the item and the item's rev. */
export const itemOwnerId = (record: Pick<GuidedContinuityRecord, 'approvalId'>, item: Pick<GuidedContinuityItem, 'id' | 'rev'>): string => `${record.approvalId}:${item.id}:${item.rev}`

/** The plan form inside a planEdit draft as plain lines (the Not sent note with Copy). */
export function draftDisplay(d: Pick<SceneDraft, 'field' | 'text' | 'youDecide'>): string {
  if (d.youDecide && d.text === '') return 'You decide'
  if (d.field !== 'planEdit') return d.text
  try {
    const f = JSON.parse(d.text) as Partial<PlanForm>
    return [`Beats:\n${f.beats ?? ''}`, `Where: ${f.where ?? ''}`, `Mood: ${f.mood ?? ''}`, `Must include:\n${f.mustInclude ?? ''}`, `Avoid:\n${f.avoid ?? ''}`, `Target words: ${f.targetWords ?? ''}`, `Ending: ${f.ending ?? ''}`].join('\n')
  } catch {
    return d.text
  }
}

/**
 * The drafts after a fresh view arrived. A draft whose owner is the same stays; one whose owner changed (another screen
 * answered the round, the plan was replaced, the version moved on) stays with `conflict` for plan and version boxes, so
 * Keep mine can move it onto the fresh ids; one whose round, plan or version is gone (or whose answers were sent from
 * another screen) is taken out and listed once as "Not sent" with Copy. Nothing is dropped silently.
 */
export function settleDrafts(
  drafts: Record<string, SceneDraft>,
  view: GuidedSceneView,
  prefix: string
): { drafts: Record<string, SceneDraft>; notSent: NotSent[] } {
  const next: Record<string, SceneDraft> = {}
  const notSent: NotSent[] = []
  for (const [key, d] of Object.entries(drafts)) {
    if (!key.startsWith(prefix)) {
      next[key] = d
      continue
    }
    if (d.text === '' && !d.youDecide) continue
    if (d.field === 'fixNote') {
      // The note follows its finding: a new check can list it in another place, or not at all.
      const index = fixDraftKeyIndex(view, d.ownerId.slice(d.ownerId.indexOf(':') + 1))
      const owner = index < 0 ? null : ownerNow(view, 'fixNote', index)
      // A suggestion the author left as it was goes when it no longer fits: Fix then fills in the one the finding has now.
      if (d.suggested && (owner !== d.ownerId || d.text !== fixNote(checkOf(view)!.findings[index]))) continue
      if (owner !== null) next[`${prefix}fixNote|${index}`] = { ...d, index, conflict: d.conflict || owner !== d.ownerId }
      else notSent.push({ id: `${key}:${notSentCounter++}`, label: d.label, text: draftDisplay(d) })
      continue
    }
    const now = d.field === 'itemEdit' ? ownerNowForItem(view, d) : ownerNow(view, d.field)
    const answerKind = d.field === 'answer' || d.field === 'extra'
    if (now === null || (answerKind && now !== d.ownerId)) {
      notSent.push({ id: `${key}:${notSentCounter++}`, label: d.label, text: draftDisplay(d) })
      continue
    }
    if (answerKind) {
      const round = activeRound(view)
      // What this screen sent itself (the round holds the same answer now) is saved on the computer: nothing to keep.
      if (round && roundSubmitted(round) && sameAsSent(d, round)) continue
      next[key] = { ...d, conflict: !!round && roundSubmitted(round) }
      continue
    }
    next[key] = { ...d, conflict: d.conflict || now !== d.ownerId }
  }
  return { drafts: next, notSent }
}

/** The draft says what the submitted round already holds for it. */
export function sameAsSent(d: Pick<SceneDraft, 'field' | 'index' | 'text' | 'youDecide'>, round: GuidedRound): boolean {
  if (d.field === 'extra') return d.text.trim().slice(0, GUIDED_SCENE_LIMITS.answer) === round.extra.trim()
  const sent = round.answers?.[d.index]
  if (!sent) return false
  if (sent.kind === 'youDecide') return d.youDecide
  if (sent.kind === 'text') return !d.youDecide && d.text.trim().slice(0, GUIDED_SCENE_LIMITS.answer) === sent.text
  return !d.youDecide && d.text.trim() === ''
}

function ownerNowForItem(view: GuidedSceneView, d: SceneDraft): string | null {
  const record = view.continuity
  const ix = view.index
  if (!ix || ix.step !== 'approved' || !record) return null
  const [approvalId, itemId] = d.ownerId.split(':')
  const item = record.items.find((i) => i.id === itemId)
  if (!item || record.approvalId !== approvalId) return null
  return `${record.approvalId}:${item.id}:${item.rev}`
}

/** The answers of the active round as the screen holds them, in question order. */
export function buildAnswers(round: GuidedRound, get: (index: number) => SceneDraft | undefined): GuidedAnswer[] {
  const max = GUIDED_SCENE_LIMITS.answer
  return round.questions.map((_, i) => {
    const d = get(i)
    if (!d) return { kind: 'blank' }
    if (d.youDecide) return { kind: 'youDecide' }
    const text = d.text.trim().slice(0, max)
    return text === '' ? { kind: 'blank' } : { kind: 'text', text }
  })
}

/** A tapped suggestion: its text replaces the answer. */
export function answerText(answer: GuidedAnswer | undefined): string {
  return answer?.kind === 'text' ? answer.text : answer?.kind === 'youDecide' ? 'You decide' : ''
}

// ---------------------------------------------------------------------------------------------
// The plan card: fields as text and back
// ---------------------------------------------------------------------------------------------

export interface PlanForm {
  /** One beat per line. */
  beats: string
  pov: string | null
  present: string[]
  where: string
  mood: string
  /** One per line. */
  mustInclude: string
  avoid: string
  targetWords: string
  ending: string
}

export function planToForm(plan: GuidedScenePlan): PlanForm {
  return {
    beats: plan.beats.join('\n'),
    pov: plan.pov,
    present: [...plan.present],
    where: plan.where,
    mood: plan.mood,
    mustInclude: plan.mustInclude.join('\n'),
    avoid: plan.avoid.join('\n'),
    targetWords: String(plan.targetWords),
    ending: plan.ending
  }
}

const lines = (text: string): string[] => text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean)

/** The plan the form holds, or the sentence that says what is wrong (the limits of 11.1). */
export function formToPlan(form: PlanForm, base: GuidedScenePlan): { plan: GuidedScenePlan } | { problem: string } {
  const L = GUIDED_SCENE_LIMITS
  const beats = lines(form.beats)
  if (beats.length < L.beatsMin || beats.length > L.beatsMax) return { problem: `A scene plan has ${L.beatsMin} to ${L.beatsMax} beats, one per line.` }
  if (beats.some((b) => b.length > L.beatChars)) return { problem: `A beat can be at most ${L.beatChars.toLocaleString('en-US')} characters.` }
  for (const [name, value] of [['Where', form.where], ['Mood', form.mood], ['Ending', form.ending]] as const) {
    if (value.trim().length > L.planField) return { problem: `${name} can be at most ${L.planField.toLocaleString('en-US')} characters.` }
  }
  const must = lines(form.mustInclude)
  const avoid = lines(form.avoid)
  for (const [name, list] of [['Must include', must], ['Avoid', avoid]] as const) {
    if (list.length > L.listItems) return { problem: `${name} can have at most ${L.listItems} lines.` }
    if (list.some((x) => x.length > L.listItemChars)) return { problem: `A line of ${name} can be at most ${L.listItemChars} characters.` }
  }
  const target = Number(form.targetWords)
  if (!Number.isInteger(target) || target < L.targetWordsMin || target > L.targetWordsMax) {
    return { problem: `The target is ${L.targetWordsMin.toLocaleString('en-US')} to ${L.targetWordsMax.toLocaleString('en-US')} words.` }
  }
  return {
    plan: {
      beats,
      pov: form.pov,
      present: [...form.present],
      // A name that matched no entry stays until the author picks someone for it.
      missingPov: form.pov !== base.pov ? null : base.missingPov,
      missingPresent: [...base.missingPresent],
      where: form.where.trim(),
      mood: form.mood.trim(),
      mustInclude: must,
      avoid,
      targetWords: target,
      ending: form.ending.trim()
    }
  }
}

export function planFormChanged(form: PlanForm, base: GuidedScenePlan): boolean {
  return JSON.stringify(form) !== JSON.stringify(planToForm(base))
}

/** The outline fields of a scene as the screen shows them now (Write this scene's compare-and-set, 11.3). */
export function outlineShown(scene: Pick<NovelScene, 'beats' | 'pov' | 'present' | 'targetWords'>): GuidedOutlineShown {
  return { beats: scene.beats, pov: scene.pov, present: [...scene.present], targetWords: scene.targetWords }
}

/** Names the model used that match no entry, each once (Add character). */
export function missingInPlan(plan: Pick<GuidedScenePlan, 'missingPov' | 'missingPresent'>): string[] {
  const out: string[] = []
  for (const name of [plan.missingPov, ...plan.missingPresent]) {
    const n = (name ?? '').trim()
    if (n && !out.includes(n)) out.push(n)
  }
  return out
}

// ---------------------------------------------------------------------------------------------
// The selected part: one contiguous range of paragraphs (the phone has no text selection)
// ---------------------------------------------------------------------------------------------

export type ParagraphRange = { first: number; last: number } | null

/** Tapping paragraphs: the first tap picks one, the second picks the other end (everything between is included), a third starts again. */
export function tapParagraph(sel: ParagraphRange, index: number): ParagraphRange {
  if (!sel) return { first: index, last: index }
  if (sel.first === sel.last) {
    if (index === sel.first) return null
    return { first: Math.min(sel.first, index), last: Math.max(sel.first, index) }
  }
  return { first: index, last: index }
}

export const inRange = (sel: ParagraphRange, index: number): boolean => !!sel && index >= sel.first && index <= sel.last

/** The text offsets of the selected paragraphs in the version text (what the change request carries). */
export function rangeOffsets(text: string, sel: ParagraphRange): { from: number; to: number } | null {
  if (!sel) return null
  const spans = paragraphSpans(text)
  const a = spans[sel.first]
  const b = spans[sel.last]
  return a && b && sel.first <= sel.last ? { from: a.from, to: b.to } : null
}

/** The paragraphs of a text, for showing them as tappable blocks. */
export function paragraphsOf(text: string): string[] {
  return paragraphSpans(text).map((s) => text.slice(s.from, s.to))
}

// ---------------------------------------------------------------------------------------------
// Tracked changes: a list of paragraphs, each Keep or Use new
// ---------------------------------------------------------------------------------------------

export interface ChangeRow {
  /** Index into change.edits (what decideChange sends). */
  index: number
  paragraph: number
  old: string
  next: string
}

export type ChangeChoice = 'keep' | 'new'

export function changeRows(change: GuidedTrackedChange, base: string): ChangeRow[] {
  return change.edits.map((e, index) => ({ index, paragraph: e.paragraph, old: base.slice(e.from, e.to), next: e.newText }))
}

/** The indexes to accept: the rows chosen Use new. */
export function acceptedIndexes(choices: Record<number, ChangeChoice | undefined>, count: number): number[] {
  const out: number[] = []
  for (let i = 0; i < count; i++) if (choices[i] === 'new') out.push(i)
  return out
}

export const allDecided = (choices: Record<number, ChangeChoice | undefined>, count: number): boolean => {
  for (let i = 0; i < count; i++) if (choices[i] === undefined) return false
  return true
}

// ---------------------------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------------------------

const FROM_LABEL: Record<string, string> = {
  draft: 'Drafted from the plan',
  again: 'Written again',
  change: 'Changed scene',
  part: 'Changed part',
  edit: 'Edited by you',
  file: 'From the scene file'
}

export function versionLabel(v: { from: string; finish: string; note: string }): string {
  const base = FROM_LABEL[v.from] ?? v.from
  return `${base}${v.finish === 'stopped' ? ' (stopped)' : ''}${v.note ? `: ${v.note}` : ''}`
}

// ---------------------------------------------------------------------------------------------
// Continuity panel
// ---------------------------------------------------------------------------------------------

export const STEP_TITLE: Record<GuidedStepName, string> = {
  summary: 'Scene summary',
  entries: 'New characters, places and things',
  state: 'Tracked changes',
  chapter: 'Chapter summary'
}

const STEP_OF_KIND: Record<GuidedContinuityItem['kind'], GuidedStepName> = { summary: 'summary', entry: 'entries', stateAdd: 'state', stateEdit: 'state', stateEnd: 'state', chapterSummary: 'chapter' }

export function itemsByStep(record: GuidedContinuityRecord): { step: GuidedStepName; title: string; state: string; items: { item: GuidedContinuityItem; index: number }[] }[] {
  const STATE: Record<string, string> = { todo: 'Not run yet', recorded: 'Recorded', done: 'Done', notSaved: 'Not saved', failed: 'Failed', notNeeded: 'Not needed' }
  return (['summary', 'entries', 'state', 'chapter'] as const).map((step) => ({
    step,
    title: STEP_TITLE[step],
    state: STATE[record.steps[step]] ?? record.steps[step],
    items: record.items.map((item, index) => ({ item, index })).filter((x) => STEP_OF_KIND[x.item.kind] === step)
  }))
}

export const ITEM_STATUS_LABEL: Record<GuidedContinuityItem['status'], string> = {
  replaced: 'Replaced by the new text',
  planned: 'Waiting to be saved',
  saved: 'Saved',
  edited: 'Saved (edited)',
  undone: 'Undone',
  skipped: 'Skipped',
  notSaved: 'Not saved',
  abandoned: 'Dropped'
}

/** Undo and Edit are for items that were applied and not undone. */
export const itemCanUndo = (item: Pick<GuidedContinuityItem, 'status'>): boolean => item.status === 'saved' || item.status === 'edited'
/** An entry is edited in its wizard, a ended fact can only be undone: only summaries and tracked facts have Edit. */
export const itemCanEdit = (item: Pick<GuidedContinuityItem, 'status' | 'kind'>): boolean => itemCanUndo(item) && (item.kind === 'summary' || item.kind === 'chapterSummary' || item.kind === 'stateAdd' || item.kind === 'stateEdit')

/** A status label that never throws: a status a newer computer sends and this phone does not know shows as itself. */
export const statusLabel = (status: string): string => (ITEM_STATUS_LABEL as Record<string, string>)[status] ?? status

/** The text an Edit starts from. */
export function itemEditText(item: Pick<GuidedContinuityItem, 'kind' | 'after'>): string {
  if (item.kind === 'summary' || item.kind === 'chapterSummary') return String((item.after as { summary?: unknown } | null)?.summary ?? '')
  if (item.kind === 'stateAdd' || item.kind === 'stateEdit') return String((item.after as Partial<StateFact> | null)?.value ?? '')
  return ''
}

export function itemEdit(item: Pick<GuidedContinuityItem, 'kind'>, text: string): GuidedItemEdit {
  return item.kind === 'stateAdd' || item.kind === 'stateEdit' ? { kind: 'fact', value: text } : { kind: 'text', text }
}

/** The computer's own no-op refusal, asked before anything is sent ("Nothing to change."), or null. */
export function itemNoOp(item: GuidedContinuityItem, op: 'undo' | 'edit', text?: string): string | null {
  try {
    return isNoOpItemChange(item, op, op === 'edit' ? itemEdit(item, text ?? '') : undefined)
  } catch (e) {
    return errorMessage(e)
  }
}

// ---------------------------------------------------------------------------------------------
// Whether the scene loop can be used for a scene
// ---------------------------------------------------------------------------------------------

export function sceneUsable(sceneId: string): boolean {
  return validSceneId(sceneId)
}

/** What a later Retry asks for after an answer was sent (kept in memory; unknown after a restart: both buttons are offered). */
export type AskKind = 'questions' | 'plan'
export const askKey = (folder: string, sceneId: string, roundId: string): string => `${draftPrefix(folder, sceneId)}ask:${roundId}`

// ---------------------------------------------------------------------------------------------
// S4 (design 12): Check before approve
// ---------------------------------------------------------------------------------------------

export const CHECK_UPDATE_NOTE = 'Check needs a newer RulZ LLM Suite on the computer.'

/** The last check of the scene when it is a valid one (a bad value in the file reads as none). */
export const checkOf = (view: GuidedSceneView | null): GuidedCheck | null => (view?.index ? sceneCheckOf(view.index) : null)

/** The check was made for the version under review, with the text it has now. */
export function checkIsCurrent(view: GuidedSceneView | null): boolean {
  const check = checkOf(view)
  const ix = view?.index
  if (!check || !ix || !ix.activeVersion) return false
  const meta = ix.versions.find((v) => v.id === ix.activeVersion)
  return check.versionId === ix.activeVersion && !!meta && meta.textHash === check.textHash
}

export interface ShownFinding {
  finding: GuidedSceneCheckFinding
  dismissed: boolean
}

/** The findings of the check; dismissed ones only when asked (a view from a 0.54.0 computer has no `dismissed`: none). */
export function checkFindings(view: GuidedSceneView | null, showDismissed: boolean): ShownFinding[] {
  const check = checkOf(view)
  if (!check) return []
  const dismissed = new Set(view?.dismissed ?? [])
  return check.findings.map((finding) => ({ finding, dismissed: dismissed.has(finding.key) })).filter((x) => showDismissed || !x.dismissed)
}

export const dismissedCount = (view: GuidedSceneView | null): number => checkFindings(view, true).filter((x) => x.dismissed).length

/** The paragraphs that hold the quote (a range widened to whole paragraphs), or null when it is not found in the text. */
export function findingParagraphs(text: string, quote: string): { first: number; last: number } | null {
  const at = locateQuote(text, quote)
  if (!at) return null
  const spans = paragraphSpans(text)
  let first = -1
  let last = -1
  spans.forEach((s, i) => {
    if (at.from < s.to && at.to > s.from) {
      if (first < 0) first = i
      last = i
    }
  })
  return first < 0 ? null : { first, last }
}

/** The note a Fix starts with: the finding's suggestion, else its problem (the author can change it before sending). */
export const fixNote = (f: Pick<GuidedSceneCheckFinding, 'suggestion' | 'problem'>): string => (f.suggestion.trim() || f.problem.trim()).slice(0, GUIDED_SCENE_LIMITS.note)

export const fixDraftKeyIndex = (view: GuidedSceneView, key: string): number => (checkOf(view)?.findings.findIndex((f) => f.key === key) ?? -1)

// ---------------------------------------------------------------------------------------------
// S4: the continuity groups (This run, Kept from the earlier approval, Replaced) and earlier approvals
// ---------------------------------------------------------------------------------------------

export interface ContinuityEntry {
  item: GuidedContinuityItem
  index: number
}

/**
 * The record's items in the three groups of 12.9. A record with no carried items (an S3 record) has only "This run", so
 * its panel looks as before.
 */
export function continuityGroups(record: GuidedContinuityRecord): { run: ContinuityEntry[]; kept: ContinuityEntry[]; replaced: ContinuityEntry[] } {
  const out = { run: [] as ContinuityEntry[], kept: [] as ContinuityEntry[], replaced: [] as ContinuityEntry[] }
  record.items.forEach((item, index) => {
    if (item.status === 'replaced') out.replaced.push({ item, index })
    else if (item.carriedFrom) out.kept.push({ item, index })
    else out.run.push({ item, index })
  })
  return out
}

/** The value an item holds, as one line (what "Replaces: ..." shows). */
export function itemValueLine(item: Pick<GuidedContinuityItem, 'kind' | 'after' | 'label'>): string {
  const a = item.after as Record<string, unknown> | null
  if (!a || typeof a !== 'object') return item.label
  if ((item.kind === 'summary' || item.kind === 'chapterSummary') && typeof a.summary === 'string') return a.summary
  if ((item.kind === 'stateAdd' || item.kind === 'stateEdit') && typeof a.value === 'string') return a.value
  if (item.kind === 'entry' && typeof a.name === 'string') return a.name
  return item.label
}

/** The item a replacing item replaces ("Replaces: <the old value>"), or null. */
export function replacedBy(record: GuidedContinuityRecord, item: Pick<GuidedContinuityItem, 'replaces'>): GuidedContinuityItem | null {
  return item.replaces ? (record.items.find((i) => i.id === item.replaces) ?? null) : null
}

/** What an entry row's `after` holds (GuidedEntryValue): "Oskar (character): a ferryman". */
export function entryLine(item: Pick<GuidedContinuityItem, 'kind' | 'after'>): string | null {
  const a = item.after as { name?: unknown; kind?: unknown; description?: unknown } | null
  if (item.kind !== 'entry' || !a || typeof a.name !== 'string') return null
  const kind = typeof a.kind === 'string' ? ` (${a.kind})` : ''
  const desc = typeof a.description === 'string' && a.description ? `: ${a.description}` : ''
  return `${a.name}${kind}${desc}`
}

export const earlierKey = (folder: string, sceneId: string, approvalId: string): string => `${draftPrefix(folder, sceneId)}earlier:${approvalId}`
export const earlierOf = (view: GuidedSceneView | null): NonNullable<GuidedSceneView['earlier']> => view?.earlier ?? []
export const writtenBeforeOf = (view: GuidedSceneView | null): NonNullable<GuidedSceneView['writtenBefore']> => view?.writtenBefore ?? []

/** An earlier record's item as it was; a `planned` one shows as "Not saved (replaced by a later approval)". */
export function earlierStatusLabel(status: string): string {
  return status === 'planned' ? GUIDED_SUPERSEDED_PLANNED_LABEL : statusLabel(status)
}

// ---------------------------------------------------------------------------------------------
// S4: Story finished and the book (12.7 "Phone")
// ---------------------------------------------------------------------------------------------

/** The most the share sheet gets: Android's share text and the phone link both stop well above this. */
export const BOOK_SHARE_LIMIT = 300_000

export function bookTooLongMessage(chars: number): string {
  return `The book is too long to share from the phone (${chars.toLocaleString('en-US')} characters). Save it on the computer instead.`
}

/** What the screen showed when Export was pressed: every scene's approval id and file hash. */
export function bookShown(preview: GuidedBookPreview): GuidedBookShown {
  const out: GuidedBookShown = {}
  for (const c of preview.chapters) for (const s of c.scenes) out[s.sceneId] = { approvalId: s.approvalId, fileHash: s.fileHash }
  return out
}

/** Scenes whose text is not the approved one: changed in the Editor, or the approved text cannot be read. */
export function bookAsk(preview: GuidedBookPreview): { changed: string[]; unreadable: string[] } {
  const all = preview.chapters.flatMap((c) => c.scenes)
  return { changed: all.filter((s) => s.source === 'changed').map((s) => s.label), unreadable: all.filter((s) => s.source === 'unreadable').map((s) => s.label) }
}

export function bookAskLine(ask: { changed: string[]; unreadable: string[] }): string | null {
  const n = ask.changed.length
  return n === 0 ? null : `${n} ${n === 1 ? 'scene was' : 'scenes were'} changed in the Editor after approval: ${ask.changed.join('; ')}.`
}

export const BOOK_LANGUAGES: readonly { tag: string; label: string }[] = [
  { tag: 'en', label: 'English' },
  { tag: 'de', label: 'German' },
  { tag: 'fr', label: 'French' },
  { tag: 'es', label: 'Spanish' },
  { tag: 'it', label: 'Italian' },
  { tag: 'pt', label: 'Portuguese' },
  { tag: 'nl', label: 'Dutch' },
  { tag: 'sv', label: 'Swedish' },
  { tag: 'pl', label: 'Polish' },
  { tag: 'ru', label: 'Russian' }
]

/** The author and language the dialog sends, checked like the settings keys (12.1), or the sentence that says what is wrong. */
export function bookFields(author: string, language: string): { author: string | null; language: string } | { problem: string } {
  const a = author.trim()
  if (/[\r\n]/.test(author) || a.length > GUIDED_BOOK_AUTHOR_MAX) return { problem: GUIDED_BOOK_AUTHOR_MESSAGE }
  const l = language.trim()
  if (!GUIDED_LANGUAGE_TAG.test(l)) return { problem: GUIDED_BOOK_LANGUAGE_MESSAGE }
  return { author: a === '' ? null : a, language: l }
}

// ---------------------------------------------------------------------------------------------
// S4: the story settings sheet
// ---------------------------------------------------------------------------------------------

export interface SceneSettings {
  autoQuestions: boolean
  skipQuestions: boolean
  questionsPerRound: number
  draftMethod: GuidedDraftMethod
}

export const settingsOfStory = (story: Pick<GuidedStory, 'setup'>): SceneSettings => ({
  autoQuestions: guidedAutoQuestions(story.setup),
  skipQuestions: guidedSkipQuestions(story.setup),
  questionsPerRound: guidedQuestionsPerRound(story.setup),
  draftMethod: guidedDraftMethod(story.setup)
})

/** Only the keys that changed. After an older computer refused a new key, only the S3 keys are sent (12.10). */
export function settingsPatch(before: SceneSettings, now: SceneSettings, s4: boolean): Partial<GuidedSetup> {
  const patch: Partial<GuidedSetup> = {}
  if (now.autoQuestions !== before.autoQuestions) patch.autoQuestions = now.autoQuestions
  if (now.draftMethod !== before.draftMethod) patch.draftMethod = now.draftMethod
  if (s4) {
    if (now.skipQuestions !== before.skipQuestions) patch.skipQuestions = now.skipQuestions
    if (now.questionsPerRound !== before.questionsPerRound) patch.questionsPerRound = now.questionsPerRound
  }
  return patch
}

export const validQuestionsCount = (n: number): boolean => Number.isInteger(n) && n >= GUIDED_QUESTIONS_PER_ROUND.min && n <= GUIDED_QUESTIONS_PER_ROUND.max