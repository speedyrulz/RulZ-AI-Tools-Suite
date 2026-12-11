import type { NovelOutline, NovelProjectState, NovelScene, StateFact } from '@shared/novel'
import { findScene } from '@shared/novelOutline'
import { GUIDED_PHONE_UPDATE_MESSAGE, isGuidedRefusal } from '@shared/guided'
import {
  GUIDED_SCENE_LIMITS,
  isNoOpItemChange,
  nextScene,
  paragraphSpans,
  storyFinished,
  validSceneId,
  type GuidedAnswer,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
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
  return { label: STEP_LABEL[s.step], tone: s.step === 'drafting' ? 'accent' : 'neutral' }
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
  const a = viewRevs(have)
  const b = viewRevs(incoming)
  // Not started (-1) and approved scenes can both be reloaded: a lower rev than shown is the only thing refused.
  if (b.rev !== a.rev) return b.rev > a.rev
  return b.continuityRev >= a.continuityRev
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

export type DraftField = 'answer' | 'extra' | 'planNote' | 'planEdit' | 'changeNote' | 'againNote' | 'versionEdit' | 'itemEdit'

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
}

export interface NotSent {
  id: string
  label: string
  text: string
}

export const draftKey = (folder: string, sceneId: string, field: DraftField, index = 0): string => `${folder.replace(/\\/g, '/').toLowerCase()}|${sceneId}|${field}|${index}`
export const draftPrefix = (folder: string, sceneId: string): string => `${folder.replace(/\\/g, '/').toLowerCase()}|${sceneId}|`

/** A round the author (or another screen) has answered. */
export const roundSubmitted = (round: Pick<GuidedRound, 'submittedAt'>): boolean => round.submittedAt !== null

/** The active round: the last one. */
export function activeRound(view: GuidedSceneView | null): GuidedRound | null {
  return view && view.rounds.length > 0 ? view.rounds[view.rounds.length - 1] : null
}

let notSentCounter = 1

/** The id the field belongs to now, or null when the step no longer has such a box. */
export function ownerNow(view: GuidedSceneView, field: DraftField): string | null {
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

const STEP_OF_KIND: Record<GuidedContinuityItem['kind'], GuidedStepName> = { summary: 'summary', entry: 'entries', stateAdd: 'state', stateEnd: 'state', chapterSummary: 'chapter' }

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
export const itemCanEdit = (item: Pick<GuidedContinuityItem, 'status' | 'kind'>): boolean => itemCanUndo(item) && (item.kind === 'summary' || item.kind === 'chapterSummary' || item.kind === 'stateAdd')

/** The text an Edit starts from. */
export function itemEditText(item: Pick<GuidedContinuityItem, 'kind' | 'after'>): string {
  if (item.kind === 'summary' || item.kind === 'chapterSummary') return String((item.after as { summary?: unknown } | null)?.summary ?? '')
  if (item.kind === 'stateAdd') return String((item.after as Partial<StateFact> | null)?.value ?? '')
  return ''
}

export function itemEdit(item: Pick<GuidedContinuityItem, 'kind'>, text: string): GuidedItemEdit {
  return item.kind === 'stateAdd' ? { kind: 'fact', value: text } : { kind: 'text', text }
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
