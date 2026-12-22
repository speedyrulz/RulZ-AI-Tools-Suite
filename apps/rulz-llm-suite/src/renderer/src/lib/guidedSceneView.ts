// Guided writing S3, desktop: the scene loop's view logic, free of React, CodeMirror and IPC so the store and the tests share it:
// which view or event to accept, how a stream is appended, what the buttons offer (from sceneActions), the typed answer
// sheet, the plan card's fields, versions, tracked changes, the continuity panel and the step marks.
// Design: docs/guided-writing-design.md, section 11 (11.2, 11.3, 11.6, 11.7).
import type { GuidedSceneResult } from '@shared/guided'
import { locateQuote } from '@shared/novelChecks'
import {
  GUIDED_CHECK_OTHER_VERSION_MESSAGE,
  GUIDED_CONTINUITY_DAMAGED_MESSAGE,
  GUIDED_QUOTE_NOT_FOUND,
  GUIDED_REPLACED_LABEL,
  GUIDED_SCENE_ACTIONS,
  GUIDED_SCENE_LIMITS,
  GUIDED_STEP_ORDER,
  GUIDED_SUPERSEDED_PLANNED_LABEL,
  GUIDED_TOO_MANY_CHANGES,
  GUIDED_TOO_MANY_ENTRIES,
  GUIDED_UPDATE_EMPTY_MESSAGE,
  applyParagraphEdits,
  continuityBlockedMessage,
  continuityStatusOf,
  guidedReplacedByLine,
  isLiveSceneJob,
  paragraphSpans,
  sceneActions,
  sceneCheckOf,
  widenToParagraphs,
  type GuidedCheck,
  type GuidedSceneCheckFinding,
  type GuidedSceneIndex,
  type GuidedSupersededRecord,
  type GuidedAnswer,
  type GuidedContinuityItem,
  type GuidedEntryValue,
  type GuidedContinuityRecord,
  type GuidedContinuityStatus,
  type GuidedItemEdit,
  type GuidedItemKind,
  type GuidedOutlineShown,
  type GuidedRound,
  type GuidedSceneAction,
  type GuidedSceneJob,
  type GuidedSceneJobRequest,
  type GuidedScenePlan,
  type GuidedSceneStep,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedStepName,
  type GuidedStepState,
  type GuidedSubmit,
  type GuidedTrackedChange,
  type GuidedVersionMeta
} from '@shared/guidedScene'
import type { NovelOutline, NovelScene } from '@shared/novel'
import { sameFolder } from './guidedForm'

// ---------------------------------------------------------------------------------------------
// What a screen accepts (late answers, 11.3 and 11.7)
// ---------------------------------------------------------------------------------------------

/** The scene the screen has open. */
export interface OpenScene {
  folder: string
  sceneId: string
}

/** Is this the open scene? Everything for another project or scene is dropped (or only updates a list row). */
export function isOpenScene(open: OpenScene | null, folder: string | null | undefined, sceneId: string | null | undefined): boolean {
  return !!open && !!sceneId && open.sceneId === sceneId && sameFolder(open.folder, folder)
}

/** The two revs a screen orders views by: index.json's and continuity.json's (-1 = none). */
export function viewRevs(view: Pick<GuidedSceneView, 'index' | 'continuity'> | null): { rev: number; continuity: number } {
  return { rev: view?.index?.rev ?? -1, continuity: view?.continuity?.rev ?? -1 }
}

/**
 * Should a view (a call's result or a reload) replace the one shown? Only for the open scene, and never one older than what
 * the screen has: a lower index rev or a lower continuity rev. A view for another scene, project or job is dropped.
 */
export function acceptView(open: OpenScene | null, shown: GuidedSceneView | null, incoming: GuidedSceneView): boolean {
  if (!isOpenScene(open, incoming.folder, incoming.sceneId)) return false
  if (!shown || shown.sceneId !== incoming.sceneId || !sameFolder(shown.folder, incoming.folder)) return true
  const a = viewRevs(shown)
  const b = viewRevs(incoming)
  // S4: every approval writes index.json, so a higher index rev wins even when the continuity record is a new one
  // (a rerun's record starts at rev 0). continuity.json's rev only orders two views of the same index rev.
  if (b.rev !== a.rev) return b.rev > a.rev
  return b.continuity >= a.continuity
}

/** A job event or answer: take it when it is for the open scene and is not older than the job followed. */
export function acceptJob(open: OpenScene | null, current: GuidedSceneJob | null, job: GuidedSceneJob): boolean {
  if (!isOpenScene(open, job.folder, job.sceneId)) return false
  if (!current || current.id === job.id) return true
  // Another job of the same scene: the newer one wins; a live job always beats an ended one.
  if (isLiveSceneJob(job) && !isLiveSceneJob(current)) return true
  if (!isLiveSceneJob(job) && isLiveSceneJob(current)) return false
  return job.startedAt >= current.startedAt
}

export interface SceneChangeAction {
  /** What to do with the list row. */
  row: 'set' | 'remove' | 'ignore'
  /** Read the open scene again. */
  reload: boolean
}

/**
 * A `guided:sceneChanged` event: the row follows it unless it is older than the row; the open scene is read again when the
 * event is newer than the view (or its folder is gone). Other folders are dropped.
 */
export function sceneChangeAction(
  open: OpenScene | null,
  shown: GuidedSceneView | null,
  row: GuidedSceneSummary | undefined,
  change: { folder: string; sceneId: string; summary: GuidedSceneSummary | null }
): SceneChangeAction {
  if (!open || !sameFolder(open.folder, change.folder)) return { row: 'ignore', reload: false }
  const mine = open.sceneId === change.sceneId
  if (!change.summary) return { row: 'remove', reload: mine }
  // S4: a higher index rev wins whatever the continuity rev (a rerun's new record starts again at 0).
  if (row && (change.summary.rev < row.rev || (change.summary.rev === row.rev && change.summary.continuityRev < row.continuityRev))) return { row: 'ignore', reload: false }
  const shownRev = shown?.index?.rev ?? -1
  const newer = !shown || !mine ? mine : change.summary.rev > shownRev || (change.summary.rev === shownRev && change.summary.continuityRev > (shown.continuity?.rev ?? -1))
  return { row: 'set', reload: mine && newer }
}

// ---------------------------------------------------------------------------------------------
// Streaming (11.3): one rule for append, gap and overlap, used for events and for guided:versionText answers
// ---------------------------------------------------------------------------------------------

/** The text of the version being shown or written. */
export interface VersionText {
  versionId: string | null
  text: string
  /** The version is still being written (main answers from the job's buffer). */
  live: boolean
  /** Set for a finished version. */
  textHash: string | null
  /** Nothing was read yet: `text` is a placeholder, not the version's text. */
  reading?: boolean
}

export const noVersionText = (): VersionText => ({ versionId: null, text: '', live: false, textHash: null })

export interface StreamStep {
  next: VersionText
  /** A gap: ask guided:versionText for the text after this offset. null = nothing to fetch. */
  catchUp: number | null
}

/**
 * A chunk `{ versionId, from, text }` (the stream of a job event, or the answer of guided:versionText, which has the same
 * shape). `from` equals what we have: append. `from` is larger: a gap, so catch up from what we have. `from` is smaller:
 * keep only the part beyond what we have. Another version starts a new text.
 */
export function applyChunk(have: VersionText, chunk: { versionId: string; from: number; text: string }): StreamStep {
  const base: VersionText = have.versionId === chunk.versionId ? have : { versionId: chunk.versionId, text: '', live: true, textHash: null }
  const len = base.text.length
  if (chunk.from > len) return { next: base, catchUp: len }
  if (chunk.from < len) {
    const skip = len - chunk.from
    if (skip >= chunk.text.length) return { next: base, catchUp: null }
    return { next: { ...base, text: base.text + chunk.text.slice(skip) }, catchUp: null }
  }
  if (chunk.text.length === 0) return { next: base, catchUp: null }
  return { next: { ...base, text: base.text + chunk.text }, catchUp: null }
}

/** The answer of guided:versionText(from): the same rule, then what it says about the version. */
export function applyVersionAnswer(
  have: VersionText,
  versionId: string,
  answer: { text: string; from: number; length: number; live: boolean; textHash: string | null }
): StreamStep {
  // A whole read of a finished version replaces what is shown (it is the text of the file).
  if (answer.from === 0 && !answer.live) return { next: { versionId, text: answer.text, live: false, textHash: answer.textHash }, catchUp: null }
  const step = applyChunk(have, { versionId, from: answer.from, text: answer.text })
  return { next: { ...step.next, live: answer.live, textHash: answer.live ? null : answer.textHash, reading: undefined }, catchUp: step.catchUp }
}

// ---------------------------------------------------------------------------------------------
// Results (11.3)
// ---------------------------------------------------------------------------------------------

/** How a typed box sees the answer: ok clears it, conflict (stale or conflict) keeps it with Keep mine / Use theirs, error keeps it. */
export type CallOutcome = 'ok' | 'conflict' | 'error'

export function outcomeOf(res: GuidedSceneResult | null | undefined): CallOutcome {
  if (!res) return 'error'
  if (res.ok) return 'ok'
  return res.reason === 'stale' || res.reason === 'conflict' ? 'conflict' : 'error'
}

/** The fresh view a result carries (ok, stale, conflict), or null. */
export function resultView(res: GuidedSceneResult | null | undefined): GuidedSceneView | null {
  if (!res) return null
  if (res.ok) return res.view
  return res.reason === 'stale' || res.reason === 'conflict' ? res.view : null
}

export interface Banner {
  tone: 'danger' | 'warn' | 'info'
  text: string
  /** A button the banner offers beside its words (the scene's file opens in the Editor). */
  action?: 'openInEditor'
}

/**
 * How a refused Update continuity is shown, once: a real hash conflict (cause 'file', reading the scene again helps) gets
 * the conflict panel only; the unsaved Editor edits, the empty file and the size check get the banner only, with
 * Open in the Editor. Null for an answer that went through.
 */
export function updateRefusalView(res: GuidedSceneResult): { banner: Banner | null; panel: boolean } | null {
  if (res.ok) return null
  const banner = resultBanner(res)
  if (res.reason === 'conflict' && (res.cause as string) === 'file') return { banner: null, panel: true }
  if (banner && (res.reason === 'conflict' || res.reason === 'stale')) return { banner: { ...banner, action: 'openInEditor' }, panel: false }
  return { banner, panel: false }
}

/** The sentence a result that did not go through shows (null for ok). */
export function resultBanner(res: GuidedSceneResult): Banner | null {
  if (res.ok) return null
  if (res.reason === 'stale' || res.reason === 'busy') return { tone: 'warn', text: res.message }
  if (res.reason === 'conflict') return { tone: 'warn', text: res.message }
  if (res.reason === 'error') return { tone: 'danger', text: res.error }
  return { tone: 'danger', text: res.message }
}

// ---------------------------------------------------------------------------------------------
// Typed answers (the Q&A step)
// ---------------------------------------------------------------------------------------------

export interface AnswerBox {
  text: string
  /** "You decide". */
  decide: boolean
}

export interface AnswerSheet {
  boxes: AnswerBox[]
  /** "Anything else for this scene?" */
  extra: string
}

export const emptySheet = (questions: number): AnswerSheet => ({ boxes: Array.from({ length: questions }, () => ({ text: '', decide: false })), extra: '' })

export function serializeSheet(sheet: AnswerSheet): string {
  return JSON.stringify(sheet)
}

/** Reads a stored sheet back for a round with `questions` questions; anything unreadable gives an empty sheet. */
export function parseSheet(json: string, questions: number): AnswerSheet {
  try {
    const v = JSON.parse(json) as Partial<AnswerSheet>
    const boxes = Array.isArray(v.boxes) ? v.boxes : []
    return {
      boxes: Array.from({ length: questions }, (_, i) => {
        const b = boxes[i] as Partial<AnswerBox> | undefined
        return { text: typeof b?.text === 'string' ? b.text : '', decide: b?.decide === true }
      }),
      extra: typeof v.extra === 'string' ? v.extra : ''
    }
  } catch {
    return emptySheet(questions)
  }
}

/** How many boxes a stored sheet holds (a round may ask 1 to 8 questions, S4); 0 when it cannot be read. */
export function storedBoxCount(json: string): number {
  try {
    const v = JSON.parse(json) as Partial<AnswerSheet>
    return Array.isArray(v.boxes) ? v.boxes.length : 0
  } catch {
    return 0
  }
}

/** A stored sheet read with as many boxes as it holds, so text in box 6 to 8 is never cut away. */
export function parseStoredSheet(json: string): AnswerSheet {
  return parseSheet(json, storedBoxCount(json))
}

/** Has the author typed or chosen anything? A sheet with nothing is not worth keeping or conflicting. */
export function sheetHasText(sheet: AnswerSheet): boolean {
  return sheet.extra.trim() !== '' || sheet.boxes.some((b) => b.decide || b.text.trim() !== '')
}

/** One answer per question: You decide, the typed (or tapped) text, or blank. */
export function answersOf(sheet: AnswerSheet): GuidedAnswer[] {
  return sheet.boxes.map((b): GuidedAnswer => (b.decide ? { kind: 'youDecide' } : b.text.trim() !== '' ? { kind: 'text', text: b.text } : { kind: 'blank' }))
}

/** A sentence when an answer or the extra note is longer than main takes (it is never cut). */
export function sheetProblem(sheet: AnswerSheet): string | null {
  const limit = GUIDED_SCENE_LIMITS.answer
  const long = sheet.boxes.findIndex((b) => !b.decide && b.text.length > limit)
  if (long >= 0) return `Answer ${long + 1} is longer than ${limit.toLocaleString('en-US')} characters. Shorten it first.`
  if (sheet.extra.length > limit) return `"Anything else" is longer than ${limit.toLocaleString('en-US')} characters. Shorten it first.`
  return null
}

/** The body of a submit. `asNewRound`: Use my answers (the round was already submitted by another screen). */
export function submitOf(round: Pick<GuidedRound, 'id'>, sheet: AnswerSheet, asNewRound: boolean): GuidedSubmit {
  return { roundId: round.id, answers: answersOf(sheet), extra: sheet.extra, ...(asNewRound ? { asNewRound: true } : {}) }
}

/** An answer as read-only text (a sent or earlier round). */
export function answerText(a: GuidedAnswer | undefined): string {
  if (!a) return '(no answer)'
  if (a.kind === 'youDecide') return 'You decide'
  if (a.kind === 'blank') return '(left blank)'
  return a.text
}

// ---------------------------------------------------------------------------------------------
// Typed boxes: whose text is it, and when is its owner gone
// ---------------------------------------------------------------------------------------------

/**
 * The kinds of typed text. The id after the kind says what it was typed for: answers = the round, planNote and planEdit =
 * the plan, versionEdit / changeNote / againNote = the version, itemEdit = "<approvalId>/<itemId>".
 */
export type TypedKind = 'answers' | 'planNote' | 'planEdit' | 'versionEdit' | 'changeNote' | 'againNote' | 'itemEdit' | 'fixNote'

export const TYPED_LABELS: Record<TypedKind, string> = {
  fixNote: 'Your note for Fix',
  answers: 'Your answers',
  planNote: 'Your note for Change something',
  planEdit: 'Your edits to the scene plan',
  versionEdit: 'Your edit of the scene text',
  changeNote: 'Your note for Ask for changes',
  againNote: 'Your note for Write it again',
  itemEdit: 'Your edit of a saved item'
}

export const typedLabel = (kind: TypedKind): string => TYPED_LABELS[kind]

/**
 * Is what the text was typed for gone from this view? Then the text is shown once as "Not sent" with Copy.
 * answers: the round is not the last round any more. plan boxes: the plan is not the active plan. version boxes: no such version.
 */
export function typedOwnerGone(kind: TypedKind, id: string, view: Pick<GuidedSceneView, 'index' | 'continuity'>): boolean {
  const ix = view.index
  if (!ix) return true
  switch (kind) {
    case 'answers':
      return lastRound(view)?.id !== id
    case 'planNote':
    case 'planEdit':
      return ix.activePlan !== id
    case 'versionEdit':
    case 'changeNote':
    case 'againNote':
      return !ix.versions.some((v) => v.id === id)
    case 'itemEdit': {
      const [approvalId, itemId] = id.split('/')
      return !view.continuity || view.continuity.approvalId !== approvalId || !view.continuity.items.some((i) => i.id === itemId)
    }
    case 'fixNote': {
      // "<versionId>/<finding key>": gone with its version, or when the check was replaced by one without that finding.
      const [versionId, key] = id.split('/')
      if (!ix.versions.some((v) => v.id === versionId)) return true
      const check = sceneCheckOf(ix)
      return !check || !check.findings.some((f) => f.key === key)
    }
  }
}

/** A typed box as plain text, for "Not sent" and Copy. */
export function typedReadable(kind: TypedKind, id: string, text: string, view: Pick<GuidedSceneView, 'rounds'> | null): string {
  if (kind === 'answers') {
    const round = view?.rounds.find((r) => r.id === id)
    const sheet = parseSheet(text, round?.questions.length ?? storedBoxCount(text))
    const parts = sheet.boxes.map((b, i) => (b.decide ? `${i + 1}. You decide` : b.text.trim() ? `${i + 1}. ${b.text.trim()}` : '')).filter(Boolean)
    if (sheet.extra.trim()) parts.push(`Anything else: ${sheet.extra.trim()}`)
    return parts.join('\n')
  }
  if (kind === 'planEdit') {
    try {
      const f = JSON.parse(text) as Partial<PlanForm>
      const out = (f.beats ?? []).map((b, i) => `${i + 1}. ${b}`)
      for (const [label, v] of [['Where', f.where], ['Mood', f.mood], ['Must include', f.mustInclude], ['Avoid', f.avoid], ['Target words', f.targetWords], ['Ending', f.ending]] as const) {
        if (typeof v === 'string' && v.trim()) out.push(`${label}: ${v.replace(/\r?\n/g, '; ')}`)
      }
      return out.join('\n')
    } catch {
      return text
    }
  }
  if (kind === 'itemEdit') {
    try {
      const v = (JSON.parse(text) as { value?: GuidedItemEdit }).value
      if (v?.kind === 'text') return v.text
      if (v?.kind === 'fact') return v.value ?? ''
    } catch {
      // The raw text below.
    }
  }
  return text
}

// ---------------------------------------------------------------------------------------------
// The buttons (11.2): sceneActions, and only local conditions that remove
// ---------------------------------------------------------------------------------------------

export type SceneCan = Record<GuidedSceneAction, boolean>

export interface UiContext {
  /** This screen holds typed answers for the last round (so Use my answers means something). */
  mineForLastRound: boolean
}

export function lastRound(view: Pick<GuidedSceneView, 'index'> | null): { id: string; at: string; submitted: boolean } | null {
  const rounds = view?.index?.rounds ?? []
  return rounds.length > 0 ? rounds[rounds.length - 1] : null
}

/**
 * What the scene's buttons offer now. `job` is the live job the screen follows (a stale view.job must not hide a
 * running one). The step rules come from sceneActions; the checks added here only remove: a damaged part cannot be
 * approved, changed or used, and Use my answers needs the answers this screen typed.
 */
export function sceneCan(view: GuidedSceneView | null, job: GuidedSceneJob | null, ctx: UiContext): SceneCan {
  const none = Object.fromEntries(GUIDED_SCENE_ACTIONS.map((a) => [a, false])) as SceneCan
  if (!view) return none
  const allowed = new Set(sceneActions(view, job))
  const can = Object.fromEntries(GUIDED_SCENE_ACTIONS.map((a) => [a, allowed.has(a)])) as SceneCan
  const active = view.index?.activeVersion ?? null
  if (active && view.damagedParts.includes(active)) {
    can.approve = false
    can.askForChanges = false
    // S4: a damaged version cannot be checked, and a Fix is an Ask for changes.
    can.check = false
    can.fix = false
  }
  if (!ctx.mineForLastRound) can.useMyAnswers = false
  if (can.stop && !(job && isLiveSceneJob(job))) can.stop = false
  return can
}

/** Does this screen hold typed answers for the last round (so Use my answers means something)? `typed` = the answers box's text. */
export function hasMineForLastRound(view: Pick<GuidedSceneView, 'index' | 'rounds'> | null, typed: string): boolean {
  const last = lastRound(view)
  if (!view || !last || typed === '') return false
  const round = view.rounds.find((r) => r.id === last.id)
  return sheetHasText(parseSheet(typed, round?.questions.length ?? storedBoxCount(typed)))
}

/** Is a given version one the author may select, approve or change (readable)? */
export function versionReadable(view: Pick<GuidedSceneView, 'damagedParts'>, versionId: string): boolean {
  return !view.damagedParts.includes(versionId)
}

/** Which job Retry should repeat: the kind of the failed job when it is known, otherwise either (two buttons). */
export function retryChoice(job: Pick<GuidedSceneJob, 'kind'> | null, remembered: 'questions' | 'plan' | null, submittedFor?: 'questions' | 'plan' | null): 'questions' | 'plan' | 'either' {
  // Main records what the round was submitted for: that is the step Retry repeats.
  if (submittedFor) return submittedFor
  if (job?.kind === 'questions' || job?.kind === 'plan') return job.kind
  return remembered ?? 'either'
}

/** The scene's outline fields as the screen shows them: Write this scene's compare-and-set. */
export function outlineShownOf(scene: Pick<NovelScene, 'beats' | 'pov' | 'present' | 'targetWords'>): GuidedOutlineShown {
  return { beats: scene.beats, pov: scene.pov, present: [...scene.present], targetWords: scene.targetWords }
}

/** Where a scene is in the outline: "Chapter 3, Scene 2". */
export function sceneLocation(outline: NovelOutline | null, sceneId: string): { chapterId: string; chapterNo: number; sceneNo: number; chapterTitle: string; title: string; scene: NovelScene } | null {
  if (!outline) return null
  for (let c = 0; c < outline.chapters.length; c++) {
    const chapter = outline.chapters[c]
    const s = chapter.scenes.findIndex((x) => x.id === sceneId)
    if (s >= 0) return { chapterId: chapter.id, chapterNo: c + 1, sceneNo: s + 1, chapterTitle: chapter.title, title: chapter.scenes[s].title, scene: chapter.scenes[s] }
  }
  return null
}

export function locationLabel(loc: { chapterNo: number; sceneNo: number } | null): string {
  return loc ? `Chapter ${loc.chapterNo}, Scene ${loc.sceneNo}` : 'This scene'
}

// ---------------------------------------------------------------------------------------------
// Step marks and job labels
// ---------------------------------------------------------------------------------------------

export type SceneMarkTone = 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'

/** The mark on a scene row of the chapter guide (11.7). */
export function sceneMark(summary: GuidedSceneSummary | undefined): { label: string; tone: SceneMarkTone } {
  if (!summary || summary.step === 'none') return { label: 'Not started', tone: 'neutral' }
  if (summary.damaged) return { label: 'Damaged', tone: 'danger' }
  // S4: a reopened scene is at Review but is not approved (12.2).
  if (summary.reopened) return { label: 'Reopened', tone: 'warn' }
  if (summary.step === 'approved') return summary.changedSinceApproval ? { label: 'Changed since approval', tone: 'warn' } : { label: 'Approved', tone: 'ok' }
  const labels: Record<Exclude<GuidedSceneStep, 'approved'>, string> = { questions: 'Questions', plan: 'Plan', drafting: 'Drafting', review: 'Review' }
  return { label: labels[summary.step], tone: 'accent' }
}

/** A scene with a version (or an approval): the chapter lock of S2 counts it as written. Main says so in `drafted`. */
export function isDrafted(summary: GuidedSceneSummary | undefined): boolean {
  return summary?.drafted === true
}

export const STEP_MARKS: { step: GuidedSceneStep; label: string }[] = [
  { step: 'questions', label: 'Questions' },
  { step: 'plan', label: 'Plan' },
  { step: 'drafting', label: 'Draft' },
  { step: 'review', label: 'Review' },
  { step: 'approved', label: 'Approved' }
]

/** The step the header marks: the scene's, or none for a scene that is not started. */
export function currentStep(view: Pick<GuidedSceneView, 'index'> | null): GuidedSceneStep | null {
  return view?.index?.step ?? null
}

const WORKING: Record<GuidedSceneJob['kind'], string> = {
  questions: 'Thinking of questions',
  plan: 'Writing the scene plan',
  draft: 'Writing the scene',
  change: 'Working on the changes',
  continuity: 'Saving what the scene changed',
  check: 'Checking the scene'
}

/** The strip's sentence: "Writing the scene. Beat 2 of 5." */
export function sceneJobLabel(job: GuidedSceneJob): string {
  const waiting = job.status === 'queued' || job.status === 'waiting'
  const beat = job.progress ? ` Beat ${job.progress.beat} of ${job.progress.of}.` : ''
  return `${WORKING[job.kind]}${waiting ? '. Waiting for the model.' : '.'}${waiting ? '' : beat}`
}

/** "Beat 2 of 5" for the draft view. */
export function beatLabel(job: Pick<GuidedSceneJob, 'progress'> | null): string | null {
  return job?.progress ? `Beat ${job.progress.beat} of ${job.progress.of}` : null
}

export function shortTime(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
}

/** The line above the questions or the card (11.6), or null. Only an unapproved scene's questions and plan show it. */
export function staleLine(view: GuidedSceneView | null): string | null {
  const step = view?.index?.step
  if (!view || (step !== 'questions' && step !== 'plan') || view.staleBasis.length === 0) return null
  const what = step === 'questions' ? 'these questions were' : 'this plan was'
  return `Saved details changed since ${what} written. ${view.staleBasis.map((b) => `${b.label}.`).join(' ')}`
}

// ---------------------------------------------------------------------------------------------
// The scene plan card
// ---------------------------------------------------------------------------------------------

/** The plan's fields as the Edit form holds them (text boxes). */
export interface PlanForm {
  beats: string[]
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

export function planFormOf(plan: GuidedScenePlan): PlanForm {
  return {
    beats: [...plan.beats],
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

export function parsePlanForm(json: string, base: GuidedScenePlan): PlanForm {
  try {
    const v = JSON.parse(json) as Partial<PlanForm>
    const f = planFormOf(base)
    return {
      beats: Array.isArray(v.beats) && v.beats.every((b) => typeof b === 'string') ? v.beats : f.beats,
      pov: typeof v.pov === 'string' || v.pov === null ? v.pov : f.pov,
      present: Array.isArray(v.present) ? v.present.filter((p): p is string => typeof p === 'string') : f.present,
      where: typeof v.where === 'string' ? v.where : f.where,
      mood: typeof v.mood === 'string' ? v.mood : f.mood,
      mustInclude: typeof v.mustInclude === 'string' ? v.mustInclude : f.mustInclude,
      avoid: typeof v.avoid === 'string' ? v.avoid : f.avoid,
      targetWords: typeof v.targetWords === 'string' ? v.targetWords : f.targetWords,
      ending: typeof v.ending === 'string' ? v.ending : f.ending
    }
  } catch {
    return planFormOf(base)
  }
}

const lines = (text: string): string[] => text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean)

/** The plan the form holds, or the sentence that says what to fix (nothing is cut). */
export function planFromForm(form: PlanForm, base: GuidedScenePlan): { plan: GuidedScenePlan } | { problem: string } {
  const L = GUIDED_SCENE_LIMITS
  const beats = form.beats.map((b) => b.trim()).filter(Boolean)
  if (beats.length < L.beatsMin || beats.length > L.beatsMax) return { problem: `A scene plan needs ${L.beatsMin} to ${L.beatsMax} beats.` }
  if (beats.some((b) => b.length > L.beatChars)) return { problem: `A beat is longer than ${L.beatChars.toLocaleString('en-US')} characters.` }
  for (const [name, v] of [['Where', form.where], ['Mood', form.mood], ['Ending', form.ending]] as const) {
    if (v.length > L.planField) return { problem: `${name} is longer than ${L.planField.toLocaleString('en-US')} characters.` }
  }
  const mustInclude = lines(form.mustInclude)
  const avoid = lines(form.avoid)
  for (const [name, v] of [['Must include', mustInclude], ['Avoid', avoid]] as const) {
    if (v.length > L.listItems) return { problem: `${name} can have at most ${L.listItems} lines.` }
    if (v.some((x) => x.length > L.listItemChars)) return { problem: `A line of ${name} is longer than ${L.listItemChars} characters.` }
  }
  const target = Number(form.targetWords.trim())
  if (!Number.isInteger(target) || target < L.targetWordsMin || target > L.targetWordsMax) {
    return { problem: `Target words must be a whole number from ${L.targetWordsMin.toLocaleString('en-US')} to ${L.targetWordsMax.toLocaleString('en-US')}.` }
  }
  const povChanged = form.pov !== base.pov
  const present = form.present.filter((p, i, a) => a.indexOf(p) === i)
  return {
    plan: {
      beats,
      pov: form.pov,
      present,
      // A name that matched no entry stays listed until the author picks someone else or adds the character.
      missingPov: povChanged ? null : base.missingPov,
      missingPresent: base.missingPresent,
      where: form.where.trim(),
      mood: form.mood.trim(),
      mustInclude,
      avoid,
      targetWords: target,
      ending: form.ending.trim()
    }
  }
}

/** Has the author changed the plan on the form? */
export function planFormChanged(form: PlanForm, base: GuidedScenePlan): boolean {
  const r = planFromForm(form, base)
  if ('problem' in r) return true
  return JSON.stringify(r.plan) !== JSON.stringify(base)
}

// ---------------------------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------------------------

const FROM_LABEL: Record<GuidedVersionMeta['from'], string> = {
  draft: 'Draft',
  again: 'Written again',
  change: 'Changes accepted',
  part: 'Selected part changed',
  edit: 'Your edit',
  file: 'Text from the file'
}

export function versionTitle(v: GuidedVersionMeta): string {
  return `${FROM_LABEL[v.from]}${v.finish === 'stopped' ? ' (stopped)' : ''}`
}

/** The small print of a version: its plan ("from the plan of ..."), note, model, time, words. */
export function versionDetails(v: GuidedVersionMeta, plans: { id: string; at: string }[]): string[] {
  const out: string[] = []
  const plan = v.planId ? plans.find((p) => p.id === v.planId) : null
  if (plan) out.push(`from the plan of ${shortTime(plan.at)}`)
  if (v.note.trim()) out.push(`note: ${v.note.trim()}`)
  if (v.modelId) out.push(v.modelId)
  out.push(shortTime(v.at))
  out.push(`${v.words.toLocaleString('en-US')} ${v.words === 1 ? 'word' : 'words'}`)
  if (v.beats) out.push(`${v.beats.done} of ${v.beats.of} beats`)
  return out
}

// ---------------------------------------------------------------------------------------------
// Offsets: CodeMirror counts line breaks as one character, a version's text may hold CRLF
// ---------------------------------------------------------------------------------------------

/** The text as CodeMirror holds it: CRLF and lone CR become LF. */
export function toLf(text: string): string {
  return text.replace(/\r\n?/g, '\n')
}

/** The offset in `text` that is `lf` characters into toLf(text). */
export function lfToTextOffset(text: string, lf: number): number {
  let i = 0
  let n = 0
  while (n < lf && i < text.length) {
    i += text[i] === '\r' && text[i + 1] === '\n' ? 2 : 1
    n++
  }
  return i
}

/** The offset in toLf(text) that is `offset` characters into `text`. */
export function textToLfOffset(text: string, offset: number): number {
  let i = 0
  let n = 0
  while (i < offset && i < text.length) {
    i += text[i] === '\r' && text[i + 1] === '\n' ? 2 : 1
    n++
  }
  return n
}

/** The selected part: the editor's selection widened to whole paragraphs, in the version text's own offsets. */
export function partRange(text: string, selection: { from: number; to: number } | null): { from: number; to: number; first: number; last: number } | null {
  if (!selection) return null
  return widenToParagraphs(text, { from: lfToTextOffset(text, selection.from), to: lfToTextOffset(text, selection.to) })
}

/** "Paragraph 2" or "Paragraphs 2 to 3" for a widened range. */
export function partLabel(range: { first: number; last: number }): string {
  return range.first === range.last ? `Paragraph ${range.first + 1}` : `Paragraphs ${range.first + 1} to ${range.last + 1}`
}

/** A saved version's text keeps the line ending of the version it was made from. */
export function textLikeBase(base: string, text: string): string {
  const crlf = base.includes('\r\n')
  return crlf ? text.replace(/\r?\n/g, '\r\n') : text.replace(/\r\n/g, '\n')
}

// ---------------------------------------------------------------------------------------------
// Tracked changes
// ---------------------------------------------------------------------------------------------

export interface ChangeCard {
  /** Index into change.edits (what guided:decideChange takes). */
  index: number
  paragraph: number
  oldText: string
  newText: string
}

/** One card per edit: the paragraphs it replaces and the new text. */
export function changeCards(base: string, change: Pick<GuidedTrackedChange, 'edits'>): ChangeCard[] {
  return change.edits.map((e, index) => ({ index, paragraph: e.paragraph, oldText: base.slice(e.from, e.to), newText: e.newText }))
}

/** Does the change still fit the version it was made for? A change made for another text is only offered Reject. */
export function changeFits(baseText: string | null, baseTextHash: string | null, change: Pick<GuidedTrackedChange, 'baseTextHash'>): boolean {
  if (baseText === null) return false
  return baseTextHash === null || baseTextHash === change.baseTextHash
}

/** The text with the accepted edits applied; null when they do not fit the base. */
export function acceptedText(base: string, change: Pick<GuidedTrackedChange, 'edits'>, accepted: ReadonlySet<number>): string | null {
  try {
    return applyParagraphEdits(
      base,
      change.edits.filter((_, i) => accepted.has(i))
    )
  } catch {
    return null
  }
}

export interface DiffRun {
  text: string
  kind: 'same' | 'del' | 'ins'
}

/** A word diff of two texts (for the old and new text of a change card); very long texts are shown as one removal and one insertion. */
export function wordDiff(a: string, b: string): DiffRun[] {
  const x = a.split(/(\s+)/).filter((t) => t !== '')
  const y = b.split(/(\s+)/).filter((t) => t !== '')
  if (x.length * y.length > 200_000) return [...(a ? [{ text: a, kind: 'del' as const }] : []), ...(b ? [{ text: b, kind: 'ins' as const }] : [])]
  const w = y.length + 1
  const table = new Uint32Array((x.length + 1) * w)
  for (let i = x.length - 1; i >= 0; i--) {
    for (let j = y.length - 1; j >= 0; j--) {
      table[i * w + j] = x[i] === y[j] ? table[(i + 1) * w + j + 1] + 1 : Math.max(table[(i + 1) * w + j], table[i * w + j + 1])
    }
  }
  const out: DiffRun[] = []
  const push = (kind: DiffRun['kind'], text: string): void => {
    const last = out[out.length - 1]
    if (last && last.kind === kind) last.text += text
    else out.push({ kind, text })
  }
  let i = 0
  let j = 0
  while (i < x.length && j < y.length) {
    if (x[i] === y[j]) {
      push('same', x[i])
      i++
      j++
    } else if (table[(i + 1) * w + j] >= table[i * w + j + 1]) push('del', x[i++])
    else push('ins', y[j++])
  }
  while (i < x.length) push('del', x[i++])
  while (j < y.length) push('ins', y[j++])
  return out
}

/** How many paragraphs a text has (for the words under a part selection). */
export function paragraphCount(text: string): number {
  return paragraphSpans(text).length
}

// ---------------------------------------------------------------------------------------------
// Continuity panel (11.5, 11.7)
// ---------------------------------------------------------------------------------------------

export const STEP_LABELS: Record<GuidedStepName, string> = {
  summary: 'Scene summary',
  entries: 'New characters, places and things',
  state: 'Tracked facts',
  chapter: 'Chapter summary'
}

export const STEP_STATE_LABELS: Record<GuidedStepState, string> = {
  todo: 'Waiting',
  recorded: 'Ready to save',
  done: 'Saved',
  notSaved: 'Not saved',
  failed: 'Failed',
  notNeeded: 'Not needed'
}

export const CONTINUITY_STATUS_LABELS: Record<GuidedContinuityStatus, string> = {
  waiting: 'Waiting',
  running: 'Saving',
  saved: 'Saved',
  partial: 'Partly saved',
  failed: 'Not saved',
  blocked: 'Stopped: the scene changed',
  ended: 'Stopped by you',
  damaged: 'Record damaged'
}

const ITEM_STEP: Record<GuidedItemKind, GuidedStepName> = { summary: 'summary', entry: 'entries', stateAdd: 'state', stateEnd: 'state', stateEdit: 'state', chapterSummary: 'chapter' }

export const stepOfItem = (item: Pick<GuidedContinuityItem, 'kind'>): GuidedStepName => ITEM_STEP[item.kind]

export type ItemEditKind = 'text' | 'fact' | 'entry'

export interface ItemRow {
  item: GuidedContinuityItem
  statusLabel: string
  tone: SceneMarkTone
  /** Why it was not saved, or a note ("Changed outside guided writing since"). */
  reason: string | null
  canUndo: boolean
  canEdit: boolean
  editKind: ItemEditKind | null
  /** A not-saved new entry: Add opens the entry wizard with its name and description. */
  add: { name: string; description: string; template: 'character' | 'place' | 'group' | 'item' } | null
  /** An Undo or Edit is written down and not settled yet. */
  settling: boolean
  /** S4: kept from an earlier approval (carriedFrom). */
  carried: boolean
  /** S4: "Replaces: <the old value>" of an item that replaces a carried one in this record; null otherwise. */
  replacesLine: string | null
  /** S4: the Undo button's words: "Undo (back to the earlier value)" when the item replaces another. */
  undoLabel: string
}

const ITEM_STATUS_LABEL: Record<GuidedContinuityItem['status'], string> = {
  planned: 'Not saved yet',
  saved: 'Saved',
  edited: 'Edited',
  undone: 'Undone',
  skipped: 'Skipped',
  notSaved: 'Not saved',
  abandoned: 'Dropped',
  replaced: GUIDED_REPLACED_LABEL
}

const ITEM_TONE: Record<GuidedContinuityItem['status'], SceneMarkTone> = {
  planned: 'neutral',
  saved: 'ok',
  edited: 'ok',
  undone: 'neutral',
  skipped: 'warn',
  notSaved: 'warn',
  abandoned: 'neutral',
  replaced: 'neutral'
}

const rec = (v: unknown): Record<string, unknown> => (typeof v === 'object' && v !== null ? (v as Record<string, unknown>) : {})

/** The name, description and template of a new entry that was not saved (read defensively: `after` is `unknown`). */
export function entryAddOf(item: Pick<GuidedContinuityItem, 'kind' | 'label' | 'after'>): ItemRow['add'] {
  if (item.kind !== 'entry') return null
  // A notSaved entry row holds a GuidedEntryValue (checked here, since `after` is unknown).
  const a = rec(item.after) as Partial<GuidedEntryValue>
  const name = typeof a.name === 'string' ? a.name : ''
  if (!name) return null
  const text = typeof a.description === 'string' ? a.description : typeof a.text === 'string' ? a.text : ''
  const template = a.kind === 'character' || a.kind === 'place' || a.kind === 'group' || a.kind === 'item' ? a.kind : 'item'
  return { name, description: text.replace(/\n\nFirst seen in [^\n]*$/, ''), template }
}

/** What an item's Edit means: summary text, fact fields, or the entry's own wizard. */
export function editKindOf(item: Pick<GuidedContinuityItem, 'kind'>): ItemEditKind | null {
  if (item.kind === 'summary' || item.kind === 'chapterSummary') return 'text'
  // S4: a stateEdit is a fact Edit, as a stateAdd is (12.5).
  if (item.kind === 'stateAdd' || item.kind === 'stateEdit') return 'fact'
  if (item.kind === 'entry') return 'entry'
  return null
}

export const GUIDED_UNDO_BACK_LABEL = 'Undo (back to the earlier value)'

/** An item's value as a short line: a summary's text, a fact's value, an entry's name. Empty when it cannot be read. */
export function itemValueText(item: Pick<GuidedContinuityItem, 'kind' | 'after'>): string {
  const a = rec(item.after)
  if (item.kind === 'summary' || item.kind === 'chapterSummary') return typeof a.summary === 'string' ? a.summary.trim() : ''
  if (item.kind === 'stateAdd' || item.kind === 'stateEdit') {
    const value = typeof a.value === 'string' ? a.value.trim() : ''
    const entity = typeof a.entity === 'string' ? a.entity.trim() : ''
    const kind = typeof a.kind === 'string' ? a.kind : ''
    return [entity, kind, value].filter(Boolean).join(': ')
  }
  if (item.kind === 'entry') return typeof a.name === 'string' ? a.name : ''
  return ''
}

/**
 * The replaced item's value for the "Replaces:" line. A fact's label is made by the engine with the entity's display name
 * ("Adds: Oskar — carries: ..."), while its stored value holds the lower-case key, so the label (minus its verb) is used.
 */
export function replacedValueText(old: Pick<GuidedContinuityItem, 'kind' | 'after' | 'label'>): string {
  if (old.kind === 'stateAdd' || old.kind === 'stateEdit') {
    const named = typeof old.label === 'string' ? old.label.replace(/^(Adds|Changes):\s*/, '').trim() : ''
    if (named) return named
  }
  return itemValueText(old)
}

/** The item's Undo and Edit buttons: from the step rules (sceneCan), then what only this item decides. */
export function itemRow(item: GuidedContinuityItem, can: Pick<SceneCan, 'undoItem' | 'editItem'>, refusedUndo: boolean, items: readonly GuidedContinuityItem[] = []): ItemRow {
  const old = item.replaces ? items.find((i) => i.id === item.replaces) : undefined
  const oldText = old ? replacedValueText(old) : ''
  const applied = item.status === 'saved' || item.status === 'edited'
  const settling = item.pending !== null
  const noop = sameJson(item.before, item.after)
  const editKind = editKindOf(item)
  return {
    item,
    statusLabel: ITEM_STATUS_LABEL[item.status],
    tone: ITEM_TONE[item.status],
    reason: item.reason,
    canUndo: can.undoItem && applied && !settling && !noop && !refusedUndo,
    // An entry's Edit opens its wizard and needs the entry; a summary or fact edit needs the saved value.
    canEdit: can.editItem && applied && !settling && editKind !== null && (editKind !== 'entry' || (item.target.kind === 'entry' && item.target.entryId !== null)),
    editKind,
    add: item.status === 'notSaved' && item.kind === 'entry' ? entryAddOf(item) : null,
    settling,
    carried: !!item.carriedFrom,
    replacesLine: old ? (oldText ? `Replaces: ${oldText}` : 'Replaces an earlier value') : null,
    // Undo of a replacing item brings the replaced one back (12.5); with the old one trimmed away it still restores by value.
    undoLabel: item.replaces ? GUIDED_UNDO_BACK_LABEL : 'Undo'
  }
}

function sameJson(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

export interface ContinuitySection {
  id: 'run' | 'kept' | 'replaced'
  /** null: no title (a record of one run). */
  title: string | null
  folded: boolean
  groups: { step: GuidedStepName; label: string; rows: ItemRow[] }[]
}

export const CONTINUITY_RUN_TITLE = 'This run'
export const CONTINUITY_KEPT_TITLE = 'Kept from the earlier approval'
export const CONTINUITY_REPLACED_TITLE = 'Replaced'

function groupRows(rows: ItemRow[]): ContinuitySection['groups'] {
  return GUIDED_STEP_ORDER.map((step) => ({ step, label: STEP_LABELS[step], rows: rows.filter((r) => stepOfItem(r.item) === step) })).filter((g) => g.rows.length > 0)
}

export interface ContinuityModel {
  status: GuidedContinuityStatus | null
  statusLabel: string
  /** A sentence under the status (blocked, damaged, waiting). */
  explanation: string | null
  /** The one button of the panel: Retry continuity (failed, partial), Save continuity now (waiting). */
  retry: { label: 'Retry continuity' | 'Save continuity now' } | null
  /** Stop continuity for this scene: blocked and damaged (and, from the step rules, failed and partial). */
  canStop: boolean
  steps: { name: GuidedStepName; label: string; state: GuidedStepState; stateLabel: string }[]
  groups: { step: GuidedStepName; label: string; rows: ItemRow[] }[]
  /**
   * S4 (12.9): the same rows in the panel's groups. After a first approval only `run` exists and is not titled; after a
   * rerun: This run, Kept from the earlier approval, and Replaced (folded).
   */
  sections: ContinuitySection[]
  /** The record belongs to the approval the scene was reopened from (Undo and Edit only). */
  reopened: boolean
  notes: string[]
  /** `replyId`: the kept whole reply of the step (guided:replyText); `raw` is the cut one in the record. */
  failures: { step: GuidedStepName; label: string; error: string; raw: string; replyId: string | null }[]
}

/**
 * What the continuity panel shows. A damaged record shows only the explanation and Stop continuity (nothing is
 * reconstructed). A blocked one keeps Undo and Edit on its saved items; only its Retry goes away.
 */
export function continuityModel(view: GuidedSceneView | null, can: SceneCan, refusedUndo: ReadonlySet<string>): ContinuityModel {
  const status = view ? continuityStatusOf(view.index, view.continuity) : null
  const record: GuidedContinuityRecord | null = view?.continuity ?? null
  const reopened = !!view?.index?.reopened
  const base: ContinuityModel = { status, statusLabel: status ? CONTINUITY_STATUS_LABELS[status] : '', explanation: null, retry: null, canStop: can.stopContinuity, steps: [], groups: [], sections: [], reopened, notes: [], failures: [] }
  if (!status) return base
  if (status === 'damaged' || !record) return { ...base, explanation: GUIDED_CONTINUITY_DAMAGED_MESSAGE }
  const steps = (['summary', 'entries', 'state', 'chapter'] as GuidedStepName[]).map((name) => ({ name, label: STEP_LABELS[name], state: record.steps[name], stateLabel: STEP_STATE_LABELS[record.steps[name]] }))
  const allRows = record.items.map((i) => itemRow(i, can, refusedUndo.has(i.id), record.items))
  const groups = groupRows(allRows)
  // S4 (12.9): carried items that are live are "kept"; a replaced item is folded away; everything else is this run.
  const replacedRows = allRows.filter((r) => r.item.status === 'replaced')
  const keptRows = allRows.filter((r) => r.item.status !== 'replaced' && r.carried)
  const runRows = allRows.filter((r) => r.item.status !== 'replaced' && !r.carried)
  const rerun = record.mode === 'rerun' || keptRows.length > 0 || replacedRows.length > 0
  const sections: ContinuitySection[] = rerun
    ? [
        { id: 'run' as const, title: CONTINUITY_RUN_TITLE, folded: false, groups: groupRows(runRows) },
        { id: 'kept' as const, title: CONTINUITY_KEPT_TITLE, folded: false, groups: groupRows(keptRows) },
        { id: 'replaced' as const, title: CONTINUITY_REPLACED_TITLE, folded: true, groups: groupRows(replacedRows) }
      ].filter((s) => s.groups.length > 0)
    : [{ id: 'run' as const, title: null, folded: false, groups }]
  const retry = can.retryContinuity && status !== 'blocked' ? { label: status === 'waiting' ? ('Save continuity now' as const) : ('Retry continuity' as const) } : null
  const explanation =
    status === 'blocked'
      ? continuityBlockedMessage(record)
      : status === 'waiting'
        ? 'Continuity has not been saved yet.'
        : status === 'running'
          ? 'Saving what this scene changed in the story.'
          : status === 'failed'
            ? 'Nothing could be saved for continuity.'
            : status === 'partial'
              ? 'Some of it could not be saved.'
              : null
  return {
    ...base,
    explanation,
    retry,
    steps,
    groups,
    sections,
    notes: record.notes,
    failures: record.failures.map((f) => ({ step: f.step, label: STEP_LABELS[f.step], error: f.error, raw: f.raw, replyId: record.replies?.[f.step] ?? null }))
  }
}

/** Rows that stand for "past a ceiling" notes use these two sentences; the panel keeps them readable as they are. */
export const CEILING_REASONS: readonly string[] = [GUIDED_TOO_MANY_ENTRIES, GUIDED_TOO_MANY_CHANGES]

// ---------------------------------------------------------------------------------------------
// Requests the screens build (every one carries the ids the screen showed)
// ---------------------------------------------------------------------------------------------

/** Ask me more at the plan step. The contract has no request of its own, so it is Use my answers' shape on the last round. */
export function askMoreFromPlanRequest(folder: string, sceneId: string, round: GuidedRound): GuidedSceneJobRequest {
  return { folder, sceneId, kind: 'questions', mode: 'more', submit: { roundId: round.id, answers: round.answers ?? [], extra: round.extra, asNewRound: true } }
}

// ---------------------------------------------------------------------------------------------
// S4 (section 12): Reopen, Update continuity, Check, earlier approvals
// ---------------------------------------------------------------------------------------------

export const GUIDED_REOPEN_HINT = 'Continuity runs again when you approve it again.'
export const GUIDED_UPDATE_HINT = 'Uses the text in the scene file now as the approved text, and runs continuity again with Undo.'
export const GUIDED_FIX_NOT_FOUND_HINT = `${GUIDED_QUOTE_NOT_FOUND}. Select a paragraph in the text, then ask for the change.`

/** The line under the step marks while a scene is reopened (12.9), or null. */
export function reopenedLine(index: Pick<GuidedSceneIndex, 'reopened'> | null | undefined): string | null {
  if (!index?.reopened) return null
  return `Reopened from the approval of ${shortTime(index.reopened.approval.at)}. Approve to save it again; continuity then runs again with Undo.`
}

export interface ApprovedActions {
  /** Changed since approval: the scene file is not the approved text any more. */
  changed: boolean
  reopen: boolean
  updateContinuity: boolean
  /** Open in the Editor is offered next to Update continuity. */
  openInEditor: boolean
  /** The file was emptied after approval: the engine's sentence (Update continuity is hidden then); null otherwise. */
  emptyLine: string | null
}

/** The approved scene's buttons (12.9): each only when the step rules (sceneCan) allow it. */
export function approvedActions(view: GuidedSceneView | null, can: Pick<SceneCan, 'reopen' | 'updateContinuity'>): ApprovedActions {
  const approved = view?.index?.step === 'approved' ? view.index.approved : null
  const changed = !!view && !!approved && view.file.hash !== approved.fileHash
  const emptied = changed && view?.file.words === 0
  return { changed, reopen: can.reopen, updateContinuity: can.updateContinuity, openInEditor: changed, emptyLine: emptied ? GUIDED_UPDATE_EMPTY_MESSAGE : null }
}

/** The "Written before ... was approved again." lines of a scene (12.2), from the view; empty from an S3 computer. */
export function writtenBeforeLines(view: Pick<GuidedSceneView, 'writtenBefore'> | null): { sceneId: string; line: string }[] {
  return (view?.writtenBefore ?? []).map((w) => ({ sceneId: w.sceneId, line: w.label }))
}

// ---- Check (12.6)

export interface CheckFindingRow {
  finding: GuidedSceneCheckFinding
  key: string
  dismissed: boolean
  /** Where the quote sits in the version text (the text's own offsets); null = "Not found in the text". */
  range: { from: number; to: number } | null
  /** A Fix of this finding was sent from this window and its change still waits. */
  waiting: boolean
}

export interface CheckModel {
  check: GuidedCheck | null
  /** The check was made for the version in use, with the same text. */
  current: boolean
  /** "This check was made for another version." (with Check again); null when current or there is no check. */
  otherVersion: string | null
  rows: CheckFindingRow[]
  /** Dismissed findings that are not listed (Show dismissed brings them back). */
  hidden: number
  warnings: string[]
}

/**
 * The findings the panel lists: the check's, minus the scene's dismissed keys unless `showDismissed`. A check made for another
 * version lists nothing (its offsets belong to another text): only Check again is offered.
 */
export function checkModel(view: GuidedSceneView | null, text: string | null, showDismissed: boolean): CheckModel {
  const ix = view?.index ?? null
  // "Fix waiting": the change file of the version in use names the finding it was asked for (it survives a reload).
  const waitingKeys = new Set<string>(view?.change?.findingKey && view.change.baseVersionId === ix?.activeVersion ? [view.change.findingKey] : [])
  const check = sceneCheckOf(ix)
  const none: CheckModel = { check, current: false, otherVersion: null, rows: [], hidden: 0, warnings: [], }
  if (!view || !ix || !check) return none
  const meta = ix.versions.find((v) => v.id === ix.activeVersion)
  const current = !!meta && check.versionId === meta.id && check.textHash === meta.textHash
  if (!current) return { ...none, otherVersion: GUIDED_CHECK_OTHER_VERSION_MESSAGE, warnings: check.warnings }
  const dismissedKeys = new Set(view.dismissed ?? [])
  const all = check.findings.map((f): CheckFindingRow => ({
    finding: f,
    key: f.key,
    dismissed: dismissedKeys.has(f.key),
    range: text === null ? null : locateQuote(text, f.quote),
    waiting: waitingKeys.has(f.key)
  }))
  const rows = showDismissed ? all : all.filter((r) => !r.dismissed)
  return { check, current: true, otherVersion: null, rows, hidden: all.filter((r) => r.dismissed).length, warnings: check.warnings }
}

/**
 * What Fix does with a finding (12.6): the quote's range widened to whole paragraphs (null when the quote is not in the text,
 * the author then picks a paragraph), and the note box: the suggestion, appended to what the author already typed.
 */
export function fixPlan(
  text: string,
  finding: Pick<GuidedSceneCheckFinding, 'quote' | 'suggestion' | 'problem'>,
  typedNote: string
): { part: { from: number; to: number; first: number; last: number } | null; note: string } {
  const found = locateQuote(text, finding.quote)
  const part = found ? widenToParagraphs(text, found) : null
  const suggestion = (finding.suggestion.trim() || finding.problem.trim()).trim()
  const typed = typedNote.trim()
  const note = typed === '' ? suggestion : suggestion === '' || typed.includes(suggestion) ? typedNote : `${typedNote.replace(/\s+$/, '')}\n\n${suggestion}`
  return { part, note }
}

/** The id of a Fix note box: "<versionId>/<finding key>". */
export const fixNoteId = (versionId: string, key: string): string => `${versionId}/${key}`

export function parseFixNoteId(id: string): { versionId: string; key: string } {
  const at = id.indexOf('/')
  return at < 0 ? { versionId: id, key: '' } : { versionId: id.slice(0, at), key: id.slice(at + 1) }
}

// ---- Earlier approvals (12.5, 12.9)

export interface EarlierRow {
  approvalId: string
  at: string
  /** "Replaced by the approval of <time>". */
  replacedBy: string
  hasRecord: boolean
}

/** view.earlier (newest first) as rows: each is replaced by the next newer approval, the newest by the one in force. */
export function earlierRows(view: Pick<GuidedSceneView, 'earlier' | 'index'> | null): EarlierRow[] {
  const list = view?.earlier ?? []
  const ix = view?.index
  const current = ix?.approved?.at ?? ix?.reopened?.approval.at ?? null
  return list.map((e, i) => {
    const by = i === 0 ? current : list[i - 1].at
    return { approvalId: e.approvalId, at: e.at, replacedBy: by ? guidedReplacedByLine(shortTime(by)) : 'Replaced by a later approval', hasRecord: e.hasRecord }
  })
}

export interface SupersededItem {
  id: string
  label: string
  statusLabel: string
  tone: SceneMarkTone
  reason: string | null
}

export interface SupersededModel {
  steps: { name: GuidedStepName; label: string; stateLabel: string }[]
  groups: { step: GuidedStepName; label: string; rows: SupersededItem[] }[]
  notes: string[]
}

/** An earlier approval's record, read only: its steps and items as they were; a planned item reads "Not saved (replaced by a later approval)". */
export function supersededModel(record: GuidedSupersededRecord): SupersededModel {
  const rows = (step: GuidedStepName): SupersededItem[] =>
    record.items
      .filter((i) => stepOfItem(i) === step)
      .map((i) => ({ id: i.id, label: i.label, statusLabel: i.status === 'planned' ? GUIDED_SUPERSEDED_PLANNED_LABEL : ITEM_STATUS_LABEL[i.status], tone: ITEM_TONE[i.status], reason: i.reason }))
  return {
    steps: GUIDED_STEP_ORDER.map((name) => ({ name, label: STEP_LABELS[name], stateLabel: STEP_STATE_LABELS[record.steps[name]] })),
    groups: GUIDED_STEP_ORDER.map((step) => ({ step, label: STEP_LABELS[step], rows: rows(step) })).filter((g) => g.rows.length > 0),
    notes: record.notes
  }
}
