// Guided writing S3, the scene loop: file formats of <project>/.rulz/guided/scenes/<sceneId>/, the types the screens
// read, and the pure logic both screens and main use (the step rules, beats, paragraphs, next scene, staleness,
// continuity counts and ceilings, the settle tables of Undo and Edit). Design: docs/guided-writing-design.md, section 11.
// Shared with Writer for Android (sync-shared), so it imports only files the phone syncs, by relative path: types from
// ./guided and ./novel, and ./novelOutline. guided.ts imports types from this file and this file imports types from
// guided.ts: type-only both ways, so neither needs the other at load time.
import type { GuidedJobStatus } from './guided'
import type { BibleKind, CheckFinding, NovelOutline, StateFact, StateKind, UpdateStateChange } from './novel'
import { isBlankChapter } from './novelOutline'

// ---------------------------------------------------------------------------------------------
// Format, ids, limits (11.1)
// ---------------------------------------------------------------------------------------------

/**
 * The newest format the parsers read (S4, 12.1). Main writes 2 only where indexFormatFor / recordFormatFor say so;
 * every other file is still written as GUIDED_SCENE_BASE_FORMAT, byte for byte as S3 wrote it.
 */
export const GUIDED_SCENE_FORMAT = 2

/** The format S3 wrote, and S4 still writes for any file without an S4-only field. */
export const GUIDED_SCENE_BASE_FORMAT = 1

/** An outline scene id that may get a guided folder. */
export const GUIDED_SCENE_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/

/** r round (and kept continuity reply), p plan, v version, x tracked change, k continuity item, a approval, c check (S4). */
export type GuidedIdPrefix = 'r' | 'p' | 'v' | 'x' | 'k' | 'a' | 'c'

const GUIDED_ID = /^[a-z]-[a-z0-9]{10}$/
const ID_ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'

export function validSceneId(value: unknown): value is string {
  return typeof value === 'string' && GUIDED_SCENE_ID.test(value)
}

/** A round, plan, version, change, item or approval id of that prefix: the prefix, '-', 10 of [a-z0-9]. */
export function validGuidedId(prefix: GuidedIdPrefix, value: unknown): value is string {
  return typeof value === 'string' && GUIDED_ID.test(value) && value[0] === prefix
}

export function newGuidedId(prefix: GuidedIdPrefix): string {
  const bytes = new Uint8Array(10)
  globalThis.crypto.getRandomValues(bytes)
  let out = ''
  for (const b of bytes) out += ID_ALPHABET[b % ID_ALPHABET.length]
  return `${prefix}-${out}`
}

/** Size limits (11.1 table, 11.5 "Size"). Main refuses the input or cuts a model reply, with a warning. */
export const GUIDED_SCENE_LIMITS = {
  versionChars: 200_000,
  versions: 100,
  rounds: 30,
  plans: 60,
  pendingChanges: 1,
  /** Answer, "Anything else", change note: characters each. */
  answer: 4000,
  note: 4000,
  /** S4: questions per round go up to 8 (questionsPerRound, 12.1); S3's default stays 5. */
  questions: 8,
  beatsMin: 3,
  beatsMax: 7,
  beatChars: 1000,
  /** where, mood, ending. */
  planField: 1000,
  /** mustInclude and avoid: items, and characters per item. */
  listItems: 10,
  listItemChars: 300,
  targetWordsMin: 300,
  targetWordsMax: 10_000,
  indexBytes: 256 * 1024,
  continuityBytes: 4 * 1024 * 1024,
  /** The raw reply kept for a failed step, and a job's `raw`. */
  rawChars: 20_000,
  newEntries: 60,
  entryName: 100,
  entryDescription: 2000,
  stateItems: 100,
  /** Rows past a ceiling that still get a row of their own (per list). */
  overflowRows: 200,
  replyFileBytes: 2 * 1024 * 1024,
  replyFiles: 10,
  damagedBackups: 5,
  /** S4 (12.5 "Size"): the carried part of a rerun record, and the live items a rerun may carry. */
  carryBytes: 2.5 * 1024 * 1024,
  carryLiveItems: 600,
  /** S4 (12.1): published superseded records kept per scene. */
  snapshots: 10
} as const

/** The guided-folder paths restoreFiles accepts (`from` and the matching `inner`), 11.1 "Trash rules"; S4 adds
 * continuity-old/<oldId>--<newId>.json and training.json (12.1). */
export const GUIDED_TRASH_PATH =
  /^\.rulz\/guided\/scenes\/[A-Za-z0-9][A-Za-z0-9_-]{0,63}\/(index\.json|continuity\.json|training\.json|continuity\.damaged-[0-9]{8}T[0-9]{9}\.json|continuity-old\/a-[a-z0-9]{10}--a-[a-z0-9]{10}\.json|replies\/r-[a-z0-9]{10}\.txt|(rounds|plans|changes)\/[a-z]-[a-z0-9]{10}\.json|versions\/v-[a-z0-9]{10}\.(md|part))$/

const SNAPSHOT_NAME = /^(a-[a-z0-9]{10})--(a-[a-z0-9]{10})\.json$/

/** S4 (12.1): the file name of a superseded record in continuity-old/: the approval it belonged to, then the one that
 * replaced it. Throws for ids that are not approval ids (no path is ever built from an unchecked id). */
export function snapshotName(oldId: string, newId: string): string {
  if (!validGuidedId('a', oldId) || !validGuidedId('a', newId)) throw new Error('Not an approval id.')
  return `${oldId}--${newId}.json`
}

/** S4: the two ids of a continuity-old/ file name, or null when it is not one. */
export function parseSnapshotName(name: string): { oldId: string; newId: string } | null {
  const m = SNAPSHOT_NAME.exec(name)
  return m ? { oldId: m[1], newId: m[2] } : null
}

/**
 * S4 (12.1): how a continuity-old/ file counts. 'published': an `earlier` entry names it (its id and supersededBy,
 * with snapshot true). 'provisional': the snapshot of the intent still set (approving.previous--approving.approvalId).
 * 'leftover': anything else, removed once the intent is settled and never read as history.
 */
export function snapshotRole(
  name: string,
  index: Pick<GuidedSceneIndex, 'approving' | 'earlier'>
): 'published' | 'provisional' | 'leftover' {
  const ids = parseSnapshotName(name)
  if (!ids) return 'leftover'
  if ((index.earlier ?? []).some((e) => e.snapshot && e.id === ids.oldId && e.supersededBy === ids.newId)) return 'published'
  const a = index.approving
  if (a && a.previous === ids.oldId && a.approvalId === ids.newId) return 'provisional'
  return 'leftover'
}

/** The project-relative folder of a scene's guided files (forward slashes). Check the id with validSceneId first. */
export function sceneFolderPath(sceneId: string): string {
  if (!validSceneId(sceneId)) throw new Error(GUIDED_SCENE_BAD_ID_MESSAGE)
  return `.rulz/guided/scenes/${sceneId}`
}

/** "continuity.damaged-20261210T153002123.json" for a UTC time (Stop continuity on a damaged record, 11.5). */
export function continuityDamagedName(at: Date): string {
  const p = (n: number, w = 2): string => String(n).padStart(w, '0')
  const stamp = `${at.getUTCFullYear()}${p(at.getUTCMonth() + 1)}${p(at.getUTCDate())}T${p(at.getUTCHours())}${p(at.getUTCMinutes())}${p(at.getUTCSeconds())}${p(at.getUTCMilliseconds(), 3)}`
  return `continuity.damaged-${stamp}.json`
}

/** The UTF-8 byte length of a text (for the 256 KB and 4 MB file limits). */
export function utf8Length(text: string): number {
  let n = 0
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i)
    if (c < 0x80) n += 1
    else if (c < 0x800) n += 2
    else if (c >= 0xd800 && c <= 0xdbff && i + 1 < text.length && (text.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
      n += 4
      i++
    } else n += 3
  }
  return n
}

/**
 * hashText (cyrb53, base 36) of a text: GuidedVersionMeta.textHash and the basis hashes. The same function as
 * novelRun.ts hashText, copied because the phone does not sync novelRun.ts. Not a file's byte hash.
 */
export function guidedTextHash(text: string): string {
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i)
    h1 = Math.imul(h1 ^ c, 2654435761)
    h2 = Math.imul(h2 ^ c, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36)
}

/** The text of a scene JSON file: two-space JSON, LF, a trailing newline (unknown keys are whatever the object holds). */
export function serializeSceneJson(value: unknown): string {
  return JSON.stringify(value, null, 2) + '\n'
}

// ---------------------------------------------------------------------------------------------
// Messages (plain words; screens show them as they are)
// ---------------------------------------------------------------------------------------------

export const GUIDED_SCENE_STALE_MESSAGE = 'This scene was changed on another screen. It has been reloaded.'
export const GUIDED_SCENE_BUSY_MESSAGE = 'A guided step is running for this scene.'
export const GUIDED_SCENE_DELETE_BUSY_MESSAGE = 'A guided step is running for this scene. Stop it first.'
export const GUIDED_SCENE_DAMAGED_MESSAGE = 'The guided file of this scene is damaged.'
export const GUIDED_SCENE_NEWER_MESSAGE = 'This scene was saved by a newer RulZ LLM Suite.'
export const GUIDED_SCENE_GONE_MESSAGE = 'This scene is no longer in the outline.'
export const GUIDED_SCENE_BAD_ID_MESSAGE = "This scene's id cannot be used for guided writing. Write it in the Editor."
export const GUIDED_SCENE_VERSIONS_FULL_MESSAGE = "This scene has 100 versions. Approve one, or remove the scene's guided folder."
export const GUIDED_SCENE_HAS_TEXT_MESSAGE = 'This scene already has text'
export const GUIDED_APPROVE_FILE_MESSAGE = 'The scene file was changed in the Editor after this draft began.'
export const GUIDED_APPROVE_JOURNAL_MESSAGE = 'This scene has unsaved edits in the Editor on the computer. Save or discard them there first.'
export const GUIDED_WHOLE_CHANGE_TOO_LONG_MESSAGE = 'This scene is too long for a whole-scene change with this model. Select a part, or Write it again.'
export const GUIDED_PROSE_REFUSAL_WARNING = 'This looks like the model declined to write it.'
export const GUIDED_REPLY_CUT_WARNING = 'The reply reached its length limit.'
export const GUIDED_CONTINUITY_DAMAGED_MESSAGE =
  'The continuity record of this scene is missing or damaged. What it saved is still in the story; nothing will be saved again for this scene.'
export const GUIDED_CONTINUITY_GO_ON = 'Stop continuity for this scene to go on; a later version can update it.'
export const GUIDED_CONTINUITY_STOPPED_NOTE = 'Stopped by you'
export const GUIDED_CONTINUITY_TOO_LONG = 'Not saved: scene too long for this model'
export const GUIDED_CONTINUITY_TOO_LARGE = 'Not saved: the list of changes was too large to record; see the full reply'
export const GUIDED_TOO_MANY_ENTRIES = 'Not saved: too many new entries in one scene'
export const GUIDED_TOO_MANY_CHANGES = 'Not saved: too many changes in one scene'
export const GUIDED_NOTHING_TO_CHANGE = 'Nothing to change.'
export const GUIDED_NOTHING_TO_UNDO = 'This item did not change anything, so there is nothing to undo.'
export const GUIDED_SUMMARY_CHANGED_MESSAGE = 'This summary was changed since it was saved. Edit it instead.'
export const GUIDED_SUMMARY_SKIPPED_REASON = "The scene's summary was changed meanwhile."
export const GUIDED_FACT_CHANGED_REASON = 'That fact was changed since.'
export const GUIDED_SETTLE_DISPLAY_NOTE = 'The value matches; it may have been set outside guided writing'
export const GUIDED_SETTLE_CHANGED_REASON = 'Changed outside guided writing since; nothing was undone'

// S4 (section 12)
export const GUIDED_REOPENED_MESSAGE = 'This scene is reopened. Approve it, or cancel the reopen, first.'
export const GUIDED_APPROVING_MESSAGE = 'An approval of this scene is being saved. Try again in a moment.'
/** S4 (12.4): the one sentence for a scene file that does not decode as UTF-8 (Import, Approve, Reopen, Update). */
export const GUIDED_SCENE_NOT_UTF8_MESSAGE = 'The scene file is not valid UTF-8, so it was not changed.'
/** S4 (12.4): the old record could not be settled before an approval that supersedes it; nothing was written. */
export function guidedOldRecordUnsettledMessage(reason: string): string {
  return `Continuity for this scene could not be finished: ${reason.trim().replace(/[.!?]+$/, '')}. Try again.`
}
export const GUIDED_UPDATE_EMPTY_MESSAGE = 'The scene file is empty, so there is no text to approve. Reopen the scene to approve a version again.'
export const GUIDED_CARRY_MISSING_NOTE = 'The earlier continuity record was missing or damaged, so its items cannot be undone from here.'
export const GUIDED_SUMMARY_OUTSIDE_REASON = "The scene's summary was changed outside guided writing; it was kept."
export const GUIDED_CHAPTER_SUMMARY_OUTSIDE_REASON = "The chapter's summary was changed outside guided writing; it was kept."
export const GUIDED_FACT_OUTSIDE_REASON = 'This fact was changed outside guided writing; it was kept.'
export const GUIDED_FACT_MEANWHILE_REASON = 'This fact was changed meanwhile.'
export const GUIDED_REPLACED_LABEL = 'Replaced by the new text'
export const GUIDED_SUPERSEDED_PLANNED_LABEL = 'Not saved (replaced by a later approval)'
export const GUIDED_CHECK_OTHER_VERSION_MESSAGE = 'This check was made for another version.'
export const GUIDED_QUOTE_NOT_FOUND = 'Not found in the text'

/** 12.4 "Size check": the refusal (conflict cause 'size'). */
export function guidedCarryTooLongMessage(items: number): string {
  return `This scene's continuity list is too long to run again (${items.toLocaleString('en-US')} items). Undo items you no longer need in the continuity panel, then try again.`
}
/** 12.5 "Size": replaced items dropped from the chain. */
export function guidedOlderValuesNote(count: number): string {
  return `Older values of ${count} ${count === 1 ? 'item is' : 'items are'} no longer listed.`
}
/** 12.2: the line on a later scene approved before an earlier one was approved again. */
export function guidedWrittenBeforeLine(label: string): string {
  return `Written before ${label} was approved again.`
}
/** 12.4 / 12.8: an approval whose recording entry could not be written (recording never blocks an approval). */
export function guidedNotRecordedWarning(reason: string): string {
  return `This approval was not recorded for training: ${reason}`
}
/** 12.5: an earlier record in the panel. */
export function guidedReplacedByLine(at: string): string {
  return `Replaced by the approval of ${at}`
}

export function guidedEntryChangedMessage(name: string): string {
  return `${name}'s entry was changed since. Open it to edit or delete it.`
}
export function guidedEntryOutsideReason(name: string): string {
  return `${name}'s entry was changed or deleted outside guided writing; nothing was undone`
}
export function guidedAlreadyInBibleNote(name: string): string {
  return `Already in the story bible: ${name}`
}
export function guidedNotInBibleReason(name: string): string {
  return `${name} is not in the story bible`
}
export function guidedChapterSummaryBlockedNote(sceneNumber: number): string {
  return `Chapter summary not saved: Scene ${sceneNumber} changed after approval.`
}
export function guidedMoreNotListedNote(count: number): string {
  return `${count} more not listed; see the full reply`
}
/**
 * A model that could not be loaded (11.4): which = the project's model, the continuity model or, with two models
 * (0.61.0), the story's planning or writing model.
 */
export function guidedModelLoadError(which: 'project' | 'continuity' | 'planning' | 'writing', reason: string): string {
  const who = which === 'project' ? "The project's model" : which === 'continuity' ? 'The continuity model' : which === 'planning' ? "The story's planning model" : "The story's writing model"
  return `${who} could not be loaded: ${reason}. Load it in LLM Suite, then Retry.`
}
/**
 * 0.61.0: a story with a separate Planning model whose Writing model is not chosen. Without this the "active model" could
 * be the Planning model, and the prose would be written on it.
 */
export const GUIDED_WRITING_MODEL_MISSING_MESSAGE = 'Choose a Writing model for this story. With a separate Planning model, the active model could be the Planning model.'
/** A file that is missing or does not parse (11.1 "Missing parts"). */
export function guidedDamagedPartLabel(kind: 'round' | 'plan' | 'version' | 'change'): string {
  return `This ${kind} could not be read`
}

// ---------------------------------------------------------------------------------------------
// index.json (11.1)
// ---------------------------------------------------------------------------------------------

export type GuidedSceneStep = 'questions' | 'plan' | 'drafting' | 'review' | 'approved'

export const GUIDED_SCENE_STEPS: readonly GuidedSceneStep[] = ['questions', 'plan', 'drafting', 'review', 'approved']

export type GuidedVersionFrom =
  | 'draft' // drafted from the plan
  | 'again' // Write it again (plan + note)
  | 'change' // whole-scene tracked changes, accepted
  | 'part' // the selected part, accepted
  | 'edit' // typed by the author
  | 'file' // taken from the scene file (text written in the Editor)

const VERSION_FROM: readonly GuidedVersionFrom[] = ['draft', 'again', 'change', 'part', 'edit', 'file']

export interface GuidedVersionMeta {
  id: string
  from: GuidedVersionFrom
  /** The version it was made from (change, part, edit); null for draft, again, file. S4 adds 'fix' (Check). */
  parent: string | null
  /** The plan it was drafted from (draft, again); null otherwise. */
  planId: string | null
  note: string
  modelId: string | null
  at: string
  /** 'stopped' = Stop, a cut reply or a crash; 'done' otherwise. */
  finish: 'done' | 'stopped'
  words: number
  /** hashText (cyrb53) of the text, made by main; screens only send it back. Not the scene file's byte hash. */
  textHash: string
  /** Drafting: beats written of beats planned; null for one-request drafts and non-drafts. */
  beats: { done: number; of: number } | null
}

export interface GuidedApproval {
  /** A new 'a-' id per approval; continuity.json belongs to it. */
  id: string
  versionId: string
  textHash: string
  /** The byte hash saveFile returned (NovelTextFile.hash), the same hash summaryOf uses. */
  fileHash: string
  at: string
}

export type GuidedPlanFrom = 'ai' | 'change' | 'edit' | 'outline'

const PLAN_FROM: readonly GuidedPlanFrom[] = ['ai', 'change', 'edit', 'outline']

export interface GuidedSceneIndex {
  format: number
  /** Rises on every write of this file. */
  rev: number
  sceneId: string
  createdAt: string
  step: GuidedSceneStep
  /** Q&A rounds, oldest first; the last one is the active round. */
  rounds: { id: string; at: string; submitted: boolean }[]
  /** Scene plans, oldest first. */
  plans: { id: string; at: string; from: GuidedPlanFrom }[]
  activePlan: string | null
  /** The plan written to the outline by Write this scene, with the outline values it wrote (for compare-and-set). */
  planSaved: { planId: string; beats: string; pov: string | null; present: string[]; targetWords: number | null } | null
  versions: GuidedVersionMeta[]
  activeVersion: string | null
  /**
   * Approve's base hash: the scene file's byte hash when the first version was made ('' = no file; an existing empty file has sha256 of no bytes).
   * guided:importFile sets it to the imported file's byte hash, so a version edited from the import approves
   * without a conflict. A forced Approve needs no update (the scene is approved after it).
   */
  fileBase: string | null
  /** Set before the manuscript write of an Approve, cleared after it (11.5). Carries the new approval's id. */
  approving: GuidedApproving | null
  approved: GuidedApproval | null
  /** S4: set by Reopen, cleared by Approve or Cancel reopen (12.2). The step is 'review' while it is set ('drafting'
   * while Write it again runs; Back to plan is refused). */
  reopened?: { approval: GuidedApproval; at: string } | null
  /** S4: earlier approvals of this scene, oldest first; pushed in the write that marks the approval replacing it. */
  earlier?: GuidedEarlierApproval[]
  /** S4: the last check of a version under review (12.6). */
  check?: GuidedCheck | null
  /** Kept as written by a newer app; S3 neither reads nor drops unknown keys. */
  [unknownKey: string]: unknown
}

/** The intent of an Approve (11.5); S4 adds kind, previous and record (12.1, 12.4). */
export interface GuidedApproving {
  approvalId: string
  versionId: string
  textHash: string
  baseHash: string
  at: string
  /** S4: 'update' = Update continuity (no manuscript write). Missing = 'approve'. */
  kind?: 'approve' | 'update'
  /** S4: the approval this one replaces (Approve after Reopen, Update continuity). Missing = a first approval. */
  previous?: string | null
  /** S4: set only when Recording was on at the intent write (12.8). Missing = nothing is recorded for this approval. */
  record?: { choiceId: string; at: string } | null
}

/** S4: an earlier approval; continuity-old/<id>--<supersededBy>.json is its snapshot when `snapshot` is true. */
export interface GuidedEarlierApproval extends GuidedApproval {
  supersededBy: string
  snapshot: boolean
}

/** S4 (12.3): one finding of a Check, with the key .rulz/checks.json dismisses (findingKey). */
export interface GuidedSceneCheckFinding extends CheckFinding {
  key: string
}

/** S4 (12.3, 12.6): the last check of a version under review, stored in index.json `check`. */
export interface GuidedCheck {
  id: string // 'c-' + 10 characters
  versionId: string
  textHash: string
  at: string
  modelId: string
  /** At most 20, after dedupeFindings; quote cut to 500 characters, the other fields to 1,000. */
  findings: GuidedSceneCheckFinding[]
  warnings: string[]
}

/** S4: an `approving` that only S4 understands (any of kind, previous, record set). */
export function isS4Intent(a: GuidedApproving | null | undefined): boolean {
  return !!a && (a.kind != null || a.previous != null || a.record != null)
}

/**
 * S4 (12.1): the format an index is written with: 2 when it holds any S4-only field (reopened, a non-empty earlier,
 * an approving with kind, previous or record), else 1. Main applies it on every write, so the format changes in the
 * same atomic write that adds or removes the field. `check` alone does not raise it (S3 keeps it as an unknown key).
 */
export function indexFormatFor(index: Pick<GuidedSceneIndex, 'reopened' | 'earlier' | 'approving'>): number {
  if (index.reopened) return 2
  if ((index.earlier ?? []).length > 0) return 2
  if (isS4Intent(index.approving)) return 2
  return GUIDED_SCENE_BASE_FORMAT
}

/** S4 (12.1): a continuity.json is format 2 when it is a rerun record, else 1. */
export function recordFormatFor(record: Pick<GuidedContinuityRecord, 'mode'>): number {
  return record.mode === 'rerun' ? 2 : GUIDED_SCENE_BASE_FORMAT
}

/** A new index for a scene's first guided action (step as the action sets it). */
export function newSceneIndex(sceneId: string, step: GuidedSceneStep, at: string): GuidedSceneIndex {
  if (!validSceneId(sceneId)) throw new Error(GUIDED_SCENE_BAD_ID_MESSAGE)
  return {
    format: GUIDED_SCENE_BASE_FORMAT,
    rev: 0,
    sceneId,
    createdAt: at,
    step,
    rounds: [],
    plans: [],
    activePlan: null,
    planSaved: null,
    versions: [],
    activeVersion: null,
    fileBase: null,
    approving: null,
    approved: null
  }
}

// ---------------------------------------------------------------------------------------------
// Rounds, plans, changes (11.1)
// ---------------------------------------------------------------------------------------------

export type GuidedAnswer =
  | { kind: 'text'; text: string } // typed, or a tapped suggestion (its text)
  | { kind: 'youDecide' }
  | { kind: 'blank' }

export interface GuidedRound {
  id: string
  at: string
  jobId: string
  modelId: string
  /** "Here is what I plan for this scene". */
  recap: string
  questions: { question: string; suggestions: string[] }[] // up to 5, 2-3 suggestions each
  /** null until submitted. One per question, same order. */
  answers: GuidedAnswer[] | null
  /** "Anything else for this scene?" */
  extra: string
  submittedAt: string | null
  /**
   * What the answers were sent for (S3 contract addition): 'questions' (Ask me more) or 'plan' (Show the scene plan).
   * After "answers sent, nothing came back", Retry is a request of this kind with mode 'retry' (main follows this
   * field when the request names the other kind). null or missing on rounds not submitted, and on older files.
   */
  submittedFor?: 'questions' | 'plan' | null
  /** What the request was built from (11.6). */
  basis: GuidedBasisItem[]
  warnings: string[]
}

export interface GuidedScenePlan {
  beats: string[] // 3-7
  pov: string | null // bible entry id
  present: string[] // bible entry ids
  missingPov: string | null // a name that matched no entry
  missingPresent: string[]
  where: string
  mood: string
  mustInclude: string[]
  avoid: string[]
  targetWords: number // 300-10,000
  ending: string
}

export interface GuidedScenePlanFile {
  id: string
  at: string
  from: GuidedPlanFrom
  jobId: string | null
  modelId: string | null
  /** The rounds whose answers it used (ai, change). */
  roundIds: string[]
  /** Change something: the author's note. */
  note: string
  plan: GuidedScenePlan
  basis: GuidedBasisItem[]
  warnings: string[]
}

/** Not `GuidedChange`: that name is S1's guided:changed event. */
export interface GuidedTrackedChange {
  id: string
  at: string
  jobId: string
  modelId: string
  kind: 'whole' | 'part' // S4 adds 'fix'
  baseVersionId: string
  baseTextHash: string
  note: string
  /** Paragraph replacements; `paragraph` is the 0-based index from paragraphSpans(base). part: one item. */
  edits: { paragraph: number; from: number; to: number; newText: string }[]
  warnings: string[]
  /** S4 (12.6): the check finding a Fix was sent for ("Fix waiting"); only on a part change. An S3 reader ignores it. */
  findingKey?: string
}

// ---------------------------------------------------------------------------------------------
// Basis and staleness (11.6)
// ---------------------------------------------------------------------------------------------

export type GuidedBasisItem =
  | { kind: 'sceneSummary'; sceneId: string; hash: string } // hashText(summary + '\n' + summaryOf)
  | { kind: 'chapterSummary'; chapterId: string; hash: string }
  | { kind: 'entry'; entryId: string; hash: string } // the entry file's byte hash
  | { kind: 'facts'; hash: string } // hashText of the sorted ids, values and until of the facts the request listed
  | { kind: 'previousScene'; sceneId: string; hash: string } // the previous scene file's byte hash

export interface GuidedStaleBasis {
  item: GuidedBasisItem
  /** "Scene 2's summary was changed", "Mara's entry was changed", "The tracked facts were changed". */
  label: string
  /** The approved scene whose Undo or Edit changed it, when the record shows one (for "after an Undo"). */
  bySceneId: string | null
}

/** The basis hash of a scene or chapter summary. */
export function basisSummaryHash(summary: string, summaryOf: string): string {
  return guidedTextHash(summary + '\n' + summaryOf)
}

/** The basis hash of the facts a request listed: their ids, values and until, sorted by id. */
export function basisFactsHash(facts: readonly Pick<StateFact, 'id' | 'value' | 'until'>[]): string {
  const rows = facts.map((f) => [f.id, f.value, f.until]).sort((a, b) => (String(a[0]) < String(b[0]) ? -1 : String(a[0]) > String(b[0]) ? 1 : 0))
  return guidedTextHash(JSON.stringify(rows))
}

/** One key per thing a basis item names (the facts are one thing). */
export function basisKey(item: GuidedBasisItem): string {
  switch (item.kind) {
    case 'sceneSummary':
      return `sceneSummary:${item.sceneId}`
    case 'chapterSummary':
      return `chapterSummary:${item.chapterId}`
    case 'entry':
      return `entry:${item.entryId}`
    case 'facts':
      return 'facts'
    case 'previousScene':
      return `previousScene:${item.sceneId}`
  }
}

/**
 * What the saved items hold now, worked out by main from the project state with the same hash functions as the
 * basis (a key that is missing = the thing is gone, which counts as changed).
 */
export interface GuidedBasisNow {
  /** Scene id → basisSummaryHash of its summary and summaryOf. */
  sceneSummaries: Record<string, string>
  /** Chapter id → basisSummaryHash of its summary and summaryOf. */
  chapterSummaries: Record<string, string>
  /** Entry id → the entry file's byte hash. */
  entries: Record<string, string>
  /** basisFactsHash of the facts the same request would list now; null = not worked out (facts never show stale). */
  facts: string | null
  /** Scene id → the scene file's byte hash. */
  sceneFiles: Record<string, string>
  /** Display names: scene id → "Scene 2" (or "Chapter 3, Scene 2"), chapter id → "Chapter 3", entry id → its name. */
  names: { scenes: Record<string, string>; chapters: Record<string, string>; entries: Record<string, string> }
  /** basisKey → the approved scene whose continuity Undo or Edit last changed it, when a record shows one. */
  changedBy?: Record<string, string>
}

/** The items of a basis that changed since (11.6). Worked out on every read, never stored. */
export function staleBasis(basis: readonly GuidedBasisItem[], now: GuidedBasisNow): GuidedStaleBasis[] {
  const out: GuidedStaleBasis[] = []
  const seen = new Set<string>()
  for (const item of basis) {
    const key = basisKey(item)
    if (seen.has(key)) continue
    seen.add(key)
    let current: string | null | undefined
    let label: string
    switch (item.kind) {
      case 'sceneSummary':
        current = now.sceneSummaries[item.sceneId]
        label = `${now.names.scenes[item.sceneId] ?? 'A scene'}'s summary was changed`
        break
      case 'chapterSummary':
        current = now.chapterSummaries[item.chapterId]
        label = `${now.names.chapters[item.chapterId] ?? 'A chapter'}'s summary was changed`
        break
      case 'entry':
        current = now.entries[item.entryId]
        label = `${now.names.entries[item.entryId] ?? item.entryId}'s entry was changed`
        break
      case 'facts':
        if (now.facts === null) continue
        current = now.facts
        label = 'The tracked facts were changed'
        break
      case 'previousScene':
        current = now.sceneFiles[item.sceneId]
        label = `${now.names.scenes[item.sceneId] ?? 'The previous scene'} was changed`
        break
    }
    if (current === item.hash) continue
    out.push({ item, label, bySceneId: now.changedBy?.[key] ?? null })
  }
  return out
}

// ---------------------------------------------------------------------------------------------
// Continuity (11.5)
// ---------------------------------------------------------------------------------------------

/** 11.5: waiting (not run yet, or the model could not load), running, saved, partial, failed, blocked (scene changed
 * after approval), ended (the author stopped it for this scene; what was saved stays). damaged is worked out on
 * read for an approved scene whose record is missing, unreadable or for another approval; it is never stored. */
export type GuidedContinuityStatus = 'waiting' | 'running' | 'saved' | 'partial' | 'failed' | 'blocked' | 'ended' | 'damaged'

const STORED_CONTINUITY: readonly GuidedContinuityStatus[] = ['waiting', 'running', 'saved', 'partial', 'failed', 'blocked', 'ended']

export type GuidedItemKind =
  | 'summary'
  | 'entry'
  | 'stateAdd'
  | 'stateEnd'
  | 'chapterSummary'
  | 'stateEdit' // S4: a fact the earlier approval added, changed in place to fit the new text (12.5)
/**
 * abandoned: recorded, never applied, and dropped by Stop continuity for this scene.
 * replaced (S4): carried from the earlier approval and replaced by an item of this run; no Undo or Edit.
 * Not the checklist's GuidedItemStatus of guided.ts (a different type with the same name, in another module).
 */
export type GuidedItemStatus = 'planned' | 'saved' | 'edited' | 'undone' | 'skipped' | 'notSaved' | 'abandoned' | 'replaced'
export type GuidedStepName = 'summary' | 'entries' | 'state' | 'chapter'
export type GuidedStepState = 'todo' | 'recorded' | 'done' | 'notSaved' | 'failed' | 'notNeeded'

/** The continuity steps in the order they run (entries before state on purpose, 11.5). */
export const GUIDED_STEP_ORDER: readonly GuidedStepName[] = ['summary', 'entries', 'state', 'chapter']

const ITEM_KINDS: readonly GuidedItemKind[] = ['summary', 'entry', 'stateAdd', 'stateEnd', 'chapterSummary', 'stateEdit']
const ITEM_STATUSES: readonly GuidedItemStatus[] = ['planned', 'saved', 'edited', 'undone', 'skipped', 'notSaved', 'abandoned', 'replaced']
const STEP_STATES: readonly GuidedStepState[] = ['todo', 'recorded', 'done', 'notSaved', 'failed', 'notNeeded']

export interface GuidedContinuityItem {
  id: string // 'k-...', also the new entry's guided_item key
  kind: GuidedItemKind
  /**
   * Plain words naming the thing only, never its status (the screen shows `status` beside it): "Adds: Mara: location:
   * at the lighthouse", "New character: Oskar", "Summary of Scene 2". Records written before keep their stored labels.
   */
  label: string
  status: GuidedItemStatus
  /** Rises on every Edit and Undo; screens send it back (11.3). */
  rev: number
  /** Why skipped or notSaved, in plain words. */
  reason: string | null
  target:
    | { kind: 'scene'; sceneId: string }
    | { kind: 'chapter'; chapterId: string }
    | { kind: 'fact'; factId: string } // the id is chosen before the write (stateOpsFor's makeId)
    | { kind: 'entry'; entryId: string | null } // set once created or matched
  /** The exact value before: summary/chapterSummary { summary, summaryOf }; stateEnd { until: null }; stateAdd and entry: null (absent). */
  before: unknown
  /**
   * The value written: summary { summary, summaryOf }; stateAdd the StateFact; stateEnd { until: sceneId }; entry a
   * GuidedEntryValue (also on a notSaved "too many" row, with hash null). A notSaved state row holds the change it
   * would have made: { op: 'add', entity, kind, value, about } or { op: 'end', factId }.
   */
  after: unknown
  savedAt: string | null
  /** An Undo or Edit written down before its store write (11.5 "Undo and Edit"); null when none is open. */
  pending: GuidedPendingOp | null
  /** S4: carried from this earlier approval's record (kept from the first record it came from). */
  carriedFrom?: string | null
  /** S4: the item of this record this one replaces (a carried summary, chapter summary, stateAdd or stateEdit). */
  replaces?: string | null
  /** S4, with status 'replaced': the status it goes back to when the replacing item is undone. */
  replacedFrom?: 'saved' | 'edited' | null
}

/**
 * An entry item's `after` (S3 contract addition, 11.5): the name and kind the model gave, its other names, the
 * description (cut to its limits), the whole text the entry is (or would be) created with, and the created file's byte
 * hash: null until created, and on a notSaved row ("too many", Add opens the wizard with name and description).
 */
export interface GuidedEntryValue {
  name: string
  kind: 'character' | 'place' | 'group' | 'item'
  aliases: string[]
  description: string
  text: string
  hash: string | null
}

export interface GuidedPendingOp {
  op: 'undo' | 'edit'
  /** The item's rev the request named. */
  rev: number
  /** The target's identity: scene or chapter id, fact id, or entry id. */
  target: GuidedContinuityItem['target']
  /** What the target must hold for the op to run (the item's `after`). */
  expectBefore: unknown
  /** What the target holds once the op ran: `before` for Undo (absent for stateAdd and entry), the new value for Edit. */
  expectAfter: unknown
  /** Edit: the author's value as sent. */
  requested: GuidedItemEdit | null
  /** Undo of an entry: the id deleteEntry writes into its trash manifest as `opId`. */
  trashId: string | null
  at: string
}

export interface GuidedContinuityRecord {
  format: number
  rev: number
  approvalId: string
  versionId: string
  /** approved.fileHash: the guard of every write. */
  fileHash: string
  status: GuidedContinuityStatus
  steps: Record<GuidedStepName, GuidedStepState>
  items: GuidedContinuityItem[]
  /** "Already in the story bible: Oskar", "Stopped by you", ... */
  notes: string[]
  failures: { step: GuidedStepName; error: string; raw: string }[]
  /** The job applying it; a record whose runId is not a live job was interrupted. */
  runId: string | null
  /**
   * The kept raw reply of each step that got one (11.5 "Size": "The record's step names that file"): the reply file's
   * id, replies/<id>.txt. Added to the design's type; optional so a record without it reads.
   */
  replies?: Partial<Record<GuidedStepName, string>>
  /** S4: 'rerun' for every approval after the first. Missing = 'first'. */
  mode?: 'first' | 'rerun'
  /** S4, rerun only: the superseded record, continuity-old/<approvalId>--<this approval's id>.json. */
  previous?: { approvalId: string } | null
  [unknownKey: string]: unknown
}

/** S4: a superseded record as written into continuity-old/ (provisional until its new approval is marked, 12.4). */
export interface GuidedSupersededRecord extends GuidedContinuityRecord {
  supersededBy: string
  supersededAt: string
  /** The rev of continuity.json it was copied from (diagnosis and tests only). */
  sourceRev: number
}

export type GuidedItemEdit =
  | { kind: 'text'; text: string } // summary, chapterSummary
  | { kind: 'fact'; value?: string; factKind?: StateKind; entity?: string; about?: string | null } // stateAdd, stateEdit (S4)

/** The record Approve writes (step 3.1): waiting, every step todo, no items. */
export function newContinuityRecord(approvalId: string, versionId: string, fileHash: string): GuidedContinuityRecord {
  return {
    format: GUIDED_SCENE_BASE_FORMAT,
    rev: 0,
    approvalId,
    versionId,
    fileHash,
    status: 'waiting',
    steps: { summary: 'todo', entries: 'todo', state: 'todo', chapter: 'todo' },
    items: [],
    notes: [],
    failures: [],
    runId: null
  }
}

/**
 * The continuity status a screen shows: null when the scene is not approved; 'damaged' when it is approved but the
 * record is missing, unreadable (pass null) or for another approval (11.5, last replay row); else the record's.
 */
export function continuityStatusOf(
  index: Pick<GuidedSceneIndex, 'approved'> & Partial<Pick<GuidedSceneIndex, 'reopened'>> | null,
  record: GuidedContinuityRecord | null
): GuidedContinuityStatus | null {
  const owner = recordApprovalId(index)
  if (owner === null) return null
  if (!record || record.approvalId !== owner) return 'damaged'
  return record.status
}

/**
 * The approval continuity.json belongs to: approved.id, or (S4, 12.2) reopened.approval.id while the scene is
 * reopened, so Undo and Edit keep working on that record. null when neither.
 */
export function recordApprovalId(index: Pick<GuidedSceneIndex, 'approved'> & Partial<Pick<GuidedSceneIndex, 'reopened'>> | null): string | null {
  if (index?.approved) return index.approved.id
  if (index?.reopened) return index.reopened.approval.id
  return null
}

/** The item statuses that mean the item was applied to the story at some point (S4: replaced too). */
const APPLIED: readonly GuidedItemStatus[] = ['saved', 'edited', 'undone', 'replaced']

/** "3 of 7 items were saved": the items applied (saved, edited, undone), and all items of the record. */
export function continuityCounts(record: Pick<GuidedContinuityRecord, 'items'>): { saved: number; total: number; notSaved: number } {
  const total = record.items.length
  const saved = record.items.filter((i) => APPLIED.includes(i.status)).length
  return { saved, total, notSaved: total - saved }
}

/** The blocked panel's text (11.5): counted from the record, then GUIDED_CONTINUITY_GO_ON. */
export function continuityBlockedMessage(record: Pick<GuidedContinuityRecord, 'items'>): string {
  const c = continuityCounts(record)
  const first =
    c.saved === 0
      ? 'The scene changed after approval. Nothing was saved for continuity.'
      : `The scene changed after approval. ${c.saved} of ${c.total} ${c.total === 1 ? 'item was' : 'items were'} saved before that; ${c.notSaved} ${c.notSaved === 1 ? 'was' : 'were'} not.`
  return `${first} ${GUIDED_CONTINUITY_GO_ON}`
}

/**
 * The body of a new entry continuity creates (11.5): the description, then "First seen in Chapter 3, Scene 2,
 * "Night crossing"." (numbers 1-based; no title part when the scene has no title).
 */
export function continuityEntryText(description: string, at: { chapter: number; scene: number; title: string }): string {
  const title = at.title.trim()
  const seen = title ? `First seen in Chapter ${at.chapter}, Scene ${at.scene}, "${title}".` : `First seen in Chapter ${at.chapter}, Scene ${at.scene}.`
  const body = description.trim()
  return body ? `${body}\n\n${seen}` : seen
}

/** The kind and template a new entity is created with (11.5): character, place, or other with group or item. */
export function continuityEntityKind(kind: 'character' | 'place' | 'group' | 'item'): { kind: BibleKind; template: 'character' | 'place' | 'group' | 'item' } {
  return { kind: kind === 'character' || kind === 'place' ? kind : 'other', template: kind }
}

export interface GuidedCeilingSplit<T> {
  /** Recorded as planned items. */
  planned: T[]
  /** Recorded as notSaved rows ("too many"), name and description kept. */
  notSaved: T[]
  /** Beyond those rows: one summary row (guidedMoreNotListedNote). */
  more: number
}

/**
 * The size ceilings of one continuity reply (11.5 "Size"): 60 new entries and 100 state items are planned; up to 200
 * more of each get a notSaved row; the rest is counted for one summary row. Order is kept.
 */
export function continuityCeilings<E, S>(entries: readonly E[], state: readonly S[]): { entries: GuidedCeilingSplit<E>; state: GuidedCeilingSplit<S> } {
  const L = GUIDED_SCENE_LIMITS
  const split = <T>(list: readonly T[], cap: number): GuidedCeilingSplit<T> => ({
    planned: list.slice(0, cap),
    notSaved: list.slice(cap, cap + L.overflowRows),
    more: Math.max(0, list.length - cap - L.overflowRows)
  })
  return { entries: split(entries, L.newEntries), state: split(state, L.stateItems) }
}

/** A new entity's name and description cut to their limits, with a warning per cut field (11.5 "Long fields"). */
export function cutContinuityEntry(name: string, description: string): { name: string; description: string; warnings: string[] } {
  const L = GUIDED_SCENE_LIMITS
  const warnings: string[] = []
  let n = name.trim()
  let d = description.trim()
  if (n.length > L.entryName) {
    n = n.slice(0, L.entryName)
    warnings.push(`The name was cut to ${L.entryName} characters.`)
  }
  if (d.length > L.entryDescription) {
    d = d.slice(0, L.entryDescription)
    warnings.push(`The description was cut to ${L.entryDescription.toLocaleString('en-US')} characters.`)
  }
  return { name: n, description: d, warnings }
}

// ---------------------------------------------------------------------------------------------
// Undo and Edit: no-op refusals, the pending op, the settle tables (11.5)
// ---------------------------------------------------------------------------------------------

function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    return a.every((v, i) => deepEqual(v, b[i]))
  }
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false
  const ka = Object.keys(a).filter((k) => (a as Record<string, unknown>)[k] !== undefined)
  const kb = Object.keys(b).filter((k) => (b as Record<string, unknown>)[k] !== undefined)
  if (ka.length !== kb.length) return false
  return ka.every((k) => deepEqual((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]))
}

/** Deep equality as the settle tables use it (undefined keys ignored; null and absent are both null). */
export function sameValue(a: unknown, b: unknown): boolean {
  return deepEqual(a ?? null, b ?? null)
}

/**
 * The value an Edit writes (11.5 table): text for a summary or chapter summary (summaryOf unchanged), the fact with
 * the given fields for a stateAdd. Throws for kinds that have no Edit (stateEnd; entry, whose Edit is the wizard) and
 * for an edit of the wrong shape.
 */
export function editedValue(item: Pick<GuidedContinuityItem, 'kind' | 'after'>, edit: GuidedItemEdit): unknown {
  if (item.kind === 'summary' || item.kind === 'chapterSummary') {
    if (edit.kind !== 'text') throw new Error('A summary is edited as text.')
    const after = (item.after ?? {}) as { summary?: unknown; summaryOf?: unknown }
    return { summary: edit.text, summaryOf: after.summaryOf }
  }
  if (item.kind === 'stateAdd' || item.kind === 'stateEdit') {
    if (edit.kind !== 'fact') throw new Error('A tracked fact is edited as a fact.')
    const after = item.after as StateFact
    return {
      ...after,
      ...(edit.value !== undefined ? { value: edit.value } : {}),
      ...(edit.factKind !== undefined ? { kind: edit.factKind } : {}),
      ...(edit.entity !== undefined ? { entity: edit.entity } : {}),
      ...(edit.about !== undefined ? { about: edit.about } : {})
    }
  }
  throw new Error(item.kind === 'entry' ? 'A new entry is edited in its wizard.' : 'This item can only be undone.')
}

/**
 * The refusal of a request that would change nothing (11.5, before step 1), or null: an Edit whose value equals the
 * item's `after`, an Undo of an item whose `before` equals its `after`.
 */
export function isNoOpItemChange(item: Pick<GuidedContinuityItem, 'kind' | 'before' | 'after'>, op: 'undo' | 'edit', edit?: GuidedItemEdit): string | null {
  if (op === 'undo') return sameValue(item.before, item.after) ? GUIDED_NOTHING_TO_UNDO : null
  if (!edit) throw new Error('An Edit needs the new value.')
  return sameValue(editedValue(item, edit), item.after) ? GUIDED_NOTHING_TO_CHANGE : null
}

/** The pending op written in Undo and Edit's step 1 (expectBefore = the item's after). */
export function pendingOpFor(
  item: Pick<GuidedContinuityItem, 'kind' | 'rev' | 'target' | 'before' | 'after'>,
  op: 'undo' | 'edit',
  at: string,
  extra: { edit?: GuidedItemEdit; trashId?: string } = {}
): GuidedPendingOp {
  if (op === 'edit' && !extra.edit) throw new Error('An Edit needs the new value.')
  if (op === 'undo' && item.kind === 'entry' && !(typeof extra.trashId === 'string' && extra.trashId !== '')) {
    throw new Error('Undo of a new entry needs a trash id.')
  }
  return {
    op,
    rev: item.rev,
    target: item.target,
    expectBefore: item.after,
    expectAfter: op === 'undo' ? item.before : editedValue(item, extra.edit as GuidedItemEdit),
    requested: op === 'edit' ? (extra.edit as GuidedItemEdit) : null,
    trashId: op === 'undo' && item.kind === 'entry' ? (extra.trashId as string) : null,
    at
  }
}

/** How main closes a pending op of a summary, chapter summary or fact (11.5 settle table). */
export type GuidedSettle =
  /** The target holds expectBefore: the op did not run. Clear `pending`; the item is unchanged. */
  | { settle: 'notRun' }
  /** The target holds expectAfter: close it for display only (undone or edited, rev + 1, the note). */
  | { settle: 'displayOnly'; note: string }
  /** A third value: clear `pending`, the item gets the reason and shows Edit. */
  | { settle: 'changedOutside'; reason: string }

/**
 * The settle table for every kind but entry (an entry's Undo is decided by settleEntryUndo). `now` is what the target
 * holds, read under its lock, in the shape of the item's before/after (null = absent). Nothing destructive follows
 * from it: anything that is neither value is "changed outside".
 */
export function settlePendingOp(pending: Pick<GuidedPendingOp, 'expectBefore' | 'expectAfter'>, now: unknown): GuidedSettle {
  if (sameValue(now, pending.expectBefore)) return { settle: 'notRun' }
  if (sameValue(now, pending.expectAfter)) return { settle: 'displayOnly', note: GUIDED_SETTLE_DISPLAY_NOTE }
  return { settle: 'changedOutside', reason: GUIDED_SETTLE_CHANGED_REASON }
}

/** What main read for an entry Undo's settle, under the entry's file lock. */
export interface GuidedEntryUndoSeen {
  /** findTrashOp(folder, trashId): null when no manifest has that opId. */
  op: { status: 'moving' | 'final'; copyHash: string | null } | null
  /** The byte hash of bible/<id>.md now; null when absent. */
  entryHash: string | null
}

/** The entry Undo proof (11.5): what main does to settle. */
export type GuidedEntryUndoSettle =
  /** The op did not run: clear `pending`. */
  | { settle: 'notRun' }
  /** The op did not run and its manifest names no moved file: remove that manifest, then clear `pending`. */
  | { settle: 'removeManifest' }
  /** The op ran but its manifest is still 'moving': finalize it as moveToTrash does, then step 3. */
  | { settle: 'finalize' }
  /** The op ran: step 3 (undone). */
  | { settle: 'ran' }
  /** The entry is back at its place after an outside restore from the trash: clear `pending`; it can be undone again. */
  | { settle: 'restored' }
  /** Changed outside guided writing: clear `pending` with the reason; the item shows Open entry. */
  | { settle: 'changedOutside'; reason: string }

/**
 * The entry Undo proof table (11.5). `afterHash` is the item's after.hash (the entry as continuity created it).
 * Completion is never inferred from the manifest alone: it needs the trash copy with that hash and no entry.
 */
export function settleEntryUndo(seen: GuidedEntryUndoSeen, afterHash: string, name: string): GuidedEntryUndoSettle {
  const { op, entryHash } = seen
  const entryThere = entryHash !== null && entryHash === afterHash
  const copyThere = op !== null && op.copyHash !== null && op.copyHash === afterHash
  if (op === null && entryThere) return { settle: 'notRun' }
  if (op?.status === 'moving' && entryThere && op.copyHash === null) return { settle: 'removeManifest' }
  if (op?.status === 'moving' && entryHash === null && copyThere) return { settle: 'finalize' }
  if (op?.status === 'final' && entryHash === null && copyThere) return { settle: 'ran' }
  if (op?.status === 'final' && op.copyHash === null && entryThere) return { settle: 'restored' }
  return { settle: 'changedOutside', reason: guidedEntryOutsideReason(name) }
}

// ---------------------------------------------------------------------------------------------
// S4: continuity runs again (12.4, 12.5)
// ---------------------------------------------------------------------------------------------

/** Live: the item's value is in force and it has its own Undo (saved or edited). */
export function isLiveItem(item: Pick<GuidedContinuityItem, 'status'>): boolean {
  return item.status === 'saved' || item.status === 'edited'
}

/** The status a replaced item goes back to when the item that replaced it is undone (12.5). */
export function restoreReplaced(item: Pick<GuidedContinuityItem, 'replacedFrom'>): 'saved' | 'edited' {
  return item.replacedFrom === 'edited' ? 'edited' : 'saved'
}

export interface GuidedCarryPlan {
  /** The items the new record starts with (live and kept replaced items), carriedFrom set, pending null. */
  items: GuidedContinuityItem[]
  /** UTF-8 bytes and count of the live items alone. */
  liveBytes: number
  liveCount: number
  /** UTF-8 bytes of everything carried. */
  carriedBytes: number
  /** Replaced items dropped from the chain (their replacing item's `replaces` becomes null). */
  dropped: number
  /** The note for the new record when some were dropped, else null. */
  note: string | null
  /** 12.4 "Size check": the live items alone are over 2.5 MB or 600 items; the approval is refused, nothing written. */
  refused: string | null
}

const itemBytes = (item: GuidedContinuityItem): number => utf8Length(JSON.stringify(item))

/**
 * What a rerun record carries from the superseded one (12.5): every saved, edited and replaced item, same id and
 * values, carriedFrom kept from the first record (else this record's approval), pending null. Live items are never
 * dropped. Replaced items are trimmed oldest first (by savedAt, then list order) while the carried part is over 2.5 MB,
 * and a replaced item no kept item replaces any more goes too. When the live items alone pass the limits, `refused`
 * holds the sentence and the approval is refused before anything is written (12.4).
 */
export function carryPlan(record: Pick<GuidedContinuityRecord, 'approvalId' | 'items'>): GuidedCarryPlan {
  const L = GUIDED_SCENE_LIMITS
  const carried = record.items
    .filter((i) => isLiveItem(i) || i.status === 'replaced')
    .map((i): GuidedContinuityItem => ({ ...i, carriedFrom: i.carriedFrom ?? record.approvalId, pending: null }))
  const live = carried.filter(isLiveItem)
  const liveBytes = live.reduce((n, i) => n + itemBytes(i), 0)
  const liveCount = live.length
  const refused = liveBytes > L.carryBytes || liveCount > L.carryLiveItems ? guidedCarryTooLongMessage(liveCount) : null
  const drop = new Set<string>()
  let total = carried.reduce((n, i) => n + itemBytes(i), 0)
  const replaced = carried
    .map((item, pos) => ({ item, pos }))
    .filter((x) => x.item.status === 'replaced')
    .sort((a, b) => (a.item.savedAt ?? '').localeCompare(b.item.savedAt ?? '') || a.pos - b.pos)
  for (const { item } of replaced) {
    if (total <= L.carryBytes) break
    drop.add(item.id)
    total -= itemBytes(item)
  }
  // A replaced item that no kept item replaces any more can never come back: drop it too.
  for (let changed = drop.size > 0; changed; ) {
    changed = false
    const referenced = new Set(carried.filter((i) => !drop.has(i.id) && i.replaces).map((i) => i.replaces as string))
    for (const i of carried) {
      if (i.status === 'replaced' && !drop.has(i.id) && !referenced.has(i.id)) {
        drop.add(i.id)
        changed = true
      }
    }
  }
  const items = carried
    .filter((i) => !drop.has(i.id))
    .map((i) => (i.replaces && drop.has(i.replaces) ? { ...i, replaces: null } : i))
  const carriedBytes = items.reduce((n, i) => n + itemBytes(i), 0)
  return { items, liveBytes, liveCount, carriedBytes, dropped: drop.size, note: drop.size > 0 ? guidedOlderValuesNote(drop.size) : null, refused }
}

/** carryPlan's items (12.5 `carryItems`). */
export function carryItems(record: Pick<GuidedContinuityRecord, 'approvalId' | 'items'>): GuidedContinuityItem[] {
  return carryPlan(record).items
}

/**
 * The facts a rerun's Update state request lists (12.5 "What the model is shown"), as if the earlier run had not
 * happened: facts a live carried stateAdd or stateEdit targets are left out, facts a live carried stateEnd ended are
 * listed with until null. A copy; nothing is written.
 */
export function rerunStateFacts(facts: readonly StateFact[], carried: readonly GuidedContinuityItem[]): StateFact[] {
  const liveFacts = (kinds: GuidedItemKind[]): Set<string> =>
    new Set(
      carried
        .filter((i) => isLiveItem(i) && kinds.includes(i.kind) && i.target.kind === 'fact')
        .map((i) => (i.target as { factId: string }).factId)
    )
  const added = liveFacts(['stateAdd', 'stateEdit'])
  const ended = liveFacts(['stateEnd'])
  return facts.filter((f) => !added.has(f.id)).map((f) => (ended.has(f.id) ? { ...f, until: null } : f))
}

const factKey = (f: { entity: string; kind: string; about: string | null }): string => JSON.stringify([f.entity, f.kind, f.about ?? null])
const foldValue = (v: string): string => v.trim().toLowerCase()

/** One proposal of a rerun's state reply, matched to the carried items (12.5 table). index = its place in the reply. */
export type GuidedRerunMatch =
  /** add, same key, same value: nothing new; the carried item stays. */
  | { index: number; kind: 'same'; itemId: string }
  /** add, same key, other value: a stateEdit of the carried fact (before = its after, after = the new value). */
  | { index: number; kind: 'edit'; itemId: string; factId: string; before: StateFact; after: StateFact }
  /** add with no carried fact of that key: a new stateAdd (S3). */
  | { index: number; kind: 'add' }
  /** end of a fact a live carried stateEnd already ended: nothing new. */
  | { index: number; kind: 'endSame'; itemId: string }
  /** end of a fact: a new stateEnd (S3). */
  | { index: number; kind: 'end' }

/**
 * matchRerunState (12.5): a fact's key is entity, kind and about. Live carried stateAdd / stateEdit items of a key pair
 * with the add proposals of that key: equal values (trimmed, case folded) first, then the rest in list order; what is
 * left over is a new item (proposal) or kept (carried). `kept` = live carried state items no proposal matched.
 */
export function matchRerunState(
  carried: readonly GuidedContinuityItem[],
  proposed: readonly UpdateStateChange[]
): { matches: GuidedRerunMatch[]; kept: string[] } {
  const live = carried.filter((i) => isLiveItem(i) && i.target.kind === 'fact')
  const facts = live.filter((i) => (i.kind === 'stateAdd' || i.kind === 'stateEdit') && i.after && typeof i.after === 'object')
  const ends = live.filter((i) => i.kind === 'stateEnd')
  const used = new Set<string>()
  const out: (GuidedRerunMatch | null)[] = proposed.map(() => null)
  const adds = proposed.map((p, index) => ({ p, index })).filter((x) => x.p.op === 'add') as { p: Extract<UpdateStateChange, { op: 'add' }>; index: number }[]
  // Pass 1: equal values.
  for (const { p, index } of adds) {
    const hit = facts.find((i) => !used.has(i.id) && factKey(i.after as StateFact) === factKey(p) && foldValue((i.after as StateFact).value) === foldValue(p.value))
    if (hit) {
      used.add(hit.id)
      out[index] = { index, kind: 'same', itemId: hit.id }
    }
  }
  // Pass 2: the rest of a key, in list order.
  for (const { p, index } of adds) {
    if (out[index]) continue
    const hit = facts.find((i) => !used.has(i.id) && factKey(i.after as StateFact) === factKey(p))
    if (hit) {
      used.add(hit.id)
      const before = hit.after as StateFact
      out[index] = { index, kind: 'edit', itemId: hit.id, factId: before.id, before, after: { ...before, value: p.value.trim(), about: p.about ?? null } }
    } else out[index] = { index, kind: 'add' }
  }
  proposed.forEach((p, index) => {
    if (p.op !== 'end') return
    const hit = ends.find((i) => !used.has(i.id) && (i.target as { factId: string }).factId === p.factId)
    if (hit) {
      used.add(hit.id)
      out[index] = { index, kind: 'endSame', itemId: hit.id }
    } else out[index] = { index, kind: 'end' }
  })
  const kept = live.filter((i) => (i.kind === 'stateAdd' || i.kind === 'stateEdit' || i.kind === 'stateEnd') && !used.has(i.id)).map((i) => i.id)
  return { matches: out as GuidedRerunMatch[], kept }
}

/**
 * Whether a rerun writes the chapter summary (12.5 table): every scene of the chapter approved and unchanged, and
 * this scene is the chapter's last, or the chapter already has a summary.
 */
export function rerunChapterNeeded(f: { allApprovedUnchanged: boolean; isLastScene: boolean; chapterHasSummary: boolean }): boolean {
  return f.allApprovedUnchanged && (f.isLastScene || f.chapterHasSummary)
}

/**
 * Whether a new summary / chapter summary item is recorded skipped (12.5 "Outside-edit rule at Record time"): a live
 * carried item exists and the value read fresh is not its recorded `after`.
 */
export function summaryChangedOutside(carried: Pick<GuidedContinuityItem, 'status' | 'after'> | null | undefined, fresh: unknown): boolean {
  return !!carried && isLiveItem(carried) && !sameValue(carried.after, fresh)
}

/** What main read for the replay of an approval intent (12.4 "Replay of a new approval"). */
export interface GuidedApprovalSeen {
  approving: GuidedApproving
  /** continuity.json's approvalId when it is readable, else null. */
  recordApprovalId: string | null
  /** The scene file's byte hash now ('' when missing). */
  fileHash: string
  /** The file's decoded text equals the version text. */
  fileIsVersion: boolean
}

export type GuidedApprovalSettle =
  /** A first approval: S3's table (11.5) with write 1b before any row that marks it approved (when record is set). */
  | { settle: 's3' }
  /** The record of this approval exists: do 1b (when record) and 3.2 with the record's fileHash. */
  | { settle: 'mark' }
  /** Do 3.0, 3.1, 1b (when record) and 3.2; fileHash = approving.baseHash (update) or the file's hash (approve). */
  | { settle: 'finish'; fileHash: string }
  /** Clear the intent (12.4 "Clearing an intent"); the scene stays on its old approval or reopened. */
  | { settle: 'clear'; stays: 'approved' | 'reopened'; conflict: 'file' | null }

/** settleNewApproval (12.4): the S4 replay rows, first match wins. */
export function settleNewApproval(seen: GuidedApprovalSeen): GuidedApprovalSettle {
  const a = seen.approving
  const update = a.kind === 'update'
  if (!update && a.previous == null) return { settle: 's3' }
  if (seen.recordApprovalId === a.approvalId) return { settle: 'mark' }
  if (update) {
    if (seen.fileHash === a.baseHash) return { settle: 'finish', fileHash: a.baseHash }
    return { settle: 'clear', stays: 'approved', conflict: null }
  }
  if (seen.fileIsVersion) return { settle: 'finish', fileHash: seen.fileHash }
  if (seen.fileHash === a.baseHash) return { settle: 'clear', stays: 'reopened', conflict: null }
  return { settle: 'clear', stays: 'reopened', conflict: 'file' }
}

/**
 * The "Written before ... was approved again" lines (12.2), worked out on read: for every scene with earlier
 * approvals, each approved scene after it in outline order whose approval is older than that scene's gets a line.
 * Labels are "Chapter N, Scene M" by outline position (1-based).
 */
export function writtenBefore(
  outline: NovelOutline,
  scenes: Record<string, { approvedAt: string | null; reapproved: boolean }>
): Record<string, { sceneId: string; label: string }[]> {
  const order: { sceneId: string; label: string }[] = []
  outline.chapters.forEach((c, ci) => c.scenes.forEach((s, si) => order.push({ sceneId: s.id, label: `Chapter ${ci + 1}, Scene ${si + 1}` })))
  const out: Record<string, { sceneId: string; label: string }[]> = {}
  order.forEach((earlier, pos) => {
    const e = scenes[earlier.sceneId]
    if (!e?.reapproved || !e.approvedAt) return
    for (const later of order.slice(pos + 1)) {
      const l = scenes[later.sceneId]
      if (!l?.approvedAt || l.approvedAt >= e.approvedAt) continue
      ;(out[later.sceneId] ??= []).push({ sceneId: earlier.sceneId, label: guidedWrittenBeforeLine(earlier.label) })
    }
  })
  return out
}

// ---------------------------------------------------------------------------------------------
// What the screens read (11.3)
// ---------------------------------------------------------------------------------------------

export interface GuidedSceneSummary {
  sceneId: string
  step: GuidedSceneStep | 'none'
  damaged: string | null
  /** Started (11.1): a version, a submitted round or an approval; counts as written for S2's guards. */
  started: boolean
  /**
   * Drafted (11.1, S3 contract addition): a version (.md or .part) or an approval. It locks its chapter for S2's
   * plan changes (chapterPlanState's `drafted`); answers alone do not.
   */
  drafted?: boolean
  /** Words of the approved version, else of the active one; 0 when none. */
  words: number
  approved: { at: string; fileHash: string } | null
  /** The scene file's byte hash differs from approved.fileHash now (11.6). */
  changedSinceApproval: boolean
  continuity: GuidedContinuityStatus | null
  /** index.json rev and continuity.json rev: a screen ignores an event older than what it has. */
  rev: number
  continuityRev: number
  /** S4: the scene is reopened (step review, not approved). Missing from an S3 computer = false. */
  reopened?: boolean
  /** S4: the id of the approval in force (approved.id), or of reopened.approval while reopened; null when none. The id
   * Reopen, Update continuity, Undo and Edit name. Missing from an S3 computer. */
  approvalId?: string | null
  /** S4: the scene file's byte hash now ('' = no file), the fileHash Reopen and Update continuity send. */
  fileHash?: string
  /** S4: the scene has earlier approvals (approved again after a Reopen or Update continuity). */
  reapproved?: boolean
  /** S4: the "Written before ... was approved again" lines (12.2). Filled by guided:scenes (the list); a single
   * guided:sceneChanged summary leaves it out (the screen keeps what the list gave it, or reads the scene). */
  writtenBefore?: { sceneId: string; label: string }[]
}

export interface GuidedSceneList {
  /** Only scenes with a folder; a scene that is not listed is 'none'. */
  scenes: Record<string, GuidedSceneSummary>
  /** nextScene() (11.7); null when every scene of every non-blank chapter is approved, or a damaged scene blocks it. */
  next: { chapterId: string; sceneId: string } | null
  finished: boolean
}

export interface GuidedSceneView {
  folder: string
  sceneId: string
  chapterId: string
  /** null = not started (no folder). Settled in memory as 11.2 says (a leftover .part shows as a stopped version). */
  index: GuidedSceneIndex | null
  damaged: string | null
  rounds: GuidedRound[]
  /** The active plan, or null. */
  plan: GuidedScenePlanFile | null
  change: GuidedTrackedChange | null
  continuity: GuidedContinuityRecord | null
  /** Ids of round, plan, version or change files that could not be read. */
  damagedParts: string[]
  /** Saved items this scene's active round or plan was built on that have changed since (11.6). */
  staleBasis: GuidedStaleBasis[]
  /** The scene file now: byte hash, words, and whether the desktop has unsaved edits for it (journal). */
  file: { hash: string; words: number; journal: boolean }
  job: GuidedSceneJob | null
  /** S4 (worked out on read, never stored; missing from an S3 computer): this scene's dismissed finding keys. */
  dismissed?: string[]
  /** S4: the "Written before ... was approved again" lines (12.2, writtenBefore). */
  writtenBefore?: { sceneId: string; label: string }[]
  /** S4: superseded approvals, newest first; records are read one at a time with guided:supersededRecord. */
  earlier?: { approvalId: string; at: string; versionId: string; hasRecord: boolean }[]
}

/** `{ beats, pov, present, targetWords }` of the scene as the screen showed it (Write this scene's compare-and-set). */
export interface GuidedOutlineShown {
  beats: string
  pov: string | null
  present: string[]
  targetWords: number | null
}

// ---------------------------------------------------------------------------------------------
// Jobs (11.3)
// ---------------------------------------------------------------------------------------------

export type GuidedSceneJobKind = 'questions' | 'plan' | 'draft' | 'change' | 'continuity' | 'check' // check: S4 (12.6)

/** Answers of the active round, sent with the request that leaves the Q&A step. */
export interface GuidedSubmit {
  roundId: string
  answers: GuidedAnswer[]
  extra: string
  /**
   * Use my answers: `roundId` was already submitted by another screen. Main then stores a new round that copies
   * that round's questions with these answers (refused as stale if `roundId` is no longer the last round).
   */
  asNewRound?: boolean
}

export interface GuidedSceneRef {
  folder: string
  sceneId: string
}

export type GuidedSceneJobRequest =
  /** first: the first round. more: Ask me more (submit = the active round). retry: after "answers sent, nothing back"
   * (roundId = the last, submitted round). redo: Redo with the change (replaces the active, unsubmitted round). */
  | (GuidedSceneRef & { kind: 'questions'; mode: 'first' })
  /**
   * Ask me more from the plan step (S3 contract, settled in engine phase 2; the 11.2 action `askMoreQuestions`) is
   * this same `more` request: submit = { roundId: the last round (submitted), its answers, extra, asNewRound: true }.
   * Answers and extra equal to that round's store no new round; different ones store a copy as Use my answers does.
   * The plan stays stored and the step goes back to questions. A last round left open by Skip questions is sent with
   * answers [] and stays unanswered. A scene at the plan step with no round (Skip questions) sends `first` instead.
   */
  | (GuidedSceneRef & { kind: 'questions'; mode: 'more'; submit: GuidedSubmit })
  | (GuidedSceneRef & { kind: 'questions'; mode: 'retry' | 'redo'; roundId: string })
  /** answers: Show the scene plan. retry / redo: from the submitted rounds, roundId = the last round.
   * skip: Skip questions. change: Change something. */
  | (GuidedSceneRef & { kind: 'plan'; mode: 'answers'; submit: GuidedSubmit })
  | (GuidedSceneRef & { kind: 'plan'; mode: 'retry' | 'redo'; roundId: string | null; basePlanId: string | null })
  | (GuidedSceneRef & { kind: 'plan'; mode: 'skip' })
  | (GuidedSceneRef & { kind: 'plan'; mode: 'change'; basePlanId: string; note: string })
  /** Write it again (Write this scene is guided:writeScene). */
  | (GuidedSceneRef & { kind: 'draft'; planId: string; again: { note: string } })
  | (GuidedSceneRef & {
      kind: 'change'
      versionId: string
      textHash: string
      scope: 'whole' | 'part'
      note: string
      /** part: one contiguous range, offsets in the version text. */
      range?: { from: number; to: number }
      /** S4 (12.6): Fix of a check finding; stored on the change file. An S3 computer ignores it. */
      findingKey?: string
    })
  /** Retry continuity and Save continuity now (Approve starts the first run itself). */
  | (GuidedSceneRef & { kind: 'continuity'; approvalId: string })
  /** S4 (12.6): Check before approve. */
  | (GuidedSceneRef & { kind: 'check'; versionId: string; textHash: string })

/** Separate from GuidedJob and GuidedPlanJob, so an S1 or S2 phone never receives one. */
export interface GuidedSceneJob {
  id: string
  folder: string
  sceneId: string
  kind: GuidedSceneJobKind
  status: GuidedJobStatus
  /** Drafting: the version being written. */
  versionId: string | null
  /** Drafting beat by beat: "Beat 2 of 5". */
  progress: { beat: number; of: number } | null
  /** Characters received so far for the current request (structured replies are not streamed as text). */
  chars: number
  /** Drafting only: the text added since the previous event, at offset `from` of the version text. */
  stream: { versionId: string; from: number; text: string } | null
  /** After a reply that did not parse or a refusal: the raw reply, cut to 20,000 characters. */
  raw: string | null
  error: string | null
  warnings: string[]
  /** What it stored. */
  result: { roundId?: string; planId?: string; versionId?: string; changeId?: string; approvalId?: string } | null
  /** The job main starts after this one under the same hold (continuity, then the next scene's questions). */
  then: { kind: GuidedSceneJobKind; sceneId: string } | null
  startedAt: number
  endedAt: number | null
}

/** A job that has not ended (queued, waiting or writing). */
export function isLiveSceneJob(job: Pick<GuidedSceneJob, 'status'> | null | undefined): boolean {
  return !!job && (job.status === 'queued' || job.status === 'waiting' || job.status === 'writing')
}

/** Changing calls answer with GuidedSceneResult (guided.ts); its conflict causes. */
export type GuidedSceneConflictCause =
  | 'outline' // the scene's plan fields were changed in the Editor or on another screen
  | 'file' // the scene file changed since the draft began (Approve) or since the screen read it (import)
  | 'journal' // the desktop has unsaved edits of the scene file
  | 'changed' // a continuity item's target changed since it was saved (Undo, Edit)
  | 'blocked' // continuity is blocked: the approved scene changed (11.5); the screen offers Stop continuity
  | 'size' // S4: the continuity list is too long to run again (12.4, "Size check"); the message names the count

// ---------------------------------------------------------------------------------------------
// The scene loop as a state machine (11.2)
// ---------------------------------------------------------------------------------------------

export type GuidedSceneAction =
  | 'startQuestions'
  | 'skipQuestions'
  | 'reviewFileText'
  | 'askMore'
  | 'showPlan'
  | 'useMyAnswers'
  | 'retry'
  | 'redo'
  | 'savePlan'
  | 'changePlan'
  | 'askMoreQuestions'
  | 'writeScene'
  | 'stop'
  | 'approve'
  | 'saveVersion'
  | 'askForChanges'
  | 'decideChange'
  | 'writeAgain'
  | 'selectVersion'
  | 'backToPlan'
  | 'retryContinuity'
  | 'stopContinuity'
  | 'undoItem'
  | 'editItem'
  // S4 (12.2)
  | 'reopen'
  | 'cancelReopen'
  | 'updateContinuity'
  | 'check'
  | 'fix'
  | 'dismiss'

/** Every action, in the order screens list them. */
export const GUIDED_SCENE_ACTIONS: readonly GuidedSceneAction[] = [
  'startQuestions',
  'skipQuestions',
  'reviewFileText',
  'askMore',
  'showPlan',
  'useMyAnswers',
  'retry',
  'redo',
  'savePlan',
  'changePlan',
  'askMoreQuestions',
  'writeScene',
  'stop',
  'approve',
  'saveVersion',
  'askForChanges',
  'decideChange',
  'writeAgain',
  'selectVersion',
  'backToPlan',
  'retryContinuity',
  'stopContinuity',
  'undoItem',
  'editItem',
  'reopen',
  'cancelReopen',
  'updateContinuity',
  'check',
  'fix',
  'dismiss'
]

/**
 * What the step rules look at: the index plus what is not in index.json (main reads them fresh in the same step as
 * the write; screens take them from the view, sceneActionFacts).
 */
export interface GuidedSceneFacts {
  index: GuidedSceneIndex | null
  /** Set when index.json is damaged (or newer): every action is refused. */
  damaged: string | null
  /** Words in the scene file now. */
  fileWords: number
  /** A tracked change waits (changes/ holds one). */
  pendingChange: boolean
  /** continuityStatusOf(index, record). */
  continuity: GuidedContinuityStatus | null
  /** Saved items the active round or plan was built on changed (11.6); only a hint, used by sceneActions for redo. */
  staleBasis: boolean
  /** S4: the scene file's byte hash differs from approved.fileHash now (Changed since approval, Update continuity). */
  fileChanged?: boolean
  /** S4: the desktop has unsaved edits of the scene file (Update continuity's journal conflict). */
  journal?: boolean
  /** S4: carryPlan(record).refused when main worked it out (Approve of a reopened scene, Update continuity). */
  carryRefused?: string | null
}

export function sceneActionFacts(view: GuidedSceneView): GuidedSceneFacts {
  const approved = view.index?.approved
  return {
    index: view.index,
    damaged: view.damaged,
    fileWords: view.file.words,
    pendingChange: view.change !== null,
    continuity: continuityStatusOf(view.index, view.continuity),
    staleBasis: view.staleBasis.length > 0,
    // journal is left to main (as carryRefused): the button stays and main answers with the journal conflict.
    fileChanged: !!approved && view.file.hash !== approved.fileHash
  }
}

export type GuidedActionCheck =
  | { ok: true; noop: boolean }
  | { ok: false; reason: 'busy' | 'stale' | 'damaged'; message: string }
  | { ok: false; reason: 'conflict'; cause: 'blocked' | 'journal' | 'size'; message: string }

/** The step table of 11.2 (the "From" and step parts of "Checked"); ids and hashes are main's own checks. */
function stepAllows(f: GuidedSceneFacts, action: GuidedSceneAction): boolean {
  const ix = f.index
  const step = ix?.step ?? 'none'
  const rounds = ix?.rounds ?? []
  const last = rounds.length > 0 ? rounds[rounds.length - 1] : null
  // Not started: no folder, or an index written at a first job's start whose result never came (11.2, crash table).
  const fresh = step === 'none' || (step === 'questions' && rounds.length === 0 && (ix?.plans.length ?? 0) === 0 && (ix?.versions.length ?? 0) === 0)
  switch (action) {
    case 'startQuestions':
      return fresh
    case 'skipQuestions':
      return fresh || step === 'questions'
    case 'reviewFileText':
      return fresh && f.fileWords > 0
    case 'askMore':
    case 'showPlan':
      return step === 'questions' && last !== null && !last.submitted
    case 'useMyAnswers':
    case 'retry':
      return step === 'questions' && last !== null && last.submitted
    case 'redo':
      return (step === 'questions' && last !== null && !last.submitted) || (step === 'plan' && ix?.activePlan != null)
    case 'savePlan':
    case 'changePlan':
    case 'writeScene':
      return step === 'plan' && ix?.activePlan != null
    case 'askMoreQuestions':
      return step === 'plan'
    case 'stop':
      return false // only with a live job (checkSceneAction)
    case 'approve':
    case 'askForChanges':
      return step === 'review' && ix?.activeVersion != null && !ix.approved && !ix.approving
    case 'saveVersion':
    case 'selectVersion':
      return step === 'review' && (ix?.versions.length ?? 0) > 0 && !ix?.approved
    case 'decideChange':
      return step === 'review' && f.pendingChange
    case 'writeAgain':
      return step === 'review' && ix?.planSaved != null
    case 'backToPlan':
      // S4: a reopened scene stays at review until it is approved or the reopen is cancelled (12.2).
      return step === 'review' && !ix?.reopened
    case 'reopen':
      return step === 'approved' && ix?.approved != null && !ix.approving
    case 'cancelReopen':
      return step === 'review' && ix?.reopened != null
    case 'updateContinuity':
      return step === 'approved' && ix?.approved != null && f.fileChanged === true && f.fileWords > 0
    case 'check':
      return step === 'review' && ix?.activeVersion != null && !ix.approving
    case 'fix':
      return step === 'review' && ix?.activeVersion != null && !ix.approved && !ix.approving && sceneCheckOf(ix) !== null
    case 'dismiss':
      return step === 'review' && sceneCheckOf(ix) !== null
    case 'retryContinuity':
      return step === 'approved' && (f.continuity === 'waiting' || f.continuity === 'failed' || f.continuity === 'partial' || f.continuity === 'saved' || f.continuity === 'ended')
    case 'stopContinuity':
      return step === 'approved' && (f.continuity === 'blocked' || f.continuity === 'damaged' || f.continuity === 'failed' || f.continuity === 'partial')
    case 'undoItem':
    case 'editItem':
      // S4: also while reopened, on the record of reopened.approval (12.2).
      return (step === 'approved' || (step === 'review' && ix?.reopened != null)) && f.continuity !== null && f.continuity !== 'damaged'
  }
}

/**
 * Main's check of an action (11.2), inside the scene chain before any write, on fresh facts. Order: damaged, Stop
 * (needs a live job), busy (a live job refuses everything else), continuity's own outcomes (running busy, blocked
 * conflict, damaged, saved or ended ok with nothing to run), then the step table (else stale).
 *
 * Settle first, then check: a stored step 'drafting' with no live job (a leftover .part) refuses every action here,
 * and a leftover `approving` refuses Approve and Ask for changes. Main settles both (11.2 crash table, 11.5 Approve
 * replay) in the same changing call, while no live job owns the scene, and checks the settled index; otherwise the
 * scene would stay stuck after a crash.
 */
export function checkSceneAction(f: GuidedSceneFacts, action: GuidedSceneAction, liveJob: boolean): GuidedActionCheck {
  if (f.damaged !== null) return { ok: false, reason: 'damaged', message: f.damaged }
  if (action === 'stop') return liveJob ? { ok: true, noop: false } : { ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE }
  if (liveJob) return { ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE }
  // S4 (12.2): an approval being saved refuses Undo, Edit, Cancel reopen, Reopen and Update continuity.
  if (f.index?.approving && (action === 'undoItem' || action === 'editItem' || action === 'cancelReopen' || action === 'reopen' || action === 'updateContinuity')) {
    return { ok: false, reason: 'busy', message: GUIDED_APPROVING_MESSAGE }
  }
  if (f.index?.reopened && (action === 'retryContinuity' || action === 'stopContinuity')) {
    return { ok: false, reason: 'stale', message: GUIDED_REOPENED_MESSAGE }
  }
  if (f.continuity === 'running' && (action === 'reopen' || action === 'updateContinuity' || ((action === 'undoItem' || action === 'editItem') && f.index?.reopened))) {
    return { ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE }
  }
  if (action === 'updateContinuity' && f.index?.step === 'approved' && f.fileChanged && f.fileWords === 0) {
    return { ok: false, reason: 'stale', message: GUIDED_UPDATE_EMPTY_MESSAGE }
  }
  if (action === 'updateContinuity' && stepAllows(f, action)) {
    if (f.journal) return { ok: false, reason: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE }
    if (f.carryRefused) return { ok: false, reason: 'conflict', cause: 'size', message: f.carryRefused }
  }
  if (action === 'approve' && f.index?.reopened && f.carryRefused && stepAllows(f, action)) {
    return { ok: false, reason: 'conflict', cause: 'size', message: f.carryRefused }
  }
  if (f.index?.step === 'approved') {
    if (action === 'retryContinuity' || action === 'undoItem' || action === 'editItem') {
      if (f.continuity === 'running') return { ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE }
    }
    if (action === 'retryContinuity') {
      if (f.continuity === 'blocked') return { ok: false, reason: 'conflict', cause: 'blocked', message: GUIDED_CONTINUITY_GO_ON }
      if (f.continuity === 'damaged') return { ok: false, reason: 'damaged', message: GUIDED_CONTINUITY_DAMAGED_MESSAGE }
      if (f.continuity === 'saved' || f.continuity === 'ended') return { ok: true, noop: true }
    }
  }
  return stepAllows(f, action) ? { ok: true, noop: false } : { ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE }
}

/**
 * The actions a screen offers now (its buttons), from the same table as checkSceneAction. While a job runs only Stop.
 * Redo with the change only when the basis is stale; Retry continuity not when it would run nothing.
 */
export function sceneActions(view: GuidedSceneView, job: Pick<GuidedSceneJob, 'status'> | null): GuidedSceneAction[] {
  const f = sceneActionFacts(view)
  const live = isLiveSceneJob(job ?? view.job)
  return GUIDED_SCENE_ACTIONS.filter((a) => {
    if (a === 'redo' && !f.staleBasis) return false
    const c = checkSceneAction(f, a, live)
    return c.ok && !c.noop
  })
}

// ---------------------------------------------------------------------------------------------
// Beats and target length (11.4)
// ---------------------------------------------------------------------------------------------

const oneLine = (s: string): string => s.replace(/\s*\r?\n\s*/g, ' ').trim()

const LABELS = { where: 'Where', mood: 'Mood', mustInclude: 'Must include', avoid: 'Avoid', ending: 'Ending' } as const

/**
 * The outline `beats` text Write this scene stores (plan 5.5): numbered beats, then "Where:", "Mood:", "Must include:",
 * "Avoid:" and "Ending:" lines (lists joined with "; "; empty ones left out).
 */
export function planToBeats(plan: Pick<GuidedScenePlan, 'beats' | 'where' | 'mood' | 'mustInclude' | 'avoid' | 'ending'>): string {
  const lines = plan.beats.map(oneLine).filter((b) => b !== '').map((b, i) => `${i + 1}. ${b}`)
  const add = (label: string, value: string): void => {
    const v = oneLine(value)
    if (v) lines.push(`${label}: ${v}`)
  }
  add(LABELS.where, plan.where)
  add(LABELS.mood, plan.mood)
  add(LABELS.mustInclude, plan.mustInclude.map(oneLine).filter(Boolean).join('; '))
  add(LABELS.avoid, plan.avoid.map(oneLine).filter(Boolean).join('; '))
  add(LABELS.ending, plan.ending)
  return lines.join('\n')
}

const LABEL_LINE = /^\s*(where|mood|must include|avoid|ending)\s*:\s*(.*)$/i
const BEAT_MARK = /^\s*(?:\d+\s*[.)]|[-*•])\s+/

/**
 * Reads beats text back (planToBeats' format). Free-text beats (S2, the Editor) become one beat per non-empty line;
 * a leading "1.", "2)", "-" or "*" is dropped.
 */
export function beatsToPlan(text: string): Pick<GuidedScenePlan, 'beats' | 'where' | 'mood' | 'mustInclude' | 'avoid' | 'ending'> {
  const out = { beats: [] as string[], where: '', mood: '', mustInclude: [] as string[], avoid: [] as string[], ending: '' }
  const list = (v: string): string[] => v.split(';').map((x) => x.trim()).filter(Boolean)
  for (const raw of text.split(/\r?\n/)) {
    if (!raw.trim()) continue
    const m = LABEL_LINE.exec(raw)
    if (m) {
      const label = m[1].toLowerCase()
      const value = m[2].trim()
      if (label === 'where') out.where = value
      else if (label === 'mood') out.mood = value
      else if (label === 'must include') out.mustInclude = list(value)
      else if (label === 'avoid') out.avoid = list(value)
      else out.ending = value
      continue
    }
    const beat = raw.replace(BEAT_MARK, '').trim()
    if (beat) out.beats.push(beat)
  }
  return out
}

/**
 * The beats text of beat k (0-based) for a beat-by-beat draft: "Beat k+1 of n: <beat>", then the Where, Mood, Must
 * include and Avoid lines; the last beat also gets the Ending line.
 */
export function beatText(plan: Pick<GuidedScenePlan, 'beats' | 'where' | 'mood' | 'mustInclude' | 'avoid' | 'ending'>, k: number): string {
  const n = plan.beats.length
  if (!Number.isInteger(k) || k < 0 || k >= n) throw new Error(`There is no beat ${k + 1}.`)
  const lines = [`Beat ${k + 1} of ${n}: ${oneLine(plan.beats[k])}`]
  const add = (label: string, value: string): void => {
    const v = oneLine(value)
    if (v) lines.push(`${label}: ${v}`)
  }
  add(LABELS.where, plan.where)
  add(LABELS.mood, plan.mood)
  add(LABELS.mustInclude, plan.mustInclude.map(oneLine).filter(Boolean).join('; '))
  add(LABELS.avoid, plan.avoid.map(oneLine).filter(Boolean).join('; '))
  if (k === n - 1) add(LABELS.ending, plan.ending)
  return lines.join('\n')
}

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v))

/** Words per beat: round(target / n). */
export function perBeatWords(target: number, beats: number): number {
  return Math.round(target / Math.max(1, beats))
}

/** Reply budgets of the scene jobs (11.4 table). */
export const GUIDED_REPLY_TOKENS = {
  questions: 1536,
  plan: 1536,
  /** Beat by beat: clamp(ceil(perBeat / 0.6), 512, 4096). */
  beat: (perBeat: number): number => clamp(Math.ceil(perBeat / 0.6), 512, 4096),
  /** One request: min(ceil(target × 1.6), 16384). */
  whole: (target: number): number => Math.min(Math.ceil(target * 1.6), 16384),
  /** The whole scene as tracked changes: clamp(ceil(sceneTokens × 0.6) + 256, 2048, 8192). */
  change: (sceneTokens: number): number => clamp(Math.ceil(sceneTokens * 0.6) + 256, 2048, 8192),
  /** The selected part: clamp(ceil(selectionTokens × 2), 512, 4096). */
  part: (selectionTokens: number): number => clamp(Math.ceil(selectionTokens * 2), 512, 4096),
  summary: 1024,
  entries: 2048,
  /** Tracked state: max(2048, the project's reply tokens). */
  state: (projectReplyTokens: number): number => Math.max(2048, projectReplyTokens),
  chapterSummary: 1024
} as const

// ---------------------------------------------------------------------------------------------
// Paragraphs (tracked changes, the selected part)
// ---------------------------------------------------------------------------------------------

const PARA_SEP = /\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*/g

/**
 * The paragraphs of a text as offsets: text.slice(from, to) is exactly novelText.ts splitParagraphs(text)[i] (blocks
 * split on blank lines, each block's end trimmed, empty blocks left out). Works on LF and CRLF alike.
 */
export function paragraphSpans(text: string): { from: number; to: number }[] {
  const out: { from: number; to: number }[] = []
  const push = (from: number, end: number): void => {
    const block = text.slice(from, end)
    const trimmed = block.trimEnd()
    if (trimmed.length > 0) out.push({ from, to: from + trimmed.length })
  }
  let pos = 0
  PARA_SEP.lastIndex = 0
  for (let m = PARA_SEP.exec(text); m !== null; m = PARA_SEP.exec(text)) {
    push(pos, m.index)
    pos = m.index + m[0].length
    if (m[0].length === 0) PARA_SEP.lastIndex++
  }
  push(pos, text.length)
  return out
}

/**
 * Applies paragraph replacements to `base` (accepted tracked changes). Each edit's `from` is the start of paragraph
 * `paragraph` and its `to` the end of that or a later paragraph (paragraphSpans(base)); edits may not overlap. Text
 * outside the edits stays byte for byte; `newText` gets the base's line ending (CRLF when the base has one). Throws a
 * sentence for an edit that does not fit the base.
 */
export function applyParagraphEdits(base: string, edits: readonly { paragraph: number; from: number; to: number; newText: string }[]): string {
  const spans = paragraphSpans(base)
  const crlf = base.includes('\r\n')
  const sorted = [...edits].sort((a, b) => a.from - b.from)
  let prevEnd = -1
  for (const e of sorted) {
    const span = Number.isInteger(e.paragraph) ? spans[e.paragraph] : undefined
    if (!span || span.from !== e.from) throw new Error('A change does not fit this version of the scene.')
    if (!spans.some((s, i) => i >= e.paragraph && s.to === e.to)) throw new Error('A change does not fit this version of the scene.')
    if (e.from < prevEnd) throw new Error('Two changes overlap.')
    prevEnd = e.to
  }
  let out = base
  for (let i = sorted.length - 1; i >= 0; i--) {
    const e = sorted[i]
    const text = crlf ? e.newText.replace(/\r?\n/g, '\r\n') : e.newText.replace(/\r\n/g, '\n')
    out = out.slice(0, e.from) + text + out.slice(e.to)
  }
  return out
}

/**
 * A selection widened to whole paragraphs: from the start of the first paragraph that ends after `from` to the end of
 * the last paragraph that starts before `to` (an empty selection inside a paragraph is that paragraph). null when it
 * covers no paragraph.
 */
export function widenToParagraphs(text: string, range: { from: number; to: number }): { from: number; to: number; first: number; last: number } | null {
  const spans = paragraphSpans(text)
  const lo = Math.min(range.from, range.to)
  const hi = Math.max(range.from, range.to)
  let first: number
  let last: number
  if (lo === hi) {
    // A caret: the paragraph it is in (its edges included).
    first = last = spans.findIndex((s) => s.from <= lo && lo <= s.to)
  } else {
    first = spans.findIndex((s) => s.to > lo)
    last = -1
    for (let i = spans.length - 1; i >= 0; i--) {
      if (spans[i].from < hi) {
        last = i
        break
      }
    }
  }
  if (first < 0 || last < 0 || first > last) return null
  return { from: spans[first].from, to: spans[last].to, first, last }
}

// ---------------------------------------------------------------------------------------------
// Next scene (11.7)
// ---------------------------------------------------------------------------------------------

/** The scenes of a list that count as started (11.1), for isBlankChapter. */
export function startedScenes(scenes: Record<string, GuidedSceneSummary>): Set<string> {
  return new Set(Object.values(scenes).filter((s) => s.started).map((s) => s.sceneId))
}

function walk(
  outline: NovelOutline,
  words: Record<string, number>,
  scenes: Record<string, GuidedSceneSummary>
): { next: { chapterId: string; sceneId: string } | null; damaged: boolean; any: boolean } {
  const started = startedScenes(scenes)
  let any = false
  for (const chapter of outline.chapters) {
    if (isBlankChapter(chapter, words, started)) continue
    for (const scene of chapter.scenes) {
      any = true
      const s = scenes[scene.id]
      if (s?.damaged) return { next: null, damaged: true, any }
      if (s?.approved) continue
      return { next: { chapterId: chapter.id, sceneId: scene.id }, damaged: false, any }
    }
  }
  return { next: null, damaged: false, any }
}

/**
 * The first scene in outline order that is not approved, skipping blank chapters (a chapter with guided work is not
 * blank). A damaged scene stops it: null. An approved scene whose continuity is blocked, failed or ended does not.
 */
export function nextScene(
  outline: NovelOutline,
  words: Record<string, number>,
  scenes: Record<string, GuidedSceneSummary>
): { chapterId: string; sceneId: string } | null {
  return walk(outline, words, scenes).next
}

/** Every scene of every non-blank chapter is approved (and there is at least one). */
export function storyFinished(outline: NovelOutline, words: Record<string, number>, scenes: Record<string, GuidedSceneSummary>): boolean {
  const w = walk(outline, words, scenes)
  return w.any && w.next === null && !w.damaged
}

// ---------------------------------------------------------------------------------------------
// Parsers (never throw; a damaged file gives the reason)
// ---------------------------------------------------------------------------------------------

type Parsed<K extends string, T> = { [P in K]: T } | { damaged: string }

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
const isStr = (v: unknown): v is string => typeof v === 'string'
const isStrOrNull = (v: unknown): v is string | null => v === null || typeof v === 'string'
const isNat = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0
const isStrList = (v: unknown): v is string[] => Array.isArray(v) && v.every(isStr)

class Bad extends Error {}
function need(ok: boolean, what: string): void {
  if (!ok) throw new Bad(what)
}

function readJson(text: string, what: string, maxBytes: number): Record<string, unknown> {
  if (utf8Length(text) > maxBytes) throw new Bad(`The ${what} is larger than ${Math.round(maxBytes / 1024).toLocaleString('en-US')} KB.`)
  let json: unknown
  try {
    json = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    throw new Bad(`The ${what} is not valid JSON.`)
  }
  if (!isRecord(json)) throw new Bad(`The ${what} is not a JSON object.`)
  return json
}

function checkFormat(json: Record<string, unknown>, what: string): void {
  const f = json.format
  need(isNat(f) && f >= 1, `The ${what} has no valid "format".`)
  if ((f as number) > GUIDED_SCENE_FORMAT) throw new Bad(GUIDED_SCENE_NEWER_MESSAGE)
  need(isNat(json.rev), `The ${what} has no valid "rev".`)
}

function parsed<K extends string, T>(key: K, fn: () => T): Parsed<K, T> {
  try {
    return { [key]: fn() } as { [P in K]: T }
  } catch (e) {
    if (e instanceof Bad) return { damaged: e.message }
    return { damaged: e instanceof Error ? e.message : String(e) }
  }
}

function checkBasis(v: unknown, what: string): void {
  need(Array.isArray(v), `The ${what} has no valid "basis".`)
  for (const b of v as unknown[]) {
    need(isRecord(b) && isStr(b.hash), `The ${what} has a bad basis item.`)
    const r = b as Record<string, unknown>
    const ok =
      (r.kind === 'sceneSummary' && isStr(r.sceneId)) ||
      (r.kind === 'chapterSummary' && isStr(r.chapterId)) ||
      (r.kind === 'entry' && isStr(r.entryId)) ||
      r.kind === 'facts' ||
      (r.kind === 'previousScene' && isStr(r.sceneId))
    need(ok, `The ${what} has a bad basis item.`)
  }
}

/** Reads index.json. Damaged when it does not parse, is over 256 KB, has a newer format, or a bad known key. */
export function parseSceneIndex(text: string, sceneId?: string): Parsed<'index', GuidedSceneIndex> {
  return parsed('index', () => {
    const what = 'scene index'
    const j = readJson(text, what, GUIDED_SCENE_LIMITS.indexBytes)
    checkFormat(j, what)
    need(validSceneId(j.sceneId) && (sceneId === undefined || j.sceneId === sceneId), 'The scene index is for another scene.')
    need(isStr(j.createdAt), 'The scene index has no valid "createdAt".')
    need(GUIDED_SCENE_STEPS.includes(j.step as GuidedSceneStep), 'The scene index has no valid "step".')
    need(Array.isArray(j.rounds) && j.rounds.every((r) => isRecord(r) && validGuidedId('r', r.id) && isStr(r.at) && typeof r.submitted === 'boolean'), 'The scene index has a bad round.')
    need(Array.isArray(j.plans) && j.plans.every((p) => isRecord(p) && validGuidedId('p', p.id) && isStr(p.at) && PLAN_FROM.includes(p.from as GuidedPlanFrom)), 'The scene index has a bad plan.')
    const planIds = (j.plans as { id: string }[]).map((p) => p.id)
    need(j.activePlan === null || (validGuidedId('p', j.activePlan) && planIds.includes(j.activePlan)), 'The scene index has a bad "activePlan".')
    const ps = j.planSaved
    need(
      ps === null ||
        (isRecord(ps) && validGuidedId('p', ps.planId) && isStr(ps.beats) && isStrOrNull(ps.pov) && isStrList(ps.present) && (ps.targetWords === null || isNat(ps.targetWords))),
      'The scene index has a bad "planSaved".'
    )
    need(Array.isArray(j.versions), 'The scene index has no valid "versions".')
    for (const v of j.versions as unknown[]) {
      const ok =
        isRecord(v) &&
        validGuidedId('v', v.id) &&
        VERSION_FROM.includes(v.from as GuidedVersionFrom) &&
        (v.parent === null || validGuidedId('v', v.parent)) &&
        (v.planId === null || validGuidedId('p', v.planId)) &&
        isStr(v.note) &&
        isStrOrNull(v.modelId) &&
        isStr(v.at) &&
        (v.finish === 'done' || v.finish === 'stopped') &&
        isNat(v.words) &&
        isStr(v.textHash) &&
        (v.beats === null || (isRecord(v.beats) && isNat(v.beats.done) && isNat(v.beats.of)))
      need(ok, 'The scene index has a bad version.')
    }
    const versionIds = (j.versions as { id: string }[]).map((v) => v.id)
    need(j.activeVersion === null || (validGuidedId('v', j.activeVersion) && versionIds.includes(j.activeVersion)), 'The scene index has a bad "activeVersion".')
    need(isStrOrNull(j.fileBase), 'The scene index has a bad "fileBase".')
    const a = j.approving
    need(
      a === null ||
        (isRecord(a) &&
          validGuidedId('a', a.approvalId) &&
          validGuidedId('v', a.versionId) &&
          isStr(a.textHash) &&
          isStr(a.baseHash) &&
          isStr(a.at) &&
          // S4 (12.1), optional
          (a.kind === undefined || a.kind === null || a.kind === 'approve' || a.kind === 'update') &&
          (a.previous === undefined || a.previous === null || validGuidedId('a', a.previous)) &&
          (a.record === undefined || a.record === null || (isRecord(a.record) && /^[0-9a-f]{16}$/.test(String(a.record.choiceId)) && isStr(a.record.at)))),
      'The scene index has a bad "approving".'
    )
    const ap = j.approved
    need(ap === null || validApproval(ap), 'The scene index has a bad "approved".')
    // S4 (12.1), all optional.
    const ro = j.reopened
    need(ro === undefined || ro === null || (isRecord(ro) && validApproval(ro.approval) && isStr(ro.at)), 'The scene index has a bad "reopened".')
    // A reopened scene is at review, or drafting while Write it again runs (it comes back to review).
    need(ro === undefined || ro === null || ((j.step === 'review' || j.step === 'drafting') && ap === null), 'The scene index has a bad "reopened".')
    need(
      j.earlier === undefined ||
        (Array.isArray(j.earlier) && j.earlier.every((e) => validApproval(e) && validGuidedId('a', (e as Record<string, unknown>).supersededBy) && typeof (e as Record<string, unknown>).snapshot === 'boolean')),
      'The scene index has a bad "earlier".'
    )
    // `check` is not checked here: S3 kept it as an unknown key, so a value that is not a GuidedCheck is kept as written
    // and read as no check (sceneCheckOf), never as a damaged scene.
    return j as GuidedSceneIndex
  })
}

function validAnswer(a: unknown): boolean {
  return isRecord(a) && ((a.kind === 'text' && isStr(a.text)) || a.kind === 'youDecide' || a.kind === 'blank')
}

/** Reads rounds/<id>.json. */
export function parseRound(text: string, id?: string): Parsed<'round', GuidedRound> {
  return parsed('round', () => {
    const what = 'round file'
    const j = readJson(text, what, GUIDED_SCENE_LIMITS.indexBytes)
    need(validGuidedId('r', j.id) && (id === undefined || j.id === id), 'The round file is for another round.')
    need(isStr(j.at) && isStr(j.jobId) && isStr(j.modelId) && isStr(j.recap) && isStr(j.extra), 'The round file is missing a field.')
    need(Array.isArray(j.questions) && j.questions.every((q) => isRecord(q) && isStr(q.question) && isStrList(q.suggestions)), 'The round file has a bad question.')
    need(
      j.answers === null || (Array.isArray(j.answers) && j.answers.length === (j.questions as unknown[]).length && j.answers.every(validAnswer)),
      'The round file has bad answers.'
    )
    need(isStrOrNull(j.submittedAt) && (j.submittedAt === null) === (j.answers === null), 'The round file has a bad "submittedAt".')
    checkBasis(j.basis, what)
    need(isStrList(j.warnings), 'The round file has bad warnings.')
    return j as unknown as GuidedRound
  })
}

/**
 * The plan's shape only: the counts and lengths of GUIDED_SCENE_LIMITS (3-7 beats, 300-10,000 words) are the writers'
 * rules (a model reply is cut, an edit is refused), so a plan made from an S2 outline with ten beat lines or an Editor
 * target of 200 words still reads.
 */
function validPlan(p: unknown): boolean {
  return (
    isRecord(p) &&
    isStrList(p.beats) &&
    isStrOrNull(p.pov) &&
    isStrList(p.present) &&
    isStrOrNull(p.missingPov) &&
    isStrList(p.missingPresent) &&
    isStr(p.where) &&
    isStr(p.mood) &&
    isStrList(p.mustInclude) &&
    isStrList(p.avoid) &&
    isNat(p.targetWords) &&
    isStr(p.ending)
  )
}

/** Reads plans/<id>.json. */
export function parseScenePlanFile(text: string, id?: string): Parsed<'plan', GuidedScenePlanFile> {
  return parsed('plan', () => {
    const what = 'scene plan file'
    const j = readJson(text, what, GUIDED_SCENE_LIMITS.indexBytes)
    need(validGuidedId('p', j.id) && (id === undefined || j.id === id), 'The scene plan file is for another plan.')
    need(isStr(j.at) && PLAN_FROM.includes(j.from as GuidedPlanFrom), 'The scene plan file has a bad "from".')
    need(isStrOrNull(j.jobId) && isStrOrNull(j.modelId) && isStr(j.note), 'The scene plan file is missing a field.')
    need(Array.isArray(j.roundIds) && j.roundIds.every((r) => validGuidedId('r', r)), 'The scene plan file has a bad round id.')
    need(validPlan(j.plan), 'The scene plan file has a bad plan.')
    checkBasis(j.basis, what)
    need(isStrList(j.warnings), 'The scene plan file has bad warnings.')
    return j as unknown as GuidedScenePlanFile
  })
}

/** Reads changes/<id>.json. */
export function parseTrackedChange(text: string, id?: string): Parsed<'change', GuidedTrackedChange> {
  return parsed('change', () => {
    const j = readJson(text, 'change file', GUIDED_SCENE_LIMITS.versionChars * 4)
    need(validGuidedId('x', j.id) && (id === undefined || j.id === id), 'The change file is for another change.')
    need(isStr(j.at) && isStr(j.jobId) && isStr(j.modelId) && isStr(j.note) && isStr(j.baseTextHash), 'The change file is missing a field.')
    need(j.kind === 'whole' || j.kind === 'part', 'The change file has a bad "kind".')
    need(validGuidedId('v', j.baseVersionId), 'The change file has a bad "baseVersionId".')
    need(
      Array.isArray(j.edits) && j.edits.every((e) => isRecord(e) && isNat(e.paragraph) && isNat(e.from) && isNat(e.to) && e.to >= e.from && isStr(e.newText)),
      'The change file has a bad edit.'
    )
    need(j.kind !== 'part' || (j.edits as unknown[]).length === 1, 'A change of a selected part has one edit.')
    need(isStrList(j.warnings), 'The change file has bad warnings.')
    // S4: a bad findingKey is dropped (the change itself is fine), never a reason to call the file damaged.
    if (j.findingKey !== undefined && !(isStr(j.findingKey) && j.findingKey.length > 0 && j.findingKey.length <= 64)) delete j.findingKey
    return j as unknown as GuidedTrackedChange
  })
}

function validTarget(t: unknown): boolean {
  return (
    isRecord(t) &&
    ((t.kind === 'scene' && isStr(t.sceneId)) ||
      (t.kind === 'chapter' && isStr(t.chapterId)) ||
      (t.kind === 'fact' && isStr(t.factId)) ||
      (t.kind === 'entry' && isStrOrNull(t.entryId)))
  )
}

function validPending(p: unknown): boolean {
  return (
    p === null ||
    (isRecord(p) &&
      (p.op === 'undo' || p.op === 'edit') &&
      isNat(p.rev) &&
      validTarget(p.target) &&
      'expectBefore' in p &&
      'expectAfter' in p &&
      (p.requested === null || (isRecord(p.requested) && (p.requested.kind === 'text' || p.requested.kind === 'fact'))) &&
      isStrOrNull(p.trashId) &&
      isStr(p.at))
  )
}

/** Reads continuity.json. Damaged when it does not parse, is over 4 MB, has a newer format, or a bad known key. */
export function parseContinuity(text: string, approvalId?: string): Parsed<'record', GuidedContinuityRecord> {
  return parsed('record', () => {
    const what = 'continuity record'
    const j = readJson(text, what, GUIDED_SCENE_LIMITS.continuityBytes)
    checkFormat(j, what)
    need(validGuidedId('a', j.approvalId) && (approvalId === undefined || j.approvalId === approvalId), 'The continuity record is for another approval.')
    need(validGuidedId('v', j.versionId) && isStr(j.fileHash), 'The continuity record is missing a field.')
    need(STORED_CONTINUITY.includes(j.status as GuidedContinuityStatus), 'The continuity record has no valid "status".')
    need(
      isRecord(j.steps) && GUIDED_STEP_ORDER.every((s) => STEP_STATES.includes((j.steps as Record<string, unknown>)[s] as GuidedStepState)),
      'The continuity record has bad steps.'
    )
    need(Array.isArray(j.items), 'The continuity record has no valid "items".')
    for (const i of j.items as unknown[]) {
      const ok =
        isRecord(i) &&
        validGuidedId('k', i.id) &&
        ITEM_KINDS.includes(i.kind as GuidedItemKind) &&
        isStr(i.label) &&
        ITEM_STATUSES.includes(i.status as GuidedItemStatus) &&
        isNat(i.rev) &&
        isStrOrNull(i.reason) &&
        validTarget(i.target) &&
        'before' in i &&
        'after' in i &&
        isStrOrNull(i.savedAt) &&
        validPending(i.pending) &&
        // S4 (12.1), optional
        (i.carriedFrom === undefined || i.carriedFrom === null || validGuidedId('a', i.carriedFrom)) &&
        (i.replaces === undefined || i.replaces === null || validGuidedId('k', i.replaces)) &&
        (i.replacedFrom === undefined || i.replacedFrom === null || i.replacedFrom === 'saved' || i.replacedFrom === 'edited')
      need(ok, 'The continuity record has a bad item.')
    }
    need(j.mode === undefined || j.mode === 'first' || j.mode === 'rerun', 'The continuity record has a bad "mode".')
    need(
      j.previous === undefined || j.previous === null || (isRecord(j.previous) && validGuidedId('a', j.previous.approvalId)),
      'The continuity record has a bad "previous".'
    )
    need(isStrList(j.notes), 'The continuity record has bad notes.')
    need(
      Array.isArray(j.failures) && j.failures.every((f) => isRecord(f) && GUIDED_STEP_ORDER.includes(f.step as GuidedStepName) && isStr(f.error) && isStr(f.raw)),
      'The continuity record has a bad failure.'
    )
    need(isStrOrNull(j.runId), 'The continuity record has a bad "runId".')
    need(
      j.replies === undefined ||
        (isRecord(j.replies) && Object.entries(j.replies).every(([k, v]) => GUIDED_STEP_ORDER.includes(k as GuidedStepName) && validGuidedId('r', v))),
      'The continuity record has a bad "replies".'
    )
    return j as GuidedContinuityRecord
  })
}

/**
 * S4: reads continuity-old/<oldId>--<newId>.json (a superseded record): parseContinuity's checks for the old approval,
 * plus supersededBy (the new approval), supersededAt and sourceRev.
 */
export function parseSupersededRecord(text: string, oldId?: string, newId?: string): Parsed<'record', GuidedSupersededRecord> {
  const r = parseContinuity(text, oldId)
  if ('damaged' in r) return r
  return parsed('record', () => {
    const j = r.record as Record<string, unknown>
    need(validGuidedId('a', j.supersededBy) && (newId === undefined || j.supersededBy === newId), 'The earlier continuity record is for another approval.')
    need(isStr(j.supersededAt) && isNat(j.sourceRev), 'The earlier continuity record is missing a field.')
    return j as GuidedSupersededRecord
  })
}

function validApproval(ap: unknown): boolean {
  return isRecord(ap) && validGuidedId('a', ap.id) && validGuidedId('v', ap.versionId) && isStr(ap.textHash) && isStr(ap.fileHash) && isStr(ap.at)
}

/** S4 (12.6): the index's check when it is a valid GuidedCheck, else null (a bad value is kept in the file, unused). */
export function sceneCheckOf(index: Pick<GuidedSceneIndex, 'check'> | null | undefined): GuidedCheck | null {
  return index && validCheck(index.check) ? (index.check as GuidedCheck) : null
}

function validCheck(c: unknown): boolean {
  return (
    isRecord(c) &&
    validGuidedId('c', c.id) &&
    validGuidedId('v', c.versionId) &&
    isStr(c.textHash) &&
    isStr(c.at) &&
    isStr(c.modelId) &&
    Array.isArray(c.findings) &&
    c.findings.every(
      (f) => isRecord(f) && isStr(f.type) && isStr(f.quote) && isStr(f.problem) && isStr(f.conflictsWith) && isStr(f.suggestion) && isStr(f.key)
    ) &&
    isStrList(c.warnings)
  )
}
