// Guided writing: the contract shared by the main process, the desktop window and Writer for Android.
// Design: docs/guided-writing-design.md (sections 4 to 7, and 10 for S2). Pure; the phone copies this file with its
// sync-shared script, so it may import only type-only from ./novel and files the phone already syncs (./novelOutline,
// ./guidedPlan, and type-only ./guidedScene for S3, section 11), never types.ts, frontMatter.ts or a Node-only module.
// guided.ts and guidedPlan.ts import each other (the checklist's Write item needs readiness()); both use the other's
// values only inside functions, never at module top level, so either can be loaded first.
import type { BibleEntry, BibleKind, NovelProjectState, NovelScene, SceneField } from './novel'
import { isBlankChapter } from './novelOutline'
import { actGuideOf, chapterPlanState, readiness } from './guidedPlan'
// S3: the scene loop's types (guidedScene.ts imports only types from this file, so the cycle is type-only).
import type {
  GuidedItemEdit,
  GuidedOutlineShown,
  GuidedSceneConflictCause,
  GuidedSceneJob,
  GuidedSceneJobRequest,
  GuidedSceneList,
  GuidedScenePlan,
  GuidedSceneSummary,
  GuidedSceneView,
  GuidedSupersededRecord
} from './guidedScene'

// ---------------------------------------------------------------------------------------------
// Story file (<project>/.rulz/guided/guided.json)
// ---------------------------------------------------------------------------------------------

export const GUIDED_FORMAT = 1

export type GuidedPlanning = 'chapters' | 'full'
export type GuidedLength = 'short' | 'novella' | 'novel'

export interface GuidedSetup {
  /** chapters = plan chapters up front, scenes one chapter at a time; full = everything up front. */
  planning: GuidedPlanning
  length: GuidedLength
  /** Model id, or null for the planning model (setup.planModelId, else the project's model). */
  continuityModelId: string | null
  /**
   * 0.61.0: the story's Planning model (bible wizards, act/chapter/scene planning, scene questions and plan, Story check,
   * continuity). null = the Planning model is the Writing model (project.modelId), as before 0.61.0. The Writing model
   * (scene prose) stays the project's modelId. Missing in a file stays missing (a story without a Planning model keeps its
   * file as it was); a patch of null removes the key. Read it with setup.planModelId ?? null.
   */
  planModelId?: string | null
  /** S2 story size. null (or missing in the file) = the length's default (guidedPlan.ts storySize). Whole number, 1-40. */
  chapters: number | null
  /** Whole number, 1-12; null = the length's default. */
  scenesPerChapter: number | null
  /** Whole number, 300-10,000; null = the length's default. */
  wordsPerScene: number | null
  /**
   * 0.58.0: the story's default scene range per chapter (guided-writing-design.md 13). Stored only when min < max, and
   * then `scenesPerChapter` holds its min (what an older reader uses); an exact count lives in `scenesPerChapter` alone.
   * Missing in a file stays missing; a wrong value (or min >= max) reads as null, which means "no range". Read the
   * story's range with guidedPlan.ts storySize(setup).sceneRange; write it with the setup patch key `sceneRange`.
   */
  sceneRange?: GuidedSceneRange | null
  /**
   * S3: start the next scene's questions by itself after an Approve. null (or missing) = on. Missing in a file stays
   * missing when it is written again (an S2 file keeps its exact text); read it with guidedAutoQuestions().
   */
  autoQuestions?: boolean | null
  /** S3: how a scene is drafted. null (or missing) = 'beats'. Read it with guidedDraftMethod(). */
  draftMethod?: GuidedDraftMethod | null
  /** S4: skip the questions for every scene (Start this scene makes the plan). null or missing = off. */
  skipQuestions?: boolean | null
  /** S4: questions per round, a whole number 1-8. null or missing = 5. */
  questionsPerRound?: number | null
  /** S4: the author name written into the book (12.7). 1-200 characters, one line; null or missing = none. */
  bookAuthor?: string | null
  /** S4: the book's language tag (GUIDED_LANGUAGE_TAG). null or missing = "en". */
  bookLanguage?: string | null
  /**
   * 0.59.0 (guided-writing-design.md 14): the story's canon rules, one rule per entry, sent with every guided planning
   * and writing request. Missing, null or [] = none (the key is removed then). A stored value that breaks the limits
   * (GUIDED_CANON_LIMITS) reads as none but is kept as it is; read the rules with canonRulesOf(setup).
   */
  canonRules?: string[] | null
}

// ---------------------------------------------------------------------------------------------
// 0.59.0: Canon rules (guided-writing-design.md 14)
// ---------------------------------------------------------------------------------------------

/** Up to 50 rules, each one line of 1-500 characters (trimmed), 10,000 characters in all. */
export const GUIDED_CANON_LIMITS = { rules: 50, rule: 500, total: 10_000 } as const

/** The refusal of a canon list over GUIDED_CANON_LIMITS (setup patch `canonRules`); the screen shows it too. */
export const GUIDED_CANON_INVALID_MESSAGE = 'Use up to 50 rules, each up to 500 characters, and no more than 10,000 characters in total.'
/** A guided request with canon rules that does not fit the context once the optional story context is cut. */
export const GUIDED_CANON_TOO_LARGE_MESSAGE = 'The canon rules and this request do not fit. Shorten the rules or load a model with a longer context.'

/** The rules typed in the Canon rules text area: one per line, trimmed, empty lines left out. Not checked. */
export function canonRulesFromText(text: string): string[] {
  return text
    .split(/\r\n|\r|\n/)
    .map((l) => l.trim())
    .filter((l) => l !== '')
}

/** The canon rules as the text area shows them (one per line). */
export function canonRulesText(rules: readonly string[]): string {
  return rules.join('\n')
}

/**
 * Why a list of rules cannot be saved (GUIDED_CANON_INVALID_MESSAGE), or null when it can: an array of strings, each
 * one line of 1-500 characters once trimmed, at most 50, at most 10,000 characters together. Empty entries are not
 * allowed here (canonRulesFromText leaves them out; checkSetupPatch drops them before checking).
 */
export function canonRulesProblem(rules: unknown): string | null {
  if (!Array.isArray(rules) || rules.length > GUIDED_CANON_LIMITS.rules) return GUIDED_CANON_INVALID_MESSAGE
  let total = 0
  for (const r of rules) {
    if (typeof r !== 'string') return GUIDED_CANON_INVALID_MESSAGE
    const t = r.trim()
    if (t === '' || t.length > GUIDED_CANON_LIMITS.rule || /[\r\n]/.test(t)) return GUIDED_CANON_INVALID_MESSAGE
    total += t.length
  }
  return total > GUIDED_CANON_LIMITS.total ? GUIDED_CANON_INVALID_MESSAGE : null
}

/**
 * The story's canon rules, trimmed: the stored list when it keeps the limits (empty entries are skipped), else [] (a
 * wrong stored value reads as "none"; it is not erased). Missing setup = [].
 */
export function canonRulesOf(setup: Pick<GuidedSetup, 'canonRules'> | null | undefined): string[] {
  const raw = setup?.canonRules
  if (!Array.isArray(raw)) return []
  if (raw.some((r) => typeof r !== 'string')) return []
  const rules = (raw as string[]).map((r) => r.trim()).filter((r) => r !== '')
  return canonRulesProblem(rules) === null ? rules : []
}

/** S4 (12.1): limits and defaults of the new setup keys. */
export const GUIDED_QUESTIONS_PER_ROUND = { min: 1, max: 8, default: 5 } as const
export const GUIDED_BOOK_AUTHOR_MAX = 200
export const GUIDED_LANGUAGE_TAG = /^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}$/
export const GUIDED_DEFAULT_LANGUAGE = 'en'

const validQuestionsPerRound = (v: unknown): v is number =>
  typeof v === 'number' && Number.isInteger(v) && v >= GUIDED_QUESTIONS_PER_ROUND.min && v <= GUIDED_QUESTIONS_PER_ROUND.max
const validAuthor = (v: unknown): v is string => typeof v === 'string' && !/[\r\n]/.test(v) && v.trim().length >= 1 && v.trim().length <= GUIDED_BOOK_AUTHOR_MAX
const validLanguage = (v: unknown): v is string => typeof v === 'string' && GUIDED_LANGUAGE_TAG.test(v)

/** S4: skip the questions for every scene (null or missing = off). */
export function guidedSkipQuestions(setup: Pick<GuidedSetup, 'skipQuestions'>): boolean {
  return setup.skipQuestions === true
}

/** S4: questions per round (null, missing or wrong = 5). */
export function guidedQuestionsPerRound(setup: Pick<GuidedSetup, 'questionsPerRound'>): number {
  return validQuestionsPerRound(setup.questionsPerRound) ? setup.questionsPerRound : GUIDED_QUESTIONS_PER_ROUND.default
}

/** S4: the book's author name, trimmed (null, missing or wrong = null). */
export function guidedBookAuthor(setup: Pick<GuidedSetup, 'bookAuthor'>): string | null {
  return validAuthor(setup.bookAuthor) ? setup.bookAuthor.trim() : null
}

/** S4: the book's language tag (null, missing or wrong = "en"). */
export function guidedBookLanguage(setup: Pick<GuidedSetup, 'bookLanguage'>): string {
  return validLanguage(setup.bookLanguage) ? setup.bookLanguage : GUIDED_DEFAULT_LANGUAGE
}

export const GUIDED_QUESTIONS_PER_ROUND_MESSAGE = 'Questions per round must be a whole number from 1 to 8.'
export const GUIDED_BOOK_AUTHOR_MESSAGE = 'The author name must be 1 to 200 characters on one line.'
export const GUIDED_BOOK_LANGUAGE_MESSAGE = 'The language must be a language tag such as en, de or pt-BR.'

/** S3: beat by beat (the default) or one request for the whole scene (guided-writing-design.md 11.4). */
export type GuidedDraftMethod = 'beats' | 'whole'

/** S3: whether the next scene's questions start by themselves (null or missing = on). */
export function guidedAutoQuestions(setup: Pick<GuidedSetup, 'autoQuestions'>): boolean {
  return setup.autoQuestions !== false
}

/** S3: the draft method (null, missing or unknown = 'beats'). */
export function guidedDraftMethod(setup: Pick<GuidedSetup, 'draftMethod'>): GuidedDraftMethod {
  return setup.draftMethod === 'whole' ? 'whole' : 'beats'
}

export type GuidedSizeKey = 'chapters' | 'scenesPerChapter' | 'wordsPerScene'

export const GUIDED_SIZE_KEYS: readonly GuidedSizeKey[] = ['chapters', 'scenesPerChapter', 'wordsPerScene']

/** Inclusive [min, max] of each story-size number. */
export const GUIDED_SIZE_LIMITS = {
  chapters: [1, 100],
  scenesPerChapter: [1, 12],
  wordsPerScene: [300, 10_000]
} as const satisfies Record<GuidedSizeKey, readonly [number, number]>

export const GUIDED_SIZE_LABELS: Record<GuidedSizeKey, string> = {
  chapters: 'Chapters',
  scenesPerChapter: 'Scenes per chapter',
  wordsPerScene: 'Words per scene'
}

function inSizeRange(key: GuidedSizeKey, value: unknown): value is number {
  const [min, max] = GUIDED_SIZE_LIMITS[key]
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max
}

/**
 * Why a story-size value cannot be saved, as a sentence ("Chapters must be a whole number from 1 to 100."), or null
 * when it can (null or a whole number within GUIDED_SIZE_LIMITS). Values are refused, never clamped.
 */
export function guidedSizeProblem(key: GuidedSizeKey, value: unknown): string | null {
  if (value === null || inSizeRange(key, value)) return null
  const [min, max] = GUIDED_SIZE_LIMITS[key]
  return `${GUIDED_SIZE_LABELS[key]} must be a whole number from ${min.toLocaleString('en-US')} to ${max.toLocaleString('en-US')}.`
}

// ---------------------------------------------------------------------------------------------
// 0.58.0: scene ranges per chapter (guided-writing-design.md 13)
// ---------------------------------------------------------------------------------------------

/** A number of scenes per chapter, min to max inclusive (whole numbers within GUIDED_SIZE_LIMITS.scenesPerChapter). */
export interface GuidedSceneRange {
  min: number
  max: number
}

/** The refusal of a range (setup patch, chapter range, plan request) that is not two whole numbers 1-12, min <= max. */
export const GUIDED_SCENE_RANGE_MESSAGE = 'Scenes per chapter must be whole numbers from 1 to 12, the first no larger than the second.'
/** The refusal of a setup patch or a Plan scenes request that carries both the old single number and a range. */
export const GUIDED_SCENE_BOTH_MESSAGE = 'Scenes per chapter can be set as one number or as a range, not both.'
/** guided:setChapterScenes (and planning) for a chapter that was removed meanwhile. */
export const GUIDED_CHAPTER_GONE_MESSAGE = 'That chapter is no longer in the outline.'

/**
 * Whether `value` is a scene range: an object whose min and max are whole numbers within
 * GUIDED_SIZE_LIMITS.scenesPerChapter with min <= max (min = max means "exactly n"). `strict` asks for min < max, the
 * rule of a range stored in the setup (an exact count is stored as scenesPerChapter there).
 */
export function isSceneRange(value: unknown, strict = false): value is GuidedSceneRange {
  if (!isRecord(value)) return false
  const { min, max } = value
  return inSizeRange('scenesPerChapter', min) && inSizeRange('scenesPerChapter', max) && (strict ? min < max : min <= max)
}

/** A clean copy (only min and max) of a value isSceneRange accepted. */
export const sceneRangeOf = (r: GuidedSceneRange): GuidedSceneRange => ({ min: r.min, max: r.max })

/** Why a scene range (or null) cannot be saved, as a sentence; null when it can. Never clamped. */
export function guidedSceneRangeProblem(value: unknown): string | null {
  return value === null || isSceneRange(value) ? null : GUIDED_SCENE_RANGE_MESSAGE
}

/**
 * Applies a checked setup patch (checkSetupPatch's result) to a setup, keeping the two scene keys in step (13): a patch
 * that touches `sceneRange` or `scenesPerChapter` rewrites both. A range with min < max is stored with
 * `scenesPerChapter` = its min; min = max (or the old single number n) stores `scenesPerChapter` = n and removes
 * `sceneRange`; null (either key) clears both (the length's default). Other keys are merged as they are. Pure; the
 * result is a new object (unknown keys of `setup` kept, in their order).
 */
export function applySetupPatch<T extends GuidedSetup>(setup: T, patch: Partial<GuidedSetup>): T {
  const next: T = { ...setup }
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined || key === 'sceneRange' || key === 'scenesPerChapter') continue
    // 0.59.0 (14): no rules = no key (a story without rules keeps its file as it was).
    if (key === 'canonRules' && (value === null || (Array.isArray(value) && value.length === 0))) {
      delete (next as Record<string, unknown>)[key]
      continue
    }
    // 0.61.0: no Planning model = no key (a story with one model keeps its file as it was).
    if (key === 'planModelId' && value === null) {
      delete (next as Record<string, unknown>)[key]
      continue
    }
    ;(next as Record<string, unknown>)[key] = Array.isArray(value) ? [...value] : value
  }
  const range: GuidedSceneRange | null | undefined =
    patch.sceneRange !== undefined
      ? patch.sceneRange
      : patch.scenesPerChapter !== undefined
        ? patch.scenesPerChapter === null
          ? null
          : { min: patch.scenesPerChapter, max: patch.scenesPerChapter }
        : undefined
  if (range === undefined) return next
  const rec = next as Record<string, unknown>
  if (range === null) {
    next.scenesPerChapter = null
    delete rec.sceneRange
  } else if (range.min < range.max) {
    next.scenesPerChapter = range.min
    rec.sceneRange = sceneRangeOf(range)
  } else {
    next.scenesPerChapter = range.min
    delete rec.sceneRange
  }
  return next
}

export const DEFAULT_GUIDED_SETUP: GuidedSetup = {
  planning: 'chapters',
  length: 'novel',
  continuityModelId: null,
  chapters: null,
  scenesPerChapter: null,
  wordsPerScene: null
}

/** guided.json. Unknown keys (also inside `setup`) are kept when the file is written again. */
export interface GuidedStory {
  format: number
  /** Rises by one on every write; every changing call carries the rev it was based on. */
  rev: number
  createdAt: string
  setup: GuidedSetup
  [unknownKey: string]: unknown
}

export const GUIDED_STALE_MESSAGE = 'This guided story was changed on another screen. It has been reloaded.'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * The setup as read from guided.json: a wrong planning or length is defaulted, and a story-size key that is missing,
 * null or not a whole number in range reads as null (the length's default). Never throws. Unknown keys are kept.
 * S3: autoQuestions and draftMethod read as null when wrong; when missing they stay missing (meaning null), so a file
 * without them is written back unchanged. 0.58.0: sceneRange the same way (null when it is not a range with min < max).
 */
export function cleanSetup(raw: unknown): GuidedSetup & Record<string, unknown> {
  const o = isRecord(raw) ? raw : {}
  const model = typeof o.continuityModelId === 'string' && o.continuityModelId.trim() ? o.continuityModelId : null
  return {
    ...o,
    planning: o.planning === 'full' || o.planning === 'chapters' ? o.planning : DEFAULT_GUIDED_SETUP.planning,
    length: o.length === 'short' || o.length === 'novella' || o.length === 'novel' ? o.length : DEFAULT_GUIDED_SETUP.length,
    continuityModelId: model,
    chapters: inSizeRange('chapters', o.chapters) ? o.chapters : null,
    scenesPerChapter: inSizeRange('scenesPerChapter', o.scenesPerChapter) ? o.scenesPerChapter : null,
    wordsPerScene: inSizeRange('wordsPerScene', o.wordsPerScene) ? o.wordsPerScene : null,
    // 0.61.0: the same rule as the S3 keys; a blank or wrong value reads as null.
    ...('planModelId' in o ? { planModelId: typeof o.planModelId === 'string' && o.planModelId.trim() ? o.planModelId : null } : {}),
    // 0.58.0 (13): the same rule as the S3 keys; a stored range needs min < max.
    ...('sceneRange' in o ? { sceneRange: isSceneRange(o.sceneRange, true) ? sceneRangeOf(o.sceneRange) : null } : {}),
    ...('autoQuestions' in o ? { autoQuestions: typeof o.autoQuestions === 'boolean' ? o.autoQuestions : null } : {}),
    ...('draftMethod' in o ? { draftMethod: o.draftMethod === 'beats' || o.draftMethod === 'whole' ? o.draftMethod : null } : {}),
    // S4 (12.1): the same rule as the S3 keys.
    ...('skipQuestions' in o ? { skipQuestions: typeof o.skipQuestions === 'boolean' ? o.skipQuestions : null } : {}),
    ...('questionsPerRound' in o ? { questionsPerRound: validQuestionsPerRound(o.questionsPerRound) ? o.questionsPerRound : null } : {}),
    ...('bookAuthor' in o ? { bookAuthor: validAuthor(o.bookAuthor) ? o.bookAuthor.trim() : null } : {}),
    ...('bookLanguage' in o ? { bookLanguage: validLanguage(o.bookLanguage) ? o.bookLanguage : null } : {})
  }
}

const SETUP_PLANNING: readonly GuidedPlanning[] = ['chapters', 'full']
const SETUP_LENGTHS: readonly GuidedLength[] = ['short', 'novella', 'novel']

/**
 * Checks a setup patch from a client: only the known keys (planning, length, continuityModelId, planModelId, the S2 story-size
 * numbers and the S3 autoQuestions and draftMethod), each with an allowed value. Throws with a sentence (a wrong value
 * is refused, never quietly replaced by the default or clamped). The pure copy of main's guided/store.ts
 * checkSetupPatch, with the S3 keys (guided-writing-design.md 11.1, Migration).
 * 0.58.0 (13): `sceneRange` is null or a range (min <= max, min = max allowed: it means an exact count); a patch with
 * both `sceneRange` and `scenesPerChapter` is refused. This only checks: applySetupPatch keeps the two keys in step, so
 * a checked patch can be checked again (saveDoc does) without tripping the "not both" rule.
 */
export function checkSetupPatch(raw: unknown): Partial<GuidedSetup> {
  if (!isRecord(raw)) throw new Error('The guided story settings are missing.')
  if (raw.sceneRange !== undefined && raw.scenesPerChapter !== undefined) throw new Error(GUIDED_SCENE_BOTH_MESSAGE)
  const out: Partial<GuidedSetup> = {}
  for (const [key, value] of Object.entries(raw)) {
    if (value === undefined) continue
    if (key === 'planning') {
      if (!SETUP_PLANNING.includes(value as GuidedPlanning)) throw new Error('The planning style must be "chapters" or "full".')
      out.planning = value as GuidedPlanning
    } else if (key === 'length') {
      if (!SETUP_LENGTHS.includes(value as GuidedLength)) throw new Error('The story length must be "short", "novella" or "novel".')
      out.length = value as GuidedLength
    } else if (key === 'continuityModelId') {
      if (value !== null && (typeof value !== 'string' || value.length > 500)) throw new Error('The continuity model must be a model id or none.')
      out.continuityModelId = typeof value === 'string' && value.trim() ? value : null
    } else if (key === 'planModelId') {
      if (value !== null && (typeof value !== 'string' || value.length > 500)) throw new Error('The planning model must be a model id or none.')
      out.planModelId = typeof value === 'string' && value.trim() ? value : null
    } else if ((GUIDED_SIZE_KEYS as readonly string[]).includes(key)) {
      const problem = guidedSizeProblem(key as GuidedSizeKey, value)
      if (problem) throw new Error(problem)
      out[key as GuidedSizeKey] = value as number | null
    } else if (key === 'sceneRange') {
      const problem = guidedSceneRangeProblem(value)
      if (problem) throw new Error(problem)
      out.sceneRange = value === null ? null : sceneRangeOf(value as GuidedSceneRange)
    } else if (key === 'autoQuestions') {
      if (value !== null && typeof value !== 'boolean') throw new Error('Automatic questions must be on, off or the default.')
      out.autoQuestions = value as boolean | null
    } else if (key === 'draftMethod') {
      if (value !== null && value !== 'beats' && value !== 'whole') throw new Error('The draft method must be "beats" or "whole".')
      out.draftMethod = value as GuidedDraftMethod | null
    } else if (key === 'skipQuestions') {
      if (value !== null && typeof value !== 'boolean') throw new Error('Skip questions must be on, off or the default.')
      out.skipQuestions = value as boolean | null
    } else if (key === 'questionsPerRound') {
      if (value !== null && !validQuestionsPerRound(value)) throw new Error(GUIDED_QUESTIONS_PER_ROUND_MESSAGE)
      out.questionsPerRound = value as number | null
    } else if (key === 'bookAuthor') {
      // Trimmed; an empty name is saved as null (12.1).
      if (value !== null && (typeof value !== 'string' || (value.trim() !== '' && !validAuthor(value)))) throw new Error(GUIDED_BOOK_AUTHOR_MESSAGE)
      out.bookAuthor = typeof value === 'string' && value.trim() ? value.trim() : null
    } else if (key === 'bookLanguage') {
      if (value !== null && !validLanguage(value)) throw new Error(GUIDED_BOOK_LANGUAGE_MESSAGE)
      out.bookLanguage = value as string | null
    } else if (key === 'canonRules') {
      // 0.59.0 (14): trimmed, empty entries dropped, then checked; none = null (applySetupPatch removes the key). The
      // result checks again to itself (saveDoc checks a patch twice).
      if (value !== null && (!Array.isArray(value) || value.some((r) => typeof r !== 'string'))) throw new Error(GUIDED_CANON_INVALID_MESSAGE)
      const rules = value === null ? [] : (value as string[]).map((r) => r.trim()).filter((r) => r !== '')
      const problem = canonRulesProblem(rules)
      if (problem) throw new Error(problem)
      out.canonRules = rules.length > 0 ? rules : null
    } else {
      throw new Error(`"${key}" is not a guided story setting.`)
    }
  }
  return out
}

/** Reads guided.json. A file that does not parse is reported (never reset); a missing or wrong setup is defaulted. */
export function parseGuidedStory(text: string): { story: GuidedStory } | { damaged: string } {
  let json: unknown
  try {
    json = JSON.parse(text.replace(/^\uFEFF/, ''))
  } catch {
    return { damaged: 'The guided story file is not valid JSON.' }
  }
  if (!isRecord(json)) return { damaged: 'The guided story file is not a JSON object.' }
  const format = json.format
  if (typeof format !== 'number' || !Number.isInteger(format) || format < 1) {
    return { damaged: 'The guided story file has no valid "format".' }
  }
  if (format > GUIDED_FORMAT) {
    return { damaged: 'The guided story file was made by a newer version of RulZ LLM Suite.' }
  }
  const rev = json.rev
  if (typeof rev !== 'number' || !Number.isInteger(rev) || rev < 0) {
    return { damaged: 'The guided story file has no valid "rev".' }
  }
  return {
    story: {
      ...json,
      format,
      rev,
      createdAt: typeof json.createdAt === 'string' ? json.createdAt : '',
      setup: cleanSetup(json.setup)
    }
  }
}

/** The file text: format, rev, createdAt, setup first, then the unknown keys in their order. LF, trailing newline. */
export function serializeGuidedStory(story: GuidedStory): string {
  const { format, rev, createdAt, setup, ...rest } = story
  const out = { format, rev, createdAt, setup: cleanSetup(setup), ...rest }
  return JSON.stringify(out, null, 2) + '\n'
}

// ---------------------------------------------------------------------------------------------
// Templates (the fields live in guidedTemplates.ts)
// ---------------------------------------------------------------------------------------------

export type GuidedTemplateId = 'overview' | 'style' | 'character' | 'place' | 'world' | 'group' | 'item'

export const GUIDED_TEMPLATE_IDS: readonly GuidedTemplateId[] = [
  'overview',
  'style',
  'character',
  'place',
  'world',
  'group',
  'item'
]

export function isGuidedTemplateId(value: unknown): value is GuidedTemplateId {
  return typeof value === 'string' && (GUIDED_TEMPLATE_IDS as readonly string[]).includes(value)
}

/** Field id → text. The summary field has the id "summary". Missing ids mean empty. */
export type GuidedValues = Record<string, string>

/** A section of a file that no field of the template matches (shown read-only). */
export interface GuidedExtraBlock {
  heading: string
  text: string
}

/** The overview is the bible entry with this id. */
export const GUIDED_OVERVIEW_ID = 'story-overview'

/** Entry id + the wizard it belongs to (the front-matter key `template:`), as the PC lists them. */
export interface GuidedDocRef {
  entryId: string
  template: GuidedTemplateId
}

// ---------------------------------------------------------------------------------------------
// AI help jobs (section 6)
// ---------------------------------------------------------------------------------------------

export type GuidedAssistKind = 'fill' | 'options' | 'interview' | 'interviewFill' | 'suggest' | 'sample' | 'describeStyle'

export interface GuidedAssistRequest {
  folder: string
  kind: GuidedAssistKind
  template: GuidedTemplateId
  /** The form as it is now (unsaved text included). */
  values: GuidedValues
  /** The values as last saved. A field filled in `values` or in `before` is never overwritten by fill. */
  before?: GuidedValues
  /** The entry's name (character, place, group, item, world), for the prompt. */
  name?: string
  /** The entry being edited, so the story context leaves it out. */
  entryId?: string | null
  /** The file's sections that no field matches. */
  extra?: GuidedExtraBlock[]
  /** options: the field the options are for. */
  fieldId?: string
  /** interviewFill: the questions that were asked and the author's answers, same order and length. */
  questions?: string[]
  answers?: string[]
  /** describeStyle: the pasted text (about 3,000 words at most). */
  pasted?: string
}

export interface GuidedFillResult {
  values: GuidedValues
}
export interface GuidedOptionsResult {
  options: string[]
}
export interface GuidedInterviewQuestion {
  question: string
  suggestion: string
}
export interface GuidedInterviewResult {
  questions: GuidedInterviewQuestion[]
}
export interface GuidedSuggestCard {
  name: string
  line: string
}
export interface GuidedSuggestResult {
  cards: GuidedSuggestCard[]
}
export interface GuidedSampleResult {
  text: string
}

/** The result type of each kind (`fill`, `interviewFill` and `describeStyle` all give values). */
export interface GuidedResultByKind {
  fill: GuidedFillResult
  options: GuidedOptionsResult
  interview: GuidedInterviewResult
  interviewFill: GuidedFillResult
  suggest: GuidedSuggestResult
  sample: GuidedSampleResult
  describeStyle: GuidedFillResult
}

export type GuidedResult = GuidedResultByKind[GuidedAssistKind]

export type GuidedJobStatus = 'queued' | 'waiting' | 'writing' | 'done' | 'stopped' | 'error'

export interface GuidedJob {
  id: string
  folder: string
  kind: GuidedAssistKind
  template: GuidedTemplateId
  /** options: the field the options are for; null otherwise. */
  fieldId: string | null
  status: GuidedJobStatus
  /** The reply as it streams; after a reply that did not parse, the raw reply. */
  text: string
  result: GuidedResult | null
  error: string | null
  /** Notes worth showing (values dropped because the field was already filled, questions cut to 5). */
  warnings: string[]
  startedAt: number
  endedAt: number | null
}

// ---------------------------------------------------------------------------------------------
// Saving a form (section 5, "guided:saveDoc")
// ---------------------------------------------------------------------------------------------

export type GuidedSaveTarget =
  /**
   * An existing entry. `template` is the wizard it was opened in: needed for an entry without a `template:` key whose
   * kind names no wizard (lore, other: "Other entries"); the save adds the key. An entry whose file names a wizard is
   * saved in that wizard, and a different `template` is refused.
   */
  | { kind: 'entry'; id: string; template?: GuidedTemplateId }
  | { kind: 'new'; template: GuidedTemplateId; requestId: string }
  | { kind: 'style' }

export interface GuidedSaveDocRequest {
  folder: string
  target: GuidedSaveTarget
  /** The values the form was based on (what was last loaded or saved). */
  before: GuidedValues
  values: GuidedValues
  /** Hash of the Markdown file the form was based on; '' for a new file. */
  baseHash: string
  /** The guided rev the form was based on. Required when `setupPatch` is set. */
  rev?: number
  /** The entry's name (new entries and renames). */
  name?: string
  /** Overview and style: project.json keys. */
  projectPatch?: { title?: string; povTense?: string }
  /**
   * Overview: guided.json keys (S2: also the three story-size keys, each null or a whole number in range). 0.58.0:
   * also `sceneRange` (null or a range, min <= max); never together with `scenesPerChapter` (refused). A client that
   * saw `sceneRanges` in guided:get sends only `sceneRange`; an older client sends only `scenesPerChapter`.
   */
  setupPatch?: Partial<Pick<GuidedSetup, 'length' | 'planning' | GuidedSizeKey | 'sceneRange'>>
}

export type GuidedSaveDocResult =
  | { ok: true; hash: string; entryId: string | null; rev: number | null }
  /**
   * Nothing was written. cause 'file': the Markdown file changed on disk (diskHash/diskText are its current hash and
   * text). cause 'project': the title or point of view in project.json is no longer the form's `before` value; re-read
   * the project state. diskHash/diskText are then the file's current hash and text, both '' for a file not made yet.
   * entryId: the entry the conflict is about (the existing entry; for a new-entry retry the entry its guided_request
   * found; 'story-overview' for an overview that exists already); null for style.md and for a new entry not made yet.
   * With it, "Keep my changes" can switch a new-entry form to { kind: 'entry', id } with diskHash as its base.
   */
  | { ok: false; reason: 'conflict'; cause: 'file' | 'project'; entryId: string | null; diskHash: string; diskText: string }
  | { ok: false; reason: 'stale'; message: string }
  | {
      ok: false
      reason: 'error'
      error: string
      /** Set when the Markdown file was written before the failure: the form keeps its values and Save retries the rest. */
      hash?: string
      entryId?: string | null
      /** What was not saved (after the file): 'project' = project.json keys, 'setup' = guided.json keys. */
      notSaved?: ('project' | 'setup')[]
    }

export interface GuidedGetResult {
  story: GuidedStory | null
  /** Set when guided.json exists but does not parse. */
  damaged: string | null
  docs: GuidedDocRef[]
  /**
   * S2: plan.json, pruned (guidedPlan.ts prunePlan); an empty plan when the file is missing; null when the project is
   * not a guided story or the file is damaged. An S1 computer does not send this key: a phone reads it as missing.
   */
  plan: GuidedPlanFile | null
  /** S2: set when plan.json does not parse or has a newer format (never reset or written then). */
  planDamaged: string | null
  /**
   * 0.58.0 (13): the computer knows scene ranges (the setup key `sceneRange`, plan.json `chapterScenes`, the
   * `range` of a Plan scenes request and guided:setChapterScenes). Missing = an older computer: a phone then shows
   * the single number, sends `count`, offers no chapter ranges and never sends the new keys or channel.
   */
  sceneRanges?: true
  /**
   * 0.59.0 (14): the computer knows the Act guide and Canon rules (plan.json `actGuide` and `actProposal`, the plan job
   * `planActs`, Accept of an act proposal, guided:saveActGuide, the setup key `canonRules`). Missing = an older
   * computer: a phone then hides those controls, shows GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE and never sends them.
   */
  actsCanon?: true
  /**
   * 0.61.0: the computer knows the story's Planning model (the setup key planModelId). Missing = an older computer, which
   * refuses the unknown key: a phone then shows no Planning model picker and never sends the key.
   */
  twoModels?: true
}

/** A phone whose computer does not send `actsCanon` (an older RulZ LLM Suite). */
export const GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE = 'Update RulZ LLM Suite on the computer to use the Act guide and Canon rules.'

/** Event `guided:changed`. */
export interface GuidedChange {
  folder: string
  /** null when the project is no longer a guided story. */
  story: GuidedStory | null
  /**
   * S3 (11.6): 'scenes' = a continuity Undo or Edit changed saved details other scenes may have used; `story` is then
   * the current story, unchanged. Missing = 'story' (an S1/S2 computer never sends it).
   */
  kind?: 'story' | 'scenes'
}

// ---------------------------------------------------------------------------------------------
// S2: plan file (<project>/.rulz/guided/plan.json, section 10.1). Parse, write and prune: guidedPlan.ts.
// ---------------------------------------------------------------------------------------------

export const GUIDED_PLAN_FORMAT = 1

/** Size limits of planned content (main refuses an edited Accept over them, or cuts a model reply with a warning). */
export const GUIDED_PLAN_LIMITS = {
  chapters: 100,
  scenes: 12,
  title: 200,
  synopsis: 4000,
  beats: 8000,
  note: 2000,
  findings: 10
} as const

export interface GuidedPlanFile {
  format: number
  /** Rises on every write; used for events and reloads only, never sent by a client. */
  rev: number
  /** The latest Plan chapters result, until it is accepted or rejected. */
  chapters: GuidedChaptersProposal | null
  /** At most one per chapter. */
  redo: GuidedRedoProposal[]
  /** At most one per chapter. */
  scenes: GuidedScenesProposal[]
  check: GuidedStoryCheck | null
  /** Reserved for S3: synopses kept when continuity replaces them with a recap (chapter id → synopsis). */
  synopses?: Record<string, string>
  /**
   * 0.58.0 (13): a chapter's own scene range (chapter id → range, min <= max; min = max = exactly n), set with
   * guided:setChapterScenes. A chapter without an entry uses the story's range (storySize(setup).sceneRange); read it
   * with guidedPlan.ts chapterSceneRange(). Invalid entries read as absent; entries of chapters no longer in the
   * outline are left out by prunePlan. Missing when no chapter has one.
   */
  chapterScenes?: Record<string, GuidedSceneRange>
  /**
   * 0.59.0 (14): the accepted act guide (GuidedActGuide), as stored. Missing or null = no guide. Kept as it is when
   * the file is read and written (a wrong value is not erased), so it is typed unknown: read it with guidedPlan.ts
   * actGuideOf(plan), which gives a valid guide or null.
   */
  actGuide?: unknown
  /**
   * 0.59.0 (14): the pending act suggestion (GuidedActProposal), one at a time, as stored. Read it with guidedPlan.ts
   * actProposalOf(plan). It is not one of the GuidedProposal kinds, so an older reader never lists it.
   */
  actProposal?: unknown
  [unknownKey: string]: unknown
}

// ---------------------------------------------------------------------------------------------
// 0.59.0: the act guide (guided-writing-design.md 14). Logic: guidedPlan.ts.
// ---------------------------------------------------------------------------------------------

/** 1-20 acts; a name is one line of 1-120 characters, unique (trimmed, case folded); a summary 1-2,000; a count 1-100. */
export const GUIDED_ACT_LIMITS = { acts: 20, name: 120, summary: 4000, chapters: 100 } as const

/** 'model' = the model divides the story's chapters among the acts; 'author' = each act has a count. */
export type GuidedActSplit = 'model' | 'author'

export interface GuidedAct {
  /** "a-" and 10 base-36 characters (guidedPlan.ts newActId), made by main; kept when the act is renamed. */
  id: string
  name: string
  /** What happens in the act. */
  summary: string
  /** Split 'author': the act's chapters, the ones it already has included (1-100). Split 'model': null. */
  chapters: number | null
}

export interface GuidedActGuide {
  split: GuidedActSplit
  /** In story order. */
  list: GuidedAct[]
}

/** One act of a suggestion (no count: the split is chosen on Accept). */
export interface GuidedProposedAct {
  id: string
  name: string
  summary: string
}

/** plan.json `actProposal`: the latest Suggest acts result, until it is accepted or discarded. */
export interface GuidedActProposal extends GuidedProposalBase {
  kind: 'acts'
  /** The accepted guide when the job started (actGuideOf), or null; Accept is a conflict when it changed since. */
  basis: { acts: GuidedActGuide | null }
  acts: GuidedProposedAct[]
}

/** Accept a suggestion (any change of the stored guide since the job started is a conflict) or save the guide. */
export const GUIDED_ACT_CONFLICT_MESSAGE = 'The act guide or chapter labels changed. Review the latest guide and try again.'
/** Author split: an act has more chapters than its count. The screen offers "Match the counts to the chapters". */
export const GUIDED_ACT_OVERFULL_MESSAGE = 'This act already has more chapters than its count. Change the count or reassign chapters.'
/** Author split: a chapter (not a placeholder) whose label matches no act. */
export const GUIDED_ACT_UNMATCHED_MESSAGE = 'Some chapters do not match an act. Assign them before planning chapters with this guide.'
/** Author split: every act has its chapters already. */
export const GUIDED_ACTS_FULL_MESSAGE = 'Every act already has all its chapters. Raise a count to plan more.'
/** The chapter guide: chapters of an act are not next to each other, or the acts are not in guide order. */
export const GUIDED_ACT_ORDER_WARNING = 'Acts are out of order in the chapter guide.'
/** The chapter guide's heading for chapters whose label matches no act. */
export const GUIDED_OTHER_CHAPTERS_LABEL = 'Other chapters'
/**
 * guided:saveActGuide: an act renamed to the old name of another act renamed in the same save (a swap). Refused, so a
 * failed second step can always be put right by saving again (guided-writing-design.md 14.5).
 */
export const GUIDED_ACT_RENAME_SWAP_MESSAGE =
  'An act cannot take the old name of another act renamed in the same save. Give it a different name first, save, then rename it.'

/** Author split: the counts must add up to the story's chapters. The screen offers "Use {sum} chapters". */
export function guidedActSumMessage(storyChapters: number): string {
  return `Act counts must add up to the story's chapter count of ${storyChapters}.`
}

export interface GuidedProposalBase {
  /** Random, checked by pattern (guidedPlan.ts isProposalId). */
  id: string
  jobId: string
  /** ISO time. */
  at: string
  modelId: string
  /** The author's note it was made with. */
  note: string
  /** E.g. "3 story entries were shortened to fit the context." */
  warnings: string[]
}

export interface GuidedPlannedChapter {
  /** The chapter id it will get (newId('c'), chosen by main when the proposal is stored). */
  key: string
  /** The id of its first (blank) scene, newId('s'). */
  sceneKey: string
  title: string
  act: string
  summary: string
}

export interface GuidedChaptersProposal extends GuidedProposalBase {
  kind: 'chapters'
  chapters: GuidedPlannedChapter[]
  /** The chapter ids that existed when it was planned (the new ones come after them). */
  basisChapterIds: string[]
}

export interface GuidedChapterText {
  title: string
  act: string
  summary: string
}

export interface GuidedRedoProposal extends GuidedProposalBase {
  kind: 'redo'
  chapterId: string
  /** The chapter as it was when the job started (compare-and-set on Accept). */
  basis: GuidedChapterText
  chapter: GuidedChapterText
}

export interface GuidedPlannedScene {
  /** The scene id it will get, newId('s'). */
  key: string
  title: string
  beats: string
  /** Bible entry id (resolved on the PC). */
  pov: string | null
  /** Bible entry ids. */
  present: string[]
  /** Names the model used that match no bible entry (resolved again on Accept). */
  missingPov: string | null
  missingPresent: string[]
  /** From the story size (10.3), not from the model; Accept uses the setup's wordsPerScene read at Accept time. */
  targetWords: number | null
}

/** One replaced scene as planned: id, title and beats always; the other SceneFields of NovelScene when stored. */
export type GuidedReplaceBasis = { id: string; title: string; beats: string } & Partial<Pick<NovelScene, Exclude<SceneField, 'title' | 'beats'>>>

export interface GuidedScenesProposal extends GuidedProposalBase {
  kind: 'scenes'
  chapterId: string
  basis: {
    /** The chapter's scene ids, in order, when the job started. */
    sceneIds: string[]
    /** guidedPlan.ts chapterKey() of the chapter's title, act and synopsis then. */
    chapterKey: string
  }
  /** Unwritten, non-blank scenes this list replaces (they go to the project trash on Accept). */
  replace: string[]
  /**
   * Each `replace` scene's outline fields when the job started (set by main; every SceneField, so everything the
   * outline holds for the scene except its file name). Accept expects them unchanged, so an edit made between planning
   * and Accept is a conflict, and after a crash a scene is trashed only while it still has them. Only `id`, `title` and
   * `beats` are sure to be there (an entry may lack the other fields; those are then not compared). Missing as a whole
   * in a file written before it existed: Accept then expects the values the scenes have at Accept time.
   */
  replaceBasis?: GuidedReplaceBasis[]
  scenes: GuidedPlannedScene[]
  /**
   * Ids of pending scene proposals of earlier chapters this one was planned on (Plan all remaining). Kept by main:
   * when one of them is accepted, its id is removed from this list; when one is rejected or replaced by a new plan,
   * its id is removed and `staleBasis` is set.
   */
  usedPending: string[]
  /** Set by main, e.g. "Chapter 2's scene list it was planned on was not kept."; null = fine. */
  staleBasis: string | null
  /**
   * 0.58.0 (13): the scene range the list was planned with (min = max for an exact count), so Try again sends it as
   * the request's `range`. Missing in a proposal made before 0.58.0 (Try again then uses the list's length as `count`).
   */
  range?: GuidedSceneRange
}

export type GuidedProposal = GuidedChaptersProposal | GuidedRedoProposal | GuidedScenesProposal

export type GuidedOpenTarget =
  | { kind: 'wizard'; template: GuidedTemplateId; entryId: string | null; fieldId: string | null }
  /** A wizard's list, e.g. Characters, with Add. */
  | { kind: 'list'; template: GuidedTemplateId }
  | { kind: 'chapter'; chapterId: string | null; action: 'planChapters' | 'planScenes' | null }
  | { kind: 'scene'; chapterId: string; sceneId: string }

export interface GuidedCheckFinding {
  kind: 'gap' | 'contradiction'
  text: string
  /** Where the model said it is, as written ("Mara", "chapter 3"). */
  where: string
  /** Resolved on the PC; null = no Open button. */
  open: GuidedOpenTarget | null
}

export interface GuidedStoryCheck {
  id: string
  jobId: string
  at: string
  modelId: string
  /** At most GUIDED_PLAN_LIMITS.findings (10). */
  findings: GuidedCheckFinding[]
  warnings: string[]
  /**
   * 0.59.0 (14): guidedPlan.ts actsCanonHash() of the act guide and the canon rules the check was made with. Missing =
   * neither (and every check made before 0.59.0). guidedPlan.ts storyCheckStale() compares it with the current ones.
   */
  basis?: string
}

/** A Story check whose act guide or canon rules changed since (storyCheckStale). */
export const GUIDED_STALE_CHECK_MESSAGE = 'The act guide or canon rules changed since this check. Run it again.'

// ---------------------------------------------------------------------------------------------
// S2: plan jobs, Accept and Reject (section 10.2, 10.3)
// ---------------------------------------------------------------------------------------------

/** 0.59.0 (14): 'planActs' (Suggest acts); an older phone shows its job with the fallback title. */
export type GuidedPlanJobKind = 'planChapters' | 'redoChapter' | 'planScenes' | 'planAll' | 'storyCheck' | 'planActs'

export type GuidedPlanJobRequest =
  /**
   * count 1-100 (storySize().chapters by default). 0.59.0 (14): with an act guide the chapters are planned within the
   * acts; with split 'author' the count is the acts' remaining chapters (the request's count is not used).
   */
  | { kind: 'planChapters'; folder: string; count: number; note: string }
  /** 0.59.0 (14): Suggest acts (note optional; Redo with a note sends one). The result is plan.json `actProposal`. */
  | { kind: 'planActs'; folder: string; note: string }
  /** note required. */
  | { kind: 'redoChapter'; folder: string; chapterId: string; note: string }
  /**
   * count 1-12: an exact count for this run (what clients before 0.58.0 send). 0.58.0 (13): `range` (min <= max, 1-12)
   * for this run instead; never both (refused with GUIDED_SCENE_BOTH_MESSAGE). With neither, the chapter's own range
   * (plan.json chapterScenes) or else the story's (storySize().sceneRange) is used, read when the job starts. A run's
   * range is not saved; guided:setChapterScenes keeps one for the chapter.
   */
  | { kind: 'planScenes'; folder: string; chapterId: string; note: string; count?: number; range?: GuidedSceneRange }
  /** Each chapter uses its own range or the story's, read when the job starts. */
  | { kind: 'planAll'; folder: string; note: string }
  | { kind: 'storyCheck'; folder: string }

/** A separate type and event from S1's GuidedJob, so an S1 phone never receives a job it cannot read. */
export interface GuidedPlanJob {
  /** Unique across assist and plan jobs (guided:abort and guided:dismiss take both). */
  id: string
  folder: string
  kind: GuidedPlanJobKind
  chapterId: string | null
  status: GuidedJobStatus
  /** The current request's reply as it streams; after a reply that did not parse, the raw reply. */
  text: string
  /** planAll: chapters done of the chapters it set out to plan, and the chapter in progress. */
  progress: { done: number; of: number; chapterId: string | null } | null
  /** Proposals (or the Story check) this job has written so far. */
  proposalIds: string[]
  /** planAll: chapters whose reply could not be used. */
  failed: { chapterId: string; error: string; raw: string }[]
  error: string | null
  warnings: string[]
  startedAt: number
  endedAt: number | null
}

export type GuidedApplyRequest =
  /** The edited chapters, in order; removed ones left out. */
  | { folder: string; proposalId: string; kind: 'chapters'; chapters: GuidedPlannedChapter[] }
  | { folder: string; proposalId: string; kind: 'redo'; chapter: GuidedChapterText }
  /** force: "Replace anyway" (offered when a conflict result has canForce). */
  | { folder: string; proposalId: string; kind: 'scenes'; scenes: GuidedPlannedScene[]; force?: boolean }

/**
 * 0.59.0 (14): Accept an act suggestion (guided:applyProposal), edited: the guide to store. Each act's `id` is one of
 * the proposal's act ids (at most once) or "" for an act the author added (main makes its id). Writes plan.json
 * `actGuide` and removes `actProposal` in one write. A conflict (canForce false) when the stored guide is no longer the
 * proposal's basis.
 */
export interface GuidedActsApplyRequest {
  folder: string
  proposalId: string
  kind: 'acts'
  guide: GuidedActGuide
}

/**
 * 0.59.0 (14): guided:saveActGuide. `basis` is the guide the screen edited (actGuideOf of the plan it showed; null for
 * none) and must still be the stored one, else the result is a conflict. `guide` null removes the guide. Each act's
 * `id` is one of basis's ids (an act kept; a different name is a rename) or "" for a new act. A rename relabels the
 * chapters (and the pending proposals) whose act label matched the old name.
 */
export interface GuidedSaveActGuideRequest {
  folder: string
  basis: GuidedActGuide | null
  guide: GuidedActGuide | null
}

export type GuidedSaveActGuideResult =
  /** `plan` after the change, pruned as guided:get sends it; `relabeled` = chapters whose act label was renamed. */
  | { ok: true; plan: GuidedPlanFile; relabeled: number }
  | { ok: false; reason: 'conflict'; message: string }

export type GuidedApplyResult =
  | { ok: true; warnings: string[] }
  /** Already accepted or rejected (on another screen); the screen reloads the plan. */
  | { ok: false; reason: 'gone' }
  /** The outline changed since the plan; canForce: "Replace anyway" is possible (scene lists only). */
  | { ok: false; reason: 'conflict'; message: string; canForce: boolean }
  | { ok: false; reason: 'error'; error: string }

/**
 * 0.58.0 (13): guided:setChapterScenes. `range` null = the chapter uses the story's range again (its entry is removed).
 * Refused (thrown, with a sentence) for a range that is not min <= max within 1-12 (GUIDED_SCENE_RANGE_MESSAGE), a
 * chapter no longer in the outline (GUIDED_CHAPTER_GONE_MESSAGE), a damaged plan.json or a project that is not a guided
 * story. Last write wins (no compare-and-set).
 */
export interface GuidedSetChapterScenesRequest {
  folder: string
  chapterId: string
  range: GuidedSceneRange | null
}

/** The plan after the change, pruned as guided:get sends it. guided:planChanged goes out too when the file changed. */
export interface GuidedSetChapterScenesResult {
  plan: GuidedPlanFile
}

/** Event `guided:planChanged`. */
export interface GuidedPlanChange {
  folder: string
  plan: GuidedPlanFile | null
  damaged: string | null
}

// ---------------------------------------------------------------------------------------------
// Channels (section 7, 10.2)
// ---------------------------------------------------------------------------------------------

export interface GuidedIpcInvoke {
  'guided:get': (folder: string) => GuidedGetResult
  /** Makes the project a guided story (creates guided.json). Refused when it already is one. */
  'guided:start': (folder: string, setup: GuidedSetup) => GuidedStory
  /** Refused with GUIDED_STALE_MESSAGE when `rev` is not the file's. */
  'guided:setSetup': (folder: string, rev: number, patch: Partial<GuidedSetup>) => GuidedStory
  'guided:saveDoc': (req: GuidedSaveDocRequest) => GuidedSaveDocResult
  /** Starts an AI help job; refused while another model job runs anywhere on the computer. */
  'guided:assist': (req: GuidedAssistRequest) => GuidedJob
  'guided:jobs': (folder: string) => GuidedJob[]
  /** Stops an assist or a plan job (ids are unique across both kinds). */
  'guided:abort': (jobId: string) => void
  /** Forgets a finished assist or plan job. */
  'guided:dismiss': (jobId: string) => void
  /** S2: starts a planning job; refused while another model job runs anywhere on the computer. */
  'guided:planJob': (req: GuidedPlanJobRequest) => GuidedPlanJob
  'guided:planJobs': (folder: string) => GuidedPlanJob[]
  /** S2: Accept (edited) proposal. 0.59.0 (14): an act suggestion too (GuidedActsApplyRequest). */
  'guided:applyProposal': (req: GuidedApplyRequest | GuidedActsApplyRequest) => GuidedApplyResult
  /** S2: Reject; idempotent. 0.59.0 (14): an act suggestion's id too. */
  'guided:dropProposal': (folder: string, proposalId: string) => void
  /** S2: forgets the last Story check. */
  'guided:clearCheck': (folder: string) => void
  /** 0.58.0 (13): sets or clears one chapter's own scene range in plan.json (rev + 1, guided:planChanged). */
  'guided:setChapterScenes': (req: GuidedSetChapterScenesRequest) => GuidedSetChapterScenesResult
  /**
   * 0.59.0 (14): saves (or with guide null removes) the act guide; a rename relabels the matching chapters first, then
   * plan.json is written once (guide and pending proposals). Refused (thrown) for a guide over the limits.
   */
  'guided:saveActGuide': (req: GuidedSaveActGuideRequest) => GuidedSaveActGuideResult

  // ---- S3: the scene loop (section 11.3). guided:abort and guided:dismiss take scene job ids too (ids are unique
  // across all guided jobs).
  'guided:scenes': (folder: string) => GuidedSceneList
  'guided:scene': (folder: string, sceneId: string) => GuidedSceneView
  /** A version's text; `from` = only the text after that offset (catch-up while streaming). */
  'guided:versionText': (
    folder: string,
    sceneId: string,
    versionId: string,
    from?: number
  ) => { text: string; from: number; length: number; live: boolean; textHash: string | null }
  'guided:sceneJob': (req: GuidedSceneJobRequest) => GuidedSceneResult
  'guided:sceneJobs': (folder: string) => GuidedSceneJob[]
  /**
   * S3 (11.5 "Show the full reply"): a kept raw reply, replies/<replyId>.txt of the scene (the record's `replies`
   * names them). Read-only; `cut` = the reply was longer than 2 MB and was cut where it was kept.
   */
  'guided:replyText': (folder: string, sceneId: string, replyId: string) => { text: string; cut: boolean }
  /** Saves the plan to the outline, then starts the draft. `shown`: the outline fields the screen showed. */
  'guided:writeScene': (req: { folder: string; sceneId: string; planId: string; shown: GuidedOutlineShown }) => GuidedSceneResult
  'guided:savePlan': (req: { folder: string; sceneId: string; basePlanId: string; plan: GuidedScenePlan }) => GuidedSceneResult
  'guided:saveVersion': (req: { folder: string; sceneId: string; baseVersionId: string; text: string }) => GuidedSceneResult
  'guided:selectVersion': (req: { folder: string; sceneId: string; versionId: string }) => GuidedSceneResult
  /** Accept some of a change's edits (indexes into edits); [] = reject it all. */
  'guided:decideChange': (req: { folder: string; sceneId: string; changeId: string; accepted: number[] }) => GuidedSceneResult
  'guided:importFile': (req: { folder: string; sceneId: string; fileHash: string }) => GuidedSceneResult
  /** Change the plan (review → plan). */
  'guided:backToPlan': (req: { folder: string; sceneId: string; versionId: string | null }) => GuidedSceneResult
  'guided:approve': (req: { folder: string; sceneId: string; versionId: string; textHash: string; force?: boolean }) => GuidedSceneResult
  /** Continuity is blocked or damaged (11.5): stop the rest; saved items stay. */
  'guided:stopContinuity': (req: { folder: string; sceneId: string; approvalId: string }) => GuidedSceneResult
  'guided:undoItem': (req: { folder: string; sceneId: string; approvalId: string; itemId: string; itemRev: number }) => GuidedSceneResult
  'guided:editItem': (req: {
    folder: string
    sceneId: string
    approvalId: string
    itemId: string
    itemRev: number
    value: GuidedItemEdit
  }) => GuidedSceneResult

  // ---- S4 (12.3)
  'guided:reopen': (req: { folder: string; sceneId: string; approvalId: string; fileHash: string }) => GuidedSceneResult
  'guided:cancelReopen': (req: { folder: string; sceneId: string; approvalId: string }) => GuidedSceneResult
  'guided:updateContinuity': (req: { folder: string; sceneId: string; approvalId: string; fileHash: string }) => GuidedSceneResult
  /** One superseded record, read-only (12.5); found only through the index's `earlier`. damaged = why it cannot be read. */
  'guided:supersededRecord': (
    folder: string,
    sceneId: string,
    approvalId: string
  ) => { record: GuidedSupersededRecord | null; damaged: string | null }
  'guided:book': (folder: string) => GuidedBookPreview
  /** to.kind 'folder' = a folder the author picked on the computer (window only); 'project' = <project>/Exports. */
  'guided:exportBook': (req: GuidedExportBookRequest) => GuidedBookResult
  /** The whole book as one Markdown or plain text, for Copy on the desktop and Share on the phone. */
  'guided:bookText': (req: GuidedBookTextRequest) => GuidedBookTextResult
}

// ---------------------------------------------------------------------------------------------
// S4: the book (12.7). The assembly and the writers live in guidedBook.ts (desktop and main only).
// ---------------------------------------------------------------------------------------------

export type GuidedBookFormat = 'markdown' | 'docx' | 'epub' | 'text'
export const GUIDED_BOOK_FORMATS: readonly GuidedBookFormat[] = ['markdown', 'docx', 'epub', 'text']

/** approved: the approved version is readable and the file still matches it. changed: Changed since approval.
 * unreadable: the approved version file is missing, damaged or no longer matches approved.textHash. */
export type GuidedBookSource = 'approved' | 'changed' | 'unreadable'

export interface GuidedBookPreview {
  folder: string
  title: string
  finished: boolean
  /** Only non-blank chapters, in outline order. */
  chapters: {
    chapterId: string
    /** "Chapter 3: Night crossing", or "Chapter 3". */
    heading: string
    scenes: {
      sceneId: string
      /** "Chapter 3, Scene 2". */
      label: string
      source: GuidedBookSource
      approvalId: string
      fileHash: string
      /** Of the approved text, or of the file for 'unreadable'. */
      words: number
      /** The scene file has unsaved Editor edits (a journal that differs from the file). The book never uses them;
       * the export dialog says so (12.7). Missing from an older computer = false. */
      journal?: boolean
    }[]
  }[]
  words: number
  chars: number
  /** Why the book cannot be exported now ("Chapter 2, Scene 3 is not approved."); empty when it can. */
  problems: string[]
}

/** What the screen showed when the author pressed Export: every scene's approval id and file hash. */
export type GuidedBookShown = Record<string, { approvalId: string; fileHash: string }>

export interface GuidedBookRequest {
  folder: string
  /** For scenes that are 'changed' or 'unreadable': which text goes into the book. */
  changed: 'approved' | 'file'
  shown: GuidedBookShown
  /** The dialog's author name (null = none) and language tag, checked like the setup keys and saved first (12.7). */
  author: string | null
  language: string
  /** The story's rev the dialog read the two fields from, for that save. */
  rev: number
}

export type GuidedBookTarget = { kind: 'folder'; path: string } | { kind: 'project' }

export type GuidedExportBookRequest = GuidedBookRequest & { formats: GuidedBookFormat[]; to: GuidedBookTarget }
export type GuidedBookTextRequest = GuidedBookRequest & { format: 'markdown' | 'text' }

/** Every book result carries `saved`: the story with its new rev when this call saved the author / language (12.7),
 * else null. Set even when the book step failed after the save. */
export interface GuidedBookSaved {
  saved: GuidedStory | null
}

export type GuidedBookResult = GuidedBookSaved &
  (
    | { ok: true; files: string[]; warnings: string[] } // file names only, never a full path
    | { ok: false; reason: 'stale'; message: string; preview: GuidedBookPreview }
    | { ok: false; reason: 'notReady'; message: string; preview: GuidedBookPreview }
    /** The author / language save failed: story = the guided story now when its rev was stale, null when a value was
     * refused (message = the setup sentence). Nothing was exported. */
    | { ok: false; reason: 'settings'; message: string; story: GuidedStory | null }
    | { ok: false; reason: 'error'; error: string }
  )

export type GuidedBookTextResult = GuidedBookSaved &
  (
    | { ok: true; text: string; name: string; chars: number; warnings: string[] }
    | { ok: false; reason: 'stale' | 'notReady'; message: string; preview: GuidedBookPreview }
    | { ok: false; reason: 'settings'; message: string; story: GuidedStory | null }
    | { ok: false; reason: 'tooLong'; message: string; chars: number }
    | { ok: false; reason: 'error'; error: string }
  )

/** 12.3: a phone may export only into the project's Exports folder. */
export const GUIDED_PHONE_EXPORT_FOLDER_MESSAGE = 'Choose a folder on the computer.'

/**
 * S3: the result of every changing scene call (11.3). S4: a refused result may carry `warnings` too (the old record's
 * settle before Reopen, Update continuity or Approve after Reopen ran, e.g. a recording that became failed).
 */
export type GuidedSceneResult =
  | { ok: true; view: GuidedSceneView; job: GuidedSceneJob | null; warnings: string[] }
  | { ok: false; reason: 'stale'; message: string; view: GuidedSceneView; warnings?: string[] }
  /** The gate, another job on this scene, or the project is busy; nothing of the call was stored. S4: an old record's
   * settle that refused (12.4) may have written its own earlier steps (an intent settled, an op closed, items
   * reconciled), never anything of the new approval. */
  | { ok: false; reason: 'busy'; message: string; warnings?: string[] }
  | { ok: false; reason: 'gone'; message: string; warnings?: string[] }
  | { ok: false; reason: 'damaged'; message: string; warnings?: string[] }
  | {
      ok: false
      reason: 'conflict'
      cause: GuidedSceneConflictCause
      message: string
      view: GuidedSceneView
      /** cause 'file': the scene file now. */
      disk?: { hash: string; words: number; text: string }
      /** Approve: "Use this version" (force) is possible (cause 'file' only). */
      canForce: boolean
      warnings?: string[]
    }
  | { ok: false; reason: 'error'; error: string; warnings?: string[] }

/** S3 event `guided:sceneChanged`; summary null = the scene's guided folder is gone. */
export interface GuidedSceneChange {
  folder: string
  sceneId: string
  summary: GuidedSceneSummary | null
}

export interface GuidedIpcEvents {
  'guided:job': GuidedJob
  'guided:changed': GuidedChange
  /** S2. */
  'guided:planJob': GuidedPlanJob
  /** S2. */
  'guided:planChanged': GuidedPlanChange
  /** S3. */
  'guided:sceneJob': GuidedSceneJob
  /** S3. */
  'guided:sceneChanged': GuidedSceneChange
}

/** S3: the scene-loop channels (11.3). */
export const GUIDED_SCENE_CHANNELS = [
  'guided:scenes',
  'guided:scene',
  'guided:versionText',
  'guided:sceneJob',
  'guided:sceneJobs',
  'guided:writeScene',
  'guided:savePlan',
  'guided:saveVersion',
  'guided:selectVersion',
  'guided:decideChange',
  'guided:importFile',
  'guided:backToPlan',
  'guided:approve',
  'guided:stopContinuity',
  'guided:undoItem',
  'guided:editItem',
  'guided:replyText',
  // S4 (12.3)
  'guided:reopen',
  'guided:cancelReopen',
  'guided:updateContinuity',
  'guided:supersededRecord',
  'guided:book',
  'guided:exportBook',
  'guided:bookText'
] as const satisfies readonly (keyof GuidedIpcInvoke)[]

/** S3 channels whose first argument is the project folder (the phone registry's folder-first set); S4 adds two. */
export const GUIDED_SCENE_FOLDER_FIRST = [
  'guided:scenes',
  'guided:scene',
  'guided:versionText',
  'guided:sceneJobs',
  'guided:replyText',
  'guided:supersededRecord',
  'guided:book'
] as const satisfies readonly (typeof GUIDED_SCENE_CHANNELS)[number][]

/** S3 channels whose first argument is a request object with a `folder` (the registry's FOLDER_IN_REQUEST). */
export const GUIDED_SCENE_FOLDER_IN_REQUEST = GUIDED_SCENE_CHANNELS.filter(
  (c) => !(GUIDED_SCENE_FOLDER_FIRST as readonly string[]).includes(c)
) as readonly Exclude<(typeof GUIDED_SCENE_CHANNELS)[number], (typeof GUIDED_SCENE_FOLDER_FIRST)[number]>[]

/** The channels a phone may call (all of them; the folder is checked against the projects the phone opened). */
export const PHONE_GUIDED_CHANNELS = [
  'guided:get',
  'guided:start',
  'guided:setSetup',
  'guided:saveDoc',
  'guided:assist',
  'guided:jobs',
  'guided:abort',
  'guided:dismiss',
  'guided:planJob',
  'guided:planJobs',
  'guided:applyProposal',
  'guided:dropProposal',
  'guided:clearCheck',
  // 0.58.0 (13): a request object with a `folder` (the registry's FOLDER_IN_REQUEST).
  'guided:setChapterScenes',
  // 0.59.0 (14): the same.
  'guided:saveActGuide',
  ...GUIDED_SCENE_CHANNELS
] as const satisfies readonly (keyof GuidedIpcInvoke)[]

export const GUIDED_PHONE_UPDATE_MESSAGE = 'Update RulZ LLM Suite on the computer to use guided writing from the phone.'

/** An older PC answers a channel it does not know with "That is not available from the phone." / "... yet." */
export function isGuidedRefusal(message: string): boolean {
  // S4: an older PC refuses a setup key it does not know ("... is not a guided story setting.").
  return /That is not available (from the phone|yet)\./i.test(message) || /is not a guided story setting\./i.test(message)
}

// ---------------------------------------------------------------------------------------------
// Checklist (which entry belongs to which wizard)
// ---------------------------------------------------------------------------------------------

export type GuidedItemId =
  | 'overview'
  | 'style'
  | 'characters'
  | 'places'
  | 'world'
  /** 0.59.0 (14): optional, after World and rules; done with at least one rule. */
  | 'canonRules'
  | 'groups'
  | 'items'
  /** 0.59.0 (14): optional, before Chapter guide; done with an accepted act guide. */
  | 'actGuide'
  | 'chapterGuide'
  | 'write'

/** S2: 'ready' is the Write item once readiness().ready. 'later' is no longer produced (kept for older screens). */
export type GuidedItemStatus = 'done' | 'missing' | 'optional' | 'later' | 'ready'

export interface GuidedChecklistItem {
  id: GuidedItemId
  label: string
  /** The wizard the item opens; null for Chapter guide and Write. */
  template: GuidedTemplateId | null
  status: GuidedItemStatus
  /** done / optional / missing: entries (or 1 or 0 for overview and style); Chapter guide: non-blank chapters. */
  count: number
  /** Bible entry ids listed under the item (empty for style, overview has its id, Chapter guide and Write none). */
  entryIds: string[]
}

export interface GuidedChecklist {
  items: GuidedChecklistItem[]
  /** Lore and other entries without a `template:` key (open them in a chosen wizard). */
  otherEntries: string[]
}

function fallbackTemplate(kind: BibleKind): GuidedTemplateId | null {
  return kind === 'character' ? 'character' : kind === 'place' ? 'place' : null
}

/** The bible sorted into the wizards' lists, as the checklist shows them. */
export interface GuidedEntryLists {
  /** The entry `story-overview`, found by id; null when there is none. */
  overview: BibleEntry | null
  lists: Record<'character' | 'place' | 'world' | 'group' | 'item', string[]>
  /** Lore and other entries without a `template:` key. */
  otherEntries: string[]
}

/**
 * Sorts the bible into the wizards' lists. An entry belongs to a wizard by its `template:` key (`docs`); an entry
 * without the key is listed under Characters (kind character) or Places (kind place); lore and other entries without
 * the key, and entries whose key names no bible wizard, are `otherEntries`. The overview is found by id.
 */
export function guidedEntryLists(state: Pick<NovelProjectState, 'bible'>, docs: GuidedDocRef[]): GuidedEntryLists {
  const keyOf = new Map<string, GuidedTemplateId>()
  for (const d of docs) keyOf.set(d.entryId, d.template)
  const lists: GuidedEntryLists['lists'] = { character: [], place: [], world: [], group: [], item: [] }
  const otherEntries: string[] = []
  let overview: BibleEntry | null = null
  for (const entry of state.bible) {
    if (entry.id === GUIDED_OVERVIEW_ID) {
      overview = entry
      continue
    }
    const key = keyOf.get(entry.id) ?? null
    const template = key ?? fallbackTemplate(entry.kind)
    if (template && template !== 'overview' && template !== 'style') lists[template].push(entry.id)
    else otherEntries.push(entry.id)
  }
  return { overview, lists, otherEntries }
}

/**
 * The "At least one chapter" rule of Ready to write (10.5): some chapter is not blank, and the first chapter is not
 * blank.
 */
export function hasFirstChapter(state: Pick<NovelProjectState, 'outline' | 'words'>): boolean {
  const chapters = state.outline.chapters
  return chapters.length > 0 && !isBlankChapter(chapters[0], state.words)
}

/**
 * The checklist for a project (sections 8 and 10.5). The overview is done when it has text, the style when style.md
 * has text, a list when it has an entry (World, Groups and Important items are optional).
 * Chapter guide: done when the first chapter is not blank and, with planning 'full', every non-blank chapter is
 * planned or written; otherwise missing. `count` is the number of non-blank chapters.
 * Write: 'ready' when guidedPlan.ts readiness() is ready, otherwise missing (always missing without a story).
 * Without a story the planning style reads as DEFAULT_GUIDED_SETUP's ('chapters'). `plan` feeds readiness() and the
 * Act guide item.
 * 0.59.0 (14): "Canon rules" (after World and rules; done with a rule, `count` = rules) and "Act guide" (before Chapter
 * guide; done with an accepted guide, `count` = acts), both optional, template null. `actsCanon` false (a phone whose
 * computer does not send GuidedGetResult.actsCanon) leaves both out.
 */
export function guidedChecklist(
  state: Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'>,
  docs: GuidedDocRef[],
  story?: GuidedStory | null,
  plan?: GuidedPlanFile | null,
  actsCanon = true
): GuidedChecklist {
  const { overview, lists, otherEntries } = guidedEntryLists(state, docs)
  const overviewDone = overview !== null && overview.body.trim() !== ''
  const styleDone = state.style.text.trim() !== ''
  const list = (
    id: GuidedItemId,
    label: string,
    template: GuidedTemplateId,
    entryIds: string[],
    ifEmpty: GuidedItemStatus
  ): GuidedChecklistItem => ({
    id,
    label,
    template,
    status: entryIds.length > 0 ? 'done' : ifEmpty,
    count: entryIds.length,
    entryIds
  })
  const planning = story?.setup.planning ?? DEFAULT_GUIDED_SETUP.planning
  const nonBlank = state.outline.chapters.filter((c) => !isBlankChapter(c, state.words))
  const guideDone =
    hasFirstChapter(state) &&
    (planning !== 'full' ||
      nonBlank.every((c) => {
        const s = chapterPlanState(c, state.words)
        return s === 'planned' || s === 'written'
      }))
  const ready = story ? readiness({ state, docs, story, plan: plan ?? null }).ready : false
  const rules = canonRulesOf(story?.setup)
  const acts = plan ? (actGuideOf(plan)?.list.length ?? 0) : 0
  const canonItem: GuidedChecklistItem = {
    id: 'canonRules',
    label: 'Canon rules',
    template: null,
    status: rules.length > 0 ? 'done' : 'optional',
    count: rules.length,
    entryIds: []
  }
  const actItem: GuidedChecklistItem = { id: 'actGuide', label: 'Act guide', template: null, status: acts > 0 ? 'done' : 'optional', count: acts, entryIds: [] }
  return {
    items: [
      {
        id: 'overview',
        label: 'Story overview',
        template: 'overview',
        status: overviewDone ? 'done' : 'missing',
        count: overviewDone ? 1 : 0,
        entryIds: overview ? [overview.id] : []
      },
      {
        id: 'style',
        label: 'Writing style',
        template: 'style',
        status: styleDone ? 'done' : 'missing',
        count: styleDone ? 1 : 0,
        entryIds: []
      },
      list('characters', 'Characters', 'character', lists.character, 'missing'),
      list('places', 'Places', 'place', lists.place, 'missing'),
      list('world', 'World and rules', 'world', lists.world, 'optional'),
      ...(actsCanon ? [canonItem] : []),
      list('groups', 'Groups', 'group', lists.group, 'optional'),
      list('items', 'Important items', 'item', lists.item, 'optional'),
      ...(actsCanon ? [actItem] : []),
      {
        id: 'chapterGuide',
        label: 'Chapter guide',
        template: null,
        status: guideDone ? 'done' : 'missing',
        count: nonBlank.length,
        entryIds: []
      },
      { id: 'write', label: 'Write', template: null, status: ready ? 'ready' : 'missing', count: 0, entryIds: [] }
    ],
    otherEntries
  }
}
