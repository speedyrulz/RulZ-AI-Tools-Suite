// Guided writing S2: the pure logic of the chapter guide and Ready to write (story size, chapter state, plan.json,
// Accept ops, pruning, readiness). Design: docs/guided-writing-design.md, section 10.
// Shared with Writer for Android (sync-shared), so it imports only novel.ts (types), novelOutline.ts, guided.ts and
// guidedTemplates.ts. guided.ts imports this file too (its checklist needs readiness()): values of guided.ts are used
// here only inside functions, never at module top level.
import type { NovelChapter, NovelOutline, NovelProjectState, NovelScene, OutlineExpect, OutlineOp, SceneField } from './novel'
import { findChapter, findScene, isBlankChapter, isBlankScene, OutlineConflictError } from './novelOutline'
import {
  GUIDED_ACT_LIMITS,
  GUIDED_ACT_OVERFULL_MESSAGE,
  GUIDED_ACT_UNMATCHED_MESSAGE,
  GUIDED_ACTS_FULL_MESSAGE,
  GUIDED_OVERVIEW_ID,
  GUIDED_PLAN_FORMAT,
  GUIDED_PLAN_LIMITS,
  GUIDED_SCENE_RANGE_MESSAGE,
  GUIDED_SIZE_LIMITS,
  guidedActSumMessage,
  guidedEntryLists,
  hasFirstChapter,
  isSceneRange,
  sceneRangeOf,
  type GuidedAct,
  type GuidedActGuide,
  type GuidedActProposal,
  type GuidedApplyRequest,
  type GuidedChaptersProposal,
  type GuidedChapterText,
  type GuidedDocRef,
  type GuidedLength,
  type GuidedOpenTarget,
  type GuidedPlanFile,
  type GuidedProposal,
  type GuidedProposedAct,
  type GuidedRedoProposal,
  type GuidedReplaceBasis,
  type GuidedSceneRange,
  type GuidedScenesProposal,
  type GuidedSetup,
  type GuidedSizeKey,
  type GuidedStoryCheck,
  type GuidedStory
} from './guided'
import { bodyToForm, cleanValue } from './guidedTemplates'

// ---------------------------------------------------------------------------------------------
// Story size (10.3)
// ---------------------------------------------------------------------------------------------

export interface GuidedStorySize {
  chapters: number
  /** The story's scenes per chapter as one number: the min of `sceneRange` (what callers before 0.58.0 use). */
  scenesPerChapter: number
  wordsPerScene: number
  /** 0.58.0 (13): the story's default scene range per chapter; min = max for an exact count (every length preset). */
  sceneRange: GuidedSceneRange
}

const LENGTH_DEFAULTS: Record<GuidedLength, Omit<GuidedStorySize, 'sceneRange'>> = {
  short: { chapters: 3, scenesPerChapter: 2, wordsPerScene: 1800 },
  novella: { chapters: 8, scenesPerChapter: 3, wordsPerScene: 2250 },
  novel: { chapters: 20, scenesPerChapter: 2, wordsPerScene: 3750 }
}

/**
 * The numbers per story length. An unknown length reads as 'novel' (DEFAULT_GUIDED_SETUP's). The presets' scene ranges
 * are exact (short 2-2, novella 3-3, novel 2-2), so a project that follows its length plans as before 0.58.0.
 */
export function lengthDefaults(length: GuidedLength): GuidedStorySize {
  const d = LENGTH_DEFAULTS[length] ?? LENGTH_DEFAULTS.novel
  return { ...d, sceneRange: { min: d.scenesPerChapter, max: d.scenesPerChapter } }
}

/**
 * The scene range the author set for the story, or null when it follows the length's default (13): a valid stored
 * `sceneRange` (min < max) wins; else a valid `scenesPerChapter` n is n-n; else null. Wrong values read as absent.
 */
export function storedSceneRange(setup: Partial<Pick<GuidedSetup, 'scenesPerChapter' | 'sceneRange'>>): GuidedSceneRange | null {
  if (isSceneRange(setup.sceneRange, true)) return sceneRangeOf(setup.sceneRange)
  const n = setup.scenesPerChapter
  return isSceneRange({ min: n, max: n }) ? { min: n as number, max: n as number } : null
}

/**
 * Each number from the setup, or the length's default when it is null, missing or not a whole number in range.
 * 0.58.0: `sceneRange` is storedSceneRange(setup) or the length's exact default, and `scenesPerChapter` is its min.
 */
export function storySize(setup: Pick<GuidedSetup, 'length'> & Partial<Pick<GuidedSetup, GuidedSizeKey | 'sceneRange'>>): GuidedStorySize {
  const d = lengthDefaults(setup.length)
  const pick = (key: GuidedSizeKey): number => {
    const v = setup[key]
    const [min, max] = GUIDED_SIZE_LIMITS[key]
    return typeof v === 'number' && Number.isInteger(v) && v >= min && v <= max ? v : d[key]
  }
  const sceneRange = storedSceneRange(setup) ?? d.sceneRange
  return { chapters: pick('chapters'), scenesPerChapter: sceneRange.min, wordsPerScene: pick('wordsPerScene'), sceneRange }
}

// ---------------------------------------------------------------------------------------------
// 0.58.0: scene ranges per chapter (13), for the screens of the desktop and the phone
// ---------------------------------------------------------------------------------------------

/** A chapter's own scene range from plan.json (`chapterScenes`), or null when it has none (or a wrong one). */
export function chapterOwnRange(plan: Pick<GuidedPlanFile, 'chapterScenes'> | null | undefined, chapterId: string): GuidedSceneRange | null {
  const r = plan?.chapterScenes && Object.prototype.hasOwnProperty.call(plan.chapterScenes, chapterId) ? plan.chapterScenes[chapterId] : undefined
  return isSceneRange(r) ? sceneRangeOf(r) : null
}

/**
 * The range a chapter's scenes are planned with when the request names none: its own (plan.json chapterScenes), else
 * the story's (storySize(setup).sceneRange). `own` = the chapter has its own; false = it uses the story's default.
 */
export function chapterSceneRange(
  plan: Pick<GuidedPlanFile, 'chapterScenes'> | null | undefined,
  setup: Pick<GuidedSetup, 'length'> & Partial<Pick<GuidedSetup, GuidedSizeKey | 'sceneRange'>>,
  chapterId: string
): { range: GuidedSceneRange; own: boolean } {
  const own = chapterOwnRange(plan, chapterId)
  return own ? { range: own, own: true } : { range: storySize(setup).sceneRange, own: false }
}

/** "3-6", or "4" for an exact count. */
export function sceneRangeText(range: GuidedSceneRange): string {
  return range.min === range.max ? String(range.min) : `${range.min}-${range.max}`
}

/** The chapter guide's label: "Scenes 3-6", or "Scenes 4" for an exact count. */
export function sceneRangeLabel(range: GuidedSceneRange): string {
  return `Scenes ${sceneRangeText(range)}`
}

/**
 * Reads a From / To pair of number fields (story size, a chapter's range, the Plan scenes dialog): both empty = null
 * (the default: the length's for the story, the story's for a chapter); one filled = that exact count; both filled =
 * that range. A field that is not a whole number 1-12, or From above To, gives GUIDED_SCENE_RANGE_MESSAGE. Never
 * clamped. The result is what to send (setup patch `sceneRange`, guided:setChapterScenes `range`).
 */
export function sceneRangeFromFields(from: string, to: string): { range: GuidedSceneRange | null } | { problem: string } {
  const read = (t: string): number | null | undefined => {
    const s = t.trim()
    if (s === '') return null
    return /^\d+$/.test(s) ? Number(s) : undefined
  }
  const a = read(from)
  const b = read(to)
  if (a === undefined || b === undefined) return { problem: GUIDED_SCENE_RANGE_MESSAGE }
  if (a === null && b === null) return { range: null }
  const range = { min: a ?? (b as number), max: b ?? (a as number) }
  return isSceneRange(range) ? { range } : { problem: GUIDED_SCENE_RANGE_MESSAGE }
}

// ---------------------------------------------------------------------------------------------
// Chapter state (10.4)
// ---------------------------------------------------------------------------------------------

export type GuidedChapterState = 'written' | 'blank' | 'planned' | 'unplanned'

function sceneWords(scene: Pick<NovelScene, 'file'>, words: Record<string, number>): number {
  return words[`manuscript/${scene.file}`] ?? 0
}

/**
 * The chapter's title, act and synopsis as one string, stored in plan.json (GuidedScenesProposal.basis.chapterKey):
 * JSON.stringify([title, act, summary]). Deterministic; compare keys only with each other.
 */
export function chapterKey(chapter: Pick<NovelChapter, 'title' | 'act' | 'summary'>): string {
  return JSON.stringify([chapter.title, chapter.act, chapter.summary])
}

/**
 * The first matching row wins: written (a scene has words), blank (a placeholder, novelOutline.ts isBlankChapter),
 * planned (every scene has beats and none is blank), unplanned. `words` is NovelProjectState.words.
 * S3 (guided-writing-design.md 11.1): a scene in `drafted` (its guided folder holds a version or an approval) counts as
 * written too, so the chapter is locked. Submitted answers alone never lock a chapter.
 */
export function chapterPlanState(chapter: NovelChapter, words: Record<string, number>, drafted?: ReadonlySet<string>): GuidedChapterState {
  if (chapter.scenes.some((s) => sceneWords(s, words) > 0 || drafted?.has(s.id) === true)) return 'written'
  if (isBlankChapter(chapter, words)) return 'blank'
  if (chapter.scenes.length > 0 && chapter.scenes.every((s) => s.beats.trim() !== '' && !isBlankScene(s, sceneWords(s, words)))) {
    return 'planned'
  }
  return 'unplanned'
}

/** A scene list waits for approval for this chapter ("List waiting"); it never changes the chapter's state. */
export function hasPendingScenes(plan: GuidedPlanFile | null | undefined, chapterId: string): boolean {
  return !!plan && plan.scenes.some((p) => p.chapterId === chapterId)
}

// ---------------------------------------------------------------------------------------------
// plan.json: ids, read, write (10.1)
// ---------------------------------------------------------------------------------------------

const ID_ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'
const PROPOSAL_ID = /^g-[0-9a-z]{12}$/

/** A random proposal (or Story check) id such as "g-k3f9x2a8b1c0". */
export function newProposalId(): string {
  const bytes = new Uint8Array(12)
  globalThis.crypto.getRandomValues(bytes)
  let out = ''
  for (const b of bytes) out += ID_ALPHABET[b % ID_ALPHABET.length]
  return `g-${out}`
}

export function isProposalId(value: unknown): value is string {
  return typeof value === 'string' && PROPOSAL_ID.test(value)
}

export function emptyPlan(): GuidedPlanFile {
  return { format: GUIDED_PLAN_FORMAT, rev: 0, chapters: null, redo: [], scenes: [], check: null }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : []
}

function looksLike(value: unknown, kind: string): value is Record<string, unknown> {
  return isRecord(value) && value.kind === kind && typeof value.id === 'string'
}

/**
 * Reads plan.json. A file that does not parse, is not an object, or has a missing, bad or newer format or a bad rev
 * is `damaged` (never reset or written). Proposals that do not look like one (wrong kind, no id, no chapter id) are
 * left out; unknown top-level keys are kept. A missing file is the caller's: use emptyPlan().
 */
export function parsePlanFile(text: string): { plan: GuidedPlanFile } | { damaged: string } {
  let json: unknown
  try {
    json = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    return { damaged: 'The plan file is not valid JSON.' }
  }
  if (!isRecord(json)) return { damaged: 'The plan file is not a JSON object.' }
  const format = json.format
  if (typeof format !== 'number' || !Number.isInteger(format) || format < 1) {
    return { damaged: 'The plan file has no valid "format".' }
  }
  if (format > GUIDED_PLAN_FORMAT) return { damaged: 'The plan file was made by a newer version of RulZ LLM Suite.' }
  const rev = json.rev
  if (typeof rev !== 'number' || !Number.isInteger(rev) || rev < 0) return { damaged: 'The plan file has no valid "rev".' }
  const chapters =
    looksLike(json.chapters, 'chapters') && Array.isArray(json.chapters.chapters)
      ? (json.chapters as unknown as GuidedChaptersProposal)
      : null
  const redo = (Array.isArray(json.redo) ? json.redo : []).filter(
    (p): p is GuidedRedoProposal => looksLike(p, 'redo') && typeof p.chapterId === 'string' && isRecord(p.chapter)
  )
  const scenes = (Array.isArray(json.scenes) ? json.scenes : [])
    .filter((p): p is Record<string, unknown> => looksLike(p, 'scenes') && typeof p.chapterId === 'string' && Array.isArray(p.scenes))
    .map(
      ({ range, ...p }) =>
        ({
          ...p,
          replace: strings(p.replace),
          ...(Array.isArray(p.replaceBasis)
            ? {
                replaceBasis: p.replaceBasis.filter(
                  (r): r is GuidedReplaceBasis =>
                    isRecord(r) && typeof r.id === 'string' && typeof r.title === 'string' && typeof r.beats === 'string'
                )
              }
            : {}),
          usedPending: strings(p.usedPending),
          staleBasis: typeof p.staleBasis === 'string' ? p.staleBasis : null,
          // 0.58.0 (13): a wrong range is left out (Try again then falls back to the list's length).
          ...(isSceneRange(range) ? { range: sceneRangeOf(range) } : {})
        }) as unknown as GuidedScenesProposal
    )
  const check = isRecord(json.check) && typeof json.check.id === 'string' && Array.isArray(json.check.findings) ? (json.check as unknown as GuidedStoryCheck) : null
  const { chapterScenes: rawRanges, ...others } = json
  const chapterScenes = cleanChapterScenes(rawRanges)
  return { plan: { ...others, format, rev, chapters, redo, scenes, check, ...(chapterScenes ? { chapterScenes } : {}) } }
}

/**
 * 0.58.0 (13): plan.json `chapterScenes` read: only entries whose value is a range (min <= max, 1-12) are kept;
 * undefined when the key is missing, not an object or has no valid entry (the key is then left out of the plan).
 */
function cleanChapterScenes(raw: unknown): Record<string, GuidedSceneRange> | undefined {
  if (!isRecord(raw)) return undefined
  const out: Record<string, GuidedSceneRange> = {}
  for (const [id, r] of Object.entries(raw)) if (id !== '' && isSceneRange(r)) out[id] = sceneRangeOf(r)
  return Object.keys(out).length > 0 ? out : undefined
}

/** The file text: format, rev, chapters, redo, scenes, check first, then the other keys in their order. LF, trailing newline. */
export function serializePlanFile(plan: GuidedPlanFile): string {
  const { format, rev, chapters, redo, scenes, check, ...rest } = plan
  return JSON.stringify({ format, rev, chapters, redo, scenes, check, ...rest }, null, 2) + '\n'
}

// ---------------------------------------------------------------------------------------------
// Applied, removed, pruned (10.1, 10.2 step 6)
// ---------------------------------------------------------------------------------------------

function sameChapterText(chapter: NovelChapter, text: GuidedChapterText): boolean {
  return chapter.title.trim() === text.title.trim() && chapter.act === text.act && chapter.summary === text.summary
}

/**
 * Whether the outline already holds this proposal (or, with `request`, that edited Accept): chapters and scene
 * lists when any of their keys is in the outline (one Accept's adds land in one write); a redo when the chapter's
 * title, act and synopsis equal its text. A redo for a chapter that is gone is not applied.
 */
export function isApplied(proposal: GuidedProposal, outline: NovelOutline, request?: GuidedApplyRequest): boolean {
  if (proposal.kind === 'chapters') {
    const items = request?.kind === 'chapters' ? request.chapters : proposal.chapters
    return items.some((c) => findChapter(outline, c.key) !== null)
  }
  if (proposal.kind === 'scenes') {
    const items = request?.kind === 'scenes' ? request.scenes : proposal.scenes
    return items.some((s) => findScene(outline, s.key) !== null)
  }
  const found = findChapter(outline, proposal.chapterId)
  if (!found) return false
  return sameChapterText(found.chapter, request?.kind === 'redo' ? request.chapter : proposal.chapter)
}

/**
 * A scene list whose outline write landed but whose replaced scenes are not all gone yet (a crash between step 4 and
 * the end of step 5): still pending, so Accept can finish it.
 */
export function replaceUnfinished(proposal: GuidedScenesProposal, outline: NovelOutline): boolean {
  return proposal.replace.some((id) => findScene(outline, id) !== null)
}

/** Every outline field of a scene, as stored in replaceBasis (all but the file name). */
export const REPLACE_BASIS_FIELDS: readonly SceneField[] = ['title', 'beats', 'summary', 'summaryOf', 'status', 'pov', 'present', 'sticky', 'targetWords']

/** A replaced scene's planning-time basis (a deep copy of its outline fields). */
export function replaceBasisOf(scene: NovelScene): GuidedReplaceBasis {
  const out: Record<string, unknown> = { id: scene.id }
  for (const f of REPLACE_BASIS_FIELDS) out[f] = structuredClone(scene[f])
  return out as GuidedReplaceBasis
}

/** The expectations that a scene still has its basis: every field the entry holds. */
export function replaceBasisExpect(basis: GuidedReplaceBasis): OutlineExpect[] {
  const b = basis as unknown as Record<string, unknown>
  return REPLACE_BASIS_FIELDS.filter((f) => f in b).map((f) => ({ scene: basis.id, field: f, value: b[f] }))
}

/** The staleBasis sentence for a list planned on a scene list that was not kept. */
function staleSentence(outline: NovelOutline, chapterId: string): string {
  const index = outline.chapters.findIndex((c) => c.id === chapterId)
  return index >= 0 ? `Chapter ${index + 1}'s scene list it was planned on was not kept.` : 'A scene list it was planned on was not kept.'
}

/**
 * Removes proposals from a copy of the plan, as main does after Accept (how 'accepted') or on Reject or a new plan
 * that replaces a pending one (how 'rejected'): every later scene list loses the removed ids from `usedPending`, and
 * on 'rejected' also gets `staleBasis`. Redo proposals for chapters no longer in the outline are removed too. The
 * rev is not changed (the writer raises it). Unknown ids are ignored.
 */
export function removeProposals(
  plan: GuidedPlanFile,
  removals: { id: string; how: 'accepted' | 'rejected' }[],
  outline: NovelOutline
): GuidedPlanFile {
  const how = new Map(removals.map((r) => [r.id, r.how]))
  const removedScenes = plan.scenes.filter((p) => how.has(p.id))
  const out: GuidedPlanFile = {
    ...plan,
    chapters: plan.chapters && how.has(plan.chapters.id) ? null : plan.chapters,
    redo: plan.redo.filter((p) => !how.has(p.id) && findChapter(outline, p.chapterId) !== null),
    scenes: plan.scenes
      .filter((p) => !how.has(p.id))
      .map((p) => {
        const used = p.usedPending.filter((id) => how.has(id))
        if (used.length === 0) return p
        const rejected = used.filter((id) => how.get(id) === 'rejected')
        const first = rejected.length > 0 ? removedScenes.find((r) => r.id === rejected[0]) : undefined
        return {
          ...p,
          usedPending: p.usedPending.filter((id) => !how.has(id)),
          staleBasis: first ? staleSentence(outline, first.chapterId) : p.staleBasis
        }
      })
  }
  return out
}

/**
 * Leaves out proposals that are already applied (as if accepted) and proposals for chapters that no longer exist (as
 * if rejected: the lists planned on them get `staleBasis`). A scene list counts as applied only once its `replace`
 * scenes are gone too (replaceUnfinished). Returns the same object when nothing is left out.
 * 0.58.0 (13): also leaves out the `chapterScenes` entries of chapters no longer in the outline (the key itself when
 * none is left); the store writes that with the next plan change.
 */
export function prunePlan(plan: GuidedPlanFile, outline: NovelOutline): GuidedPlanFile {
  const removals: { id: string; how: 'accepted' | 'rejected' }[] = []
  if (plan.chapters && isApplied(plan.chapters, outline)) removals.push({ id: plan.chapters.id, how: 'accepted' })
  for (const p of plan.redo) {
    if (!findChapter(outline, p.chapterId)) removals.push({ id: p.id, how: 'rejected' })
    else if (isApplied(p, outline)) removals.push({ id: p.id, how: 'accepted' })
  }
  for (const p of plan.scenes) {
    if (!findChapter(outline, p.chapterId)) removals.push({ id: p.id, how: 'rejected' })
    // Applied but with replaced scenes still in the outline: kept, so Accept can finish moving them to the trash.
    else if (isApplied(p, outline) && !replaceUnfinished(p, outline)) removals.push({ id: p.id, how: 'accepted' })
  }
  const pruned = removals.length === 0 ? plan : removeProposals(plan, removals, outline)
  const ranges = pruned.chapterScenes
  if (!ranges) return pruned
  const gone = Object.keys(ranges).filter((id) => !findChapter(outline, id))
  if (gone.length === 0) return pruned
  const kept: Record<string, GuidedSceneRange> = {}
  for (const [id, r] of Object.entries(ranges)) if (!gone.includes(id)) kept[id] = r
  const { chapterScenes: _old, ...rest } = pruned
  void _old
  return Object.keys(kept).length > 0 ? { ...rest, chapterScenes: kept } : (rest as GuidedPlanFile)
}

// ---------------------------------------------------------------------------------------------
// Accept: the outline ops (10.2, "What each Accept sends")
// ---------------------------------------------------------------------------------------------

export interface PlanApplyInput {
  /** The outline and word counts as main read them just before the patch. */
  outline: NovelOutline
  words: Record<string, number>
  /** The stored proposal the request names (same id and kind). */
  proposal: GuidedProposal
  /** The edited Accept. Scene pov/present must already be resolved against the bible (main, step 2). */
  request: GuidedApplyRequest
  /** storySize(setup).wordsPerScene, read at Accept time; every new scene's targetWords. */
  wordsPerScene: number
  /**
   * 0.59.0 (14): the accepted act guide (actGuideOf(plan) read at Accept time). With one, each chapter card is placed
   * by its act (actInsertIndex); without one (or for a card whose label matches no act), at the end as before.
   */
  actGuide?: GuidedActGuide | null
}

export interface PlanApplyOps {
  ops: OutlineOp[]
  /** Send with the ops to novel:outlinePatch. */
  expect: OutlineExpect[]
  /** Scene lists: the scenes main moves to the project trash after the patch (step 5); [] otherwise. */
  replace: string[]
}

/**
 * S3: the refusal of an Accept whose replace (or force) set holds a scene with guided work (11.1). `sceneIndex` is the
 * scene's 0-based place in its chapter.
 */
export function guidedReplaceRefusal(sceneIndex: number): string {
  return `Scene ${sceneIndex + 1} has answered guided questions, so it is not replaced. Delete it in the chapter guide first, or reject the list.`
}

function tooLong(text: string, max: number, what: string): void {
  if (text.length > max) throw new Error(`${what} is longer than ${max.toLocaleString('en-US')} characters.`)
}

function checkKeys(given: string[], allowed: string[], what: string): void {
  const ok = new Set(allowed)
  const seen = new Set<string>()
  for (const k of given) {
    if (!ok.has(k)) throw new Error(`The ${what} "${k}" is not part of this plan.`)
    if (seen.has(k)) throw new Error(`The ${what} "${k}" is listed twice.`)
    seen.add(k)
  }
}

/**
 * The ops and expectations of one Accept. Throws a plain Error for a request that does not fit its proposal (kind,
 * keys not its own or repeated, empty list, over GUIDED_PLAN_LIMITS, a scene list for a chapter with written scenes)
 * and OutlineConflictError when the scene list's chapter is gone.
 *
 * - chapters: per kept card addChapter(key, sceneKey, title, at the end) + setChapter act + summary; then
 *   removeBlankChapter for every chapter blank now. No expect. 0.59.0 (14): with `actGuide`, a card whose label names
 *   an act goes after the last chapter of that act, else before the first chapter of a later act, else at the end.
 * - redo: setChapter title, act, summary of that chapter only; expect the three fields equal `basis`.
 * - scenes: per scene addScene(key, title, at the end, beats) + setScene pov, present, targetWords, status 'beats';
 *   then removeBlankScene for the chapter's blank scenes. Expect the chapter's scene ids = basis.sceneIds and each
 *   replaced scene's outline fields as planned (replaceBasis; as they are in `outline` now when it is missing). With `force`: the scene ids as they are now, and
 *   every unwritten non-blank scene that is not one of the request's own keys is replaced.
 *
 * S3 `started` (guided-writing-design.md 11.1: scenes with a version, a submitted round or an approval): such a scene
 * is never blank (no removeBlankScene / removeBlankChapter for it, so a blank-looking placeholder with answers is
 * kept), and a scene list whose replace set (or force set) holds one is refused with guidedReplaceRefusal().
 * S3 `drafted` (a version or an approval): reaches the chapter lock, so a scene list for a chapter with a drafted scene
 * is refused as written (chapterPlanState's third argument). Optional: an S2 caller passes neither set.
 */
export function planApplyOps(input: PlanApplyInput, started?: ReadonlySet<string>, drafted?: ReadonlySet<string>): PlanApplyOps {
  const { outline, words, proposal, request } = input
  if (request.proposalId !== proposal.id || request.kind !== proposal.kind) throw new Error('The request does not match this proposal.')
  const L = GUIDED_PLAN_LIMITS

  if (proposal.kind === 'chapters' && request.kind === 'chapters') {
    if (request.chapters.length === 0) throw new Error('Keep at least one chapter, or reject the plan.')
    if (request.chapters.length > L.chapters) throw new Error(`A plan can add at most ${L.chapters} chapters.`)
    checkKeys(request.chapters.map((c) => c.key), proposal.chapters.map((c) => c.key), 'chapter')
    const sceneKeyOf = new Map(proposal.chapters.map((c) => [c.key, c.sceneKey]))
    const ops: OutlineOp[] = []
    // 0.59.0 (14): with an act guide, the act index of every chapter as the adds go in (-1: none or a placeholder).
    const guide = input.actGuide ?? null
    const acts = guide ? outline.chapters.map((c) => (countsTowardAct(c, words, started) ? actIndexOf(guide, c.act) : -1)) : null
    for (const c of request.chapters) {
      tooLong(c.title, L.title, 'A chapter title')
      tooLong(c.act, L.title, 'An act label')
      tooLong(c.summary, L.synopsis, 'A chapter synopsis')
      const sceneKey = sceneKeyOf.get(c.key) as string
      let index: number | null = null
      if (acts && guide) {
        index = actInsertIndex(acts, actIndexOf(guide, c.act))
        acts.splice(index ?? acts.length, 0, actIndexOf(guide, c.act))
      }
      ops.push({ op: 'addChapter', chapterId: c.key, sceneId: sceneKey, title: c.title, index })
      ops.push({ op: 'setChapter', chapterId: c.key, field: 'act', value: c.act })
      ops.push({ op: 'setChapter', chapterId: c.key, field: 'summary', value: c.summary })
    }
    for (const c of outline.chapters) if (isBlankChapter(c, words, started)) ops.push({ op: 'removeBlankChapter', chapterId: c.id })
    return { ops, expect: [], replace: [] }
  }

  if (proposal.kind === 'redo' && request.kind === 'redo') {
    const t = request.chapter
    tooLong(t.title, L.title, 'The chapter title')
    tooLong(t.act, L.title, 'The act label')
    tooLong(t.summary, L.synopsis, 'The chapter synopsis')
    const id = proposal.chapterId
    return {
      ops: [
        { op: 'setChapter', chapterId: id, field: 'title', value: t.title },
        { op: 'setChapter', chapterId: id, field: 'act', value: t.act },
        { op: 'setChapter', chapterId: id, field: 'summary', value: t.summary }
      ],
      expect: [
        { chapter: id, field: 'title', value: proposal.basis.title },
        { chapter: id, field: 'act', value: proposal.basis.act },
        { chapter: id, field: 'summary', value: proposal.basis.summary }
      ],
      replace: []
    }
  }

  if (proposal.kind === 'scenes' && request.kind === 'scenes') {
    if (request.scenes.length === 0) throw new Error('Keep at least one scene, or reject the list.')
    if (request.scenes.length > L.scenes) throw new Error(`A chapter's list can have at most ${L.scenes} scenes.`)
    checkKeys(request.scenes.map((s) => s.key), proposal.scenes.map((s) => s.key), 'scene')
    const found = findChapter(outline, proposal.chapterId)
    if (!found) throw new OutlineConflictError('The chapter of this scene list is no longer in the outline.')
    const chapter = found.chapter
    if (chapterPlanState(chapter, words, drafted) === 'written') {
      throw new Error(`Chapter ${found.chapterIndex + 1} already has written scenes; plan the rest in the Editor.`)
    }
    // S3: a scene with guided work is never blank (kept, not removed).
    const blank = chapter.scenes.filter((s) => !started?.has(s.id) && isBlankScene(s, sceneWords(s, words)))
    const blankIds = new Set(blank.map((s) => s.id))
    // With force, the request's own keys never go to the trash: after a retry whose outline write already landed,
    // the scenes this Accept added are in the chapter too.
    const ownKeys = new Set(request.scenes.map((s) => s.key))
    const replace = request.force
      ? chapter.scenes.filter((s) => !blankIds.has(s.id) && !ownKeys.has(s.id) && sceneWords(s, words) === 0).map((s) => s.id)
      : proposal.replace
    if (started) {
      const hit = chapter.scenes.findIndex((s) => started.has(s.id) && replace.includes(s.id))
      if (hit >= 0) throw new Error(guidedReplaceRefusal(hit))
    }
    const expect: OutlineExpect[] = [
      { chapterScenes: chapter.id, sceneIds: request.force ? chapter.scenes.map((s) => s.id) : [...proposal.basis.sceneIds] }
    ]
    // Without force, each replaced scene must still have the outline fields it had when the list was planned
    // (replaceBasis); a proposal stored without it, and force, expect the values the scenes have now.
    const planned = request.force ? undefined : proposal.replaceBasis
    for (const id of replace) {
      const s = chapter.scenes.find((x) => x.id === id)
      if (!s) continue // gone: the chapterScenes expectation refuses the patch
      expect.push(...replaceBasisExpect(planned?.find((r) => r.id === id) ?? replaceBasisOf(s)))
    }
    const ops: OutlineOp[] = []
    for (const s of request.scenes) {
      tooLong(s.title, L.title, 'A scene title')
      tooLong(s.beats, L.beats, 'The beats of a scene')
      ops.push({ op: 'addScene', chapterId: chapter.id, sceneId: s.key, title: s.title, index: null, beats: s.beats })
      ops.push({ op: 'setScene', sceneId: s.key, field: 'pov', value: s.pov })
      ops.push({ op: 'setScene', sceneId: s.key, field: 'present', value: [...s.present] })
      ops.push({ op: 'setScene', sceneId: s.key, field: 'targetWords', value: input.wordsPerScene })
      ops.push({ op: 'setScene', sceneId: s.key, field: 'status', value: 'beats' })
    }
    for (const s of blank) ops.push({ op: 'removeBlankScene', sceneId: s.id })
    return { ops, expect, replace: [...replace] }
  }

  throw new Error('The request does not match this proposal.')
}

// ---------------------------------------------------------------------------------------------
// 0.59.0: the act guide (guided-writing-design.md 14)
// ---------------------------------------------------------------------------------------------

const ACT_ID = /^a-[0-9a-z]{10}$/

/** A random act id such as "a-k3f9x2a8b1". */
export function newActId(): string {
  const bytes = new Uint8Array(10)
  globalThis.crypto.getRandomValues(bytes)
  let out = ''
  for (const b of bytes) out += ID_ALPHABET[b % ID_ALPHABET.length]
  return `a-${out}`
}

export function isActId(value: unknown): value is string {
  return typeof value === 'string' && ACT_ID.test(value)
}

/** An act name or a chapter's act label as they are matched: trimmed and lower-cased. */
export function actKey(name: string): string {
  return name.trim().toLowerCase()
}

/**
 * Why an act guide cannot be stored, as a sentence, or null when it can: split 'model' or 'author'; 1-20 acts; each
 * with a valid unique id ("" too with `newIds`: an act main gives an id), a name of 1-120 characters on one line (unique
 * by actKey) and a summary of 1-4,000 characters (both trimmed; 1-2,000 in 0.59.0); with split 'author' a whole-number count 1-100 (with
 * 'model' the counts are not read). The sum of the counts is not checked here (authorPlanCheck does, when planning).
 */
export function actGuideProblem(raw: unknown, opts: { newIds?: boolean } = {}): string | null {
  const A = GUIDED_ACT_LIMITS
  if (!isRecord(raw)) return 'The act guide is missing.'
  if (raw.split !== 'model' && raw.split !== 'author') return 'Chapters per act must be "model" or "author".'
  if (!Array.isArray(raw.list) || raw.list.length < 1 || raw.list.length > A.acts) return `An act guide has 1 to ${A.acts} acts.`
  const ids = new Set<string>()
  const names = new Set<string>()
  for (const a of raw.list) {
    if (!isRecord(a)) return 'An act is not valid.'
    if (!(isActId(a.id) || (opts.newIds && a.id === ''))) return 'An act id is not valid.'
    if (a.id !== '') {
      if (ids.has(a.id as string)) return 'An act is listed twice.'
      ids.add(a.id as string)
    }
    const name = typeof a.name === 'string' ? a.name.trim() : ''
    if (!name || name.length > A.name || /[\r\n]/.test(name)) return `Every act needs a name of 1 to ${A.name} characters on one line.`
    if (names.has(actKey(name))) return `Two acts have the same name: ${name}.`
    names.add(actKey(name))
    const summary = typeof a.summary === 'string' ? a.summary.trim() : ''
    if (!summary || summary.length > A.summary) return `Say what happens in every act, in 1 to ${A.summary.toLocaleString('en-US')} characters.`
    if (raw.split === 'author') {
      const n = a.chapters
      if (typeof n !== 'number' || !Number.isInteger(n) || n < 1 || n > A.chapters) return `Each act's chapters must be a whole number from 1 to ${A.chapters}.`
    }
  }
  return null
}

/** A clean copy of a guide actGuideProblem accepted: names and summaries trimmed, counts null with split 'model'. */
export function cleanActGuide(guide: GuidedActGuide): GuidedActGuide {
  return {
    split: guide.split,
    list: guide.list.map((a) => ({ id: a.id, name: a.name.trim(), summary: a.summary.trim(), chapters: guide.split === 'author' ? a.chapters : null }))
  }
}

/** The accepted act guide of a plan (clean), or null when there is none or the stored one is not valid. */
export function actGuideOf(plan: Pick<GuidedPlanFile, 'actGuide'> | null | undefined): GuidedActGuide | null {
  const raw = plan?.actGuide
  if (raw === undefined || raw === null) return null
  return actGuideProblem(raw) === null ? cleanActGuide(raw as GuidedActGuide) : null
}

/** Whether two guides (or nulls) are the same, ids included. */
export function sameActGuide(a: GuidedActGuide | null, b: GuidedActGuide | null): boolean {
  return JSON.stringify(a ? cleanActGuide(a) : null) === JSON.stringify(b ? cleanActGuide(b) : null)
}

/**
 * The pending act suggestion of a plan, or null when there is none or it is not valid (a kind 'acts' object with a
 * proposal id, 1-20 acts each with an act id and a name and summary as text, and a basis that is null or a valid guide).
 */
export function actProposalOf(plan: Pick<GuidedPlanFile, 'actProposal'> | null | undefined): GuidedActProposal | null {
  const raw = plan?.actProposal
  if (!isRecord(raw) || raw.kind !== 'acts' || !isProposalId(raw.id)) return null
  if (!Array.isArray(raw.acts) || raw.acts.length < 1 || raw.acts.length > GUIDED_ACT_LIMITS.acts) return null
  const acts: GuidedProposedAct[] = []
  for (const a of raw.acts) {
    if (!isRecord(a) || !isActId(a.id) || typeof a.name !== 'string' || typeof a.summary !== 'string') return null
    acts.push({ id: a.id, name: a.name, summary: a.summary })
  }
  const basisRaw = isRecord(raw.basis) ? raw.basis.acts : undefined
  if (basisRaw !== null && actGuideProblem(basisRaw) !== null) return null
  const text = (v: unknown): string => (typeof v === 'string' ? v : '')
  return {
    kind: 'acts',
    id: raw.id,
    jobId: text(raw.jobId),
    at: text(raw.at),
    modelId: text(raw.modelId),
    note: text(raw.note),
    warnings: strings(raw.warnings),
    basis: { acts: basisRaw === null ? null : cleanActGuide(basisRaw as GuidedActGuide) },
    acts
  }
}

/** The 0-based index of the act a chapter label names (actKey), or -1. */
export function actIndexOf(guide: GuidedActGuide, label: string): number {
  const k = actKey(label)
  return k === '' ? -1 : guide.list.findIndex((a) => actKey(a.name) === k)
}

/**
 * Whether a chapter counts toward its act: every chapter but a placeholder (a default title, no synopsis and only blank
 * scenes, as novelOutline.ts isBlankChapter, whatever its act label). `started` as in isBlankChapter.
 */
export function countsTowardAct(chapter: NovelChapter, words: Record<string, number>, started?: ReadonlySet<string>): boolean {
  return !isBlankChapter({ ...chapter, act: '' }, words, started)
}

/**
 * Where to add a chapter of act `act` (an index into `acts`, the act index of each chapter in outline order, -1 for
 * none): after the last chapter of that act, else before the first chapter of a later act, else at the end (null). An
 * act of -1 goes at the end.
 */
export function actInsertIndex(acts: readonly number[], act: number): number | null {
  if (act < 0) return null
  const last = acts.lastIndexOf(act)
  const at = last >= 0 ? last + 1 : acts.findIndex((x) => x > act)
  return at < 0 || at >= acts.length ? null : at
}

/** One act heading of the chapter guide; `act` null = GUIDED_OTHER_CHAPTERS_LABEL. */
export interface GuidedActGroup {
  act: GuidedAct | null
  /** The act's 0-based place in the guide; null for the other chapters. */
  index: number | null
  /** The chapters under the heading, in outline order (placeholders included). */
  chapterIds: string[]
  /** The chapters that count toward the act (placeholders left out); the "{have} of {count} chapters" number. */
  have: number
}

/**
 * The chapter guide grouped by act (14): one group per act in guide order (empty ones too), each chapter under the
 * act its label names (actKey), in outline order; the chapters whose label names no act in a last group with `act`
 * null (only when there are some). `outOfOrder`: counted chapters do not follow the guide's order (a chapter of an
 * earlier act after one of a later act), GUIDED_ACT_ORDER_WARNING.
 */
export function actGroups(
  guide: GuidedActGuide,
  outline: NovelOutline,
  words: Record<string, number>,
  started?: ReadonlySet<string>
): { groups: GuidedActGroup[]; outOfOrder: boolean } {
  const groups: GuidedActGroup[] = guide.list.map((a, i) => ({ act: a, index: i, chapterIds: [], have: 0 }))
  const other: GuidedActGroup = { act: null, index: null, chapterIds: [], have: 0 }
  let highest = -1
  let outOfOrder = false
  for (const c of outline.chapters) {
    const i = actIndexOf(guide, c.act)
    const counted = countsTowardAct(c, words, started)
    const g = i >= 0 ? groups[i] : other
    g.chapterIds.push(c.id)
    if (counted) g.have++
    if (i >= 0 && counted) {
      if (i < highest) outOfOrder = true
      highest = Math.max(highest, i)
    }
  }
  if (other.chapterIds.length > 0) groups.push(other)
  return { groups, outOfOrder }
}

/** Per act (guide order) the chapters that count toward it, and the counted chapters whose label names no act. */
export function actCounts(
  guide: GuidedActGuide,
  outline: NovelOutline,
  words: Record<string, number>,
  started?: ReadonlySet<string>
): { have: number[]; unmatched: string[] } {
  const have = guide.list.map(() => 0)
  const unmatched: string[] = []
  for (const c of outline.chapters) {
    if (!countsTowardAct(c, words, started)) continue
    const i = actIndexOf(guide, c.act)
    if (i >= 0) have[i]++
    else unmatched.push(c.id)
  }
  return { have, unmatched }
}

export type AuthorPlanCheck =
  /** `remaining`: new chapters per act (guide order); `total` their sum (1 or more). */
  | { ok: true; remaining: number[]; total: number }
  /**
   * unmatched: a counted chapter names no act; overfull: `overfull` acts (ids) have more chapters than their count
   * ("Match the counts to the chapters", matchActCounts); sum: the counts add up to `sum`, not the story's chapters
   * ("Use {sum} chapters"); full: every act has its chapters.
   */
  | { ok: false; problem: 'unmatched' | 'overfull' | 'sum' | 'full'; message: string; sum: number; overfull: string[] }

/**
 * Plan chapters with split 'author' (14): refused (in this order) while a counted chapter's label names no act, an act
 * has more chapters than its count, the counts do not add up to the story's chapters (`storyChapters`,
 * storySize(setup).chapters), or no act has room. Else each act's remaining chapters.
 */
export function authorPlanCheck(
  guide: GuidedActGuide,
  outline: NovelOutline,
  words: Record<string, number>,
  storyChapters: number,
  started?: ReadonlySet<string>
): AuthorPlanCheck {
  const { have, unmatched } = actCounts(guide, outline, words, started)
  const counts = guide.list.map((a) => a.chapters ?? 0)
  const sum = counts.reduce((t, n) => t + n, 0)
  const overfull = guide.list.filter((_a, i) => have[i] > counts[i]).map((a) => a.id)
  const fail = (problem: 'unmatched' | 'overfull' | 'sum' | 'full', message: string): AuthorPlanCheck => ({ ok: false, problem, message, sum, overfull })
  if (unmatched.length > 0) return fail('unmatched', GUIDED_ACT_UNMATCHED_MESSAGE)
  if (overfull.length > 0) return fail('overfull', GUIDED_ACT_OVERFULL_MESSAGE)
  if (sum !== storyChapters) return fail('sum', guidedActSumMessage(storyChapters))
  const remaining = counts.map((n, i) => Math.max(0, n - have[i]))
  const total = remaining.reduce((t, n) => t + n, 0)
  if (total === 0) return fail('full', GUIDED_ACTS_FULL_MESSAGE)
  return { ok: true, remaining, total }
}

/** "Match the counts to the chapters": each act with more chapters than its count gets that many (split 'author'). */
export function matchActCounts(guide: GuidedActGuide, outline: NovelOutline, words: Record<string, number>, started?: ReadonlySet<string>): GuidedActGuide {
  const { have } = actCounts(guide, outline, words, started)
  return { ...guide, list: guide.list.map((a, i) => (a.chapters !== null && have[i] > a.chapters ? { ...a, chapters: have[i] } : { ...a })) }
}

/**
 * The renames of a guide save (14): for each act kept (same id) under another name, its old name's actKey → the new
 * name (trimmed). A case-only change is a rename too. Empty when there is nothing to relabel.
 */
export function actRenames(basis: GuidedActGuide | null, next: GuidedActGuide | null): Map<string, string> {
  const out = new Map<string, string>()
  if (!basis || !next) return out
  for (const a of next.list) {
    const old = basis.list.find((b) => b.id === a.id)
    if (old && old.name.trim() !== a.name.trim()) out.set(actKey(old.name), a.name.trim())
  }
  return out
}

/**
 * Whether a save renames an act to the old name of another act renamed in the same save (a swap or a chain, A to B
 * while B becomes C). Refused (GUIDED_ACT_RENAME_SWAP_MESSAGE): the outline is relabelled before plan.json is written,
 * and saving again after a failed plan.json write would relabel those chapters a second time.
 */
export function actRenameClash(renames: Map<string, string>): boolean {
  for (const [oldKey, name] of renames) {
    const k = actKey(name)
    if (k !== oldKey && renames.has(k)) return true
  }
  return false
}

/**
 * The outline ops of a rename: every chapter whose label's actKey is renamed gets the new name (one map, one pass),
 * each expected to still have its label as read. Swaps and chains are refused before this (actRenameClash).
 */
export function relabelOps(outline: NovelOutline, renames: Map<string, string>): { ops: OutlineOp[]; expect: OutlineExpect[] } {
  const ops: OutlineOp[] = []
  const expect: OutlineExpect[] = []
  if (renames.size === 0) return { ops, expect }
  for (const c of outline.chapters) {
    const to = renames.get(actKey(c.act))
    if (to === undefined || c.act === to) continue
    ops.push({ op: 'setChapter', chapterId: c.id, field: 'act', value: to })
    expect.push({ chapter: c.id, field: 'act', value: c.act })
  }
  return { ops, expect }
}

/**
 * A copy of the plan with a rename applied to the pending proposals (14). Each chapter card's act and each redo's
 * proposed act name an act, so they follow the rename. A redo's basis and a scene list's basis chapterKey are what the
 * outline chapter looked like: they change only for the chapters this save relabelled in the outline (`relabeled`, the
 * chapter ids of relabelOps' ops). A proposal made before the author changed that chapter's label by hand, or a
 * chapter relabelled by an earlier save whose plan write failed, keeps its old basis and stays stale (a conflict on
 * Accept). Only labels whose actKey is renamed change.
 */
export function relabelPendingProposals(plan: GuidedPlanFile, renames: Map<string, string>, relabeled: ReadonlySet<string>): GuidedPlanFile {
  if (renames.size === 0) return plan
  const to = (label: string): string => renames.get(actKey(label)) ?? label
  const rekey = (key: string): string => {
    try {
      const parts: unknown = JSON.parse(key)
      if (!Array.isArray(parts) || parts.length !== 3 || !parts.every((p) => typeof p === 'string')) return key
      const [title, act, summary] = parts as string[]
      return renames.has(actKey(act)) ? chapterKey({ title, act: to(act), summary }) : key
    } catch {
      return key
    }
  }
  return {
    ...plan,
    chapters: plan.chapters ? { ...plan.chapters, chapters: plan.chapters.chapters.map((c) => ({ ...c, act: to(c.act) })) } : plan.chapters,
    redo: plan.redo.map((p) => ({
      ...p,
      basis: relabeled.has(p.chapterId) ? { ...p.basis, act: to(p.basis.act) } : p.basis,
      chapter: { ...p.chapter, act: to(p.chapter.act) }
    })),
    scenes: plan.scenes.map((p) => (relabeled.has(p.chapterId) ? { ...p, basis: { ...p.basis, chapterKey: rekey(p.basis.chapterKey) } } : p))
  }
}

/** cyrb53: a fast 53-bit string hash (pure JS, the same on the phone), as 14 hex digits. */
function hash53(text: string): string {
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i)
    h1 = Math.imul(h1 ^ ch, 2654435761)
    h2 = Math.imul(h2 ^ ch, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16).padStart(14, '0')
}

/**
 * The Story check's `basis` (14): a hash of the act guide (split, names, summaries and counts; not the ids) and the
 * canon rules, or undefined when there are neither (a check then has no basis, as before 0.59.0).
 */
export function actsCanonHash(guide: GuidedActGuide | null, rules: readonly string[]): string | undefined {
  if (!guide && rules.length === 0) return undefined
  const acts = guide ? { split: guide.split, list: guide.list.map((a) => [a.name.trim(), a.summary.trim(), guide.split === 'author' ? a.chapters : null]) } : null
  return `h${hash53(JSON.stringify({ acts, rules }))}`
}

/** The check was made with another act guide or other canon rules than these (GUIDED_STALE_CHECK_MESSAGE). */
export function storyCheckStale(check: Pick<GuidedStoryCheck, 'basis'>, guide: GuidedActGuide | null, rules: readonly string[]): boolean {
  return (typeof check.basis === 'string' ? check.basis : undefined) !== actsCanonHash(guide, rules)
}

// ---------------------------------------------------------------------------------------------
// Ready to write (10.5)
// ---------------------------------------------------------------------------------------------

export type GuidedReadyItemId = 'premise' | 'style' | 'character' | 'povTense' | 'chapter' | 'firstScenes'

export interface GuidedReadyItem {
  id: GuidedReadyItemId
  label: string
  done: boolean
  /** Why it is not done, in plain words; null when done. */
  why: string | null
  fix: GuidedOpenTarget
}

export interface GuidedReadiness {
  /** firstScenes only with planning 'full'. */
  items: GuidedReadyItem[]
  /** Every item done. */
  ready: boolean
  /** Where Start writing goes: the first scene of the first chapter. */
  start: { chapterId: string; sceneId: string } | null
  /** Shown, never blocking: pending proposals of every kind in `plan`. */
  pendingProposals: number
}

/** The Ready to write checklist. No AI; `plan` (pruned) only gives pendingProposals. */
export function readiness(input: {
  state: Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'>
  docs: GuidedDocRef[]
  story: GuidedStory
  plan: GuidedPlanFile | null
}): GuidedReadiness {
  const { state, docs, story, plan } = input
  const { overview, lists } = guidedEntryLists(state, docs)
  const chapters = state.outline.chapters
  const first = chapters[0] ?? null
  const item = (id: GuidedReadyItemId, label: string, done: boolean, why: string, fix: GuidedOpenTarget): GuidedReadyItem => ({
    id,
    label,
    done,
    why: done ? null : why,
    fix
  })

  const premise = overview ? cleanValue(bodyToForm(overview.body, 'overview').values.premise ?? '') : ''
  const anyChapter = chapters.some((c) => !isBlankChapter(c, state.words))
  const firstOk = hasFirstChapter(state)
  const items: GuidedReadyItem[] = [
    item(
      'premise',
      'Premise written',
      premise !== '',
      overview ? 'The story overview has no premise yet.' : 'The story overview has not been written yet.',
      { kind: 'wizard', template: 'overview', entryId: overview ? GUIDED_OVERVIEW_ID : null, fieldId: 'premise' }
    ),
    item('style', 'Style done', state.style.text.trim() !== '', 'The writing style is empty.', {
      kind: 'wizard',
      template: 'style',
      entryId: null,
      fieldId: null
    }),
    item('character', 'At least one character', lists.character.length > 0, 'There are no characters yet.', {
      kind: 'list',
      template: 'character'
    }),
    item('povTense', 'Point of view and tense set', state.project.povTense.trim() !== '', 'The point of view and tense are not set.', {
      kind: 'wizard',
      template: 'style',
      entryId: null,
      fieldId: 'pov'
    }),
    item(
      'chapter',
      'At least one chapter',
      firstOk,
      anyChapter ? 'Chapter 1 is empty: plan it or remove it.' : 'There are no chapters yet.',
      anyChapter && first
        ? { kind: 'chapter', chapterId: first.id, action: null }
        : { kind: 'chapter', chapterId: null, action: 'planChapters' }
    )
  ]
  if (story.setup.planning === 'full') {
    const scenesOk =
      first !== null &&
      first.scenes.length > 0 &&
      first.scenes.every((s) => s.beats.trim() !== '' && !isBlankScene(s, sceneWords(s, state.words)))
    items.push(
      item(
        'firstScenes',
        "First chapter's scenes",
        scenesOk,
        first ? 'Chapter 1 has no planned scenes yet.' : 'There are no chapters yet.',
        { kind: 'chapter', chapterId: first?.id ?? null, action: 'planScenes' }
      )
    )
  }
  const firstScene = first?.scenes[0] ?? null
  const pendingProposals = plan ? (plan.chapters ? 1 : 0) + plan.redo.length + plan.scenes.length : 0
  return {
    items,
    ready: items.every((i) => i.done),
    start: first && firstScene ? { chapterId: first.id, sceneId: firstScene.id } : null,
    pendingProposals
  }
}
