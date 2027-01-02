// S3 engine phase 1: the scene loop's reads and its changing calls that need no model (docs/guided-writing-design.md
// 11.1 to 11.3 and 11.5): the scene list and view, Edit and the version list, tracked-change decisions, import, Back to
// the plan, Write this scene's outline step, Approve with its replays, and Stop continuity. Phase 2 adds the jobs
// (questions, plan, draft, change, continuity), Undo and Edit of items, and the continuity replay.
//
// Lock order (11.1): every changing call runs on the ipc per-project queue (1); its scene-folder steps are
// GuidedStore.scene steps (2, then NovelStore's chain 3 through withScene); NovelStore calls such as saveFile and
// outlinePatch run as their own steps, one after another, never inside a scene step.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import type { GuidedSceneChange, GuidedSceneResult } from '@shared/guided'
import {
  applyParagraphEdits,
  basisSummaryHash,
  checkSceneAction,
  continuityStatusOf,
  GUIDED_CONTINUITY_DAMAGED_MESSAGE,
  GUIDED_CONTINUITY_STOPPED_NOTE,
  GUIDED_SCENE_BAD_ID_MESSAGE,
  GUIDED_SCENE_GONE_MESSAGE,
  GUIDED_SCENE_LIMITS,
  GUIDED_SCENE_STALE_MESSAGE,
  GUIDED_SCENE_VERSIONS_FULL_MESSAGE,
  GUIDED_APPROVE_FILE_MESSAGE,
  GUIDED_APPROVE_JOURNAL_MESSAGE,
  guidedTextHash,
  isLiveSceneJob,
  newContinuityRecord,
  newGuidedId,
  newSceneIndex,
  nextScene,
  parseScenePlanFile,
  planToBeats,
  sceneFolderPath,
  serializeSceneJson,
  staleBasis,
  storyFinished,
  validGuidedId,
  validSceneId,
  type GuidedBasisItem,
  type GuidedBasisNow,
  type GuidedContinuityRecord,
  type GuidedOutlineShown,
  type GuidedSceneAction,
  type GuidedSceneConflictCause,
  type GuidedSceneIndex,
  type GuidedSceneJob,
  type GuidedSceneList,
  type GuidedScenePlan,
  type GuidedScenePlanFile,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedVersionFrom,
  type GuidedVersionMeta
} from '@shared/guidedScene'
import {
  carryPlan,
  GUIDED_CARRY_MISSING_NOTE,
  GUIDED_FACT_CHANGED_REASON,
  GUIDED_SUMMARY_CHANGED_MESSAGE,
  GUIDED_UPDATE_EMPTY_MESSAGE,
  GUIDED_SCENE_NOT_UTF8_MESSAGE,
  guidedOldRecordUnsettledMessage,
  guidedEntryChangedMessage,
  guidedNotRecordedWarning,
  isNoOpItemChange,
  isS4Intent,
  pendingOpFor,
  recordApprovalId,
  restoreReplaced,
  settleNewApproval,
  settlePendingOp,
  snapshotName,
  snapshotRole,
  writtenBefore,
  type GuidedApproval,
  type GuidedApproving,
  type GuidedEarlierApproval,
  type GuidedSupersededRecord,
  type GuidedContinuityItem,
  type GuidedEntryUndoSettle,
  type GuidedEntryValue,
  type GuidedItemEdit,
  type GuidedPendingOp
} from '@shared/guidedScene'
import type {
  DeleteEntryGuard,
  DeleteEntryGuardedResult,
  NovelProjectState,
  NovelSaveRequest,
  NovelSaveResult,
  NovelStatePatchResult,
  OutlineExpect,
  OutlineOp,
  StateFact,
  StateOp
} from '@shared/novel'
import { findScene, OutlineConflictError } from '@shared/novelOutline'
import { wordCount } from '@shared/novelText'
import { decodeBytes, readBytes, serialized, sha256 } from '../novel/files'
import { readJournal } from '../novel/journal'
import { reconcilePlanned } from './continuity'
import { fileHashOf, readSceneDisk, readSnapshotFile, readVersionFile, SCENE_BATCH, type GuidedStore, type SceneDisk, type SceneIndexRead, type SceneLight, type SceneTx } from './store'
import { applyRecordTry, DISABLED_RECORDER, entryFor1b, GUIDED_RECORD_FAILED_WARNING, namedApprovals, newApprovalRecord, type GuidedRecorder, type GuidedRecordTry } from './trainingEntries'
import type { GuidedTraining } from './training'

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const lf = (t: string): string => t.replace(/\r\n?/g, '\n')

/**
 * The scenes a guided job is running for (11.1 "Busy scenes"). A job marks its scene before it checks that the scene
 * exists; NovelStore's sceneBusy option reads it (in memory, no queue), so a delete either sees it busy or the job sees
 * the scene gone. Phase 2's jobs use it; phase 1 starts none.
 */
export class SceneBusy {
  private readonly marks = new Map<string, string>()
  private key(folder: string, sceneId: string): string {
    return `${process.platform === 'win32' ? folder.toLowerCase() : folder}\u0000${sceneId}`
  }
  /** Marks the scene for this job; false (nothing changed) when another job holds the mark. */
  mark(folder: string, sceneId: string, jobId: string): boolean {
    const k = this.key(folder, sceneId)
    const held = this.marks.get(k)
    if (held !== undefined && held !== jobId) return false
    this.marks.set(k, jobId)
    return true
  }
  unmark(folder: string, sceneId: string, jobId: string): void {
    const k = this.key(folder, sceneId)
    if (this.marks.get(k) === jobId) this.marks.delete(k)
  }
  busy(folder: string, sceneId: string): string | null {
    return this.marks.get(this.key(folder, sceneId)) ?? null
  }
}

/** The NovelStore calls the scene loop makes, each as its own step. */
export interface ScenesNovel {
  projectState(folder: string): Promise<NovelProjectState>
  saveFile(req: NovelSaveRequest): Promise<NovelSaveResult>
  outlinePatch(folder: string, ops: OutlineOp[], expect?: OutlineExpect[]): Promise<NovelProjectState>
}

/**
 * Crash points (11.9 tests): a throw from `crashPoint` there stops the call as a crash would. Approve's five, and
 * 'versionIndexed' (a new version listed in the index, its .part not yet renamed: saveVersion, decideChange, importFile).
 */
export type ApprovePoint =
  | 'beforeApproving'
  | 'afterApproving'
  | 'afterManuscript'
  | 'afterRecord'
  | 'afterApproved'
  | 'versionIndexed'
  /** S4 (12.4): after step 3.0 (the provisional snapshot), after write 1b (training.json), after a Reopen or Update
   * continuity staged its .part (before the index write), after the pruning index write (before the file removal). */
  | 'afterSnapshot'
  | 'after1b'
  | 'partStaged'
  | 'pruneIndexed'

export interface GuidedScenesDeps {
  novel: ScenesNovel
  store: GuidedStore
  /** The ipc per-project queue (lock 1): the first-read settle runs as its own step on it. */
  queue: <T>(folder: string, fn: () => Promise<T>) => Promise<T>
  /** The live scene job of a scene (phase 2); none in phase 1. */
  sceneJob?: (folder: string, sceneId: string) => GuidedSceneJob | null
  /** guided:sceneChanged to the window and the phones that hold the project. A failing listener never fails a call. */
  emit?: (change: GuidedSceneChange) => void
  crashPoint?: (point: ApprovePoint) => void
  /** Phase 2: the scene jobs (sceneRuns.ts), bound late because they take this object. */
  jobs?: () => SceneJobsHook | null
  /** Phase 2: the NovelStore calls of Undo and Edit. */
  items?: ItemsNovel
  /** Phase 2: guided:changed kind 'scenes' after an Undo or Edit (GuidedStore.announceScenes). */
  announceScenes?: (folder: string) => Promise<void>
  /** S4 (12.8): the recorder of approvals' training lines. Missing = DISABLED_RECORDER (Recording off for guided). */
  recorder?: GuidedRecorder
  /** S4 (12.8): NovelStore.recordingState, read just before an approval's intent write (never inside a step). */
  recordingState?: (folder: string) => 'on' | 'off' | 'unavailable'
  /** 0.56.0 (12.8): the outcome of a selected-part change at decideChange (training.ts); absent = not recorded. */
  training?: Pick<GuidedTraining, 'decided' | 'afterDecided'> | null
}

/** The job continuity starts after it ends saved or partial (11.4, 12.2): the next scene's questions or plan. */
export type ThenJob = { kind: 'questions' | 'plan'; sceneId: string }

/** What the scene loop asks of the scene jobs (sceneRuns.ts). */
export interface SceneJobsHook {
  startDraft(folder: string, sceneId: string, planId: string, values: GuidedOutlineShown, tried?: RecordTried): Promise<GuidedSceneResult>
  /** `tried`: the calling action's recording tries (12.8), passed on to the start step. */
  startContinuity(folder: string, sceneId: string, approvalId: string, then: ThenJob | null, tried?: RecordTried): Promise<GuidedSceneResult>
  thenFor(folder: string, nextSceneId: string | null): Promise<ThenJob | null>
  /** `runId`: the record's runId when the replay was queued; it must still be the same when the replay runs. */
  replay(folder: string, sceneId: string, approvalId: string, runId: string | null): Promise<void>
}

/** S4 (12.5): an undone item's `replaces` comes back to the status it had before it was replaced. */
function restoreAfterUndo(items: GuidedContinuityItem[], undone: GuidedContinuityItem): GuidedContinuityItem[] {
  const rid = undone.replaces
  if (!rid) return items
  return items.map((i) => (i.id === rid && i.status === 'replaced' ? { ...i, status: restoreReplaced(i), replacedFrom: null } : i))
}

/** The NovelStore calls Undo and Edit make (11.5), each its own step. */
export interface ItemsNovel {
  statePatch(folder: string, ops: StateOp[]): Promise<NovelStatePatchResult>
  deleteEntry(folder: string, entryId: string, guard: DeleteEntryGuard): Promise<DeleteEntryGuardedResult>
  settleGuidedEntryUndo(folder: string, entryId: string | null, trashId: string, afterHash: string, name: string): Promise<GuidedEntryUndoSettle>
}

export type StepOutcome = Outcome
type Outcome =
  | { kind: 'ok'; warnings: string[]; noop?: boolean }
  | { kind: 'stale'; message?: string }
  | { kind: 'busy'; message: string }
  | { kind: 'damaged'; message: string }
  | { kind: 'gone' }
  | { kind: 'conflict'; cause: GuidedSceneConflictCause; message: string; disk?: { hash: string; words: number; text: string }; canForce: boolean }
  | { kind: 'error'; error: string }

export interface StepCtx {
  tx: SceneTx
  disk: SceneDisk
  file: { hash: string; text: string; exists: boolean; readOnly?: boolean }
  live: GuidedSceneJob | null
  /** checkSceneAction on these facts: null when allowed, else the refusal. */
  check(action: GuidedSceneAction): Outcome | null
}

/**
 * S4 (12.8): the approval ids whose pending recording one top-level action has already tried. Each action makes a
 * fresh set and passes it through its own steps (settle, step 6, the continuity start), so one action spends at most
 * one of an entry's tries; the next action tries again.
 */
export type RecordTried = Set<string>
const isGone = (e: unknown): boolean => e instanceof Error && (e.name === 'SceneGoneError' || e.message === GUIDED_SCENE_GONE_MESSAGE)

/** A version's meta from the index, when it is listed and its .md file is there (not a damaged part). */
function readableVersion(disk: SceneDisk, versionId: unknown): GuidedVersionMeta | null {
  if (!validGuidedId('v', versionId) || !disk.index) return null
  const v = disk.index.versions.find((x) => x.id === versionId)
  if (!v || disk.damagedParts.includes(v.id) || !disk.mdVersions.includes(v.id)) return null
  return v
}

function versionMeta(id: string, from: GuidedVersionFrom, text: string, at: string, over: Partial<GuidedVersionMeta> = {}): GuidedVersionMeta {
  return { id, from, parent: null, planId: null, note: '', modelId: null, at, finish: 'done', words: wordCount(text), textHash: guidedTextHash(text), beats: null, ...over }
}

/**
 * The meta of a leftover draft (.part, 11.2): finish 'stopped'. Its `from` is not stored while it streams, so it is
 * worked out: 'draft' for the scene's first version, else 'again' (Write it again is the only other draft).
 */
function partMeta(ix: GuidedSceneIndex, id: string, text: string, at: string): GuidedVersionMeta {
  return versionMeta(id, ix.versions.length === 0 ? 'draft' : 'again', text, at, { finish: 'stopped', planId: ix.planSaved?.planId ?? ix.activePlan })
}

/** A plan from a screen (Edit on the card): the writers' limits of 11.1. Throws a sentence. */
function checkPlan(raw: unknown): GuidedScenePlan {
  const L = GUIDED_SCENE_LIMITS
  const p = raw as Record<string, unknown> | null
  if (!p || typeof p !== 'object' || Array.isArray(p)) throw new Error('The plan is missing.')
  const str = (v: unknown, what: string, max: number): string => {
    if (typeof v !== 'string') throw new Error(`${what} is missing.`)
    if (v.length > max) throw new Error(`${what} can be at most ${max.toLocaleString('en-US')} characters.`)
    return v
  }
  const list = (v: unknown, what: string, items: number, chars: number): string[] => {
    if (!Array.isArray(v) || v.some((x) => typeof x !== 'string')) throw new Error(`${what} must be a list.`)
    if (v.length > items) throw new Error(`${what} can have at most ${items} items.`)
    return (v as string[]).map((x) => str(x, `An item of ${what.toLowerCase()}`, chars))
  }
  const beats = list(p.beats, 'The beats', L.beatsMax, L.beatChars).map((b) => b.trim()).filter((b) => b !== '')
  if (beats.length < L.beatsMin) throw new Error(`A scene plan needs ${L.beatsMin} to ${L.beatsMax} beats.`)
  const tw = p.targetWords
  if (typeof tw !== 'number' || !Number.isInteger(tw) || tw < L.targetWordsMin || tw > L.targetWordsMax) {
    throw new Error(`The target length must be ${L.targetWordsMin} to ${L.targetWordsMax.toLocaleString('en-US')} words.`)
  }
  const idOrNull = (v: unknown, what: string): string | null => {
    if (v === null || v === undefined) return null
    return str(v, what, 200)
  }
  return {
    beats,
    pov: idOrNull(p.pov, 'The point of view'),
    present: list(p.present ?? [], 'The characters present', 100, 200),
    missingPov: idOrNull(p.missingPov, 'The missing point of view'),
    missingPresent: list(p.missingPresent ?? [], 'The missing characters', 100, 200),
    where: str(p.where ?? '', 'Where', L.planField),
    mood: str(p.mood ?? '', 'The mood', L.planField),
    mustInclude: list(p.mustInclude ?? [], 'Must include', L.listItems, L.listItemChars),
    avoid: list(p.avoid ?? [], 'Avoid', L.listItems, L.listItemChars),
    targetWords: tw,
    ending: str(p.ending ?? '', 'The ending', L.planField)
  }
}

/** The outline values Write this scene stores for a plan (11.4 "Beats and target length"). */
export function outlineValuesOf(plan: GuidedScenePlan): GuidedOutlineShown {
  return { beats: planToBeats(plan), pov: plan.pov, present: [...plan.present], targetWords: plan.targetWords }
}

export class GuidedScenes {
  /** Scenes whose first-read settle is waiting on the queue (one at a time per scene). */
  private readonly settling = new Set<string>()
  /** Read-triggered replays started in this app run (folder, scene, runId); a changing call by the author clears its scene's. */
  private readonly replayTried = new Set<string>()

  /** Times come from the GuidedStore's clock (SceneTx.now). */
  constructor(private readonly d: GuidedScenesDeps) {}

  private live(folder: string, sceneId: string): GuidedSceneJob | null {
    const j = this.d.sceneJob?.(folder, sceneId) ?? null
    return isLiveSceneJob(j) ? j : null
  }

  private crash(point: ApprovePoint): void {
    this.d.crashPoint?.(point)
  }

  private get recorder(): GuidedRecorder {
    return this.d.recorder ?? DISABLED_RECORDER
  }

  /** The recording decision of an approval (12.8), read just before its intent write: only an enabled recorder and 'on'. */
  private recordingOn(folder: string): boolean {
    if (!this.recorder.enabled) return false
    try {
      return this.d.recordingState?.(folder) === 'on'
    } catch {
      return false
    }
  }

  /**
   * A new version, crash-safe (11.2), after its text was staged as a .part: the index lists it with its real meta,
   * then the rename. A crash between leaves a listed .part, renamed by the next changing call (settleParts).
   */
  private async listThenRename(tx: SceneTx, index: GuidedSceneIndex, versionId: string): Promise<void> {
    await tx.writeIndex(index)
    this.crash('versionIndexed')
    await tx.finishPart(versionId)
  }

  private async emit(folder: string, sceneId: string): Promise<void> {
    if (!this.d.emit) return
    try {
      const summary = await this.summaryOf(folder, sceneId)
      this.d.emit({ folder, sceneId, summary })
    } catch (e) {
      console.warn('Guided: scene change event failed:', e)
    }
  }

  /** guided:sceneChanged for a scene (the scene jobs call it after they store something). */
  announce(folder: string, sceneId: string): Promise<void> {
    return this.emit(folder, sceneId)
  }

  /** A changing scene step for the scene jobs' start steps (settle, check, write; 11.2). */
  step(folder: string, sceneId: string, fn: (c: StepCtx) => Promise<Outcome>, tried?: RecordTried): Promise<GuidedSceneResult> {
    return this.change(folder, sceneId, fn, undefined, tried, true)
  }

  // -------------------------------------------------------------------------------------------
  // Reads (never write; 11.2)
  // -------------------------------------------------------------------------------------------

  /** The scene list (guided:scenes): only scenes with a folder, the next scene and whether the story is finished. */
  async list(folder: string): Promise<GuidedSceneList> {
    const st = await this.d.novel.projectState(folder)
    const scenes: Record<string, GuidedSceneSummary> = {}
    const seen: Record<string, { approvedAt: string | null; reapproved: boolean }> = {}
    const all = st.outline.chapters.flatMap((c) => c.scenes).filter((s) => validSceneId(s.id))
    for (let i = 0; i < all.length; i += SCENE_BATCH) {
      const batch = all.slice(i, i + SCENE_BATCH)
      const there = await Promise.all(batch.map((s) => fs.stat(join(st.folder, ...sceneFolderPath(s.id).split('/'))).catch(() => null)))
      const found = batch.filter((_, n) => there[n])
      const disks = await this.d.store.readScenesLight(st.folder, found.map((s) => s.id))
      const hashes = await Promise.all(found.map(async (s) => fileHashOf(await readBytes(st.folder, join(st.folder, 'manuscript', s.file)).catch(() => null))))
      // Filled in outline order, whichever read ended first.
      found.forEach((s, n) => {
        scenes[s.id] = this.summary(disks[n], hashes[n], this.live(st.folder, s.id))
        const ix = disks[n].index
        if (ix?.approved) seen[s.id] = { approvedAt: ix.approved.at, reapproved: (ix.earlier ?? []).length > 0 }
      })
    }
    // S4 (12.2): the "Written before" lines, worked out on read from the summaries just read.
    const lines = writtenBefore(st.outline, seen)
    for (const [id, l] of Object.entries(lines)) if (scenes[id]) scenes[id] = { ...scenes[id], writtenBefore: l }
    return { scenes, next: nextScene(st.outline, st.words, scenes), finished: storyFinished(st.outline, st.words, scenes) }
  }

  /** One scene's summary (the guided:sceneChanged payload); null when it has no folder or is gone. */
  async summaryOf(folder: string, sceneId: string): Promise<GuidedSceneSummary | null> {
    const st = await this.d.novel.projectState(folder)
    const f = validSceneId(sceneId) ? findScene(st.outline, sceneId) : null
    if (!f) return null
    if (!(await fs.stat(join(st.folder, ...sceneFolderPath(sceneId).split('/'))).catch(() => null))) return null
    const [disk] = await this.d.store.readScenesLight(st.folder, [sceneId])
    const bytes = await readBytes(st.folder, join(st.folder, 'manuscript', f.scene.file)).catch(() => null)
    return this.summary(disk, fileHashOf(bytes), this.live(st.folder, sceneId))
  }

  private summary(disk: SceneLight, fileHash: string, live: GuidedSceneJob | null): GuidedSceneSummary {
    const ix = disk.index ? this.shownIndex(disk, live) : null
    const record = disk.continuityDamaged ? null : disk.continuity
    const words = (id: string | null | undefined): number => (id ? (ix?.versions.find((v) => v.id === id)?.words ?? 0) : 0)
    // The same rule as guidedWorkOf (store.ts): text locks a chapter, answers alone and a damaged index do not.
    const drafted = !!ix?.approved || (ix?.versions.length ?? 0) > 0 || disk.parts.length > 0 || disk.mdVersions.length > 0
    const started = disk.damaged !== null || drafted || !!ix?.rounds.some((r) => r.submitted)
    return {
      sceneId: disk.sceneId,
      step: ix?.step ?? 'none',
      damaged: disk.damaged,
      started,
      drafted,
      words: ix?.approved ? words(ix.approved.versionId) : words(ix?.activeVersion),
      approved: ix?.approved ? { at: ix.approved.at, fileHash: ix.approved.fileHash } : null,
      changedSinceApproval: !!ix?.approved && fileHash !== ix.approved.fileHash,
      continuity: continuityStatusOf(ix, record),
      rev: disk.index?.rev ?? 0,
      continuityRev: disk.continuity?.rev ?? 0,
      // S4 (12.3); continuityStatusOf above reads the record of reopened.approval while reopened (recordApprovalId).
      ...(ix?.reopened ? { reopened: true } : {}),
      approvalId: ix ? recordApprovalId(ix) : null,
      fileHash,
      ...((ix?.earlier ?? []).length > 0 ? { reapproved: true } : {})
    }
  }

  /**
   * The index as a screen sees it (11.2): a leftover .part with no live job shows as a finished version marked stopped,
   * step review; a leftover drafting step with nothing to show goes back as Stop says. In memory only.
   */
  private shownIndex(disk: SceneLight, live: GuidedSceneJob | null, partTexts?: Map<string, string>): GuidedSceneIndex | null {
    const ix = disk.index
    if (!ix || live) return ix
    // An approved scene never drafts (S4, 12.4): a .part there is a Reopen or Update continuity cut short, not a draft.
    if (ix.approved) return ix
    if (disk.parts.length === 0 && ix.step !== 'drafting') return ix
    const out: GuidedSceneIndex = { ...ix, versions: [...ix.versions] }
    let finished = false
    for (const id of disk.parts) {
      if (out.versions.some((v) => v.id === id) || disk.mdVersions.includes(id)) continue
      const text = partTexts?.get(id)
      // A .part with no text is removed by the next changing call: it is not shown.
      if (partTexts && (text === undefined || text.trim() === '')) continue
      out.versions.push(partMeta(ix, id, text ?? '', ix.createdAt))
      out.activeVersion = id
      finished = true
    }
    if (finished) out.step = 'review'
    else if (out.step === 'drafting') out.step = out.versions.length > 0 ? 'review' : 'plan'
    return out
  }

  /** The scene view (guided:scene). Returns the state on disk at once; a leftover Approve is settled as its own step. */
  async view(folder: string, sceneId: string, schedule = true): Promise<GuidedSceneView> {
    if (!validSceneId(sceneId)) throw new Error(GUIDED_SCENE_BAD_ID_MESSAGE)
    const st = await this.d.novel.projectState(folder)
    const f = findScene(st.outline, sceneId)
    if (!f) throw new Error(GUIDED_SCENE_GONE_MESSAGE)
    const root = st.folder
    const disk = await this.d.store.readScene(root, sceneId)
    const live = this.live(root, sceneId)
    const rel = `manuscript/${f.scene.file}`
    const bytes = await readBytes(root, join(root, 'manuscript', f.scene.file)).catch(() => null)
    const text = bytes ? decodeBytes(bytes).text : ''
    const journal = await readJournal(root, rel).catch(() => null)
    // A leftover .part (no live job) shows as a stopped version: its text is read now for its words and hash.
    const partTexts = new Map<string, string>()
    if (!live) {
      for (const id of disk.parts) {
        const t = await readVersionFile(root, sceneId, id).catch(() => null)
        if (t?.part) partTexts.set(id, t.text)
      }
    }
    const index = this.shownIndex(disk, live, partTexts)
    const basis = this.activeBasis(disk, index)
    const view: GuidedSceneView = {
      folder: root,
      sceneId,
      chapterId: f.chapter.id,
      index,
      damaged: disk.damaged,
      rounds: disk.rounds,
      plan: disk.plan,
      change: disk.change,
      continuity: disk.continuity,
      damagedParts: disk.damagedParts,
      staleBasis: basis.length > 0 ? staleBasis(basis, await this.basisNow(st, basis)) : [],
      file: { hash: fileHashOf(bytes), words: wordCount(text), journal: !!journal && lf(journal.text) !== text },
      job: live,
      // S4 (12.3), worked out on read.
      dismissed: [...(st.dismissed?.[sceneId] ?? [])],
      writtenBefore: index?.approved ? await this.writtenBeforeOf(st, sceneId, disk) : [],
      earlier: [...(index?.earlier ?? [])].reverse().map((e) => ({
        approvalId: e.id,
        at: e.at,
        versionId: e.versionId,
        hasRecord: e.snapshot && disk.snapshots.includes(snapshotName(e.id, e.supersededBy))
      }))
    }
    if (schedule) this.scheduleSettle(root, sceneId, disk, live)
    return view
  }

  /**
   * The "Written before ... was approved again" lines of one approved scene (12.2): `own` is its index as read, and the
   * index files of the scenes before it are read. One that is damaged or not there is skipped.
   */
  private async writtenBeforeOf(st: NovelProjectState, sceneId: string, own: SceneIndexRead): Promise<{ sceneId: string; label: string }[]> {
    const all = st.outline.chapters.flatMap((c) => c.scenes)
    const at = all.findIndex((s) => s.id === sceneId)
    const seen: Record<string, { approvedAt: string | null; reapproved: boolean }> = {}
    const before = all.slice(0, Math.max(0, at)).map((s) => s.id)
    const read = [...(await this.d.store.readSceneIndexes(st.folder, before)), own]
    ;[...before, sceneId].forEach((id, n) => {
      const ix = read[n].index
      if (ix?.approved) seen[id] = { approvedAt: ix.approved.at, reapproved: (ix.earlier ?? []).length > 0 }
    })
    return writtenBefore(st.outline, seen)[sceneId] ?? []
  }

  /** The basis of the active round (Q&A) or the active plan (11.6). */
  private activeBasis(disk: SceneDisk, index: GuidedSceneIndex | null): GuidedBasisItem[] {
    if (!index) return []
    if (index.step === 'questions') {
      const last = index.rounds[index.rounds.length - 1]
      return disk.rounds.find((r) => r.id === last?.id)?.basis ?? []
    }
    if (index.step === 'plan') return disk.plan?.basis ?? []
    return []
  }

  /** What the basis items hold now (the facts are not worked out in phase 1, so they never show stale). */
  private async basisNow(st: NovelProjectState, basis: GuidedBasisItem[]): Promise<GuidedBasisNow> {
    const now: GuidedBasisNow = { sceneSummaries: {}, chapterSummaries: {}, entries: {}, facts: null, sceneFiles: {}, names: { scenes: {}, chapters: {}, entries: {} } }
    st.outline.chapters.forEach((c, ci) => {
      now.chapterSummaries[c.id] = basisSummaryHash(c.summary, c.summaryOf)
      now.names.chapters[c.id] = `Chapter ${ci + 1}`
      c.scenes.forEach((s, si) => {
        now.sceneSummaries[s.id] = basisSummaryHash(s.summary, s.summaryOf)
        now.names.scenes[s.id] = `Chapter ${ci + 1}, Scene ${si + 1}`
      })
    })
    for (const e of st.bible) now.names.entries[e.id] = e.name
    for (const item of basis) {
      if (item.kind === 'entry' && now.entries[item.entryId] === undefined && /^[^/\\]+$/.test(item.entryId)) {
        const b = await readBytes(st.folder, join(st.folder, 'bible', `${item.entryId}.md`)).catch(() => null)
        if (b) now.entries[item.entryId] = sha256(b)
      } else if (item.kind === 'previousScene' && now.sceneFiles[item.sceneId] === undefined) {
        const f = findScene(st.outline, item.sceneId)
        if (!f) continue
        const b = await readBytes(st.folder, join(st.folder, 'manuscript', f.scene.file)).catch(() => null)
        now.sceneFiles[item.sceneId] = fileHashOf(b)
      }
    }
    return now
  }

  /**
   * The first read after a restart settles a leftover `approving` (11.2, 11.5) as its own step on the queue, only
   * while no live job owns the scene. Its result arrives as guided:sceneChanged.
   */
  private scheduleSettle(folder: string, sceneId: string, disk: SceneDisk, live: GuidedSceneJob | null): void {
    if (live || disk.damaged) return
    // Phase 2: a continuity record whose run was interrupted is replayed (no model), and open Undo/Edit ops settle.
    const rec = disk.continuityDamaged ? null : disk.continuity
    const ap = disk.index?.approved
    // The record's approval: approved, or reopened.approval while reopened (12.2), for the item settles.
    const recId = disk.index ? recordApprovalId(disk.index) : null
    if (!disk.index?.approving && rec && ap && rec.approvalId === ap.id) {
      const jobs = this.d.jobs?.() ?? null
      // An interrupted run has a runId; a record without one was ended (a reconcile, a stop) and is not replayed.
      if (jobs && rec.runId !== null && (rec.status === 'running' || rec.items.some((i) => i.status === 'planned'))) {
        // Once per app run for this scene and runId, so a replay that keeps failing is not started on every read;
        // the author's next changing call on the scene allows it again.
        const key = `${folder}\u0000${sceneId}\u0000${rec.runId ?? ''}`
        if (!this.replayTried.has(key)) {
          this.replayTried.add(key)
          void jobs.replay(folder, sceneId, ap.id, rec.runId).catch((e) => console.warn('Guided: continuity replay failed:', e))
        }
      }
      // A record left running with no runId (written by an older app's replay that crashed) cannot be replayed: it
      // is ended as the reconcile ends a crashed run (planned items checked against the novel, nothing applied,
      // status from its steps), so Retry, Stop, Reopen and Update continuity work on it again. Once per app run.
      if (rec.status === 'running' && rec.runId === null) {
        const key = `${folder}\u0000${sceneId}\u0000finish`
        if (!this.replayTried.has(key)) {
          this.replayTried.add(key)
          const apId = ap.id
          void this.d
            .queue(folder, async () => {
              if (this.live(folder, sceneId)) return
              await reconcilePlanned({ folder, sceneId, approvalId: apId, store: this.d.store }, { finishRun: true })
              await this.announce(folder, sceneId)
            })
            .catch((e) => console.warn('Guided: ending a stuck continuity run failed:', e))
        }
      }
    }
    if (!disk.index?.approving && rec && recId && rec.approvalId === recId) {
      for (const it of rec.items) {
        if (!it.pending) continue
        const key = `${folder}\u0000${sceneId}\u0000${it.id}`
        if (this.settling.has(key)) continue
        this.settling.add(key)
        void this.d
          .queue(folder, () => this.settleItem(folder, sceneId, recId, it.id))
          .catch((e) => {
            if (!isGone(e)) console.warn('Guided: settling an item failed:', e)
          })
          .finally(() => this.settling.delete(key))
      }
    }
    if (!disk.index?.approving) return
    const key = `${folder}\u0000${sceneId}`
    if (this.settling.has(key)) return
    this.settling.add(key)
    void this.d
      .queue(folder, async () => {
        const wrote = await this.d.store.scene(folder, sceneId, async (tx) => {
          if (this.live(folder, sceneId)) return false
          return this.settleApproving(tx, await tx.read())
        })
        if (wrote) await this.emit(folder, sceneId)
      })
      .catch((e) => {
        if (!isGone(e)) console.warn('Guided: settling a scene failed:', e)
      })
      .finally(() => this.settling.delete(key))
  }

  // -------------------------------------------------------------------------------------------
  // Settling leftovers (11.2 crash table, 11.5 Approve replay): in the changing call's own scene step
  // -------------------------------------------------------------------------------------------

  /** A leftover `approving`, by the 11.5 replay table (first match wins). True when it wrote. */
  private async settleApproving(tx: SceneTx, disk: SceneDisk): Promise<boolean> {
    const ix = disk.index
    if (!ix || disk.damaged || !ix.approving) return false
    const a = ix.approving
    const record = disk.continuityDamaged ? null : disk.continuity
    // Update continuity stopped between its listing write and the rename: finish the rename first, so the approval
    // this settle may finalize never names a version that is still a .part (also on a read-triggered settle).
    if (a.kind === 'update' && disk.parts.includes(a.versionId) && !disk.mdVersions.includes(a.versionId) && ix.versions.some((x) => x.id === a.versionId)) {
      await tx.finishPart(a.versionId)
    }
    const v = await readVersionFile(tx.root, tx.sceneId, a.versionId)
    const file = await tx.sceneFile()
    // S4 intents (Approve after Reopen, Update continuity): 12.4's rows, first match wins.
    if (a.kind === 'update' || a.previous != null) {
      const s = settleNewApproval({ approving: a, recordApprovalId: record?.approvalId ?? null, fileHash: file.hash, fileIsVersion: !!v && !v.part && file.exists && file.text === v.text })
      if (s.settle === 'mark') await this.markApproved(tx, ix, a, (record as GuidedContinuityRecord).fileHash, disk.snapshots.includes(snapshotName(a.previous as string, a.approvalId)))
      else if (s.settle === 'finish') await this.finishApproval(tx, disk, ix, a, s.fileHash)
      else await this.clearIntent(tx, disk)
      return true
    }
    // S3's rows (11.5) for a first approval; write 1b comes first in every row that marks it (when `record` is set).
    // Row 1: the record of this approval exists (crash between step 3's two writes).
    if (record && record.approvalId === a.approvalId) {
      await this.markApproved(tx, ix, a, record.fileHash, false)
      return true
    }
    // Row 2: the manuscript holds the version text (crash after the manuscript write).
    if (v && !v.part && file.exists && file.text === v.text) {
      await this.finishApproval(tx, disk, ix, a, file.hash)
      return true
    }
    // Rows 3 and 4: before the manuscript write, or the file was changed elsewhere: back to Review.
    if (isS4Intent(a)) await this.clearIntent(tx, disk)
    else await tx.writeIndex({ ...ix, approving: null })
    return true
  }

  /**
   * Approve step 3 (11.5, 12.4): 3.0 the provisional snapshot (an approval that replaces another), 3.1 the new record
   * (a rerun record carries the old one's live and replaced items), then 1b and 3.2 (markApproved). Returns warnings.
   */
  private async finishApproval(tx: SceneTx, disk: SceneDisk, ix: GuidedSceneIndex, a: GuidedApproving, fileHash: string): Promise<string[]> {
    const prev = a.previous ?? null
    const old = disk.continuityDamaged ? null : disk.continuity
    // The rev goes on from the record it replaces, so a screen never drops the new record's event as older.
    const base: GuidedContinuityRecord = { ...newContinuityRecord(a.approvalId, a.versionId, fileHash), rev: disk.continuity?.rev ?? 0 }
    if (prev === null) {
      // A first approval: S3's step 3.1, byte for byte (any earlier record is replaced only here).
      await tx.writeContinuity(base)
      this.crash('afterRecord')
      return this.markApproved(tx, ix, a, fileHash, false)
    }
    // 3.0: written again from continuity.json while it still belongs to `previous` (it cannot change meanwhile).
    let snapshot: GuidedSupersededRecord | null = null
    if (old && old.approvalId === prev) {
      snapshot = { ...old, supersededBy: a.approvalId, supersededAt: tx.now(), sourceRev: old.rev }
      await tx.writeSnapshot(snapshot)
      this.crash('afterSnapshot')
    } else if (disk.continuityDamaged) {
      await tx.setDamagedContinuityAside()
    }
    // 3.1: the rerun record, its items carried from this intent's snapshot (or nothing, with the note).
    const plan = snapshot ? carryPlan(snapshot) : null
    const notes = plan ? (plan.note ? [plan.note] : []) : [GUIDED_CARRY_MISSING_NOTE]
    await tx.writeContinuity({ ...base, mode: 'rerun', previous: { approvalId: prev }, items: plan ? plan.items : [], notes })
    this.crash('afterRecord')
    return this.markApproved(tx, ix, a, fileHash, snapshot !== null)
  }

  /**
   * Write 1b (only when the intent has a `record`), then 3.2: approved, `earlier` gains the approval this one replaces
   * (an S4 intent), reopened and approving cleared; then the pruning of published snapshots past 10. A 1b that cannot
   * write never blocks the approval (12.4): it is finalized without the entry and the warning is returned.
   */
  private async markApproved(tx: SceneTx, ix: GuidedSceneIndex, a: GuidedApproving, fileHash: string, snapshot: boolean): Promise<string[]> {
    const warnings: string[] = []
    if (a.record) {
      try {
        const t = await tx.readTraining()
        if (t.damaged) throw new Error(t.damaged)
        const next = entryFor1b(t.file, a, tx.sceneId)
        if (next) await tx.writeTraining(next)
      } catch (e) {
        const why = errText(e).trim()
        warnings.push(guidedNotRecordedWarning(/[.!?]$/.test(why) ? why : `${why}.`))
      }
      this.crash('after1b')
    }
    const approved: GuidedApproval = { id: a.approvalId, versionId: a.versionId, textHash: a.textHash, fileHash, at: tx.now() }
    if (a.previous == null && a.kind !== 'update') {
      // A first approval: S3's step 3.2 (no S4 field is added).
      await tx.writeIndex({ ...ix, step: 'approved', approved, approving: null })
      return warnings
    }
    const replaced = a.kind === 'update' ? ix.approved : (ix.reopened?.approval ?? null)
    const earlier: GuidedEarlierApproval[] = [...(ix.earlier ?? [])]
    if (replaced && replaced.id === a.previous && !earlier.some((e) => e.id === replaced.id)) earlier.push({ ...replaced, supersededBy: a.approvalId, snapshot })
    let next = await tx.writeIndex({ ...ix, step: 'approved', approved, approving: null, reopened: null, earlier })
    // Pruning (12.4): at most 10 published snapshots; the index first, then the file.
    const published = (next.earlier ?? []).filter((e) => e.snapshot)
    for (const old of published.slice(0, Math.max(0, published.length - GUIDED_SCENE_LIMITS.snapshots))) {
      next = await tx.writeIndex({ ...next, earlier: (next.earlier ?? []).map((e) => (e === old || (e.id === old.id && e.supersededBy === old.supersededBy) ? { ...e, snapshot: false } : e)) })
      this.crash('pruneIndexed')
      await tx.removeSnapshot(snapshotName(old.id, old.supersededBy))
    }
    return warnings
  }

  /**
   * Clearing an intent (12.4): this intent's provisional snapshot removed, its training.json entry dropped, then the
   * index written without `approving`. A crash between leaves only files no index names (removed later).
   */
  private async clearIntent(tx: SceneTx, disk: SceneDisk): Promise<void> {
    const ix = disk.index as GuidedSceneIndex
    const a = ix.approving
    if (!a) return
    if (a.previous && disk.snapshots.includes(snapshotName(a.previous, a.approvalId))) await tx.removeSnapshot(snapshotName(a.previous, a.approvalId))
    if (a.record) {
      const t = await tx.readTraining().catch(() => null)
      if (t?.file && t.file.approvals[a.approvalId]) {
        const approvals = { ...t.file.approvals }
        delete approvals[a.approvalId]
        await tx.writeTraining({ ...t.file, approvals })
      }
    }
    await tx.writeIndex({ ...ix, approving: null })
  }

  /** Snapshots no index names (12.1): removed once no intent is set. True when it removed one. */
  private async settleSnapshots(tx: SceneTx, disk: SceneDisk): Promise<boolean> {
    let ix = disk.index
    if (!ix || disk.damaged || ix.approving) return false
    let wrote = false
    // A stop after 3.2 and before the pruning: resume it (index first; the files become leftovers removed below).
    const published = (ix.earlier ?? []).filter((e) => e.snapshot)
    if (published.length > GUIDED_SCENE_LIMITS.snapshots) {
      const drop = new Set(published.slice(0, published.length - GUIDED_SCENE_LIMITS.snapshots))
      ix = await tx.writeIndex({ ...ix, earlier: (ix.earlier ?? []).map((e) => (drop.has(e) ? { ...e, snapshot: false } : e)) })
      wrote = true
    }
    for (const name of disk.snapshots) {
      if (snapshotRole(name, ix) !== 'leftover') continue
      await tx.removeSnapshot(name)
      wrote = true
    }
    return wrote
  }

  /**
   * A leftover .part with no live job (11.2): renamed to .md with its meta, made active, step review; a .part with no
   * text is removed and the step goes back as Stop says. A drafting step with no .part goes back too.
   */
  private async settleParts(tx: SceneTx, disk: SceneDisk): Promise<boolean> {
    let ix = disk.index
    if (!ix || disk.damaged) return false
    if (ix.approved) {
      // S4 (12.4): an approved scene never drafts. A listed .part is an Update continuity cut before its rename (the
      // rename finishes it, the step stays); an unlisted one is a Reopen or Update continuity that did not finish.
      if (disk.parts.length === 0) return false
      for (const id of disk.parts) {
        if (disk.mdVersions.includes(id) || !ix.versions.some((v) => v.id === id)) await tx.remove(`versions/${id}.part`)
        else await tx.finishPart(id)
      }
      return true
    }
    if (disk.parts.length === 0 && ix.step !== 'drafting') return false
    ix = { ...ix, versions: [...ix.versions] }
    let fileBase = ix.fileBase
    let finished = false
    const rename: string[] = []
    for (const id of disk.parts) {
      if (disk.mdVersions.includes(id)) {
        await tx.remove(`versions/${id}.part`)
        continue
      }
      const t = await readVersionFile(tx.root, tx.sceneId, id)
      const text = t?.text ?? ''
      const listed = ix.versions.some((v) => v.id === id)
      // Only a .part with no text is removed; one past the 100-version limit is kept too (text is never deleted).
      if (text.trim() === '' && !listed) {
        await tx.remove(`versions/${id}.part`)
        continue
      }
      if (!listed) ix.versions.push(partMeta(ix, id, text, tx.now()))
      rename.push(id)
      ix.activeVersion = id
      finished = true
      if (fileBase === null) fileBase = (await tx.sceneFile()).hash
    }
    // Stop's rule (11.3): with no text, back to the plan for a first draft, else review with the previous version.
    const step = finished ? 'review' : ix.step === 'drafting' ? (ix.versions.length > 0 ? 'review' : 'plan') : ix.step
    // The index lists the versions first, then the renames: a crash between leaves listed .part files, settled again
    // by the next changing call, never a .md the index does not know.
    await tx.writeIndex({ ...ix, fileBase, step })
    for (const id of rename) await tx.finishPart(id)
    return true
  }

  // -------------------------------------------------------------------------------------------
  // The changing calls
  // -------------------------------------------------------------------------------------------

  /**
   * One changing call: a scene step that settles leftovers first (only while no live job owns the scene), then reads
   * fresh facts and runs `fn` (its checks and writes in the same step). Then the view, and guided:sceneChanged.
   */
  /**
   * One changing scene step: settle leftovers, then check, then write (11.2). `ownApproval` is Approve's own
   * approval in flight between its steps: it is not a leftover, so it is not settled here (the whole Approve runs on
   * the ipc queue, so no other call or first-read settle runs between its steps).
   */
  private async change(folder: string, sceneId: string, fn: (c: StepCtx) => Promise<Outcome>, ownApproval?: string, tried?: RecordTried, byJob = false): Promise<GuidedSceneResult> {
    if (!validSceneId(sceneId)) return { ok: false, reason: 'error', error: GUIDED_SCENE_BAD_ID_MESSAGE }
    if (!byJob) {
      const prefix = `${folder}\u0000${sceneId}\u0000`
      for (const k of this.replayTried) if (k.startsWith(prefix)) this.replayTried.delete(k)
    }
    // S4 (12.8): with an enabled recorder, the leftover intent is settled and pending recordings are tried before the
    // call's own step (the recorder is called between steps, never inside one). Not enabled: nothing changes. A call
    // given no `tried` is an action of its own.
    // 0.56.0: an intent settled there is a write of this call (guided:sceneChanged is sent even when the call's own
    // step then finds nothing to do).
    const settled = { wrote: false }
    if (ownApproval === undefined && this.recorder.enabled) await this.settleRecordings(folder, sceneId, false, tried ?? new Set(), settled).catch(() => undefined)
    let wrote = settled.wrote
    let outcome: Outcome
    try {
      outcome = await this.d.store.scene(folder, sceneId, async (tx) => {
        const live = this.live(folder, sceneId)
        if (!live) {
          const first = await tx.read()
          const own = ownApproval !== undefined && first.index?.approving?.approvalId === ownApproval
          if (!own && (await this.settleApproving(tx, first))) wrote = true
          if (await this.settleParts(tx, wrote ? await tx.read() : first)) wrote = true
          if (await this.settleSnapshots(tx, await tx.read())) wrote = true
        }
        const disk = await tx.read()
        const file = await tx.sceneFile()
        // S4 facts (12.2): Changed since approval, the Editor's unsaved edits of the file, and the size check.
        const ap = disk.index?.approved ?? null
        const fileChanged = !!ap && file.hash !== ap.fileHash
        let journal = false
        if (fileChanged) {
          // Unsaved edits that cannot be read are there all the same, so they count.
          journal = await readJournal(tx.root, `manuscript/${tx.ref.file}`).then(
            (j) => !!j && lf(j.text) !== file.text,
            () => true
          )
        }
        const rec = disk.continuityDamaged ? null : disk.continuity
        const recId = disk.index ? recordApprovalId(disk.index) : null
        const carryRefused = (disk.index?.reopened || fileChanged) && rec && rec.approvalId === recId ? carryPlan(rec).refused : null
        const ctx: StepCtx = {
          tx,
          disk,
          file,
          live,
          check: (action) => {
            const r = checkSceneAction(
              {
                index: disk.index,
                damaged: disk.damaged,
                fileWords: wordCount(file.text),
                pendingChange: disk.change !== null,
                continuity: continuityStatusOf(disk.index, disk.continuityDamaged ? null : disk.continuity),
                staleBasis: false,
                fileChanged,
                journal,
                carryRefused
              },
              action,
              !!live
            )
            if (r.ok) return null
            if (r.reason === 'conflict') return { kind: 'conflict', cause: r.cause, message: r.message, canForce: false }
            if (r.reason === 'stale') return { kind: 'stale', message: r.message }
            return { kind: r.reason, message: r.message }
          }
        }
        const o = await fn(ctx)
        if (o.kind === 'ok' && !o.noop) wrote = true
        return o
      })
    } catch (e) {
      if (wrote) await this.emit(folder, sceneId)
      if (isGone(e)) return { ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }
      return { ok: false, reason: 'error', error: errText(e) }
    }
    if (wrote) await this.emit(folder, sceneId)
    return this.result(folder, sceneId, outcome)
  }

  /** An outcome as the channel's result, with the fresh view where the result carries one. */
  private async result(folder: string, sceneId: string, o: Outcome): Promise<GuidedSceneResult> {
    switch (o.kind) {
      case 'busy':
      case 'damaged':
        return { ok: false, reason: o.kind, message: o.message }
      case 'gone':
        return { ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }
      case 'error':
        return { ok: false, reason: 'error', error: o.error }
    }
    let view: GuidedSceneView
    try {
      view = await this.view(folder, sceneId, false)
    } catch (e) {
      if (isGone(e)) return { ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }
      return { ok: false, reason: 'error', error: errText(e) }
    }
    switch (o.kind) {
      case 'ok':
        return { ok: true, view, job: null, warnings: o.warnings }
      case 'stale':
        return { ok: false, reason: 'stale', message: o.message ?? GUIDED_SCENE_STALE_MESSAGE, view }
      case 'conflict':
        return { ok: false, reason: 'conflict', cause: o.cause, message: o.message, view, ...(o.disk ? { disk: o.disk } : {}), canForce: o.canForce }
    }
  }

  /** Edit on the plan card (savePlan): a plan file `edit`, made active. */
  savePlan(folder: string, sceneId: string, basePlanId: unknown, rawPlan: unknown): Promise<GuidedSceneResult> {
    let plan: GuidedScenePlan
    try {
      plan = checkPlan(rawPlan)
    } catch (e) {
      return Promise.resolve({ ok: false, reason: 'error', error: errText(e) })
    }
    return this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check('savePlan')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      if (basePlanId !== ix.activePlan || !disk.plan) return { kind: 'stale' }
      if (ix.plans.length >= GUIDED_SCENE_LIMITS.plans) return { kind: 'error', error: 'This scene has 60 plans. Write it, or remove some in its guided folder.' }
      const file: GuidedScenePlanFile = { id: newGuidedId('p'), at: tx.now(), from: 'edit', jobId: null, modelId: null, roundIds: [...disk.plan.roundIds], note: '', plan, basis: disk.plan.basis, warnings: [] }
      const ok = parseScenePlanFile(serializeSceneJson(file), file.id)
      if ('damaged' in ok) return { kind: 'error', error: ok.damaged }
      await tx.writePlan(file)
      await tx.writeIndex({ ...ix, plans: [...ix.plans, { id: file.id, at: file.at, from: 'edit' }], activePlan: file.id })
      return { kind: 'ok', warnings: [] }
    })
  }

  /** Edit, Save as a new version (saveVersion). */
  saveVersion(folder: string, sceneId: string, baseVersionId: unknown, rawText: unknown): Promise<GuidedSceneResult> {
    if (typeof rawText !== 'string') return Promise.resolve({ ok: false, reason: 'error', error: 'The text is missing.' })
    // A byte order mark at the start is not kept when the file is read back: the saved hash would never match the text.
    const text = lf(rawText).replace(/^\uFEFF+/, '')
    if (text.length > GUIDED_SCENE_LIMITS.versionChars) return Promise.resolve({ ok: false, reason: 'error', error: 'A version can hold at most 200,000 characters.' })
    return this.change(folder, sceneId, async ({ tx, disk, file, check }) => {
      const refused = check('saveVersion')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      if (!readableVersion(disk, baseVersionId)) return { kind: 'stale' }
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const id = newGuidedId('v')
      await tx.stagePart(id, text)
      const meta = versionMeta(id, 'edit', text, tx.now(), { parent: baseVersionId as string })
      await this.listThenRename(tx, { ...ix, versions: [...ix.versions, meta], activeVersion: id, fileBase: ix.fileBase ?? file.hash }, id)
      return { kind: 'ok', warnings: [] }
    })
  }

  /** Show another version (selectVersion). */
  selectVersion(folder: string, sceneId: string, versionId: unknown): Promise<GuidedSceneResult> {
    return this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check('selectVersion')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      if (!readableVersion(disk, versionId)) return { kind: 'stale' }
      if (ix.activeVersion === versionId) return { kind: 'ok', warnings: [], noop: true }
      await tx.writeIndex({ ...ix, activeVersion: versionId as string })
      return { kind: 'ok', warnings: [] }
    })
  }

  /** Accept some of a change's edits, or reject it all (decideChange). */
  async decideChange(folder: string, sceneId: string, changeId: unknown, accepted: unknown): Promise<GuidedSceneResult> {
    if (!Array.isArray(accepted) || accepted.some((n) => typeof n !== 'number' || !Number.isInteger(n) || n < 0)) {
      return Promise.resolve({ ok: false, reason: 'error', error: 'The accepted edits must be a list of numbers.' })
    }
    // 0.56.0 (12.8): a recorded part change's outcome is linked in the decide step and appended after it.
    const training = this.d.training ?? null
    let decided: Awaited<ReturnType<GuidedTraining['decided']>> = null
    const r = await this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check('decideChange')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      const ch = disk.change
      if (!ch || ch.id !== changeId || ch.baseVersionId !== ix.activeVersion || !readableVersion(disk, ch.baseVersionId)) return { kind: 'stale' }
      const picks = [...new Set(accepted as number[])].sort((a, b) => a - b)
      if (picks.some((n) => n >= ch.edits.length)) return { kind: 'error', error: 'An accepted edit is not part of this change.' }
      if (picks.length === 0) {
        await tx.remove(`changes/${ch.id}.json`)
        await tx.writeIndex(ix)
        if (training && ch.kind === 'part') decided = await training.decided(tx, { changeId: ch.id, kind: 'part', versionId: null, region: null, replaced: '' })
        return { kind: 'ok', warnings: [] }
      }
      const base = await readVersionFile(tx.root, sceneId, ch.baseVersionId)
      if (!base || base.part || guidedTextHash(base.text) !== ch.baseTextHash) return { kind: 'stale' }
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const text = applyParagraphEdits(base.text, picks.map((n) => ch.edits[n]))
      if (text.length > GUIDED_SCENE_LIMITS.versionChars) return { kind: 'error', error: 'A version can hold at most 200,000 characters.' }
      const id = newGuidedId('v')
      await tx.stagePart(id, text)
      await tx.remove(`changes/${ch.id}.json`)
      const meta = versionMeta(id, ch.kind === 'part' ? 'part' : 'change', text, tx.now(), { parent: ch.baseVersionId, note: ch.note, modelId: ch.modelId })
      await this.listThenRename(tx, { ...ix, versions: [...ix.versions, meta], activeVersion: id }, id)
      if (training && ch.kind === 'part' && ch.edits.length === 1) {
        // Where the new text sits in the new version, and the base text it replaced (12.8 table).
        const e = ch.edits[0]
        const added = e.newText.replace(/\r\n/g, '\n')
        decided = await training.decided(tx, { changeId: ch.id, kind: 'part', versionId: id, region: { start: e.from, end: e.from + added.length }, replaced: base.text.slice(e.from, e.to) })
      }
      return { kind: 'ok', warnings: [] }
    })
    // Between steps (never inside one): the outcome line. Never fails the call.
    const done = decided as Awaited<ReturnType<GuidedTraining['decided']>>
    if (training && done) await training.afterDecided(done)
    return r
  }

  /**
   * Review the text it has / Use the file's text (importFile): a version `file` from the scene file, made active, step
   * review; `fileBase` becomes the file's byte hash (11.1), so a version edited from it approves without a conflict.
   */
  importFile(folder: string, sceneId: string, fileHash: unknown): Promise<GuidedSceneResult> {
    if (typeof fileHash !== 'string') return Promise.resolve({ ok: false, reason: 'error', error: 'The file hash is missing.' })
    return this.change(folder, sceneId, async ({ tx, disk, file, check }) => {
      const ix = disk.index
      const fresh = !ix || (ix.step === 'questions' && ix.rounds.length === 0 && ix.plans.length === 0 && ix.versions.length === 0)
      const refused = check(fresh ? 'reviewFileText' : 'saveVersion')
      if (refused) return refused
      if (file.hash !== fileHash) {
        return { kind: 'conflict', cause: 'file', message: 'The scene file was changed since it was shown.', disk: { hash: file.hash, words: wordCount(file.text), text: file.text }, canForce: false }
      }
      if (file.readOnly) return { kind: 'error', error: GUIDED_SCENE_NOT_UTF8_MESSAGE }
      if (wordCount(file.text) === 0) return { kind: 'error', error: 'The scene file has no text.' }
      if (file.text.length > GUIDED_SCENE_LIMITS.versionChars) return { kind: 'error', error: 'A version can hold at most 200,000 characters.' }
      const base = ix ?? newSceneIndex(sceneId, 'review', tx.now())
      if (base.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const id = newGuidedId('v')
      await tx.stagePart(id, file.text)
      const meta = versionMeta(id, 'file', file.text, tx.now())
      await this.listThenRename(tx, { ...base, step: 'review', versions: [...base.versions, meta], activeVersion: id, fileBase: file.hash }, id)
      return { kind: 'ok', warnings: [] }
    })
  }

  /** Change the plan (backToPlan): review → plan, versions kept. */
  backToPlan(folder: string, sceneId: string, versionId: unknown): Promise<GuidedSceneResult> {
    return this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check('backToPlan')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      if (ix.activeVersion !== versionId) return { kind: 'stale' }
      await tx.writeIndex({ ...ix, step: 'plan' })
      return { kind: 'ok', warnings: [] }
    })
  }

  /**
   * Write this scene, step 1 (11.3): the plan's fields go to the outline with expect = what the screen showed. Phase 1
   * stops there (step 2, planSaved and the draft job, comes with the jobs in phase 2): the scene stays at the plan step.
   */
  async writeScene(folder: string, sceneId: string, planId: unknown, shown: unknown): Promise<GuidedSceneResult> {
    const sh = shown as GuidedOutlineShown | null
    if (
      !sh ||
      typeof sh.beats !== 'string' ||
      !(sh.pov === null || typeof sh.pov === 'string') ||
      !Array.isArray(sh.present) ||
      sh.present.some((x) => typeof x !== 'string') ||
      !(sh.targetWords === null || typeof sh.targetWords === 'number')
    ) {
      return { ok: false, reason: 'error', error: 'What the screen showed is missing.' }
    }
    let values = null as GuidedOutlineShown | null
    const tried: RecordTried = new Set()
    const first = await this.change(folder, sceneId, async ({ disk, check }) => {
      const refused = check('writeScene')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      if (planId !== ix.activePlan || !disk.plan || disk.plan.id !== planId) return { kind: 'stale' }
      values = outlineValuesOf(disk.plan.plan)
      return { kind: 'ok', warnings: [], noop: true }
    }, undefined, tried)
    if (!first.ok || values === null) return first
    const v = values as GuidedOutlineShown
    const st = await this.d.novel.projectState(folder)
    const bible = new Set(st.bible.map((e) => e.id))
    const ops: OutlineOp[] = [
      { op: 'setScene', sceneId, field: 'beats', value: v.beats },
      { op: 'setScene', sceneId, field: 'pov', value: v.pov !== null && bible.has(v.pov) ? v.pov : null },
      { op: 'setScene', sceneId, field: 'present', value: v.present.filter((id) => bible.has(id)) },
      { op: 'setScene', sceneId, field: 'targetWords', value: v.targetWords }
    ]
    const expect: OutlineExpect[] = [
      { scene: sceneId, field: 'beats', value: sh.beats },
      { scene: sceneId, field: 'pov', value: sh.pov },
      { scene: sceneId, field: 'present', value: sh.present },
      { scene: sceneId, field: 'targetWords', value: sh.targetWords }
    ]
    try {
      await this.d.novel.outlinePatch(folder, ops, expect)
    } catch (e) {
      if (e instanceof OutlineConflictError || (e instanceof Error && e.name === 'OutlineConflictError')) {
        if (/no longer in the outline/.test(errText(e))) return { ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }
        return this.result(folder, sceneId, { kind: 'conflict', cause: 'outline', message: errText(e), canForce: false })
      }
      return { ok: false, reason: 'error', error: errText(e) }
    }
    // ---- 2. planSaved (what the outline now holds), step drafting and the draft job (sceneRuns.ts).
    const jobs = this.d.jobs?.() ?? null
    if (!jobs) return this.result(folder, sceneId, { kind: 'ok', warnings: ['The plan was saved to the outline.'] })
    const stored: GuidedOutlineShown = { beats: v.beats, pov: v.pov !== null && bible.has(v.pov) ? v.pov : null, present: v.present.filter((id) => bible.has(id)), targetWords: v.targetWords }
    return jobs.startDraft(folder, sceneId, planId as string, stored, tried)
  }

  /**
   * Approve (11.5, steps 1 to 5; 12.4 for a reopened scene). A reopened scene's old record is settled first, then the
   * size check; the intent carries `previous` and, when Recording is on, `record`.
   */
  async approve(folder: string, sceneId: string, versionId: unknown, textHash: unknown, force: boolean): Promise<GuidedSceneResult> {
    if (!validGuidedId('v', versionId) || typeof textHash !== 'string') return { ok: false, reason: 'error', error: 'The version to approve is missing.' }
    // ---- 0. a reopened scene: the old record settles before anything of the approval (12.4).
    const pre = await this.d.store.readScene(folder, sceneId).catch(() => null)
    const tried: RecordTried = new Set()
    let oldWarnings: string[] = []
    if (pre?.index?.reopened) {
      const s = await this.settleOldRecord(folder, sceneId, tried)
      if (s.refused) return s.refused
      oldWarnings = s.warnings
    }
    const ret = (r: GuidedSceneResult): GuidedSceneResult => this.withWarnings(r, oldWarnings)
    const recordOn = this.recordingOn(folder)
    // ---- 1. record the intent
    let intent = null as { approvalId: string; text: string; baseHash: string; file: string } | null
    const first = await this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const ix = disk.index
      if (ix?.approved) {
        if (ix.approved.versionId === versionId && ix.approved.textHash === textHash) return { kind: 'ok', warnings: [], noop: true }
        return { kind: 'stale' }
      }
      const refused = check('approve')
      if (refused) return refused
      const meta = readableVersion(disk, versionId)
      if (!meta || meta.textHash !== textHash) return { kind: 'stale' }
      const v = await readVersionFile(tx.root, sceneId, versionId)
      if (!v || v.part || guidedTextHash(v.text) !== textHash) return { kind: 'stale' }
      this.crash('beforeApproving')
      const approvalId = newGuidedId('a')
      const baseHash = (ix as GuidedSceneIndex).fileBase ?? ''
      const at = tx.now()
      const approving: GuidedApproving = {
        approvalId,
        versionId,
        textHash,
        baseHash,
        at,
        ...(ix?.reopened ? { previous: ix.reopened.approval.id } : {}),
        ...(recordOn ? { record: newApprovalRecord(at) } : {})
      }
      await tx.writeIndex({ ...(ix as GuidedSceneIndex), approving })
      intent = { approvalId, text: v.text, baseHash, file: tx.ref.file }
      return { kind: 'ok', warnings: [] }
    }, undefined, tried)
    if (!first.ok || intent === null) return ret(first)
    const it = intent as { approvalId: string; text: string; baseHash: string; file: string }
    this.crash('afterApproving')
    // ---- 2. the manuscript (saveFile's own file step)
    let saved: NovelSaveResult
    try {
      saved = await this.d.novel.saveFile({ folder, path: `manuscript/${it.file}`, text: it.text, baseHash: it.baseHash, snapshot: true, refuseIfJournal: true, force })
    } catch (e) {
      saved = { ok: false, reason: 'error', error: errText(e) }
    }
    let fileHash: string | null = null
    let fail: Outcome | null = null
    if (saved.ok) fileHash = saved.hash
    else if (saved.reason === 'conflict' && lf(saved.diskText) === it.text) fileHash = saved.diskHash
    else if (saved.reason === 'conflict') {
      fail = { kind: 'conflict', cause: 'file', message: GUIDED_APPROVE_FILE_MESSAGE, disk: { hash: saved.diskHash, words: wordCount(saved.diskText), text: saved.diskText }, canForce: true }
    } else if (saved.reason === 'journal') fail = { kind: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE, canForce: false }
    else if (saved.reason === 'readOnly') fail = { kind: 'error', error: GUIDED_SCENE_NOT_UTF8_MESSAGE }
    else if (saved.reason === 'blocked') fail = { kind: 'error', error: 'The project is read-only, so the scene was not approved.' }
    else fail = { kind: 'error', error: 'error' in saved ? saved.error : 'The scene file was not saved.' }
    if (fail || fileHash === null) {
      // Clear our approving (a scene that went meanwhile answers gone; its leftover settles after a restore).
      const cleared = await this.change(folder, sceneId, async ({ tx, disk }) => {
        const ix = disk.index
        if (ix?.approving?.approvalId === it.approvalId) {
          if (isS4Intent(ix.approving)) await this.clearIntent(tx, disk)
          else await tx.writeIndex({ ...ix, approving: null })
          return { kind: 'ok', warnings: [] }
        }
        return { kind: 'ok', warnings: [], noop: true }
      }, it.approvalId)
      if (!cleared.ok && cleared.reason === 'gone') return ret(cleared)
      return ret(await this.result(folder, sceneId, fail ?? { kind: 'error', error: 'The scene file was not saved.' }))
    }
    const hash: string = fileHash
    this.crash('afterManuscript')
    // ---- 3. mark it approved: (snapshot), the record, (1b), then the index (one scene step)
    let warnings: string[] = []
    const third = await this.change(folder, sceneId, async ({ tx, disk }) => {
      const ix = disk.index
      if (ix?.approved?.id === it.approvalId) return { kind: 'ok', warnings: [], noop: true }
      if (!ix || ix.approving?.approvalId !== it.approvalId) return { kind: 'stale' }
      warnings = await this.finishApproval(tx, disk, ix, ix.approving, hash)
      return { kind: 'ok', warnings: [] }
    }, it.approvalId)
    if (!third.ok) return ret(third)
    this.crash('afterApproved')
    return this.afterApproved(folder, sceneId, it.approvalId, [...oldWarnings, ...warnings], tried)
  }

  /** Approve steps 4 to 6 (11.5, 12.4): the scene's status, the continuity job (with `then`), the recording. */
  private async afterApproved(folder: string, sceneId: string, approvalId: string, warnings0: string[], tried: RecordTried): Promise<GuidedSceneResult> {
    const warnings = [...warnings0]
    // ---- 4. the scene's status (a failure is only a warning)
    try {
      const st = await this.d.novel.projectState(folder)
      const f = findScene(st.outline, sceneId)
      if (f && (f.scene.status === 'idea' || f.scene.status === 'beats')) {
        await this.d.novel.outlinePatch(folder, [{ op: 'setScene', sceneId, field: 'status', value: 'draft' }], [{ scene: sceneId, field: 'status', value: f.scene.status }])
      }
    } catch (e) {
      warnings.push(`The scene's status was not changed: ${errText(e)}`)
    }
    // ---- 6. (between steps) the recording of this approval, when it has an entry.
    if (this.recorder.enabled) warnings.push(...(await this.settleRecordings(folder, sceneId, false, tried).catch(() => [])))
    // ---- 5. continuity: the job starts (its run is not awaited), with the next scene's questions or plan as `then`
    // when the setup asks for them. A job that cannot start now leaves the record `waiting` (Save continuity now).
    const jobs = this.d.jobs?.() ?? null
    if (jobs) {
      // The next scene as the screens show it (nextScene: the first scene not approved, blank chapters skipped, none
      // after a damaged scene); never this scene itself.
      let next: string | null = null
      try {
        const n = (await this.list(folder)).next
        next = n && n.sceneId !== sceneId ? n.sceneId : null
      } catch {
        next = null
      }
      const then = await jobs.thenFor(folder, next).catch(() => null)
      const started = await jobs.startContinuity(folder, sceneId, approvalId, then, tried)
      if (started.ok) return { ...started, warnings: [...warnings, ...started.warnings] }
      warnings.push(`Continuity did not start: ${'message' in started ? started.message : started.error} Use Save continuity now.`)
    }
    return this.result(folder, sceneId, { kind: 'ok', warnings })
  }

  // -------------------------------------------------------------------------------------------
  // S4: Reopen, Cancel reopen, Update continuity (12.4) and the settles before them
  // -------------------------------------------------------------------------------------------

  /**
   * The old record's settle (12.4), in its own steps before an approval that supersedes it: the leftover intent, the
   * pending recordings (one try each, then failed), every open Undo / Edit op, then the reconcile of its planned
   * items against the novel (nothing is applied), whatever the record's status or runId. A record whose run is no
   * live job ends there (runId null). With a live job nothing is done: the call's own check answers busy.
   * Only a failed read or write refuses (busy, nothing of the approval written). Returns the refusal, or null.
   */
  private async settleOldRecord(folder: string, sceneId: string, tried: RecordTried): Promise<{ refused: GuidedSceneResult | null; warnings: string[] }> {
    const warnings: string[] = []
    const refuse = (why: string): { refused: GuidedSceneResult; warnings: string[] } => ({ refused: this.withWarnings({ ok: false, reason: 'busy', message: guidedOldRecordUnsettledMessage(why) }, warnings), warnings })
    try {
      if (this.live(folder, sceneId)) return { refused: null, warnings } // the call's own check answers busy
      // The leftover intent first (its own step).
      const settled = { wrote: false }
      settled.wrote = await this.d.store.scene(folder, sceneId, async (tx) => {
        if (this.live(folder, sceneId)) return false
        return this.settleApproving(tx, await tx.read())
      })
      if (this.recorder.enabled) warnings.push(...(await this.settleRecordings(folder, sceneId, true, tried, settled).catch(() => [] as string[])))
      // 0.56.0: a settled intent is a write: the other screens hear of it now, whether or not the call then writes or
      // is refused (an extra guided:sceneChanged only makes them read the scene again).
      if (settled.wrote) await this.emit(folder, sceneId)
      // 1. the open ops, 2. read again, 3. reconcile, 4. read again, 5. decide.
      const disk = await this.d.store.readScene(folder, sceneId)
      const ix = disk.index
      const recId = ix ? recordApprovalId(ix) : null
      const rec = disk.continuityDamaged ? null : disk.continuity
      if (!ix || !rec || !recId || rec.approvalId !== recId) return { refused: null, warnings }
      for (const item of rec.items) if (item.pending) await this.settleItem(folder, sceneId, recId, item.id)
      if (this.live(folder, sceneId)) return { refused: null, warnings }
      await reconcilePlanned({ folder, sceneId, approvalId: recId, store: this.d.store }, { finishRun: true })
      // Decide: the record must hold no open op (the settle always concludes; one left means a write failed). Its
      // status and runId are not read: a blocked, stopped, failed or crashed record is superseded alike, its planned
      // items proven not applied (12.5 never applies them).
      const after = await this.d.store.readScene(folder, sceneId)
      const rec2 = after.continuityDamaged ? null : after.continuity
      if (rec2 && rec2.approvalId === recId && rec2.items.some((i) => i.pending)) return refuse('an Undo or Edit is still open')
      return { refused: null, warnings }
    } catch (e) {
      if (isGone(e)) return { refused: this.withWarnings({ ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }, warnings), warnings }
      return refuse(errText(e).trim() || 'a file could not be read or written')
    }
  }

  /** Adds the old record's settle warnings to a call's result, refused or not (a refused result's `warnings`). */
  private withWarnings(r: GuidedSceneResult, warnings: string[]): GuidedSceneResult {
    if (warnings.length === 0) return r
    const own = r.warnings ?? []
    return { ...r, warnings: [...warnings, ...own.filter((w) => !warnings.includes(w))] }
  }

  /**
   * The pending recording entries of a scene (12.8), each tried once with the recorder between steps. `supersede`:
   * the try before a Reopen, Update continuity or Approve after Reopen (one that still fails becomes failed). An entry
   * whose approval the index does not name belongs to a cleared intent and is dropped. Returns warnings.
   */
  private async settleRecordings(folder: string, sceneId: string, supersede: boolean, tried: RecordTried, out?: { wrote: boolean }): Promise<string[]> {
    if (!this.recorder.enabled) return []
    const warnings: string[] = []
    // The leftover intent first, so an approval it finishes gets its entry before the tries.
    const settledIntent = await this.d.store.scene(folder, sceneId, async (tx) => {
      if (this.live(folder, sceneId)) return false
      return this.settleApproving(tx, await tx.read())
    })
    if (settledIntent && out) out.wrote = true
    const disk = await this.d.store.readScene(folder, sceneId)
    const ix = disk.index
    if (!ix || disk.damaged) return warnings
    const named = namedApprovals(ix)
    const t0 = await this.d.store.scene(folder, sceneId, async (tx) => {
      const t = await tx.readTraining()
      if (!t.file) return null
      const cur = (await tx.read()).index
      if (!cur || cur.approving) return t.file
      const keep = namedApprovals(cur)
      const dropped = Object.keys(t.file.approvals).filter((id) => !keep.has(id))
      if (dropped.length === 0) return t.file
      const approvals = { ...t.file.approvals }
      for (const id of dropped) delete approvals[id]
      return tx.writeTraining({ ...t.file, approvals })
    })
    if (!t0) return warnings
    for (const [approvalId, entry] of Object.entries(t0.approvals)) {
      if (entry.state !== 'pending' || !named.has(approvalId)) continue
      // One try per action: the calls one action makes (step 6, then the continuity start's own step) do not each
      // spend one of the entry's three tries. The supersede try always runs, once per action.
      if (supersede ? tried.has(`supersede:${approvalId}`) : tried.has(approvalId)) continue
      tried.add(approvalId)
      if (supersede) tried.add(`supersede:${approvalId}`)
      let result: GuidedRecordTry
      try {
        result = await this.recorder.writeApproval({ folder, sceneId, approvalId, entry })
      } catch {
        result = 'retry'
      }
      // 0.56.0: 'wait' (a live job of the scene may still confirm the line's requests) spends no try.
      if (result === 'wait' && !supersede) continue
      await this.d.store.scene(folder, sceneId, async (tx) => {
        const t = await tx.readTraining()
        const cur = t.file?.approvals[approvalId]
        if (!t.file || !cur || cur.state !== 'pending' || cur.choiceId !== entry.choiceId) return
        const r = applyRecordTry(cur, result, supersede)
        if (r.warn && !warnings.includes(GUIDED_RECORD_FAILED_WARNING)) warnings.push(GUIDED_RECORD_FAILED_WARNING)
        await tx.writeTraining({ ...t.file, approvals: { ...t.file.approvals, [approvalId]: r.entry } })
      })
    }
    return warnings
  }

  /** Reopen (12.4): back to Review on the approved version, or on the file's text as a new version when it changed. */
  async reopen(folder: string, sceneId: string, approvalId: unknown, fileHash: unknown): Promise<GuidedSceneResult> {
    if (!validGuidedId('a', approvalId) || typeof fileHash !== 'string') return { ok: false, reason: 'error', error: 'The approval is missing.' }
    const tried: RecordTried = new Set()
    const settled = await this.settleOldRecord(folder, sceneId, tried)
    if (settled.refused) return settled.refused
    const r = await this.change(folder, sceneId, async ({ tx, disk, file, check }) => {
      const refused = check('reopen')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      const ap = ix.approved
      if (!ap || ap.id !== approvalId || file.hash !== fileHash) return { kind: 'stale' }
      if (file.readOnly) return { kind: 'error', error: GUIDED_SCENE_NOT_UTF8_MESSAGE }
      const now = tx.now()
      const base: GuidedSceneIndex = { ...ix, reopened: { approval: ap, at: now }, approved: null, step: 'review', activeVersion: ap.versionId, fileBase: ap.fileHash }
      if (file.hash === ap.fileHash) {
        await tx.writeIndex(base)
        return { kind: 'ok', warnings: [] }
      }
      // A missing or empty file: nothing to keep; Approve writes the approved text back.
      if (!file.exists || file.text.trim() === '') {
        await tx.writeIndex({ ...base, fileBase: file.hash })
        return { kind: 'ok', warnings: [] }
      }
      if (file.readOnly) return { kind: 'error', error: GUIDED_SCENE_NOT_UTF8_MESSAGE }
      if (file.text.length > GUIDED_SCENE_LIMITS.versionChars) return { kind: 'error', error: 'A version can hold at most 200,000 characters.' }
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const id = newGuidedId('v')
      await tx.stagePart(id, file.text)
      this.crash('partStaged')
      const meta = versionMeta(id, 'file', file.text, now)
      await this.listThenRename(tx, { ...base, versions: [...ix.versions, meta], activeVersion: id, fileBase: file.hash }, id)
      return { kind: 'ok', warnings: [] }
    }, undefined, tried)
    return this.withWarnings(r, settled.warnings)
  }

  /** Cancel reopen (12.4): the approval comes back as it was; versions made meanwhile stay. */
  cancelReopen(folder: string, sceneId: string, approvalId: unknown): Promise<GuidedSceneResult> {
    if (!validGuidedId('a', approvalId)) return Promise.resolve({ ok: false, reason: 'error', error: 'The approval is missing.' })
    return this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const ix = disk.index
      const refused = check('cancelReopen')
      if (refused) return refused
      if (!ix?.reopened || ix.reopened.approval.id !== approvalId) return { kind: 'stale' }
      await tx.writeIndex({ ...ix, approved: ix.reopened.approval, reopened: null, step: 'approved' })
      return { kind: 'ok', warnings: [] }
    })
  }

  /**
   * Update continuity (12.4): the changed file becomes a version with the intent `kind: 'update'` (one step), then
   * 3.0, 3.1, 1b and 3.2 with fileHash = the file's hash, then the rerun job. No manuscript write.
   */
  async updateContinuity(folder: string, sceneId: string, approvalId: unknown, fileHash: unknown): Promise<GuidedSceneResult> {
    if (!validGuidedId('a', approvalId) || typeof fileHash !== 'string') return { ok: false, reason: 'error', error: 'The approval is missing.' }
    const tried: RecordTried = new Set()
    const settled = await this.settleOldRecord(folder, sceneId, tried)
    if (settled.refused) return settled.refused
    const recordOn = this.recordingOn(folder)
    let newId: string | null = null
    const first = await this.change(folder, sceneId, async ({ tx, disk, file, check }) => {
      const ix = disk.index as GuidedSceneIndex | null
      const ap = ix?.approved
      if (!ix || !ap || ap.id !== approvalId || file.hash !== fileHash || file.hash === ap.fileHash) {
        const refused = check('updateContinuity')
        return refused && refused.kind !== 'stale' ? refused : { kind: 'stale' }
      }
      if (!file.exists || file.text.trim() === '') return { kind: 'stale', message: GUIDED_UPDATE_EMPTY_MESSAGE }
      const refused = check('updateContinuity')
      if (refused) return refused
      if (file.readOnly) return { kind: 'error', error: GUIDED_SCENE_NOT_UTF8_MESSAGE }
      if (file.text.length > GUIDED_SCENE_LIMITS.versionChars) return { kind: 'error', error: 'A version can hold at most 200,000 characters.' }
      if (ix.versions.length >= GUIDED_SCENE_LIMITS.versions) return { kind: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE }
      const id = newGuidedId('v')
      const at = tx.now()
      await tx.stagePart(id, file.text)
      this.crash('partStaged')
      const a: GuidedApproving = {
        approvalId: newGuidedId('a'),
        versionId: id,
        textHash: guidedTextHash(file.text),
        baseHash: file.hash,
        at,
        kind: 'update',
        previous: ap.id,
        ...(recordOn ? { record: newApprovalRecord(at) } : {})
      }
      const meta = versionMeta(id, 'file', file.text, at)
      await this.listThenRename(tx, { ...ix, versions: [...ix.versions, meta], activeVersion: id, approving: a }, id)
      newId = a.approvalId
      return { kind: 'ok', warnings: [] }
    }, undefined, tried)
    if (!first.ok || newId === null) return this.withWarnings(first, settled.warnings)
    const nid = newId as string
    this.crash('afterApproving')
    let warnings: string[] = []
    const third = await this.change(folder, sceneId, async ({ tx, disk }) => {
      const ix = disk.index
      if (ix?.approved?.id === nid) return { kind: 'ok', warnings: [], noop: true }
      if (!ix || ix.approving?.approvalId !== nid) return { kind: 'stale' }
      const a = ix.approving
      // The file is read again in this step, holding the scene file's own lock (the key NovelStore.saveFile and every
      // other in-app manuscript write take; the project chain first, then the file lock, as withFileLocks' rules
      // say). So an in-app save is ordered against this step: before it, the read sees it; after it, the scene shows
      // Changed since approval. Changed since step 1: the update is cleared as the replay's row says (its version
      // stays) and the call answers stale (12.4). An outside program's write between this read and the 3.2 write
      // cannot be locked out: the approval then names the old hash, the scene shows Changed since approval, and
      // Update continuity is offered again.
      return serialized(join(tx.root, 'manuscript', tx.ref.file), async (): Promise<Outcome> => {
        const file = await tx.sceneFile()
        if (file.hash !== a.baseHash) {
          await this.clearIntent(tx, disk)
          return { kind: 'stale', message: 'The scene file was changed again while continuity was being updated. Look at it and try again.' }
        }
        warnings = await this.finishApproval(tx, disk, ix, a, a.baseHash)
        return { kind: 'ok', warnings: [] }
      })
    }, nid)
    if (!third.ok) return this.withWarnings(third, settled.warnings)
    this.crash('afterApproved')
    return this.afterApproved(folder, sceneId, nid, [...settled.warnings, ...warnings], tried)
  }

  /** guided:supersededRecord (12.3): one superseded record, found only through `earlier`. Read only. */
  async supersededRecord(folder: string, sceneId: string, approvalId: unknown): Promise<{ record: GuidedSupersededRecord | null; damaged: string | null }> {
    if (!validSceneId(sceneId)) throw new Error(GUIDED_SCENE_BAD_ID_MESSAGE)
    if (!validGuidedId('a', approvalId)) throw new Error('The approval is missing.')
    const st = await this.d.novel.projectState(folder)
    if (!findScene(st.outline, sceneId)) throw new Error(GUIDED_SCENE_GONE_MESSAGE)
    const disk = await this.d.store.readScene(st.folder, sceneId)
    const e = disk.index?.earlier?.find((x) => x.id === approvalId)
    if (!e || !e.snapshot) return { record: null, damaged: null }
    return readSnapshotFile(st.folder, sceneId, e.id, e.supersededBy)
  }

  /**
   * Stop continuity for this scene (11.5): one write of continuity.json. A damaged record (missing, unreadable or of
   * another approval) is first set aside as continuity.damaged-<time>.json (at most 5 kept) and replaced by an `ended`
   * record with no items; otherwise planned items become abandoned, steps not done become notSaved, status ended.
   */
  async stopContinuity(folder: string, sceneId: string, approvalId: unknown): Promise<GuidedSceneResult> {
    // The planned items it abandons are reconciled first (12.4): one already in the novel is marked saved, keeping
    // its Undo, never abandoned.
    if (validSceneId(sceneId) && validGuidedId('a', approvalId) && !this.live(folder, sceneId)) {
      try {
        await reconcilePlanned({ folder, sceneId, approvalId, store: this.d.store })
      } catch (e) {
        if (isGone(e)) return { ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE }
        return { ok: false, reason: 'error', error: errText(e) }
      }
    }
    return this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check('stopContinuity')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      const ap = ix.approved
      if (!ap || ap.id !== approvalId) return { kind: 'stale' }
      const record = disk.continuityDamaged ? null : disk.continuity
      const status = continuityStatusOf(ix, record)
      if (status === 'damaged') {
        await tx.setDamagedContinuityAside()
        const rec: GuidedContinuityRecord = {
          ...newContinuityRecord(ap.id, ap.versionId, ap.fileHash),
          rev: record?.rev ?? 0,
          status: 'ended',
          steps: { summary: 'notSaved', entries: 'notSaved', state: 'notSaved', chapter: 'notSaved' },
          notes: [GUIDED_CONTINUITY_DAMAGED_MESSAGE]
        }
        await tx.writeContinuity(rec)
        return { kind: 'ok', warnings: [] }
      }
      const r = record as GuidedContinuityRecord
      const steps = { ...r.steps }
      for (const k of Object.keys(steps) as (keyof typeof steps)[]) if (steps[k] !== 'done' && steps[k] !== 'notNeeded') steps[k] = 'notSaved'
      await tx.writeContinuity({
        ...r,
        status: 'ended',
        steps,
        items: r.items.map((i) => (i.status === 'planned' ? { ...i, status: 'abandoned' as const, reason: GUIDED_CONTINUITY_STOPPED_NOTE } : i)),
        notes: r.notes.includes(GUIDED_CONTINUITY_STOPPED_NOTE) ? r.notes : [...r.notes, GUIDED_CONTINUITY_STOPPED_NOTE],
        runId: null
      })
      return { kind: 'ok', warnings: [] }
    })
  }

  // -------------------------------------------------------------------------------------------
  // Undo and Edit of continuity items (11.5): the pending op, the guarded store write, the close
  // -------------------------------------------------------------------------------------------

  undoItem(folder: string, sceneId: string, approvalId: unknown, itemId: unknown, itemRev: unknown): Promise<GuidedSceneResult> {
    return this.itemOp(folder, sceneId, approvalId, itemId, itemRev, 'undo', undefined)
  }

  editItem(folder: string, sceneId: string, approvalId: unknown, itemId: unknown, itemRev: unknown, value: unknown): Promise<GuidedSceneResult> {
    const v = value as GuidedItemEdit | null
    const ok =
      !!v &&
      typeof v === 'object' &&
      ((v.kind === 'text' && typeof v.text === 'string' && v.text.length <= GUIDED_SCENE_LIMITS.note * 4) ||
        (v.kind === 'fact' &&
          (v.value === undefined || typeof v.value === 'string') &&
          (v.entity === undefined || typeof v.entity === 'string') &&
          (v.about === undefined || v.about === null || typeof v.about === 'string') &&
          (v.factKind === undefined || typeof v.factKind === 'string')))
    if (!ok) return Promise.resolve({ ok: false, reason: 'error', error: 'The new value is missing.' })
    return this.itemOp(folder, sceneId, approvalId, itemId, itemRev, 'edit', v as GuidedItemEdit)
  }

  private async itemOp(folder: string, sceneId: string, approvalId: unknown, itemId: unknown, itemRev: unknown, op: 'undo' | 'edit', edit: GuidedItemEdit | undefined): Promise<GuidedSceneResult> {
    if (!validGuidedId('a', approvalId) || !validGuidedId('k', itemId) || typeof itemRev !== 'number') return { ok: false, reason: 'error', error: 'The item is missing.' }
    if (!this.d.items) return { ok: false, reason: 'error', error: 'That is not available yet.' }
    // An op left open by a crash is settled first (11.5 "before the next op on the item").
    const before = await this.d.store.readScene(folder, sceneId).catch(() => null)
    if (before?.continuity?.items.some((i) => i.id === itemId && i.pending)) {
      await this.settleItem(folder, sceneId, approvalId, itemId)
    }
    // ---- 1. write the op down (one action: its two steps share one set of recording tries, 12.8)
    const tried: RecordTried = new Set()
    let pending = null as { item: GuidedContinuityItem; op: GuidedPendingOp } | null
    const first = await this.change(folder, sceneId, async ({ tx, disk, check }) => {
      const refused = check(op === 'undo' ? 'undoItem' : 'editItem')
      if (refused) return refused
      const ix = disk.index as GuidedSceneIndex
      const rec = disk.continuityDamaged ? null : disk.continuity
      // The record's approval: approved, or reopened.approval while reopened (12.2); never a superseded record.
      if (recordApprovalId(ix) !== approvalId || !rec || rec.approvalId !== approvalId) return { kind: 'stale' }
      const item = rec.items.find((i) => i.id === itemId)
      if (!item || item.rev !== itemRev || item.pending) return { kind: 'stale' }
      if (item.status !== 'saved' && item.status !== 'edited') return { kind: 'error', error: op === 'undo' ? 'This item cannot be undone.' : 'This item cannot be edited.' }
      let noop: string | null
      try {
        noop = isNoOpItemChange(item, op, edit)
      } catch (e) {
        return { kind: 'error', error: errText(e) }
      }
      if (noop) return { kind: 'error', error: noop }
      if (op === 'undo' && item.kind === 'entry' && (item.target as { entryId: string | null }).entryId === null) return { kind: 'error', error: 'This entry was not created, so there is nothing to undo.' }
      const p = pendingOpFor(item, op, tx.now(), { ...(edit ? { edit } : {}), ...(op === 'undo' && item.kind === 'entry' ? { trashId: globalThis.crypto.randomUUID() } : {}) })
      await tx.writeContinuity({ ...rec, items: rec.items.map((i) => (i.id === item.id ? { ...i, pending: p } : i)) })
      pending = { item, op: p }
      return { kind: 'ok', warnings: [] }
    }, undefined, tried)
    if (!first.ok || pending === null) return first
    const { item, op: p } = pending as { item: GuidedContinuityItem; op: GuidedPendingOp }
    // ---- 2. the store write, compare-and-set on the item's after
    let refusedMessage: string | null = null
    let entrySettle: GuidedEntryUndoSettle | null = null
    try {
      const r = await this.storeWrite(folder, sceneId, item, p)
      if (r.kind === 'refused') refusedMessage = r.message
      else if (r.kind === 'entryAbsent') entrySettle = r.settle
    } catch (e) {
      // Not known whether it ran: the op stays pending and is settled on the next read or op.
      return { ok: false, reason: 'error', error: errText(e) }
    }
    // ---- 3. close it
    const closed = await this.change(folder, sceneId, async ({ tx, disk }) => {
      const rec = disk.continuityDamaged ? null : disk.continuity
      const cur = rec?.items.find((i) => i.id === item.id)
      if (!rec || !cur?.pending || cur.pending.at !== p.at) return { kind: 'stale' }
      let next: GuidedContinuityItem
      if (refusedMessage !== null) next = { ...cur, pending: null }
      else if (entrySettle && entrySettle.settle === 'changedOutside') next = { ...cur, pending: null, reason: entrySettle.reason }
      else if (entrySettle && entrySettle.settle !== 'ran' && entrySettle.settle !== 'finalize') next = { ...cur, pending: null }
      else next = { ...cur, status: op === 'undo' ? 'undone' : 'edited', after: op === 'edit' ? p.expectAfter : cur.after, rev: cur.rev + 1, reason: null, pending: null }
      // An undone replacing item revives the item it replaced (12.5), in this same write.
      const items = rec.items.map((i) => (i.id === item.id ? next : i))
      await tx.writeContinuity({ ...rec, items: next.status === 'undone' ? restoreAfterUndo(items, next) : items })
      return { kind: 'ok', warnings: [] }
    }, undefined, tried)
    await this.d.announceScenes?.(folder).catch(() => undefined)
    if (refusedMessage !== null) return this.result(folder, sceneId, { kind: 'conflict', cause: 'changed', message: refusedMessage, canForce: false })
    if (entrySettle?.settle === 'changedOutside') return this.result(folder, sceneId, { kind: 'conflict', cause: 'changed', message: entrySettle.reason, canForce: false })
    return closed
  }

  /** Undo and Edit step 2 (11.5 table). 'refused': the compare-and-set failed (nothing was written). */
  private async storeWrite(
    folder: string,
    sceneId: string,
    item: GuidedContinuityItem,
    p: GuidedPendingOp
  ): Promise<{ kind: 'done' } | { kind: 'refused'; message: string } | { kind: 'entryAbsent'; settle: GuidedEntryUndoSettle }> {
    const items = this.d.items as ItemsNovel
    const conflict = (e: unknown): boolean => e instanceof OutlineConflictError || (e instanceof Error && e.name === 'OutlineConflictError')
    if (item.kind === 'summary' || item.kind === 'chapterSummary') {
      const a = p.expectBefore as { summary: string; summaryOf: string }
      const b = p.expectAfter as { summary: string; summaryOf: string }
      const id = item.kind === 'summary' ? (item.target as { sceneId: string }).sceneId : (item.target as { chapterId: string }).chapterId
      const ops: OutlineOp[] =
        item.kind === 'summary'
          ? [
              { op: 'setScene', sceneId: id, field: 'summary', value: b.summary },
              { op: 'setScene', sceneId: id, field: 'summaryOf', value: b.summaryOf }
            ]
          : [
              { op: 'setChapter', chapterId: id, field: 'summary', value: b.summary },
              { op: 'setChapter', chapterId: id, field: 'summaryOf', value: b.summaryOf }
            ]
      const expect: OutlineExpect[] =
        item.kind === 'summary'
          ? [
              { scene: id, field: 'summary', value: a.summary },
              { scene: id, field: 'summaryOf', value: a.summaryOf }
            ]
          : [
              { chapter: id, field: 'summary', value: a.summary },
              { chapter: id, field: 'summaryOf', value: a.summaryOf }
            ]
      try {
        await this.d.novel.outlinePatch(folder, ops, expect)
        return { kind: 'done' }
      } catch (e) {
        if (conflict(e)) return { kind: 'refused', message: GUIDED_SUMMARY_CHANGED_MESSAGE }
        throw e
      }
    }
    if (item.kind === 'stateAdd' || item.kind === 'stateEnd' || item.kind === 'stateEdit') {
      const factId = (item.target as { factId: string }).factId
      let ops: StateOp[]
      if (item.kind === 'stateEnd') ops = [{ op: 'edit', factId, changes: { until: null }, expect: { until: sceneId } }]
      else if (item.kind === 'stateEdit' && p.op === 'undo') {
        // S4 (12.5): back to the earlier run's value, compare-and-set on `after` (no id in expect or changes).
        const { id: _a, ...expect } = p.expectBefore as StateFact
        void _a
        const back = p.expectAfter as StateFact
        ops = [{ op: 'edit', factId, changes: { value: back.value, about: back.about }, expect }]
      } else {
        const { id: _a, ...expect } = p.expectBefore as StateFact
        void _a
        if (p.op === 'undo') ops = [{ op: 'remove', factId, expect }]
        else {
          const { id: _b, ...changes } = p.expectAfter as StateFact
          void _b
          ops = [{ op: 'edit', factId, changes, expect }]
        }
      }
      const res = await items.statePatch(folder, ops)
      if (res.rejected.length > 0) return { kind: 'refused', message: `${GUIDED_FACT_CHANGED_REASON} Edit it instead.` }
      return { kind: 'done' }
    }
    // entry: Undo only (Edit is the wizard).
    const v = item.after as GuidedEntryValue
    const entryId = (item.target as { entryId: string | null }).entryId as string
    try {
      const r = await items.deleteEntry(folder, entryId, { hash: v.hash ?? '', trashId: p.trashId as string })
      if (!r.absent) return { kind: 'done' }
    } catch (e) {
      // Unsaved edits in the Editor keep their own message; a changed entry gets the 11.5 one.
      if (e instanceof Error && e.name === 'EntryGuardError') return { kind: 'refused', message: (e as { kind?: string }).kind === 'journal' ? e.message : guidedEntryChangedMessage(v.name) }
      throw e
    }
    // Absent: the proof decides (a crash between our own steps, or changed outside).
    return { kind: 'entryAbsent', settle: await items.settleGuidedEntryUndo(folder, entryId, p.trashId as string, v.hash ?? '', v.name) }
  }

  /** What the target of an item holds now, in the shape of its before/after (11.5 settle). */
  private async targetNow(folder: string, sceneId: string, item: GuidedContinuityItem): Promise<unknown> {
    const st = await this.d.novel.projectState(folder)
    if (item.kind === 'summary') {
      const s = findScene(st.outline, (item.target as { sceneId: string }).sceneId)?.scene
      return s ? { summary: s.summary, summaryOf: s.summaryOf } : null
    }
    if (item.kind === 'chapterSummary') {
      const c = st.outline.chapters.find((x) => x.id === (item.target as { chapterId: string }).chapterId)
      return c ? { summary: c.summary, summaryOf: c.summaryOf } : null
    }
    const f = st.state?.facts.find((x) => x.id === (item.target as { factId: string }).factId) ?? null
    if (item.kind === 'stateEnd') return f ? { until: f.until } : null
    void sceneId
    return f
  }

  /**
   * Settles an open Undo or Edit (11.5): reads the target (NovelStore's own step), then closes the record in one scene
   * step if the same op is still open. Never takes a destructive step on what it sees, except the entry proof's
   * manifest cleanup, which settleGuidedEntryUndo does under the entry's lock.
   */
  private async settleItem(folder: string, sceneId: string, approvalId: string, itemId: string): Promise<void> {
    if (this.live(folder, sceneId)) return
    const disk = await this.d.store.readScene(folder, sceneId)
    const rec = disk.continuityDamaged ? null : disk.continuity
    const item = rec?.approvalId === approvalId ? rec.items.find((i) => i.id === itemId) : undefined
    const p = item?.pending
    if (!item || !p) return
    let next: (cur: GuidedContinuityItem) => GuidedContinuityItem
    if (item.kind === 'entry') {
      const v = item.after as GuidedEntryValue
      const s = this.d.items ? await this.d.items.settleGuidedEntryUndo(folder, (item.target as { entryId: string | null }).entryId, p.trashId ?? '', v.hash ?? '', v.name) : null
      if (!s) return
      if (s.settle === 'ran' || s.settle === 'finalize') next = (cur) => ({ ...cur, status: 'undone', rev: cur.rev + 1, reason: null, pending: null })
      else if (s.settle === 'changedOutside') next = (cur) => ({ ...cur, pending: null, reason: s.reason })
      else next = (cur) => ({ ...cur, pending: null })
    } else {
      const s = settlePendingOp(p, await this.targetNow(folder, sceneId, item))
      if (s.settle === 'notRun') next = (cur) => ({ ...cur, pending: null })
      else if (s.settle === 'displayOnly') {
        next = (cur) => ({ ...cur, status: p.op === 'undo' ? 'undone' : 'edited', after: p.op === 'edit' ? p.expectAfter : cur.after, rev: cur.rev + 1, reason: s.note, pending: null })
      } else next = (cur) => ({ ...cur, pending: null, reason: s.reason })
    }
    const wrote = await this.d.store.scene(folder, sceneId, async (tx) => {
      if (this.live(folder, sceneId)) return false
      const d = await tx.read()
      const r = d.continuityDamaged ? null : d.continuity
      const cur = r?.items.find((i) => i.id === itemId)
      if (!r || !cur?.pending || cur.pending.at !== p.at) return false
      const closed = next(cur)
      const items = r.items.map((i) => (i.id === itemId ? closed : i))
      // A settled Undo of a replacing item revives the item it replaced, in the same write (12.5).
      await tx.writeContinuity({ ...r, items: closed.status === 'undone' && cur.status !== 'undone' ? restoreAfterUndo(items, closed) : items })
      return true
    })
    if (wrote) {
      await this.emit(folder, sceneId)
      await this.d.announceScenes?.(folder).catch(() => undefined)
    }
  }
}

/** For tests and the ipc layer: a scene folder read straight from disk (no queue). */
export { readSceneDisk }
