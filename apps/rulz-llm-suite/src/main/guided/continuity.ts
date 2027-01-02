// S3 engine phase 2: the continuity job (docs/guided-writing-design.md 11.5). Order: summary, new entries, tracked
// state, chapter summary. Each step: generate (nothing written), Record (the raw reply file, then one write of
// continuity.json with every item `planned`), Apply (each item with its guarded store call, then marked in the record).
// A refusal because the scene file changed makes the record `blocked`. Replay (no model) applies the `planned` items of
// a record whose run was interrupted; it never repeats a `done` step and never touches an `undone` item.
//
// Every record write re-reads continuity.json inside its own scene step and changes only what it names. NovelStore
// calls (projectState, outlinePatch, statePatch, createGuidedEntry) run as their own steps, never inside a scene step.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { formatEntry } from '@shared/frontMatter'
import {
  continuityCeilings,
  continuityEntityKind,
  continuityEntryText,
  cutContinuityEntry,
  GUIDED_CHAPTER_SUMMARY_OUTSIDE_REASON,
  GUIDED_CONTINUITY_TOO_LARGE,
  GUIDED_CONTINUITY_TOO_LONG,
  GUIDED_FACT_CHANGED_REASON,
  GUIDED_FACT_MEANWHILE_REASON,
  GUIDED_FACT_OUTSIDE_REASON,
  GUIDED_SUMMARY_OUTSIDE_REASON,
  isLiveItem,
  matchRerunState,
  recordApprovalId,
  rerunChapterNeeded,
  rerunStateFacts,
  summaryChangedOutside,
  GUIDED_REPLY_TOKENS,
  GUIDED_SCENE_LIMITS,
  GUIDED_STEP_ORDER,
  GUIDED_SUMMARY_SKIPPED_REASON,
  GUIDED_TOO_MANY_CHANGES,
  GUIDED_TOO_MANY_ENTRIES,
  guidedAlreadyInBibleNote,
  guidedChapterSummaryBlockedNote,
  guidedMoreNotListedNote,
  newGuidedId,
  sameValue,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedEntryValue,
  type GuidedItemKind,
  type GuidedSceneIndex,
  type GuidedStepName
} from '@shared/guidedScene'
import { keptNewEntities, knownNames, NEW_ENTITIES_SCHEMA, newEntitiesTask, parseNewEntities } from '@shared/guidedScenePrompts'
import { looksLikeRefusal } from '@shared/guidedPlanPrompts'
import type { NovelProjectState, StateFact, UpdateStateChange } from '@shared/novel'
import { findScene } from '@shared/novelOutline'
import { parseSummary, parseUpdateStateReplyResult, SUMMARY_SCHEMA, UPDATE_STATE_SCHEMA } from '@shared/novelPrompts'
import { newFactId, resolveStateChanges, wholeSceneProblem } from '@shared/novelRun'
import { stateBefore } from '@shared/novelState'
import { sceneHashKey } from '@shared/novelText'
import { decodeBytes, readBytes, serialized, sha256 } from '../novel/files'
import { hasGuidedItem } from '../novel/store'
import type { SceneJobNovel, SceneReply, SceneRequest } from './sceneRuns'
import { readSceneDisk, readVersionFile, type GuidedStore, type SceneTx } from './store'

/** How a continuity run ended. 'noop': nothing to run (saved, ended, another approval). */
export type ContinuityEnd = 'saved' | 'partial' | 'failed' | 'blocked' | 'stopped' | 'waiting' | 'noop'

export interface ContinuityDeps {
  folder: string
  sceneId: string
  approvalId: string
  /** The job's id; null = a replay (no model: only `planned` items are applied). */
  runId: string | null
  novel: SceneJobNovel
  store: GuidedStore
  /** guided:sceneChanged after a record write. */
  announce: () => Promise<void>
  stopped: () => boolean
  warn: (text: string) => void
  /** One request on the continuity model (loaded on first use); null for a replay. */
  ask: ((q: SceneRequest) => Promise<SceneReply>) | null
  countText: (text: string) => Promise<number>
}

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const isFileChanged = (e: unknown): boolean => e instanceof Error && e.name === 'SceneFileChangedError'
const isConflict = (e: unknown): boolean => e instanceof Error && (e.name === 'OutlineConflictError' || /changed since it was shown|was changed since/i.test(e.message))

const STEP_KINDS: Record<GuidedStepName, readonly GuidedItemKind[]> = {
  summary: ['summary'],
  entries: ['entry'],
  state: ['stateAdd', 'stateEnd', 'stateEdit'],
  chapter: ['chapterSummary']
}

/** S4 (12.5): items carried from an earlier approval's record (not made by this run). */
const isCarried = (i: GuidedContinuityItem): boolean => i.carriedFrom != null

/** S4: the live carried item of a kind (and target), or null. */
function liveCarried(rec: GuidedContinuityRecord, kind: GuidedItemKind, match: (i: GuidedContinuityItem) => boolean = () => true): GuidedContinuityItem | null {
  return rec.items.find((i) => isCarried(i) && isLiveItem(i) && i.kind === kind && match(i)) ?? null
}

class Blocked extends Error {}

/** A record step: re-reads continuity.json (it must be this approval's), lets `fn` change a copy, writes it. */
async function recordStep<T>(d: ContinuityDeps, fn: (rec: GuidedContinuityRecord, ix: GuidedSceneIndex, tx: SceneTx) => Promise<{ rec: GuidedContinuityRecord | null; out: T }>): Promise<T> {
  const out = await d.store.scene(d.folder, d.sceneId, async (tx) => {
    const disk = await tx.read()
    const ix = disk.index
    const rec = disk.continuity
    // The record's approval: approved, or reopened.approval while reopened (12.2).
    if (!ix || recordApprovalId(ix) !== d.approvalId || ix.approving || !rec || rec.approvalId !== d.approvalId) throw new Error('The continuity record of this scene is missing or belongs to another approval.')
    const r = await fn(structuredClone(rec), ix, tx)
    if (r.rec) await tx.writeContinuity(r.rec)
    return { wrote: !!r.rec, out: r.out }
  })
  if (out.wrote) await d.announce()
  return out.out
}

const itemsOf = (rec: GuidedContinuityRecord, step: GuidedStepName): GuidedContinuityItem[] => rec.items.filter((i) => STEP_KINDS[step].includes(i.kind))

/** The end status (11.5 step 3): saved when every step is done or not needed, partial when some are, failed when none. */
function endStatus(rec: GuidedContinuityRecord): GuidedContinuityRecord['status'] {
  const states = GUIDED_STEP_ORDER.map((s) => rec.steps[s])
  if (states.every((s) => s === 'done' || s === 'notNeeded')) return 'saved'
  if (states.every((s) => s === 'todo')) return 'waiting'
  // Items carried from an earlier approval (S4) are not this run's work: they never make a failed run partial.
  if (states.some((s) => s === 'done') || rec.items.some((i) => !isCarried(i) && (i.status === 'saved' || i.status === 'edited' || i.status === 'undone'))) return 'partial'
  return 'failed'
}

export async function runContinuity(d: ContinuityDeps): Promise<ContinuityEnd> {
  // ---- 1. Start: runId and running (a replay only finishes what was recorded). A replay (ask null) keeps the runId of
  // the run it finishes, so a crash during the replay leaves a record that the next read replays again.
  const start = await recordStep(d, async (rec) => {
    if (rec.status === 'saved' || rec.status === 'ended' || rec.status === 'blocked') return { rec: null, out: false }
    if (d.ask === null && !rec.items.some((i) => i.status === 'planned') && rec.status !== 'running') return { rec: null, out: false }
    const next: GuidedContinuityRecord = { ...rec, runId: d.runId, status: 'running' }
    // A run with a model tries the steps whose scene was too long again: the model may have a longer context now.
    if (d.ask !== null && GUIDED_STEP_ORDER.some((s) => rec.steps[s] === 'notSaved')) {
      next.steps = { ...rec.steps }
      for (const s of GUIDED_STEP_ORDER) if (next.steps[s] === 'notSaved') next.steps[s] = 'todo'
      next.notes = rec.notes.filter((n) => !n.startsWith(GUIDED_CONTINUITY_TOO_LONG))
    }
    return { rec: next, out: true }
  })
  if (!start) return 'noop'
  try {
    const st0 = await d.novel.projectState(d.folder)
    const found = findScene(st0.outline, d.sceneId)
    if (!found) throw new Error('This scene is no longer in the outline.')
    const file = `manuscript/${found.scene.file}`
    const bytes = await readBytes(st0.folder, join(st0.folder, 'manuscript', found.scene.file)).catch(() => null)
    const rec0 = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
    if ((bytes ? sha256(bytes) : '') !== rec0.fileHash) {
      await block(d)
      return 'blocked'
    }
    const guard = { file, hash: rec0.fileHash }
    const approved = await readVersionFile(st0.folder, d.sceneId, rec0.versionId)
    const text = approved && !approved.part ? approved.text : ''
    // ---- 2. Each step in order.
    for (const step of GUIDED_STEP_ORDER) {
      if (d.stopped()) return await stop(d)
      const rec = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
      const state = rec.steps[step]
      if (state === 'done' || state === 'notNeeded' || state === 'notSaved') continue
      if (state === 'todo' || state === 'failed') {
        if (!d.ask) continue
        // Record drops this step's planned items: one already applied is marked first, never wiped (12.4 Reconcile).
        if (itemsOf(rec, step).some((i) => i.status === 'planned')) await reconcilePlanned(d, { only: (i) => STEP_KINDS[step].includes(i.kind) })
        const made = await generate(d, step, text)
        if (made !== 'recorded') continue
      }
      const applied = await applyStep(d, step, guard)
      if (applied === 'stopped') return await stop(d)
    }
    // ---- 3. End (a Stop during the last step's generation ends stopped, not done).
    if (d.stopped()) return await stop(d)
    return await recordStep(d, async (rec) => {
      const status = endStatus(rec)
      return { rec: { ...rec, status, runId: null }, out: status as ContinuityEnd }
    })
  } catch (e) {
    if (e instanceof Blocked) {
      await block(d)
      return 'blocked'
    }
    // A model that failed to load, or anything else: back to what the record says (waiting when nothing was generated).
    // An item left planned may already be in the novel (its apply ran, its mark failed): every place that drops or
    // supersedes planned items reconciles them first (reconcilePlanned), and Retry's apply recognizes it.
    await recordStep(d, async (rec) => ({ rec: { ...rec, status: endStatus(rec) === 'saved' ? 'partial' : endStatus(rec), runId: null }, out: undefined })).catch(() => undefined)
    throw e
  }
}

async function block(d: ContinuityDeps): Promise<void> {
  await recordStep(d, async (rec) => ({ rec: { ...rec, status: 'blocked', runId: null }, out: undefined }))
}

/** Stop between items (11.4): what is saved stays; planned items stay for Retry; partial, or waiting when nothing was generated. */
async function stop(d: ContinuityDeps): Promise<ContinuityEnd> {
  await recordStep(d, async (rec) => {
    const s = endStatus(rec)
    return { rec: { ...rec, status: s === 'saved' ? 'saved' : s === 'waiting' ? 'waiting' : 'partial', runId: null }, out: undefined }
  })
  return 'stopped'
}

// ---------------------------------------------------------------------------------------------
// Reconcile (12.4): planned items checked against the novel, nothing applied
// ---------------------------------------------------------------------------------------------

/**
 * What the novel says about a planned item: its new value is there (applied, its mark lost: saved, with Undo), its
 * earlier value is there (not applied), or neither (changed outside: closed as skipped, its Undo would refuse).
 */
export type PlannedVerdict = { kind: 'saved'; patch?: Partial<GuidedContinuityItem> } | { kind: 'unapplied' } | { kind: 'changed'; reason: string }

export interface ReconcileDeps {
  folder: string
  sceneId: string
  approvalId: string
  store: GuidedStore
}

/** The novel values a verdict reads. */
export type ReconcileNovel = Pick<NovelProjectState, 'outline' | 'state'>

/**
 * The bible entries that carry a planned entry item's `guided_item` marker (what createGuidedEntry's try made). Only
 * a bible folder that does not exist counts as no entries; any other read error throws (the reconcile refuses),
 * because an entry that cannot be read is not proven absent.
 */
async function markedEntries(root: string, itemIds: string[]): Promise<Map<string, string>> {
  const out = new Map<string, string>()
  if (itemIds.length === 0) return out
  const dir = join(root, 'bible')
  let listed: import('node:fs').Dirent[]
  try {
    listed = await fs.readdir(dir, { withFileTypes: true })
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return out
    throw new Error(`The story bible could not be read: ${errText(e)}`)
  }
  const names = listed.filter((e) => e.isFile() && /\.md$/i.test(e.name)).map((e) => e.name).sort()
  // Read under the entries' own file locks (all of them, in sorted order, as NovelStore.withFileLocks takes them after
  // the project chain the caller holds): an in-app save of an entry (saveFile takes only its file's lock) cannot be
  // half-way while its marker is looked for. By design the locks are held for the whole scan, not per file: the
  // verdicts come from one consistent look at the bible, and entry saves wait only for this short read.
  const scan = async (): Promise<void> => {
    for (const file of names) {
      const bytes = await readBytes(root, join(dir, file))
      if (!bytes) continue // gone since the listing: not an entry any more
      const text = decodeBytes(bytes).text
      for (const id of itemIds) if (!out.has(id) && hasGuidedItem(text, id)) out.set(id, file.replace(/\.md$/i, ''))
    }
  }
  const keys = names.map((n) => join(dir, n))
  const hold = (i: number): Promise<void> => (i >= keys.length ? scan() : serialized(keys[i], () => hold(i + 1)))
  await hold(0)
  return out
}

/** Only the fields a fact item itself sets: a later item (an end, an edit) may change the others. */
const pick = <T extends object>(v: unknown, keys: readonly (keyof T)[]): Partial<T> | null =>
  v && typeof v === 'object' ? (Object.fromEntries(keys.map((k) => [k, (v as T)[k] ?? null])) as Partial<T>) : null
const ADD_FIELDS = ['entity', 'kind', 'value', 'about', 'from'] as const
const EDIT_FIELDS = ['value', 'about'] as const

/** The verdict for one planned item (pure on the novel's values; entries looked up in `marked`). */
export function plannedVerdict(st: ReconcileNovel, sceneId: string, it: GuidedContinuityItem, marked: Map<string, string>): PlannedVerdict {
  const facts = st.state?.facts ?? []
  // An item with no recorded new value has nothing an apply could have written.
  if (it.after === null || it.after === undefined) return { kind: 'unapplied' }
  switch (it.kind) {
    case 'summary': {
      const sid = (it.target as { sceneId?: string }).sceneId ?? sceneId
      const s = findScene(st.outline, sid)?.scene
      const held = s ? { summary: s.summary, summaryOf: s.summaryOf } : null
      if (held && sameValue(held, it.after)) return { kind: 'saved' }
      if (held && sameValue(held, it.before)) return { kind: 'unapplied' }
      return { kind: 'changed', reason: it.replaces ? GUIDED_SUMMARY_OUTSIDE_REASON : GUIDED_SUMMARY_SKIPPED_REASON }
    }
    case 'chapterSummary': {
      const ch = st.outline.chapters.find((c) => c.id === (it.target as { chapterId: string }).chapterId)
      if (!ch) return { kind: 'changed', reason: 'The chapter is no longer in the outline.' }
      const held = { summary: ch.summary, summaryOf: ch.summaryOf }
      if (sameValue(held, it.after)) return { kind: 'saved' }
      if (sameValue(held, it.before)) return { kind: 'unapplied' }
      return { kind: 'changed', reason: it.replaces ? GUIDED_CHAPTER_SUMMARY_OUTSIDE_REASON : "The chapter's summary was changed meanwhile." }
    }
    case 'entry': {
      const entryId = marked.get(it.id)
      if (!entryId) return { kind: 'unapplied' }
      const v = it.after as GuidedEntryValue
      // The hash of what the try wrote, as createGuidedEntry's marker answer gives it: an author edit since reads as
      // changed, so Undo refuses it.
      return { kind: 'saved', patch: { target: { kind: 'entry', entryId }, after: { ...v, hash: sha256(Buffer.from(v.text, 'utf8')) } } }
    }
    case 'stateAdd': {
      const fact = it.after as StateFact
      const stored = facts.find((f) => f.id === fact.id) ?? null
      if (!stored) return { kind: 'unapplied' }
      return sameValue(pick<StateFact>(stored, ADD_FIELDS), pick<StateFact>(fact, ADD_FIELDS)) ? { kind: 'saved' } : { kind: 'changed', reason: GUIDED_FACT_CHANGED_REASON }
    }
    case 'stateEdit': {
      const stored = pick<StateFact>(facts.find((f) => f.id === (it.target as { factId: string }).factId) ?? null, EDIT_FIELDS)
      if (stored && sameValue(stored, pick<StateFact>(it.after, EDIT_FIELDS))) return { kind: 'saved' }
      if (stored && sameValue(stored, pick<StateFact>(it.before, EDIT_FIELDS))) return { kind: 'unapplied' }
      return { kind: 'changed', reason: GUIDED_FACT_MEANWHILE_REASON }
    }
    case 'stateEnd': {
      const stored = facts.find((f) => f.id === (it.target as { factId: string }).factId) ?? null
      if (stored?.until === sceneId) return { kind: 'saved' }
      if (stored && (stored.until ?? null) === null) return { kind: 'unapplied' }
      return { kind: 'changed', reason: GUIDED_FACT_CHANGED_REASON }
    }
  }
  return { kind: 'unapplied' }
}

/**
 * Reconcile (12.4): each planned item of the record (all, or those `only` names) is checked against the novel and
 * marked by its verdict; nothing is applied. One scene step: it holds the project chain (withScene), so the outline,
 * state.json and the bible it reads cannot change before its write; the verdicts are worked out from the values the
 * step holds (a saved replacing item makes the carried item it replaces `replaced`, as the apply does). `finishRun`:
 * a record left running or with a runId by a run that is no live job ends now (status from its steps and items,
 * runId null). Throws when a read or write fails, never counting what it could not read as absent.
 */
export async function reconcilePlanned(d: ReconcileDeps, opts: { only?: (i: GuidedContinuityItem) => boolean; finishRun?: boolean } = {}): Promise<boolean> {
  return d.store.scene(d.folder, d.sceneId, async (tx) => {
    const now = await tx.read()
    const ix = now.index
    const cur = now.continuityDamaged ? null : now.continuity
    if (!ix || ix.approving || recordApprovalId(ix) !== d.approvalId || !cur || cur.approvalId !== d.approvalId) return false
    const planned = cur.items.filter((i) => i.status === 'planned' && (!opts.only || opts.only(i)))
    const verdicts = new Map<string, PlannedVerdict>()
    if (planned.length > 0) {
      const nv = tx.ref.novel?.()
      if (!nv) throw new Error('The story could not be read.')
      if (nv.state.problem && planned.some((i) => i.kind === 'stateAdd' || i.kind === 'stateEdit' || i.kind === 'stateEnd')) throw new Error(nv.state.problem)
      const marked = await markedEntries(tx.root, planned.filter((i) => i.kind === 'entry').map((i) => i.id))
      for (const it of planned) verdicts.set(it.id, plannedVerdict(nv, d.sceneId, it, marked))
    }
    const items = [...cur.items]
    let changed = false
    for (const [id, v] of verdicts) {
      if (v.kind === 'unapplied') continue
      const i = items.findIndex((x) => x.id === id)
      if (i < 0) continue
      changed = true
      if (v.kind === 'changed') {
        items[i] = { ...items[i], status: 'skipped', reason: v.reason }
        continue
      }
      items[i] = { ...items[i], ...v.patch, status: 'saved', savedAt: new Date().toISOString() }
      const rid = items[i].replaces
      const j = rid ? items.findIndex((x) => x.id === rid) : -1
      if (j >= 0 && isLiveItem(items[j])) items[j] = { ...items[j], status: 'replaced', replacedFrom: items[j].status as 'saved' | 'edited' }
    }
    let next: GuidedContinuityRecord = { ...cur, items }
    if (opts.finishRun && (cur.status === 'running' || cur.runId !== null)) {
      const s = endStatus(next)
      next = { ...next, status: s, runId: null }
      changed = true
    }
    if (!changed) return false
    await tx.writeContinuity(next)
    return true
  })
}

// ---------------------------------------------------------------------------------------------
// Generate and Record
// ---------------------------------------------------------------------------------------------

type Made = 'recorded' | 'failed' | 'notSaved' | 'notNeeded'

function sceneLabel(st: NovelProjectState, sceneId: string): { chapter: number; scene: number; title: string } {
  for (let ci = 0; ci < st.outline.chapters.length; ci++) {
    const si = st.outline.chapters[ci].scenes.findIndex((s) => s.id === sceneId)
    if (si >= 0) return { chapter: ci + 1, scene: si + 1, title: st.outline.chapters[ci].scenes[si].title }
  }
  return { chapter: 0, scene: 0, title: '' }
}

async function setStep(d: ContinuityDeps, step: GuidedStepName, state: 'failed' | 'notSaved' | 'notNeeded', extra: { failure?: { error: string; raw: string }; note?: string }): Promise<void> {
  await recordStep(d, async (rec) => {
    const next = { ...rec, steps: { ...rec.steps, [step]: state } }
    if (extra.failure) next.failures = [...rec.failures, { step, error: extra.failure.error, raw: extra.failure.raw.slice(0, GUIDED_SCENE_LIMITS.rawChars) }]
    if (extra.note && !next.notes.includes(extra.note)) next.notes = [...next.notes, extra.note]
    return { rec: next, out: undefined }
  })
}

/** The Record write: the raw reply file first, then one write with the items planned (the 4 MB check as last guard). */
async function record(d: ContinuityDeps, step: GuidedStepName, raw: string, items: GuidedContinuityItem[], notes: string[]): Promise<Made> {
  return recordStep(d, async (rec, _ix, tx) => {
    const replyId = newGuidedId('r')
    await tx.writeReply(replyId, raw)
    const next: GuidedContinuityRecord = {
      ...rec,
      steps: { ...rec.steps, [step]: 'recorded' },
      items: [...rec.items.filter((i) => !(STEP_KINDS[step].includes(i.kind) && i.status === 'planned')), ...items],
      notes: [...rec.notes, ...notes.filter((n) => !rec.notes.includes(n))],
      replies: { ...(rec.replies ?? {}), [step]: replyId }
    }
    try {
      await tx.writeContinuity(next)
      return { rec: null, out: 'recorded' as Made }
    } catch (e) {
      if (!/larger than 4 MB/.test(errText(e))) throw e
      const failed: GuidedContinuityRecord = {
        ...rec,
        steps: { ...rec.steps, [step]: 'failed' },
        failures: [...rec.failures, { step, error: GUIDED_CONTINUITY_TOO_LARGE, raw: '' }],
        replies: { ...(rec.replies ?? {}), [step]: replyId }
      }
      return { rec: failed, out: 'failed' as Made }
    }
  }).then(async (m) => {
    if (m === 'recorded') await d.announce()
    return m
  })
}

const item = (kind: GuidedItemKind, label: string, target: GuidedContinuityItem['target'], before: unknown, after: unknown, status: 'planned' | 'notSaved' | 'skipped' = 'planned', reason: string | null = null): GuidedContinuityItem => ({
  id: newGuidedId('k'),
  kind,
  label,
  status,
  rev: 0,
  reason,
  target,
  before,
  after,
  savedAt: null,
  pending: null
})

/** One step's request (11.4 table); a scene too long for the model, a refusal, a cut or unusable reply say so here. */
async function ask(d: ContinuityDeps, step: GuidedStepName, q: SceneRequest, whole: boolean, cutFails: boolean): Promise<{ raw: string } | { made: Made }> {
  const reply = await (d.ask as NonNullable<ContinuityDeps['ask']>)(q)
  if (reply.fit.tooBig || (whole && wholeSceneProblem(reply.fit.built))) {
    await setStep(d, step, 'notSaved', { note: `${GUIDED_CONTINUITY_TOO_LONG} (${step === 'chapter' ? 'chapter summary' : step === 'entries' ? 'new entries' : step === 'state' ? 'tracked state' : 'scene summary'}).` })
    return { made: 'notSaved' }
  }
  const res = reply.res
  if (res.stopped || d.stopped()) throw new StopNow()
  const fail = async (error: string): Promise<{ made: Made }> => {
    await setStep(d, step, 'failed', { failure: { error, raw: res.text } })
    return { made: 'failed' }
  }
  if (res.error) return fail(res.error)
  if (cutFails && res.stopReason === 'length') return fail('The reply was cut off before it was complete.')
  if (looksLikeRefusal(res.text)) return fail('The model declined.')
  return { raw: res.text }
}

class StopNow extends Error {}

async function generate(d: ContinuityDeps, step: GuidedStepName, text: string): Promise<Made> {
  try {
    return await generateInner(d, step, text)
  } catch (e) {
    if (e instanceof StopNow) return 'failed'
    throw e
  }
}

async function generateInner(d: ContinuityDeps, step: GuidedStepName, text: string): Promise<Made> {
  const st = await d.novel.projectState(d.folder)
  const found = findScene(st.outline, d.sceneId)
  if (!found) throw new Error('This scene is no longer in the outline.')
  const at = sceneLabel(st, d.sceneId)
  if (step === 'summary') {
    const a = await ask(d, step, { action: 'summarizeScene', replyTokens: GUIDED_REPLY_TOKENS.summary, schema: SUMMARY_SCHEMA, over: { text } }, true, true)
    if ('made' in a) return a.made
    const p = parseSummary(a.raw)
    if (!p.ok) {
      await setStep(d, step, 'failed', { failure: { error: p.error, raw: a.raw } })
      return 'failed'
    }
    const rec = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
    const before = { summary: found.scene.summary, summaryOf: found.scene.summaryOf }
    const after = { summary: p.value.summary.trim(), summaryOf: rec.fileHash }
    const label = `Summary of Scene ${at.scene}`
    const target = { kind: 'scene' as const, sceneId: d.sceneId }
    // S4 rerun (12.5): the new summary replaces the live carried one; one changed outside since is kept (skipped).
    const carried = liveCarried(rec, 'summary', (i) => (i.target as { sceneId?: string }).sceneId === d.sceneId)
    if (carried && summaryChangedOutside(carried, before)) return record(d, step, a.raw, [item('summary', label, target, before, after, 'skipped', GUIDED_SUMMARY_OUTSIDE_REASON)], [])
    const it = item('summary', label, target, before, after)
    if (carried) it.replaces = carried.id
    return record(d, step, a.raw, [it], [])
  }
  if (step === 'entries') {
    const a = await ask(d, step, { action: 'updateState', system: 'summarizeScene', task: newEntitiesTask(knownNames(st.bible)), replyTokens: GUIDED_REPLY_TOKENS.entries, schema: NEW_ENTITIES_SCHEMA, over: { text } }, true, true)
    if ('made' in a) return a.made
    const p = parseNewEntities(a.raw)
    if (!p.ok) {
      await setStep(d, step, 'failed', { failure: { error: p.error, raw: a.raw } })
      return 'failed'
    }
    const { kept, inBible } = keptNewEntities(p.value, st.bible)
    const split = continuityCeilings(kept, [] as never[]).entries
    const notes = inBible.map(guidedAlreadyInBibleNote)
    const value = (e: (typeof kept)[number], itemId: string | null): GuidedEntryValue => {
      const cut = cutContinuityEntry(e.name, e.description)
      for (const w of cut.warnings) notes.push(`${cut.name}: ${w}`)
      const kind = continuityEntityKind(e.kind)
      const body = continuityEntryText(cut.description, at)
      const text = itemId ? formatEntry({ name: cut.name, kind: kind.kind, aliases: e.aliases, triggers: [], priority: 50, always: false, body }, `---\ntemplate: ${kind.template}\nguided_item: ${itemId}\n---\n`) : ''
      return { name: cut.name, kind: e.kind, aliases: e.aliases, description: cut.description, text, hash: null }
    }
    const items: GuidedContinuityItem[] = []
    for (const e of split.planned) {
      const it = item('entry', `New ${e.kind}: ${e.name}`, { kind: 'entry', entryId: null }, null, null)
      it.after = value(e, it.id)
      items.push(it)
    }
    for (const e of split.notSaved) items.push(item('entry', `New ${e.kind}: ${e.name}`, { kind: 'entry', entryId: null }, null, value(e, null), 'notSaved', GUIDED_TOO_MANY_ENTRIES))
    if (split.more > 0) items.push(item('entry', guidedMoreNotListedNote(split.more), { kind: 'entry', entryId: null }, null, null, 'notSaved', GUIDED_TOO_MANY_ENTRIES))
    return record(d, step, a.raw, items, notes)
  }
  if (step === 'state') {
    // S4 rerun (12.5 "Facts"): the request lists the facts as if the earlier run had not happened (a copy).
    const rec0 = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
    const rerun = rec0.mode === 'rerun'
    const carried = rerun ? rec0.items.filter(isCarried) : []
    const facts = rerun ? rerunStateFacts(st.state?.facts ?? [], carried) : (st.state?.facts ?? [])
    const a = await ask(d, step, { action: 'updateState', replyTokens: GUIDED_REPLY_TOKENS.state(st.project.budget.replyTokens), schema: UPDATE_STATE_SCHEMA, over: rerun ? { text, facts } : { text } }, true, true)
    if ('made' in a) return a.made
    const p = parseUpdateStateReplyResult(a.raw)
    if (!p.ok) {
      await setStep(d, step, 'failed', { failure: { error: p.error, raw: a.raw } })
      return 'failed'
    }
    const before = stateBefore(facts, d.sceneId, st.outline, st.bible)
    const resolved0 = resolveStateChanges(p.value.changes as UpdateStateChange[], st.bible, before)
    // Matching against the carried items (matchRerunState): indexes follow the resolved list, which is what is applied.
    const edits = new Map<(typeof resolved0.items)[number], Extract<ReturnType<typeof matchRerunState>['matches'][number], { kind: 'edit' }>>()
    let resolvedItems = resolved0.items
    if (rerun) {
      const proposals: UpdateStateChange[] = resolved0.items.map((c) =>
        c.planned.op === 'end' ? { op: 'end', factId: c.planned.factId, reason: '' } : { op: 'add', entity: c.planned.entity, kind: c.planned.kind, value: c.planned.value, about: c.planned.about }
      )
      const m = matchRerunState(carried, proposals)
      resolvedItems = resolved0.items.filter((c, i) => {
        const hit = m.matches[i]
        if (hit.kind === 'edit') edits.set(c, hit)
        return hit.kind !== 'same' && hit.kind !== 'endSame'
      })
    }
    const resolved = { items: resolvedItems, left: resolved0.left }
    const split = continuityCeilings([] as never[], resolved.items).state
    const items: GuidedContinuityItem[] = []
    const asItem = (c: (typeof resolved.items)[number], status: 'planned' | 'notSaved'): GuidedContinuityItem => {
      const edit = edits.get(c)
      if (edit) {
        const label = c.label.replace(/^Adds:/, 'Changes:')
        if (status === 'notSaved') return item('stateEdit', label, { kind: 'fact', factId: edit.factId }, null, null, 'notSaved', GUIDED_TOO_MANY_CHANGES)
        // The edit-in-place guard (12.5): a fact changed outside guided writing since is kept (recorded skipped).
        const nowFact = (st.state?.facts ?? []).find((f) => f.id === edit.factId) ?? null
        const out = item('stateEdit', label, { kind: 'fact', factId: edit.factId }, edit.before, edit.after, sameValue(nowFact, edit.before) ? 'planned' : 'skipped', sameValue(nowFact, edit.before) ? null : GUIDED_FACT_OUTSIDE_REASON)
        out.replaces = edit.itemId
        return out
      }
      if (c.planned.op === 'end') {
        const pl = c.planned
        return status === 'planned'
          ? item('stateEnd', c.label, { kind: 'fact', factId: pl.factId }, { until: null }, { until: d.sceneId })
          : item('stateEnd', c.label, { kind: 'fact', factId: pl.factId }, null, { op: 'end', factId: pl.factId }, 'notSaved', GUIDED_TOO_MANY_CHANGES)
      }
      const pl = c.planned
      if (status === 'notSaved') return item('stateAdd', c.label, { kind: 'fact', factId: '' }, null, { op: 'add', entity: pl.entity, kind: pl.kind, value: pl.value, about: pl.about }, 'notSaved', GUIDED_TOO_MANY_CHANGES)
      const id = newFactId()
      const fact: StateFact = { id, entity: pl.entity, kind: pl.kind, value: pl.value, about: pl.about, from: d.sceneId, until: null }
      return item('stateAdd', c.label, { kind: 'fact', factId: id }, null, fact)
    }
    for (const c of split.planned) items.push(asItem(c, 'planned'))
    for (const c of split.notSaved) items.push(asItem(c, 'notSaved'))
    if (split.more > 0) items.push(item('stateAdd', guidedMoreNotListedNote(split.more), { kind: 'fact', factId: '' }, null, null, 'notSaved', GUIDED_TOO_MANY_CHANGES))
    // Names not in the bible (and other changes left out) are shown as not saved, with their reason.
    for (const left of resolved.left) items.push(item('stateAdd', left, { kind: 'fact', factId: '' }, null, null, 'notSaved', left))
    return record(d, step, a.raw, items, [])
  }
  // chapter: only for the chapter's last scene, when every scene of it is approved and unchanged since approval.
  // S4 rerun (12.5): also for a middle scene when the chapter already has a summary (rerunChapterNeeded).
  const chapter = found.chapter
  const last = chapter.scenes[chapter.scenes.length - 1]
  const recC = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
  const rerunC = recC.mode === 'rerun'
  if (!rerunChapterNeeded({ allApprovedUnchanged: true, isLastScene: last.id === d.sceneId, chapterHasSummary: rerunC && chapter.summary.trim() !== '' })) {
    await setStep(d, step, 'notNeeded', {})
    return 'notNeeded'
  }
  const hashes: string[] = []
  for (let i = 0; i < chapter.scenes.length; i++) {
    const s = chapter.scenes[i]
    const disk = await readSceneDisk(st.folder, s.id).catch(() => null)
    const ap = disk?.index?.approved
    const bytes = await readBytes(st.folder, join(st.folder, 'manuscript', s.file)).catch(() => null)
    const h = bytes ? sha256(bytes) : ''
    if (!ap) {
      await setStep(d, step, 'notNeeded', {})
      return 'notNeeded'
    }
    if (ap.fileHash !== h) {
      await setStep(d, step, 'notNeeded', { note: guidedChapterSummaryBlockedNote(i + 1) })
      return 'notNeeded'
    }
    hashes.push(h)
  }
  // `before` is the chapter as it was before the model was asked (read at this step's start, after the scene summary
  // was saved): an author edit made during generation must not become the expected value, so Apply skips the item.
  const before = { summary: chapter.summary, summaryOf: chapter.summaryOf }
  const a = await ask(d, step, { action: 'summarizeChapter', replyTokens: GUIDED_REPLY_TOKENS.chapterSummary, schema: SUMMARY_SCHEMA, over: { sceneId: null, chapterId: chapter.id } }, false, true)
  if ('made' in a) return a.made
  const p = parseSummary(a.raw)
  if (!p.ok) {
    await setStep(d, step, 'failed', { failure: { error: p.error, raw: a.raw } })
    return 'failed'
  }
  const after = { summary: p.value.summary.trim(), summaryOf: sceneHashKey(hashes) }
  const label = `Summary of Chapter ${at.chapter}`
  const target = { kind: 'chapter' as const, chapterId: chapter.id }
  const carried = liveCarried(recC, 'chapterSummary', (i) => (i.target as { chapterId?: string }).chapterId === chapter.id)
  if (carried && summaryChangedOutside(carried, before)) return record(d, step, a.raw, [item('chapterSummary', label, target, before, after, 'skipped', GUIDED_CHAPTER_SUMMARY_OUTSIDE_REASON)], [])
  const it = item('chapterSummary', label, target, before, after)
  if (carried) it.replaces = carried.id
  return record(d, step, a.raw, [it], [])
}

// ---------------------------------------------------------------------------------------------
// Apply (11.5 table; each call recognizes an apply that already happened)
// ---------------------------------------------------------------------------------------------

type Applied = { status: 'saved'; patch?: Partial<GuidedContinuityItem> } | { status: 'skipped'; reason: string } | { status: 'drop'; note: string }

async function applyStep(d: ContinuityDeps, step: GuidedStepName, guard: { file: string; hash: string }): Promise<'done' | 'stopped'> {
  const rec = (await d.store.readScene(d.folder, d.sceneId)).continuity as GuidedContinuityRecord
  for (const it of itemsOf(rec, step)) {
    if (it.status !== 'planned') continue
    if (d.stopped()) return 'stopped'
    let out: Applied
    try {
      out = await applyItem(d, it, guard)
    } catch (e) {
      if (isFileChanged(e)) throw new Blocked()
      throw e
    }
    await recordStep(d, async (r) => {
      const i = r.items.findIndex((x) => x.id === it.id)
      if (i < 0 || r.items[i].status !== 'planned') return { rec: null, out: undefined }
      const next = { ...r, items: [...r.items] }
      if (out.status === 'drop') {
        next.items.splice(i, 1)
        if (!next.notes.includes(out.note)) next.notes = [...next.notes, out.note]
      } else if (out.status === 'saved') {
        next.items[i] = { ...r.items[i], ...out.patch, status: 'saved', savedAt: new Date().toISOString() }
        // S4 (12.5): the carried item it replaces becomes `replaced` in this same write (no crash point between).
        const rid = next.items[i].replaces
        const j = rid ? next.items.findIndex((x) => x.id === rid) : -1
        if (j >= 0 && isLiveItem(next.items[j])) next.items[j] = { ...next.items[j], status: 'replaced', replacedFrom: next.items[j].status as 'saved' | 'edited' }
      } else next.items[i] = { ...r.items[i], status: 'skipped', reason: out.reason }
      return { rec: next, out: undefined }
    })
  }
  await recordStep(d, async (r) => {
    if (itemsOf(r, step).some((i) => i.status === 'planned')) return { rec: null, out: undefined }
    return { rec: { ...r, steps: { ...r.steps, [step]: 'done' } }, out: undefined }
  })
  return 'done'
}

async function applyItem(d: ContinuityDeps, it: GuidedContinuityItem, guard: { file: string; hash: string }): Promise<Applied> {
  const { folder, sceneId } = d
  switch (it.kind) {
    case 'summary': {
      const before = it.before as { summary: string; summaryOf: string }
      const after = it.after as { summary: string; summaryOf: string }
      const now = (): Promise<{ summary: string; summaryOf: string } | null> =>
        d.novel.projectState(folder).then((st) => {
          const s = findScene(st.outline, sceneId)?.scene
          return s ? { summary: s.summary, summaryOf: s.summaryOf } : null
        })
      // A replacing item (S4) keeps the carried value: the outside-edit sentence of 12.5.
      const skippedReason = it.replaces ? GUIDED_SUMMARY_OUTSIDE_REASON : GUIDED_SUMMARY_SKIPPED_REASON
      const held = await now()
      if (sameValue(held, after)) return { status: 'saved' }
      if (!sameValue(held, before)) return { status: 'skipped', reason: skippedReason }
      try {
        await d.novel.outlinePatch(
          folder,
          [
            { op: 'setScene', sceneId, field: 'summary', value: after.summary },
            { op: 'setScene', sceneId, field: 'summaryOf', value: after.summaryOf }
          ],
          [
            { scene: sceneId, field: 'summary', value: before.summary },
            { scene: sceneId, field: 'summaryOf', value: before.summaryOf },
            guard
          ]
        )
        return { status: 'saved' }
      } catch (e) {
        if (isFileChanged(e)) throw e
        if (!isConflict(e)) throw e
        return sameValue(await now(), after) ? { status: 'saved' } : { status: 'skipped', reason: skippedReason }
      }
    }
    case 'entry': {
      const v = it.after as GuidedEntryValue
      const res = await d.novel.createGuidedEntry(folder, { itemId: it.id, name: v.name, text: v.text }, guard)
      if (res.matched === 'name') return { status: 'drop', note: guidedAlreadyInBibleNote(v.name) }
      return { status: 'saved', patch: { target: { kind: 'entry', entryId: res.entryId }, after: { ...v, hash: res.hash } } }
    }
    case 'stateAdd': {
      const fact = it.after as StateFact
      const res = await d.novel.statePatch(folder, [{ op: 'add', fact }], guard)
      if (res.rejected.length === 0) return { status: 'saved' }
      const reason = res.rejected[0].reason
      const stored = res.state.state?.facts.find((f) => f.id === fact.id) ?? null
      if (stored && sameValue(stored, fact)) return { status: 'saved' }
      return { status: 'skipped', reason: /already used/.test(reason) ? GUIDED_FACT_CHANGED_REASON : reason }
    }
    case 'stateEdit': {
      // S4 (12.5): the carried fact edited in place, compare-and-set on `before` (no id in `expect` or `changes`).
      const factId = (it.target as { factId: string }).factId
      const before = it.before as StateFact
      const after = it.after as StateFact
      const { id: _id, ...expect } = before
      void _id
      const res = await d.novel.statePatch(folder, [{ op: 'edit', factId, changes: { value: after.value, about: after.about }, expect }], guard)
      if (res.rejected.length === 0) return { status: 'saved' }
      const stored = res.state.state?.facts.find((f) => f.id === factId) ?? null
      if (stored && sameValue(stored, after)) return { status: 'saved' }
      const reason = res.rejected[0].reason
      return { status: 'skipped', reason: reason === GUIDED_FACT_CHANGED_REASON ? GUIDED_FACT_MEANWHILE_REASON : reason }
    }
    case 'stateEnd': {
      const factId = (it.target as { factId: string }).factId
      const res = await d.novel.statePatch(folder, [{ op: 'end', factId, until: sceneId }], guard)
      if (res.rejected.length === 0) return { status: 'saved' }
      const stored = res.state.state?.facts.find((f) => f.id === factId) ?? null
      if (stored?.until === sceneId) return { status: 'saved' }
      return { status: 'skipped', reason: /already ended/.test(res.rejected[0].reason) ? GUIDED_FACT_CHANGED_REASON : res.rejected[0].reason }
    }
    case 'chapterSummary': {
      const chapterId = (it.target as { chapterId: string }).chapterId
      const before = it.before as { summary: string; summaryOf: string }
      const after = it.after as { summary: string; summaryOf: string }
      const st = await d.novel.projectState(folder)
      const ch = st.outline.chapters.find((c) => c.id === chapterId)
      if (!ch) return { status: 'skipped', reason: 'The chapter is no longer in the outline.' }
      if (sameValue({ summary: ch.summary, summaryOf: ch.summaryOf }, after)) return { status: 'saved' }
      if (!sameValue({ summary: ch.summary, summaryOf: ch.summaryOf }, before)) return { status: 'skipped', reason: it.replaces ? GUIDED_CHAPTER_SUMMARY_OUTSIDE_REASON : "The chapter's summary was changed meanwhile." }
      // The synopsis the recap replaces is kept (plan.json synopses), once.
      if (before.summaryOf === '' && before.summary.trim()) {
        await d.store
          .updatePlan(folder, null, (plan) => (plan.synopses && Object.prototype.hasOwnProperty.call(plan.synopses, chapterId) ? { plan: null, result: undefined } : { plan: { ...plan, synopses: { ...(plan.synopses ?? {}), [chapterId]: before.summary } }, result: undefined }))
          .catch((e) => d.warn(`The chapter's synopsis was not kept: ${errText(e)}`))
      }
      const files: { file: string; hash: string }[] = []
      for (const s of ch.scenes) {
        const disk = await readSceneDisk(st.folder, s.id).catch(() => null)
        const ap = disk?.index?.approved
        if (!ap) return { status: 'skipped', reason: "A scene of the chapter is not approved any more." }
        files.push({ file: `manuscript/${s.file}`, hash: ap.fileHash })
      }
      try {
        await d.novel.outlinePatch(
          folder,
          [
            { op: 'setChapter', chapterId, field: 'summary', value: after.summary },
            { op: 'setChapter', chapterId, field: 'summaryOf', value: after.summaryOf }
          ],
          [{ chapter: chapterId, field: 'summary', value: before.summary }, { chapter: chapterId, field: 'summaryOf', value: before.summaryOf }, ...files]
        )
        return { status: 'saved' }
      } catch (e) {
        // A changed scene file of this scene blocks; another scene's makes the chapter summary not apply.
        if (isFileChanged(e) && (e as { file?: string }).file === guard.file) throw e
        if (isFileChanged(e)) return { status: 'skipped', reason: 'A scene of the chapter changed after approval.' }
        if (!isConflict(e)) throw e
        const ch2 = (await d.novel.projectState(folder)).outline.chapters.find((c) => c.id === chapterId)
        return ch2 && sameValue({ summary: ch2.summary, summaryOf: ch2.summaryOf }, after) ? { status: 'saved' } : { status: 'skipped', reason: "The chapter's summary was changed meanwhile." }
      }
    }
  }
}
