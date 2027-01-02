// The guided story file, <project>/.rulz/guided/guided.json (docs/guided-writing-design.md, section 4). A project is a
// guided story when this file exists. Every write checks the `rev` the caller based it on, raises it by one, keeps
// unknown keys and goes through writeBytesAtomic into .rulz/tmp (paths checked with assertAppPath); writes to one
// project run one after the other. A file that does not parse is reported as damaged and never written over.
// No Electron imports: tests run it on a temp folder.
import { promises as fs } from 'node:fs'
import { join, resolve } from 'node:path'
import {
  applySetupPatch,
  checkSetupPatch,
  DEFAULT_GUIDED_SETUP,
  GUIDED_FORMAT,
  GUIDED_STALE_MESSAGE,
  parseGuidedStory,
  serializeGuidedStory,
  type GuidedChange,
  type GuidedPlanChange,
  type GuidedPlanFile,
  type GuidedSetup,
  type GuidedStory
} from '@shared/guided'
import { emptyPlan, parsePlanFile, prunePlan, serializePlanFile } from '@shared/guidedPlan'
import {
  continuityDamagedName,
  GUIDED_SCENE_BAD_ID_MESSAGE,
  GUIDED_SCENE_DAMAGED_MESSAGE,
  GUIDED_SCENE_LIMITS,
  GUIDED_TRASH_PATH,
  guidedDamagedPartLabel,
  parseContinuity,
  parseRound,
  parseSceneIndex,
  parseScenePlanFile,
  parseTrackedChange,
  indexFormatFor,
  parseSnapshotName,
  parseSupersededRecord,
  recordFormatFor,
  sceneFolderPath,
  serializeSceneJson,
  snapshotName,
  utf8Length,
  validGuidedId,
  validSceneId,
  type GuidedContinuityRecord,
  type GuidedRound,
  type GuidedSceneIndex,
  type GuidedScenePlanFile,
  type GuidedSupersededRecord,
  type GuidedTrackedChange
} from '@shared/guidedScene'
import type { NovelOutline } from '@shared/novel'
import { parseTrainingFile, serializeTrainingFile, type GuidedTrainingFile } from './trainingEntries'
import { assertAppPath, decodeBytes, readBytes, realInside, retryTransient, sha256, writeBytesAtomic } from '../novel/files'
import type { GuidedSceneRef } from '../novel/store'

/** Where the file lives, relative to the project folder. */
export const GUIDED_FILE = ['.rulz', 'guided', 'guided.json'] as const
/** S2: proposals waiting for approval and the last Story check (docs/guided-writing-design.md, 10.1). */
export const PLAN_FILE = ['.rulz', 'guided', 'plan.json'] as const

export const GUIDED_DAMAGED_PREFIX = 'The guided story file is damaged'
export const NOT_GUIDED_MESSAGE = 'This project is not a guided story yet.'
export const PLAN_DAMAGED_PREFIX = 'The plan file is damaged'

/** plan.json does not parse (or has a newer format): it is never written, and planning, Accept and Reject are refused. */
export class PlanDamagedError extends Error {}

/** A changing call based on an old `rev`: the screen reloads the story. */
export class GuidedStaleError extends Error {
  constructor() {
    super(GUIDED_STALE_MESSAGE)
  }
}

export interface GuidedRead {
  story: GuidedStory | null
  /** Set when guided.json exists but does not parse (or cannot be read). */
  damaged: string | null
}

/** The warning of a job that goes on although guided.json, and with it the canon rules, could not be read. */
export const canonUnreadWarning = (damaged: string): string => `${damaged} The canon rules were not used.`

export interface PlanRead {
  /** The plan as on disk (not pruned); an empty plan when the file is missing; null when damaged. */
  plan: GuidedPlanFile | null
  damaged: string | null
}

export interface GuidedStoreDeps {
  /** Called after every write (guided:changed to the window and the phones). A failing listener never fails the write. */
  emit?: (change: GuidedChange) => void
  /** Called after every plan.json write (guided:planChanged). */
  emitPlan?: (change: GuidedPlanChange) => void
  now?: () => Date
  /**
   * S3: NovelStore.withScene (docs/guided-writing-design.md 11.1). Every scene-folder write runs inside it, on this
   * store's chain; without it scene writes are refused.
   */
  withScene?<T>(folder: string, sceneId: string, fn: (ref: GuidedSceneRef) => Promise<T>): Promise<T>
}

const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/**
 * Checks a setup patch from a client. S3: the one copy is the shared, pure checkSetupPatch (src/shared/guided.ts), so
 * the screens and main refuse the same values; it adds the S3 keys autoQuestions and draftMethod.
 */
export { checkSetupPatch }

/** The text of each bible file (by entry id), read without touching the Writing store's hashes or snapshots. */
export async function bibleFileTexts(folder: string, ids: string[]): Promise<{ id: string; text: string }[]> {
  const out: { id: string; text: string }[] = []
  for (const id of ids) {
    if (!/^[^/\\]+$/.test(id) || id === '.' || id === '..') continue
    const path = join(folder, 'bible', `${id}.md`)
    if (!(await realInside(folder, path))) continue
    const bytes = await readBytes(folder, path).catch(() => null)
    if (bytes) out.push({ id, text: decodeBytes(bytes).text })
  }
  return out
}

export class GuidedStore {
  /** Per project: reads and writes of guided.json run one after the other. */
  private chains = new Map<string, Promise<unknown>>()
  private readonly now: () => Date

  constructor(private readonly deps: GuidedStoreDeps = {}) {
    this.now = deps.now ?? (() => new Date())
  }

  private path(folder: string): string {
    return join(resolve(folder), ...GUIDED_FILE)
  }

  private serial<T>(folder: string, fn: () => Promise<T>): Promise<T> {
    const key = keyOf(folder)
    const prev = this.chains.get(key) ?? Promise.resolve()
    const next = prev.catch(() => undefined).then(fn)
    this.chains.set(key, next)
    const cleanup = (): void => {
      if (this.chains.get(key) === next) this.chains.delete(key)
    }
    next.then(cleanup, cleanup)
    return next
  }

  private planPath(folder: string): string {
    return join(resolve(folder), ...PLAN_FILE)
  }

  private async readPlanNow(folder: string): Promise<PlanRead> {
    const root = resolve(folder)
    let bytes: Buffer | null
    try {
      bytes = await readBytes(root, this.planPath(root))
    } catch (e) {
      return { plan: null, damaged: `${PLAN_DAMAGED_PREFIX}: it could not be read (${errText(e)}).` }
    }
    if (!bytes) return { plan: emptyPlan(), damaged: null }
    let text: string
    try {
      text = strictUtf8(bytes)
    } catch (e) {
      return { plan: null, damaged: `${PLAN_DAMAGED_PREFIX}. ${errText(e)}` }
    }
    const parsed = parsePlanFile(text)
    if ('damaged' in parsed) return { plan: null, damaged: `${PLAN_DAMAGED_PREFIX}. ${parsed.damaged}` }
    return { plan: parsed.plan, damaged: null }
  }

  /** plan.json as on disk (not pruned). Runs on the project's chain, so it never sees half of another write. */
  readPlan(folder: string): Promise<PlanRead> {
    return this.serial(folder, () => this.readPlanNow(folder))
  }

  /**
   * Changes plan.json on the project's chain (the same chain as guided.json: two writers never lose each other's
   * proposal). With `outline`, the plan is pruned first (prunePlan), so the pruned form is what gets written. `change`
   * gets a copy and returns the next plan, or null for "no change" (nothing written); it must not call another
   * GuidedStore method (that would wait for itself). Refused (PlanDamagedError) when the file is damaged, and with
   * NOT_GUIDED_MESSAGE when the project is not a guided story. A write raises `rev` by one.
   */
  updatePlan<T = void>(
    folder: string,
    outline: NovelOutline | null,
    change: (plan: GuidedPlanFile) => { plan: GuidedPlanFile | null; result: T } | Promise<{ plan: GuidedPlanFile | null; result: T }>
  ): Promise<{ plan: GuidedPlanFile; result: T }> {
    return this.serial(folder, async () => {
      const g = await this.readNow(folder)
      if (g.damaged) throw new Error(`${g.damaged} The plan was not changed.`)
      if (!g.story) throw new Error(NOT_GUIDED_MESSAGE)
      const now = await this.readPlanNow(folder)
      if (!now.plan) throw new PlanDamagedError(`${now.damaged} It was not changed. Fix or remove it in the project's .rulz\\guided folder.`)
      const pruned = outline ? prunePlan(now.plan, outline) : now.plan
      const out = await change(structuredClone(pruned))
      const next = out.plan ?? (pruned === now.plan ? null : pruned)
      if (!next) return { plan: now.plan, result: out.result }
      const written: GuidedPlanFile = { ...next, format: next.format, rev: now.plan.rev + 1 }
      await this.writePlanNow(folder, written)
      return { plan: written, result: out.result }
    })
  }

  private async writePlanNow(folder: string, plan: GuidedPlanFile): Promise<void> {
    const root = resolve(folder)
    const bytes = Buffer.from(serializePlanFile(plan), 'utf8')
    await writeBytesAtomic(root, this.planPath(root), join(root, '.rulz', 'tmp'), bytes)
    try {
      this.deps.emitPlan?.({ folder: root, plan, damaged: null })
    } catch (e) {
      console.warn('Guided: plan listener failed:', e)
    }
  }

  private async readNow(folder: string): Promise<GuidedRead> {
    const root = resolve(folder)
    let bytes: Buffer | null
    try {
      bytes = await readBytes(root, this.path(root))
    } catch (e) {
      return { story: null, damaged: `${GUIDED_DAMAGED_PREFIX}: it could not be read (${errText(e)}).` }
    }
    if (!bytes) return { story: null, damaged: null }
    let text: string
    try {
      text = strictUtf8(bytes)
    } catch (e) {
      return { story: null, damaged: `${GUIDED_DAMAGED_PREFIX}: ${errText(e)}` }
    }
    const parsed = parseGuidedStory(text)
    if ('damaged' in parsed) return { story: null, damaged: `${GUIDED_DAMAGED_PREFIX}: ${parsed.damaged}` }
    return { story: parsed.story, damaged: null }
  }

  private async writeNow(folder: string, story: GuidedStory): Promise<void> {
    const root = resolve(folder)
    const bytes = Buffer.from(serializeGuidedStory(story), 'utf8')
    await writeBytesAtomic(root, this.path(root), join(root, '.rulz', 'tmp'), bytes)
    try {
      this.deps.emit?.({ folder: root, story })
    } catch (e) {
      console.warn('Guided: change listener failed:', e)
    }
  }

  /** The story, or null when the project is not a guided story; `damaged` when the file exists and does not parse. */
  read(folder: string): Promise<GuidedRead> {
    return this.serial(folder, () => this.readNow(folder))
  }

  /** Makes the project a guided story. Refused when guided.json already exists (a damaged one included). */
  async start(folder: string, setup: Partial<GuidedSetup>): Promise<GuidedStory> {
    const clean = checkSetupPatch(setup)
    return this.serial(folder, async () => {
      const now = await this.readNow(folder)
      if (now.damaged) throw new Error(`${now.damaged} It was not changed. Fix or remove it in the project's .rulz\\guided folder.`)
      if (now.story) throw new Error('This project is already a guided story.')
      // A file that appeared under a link or as a folder is not replaced either.
      const st = await fs.lstat(this.path(folder)).catch(() => null)
      if (st) throw new Error('This project is already a guided story.')
      const story: GuidedStory = {
        format: GUIDED_FORMAT,
        rev: 1,
        createdAt: this.now().toISOString(),
        // 0.58.0 (13): applySetupPatch keeps scenesPerChapter and sceneRange in step.
        setup: applySetupPatch({ ...DEFAULT_GUIDED_SETUP }, clean)
      }
      await this.writeNow(folder, story)
      return story
    })
  }

  /**
   * Changes the setup. `rev` must be the file's rev (else GuidedStaleError); `check` may refuse the change by throwing
   * (it runs inside the project's queue, on the story as it is on disk). A patch that changes nothing is not written.
   */
  async setSetup(folder: string, rev: unknown, patch: unknown, check?: (story: GuidedStory, patch: Partial<GuidedSetup>) => void | Promise<void>): Promise<GuidedStory> {
    if (typeof rev !== 'number' || !Number.isInteger(rev)) throw new Error('The request does not say which version of the guided story it is based on.')
    const clean = checkSetupPatch(patch)
    return this.serial(folder, async () => {
      const now = await this.readNow(folder)
      if (now.damaged) throw new Error(`${now.damaged} It was not changed.`)
      if (!now.story) throw new Error(NOT_GUIDED_MESSAGE)
      if (now.story.rev !== rev) throw new GuidedStaleError()
      await check?.(now.story, clean)
      // 0.58.0 (13): a patch that touches scenesPerChapter or sceneRange rewrites both (applySetupPatch); they are
      // compared by value, so the same range sent again writes nothing.
      const setup = applySetupPatch(now.story.setup, clean)
      const old = now.story.setup
      const sameScenes = (): boolean =>
        old.scenesPerChapter === setup.scenesPerChapter && JSON.stringify(old.sceneRange ?? null) === JSON.stringify(setup.sceneRange ?? null)
      // 0.59.0 (14): canonRules (a list) is compared by value too.
      const same = (Object.keys(clean) as (keyof GuidedSetup)[]).every((k) =>
        k === 'sceneRange' || k === 'scenesPerChapter'
          ? sameScenes()
          : k === 'canonRules'
            ? JSON.stringify(old.canonRules ?? null) === JSON.stringify(setup.canonRules ?? null)
            : old[k] === setup[k]
      )
      if (same) return now.story
      const next: GuidedStory = { ...now.story, rev: now.story.rev + 1, setup }
      await this.writeNow(folder, next)
      return next
    })
  }

  // -------------------------------------------------------------------------------------------
  // S3: the scene folders (docs/guided-writing-design.md 11.1)
  // -------------------------------------------------------------------------------------------

  /** A scene's guided folder as on disk, read on this store's chain (never half of another write). Writes nothing. */
  readScene(folder: string, sceneId: string): Promise<SceneDisk> {
    return this.serial(folder, () => readSceneDisk(resolve(folder), sceneId))
  }

  /** What the scene list needs of these scenes (SceneLight), in the order asked for. */
  readScenesLight(folder: string, sceneIds: string[]): Promise<SceneLight[]> {
    return this.inBatches(folder, sceneIds, (root, id) => readSceneFolder(root, id, true))
  }

  /** Only index.json of these scenes, in the order asked for. A scene id that is not valid reads as not started. */
  readSceneIndexes(folder: string, sceneIds: string[]): Promise<SceneIndexRead[]> {
    return this.inBatches(folder, sceneIds, async (root, id) => {
      if (!validSceneId(id)) return { index: null, damaged: null }
      const { index, damaged } = await readIndexFile(root, id)
      return { index, damaged }
    })
  }

  /** Reads SCENE_BATCH scenes at a time; each batch is one step on this store's chain, so writes get their turn between. */
  private async inBatches<T>(folder: string, sceneIds: string[], read: (root: string, sceneId: string) => Promise<T>): Promise<T[]> {
    const root = resolve(folder)
    const out: T[] = []
    for (let i = 0; i < sceneIds.length; i += SCENE_BATCH) {
      out.push(...(await this.serial(folder, () => Promise.all(sceneIds.slice(i, i + SCENE_BATCH).map((id) => read(root, id))))))
    }
    return out
  }

  /**
   * Runs `fn` with write access to one scene folder: on this store's chain, inside NovelStore.withScene (the scene must
   * be in the fresh outline). `fn` must not call another GuidedStore or NovelStore method (it would wait for itself).
   */
  scene<T>(folder: string, sceneId: string, fn: (tx: SceneTx) => Promise<T>): Promise<T> {
    const withScene = this.deps.withScene?.bind(this.deps)
    if (!withScene) return Promise.reject(new Error('Guided scenes are not available.'))
    if (!validSceneId(sceneId)) return Promise.reject(new Error(GUIDED_SCENE_BAD_ID_MESSAGE))
    return this.serial(folder, () => withScene(folder, sceneId, (ref) => fn(new SceneTx(resolve(ref.folder), ref, this.now))))
  }

  /**
   * S3 (11.6): guided:changed with kind 'scenes' after a continuity Undo or Edit, so screens look again at the basis of
   * what they show. Carries the current story (unchanged; an S1/S2 phone reads it as a plain story event). Nothing is
   * written; a project that is not (or no longer) a guided story sends nothing.
   */
  announceScenes(folder: string): Promise<void> {
    return this.serial(folder, async () => {
      const now = await this.readNow(folder)
      if (!now.story) return
      try {
        this.deps.emit?.({ folder: resolve(folder), story: now.story, kind: 'scenes' })
      } catch (e) {
        console.warn('Guided: change listener failed:', e)
      }
    })
  }
}

// ---------------------------------------------------------------------------------------------
// S3 scene folders: reading (never throws for a damaged file), the disk tests of 11.1, and SceneTx (the writes)
// ---------------------------------------------------------------------------------------------

/** How many scenes are read at the same time when many are looked at. */
export const SCENE_BATCH = 8

const PART_FILE = /^(v-[a-z0-9]{10})\.part$/
const VERSION_FILE = /^(v-[a-z0-9]{10})\.(md|part)$/
const CHANGE_FILE = /^(x-[a-z0-9]{10})\.json$/
const DAMAGED_FILE = /^continuity\.damaged-[0-9]{8}T[0-9]{9}\.json$/

/** The scene folder's absolute path. */
function sceneDir(root: string, sceneId: string): string {
  return join(root, ...sceneFolderPath(sceneId).split('/'))
}

/** The file names of a folder (none when it is missing or leads outside the project). */
async function namesIn(root: string, dir: string): Promise<string[]> {
  if (!(await realInside(root, dir))) return []
  return (await fs.readdir(dir, { withFileTypes: true }).catch(() => [])).filter((e) => e.isFile()).map((e) => e.name)
}

/**
 * Guided JSON as text, decoded strictly: invalid UTF-8 throws, so the file reads as damaged and is never rewritten
 * with U+FFFD in place of its bytes (Buffer.toString would replace them silently).
 */
export function strictUtf8(bytes: Buffer): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    throw new Error('It is not valid UTF-8.')
  }
}

async function readText(root: string, path: string): Promise<string | null> {
  const bytes = await readBytes(root, path)
  return bytes ? strictUtf8(bytes) : null
}

/** A scene folder as on disk. `index` null with `damaged` null = not started (no index.json). */
export interface SceneDisk {
  sceneId: string
  index: GuidedSceneIndex | null
  /** index.json does not parse, has a newer format or is over 256 KB: the scene is blocked (11.1 "Damaged index"). */
  damaged: string | null
  /** The rounds the index lists, oldest first (unreadable ones left out and named in damagedParts). */
  rounds: GuidedRound[]
  /** The active plan, or null. */
  plan: GuidedScenePlanFile | null
  /** The waiting tracked change (the newest when more than one is there), or null. */
  change: GuidedTrackedChange | null
  /** Every change file's id (a new change replaces the waiting one). */
  changeIds: string[]
  /** continuity.json as read: the record, or null with `continuityDamaged` when it exists and does not parse. */
  continuity: GuidedContinuityRecord | null
  continuityDamaged: string | null
  continuityExists: boolean
  /** Version ids that have a .part file (a draft that is streaming, or a leftover of a crash). */
  parts: string[]
  /** Version ids that have a finished .md file. */
  mdVersions: string[]
  /** Ids of round, plan, version or change files that are missing or could not be read. */
  damagedParts: string[]
  /** Labels of the damaged parts, by id (guidedDamagedPartLabel). */
  damagedLabels: Record<string, string>
  /** S4: the file names in continuity-old/ that are snapshot names (snapshotRole tells published from the rest). */
  snapshots: string[]
}

/** The part of a scene folder a summary is made of (GuidedStore.readScenesLight). */
export type SceneLight = Pick<SceneDisk, 'sceneId' | 'index' | 'damaged' | 'parts' | 'mdVersions' | 'continuity' | 'continuityDamaged'>
export type SceneIndexRead = Pick<SceneDisk, 'index' | 'damaged'>

/** Reads index.json; `unread` = its text could not be read at all. */
async function readIndexFile(root: string, sceneId: string): Promise<SceneIndexRead & { unread: boolean }> {
  let text: string | null
  try {
    text = await readText(root, join(sceneDir(root, sceneId), 'index.json'))
  } catch (e) {
    return { index: null, damaged: `${GUIDED_SCENE_DAMAGED_MESSAGE} It could not be read (${errText(e)}).`, unread: true }
  }
  if (text === null) return { index: null, damaged: null, unread: false }
  const parsed = parseSceneIndex(text, sceneId)
  if ('damaged' in parsed) return { index: null, damaged: `${GUIDED_SCENE_DAMAGED_MESSAGE} ${parsed.damaged}`, unread: false }
  return { index: parsed.index, damaged: null, unread: false }
}

/** Reads a scene folder. Never writes; a damaged part is named, never thrown. */
export function readSceneDisk(root: string, sceneId: string): Promise<SceneDisk> {
  return readSceneFolder(root, sceneId, false)
}

/** readSceneDisk; with `light`, only what SceneLight holds is read (the rest stays empty). */
async function readSceneFolder(root: string, sceneId: string, light: boolean): Promise<SceneDisk> {
  const out: SceneDisk = {
    sceneId,
    index: null,
    damaged: null,
    rounds: [],
    plan: null,
    change: null,
    changeIds: [],
    continuity: null,
    continuityDamaged: null,
    continuityExists: false,
    parts: [],
    mdVersions: [],
    damagedParts: [],
    damagedLabels: {},
    snapshots: []
  }
  const dir = sceneDir(root, sceneId)
  if (!light) out.snapshots = (await namesIn(root, join(dir, 'continuity-old'))).filter((n) => parseSnapshotName(n) !== null).sort()
  const bad = (id: string, kind: 'round' | 'plan' | 'version' | 'change'): void => {
    if (!out.damagedParts.includes(id)) out.damagedParts.push(id)
    out.damagedLabels[id] = guidedDamagedPartLabel(kind)
  }
  const read = await readIndexFile(root, sceneId)
  out.damaged = read.damaged
  if (read.unread) return out
  for (const name of await namesIn(root, join(dir, 'versions'))) {
    const m = VERSION_FILE.exec(name)
    if (!m) continue
    if (m[2] === 'part') out.parts.push(m[1])
    else out.mdVersions.push(m[1])
  }
  if (read.damaged !== null) return out
  const ix = (out.index = read.index)
  if (ix && !light) {
    for (const r of ix.rounds) {
      const t = await readText(root, join(dir, 'rounds', `${r.id}.json`)).catch(() => null)
      const p = t === null ? null : parseRound(t, r.id)
      if (p && 'round' in p) out.rounds.push(p.round)
      else bad(r.id, 'round')
    }
    for (const pl of ix.plans) {
      if (pl.id !== ix.activePlan) continue
      const t = await readText(root, join(dir, 'plans', `${pl.id}.json`)).catch(() => null)
      const p = t === null ? null : parseScenePlanFile(t, pl.id)
      if (p && 'plan' in p) out.plan = p.plan
      else bad(pl.id, 'plan')
    }
    // A listed version still in its .part is a draft's end cut by a crash (index written, rename not yet): it is not
    // damaged; the next changing call renames it (settleParts).
    for (const v of ix.versions) if (!out.mdVersions.includes(v.id) && !out.parts.includes(v.id)) bad(v.id, 'version')
  }
  const changes = light ? [] : (await namesIn(root, join(dir, 'changes'))).map((n) => CHANGE_FILE.exec(n)?.[1]).filter((x): x is string => !!x)
  out.changeIds = changes
  for (const id of changes) {
    const t = await readText(root, join(dir, 'changes', `${id}.json`)).catch(() => null)
    const p = t === null ? null : parseTrackedChange(t, id)
    if (p && 'change' in p) {
      if (!out.change || p.change.at > out.change.at) out.change = p.change
    } else bad(id, 'change')
  }
  let ct: string | null = null
  try {
    ct = await readText(root, join(dir, 'continuity.json'))
  } catch (e) {
    out.continuityExists = true
    out.continuityDamaged = errText(e)
  }
  if (ct !== null) {
    out.continuityExists = true
    const p = parseContinuity(ct)
    if ('record' in p) out.continuity = p.record
    else out.continuityDamaged = p.damaged
  }
  return out
}

/** A finished version's text (.md), or a draft's (.part); null when neither file is there. LF line ends. */
export async function readVersionFile(root: string, sceneId: string, versionId: string): Promise<{ text: string; part: boolean } | null> {
  if (!validGuidedId('v', versionId)) return null
  const dir = join(sceneDir(root, sceneId), 'versions')
  const md = await readBytes(root, join(dir, `${versionId}.md`))
  if (md) return { text: decodeBytes(md).text, part: false }
  const part = await readBytes(root, join(dir, `${versionId}.part`))
  if (part) return { text: decodeBytes(part).text, part: true }
  return null
}

/**
 * S4: one superseded record, continuity-old/<oldId>--<newId>.json (12.1). null when the file is not there; damaged =
 * why it cannot be read. Read only: no lock, no write.
 */
export async function readSnapshotFile(root: string, sceneId: string, oldId: string, newId: string): Promise<{ record: GuidedSupersededRecord | null; damaged: string | null }> {
  const name = snapshotName(oldId, newId)
  let text: string | null
  try {
    text = await readText(root, join(sceneDir(root, sceneId), 'continuity-old', name))
  } catch (e) {
    return { record: null, damaged: errText(e) }
  }
  if (text === null) return { record: null, damaged: null }
  const p = parseSupersededRecord(text, oldId, newId)
  return 'record' in p ? { record: p.record, damaged: null } : { record: null, damaged: p.damaged }
}

/** S4: training.json of a scene (12.8): the file, or null when absent; damaged = why it cannot be read. */
export async function readTrainingFile(root: string, sceneId: string): Promise<{ file: GuidedTrainingFile | null; damaged: string | null }> {
  let text: string | null
  try {
    text = await readText(root, join(sceneDir(root, sceneId), 'training.json'))
  } catch (e) {
    return { file: null, damaged: errText(e) }
  }
  if (text === null) return { file: null, damaged: null }
  const p = parseTrainingFile(text, sceneId)
  return 'file' in p ? { file: p.file, damaged: null } : { file: null, damaged: p.damaged }
}

/**
 * The project-relative paths of every file in these scenes' guided folders that a trash item can bring back
 * (GUIDED_TRASH_PATH); anything else in a folder (a sync client's conflict copy, say) stays where it is, so it can
 * never make the trash item unrestorable. Read from disk: takes no queue (NovelStore calls it inside its chain).
 */
export async function guidedSceneFiles(folder: string, sceneIds: string[]): Promise<string[]> {
  const root = resolve(folder)
  const out: string[] = []
  for (const id of sceneIds) {
    if (!validSceneId(id)) continue
    const base = sceneFolderPath(id)
    const walk = async (rel: string, depth: number): Promise<void> => {
      const dir = join(root, ...rel.split('/'))
      if (!(await realInside(root, dir))) return
      for (const e of await fs.readdir(dir, { withFileTypes: true }).catch(() => [])) {
        const child = `${rel}/${e.name}`
        if (e.isDirectory() && depth < 1) await walk(child, depth + 1)
        else if (e.isFile() && GUIDED_TRASH_PATH.test(child)) out.push(child)
      }
    }
    await walk(base, 0)
  }
  return out
}

/**
 * The names under .rulz/guided/scenes in lower case (Windows does not tell cases apart), so that only scenes with a
 * folder are read. Null when they cannot be listed for any other reason than that nothing is there.
 */
async function sceneFolderNames(root: string): Promise<Set<string> | null> {
  const dir = join(root, '.rulz', 'guided', 'scenes')
  try {
    await assertAppPath(root, dir)
    return new Set((await fs.readdir(dir)).map((n) => n.toLowerCase()))
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'ENOENT' ? new Set() : null
  }
}

/**
 * The scenes with guided work (11.1): `drafted` = a version (.md or .part) or an approval; `started` = drafted, or a
 * submitted round. An index that cannot be read counts as started (damaged guided work is never thrown away), not as
 * drafted (only text locks a chapter). Read from disk: takes no queue.
 */
export async function guidedWorkOf(folder: string, sceneIds: string[]): Promise<{ started: Set<string>; drafted: Set<string> }> {
  const root = resolve(folder)
  const started = new Set<string>()
  const drafted = new Set<string>()
  const there = await sceneFolderNames(root)
  const ids = sceneIds.filter((id) => validSceneId(id) && (!there || there.has(id.toLowerCase())))
  for (let i = 0; i < ids.length; i += SCENE_BATCH) {
    const batch = ids.slice(i, i + SCENE_BATCH)
    const work = await Promise.all(batch.map((id) => sceneWorkOf(root, id)))
    batch.forEach((id, n) => {
      if (work[n].started) started.add(id)
      if (work[n].drafted) drafted.add(id)
    })
  }
  return { started, drafted }
}

async function sceneWorkOf(root: string, id: string): Promise<{ started: boolean; drafted: boolean }> {
  const dir = sceneDir(root, id)
  let drafted = (await namesIn(root, join(dir, 'versions'))).some((n) => VERSION_FILE.test(n))
  let text: string | null
  try {
    text = await readText(root, join(dir, 'index.json'))
  } catch {
    return { started: true, drafted }
  }
  if (text === null) return { started: drafted, drafted }
  const p = parseSceneIndex(text, id)
  if ('damaged' in p) return { started: true, drafted }
  drafted ||= !!p.index.approved || p.index.versions.length > 0
  return { started: drafted || p.index.rounds.some((r) => r.submitted), drafted }
}

/** The byte hash of a file's bytes, '' when it does not exist (the NovelTextFile.hash and saveFile convention). */
export const fileHashOf = (bytes: Buffer | null): string => (bytes ? sha256(bytes) : '')

/**
 * The writes of one scene step (GuidedStore.scene). Every file goes through writeBytesAtomic into .rulz/tmp (LF, a
 * trailing newline, unknown keys kept as the object holds them); `.part` appends are not here (they run outside the
 * chain, 11.1).
 */
export class SceneTx {
  readonly dir: string
  constructor(
    readonly root: string,
    readonly ref: GuidedSceneRef,
    private readonly clock: () => Date
  ) {
    this.dir = sceneDir(root, ref.sceneId)
  }

  get sceneId(): string {
    return this.ref.sceneId
  }

  now(): string {
    return this.clock().toISOString()
  }

  read(): Promise<SceneDisk> {
    return readSceneDisk(this.root, this.ref.sceneId)
  }

  /** The scene file's bytes now (readBytes, no lock): byte hash ('' = no file) and LF text. */
  async sceneFile(): Promise<{ hash: string; text: string; exists: boolean; readOnly?: boolean }> {
    const path = join(this.root, 'manuscript', this.ref.file)
    if (!(await realInside(this.root, path))) throw new Error('That path leads outside the project through a link, so it is not used.')
    const bytes = await readBytes(this.root, path)
    const d = bytes ? decodeBytes(bytes) : null
    // readOnly (S4): the bytes are not valid UTF-8 (Reopen and Update continuity refuse such a file).
    return { hash: fileHashOf(bytes), text: d ? d.text : '', exists: !!bytes, ...(d?.readOnly ? { readOnly: true } : {}) }
  }

  private async write(rel: string, text: string): Promise<void> {
    const ok = await writeBytesAtomic(this.root, join(this.dir, ...rel.split('/')), join(this.root, '.rulz', 'tmp'), Buffer.from(text, 'utf8'))
    if (!ok) throw new Error(`${rel} could not be written.`)
  }

  private async exists(rel: string): Promise<boolean> {
    return !!(await fs.lstat(join(this.dir, ...rel.split('/'))).catch(() => null))
  }

  /** Writes index.json with rev + 1 (the given index's rev is the one read). Refused when over 256 KB. */
  async writeIndex(index: GuidedSceneIndex): Promise<GuidedSceneIndex> {
    if (index.sceneId !== this.ref.sceneId) throw new Error('The scene index is for another scene.')
    // S4 (12.1): the format follows the fields in this very write; S4 fields that are empty are left out, so an index
    // with none of them is written as S3 writes it.
    const next: GuidedSceneIndex = { ...index, format: indexFormatFor(index), rev: index.rev + 1 }
    if (next.reopened == null) delete next.reopened
    if (Array.isArray(next.earlier) && next.earlier.length === 0) delete next.earlier
    const text = serializeSceneJson(next)
    if (utf8Length(text) > GUIDED_SCENE_LIMITS.indexBytes) throw new Error("This scene's guided file would be larger than 256 KB, so it was not saved.")
    await this.write('index.json', text)
    return next
  }

  /** A round file: written when stored and once more when submitted (`rewrite`); never otherwise. */
  async writeRound(round: GuidedRound, rewrite = false): Promise<void> {
    if (!validGuidedId('r', round.id)) throw new Error('That round id is not valid.')
    const rel = `rounds/${round.id}.json`
    if (!rewrite && (await this.exists(rel))) throw new Error('That round is already stored.')
    await this.write(rel, serializeSceneJson(round))
  }

  /** A plan file, written once. */
  async writePlan(plan: GuidedScenePlanFile): Promise<void> {
    if (!validGuidedId('p', plan.id)) throw new Error('That plan id is not valid.')
    const rel = `plans/${plan.id}.json`
    if (await this.exists(rel)) throw new Error('That plan is already stored.')
    await this.write(rel, serializeSceneJson(plan))
  }

  /** A finished version's text (.md), written once. Text over 200,000 characters is refused. */
  async writeVersion(versionId: string, text: string): Promise<void> {
    if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
    if (text.length > GUIDED_SCENE_LIMITS.versionChars) throw new Error('A version can hold at most 200,000 characters.')
    const rel = `versions/${versionId}.md`
    if (await this.exists(rel)) throw new Error('That version is already stored.')
    await this.write(rel, text)
  }

  /**
   * A new version's text as a .part, in one write (saveVersion, decideChange, importFile; 11.2): the index lists it
   * next, then finishPart renames it. Refused when the .part or the .md is already there.
   */
  async stagePart(versionId: string, text: string): Promise<void> {
    if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
    if (text.length > GUIDED_SCENE_LIMITS.versionChars) throw new Error('A version can hold at most 200,000 characters.')
    if ((await this.exists(`versions/${versionId}.part`)) || (await this.exists(`versions/${versionId}.md`))) throw new Error('That version is already stored.')
    await this.write(`versions/${versionId}.part`, text)
  }

  /**
   * A draft's final text written over its .part (the draft's end, 11.3), before the index lists the version and the
   * .part is renamed: a crash in between leaves a .part, which the next changing call settles (11.2).
   */
  async rewritePart(versionId: string, text: string): Promise<void> {
    if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
    if (text.length > GUIDED_SCENE_LIMITS.versionChars) throw new Error('A version can hold at most 200,000 characters.')
    if (!(await this.exists(`versions/${versionId}.part`))) throw new Error('The draft file is gone.')
    if (await this.exists(`versions/${versionId}.md`)) throw new Error('That version is already stored.')
    await this.write(`versions/${versionId}.part`, text)
  }

  /** A leftover draft becomes a finished version: versions/<id>.part renamed to .md (11.2). */
  async finishPart(versionId: string): Promise<void> {
    if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
    const from = join(this.dir, 'versions', `${versionId}.part`)
    const to = join(this.dir, 'versions', `${versionId}.md`)
    await assertScenePath(this.root, from)
    await assertScenePath(this.root, to)
    if (await this.exists(`versions/${versionId}.md`)) throw new Error('That version is already stored.')
    await retryTransient(() => fs.rename(from, to))
  }

  /** Removes one file of the scene folder (a .part with no text, a decided change). */
  async remove(rel: string): Promise<void> {
    if (!GUIDED_TRASH_PATH.test(`${sceneFolderPath(this.ref.sceneId)}/${rel}`)) throw new Error('That is not a guided scene file.')
    const path = join(this.dir, ...rel.split('/'))
    await assertScenePath(this.root, path)
    await retryTransient(() => fs.rm(path, { force: true }))
  }

  /** A new, empty versions/<id>.part (a draft starts; 11.3). The job appends to it outside the chain (appendPart). */
  async createPart(versionId: string): Promise<void> {
    if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
    if ((await this.exists(`versions/${versionId}.part`)) || (await this.exists(`versions/${versionId}.md`))) throw new Error('That version is already stored.')
    await this.write(`versions/${versionId}.part`, '')
  }

  /**
   * A continuity step's raw reply, replies/<id>.txt (11.5 "Size"): written once, cut at 2 MB with a closing line, at
   * most 10 kept per scene (the oldest by name removed). Returns whether it was cut.
   */
  async writeReply(replyId: string, text: string): Promise<boolean> {
    if (!/^r-[a-z0-9]{10}$/.test(replyId)) throw new Error('That reply id is not valid.')
    const rel = `replies/${replyId}.txt`
    if (await this.exists(rel)) throw new Error('That reply is already stored.')
    const max = GUIDED_SCENE_LIMITS.replyFileBytes
    let body = text
    let cut = false
    if (utf8Length(body) > max) {
      cut = true
      let bytes = Buffer.from(body, 'utf8').subarray(0, max - 200)
      // Do not end inside a UTF-8 sequence.
      while (bytes.length > 0 && (bytes[bytes.length - 1] & 0xc0) === 0x80) bytes = bytes.subarray(0, bytes.length - 1)
      if (bytes.length > 0 && bytes[bytes.length - 1] >= 0xc0) bytes = bytes.subarray(0, bytes.length - 1)
      body = `${bytes.toString('utf8')}\n\n[The reply was longer than 2 MB and was cut here.]\n`
    }
    await this.write(rel, body)
    const kept = (await namesIn(this.root, join(this.dir, 'replies'))).filter((n) => REPLY_FILE.test(n))
    if (kept.length > GUIDED_SCENE_LIMITS.replyFiles) {
      // The oldest first: by modification time, then by name.
      const dated = await Promise.all(kept.map(async (n) => ({ n, t: (await fs.stat(join(this.dir, 'replies', n)).catch(() => null))?.mtimeMs ?? 0 })))
      dated.sort((a, b) => a.t - b.t || (a.n < b.n ? -1 : 1))
      for (const old of dated.slice(0, dated.length - GUIDED_SCENE_LIMITS.replyFiles)) if (old.n !== `${replyId}.txt`) await this.remove(`replies/${old.n}`)
    }
    return cut
  }

  /** A tracked change file, written once. */
  async writeChange(change: GuidedTrackedChange): Promise<void> {
    if (!validGuidedId('x', change.id)) throw new Error('That change id is not valid.')
    const rel = `changes/${change.id}.json`
    if (await this.exists(rel)) throw new Error('That change is already stored.')
    await this.write(rel, serializeSceneJson(change))
  }

  /** continuity.json with rev + 1 (the given record's rev is the one read; a new record starts at 0). Over 4 MB refused. */
  async writeContinuity(record: GuidedContinuityRecord): Promise<GuidedContinuityRecord> {
    const next: GuidedContinuityRecord = { ...record, format: recordFormatFor(record), rev: record.rev + 1 }
    const text = serializeSceneJson(next)
    if (utf8Length(text) > GUIDED_SCENE_LIMITS.continuityBytes) throw new Error('The continuity record would be larger than 4 MB, so it was not saved.')
    await this.write('continuity.json', text)
    return next
  }

  /**
   * S4 step 3.0 (12.4): the provisional snapshot continuity-old/<approvalId>--<supersededBy>.json, written (again) from
   * the current record. Never called once the index names it (published snapshots are never rewritten).
   */
  async writeSnapshot(rec: GuidedSupersededRecord): Promise<string> {
    const name = snapshotName(rec.approvalId, rec.supersededBy)
    const text = serializeSceneJson(rec)
    if (utf8Length(text) > GUIDED_SCENE_LIMITS.continuityBytes) throw new Error('The continuity record would be larger than 4 MB, so it was not saved.')
    await this.write(`continuity-old/${name}`, text)
    return name
  }

  /** S4: removes one continuity-old/ file (a provisional or leftover snapshot, or a pruned one). */
  async removeSnapshot(name: string): Promise<void> {
    if (!parseSnapshotName(name)) throw new Error('That is not a snapshot name.')
    await this.remove(`continuity-old/${name}`)
  }

  /** S4: training.json (12.8) as read now. */
  readTraining(): Promise<{ file: GuidedTrainingFile | null; damaged: string | null }> {
    return readTrainingFile(this.root, this.ref.sceneId)
  }

  /** S4: training.json with rev + 1 (the given file's rev is the one read; a new file starts at 0). */
  async writeTraining(file: GuidedTrainingFile): Promise<GuidedTrainingFile> {
    const next: GuidedTrainingFile = { ...file, sceneId: this.ref.sceneId, rev: file.rev + 1 }
    await this.write('training.json', serializeTrainingFile(next))
    return next
  }

  /**
   * Stop continuity on a damaged record (11.5): continuity.json is moved aside to continuity.damaged-<time>.json, never
   * deleted; at most 5 such files are kept (the oldest removed). Nothing happens when there is no continuity.json.
   */
  async setDamagedContinuityAside(): Promise<string | null> {
    const from = join(this.dir, 'continuity.json')
    if (!(await this.exists('continuity.json'))) return null
    let name = continuityDamagedName(this.clock())
    for (let n = 1; await this.exists(name); n++) name = continuityDamagedName(new Date(this.clock().getTime() + n))
    const to = join(this.dir, name)
    await assertScenePath(this.root, from)
    await assertScenePath(this.root, to)
    await retryTransient(() => fs.rename(from, to))
    const kept = (await namesIn(this.root, this.dir)).filter((n) => DAMAGED_FILE.test(n)).sort()
    for (const old of kept.slice(0, Math.max(0, kept.length - GUIDED_SCENE_LIMITS.damagedBackups))) await this.remove(old)
    return name
  }
}

/** A path inside the project's .rulz with no link on the way (assertAppPath). */
const assertScenePath = (root: string, path: string): Promise<void> => assertAppPath(root, path)

const REPLY_FILE = /^r-[a-z0-9]{10}\.txt$/

/**
 * Appends streamed text to a draft's versions/<id>.part (11.1: the one scene-folder write outside the chain; the scene
 * is busy while it runs). Refused when the .part is not there (the draft was settled or removed).
 */
export async function appendPart(root: string, sceneId: string, versionId: string, text: string): Promise<void> {
  if (!validGuidedId('v', versionId)) throw new Error('That version id is not valid.')
  const path = join(sceneDir(root, sceneId), 'versions', `${versionId}.part`)
  await assertScenePath(root, path)
  if (!(await fs.lstat(path).catch(() => null))?.isFile()) throw new Error('The draft file is gone.')
  await fs.appendFile(path, text, 'utf8')
}

/** A kept raw reply (guided:replyText): the text, and whether it was cut at 2 MB. null when the file is not there. */
export async function readReplyFile(root: string, sceneId: string, replyId: string): Promise<{ text: string; cut: boolean } | null> {
  if (!validSceneId(sceneId) || typeof replyId !== 'string' || !REPLY_FILE.test(`${replyId}.txt`)) return null
  const bytes = await readBytes(root, join(sceneDir(root, sceneId), 'replies', `${replyId}.txt`))
  if (!bytes) return null
  const text = bytes.toString('utf8')
  return { text, cut: text.endsWith('[The reply was longer than 2 MB and was cut here.]\n') }
}

export { PART_FILE }
