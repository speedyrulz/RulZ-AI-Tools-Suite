// The Writing mode's project store: every file operation of the novel feature, with the data safety rules of
// docs/writing-mode-design.md. No Electron imports: the app passes in what it needs (paths, trashItem, emit).
import { AsyncLocalStorage } from 'node:async_hooks'
import { promises as fs } from 'node:fs'
import { basename, isAbsolute, join, resolve } from 'node:path'
import { parseEntry, formatEntry } from '@shared/frontMatter'
import {
  GUIDED_SCENE_BAD_ID_MESSAGE,
  GUIDED_SCENE_DELETE_BUSY_MESSAGE,
  GUIDED_SCENE_GONE_MESSAGE,
  GUIDED_TRASH_PATH,
  guidedEntryChangedMessage,
  settleEntryUndo,
  validGuidedId,
  validSceneId,
  type GuidedEntryUndoSettle
} from '@shared/guidedScene'
import {
  NOVEL_FORMAT,
  type BibleEntry,
  type BibleKind,
  type DeleteEntryGuard,
  type DeleteEntryGuardedResult,
  type NovelChange,
  type NovelChapter,
  type NovelHistoryItem,
  type NovelOutline,
  type NovelProject,
  type NovelProjectState,
  type NovelProjectSummary,
  type NovelSaveRequest,
  type NovelSaveResult,
  type NovelScene,
  type NovelStatePatchResult,
  type NovelStateFile,
  type NovelTextFile,
  type NovelTrashItem,
  type OutlineExpect,
  type OutlineOp,
  type ProjectPatch,
  type RecordLine,
  type RecordsExportOptions,
  type RecordsExportResult,
  type RecordsInfo
} from '@shared/novel'
import { scenePositions } from '@shared/novelState'
import { defaultProject, resolveEntryRef } from '@shared/novelPrompts'
import { applyOutlineOps, checkOutlineExpect, emptyOutline, OutlineConflictError, validSceneFile, findChapter, findScene, newId, removeChapter, removeScene, reinsert, sceneFileName, slugify } from '@shared/novelOutline'
import { wordCount } from '@shared/novelText'
import type { SamplingParams } from '@shared/types'
import { USER_PATH, assertAppPath, assertNoLinks, cleanRelPath, decodeBytes, drainFolder, encodeText, isInside, NEW_FILE_META, readBytes, realInside, retryTransient, serialized, sha256, writeBytesAtomic } from './files'
import { listHistory, takeSnapshot } from './history'
import { deleteJournal, discardJournal, readJournal, writeJournal } from './journal'
import { finalizeTrashOp, findTrashOp, listTrash, moveToTrash, readManifest, removeTrashFolder, restorableFrom, restoreFiles, returnToTrash, trashRoot, undoTrash, type TrashManifest, type TrashOutline } from './trash'
import { ProjectWatcher } from './watch'
import { mapLimit } from '../util/mapLimit'
import { GuidedPairs, LineSink, MAX_RECORD_BYTES, appendRecordText, bump, exportRequest, isCardAction, localDate, localStamp, parseRecordBytes, readRawLines, RecordJoin, retryLock, validateRecordLine } from './records'
import { applyStateOps, emptyChecks, emptyDoc, parseChecksBytes, parseStateBytes, serializeChecks, serializeDoc, stateFileOf, type ChecksDoc, type StateDoc } from './state'

/** How many files are looked at together: one after another, a book of some hundred scenes takes a few times as long. */
const FILES_AT_ONCE = 16

export interface StoreOptions {
  /** The writingRoot setting ('' = default). */
  rootSetting: () => string
  /** The user's Documents folder. */
  documents: () => string
  /** shell.trashItem. */
  trashItem: (path: string) => Promise<void>
  /**
   * Sends a novel:changed event to every listener (the window and the phones). `origin` is the owner whose request
   * caused the change ('window', 'phone:<id>'), or undefined when it came from outside the app or from the app itself:
   * the window leaves out its own origin, since its own saves come back in the reply.
   */
  emit: (change: NovelChange, origin?: string) => void
  /** Turn the folder watcher off (tests). */
  watch?: boolean
  /** The app's version, written to the training-data manifest (app.getVersion()). */
  appVersion?: () => string
  /** The clock (tests): names the day's records file and the export folder. */
  now?: () => Date
  /**
   * The start sampling of a NEW project: the model's own Writing sampling, or null for the built-in fiction preset.
   * Only createProject asks; projects already on disk keep what they saved.
   */
  newProjectSampling?: () => SamplingParams | null
  /**
   * S3 (docs/guided-writing-design.md 11.1, "Delete and restore"). These three run inside the project chain, so they
   * never take a queue: the first and last read the scene folders straight from disk, sceneBusy reads the running
   * guided jobs in memory.
   * guidedFiles: the project-relative paths of every file of these scenes' guided folders (GUIDED_TRASH_PATH form).
   */
  guidedFiles?: (folder: string, sceneIds: string[]) => Promise<string[]>
  /** Non-null while a guided job runs for the scene: deletes of it are refused. */
  sceneBusy?: (folder: string, sceneId: string) => string | null
  /** The scenes with guided work: `drafted` (a version or an approval) and `started` (drafted, or a submitted round). */
  guidedWork?: (folder: string, sceneIds: string[]) => Promise<{ started: Set<string>; drafted: Set<string> }>
}

/** S3: what withScene hands its step: the scene as the fresh outline has it. */
export interface GuidedSceneRef {
  folder: string
  sceneId: string
  chapterId: string
  /** The scene's file name in manuscript/ (as the outline has it). */
  file: string
  scene: NovelScene
  /**
   * S4 (12.4 Reconcile): the outline and state.json as this step holds them (read fresh under the project chain, so
   * no outline or state write can land until the step ends). A copy.
   */
  novel?: () => { outline: NovelOutline; state: NovelStateFile }
}

/** S3 `{ file, hash }` guard of a guided store write (OutlineExpect file, statePatch, createGuidedEntry). */
export interface SceneFileGuard {
  /** "manuscript/<file>" */
  file: string
  /** The byte hash the scene file must still have. */
  hash: string
}

/** S3 createGuidedEntry: a new-entry continuity item (docs/guided-writing-design.md 11.5). */
export interface GuidedEntryRequest {
  /** The continuity item id ('k-...'); `text` carries it as front matter `guided_item: <itemId>`. */
  itemId: string
  name: string
  /** The whole file text (front matter and body); written in one write. */
  text: string
}

export interface GuidedEntryResult {
  entryId: string
  /** The entry file's byte hash. */
  hash: string
  created: boolean
  /** 'marker': an entry with this item's guided_item was there already; 'name': the name or an alias matched. */
  matched: 'marker' | 'name' | null
}

/** S3: a write for a scene that is no longer in the outline (withScene). */
export class SceneGoneError extends Error {
  constructor() {
    super(GUIDED_SCENE_GONE_MESSAGE)
    this.name = 'SceneGoneError'
  }
}

/**
 * S3: a guarded write found the scene file's byte hash changed; nothing was written. An OutlineConflictError, so a
 * guarded outlinePatch reports it as every other outline conflict.
 */
export class SceneFileChangedError extends OutlineConflictError {
  constructor(readonly file: string) {
    super(`The scene file "${file}" was changed since.`)
    this.name = 'SceneFileChangedError'
  }
}

/** S3: a guarded deleteEntry found the entry changed (hash) or with unsaved edits (journal); nothing was deleted. */
export class EntryGuardError extends Error {
  constructor(
    message: string,
    readonly kind: 'changed' | 'journal'
  ) {
    super(message)
    this.name = 'EntryGuardError'
  }
}

/** The scene-file guard's shape: "manuscript/<a scene file name>" and a hash. Throws a plain Error otherwise. */
function sceneGuardOf(raw: unknown): SceneFileGuard {
  const g = raw as { file?: unknown; hash?: unknown } | null
  if (!g || typeof g.file !== 'string' || typeof g.hash !== 'string') throw new Error('The scene file guard is not valid.')
  if (!/^manuscript\/[^/\\]+$/.test(g.file) || !validSceneFile(g.file.slice('manuscript/'.length))) throw new Error(`"${g.file}" is not a scene file.`)
  return { file: g.file, hash: g.hash }
}

/** True when the entry text's front matter has `guided_item: <itemId>` (quoted or not). */
export function hasGuidedItem(text: string, itemId: string): boolean {
  const t = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
  const m = /^---\r?\n([\s\S]*?)\r?\n---(\r?\n|$)/.exec(t)
  if (!m) return false
  return m[1].split(/\r?\n/).some((line) => {
    const x = /^guided_item:\s*(.*?)\s*$/.exec(line)
    return !!x && x[1].replace(/^["']|["']$/g, '') === itemId
  })
}

/** The owner of the window's open projects; each phone connection is 'phone:<clientId>'. */
export const WINDOW_OWNER = 'window'

const originStore = new AsyncLocalStorage<string | undefined>()
/** Runs `fn` as the request of `owner`: changes it makes are announced with that origin. */
export function runAs<T>(owner: string | undefined, fn: () => T): T {
  return originStore.run(owner, fn)
}

/** The owner the current request runs as (runAs), or undefined outside one (0.56.0: whose guided job it is). */
export function currentOrigin(): string | undefined {
  return originStore.getStore()
}

/** Refusal while a project folder is being moved to the Recycle Bin. */
const DELETING_MESSAGE = 'This project is being deleted.'

interface OpenProject {
  folder: string
  /** Who has the project open (see WINDOW_OWNER); the project is dropped when the last owner closes it. */
  owners: Set<string>
  project: NovelProject
  outline: NovelOutline
  blocked: string | null
  /** The project folder is being moved to the Recycle Bin: no new file writes are accepted. */
  deleting?: boolean
  /** Why project.json / outline.json cannot be used, or null. */
  jsonErr: { 'project.json': string | null; 'outline.json': string | null }
  /** Hash of each file as last read or written by the app (lower-case relative path → sha256, '' = absent). */
  hashes: Map<string, string>
  watcher: ProjectWatcher | null
  lastSnap: Map<string, number>
  sessionSnapped: Set<string>
  chain: Promise<unknown>
  entryCache: Map<string, { key: string; entry: BibleEntry }>
  wordCache: Map<string, { key: string; words: number }>
  /** A state for the others who have the project open is waiting to be built (tellOthers). */
  tellOthers?: boolean
  /** The state being built for files changed outside the app, and the one waiting to follow it (publishFollowing). */
  following?: Promise<unknown>
  followingNext?: Promise<unknown>
  /** How many states were begun for an announcement, and the newest of those that was sent. */
  stateBegun?: number
  stateSent?: number
  /** state.json as last read or written (stage 3). */
  stateDoc: StateDoc
  stateProblem: string | null
  stateCanReset: boolean
  /** state.json was present at some read in this session (so missing later is a problem, not an empty state). */
  stateExisted: boolean
  /** .rulz/checks.json as last read or written. */
  checks: ChecksDoc
  checksProblem: string | null
  /** Record appends that are running (stage 4); close and delete wait for them. */
  records: Set<Promise<unknown>>
  /** Set while the records folder is being moved to the Recycle Bin: new appends wait for it. */
  recordHold: Promise<void> | null
  /** The project is closing or being deleted: no more appends. */
  recordsOff: boolean
}

const RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i
const SNAPSHOT_GAP_MS = 10 * 60_000
/** Outline and project files change in bursts (typing in a field); one snapshot per burst is enough. */
const JSON_SNAPSHOT_GAP_MS = 10_000

const lc = (s: string): string => s.toLowerCase()
const projectKey = (folder: string): string => (process.platform === 'win32' ? lc(resolve(folder)) : resolve(folder))
const errText = (err: unknown): string => (err instanceof Error ? err.message : String(err))
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** projectPatch's compare-and-set values: each key must still hold that value (modelId: null = still no model). */
export type ProjectExpect = Partial<{ title: string; povTense: string; modelId: string | null }>

/** projectPatch's compare-and-set found another value than expected (changed elsewhere meanwhile). */
export class ProjectConflictError extends Error {
  constructor(readonly key: 'title' | 'povTense' | 'modelId') {
    super(`The project's ${key === 'title' ? 'title' : key === 'modelId' ? 'model' : 'point of view and tense'} was changed elsewhere meanwhile.`)
    this.name = 'ProjectConflictError'
  }
}

/** deleteScene with `ifUnwritten`: the scene's file has words or an unsaved-edit journal; nothing was changed. */
export class SceneNotBlankError extends Error {
  constructor(readonly title: string) {
    super(`The scene "${title}" has text now, so it was kept.`)
    this.name = 'SceneNotBlankError'
  }
}

/** Folder name for a project title: Windows-safe, not empty, not a device name. */
export function folderNameFor(title: string): string {
  let name = title
    .replace(/[<>:"/\\|?*\u0000-\u001f]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 60)
    .trim()
    .replace(/[. ]+$/, '')
  if (!name || RESERVED.test(name.split('.')[0])) name = name ? `${name} novel` : 'Untitled novel'
  return name
}

function parseJsonBytes(bytes: Buffer, what: string): unknown {
  try {
    return JSON.parse(bytes.toString('utf8').replace(/^﻿/, ''))
  } catch (err) {
    throw new Error(`${what} could not be read: ${errText(err)}`)
  }
}

/** Fills missing fields with defaults and keeps unknown keys; throws Error with a message when the file is unusable. */
function normalizeProject(raw: unknown, folderName: string): NovelProject {
  if (!isObject(raw)) throw new Error('project.json could not be read: it is not a JSON object.')
  const def = defaultProject(folderName)
  const sampling = isObject(raw.sampling) ? { ...def.sampling, ...raw.sampling } : def.sampling
  const budget = isObject(raw.budget) ? { ...def.budget, ...raw.budget } : def.budget
  return {
    ...(raw as object),
    format: typeof raw.format === 'number' ? raw.format : NOVEL_FORMAT,
    id: typeof raw.id === 'string' && raw.id ? raw.id : def.id,
    title: typeof raw.title === 'string' && raw.title ? raw.title : folderName,
    createdAt: typeof raw.createdAt === 'string' ? raw.createdAt : def.createdAt,
    updatedAt: typeof raw.updatedAt === 'string' ? raw.updatedAt : def.updatedAt,
    modelId: typeof raw.modelId === 'string' ? raw.modelId : null,
    sampling,
    adapters: Array.isArray(raw.adapters) ? (raw.adapters as NovelProject['adapters']) : null,
    budget,
    povTense: typeof raw.povTense === 'string' ? raw.povTense : ''
  } as NovelProject
}

function normalizeOutline(raw: unknown): NovelOutline {
  if (!isObject(raw) || !Array.isArray(raw.chapters)) throw new Error('outline.json could not be read: it has no list of chapters.')
  const chapters = raw.chapters.map((c, ci): NovelChapter => {
    if (!isObject(c) || typeof c.id !== 'string' || !c.id) throw new Error(`outline.json could not be read: chapter ${ci + 1} has no id.`)
    if (!Array.isArray(c.scenes)) throw new Error(`outline.json could not be read: chapter ${ci + 1} has no list of scenes.`)
    const scenes = c.scenes.map((s, si): NovelScene => {
      if (!isObject(s) || typeof s.id !== 'string' || !s.id) throw new Error(`outline.json could not be read: scene ${si + 1} of chapter ${ci + 1} has no id.`)
      if (!validSceneFile(s.file)) throw new Error(`outline.json could not be read: scene "${String(s.title ?? s.id)}" has no valid file name.`)
      const status = ['idea', 'beats', 'draft', 'revised'].includes(s.status as string) ? s.status : 'idea'
      return {
        ...(s as object),
        id: s.id,
        title: typeof s.title === 'string' ? s.title : 'Untitled scene',
        file: s.file,
        beats: typeof s.beats === 'string' ? s.beats : '',
        summary: typeof s.summary === 'string' ? s.summary : '',
        summaryOf: typeof s.summaryOf === 'string' ? s.summaryOf : '',
        status,
        pov: typeof s.pov === 'string' ? s.pov : null,
        present: Array.isArray(s.present) ? s.present.filter((x): x is string => typeof x === 'string') : [],
        sticky: Array.isArray(s.sticky) ? s.sticky.filter((x): x is string => typeof x === 'string') : [],
        targetWords: typeof s.targetWords === 'number' && s.targetWords > 0 ? s.targetWords : null
      } as NovelScene
    })
    return {
      ...(c as object),
      id: c.id,
      title: typeof c.title === 'string' ? c.title : 'Untitled chapter',
      act: typeof c.act === 'string' ? c.act : '',
      summary: typeof c.summary === 'string' ? c.summary : '',
      summaryOf: typeof c.summaryOf === 'string' ? c.summaryOf : '',
      scenes
    } as NovelChapter
  })
  return { ...(raw as object), format: typeof raw.format === 'number' ? raw.format : NOVEL_FORMAT, chapters } as NovelOutline
}

/** A trash manifest's outline fragment is untrusted: run it through the outline reader's rules. */
function cleanTrashOutline(raw: unknown): TrashOutline {
  try {
    if (!isObject(raw) || typeof raw.index !== 'number' || !Number.isFinite(raw.index)) throw new Error('bad position')
    if (raw.kind === 'scene') {
      if (typeof raw.chapterId !== 'string') throw new Error('bad chapter')
      const scene = normalizeOutline({ chapters: [{ id: 'x', scenes: [raw.scene] }] }).chapters[0].scenes[0]
      return { kind: 'scene', chapterId: raw.chapterId, index: raw.index, scene }
    }
    if (raw.kind === 'chapter') {
      const chapter = normalizeOutline({ chapters: [raw.chapter] }).chapters[0]
      return { kind: 'chapter', index: raw.index, chapter }
    }
    throw new Error('bad kind')
  } catch (err) {
    throw new Error(`The trash item is damaged (${errText(err).replace('outline.json could not be read: ', '')}).`)
  }
}

/** Whether the outline already lists the trashed scene, or the trashed chapter with all its scenes, under the same ids and files. */
function stillListed(outline: NovelOutline, part: TrashOutline): boolean {
  if (part.kind === 'chapter' && !findChapter(outline, part.chapter.id)) return false
  const scenes = part.kind === 'scene' ? [part.scene] : part.chapter.scenes
  return scenes.every((s) => findScene(outline, s.id)?.scene.file === s.file)
}

const json = (value: unknown): Buffer => Buffer.from(`${JSON.stringify(value, null, 2)}\n`, 'utf8')

type WordCounts = Map<string, { key: string; words: number }>

export class NovelStore {
  private projects = new Map<string, OpenProject>()
  /** The word counts of the last project list, by file path (listProjects): a file with the same time and size is not read again. */
  private listWords: WordCounts = new Map()

  constructor(private opts: StoreOptions) {}

  // ---------------------------------------------------------------------------------------------
  // Root and project list
  // ---------------------------------------------------------------------------------------------

  /** The projects folder, created on first use. */
  async root(): Promise<string> {
    const setting = this.opts.rootSetting().trim()
    const dir = setting && isAbsolute(setting) ? setting : join(this.opts.documents(), 'RulZ Novels')
    await fs.mkdir(dir, { recursive: true })
    return dir
  }

  /** The projects in the projects folder, in no set order; null when the folder could not be read. */
  private async projectsInRoot(): Promise<{ folder: string; title: string; project: NovelProject | null }[] | null> {
    const root = await this.root()
    const entries = await fs.readdir(root, { withFileTypes: true }).catch(() => null)
    if (!entries) return null
    const out: { folder: string; title: string; project: NovelProject | null }[] = []
    for (const e of entries) {
      if (!e.isDirectory() || e.name.startsWith('.')) continue
      const folder = join(root, e.name)
      const pj = await readBytes(folder, join(folder, 'project.json')).catch(() => null)
      if (!pj) continue
      try {
        const project = normalizeProject(parseJsonBytes(pj, 'project.json'), e.name)
        out.push({ folder, title: project.title, project })
      } catch {
        // Broken project.json: still listed so the user can open it and see why it is blocked.
        out.push({ folder, title: e.name, project: null })
      }
    }
    return out
  }

  /** The folders and titles listProjects shows, without counting any words. */
  async listProjectFolders(): Promise<{ folder: string; title: string }[]> {
    return ((await this.projectsInRoot()) ?? []).map(({ folder, title }) => ({ folder, title }))
  }

  async listProjects(): Promise<NovelProjectSummary[]> {
    const found = await this.projectsInRoot()
    if (!found) return []
    const out: NovelProjectSummary[] = []
    // Only the files of this list are kept, so the counts of deleted scenes and projects go.
    const counts: WordCounts = new Map()
    for (const { folder, title, project } of found) {
      if (project) out.push({ id: project.id, title, folder, updatedAt: project.updatedAt, words: await this.countWords(folder, counts) })
      else out.push({ id: '', title, folder, updatedAt: (await fs.stat(join(folder, 'project.json')).catch(() => null))?.mtime.toISOString() ?? '', words: 0 })
    }
    this.listWords = counts
    return out.sort((a, b) => (a.updatedAt < b.updatedAt ? 1 : a.updatedAt > b.updatedAt ? -1 : 0))
  }

  /** Words in a closed project's scenes; 0 when the outline cannot be read. */
  private async countWords(folder: string, counts: WordCounts): Promise<number> {
    try {
      const bytes = await readBytes(folder, join(folder, 'outline.json'))
      if (!bytes) return 0
      const outline = normalizeOutline(parseJsonBytes(bytes, 'outline.json'))
      let n = 0
      for (const c of outline.chapters) {
        for (const s of c.scenes) {
          const path = join(folder, 'manuscript', s.file)
          // Before the read, so a write in between is seen next time.
          const st = await fs.stat(path).catch(() => null)
          if (!st) continue
          const key = `${st.mtimeMs}:${st.size}`
          let hit = this.listWords.get(path)
          if (hit?.key !== key) {
            const b = await readBytes(folder, path).catch(() => null)
            if (!b) continue
            hit = { key, words: wordCount(decodeBytes(b).text) }
          }
          counts.set(path, hit)
          n += hit.words
        }
      }
      return n
    } catch {
      return 0
    }
  }

  async createProject(title: string, owner: string = WINDOW_OWNER): Promise<NovelProjectState> {
    const clean = typeof title === 'string' ? title.trim() : ''
    if (!clean) throw new Error('The project needs a title.')
    const root = await this.root()
    const base = folderNameFor(clean)
    let folder = ''
    for (let n = 1; ; n++) {
      const candidate = join(root, n === 1 ? base : `${base} ${n}`)
      try {
        await fs.mkdir(candidate)
        folder = candidate
        break
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err
        if (n > 500) throw new Error('Could not find a free folder name for the project.')
      }
    }
    const tmp = join(folder, '.rulz', 'tmp')
    for (const d of ['bible', 'manuscript', '.rulz']) await fs.mkdir(join(folder, d), { recursive: true })
    const project = defaultProject(clean)
    try {
      const own = this.opts.newProjectSampling?.()
      if (own) project.sampling = structuredClone(own)
    } catch (err) {
      // A start sampling that cannot be read must not stop a project from being created.
      console.warn('Could not read the start sampling for the new project:', err)
    }
    const now = new Date().toISOString()
    if (!project.id) project.id = newId('p')
    project.createdAt ||= now
    project.updatedAt ||= now
    const sceneId = newId('s')
    const file = sceneFileName(0, 'Scene 1', sceneId, [])
    const outline: NovelOutline = {
      format: NOVEL_FORMAT,
      chapters: [
        {
          id: newId('c'),
          title: 'Chapter 1',
          act: '',
          summary: '',
          summaryOf: '',
          scenes: [{ id: sceneId, title: 'Scene 1', file, beats: '', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null }]
        }
      ]
    }
    await writeBytesAtomic(folder, join(folder, 'project.json'), tmp, json(project))
    await writeBytesAtomic(folder, join(folder, 'outline.json'), tmp, json(outline))
    await writeBytesAtomic(folder, join(folder, 'style.md'), tmp, Buffer.alloc(0))
    await writeBytesAtomic(folder, join(folder, 'manuscript', file), tmp, Buffer.alloc(0))
    return this.openProject(folder, owner)
  }

  // ---------------------------------------------------------------------------------------------
  // Open / close
  // ---------------------------------------------------------------------------------------------

  hasOpenProject(): boolean {
    return this.projects.size > 0
  }

  /** Tells every listener about a change, tagged with who caused it. A failing listener never fails the change. */
  private announce(change: NovelChange): void {
    try {
      this.opts.emit(change, originStore.getStore())
    } catch (err) {
      console.warn('Writing: change listener failed:', err)
    }
  }

  /**
   * The new outline/project/bible state, announced and returned. `unlessOlder`: not announced when one begun after it
   * was sent meanwhile (that one has everything this one has).
   */
  private async publish(p: OpenProject, unlessOlder = false): Promise<NovelProjectState> {
    const n = (p.stateBegun = (p.stateBegun ?? 0) + 1)
    const state = await this.state(p)
    if (unlessOlder && (p.stateSent ?? 0) > n) return state
    p.stateSent = Math.max(p.stateSent ?? 0, n)
    this.announce({ kind: 'state', folder: p.folder, state })
    return state
  }

  /**
   * publish() for a file that changed outside the app. Many can change at once (a sync, a git checkout), so those that
   * arrive while a state is being built share the next one. Resolves once a state begun after the call was announced.
   */
  private publishFollowing(p: OpenProject): Promise<unknown> {
    p.followingNext ??= (p.following ?? Promise.resolve())
      .catch(() => undefined)
      .then(() => {
        p.followingNext = undefined
        // Started by whichever change came first, so it has no origin of its own.
        return (p.following = originStore.run(undefined, () => this.publish(p)))
      })
    return p.followingNext
  }

  /** Text-file hash of a user file, for announcing a restored file. */
  private async hashOf(p: OpenProject, rel: string): Promise<string> {
    const bytes = await readBytes(p.folder, join(p.folder, ...rel.split('/'))).catch(() => null)
    return bytes ? sha256(bytes) : ''
  }

  private get(folder: string): OpenProject {
    const p = typeof folder === 'string' ? this.projects.get(projectKey(folder)) : undefined
    if (!p) throw new Error('That project is not open.')
    return p
  }

  /** The state of an open project (for phone writing runs). */
  async projectState(folder: string): Promise<NovelProjectState> {
    return this.state(this.get(folder))
  }

  async openProject(folder: string, owner: string = WINDOW_OWNER): Promise<NovelProjectState> {
    if (typeof folder !== 'string' || !isAbsolute(folder)) throw new Error('The project folder must be a full path.')
    const key = projectKey(folder)
    const open = this.projects.get(key)
    if (open) {
      open.owners.add(owner)
      // A file that changed outside while the watcher's delay was still running is found here: announce it.
      const changed = await this.exclusive(open, () => this.loadJson(open, false))
      if (changed) await originStore.run(undefined, () => this.publish(open))
      return this.state(open)
    }
    const st = await fs.stat(folder).catch(() => null)
    if (!st?.isDirectory()) throw new Error('That folder does not exist.')
    if (!(await readBytes(folder, join(folder, 'project.json')))) throw new Error('That folder is not a RulZ novel project (there is no project.json in it).')
    const p: OpenProject = {
      folder: resolve(folder),
      owners: new Set(),
      project: defaultProject(basename(folder)),
      outline: emptyOutline(),
      blocked: null,
      jsonErr: { 'project.json': null, 'outline.json': null },
      hashes: new Map(),
      watcher: null,
      lastSnap: new Map(),
      sessionSnapped: new Set(),
      chain: Promise.resolve(),
      entryCache: new Map(),
      wordCache: new Map(),
      stateDoc: emptyDoc(),
      stateProblem: null,
      stateCanReset: false,
      stateExisted: false,
      checks: emptyChecks(),
      checksProblem: null,
      records: new Set(),
      recordHold: null,
      recordsOff: false
    }
    await this.loadJson(p, false)
    // Another owner may have opened the same folder while this one was reading it.
    const raced = this.projects.get(key)
    if (raced) {
      raced.owners.add(owner)
      return this.state(raced)
    }
    p.owners.add(owner)
    this.projects.set(key, p)
    if (this.opts.watch !== false) {
      // A watcher event is not anybody's request, whatever request happened to start the watcher.
      p.watcher = new ProjectWatcher(p.folder, (rel) => runAs(undefined, () => void this.onExternalChange(p.folder, rel).catch((err) => console.warn('Writing: watcher event failed:', err))))
      p.watcher.start()
    }
    return this.state(p)
  }

  /** Removes `owner` from the project; the watcher stops and the project is dropped only when nobody else has it open. */
  async closeProject(folder: string, owner: string = WINDOW_OWNER): Promise<void> {
    const key = projectKey(folder)
    const p = this.projects.get(key)
    if (!p) return
    p.owners.delete(owner)
    if (p.owners.size > 0) return
    p.watcher?.stop()
    this.projects.delete(key)
    p.recordsOff = true
    // Appends admitted before this point finish (in order, behind each other); none is admitted after it.
    // A Delete records that is running finishes first.
    while (p.recordHold) await p.recordHold
    await Promise.allSettled([...p.records])
    await p.chain.catch(() => undefined)
  }

  /** Closes every project `owner` holds (a phone connection that ended). */
  async releaseOwner(owner: string): Promise<void> {
    for (const p of [...this.projects.values()]) {
      if (p.owners.has(owner)) await this.closeProject(p.folder, owner)
    }
  }

  /** Who has a project open (tests and diagnostics). */
  ownersOf(folder: string): string[] {
    return [...(this.projects.get(projectKey(folder))?.owners ?? [])]
  }

  dispose(): void {
    for (const p of this.projects.values()) p.watcher?.stop()
    this.projects.clear()
  }

  private exclusive<T>(p: OpenProject, fn: () => Promise<T>): Promise<T> {
    // A project being moved to the Recycle Bin takes no new work: it would recreate folders at the old path.
    if (p.deleting) return Promise.reject(new Error(DELETING_MESSAGE))
    const next = p.chain.catch(() => undefined).then(fn)
    p.chain = next
    return next
  }

  // ---------------------------------------------------------------------------------------------
  // project.json / outline.json (main owns them; a broken file blocks the project, never resets it)
  // ---------------------------------------------------------------------------------------------

  /**
   * Reads project.json and outline.json when they differ from what the app last saw. Returns true when the
   * in-memory state changed. A file that does not parse sets `blocked` and keeps the last good values.
   */
  private async loadJson(p: OpenProject, announce: boolean): Promise<boolean> {
    const files = [
      { rel: 'project.json', what: 'project.json' },
      { rel: 'outline.json', what: 'outline.json' }
    ] as const
    let changed = false
    for (const f of files) {
      const bytes = await readBytes(p.folder, join(p.folder, f.rel))
      const hash = bytes ? sha256(bytes) : ''
      const known = p.hashes.get(f.rel)
      if (known !== undefined && known === hash) continue
      p.hashes.set(f.rel, hash)
      // Changed outside since the app last saw it: the next write must snapshot this version first (rule 5).
      if (known !== undefined) p.lastSnap.delete(f.rel)
      changed = true
      try {
        if (!bytes) throw new Error(`${f.what} is missing.`)
        const parsed = parseJsonBytes(bytes, f.what)
        if (f.rel === 'project.json') p.project = normalizeProject(parsed, basename(p.folder))
        else p.outline = normalizeOutline(parsed)
        p.jsonErr[f.rel] = null
      } catch (err) {
        p.jsonErr[f.rel] = errText(err)
      }
    }
    p.blocked = p.jsonErr['project.json'] ?? p.jsonErr['outline.json']
    if (await this.loadStateFile(p)) changed = true
    if (await this.loadChecksFile(p)) changed = true
    if (changed && announce) this.announce({ kind: 'state', folder: p.folder, state: await this.state(p) })
    return changed
  }

  /** Reads state.json when it differs from what the app last saw. A damaged file sets a problem; it is never replaced. */
  private async loadStateFile(p: OpenProject): Promise<boolean> {
    const target = join(p.folder, 'state.json')
    let bytes: Buffer | null
    try {
      // A link out of the project must not be read (assertAppPath only checks paths under .rulz).
      await this.guard(p, target)
      bytes = await readBytes(p.folder, target)
    } catch (err) {
      // Still locked after the retries, or a link out of the project: say so, and look again next time.
      const msg = `state.json could not be read: ${errText(err)}`
      const changed = p.stateProblem !== msg
      p.stateDoc = emptyDoc()
      p.stateProblem = msg
      p.stateCanReset = false
      p.hashes.delete('state.json')
      p.lastSnap.delete('state.json')
      // readBytes turns a missing file into null, not an error, so the file is there: a later disappearance is a problem.
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') p.stateExisted = true
      return changed
    }
    const hash = bytes ? sha256(bytes) : ''
    const known = p.hashes.get('state.json')
    if (known !== undefined && known === hash) return false
    p.hashes.set('state.json', hash)
    // A change made outside: the next write must snapshot this version first.
    if (known !== undefined) p.lastSnap.delete('state.json')
    const parsed = parseStateBytes(bytes, p.stateExisted)
    if (bytes) p.stateExisted = true
    p.stateDoc = parsed.doc
    p.stateProblem = parsed.problem
    p.stateCanReset = parsed.canReset
    return true
  }

  /** Reads .rulz/checks.json when it differs from what the app last saw. An unreadable file means dismissals are ignored and never written. */
  private async loadChecksFile(p: OpenProject): Promise<boolean> {
    const key = '.rulz/checks.json'
    const target = join(p.folder, '.rulz', 'checks.json')
    let bytes: Buffer | null
    try {
      await this.guard(p, target, join(p.folder, '.rulz'))
      bytes = await readBytes(p.folder, target)
    } catch (err) {
      const msg = `.rulz/checks.json could not be read: ${errText(err)}`
      const changed = p.checksProblem !== msg
      p.checks = emptyChecks()
      p.checksProblem = msg
      p.hashes.delete(key)
      return changed
    }
    const hash = bytes ? sha256(bytes) : ''
    const known = p.hashes.get(key)
    if (known !== undefined && known === hash) return false
    p.hashes.set(key, hash)
    const parsed = parseChecksBytes(bytes)
    p.checks = parsed.doc
    p.checksProblem = parsed.problem
    return true
  }

  /** Writes a JSON file after snapshotting what is on disk. The caller holds the project's exclusive lock. */
  private async writeJson(p: OpenProject, rel: 'project.json' | 'outline.json', value: unknown): Promise<void> {
    const target = join(p.folder, rel)
    const disk = await readBytes(p.folder, target)
    if (disk) await this.snapshot(p, rel, disk, JSON_SNAPSHOT_GAP_MS)
    const bytes = json(value)
    await serialized(target, () => writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes))
    p.hashes.set(rel, sha256(bytes))
  }

  /**
   * Runs `change` on fresh outline/project data and writes the result. If a file changed on disk between the
   * refresh and the write, the whole step runs again on the new data (ops address things by id, so they apply).
   */
  private mutate<T>(p: OpenProject, fn: () => Promise<{ result: T; project?: boolean; outline?: boolean }>, lockFiles: string[] = []): Promise<T> {
    // S3 `lockFiles`: guarded scene files (11.5), held from the first check to the last write (see withFileLocks).
    return this.exclusive(p, () => this.withFileLocks(p, lockFiles, async () => {
      for (let attempt = 0; ; attempt++) {
        await this.loadJson(p, true)
        if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
        // Memory goes back to this whenever fn's change does not reach the disk.
        const before = { project: p.project, outline: p.outline }
        const { result, project, outline } = await fn()
        const stale = async (rel: string): Promise<boolean> => {
          const disk = await readBytes(p.folder, join(p.folder, rel))
          return (disk ? sha256(disk) : '') !== p.hashes.get(rel)
        }
        try {
          if ((project && (await stale('project.json'))) || (outline && (await stale('outline.json')))) {
            if (attempt >= 2) throw new Error('The project files keep changing on disk. Try again in a moment.')
            // fn mutated memory only; loadJson sees the changed hash, reloads that file, and fn runs again.
            Object.assign(p, before)
            continue
          }
          if (outline) {
            await this.writeJson(p, 'outline.json', p.outline)
            before.outline = p.outline
          }
          if (project) await this.writeJson(p, 'project.json', p.project)
        } catch (err) {
          Object.assign(p, before)
          throw err
        }
        return result
      }
    }))
  }

  /**
   * S3 (docs/guided-writing-design.md 11.1): runs `fn` on the project chain after checking, on fresh data, that the
   * scene is in the outline; a scene that is gone is refused with SceneGoneError, a blocked project with its reason.
   * `fn` touches only the scene's guided folder and never calls another NovelStore method (it would wait for itself).
   * Callers hold the ipc queue and the GuidedStore chain (lock order 1, 2, then this, 3).
   */
  async withScene<T>(folder: string, sceneId: string, fn: (scene: GuidedSceneRef) => Promise<T>): Promise<T> {
    const p = this.get(folder)
    if (!validSceneId(sceneId)) throw new Error(GUIDED_SCENE_BAD_ID_MESSAGE)
    return this.exclusive(p, async () => {
      await this.loadJson(p, true)
      if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
      const f = findScene(p.outline, sceneId)
      if (!f) throw new SceneGoneError()
      return fn({
        folder: p.folder,
        sceneId,
        chapterId: f.chapter.id,
        file: f.scene.file,
        scene: structuredClone(f.scene),
        novel: () => ({ outline: structuredClone(p.outline), state: structuredClone(stateFileOf(p.stateDoc, p.stateProblem, p.stateCanReset)) })
      })
    })
  }

  /** S3: the guard's scene file must still have the guard's byte hash. Read with readBytes (rule 2 at withFileLocks). */
  private async checkFileGuard(p: OpenProject, g: SceneFileGuard): Promise<void> {
    const path = join(p.folder, ...g.file.split('/'))
    await this.guard(p, path)
    const bytes = await readBytes(p.folder, path)
    if ((bytes ? sha256(bytes) : '') !== g.hash) throw new SceneFileChangedError(g.file)
  }

  /** S3: guidedFiles for these scenes, only paths of GUIDED_TRASH_PATH's form (restoreFiles refuses any other). */
  private async guidedFilesOf(p: OpenProject, sceneIds: string[]): Promise<string[]> {
    if (!this.opts.guidedFiles || sceneIds.length === 0) return []
    return (await this.opts.guidedFiles(p.folder, sceneIds)).filter((rel) => GUIDED_TRASH_PATH.test(rel))
  }

  /** S3: the scenes of `sceneIds` with guided work that counts as started (never blank). */
  private async startedOf(p: OpenProject, sceneIds: string[]): Promise<Set<string>> {
    if (!this.opts.guidedWork || sceneIds.length === 0) return new Set()
    return (await this.opts.guidedWork(p.folder, sceneIds)).started
  }

  /**
   * `expect` (optional) is compare-and-set: each key must still hold that value inside the same exclusive section as
   * the write, else ProjectConflictError is thrown and nothing is written.
   */
  async projectPatch(folder: string, patch: ProjectPatch, expect?: ProjectExpect): Promise<NovelProject> {
    const p = this.get(folder)
    const saved = await this.mutate(p, async () => {
      for (const [k, v] of Object.entries(expect ?? {}) as ['title' | 'povTense' | 'modelId', string | null | undefined][]) {
        if (v !== undefined && p.project[k] !== v) throw new ProjectConflictError(k)
      }
      const next: NovelProject = { ...p.project }
      if (patch.title !== undefined) {
        if (typeof patch.title !== 'string' || !patch.title.trim()) throw new Error('The project title cannot be empty.')
        next.title = patch.title.trim()
      }
      if (patch.modelId !== undefined) next.modelId = typeof patch.modelId === 'string' && patch.modelId ? patch.modelId : null
      if (patch.sampling !== undefined) next.sampling = { ...next.sampling, ...patch.sampling }
      if (patch.adapters !== undefined) next.adapters = Array.isArray(patch.adapters) ? patch.adapters : null
      if (patch.povTense !== undefined) next.povTense = String(patch.povTense)
      if (patch.recording !== undefined) next.recording = patch.recording !== false
      if (patch.budget !== undefined) {
        const b = { ...next.budget, ...patch.budget }
        const share = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : d)
        next.budget = {
          ...next.budget,
          replyTokens: Number.isFinite(b.replyTokens) ? Math.max(16, Math.round(b.replyTokens)) : next.budget.replyTokens,
          proseShare: share(b.proseShare, next.budget.proseShare),
          bibleShare: share(b.bibleShare, next.budget.bibleShare)
        }
      }
      next.updatedAt = new Date().toISOString()
      p.project = next
      return { result: next, project: true }
    })
    await this.publish(p)
    return saved
  }

  /**
   * `expect` (optional) is compare-and-set (docs/guided-writing-design.md, 10.2): it is checked inside `mutate`, on
   * fresh data and again after a retry, before any op; a failed check throws OutlineConflictError and writes nothing.
   * removeBlankScene / removeBlankChapter targets whose file has words or an unsaved-edit journal are not blank (the
   * whole patch is refused). Files of removed scenes are deleted afterwards only while they are still 0 bytes.
   */
  async outlinePatch(folder: string, ops: OutlineOp[], expect?: OutlineExpect[]): Promise<NovelProjectState> {
    const p = this.get(folder)
    if (!Array.isArray(ops)) throw new Error('The outline changes must be a list.')
    if (expect !== undefined && expect !== null) {
      if (!Array.isArray(expect)) throw new Error('The outline expectations must be a list.')
      if (expect.length > 1000) throw new Error('Too many outline expectations in one request.')
    }
    // S3 file expectations (11.5): the scene file's lock is held for the whole patch and its bytes are compared inside
    // it. Such a patch may not remove blank scenes (rule 1 at withFileLocks).
    const fileGuards = (expect ?? []).filter((e) => !!e && typeof (e as { file?: unknown }).file === 'string').map(sceneGuardOf)
    if (fileGuards.length > 0 && ops.some((op) => !!op && (op.op === 'removeBlankScene' || op.op === 'removeBlankChapter'))) {
      throw new Error('An outline change guarded by a scene file cannot remove blank scenes or chapters.')
    }
    let removed: string[] = []
    await this.mutate(p, async () => {
      if (expect) checkOutlineExpect(p.outline, expect)
      for (const g of fileGuards) await this.checkFileGuard(p, g)
      const existing = await this.manuscriptFiles(p)
      const nonEmptyFiles = await this.nonEmptySceneFiles(p, ops, existing)
      const { outline, createdFiles, removedFiles } = applyOutlineOps(p.outline, ops, existing, { nonEmptyFiles })
      // The last attempt's list counts (a retry runs the ops again on fresh data).
      removed = removedFiles
      // Empty scene files first (never over an existing file), so the outline never points at nothing.
      const tmp = join(p.folder, '.rulz', 'tmp')
      for (const file of createdFiles) {
        const rel = `manuscript/${file}`
        const target = join(p.folder, 'manuscript', file)
        if (await readBytes(p.folder, target)) continue
        await writeBytesAtomic(p.folder, target, tmp, Buffer.alloc(0))
        p.hashes.set(lc(rel), sha256(Buffer.alloc(0)))
      }
      p.outline = outline
      return { result: undefined, outline: true }
    }, fileGuards.map((g) => g.file))
    if (removed.length > 0) await this.exclusive(p, () => this.deleteEmptySceneFiles(p, removed))
    return this.publish(p)
  }

  /**
   * The scene files named by removeBlank* ops that are not blank to the store: words in the file (the same count as
   * `words`) or an unsaved-edit journal. Names as the outline has them.
   */
  private async nonEmptySceneFiles(p: OpenProject, ops: OutlineOp[], existing: string[]): Promise<Set<string>> {
    const files = new Set<string>()
    const ids = new Map<string, string>()
    for (const op of ops) {
      if (!op || typeof op !== 'object') continue
      if (op.op === 'removeBlankScene') {
        const f = findScene(p.outline, op.sceneId)
        if (f) {
          files.add(f.scene.file)
          ids.set(f.scene.id, f.scene.file)
        }
      } else if (op.op === 'removeBlankChapter') {
        const f = findChapter(p.outline, op.chapterId)
        if (f) {
          for (const s of f.chapter.scenes) {
            files.add(s.file)
            ids.set(s.id, s.file)
          }
        }
      }
    }
    const out = new Set<string>()
    if (files.size === 0) return out
    // S3 (11.1): a scene with guided work (a version, a submitted round or an approval) is never blank.
    for (const id of await this.startedOf(p, [...ids.keys()])) {
      const file = ids.get(id)
      if (file !== undefined) out.add(file)
    }
    const actual = new Map(existing.map((f) => [lc(f), f]))
    for (const file of files) {
      const rel = `manuscript/${file}`
      const real = actual.get(lc(file))
      if (real && (await this.wordsOf(p, `manuscript/${real}`)) > 0) out.add(file)
      else if (await readJournal(p.folder, rel)) out.add(file)
      else if (real && real !== file && (await readJournal(p.folder, `manuscript/${real}`))) out.add(file)
    }
    return out
  }

  /**
   * After a patch removed blank scenes: deletes each file that no scene of the outline uses, that is still 0 bytes and
   * has no journal. Anything else (a whitespace-only file, a file that changed, one that cannot be deleted) is left
   * as an orphan and logged; text is never deleted. The caller holds the project's exclusive lock.
   */
  private async deleteEmptySceneFiles(p: OpenProject, files: string[]): Promise<void> {
    const used = new Set(p.outline.chapters.flatMap((c) => c.scenes.map((s) => lc(s.file))))
    for (const file of files) {
      if (used.has(lc(file)) || !validSceneFile(file)) continue
      const rel = `manuscript/${file}`
      const target = join(p.folder, 'manuscript', file)
      try {
        await serialized(target, async () => {
          await this.guard(p, target)
          const st = await fs.lstat(target).catch(() => null)
          if (!st) return
          if (!st.isFile() || st.size !== 0 || (await readJournal(p.folder, rel))) {
            console.warn(`Writing: ${rel} was left in place (it is not an empty file any more).`)
            return
          }
          await fs.unlink(target)
          p.hashes.delete(lc(rel))
          p.wordCache.delete(lc(rel))
          this.announce({ kind: 'deleted', folder: p.folder, path: rel })
        })
      } catch (e) {
        console.warn(`Writing: ${rel} could not be deleted and was left in place:`, errText(e))
      }
    }
  }

  private async manuscriptFiles(p: OpenProject): Promise<string[]> {
    if (!(await realInside(p.folder, join(p.folder, 'manuscript')))) return []
    const entries = await fs.readdir(join(p.folder, 'manuscript'), { withFileTypes: true }).catch(() => [])
    // Only files a scene can be: *.md, no dotfiles (a .txt or a sync client's temp file is not offered).
    return entries.filter((e) => e.isFile() && validSceneFile(e.name)).map((e) => e.name)
  }

  // ---------------------------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------------------------

  async state(p: OpenProject): Promise<NovelProjectState> {
    const bible = await this.readBible(p)
    const style = await this.loadText(p, 'style.md', false)
    const files = await this.manuscriptFiles(p)
    const fileSet = new Map(files.filter((f) => /\.md$/i.test(f)).map((f) => [lc(f), f]))
    const words: Record<string, number> = {}
    const missing: string[] = []
    const referenced = new Set<string>()
    /** The name in the outline and the file on the disk. */
    const counted: [string, string][] = []
    for (const c of p.outline.chapters) {
      for (const s of c.scenes) {
        const rel = `manuscript/${s.file}`
        referenced.add(lc(s.file))
        const actual = fileSet.get(lc(s.file))
        if (!actual) missing.push(rel)
        else counted.push([rel, `manuscript/${actual}`])
      }
    }
    const orphans: string[] = []
    for (const [key, name] of fileSet) {
      if (referenced.has(key)) continue
      orphans.push(`manuscript/${name}`)
      counted.push([`manuscript/${name}`, `manuscript/${name}`])
    }
    const counts = await mapLimit(counted, FILES_AT_ONCE, ([, file]) => this.wordsOf(p, file))
    counted.forEach(([rel], i) => (words[rel] = counts[i]))
    return {
      folder: p.folder,
      project: p.project,
      outline: p.outline,
      bible,
      style,
      words,
      missing,
      orphans: orphans.sort(),
      blocked: p.blocked,
      state: stateFileOf(p.stateDoc, p.stateProblem, p.stateCanReset),
      dismissed: p.checks.dismissed,
      checksProblem: p.checksProblem
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Tracked state (state.json) and dismissed check findings (.rulz/checks.json)
  // ---------------------------------------------------------------------------------------------

  /**
   * Applies the valid ops to state.json and returns the rejected ones with reasons. Runs under the project chain
   * on fresh data; if the file changed on disk before the write, the ops are applied again to the new content.
   */
  async statePatch(folder: string, ops: unknown, guard?: SceneFileGuard): Promise<NovelStatePatchResult> {
    const p = this.get(folder)
    if (!Array.isArray(ops)) throw new Error('The state changes must be a list.')
    if (ops.length > 1000) throw new Error('Too many state changes in one request.')
    // S3 (11.5): with a guard, the scene file's lock is held for the whole step and its hash checked before the ops;
    // a changed file throws SceneFileChangedError and nothing is written.
    const g = guard === undefined ? null : sceneGuardOf(guard)
    const target = join(p.folder, 'state.json')
    const result = await this.exclusive(p, () => this.withFileLocks(p, g ? [g.file] : [], async () => {
      for (let attempt = 0; ; attempt++) {
        await this.loadJson(p, true)
        if (p.blocked) {
          const reason = `${p.blocked} The project is read-only until that file is fixed.`
          return { rejected: ops.map((_, index) => ({ index, reason })) }
        }
        if (g) await this.checkFileGuard(p, g)
        const bible = await this.readBible(p)
        const ctx = { pos: scenePositions(p.outline), entryIds: new Set(bible.map((b) => b.id)) }
        const out = applyStateOps({ doc: p.stateDoc, problem: p.stateProblem, canReset: p.stateCanReset }, ops, ctx)
        if (out.applied === 0) return { rejected: out.rejected }
        const doc: StateDoc = { top: p.stateDoc.top, items: out.items }
        const bytes = json(serializeDoc(doc))
        const stale = await serialized(target, async (): Promise<boolean> => {
          if (p.blocked) throw new Error(p.blocked)
          await this.guard(p, target)
          const disk = await readBytes(p.folder, target)
          const diskHash = disk ? sha256(disk) : ''
          if (diskHash !== (p.hashes.get('state.json') ?? '')) return true
          if (disk && disk.length > 0) await this.snapshot(p, 'state.json', disk, SNAPSHOT_GAP_MS)
          if (p.blocked) throw new Error(p.blocked)
          const unchanged = async (): Promise<boolean> => {
            const now = await readBytes(p.folder, target)
            return (now ? sha256(now) : '') === diskHash
          }
          if (!(await writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes, unchanged))) return true
          p.hashes.set('state.json', sha256(bytes))
          p.stateExisted = true
          // Parse what was written, so the indexes of unreadable items match the file again.
          const parsed = parseStateBytes(bytes, true)
          p.stateDoc = parsed.doc
          p.stateProblem = parsed.problem
          p.stateCanReset = parsed.canReset
          return false
        })
        if (stale) {
          if (attempt >= 2) throw new Error('state.json keeps changing on disk. Try again in a moment.')
          // The disk differs from what the app last saw: forget the hash so the next loop reads it and applies the ops again.
          p.hashes.delete('state.json')
          p.lastSnap.delete('state.json')
          continue
        }
        return { rejected: out.rejected }
      }
    }))
    const state = await this.state(p)
    if (!result.rejected || result.rejected.length < ops.length) this.announce({ kind: 'state', folder: p.folder, state })
    return { state, rejected: result.rejected }
  }

  /** Adds or removes a dismissed finding key for a scene in .rulz/checks.json. */
  async dismissFinding(folder: string, sceneId: string, key: string, dismissed: boolean): Promise<NovelProjectState> {
    const p = this.get(folder)
    if (typeof sceneId !== 'string' || !sceneId) throw new Error('The scene is missing.')
    if (typeof key !== 'string' || !key || key.length > 64) throw new Error('That finding key is not valid.')
    if (typeof dismissed !== 'boolean') throw new Error('Dismissed must be true or false.')
    const target = join(p.folder, '.rulz', 'checks.json')
    await this.exclusive(p, async () => {
      for (let attempt = 0; ; attempt++) {
        await this.loadJson(p, true)
        if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
        if (p.checksProblem) throw new Error(`${p.checksProblem} Dismissals are not saved until that file is fixed.`)
        if (!findScene(p.outline, sceneId)) throw new Error('That scene no longer exists.')
        const list = Object.prototype.hasOwnProperty.call(p.checks.dismissed, sceneId) ? p.checks.dismissed[sceneId] : []
        const has = list.includes(key)
        if (dismissed === has) return
        const next: Record<string, string[]> = {}
        for (const [k, v] of Object.entries(p.checks.dismissed)) Object.defineProperty(next, k, { value: v.slice(), enumerable: true, writable: true, configurable: true })
        const updated = dismissed ? [...list, key] : list.filter((x) => x !== key)
        if (updated.length) Object.defineProperty(next, sceneId, { value: updated, enumerable: true, writable: true, configurable: true })
        else delete next[sceneId]
        const bytes = json(serializeChecks({ top: p.checks.top, dismissed: next }))
        const stale = await serialized(target, async (): Promise<boolean> => {
          if (p.blocked) throw new Error(p.blocked)
          const disk = await readBytes(p.folder, target)
          const diskHash = disk ? sha256(disk) : ''
          if (diskHash !== (p.hashes.get('.rulz/checks.json') ?? '')) return true
          const unchanged = async (): Promise<boolean> => {
            const now = await readBytes(p.folder, target)
            return (now ? sha256(now) : '') === diskHash
          }
          if (!(await writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes, unchanged))) return true
          p.hashes.set('.rulz/checks.json', sha256(bytes))
          p.checks = parseChecksBytes(bytes).doc
          return false
        })
        if (!stale) return
        if (attempt >= 2) throw new Error('.rulz/checks.json keeps changing on disk. Try again in a moment.')
        p.hashes.delete('.rulz/checks.json')
      }
    })
    return this.publish(p)
  }

  private async wordsOf(p: OpenProject, rel: string): Promise<number> {
    const path = join(p.folder, ...rel.split('/'))
    const st = await fs.stat(path).catch(() => null)
    if (!st) return 0
    const key = `${st.mtimeMs}:${st.size}`
    const hit = p.wordCache.get(lc(rel))
    if (hit?.key === key) return hit.words
    const bytes = await readBytes(p.folder, path).catch(() => null)
    const words = bytes ? wordCount(decodeBytes(bytes).text) : 0
    p.wordCache.set(lc(rel), { key, words })
    return words
  }

  private async readBible(p: OpenProject): Promise<BibleEntry[]> {
    const dir = join(p.folder, 'bible')
    if (!(await realInside(p.folder, dir))) return []
    const entries = (await fs.readdir(dir, { withFileTypes: true }).catch(() => [])).filter((e) => e.isFile() && /\.md$/i.test(e.name))
    const out: BibleEntry[] = []
    const seen = new Set<string>()
    const stats = await mapLimit(entries, FILES_AT_ONCE, (e) => fs.stat(join(dir, e.name)).catch(() => null))
    for (const [i, e] of entries.entries()) {
      const rel = `bible/${e.name}`
      const path = join(dir, e.name)
      const st = stats[i]
      if (!st) continue
      seen.add(lc(rel))
      const key = `${st.mtimeMs}:${st.size}`
      const hit = p.entryCache.get(lc(rel))
      if (hit?.key === key) {
        out.push(hit.entry)
        continue
      }
      const bytes = await readBytes(p.folder, path).catch(() => null)
      if (!bytes) continue
      const d = decodeBytes(bytes)
      const entry = parseEntry(e.name.replace(/\.md$/i, ''), d.text)
      if (d.readOnly) entry.problems.push('This file is not valid UTF-8, so it is shown read-only.')
      // The baseline for external-change detection; the app has not read this file any other way yet.
      if (!p.hashes.has(lc(rel))) p.hashes.set(lc(rel), d.hash)
      p.entryCache.set(lc(rel), { key, entry })
      out.push(entry)
    }
    for (const k of [...p.entryCache.keys()]) if (!seen.has(k)) p.entryCache.delete(k)
    return out.sort((a, b) => a.name.localeCompare(b.name))
  }

  // ---------------------------------------------------------------------------------------------
  // User-text files
  // ---------------------------------------------------------------------------------------------

  /** Refuses a path that leaves the project through a symlink or junction (links that stay inside are fine). */
  private async guard(p: OpenProject, ...paths: string[]): Promise<void> {
    for (const path of paths) {
      if (!(await realInside(p.folder, path))) throw new Error('That path leads outside the project through a link, so it is not used.')
    }
  }

  /**
   * Runs `fn` holding the per-file keys of `rels` (sorted, so lock order is always the same).
   *
   * S3 guarded calls (docs/guided-writing-design.md 11.5): a file OutlineExpect, statePatch's guard and
   * createGuidedEntry take, in this order, the project chain (exclusive / mutate), the guarded scene files' locks (here),
   * then their own target's lock (outline, state.json or the entry file), as deleteScene and deleteChapter do. No path
   * takes a manuscript lock and then the chain: the `serialized(<file>)` users (saveFile, readFile, journal,
   * discardJournal, onExternalChange, deleteEmptySceneFiles, writeJson, record) never await exclusive or mutate inside
   * their file step. So the guarded calls keep four rules; check any new `serialized` user against them:
   *  1. A guarded outlinePatch is refused if it holds any removeBlank* op (deleteEmptySceneFiles takes manuscript locks).
   *  2. The guard reads the scene file with readBytes, never readFile or loadText (they take the same lock: a hang).
   *  3. The scene lock is released before publish.
   *  4. These rules stay here, next to withFileLocks.
   */
  private withFileLocks<T>(p: OpenProject, rels: string[], fn: () => Promise<T>): Promise<T> {
    const keys = [...new Set(rels.map((r) => join(p.folder, ...r.split('/'))))].sort()
    const run = (i: number): Promise<T> => (i >= keys.length ? fn() : serialized(keys[i], () => run(i + 1)))
    return run(0)
  }

  private userPath(folder: string, rel: unknown): string {
    const clean = cleanRelPath(folder, rel)
    if (!USER_PATH.test(clean)) throw new Error(`"${clean}" is not a file the Writing page edits.`)
    return clean
  }

  /**
   * A read found a file different from the hash the app knew: it changed outside, and the watcher's event (delayed)
   * will find the hash already updated and say nothing. Do what the watcher would: snapshot before the next
   * overwrite, and tell every listener (not as anybody's request).
   */
  private heardLate(p: OpenProject, key: string, rel: string, hash: string, known: string): void {
    p.lastSnap.delete(key)
    originStore.run(undefined, () => {
      if (hash) this.announce({ kind: 'text', folder: p.folder, path: rel, hash })
      else if (known) this.announce({ kind: 'deleted', folder: p.folder, path: rel })
      void this.publish(p).catch(() => undefined)
    })
  }

  /** Reads a user-text file. `remember` false only records a baseline hash when there is none (state builds). */
  private async loadText(p: OpenProject, rel: string, remember: boolean): Promise<NovelTextFile> {
    const path = join(p.folder, ...rel.split('/'))
    await this.guard(p, path, join(p.folder, '.rulz'))
    const bytes = await readBytes(p.folder, path)
    const key = lc(rel)
    if (!bytes) {
      const known = p.hashes.get(key)
      if (remember) p.hashes.set(key, '')
      else if (!p.hashes.has(key)) p.hashes.set(key, '')
      if (remember && known) this.heardLate(p, key, rel, '', known)
      return { path: rel, text: '', hash: '', meta: { ...NEW_FILE_META }, readOnly: false, journal: await this.journalFor(p, rel, '') }
    }
    const d = decodeBytes(bytes)
    const known = p.hashes.get(key)
    if (remember) p.hashes.set(key, d.hash)
    else if (!p.hashes.has(key)) p.hashes.set(key, d.hash)
    if (remember && known !== undefined && known !== d.hash) this.heardLate(p, key, rel, d.hash, known)
    // First look at a file in this session: keep what was there before anything can change it.
    if (remember && !p.sessionSnapped.has(key) && (await this.snapshot(p, rel, bytes))) p.sessionSnapped.add(key)
    return { path: rel, text: d.text, hash: d.hash, meta: d.meta, readOnly: d.readOnly, journal: await this.journalFor(p, rel, d.text) }
  }

  /**
   * The journal if its text differs from the file's. The file's modification time is not used: sync clients
   * and editors touch it, so an older-looking journal can still hold the only copy of an edit. An identical
   * journal is deleted. The renderer compares its baseHash with the file's hash.
   */
  private async journalFor(p: OpenProject, rel: string, diskText: string): Promise<NovelTextFile['journal']> {
    const j = await readJournal(p.folder, rel)
    if (!j) return null
    if (j.text.replace(/\r\n/g, '\n') === diskText) {
      // A blocked project is never written to, so the identical journal just stays.
      if (!p.blocked && !p.deleting) await deleteJournal(p.folder, rel)
      return null
    }
    return j
  }

  async readFile(folder: string, rel: string): Promise<NovelTextFile> {
    const p = this.get(folder)
    const clean = this.userPath(p.folder, rel)
    // A read can snapshot or delete a journal, which would write into a folder being moved away.
    if (p.deleting) throw new Error(DELETING_MESSAGE)
    return serialized(join(p.folder, clean), () => this.loadText(p, clean, true))
  }

  /** Takes a snapshot; `minGapMs` skips it if one was taken for this path that recently. `strict` throws on failure. False when no snapshot exists (blocked project, failure). */
  private async snapshot(p: OpenProject, rel: string, bytes: Buffer, minGapMs = 0, strict = false): Promise<boolean> {
    // A blocked project is never written to, not even under .rulz\; nor is one being deleted.
    if (p.blocked || p.deleting) return false
    const key = lc(rel)
    if (minGapMs && Date.now() - (p.lastSnap.get(key) ?? 0) < minGapMs) return true
    try {
      await takeSnapshot(p.folder, rel, bytes)
      p.lastSnap.set(key, Date.now())
      return true
    } catch (err) {
      if (strict) throw err
      console.warn(`Writing: could not snapshot ${rel}:`, err)
      return false
    }
  }

  async saveFile(req: NovelSaveRequest): Promise<NovelSaveResult> {
    const p = this.get(req.folder)
    const rel = this.userPath(p.folder, req.path)
    if (typeof req.text !== 'string') throw new Error('The text to save is missing.')
    if (p.blocked) return { ok: false, reason: 'blocked' }
    if (p.deleting) return { ok: false, reason: 'error', error: 'This project is being deleted, so nothing was saved.' }
    const target = join(p.folder, ...rel.split('/'))
    // The desktop editor's crash-recovery journal is the desktop's: a save made by a phone leaves it alone (the
    // recovery offers a journal whose text differs from the disk).
    const origin = originStore.getStore()
    const keepJournal = origin !== undefined && origin !== WINDOW_OWNER
    let wrote = false
    /** What this save writes, once it has started to. */
    let mine: string | null = null
    // After a write nothing may turn the answer into an error: the file holds the text. (An edit copy that could not be
    // cleared is offered again only if its text differs from the file.)
    const clearJournal = async (): Promise<void> => {
      if (!keepJournal) await deleteJournal(p.folder, rel).catch((err) => console.warn('Writing: the unsaved-edits copy was not cleared:', errText(err)))
    }
    const saved = async (hash: string): Promise<NovelSaveResult> => {
      p.hashes.set(lc(rel), hash)
      await clearJournal()
      // The watcher's event for this write is ignored (the hash is known now), so announce it here.
      this.announce({ kind: 'text', folder: p.folder, path: rel, hash })
      wrote = true
      return { ok: true, hash }
    }
    const result = await serialized(target, async (): Promise<NovelSaveResult> => {
      try {
        // The project can have become blocked while this save waited in the queue.
        if (p.blocked) return { ok: false, reason: 'blocked' }
        await this.guard(p, target, join(p.folder, '.rulz'))
        const disk = await readBytes(p.folder, target)
        const d = disk ? decodeBytes(disk) : null
        if (d?.readOnly) return { ok: false, reason: 'readOnly' }
        const diskHash = d?.hash ?? ''
        // S3 (guided Approve, 11.5): never write over (or drop) unsaved edits of the desktop Editor, even with force.
        // Checked first: before the hash conflict (whose "the file already holds this text" Approve takes as done) and
        // before the no-change shortcut, which would delete the journal.
        if (req.refuseIfJournal === true) {
          const j = await readJournal(p.folder, rel)
          if (j && j.text.replace(/\r\n/g, '\n') !== (d?.text ?? '')) return { ok: false, reason: 'journal' }
        }
        if (diskHash !== (req.baseHash ?? '') && !req.force) {
          return { ok: false, reason: 'conflict', diskHash, diskText: d?.text ?? '' }
        }
        const key = lc(rel)
        if (!disk) {
          // A file that is gone is only recreated if it still belongs to the project: a late save must not
          // bring back a scene or entry that was just deleted.
          const inOutline = p.outline.chapters.some((c) => c.scenes.some((s) => `manuscript/${lc(s.file)}` === key))
          if (key.startsWith('manuscript/') && !inOutline) return { ok: false, reason: 'error', error: 'This scene is no longer in the outline, so it was not saved.' }
          if (key.startsWith('bible/') && req.force) return { ok: false, reason: 'error', error: 'This entry no longer exists, so it was not saved.' }
        }
        p.entryCache.delete(key)
        p.wordCache.delete(key)
        // An unedited document is never written (it would only change timestamps and wake sync clients). The
        // comparison is of text, so a file with mixed line endings is left alone too.
        if (d && disk && req.text.replace(/\r\n/g, '\n') === d.text) {
          const before = p.hashes.get(key)
          p.hashes.set(key, diskHash)
          await clearJournal()
          // Nothing was written, but if this is the first the app hears of the disk version, others should too.
          if (before !== diskHash) this.announce({ kind: 'text', folder: p.folder, path: rel, hash: diskHash })
          return { ok: true, hash: diskHash }
        }
        const bytes = encodeText(req.text, d?.meta ?? NEW_FILE_META)
        if (disk) {
          if (req.snapshot || req.force) await this.snapshot(p, rel, disk, 0, true)
          else await this.snapshot(p, rel, disk, SNAPSHOT_GAP_MS)
        }
        if (p.blocked) return { ok: false, reason: 'blocked' }
        const unchanged = async (): Promise<boolean> => {
          const now = await readBytes(p.folder, target)
          return (now ? sha256(now) : '') === diskHash
        }
        mine = sha256(bytes)
        if (!(await writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes, unchanged))) {
          const now = await readBytes(p.folder, target)
          // A network drive can report an error although it replaced the file; the retry then finds it changed.
          if (now && sha256(now) === mine) return await saved(mine)
          const nd = now ? decodeBytes(now) : null
          return { ok: false, reason: 'conflict', diskHash: nd?.hash ?? '', diskText: nd?.text ?? '' }
        }
        return await saved(mine)
      } catch (err) {
        // The same for an error that is not tried again: what the file holds decides.
        const now = mine === null ? null : await readBytes(p.folder, target).catch(() => null)
        if (mine !== null && now && sha256(now) === mine) return await saved(mine)
        return { ok: false, reason: 'error', error: errText(err) }
      }
    })
    // The window gets its own saves back in the reply; everyone else also needs what follows from the text
    // (word counts, a bible entry's name, aliases and triggers), which the suppressed watcher event would have sent.
    if (wrote && this.projects.get(projectKey(p.folder)) === p) {
      if (keepJournal) await this.publish(p).catch((err) => console.warn('Writing: state after save failed:', err))
      else this.tellOthers(p)
    }
    return result
  }

  /**
   * The state after a save by the window, for the phones that have the project open. It is announced as the window's own
   * change, so the window does not get it. The save does not wait for it, and saves that come while one is still waiting
   * to be built share it. It is built on the project's chain, so no outline or entry change lands halfway through.
   */
  private tellOthers(p: OpenProject): void {
    if (p.tellOthers || ![...p.owners].some((o) => o.startsWith('phone:'))) return
    p.tellOthers = true
    void runAs(WINDOW_OWNER, () =>
      this.exclusive(p, async () => {
        p.tellOthers = false
        if (this.projects.get(projectKey(p.folder)) === p) await this.publish(p, true)
      })
    ).catch((err) => {
      p.tellOthers = false
      console.warn('Writing: state after save failed:', err)
    })
  }

  async journal(folder: string, rel: string, text: string, baseHash: string): Promise<void> {
    const p = this.get(folder)
    const clean = this.userPath(p.folder, rel)
    if (p.blocked || p.deleting) return
    // Same key as saveFile/readFile: a late journal write cannot land after a save deleted the journal.
    await serialized(join(p.folder, ...clean.split('/')), async () => {
      if (p.blocked) return
      await this.guard(p, join(p.folder, '.rulz'))
      await writeJournal(p.folder, clean, String(text), String(baseHash ?? ''))
    })
  }

  async discardJournal(folder: string, rel: string): Promise<void> {
    const p = this.get(folder)
    const clean = this.userPath(p.folder, rel)
    if (p.blocked || p.deleting) return
    await serialized(join(p.folder, ...clean.split('/')), async () => {
      if (p.blocked || !(await readJournal(p.folder, clean))) return
      await discardJournal(p.folder, clean)
    })
  }

  // ---------------------------------------------------------------------------------------------
  // Bible
  // ---------------------------------------------------------------------------------------------

  async createEntry(folder: string, name: string, kind: BibleKind): Promise<BibleEntry> {
    const p = this.get(folder)
    const clean = typeof name === 'string' ? name.trim() : ''
    if (!clean) throw new Error('The entry needs a name.')
    const entryKind: BibleKind = (['character', 'place', 'lore', 'other'] as const).includes(kind) ? kind : 'other'
    const entry = await this.exclusive(p, async () => {
      if (p.blocked) throw new Error(p.blocked)
      const dir = join(p.folder, 'bible')
      await this.guard(p, dir, join(p.folder, '.rulz'))
      const names = await retryTransient(() => fs.readdir(dir)).catch((err) => {
        if ((err as NodeJS.ErrnoException).code === 'ENOENT') return []
        throw err
      })
      const taken = new Set(names.map((n) => lc(n)))
      const base = slugify(clean)
      const text = formatEntry({ name: clean, kind: entryKind, aliases: [], triggers: [], priority: 50, always: false, body: '' })
      const bytes = Buffer.from(text, 'utf8')
      for (let n = 1, tries = 0; tries < 50; n++) {
        const id = n === 1 ? base : `${base}-${n}`
        if (taken.has(`${id}.md`)) continue
        tries++
        const target = join(dir, `${id}.md`)
        // Never over a file that is there, even one the list did not show.
        const wrote = await serialized(target, async () => {
          await this.guard(p, target)
          const absent = (): Promise<boolean> =>
            fs.lstat(target).then(
              () => false,
              (err) => (err as NodeJS.ErrnoException).code === 'ENOENT'
            )
          return writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes, absent)
        })
        if (!wrote) continue
        p.hashes.set(lc(`bible/${id}.md`), sha256(bytes))
        return parseEntry(id, text)
      }
      throw new Error('No free file name was found for the new entry.')
    })
    await this.publish(p)
    return entry
  }

  /**
   * S3 (11.5): a new entry of a continuity item, guarded by the approved scene file. Holds the scene file's lock, then
   * in one exclusive step: the file guard (SceneFileChangedError), an entry whose front matter has `guided_item: <itemId>`
   * (returned: an earlier try made it), a name or alias match on the fresh bible (returned, nothing created), else the
   * create: the whole text in one write, under the first free name of `name` ("-2", "-3", ... as saveDoc).
   */
  async createGuidedEntry(folder: string, req: GuidedEntryRequest, guard: SceneFileGuard): Promise<GuidedEntryResult> {
    const p = this.get(folder)
    const g = sceneGuardOf(guard)
    if (!req || !validGuidedId('k', req.itemId)) throw new Error('The continuity item id is not valid.')
    const name = typeof req.name === 'string' ? req.name.trim() : ''
    if (!name || name.length > 200) throw new Error('The new entry needs a name of at most 200 characters.')
    if (typeof req.text !== 'string' || req.text.length > 100_000) throw new Error('The new entry text is missing or too long.')
    if (!hasGuidedItem(req.text, req.itemId)) throw new Error('The new entry text does not carry its guided_item key.')
    const result = await this.exclusive(p, () =>
      this.withFileLocks(p, [g.file], async (): Promise<GuidedEntryResult> => {
        await this.loadJson(p, true)
        if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
        await this.checkFileGuard(p, g)
        const dir = join(p.folder, 'bible')
        if (!(await realInside(p.folder, dir))) throw new Error('That path leads outside the project through a link, so it is not used.')
        const names = (await fs.readdir(dir, { withFileTypes: true }).catch(() => [])).filter((e) => e.isFile() && /\.md$/i.test(e.name)).map((e) => e.name)
        // 1. the marker: an earlier try of this item made the entry (its reply was lost). The hash is of what that try
        // wrote (the same text), not of the file now: an author edit made since must read as changed, so Undo refuses.
        for (const file of names) {
          const bytes = await readBytes(p.folder, join(dir, file)).catch(() => null)
          if (bytes && hasGuidedItem(decodeBytes(bytes).text, req.itemId)) return { entryId: file.replace(/\.md$/i, ''), hash: sha256(Buffer.from(req.text, 'utf8')), created: false, matched: 'marker' }
        }
        // 2. a name or alias of the fresh bible
        const bible = await this.readBible(p)
        const ref = resolveEntryRef(bible, name)
        if (ref) {
          const bytes = await readBytes(p.folder, join(dir, `${ref}.md`))
          return { entryId: ref, hash: bytes ? sha256(bytes) : '', created: false, matched: 'name' }
        }
        // 3. the create, never over an existing file
        const taken = new Set(names.map((n) => lc(n)))
        const base = slugify(name)
        const bytes = Buffer.from(req.text, 'utf8')
        for (let n = 1, tries = 0; tries < 50; tries++) {
          let id = n === 1 ? base : `${base}-${n}`
          while (taken.has(lc(`${id}.md`))) id = `${base}-${++n}`
          const rel = `bible/${id}.md`
          const target = join(dir, `${id}.md`)
          const wrote = await serialized(target, async () => {
            await this.guard(p, target, join(p.folder, '.rulz'))
            const absent = async (): Promise<boolean> => !(await fs.lstat(target).catch(() => null))
            if (!(await absent())) return false
            return writeBytesAtomic(p.folder, target, join(p.folder, '.rulz', 'tmp'), bytes, absent)
          })
          if (!wrote) {
            taken.add(lc(`${id}.md`))
            continue
          }
          p.hashes.set(lc(rel), sha256(bytes))
          p.entryCache.delete(lc(rel))
          return { entryId: id, hash: sha256(bytes), created: true, matched: null }
        }
        throw new Error('No free file name was found for the new entry.')
      })
    )
    // After the scene lock is released (rule 3 at withFileLocks).
    if (result.created) {
      this.announce({ kind: 'text', folder: p.folder, path: `bible/${result.entryId}.md`, hash: result.hash })
      await this.publish(p)
    }
    return result
  }

  // ---------------------------------------------------------------------------------------------
  // Deletes and trash
  // ---------------------------------------------------------------------------------------------

  /** Moves files to the trash, then applies the outline change; puts the files back if that write fails. */
  private async trashThenWrite(p: OpenProject, rels: string[], label: string, outline: TrashOutline | undefined, apply?: () => NovelOutline): Promise<void> {
    await this.guard(p, ...rels.map((r) => join(p.folder, ...r.split('/'))), join(p.folder, '.rulz'))
    const manifest = await moveToTrash(p.folder, rels, label, outline)
    const before = p.outline
    try {
      if (apply) {
        // The outline may have been edited outside while the files moved; if so, do not write over it.
        const disk = await readBytes(p.folder, join(p.folder, 'outline.json'))
        if ((disk ? sha256(disk) : '') !== p.hashes.get('outline.json')) {
          throw new Error('outline.json changed on disk while deleting. Nothing was deleted; try again.')
        }
        p.outline = apply()
        await this.writeJson(p, 'outline.json', p.outline)
      }
    } catch (err) {
      p.outline = before
      try {
        await undoTrash(p.folder, manifest)
      } catch (back) {
        throw new Error(`${errText(err)} ${errText(back)}`)
      }
      throw err
    }
  }

  /**
   * `guard` (guided Replace, docs/guided-writing-design.md 10.2 step 5): `expect` is checked on fresh data inside
   * `mutate` (OutlineConflictError), and with `ifUnwritten` a scene whose file has words or an unsaved-edit journal is
   * refused (SceneNotBlankError); both checks and the trash are one step under the project's and the file's locks.
   */
  async deleteScene(folder: string, sceneId: string, guard?: { expect?: OutlineExpect[]; ifUnwritten?: boolean }): Promise<NovelProjectState> {
    const p = this.get(folder)
    await this.mutate(p, async () => {
      if (guard?.expect) checkOutlineExpect(p.outline, guard.expect)
      const found = findScene(p.outline, sceneId)
      if (!found) throw new Error('That scene no longer exists.')
      // S3 (11.1): never while a guided job runs for the scene (the job marks it busy before it checks the scene).
      if (this.opts.sceneBusy?.(p.folder, sceneId)) throw new Error(GUIDED_SCENE_DELETE_BUSY_MESSAGE)
      const removed = removeScene(p.outline, sceneId) // throws for the last scene of a chapter
      const file = `manuscript/${found.scene.file}`
      // S3: the scene's guided folder goes into the same trash item (one manifest, all or nothing).
      const rels = [file, ...(await this.guidedFilesOf(p, [sceneId]))]
      await this.withFileLocks(p, rels, async () => {
        if (
          guard?.ifUnwritten &&
          ((await this.wordsOf(p, file)) > 0 || (await readJournal(p.folder, file)) || (await this.startedOf(p, [sceneId])).has(sceneId))
        ) {
          throw new SceneNotBlankError(found.scene.title)
        }
        await this.trashThenWrite(p, rels, `Scene "${found.scene.title}"`, { kind: 'scene', chapterId: removed.chapterId, index: removed.index, scene: removed.scene }, () => removed.outline)
      })
      this.announce({ kind: 'deleted', folder: p.folder, path: file })
      return { result: undefined }
    })
    return this.publish(p)
  }

  async deleteChapter(folder: string, chapterId: string): Promise<NovelProjectState> {
    const p = this.get(folder)
    await this.mutate(p, async () => {
      const found = findChapter(p.outline, chapterId)
      if (!found) throw new Error('That chapter no longer exists.')
      const sceneIds = found.chapter.scenes.map((s) => s.id)
      if (sceneIds.some((id) => this.opts.sceneBusy?.(p.folder, id))) throw new Error(GUIDED_SCENE_DELETE_BUSY_MESSAGE)
      const removed = removeChapter(p.outline, chapterId)
      const n = found.chapter.scenes.length
      const label = `Chapter "${found.chapter.title}" (${n} ${n === 1 ? 'scene' : 'scenes'})`
      const files = found.chapter.scenes.map((s) => `manuscript/${s.file}`)
      const rels = [...files, ...(await this.guidedFilesOf(p, sceneIds))]
      await this.withFileLocks(p, rels, () => this.trashThenWrite(p, rels, label, { kind: 'chapter', index: removed.index, chapter: removed.chapter }, () => removed.outline))
      for (const rel of files) this.announce({ kind: 'deleted', folder: p.folder, path: rel })
      return { result: undefined }
    })
    return this.publish(p)
  }

  /**
   * S3 `guard` (guided Undo of a new entry, docs/guided-writing-design.md 11.5): under the entry's file lock, inside
   * the exclusive step, the entry's byte hash must be `guard.hash` and an unsaved-edit journal that differs from the disk
   * refuses it (EntryGuardError); the manifest records `guard.trashId` as its opId (the folder keeps its time-stamp
   * name). With a guard an absent entry does not throw: the result says what findTrashOp finds for the opId.
   */
  async deleteEntry(folder: string, entryId: string): Promise<NovelProjectState>
  async deleteEntry(folder: string, entryId: string, guard: DeleteEntryGuard): Promise<DeleteEntryGuardedResult>
  async deleteEntry(folder: string, entryId: string, guard?: DeleteEntryGuard): Promise<NovelProjectState | DeleteEntryGuardedResult> {
    const p = this.get(folder)
    const rel = cleanRelPath(p.folder, `bible/${entryId}.md`)
    if (!USER_PATH.test(rel)) throw new Error('That entry does not exist.')
    if (guard !== undefined) {
      if (!guard || typeof guard.hash !== 'string' || typeof guard.trashId !== 'string' || !/^[A-Za-z0-9_-]{1,100}$/.test(guard.trashId)) {
        throw new Error('The delete guard is not valid.')
      }
    }
    const path = join(p.folder, ...rel.split('/'))
    const absent = async (): Promise<DeleteEntryGuardedResult> => ({ absent: true, op: await findTrashOp(p.folder, (guard as DeleteEntryGuard).trashId) })
    const early = await this.exclusive(p, async (): Promise<DeleteEntryGuardedResult | null> => {
      if (p.blocked) throw new Error(p.blocked)
      if (!(await readBytes(p.folder, path))) {
        if (guard) return absent()
        throw new Error('That entry no longer exists.')
      }
      const gone = await this.withFileLocks(p, [rel], async (): Promise<boolean> => {
        await this.guard(p, path, join(p.folder, '.rulz'))
        if (guard) {
          const bytes = await readBytes(p.folder, path)
          if (!bytes) return true
          const d = decodeBytes(bytes)
          const name = parseEntry(entryId, d.text).name
          if (sha256(bytes) !== guard.hash) throw new EntryGuardError(guidedEntryChangedMessage(name), 'changed')
          const j = await readJournal(p.folder, rel)
          if (j && j.text.replace(/\r\n/g, '\n') !== d.text) throw new EntryGuardError(`${name}'s entry has unsaved edits in the Editor.`, 'journal')
        }
        // The trash lists it by its name, not by the name of its file.
        const kept = await readBytes(p.folder, join(p.folder, ...rel.split('/')))
        const name = kept ? parseEntry(entryId, decodeBytes(kept).text).name : entryId
        await moveToTrash(p.folder, [rel], `Entry "${name}"`, undefined, new Date(), guard ? { opId: guard.trashId } : {})
        p.hashes.set(lc(rel), '')
        p.entryCache.delete(lc(rel))
        return false
      })
      if (gone) return absent()
      this.announce({ kind: 'deleted', folder: p.folder, path: rel })
      return null
    })
    if (early) return early
    const state = await this.publish(p)
    return guard ? { absent: false, state } : state
  }

  /**
   * S3 (the entry Undo proof, docs/guided-writing-design.md 11.5): reads what a pending entry Undo left, under the
   * entry's file lock inside the exclusive step (findTrashOp and the entry's byte hash), decides with settleEntryUndo,
   * and does the one trash step it names (the manifest finalized, or removed when its folder holds no file). Never
   * moves or deletes an entry.
   */
  async settleGuidedEntryUndo(folder: string, entryId: string | null, trashId: string, afterHash: string, name: string): Promise<GuidedEntryUndoSettle> {
    const p = this.get(folder)
    const rel = entryId === null ? null : cleanRelPath(p.folder, `bible/${entryId}.md`)
    if (rel !== null && !USER_PATH.test(rel)) throw new Error('That entry does not exist.')
    return this.exclusive(p, () =>
      this.withFileLocks(p, rel ? [rel] : [], async (): Promise<GuidedEntryUndoSettle> => {
        const op = await findTrashOp(p.folder, trashId)
        const bytes = rel ? await readBytes(p.folder, join(p.folder, ...rel.split('/'))) : null
        const out = settleEntryUndo({ op: op ? { status: op.status, copyHash: op.copyHash } : null, entryHash: bytes ? sha256(bytes) : null }, afterHash, name)
        if (out.settle === 'finalize' && op) await finalizeTrashOp(p.folder, op.id)
        if (out.settle === 'removeManifest' && op) await removeTrashFolder(p.folder, op.id)
        return out
      })
    )
  }

  async trash(folder: string): Promise<NovelTrashItem[]> {
    return listTrash(this.get(folder).folder)
  }

  async restoreTrash(folder: string, id: string): Promise<NovelProjectState> {
    const p = this.get(folder)
    const restored: string[] = []
    await this.mutate(p, async () => {
      const manifest: TrashManifest = await readManifest(p.folder, id)
      let next: NovelOutline | null = null
      // Check the outline side first (the manifest is untrusted JSON), so nothing is moved when it cannot be put back.
      if (manifest.outline) {
        const part = cleanTrashOutline(manifest.outline)
        // The outline still lists it (a crash before the delete's outline write, or an older outline.json put back):
        // only the files are missing.
        if (!stillListed(p.outline, part)) next = reinsert(p.outline, part)
      }
      // S3: guided scene paths (GUIDED_TRASH_PATH) are taken into the file locks like the others.
      const lockRels = manifest.files.flatMap((f) => {
        const rel = restorableFrom(p.folder, f?.from)
        return rel === null ? [] : [rel]
      })
      await this.withFileLocks(p, lockRels, async () => {
        await this.guard(p, join(p.folder, '.rulz'), ...lockRels.map((r) => join(p.folder, ...r.split('/'))))
        await restoreFiles(p.folder, manifest)
        restored.push(...lockRels.filter((r) => USER_PATH.test(r)))
        for (const f of manifest.files) p.hashes.delete(lc(f.from))
        if (next) {
          const before = p.outline
          try {
            p.outline = next
            await this.writeJson(p, 'outline.json', p.outline)
          } catch (err) {
            p.outline = before
            // The outline does not list the files, so they go back into the trash item rather than sit as orphans.
            try {
              await returnToTrash(p.folder, manifest)
            } catch (back) {
              throw new Error(`${errText(err)} ${errText(back)}`)
            }
            throw err
          }
        }
      })
      await removeTrashFolder(p.folder, id)
      return { result: undefined }
    })
    for (const rel of restored) {
      const hash = await this.hashOf(p, rel)
      if (hash) this.announce({ kind: 'text', folder: p.folder, path: rel, hash })
    }
    return this.publish(p)
  }

  async emptyTrash(folder: string): Promise<void> {
    const p = this.get(folder)
    if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
    // On the project chain, like the other trash moves, so it cannot split a chapter's files mid-restore.
    await this.exclusive(p, async () => {
      const dir = trashRoot(p.folder)
      await assertAppPath(p.folder, dir)
      await assertNoLinks(dir)
      if (!(await fs.stat(dir).catch(() => null))) return
      await this.opts.trashItem(dir)
    })
  }

  /**
   * Moves the whole project folder to the Recycle Bin; on failure nothing is deleted and the project stays open.
   * `onDeleting` gets the project's id (null when project.json cannot be read) before the folder is moved, so that what is
   * kept of it elsewhere is gone first, also when the app stops in between; what it returns is called if the delete fails.
   */
  async deleteProject(folder: string, onDeleting?: (projectId: string | null) => Promise<() => void>): Promise<void> {
    if (typeof folder !== 'string' || !isAbsolute(folder)) throw new Error('The project folder must be a full path.')
    const dir = resolve(folder)
    const root = resolve(await this.root())
    if (projectKey(dir) === projectKey(root) || (!isInside(root, dir) && !this.projects.has(projectKey(dir)))) {
      throw new Error('Only a project folder can be deleted here.')
    }
    const pj = await readBytes(dir, join(dir, 'project.json')).catch(() => null)
    if (!pj) throw new Error('That folder is not a RulZ novel project.')
    const open = this.projects.get(projectKey(dir))
    let id = open?.project.id || null
    try {
      id ??= normalizeProject(parseJsonBytes(pj, 'project.json'), basename(dir)).id || null
    } catch {
      // A broken project.json: still deleted, with no id to pass on.
    }
    // The watcher holds the folder open; Windows can refuse to move a folder that is being watched.
    open?.watcher?.stop()
    let undo: (() => void) | undefined
    try {
      if (open) {
        // New saves, journals and snapshots are refused from here on; the ones already queued are waited for below.
        open.deleting = true
        open.recordsOff = true
        while (open.recordHold) await open.recordHold
        await Promise.allSettled([...open.records])
      }
      undo = await onDeleting?.(id)
      await open?.chain.catch(() => undefined)
      // Saves in flight (scene saves, journals, snapshots) run on per-path queues, not the chain, and recreate
      // missing folders: wait for them before the folder is moved.
      await drainFolder(dir)
      await this.opts.trashItem(dir)
    } catch (err) {
      undo?.()
      if (open) {
        open.recordsOff = false
        open.deleting = false
      }
      open?.watcher?.start()
      throw new Error(`Could not move the project folder to the Recycle Bin: ${errText(err)} Nothing was deleted.`)
    }
    this.projects.delete(projectKey(dir))
  }

  // ---------------------------------------------------------------------------------------------
  // Records (stage 4): recording of Writing AI actions, and the training-data export
  // ---------------------------------------------------------------------------------------------

  /** True while appends are allowed: the project is the open one, not blocked, not closing, recording not off. */
  private recordsLive(p: OpenProject): boolean {
    return this.projects.get(projectKey(p.folder)) === p && !p.blocked && !p.recordsOff && p.project.recording !== false
  }

  /** For an append already admitted (tracked): the project may close meanwhile, but it is never written when blocked or recording is off. */
  private recordsAllowed(p: OpenProject): boolean {
    return !p.blocked && p.project.recording !== false
  }

  /** Runs `fn` as a tracked append: it waits while the records are being deleted, and close / delete wait for it. */
  private async trackRecord<T>(p: OpenProject, fn: () => Promise<T>, refused: T): Promise<T> {
    while (p.recordHold) await p.recordHold
    // The project may have been closed or deleted while this waited: then it is not admitted.
    if (!this.recordsLive(p)) return refused
    // No await between the check above and the add below: deleteRecords sets the hold and then looks at the set.
    const run = fn()
    p.records.add(run)
    try {
      return await run
    } finally {
      p.records.delete(run)
    }
  }

  /**
   * S4 (guided writing 12.8): whether Recording is on for a project, by the same tests as recordsLive. 'off': the
   * project's switch is off. 'unavailable': not open, blocked, records being deleted or closing. Reads memory only.
   */
  recordingState(folder: string): 'on' | 'off' | 'unavailable' {
    const p = typeof folder === 'string' ? this.projects.get(projectKey(folder)) : undefined
    if (!p || p.blocked || p.recordsOff || p.recordHold) return 'unavailable'
    if (p.project.recording === false) return 'off'
    return this.recordsLive(p) ? 'on' : 'unavailable'
  }

  /** Appends one line to today's records file. False when it was not written; never throws for I/O. */
  async record(folder: string, line: RecordLine): Promise<boolean> {
    try {
      const p = typeof folder === 'string' ? this.projects.get(projectKey(folder)) : undefined
      if (!p || !this.recordsLive(p)) return false
      const clean = validateRecordLine(line)
      if (!clean) return false
      const text = JSON.stringify(clean)
      if (Buffer.byteLength(text, 'utf8') > MAX_RECORD_BYTES) return false
      const dir = join(p.folder, '.rulz', 'records')
      const target = join(dir, `${localDate((this.opts.now ?? (() => new Date()))())}.jsonl`)
      return await this.trackRecord(p, () =>
        serialized(target, async (): Promise<boolean> => {
          try {
            await assertAppPath(p.folder, target)
            await this.guard(p, dir, target)
            // Right before the folder is created. An admitted append still finishes when the project is closing:
            // close and delete await it, and appends that arrive after the close are refused before they are admitted.
            if (!this.recordsAllowed(p)) return false
            await retryLock(() => fs.mkdir(dir, { recursive: true }))
            await assertAppPath(p.folder, target)
            await this.guard(p, dir, target)
            if (!this.recordsAllowed(p)) return false
            await appendRecordText(target, text)
            return true
          } catch (err) {
            console.warn('Writing: could not record a line:', err)
            return false
          }
        }),
        false
      )
    } catch (err) {
      console.warn('Writing: could not record a line:', err)
      return false
    }
  }

  /** The .jsonl files of a project's records folder, sorted by name. */
  private async recordFiles(p: OpenProject): Promise<{ name: string; path: string; size: number }[]> {
    const dir = join(p.folder, '.rulz', 'records')
    await assertAppPath(p.folder, dir)
    await this.guard(p, dir)
    const out: { name: string; path: string; size: number }[] = []
    const missing = (err: unknown): boolean => (err as NodeJS.ErrnoException)?.code === 'ENOENT'
    const entries = await retryLock(() => fs.readdir(dir, { withFileTypes: true })).catch((err) => {
      if (missing(err)) return []
      throw err
    })
    for (const e of entries) {
      if (!e.isFile() || !/\.jsonl$/i.test(e.name)) continue
      const path = join(dir, e.name)
      await assertAppPath(p.folder, path)
      const st = await retryLock(() => fs.lstat(path)).catch((err) => {
        if (missing(err)) return null
        throw err
      })
      if (st?.isFile()) out.push({ name: e.name, path, size: st.size })
    }
    return out.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
  }

  async recordsInfo(folder: string): Promise<RecordsInfo> {
    const p = this.get(folder)
    const files = await this.recordFiles(p)
    return { files: files.length, bytes: files.reduce((n, f) => n + f.size, 0) }
  }

  /** Moves .rulz/records to the Recycle Bin. Waits for running appends and holds new ones off meanwhile. */
  async deleteRecords(folder: string): Promise<void> {
    const p = this.get(folder)
    if (p.blocked) throw new Error(`${p.blocked} The project is read-only until that file is fixed.`)
    while (p.recordHold) await p.recordHold
    let release: () => void = () => undefined
    p.recordHold = new Promise<void>((r) => (release = r))
    try {
      await Promise.allSettled([...p.records])
      const dir = join(p.folder, '.rulz', 'records')
      await assertAppPath(p.folder, dir)
      await assertNoLinks(dir)
      if (!(await fs.stat(dir).catch(() => null))) return
      await this.opts.trashItem(dir)
    } finally {
      p.recordHold = null
      release()
    }
  }

  /**
   * Writes train.jsonl, pairs.jsonl and manifest.json into a new subfolder of `outDir`. Two passes over the records
   * files, line by line: pass 1 keeps the outcome / viewed / final lines per id, pass 2 joins each request and
   * writes its rows. Bad lines are counted, never fatal.
   */
  async exportRecords(folder: string, outDir: string, opts: RecordsExportOptions): Promise<RecordsExportResult> {
    const p = this.get(folder)
    if (typeof outDir !== 'string' || !isAbsolute(outDir)) throw new Error('Choose a folder to export to.')
    const options: RecordsExportOptions = { editPairs: opts?.editPairs === true, guidedPairs: opts?.guidedPairs === 'samePlan' ? 'samePlan' : 'strict' }
    const outReal = await fs.realpath(outDir).catch(() => null)
    if (!outReal || !(await fs.stat(outReal)).isDirectory()) throw new Error('That export folder does not exist.')
    const projectReal = await fs.realpath(p.folder).catch(() => resolve(p.folder))
    if (isInside(projectReal, outReal) || isInside(p.folder, resolve(outDir))) throw new Error('Choose a folder outside the project: the export cannot go inside it.')
    const files = await this.recordFiles(p)

    const now = (this.opts.now ?? (() => new Date()))()
    const base = `${slugify(p.project.title)}-${localStamp(now)}`
    let sub = ''
    for (let n = 1; ; n++) {
      const candidate = join(outReal, n === 1 ? base : `${base}-${n}`)
      try {
        await fs.mkdir(candidate)
        sub = candidate
        break
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err
        if (n > 500) throw new Error('Could not find a free folder name for the export.')
      }
    }

    const dropped: Record<string, number> = {}
    const joined = new RecordJoin()
    // S4 (12.8): the choice lines of guided approvals and the draft requests they name.
    const guided = new GuidedPairs()
    const tag = Math.random().toString(16).slice(2, 10)
    const train = new LineSink(join(sub, 'train.jsonl'), join(sub, `.train.jsonl.${tag}.tmp`))
    const pairs = new LineSink(join(sub, 'pairs.jsonl'), join(sub, `.pairs.jsonl.${tag}.tmp`))
    const mf = new LineSink(join(sub, 'manifest.json'), join(sub, `.manifest.json.${tag}.tmp`))
    const actions: Record<string, { train: number; pairs: number }> = {}
    try {
      // Pass 1: outcome / viewed / final lines per id, and every bad line counted once.
      for (const f of files) {
        await assertAppPath(p.folder, f.path)
        for await (const raw of readRawLines(f.path)) {
          const r = parseRecordBytes(raw)
          if (r.ok === 'blank') continue
          if (!r.ok) bump(dropped, r.reason)
          else if (r.line.type === 'choice') guided.addChoice(r.line)
          else joined.add(r.line)
        }
      }
      guided.seal()
      // Pass 2: request lines, one at a time.
      await train.open()
      await pairs.open()
      const seen = new Set<string>()
      for (const f of files) {
        await assertAppPath(p.folder, f.path)
        for await (const raw of readRawLines(f.path)) {
          const r = parseRecordBytes(raw)
          if (r.ok !== true || r.line.type !== 'request') continue
          const req = r.line
          if (seen.has(req.id)) {
            bump(dropped, 'duplicate')
            continue
          }
          seen.add(req.id)
          if (isCardAction(req.action)) {
            bump(dropped, 'cards')
            continue
          }
          const meta = joined.get(req.id)
          guided.addRequest(req, !!meta?.outcome)
          const row = exportRequest(req, meta, options)
          if (row.drop) bump(dropped, row.drop)
          const a = (actions[req.action] ??= { train: 0, pairs: 0 })
          if (row.train) {
            await train.write(JSON.stringify(row.train))
            a.train++
          }
          for (const pr of row.pairs) {
            await pairs.write(JSON.stringify(pr))
            a.pairs++
          }
        }
      }
      const orphans = joined.ids().filter((id) => !seen.has(id)).length
      if (orphans) bump(dropped, 'noRequest', orphans)
      // S4 guided pairs: written after the request rows (the join needs every request line first).
      const guidedPairs: Record<string, number> = {}
      for (const g of guided.pairs(options.guidedPairs ?? 'strict', dropped)) {
        await pairs.write(JSON.stringify(g.row))
        const a = (actions[g.action] ??= { train: 0, pairs: 0 })
        a.pairs++
        bump(guidedPairs, g.action)
      }
      for (const k of Object.keys(actions)) if (!actions[k].train && !actions[k].pairs) delete actions[k]
      await train.commit()
      await pairs.commit()
      const manifest = {
        format: 1,
        app: this.opts.appVersion?.() ?? 'unknown',
        created: now.toISOString(),
        project: p.project.title,
        dateRange: { from: files[0]?.name.replace(/\.jsonl$/i, '') ?? null, to: files.length ? files[files.length - 1].name.replace(/\.jsonl$/i, '') : null },
        files: { 'train.jsonl': train.count, 'pairs.jsonl': pairs.count },
        actions,
        // S4 (12.8): guided pairs per action, and `choices` = the scenes with a choice line, whose newest is used for pairs (one per
        // scene, 12.13 B; older choices are counted in `dropped` as guidedSuperseded).
        guided: { choices: guided.choices, pairs: guidedPairs },
        dropped,
        options
      }
      await mf.open()
      await mf.write(JSON.stringify(manifest, null, 2))
      await mf.commit()
    } catch (err) {
      await Promise.all([train.abort(), pairs.abort(), mf.abort()])
      // Leave nothing half-written behind; the subfolder is ours and new.
      for (const n of ['train.jsonl', 'pairs.jsonl', 'manifest.json']) await fs.rm(join(sub, n), { force: true }).catch(() => undefined)
      await fs.rmdir(sub).catch(() => undefined)
      throw new Error(`The export failed: ${errText(err)}`)
    }
    return { outDir: sub, train: train.count, pairs: pairs.count, dropped }
  }

  // ---------------------------------------------------------------------------------------------
  // History
  // ---------------------------------------------------------------------------------------------

  private historyPath(p: OpenProject, rel: unknown): string {
    const clean = cleanRelPath(p.folder, rel)
    if (/^(project|outline|state)\.json$/i.test(clean)) return clean.toLowerCase()
    if (!USER_PATH.test(clean)) throw new Error(`There is no history for "${clean}".`)
    return clean
  }

  async history(folder: string, rel: string): Promise<NovelHistoryItem[]> {
    const p = this.get(folder)
    const clean = this.historyPath(p, rel)
    await this.guard(p, join(p.folder, '.rulz', 'history'))
    return listHistory(p.folder, clean)
  }

  async readSnapshot(folder: string, snapshot: string): Promise<string> {
    const p = this.get(folder)
    const clean = cleanRelPath(p.folder, snapshot, '.rulz/history/')
    if (!clean.toLowerCase().startsWith('.rulz/history/')) throw new Error('That is not a history snapshot.')
    await this.guard(p, join(p.folder, ...clean.split('/')))
    const bytes = await readBytes(p.folder, join(p.folder, ...clean.split('/')))
    if (!bytes) throw new Error('That snapshot no longer exists.')
    return decodeBytes(bytes).text
  }

  // ---------------------------------------------------------------------------------------------
  // Changes made outside the app (called by the watcher; public so tests can call it directly)
  // ---------------------------------------------------------------------------------------------

  async onExternalChange(folder: string, relIn: string): Promise<void> {
    const p = this.projects.get(projectKey(folder))
    if (!p) return
    const rel = relIn.replace(/\\/g, '/')
    const key = lc(rel)
    if (key === 'project.json' || key === 'outline.json' || key === 'state.json') {
      await this.exclusive(p, () => this.loadJson(p, true))
      return
    }
    if (!USER_PATH.test(rel)) return
    const path = join(p.folder, ...rel.split('/'))
    // Same per-path key as saveFile/readFile/journal, so events and saves never interleave.
    await serialized(path, async () => {
      p.entryCache.delete(key)
      p.wordCache.delete(key)
      const st = await fs.stat(path).catch(() => null)
      if (st?.isDirectory()) return
      // A read that fails (still locked after the retries) says nothing: only a missing file is "deleted".
      let bytes: Buffer | null
      try {
        bytes = await readBytes(p.folder, path)
      } catch {
        return
      }
      const hash = bytes ? sha256(bytes) : ''
      const known = p.hashes.get(key)
      if (known === hash) return
      p.hashes.set(key, hash)
      // The next save must snapshot this outside version before it overwrites it (rule 5).
      p.lastSnap.delete(key)
      if (hash) this.announce({ kind: 'text', folder: p.folder, path: rel, hash })
      else if (known) this.announce({ kind: 'deleted', folder: p.folder, path: rel })
      // The outline tree (words, missing, orphans) and the bible list follow the files.
      await this.publishFollowing(p)
    })
  }
}

