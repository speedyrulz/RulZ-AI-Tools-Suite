import { create } from 'zustand'
import type { BibleKind, NovelOutline, NovelSaveResult, NovelTextFile } from '@shared/novel'
import { draftKey, isDirty, isForeign, mustKeep, type Buffer } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { plannedOnly } from '../lib/manuscript'
import { loadPref, savePref } from '../lib/native'
import { readFileCopy } from '../lib/offlineDb'
import { entryPath, flatScenes, scenePath } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { computerText, findMatches, LazyList, packed, planReplace, snippet, type ReplacePlan, type SearchOptions, type Snippet } from '../lib/search'
import { loadUndoTexts, removeUndoTexts, saveUndoTexts, tidyUndoTexts } from '../lib/undoTexts'
import { draftAt, hasDraftFor, historyLocked, loadDrafts, useEntry, useScene, type EditorStore } from './editor'
import { currentComputer, linkedComputerId } from './link'
import { isNews, useProject } from './project'
import { useUi } from './ui'

// Search the project, and find and replace.
//
// Search reads every scene in outline order: the open scene as the editor holds it (unsaved typing included), the
// others with novel:readFile, six at a time, cached by folder and path with their hash. A change event for a file
// drops its cached copy; every change of the link's state (a reconnect misses events) and every project switch drops
// them all. The story bible's entry files are searched the same way (an unsent draft of one wins), and listed apart,
// as a type of their own: Replace takes scenes only.
//
// While the project can't be read on the computer (see notUsable), search goes through the phone's own texts: unsaved
// text in an editor, unsent drafts, then the copies. It only reads: nothing is sent, saved, changed or forgotten. A
// file with no text here is named, never counted as having no match.
//
// Replace all writes text, so its rules keep text from being lost, overwritten or written to the wrong scene:
// - A preview first lists every change per scene; nothing is written until the owner confirms. Scenes that can't be
//   changed safely are left out with the reason: read-only, unsaved changes in the desktop app (a journal), a draft on
//   the phone (unless it is the open scene), a conflict or a draft offer in the editor.
// - The run is bound to the computer, the connection and the open project it started on: after every wait they are
//   checked again, and on a change the run stops and says so. One scene at a time, each checked again at its turn.
// - Nothing is sent for a project that is not open on the computer (see notUsable): one open from the phone's copy or
//   refused by the computer, one not opened again yet after a reconnect, or another project in the same folder.
// - The open scene goes through the editor (applyText: one undo step, the editor's conflict check). Another scene is
//   read again; only when its hash is still the previewed one is it saved, on that hash (the computer's conflict
//   check), with a snapshot of the text it replaces and refused when the desktop has unsaved changes.
// - Before anything is sent for a scene, its texts before and after are kept on the phone (lib/undoTexts) and then
//   its entry in the undo record (Preferences), and both writes are awaited; when one fails nothing is sent. A save
//   without an answer (or answered with an error) is settled by reading the file again: the text after means written,
//   the text before means not written, anything else could not be confirmed.
// - Undo the replace puts back the text before in each scene that still holds exactly the text after (the save is
//   made on that hash, so a scene changed since is never overwritten), through the editor for the open scene.
// - A file that is not there reads as an empty text with no hash. That is never taken for a scene the replace
//   emptied: neither a replace nor Undo makes a deleted file again. Undo stays possible for when it is restored.
// - A new replace takes the place of the last one's undo record only once it changed a scene; until then it carries
//   that record along (`previous`), and a run that changed nothing leaves it as it was. A record with nothing left to
//   undo gives way to the one before it in the same write (and at the start, see loadHeads). When only deleted scenes
//   are left in it, Undo is of the one before (undoOffer), and the later one waits for its scenes to be restored.
// - A run killed half way (the app closed) leaves its record marked as running: the next start shows it as
//   interrupted and offers Undo. A replace is never resumed by itself.

/** How many scene files are read at once. */
const READ_AT_ONCE = 6
const HEADS_KEY = 'searchReplace'
const textsKey = (id: string, n: number): string => `searchReplace.${id}.${n}`
const recordKey = (computerId: string, folder: string): string => `${computerId}\n${folder}`

export const MESSAGES = {
  busy: 'The scene is busy in the editor (a conflict, a draft to answer, or a text being saved), so it was left as it is.',
  changed: 'It changed since the preview, so it was left as it is.',
  unsaved: 'Your latest typing in it could not be saved first, so it was left as it is.',
  journal: 'It has unsaved changes in the desktop app, so it was left as it is.',
  readOnly: 'It is read-only (not plain UTF-8 text), so it was left as it is.',
  blocked: 'The project is read-only on the computer until a damaged file is fixed, so it was left as it is.',
  draft: 'It has unsaved text on this phone, so it was left as it is.',
  opening: 'It is being opened in the editor, so it was left as it is. Try again in a moment.',
  missing: 'It is no longer on the computer, so it was left alone.',
  moved: 'The scene was opened or closed in the editor while it was being changed, so it was left as it is.',
  conflict: 'It changed on the computer meanwhile, so it was left as it is.',
  unconfirmed: 'The computer did not confirm the change. Undo the replace checks it again.',
  notKept: 'The phone could not keep its undo record, so nothing more was changed.',
  stopped: 'Stopped before this scene.',
  connection: 'The connection to the computer or the open project changed, so the rest was not started.',
  changedSince: 'It changed after the replace, so it was left as it is.',
  notChanged: 'The replace had not changed it.',
  gone: 'It is missing on your computer, so it was not searched.',
  alreadyUndone: 'It already held the text from before the replace.',
  lostText: 'The phone no longer has its text from before the replace.',
  unreadText: 'The phone could not read its text from before the replace. Try Undo again.',
  recordsUnread: 'The phone could not read its undo records, so nothing was changed. Try again.',
  undoChanged: 'The computer did not confirm that it was put back, and it has changed since, so it was left as it is.',
  undoUnconfirmed: 'The computer did not confirm that it was put back. Try Undo again.',
  replaceLeft: 'The replace stopped because another project or computer was opened. Open its project on its computer again to see it or undo it here.',
  undoLeft: 'The undo stopped because another project or computer was opened. Open its project on its computer again to undo the rest here.'
} as const

export interface SceneRef {
  sceneId: string
  path: string
  chapterTitle: string
  sceneTitle: string
}

/** One match. Its snippet is only made when it is asked for (from the text that was searched, which the places are of). */
export class Hit {
  constructor(
    private readonly text: string,
    readonly from: number,
    readonly to: number
  ) {}
  get snippet(): Snippet {
    return snippet(this.text, this.from, this.to)
  }
}

/** (Made out here: a function made inside a search would keep the text of every scene it read, for as long as the results.) */
const hitList = (text: string, places: Uint32Array): LazyList<Hit> => new LazyList(places.length / 2, (i) => new Hit(text, places[i * 2], places[i * 2 + 1]))

export interface SceneHits extends SceneRef {
  count: number
  hits: LazyList<Hit>
}

/**
 * A story bible entry. On purpose no SceneRef: it has no `sceneId` and no `path`, so no function that changes scenes
 * (Replace, its preview, Undo) can be handed one.
 */
export interface EntryRef {
  entryId: string
  name: string
  kind: BibleKind
  sceneId?: never
  path?: never
}

export interface EntryHits extends EntryRef {
  count: number
  hits: LazyList<Hit>
  /** The text searched is unsent text on this phone. */
  unsent: boolean
}

/** Fails to compile if a bible result ever fits where a scene is taken. */
type IsFalse<T extends false> = T
export type BibleResultIsNoScene = IsFalse<EntryHits extends SceneRef ? true : false>

export interface SearchResult {
  folder: string
  query: string
  options: SearchOptions
  scenes: SceneHits[]
  total: number
  /** Story bible entries with matches, and how many there are in them. */
  entries: EntryHits[]
  entryTotal: number
  /** The phone's own texts were searched: the computer could not be asked. */
  copies: boolean
  /** Scenes and entries this phone has no text of. */
  notOnPhone: SceneRef[]
  entriesNotOnPhone: EntryRef[]
  /** Scenes and entries that could not be read, with the reason. */
  unread: { ref: SceneRef; reason: string }[]
  unreadEntries: { ref: EntryRef; reason: string }[]
  /** The unsent text kept on this phone could not be read, so some of it may be missing from the search. */
  draftsUnread: boolean
}

export interface PreviewScene extends SceneRef {
  /** Where the previewed text came from: the editor's buffer (the open scene) or the file. */
  source: 'editor' | 'file'
  textBefore: string
  /** The file's hash (source file), or the base hash of the editor's buffer. */
  hashBefore: string
  textAfter: string
  count: number
  changes: ReplacePlan['changes']
  ticked: boolean
}

export interface Preview {
  folder: string
  computerId: string
  /** The id of the project the preview was made in: its folder may hold another one by the time of the replace. */
  projectId?: string
  query: string
  replacement: string
  options: SearchOptions
  scenes: PreviewScene[]
  skipped: { ref: SceneRef; count: number; reason: string }[]
}

export type OutcomeStatus = 'written' | 'skipped' | 'unconfirmed' | 'undone' | 'notUndone'

export interface Outcome {
  ref: SceneRef
  status: OutcomeStatus
  reason?: string
}

/**
 * One scene of the undo record. `sending`: its texts are kept and a save may have gone out (outcome not known yet);
 * `written`: the computer holds the text after, with hash `hashAfter`; `unknown`: the save got no clear answer;
 * `undone`: the text before is back (or the replace never changed it); `kept`: it changed after the replace, so undo
 * leaves it. The texts are kept apart, each under its own key (textsKey, see lib/undoTexts), so a record of many scenes is
 * not written whole for every scene, nor with every draft.
 */
export interface EntryHead extends SceneRef {
  n: number
  hashBefore: string
  hashAfter?: string
  state: 'sending' | 'written' | 'unknown' | 'undone' | 'kept'
  /** Its file was not on the computer when last looked for (undo looks again before it passes this entry by). */
  gone?: boolean
}

export interface EntryTexts {
  textBefore: string
  /** As the computer keeps it after the save. */
  textAfter: string
}

/** The last replace of a project on a computer (one per project), kept in Preferences without its texts. */
export interface ReplaceRecord {
  id: string
  computerId: string
  folder: string
  /** The id of the project it was made in (records of an older version have none). */
  projectId?: string
  query: string
  replacement: string
  startedAt: number
  /** `running` / `undoing` while that is under way; found so at a start, the app was closed during it (interrupted). */
  status: 'running' | 'done' | 'undoing'
  /** The number of the last entry made (entries keep their number, so a removed one never shares a key). */
  seq: number
  entries: EntryHead[]
  /** The replace before this one, while none of this one's writes is confirmed: it comes back if there is none. */
  previous?: ReplaceRecord
}

export interface RunState {
  kind: 'replace' | 'undo'
  done: number
  total: number
  current: string | null
  stopping: boolean
}

export interface SearchStore {
  query: string
  replacement: string
  matchCase: boolean
  wholeWord: boolean
  setQuery: (query: string) => void
  setReplacement: (replacement: string) => void
  setMatchCase: (on: boolean) => void
  setWholeWord: (on: boolean) => void
  searching: boolean
  /** The open project can be read and written on the computer now; without that, search goes through the copies. */
  usable: boolean
  result: SearchResult | null
  /** Why the last search, preview, replace or undo could not start or stopped (shown above the results). */
  error: string
  search: () => Promise<void>
  previewing: boolean
  preview: Preview | null
  buildPreview: () => Promise<void>
  tick: (path: string, ticked: boolean) => void
  closePreview: () => void
  /** The replace or undo under way in this app (null when none is). */
  run: RunState | null
  /** What the last replace or undo did. `recordId`: the undo record it belongs to (null: it changed nothing). */
  outcomes: { kind: 'replace' | 'undo'; list: Outcome[]; note: string | null; recordId: string | null } | null
  clearOutcomes: () => void
  /** The last replace of the open project on this computer. */
  record: ReplaceRecord | null
  /** A replace of another project that was in this folder can still be undone there; a new one here ends that. */
  otherRecord: boolean
  loadRecord: () => Promise<void>
  replace: () => Promise<void>
  /** Stops after the scene being changed now. */
  stop: () => void
  undo: () => Promise<void>
  /** Opens a scene in the Write tab and selects the match nearest `from`. Null when done, else why not. */
  goTo: (ref: SceneRef, from: number) => Promise<string | null>
  /** The same for a story bible entry, in the Bible tab. */
  goToEntry: (ref: EntryRef, from: number) => Promise<string | null>
}

/** The scenes of a record that Undo can still put back (or has to check). */
const leftToUndo = (rec: ReplaceRecord): EntryHead[] => rec.entries.filter((e) => e.state === 'sending' || e.state === 'written' || e.state === 'unknown')

/** Undo has something to put back (or to check). */
export function canUndoReplace(rec: ReplaceRecord | null): boolean {
  return !!rec && leftToUndo(rec).length > 0
}

export interface UndoOffer {
  /** The replace Undo is of now. */
  record: ReplaceRecord
  /** Later replaces that can't be undone now, because the scenes left in them are gone from the computer. */
  gone: { query: string; replacement: string; scenes: string[] }[]
}

/**
 * Which replace Undo is of: the last one, or, when every scene left in it is gone from the computer, the one before
 * it that has a scene to put back. A scene that a later replace still waits for does not count: the text it would
 * come back with is the later one's. Null when there is nothing to undo.
 */
export function undoOffer(rec: ReplaceRecord | null): UndoOffer | null {
  if (!rec || !canUndoReplace(rec)) return null
  const waiting = new Set<string>()
  const gone: UndoOffer['gone'] = []
  for (let r: ReplaceRecord | undefined = rec; r; r = r.previous) {
    const left = leftToUndo(r)
    if (left.some((e) => !e.gone && !waiting.has(e.path))) return { record: r, gone }
    for (const e of left) waiting.add(e.path)
    gone.push({ query: r.query, replacement: r.replacement, scenes: left.map((e) => e.sceneTitle) })
  }
  return { record: rec, gone: [] }
}

/** The record was left running or undoing by an app that was closed (nothing of it is under way here). */
export function isInterrupted(s: Pick<SearchStore, 'record' | 'run'>): boolean {
  if (!s.record || s.run) return false
  const last = undoOffer(s.record)?.record ?? s.record
  for (let r: ReplaceRecord | undefined = s.record; r; r = r === last ? undefined : r.previous) if (r.status !== 'done') return true
  return false
}

/** Undo has something to put back of the very run the outcomes are of (not of the replace before it). */
export function canUndoOutcomes(s: Pick<SearchStore, 'record' | 'outcomes'>): boolean {
  return !!s.outcomes && s.outcomes.recordId !== null && undoOffer(s.record)?.record.id === s.outcomes.recordId
}

export function sceneRefs(outline: NovelOutline): SceneRef[] {
  return flatScenes(outline).map((s) => ({ sceneId: s.scene.id, path: scenePath(s.scene), chapterTitle: s.chapterTitle, sceneTitle: s.scene.title }))
}

/** Runs `fn` on each item, `n` at a time. */
async function pool<T>(items: T[], n: number, fn: (item: T) => Promise<void>): Promise<void> {
  let next = 0
  const worker = async (): Promise<void> => {
    while (next < items.length) await fn(items[next++])
  }
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, worker))
}

const refOf = (r: SceneRef): SceneRef => ({ sceneId: r.sceneId, path: r.path, chapterTitle: r.chapterTitle, sceneTitle: r.sceneTitle })

// ---- the binding of a run to its computer, connection and project ------------------------------------------------

/** Counts changes of the link's state: a new connection (or a lost one) is a new number. */
let linkGen = 0
/** Counts changes of the open project (leaving it and coming back is a change too). */
let projectGen = 0
/**
 * The connection (linkGen) on which the computer last answered with the open project. The computer lets go of a project
 * with the connection, and until it has opened it again the folder may hold another one.
 */
let openedOn = 0

interface Lease {
  computerId: string
  gen: number
  projectGen: number
  folder: string
  projectId: string | undefined
}

/**
 * Why nothing of the project in `folder` may be asked of or sent to the computer now, or null when it may. Being
 * connected is not enough: a project the computer refused is open from its copy while connected.
 */
function notUsable(folder: string): 'offline' | 'closed' | null {
  const computerId = linkedComputerId()
  if (!link.connected || !computerId || currentComputer()?.id !== computerId) return 'offline'
  const { state, fromCopy, copyRefused } = useProject.getState()
  return state?.folder !== folder || fromCopy || copyRefused || openedOn !== linkGen ? 'closed' : null
}

/** The message for an action that can't start. */
const whyNot = (folder: string, nothing: string): string =>
  notUsable(folder) === 'offline' ? `Your computer isn’t connected, so ${nothing}.` : `Your computer hasn’t opened this project, so ${nothing}. Try again when it has.`

function leaseNow(folder: string): Lease | null {
  if (notUsable(folder)) return null
  return { computerId: linkedComputerId()!, gen: linkGen, projectGen, folder, projectId: useProject.getState().state?.project?.id }
}

/** Still the connection, computer and open project the work started on. */
function live(l: Lease): boolean {
  return !notUsable(l.folder) && linkGen === l.gen && projectGen === l.projectGen && linkedComputerId() === l.computerId && useProject.getState().state?.project?.id === l.projectId
}

/** The project (on its computer) the work started on is still the open one, also after a reconnect. */
const sameProject = (l: Lease): boolean => currentComputer()?.id === l.computerId && useProject.getState().state?.folder === l.folder

/** Both ids are known and differ: the folder holds another project than the one something was made in. */
const otherProject = (made: string | undefined, now: string | undefined): boolean => made !== undefined && now !== undefined && made !== now

/** Where a scene is for the editor now: open in it, being opened (picked, not loaded yet), or only a file. */
function whereIs(folder: string, ref: SceneRef): 'editor' | 'opening' | 'file' {
  const b = useScene.getState().buffer
  if (b && b.folder === folder && b.path === ref.path) return 'editor'
  if (useUi.getState().sceneId === ref.sceneId) return 'opening'
  return 'file'
}

// ---- the file cache --------------------------------------------------------------------------------------------

interface Cached {
  hash: string
  text: string
}
const cache = new Map<string, Cached>()
/** Bumped by every change event of a file, so a read that started before it is not cached. */
const versions = new Map<string, number>()
const fileKey = (folder: string, path: string): string => `${folder}\n${path}`

function dropCache(): void {
  cache.clear()
  versions.clear()
}

/** Reads a file; `useCache` takes a cached copy when there is one. Every read that finishes undisturbed is cached. */
async function readScene(folder: string, path: string, useCache: boolean): Promise<NovelTextFile | Cached> {
  const key = fileKey(folder, path)
  const hit = useCache ? cache.get(key) : undefined
  if (hit) return hit
  const v = versions.get(key) ?? 0
  const gen = linkGen
  const read = await link.invoke('novel:readFile', folder, path)
  // The same text as the one kept: that one goes on, so a preview over the results of a search does not hold the book twice.
  const kept = cache.get(key)
  const file = kept && kept.text === read.text ? { ...read, text: kept.text } : read
  if ((versions.get(key) ?? 0) === v && gen === linkGen && !file.readOnly && file.hash !== '') cache.set(key, { hash: file.hash, text: file.text })
  return file
}

// ---- what search reads ---------------------------------------------------------------------------------------------

/** What one file holds for a search: its text, or why there is none. */
interface Read {
  text?: string
  unsent?: boolean
  /** The computer has (or had) no such file. */
  missing?: boolean
  /** No text of it on this phone. */
  notHere?: boolean
  error?: string
}

/** The open editor's buffer of a file of this computer, or null. */
function openBuffer(store: EditorStore, computerId: string, folder: string, path: string): Buffer | null {
  const { buffer: b, computerId: of } = store.getState()
  return b && b.folder === folder && b.path === path && of === computerId ? b : null
}

/**
 * An unsent text on this phone: unsaved in the open editor, else the draft of this computer and project. Null when
 * there is none. (The same choice as unsentDraft in stores/draftSync.ts, which would bring the whole app in with it.)
 */
async function unsentText(store: EditorStore, computerId: string, folder: string, path: string, projectId: string | undefined): Promise<{ text: string | null; readable: boolean }> {
  const open = openBuffer(store, computerId, folder, path)
  if (open && mustKeep(open)) return { text: open.text, readable: true }
  const readable = await loadDrafts()
  const draft = draftAt(draftKey(folder, path, computerId))
  return { text: draft && !isForeign(draft, projectId) ? draft.text : null, readable }
}

/** A file's text without the computer: the open editor, else the phone's copy. */
async function phoneText(store: EditorStore, computerId: string, folder: string, path: string): Promise<Read> {
  const open = openBuffer(store, computerId, folder, path)
  if (open && open.baseHash !== '') return { text: open.text }
  const copy = await readFileCopy(computerId, folder, path)
  if (!copy) return { notHere: true }
  return copy.hash === '' ? { missing: true } : { text: copy.text }
}

// ---- the undo record on the phone ------------------------------------------------------------------------------

let heads: Record<string, ReplaceRecord> | null = null
let headsLoading: Promise<Record<string, ReplaceRecord>> | null = null
/** Everything this module writes on the phone, one after the other, so an older write never lands last. */
let writing: Promise<unknown> = Promise.resolve()

/**
 * Rejects when the phone's storage could not be read. Going on without the records would write only the next replace's
 * over the key, and every other project's undo would be lost; so nothing is kept here and the next call reads again.
 */
function loadHeads(): Promise<Record<string, ReplaceRecord>> {
  if (heads) return Promise.resolve(heads)
  let failed = false
  const none: Record<string, ReplaceRecord> = {}
  headsLoading ??= loadPref<Record<string, ReplaceRecord>>(HEADS_KEY, none, (why) => (failed = why === 'failed')).then((h) => {
    if (heads) return heads
    if (failed) {
      headsLoading = null
      throw new Error(MESSAGES.recordsUnread)
    }
    heads = h && typeof h === 'object' ? h : {}
    // Before every other write, so no text of a replace made now is taken for a left over one. A record that is not there
    // (or is damaged) says nothing about the texts.
    if (h !== none) {
      const needed = Object.values(heads).flatMap(neededKeys)
      void queue(() => tidyUndoTexts(needed).then(() => true))
    }
    // A record stranded behind one with nothing left to undo (a kill between two writes of an older version).
    let moved = false
    for (const [key, rec] of Object.entries(heads)) {
      heads[key] = prune(rec)
      if (heads[key] !== rec) moved = true
    }
    if (moved) void writeHeads()
    return heads
  })
  return headsLoading
}

/** Kept texts that no head names any more: cleared after the next write of the heads that is kept. */
let stale: string[] = []
const textKeys = (rec: ReplaceRecord): string[] => [...rec.entries.map((e) => textsKey(rec.id, e.n)), ...(rec.previous ? textKeys(rec.previous) : [])]

/** The kept texts that Undo can still need. */
const neededKeys = (rec: ReplaceRecord): string[] => [...leftToUndo(rec).map((e) => textsKey(rec.id, e.n)), ...(rec.previous ? neededKeys(rec.previous) : [])]

/** Takes replaces with nothing left to undo out of a project's chain, and gives its first one (kept if it is alone). */
function prune(rec: ReplaceRecord): ReplaceRecord {
  if (rec.previous) {
    const before = prune(rec.previous)
    if (canUndoReplace(before)) rec.previous = before
    else {
      stale.push(...textKeys(before))
      delete rec.previous
    }
  }
  if (!rec.previous || canUndoReplace(rec)) return rec
  const before = rec.previous
  delete rec.previous
  stale.push(...textKeys(rec))
  return before
}

/** Writes the heads; only once they are kept are the texts cleared that they no longer name (a kill keeps both). */
async function writeHeads(): Promise<boolean> {
  const keys = stale
  stale = []
  const ok = await queueWrite(HEADS_KEY, heads)
  if (ok) for (const key of keys) void queue(() => removeUndoTexts(key))
  else stale.push(...keys)
  return ok
}

/** Queues a write on the phone; resolves false when it was not kept (only an explicit false is a failure). */
const queueWrite = (key: string, value: unknown): Promise<boolean> => queue(() => savePref(key, value))
function queue(write: () => Promise<boolean>): Promise<boolean> {
  const run = writing.then(write).then(
    (ok) => ok !== false,
    () => false
  )
  writing = run
  return run
}

const copy = (rec: ReplaceRecord): ReplaceRecord => ({ ...rec, entries: rec.entries.map((e) => ({ ...e })), ...(rec.previous ? { previous: copy(rec.previous) } : {}) })

/** Resolves true once the editor holds the file, false when it lets go of it or nothing comes. */
function whenOpen(store: EditorStore, folder: string, path: string): Promise<boolean> {
  return new Promise<boolean>((resolve) => {
    let done = false
    const finish = (ok: boolean): void => {
      if (done) return
      done = true
      off()
      clearTimeout(timer)
      resolve(ok)
    }
    const check = (): void => {
      const st = store.getState()
      const b = st.buffer
      if (b && b.folder === folder && b.path === path && !st.loading) finish(true)
      else if (!st.loading) finish(false)
    }
    const off = store.subscribe(check)
    const timer = setTimeout(() => finish(false), 20_000)
    check()
  })
}

/** Selects the match nearest `from` in the file the editor holds. Its text can differ from the one that was searched. */
function selectNearest(store: EditorStore, result: SearchResult, from: number, what: 'scene' | 'entry'): string | null {
  const { buffer, offer } = store.getState()
  const ms = findMatches(buffer!.text, result.query, result.options)
  // (Unsent text that is offered back is not on screen until it is brought back.)
  if (!ms.length) return offer ? 'That is in your unsent text. Bring it back first, then search again.' : `That text is not in the ${what} any more.`
  const best = ms.reduce((a, m) => (Math.abs(m.from - from) < Math.abs(a.from - from) ? m : a))
  store.getState().select(best.from, best.to)
  return null
}

export const useSearch = create<SearchStore>((set, get) => {
  let searchSeq = 0
  let previewSeq = 0
  /** The replace or undo under way (one at a time). */
  let active: { kind: 'replace' | 'undo'; stop: boolean } | null = null

  const publish = (rec: ReplaceRecord | null): void => {
    const s = useProject.getState().state
    const id = currentComputer()?.id
    // Only the record of the open project on this computer is shown.
    if (rec && (!s || s.folder !== rec.folder || id !== rec.computerId)) return
    const other = !!rec && otherProject(rec.projectId, s?.project?.id)
    set({ record: rec && !other ? copy(rec) : null, otherRecord: other && !!undoOffer(rec) })
  }
  /** Keeps `usable` (what the screen shows Replace and Undo by) up to date. */
  const look = (): void => {
    const folder = useProject.getState().state?.folder
    const usable = !!folder && !notUsable(folder)
    if (get() && usable !== get().usable) set({ usable })
  }
  /** Shows the record the project of `rec` has now (when that project is open). */
  const show = (rec: ReplaceRecord): void => {
    const s = useProject.getState().state
    if (s?.folder === rec.folder && currentComputer()?.id === rec.computerId) publish(heads![recordKey(rec.computerId, rec.folder)] ?? null)
  }
  /**
   * Writes the heads, and shows the record the project has now. A record whose last scene has just been settled gives
   * way to the one before it in this same write.
   */
  const commit = (rec: ReplaceRecord): Promise<boolean> => {
    const key = recordKey(rec.computerId, rec.folder)
    if (heads![key]) heads![key] = prune(heads![key])
    show(rec)
    return writeHeads()
  }
  /** Makes `rec` the project's record; the one before it is carried along (see markWritten and dropIfEmpty). */
  const attach = (rec: ReplaceRecord): void => {
    const key = recordKey(rec.computerId, rec.folder)
    if (heads![key] === rec) return
    if (heads![key]) rec.previous = heads![key]
    heads![key] = rec
  }
  /** A new record without entries changed nothing: the one before it is the project's record again. */
  const dropIfEmpty = (rec: ReplaceRecord): void => {
    const key = recordKey(rec.computerId, rec.folder)
    if (rec.entries.length || heads![key] !== rec) return
    if (rec.previous) heads![key] = rec.previous
    else delete heads![key]
    delete rec.previous
  }
  const patchEntry = (rec: ReplaceRecord, head: EntryHead, patch: Partial<EntryHead>): void => {
    Object.assign(head, patch)
    // Undo is done with this scene, so nothing reads its texts again.
    if (patch.state === 'undone' || patch.state === 'kept') stale.push(textsKey(rec.id, head.n))
    void commit(rec)
  }
  /** The replace changed this scene: from now on Undo is of this replace, and the one before it is forgotten. */
  const markWritten = (rec: ReplaceRecord, head: EntryHead, hashAfter: string): void => {
    Object.assign(head, { state: 'written', hashAfter })
    if (rec.previous) stale.push(...textKeys(rec.previous))
    delete rec.previous
    void commit(rec)
  }
  /** Keeps a scene's texts, then its head (state sending). True only when both writes were kept. */
  const addEntry = async (rec: ReplaceRecord, head: EntryHead, texts: EntryTexts): Promise<boolean> => {
    if (!(await queue(() => saveUndoTexts(textsKey(rec.id, head.n), texts)))) return false
    attach(rec)
    rec.entries.push(head)
    if (await commit(rec)) return true
    removeEntry(rec, head)
    return false
  }
  const removeEntry = (rec: ReplaceRecord, head: EntryHead): void => {
    rec.entries = rec.entries.filter((e) => e !== head)
    dropIfEmpty(rec)
    stale.push(textsKey(rec.id, head.n))
    void commit(rec)
  }

  const skipped = (ref: SceneRef, reason: string): Outcome => ({ ref: refOf(ref), status: 'skipped', reason })
  const RETRY = 'retry' as const
  type Turn = { outcome: Outcome; halt?: string } | typeof RETRY

  /**
   * The file is gone after a save that got no clear answer: whether the save came before that can't be told (a missing
   * file reads as an empty text, which a replace that empties the scene would leave too). The entry stays.
   */
  const lost = (rec: ReplaceRecord, head: EntryHead, ref: SceneRef, halt: string | undefined): Turn => {
    patchEntry(rec, head, { state: 'unknown', gone: true })
    return { outcome: { ref: refOf(ref), status: 'unconfirmed', reason: MESSAGES.missing }, halt }
  }

  /**
   * A save of `head` whose outcome is not known (no answer, or an error answer): the file is read again. The text
   * after means written, the text before means not written; anything else could not be confirmed.
   */
  const settle = async (lease: Lease, rec: ReplaceRecord, head: EntryHead, texts: EntryTexts, ref: SceneRef, why: string | null): Promise<Turn> => {
    const halt = live(lease) ? undefined : MESSAGES.connection
    let file: NovelTextFile | null = null
    if (live(lease)) {
      try {
        file = await link.invoke('novel:readFile', lease.folder, ref.path)
      } catch {
        file = null
      }
    }
    const stop = halt ?? (live(lease) ? undefined : MESSAGES.connection)
    if (file && file.hash === '') return lost(rec, head, ref, stop)
    if (file && computerText(file.text) === texts.textAfter) {
      markWritten(rec, head, file.hash)
      return { outcome: { ref: refOf(ref), status: 'written' }, halt: stop }
    }
    if (file && (file.hash === head.hashBefore || file.text === texts.textBefore)) {
      removeEntry(rec, head)
      return { outcome: skipped(ref, why ?? 'The computer did not save it, so it was left as it is.'), halt: stop }
    }
    patchEntry(rec, head, { state: 'unknown' })
    return { outcome: { ref: refOf(ref), status: 'unconfirmed', reason: MESSAGES.unconfirmed }, halt: stop }
  }

  /** The open scene, through the editor. */
  const replaceInEditor = async (lease: Lease, rec: ReplaceRecord, s: PreviewScene): Promise<Turn> => {
    const folder = lease.folder
    const here = (): boolean => whereIs(folder, s) === 'editor'
    let st = useScene.getState()
    if (historyLocked(st)) return { outcome: skipped(s, MESSAGES.busy) }
    if (st.buffer!.text !== s.textBefore) return { outcome: skipped(s, MESSAGES.changed) }
    if (isDirty(st.buffer!) || st.buffer!.saving !== null) {
      // Unsaved typing is saved first, so the text before is what the computer holds (and what Undo puts back).
      await st.saveNow()
      if (!live(lease)) return { outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection }
      if (!here()) return RETRY
      st = useScene.getState()
      if (historyLocked(st)) return { outcome: skipped(s, MESSAGES.busy) }
      if (st.buffer!.text !== s.textBefore) return { outcome: skipped(s, MESSAGES.changed) }
      if (isDirty(st.buffer!) || st.buffer!.saving !== null) return { outcome: skipped(s, MESSAGES.unsaved) }
    }
    // The editor's own save does not check the desktop's unsaved changes: read the file for them.
    let file: NovelTextFile
    try {
      file = await link.invoke('novel:readFile', folder, s.path)
    } catch (e) {
      if (!live(lease)) return { outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection }
      return { outcome: skipped(s, `It couldn’t be read: ${errorMessage(e)}`) }
    }
    if (!live(lease)) return { outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection }
    if (!here()) return RETRY
    if (file.hash === '') return { outcome: skipped(s, MESSAGES.missing) }
    if (file.readOnly) return { outcome: skipped(s, MESSAGES.readOnly) }
    if (file.journal) return { outcome: skipped(s, MESSAGES.journal) }
    /** Whether the editor can take the replacement now (checked right before applyText, with no wait after). */
    const notReady = (): string | null => {
      const now = useScene.getState()
      const b = now.buffer!
      if (historyLocked(now)) return MESSAGES.busy
      if (b.text !== s.textBefore) return MESSAGES.changed
      if (isDirty(b) || b.saving !== null) return MESSAGES.unsaved
      // The computer holds something else (the editor hears of it by itself).
      if (b.baseHash !== file.hash) return MESSAGES.changed
      return null
    }
    let why = notReady()
    if (why) return { outcome: skipped(s, why) }
    const texts: EntryTexts = { textBefore: s.textBefore, textAfter: s.textAfter }
    const head: EntryHead = { ...refOf(s), n: ++rec.seq, hashBefore: file.hash, state: 'sending' }
    if (!(await addEntry(rec, head, texts))) return { outcome: skipped(s, MESSAGES.notKept), halt: MESSAGES.notKept }
    if (!live(lease)) {
      removeEntry(rec, head)
      return { outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection }
    }
    if (!here()) {
      removeEntry(rec, head)
      return RETRY
    }
    why = notReady()
    if (why) {
      removeEntry(rec, head)
      return { outcome: skipped(s, why) }
    }
    const applied = await useScene.getState().applyText(s.textAfter)
    const b = useScene.getState().buffer
    const same = !!b && b.folder === folder && b.path === s.path
    // The editor takes a conflict with the very text it sent as saved; an empty text "found" without a hash is a
    // file that was deleted meanwhile.
    if (applied && same && b.baseHash === '') return lost(rec, head, s, live(lease) ? undefined : MESSAGES.connection)
    if (applied && same) {
      markWritten(rec, head, b.baseHash)
      return { outcome: { ref: refOf(s), status: 'written' }, halt: live(lease) ? undefined : MESSAGES.connection }
    }
    if (same && b.conflict && !b.unconfirmed) {
      // A definite answer: the computer holds another text; the editor shows both.
      removeEntry(rec, head)
      return { outcome: skipped(s, b.conflict.diskHash === '' ? MESSAGES.missing : MESSAGES.conflict), halt: live(lease) ? undefined : MESSAGES.connection }
    }
    // No answer, an error answer, or the editor let go of the scene meanwhile: the file tells.
    return settle(lease, rec, head, texts, s, same && b.error ? b.error : null)
  }

  /** A scene that is not open: read again, then saved on the previewed hash. */
  const replaceInFile = async (lease: Lease, rec: ReplaceRecord, s: PreviewScene): Promise<Turn> => {
    const folder = lease.folder
    const here = (): boolean => whereIs(folder, s) === 'file'
    const gone = (): Turn => ({ outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection })
    if (await hasDraftFor(folder, s.path)) return { outcome: skipped(s, MESSAGES.draft) }
    if (!live(lease)) return gone()
    if (!here()) return RETRY
    let file: NovelTextFile
    try {
      file = await link.invoke('novel:readFile', folder, s.path)
    } catch (e) {
      if (!live(lease)) return gone()
      return { outcome: skipped(s, `It couldn’t be read: ${errorMessage(e)}`) }
    }
    if (!live(lease)) return gone()
    if (!here()) return RETRY
    if (file.readOnly) return { outcome: skipped(s, MESSAGES.readOnly) }
    if (file.journal) return { outcome: skipped(s, MESSAGES.journal) }
    if (file.hash === '') return { outcome: skipped(s, MESSAGES.missing) }
    // The text previewed: the file's hash; for a scene that was open at the preview, the editor's text.
    const unchanged = s.source === 'file' ? file.hash === s.hashBefore : file.text === s.textBefore
    if (!unchanged) return { outcome: skipped(s, MESSAGES.changed) }
    const texts: EntryTexts = { textBefore: file.text, textAfter: s.textAfter }
    const head: EntryHead = { ...refOf(s), n: ++rec.seq, hashBefore: file.hash, state: 'sending' }
    if (!(await addEntry(rec, head, texts))) return { outcome: skipped(s, MESSAGES.notKept), halt: MESSAGES.notKept }
    const draft = await hasDraftFor(folder, s.path)
    // Checked last, with no wait between these checks and the request.
    if (!live(lease)) {
      removeEntry(rec, head)
      return gone()
    }
    if (draft) {
      removeEntry(rec, head)
      return { outcome: skipped(s, MESSAGES.draft) }
    }
    if (!here()) {
      removeEntry(rec, head)
      return RETRY
    }
    let result: NovelSaveResult
    try {
      result = await link.invoke('novel:saveFile', { folder, path: s.path, text: s.textAfter, baseHash: file.hash, snapshot: true, refuseIfJournal: true })
    } catch {
      return settle(lease, rec, head, texts, s, null)
    }
    if (result.ok) {
      markWritten(rec, head, result.hash)
      return { outcome: { ref: refOf(s), status: 'written' }, halt: live(lease) ? undefined : MESSAGES.connection }
    }
    if (result.reason === 'error') return settle(lease, rec, head, texts, s, result.error)
    removeEntry(rec, head)
    const reason = result.reason === 'conflict' ? (result.diskHash === '' ? MESSAGES.missing : MESSAGES.changed) : result.reason === 'journal' ? MESSAGES.journal : result.reason === 'readOnly' ? MESSAGES.readOnly : MESSAGES.blocked
    return { outcome: skipped(s, reason), halt: live(lease) ? undefined : MESSAGES.connection }
  }

  const replaceOne = async (lease: Lease, rec: ReplaceRecord, s: PreviewScene): Promise<{ outcome: Outcome; halt?: string }> => {
    for (let attempt = 0; attempt < 3; attempt++) {
      if (!live(lease)) return { outcome: skipped(s, MESSAGES.connection), halt: MESSAGES.connection }
      const where = whereIs(lease.folder, s)
      if (where === 'opening') return { outcome: skipped(s, MESSAGES.opening) }
      const turn = where === 'editor' ? await replaceInEditor(lease, rec, s) : await replaceInFile(lease, rec, s)
      if (turn !== RETRY) return turn
    }
    return { outcome: skipped(s, MESSAGES.moved) }
  }

  // ---- undo ------------------------------------------------------------------------------------------------------

  const notUndone = (ref: SceneRef, reason: string): Outcome => ({ ref: refOf(ref), status: 'notUndone', reason })
  const undone = (ref: SceneRef, reason?: string): Outcome => ({ ref: refOf(ref), status: 'undone', ...(reason ? { reason } : {}) })
  /** An undo save without a clear answer, and the file could not tell (or still holds the text after). */
  const unconfirmedUndo = (ref: SceneRef): Outcome => ({ ref: refOf(ref), status: 'unconfirmed', reason: MESSAGES.undoUnconfirmed })

  /** An undo save without a clear answer: the file tells (it was made on the text after's hash, so only that changes). */
  const settleUndo = async (lease: Lease, rec: ReplaceRecord, head: EntryHead, texts: EntryTexts): Promise<Turn> => {
    const stop = (): string | undefined => (live(lease) ? undefined : MESSAGES.connection)
    if (!live(lease)) return { outcome: unconfirmedUndo(head), halt: MESSAGES.connection }
    let file: NovelTextFile
    try {
      file = await link.invoke('novel:readFile', lease.folder, head.path)
    } catch {
      return { outcome: unconfirmedUndo(head), halt: stop() }
    }
    // Deleted since: whether the undo came before that can't be told.
    if (file.hash === '') return { outcome: { ...unconfirmedUndo(head), reason: MESSAGES.missing }, halt: stop() }
    if (computerText(file.text) === computerText(texts.textBefore)) {
      patchEntry(rec, head, { state: 'undone' })
      return { outcome: undone(head), halt: stop() }
    }
    if (computerText(file.text) === texts.textAfter) return { outcome: unconfirmedUndo(head), halt: stop() }
    // Another text: whether the undo came before that edit can't be told, and nothing more can be put back here.
    patchEntry(rec, head, { state: 'kept' })
    return { outcome: { ...unconfirmedUndo(head), reason: MESSAGES.undoChanged }, halt: stop() }
  }

  /**
   * The hash of the text after, for an entry whose save had no clear answer: found from what the computer holds now.
   * Gives the outcome instead when there is nothing to undo. A missing file is neither text (it stays to undo).
   */
  const resolveAfter = (rec: ReplaceRecord, head: EntryHead, texts: EntryTexts, text: string, hash: string): { hash: string } | { outcome: Outcome } => {
    if (hash === '') return { outcome: notUndone(head, MESSAGES.missing) }
    if (computerText(text) === texts.textAfter) {
      patchEntry(rec, head, { state: 'written', hashAfter: hash })
      return { hash }
    }
    if (hash === head.hashBefore || text === texts.textBefore) {
      patchEntry(rec, head, { state: 'undone' })
      return { outcome: undone(head, MESSAGES.notChanged) }
    }
    patchEntry(rec, head, { state: 'kept' })
    return { outcome: notUndone(head, MESSAGES.changedSince) }
  }

  const undoInEditor = async (lease: Lease, rec: ReplaceRecord, head: EntryHead, texts: EntryTexts): Promise<Turn> => {
    const folder = lease.folder
    const here = (): boolean => whereIs(folder, head) === 'editor'
    const gone = (): Turn => ({ outcome: notUndone(head, MESSAGES.connection), halt: MESSAGES.connection })
    let st = useScene.getState()
    if (historyLocked(st)) return { outcome: notUndone(head, MESSAGES.busy) }
    if (isDirty(st.buffer!) || st.buffer!.saving !== null) {
      await st.saveNow()
      if (!live(lease)) return gone()
      if (!here()) return RETRY
      st = useScene.getState()
      if (historyLocked(st)) return { outcome: notUndone(head, MESSAGES.busy) }
      if (isDirty(st.buffer!) || st.buffer!.saving !== null) return { outcome: notUndone(head, MESSAGES.unsaved) }
    }
    let file: NovelTextFile
    try {
      file = await link.invoke('novel:readFile', folder, head.path)
    } catch (e) {
      if (!live(lease)) return gone()
      return { outcome: notUndone(head, `It couldn’t be read: ${errorMessage(e)}`) }
    }
    if (!live(lease)) return gone()
    if (!here()) return RETRY
    if (file.hash === '') return { outcome: notUndone(head, MESSAGES.missing) }
    let hashAfter = head.hashAfter
    if (!hashAfter) {
      const found = resolveAfter(rec, head, texts, file.text, file.hash)
      if ('outcome' in found) return { outcome: found.outcome }
      hashAfter = found.hash
    }
    if (file.journal) return { outcome: notUndone(head, MESSAGES.journal) }
    const notReady = (): string | null => {
      const now = useScene.getState()
      const b = now.buffer!
      if (historyLocked(now)) return MESSAGES.busy
      if (isDirty(b) || b.saving !== null) return MESSAGES.unsaved
      return null
    }
    const why = notReady()
    if (why) return { outcome: notUndone(head, why) }
    const b0 = useScene.getState().buffer!
    // Only a scene that holds exactly the text after (on its hash) is put back.
    if (file.hash !== hashAfter) {
      // An earlier undo whose answer was lost may have put it back already.
      if (computerText(file.text) === computerText(texts.textBefore)) {
        patchEntry(rec, head, { state: 'undone' })
        return { outcome: undone(head, MESSAGES.alreadyUndone) }
      }
      patchEntry(rec, head, { state: 'kept' })
      return { outcome: notUndone(head, MESSAGES.changedSince) }
    }
    // The file is as the replace left it, but the editor is behind it (a reload on its way): Undo can be tried again.
    if (b0.baseHash !== hashAfter || computerText(b0.text) !== texts.textAfter) return { outcome: notUndone(head, MESSAGES.busy) }
    const applied = await useScene.getState().applyText(texts.textBefore)
    const b = useScene.getState().buffer
    const same = !!b && b.folder === folder && b.path === head.path
    if (applied && same) {
      patchEntry(rec, head, { state: 'undone' })
      return { outcome: undone(head), halt: live(lease) ? undefined : MESSAGES.connection }
    }
    if (same && b.conflict && !b.unconfirmed) {
      if (b.conflict.diskHash === '') return { outcome: notUndone(head, MESSAGES.missing), halt: live(lease) ? undefined : MESSAGES.connection }
      patchEntry(rec, head, { state: 'kept' })
      return { outcome: notUndone(head, MESSAGES.changedSince), halt: live(lease) ? undefined : MESSAGES.connection }
    }
    return settleUndo(lease, rec, head, texts)
  }

  const undoInFile = async (lease: Lease, rec: ReplaceRecord, head: EntryHead, texts: EntryTexts): Promise<Turn> => {
    const folder = lease.folder
    const here = (): boolean => whereIs(folder, head) === 'file'
    const gone = (): Turn => ({ outcome: notUndone(head, MESSAGES.connection), halt: MESSAGES.connection })
    if (await hasDraftFor(folder, head.path)) return { outcome: notUndone(head, MESSAGES.draft) }
    if (!live(lease)) return gone()
    if (!here()) return RETRY
    let hashAfter = head.hashAfter
    if (!hashAfter) {
      let file: NovelTextFile
      try {
        file = await link.invoke('novel:readFile', folder, head.path)
      } catch (e) {
        if (!live(lease)) return gone()
        return { outcome: notUndone(head, `It couldn’t be read: ${errorMessage(e)}`) }
      }
      if (!live(lease)) return gone()
      if (!here()) return RETRY
      const found = resolveAfter(rec, head, texts, file.text, file.hash)
      if ('outcome' in found) return { outcome: found.outcome }
      hashAfter = found.hash
    }
    const draft = await hasDraftFor(folder, head.path)
    if (!live(lease)) return gone()
    if (draft) return { outcome: notUndone(head, MESSAGES.draft) }
    if (!here()) return RETRY
    let result: NovelSaveResult
    try {
      result = await link.invoke('novel:saveFile', { folder, path: head.path, text: texts.textBefore, baseHash: hashAfter, snapshot: true, refuseIfJournal: true })
    } catch {
      return settleUndo(lease, rec, head, texts)
    }
    const stop = live(lease) ? undefined : MESSAGES.connection
    if (result.ok) {
      patchEntry(rec, head, { state: 'undone' })
      return { outcome: undone(head), halt: stop }
    }
    if (result.reason === 'conflict') {
      // Deleted since: left as it is, and still to undo if it is restored.
      if (result.diskHash === '') return { outcome: notUndone(head, MESSAGES.missing), halt: stop }
      // An earlier undo whose answer was lost may have put it back already.
      if (computerText(result.diskText) === computerText(texts.textBefore)) {
        patchEntry(rec, head, { state: 'undone' })
        return { outcome: undone(head, MESSAGES.alreadyUndone), halt: stop }
      }
      patchEntry(rec, head, { state: 'kept' })
      return { outcome: notUndone(head, MESSAGES.changedSince), halt: stop }
    }
    if (result.reason === 'error') return settleUndo(lease, rec, head, texts)
    const reason = result.reason === 'journal' ? MESSAGES.journal : result.reason === 'readOnly' ? MESSAGES.readOnly : MESSAGES.blocked
    return { outcome: notUndone(head, reason), halt: stop }
  }

  /** Whether the computer has the file; null when that could not be found out. */
  const onComputer = async (lease: Lease, path: string): Promise<boolean | null> => {
    if (!live(lease)) return null
    try {
      return (await link.invoke('novel:readFile', lease.folder, path)).hash !== ''
    } catch {
      return null
    }
  }

  /**
   * Everything left to undo was gone when last looked for: looks again for the scenes of the replaces before the last
   * one (an undo of the last one only looks for its own). The first replace with a restored scene is then offered.
   */
  const lookBefore = async (lease: Lease, top: ReplaceRecord | undefined, stopped: () => boolean): Promise<void> => {
    if (!top || leftToUndo(undoOffer(top)?.record ?? top).some((e) => !e.gone)) return
    const waiting = new Set(leftToUndo(top).map((e) => e.path))
    for (let r = top.previous; r; r = r.previous) {
      let back = false
      for (const head of leftToUndo(r)) {
        if (waiting.has(head.path)) continue
        waiting.add(head.path)
        if (stopped() || !live(lease)) return
        if ((await onComputer(lease, head.path)) !== true) continue
        delete head.gone
        back = true
      }
      if (back) return
    }
  }

  const undoOne = async (lease: Lease, rec: ReplaceRecord, head: EntryHead, texts: EntryTexts): Promise<{ outcome: Outcome; halt?: string }> => {
    for (let attempt = 0; attempt < 3; attempt++) {
      if (!live(lease)) return { outcome: notUndone(head, MESSAGES.connection), halt: MESSAGES.connection }
      const where = whereIs(lease.folder, head)
      if (where === 'opening') return { outcome: notUndone(head, MESSAGES.opening) }
      const turn = where === 'editor' ? await undoInEditor(lease, rec, head, texts) : await undoInFile(lease, rec, head, texts)
      if (turn !== RETRY) return turn
    }
    return { outcome: notUndone(head, MESSAGES.moved) }
  }

  /** Why a replace or undo can't start now, or null. */
  const cannotStart = (): string | null => {
    if (active) return 'A replace or an undo is already under way.'
    if (useScene.getState().applying) return 'The open scene is saving a replaced text. Try again in a moment.'
    return null
  }

  // A reconnect may have missed change events, and a project switch makes everything shown here stale.
  link.onState(() => {
    linkGen++
    dropCache()
    look()
  })
  link.on('novel:changed', (c) => {
    if (c.kind === 'state') return
    const key = fileKey(c.folder, c.path)
    versions.set(key, (versions.get(key) ?? 0) + 1)
    const hit = cache.get(key)
    if (hit && (c.kind === 'deleted' || c.hash !== hit.hash)) cache.delete(key)
  })
  let lastFolder = useProject.getState().state?.folder ?? null
  useProject.subscribe((s, prev) => {
    // A state the computer answered with (opening it, or a change asked of it), not one from the copy or an announcement:
    // that is news of a project, not its being opened again.
    if (s.state && s.state !== prev.state && !isNews(s.state) && !s.fromCopy) openedOn = linkGen
    look()
    const folder = s.state?.folder ?? null
    if (folder === lastFolder) return
    lastFolder = folder
    projectGen++
    dropCache()
    searchSeq++
    previewSeq++
    set({ result: null, preview: null, searching: false, previewing: false, error: '', record: null, otherRecord: false, ...(active ? {} : { outcomes: null }) })
    void get().loadRecord()
  })

  return {
    query: '',
    replacement: '',
    matchCase: false,
    wholeWord: false,
    setQuery: (query) => set({ query }),
    setReplacement: (replacement) => set({ replacement }),
    setMatchCase: (matchCase) => set({ matchCase }),
    setWholeWord: (wholeWord) => set({ wholeWord }),
    searching: false,
    result: null,
    usable: !!useProject.getState().state && !notUsable(useProject.getState().state!.folder),
    error: '',
    previewing: false,
    preview: null,
    run: null,
    outcomes: null,
    record: null,
    otherRecord: false,

    search: async () => {
      const project = useProject.getState().state
      const { query, matchCase, wholeWord } = get()
      const my = ++searchSeq
      if (!project || !query) return set({ result: null, searching: false, error: '' })
      const folder = project.folder
      const projectId = project.project?.id
      const computerId = currentComputer()?.id ?? ''
      const options: SearchOptions = { matchCase, wholeWord }
      // Null: the computer can't be asked, so the phone's own texts are searched.
      const lease = leaseNow(folder)
      const refs = sceneRefs(project.outline)
      const bible: EntryRef[] = (project.bible ?? []).map((e) => ({ entryId: e.id, name: e.name, kind: e.kind }))
      /** Scenes that were only planned: they have no text anywhere, which is not worth naming. */
      const planned = new Set(flatScenes(project.outline).flatMap(({ scene }) => (plannedOnly(scene.status, project.words?.[scenePath(scene)]) ? [scenePath(scene)] : [])))
      set({ searching: true, error: '' })
      let draftsUnread = false
      const unsent = async (store: EditorStore, path: string): Promise<string | null> => {
        const found = await unsentText(store, computerId, folder, path, projectId)
        if (!found.readable) draftsUnread = true
        return found.text
      }
      const fromComputer = async (path: string): Promise<Read> => {
        try {
          const file = await readScene(folder, path, true)
          // A missing file is answered with empty text and no hash, not with an error.
          return file.hash === '' ? { missing: true } : { text: file.text }
        } catch (e) {
          return { error: errorMessage(e) }
        }
      }
      const scenesRead = new Map<string, Read>()
      const entriesRead = new Map<string, Read>()
      const jobs: (() => Promise<void>)[] = [
        ...refs.map((ref) => async () => {
          // With the computer a scene is the computer's text (the open one is taken from the editor below).
          const draft = lease ? null : await unsent(useScene, ref.path)
          scenesRead.set(ref.path, draft !== null ? { text: draft, unsent: true } : lease ? await fromComputer(ref.path) : await phoneText(useScene, computerId, folder, ref.path))
        }),
        ...bible.map((entry) => async () => {
          const path = entryPath(entry.entryId)
          const draft = await unsent(useEntry, path)
          if (draft !== null) return void entriesRead.set(path, { text: draft, unsent: true })
          // (Looked at again after that wait.)
          if (lease && !live(lease)) return
          entriesRead.set(path, lease ? await fromComputer(path) : await phoneText(useEntry, computerId, folder, path))
        })
      ]
      await pool(jobs, READ_AT_ONCE, async (job) => {
        if (my !== searchSeq || (lease && !live(lease))) return
        await job()
      })
      if (my !== searchSeq) return
      if (lease ? !live(lease) : computerId !== (currentComputer()?.id ?? '') || useProject.getState().state?.folder !== folder) return set({ searching: false, error: 'The connection or the project changed during the search. Search again.' })
      const matches = (text: string): { count: number; hits: LazyList<Hit> } | null => {
        const ms = findMatches(text, query, options)
        return ms.length ? { count: ms.length, hits: hitList(text, packed(ms)) } : null
      }
      const scenes: SceneHits[] = []
      const entries: EntryHits[] = []
      const notOnPhone: SceneRef[] = []
      const entriesNotOnPhone: EntryRef[] = []
      const unread: SearchResult['unread'] = []
      const unreadEntries: SearchResult['unreadEntries'] = []
      for (const ref of refs) {
        const read = scenesRead.get(ref.path)
        // The open scene as the editor holds it now, unsaved typing included.
        const open = lease ? openBuffer(useScene, computerId, folder, ref.path) : null
        const text = open && (open.text !== '' || open.baseHash !== '') ? open.text : read?.text
        if (text !== undefined) {
          const found = matches(text)
          if (found) scenes.push({ ...ref, ...found })
        } else if (planned.has(ref.path)) continue
        else if (read?.notHere) notOnPhone.push(ref)
        else if (read?.missing) unread.push({ ref, reason: MESSAGES.gone })
        else if (read?.error !== undefined) unread.push({ ref, reason: read.error })
      }
      for (const ref of bible) {
        const path = entryPath(ref.entryId)
        const read = entriesRead.get(path)
        const open = lease && !read?.unsent ? openBuffer(useEntry, computerId, folder, path) : null
        const text = open && (open.text !== '' || open.baseHash !== '') ? open.text : read?.text
        if (text !== undefined) {
          const found = matches(text)
          if (found) entries.push({ ...ref, ...found, unsent: !!read?.unsent })
        } else if (read?.notHere) entriesNotOnPhone.push(ref)
        else if (read?.missing) unreadEntries.push({ ref, reason: MESSAGES.gone })
        else if (read?.error !== undefined) unreadEntries.push({ ref, reason: read.error })
      }
      const sum = (list: { count: number }[]): number => list.reduce((n, x) => n + x.count, 0)
      set({ searching: false, result: { folder, query, options, scenes, total: sum(scenes), entries, entryTotal: sum(entries), copies: !lease, notOnPhone, entriesNotOnPhone, unread, unreadEntries, draftsUnread } })
    },

    buildPreview: async () => {
      const project = useProject.getState().state
      const { query, replacement, matchCase, wholeWord } = get()
      const my = ++previewSeq
      if (!project || !query || active) return
      const folder = project.folder
      const options: SearchOptions = { matchCase, wholeWord }
      const lease = leaseNow(folder)
      if (!lease) return set({ preview: null, previewing: false, error: whyNot(folder, 'nothing can be replaced now') })
      const refs = sceneRefs(project.outline)
      set({ previewing: true, preview: null, error: '', outcomes: null })
      // Every scene is read fresh (not from the cache): its hash, read-only flag and the desktop's unsaved changes
      // (which send no change event) must be as they are now.
      const files = new Map<string, NovelTextFile | Error>()
      const drafts = new Map<string, boolean>()
      await pool(refs, READ_AT_ONCE, async (ref) => {
        if (my !== previewSeq || !live(lease)) return
        try {
          files.set(ref.path, (await readScene(folder, ref.path, false)) as NovelTextFile)
        } catch (e) {
          files.set(ref.path, e instanceof Error ? e : new Error(String(e)))
        }
        drafts.set(ref.path, await hasDraftFor(folder, ref.path))
      })
      if (my !== previewSeq) return
      if (!live(lease)) return set({ previewing: false, error: 'The connection or the project changed while the preview was made. Try again.' })
      const st = useScene.getState()
      const b = st.buffer
      const scenes: PreviewScene[] = []
      const skippedList: Preview['skipped'] = []
      const planned = new Set(flatScenes(project.outline).flatMap(({ scene }) => (plannedOnly(scene.status, project.words?.[scenePath(scene)]) ? [scenePath(scene)] : [])))
      for (const ref of refs) {
        const file = files.get(ref.path)
        const inEditor = !!b && b.folder === folder && b.path === ref.path
        const text = inEditor ? b.text : file instanceof Error || !file ? null : file.text
        if (text === null) {
          if (file instanceof Error) skippedList.push({ ref, count: 0, reason: `It couldn’t be read: ${errorMessage(file)}` })
          continue
        }
        // A missing file reads as empty text: that is not a scene without a match.
        if (text === '' && !(file instanceof Error) && file?.hash === '' && !planned.has(ref.path)) {
          skippedList.push({ ref, count: 0, reason: MESSAGES.missing })
          continue
        }
        const plan = planReplace(text, query, options, replacement)
        if (!plan.count) continue
        const skip = (reason: string): void => void skippedList.push({ ref, count: plan.count, reason })
        if (inEditor) {
          if (b.readOnly) skip(MESSAGES.readOnly)
          else if (b.conflict) skip('It is in conflict in the editor: choose which text to keep first.')
          else if (st.offer) skip('A draft from before waits for your answer in the editor.')
          else if (!file || file instanceof Error) skip('It couldn’t be read on the computer.')
          else if (file.journal) skip(MESSAGES.journal)
          else scenes.push({ ...ref, source: 'editor', textBefore: b.text, hashBefore: b.baseHash, textAfter: plan.text, count: plan.count, changes: plan.changes, ticked: true })
          continue
        }
        const f = file as NovelTextFile
        if (useUi.getState().sceneId === ref.sceneId) skip(MESSAGES.opening)
        else if (f.readOnly) skip(MESSAGES.readOnly)
        else if (f.journal) skip(MESSAGES.journal)
        else if (drafts.get(ref.path)) skip(MESSAGES.draft)
        else scenes.push({ ...ref, source: 'file', textBefore: f.text, hashBefore: f.hash, textAfter: plan.text, count: plan.count, changes: plan.changes, ticked: true })
      }
      set({ previewing: false, preview: { folder, computerId: lease.computerId, projectId: lease.projectId, query, replacement, options, scenes, skipped: skippedList } })
    },

    tick: (path, ticked) => {
      const p = get().preview
      if (!p || active) return
      set({ preview: { ...p, scenes: p.scenes.map((s) => (s.path === path ? { ...s, ticked } : s)) } })
    },

    closePreview: () => {
      if (active) return
      previewSeq++
      set({ preview: null, previewing: false })
    },

    clearOutcomes: () => {
      if (!active) set({ outcomes: null })
    },

    loadRecord: async () => {
      const folder = useProject.getState().state?.folder
      const computerId = currentComputer()?.id
      const all = await loadHeads().catch(() => null)
      // Answered for the project and computer of now.
      if (folder !== useProject.getState().state?.folder || computerId !== currentComputer()?.id) return
      if (!all) return set({ record: null, error: MESSAGES.recordsUnread })
      if (get().error === MESSAGES.recordsUnread) set({ error: '' })
      publish(folder && computerId ? (all[recordKey(computerId, folder)] ?? null) : null)
      if (!folder || !computerId) set({ record: null })
    },

    replace: async () => {
      const p = get().preview
      const why = cannotStart()
      if (!p || why) return void (why && set({ error: why }))
      const ticked = p.scenes.filter((s) => s.ticked)
      if (!ticked.length) return
      const lease = leaseNow(p.folder)
      if (!lease) return set({ error: whyNot(p.folder, 'nothing was replaced') })
      if (lease.computerId !== p.computerId || otherProject(p.projectId, lease.projectId)) return set({ error: 'The connection changed since the preview. Make the preview again.' })
      const me = { kind: 'replace' as const, stop: false }
      active = me
      set({ run: { kind: 'replace', done: 0, total: ticked.length, current: null, stopping: false }, outcomes: null, error: '' })
      const all = await loadHeads().catch(() => null)
      if (!all) {
        // Nothing was sent yet; the preview stays, so Replace can be tapped again.
        if (active === me) active = null
        return set({ run: null, error: MESSAGES.recordsUnread })
      }
      const list: Outcome[] = []
      let note: string | null = null
      let recordId: string | null = null
      try {
        // The project's record stays the last replace's until this one has a scene to send (addEntry attaches it).
        const rec: ReplaceRecord = {
          id: crypto.randomUUID(),
          computerId: p.computerId,
          folder: p.folder,
          projectId: p.projectId,
          query: p.query,
          replacement: p.replacement,
          startedAt: Date.now(),
          status: 'running',
          seq: 0,
          entries: []
        }
        for (let i = 0; i < ticked.length; i++) {
          const s = ticked[i]
          if (me.stop) {
            note = rec.entries.length ? 'Stopped. The scenes before were changed; Undo the replace puts them back.' : 'Stopped before anything was changed.'
            for (const rest of ticked.slice(i)) list.push(skipped(rest, MESSAGES.stopped))
            break
          }
          if (!live(lease)) {
            note = MESSAGES.connection
            for (const rest of ticked.slice(i)) list.push(skipped(rest, MESSAGES.connection))
            break
          }
          set((st) => ({ run: st.run && { ...st.run, done: i, current: s.sceneTitle } }))
          const r = await replaceOne(lease, rec, s)
          list.push(r.outcome)
          if (r.halt) {
            note = r.halt
            for (const rest of ticked.slice(i + 1)) list.push(skipped(rest, r.halt === MESSAGES.notKept ? MESSAGES.notKept : MESSAGES.connection))
            break
          }
        }
        rec.status = 'done'
        if (all[recordKey(p.computerId, p.folder)] === rec) {
          recordId = rec.id
          await commit(rec)
        } else await writing
      } finally {
        if (active === me) active = null
        // Another project or computer is open by now: what happened belongs to the old one (its record stays there).
        const here = sameProject(lease)
        set({ run: null, outcomes: here ? { kind: 'replace', list, note, recordId } : null, preview: null, result: null, ...(here ? {} : { error: MESSAGES.replaceLeft }) })
      }
    },

    stop: () => {
      if (!active) return
      active.stop = true
      set((s) => ({ run: s.run && { ...s.run, stopping: true } }))
    },

    undo: async () => {
      const shown = get().record
      const why = cannotStart()
      if (!shown || why) return void (why && set({ error: why }))
      const offer = undoOffer(shown)
      if (!offer) return
      const lease = leaseNow(shown.folder)
      if (!lease || lease.computerId !== shown.computerId) return set({ error: whyNot(shown.folder, 'nothing can be undone now') })
      const me = { kind: 'undo' as const, stop: false }
      active = me
      const all = await loadHeads().catch(() => null)
      if (!all) {
        if (active === me) active = null
        return set({ error: MESSAGES.recordsUnread })
      }
      const top = all[recordKey(shown.computerId, shown.folder)]
      const rec = undoOffer(top ?? null)?.record
      const list: Outcome[] = []
      let note: string | null = null
      if (!rec || rec.id !== offer.record.id || otherProject(rec.projectId, lease.projectId)) {
        if (active === me) active = null
        if (rec && otherProject(rec.projectId, lease.projectId)) set({ error: 'That replace was made in another project that was in this folder, so nothing was undone.' })
        return
      }
      let recordId = rec.id
      const todo = leftToUndo(rec)
      set({ run: { kind: 'undo', done: 0, total: todo.length, current: null, stopping: false }, outcomes: null, error: '' })
      const before = rec.status
      try {
        rec.status = 'undoing'
        if (!(await commit(rec))) {
          rec.status = before
          show(rec)
          note = 'The phone could not update its undo record, so nothing was undone.'
          return
        }
        // Later replaces are passed by only while their scenes are gone: one that was restored is undone first, on the
        // text it came back with.
        const waiting = new Set<string>()
        const back: string[] = []
        for (let r: ReplaceRecord | undefined = top; r && r !== rec && !note; r = r.previous) {
          for (const head of leftToUndo(r)) {
            waiting.add(head.path)
            let found = false
            try {
              found = live(lease) && (await link.invoke('novel:readFile', lease.folder, head.path)).hash !== ''
            } catch (e) {
              note = `Nothing was undone: ${head.sceneTitle} couldn’t be looked for (${errorMessage(e)}).`
            }
            if (!live(lease)) note = MESSAGES.connection
            if (note || me.stop) break
            if (!found) continue
            delete head.gone
            if (!back.length) recordId = r.id
            back.push(`“${head.sceneTitle}”`)
          }
          if (back.length || me.stop) break
        }
        if (!note && back.length) note = `${back.join(', ')} ${back.length === 1 ? 'is' : 'are'} on the computer again, so the later replace is undone first. Nothing was undone yet: undo again.`
        if (note) {
          rec.status = before
          await commit(rec)
          return
        }
        for (let i = 0; i < todo.length; i++) {
          const head = todo[i]
          if (me.stop) {
            note = 'Stopped. Undo the replace again to put back the rest.'
            for (const rest of todo.slice(i)) list.push(notUndone(rest, MESSAGES.stopped))
            break
          }
          if (!live(lease)) {
            note = MESSAGES.connection
            for (const rest of todo.slice(i)) list.push(notUndone(rest, MESSAGES.connection))
            break
          }
          set((st) => ({ run: st.run && { ...st.run, done: i, current: head.sceneTitle } }))
          if (waiting.has(head.path)) {
            // Its text would be the later replace's: left for after that one.
            list.push(notUndone(head, MESSAGES.missing))
            continue
          }
          let unread = false
          const texts = await loadUndoTexts<EntryTexts | null>(textsKey(rec.id, head.n), null, (why) => (unread = why === 'failed'))
          if (unread) {
            // The text may still be there: the scene stays to be undone.
            list.push(notUndone(head, MESSAGES.unreadText))
            continue
          }
          if (!texts || typeof texts.textBefore !== 'string' || typeof texts.textAfter !== 'string') {
            patchEntry(rec, head, { state: 'kept' })
            list.push(notUndone(head, MESSAGES.lostText))
            continue
          }
          const r = await undoOne(lease, rec, head, texts)
          // A draft or the editor can hold back a scene whose file is gone: that it is gone counts (see undoOffer).
          if (r.outcome.status === 'notUndone' && !r.halt && leftToUndo(rec).includes(head) && (await onComputer(lease, head.path)) === false) r.outcome = notUndone(head, MESSAGES.missing)
          list.push(r.outcome)
          if (r.outcome.reason === MESSAGES.missing) patchEntry(rec, head, { gone: true })
          if (r.halt) {
            note = r.halt
            for (const rest of todo.slice(i + 1)) list.push(notUndone(rest, MESSAGES.connection))
            break
          }
        }
        if (!note) await lookBefore(lease, all[recordKey(rec.computerId, rec.folder)], () => me.stop)
        rec.status = 'done'
        await commit(rec)
      } finally {
        if (active === me) active = null
        const here = sameProject(lease)
        set({ run: null, outcomes: here ? { kind: 'undo', list, note, recordId } : null, result: null, ...(here ? {} : { error: MESSAGES.undoLeft }) })
      }
    },

    goTo: async (ref, from) => {
      const project = useProject.getState().state
      const result = get().result
      if (!project || !result) return 'The project is closed.'
      const folder = project.folder
      const ui = useUi.getState()
      ui.setScene(ref.sceneId)
      ui.setTab('write')
      const opened = await new Promise<boolean>((resolve) => {
        let done = false
        const finish = (ok: boolean): void => {
          if (done) return
          done = true
          offScene()
          offUi()
          clearTimeout(timer)
          resolve(ok)
        }
        const check = (): void => {
          const st = useScene.getState()
          const b = st.buffer
          if (b && b.folder === folder && b.path === ref.path && !st.loading) finish(true)
          else if (useUi.getState().sceneId !== ref.sceneId || useProject.getState().state?.folder !== folder) finish(false)
        }
        const offScene = useScene.subscribe(check)
        const offUi = useUi.subscribe(check)
        const timer = setTimeout(() => finish(false), 20_000)
        check()
      })
      if (!opened) return useUi.getState().sceneId === ref.sceneId ? 'The scene could not be opened.' : null
      return selectNearest(useScene, result, from, 'scene')
    },

    goToEntry: async (ref, from) => {
      const project = useProject.getState().state
      const result = get().result
      if (!project || !result) return 'The project is closed.'
      const folder = project.folder
      if (!project.bible.some((e) => e.id === ref.entryId)) return 'That entry is not in the story bible any more.'
      const path = entryPath(ref.entryId)
      // Opened here first, so an entry that can't be opened leaves the owner where they are.
      if (!(await useEntry.getState().open(folder, path))) return useEntry.getState().loadError || 'It could not be opened. Settle the entry that is open first.'
      // (Another open of the same file may still be reading it.)
      if (!(await whenOpen(useEntry, folder, path))) return useEntry.getState().loadError || 'It could not be opened. Try again.'
      if (useProject.getState().state?.folder !== folder) return null
      useUi.getState().requestEntry(ref.entryId)
      useUi.getState().setTab('bible')
      return selectNearest(useEntry, result, from, 'entry')
    }
  }
})
