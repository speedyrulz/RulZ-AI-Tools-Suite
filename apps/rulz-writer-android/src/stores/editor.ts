import { toast } from 'sonner'
import { create, type StoreApi, type UseBoundStore } from 'zustand'
import type { NovelChange, NovelTextFile } from '@shared/novel'
import {
  afterSave,
  AUTOSAVE_MS,
  continueDraft,
  draftKey,
  draftToOffer,
  edit,
  findDraft,
  isDirty,
  isEntryPath,
  isForeign,
  isGone,
  isNotSent,
  isRefused,
  isTooLarge,
  keepMine,
  loadBuffer,
  mustKeep,
  notSent,
  onChanged,
  OTHER_PROJECT,
  parseDraftKey,
  reload,
  RETRY_MS,
  saveFailed,
  saveRequest,
  saving,
  storedDrafts,
  takeDisk,
  withSnapshot,
  withUnanswered,
  type Buffer,
  type Draft,
  type DraftMap,
  type DraftNeeds
} from '../lib/autosave'
import { isLocked, lockKey, resetLocks, tryLock, whenFree } from '../lib/fileLock'
import { errorMessage } from '../lib/format'
import { loadPref, savePref, type PrefTrouble } from '../lib/native'
import { readFileCopy } from '../lib/offlineDb'
import { link, NotSentError } from '../lib/remote'
import { canRedo, canUndo, emptyHistory, recordStep, recordTyping, redoStep, undoStep, type History } from '../lib/undo'
import { currentComputer } from './link'

// One open text file on the phone (a scene, or a bible entry): the buffer, the autosave, conflicts, the unsaved
// draft kept in Preferences, and what happens when the computer reports that the file changed.
//
// Without the computer (docs/PLAN-offline.md): a file opens from the phone's copy, a draft of it is gone on with at
// once, and a save that could not leave the phone waits (`waiting`) until the next connection. The drafts are the only
// place unsent text lives; stores/draftSync.ts sends those of files no editor has open.

/** `key`: where the draft is stored, when that is not the file's own place (the old format). */
export interface DraftOffer {
  draft: Draft
  fileChanged: boolean
  key?: string
}

export interface EditorState {
  buffer: Buffer | null
  /** The computer the open file belongs to: its drafts stay under it, also while another computer is being chosen. */
  computerId: string
  loading: boolean
  loadError: string
  /** An unsaved draft from before the app was closed, waiting for the owner's choice. The text is read-only until then. */
  offer: DraftOffer | null
  /** The file is being left (unsaved text is being sent or kept): no edits. */
  leaving: boolean
  /** A replacement text (accept, restore) is being saved: no edits, undo or redo until it is settled. */
  applying: boolean
  /** A passage to select once the text is on screen (a check finding). */
  pendingSelection: { from: number; to: number } | null
  /** Opens a file. Resolves false when the file could not be opened (a conflict on the open file needs an answer first). */
  open: (folder: string, path: string) => Promise<boolean>
  /**
   * Saves what is unsaved, keeps a draft of what could not be saved, and lets go of the file. Resolves false (and
   * keeps the file open) while a conflict waits for an answer.
   */
  leave: () => Promise<boolean>
  /** Lets go of the file without saving (another computer was chosen); the unsaved draft stays in Preferences. */
  drop: () => void
  edit: (text: string) => void
  /** Whether undo() or redo() has a step to go to (history is in memory, per open file). */
  canUndo: boolean
  canRedo: boolean
  /** Puts the earlier text back through the typing path (draft kept, autosave scheduled). Nothing while read-only, locked or in conflict. */
  undo: () => void
  redo: () => void
  /** Saves now (waiting for a save in flight). Resolves when the buffer is saved or the save was refused. */
  saveNow: () => Promise<void>
  /** Puts text in the buffer and saves it at once (accepting an AI result). */
  applyText: (text: string) => Promise<boolean>
  /** Puts an earlier version of `path` back: saves unsaved edits first (so they reach the history), then applies it
   *  like an accept (saved with a snapshot of the text it replaces, one undo step). Null when done, else why not. */
  restoreVersion: (path: string, text: string) => Promise<string | null>
  /** Saves the owner's text over the computer's. For a file that is gone (see isGone): makes a story bible entry
   *  again ("Make it again"); for a scene it does nothing, since the computer refuses a scene that was removed. */
  keepMine: () => Promise<void>
  /** Takes the computer's text. Does nothing for a file that is gone: there is no text to take. */
  useDisk: () => void
  /** The file is gone from the computer: closes it and keeps the text in the list of waiting texts. False when the
   *  phone could not keep it (the file then stays open, and the owner has been told). */
  keepOnPhone: () => Promise<boolean>
  /** The file is gone from the computer: closes it and forgets the text. Ask the owner first. */
  throwAway: () => void
  /** Before the file is deleted: saves what is unsaved, unless that needs an answer first, and keeps on the phone what the
   *  computer still lacks. False when the text could be kept in neither place. The file stays open. */
  saveOrKeep: () => Promise<boolean>
  /** Whether this editor has the file open, is opening it or is still letting go of it: it sends the text itself. */
  holds: (folder: string, path: string) => boolean
  /** Loads the computer's version, dropping unsaved edits (unless more was typed while it was being read). A
   *  replacement being saved is settled first. */
  loadFromDisk: () => Promise<void>
  restoreDraft: () => void
  /** Forgets the offered draft and reads the file again (it may have changed while the offer waited). */
  discardDraft: () => void
  /** After a reconnect: send what is unsaved, or pick up changes made while away. */
  resync: () => Promise<void>
  onChange: (change: NovelChange) => void
  select: (from: number, to: number) => void
  clearSelection: () => void
}

export type EditorStore = UseBoundStore<StoreApi<EditorState>>

/**
 * Undo and redo do nothing now (whatever the history holds): no file, read-only, in conflict, a draft offer waiting,
 * the file being left, or a replacement being saved. The Undo and Redo buttons use it too.
 */
export function historyLocked(s: Pick<EditorState, 'buffer' | 'offer' | 'leaving' | 'applying'>): boolean {
  const b = s.buffer
  return !b || b.readOnly || !!b.conflict || !!s.offer || s.leaving || s.applying
}

/** What an operation captured before it waited: the editor epoch and, for a replacement (accept, restore), its token. */
interface Claim {
  at: number
  token: number | null
}

// ---- the drafts: the only place unsent text lives -----------------------------------------------------------------

const DRAFTS_KEY = 'drafts'

/** Counts changes of the drafts, so screens and other stores can follow them. `loaded`: they have been read. */
export const useDrafts = create<{ version: number; loaded: boolean }>(() => ({ version: 0, loaded: false }))
const draftsChanged = (): void => useDrafts.setState((s) => ({ version: s.version + 1 }))

/** The drafts as read from Preferences and changed since (in place). Null until a read succeeded. */
let draftsCache: DraftMap | null = null
/**
 * Drafts made while the stored ones could not be read. Nothing is written then (that would replace every stored draft
 * with these few); they are joined to the stored ones once those have been read.
 */
let unread: DraftMap = {}
/** Files whose text the computer saved while the stored drafts could not be read: a stored draft is older than that. */
const savedUnread = new Set<string>()
let reading: Promise<DraftMap | null> | null = null
let readAgain: ReturnType<typeof setTimeout> | null = null
let draftWrite: ReturnType<typeof setTimeout> | null = null
/** When the oldest change that is not written yet was made. */
let unwrittenSince: number | null = null
const WRITE_PAUSE_MS = 500
/** Typing without a pause is written at least this often. */
const WRITE_AT_LEAST_MS = 2000
/** The last read or write of the drafts failed and the owner was told: not told again until one worked. */
let trouble = { read: false, write: false }

/** What the drafts need from the editors, when they could be read only after a file was opened. */
interface DraftReader {
  /** The key of the open file's draft while the editor holds another text for it than the computer's. */
  writing: () => string | null
  /** Offers a stored draft of the open file, if there is one, as opening the file would have done. */
  adopt: () => void
}
const draftReaders: DraftReader[] = []

/** For tests (the app starts again): forget the drafts read from Preferences and the saves under way. */
export function resetDraftCache(): void {
  resetLocks()
  // (The editors of the app before are gone with it; a test makes its own.)
  draftReaders.length = 0
  draftsCache = null
  unread = {}
  savedUnread.clear()
  reading = null
  trouble = { read: false, write: false }
  if (readAgain) clearTimeout(readAgain)
  readAgain = null
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
  unwrittenSince = null
  useDrafts.setState({ version: 0, loaded: false })
}

/** Reads the drafts (again, after a failure). Null while they can't be read: that never means "no drafts". */
async function drafts(): Promise<DraftMap | null> {
  if (draftsCache) return draftsCache
  const run = (reading ??= readDrafts())
  try {
    return await run
  } finally {
    if (reading === run) reading = null
  }
}

async function readDrafts(): Promise<DraftMap | null> {
  let why = null as PrefTrouble | null
  const { value: stored } = storedDrafts(await loadPref<DraftMap>(DRAFTS_KEY, {}, (t) => (why = t), storedDrafts))
  if (draftsCache) return draftsCache
  if (why === 'failed') {
    if (!trouble.read) toast.error('The phone could not read the unsent text it keeps. Nothing was deleted, and it is tried again. Until then, what you write is only kept while the app is open.')
    trouble.read = true
    if (readAgain) clearTimeout(readAgain)
    readAgain = setTimeout(() => void drafts(), RETRY_MS)
    return null
  }
  if (why === 'unreadable') toast.error(`${Object.keys(stored).length ? 'Some of the' : 'The'} unsent text this phone kept is damaged and could not be read. It was put aside on the phone, not deleted.`)
  trouble.read = false
  if (readAgain) clearTimeout(readAgain)
  readAgain = null
  // A stored draft of a file that has a newer text by now (on this phone, or saved on the computer) was never offered:
  // it is put aside, so neither that text nor a save of it takes it away. Without a newer text it stays the file's draft.
  // (What was damaged is written over with what could be used of it, or the owner would be told again at every start.)
  let changed = why === 'unreadable' || Object.keys(unread).length > 0
  const newer = [...Object.keys(unread), ...savedUnread, ...draftReaders.map((r) => r.writing()).filter((k) => k !== null)]
  for (const key of new Set(newer)) {
    if (!stored[key] || stored[key].text === unread[key]?.text) continue
    setAside(stored, key)
    changed = true
  }
  Object.assign(stored, unread)
  unread = {}
  savedUnread.clear()
  draftsCache = stored
  // In the same step, so no key is pressed in between: an open file nothing was written in gets its offer now.
  for (const r of draftReaders) r.adopt()
  useDrafts.setState((s) => ({ version: s.version + 1, loaded: true }))
  if (changed) persistDrafts(true)
  return stored
}

/**
 * Gives a draft a place of its own, beside the one for its file: it is listed for the owner, and never sent, offered or
 * replaced. `needs`: why, when it is not for a newer text of the same file.
 */
function setAside(map: DraftMap, key: string, needs?: DraftNeeds): void {
  const { computerId, folder, path } = parseDraftKey(key)!
  const { needs: _before, ...old } = map[key]
  let n = old.savedAt
  while ([computerId, folder, path, n].join('\n') in map) n++
  map[[computerId, folder, path, n].join('\n')] = { ...old, earlier: true, ...(needs ? { needs } : {}) }
  delete map[key]
}

/** The drafts in memory now; those made since the start only, while the stored ones can't be read. */
const draftsNow = (): DraftMap => draftsCache ?? unread

/**
 * Writes the drafts to Preferences now. Resolves false when they were not kept (the owner is told), also while the
 * stored ones can't be read. Never throws.
 */
async function writeDrafts(): Promise<boolean> {
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
  unwrittenSince = null
  // (They are read again by themselves, and written then.)
  if (!draftsCache && !(await drafts())) return false
  // Only an explicit false is a failure (a stand-in for savePref may answer nothing).
  const ok = (await savePref(DRAFTS_KEY, draftsCache)) !== false
  if (!ok && !trouble.write) toast.error('The phone could not keep your unsent text: its app storage refused it. Keep the app open until your computer has it, or copy the text.')
  trouble.write = !ok
  if (!ok) tryAgain()
  return ok
}

/** The drafts were not kept: tried again by itself, so they are once the phone's storage works, also without typing. */
function tryAgain(): void {
  draftWrite ??= setTimeout(() => void writeDrafts(), RETRY_MS)
}

/**
 * Writes the drafts to Preferences after a pause of 500 ms (typing), or at once (`now`). Typing without a pause is
 * written every 2 seconds, so the app being closed never costs more than that. Never throws.
 */
function persistDrafts(now = false): void {
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
  if (now) return void writeDrafts()
  unwrittenSince ??= Date.now()
  const left = unwrittenSince + WRITE_AT_LEAST_MS - Date.now()
  draftWrite = setTimeout(() => void writeDrafts(), Math.max(0, Math.min(WRITE_PAUSE_MS, left)))
}

/** Writes the drafts to Preferences now; throws when they were not kept. */
async function flushDrafts(): Promise<void> {
  if (!(await writeDrafts())) throw new Error('the phone’s app storage refused it.')
}

/** The app goes to the background (the phone may close it there): typing not written yet is written at once. */
export async function keepDraftsNow(): Promise<void> {
  if (draftWrite || trouble.write || Object.keys(unread).length > 0) await writeDrafts()
}

/** Reads the drafts if that has not been done. False while they can't be read. */
export async function loadDrafts(): Promise<boolean> {
  return (await drafts()) !== null
}

/** Every draft with its key, as they are now (see parseDraftKey). */
export function allDrafts(): [string, Draft][] {
  return Object.entries(draftsNow())
}

export function draftAt(key: string): Draft | undefined {
  return draftsNow()[key]
}

/** Changes the optional fields of a draft (never its text, base or time) and writes it at once. */
export async function noteOnDraft(key: string, patch: Pick<Draft, 'unanswered' | 'needs'>): Promise<boolean> {
  const map = draftsNow()
  const d = map[key]
  if (!d) return true
  const next: Draft = { ...d, ...patch }
  if (!next.unanswered?.length) delete next.unanswered
  if (!next.needs) delete next.needs
  // (Without the text, which is the same one and can be long.)
  if (JSON.stringify({ ...next, text: '' }) === JSON.stringify({ ...d, text: '' })) return true
  map[key] = next
  draftsChanged()
  return writeDrafts()
}

/**
 * Forgets one draft: the computer has confirmed its text, or the owner threw it away. Written at once, always: after a
 * restart it would be sent again, over what was changed on the computer since.
 */
export function forgetDraftAt(key: string): void {
  const map = draftsNow()
  if (!(key in map)) return
  delete map[key]
  draftsChanged()
  persistDrafts(true)
}

// ---- what the project store tells the editors ----------------------------------------------------------------------

type Names = Pick<Draft, 'project' | 'name' | 'projectId'>

/** Whether the computer can be asked about this project's files now; false while it is open from the phone's copy only. */
let mayAsk: (folder: string) => boolean = () => true
/** The titles of a project and of one of its files, and the id of the project when it is open, as far as they are known. */
let titlesOf: (folder: string, path: string) => Names = () => ({})
/** A new connection, and the project is being opened again on it: settled once it is known whether it is still the same. */
let reopening: (folder: string) => Promise<void> | null = () => null

/**
 * Set by the project store. A project opened from the copy is not open on the computer yet, which refuses every
 * request for it, so until it is the editors read the copy and send nothing.
 */
export function setProjectHooks(hooks: { mayAsk: typeof mayAsk; titlesOf: typeof titlesOf; reopening: typeof reopening }): void {
  mayAsk = hooks.mayAsk
  titlesOf = hooks.titlesOf
  reopening = hooks.reopening
}

const currentId = (): string => currentComputer()?.id ?? ''

/**
 * Whether a request about this file may go out: its project is open on the computer, and the connection is that of the
 * computer it belongs to. (While a computer is being paired, the chosen one and the connected one can differ.)
 */
const mayReach = (folder: string, computerId: string): boolean =>
  mayAsk(folder) && currentId() === computerId && (typeof link.computerId !== 'string' || link.computerId === computerId)

/** The titles for a draft; a name that can't be found out must never stop the text from being kept. */
function namesFor(folder: string, path: string): Names {
  try {
    return titlesOf(folder, path)
  } catch {
    return {}
  }
}

/** The draft at `key`, unless it was written in another project than the one open in its folder now. */
function ownDraft(key: string): Draft | undefined {
  const d = draftAt(key)
  const f = parseDraftKey(key)
  return d && f && isForeign(d, namesFor(f.folder, f.path).projectId) ? undefined : d
}

/**
 * Keeps (or forgets) the draft of `b`. Ordinary typing is written to Preferences after a pause; it is written at once
 * when `urgent` (an undo or redo, a replacement taken back out) or when the text differs from a save in flight. Those
 * texts differ from what the computer is about to hold: if the app were killed before a delayed write, Preferences
 * would keep an older draft (or none), the restart would find the computer's text, and nothing would be offered.
 * A draft that is forgotten because its text was typed back is written at once too: it must not come back and be sent.
 *
 * In memory it is done at once, also while the stored drafts could not be read: they are joined when they are.
 */
function storeDraft(computerId: string, b: Buffer, urgent = false, needs?: DraftNeeds): void {
  if (!draftsCache) void drafts()
  const map = draftsNow()
  const key = draftKey(b.folder, b.path, computerId)
  const was = ownDraft(key)
  const atOnce = urgent || (b.saving !== null && b.saving !== b.text)
  // Kept while the phone holds anything the computer has not confirmed (see mustKeep), not only unsaved text.
  if (!mustKeep(b)) {
    if (was) {
      delete map[key]
      draftsChanged()
      persistDrafts(true)
    } else if (draftWrite && atOnce) persistDrafts(true)
    return
  }
  // The text of another project that was in this folder before keeps a place of its own.
  if (!was && map[key]) setAside(map, key, OTHER_PROJECT)
  const next: Draft = {
    text: b.text,
    baseHash: b.baseHash,
    savedAt: Date.now(),
    ...(b.unanswered.length ? { unanswered: b.unanswered } : {}),
    ...(needs ? { needs } : {}),
    // What was known before stays when nothing is known now (the scene is gone from the outline).
    ...(was?.project !== undefined ? { project: was.project } : {}),
    ...(was?.name !== undefined ? { name: was.name } : {}),
    ...(was?.projectId !== undefined ? { projectId: was.projectId } : {}),
    ...namesFor(b.folder, b.path)
  }
  if (was && was.text === next.text && JSON.stringify({ ...was, text: '', savedAt: 0 }) === JSON.stringify({ ...next, text: '', savedAt: 0 })) {
    // Nothing new (a save that could not leave the phone, after a pause that wrote the text): only what waits is written.
    if (draftWrite && atOnce) persistDrafts(true)
    return
  }
  map[key] = next
  draftsChanged()
  persistDrafts(atOnce)
}

/**
 * Whether the phone keeps a draft of `path` (text the computer has not confirmed), for code that writes a file the
 * editor does not have open. Read-only. Reads the drafts in memory, which are ahead of Preferences (written after a
 * pause), so a draft stored a moment ago counts. While the drafts can't be read the answer is yes: there may be one.
 */
export async function hasDraftFor(folder: string, path: string): Promise<boolean> {
  return (await drafts()) === null || hasDraftNow(folder, path)
}

/** The same at once, from the drafts in memory (nothing is known before they were read: see useDrafts.loaded). */
export function hasDraftNow(folder: string, path: string): boolean {
  return findDraft(draftsNow(), folder, path, currentId()) !== undefined
}

/** What waits for a file can't be sent before the owner has looked at it (or its computer is not known). */
export function draftNeedsOwner(folder: string, path: string): boolean {
  const d = draftAt(draftKey(folder, path, currentId()))
  return d ? d.needs !== undefined : draftAt(draftKey(folder, path)) !== undefined
}

/**
 * The owner deleted a file. Text of it that the computer never got is not in the trash there: it stays here, marked, and
 * is sent once the file is restored.
 */
export async function keepDraftOfDeleted(computerId: string, folder: string, path: string): Promise<void> {
  await drafts()
  const key = draftKey(folder, path, computerId)
  if (ownDraft(key)) await noteOnDraft(key, { needs: GONE_NEEDS })
}

/**
 * Forgets the draft an editor has kept for its file.
 *
 * Only that one. A draft in the old format (no computer id) goes when the owner answers the offer of it or the computer
 * is found to hold its text, never along with another text of the file; one of another project in this folder stays.
 */
function forgetDraft(computerId: string, folder: string, path: string): void {
  const key = draftKey(folder, path, computerId)
  if (ownDraft(key)) forgetDraftAt(key)
  else if (draftWrite) persistDrafts(true)
}

/** Stands in for the copy of a file that has a draft but no copy: only the draft's own text is known. */
const withoutCopy = (path: string, d: Draft): NovelTextFile => ({ path, text: d.text, hash: d.baseHash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })

const NEEDS_COMPUTER = 'This needs your computer, which can’t be reached now, so nothing was changed.'

// ---- which files the editors hold ------------------------------------------------------------------------------------

/** Files a deletion is under way for: neither an editor nor the sending of drafts may touch them until it is settled. */
const heldFiles = new Map<string, number>()
const fileId = (folder: string, path: string): string => `${folder}\n${path}`
const letGoListeners = new Set<(folder: string, path: string) => void>()

/** Tells when an editor (or a deletion) let go of a file: text that waits for it can be sent from then on. */
export function onLetGo(fn: (folder: string, path: string) => void): void {
  letGoListeners.add(fn)
}
const tellLetGo = (folder: string, path: string): void => {
  for (const fn of letGoListeners) fn(folder, path)
}

/** Keeps the waiting text of a file from being sent while the file is being deleted. Gives what ends that. */
export function holdFile(folder: string, path: string): () => void {
  const id = fileId(folder, path)
  heldFiles.set(id, (heldFiles.get(id) ?? 0) + 1)
  return () => {
    const left = heldFiles.get(id)! - 1
    if (left) heldFiles.set(id, left)
    else heldFiles.delete(id)
    tellLetGo(folder, path)
  }
}

const GONE_NEEDS: DraftNeeds = { why: 'gone', message: 'It was removed on your computer. Restoring it there from the trash sends this text.' }

export function createEditor(now: () => number = Date.now): EditorStore {
  return create<EditorState>((set, get) => {
    /** The undo history of the open file. Cleared whenever another file opens or the text comes from the computer. */
    let history: History = emptyHistory
    const setHistory = (h: History): void => {
      history = h
      if (get().canUndo !== canUndo(h) || get().canRedo !== canRedo(h)) set({ canUndo: canUndo(h), canRedo: canRedo(h) })
    }
    const clearHistory = (): void => setHistory(emptyHistory)
    let timer: ReturnType<typeof setTimeout> | null = null
    let inflight: Promise<void> | null = null
    /**
     * The replacement (applyText: accept, restore) in progress. It owns the save until it is settled, rollback
     * included: saveNow() and release() wait for `done` before they read the buffer or send anything. `done` always
     * resolves, also when the operation lost ownership. Cleared by its own operation, and by drop(), release(), open().
     */
    let op: { token: number; done: Promise<void> } | null = null
    let opSeq = 0
    let epoch = 0
    /** Counts changes to the buffer's text (typing, restore, accept, take the computer's text). */
    let revision = 0
    /** Counts reads of the file for reloading; only the newest may apply. */
    let readGen = 0
    /** The newest file asked for (current or still opening); null when nothing is open or wanted. */
    let wanted: { folder: string; path: string } | null = null
    /** Counts open() calls, so an older one that was waiting for leave() gives up. */
    let openId = 0
    /** The restore in progress (from its first save to its end), so a second tap is refused. */
    let restoring: Claim | null = null

    /** Keeps, or forgets, the draft of the open file, under the computer the file belongs to. */
    const keep = (b: Buffer, urgent = false, needs?: DraftNeeds): void => storeDraft(get().computerId, b, urgent, needs)
    const forget = (b: Pick<Buffer, 'folder' | 'path'>): void => forgetDraft(get().computerId, b.folder, b.path)

    /**
     * What the phone still keeps for a file that was just read from the computer, to be offered. A draft whose text the
     * computer holds is done with. (Not when the file is read-only: it was read with replacement characters, so its text
     * proves nothing, and the draft stays without an offer.)
     */
    const offerFor = (computerId: string, folder: string, file: NovelTextFile): EditorState['offer'] => {
      const own = draftKey(folder, file.path, computerId)
      for (const key of [own, draftKey(folder, file.path)]) {
        const draft = ownDraft(key)
        const offer = draftToOffer(draft, file)
        if (offer) return key === own ? offer : { ...offer, key }
        if (draft && !file.readOnly) forgetDraftAt(key)
      }
      return null
    }

    draftReaders.push({
      writing: () => {
        const { buffer: b, computerId } = get()
        return b && (op || mustKeep(b)) ? draftKey(b.folder, b.path, computerId) : null
      },
      adopt: () => {
        const { buffer: b, offer, computerId } = get()
        if (!b || offer || op || mustKeep(b)) return
        // (The text on screen may come from the phone's copy, so a draft with the same text is left for the computer to
        // answer. Typing goes on from that very text.)
        const own = draftKey(b.folder, b.path, computerId)
        for (const key of [own, draftKey(b.folder, b.path)]) {
          const found = draftToOffer(ownDraft(key), { path: b.path, text: b.savedText, hash: b.baseHash, meta: { bom: false, eol: 'lf' }, readOnly: b.readOnly, journal: null })
          if (found) return set({ offer: key === own ? found : { ...found, key } })
        }
      }
    })

    /** The files this editor holds: open, being opened, or still being let go of. Tells when one is let go. */
    let holding: { folder: string; path: string }[] = []
    const holdingChanged = (): void => {
      const b = get().buffer
      const now = [...(wanted ? [wanted] : []), ...(b ? [{ folder: b.folder, path: b.path }] : [])]
      const gone = holding.filter((f) => !now.some((x) => x.folder === f.folder && x.path === f.path))
      holding = now
      for (const f of gone) tellLetGo(f.folder, f.path)
    }

    /** Lets go of the file: nothing of it may be touched by an operation that is still waiting. */
    const letGo = (): void => {
      epoch++
      revision++
      op = null
      clearHistory()
      set({ buffer: null, offer: null, leaving: false, applying: false, loadError: '', pendingSelection: null, loading: false })
      holdingChanged()
    }

    /** Captures what an operation owns before it waits. */
    const claim = (token: number | null = null): Claim => ({ at: epoch, token })
    /**
     * Whether the operation that took `c` still owns the editor: nothing was dropped, left or opened since, and (for a
     * replacement) it is still the replacement in progress. Checked after every wait, before the buffer is read,
     * anything is sent or any state is set.
     */
    const owns = (c: Claim): boolean => c.at === epoch && (c.token === null || op?.token === c.token)

    /** Puts text into the buffer the way typing does: draft kept, autosave scheduled. Refused (nothing happens) while read-only, in conflict or locked. */
    const stepHistory = (step: typeof undoStep): void => {
      const b = get().buffer
      if (!b || historyLocked(get())) return
      const r = step(history, b.text)
      if (!r) return
      setHistory(r.history)
      revision++
      const next = update((x) => edit(x, r.text))
      if (!next) return
      // Written at once: an undo during a save in flight is a text the computer will not hold.
      keep(next, true)
      schedule(AUTOSAVE_MS)
    }

    const clearTimer = (): void => {
      if (timer) clearTimeout(timer)
      timer = null
    }
    const schedule = (ms: number): void => {
      clearTimer()
      timer = setTimeout(() => void get().saveNow(), ms)
    }
    const update = (fn: (b: Buffer) => Buffer): Buffer | null => {
      const b = get().buffer
      if (!b) return null
      const next = fn(b)
      set({ buffer: next })
      return next
    }
    /** Edits are refused while a draft is waiting for a decision, while the file is being left, and while a replacement is being saved. */
    const editable = (): boolean => !get().offer && !get().leaving && !get().applying

    /**
     * Reads the file again and applies it. The result is dropped when anything moved on during the read: another
     * file or computer, a newer read, a save that changed the base, or typing that left something to keep. With
     * typing the owner's text stays and the "changed on the computer" banner shows; typing undone back to the saved
     * text does not stop the read. `discard` (the owner chose to load the computer's text)
     * replaces unsaved text that was there when the read began.
     */
    const refetch = async (b0: Buffer, discard: boolean): Promise<void> => {
      const c = claim()
      const rev0 = revision
      if (reopening(b0.folder) && !(await projectSettled(c, b0.folder))) return
      if (!mayReach(b0.folder, get().computerId)) {
        if (discard) toast.error(NEEDS_COMPUTER)
        return
      }
      const gen = ++readGen
      let file: NovelTextFile
      try {
        file = await link.invoke('novel:readFile', b0.folder, b0.path)
      } catch (e) {
        if (discard && owns(c)) toast.error(errorMessage(e))
        return
      }
      const now = get().buffer
      if (!owns(c) || gen !== readGen || !now || now.folder !== b0.folder || now.path !== b0.path) return
      if (now.saving !== null || now.baseHash !== b0.baseHash) return
      // A draft waits for the owner's answer: the screen stays as it was offered and the draft is never forgotten
      // here. Restoring it saves on the base it was offered on, so a change on the computer shows as a conflict.
      if (get().offer) return
      if (file.hash === '' && now.baseHash !== '') {
        // The file is gone from the computer. It reads as empty text, which nobody wrote: the text on screen stays.
        set({ buffer: { ...now, changedOnDisk: 'deleted' } })
        if (discard) toast.error('This file is not on your computer any more. The text stays here.')
        return
      }
      if (revision !== rev0 && mustKeep(now)) {
        // The owner typed while this was being read: their text stays, and they decide.
        if (isDirty(now) && file.hash !== now.baseHash) set({ buffer: { ...now, changedOnDisk: 'changed' } })
        return
      }
      // Typing undone back to the saved text during the read leaves nothing to keep: the read applies like any other,
      // so a change on the computer never hides behind a clean buffer on the old hash.
      if (mustKeep(now) && !discard) {
        // Unsaved text or a conflict waiting for an answer is never replaced; the banner shows for unsaved text.
        if (isDirty(now) && file.hash !== now.baseHash) set({ buffer: { ...now, changedOnDisk: 'changed' } })
        return
      }
      clearTimer()
      const next = reload(now, file)
      // The same text keeps its undo steps; only a text that changed starts a new history.
      if (next.text !== now.text) clearHistory()
      set({ buffer: next })
      // The text the owner has just let go of. Any other draft was never shown to them (the file was read-only, or the
      // drafts could not be read when it was opened): it is offered now, as at the opening.
      if (mustKeep(now)) forget(next)
      const offer = offerFor(get().computerId, next.folder, file)
      if (offer) set({ offer })
    }

    /**
     * Waits while the project is being opened again on a new connection (until then it is not known whether its folder
     * still holds the same project). False when the file was let go meanwhile.
     */
    const projectSettled = async (c: Claim, folder: string): Promise<boolean> => {
      for (let wait = reopening(folder); wait; wait = reopening(folder)) {
        await wait
        if (!owns(c)) return false
      }
      return true
    }

    /**
     * A save was refused because the file can't be saved from here (it was not plain text), and the owner's text is
     * still on screen. Looks whether it can be by now; the text then goes on as unsaved text does.
     */
    const writableAgain = async (): Promise<boolean> => {
      const c = claim()
      const b0 = get().buffer
      if (!b0 || !(await projectSettled(c, b0.folder)) || !mayReach(b0.folder, get().computerId)) return false
      const file = await link.invoke('novel:readFile', b0.folder, b0.path).catch(() => null)
      if (!file || file.readOnly || !owns(c) || !get().buffer?.readOnly) return false
      update((b) => ({ ...b, readOnly: false, error: null }))
      return true
    }

    /**
     * Keeps the draft of a saved-or-not buffer. While a replacement is in progress the buffer holds its text, which
     * is not the owner's until it is saved: the draft of the owner's text stays, and the replacement stores the
     * right one when it settles (its rollback stores the old text).
     */
    const keepDraft = (b: Buffer): void => {
      if (!op) keep(b)
    }

    /**
     * Sends what is unsaved, holding the file's lock until the computer has answered (also when the editor lets go of
     * the file meanwhile), so the sending of waiting drafts never saves the same file at the same time. `forOp`: called
     * by the replacement in progress.
     */
    const runSave = async (forOp: boolean): Promise<void> => {
      const b = get().buffer
      if (!b || !saveRequest(b)) return
      const c = claim()
      const key = lockKey(get().computerId, b.folder, b.path)
      let release = tryLock(key)
      while (!release) {
        await whenFree(key)
        if (!owns(c)) return
        release = tryLock(key)
      }
      try {
        // A second round only when the computer turned out to hold an earlier text of the owner's (see sendOnce).
        for (let round = 0; round < 3; round++) if (!(await sendOnce(c, forOp))) return
      } finally {
        release()
      }
    }

    /** One save request and what its answer means. True when the text has to be sent again, on the base found now. */
    const sendOnce = async (c: Claim, forOp: boolean): Promise<boolean> => {
      const b = get().buffer
      const req = b && saveRequest(b)
      // The text of a replacement that started meanwhile is sent by the replacement only.
      if (!b || !req || (op !== null && !forOp)) return false
      const computerId = get().computerId
      const before = b.unanswered
      /** It never left the phone, so the computer still holds what it held: the text waits for the next connection (see resync). */
      const waits = (x: Buffer): false => {
        const next = notSent(x, before)
        set({ buffer: next })
        // No error and no retry: there is nobody to try.
        if (!op) keep(next, true)
        return false
      }
      // Plainly nobody to send it to: nothing to note before an attempt, and the text is written once.
      if (link.connected === false || !mayReach(b.folder, computerId)) return waits(saving(b))
      const sending = { ...saving(b), unanswered: withUnanswered(before, req.text) }
      set({ buffer: sending })
      // On the phone before the request goes out: the text, and that it was sent. If the answer is lost (or the app is
      // closed), the computer may hold this text while the owner's is newer: it is then known as the owner's own save.
      // Not for a replacement: its text is not the owner's until it is saved, and a draft that knew it as their own
      // would put the old text back over it after a restart. A write that fails does not stop the save: the computer
      // is then the only place left to keep the text.
      if (forOp) {
        if (draftWrite) persistDrafts(true)
      } else {
        keep(sending)
        await writeDrafts()
        if (!owns(c)) return false
      }
      let next: Buffer
      try {
        if (reopening(b.folder) && !(await projectSettled(c, b.folder))) return false
        // Looked at again after the waits, in the same step as the sending.
        if (!mayReach(b.folder, computerId)) throw new NotSentError(NEEDS_COMPUTER)
        const result = await link.invoke('novel:saveFile', req)
        if (!owns(c)) {
          // The file was let go meanwhile: its draft is done with when it is the very text that was just saved.
          const key = draftKey(b.folder, b.path, computerId)
          if (result.ok && !draftsCache) savedUnread.add(key)
          if (result.ok && draftAt(key)?.text === req.text) forgetDraftAt(key)
          return false
        }
        next = afterSave(get().buffer!, req.text, result, before)
        if (!result.ok && result.reason === 'conflict' && !next.conflict && next.savedText !== req.text && isDirty(next)) {
          // The computer held an earlier text of the owner's (its answer was lost): send the newer one on that base.
          set({ buffer: next })
          keepDraft(next)
          return true
        }
      } catch (e) {
        if (!owns(c)) return false
        if (isNotSent(e)) return waits(get().buffer!)
        next = saveFailed(get().buffer!, errorMessage(e))
        // A refused request wrote nothing: the list stays as it was before it.
        if (isRefused(e)) next = { ...next, unanswered: before }
        set({ buffer: next })
        keepDraft(next)
        // (The same text would be too large again: the next change tries.)
        if (!isTooLarge(e)) schedule(RETRY_MS)
        return false
      }
      set({ buffer: next })
      // The computer holds this text now: a stored draft that could not be read yet is older.
      if (!draftsCache && !next.error && !next.conflict) savedUnread.add(draftKey(b.folder, b.path, computerId))
      if (next.error) {
        keepDraft(next)
        // As after a refusal: the message on screen says that it is tried again.
        if (isDirty(next) && !next.readOnly) schedule(RETRY_MS)
        return false
      }
      if (next.needsReload) {
        // The computer changed the file after our write, and nothing is unsaved: take its version.
        set({ buffer: { ...next, needsReload: false } })
        forget(next)
        void refetch(get().buffer!, false)
        return false
      }
      if (next.conflict) {
        // The conflict holds the owner's text back until they answer: its draft stays.
        keepDraft(next)
        return false
      }
      if (isDirty(next)) {
        // Still unsaved (typed, or undone, while this save was in flight): the draft is kept on the new base.
        keepDraft(next)
        schedule(AUTOSAVE_MS)
      } else forget(next)
      return false
    }

    /**
     * One save at a time: waits for the one in flight, then sends whatever is unsaved by then. Only applyText calls
     * this directly (it does not wait for the replacement in progress, its own). `c` is the caller's claim: an
     * operation that lost the editor while it waited sends nothing.
     */
    const saveQueued = async (c: Claim): Promise<void> => {
      clearTimer()
      while (inflight) {
        await inflight
        if (!owns(c)) return
      }
      if (!owns(c)) return
      inflight = runSave(c.token !== null).finally(() => (inflight = null))
      await inflight
      // Text typed while that save was in flight is still unsaved; the timer set by runSave sends it.
    }

    /** Waits for a replacement in progress to settle (rolled back or kept), so nothing it took back out is sent. */
    const settleOp = async (c: Claim): Promise<void> => {
      while (op && owns(c)) await op.done
    }

    const saveNow = async (): Promise<void> => {
      const c = claim()
      clearTimer()
      // A replacement owns the save until it is settled. Re-checked after every wake-up: a replacement may start
      // while this waits for a save in flight, and its text must not be sent from here.
      while (op || inflight) {
        await (op ? op.done : inflight)
        if (!owns(c)) return
      }
      const b = get().buffer
      // The file could not be saved from here the last time: it may have been put back since.
      if (b?.readOnly && mustKeep(b) && !b.conflict && (!(await writableAgain()) || !owns(c))) return
      // Typing undone after the file changed on the computer: nothing is left to send or to compare, so the computer's
      // text is read. (Not for a file that was removed there: its text on screen stays.)
      if (b && !mustKeep(b) && b.changedOnDisk === 'changed') return refetch(b, false)
      await saveQueued(c)
    }

    /**
     * Saves what is unsaved, keeps a draft of anything that could not be saved, and clears the buffer. Refuses
     * (false) while a conflict waits for an answer: the ConflictSheet must be shown, not skipped.
     */
    const release = async (): Promise<boolean> => {
      // After every wait: when the file was let go (drop) or another one opened meanwhile, nothing of this file is
      // left to release, and nothing here may touch what is open now (its buffer, history or flags).
      const c = claim()
      clearTimer()
      if (op) {
        // A replacement in progress is settled first (kept, or rolled back), so its text is never sent from here.
        set({ leaving: true })
        try {
          await settleOp(c)
        } finally {
          if (owns(c)) set({ leaving: false })
        }
        if (!owns(c)) return true
      }
      const b = get().buffer
      clearTimer()
      if (b?.conflict) return false
      if (b) {
        // No typing while unsaved text is sent or kept, so nothing typed during the awaits is lost.
        set({ leaving: true })
        try {
          // A save in flight counts: an undo back to the saved text reads clean while the computer is about to hold the typed text.
          if ((isDirty(b) || b.saving !== null) && !b.readOnly && !get().offer) {
            await saveNow()
            if (!owns(c)) return true
          }
          // Re-read: the save (or the owner, before the flag) may have left something unsaved.
          const after = get().buffer
          if (after?.conflict) return false
          if (after && mustKeep(after) && !get().offer) {
            try {
              keep(after)
              await flushDrafts()
              if (!owns(c)) return true
            } catch (e) {
              if (!owns(c)) return true
              // Neither the computer nor the phone holds it: the file stays open, so the text is not lost.
              toast.error(`Your unsaved text couldn’t be kept: ${errorMessage(e)} It stays open here; try again when your computer is reachable.`)
              return false
            }
          }
        } finally {
          if (owns(c)) set({ leaving: false })
        }
      }
      // No wait since the last check: this file is still the open one.
      letGo()
      return true
    }

    return {
      buffer: null,
      computerId: '',
      loading: false,
      loadError: '',
      offer: null,
      leaving: false,
      applying: false,
      pendingSelection: null,
      canUndo: false,
      canRedo: false,

      open: async (folder, path) => {
        // Compared with the newest file asked for, not with the buffer: while an older open is still waiting
        // for leave(), the buffer is not the file the screen wants.
        if (wanted && wanted.folder === folder && wanted.path === path) return true
        const previous = wanted
        wanted = { folder, path }
        holdingChanged()
        const mine = ++openId
        const released = await release()
        // A newer open, or a drop / leave (nothing or another file wanted now), took over while this waited.
        if (mine !== openId || wanted?.folder !== folder || wanted?.path !== path) return false
        if (!released) {
          // The open file needs an answer first, or its text could be kept nowhere: that file stays the current one. (Not
          // `previous`: that may be another file that was asked for in between, and never opened.)
          const b = get().buffer
          wanted = b ? { folder: b.folder, path: b.path } : previous
          holdingChanged()
          return false
        }
        ++epoch
        const c = claim()
        revision++
        op = null
        clearHistory()
        const computerId = currentId()
        set({ buffer: null, computerId, loading: true, loadError: '', offer: null, applying: false, pendingSelection: null })
        try {
          // A save of a file that was let go without waiting (drop) may still be on its way, and so may a waiting draft
          // of this file: read after that is answered, so the read already holds it and a draft that matches the read
          // is really on the computer.
          const key = lockKey(computerId, folder, path)
          while (inflight || isLocked(key)) {
            await (inflight ?? whenFree(key))
            if (!owns(c)) return false
          }
          if (reopening(folder) && !(await projectSettled(c, folder))) return false
          let file: NovelTextFile | null = null
          let why: unknown = null
          try {
            if (!mayReach(folder, computerId)) throw new NotSentError(NEEDS_COMPUTER)
            file = await link.invoke('novel:readFile', folder, path)
          } catch (e) {
            // The computer is there and refused: the phone's copy is no answer to that.
            if (isRefused(e)) throw e
            why = e
          }
          if (!owns(c)) return false
          // While they can't be read nothing is known of a draft: it is offered once they are (see adopt).
          await drafts()
          if (!owns(c)) return false
          if (file) {
            set({ buffer: loadBuffer(folder, file), loading: false, offer: offerFor(computerId, folder, file) })
            return true
          }
          // No connection, or it was lost: the copy. A draft is gone on with at once, without asking, and is never
          // forgotten here: only the computer can tell that it holds the text. One in the old format is offered: which
          // computer it was written for is not known, so it goes to this one only when the owner brings it back.
          const copy = await readFileCopy(computerId, folder, path)
          if (!owns(c)) return false
          // (Looked up after that wait: the drafts may have been read only during it.)
          const draft = ownDraft(draftKey(folder, path, computerId))
          if (!copy && !draft) throw isNotSent(why) ? new Error('This text is not on this phone yet, and your computer can’t be reached now.') : why
          const buffer = !draft || copy?.readOnly ? loadBuffer(folder, copy!) : continueDraft(folder, copy ?? withoutCopy(path, draft), draft)
          const oldKey = draftKey(folder, path)
          const old = draft || !copy ? null : draftToOffer(draftAt(oldKey), copy)
          set({ buffer, loading: false, offer: old && { ...old, key: oldKey } })
          // A connection made while the copy was being read has already passed this file by.
          if (link.connected && mayReach(folder, computerId)) void get().resync()
          return true
        } catch (e) {
          if (!owns(c)) return false
          wanted = null
          set({ loading: false, loadError: errorMessage(e) })
          holdingChanged()
          return false
        }
      },

      leave: () => {
        wanted = null
        return release()
      },

      drop: () => {
        wanted = null
        clearTimer()
        // (A replacement in progress is no longer this editor's either: it must not touch what is opened next.)
        letGo()
      },

      edit: (text) => {
        if (!editable()) return
        const before = get().buffer
        const next = update((b) => edit(b, text))
        if (!next || next.readOnly) return
        if (before && before.text !== text) {
          revision++
          setHistory(recordTyping(history, before.text, text, now()))
        }
        keep(next)
        if (!next.conflict) schedule(AUTOSAVE_MS)
      },

      undo: () => stepHistory(undoStep),
      redo: () => stepHistory(redoStep),

      saveNow,

      applyText: async (text) => {
        const b0 = get().buffer
        if (!b0 || b0.readOnly || !editable()) return false
        const previous = b0.text
        const historyBefore = history
        // A snapshot asked for before (Keep mine) and not used yet belongs to the owner's text again if the
        // replacement is taken back out.
        const snapshotBefore = b0.snapshotNext
        // This operation owns the save until it is settled; saveNow() and release() wait for `done`.
        const token = ++opSeq
        let settle = (): void => undefined
        const done = new Promise<void>((resolve) => (settle = resolve))
        op = { token, done }
        /** Still this operation's: not dropped, left or replaced by another file or another replacement. */
        const c = claim(token)
        const mine = (): boolean => owns(c)
        // No typing, undo or redo until this is settled, so a failed replacement can always be taken back out cleanly.
        set({ applying: true })
        try {
          revision++
          setHistory(recordStep(history, previous, text))
          update((b) => withSnapshot(edit(b, text)))
          await saveQueued(c)
          // Outdated (the file was let go, maybe opened again with another replacement): touch nothing.
          if (!mine()) return false
          const b = get().buffer
          const saved = !!b && b.path === b0.path && b.savedText === text && !b.conflict && !b.error && !b.unconfirmed
          if (saved && b && !isDirty(b) && b.saving === null) {
            // Settled and confirmed (also when nothing was sent, the text being the saved one already): the snapshot
            // asked for is used up, and a draft of the text it replaced is not the owner's any more.
            if (b.snapshotNext) set({ buffer: { ...b, snapshotNext: false } })
            forget(b)
          }
          if (!saved && b && b.path === b0.path && b.text === text) {
            // The save failed or conflicted: the AI text goes back out of the buffer (the job card still has it),
            // so it is not autosaved later and Reject or another alternative still work. The error stays: the job
            // card points the owner to the message above the text. After a lost save the buffer stays unconfirmed
            // (the computer may hold the AI text), so the old text is sent again on the old base: it saves, or the
            // computer answers with a conflict.
            revision++
            setHistory(historyBefore)
            clearTimer()
            // The snapshot asked for before is the owner's again, unless a save landed meanwhile (it used it up).
            // Its text is no longer one the owner sent: when the computer turns out to hold it (only the answer was
            // lost), the old text must not go over it without a question.
            const unanswered = b.unanswered.filter((t) => t !== text || b0.unanswered.includes(t))
            let rolled: Buffer = { ...b, text: previous, snapshotNext: snapshotBefore && b.baseHash === b0.baseHash, unanswered }
            // It never left the phone: the owner's own text is as it was (waiting too, if it was unsaved).
            const unsent = b.waiting
            if (unsent) rolled = { ...rolled, waiting: isDirty(rolled), error: NEEDS_COMPUTER }
            set({ buffer: rolled })
            // Written at once: after a lost answer the computer may hold the replacement, not this text.
            keep(rolled, true)
            if (isDirty(rolled) && !rolled.conflict && !unsent) schedule(RETRY_MS)
          }
          return saved
        } finally {
          // `applying` belongs to whichever replacement holds it now; only this one's own is cleared.
          if (mine()) set({ applying: false })
          if (op?.token === token) op = null
          settle()
        }
      },

      keepMine: async () => {
        const b = get().buffer
        // A removed scene is refused by the computer every time; only an entry can be made again from here.
        if (b && isGone(b) && !isEntryPath(b.path)) return
        update(keepMine)
        await saveNow()
      },

      restoreVersion: async (path, text) => {
        const b0 = get().buffer
        if (!b0 || b0.path !== path) return 'Another scene is open now, so nothing was restored.'
        if (b0.readOnly) return 'This scene is read-only, so nothing was restored.'
        // A second tap while a restore is still saving the unsaved typing first: that restore goes on, this one stops.
        if (restoring && owns(restoring)) return 'A restore is already under way, so this one was not started.'
        if (!editable()) return 'The scene is busy, so nothing was restored. Try again.'
        const c = claim()
        const folder = b0.folder
        restoring = c
        try {
          // Unsaved typing is not on the computer yet: save it first so the restore's snapshot keeps it.
          await saveNow()
          const b = get().buffer
          // Dropped and opened again (even the same scene) while that save waited: the restore belonged to the old one.
          if (!owns(c) || !b || b.folder !== folder || b.path !== path) return 'The scene was closed or changed meanwhile, so nothing was restored.'
          if (b.conflict) return 'The scene is in conflict with the computer: choose which text to keep first.'
          // A stale error on a clean buffer (nothing left to send) is not a reason to refuse.
          if (b.waiting) return NEEDS_COMPUTER
          if (b.saving !== null || isDirty(b)) return 'Your latest changes could not be saved yet, so nothing was restored.'
          if (b.text.replace(/\r\n/g, '\n') === text.replace(/\r\n/g, '\n')) return null
          const restored = await get().applyText(text)
          if (!owns(c)) return 'The scene was closed while the restored text was being saved.'
          if (restored) return null
          return get().buffer?.error === NEEDS_COMPUTER ? NEEDS_COMPUTER : 'The restored text could not be saved, so the scene is unchanged.'
        } finally {
          if (restoring === c) restoring = null
        }
      },

      useDisk: () => {
        if (isGone(get().buffer)) return
        revision++
        clearHistory()
        const next = update(takeDisk)
        if (next) forget(next)
      },

      keepOnPhone: async () => {
        const b = get().buffer
        if (!b || !isGone(b)) return false
        const c = claim()
        set({ leaving: true })
        keep(b, false, GONE_NEEDS)
        const kept = await writeDrafts()
        if (!owns(c)) return true
        set({ leaving: false })
        // (The owner has been told why.) The text is only here then: the file stays open.
        if (!kept) return false
        wanted = null
        clearTimer()
        letGo()
        return true
      },

      saveOrKeep: async () => {
        const b = get().buffer
        // (A draft that is offered is on the phone already; the text on screen is the computer's.)
        if (!b || !mustKeep(b)) return true
        const c = claim()
        // No typing meanwhile, as when the file is left.
        set({ leaving: true })
        try {
          await saveNow()
          if (!owns(c)) return true
          const left = get().buffer!
          if (!mustKeep(left)) return true
          keep(left)
          return await writeDrafts()
        } finally {
          if (owns(c)) set({ leaving: false })
        }
      },

      throwAway: () => {
        const b = get().buffer
        if (!b || !isGone(b)) return
        forget(b)
        wanted = null
        clearTimer()
        letGo()
      },

      holds: (folder, path) => {
        const b = get().buffer
        return (wanted !== null && wanted.folder === folder && wanted.path === path) || (b !== null && b.folder === folder && b.path === path)
      },

      loadFromDisk: async () => {
        const c = claim()
        // A replacement being saved is settled first (kept, or taken back out); then the computer's text is read.
        // Without one the read starts at once, so typing after the tap is never counted as part of it.
        if (op) {
          await settleOp(c)
          if (!owns(c)) return
        }
        const b = get().buffer
        if (b) await refetch(b, true)
      },

      restoreDraft: () => {
        const { offer, buffer } = get()
        if (!offer || !buffer) return
        // A draft made on an older version of the file keeps its old base, so saving it shows the conflict
        // instead of silently overwriting what changed on the computer.
        // It counts as unconfirmed then: typed back to the computer's text, it would otherwise read as saved on the old base.
        revision++
        clearHistory()
        const { draft, fileChanged } = offer
        const own = !fileChanged && draft.baseHash !== buffer.baseHash
        set({
          offer: null,
          buffer: {
            ...buffer,
            text: draft.text,
            unanswered: draft.unanswered ?? [],
            ...(fileChanged ? { baseHash: draft.baseHash, unconfirmed: true } : {}),
            // The computer holds an earlier text of the owner's: it keeps a copy of that one when this replaces it.
            ...(own ? { snapshotNext: true } : {})
          }
        })
        // A draft in the old format moves to this computer's key, in one write: it is not offered a second time.
        const restored = get().buffer!
        if (offer.key) delete draftsNow()[offer.key]
        keep(restored, true)
        schedule(AUTOSAVE_MS)
      },

      discardDraft: () => {
        const { buffer: b, offer } = get()
        set({ offer: null })
        if (!b || !offer) return
        if (offer.key) forgetDraftAt(offer.key)
        else forget(b)
        // A change on the computer while the offer waited was not read (the screen stays as offered): read it now.
        void refetch(b, false)
      },

      resync: async () => {
        const b = get().buffer
        if (!b || get().offer || !mayReach(b.folder, get().computerId)) return
        // Something the computer has not confirmed (unsaved text, a conflict, an undo during a save) is sent, never reloaded over.
        if (mustKeep(b)) {
          if (!b.conflict) await saveNow()
          return
        }
        await refetch(b, false)
      },

      onChange: (change) => {
        const b = get().buffer
        if (!b) return
        const { buffer, action } = onChanged(b, change)
        set({ buffer })
        if (action === 'reload') void refetch(buffer, false)
        // (Also when it is the very file this text was written over: nothing changed then, but it can be saved again.)
        else if (buffer.readOnly && mustKeep(buffer) && change.kind === 'text' && change.folder === buffer.folder && change.path === buffer.path) void saveNow()
      },

      select: (from, to) => set({ pendingSelection: { from, to } }),
      clearSelection: () => set({ pendingSelection: null })
    }
  })
}

/** The scene being written. */
export const useScene = createEditor()
/** The bible entry being edited. */
export const useEntry = createEditor()

/** Sends `novel:changed` events to the open editors. */
export function listenForFileChanges(): void {
  link.on('novel:changed', (change) => {
    useScene.getState().onChange(change)
    useEntry.getState().onChange(change)
  })
}

/** After a connection: both editors send what is unsaved or pick up changes. Resolves once that is settled. */
export async function resyncEditors(): Promise<void> {
  await Promise.all([useScene.getState().resync(), useEntry.getState().resync()])
}

/** Whether one of the two editors has the file open, is opening it or is letting go of it, or it is being deleted. */
export function editorHolds(folder: string, path: string): boolean {
  return heldFiles.has(fileId(folder, path)) || useScene.getState().holds(folder, path) || useEntry.getState().holds(folder, path)
}
