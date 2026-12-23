import type { NovelChange, NovelSaveRequest, NovelSaveResult, NovelTextFile } from '@shared/novel'
import { computerText } from './search'

// The editor's buffer for one file and the rules for saving it: pure functions, so they can be tested.
// The phone saves with the same data safety rules as the desktop: every save carries the hash of the text the
// buffer was loaded from (or last saved as), a changed file comes back as a conflict, and the phone never forces.

export const AUTOSAVE_MS = 1000
/** After a failed save (computer unreachable), try again after this long. */
export const RETRY_MS = 5000
/** How many texts sent without a clear answer are remembered (see Buffer.unanswered). */
export const KEEP_UNANSWERED = 3

/** The request never left the phone (NotSentError in remote.ts): the computer did nothing with it. */
export const isNotSent = (e: unknown): boolean => (e as { notSent?: boolean } | null)?.notSent === true
/** The computer answered, with a refusal (RemoteError in remote.ts). */
export const isRefused = (e: unknown): boolean => (e as { refused?: boolean } | null)?.refused === true
/** Too large for one message (TooLargeError in remote.ts): the same text is refused every time. */
export const isTooLarge = (e: unknown): boolean => (e as { tooLarge?: boolean } | null)?.tooLarge === true

export interface SaveConflict {
  /** '' when the file is gone from the computer (its `diskText` is empty then, and is nobody's text). */
  diskHash: string
  diskText: string
}

export interface Buffer {
  folder: string
  path: string
  text: string
  /** Hash of the disk text this buffer is based on. */
  baseHash: string
  /** The text that was last loaded or saved (what the disk holds, as far as the phone knows). */
  savedText: string
  /** The file is not valid UTF-8 or the project is blocked: shown, never saved. */
  readOnly: boolean
  conflict: SaveConflict | null
  /** The file changed or was removed on the computer while there are unsaved edits. */
  changedOnDisk: 'none' | 'changed' | 'deleted'
  /** A save is in flight with this text; null when none is. */
  saving: string | null
  /** The last save failed with this message (a refusal or no connection). */
  error: string | null
  /** The newest hash a change event reported while a save was in flight (null: none). */
  pendingChangeHash: string | null
  /** The computer changed the file after our save and there is nothing unsaved: load it again. */
  needsReload: boolean
  /** The next save asks the computer to snapshot the text it replaces (Keep mine, Accept). */
  snapshotNext: boolean
  /**
   * A save got no answer (lost connection, timeout): the computer may or may not hold what was sent, so `savedText`
   * is not known to be on disk. The buffer counts as unsaved (even when its text equals `savedText`) until the
   * computer answers a save: ok, or a conflict (then the owner chooses). A refusal does not clear it.
   */
  unconfirmed: boolean
  /** Unsaved because the last save never left the phone (no connection): it is sent when the computer is there again. */
  waiting: boolean
  /**
   * The last texts sent without a clear answer (the connection was lost, or the computer answered "error", which can
   * come after writing): the computer may hold any of them. Disk text that is one of them is the owner's own save and
   * not somebody else's change.
   */
  unanswered: string[]
}

export function loadBuffer(folder: string, file: NovelTextFile): Buffer {
  return {
    folder,
    path: file.path,
    text: file.text,
    baseHash: file.hash,
    savedText: file.text,
    readOnly: file.readOnly,
    conflict: null,
    changedOnDisk: 'none',
    saving: null,
    error: null,
    pendingChangeHash: null,
    needsReload: false,
    snapshotNext: false,
    unconfirmed: false,
    waiting: false,
    unanswered: []
  }
}

/** A buffer that goes on from a draft without asking: its text is unconfirmed until the computer answers a save. */
export function continueDraft(folder: string, file: NovelTextFile, draft: Draft): Buffer {
  return {
    ...loadBuffer(folder, file),
    text: draft.text,
    baseHash: draft.baseHash,
    unconfirmed: true,
    waiting: true,
    unanswered: draft.unanswered ?? []
  }
}

/** The same text once the computer has saved it (it keeps LF line ends). */
export const sameText = (a: string, b: string): boolean => a === b || computerText(a) === computerText(b)

/** The file on the computer holds a text this phone sent without hearing back. A missing file (no hash) never does. */
export function isOwnSave(unanswered: string[] | undefined, hash: string, text: string): boolean {
  return hash !== '' && !!unanswered?.some((t) => sameText(t, text))
}

/** The list of unanswered texts with one more, the newest last. */
export function withUnanswered(list: string[] | undefined, text: string): string[] {
  return [...(list ?? []).filter((t) => t !== text), text].slice(-KEEP_UNANSWERED)
}

/** The conflict waiting for an answer is about a file that is gone from the computer. */
export function isGone(b: Pick<Buffer, 'conflict'> | null): boolean {
  return b?.conflict?.diskHash === ''
}

/** A story bible entry: only those can be made again from the phone (a removed scene is refused by the computer). */
export const isEntryPath = (path: string): boolean => path.toLowerCase().startsWith('bible/')

/** Unsaved: the text differs from the saved text, or the last save got no answer (see `unconfirmed`). */
export function isDirty(b: Buffer): boolean {
  return b.text !== b.savedText || b.unconfirmed
}

/**
 * The phone holds something the computer has not confirmed: unsaved text, a conflict waiting for the owner's answer,
 * or a text on screen that differs from the save in flight (an undo while the typed text is being saved). Such a
 * buffer keeps its draft and is never replaced by an automatic reload.
 */
export function mustKeep(b: Buffer): boolean {
  return isDirty(b) || b.conflict !== null || (b.saving !== null && b.saving !== b.text)
}

/** Whether a file that is being closed is still just as it was opened, with the hash `opened`: nothing about it can have changed. */
export function untouched(b: Buffer | null, path: string, opened: string | null): boolean {
  if (!b || opened === null || b.path !== path || b.baseHash !== opened) return false
  return !isDirty(b) && b.saving === null && !b.conflict && !b.error && !b.waiting && b.changedOnDisk === 'none' && !b.needsReload && b.pendingChangeHash === null
}

export function edit(b: Buffer, text: string): Buffer {
  if (b.readOnly) return b
  const next = { ...b, text }
  // Typed back to what the computer holds: nothing waits any more.
  return b.waiting && !isDirty(next) ? { ...next, waiting: false } : next
}

/** The save to send now, or null when there is nothing to do (clean, saving, in conflict, read-only). */
export function saveRequest(b: Buffer): NovelSaveRequest | null {
  if (b.readOnly || b.conflict || b.saving !== null || !isDirty(b)) return null
  return { folder: b.folder, path: b.path, text: b.text, baseHash: b.baseHash, ...(b.snapshotNext ? { snapshot: true } : {}) }
}

/** The next save snapshots the disk text it replaces. */
export function withSnapshot(b: Buffer): Buffer {
  return { ...b, snapshotNext: true }
}

/** Marks the save as sent. */
export function saving(b: Buffer): Buffer {
  return { ...b, saving: b.text, error: null, waiting: false }
}

/** The save never left the phone: the text waits, without an error. `unanswered`: the list from before that save. */
export function notSent(b: Buffer, unanswered: string[]): Buffer {
  return { ...b, saving: null, waiting: isDirty(b), unanswered }
}

/**
 * What the computer answered. `sent` is the text of the request; `before` the unanswered texts from before it (an
 * answer that tells nothing about the disk leaves those as they were).
 */
export function afterSave(b: Buffer, sent: string, result: NovelSaveResult, before: string[] = b.unanswered): Buffer {
  const base = { ...b, saving: null }
  if (result.ok) {
    // A snapshot asked for after this request was sent (an accept or restore while it was in flight) belongs to the
    // next save, which carries the new text: keep it.
    const snapshotNext = b.snapshotNext && b.text !== sent
    const saved = { ...base, pendingChangeHash: null, baseHash: result.hash, savedText: sent, error: null, changedOnDisk: 'none' as const, needsReload: false, snapshotNext, unconfirmed: false, waiting: false, unanswered: [] }
    // A change event during the save with another hash means the computer changed the file after our write.
    if (b.pendingChangeHash !== null && b.pendingChangeHash !== result.hash) {
      return isDirty(saved) ? { ...saved, changedOnDisk: 'changed' } : { ...saved, needsReload: true }
    }
    return saved
  }
  // The disk already holds what was sent (an earlier save landed but its answer was lost): that is a saved text.
  // (A file that is gone reads as empty text: that is not a text that was sent, even when the owner emptied the file.)
  if (result.reason === 'conflict' && result.diskHash !== '' && sameText(result.diskText, sent)) return afterSave(b, sent, { ok: true, hash: result.diskHash })
  if (result.reason === 'conflict') {
    // An answer: what the disk holds is known now (the conflict sheet shows it), so an earlier lost save no longer matters.
    const conflicted = { ...base, conflict: { diskHash: result.diskHash, diskText: result.diskText }, error: null, unconfirmed: false, unanswered: [] }
    // An earlier save of the owner's landed and its answer was lost: their newer text goes on from there, like "Keep
    // mine" (text and hash of the disk together), and the next save keeps a copy of the earlier one.
    if (!isOwnSave(before, result.diskHash, result.diskText)) return conflicted
    const moved = { ...keepMine(conflicted), pendingChangeHash: null }
    const changedAgain = b.pendingChangeHash !== null && b.pendingChangeHash !== result.diskHash
    return changedAgain && !isDirty(moved) ? { ...moved, needsReload: true } : moved
  }
  // Undone during the save, to the text the computer held before: it may not hold that any more. A file that can't be
  // saved is another one than was read (that one could be), and an error can come after the file was written.
  const unconfirmed = b.unconfirmed || b.text !== sent
  if (result.reason === 'readOnly') return { ...base, unconfirmed, unanswered: before, readOnly: true, error: 'This file can’t be saved from here (it isn’t plain UTF-8 text).' }
  if (result.reason === 'blocked') return { ...base, unanswered: before, error: 'The project is read-only on the computer because project.json or outline.json couldn’t be read.' }
  return { ...base, unconfirmed, error: result.reason === 'error' && result.error ? result.error : 'The computer couldn’t save the file.' }
}

/** A failed request (no connection, timeout): the text stays unsaved, and the computer may or may not have written
 *  it, so the buffer stays unsaved even if its text is (or is later undone to) the saved text. */
export function saveFailed(b: Buffer, message: string): Buffer {
  return { ...b, saving: null, error: message, unconfirmed: true }
}

export type ChangeAction = 'ignore' | 'reload' | 'banner'

/**
 * A `novel:changed` event for this folder. Our own saves come back with the hash we just saved (ignored). A
 * different hash reloads a clean buffer and warns about a dirty one.
 */
export function onChanged(b: Buffer, change: NovelChange): { buffer: Buffer; action: ChangeAction } {
  if (change.kind === 'state' || change.folder !== b.folder) return { buffer: b, action: 'ignore' }
  if (change.path !== b.path) return { buffer: b, action: 'ignore' }
  if (change.kind === 'deleted') {
    return { buffer: { ...b, changedOnDisk: 'deleted' }, action: 'banner' }
  }
  // (The text this buffer is based on is there again: a removed file was restored.)
  if (change.hash === b.baseHash) return { buffer: b.changedOnDisk === 'deleted' ? { ...b, changedOnDisk: 'none' } : b, action: 'ignore' }
  // A save of ours is in flight: remember the newest hash; the save's answer decides whether it is a change.
  if (b.saving !== null) return { buffer: { ...b, pendingChangeHash: change.hash }, action: 'ignore' }
  // Unsaved text or a conflict waiting for an answer is never replaced: the banner shows instead.
  if (!mustKeep(b)) return { buffer: b, action: 'reload' }
  return { buffer: { ...b, changedOnDisk: 'changed' }, action: 'banner' }
}

/** "Keep mine" after a conflict: the buffer is now based on the disk version (so even text undone back to the old
 *  saved text is written), and the save snapshots the disk text it replaces. It is a normal save on the new base;
 *  it still conflicts if the disk moves again. A file that is gone has no text: it counts as unsaved whatever the
 *  owner's text is, so an empty one is made again too. */
export function keepMine(b: Buffer): Buffer {
  if (!b.conflict) return b
  return { ...b, baseHash: b.conflict.diskHash, savedText: b.conflict.diskText, conflict: null, changedOnDisk: 'none', snapshotNext: true, unconfirmed: isGone(b) }
}

/** "Use the computer's version": the buffer becomes the disk text. */
export function takeDisk(b: Buffer): Buffer {
  if (!b.conflict) return b
  return { ...b, text: b.conflict.diskText, savedText: b.conflict.diskText, baseHash: b.conflict.diskHash, conflict: null, changedOnDisk: 'none', error: null, snapshotNext: false, unconfirmed: false, waiting: false }
}

/** The buffer replaced by a fresh read of the file (after a change on the computer, or "load it again"). */
export function reload(b: Buffer, file: NovelTextFile): Buffer {
  return { ...loadBuffer(b.folder, file) }
}

// ---------------------------------------------------------------------------------------------
// The unsaved draft kept on the phone (Capacitor Preferences) and offered back after a restart
// ---------------------------------------------------------------------------------------------

export interface Draft {
  text: string
  baseHash: string
  savedAt: number
  /** See Buffer.unanswered. */
  unanswered?: string[]
  /** Why the owner has to look at it: it is not sent by itself. Looked at again at every connection. */
  needs?: DraftNeeds
  /** The titles as they were when the text was written, for the list of waiting texts. */
  project?: string
  name?: string
  /** The project's id: another project in the same folder later is not the one this was written in. */
  projectId?: string
  /** It has a place of its own, because a newer text of the file (or of another project's file there) took its place. */
  earlier?: boolean
}

export interface DraftNeeds {
  /** The file changed on the computer, is gone there, its project could not be opened, or the computer refused it. */
  why: 'changed' | 'gone' | 'project' | 'refused'
  message: string
  /** The folder holds another project now: opening the file would not bring this text back. */
  otherProject?: boolean
}

/** A draft written in one project is nothing to another one that is in its folder now. (Older drafts have no id.) */
export const isForeign = (d: Pick<Draft, 'projectId'>, projectId: string | undefined): boolean => d.projectId !== undefined && projectId !== undefined && d.projectId !== projectId
export const OTHER_PROJECT: DraftNeeds = {
  why: 'project',
  message: 'There is another project in its folder on your computer now, so this text was not sent. Copy what you need from it.',
  otherProject: true
}

export type DraftMap = Record<string, Draft>

/** The drafts in a stored value. Entries that are none are left out; the value is not sound then, or when it is no map. */
export function storedDrafts(raw: unknown): { value: DraftMap; sound: boolean } {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { value: {}, sound: false }
  const all = Object.entries(raw as Record<string, Partial<Draft> | null>)
  const good = all.filter(([, d]) => typeof d?.text === 'string' && typeof d.baseHash === 'string')
  return good.length === all.length ? { value: raw as DraftMap, sound: true } : { value: Object.fromEntries(good) as DraftMap, sound: false }
}

/** The key of a draft. With a computer id, two paired computers never share a slot; without it, the old key. */
export function draftKey(folder: string, path: string, computerId?: string): string {
  return computerId ? `${computerId}\n${folder}\n${path}` : `${folder}\n${path}`
}

/** What a draft's key says. `computerId` is '' for the old format; `earlier`: see Draft.earlier. */
export function parseDraftKey(key: string): { computerId: string; folder: string; path: string; earlier: boolean } | null {
  const parts = key.split('\n')
  if (parts.length === 2) return { computerId: '', folder: parts[0], path: parts[1], earlier: false }
  if (parts.length === 3 || parts.length === 4) return { computerId: parts[0], folder: parts[1], path: parts[2], earlier: parts.length === 4 }
  return null
}

/** The draft for a file: the current computer's slot, else the old format (made before drafts had a computer id). */
export function findDraft(map: DraftMap, folder: string, path: string, computerId: string): Draft | undefined {
  return map[draftKey(folder, path, computerId)] ?? map[draftKey(folder, path)]
}

/**
 * Offer the draft back when it differs from what is on the computer now. The file counts as unchanged when it holds an
 * earlier text of the owner's whose save got no answer.
 */
export function draftToOffer(draft: Draft | undefined, file: NovelTextFile): { draft: Draft; fileChanged: boolean } | null {
  if (!draft || file.readOnly) return null
  if (file.hash !== '' && sameText(draft.text, file.text)) return null
  return { draft, fileChanged: draft.baseHash !== file.hash && !isOwnSave(draft.unanswered, file.hash, file.text) }
}
