import { toast } from 'sonner'
import { create, type StoreApi, type UseBoundStore } from 'zustand'
import type { NovelChange, NovelTextFile } from '@shared/novel'
import {
  afterSave,
  AUTOSAVE_MS,
  draftKey,
  draftToOffer,
  edit,
  findDraft,
  isDirty,
  keepMine,
  loadBuffer,
  mustKeep,
  onChanged,
  reload,
  RETRY_MS,
  saveFailed,
  saveRequest,
  saving,
  takeDisk,
  withSnapshot,
  type Buffer,
  type Draft,
  type DraftMap
} from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { canRedo, canUndo, emptyHistory, recordStep, recordTyping, redoStep, undoStep, type History } from '../lib/undo'
import { currentComputer } from './link'

// One open text file on the phone (a scene, or a bible entry): the buffer, the autosave, conflicts, the unsaved
// draft kept in Preferences, and what happens when the computer reports that the file changed.

export interface EditorState {
  buffer: Buffer | null
  loading: boolean
  loadError: string
  /** An unsaved draft from before the app was closed, waiting for the owner's choice. The text is read-only until then. */
  offer: { draft: Draft; fileChanged: boolean } | null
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
  keepMine: () => Promise<void>
  useDisk: () => void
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

let draftsCache: DraftMap | null = null
let draftWrite: ReturnType<typeof setTimeout> | null = null

/** For tests: forget the drafts read from Preferences. */
export function resetDraftCache(): void {
  draftsCache = null
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
}

async function drafts(): Promise<DraftMap> {
  draftsCache ??= await loadPref<DraftMap>('drafts', {})
  return draftsCache
}

/** Writes the drafts to Preferences after a pause of 500 ms (typing), or at once (`now`). Never throws. */
function persistDrafts(now = false): void {
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
  if (now) {
    if (draftsCache) void savePref('drafts', draftsCache)
    return
  }
  draftWrite = setTimeout(() => {
    draftWrite = null
    if (draftsCache) void savePref('drafts', draftsCache)
  }, 500)
}

/** Writes the drafts to Preferences now. */
async function flushDrafts(): Promise<void> {
  if (draftWrite) clearTimeout(draftWrite)
  draftWrite = null
  // Only an explicit false is a failure (a stand-in for savePref may answer nothing).
  if (draftsCache && (await savePref('drafts', draftsCache)) === false) throw new Error('the phone’s app storage refused it.')
}

const computerId = (): string => currentComputer()?.id ?? ''

/**
 * Keeps (or forgets) the draft of `b`. Ordinary typing is written to Preferences after a pause; it is written at once
 * when `urgent` (an undo or redo, a replacement taken back out) or when the text differs from a save in flight. Those
 * texts differ from what the computer is about to hold: if the app were killed before a delayed write, Preferences
 * would keep an older draft (or none), the restart would find the computer's text, and nothing would be offered.
 */
async function storeDraft(b: Buffer, urgent = false): Promise<void> {
  const map = await drafts()
  const key = draftKey(b.folder, b.path, computerId())
  // Kept while the phone holds anything the computer has not confirmed (see mustKeep), not only unsaved text.
  if (mustKeep(b)) map[key] = { text: b.text, baseHash: b.baseHash, savedAt: Date.now() }
  else delete map[key]
  persistDrafts(urgent || (b.saving !== null && b.saving !== b.text))
}

/**
 * Whether the phone keeps a draft of `path` (text the computer has not confirmed), for code that writes a file the
 * editor does not have open. Read-only. Reads the drafts in memory, which are ahead of Preferences (written after a
 * pause), so a draft stored a moment ago counts.
 */
export async function hasDraftFor(folder: string, path: string): Promise<boolean> {
  const map = await drafts()
  return draftKey(folder, path, computerId()) in map || draftKey(folder, path) in map
}

/** Forgets the draft of a file that is gone (deleted on the computer). */
export async function discardDraftFor(folder: string, path: string): Promise<void> {
  await forgetDraft(folder, path)
}

async function forgetDraft(folder: string, path: string): Promise<void> {
  const map = await drafts()
  delete map[draftKey(folder, path, computerId())]
  // The old key (before drafts had a computer id) is this computer's too; once handled it is dropped.
  delete map[draftKey(folder, path)]
  persistDrafts()
}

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
      void storeDraft(next, true)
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
      const gen = ++readGen
      const rev0 = revision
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
      void forgetDraft(next.folder, next.path)
    }

    /**
     * Keeps the draft of a saved-or-not buffer. While a replacement is in progress the buffer holds its text, which
     * is not the owner's until it is saved: the draft of the owner's text stays, and the replacement stores the
     * right one when it settles (its rollback stores the old text).
     */
    const keepDraft = (b: Buffer): void => {
      if (!op) void storeDraft(b)
    }

    const runSave = async (): Promise<void> => {
      const b = get().buffer
      const req = b && saveRequest(b)
      if (!b || !req) return
      const c = claim()
      set({ buffer: saving(b) })
      // A draft still waiting for its debounce (typing sent at once by leaving or "Try now") is written before the
      // request goes out, so the text is on the phone until the computer has answered.
      if (draftWrite) persistDrafts(true)
      let next: Buffer
      try {
        const result = await link.invoke('novel:saveFile', req)
        if (!owns(c)) return
        next = afterSave(get().buffer!, req.text, result)
      } catch (e) {
        if (!owns(c)) return
        next = saveFailed(get().buffer!, errorMessage(e))
        set({ buffer: next })
        keepDraft(next)
        schedule(RETRY_MS)
        return
      }
      set({ buffer: next })
      if (next.error) {
        keepDraft(next)
        return
      }
      if (next.needsReload) {
        // The computer changed the file after our write, and nothing is unsaved: take its version.
        set({ buffer: { ...next, needsReload: false } })
        void forgetDraft(next.folder, next.path)
        void refetch(get().buffer!, false)
        return
      }
      if (next.conflict) {
        // The conflict holds the owner's text back until they answer: its draft stays.
        keepDraft(next)
        return
      }
      if (isDirty(next)) {
        // Still unsaved (typed, or undone, while this save was in flight): the draft is kept on the new base.
        keepDraft(next)
        schedule(AUTOSAVE_MS)
      } else void forgetDraft(next.folder, next.path)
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
      inflight = runSave().finally(() => (inflight = null))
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
              await storeDraft(after)
              if (!owns(c)) return true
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
      epoch++
      revision++
      op = null
      clearHistory()
      set({ buffer: null, offer: null, applying: false, loadError: '', pendingSelection: null, loading: false })
      return true
    }

    return {
      buffer: null,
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
        const mine = ++openId
        const released = await release()
        // A newer open, or a drop / leave (nothing or another file wanted now), took over while this waited.
        if (mine !== openId || wanted?.folder !== folder || wanted?.path !== path) return false
        if (!released) {
          // A conflict on the open file needs an answer first; that file stays the current one.
          wanted = previous
          return false
        }
        ++epoch
        const c = claim()
        revision++
        op = null
        clearHistory()
        set({ buffer: null, loading: true, loadError: '', offer: null, applying: false, pendingSelection: null })
        try {
          // A save of a file that was let go without waiting (drop) may still be on its way: read after it is
          // answered, so the read already holds it and a draft that matches the read is really on the computer.
          while (inflight) {
            await inflight
            if (!owns(c)) return false
          }
          const file: NovelTextFile = await link.invoke('novel:readFile', folder, path)
          if (!owns(c)) return false
          const offer = draftToOffer(findDraft(await drafts(), folder, path, computerId()), file)
          if (!owns(c)) return false
          set({ buffer: loadBuffer(folder, file), loading: false, offer })
          if (!offer) void forgetDraft(folder, path)
          return true
        } catch (e) {
          if (!owns(c)) return false
          wanted = null
          set({ loading: false, loadError: errorMessage(e) })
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
        epoch++
        revision++
        // A replacement in progress is no longer this editor's: it must not touch what is opened next.
        op = null
        clearHistory()
        set({ buffer: null, offer: null, leaving: false, applying: false, loadError: '', pendingSelection: null, loading: false })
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
        void storeDraft(next)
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
            void forgetDraft(b.folder, b.path)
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
            const rolled = { ...b, text: previous, snapshotNext: snapshotBefore && b.baseHash === b0.baseHash }
            set({ buffer: rolled })
            // Written at once: after a lost answer the computer may hold the replacement, not this text.
            void storeDraft(rolled, true)
            if (isDirty(rolled) && !rolled.conflict) schedule(RETRY_MS)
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
          if (b.saving !== null || isDirty(b)) return 'Your latest changes could not be saved yet, so nothing was restored.'
          if (b.text.replace(/\r\n/g, '\n') === text.replace(/\r\n/g, '\n')) return null
          const restored = await get().applyText(text)
          if (!owns(c)) return 'The scene was closed while the restored text was being saved.'
          return restored ? null : 'The restored text could not be saved, so the scene is unchanged.'
        } finally {
          if (restoring === c) restoring = null
        }
      },

      useDisk: () => {
        revision++
        clearHistory()
        const next = update(takeDisk)
        if (next) void forgetDraft(next.folder, next.path)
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
        revision++
        clearHistory()
        set({
          offer: null,
          buffer: { ...buffer, text: offer.draft.text, baseHash: offer.fileChanged ? offer.draft.baseHash : buffer.baseHash }
        })
        schedule(AUTOSAVE_MS)
      },

      discardDraft: () => {
        const b = get().buffer
        set({ offer: null })
        if (!b) return
        void forgetDraft(b.folder, b.path)
        // A change on the computer while the offer waited was not read (the screen stays as offered): read it now.
        void refetch(b, false)
      },

      resync: async () => {
        const b = get().buffer
        if (!b || get().offer) return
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

export function resyncEditors(): void {
  void useScene.getState().resync()
  void useEntry.getState().resync()
}
