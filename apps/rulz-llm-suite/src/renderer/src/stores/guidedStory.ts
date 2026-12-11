// Guided writing S4, desktop: the story-wide parts that are not a scene's: the book (Story finished, Export the book) and the four
// story settings. Every call runs in main (the guided:* channels); a screen writes no file.
//
// The rules that hold here:
//   - every request carries what the screen showed: the book request carries the preview's scene ids and hashes (`shown`) and the
//     story rev the author and language fields were read at;
//   - a result is dropped when the project changed, or (the book) when Story finished is no longer open; only the story a book
//     result `saved` is still taken, so the next settings save is not stale;
//   - typed text stays: the author and language fields keep what was typed through a stale answer.
import { toast } from 'sonner'
import { create } from 'zustand'
import type { GuidedBookFormat, GuidedBookPreview, GuidedBookResult, GuidedBookTextResult, GuidedSetup, GuidedStory } from '@shared/guided'
import { errorMessage, invoke } from '../lib/api'
import { bookRequestOf, fieldsOf, type BookFields } from '../lib/guidedBookView'
import { once } from '../lib/once'
import { useGuided } from './guided'
import { useNovel } from './novel'

export interface BookNotice {
  tone: 'warn' | 'danger'
  text: string
}

export interface BookWritten {
  /** The folder the files were written to (the one the author chose). */
  folder: string
  files: string[]
  warnings: string[]
}

interface GuidedStoryState {
  folder: string | null
  /** Story finished is showing: a book result that arrives after it was left is dropped. */
  open: boolean
  preview: GuidedBookPreview | null
  loading: boolean
  loadError: string | null
  /** The dialog's author and language, as typed; null until the dialog was opened. */
  fields: BookFields | null
  /** The values the fields were loaded with: a story change on another screen replaces them only when the author typed nothing. */
  base: { author: string; language: string } | null
  /** The story settings as another screen saved them, offered next to the typed ones ("Use these"). */
  theirs: { author: string; language: string } | null
  exporting: boolean
  copying: boolean
  notice: BookNotice | null
  written: BookWritten | null
  settingsSaving: boolean
  settingsMessage: string | null

  init: () => Promise<void>
  enter: (folder: string | null) => void
  setOpen: (open: boolean) => void
  loadPreview: () => Promise<void>
  /** The dialog opened: the fields start from the story settings, unless the author already typed some. */
  startDialog: () => void
  setFields: (patch: Partial<Pick<BookFields, 'author' | 'language'>>) => void
  /** The story changed (this window or another): untouched fields follow it; typed ones stay, the saved ones are offered. */
  followStory: (story: GuidedStory | null) => void
  useTheirs: () => void
  exportBook: (opts: { formats: GuidedBookFormat[]; changed: 'approved' | 'file'; to: string }) => Promise<void>
  copyMarkdown: (changed: 'approved' | 'file') => Promise<void>
  clearWritten: () => void
  /** Throws the typed author and language away (the dialog starts again from the story's). */
  discardFields: () => void
  saveSetting: (patch: Partial<GuidedSetup>) => Promise<void>
}

let epoch = 0
/** Bumped when Story finished is opened or left, and on a project switch: a book result from an earlier visit is dropped. */
let visit = 0
/** Bumped per preview read (and when a result brings a fresh preview): only the newest read may set the preview. */
let previewSeq = 0

type FieldDraft = { fields: BookFields; base: { author: string; language: string } }
/** Typed author and language per project, kept until saved with exactly those values or discarded (like the other guided drafts). */
const fieldDrafts = new Map<string, FieldDraft>()
const draftKey = (folder: string): string => folder.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
const isDirty = (d: FieldDraft): boolean => d.fields.author.trim() !== d.base.author || d.fields.language !== d.base.language

export const useGuidedStory = create<GuidedStoryState>((set, get) => {
  /**
   * The story a book result saved (new rev) is the guided store's story, so a settings save made next is not stale. The
   * base is what was SENT: what was typed while the call was out stays unsaved.
   */
  const applySaved = (saved: GuidedStory | null, e0: number, sent: BookFields): void => {
    if (!saved || e0 !== epoch) return
    const cur = useGuided.getState().story
    if (!cur || saved.rev >= cur.rev) useGuided.setState({ story: saved })
    const f = get().fields
    if (f) set({ fields: { ...f, rev: saved.rev }, base: { author: sent.author.trim(), language: sent.language } })
  }

  /** A result of exportBook or bookText that did not write: the sentence, the fresh preview, the story seen. */
  const failure = (res: Extract<GuidedBookResult | GuidedBookTextResult, { ok: false }>, e0: number): void => {
    if (res.reason === 'stale' || res.reason === 'notReady') {
      // The preview the answer carries replaces the one shown; an older read still out must not overwrite it.
      previewSeq++
      set({ preview: res.preview, loading: false, notice: { tone: 'warn', text: res.message } })
    } else if (res.reason === 'settings') {
      if (res.story && e0 === epoch) {
        // The author and language were saved by another screen first: what was typed is kept, theirs is offered.
        const theirs = fieldsOf(res.story)
        const f = get().fields
        set({ theirs: { author: theirs.author, language: theirs.language }, ...(f ? { fields: { ...f, rev: res.story.rev } } : {}), notice: { tone: 'warn', text: res.message } })
        useGuided.setState({ story: res.story })
      } else set({ notice: { tone: 'danger', text: res.message } })
    } else if (res.reason === 'tooLong') {
      set({ notice: { tone: 'danger', text: res.message } })
    } else {
      set({ notice: { tone: 'danger', text: 'error' in res ? res.error : 'The book could not be made.' } })
    }
  }

  return {
    folder: null,
    open: false,
    preview: null,
    loading: false,
    loadError: null,
    fields: null,
    base: null,
    theirs: null,
    exporting: false,
    copying: false,
    notice: null,
    written: null,
    settingsSaving: false,
    settingsMessage: null,

    init: once(async () => {
      useNovel.subscribe((s) => {
        if ((s.folder ?? null) !== get().folder) get().enter(s.folder ?? null)
      })
      get().enter(useNovel.getState().folder ?? null)
    }),

    enter: (folder) => {
      // Typed fields are kept per project while they differ from what was saved; a project switch and back finds them again.
      const prev = get().folder
      const f = get().fields
      const b = get().base
      if (prev && f && b) {
        const d = { fields: f, base: b }
        if (isDirty(d)) fieldDrafts.set(draftKey(prev), d)
        else fieldDrafts.delete(draftKey(prev))
      }
      const back = folder ? fieldDrafts.get(draftKey(folder)) : undefined
      epoch++
      visit++
      previewSeq++
      set({ folder, open: false, preview: null, loading: false, loadError: null, fields: back?.fields ?? null, base: back?.base ?? null, theirs: null, exporting: false, copying: false, notice: null, written: null, settingsSaving: false, settingsMessage: null })
    },

    setOpen: (open) => {
      if (get().open === open) return
      visit++
      set({ open })
      // Leaving Story finished drops what a result left behind (the written files and a notice); typed fields stay for the next opening.
      if (!open) set({ notice: null, written: null })
    },

    loadPreview: async () => {
      const folder = get().folder
      if (!folder) return
      const e0 = epoch
      const seq = ++previewSeq
      set({ loading: true, loadError: null })
      try {
        const preview = await invoke('guided:book', folder)
        if (e0 === epoch && seq === previewSeq) set({ preview, loading: false })
      } catch (e) {
        if (e0 === epoch && seq === previewSeq) set({ loading: false, loadError: errorMessage(e) })
      }
    },

    discardFields: () => {
      const folder = get().folder
      if (folder) fieldDrafts.delete(draftKey(folder))
      set({ fields: null, base: null, theirs: null })
    },

    startDialog: () => {
      const story = useGuided.getState().story
      if (!story || get().fields) return
      const f = fieldsOf(story)
      set({ fields: f, base: { author: f.author, language: f.language }, theirs: null, notice: null, written: null })
    },

    setFields: (patch) => {
      const f = get().fields
      if (f) set({ fields: { ...f, ...patch } })
    },

    followStory: (story) => {
      const f = get().fields
      const base = get().base
      if (!story || !f || !base || story.rev === f.rev) return
      const now = fieldsOf(story)
      const untouched = f.author.trim() === base.author && f.language === base.language
      if (untouched) set({ fields: now, base: { author: now.author, language: now.language }, theirs: null })
      else set({ fields: { ...f, rev: story.rev }, theirs: now.author === f.author.trim() && now.language === f.language ? null : { author: now.author, language: now.language } })
    },

    useTheirs: () => {
      const t = get().theirs
      const f = get().fields
      if (t && f) set({ fields: { ...f, author: t.author, language: t.language }, base: t, theirs: null })
    },

    exportBook: async ({ formats, changed, to }) => {
      const { folder, preview, fields } = get()
      if (!folder || !preview || !fields || get().exporting) return
      const e0 = epoch
      const v0 = visit
      const sent = fields
      set({ exporting: true, notice: null, written: null })
      let res: GuidedBookResult
      try {
        res = await invoke('guided:exportBook', { ...bookRequestOf(folder, preview, sent, changed), formats, to: { kind: 'folder', path: to } })
      } catch (e) {
        if (e0 === epoch) set({ exporting: false, ...(v0 === visit ? { notice: { tone: 'danger' as const, text: errorMessage(e) } } : {}) })
        return
      }
      if (e0 !== epoch) return
      set({ exporting: false })
      applySaved(res.saved, e0, sent)
      // The book result of a visit that was left (or a new one began) is dropped; the saved story above is still taken.
      if (v0 !== visit || !get().open) return
      if (res.ok) set({ written: { folder: to, files: res.files, warnings: res.warnings } })
      else failure(res, e0)
    },

    copyMarkdown: async (changed) => {
      const { folder, preview, fields } = get()
      if (!folder || !preview || !fields || get().copying) return
      const e0 = epoch
      const v0 = visit
      const sent = fields
      set({ copying: true, notice: null })
      let res: GuidedBookTextResult
      try {
        res = await invoke('guided:bookText', { ...bookRequestOf(folder, preview, sent, changed), format: 'markdown' })
      } catch (e) {
        if (e0 === epoch) set({ copying: false, ...(v0 === visit ? { notice: { tone: 'danger' as const, text: errorMessage(e) } } : {}) })
        return
      }
      if (e0 !== epoch) return
      set({ copying: false })
      applySaved(res.saved, e0, sent)
      if (v0 !== visit || !get().open) return
      if (!res.ok) return failure(res, e0)
      try {
        await navigator.clipboard.writeText(res.text)
        toast.message('Copied the book as Markdown.')
        for (const w of res.warnings) toast.warning(w)
      } catch {
        set({ notice: { tone: 'danger', text: 'Could not copy. Export it to a file instead.' } })
      }
    },

    clearWritten: () => set({ written: null }),

    saveSetting: async (patch) => {
      const folder = get().folder
      const story = useGuided.getState().story
      if (!folder || !story || get().settingsSaving) return
      const e0 = epoch
      set({ settingsSaving: true, settingsMessage: null })
      try {
        // The rev the screen showed: another screen's change makes this stale and the story is read again.
        const next = await invoke('guided:setSetup', folder, story.rev, patch)
        if (e0 === epoch) useGuided.setState({ story: next })
      } catch (e) {
        if (e0 === epoch) {
          set({ settingsMessage: errorMessage(e) })
          void useGuided.getState().refresh()
        }
      } finally {
        if (e0 === epoch) set({ settingsSaving: false })
      }
    }
  }
})
