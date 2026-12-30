import { create } from 'zustand'
import { loadPref, savePref } from '../lib/native'
import { addQuickPrompt, deleteQuickPrompt, editQuickPrompt, restoreQuickPrompt, sanitizeQuickPrompts, type QuickPrompt, type QuickPromptResult } from '../lib/quickPrompts'

// One list for every project and computer, kept on the phone.

const PREF = 'quickPrompts'

interface QuickPromptsStore {
  loaded: boolean
  items: QuickPrompt[]
  load: () => Promise<void>
  /** Returns the reason when it was turned down. */
  add: (text: string) => string | null
  edit: (id: string, text: string) => string | null
  remove: (id: string) => void
  /** Undoes a removal. Returns the reason when it was turned down. */
  restore: (prompt: QuickPrompt, index: number) => string | null
}

export const useQuickPrompts = create<QuickPromptsStore>((set, get) => {
  const apply = (result: QuickPromptResult): string | null => {
    if (!result.ok) return result.reason
    set({ items: result.list })
    void savePref(PREF, result.list)
    return null
  }
  return {
    loaded: false,
    items: [],
    load: async () => {
      if (get().loaded) return
      set({ loaded: true })
      const saved = sanitizeQuickPrompts(await loadPref<unknown>(PREF, []))
      // Something added while loading goes in front of what was saved; neither is lost.
      const early = get().items
      if (!early.length) {
        set({ items: saved })
        return
      }
      const items = sanitizeQuickPrompts([...early, ...saved])
      set({ items })
      void savePref(PREF, items)
    },
    add: (text) => apply(addQuickPrompt(get().items, text, crypto.randomUUID())),
    edit: (id, text) => apply(editQuickPrompt(get().items, id, text)),
    remove: (id) => {
      const items = deleteQuickPrompt(get().items, id)
      set({ items })
      void savePref(PREF, items)
    },
    restore: (prompt, index) => apply(restoreQuickPrompt(get().items, prompt, index))
  }
})
