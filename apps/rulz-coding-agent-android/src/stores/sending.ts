import { create } from 'zustand'

interface SendingState {
  /** The project a message, note or queued request is on its way for; null when none is. */
  project: string | null
  /** It has files with it: the computer may load the model first, which can take minutes. */
  files: boolean
  begin: (project: string, files: boolean) => boolean
  end: () => void
}

/**
 * One message at a time, so a double tap never starts a task twice. In a store: the message box is taken off the page
 * when another tab is shown, and the wait goes on.
 */
export const useSending = create<SendingState>((set, get) => ({
  project: null,
  files: false,
  begin: (project, files) => {
    if (get().project !== null) return false
    set({ project, files })
    return true
  },
  end: () => set({ project: null, files: false })
}))
