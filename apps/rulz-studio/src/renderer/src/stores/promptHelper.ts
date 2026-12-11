import { create } from 'zustand'

/** True while a prompt helper request runs: the prompt boxes are read-only then, so a late answer cannot overwrite
 *  what the user typed. */
export const usePromptHelperBusy = create<{ busy: boolean; setBusy: (busy: boolean) => void }>()((set) => ({
  busy: false,
  setBusy: (busy) => set({ busy })
}))
