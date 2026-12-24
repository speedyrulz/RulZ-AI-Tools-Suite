// How many dialogs are open. What plays on the page below them stops meanwhile.
import { create } from 'zustand'

export const useDialogs = create<{ open: number }>(() => ({ open: 0 }))

/** A dialog is on screen, until the returned function is called. */
export function dialogOpened(): () => void {
  useDialogs.setState((s) => ({ open: s.open + 1 }))
  return () => useDialogs.setState((s) => ({ open: s.open - 1 }))
}
