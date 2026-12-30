// Keys that belong to a whole page.

/** True while a dialog is open on the page: the user is in the middle of something. */
export function dialogOpen(): boolean {
  return typeof document !== 'undefined' && document.querySelector('[role="dialog"], [role="alertdialog"]') !== null
}

/** True when the control that had the focus is gone or switched off, so the keyboard would start at the top of the window. */
export function focusLost(): boolean {
  const at = typeof document === 'undefined' ? null : document.activeElement
  return !at || at === document.body || at.matches(':disabled')
}

/** Runs `start` on Ctrl+Enter anywhere on the page, also inside the prompt box, but not while a dialog is open: its text
 *  boxes are not the page's. Returns the function that stops listening. */
export function onCtrlEnter(start: () => void): () => void {
  const onKey = (e: KeyboardEvent): void => {
    if (!e.ctrlKey || e.key !== 'Enter' || e.repeat || dialogOpen()) return
    e.preventDefault()
    start()
  }
  window.addEventListener('keydown', onKey)
  return () => window.removeEventListener('keydown', onKey)
}
