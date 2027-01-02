// Where the keyboard goes when the helper opens and closes.
import type { Store } from '../store'

export const focusHelper = (): void => document.querySelector<HTMLElement>('.vu-helper [data-helper-focus]')?.focus()

/** Closed, the keyboard goes back to the button that opens it, never into nothing. */
export function closeHelper(store: Store): void {
  document.querySelector<HTMLElement>('[data-helper-button]')?.focus()
  store.showHelper(false)
}

/** Ctrl+K: opens it, goes into it from elsewhere, and closes it from inside. */
export function helperKey(store: Store): void {
  if (!store.getState().helperOpen) store.showHelper(true)
  else if (document.activeElement?.closest('.vu-helper')) closeHelper(store)
  else focusHelper()
}
