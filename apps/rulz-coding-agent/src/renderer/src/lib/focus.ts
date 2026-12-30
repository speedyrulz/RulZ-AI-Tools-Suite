/** Runs `then` once the page has been drawn again, if the control that had the focus is gone or can't be pressed any more.
 *  An answer can take a while: by then the owner may be typing somewhere else, and that must not lose the focus. */
export function whenFocusIsLost(then: () => void): void {
  setTimeout(() => {
    const at = document.activeElement
    if (!at || at === document.body || (at as HTMLButtonElement).disabled) then()
  }, 0)
}
