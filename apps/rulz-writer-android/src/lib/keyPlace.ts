// A page opened or left with a key keeps the keyboard's place: the button that did it goes with its page, and the focus
// would drop to the page body. A tap asks for nothing, so no ring shows up on a phone used by touch.

let wanted: string | null = null

/** Whether a click came from a key (Enter or Space): a tap or a mouse click counts its presses in `detail`. */
export const byKey = (e: { detail: number }): boolean => e.detail === 0

/** The control marked with `place` on the next page takes the focus, once. Null: nothing is wanted. */
export function keepPlace(place: string | null): void {
  wanted = place
}

/** The ref of a control that can take the place. */
export const placeRef =
  (place: string) =>
  (el: { focus: () => void } | null): void => {
    if (!el || wanted !== place) return
    wanted = null
    // A row can come late, with a list that is still loading: a place taken since then is not left for it.
    const now = document.activeElement
    if (!now || now === document.body) el.focus()
  }
