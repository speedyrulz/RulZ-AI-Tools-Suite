/** The keys of the detail view, as plain logic so they can be tested without a window. */
export type DetailKey = { do: 'step'; delta: 1 | -1 } | { do: 'rate'; rating: number } | { do: 'mark' } | { do: 'delete' }

export const DETAIL_KEYS_HINT = 'Keys: Left and Right to move, 1 to 5 to rate, 0 to clear, M to mark, Delete to recycle'

/** Where a key means something of its own: typing, a player, the compare divider, a picture being scrolled. Not the stars:
 *  they are plain buttons, and after a click on one the keys must go on working. */
const OWN_KEYS = 'input, textarea, select, video, [contenteditable]:not([contenteditable="false"]), [role="slider"], [data-own-keys]'

export interface KeyPress {
  key: string
  ctrlKey: boolean
  altKey: boolean
  metaKey: boolean
  shiftKey: boolean
  repeat: boolean
  defaultPrevented: boolean
  target: unknown
}

/** What this key press asks for; null when it is not one of the view's keys or belongs to what has the focus.
 *  Enter and Space are never taken, so buttons keep working. */
export function detailKey(e: KeyPress): DetailKey | null {
  if (e.ctrlKey || e.altKey || e.metaKey || e.defaultPrevented) return null
  const target = e.target as { closest?: (selector: string) => unknown } | null
  if (target?.closest?.(OWN_KEYS)) return null
  if (e.key === 'ArrowLeft') return { do: 'step', delta: -1 }
  if (e.key === 'ArrowRight') return { do: 'step', delta: 1 }
  if (/^[0-5]$/.test(e.key)) return { do: 'rate', rating: Number(e.key) }
  // A held key must not flicker the mark, and above all not delete picture after picture.
  if (e.repeat) return null
  if (e.key === 'm' || e.key === 'M') return { do: 'mark' }
  if (e.key === 'Delete' && !e.shiftKey) return { do: 'delete' }
  return null
}

/** What of the Gallery's store the keys use. */
export interface DetailKeyState {
  detailId: string | null
  detail: { id: string } | null
  confirmDelete: string | null
  step: (delta: number) => unknown
  setRating: (id: string, rating: number) => unknown
  toggleSelected: (id: string) => void
  requestDelete: (id: string) => unknown
}

/** Does what the key press asks for. `windows` is how many dialogs are open: with another one on top it has the keys. */
export function handleDetailKey(e: KeyPress & { preventDefault: () => void }, s: DetailKeyState, windows: number): void {
  const key = detailKey(e)
  if (!key || !s.detailId || s.confirmDelete || windows > 1) return
  e.preventDefault()
  if (key.do === 'step') return void s.step(key.delta)
  // The picture on screen can still be the one before, while the open one is being read: nothing may happen to either.
  if (s.detail?.id !== s.detailId) return
  if (key.do === 'rate') void s.setRating(s.detailId, key.rating)
  else if (key.do === 'mark') s.toggleSelected(s.detailId)
  else void s.requestDelete(s.detailId)
}
