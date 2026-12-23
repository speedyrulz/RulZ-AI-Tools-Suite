// How much of a long conversation, and of a long thought, is on the page at once.

/** Messages shown when a project opens. */
const SHOWN_AT_FIRST = 60
/** Earlier messages added at a time while scrolling up. */
export const EARLIER_STEP = 10
/** They are added when this close to the top, in pixels: before the owner gets there. */
export const EARLIER_MARGIN = 1500
/** Sent on `window` to put the whole conversation on the page, before a jump to an earlier message. */
export const SHOW_ALL_EVENT = 'rulz:show-all'

export const hiddenAtFirst = (count: number): number => Math.max(0, count - SHOWN_AT_FIRST)

const PIECE_CHARS = 3000

/**
 * Splits thoughts at line breaks into pieces of about 3,000 characters, each shown as a block of its own (so the line
 * break at a cut is left out). Text added at the end never changes an earlier piece. A piece never ends with a line
 * break: a block hides its last empty line, and a blank line would be lost.
 */
export function thoughtPieces(text: string): string[] {
  const out: string[] = []
  let from = 0
  for (;;) {
    let at = text.indexOf('\n', from + PIECE_CHARS)
    while (at > 0 && text[at - 1] === '\n') at = text.indexOf('\n', at + 1)
    if (at < 0) break
    out.push(text.slice(from, at))
    from = at + 1
  }
  out.push(text.slice(from))
  return out
}
