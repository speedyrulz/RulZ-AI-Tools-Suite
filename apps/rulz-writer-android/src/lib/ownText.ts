/**
 * The same text in memory of its own. A piece cut from a long text (slice, split) keeps that whole text in memory for
 * as long as the piece is kept. Joined and cut again, it only keeps the short text of the two.
 */
export const ownText = (piece: string): string => ` ${piece}`.slice(1)
