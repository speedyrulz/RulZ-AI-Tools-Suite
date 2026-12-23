// Text cut in the middle of an emoji holds half a character. JSON.stringify writes that as an escape such as \ud83d, and
// llama.cpp's JSON reader then refuses the whole request.

/** The text with every half character replaced by "\ufffd". */
export const wellFormed = (text: string): string => (text as string & { toWellFormed(): string }).toWellFormed()

/** For JSON.stringify and JSON.parse: every text in the value made well-formed. */
export const wellFormedValue = (_key: string, value: unknown): unknown => (typeof value === 'string' ? wellFormed(value) : value)
