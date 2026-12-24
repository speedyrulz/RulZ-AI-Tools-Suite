/**
 * "Remember this": the owner's message added on a new line at the end of their notes. Nothing is cut here, even over
 * the limit: the owner trims it. `already`: it is in the list, as a line (or several in a row) or as the whole of it.
 */
export function addToNotes(notes: string, text: string): { text: string; already: boolean } {
  const clean = (s: string): string => s.replace(/\r\n?/g, '\n').trim()
  const add = clean(text)
  const have = clean(notes)
  if (!add) return { text: notes, already: false }
  const lines = (s: string): string => `\n${s.split('\n').map((l) => l.trim()).join('\n')}\n`
  if (lines(have).includes(lines(add))) return { text: notes, already: true }
  return { text: have ? `${have}\n${add}` : add, already: false }
}
