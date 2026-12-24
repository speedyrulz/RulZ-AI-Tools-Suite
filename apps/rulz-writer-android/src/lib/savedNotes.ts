// Saved instructions: texts the owner keeps and adds to a note with a tap. One list for all projects. With them go
// the drafts: retry notes and instructions being typed. Pure; stores/savedNotes.ts keeps them on the phone.

export interface SavedNote {
  id: string
  text: string
}

export interface SavedStore {
  notes: SavedNote[]
  /** Typed and not saved yet, by where it was typed. */
  drafts: Record<string, string>
}

/** A note with a saved instruction added at its end. What was typed stays as it is. */
export function addToNote(note: string, saved: string): string {
  if (!note.trim()) return saved
  return /\s$/.test(note) ? note + saved : `${note}\n${saved}`
}

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

/** The usable part of a stored value, and whether all of it was. */
export function sanitizeSaved(value: unknown): { value: SavedStore; sound: boolean } {
  if (!isObject(value) || !Array.isArray(value.notes) || !isObject(value.drafts)) return { value: { notes: [], drafts: {} }, sound: false }
  const notes = value.notes.filter((n): n is SavedNote => isObject(n) && typeof n.id === 'string' && typeof n.text === 'string')
  const all = Object.entries(value.drafts)
  const drafts = all.filter((e): e is [string, string] => typeof e[1] === 'string')
  return { value: { notes, drafts: Object.fromEntries(drafts) }, sound: notes.length === value.notes.length && drafts.length === all.length }
}
