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

/** Where a note typed for Retry is kept. It says what it was for: the computer can forget the job before the phone is on. */
export const retryPrefix = (computerId: string, jobId: string): string => `retry:${computerId}\n${jobId}`
export function retryKey(computerId: string, job: { id: string; folder: string; label: string; request: { sceneId: string | null } }): string {
  return `${retryPrefix(computerId, job.id)}\n${JSON.stringify([job.folder, job.request.sceneId, job.label])}`
}

export interface RetryNote {
  key: string
  computerId: string
  jobId: string
  folder: string
  sceneId: string | null
  label: string
  text: string
}

/** The notes typed for Retry among the drafts. */
export function retryNotes(drafts: Record<string, string>): RetryNote[] {
  return Object.entries(drafts).flatMap(([key, text]) => {
    const m = /^retry:([^\n]*)\n([^\n]*)\n(.+)$/s.exec(key)
    if (!m) return []
    try {
      const [folder, sceneId, label] = JSON.parse(m[3]) as [string, string | null, string]
      return [{ key, computerId: m[1], jobId: m[2], folder, sceneId, label, text }]
    } catch {
      return []
    }
  })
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
