// Looks: the Create page's whole setup (recipe, variant, models, shown values, LoRAs) saved under a name, plus text that
// is put before and after whatever prompt is on the page. Pure code with no node imports.
import type { JobSettings } from './types'

export const LOOK_NAME_MAX = 60
export const LOOK_TEXT_MAX = 4000
export const MAX_LOOKS = 200

export interface Look {
  id: string
  name: string
  createdAt: number
  updatedAt: number
  /** The values WITHOUT seed and prompt. */
  settings: JobSettings
  /** Put before the page's prompt, and after it. '' = nothing. */
  before: string
  after: string
}

export type LookInput = Omit<Look, 'id' | 'createdAt' | 'updatedAt'> & { id?: string }

/** One plain sentence when the name cannot be used, else null (the name is checked after trimming). */
export function lookNameProblem(name: string): string | null {
  const n = name.trim()
  if (n === '') return 'Give the look a name.'
  if (Array.from(n).length > LOOK_NAME_MAX) return `A look name is at most ${LOOK_NAME_MAX} characters.`
  return null
}

const ENDS_WITH_MARK = /[,.;:!?\r\n]$/
const STARTS_WITH_MARK = /^[,.;:!?\r\n]/

/** What goes between two pieces of the prompt: nothing when a line break or a mark already separates them. */
function between(left: string, right: string): string {
  if (/[\r\n]$/.test(left) || /^[\r\n]/.test(right)) return ''
  if (STARTS_WITH_MARK.test(right)) return ''
  if (ENDS_WITH_MARK.test(left)) return ' '
  return ', '
}

/** The text before, the prompt and the text after, each trimmed of spaces and tabs and joined with ', ' (a space or nothing where a , . ; : ! ?
 *  or a line break already is). With nothing to add the prompt comes back exactly as it is: same bytes, no trim. */
export function joinPrompt(before: string, prompt: string, after: string): string {
  if (before.trim() === '' && after.trim() === '') return prompt
  // spaces and tabs are trimmed; a line break at the edge stays, so "ends with a line break" can apply
  const pieces = [before, prompt, after].map((t) => t.replace(/^[ \t]+|[ \t]+$/g, '')).filter((t) => t.trim() !== '')
  let out = ''
  for (const piece of pieces) out = out === '' ? piece : out + between(out, piece) + piece
  return out
}
