// Release notes for the Updates list: what is kept of a release's text, and which releases an update brings.

/** One release's line in the Updates list: its version ("v4.71.0") and the first line of its notes, plain text. */
export interface ReleaseNote {
  version: string
  line: string
}

/** What is kept of each release's notes: the first lines, so a list of 500 releases stays small. */
export const NOTES_KEEP_LINES = 5
export const NOTES_KEEP_CHARS = 400
/** At most this many releases are listed; the rest are counted. */
export const NOTES_LISTED = 5
/** A line is cut here when it is stored; the window cuts it shorter to fit one line. */
const LINE_CHARS = 240

const HEADING = /^#{1,6}(\s|$)/

/**
 * The first lines of a release's text, as GitHub gave it (Markdown kept): at most 5 non-empty lines that are not
 * headings (so a "## Changes" heading does not use one up), up to 2 headings among them, and 400 characters.
 */
export function trimNotes(body: unknown): string {
  if (typeof body !== 'string') return ''
  const kept: string[] = []
  let text = 0
  let headings = 0
  for (const raw of body.split(/\r?\n/)) {
    const l = raw.trim()
    if (!l) continue
    if (HEADING.test(l)) {
      if (headings >= 2) continue
      headings++
    } else {
      if (text >= NOTES_KEEP_LINES) break
      text++
    }
    kept.push(l)
  }
  return kept.join('\n').slice(0, NOTES_KEEP_CHARS)
}

/** One line of Markdown as plain text: no heading, list or quote marks, no bold, italics or code marks, links as their text, no images. */
export function stripMarkdown(line: string): string {
  let s = line
  // Images go, with their alt text; a link to an image inside a link text goes with them.
  s = s.replace(/!\[[^\]]*\]\([^)]*\)/g, '').replace(/!\[[^\]]*\]\[[^\]]*\]/g, '')
  // Links keep their text; a bare <https://…> keeps the address.
  s = s.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/\[([^\]]*)\]\[[^\]]*\]/g, '$1')
  s = s.replace(/<(https?:\/\/[^>\s]+)>/g, '$1').replace(/<\/?[a-zA-Z][^>]*>/g, '')
  // Marks in front of the text: quote, heading, list item, task box.
  for (let i = 0; i < 4; i++) {
    const before = s
    s = s
      .replace(/^\s*>+\s?/, '')
      .replace(/^\s*#{1,6}(\s+|$)/, '')
      .replace(/^\s*([-*+]|\d+[.)])\s+/, '')
      .replace(/^\s*\[[ xX]\]\s+/, '')
    if (s === before) break
  }
  s = s.replace(/`+([^`]*)`+/g, '$1').replace(/(\*\*|__)(.+?)\1/g, '$2').replace(/~~(.+?)~~/g, '$1')
  // Single * or _ around words (snake_case and 2*3 stay).
  s = s.replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=$|[\s).,;:!?])/g, '$1$2').replace(/(^|[\s(])_([^_\s][^_]*?)_(?=$|[\s).,;:!?])/g, '$1$2')
  return s.replace(/\s+/g, ' ').trim()
}

/**
 * The first line of stored notes that says something, as plain text; '' when none does. Headings are passed over (an
 * app's releases all start with "## Changes"); one is used only when the notes have nothing else.
 */
export function firstNoteLine(notes: unknown): string {
  if (typeof notes !== 'string') return ''
  let heading = ''
  for (const raw of notes.split(/\r?\n/)) {
    const line = stripMarkdown(raw)
    // A rule (---), a code fence or an image on its own leaves nothing to read.
    if (!/[\p{L}\p{N}]/u.test(line)) continue
    if (!HEADING.test(raw.trim())) return line.slice(0, LINE_CHARS)
    heading ||= line.slice(0, LINE_CHARS)
  }
  return heading
}

/** A dotted version ("v4.71.0"); a git commit ("9abc123…", 7 to 40 hex digits) is not one even when it starts with a digit. */
function readable(version: string): boolean {
  const v = version.trim()
  return /^v?\d+(\.\d+)+/.test(v) && !/^[0-9a-f]{7,40}$/i.test(v)
}

export interface FoundRelease {
  tag: string
  /** The stored notes (trimNotes). */
  notes?: string
}

/**
 * The releases an update brings, newest first: those of `prefix` after the installed version and up to the newest, at
 * most five, each with the first line of its notes. `more` counts the ones left out. Only the releases given are
 * considered: when the installed version's own release is older than all of them, they are all listed (as many as were
 * found). When the installed version is unknown, only the newest is listed. When no release has a line of notes there
 * are no notes, and the versions are left to the caller.
 */
export function pickReleaseNotes(
  found: readonly FoundRelease[],
  prefix: string,
  installed: string | null,
  newestTag: string,
  compare: (a: string, b: string) => number
): { notes: ReleaseNote[]; more: number } {
  const version = (tag: string): string => (tag.startsWith(prefix) ? `v${tag.slice(prefix.length)}` : tag)
  const newest = version(newestTag)
  const seen = new Set<string>()
  const between = found
    .filter((r) => {
      if (seen.has(r.tag) || !r.tag.startsWith(prefix)) return false
      seen.add(r.tag)
      const v = version(r.tag)
      if (!readable(v) || compare(v, newest) > 0) return false
      return installed && readable(installed) ? compare(v, installed) > 0 : r.tag === newestTag
    })
    .sort((a, b) => compare(version(b.tag), version(a.tag)))
  const all = between.map((r) => ({ version: version(r.tag), line: firstNoteLine(r.notes) }))
  // No block when none of the releases between has a line, not only none of the five listed.
  if (!all.some((n) => n.line)) return { notes: [], more: 0 }
  return { notes: all.slice(0, NOTES_LISTED), more: Math.max(0, all.length - NOTES_LISTED) }
}

/**
 * For an app found by its tags (no release list read): how many of `tags` lie after the installed version and up to the
 * newest, minus the newest one that is listed. 0 when the installed version is unknown.
 */
export function moreFromTags(
  tags: readonly string[],
  prefix: string,
  installed: string | null,
  newestTag: string,
  compare: (a: string, b: string) => number
): number {
  if (!installed || !readable(installed)) return 0
  const version = (tag: string): string => `v${tag.slice(prefix.length)}`
  const newest = version(newestTag)
  const n = new Set(
    tags.filter((t) => t.startsWith(prefix) && readable(version(t)) && compare(version(t), newest) <= 0 && compare(version(t), installed) > 0)
  ).size
  return Math.max(0, n - 1)
}

/** The notes the cached answer holds, only when they were picked for the version that is installed now. */
export function notesForInstalled<T extends object>(info: T, installed: string | null): T {
  const i = info as { notes?: unknown; notesFor?: unknown }
  if (!i.notes || i.notesFor === (installed ?? '')) return info
  const { notes: _n, moreNotes: _m, notesFor: _f, ...rest } = info as Record<string, unknown>
  return rest as unknown as T
}

/** A saved `notesFor`: a short string, else undefined. */
export function cleanNotesFor(value: unknown): string | undefined {
  return typeof value === 'string' && value.length <= 200 ? value : undefined
}

/** Notes read from a saved or hand-edited file: only well-formed lines are kept, at most five. undefined when none. */
export function cleanNotes(value: unknown): ReleaseNote[] | undefined {
  if (!Array.isArray(value)) return undefined
  const out: ReleaseNote[] = []
  for (const n of value) {
    if (n && typeof n === 'object' && typeof (n as ReleaseNote).version === 'string' && typeof (n as ReleaseNote).line === 'string') {
      out.push({ version: (n as ReleaseNote).version.slice(0, 60), line: (n as ReleaseNote).line.slice(0, LINE_CHARS) })
    }
    if (out.length >= NOTES_LISTED) break
  }
  return out.length ? out : undefined
}

/** A saved count of releases left out: a whole number from 1 up, else undefined. */
export function cleanMore(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 && value < 100000 ? value : undefined
}
