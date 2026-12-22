// Guided writing: the seven wizard templates and the rules that turn a Markdown body into a form and back.
// Design: docs/guided-writing-design.md, section 5. Pure and phone-safe: imports only types from ./guided and
// ./novel (the phone copies this file), never frontMatter.ts or types.ts.
import type { BibleKind } from './novel'
import type { GuidedExtraBlock, GuidedTemplateId, GuidedValues } from './guided'
import { isGuidedTemplateId } from './guided'

export type GuidedFieldSize = 'line' | 'paragraph'

export interface GuidedField {
  /** Stable id used in values and in AI replies. */
  id: string
  label: string
  /** The `##` heading text written to the file (not for the summary). */
  heading: string
  /** Other headings read as this field (case-insensitive). */
  aliases: string[]
  size: GuidedFieldSize
  hint: string
}

/** Where a form field that is not a Markdown section is stored. */
export type GuidedStoredIn = 'project.title' | 'project.povTense' | 'guided.length' | 'guided.planning' | 'body.ending'

/** A field of the overview or style form that lives outside the Markdown sections. */
export interface GuidedExtraField {
  id: 'title' | 'endingChoice' | 'length' | 'planning' | 'povTense'
  label: string
  storedIn: GuidedStoredIn
}

export interface GuidedTemplate {
  id: GuidedTemplateId
  label: string
  /** Front-matter kind of the entry file; null for style.md. */
  kind: BibleKind | null
  /** Starts with the summary field (id "summary"), then the `##` fields in file order. */
  fields: GuidedField[]
  extraFields: GuidedExtraField[]
}

export const SUMMARY_FIELD_ID = 'summary'

function summary(hint: string): GuidedField {
  return { id: SUMMARY_FIELD_ID, label: 'Summary', heading: '', aliases: [], size: 'paragraph', hint }
}

function field(
  id: string,
  label: string,
  size: GuidedFieldSize,
  hint: string,
  aliases: string[] = [],
  heading: string = label
): GuidedField {
  return { id, label, heading, aliases, size, hint }
}

export const GUIDED_TEMPLATES: Record<GuidedTemplateId, GuidedTemplate> = {
  overview: {
    id: 'overview',
    label: 'Story overview',
    kind: 'lore',
    fields: [
      summary('The story in a few lines.'),
      field('premise', 'Premise', 'paragraph', 'What the story is about: who wants what, and what stands in the way.'),
      field('genre', 'Genre', 'line', 'For example mystery, fantasy, romance.'),
      field('audience', 'Audience and content level', 'line', 'Who it is for and how mature it is.', ['Audience', 'Content level']),
      field('tone', 'Tone', 'line', 'For example dark and tense, warm and funny.'),
      field('themes', 'Themes', 'paragraph', 'The ideas the story keeps coming back to.', ['Theme']),
      field('ending', 'Ending', 'paragraph', 'How the story ends, if you know.')
    ],
    extraFields: [
      { id: 'title', label: 'Title', storedIn: 'project.title' },
      { id: 'endingChoice', label: 'How it ends', storedIn: 'body.ending' },
      { id: 'length', label: 'Story length', storedIn: 'guided.length' },
      { id: 'planning', label: 'Planning style', storedIn: 'guided.planning' },
      { id: 'povTense', label: 'Point of view and tense', storedIn: 'project.povTense' }
    ]
  },
  style: {
    id: 'style',
    label: 'Writing style',
    kind: null,
    fields: [
      summary('How the story should read, in a few lines.'),
      field('pov', 'Point of view and tense', 'line', 'For example close third person, past tense.', [
        'POV and tense',
        'Point of view',
        'POV',
        'Tense'
      ]),
      field('tone', 'Tone', 'line', 'The feeling of the prose.'),
      field('prose', 'Prose', 'paragraph', 'Sentence length, imagery, how plain or rich it is.'),
      field('dialogue', 'Dialogue', 'paragraph', 'How people talk: tags, slang, how much of the page it fills.'),
      field('pacing', 'Pacing', 'paragraph', 'How fast scenes move; how much is summary and how much is detail.'),
      field('contentLevel', 'Content level', 'line', 'What may be shown and how openly.', ['Content']),
      field('avoid', 'Avoid', 'paragraph', 'Words, habits and clichés the writing should stay away from.')
    ],
    extraFields: [{ id: 'povTense', label: 'Point of view and tense', storedIn: 'project.povTense' }]
  },
  character: {
    id: 'character',
    label: 'Character',
    kind: 'character',
    fields: [
      summary('Who they are, in a few lines.'),
      field('role', 'Role', 'line', 'For example hero, rival, mentor.'),
      field('look', 'Look', 'paragraph', 'Face, build, clothes, anything people notice.', ['Appearance']),
      field('personality', 'Personality', 'paragraph', 'How they act, what they are like to be around.'),
      field('background', 'Background', 'paragraph', 'Where they come from and what shaped them.', ['History', 'Backstory']),
      field('wantsFears', 'Wants and fears', 'paragraph', 'What they want, what they are afraid of.', ['Wants', 'Fears', 'Goals']),
      field('arc', 'Arc', 'paragraph', 'How they change over the story.'),
      field('relationships', 'Relationships', 'paragraph', 'Who matters to them and how.'),
      field('voice', 'Voice', 'paragraph', 'How they speak: words, rhythm, habits.')
    ],
    extraFields: []
  },
  place: {
    id: 'place',
    label: 'Place',
    kind: 'place',
    fields: [
      summary('What the place is, in a few lines.'),
      field('type', 'Type', 'line', 'For example harbour town, castle, spaceship.'),
      field('look', 'Look and senses', 'paragraph', 'What it looks, sounds, smells and feels like.', ['Look', 'Senses', 'Appearance']),
      field('mood', 'Mood', 'paragraph', 'The feeling of the place.', ['Atmosphere']),
      field('history', 'History', 'paragraph', 'How it came to be and what happened here.'),
      field('people', 'Who is found here', 'paragraph', 'The people and creatures who live or work here.', ['Who is here', 'People']),
      field('rules', 'Rules of the place', 'paragraph', 'Laws, customs or magic that only hold here.', ['Rules'])
    ],
    extraFields: []
  },
  world: {
    id: 'world',
    label: 'World and rules',
    kind: 'lore',
    fields: [
      summary('The idea in a few lines.'),
      field('rules', 'Rules', 'paragraph', 'How this part of the world works, and its limits.'),
      field('history', 'History', 'paragraph', 'Where it comes from.'),
      field('notes', 'Notes', 'paragraph', 'Anything else the story needs to remember.')
    ],
    extraFields: []
  },
  group: {
    id: 'group',
    label: 'Group',
    kind: 'other',
    fields: [
      summary('Who they are, in a few lines.'),
      field('aim', 'Aim', 'paragraph', 'What the group wants.', ['Aims', 'Goal']),
      field('members', 'Members', 'paragraph', 'Who belongs to it and who leads.'),
      field('enemies', 'Enemies', 'paragraph', 'Who works against them.'),
      field('notes', 'Notes', 'paragraph', 'Anything else the story needs to remember.')
    ],
    extraFields: []
  },
  item: {
    id: 'item',
    label: 'Important item',
    kind: 'other',
    fields: [
      summary('What it is, in a few lines.'),
      field('look', 'Look', 'paragraph', 'What it looks and feels like.', ['Appearance']),
      field('powers', 'Powers', 'paragraph', 'What it can do, and what it costs.', ['Power']),
      field('owner', 'Owner', 'line', 'Who has it now.'),
      field('history', 'History', 'paragraph', 'Where it came from and where it has been.')
    ],
    extraFields: []
  }
}

export function templateOf(id: GuidedTemplateId): GuidedTemplate {
  return GUIDED_TEMPLATES[id]
}

/** Field of a template by id, or undefined. */
export function fieldOf(template: GuidedTemplateId, fieldId: string): GuidedField | undefined {
  return GUIDED_TEMPLATES[template].fields.find((f) => f.id === fieldId)
}

export function emptyValues(template: GuidedTemplateId): GuidedValues {
  const out: GuidedValues = {}
  for (const f of GUIDED_TEMPLATES[template].fields) out[f.id] = ''
  return out
}

// ---------------------------------------------------------------------------------------------
// The overview's "How it ends" choice: the first line of the Ending section
// ---------------------------------------------------------------------------------------------

export type GuidedEndingChoice = 'known' | 'suggest' | 'later'

export const ENDING_CHOICE_LINES: Record<GuidedEndingChoice, string> = {
  known: 'How it ends: I know the ending.',
  suggest: 'How it ends: let the AI suggest one.',
  later: 'How it ends: decide later.'
}

/** Splits an Ending value into its choice line (null when the first line is not one of the three) and the text. */
export function splitEnding(value: string): { choice: GuidedEndingChoice | null; text: string } {
  const v = value.replace(/\r\n/g, '\n')
  const nl = v.indexOf('\n')
  const first = (nl < 0 ? v : v.slice(0, nl)).trim()
  for (const choice of Object.keys(ENDING_CHOICE_LINES) as GuidedEndingChoice[]) {
    if (first === ENDING_CHOICE_LINES[choice]) return { choice, text: nl < 0 ? '' : v.slice(nl + 1).replace(/^\n+/, '') }
  }
  return { choice: null, text: v }
}

export function joinEnding(choice: GuidedEndingChoice | null, text: string): string {
  const t = text.trim()
  if (!choice) return t
  return t ? `${ENDING_CHOICE_LINES[choice]}\n${t}` : ENDING_CHOICE_LINES[choice]
}

// ---------------------------------------------------------------------------------------------
// Front-matter keys (read only; writing is in guidedDocs.ts)
// ---------------------------------------------------------------------------------------------

/**
 * The value of a top-level front-matter key of an entry file (key matched ignoring case), unquoted and without a
 * trailing comment; null when there is no front matter or no such key. Never throws.
 */
export function readFrontMatterKey(fileText: string, key: string): string | null {
  const lines = fileText.replace(/^\uFEFF/, '').split(/\r?\n/)
  if (!/^---[ \t]*$/.test(lines[0] ?? '')) return null
  const wanted = key.toLowerCase()
  const close = lines.findIndex((l, i) => i > 0 && /^---[ \t]*$/.test(l))
  // Not closed: the parser reads the whole file as body, so there is no front matter.
  if (close < 0) return null
  for (let i = 1; i < close; i++) {
    const m = /^([A-Za-z_][\w-]*)[ \t]*:(.*)$/.exec(lines[i])
    if (m && m[1].toLowerCase() === wanted) return unquote(m[2])
  }
  return null
}

function unquote(raw: string): string {
  const s = raw.trim()
  if (s.startsWith('"')) {
    const end = s.lastIndexOf('"')
    if (end > 0) {
      const inner = s.slice(0, end + 1)
      try {
        return JSON.parse(inner) as string
      } catch {
        return s.slice(1, end)
      }
    }
  }
  if (s.startsWith("'")) {
    const end = s.lastIndexOf("'")
    if (end > 0) return s.slice(1, end).replace(/''/g, "'")
  }
  return s.replace(/(^|\s)#.*$/, '').trim()
}

/** The wizard an entry file names with its `template:` key; null when missing or unknown. */
export function templateOfFileText(fileText: string): GuidedTemplateId | null {
  const v = readFrontMatterKey(fileText, 'template')
  return v !== null && isGuidedTemplateId(v.toLowerCase()) ? (v.toLowerCase() as GuidedTemplateId) : null
}

/** The wizard an entry without a `template:` key is listed under (kind character or place); null for lore and other. */
export function templateOfKind(kind: BibleKind): GuidedTemplateId | null {
  return kind === 'character' ? 'character' : kind === 'place' ? 'place' : null
}

// ---------------------------------------------------------------------------------------------
// Body ↔ form
// ---------------------------------------------------------------------------------------------

function normalizeHeading(text: string): string {
  return text.trim().replace(/\s+/g, ' ').toLowerCase()
}

/** A field value as the form holds it: LF, no blank lines at the start, no whitespace at the end. */
export function cleanValue(text: string): string {
  return text.replace(/\r\n/g, '\n').replace(/^(?:[ \t]*\n)+/, '').trimEnd()
}

function eolOf(text: string): '\n' | '\r\n' {
  const nl = text.indexOf('\n')
  return nl > 0 && text[nl - 1] === '\r' ? '\r\n' : '\n'
}

interface Section {
  /** The whole section as in the file: heading line, its line break and the content up to the next heading. */
  raw: string
  /** The heading line without its line break. */
  headLine: string
  /** The line break after the heading line ('' when the heading is the last line of the file). */
  headBreak: string
  /** Everything after the heading line's break. */
  content: string
  heading: string
}

function splitBody(body: string): { intro: string; sections: Section[] } {
  const re = /^## [^\r\n]*/gm
  const starts: { index: number; line: string }[] = []
  for (let m = re.exec(body); m; m = re.exec(body)) starts.push({ index: m.index, line: m[0] })
  if (starts.length === 0) return { intro: body, sections: [] }
  const sections: Section[] = starts.map((s, i) => {
    const end = i + 1 < starts.length ? starts[i + 1].index : body.length
    const raw = body.slice(s.index, end)
    const after = raw.slice(s.line.length)
    const br = /^\r?\n/.exec(after)?.[0] ?? ''
    return { raw, headLine: s.line, headBreak: br, content: after.slice(br.length), heading: s.line.slice(3).trim() }
  })
  return { intro: body.slice(0, starts[0].index), sections }
}

function headingMap(template: GuidedTemplateId): Map<string, string> {
  const map = new Map<string, string>()
  for (const f of GUIDED_TEMPLATES[template].fields) {
    if (f.id === SUMMARY_FIELD_ID) continue
    for (const h of [f.heading, ...f.aliases]) {
      const key = normalizeHeading(h)
      if (!map.has(key)) map.set(key, f.id)
    }
  }
  return map
}

/**
 * Splits a body at `##` headings: the text before the first heading is the Summary; the first section whose heading
 * matches a field (case-insensitive, aliases too) is that field; a second section with the same heading and every
 * section that matches no field is returned in `extra`, in file order. Values are LF text without outer blank space.
 */
export function bodyToForm(body: string, template: GuidedTemplateId): { values: GuidedValues; extra: GuidedExtraBlock[] } {
  const values = emptyValues(template)
  const extra: GuidedExtraBlock[] = []
  const { intro, sections } = splitBody(body)
  values[SUMMARY_FIELD_ID] = cleanValue(intro)
  const byHeading = headingMap(template)
  const seen = new Set<string>()
  for (const s of sections) {
    const id = byHeading.get(normalizeHeading(s.heading))
    if (id !== undefined && !seen.has(id)) {
      seen.add(id)
      values[id] = cleanValue(s.content)
    } else extra.push({ heading: s.heading, text: cleanValue(s.content) })
  }
  return { values, extra }
}

interface Part {
  raw: string
  /** Template field id of a matched section; null for the intro and for extra sections. */
  fieldId: string | null
  section: Section | null
  removed: boolean
}

function withBreaks(value: string, eol: string): string {
  return eol === '\n' ? value : value.replace(/\n/g, eol)
}

/** The blank line(s) to put in front of text appended after `prev`, so the new heading starts a paragraph. */
function gapAfter(prev: string, eol: string): string {
  if (prev === '') return ''
  if (!/\n$/.test(prev)) return eol + eol
  if (/\n[ \t]*\r?\n$/.test(prev)) return ''
  return eol
}

/**
 * Applies the form's changes to a body. Only fields whose value differs from `before` are touched:
 *  - an existing section keeps its heading line, its blank lines around the text and everything else;
 *  - a missing section is added after the nearest earlier template section (before the nearest later one when
 *    none is earlier, at the end when the file has none) with the heading from the template;
 *  - a value changed to empty removes its section (the Summary then becomes empty text before the first heading);
 *    its heading stays when a later section reads as the same field, which would otherwise become the field.
 * Text of unchanged fields and of extra sections is copied byte for byte and the body's line endings are kept.
 * A changed value with a line that starts with "## " is refused: it would split the section on the next read.
 */
export function formToBody(
  body: string,
  template: GuidedTemplateId,
  before: GuidedValues,
  values: GuidedValues
): { body: string } | { refused: string } {
  const fields = GUIDED_TEMPLATES[template].fields
  const changed = fields.filter((f) => values[f.id] !== undefined && cleanValue(values[f.id]) !== cleanValue(before[f.id] ?? ''))
  for (const f of changed) {
    if (/^## /m.test(cleanValue(values[f.id]))) {
      return { refused: `${f.label} has a line that starts with "## ". Remove the ## or write ### instead.` }
    }
  }
  if (changed.length === 0) return { body }

  const eol = eolOf(body)
  const { intro, sections } = splitBody(body)
  const byHeading = headingMap(template)
  const seen = new Set<string>()
  const parts: Part[] = [{ raw: intro, fieldId: null, section: null, removed: false }]
  for (const s of sections) {
    const id = byHeading.get(normalizeHeading(s.heading))
    const fieldId = id !== undefined && !seen.has(id) ? id : null
    if (fieldId) seen.add(fieldId)
    parts.push({ raw: s.raw, fieldId, section: s, removed: false })
  }
  const alive = (): Part[] => parts.filter((p) => !p.removed)

  for (const f of changed) {
    const value = cleanValue(values[f.id])
    if (f.id === SUMMARY_FIELD_ID) {
      const p = parts[0]
      if (value === '') {
        p.raw = ''
        continue
      }
      const { lead, text, tail } = frame(p.raw)
      const hasSections = alive().length > 1
      p.raw = text === '' ? withBreaks(value, eol) + (hasSections ? eol + eol : eol) : lead + withBreaks(value, eol) + tail
      continue
    }
    const existing = parts.find((p) => p.fieldId === f.id && !p.removed)
    if (existing && existing.section) {
      const s = existing.section
      if (value === '') {
        const twin = parts.some((p) => p !== existing && p.section !== null && byHeading.get(normalizeHeading(p.section.heading)) === f.id)
        if (twin) existing.raw = s.headLine + (s.headBreak || eol) + eol
        else existing.removed = true
        continue
      }
      const { lead, text, tail } = frame(s.content)
      const isLast = alive()[alive().length - 1] === existing
      const gap = text === '' ? (isLast ? eol : eol + eol) : tail
      existing.raw = s.headLine + (s.headBreak || eol) + (text === '' ? '' : lead) + withBreaks(value, eol) + gap
      continue
    }
    if (value === '') continue
    // A new section: after the nearest earlier template section, else before the nearest later one, else at the end.
    const order = fields.findIndex((x) => x.id === f.id)
    let at = parts.length
    let after = -1
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i]
      if (p.removed || !p.fieldId) continue
      if (fields.findIndex((x) => x.id === p.fieldId) < order) after = i
    }
    if (after >= 0) at = after + 1
    else {
      const later = parts.findIndex((p) => !p.removed && p.fieldId && fields.findIndex((x) => x.id === p.fieldId) > order)
      if (later >= 0) at = later
    }
    let prev = ''
    for (let i = at - 1; i >= 0; i--) {
      if (!parts[i].removed) {
        prev = parts[i].raw
        break
      }
    }
    const hasLater = parts.slice(at).some((p) => !p.removed)
    const raw = gapAfter(prev, eol) + `## ${f.heading}` + eol + withBreaks(value, eol) + eol + (hasLater ? eol : '')
    parts.splice(at, 0, { raw, fieldId: f.id, section: null, removed: false })
  }
  return { body: parts.map((p) => (p.removed ? '' : p.raw)).join('') }
}

/** Splits text into its leading blank lines, the text itself and its trailing white space. */
function frame(text: string): { lead: string; text: string; tail: string } {
  const lead = /^(?:[ \t]*\r?\n)*/.exec(text)?.[0] ?? ''
  const rest = text.slice(lead.length)
  const trimmed = rest.trimEnd()
  return { lead: trimmed === '' ? '' : lead, text: trimmed, tail: rest.slice(trimmed.length) }
}
