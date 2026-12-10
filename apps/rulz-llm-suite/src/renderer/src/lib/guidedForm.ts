// Guided writing, desktop: the form a wizard edits, and the rules that turn it into a `guided:saveDoc` request and
// back. Pure (no IPC, no React), so the store and the tests share it. Design: docs/guided-writing-design.md,
// sections 5 and 8.
import { parseEntry } from '@shared/frontMatter'
import {
  type GuidedAssistRequest,
  type GuidedChecklistItem,
  type GuidedExtraBlock,
  type GuidedLength,
  type GuidedPlanning,
  type GuidedSaveDocRequest,
  type GuidedSaveTarget,
  type GuidedSetup,
  type GuidedTemplateId,
  type GuidedValues
} from '@shared/guided'
import {
  GUIDED_TEMPLATES,
  SUMMARY_FIELD_ID,
  bodyToForm,
  cleanValue,
  emptyValues,
  joinEnding,
  splitEnding,
  templateOf,
  type GuidedEndingChoice
} from '@shared/guidedTemplates'

/** What a wizard shows: the template's fields plus the values that live outside the Markdown sections. */
export interface GuidedForm {
  /** The entry's name (not used by the overview and the style). */
  name: string
  /** Field id → text. In the overview, `ending` holds the text only; the choice is `endingChoice`. */
  values: GuidedValues
  endingChoice: GuidedEndingChoice | null
  /** Overview: project.json `title`. */
  title: string
  /** Overview: project.json `povTense`. */
  povTense: string
  /** Overview: guided.json. */
  length: GuidedLength
  planning: GuidedPlanning
}

export interface ProjectBits {
  title: string
  povTense: string
}

/** A template whose entries have a name of their own. */
export const needsName = (template: GuidedTemplateId): boolean => template !== 'overview' && template !== 'style'

export const WIZARD_LABELS: Record<GuidedTemplateId, string> = {
  overview: 'Story overview',
  style: 'Writing style',
  character: 'Character',
  place: 'Place',
  world: 'World entry',
  group: 'Group',
  item: 'Important item'
}

/** Lists in the checklist: the plural the user sees, and the word on the Add button. */
export const ADD_LABELS: Partial<Record<GuidedTemplateId, string>> = {
  character: 'Add a character',
  place: 'Add a place',
  world: 'Add a world entry',
  group: 'Add a group',
  item: 'Add an item'
}

export const SUGGEST_TEMPLATES: GuidedTemplateId[] = ['character', 'place', 'group', 'item']

/** Which wizards offer which AI help (the main process refuses the rest). */
export const canSuggest = (template: GuidedTemplateId): boolean => SUGGEST_TEMPLATES.includes(template)
export const isStyle = (template: GuidedTemplateId): boolean => template === 'style'

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------

/** Splits an overview's Ending value into the form's choice and text; other templates are returned as they are. */
function intoForm(template: GuidedTemplateId, values: GuidedValues): { values: GuidedValues; endingChoice: GuidedEndingChoice | null } {
  if (template !== 'overview') return { values, endingChoice: null }
  const { choice, text } = splitEnding(values.ending ?? '')
  return { values: { ...values, ending: text }, endingChoice: choice }
}

/**
 * The form of a file. `fileText` is the entry file (front matter and body) for an entry, the whole file for the style,
 * and null for a new entry. A file that cannot be read as a form keeps its text in the Summary, never lost.
 */
export function formFromFile(args: {
  template: GuidedTemplateId
  id: string
  fileText: string | null
  project: ProjectBits
  setup: GuidedSetup
}): { form: GuidedForm; extra: GuidedExtraBlock[] } {
  const { template, id, fileText, project, setup } = args
  let name = ''
  let body = ''
  if (fileText !== null) {
    if (template === 'style') body = fileText.replace(/^﻿/, '')
    else {
      const entry = parseEntry(id, fileText)
      name = entry.name
      body = entry.body
    }
  }
  const parsed = fileText === null ? { values: emptyValues(template), extra: [] as GuidedExtraBlock[] } : bodyToForm(body, template)
  const { values, endingChoice } = intoForm(template, parsed.values)
  return {
    form: { name, values, endingChoice, title: project.title, povTense: project.povTense, length: setup.length, planning: setup.planning },
    extra: parsed.extra
  }
}

export function cloneForm(f: GuidedForm): GuidedForm {
  return { ...f, values: { ...f.values } }
}

// ---------------------------------------------------------------------------------------------
// Reading the form
// ---------------------------------------------------------------------------------------------

/** The values as the file's sections hold them (the overview's Ending gets its choice line back). */
export function composeValues(template: GuidedTemplateId, form: GuidedForm): GuidedValues {
  const out: GuidedValues = { ...form.values }
  for (const f of GUIDED_TEMPLATES[template].fields) out[f.id] = out[f.id] ?? ''
  if (template === 'overview') out.ending = joinEnding(form.endingChoice, form.values.ending ?? '')
  return out
}

const same = (a: string | undefined, b: string | undefined): boolean => cleanValue(a ?? '') === cleanValue(b ?? '')

/** Fields whose text differs between two forms (the text the file would hold). */
export function changedFields(template: GuidedTemplateId, now: GuidedForm, saved: GuidedForm): string[] {
  const a = composeValues(template, now)
  const b = composeValues(template, saved)
  return GUIDED_TEMPLATES[template].fields.filter((f) => !same(a[f.id], b[f.id])).map((f) => f.id)
}

/** The parts of a form that are not Markdown sections and differ from what was saved. */
export function changedExtras(template: GuidedTemplateId, now: GuidedForm, saved: GuidedForm): ('title' | 'povTense' | 'length' | 'planning')[] {
  const out: ('title' | 'povTense' | 'length' | 'planning')[] = []
  if (template === 'overview') {
    if (now.title.trim() !== saved.title.trim()) out.push('title')
    if (now.povTense.trim() !== saved.povTense.trim()) out.push('povTense')
    if (now.length !== saved.length) out.push('length')
    if (now.planning !== saved.planning) out.push('planning')
  }
  return out
}

export function isDirty(template: GuidedTemplateId, now: GuidedForm, saved: GuidedForm): boolean {
  if (needsName(template) && now.name.trim() !== saved.name.trim()) return true
  return changedFields(template, now, saved).length > 0 || changedExtras(template, now, saved).length > 0
}

/** The style wizard's point of view and tense also sets project.json `povTense` (one line, at most 500 characters). */
function styleProjectPov(now: GuidedForm, saved: GuidedForm): string | null {
  if (same(now.values.pov, saved.values.pov)) return null
  const v = cleanValue(now.values.pov ?? '')
  return v !== '' && !v.includes('\n') && v.length <= 500 ? v : null
}

/** A sentence when a field has a line starting with "## " (it would split the section on the next read), else null. */
export function refusedValue(template: GuidedTemplateId, now: GuidedForm, saved: GuidedForm): string | null {
  const a = composeValues(template, now)
  for (const id of changedFields(template, now, saved)) {
    if (/^## /m.test(cleanValue(a[id] ?? ''))) {
      const label = GUIDED_TEMPLATES[template].fields.find((f) => f.id === id)?.label ?? id
      return `${label} has a line that starts with "## ". Remove the ## or write ### instead.`
    }
  }
  return null
}

export function newRequestId(): string {
  const c = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto
  const rnd = c?.randomUUID ? c.randomUUID().replace(/-/g, '').slice(0, 16) : Math.random().toString(36).slice(2, 12) + Math.random().toString(36).slice(2, 8)
  return `g-${Date.now().toString(36)}-${rnd}`
}

// ---------------------------------------------------------------------------------------------
// Saving
// ---------------------------------------------------------------------------------------------

/**
 * The `guided:saveDoc` request for a form. `before` is what was last loaded or saved; `rev` is the guided rev the form
 * was based on (sent only when the guided.json keys change). The name goes along for a new entry, or when it was renamed.
 */
export function buildSaveRequest(args: {
  folder: string
  template: GuidedTemplateId
  target: GuidedSaveTarget
  form: GuidedForm
  saved: GuidedForm
  baseHash: string
  rev: number | null
}): GuidedSaveDocRequest {
  const { folder, template, target, form, saved, baseHash, rev } = args
  const req: GuidedSaveDocRequest = {
    folder,
    target,
    before: composeValues(template, saved),
    values: composeValues(template, form),
    baseHash
  }
  const name = form.name.trim()
  if (needsName(template) && name !== '' && (target.kind === 'new' || name !== saved.name.trim())) req.name = name
  const projectPatch: { title?: string; povTense?: string } = {}
  const extras = changedExtras(template, form, saved)
  if (extras.includes('title') && form.title.trim() !== '') projectPatch.title = form.title.trim()
  if (extras.includes('povTense')) projectPatch.povTense = form.povTense.trim()
  if (template === 'style') {
    const pov = styleProjectPov(form, saved)
    if (pov !== null) projectPatch.povTense = pov
  }
  if (Object.keys(projectPatch).length > 0) {
    req.projectPatch = projectPatch
    // project.json keys are compare-and-set: the main process wants the value the form was based on.
    if (projectPatch.title !== undefined) req.before.title = saved.title
    if (projectPatch.povTense !== undefined) req.before.povTense = saved.povTense
  }
  const setupPatch: { length?: GuidedLength; planning?: GuidedPlanning } = {}
  if (extras.includes('length')) setupPatch.length = form.length
  if (extras.includes('planning')) setupPatch.planning = form.planning
  if (Object.keys(setupPatch).length > 0) {
    req.setupPatch = setupPatch
    if (rev !== null) req.rev = rev
  }
  return req
}

/**
 * The saved form after a save that wrote the file: `sent` is the form that was sent. When a part after the file failed
 * (`notSaved`), that part keeps its old saved value, so Save sends it again.
 */
export function afterSave(template: GuidedTemplateId, sent: GuidedForm, previous: GuidedForm, notSaved: ('project' | 'setup')[] = []): GuidedForm {
  const out = cloneForm(sent)
  if (notSaved.includes('project')) {
    out.title = previous.title
    out.povTense = previous.povTense
    // The style's point of view line is what sets project.povTense: it stays unsaved too, so Save sends the patch again.
    if (template === 'style') out.values = { ...out.values, pov: previous.values.pov ?? '' }
  }
  if (notSaved.includes('setup')) {
    out.length = previous.length
    out.planning = previous.planning
  }
  return out
}

// ---------------------------------------------------------------------------------------------
// AI help
// ---------------------------------------------------------------------------------------------

/** The values an AI request carries: the overview's Ending is its text only, so the model can write it after a choice. */
export function assistRequest(args: {
  folder: string
  kind: GuidedAssistRequest['kind']
  template: GuidedTemplateId
  form: GuidedForm
  saved: GuidedForm
  entryId: string | null
  extra: GuidedExtraBlock[]
  more?: Partial<Pick<GuidedAssistRequest, 'fieldId' | 'questions' | 'answers' | 'pasted'>>
}): GuidedAssistRequest {
  const { folder, kind, template, form, saved, entryId, extra, more } = args
  const req: GuidedAssistRequest = { folder, kind, template, values: { ...form.values }, before: { ...saved.values } }
  if (needsName(template) && form.name.trim()) req.name = form.name.trim()
  if (entryId) req.entryId = entryId
  if (extra.length > 0) req.extra = extra
  return { ...req, ...more }
}

/** The empty fields of the form, as the main process counts them (nothing in the form and nothing saved). */
export function emptyFieldIds(template: GuidedTemplateId, form: GuidedForm, saved: GuidedForm): string[] {
  return GUIDED_TEMPLATES[template].fields.filter((f) => cleanValue(form.values[f.id] ?? '') === '' && cleanValue(saved.values[f.id] ?? '') === '').map((f) => f.id)
}

/** Suggested text per field from a fill reply: only for fields that are empty in the form, and only real text. */
export function suggestionsFrom(template: GuidedTemplateId, form: GuidedForm, values: GuidedValues): Record<string, string> {
  const out: Record<string, string> = {}
  for (const f of GUIDED_TEMPLATES[template].fields) {
    const text = cleanValue(values[f.id] ?? '')
    if (text === '') continue
    if (cleanValue(form.values[f.id] ?? '') !== '') continue
    // The overview's Ending may come with a choice line; the choice is the author's, so only the text is offered.
    out[f.id] = template === 'overview' && f.id === 'ending' ? splitEnding(text).text.trim() || text : text
  }
  return out
}

/** The form with `text` as the value of a field. */
export function withFieldText(form: GuidedForm, fieldId: string, text: string): GuidedForm {
  return { ...form, values: { ...form.values, [fieldId]: text } }
}

/** A new entry opened from a suggestion card: name and a first line of Summary. */
export function formFromCard(template: GuidedTemplateId, card: { name: string; line: string }, project: ProjectBits, setup: GuidedSetup): GuidedForm {
  const { form } = formFromFile({ template, id: '', fileText: null, project, setup })
  return { ...form, name: card.name.trim(), values: { ...form.values, [SUMMARY_FIELD_ID]: card.line.trim() } }
}

// ---------------------------------------------------------------------------------------------
// Checklist words
// ---------------------------------------------------------------------------------------------

export const CHECK_STATUS_WORD: Record<GuidedChecklistItem['status'], string> = {
  done: 'Done',
  missing: 'To do',
  optional: 'Optional',
  later: 'Next stage'
}

/** The caption under a checklist item: how many entries it has. */
export function itemCaption(item: GuidedChecklistItem): string {
  if (item.status === 'later') return 'Comes in a later stage'
  if (item.id === 'overview' || item.id === 'style') return item.count > 0 ? 'Has text' : 'Empty'
  if (item.count === 0) return 'None yet'
  return item.count === 1 ? '1 entry' : `${item.count} entries`
}

export const LENGTH_LABELS: Record<GuidedLength, string> = { short: 'Short story', novella: 'Novella', novel: 'Novel' }
export const PLANNING_LABELS: Record<GuidedPlanning, string> = {
  chapters: 'Chapters first, scenes one chapter at a time',
  full: 'Everything up front'
}

export const ENDING_LABELS: Record<GuidedEndingChoice, string> = {
  known: 'I know the ending',
  suggest: 'Let the AI suggest one',
  later: 'Decide later'
}

/** A folder path compared the way the app does: slashes and case on Windows are not told apart. */
export function sameFolder(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return false
  const norm = (p: string): string => p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
  return norm(a) === norm(b)
}

/** The two ways to start in New project; Guided story comes first and is the recommended one. */
export const NEW_PROJECT_CHOICES: { id: 'guided' | 'blank'; title: string; text: string; recommended?: boolean }[] = [
  { id: 'guided', title: 'Guided story', text: 'Short forms for the overview, style, characters and places, with AI help. Recommended if you are starting a story.', recommended: true },
  { id: 'blank', title: 'Blank project', text: 'An empty project. You write and organise everything yourself in the Editor.' }
]

export { templateOf }
