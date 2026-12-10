import type { GuidedAssistRequest, GuidedExtraBlock, GuidedLength, GuidedPlanning, GuidedSaveDocRequest, GuidedSaveTarget, GuidedStory, GuidedTemplateId, GuidedValues } from '@shared/guided'
import { GUIDED_OVERVIEW_ID } from '@shared/guided'
import { bodyToForm, cleanValue, emptyValues, GUIDED_TEMPLATES, joinEnding, splitEnding, SUMMARY_FIELD_ID, type GuidedEndingChoice } from '@shared/guidedTemplates'

// The wizard form on the phone: the pure part (reading a file into a form, what changed, the save request). The
// computer does the Markdown work (guided:saveDoc); the phone only sends the values and what they were based on.

/** The body of an entry file (the text after its front matter). A file without closed front matter is all body. */
export function fileBody(fileText: string): string {
  const t = fileText.replace(/^﻿/, '').replace(/\r\n/g, '\n')
  if (!/^---[ \t]*\n/.test(t)) return t
  const lines = t.slice(t.indexOf('\n') + 1).split('\n')
  for (let i = 0; i < lines.length; i++) if (/^---[ \t]*$/.test(lines[i])) return lines.slice(i + 1).join('\n')
  return t
}

export type ProjectFields = { title: string; povTense: string }
export type SetupFields = { length: GuidedLength; planning: GuidedPlanning }

export interface GuidedForm {
  /** Names this opened form (kept when a new entry becomes an entry), so answers and suggestions find their own form. */
  key: string
  template: GuidedTemplateId
  target: GuidedSaveTarget
  /** The entry's name (not for the overview and the style). */
  name: string
  nameBefore: string
  /** The values as last loaded or saved, and as they are now. */
  before: GuidedValues
  values: GuidedValues
  /** Sections of the file that no field matches (read-only here). */
  extra: GuidedExtraBlock[]
  baseHash: string
  /** Made when a new entry's form opens and kept across retries, so a lost answer never makes a second entry. */
  requestId: string | null
  /** Overview: title and point of view (project.json); style: point of view follows the field. */
  project: ProjectFields
  projectBefore: ProjectFields
  /** Overview: story length and planning style (guided.json). Null when the story is not known. */
  setup: SetupFields | null
  setupBefore: SetupFields | null
  rev: number | null
  readOnly: boolean
}

export function newRequestId(): string {
  const c = globalThis.crypto
  const bytes = new Uint8Array(12)
  if (c?.getRandomValues) c.getRandomValues(bytes)
  else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256)
  return 'p' + Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

export function setupOf(story: GuidedStory | null): SetupFields | null {
  return story ? { length: story.setup.length, planning: story.setup.planning } : null
}

export interface FormSource {
  template: GuidedTemplateId
  target: GuidedSaveTarget
  name: string
  /** The file as it is on disk; null for a new entry. */
  file: { text: string; hash: string; readOnly: boolean } | null
  project: ProjectFields
  story: GuidedStory | null
}

/** Opens a form over a file (or an empty one for a new entry). */
export function openForm(src: FormSource): GuidedForm {
  const isNew = src.target.kind === 'new'
  const parsed = src.file ? bodyToForm(src.template === 'style' ? src.file.text.replace(/\r\n/g, '\n') : fileBody(src.file.text), src.template) : { values: emptyValues(src.template), extra: [] }
  const setup = src.template === 'overview' ? setupOf(src.story) : null
  return {
    key: newRequestId(),
    template: src.template,
    target: src.target,
    name: src.name,
    nameBefore: src.name,
    before: { ...parsed.values },
    values: { ...parsed.values },
    extra: parsed.extra,
    baseHash: src.file?.hash ?? '',
    requestId: isNew && src.target.kind === 'new' ? src.target.requestId : null,
    project: { ...src.project },
    projectBefore: { ...src.project },
    setup,
    setupBefore: setup ? { ...setup } : null,
    rev: setup && src.story ? src.story.rev : null,
    readOnly: src.file?.readOnly ?? false
  }
}

const same = (a: string, b: string): boolean => cleanValue(a) === cleanValue(b)

/** The point of view the project gets from the writing style form (its "Point of view and tense" field). */
export function styleProjectPov(form: GuidedForm): string | null {
  if (form.template !== 'style') return null
  const pov = (form.values.pov ?? '').trim()
  return pov !== '' && !/[\r\n]/.test(pov) ? pov : null
}

export function isFormDirty(form: GuidedForm): boolean {
  if (form.name.trim() !== form.nameBefore.trim()) return true
  for (const f of GUIDED_TEMPLATES[form.template].fields) if (!same(form.values[f.id] ?? '', form.before[f.id] ?? '')) return true
  if (form.template === 'overview') {
    if (form.project.title !== form.projectBefore.title || form.project.povTense !== form.projectBefore.povTense) return true
    if (form.setup && form.setupBefore && (form.setup.length !== form.setupBefore.length || form.setup.planning !== form.setupBefore.planning)) return true
  }
  const pov = styleProjectPov(form)
  return pov !== null && pov !== form.projectBefore.povTense
}

/** A field value may not hold a line that starts with "## " (it would split the section on the next read). */
export function headingRefusal(form: GuidedForm): string | null {
  for (const f of GUIDED_TEMPLATES[form.template].fields) {
    if (/^## /m.test(cleanValue(form.values[f.id] ?? '')) && !same(form.values[f.id] ?? '', form.before[f.id] ?? '')) {
      return `${f.label} has a line that starts with "## ". Remove the ## or write ### instead.`
    }
  }
  return null
}

/** What stops a save before it is sent; null when it can go. */
export function saveRefusal(form: GuidedForm): string | null {
  if (form.readOnly) return 'This file is not valid UTF-8, so it can only be read here.'
  const heading = headingRefusal(form)
  if (heading) return heading
  if (form.template === 'overview' && form.project.title.trim() === '') return 'Give the story a title first.'
  if (form.template !== 'overview' && form.template !== 'style' && form.name.trim() === '') return 'Give it a name first.'
  if (form.project.povTense.includes('\n')) return 'The point of view and tense must be one line.'
  return null
}

/** The `guided:saveDoc` request for a form. Only what changed goes in the project and setup patches. */
export function buildSaveRequest(folder: string, form: GuidedForm): GuidedSaveDocRequest {
  const req: GuidedSaveDocRequest = { folder, target: form.target, before: form.before, values: form.values, baseHash: form.baseHash }
  const named = form.template !== 'overview' && form.template !== 'style'
  if (named && (form.target.kind === 'new' || form.name.trim() !== form.nameBefore.trim())) req.name = form.name.trim()
  const project: { title?: string; povTense?: string } = {}
  if (form.template === 'overview') {
    if (form.project.title.trim() !== '' && form.project.title !== form.projectBefore.title) project.title = form.project.title
    if (form.project.povTense !== form.projectBefore.povTense) project.povTense = form.project.povTense
  }
  const pov = styleProjectPov(form)
  if (pov !== null && pov !== form.projectBefore.povTense) project.povTense = pov
  if (Object.keys(project).length > 0) {
    req.projectPatch = project
    // The computer changes project.json only if it still holds what the form was based on.
    req.before = { ...form.before }
    if (project.title !== undefined) req.before.title = form.projectBefore.title
    if (project.povTense !== undefined) req.before.povTense = form.projectBefore.povTense
  }
  if (form.template === 'overview' && form.setup && form.setupBefore && form.rev !== null) {
    const patch: { length?: GuidedLength; planning?: GuidedPlanning } = {}
    if (form.setup.length !== form.setupBefore.length) patch.length = form.setup.length
    if (form.setup.planning !== form.setupBefore.planning) patch.planning = form.setup.planning
    if (Object.keys(patch).length > 0) {
      req.setupPatch = patch
      req.rev = form.rev
    }
  }
  return req
}

/** A field's text with the ending choice line split off (overview, field "ending"). */
export function endingParts(value: string): { choice: GuidedEndingChoice | null; text: string } {
  return splitEnding(value)
}
export function endingValue(choice: GuidedEndingChoice | null, text: string): string {
  return joinEnding(choice, text)
}

/** The ids of the template's fields that have no text yet (Fill and Interview work on these). */
export function emptyFieldIds(template: GuidedTemplateId, values: GuidedValues): string[] {
  return GUIDED_TEMPLATES[template].fields.filter((f) => cleanValue(values[f.id] ?? '') === '').map((f) => f.id)
}

/** The request for an AI help job from the open form. */
export function buildAssistRequest(
  folder: string,
  form: GuidedForm,
  entryId: string | null,
  kind: GuidedAssistRequest['kind'],
  more: Partial<Pick<GuidedAssistRequest, 'fieldId' | 'questions' | 'answers' | 'pasted'>> = {}
): GuidedAssistRequest {
  return {
    folder,
    kind,
    template: form.template,
    values: form.values,
    before: form.before,
    ...(form.template !== 'overview' && form.template !== 'style' && form.name.trim() ? { name: form.name.trim() } : {}),
    entryId,
    extra: form.extra,
    ...more
  }
}

/** The suggestions of a finished job as field values (fill, interviewFill, describeStyle). */
export function suggestedValues(values: GuidedValues, form: GuidedForm, overwrite: boolean): GuidedValues {
  const out: GuidedValues = {}
  for (const f of GUIDED_TEMPLATES[form.template].fields) {
    const v = values[f.id]
    if (typeof v !== 'string' || v.trim() === '') continue
    if (!overwrite && cleanValue(form.values[f.id] ?? '') !== '') continue
    out[f.id] = v
  }
  return out
}

export const isSummary = (id: string): boolean => id === SUMMARY_FIELD_ID

/** The entry id the open form saves to (null for a new entry or the style). */
export function formEntryId(form: GuidedForm): string | null {
  return form.target.kind === 'entry' ? form.target.id : form.template === 'overview' ? GUIDED_OVERVIEW_ID : null
}
