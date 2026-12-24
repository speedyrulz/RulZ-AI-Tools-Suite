import type { GuidedAssistRequest, GuidedExtraBlock, GuidedLength, GuidedPlanning, GuidedSaveDocRequest, GuidedSaveTarget, GuidedSceneRange, GuidedSizeKey, GuidedStory, GuidedTemplateId, GuidedValues } from '@shared/guided'
import { GUIDED_OVERVIEW_ID, GUIDED_SIZE_KEYS, guidedSizeProblem } from '@shared/guided'
import { lengthDefaults, sceneRangeFromFields, storedSceneRange } from '@shared/guidedPlan'
import { bodyToForm, cleanValue, emptyValues, GUIDED_TEMPLATES, joinEnding, splitEnding, type GuidedEndingChoice } from '@shared/guidedTemplates'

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
/** The story setup the overview form edits. The three size numbers are null while they follow the story length. */
export type SetupFields = {
  length: GuidedLength
  planning: GuidedPlanning
  chapters: number | null
  scenesPerChapter: number | null
  wordsPerScene: number | null
  /** 0.58.0: the story's own scene range per chapter (an exact count is n-n); null follows the length. Used only when the computer has `sceneRanges`. */
  sceneRange: GuidedSceneRange | null
}

/** The From / To texts of a scene range: an exact count fills From only; null leaves both empty. */
export function sceneFieldsOf(range: GuidedSceneRange | null): { from: string; to: string } {
  if (!range) return { from: '', to: '' }
  return range.min === range.max ? { from: String(range.min), to: '' } : { from: String(range.min), to: String(range.max) }
}

export const sameRange = (a: GuidedSceneRange | null, b: GuidedSceneRange | null): boolean => (a === null || b === null ? a === b : a.min === b.min && a.max === b.max)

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
  /** Style: the file has the new point of view, but the project did not take it yet: the next Save sends it again. */
  povUnsaved?: boolean
  /** Overview: story length and planning style (guided.json). Null when the story is not known. */
  setup: SetupFields | null
  setupBefore: SetupFields | null
  /** Story size fields whose text is not a whole number (yet): the text as typed, refused at Save. */
  sizeText: Partial<Record<GuidedSizeKey, string>>
  /** The computer knows scene ranges (guided:get `sceneRanges`): Scenes per chapter is a From / To pair, saved as `sceneRange`. */
  sceneRanges: boolean
  /** The From / To text as typed; missing = as the setup's range shows it. */
  sceneText?: { from: string; to: string }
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
  return story
    ? {
        length: story.setup.length,
        planning: story.setup.planning,
        chapters: story.setup.chapters ?? null,
        scenesPerChapter: story.setup.scenesPerChapter ?? null,
        wordsPerScene: story.setup.wordsPerScene ?? null,
        sceneRange: storedSceneRange(story.setup)
      }
    : null
}

export interface FormSource {
  template: GuidedTemplateId
  target: GuidedSaveTarget
  name: string
  /** The file as it is on disk; null for a new entry. */
  file: { text: string; hash: string; readOnly: boolean } | null
  project: ProjectFields
  story: GuidedStory | null
  /** The computer has `sceneRanges` (from guided:get); missing = an older computer. */
  sceneRanges?: boolean
}

/** The fields of a file as it is on disk (the style file is all body; an entry has front matter first). */
const readFields = (text: string, template: GuidedTemplateId): ReturnType<typeof bodyToForm> => bodyToForm(template === 'style' ? text.replace(/\r\n/g, '\n') : fileBody(text), template)

/** Opens a form over a file (or an empty one for a new entry). */
export function openForm(src: FormSource): GuidedForm {
  const isNew = src.target.kind === 'new'
  const parsed = src.file ? readFields(src.file.text, src.template) : { values: emptyValues(src.template), extra: [] }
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
    sizeText: {},
    sceneRanges: src.sceneRanges === true,
    rev: setup && src.story ? src.story.rev : null,
    readOnly: src.file?.readOnly ?? false
  }
}

const same = (a: string, b: string): boolean => cleanValue(a) === cleanValue(b)

/**
 * "Keep my changes" after the file changed on another screen: the fields the author did not edit take the computer's
 * text (else a later edit here would silently replace it), the edited ones stay, and both are based on the file as it is now.
 */
export function rebaseOnDisk(form: GuidedForm, diskText: string, diskHash: string): GuidedForm {
  // No file any more: there is nothing to take, the form keeps its text.
  if (diskHash === '') return { ...form, baseHash: diskHash }
  const disk = readFields(diskText, form.template)
  const values = { ...form.values }
  for (const f of GUIDED_TEMPLATES[form.template].fields) if (same(form.values[f.id] ?? '', form.before[f.id] ?? '')) values[f.id] = disk.values[f.id] ?? ''
  return { ...form, values, before: { ...disk.values }, extra: disk.extra, baseHash: diskHash }
}

/** The project was read again: a title or point of view the author did not change follows it, a changed one stays theirs. */
export function rebaseProjectFields(form: GuidedForm, project: ProjectFields): GuidedForm {
  const pick = (key: keyof ProjectFields): string => (form.project[key] === form.projectBefore[key] ? project[key] : form.project[key])
  return { ...form, project: { title: pick('title'), povTense: pick('povTense') }, projectBefore: { ...project } }
}

/** The story settings changed on another screen: every key the author has not changed follows them; the keys they changed stay theirs. */
export function rebaseSetup(form: GuidedForm, story: GuidedStory): GuidedForm {
  if (form.rev === null || !form.setup || !form.setupBefore) return form
  const fresh = setupOf(story)!
  const merged = { ...fresh } as Record<string, unknown>
  for (const key of Object.keys(fresh) as (keyof SetupFields)[]) {
    // The scene range is an object: compare it by value, so a re-typed equal range is not a change.
    const unchanged = key === 'sceneRange' ? sameRange(form.setup.sceneRange, form.setupBefore.sceneRange) : Object.is(form.setup[key], form.setupBefore[key])
    if (!unchanged) merged[key] = form.setup[key]
  }
  // A range typed validly and then left alone by the author follows the other screen: its text is shown from the setup again.
  const dropText = form.sceneText !== undefined && sameRange(form.setup.sceneRange, form.setupBefore.sceneRange) && sceneProblem(form) === null
  const { sceneText: _typed, ...rest } = form
  return { ...(dropText ? rest : form), rev: story.rev, setupBefore: fresh, setup: merged as unknown as SetupFields }
}

/** The longest point of view the computer takes for the project; it refuses the whole save above it. */
export const MAX_PROJECT_POV = 500

/**
 * The point of view the project gets from the writing style form (its "Point of view and tense" field). Only when the
 * author changed the field (or the project did not take the change yet): the project's own may have been changed since in the overview, and is not put back.
 */
export function styleProjectPov(form: GuidedForm): string | null {
  if (form.template !== 'style' || (!form.povUnsaved && same(form.values.pov ?? '', form.before.pov ?? ''))) return null
  const pov = (form.values.pov ?? '').trim()
  return pov !== '' && pov.length <= MAX_PROJECT_POV && !/[\r\n]/.test(pov) ? pov : null
}

/** Whether the setup the form holds differs from the one it was based on (typed size text that is not a number counts). */
export function setupDirty(form: Pick<GuidedForm, 'setup' | 'setupBefore' | 'sizeText' | 'sceneRanges' | 'sceneText'>): boolean {
  if (!form.setup || !form.setupBefore) return false
  if (Object.keys(form.sizeText).length > 0) return true
  const a = form.setup
  const b = form.setupBefore
  if (form.sceneRanges && (sceneProblem(form) !== null || !sameRange(a.sceneRange, b.sceneRange))) return true
  return a.length !== b.length || a.planning !== b.planning || sizeKeysOf(form).some((k) => a[k] !== b[k])
}

/** The size numbers saved one by one: with scene ranges the scenes per chapter are the From / To pair instead. */
export const sizeKeysOf = (form: Pick<GuidedForm, 'sceneRanges'>): GuidedSizeKey[] => GUIDED_SIZE_KEYS.filter((k) => !(form.sceneRanges && k === 'scenesPerChapter'))

export function isFormDirty(form: GuidedForm): boolean {
  if (form.name.trim() !== form.nameBefore.trim()) return true
  for (const f of GUIDED_TEMPLATES[form.template].fields) if (!same(form.values[f.id] ?? '', form.before[f.id] ?? '')) return true
  if (form.template === 'overview') {
    if (form.project.title !== form.projectBefore.title || form.project.povTense !== form.projectBefore.povTense) return true
    if (setupDirty(form)) return true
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
  if (form.template === 'overview' && form.project.povTense !== form.projectBefore.povTense && form.project.povTense.length > MAX_PROJECT_POV) {
    return `The point of view and tense can be up to ${MAX_PROJECT_POV} characters.`
  }
  return sizeRefusal(form)
}

// ---------------------------------------------------------------------------------------------
// Story size (guided writing S2): three numbers under Story length
// ---------------------------------------------------------------------------------------------

/** What the field shows: the text being typed, the author's number, or the story length's default. */
export function sizeShown(form: Pick<GuidedForm, 'setup' | 'sizeText'>, key: GuidedSizeKey): string {
  if (form.sizeText[key] !== undefined) return form.sizeText[key] as string
  if (!form.setup) return ''
  return String(form.setup[key] ?? lengthDefaults(form.setup.length)[key])
}

/** A typed number is kept as the author's number (out of range too: Save refuses it and names the limits). */
export function setSizeText(form: GuidedForm, key: GuidedSizeKey, text: string): GuidedForm {
  if (!form.setup) return form
  const sizeText = { ...form.sizeText }
  if (/^\d{1,9}$/.test(text.trim())) {
    delete sizeText[key]
    return { ...form, setup: { ...form.setup, [key]: Number(text.trim()) }, sizeText }
  }
  sizeText[key] = text
  return { ...form, sizeText }
}

/** Use default: the field follows the story length again (saved as null). */
export function useDefaultSize(form: GuidedForm, key: GuidedSizeKey): GuidedForm {
  if (!form.setup) return form
  const sizeText = { ...form.sizeText }
  delete sizeText[key]
  return { ...form, setup: { ...form.setup, [key]: null }, sizeText }
}

/** Picking a length fills all three numbers with that length's defaults and saves them as null. */
export function pickLength(form: GuidedForm, length: GuidedLength): GuidedForm {
  if (!form.setup) return form
  const { sceneText: _typed, ...rest } = form
  return { ...rest, setup: { ...form.setup, length, chapters: null, scenesPerChapter: null, wordsPerScene: null, sceneRange: null }, sizeText: {} }
}

/** What the From / To fields show: the text being typed, else the setup's range. */
export function sceneShown(form: Pick<GuidedForm, 'setup' | 'sceneText'>): { from: string; to: string } {
  return form.sceneText ?? sceneFieldsOf(form.setup?.sceneRange ?? null)
}

/** The sentence under the From / To pair when the text is not a valid pair, else null. Both empty is valid (the length's default). */
export function sceneProblem(form: Pick<GuidedForm, 'sceneRanges' | 'sceneText'>): string | null {
  if (!form.sceneRanges || !form.sceneText) return null
  const r = sceneRangeFromFields(form.sceneText.from, form.sceneText.to)
  return 'problem' in r ? r.problem : null
}

/** A typed From or To. A valid pair becomes the setup's range (null when both are empty); an invalid one is kept as text and refused at Save. */
export function setSceneText(form: GuidedForm, field: 'from' | 'to', text: string): GuidedForm {
  if (!form.setup) return form
  const sceneText = { ...sceneShown(form), [field]: text }
  const r = sceneRangeFromFields(sceneText.from, sceneText.to)
  return { ...form, sceneText, setup: 'range' in r ? { ...form.setup, sceneRange: r.range } : form.setup }
}

/** Use default: the story follows the story length's scenes per chapter again (saved as null). */
export function useDefaultScenes(form: GuidedForm): GuidedForm {
  if (!form.setup) return form
  const { sceneText: _typed, ...rest } = form
  return { ...rest, setup: { ...form.setup, sceneRange: null } }
}

/** The sentence that refuses a size number before Save (it names the limits), or null. */
export function sizeRefusal(form: Pick<GuidedForm, 'template' | 'setup' | 'sizeText' | 'sceneRanges' | 'sceneText'>): string | null {
  if (form.template !== 'overview' || !form.setup) return null
  for (const key of GUIDED_SIZE_KEYS) {
    if (form.sceneRanges && key === 'scenesPerChapter') {
      const problem = sceneProblem(form)
      if (problem) return problem
      continue
    }
    if (form.sizeText[key] !== undefined) return guidedSizeProblem(key, form.sizeText[key])
    const problem = guidedSizeProblem(key, form.setup[key])
    if (problem) return problem
  }
  return null
}

/** Shown under the fields when scenes are long: continuity needs room. */
export const LONG_SCENE_WORDS = 6000
export const LONG_SCENE_NOTE = 'Long scenes need a model with a large context for continuity.'
export function longScenes(form: Pick<GuidedForm, 'setup' | 'sizeText'>): boolean {
  if (!form.setup || form.sizeText.wordsPerScene !== undefined) return false
  return (form.setup.wordsPerScene ?? lengthDefaults(form.setup.length).wordsPerScene) > LONG_SCENE_WORDS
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
    const patch: NonNullable<GuidedSaveDocRequest['setupPatch']> = {}
    if (form.setup.length !== form.setupBefore.length) patch.length = form.setup.length
    if (form.setup.planning !== form.setupBefore.planning) patch.planning = form.setup.planning
    for (const key of sizeKeysOf(form)) if (form.setup[key] !== form.setupBefore[key]) patch[key] = form.setup[key]
    // A computer with scene ranges gets only `sceneRange` for this field, never `scenesPerChapter` with it.
    if (form.sceneRanges && !sameRange(form.setup.sceneRange, form.setupBefore.sceneRange)) patch.sceneRange = form.setup.sceneRange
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
  // Runs on every key: joinEnding would trim the space or line break just typed. Saving cleans the value.
  if (!choice) return text
  return text ? `${joinEnding(choice, '')}\n${text}` : joinEnding(choice, '')
}

/** The values without the "How it ends" choice, which is kept as a line in the ending: a choice alone is no text. */
function withoutChoice(template: GuidedTemplateId, values: GuidedValues): GuidedValues {
  return template === 'overview' && values.ending ? { ...values, ending: splitEnding(values.ending).text } : values
}

/** A suggested ending under the choice the author made (a choice line the model wrote is dropped). */
export function endingSuggestion(current: string, suggested: string): string {
  return endingValue(splitEnding(current).choice, splitEnding(suggested).text)
}

/** The ids of the template's fields that have no text yet (Fill and Interview work on these). */
export function emptyFieldIds(template: GuidedTemplateId, all: GuidedValues): string[] {
  const values = withoutChoice(template, all)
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
    values: withoutChoice(form.template, form.values),
    before: withoutChoice(form.template, form.before),
    ...(form.template !== 'overview' && form.template !== 'style' && form.name.trim() ? { name: form.name.trim() } : {}),
    entryId,
    extra: form.extra,
    ...more
  }
}

/** The suggestions of a finished job as field values (fill, interviewFill, describeStyle). */
export function suggestedValues(values: GuidedValues, form: GuidedForm, overwrite: boolean): GuidedValues {
  const out: GuidedValues = {}
  const has = withoutChoice(form.template, form.values)
  for (const f of GUIDED_TEMPLATES[form.template].fields) {
    const v = withoutChoice(form.template, values)[f.id]
    if (typeof v !== 'string' || v.trim() === '') continue
    if (!overwrite && cleanValue(has[f.id] ?? '') !== '') continue
    out[f.id] = form.template === 'overview' && f.id === 'ending' ? endingSuggestion(form.values.ending ?? '', v) : v
  }
  return out
}

/** The entry id the open form saves to (null for a new entry or the style). */
export function formEntryId(form: GuidedForm): string | null {
  return form.target.kind === 'entry' ? form.target.id : form.template === 'overview' ? GUIDED_OVERVIEW_ID : null
}
