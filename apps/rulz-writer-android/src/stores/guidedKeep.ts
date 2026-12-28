import { toast } from 'sonner'
import { GUIDED_TEMPLATES } from '@shared/guidedTemplates'
import type { CanonForm } from '../lib/guidedCanon'
import type { GuidedForm } from '../lib/guidedForm'
import type { ActDraft, ProposalEdit } from '../lib/guidedPlan'
import { draftDisplay, type NotSent, type SceneDraft } from '../lib/guidedScene'
import { loadPref, savePref } from '../lib/native'

// What is typed in Guided and not saved on the computer yet, kept on the phone: Android may close the app at any time
// in the background. The guided stores hold these texts and hand every change over here (as savedNotes.ts does it: read
// first, one write at a time, tried again). While the stored value can't be read nothing is written: that would
// replace texts never seen. Kept per computer: two computers can have a project in the same folder.

const PREF = 'guidedTyped'
const WRITE_PAUSE_MS = 500
const RETRY_MS = 5000

/** A wizard form with unsaved text, and where Back goes from it. */
export interface KeptForm {
  folder: string
  form: GuidedForm
  listTemplate: GuidedForm['template'] | null
  returnScreen: 'guide' | 'ready' | null
  at: number
}

/** The author's edits of suggestions of the chapter guide and the act guide, per proposal id. */
export interface KeptPlan {
  edits: Record<string, ProposalEdit>
  actDrafts: Record<string, ActDraft>
}

export interface GuidedKept {
  /** By draftKey (lib/guidedScene.ts), which holds the folder. */
  drafts: Record<string, SceneDraft>
  notSent: NotSent[]
  /** By the form's own key. */
  forms: Record<string, KeptForm>
  /** By folderKey. */
  canon: Record<string, CanonForm>
  plans: Record<string, KeptPlan>
}

type Stored = Record<string, GuidedKept>

const NONE: GuidedKept = { drafts: {}, notSent: [], forms: {}, canon: {}, plans: {} }

/** The same for every way a folder is written (see sameFolder). */
export const folderKey = (folder: string): string => folder.replace(/\\/g, '/').toLowerCase()

let all: Stored = {}
let known = false
let reading: Promise<void> | null = null
let timer: ReturnType<typeof setTimeout> | null = null
let changed = false
let told = false
let writing: Promise<void> = Promise.resolve()
const listeners = new Set<() => void>()

/** What is kept for a computer. */
export const guidedKept = (computerId: string): GuidedKept => all[computerId] ?? NONE

/** Changes what is kept for a computer; written a moment later. */
export function keepGuided(computerId: string, patch: Partial<GuidedKept>): void {
  all = { ...all, [computerId]: { ...guidedKept(computerId), ...patch } }
  note()
}

/** `fn` runs once the texts stored before have been read (not when they already were). */
export function onGuidedRead(fn: () => void): void {
  listeners.add(fn)
}

/** Resolves once the stored texts have been read, or could not be (they are tried again). */
export async function guidedReady(): Promise<void> {
  if (!known) await (reading ??= read().finally(() => (reading = null)))
}

/** Writes now what is not written yet. */
export async function flushGuided(): Promise<void> {
  if (timer) clearTimeout(timer)
  timer = null
  await guidedReady()
  if (!known && changed) trouble()
  if (!known || !changed) return writing
  changed = false
  writing = writing.then(async () => {
    if ((await savePref(PREF, all)) === false) trouble()
    else told = false
  })
  return writing
}

async function read(): Promise<void> {
  let failed = false
  const onTrouble = (why: string): void => {
    if (why === 'failed') failed = true
    else toast.error('Some of the text you typed in Guided is damaged and could not be read. It was put aside on the phone, not deleted.')
  }
  const stored = await loadPref<Stored | null>(PREF, null, onTrouble, sanitizeGuided)
  if (failed) {
    timer ??= setTimeout(() => void flushGuided(), RETRY_MS)
    return
  }
  known = true
  if (!stored) return
  const now = all
  all = { ...stored }
  for (const [id, kept] of Object.entries(now)) all[id] = stored[id] ? joined(stored[id], kept) : kept
  for (const fn of listeners) fn()
}

/** What was stored, with what was typed before it could be read. No text gets lost in it. */
function joined(stored: GuidedKept, now: GuidedKept): GuidedKept {
  const notSent = [...stored.notSent, ...now.notSent.filter((n) => !stored.notSent.some((s) => s.id === n.id))]
  for (const [key, old] of Object.entries(stored.drafts)) {
    const newer = now.drafts[key]
    // It was never on screen, so what was typed since does not stand for it.
    if (newer && old.text.trim() && old.text !== newer.text) notSent.push({ id: `${key}:${crypto.randomUUID()}`, label: old.label, text: draftDisplay(old) })
  }
  const canon = { ...stored.canon, ...now.canon }
  for (const [key, old] of Object.entries(stored.canon)) {
    const newer = now.canon[key]
    if (!newer) continue
    const lines = newer.text.split('\n')
    const missing = old.text.split('\n').filter((l) => l.trim() && !lines.includes(l))
    if (missing.length) canon[key] = { ...newer, text: [...missing, newer.text].join('\n') }
  }
  const plans = { ...stored.plans, ...now.plans }
  for (const [key, old] of Object.entries(stored.plans)) {
    const newer = now.plans[key]
    if (newer) plans[key] = { edits: { ...old.edits, ...newer.edits }, actDrafts: { ...old.actDrafts, ...newer.actDrafts } }
  }
  return { drafts: { ...stored.drafts, ...now.drafts }, notSent, forms: { ...stored.forms, ...now.forms }, canon, plans }
}

function note(pause = WRITE_PAUSE_MS): void {
  changed = true
  timer ??= setTimeout(() => void flushGuided(), pause)
}

function trouble(): void {
  if (!told) {
    told = true
    toast.error('The phone could not keep what you typed in Guided. It is tried again. Until then, keep the app open or copy the text.')
  }
  note(RETRY_MS)
}

// ---- reading what was stored ---------------------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const isText = (v: unknown): v is string => typeof v === 'string'
const isTexts = (v: unknown): boolean => isObject(v) && Object.values(v).every(isText)
const isTextList = (v: unknown): boolean => Array.isArray(v) && v.every(isText)

const isDraft = (v: unknown): boolean =>
  isObject(v) && isText(v.field) && typeof v.index === 'number' && isText(v.ownerId) && isText(v.text) && typeof v.youDecide === 'boolean' && typeof v.conflict === 'boolean' && isText(v.label)
const isNotSent = (v: unknown): v is NotSent => isObject(v) && isText(v.id) && isText(v.label) && isText(v.text)
const isProject = (v: unknown): boolean => isObject(v) && isText(v.title) && isText(v.povTense)
const isForm = (v: unknown): boolean =>
  isObject(v) &&
  isText(v.key) &&
  isText(v.template) &&
  v.template in GUIDED_TEMPLATES &&
  isObject(v.target) &&
  isText(v.name) &&
  isText(v.nameBefore) &&
  isTexts(v.before) &&
  isTexts(v.values) &&
  Array.isArray(v.extra) &&
  isText(v.baseHash) &&
  isProject(v.project) &&
  isProject(v.projectBefore) &&
  (v.setup === null || isObject(v.setup)) &&
  (v.setupBefore === null || isObject(v.setupBefore)) &&
  isObject(v.sizeText)
const isKeptForm = (v: unknown): boolean => isObject(v) && isText(v.folder) && isForm(v.form) && typeof v.at === 'number'
const isCanon = (v: unknown): boolean => isObject(v) && isText(v.text) && isTextList(v.before) && (v.elsewhere == null || isTextList(v.elsewhere))
const isEdit = (v: unknown): boolean => isObject(v) && ((v.kind === 'chapters' && Array.isArray(v.chapters) && v.chapters.every(isObject)) || (v.kind === 'scenes' && Array.isArray(v.scenes) && v.scenes.every(isObject)))
const isActDraft = (v: unknown): boolean => isObject(v) && isText(v.split) && Array.isArray(v.list) && v.list.every(isTexts)

/** The usable part of the stored value, and whether all of it was. */
export function sanitizeGuided(value: unknown): { value: Stored; sound: boolean } {
  let sound = isObject(value)
  const part = <T>(map: unknown, ok: (v: unknown) => boolean): Record<string, T> => {
    if (!isObject(map)) {
      sound = false
      return {}
    }
    const good = Object.entries(map).filter(([, v]) => ok(v))
    if (good.length !== Object.keys(map).length) sound = false
    return Object.fromEntries(good) as Record<string, T>
  }
  const stored: Stored = {}
  for (const [id, v] of Object.entries(part<Record<string, unknown>>(value, isObject))) {
    const notSent = Array.isArray(v.notSent) ? v.notSent.filter(isNotSent) : []
    if (!Array.isArray(v.notSent) || notSent.length !== v.notSent.length) sound = false
    const plans: Record<string, KeptPlan> = {}
    for (const [key, p] of Object.entries(part<Record<string, unknown>>(v.plans, isObject))) plans[key] = { edits: part(p.edits, isEdit), actDrafts: part(p.actDrafts, isActDraft) }
    stored[id] = { drafts: part(v.drafts, isDraft), notSent, forms: part(v.forms, isKeptForm), canon: part(v.canon, isCanon), plans }
  }
  return { value: stored, sound }
}
