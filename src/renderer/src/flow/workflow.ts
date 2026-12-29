// The one workflow the window makes, and the rules that say whether it is ready to start. Pure: no React, no window, so the
// tests can check `buildWorkflow` against `readWorkflow` and the contract.
import { approveRent, onVast, rentalAsk, worstOfAll, type RentalAsk } from '@shared/flow/approval'
import { name as nameOk } from '@shared/flow/contract'
import { dollars, usd } from '@shared/flow/rentals'
import type { JobStep, Step, Workflow } from '@shared/flow/run'
import type { Facts, FolderPick, FolderRef, Options, Result } from '@shared/flow/window'

/** A prompt, config or test set the user saved in an app: `value` is its whole content, as `options` printed it. */
export interface Saved {
  name: string
  value: unknown
}

export type Load<T> = { state: 'loading' } | { state: 'ready'; data: T } | { state: 'error'; message: string }

export type SetupId = 'collect' | 'look' | 'prepare' | 'caption' | 'check' | 'train' | 'test' | 'finish'
export type ListId = 'caption' | 'model' | 'train' | 'test'

/** Where each list comes from: the app, its kind, and the name of the list in `options`. */
export const LISTS: Record<ListId, { app: string; kind: string; list: string; what: string }> = {
  caption: { app: 'training-captioner', kind: 'caption', list: 'prompt', what: 'saved prompts' },
  model: { app: 'training-captioner', kind: 'caption', list: 'model', what: 'models for a rented machine' },
  train: { app: 'rulz-trainer', kind: 'train', list: 'config', what: 'saved training configs' },
  test: { app: 'rulz-trainer', kind: 'lora-test', list: 'prompts', what: 'saved test sets' }
}

/** The lists that one answer of `options` holds together: it is asked once for them (each question starts an app's Python). */
export const LIST_READS: readonly ListId[][] = [['caption', 'model'], ['train'], ['test']]
export const LIST_IDS: readonly ListId[] = LIST_READS.flat()

/** The kind each step of the set-up uses, and its app. */
export const JOBS = {
  collect: { app: 'rulz-image-crawler', kind: 'crawl' },
  prepare: { app: 'image-preparer', kind: 'prepare' },
  caption: { app: 'training-captioner', kind: 'caption' },
  check: { app: 'rulz-trainer', kind: 'dataset-check' },
  train: { app: 'rulz-trainer', kind: 'train' },
  test: { app: 'rulz-trainer', kind: 'lora-test' }
} as const

export const APP_NAME: Record<string, string> = {
  'rulz-image-crawler': 'RulZ Image Crawler',
  'image-preparer': 'RulZ Image Preparer',
  'training-captioner': 'Rulz Training Captioner',
  'rulz-trainer': 'RulZ AI Trainer'
}
export const appName = (app: string): string => APP_NAME[app] ?? app

/** What may be rented for a step, as it is typed. What it may cost in all is not here: the limit is only ever in the approval. */
export interface RentAnswers {
  gpus: string[]
  price: string
  hours: string
  disk: string
  data: string
  look: string
}

/** The GPUs that can be chosen, with the names vast.ai has for them. Any one of a row may be rented. */
export const GPU_CHOICES: readonly string[][] = [
  ['RTX 4090', 'RTX 5090'], ['RTX 5090'], ['RTX 4090'], ['RTX 3090', 'RTX 4090', 'RTX 5090'], ['RTX 3090'], ['RTX 6000Ada', 'L40S'], ['A100 SXM4', 'H100 SXM']
]

/** Everything the user decides on the set-up screen. Number fields stay text while they are typed. */
export interface Answers {
  name: string
  trigger: string
  /** Stop for a look after collecting, and after captioning. */
  lookAfterCollect: boolean
  lookAfterCaption: boolean
  source: 'website' | 'folder'
  website: string
  folder: FolderPick | null
  keep: string
  most: string
  signIn: boolean
  cropAround: string
  notFound: 'leave-out' | 'keep-whole'
  cleanUp: 'none' | 'light' | 'strong'
  prompt: Saved | null
  /** Where the captions are written, and on vast.ai what may be rented for it and the model that machine downloads. */
  captionOn: 'this-pc' | 'vast'
  captionRent: RentAnswers
  captionModel: Saved | null
  fewest: string
  flaggedPercent: string
  config: Saved | null
  prompts: Saved | null
  strengths: string
  references: FolderPick[]
  /** The card of every step that needs one (its UUID); null when the PC has none. */
  gpu: string | null
  /** Where the training runs, and its test with it. */
  trainOn: 'this-pc' | 'vast'
  rent: RentAnswers
}

export function defaultAnswers(): Answers {
  return {
    name: '', trigger: '', lookAfterCollect: true, lookAfterCaption: true,
    source: 'website', website: '', folder: null, keep: '', most: '300', signIn: false,
    cropAround: 'person', notFound: 'leave-out', cleanUp: 'light', prompt: null,
    captionOn: 'this-pc', captionRent: { gpus: GPU_CHOICES[0], price: '0.80', hours: '2', disk: '60', data: '1.00', look: '6' }, captionModel: null,
    fewest: '15', flaggedPercent: '5', config: null, prompts: null, strengths: '0.6, 0.8, 1.0', references: [], gpu: null,
    trainOn: 'this-pc', rent: { gpus: GPU_CHOICES[0], price: '0.80', hours: '8', disk: '100', data: '1.00', look: '6' }
  }
}

/** "0.6, 0.8 1.0" as numbers; null when it is not 1 to 10 numbers above 0 and up to 2. */
export function parseStrengths(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  const list = parts.map((p) => (/^\d*\.?\d+$/.test(p) ? Number(p) : NaN))
  return list.length >= 1 && list.length <= 10 && list.every((n) => Number.isFinite(n) && n > 0 && n <= 2) ? list : null
}

const wholeIn = (text: string, lo: number, hi: number): number | null => (/^\d+$/.test(text.trim()) && Number(text) >= lo && Number(text) <= hi ? Number(text) : null)
const numberIn = (text: string, lo: number, hi: number): number | null => (/^\d*\.?\d+$/.test(text.trim()) && Number(text) >= lo && Number(text) <= hi ? Number(text) : null)

/** The numbers of the machine that may be rented; what cannot be read is 0, which `fieldProblems` names and the contract refuses. */
const askOf = (r: RentAnswers, then: RentalAsk['then']): RentalAsk => ({
  gpus: r.gpus, pricePerHour: numberIn(r.price, 0, 100) ?? 0, hours: numberIn(r.hours, 0, 168) ?? 0, diskGb: wholeIn(r.disk, 1, 10_000) ?? 0,
  mostTraffic: numberIn(r.data, 0, 1000) ?? 0, lookHours: numberIn(r.look, 0, 168) ?? 0, mostCost: 0, then
})

const where = (gpu: string | null): { place: 'this-pc'; gpu: string | null } => ({ place: 'this-pc', gpu })
const ref = (p: FolderPick): FolderRef => ({ folderToken: p.token })

/**
 * The workflow as the answers say it. It is not checked: `problemsOf` says what is missing, `readWorkflow` what is invalid.
 * On vast.ai the training holds its machine for the test, which ends it. Without a test (`test`) nothing comes after the
 * training that could end the machine, so the training does. Captioning rents a machine of its own and ends it itself.
 */
export function buildWorkflow(a: Answers, test = true): Workflow {
  const trigger = a.trigger
  const vast = a.trainOn === 'vast'
  const steps: Step[] = [
    {
      id: 'collect', type: 'job', app: JOBS.collect.app, kind: JOBS.collect.kind, input: null, where: where(a.gpu),
      settings: {
        source: a.source === 'website' ? { website: a.website.trim() } : { folder: a.folder ? ref(a.folder) : null },
        keep: a.keep, most: Number(a.most), signIn: a.signIn
      }
    }
  ]
  if (a.lookAfterCollect) steps.push({ id: 'look-pictures', type: 'review', of: 'collect' })
  steps.push(
    { id: 'prepare', type: 'job', app: JOBS.prepare.app, kind: JOBS.prepare.kind, input: 'collect', where: where(a.gpu), settings: { cropAround: a.cropAround.trim(), notFound: a.notFound, cleanUp: a.cleanUp } },
    { id: 'caption', type: 'job', app: JOBS.caption.app, kind: JOBS.caption.kind, input: 'prepare', where: a.captionOn === 'vast' ? { place: 'vast', rental: { ...askOf(a.captionRent, 'delete'), model: a.captionModel } } : where(a.gpu), settings: { prompt: a.prompt, trigger } }
  )
  if (a.lookAfterCaption) steps.push({ id: 'look-captions', type: 'review', of: 'caption' })
  steps.push(
    { id: 'check', type: 'job', app: JOBS.check.app, kind: JOBS.check.kind, input: 'caption', where: where(null), settings: { fewest: Number(a.fewest), flaggedPercent: Number(a.flaggedPercent), trigger } },
    { id: 'train', type: 'job', app: JOBS.train.app, kind: JOBS.train.kind, input: 'check', where: vast ? { place: 'vast', rental: askOf(a.rent, test ? 'hold' : 'delete') } : where(a.gpu), settings: { config: a.config, name: a.name, trigger } },
    {
      id: 'test', type: 'job', app: JOBS.test.app, kind: JOBS.test.kind, input: 'train',
      where: vast ? { place: 'vast', rental: { use: 'step:train', then: 'delete' } } : where(a.gpu),
      settings: { prompts: a.prompts, strengths: parseStrengths(a.strengths) ?? [], references: a.references.map(ref), trigger }
    }
  )
  return { version: 1, name: a.name, steps: test ? steps : steps.filter((s) => s.id !== 'test') }
}

// ---------- a rented machine ----------

/** A step that rents a machine of its own, with its number and what it may rent. */
export interface Renting {
  step: JobStep
  n: number
  ask: RentalAsk
}
/** The steps that rent, in their order; empty when everything runs on this PC. (A test on the machine of its training rents none.) */
export const rentingSteps = (w: Workflow): Renting[] =>
  w.steps.flatMap((step, i): Renting[] => {
    const ask = rentalAsk(step)
    return ask && step.type === 'job' ? [{ step, n: i + 1, ask }] : []
  })

/** Never less than the amount: whoever types what is shown types enough. */
export const usdUp = (v: number): string => usd(Math.ceil(dollars(v) * 100 - 1e-6) / 100)

/** The most the rented machines of a workflow can cost together, the test on one included; null when nothing is rented. */
export const mostItCosts = (w: Workflow): number | null => worstOfAll(w)

/** The spending limit as it was typed. It can be approved only with `reason` null. */
export function readLimit(w: Workflow, typed: string): { limit: number; reason: null } | { limit: null; reason: string } {
  const t = typed.trim()
  if (t === '') return { limit: null, reason: 'Type your spending limit.' }
  if (!/^(\d+(\.\d{0,2})?|\.\d{1,2})$/.test(t)) return { limit: null, reason: 'Type an amount in dollars: digits, and at most two after a dot.' }
  const limit = Number(t)
  const rent = approveRent(w, limit)
  if (typeof rent !== 'string') return { limit, reason: null }
  // (its own sentence rounds the amount to the nearest cent, which can be too little to type)
  const most = mostItCosts(w)
  const low = most !== null && limit > 0 && most > dollars(limit)
  const what = rentingSteps(w).length > 1 ? 'the rented machines can cost together' : 'it can cost'
  return { limit: null, reason: low ? `That is less than the ${usdUp(most)} ${what}. Type a higher limit, or go back and rent for less.` : rent }
}

const cannotRent = (app: string): string => `This ${appName(app)} cannot rent a machine for a workflow yet. Update it first.`

/** Why the steps of an app cannot run on vast.ai here, as one sentence; null when they can, or when that is not known yet. */
export function noVast(facts: Facts | null, app: string = JOBS.train.app): string | null {
  if (!facts) return null
  if (facts.noRent) return facts.noRent
  const t = facts.apps[app]
  if (!t?.installed) return `Install ${appName(app)} first: it does the renting.`
  return t.kinds.includes('rental-end') ? null : cannotRent(app)
}

/** The same for captioning, which also needs the Captioner's list of models: one that gives no such list, or an empty one, is too old. */
export function noCaptionVast(facts: Facts | null, lists: Lists): string | null {
  const { caption, model } = lists
  // (with no answer at all the prompts are missing too, and their line says why)
  return noVast(facts, JOBS.caption.app) ?? (caption.state === 'ready' && (model.state === 'error' || (model.state === 'ready' && !model.data.length)) ? cannotRent(JOBS.caption.app) : null)
}

/** "RTX 4090 or 5090" */
export function gpusText(gpus: string[]): string {
  const first = gpus[0]?.split(' ')[0]
  const names = gpus.map((g, i) => (i > 0 && g.startsWith(`${first} `) ? g.slice(first.length + 1) : g))
  return names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}`
}

/** "8 hours", "1 hour" */
export const hoursText = (h: number): string => `${h.toLocaleString('en-US')} hour${h === 1 ? '' : 's'}`

const asObj = (v: unknown): Record<string, unknown> => (typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : {})
const asSaved = (v: unknown): Saved | null => {
  const o = asObj(v)
  return typeof o.name === 'string' && 'value' in o ? { name: o.name, value: o.value } : null
}
const pick = (v: unknown, label: string): FolderPick | null => {
  const t = asObj(v).folderToken
  return typeof t === 'string' ? { token: t, label } : null
}

const money = (v: number): string => (Number.isInteger(dollars(v * 100)) ? v.toFixed(2) : String(v))

/**
 * The answers that make a workflow, to set it up again (`draftFrom`). What `w` does not say stays as in `base`. A spending
 * limit is in no workflow, so it has to be typed again.
 */
export function answersFromWorkflow(w: Workflow, base: Answers = defaultAnswers()): Answers {
  const job = (id: string): { settings: Record<string, unknown>; gpu: string | null } | null => {
    const s = w.steps.find((x) => x.id === id)
    return s && s.type === 'job' ? { settings: s.settings, gpu: typeof s.where.gpu === 'string' ? s.where.gpu : null } : null
  }
  const a: Answers = { ...base, name: w.name }
  a.lookAfterCollect = w.steps.some((s) => s.type === 'review' && s.of === 'collect')
  a.lookAfterCaption = w.steps.some((s) => s.type === 'review' && s.of === 'caption')
  const collect = job('collect')
  if (collect) {
    const src = asObj(collect.settings.source)
    if (typeof src.website === 'string') Object.assign(a, { source: 'website', website: src.website })
    else Object.assign(a, { source: 'folder', folder: pick(src.folder, 'The folder you chose before') })
    if (typeof collect.settings.keep === 'string') a.keep = collect.settings.keep
    if (typeof collect.settings.most === 'number') a.most = String(collect.settings.most)
    if (typeof collect.settings.signIn === 'boolean') a.signIn = collect.settings.signIn
    a.gpu = collect.gpu ?? a.gpu
  }
  const prepare = job('prepare')
  if (prepare) {
    const s = prepare.settings
    if (typeof s.cropAround === 'string') a.cropAround = s.cropAround
    if (s.notFound === 'leave-out' || s.notFound === 'keep-whole') a.notFound = s.notFound
    if (s.cleanUp === 'none' || s.cleanUp === 'light' || s.cleanUp === 'strong') a.cleanUp = s.cleanUp
  }
  // (one that ran on this PC says nothing of what may be rented: that stays as it is)
  const rented = (ask: RentalAsk): RentAnswers => ({ gpus: ask.gpus, price: money(ask.pricePerHour), hours: String(ask.hours), disk: String(ask.diskGb), data: money(ask.mostTraffic), look: String(ask.lookHours) })
  const caption = job('caption')
  if (caption) {
    a.prompt = asSaved(caption.settings.prompt) ?? a.prompt
    if (typeof caption.settings.trigger === 'string') a.trigger = caption.settings.trigger
    const captionStep = w.steps.find((x) => x.id === 'caption')
    a.captionOn = captionStep && onVast(captionStep) ? 'vast' : 'this-pc'
    const ask = rentalAsk(captionStep)
    if (ask) {
      a.captionRent = rented(ask)
      a.captionModel = asSaved(ask.model) ?? a.captionModel
    }
  }
  const check = job('check')
  if (check) {
    if (typeof check.settings.fewest === 'number') a.fewest = String(check.settings.fewest)
    if (typeof check.settings.flaggedPercent === 'number') a.flaggedPercent = String(check.settings.flaggedPercent)
  }
  const train = job('train')
  if (train) a.config = asSaved(train.settings.config) ?? a.config
  const trainStep = w.steps.find((x) => x.id === 'train')
  if (trainStep) a.trainOn = onVast(trainStep) ? 'vast' : 'this-pc'
  const ask = rentalAsk(trainStep)
  if (ask) a.rent = rented(ask)
  const test = job('test')
  if (test) {
    a.prompts = asSaved(test.settings.prompts) ?? a.prompts
    if (Array.isArray(test.settings.strengths)) a.strengths = test.settings.strengths.join(', ')
    if (Array.isArray(test.settings.references)) a.references = test.settings.references.flatMap((r) => pick(r, 'A reference folder from before') ?? [])
  }
  return a
}

/** The lists the set-up needs, as `options` gave them. */
export type Lists = Record<ListId, Load<Saved[]>>

export const listsLoading = (): Lists => Object.fromEntries(LIST_IDS.map((id) => [id, { state: 'loading' }])) as Lists

/** The saved things in an `options` answer, for one list. */
export function savedFrom(o: Options, list: string): Saved[] {
  return (o[list] ?? []).map((x) => ({ name: x.name, value: x.value }))
}

/** One list as an answer of `options` has it. An older Captioner gives no list of models at all, which is not the same as an empty one. */
export function listFrom(r: Result<Options>, id: ListId): Load<Saved[]> {
  if ('error' in r) return { state: 'error', message: r.error }
  const { app, list } = LISTS[id]
  return id === 'model' && !(list in r.ok) ? { state: 'error', message: cannotRent(app) } : { state: 'ready', data: savedFrom(r.ok, list) }
}

/** Where a choice is in its list: the same name with the same value. -1 when the list has none, or another one by that name. */
export const savedAt = (list: Saved[], v: Saved | null): number => (v ? list.findIndex((x) => x.name === v.name && JSON.stringify(x.value) === JSON.stringify(v.value)) : -1)

/**
 * Fills what the answers leave open with the first choice: the card, the saved prompt, config and test set, the model. One that was
 * chosen from `before` (the lists as they were) and has been saved again in its app since is taken as it is now. One that
 * came from an older run ("Use these settings again") stays as that run had it. One its app no longer has stays too, and
 * the screen says so.
 */
export function fillDefaults(a: Answers, facts: Facts | null, lists: Lists, before: Lists = lists): Answers {
  let next = a
  const set = (change: Partial<Answers>): void => {
    next = { ...next, ...change }
  }
  if (facts && facts.gpus.length > 0 && !facts.gpus.some((g) => g.uuid === a.gpu)) set({ gpu: facts.gpus[0].uuid })
  const pickFirst = (id: ListId, key: 'prompt' | 'captionModel' | 'config' | 'prompts'): void => {
    const l = lists[id]
    if (l.state !== 'ready' || l.data.length === 0) return
    const have = next[key]
    const old = before[id]
    const same = (x: Saved): boolean => x.name === have?.name && JSON.stringify(x.value) === JSON.stringify(have.value)
    const fromList = !!have && old.state === 'ready' && old.data.some(same)
    if (have && (!fromList || l.data.some(same))) return
    const now = have ? l.data.find((x) => x.name === have.name) : l.data[0]
    if (now) set({ [key]: now } as Partial<Answers>)
  }
  pickFirst('caption', 'prompt')
  pickFirst('model', 'captionModel')
  // (the same model under a new name)
  const { model } = lists
  const kept = next.captionModel
  if (model.state === 'ready' && kept && savedAt(model.data, kept) < 0) {
    const now = model.data.find((x) => JSON.stringify(x.value) === JSON.stringify(kept.value))
    if (now) set({ captionModel: now })
  }
  pickFirst('train', 'config')
  pickFirst('test', 'prompts')
  return next
}

export interface Problem {
  /** The step of the set-up it belongs to. */
  step: SetupId | 'name'
  text: string
  /** `stop` keeps Start off; `note` is only said. */
  level: 'stop' | 'note'
  /** About this PC or an app (not installed, no saved prompts), not about what the user typed: the card says it. */
  env?: true
}

const hasControl = (s: string): boolean => [...s].some((c) => c.charCodeAt(0) < 32 || c.charCodeAt(0) === 127)

/** Why the name is not good, or null. */
export function nameProblem(name: string): string | null {
  if (name === '') return 'Give the workflow a name.'
  return nameOk(name) ? null : 'Use letters, digits, _ and -, up to 64, starting with a letter or digit.'
}

/** Why the trigger word is not good, or null. */
export function triggerProblem(t: string): string | null {
  if (t.trim() === '') return 'Type the trigger word.'
  return t.length > 100 || hasControl(t) ? 'The trigger word is 1 to 100 characters, with no control characters.' : null
}

export function websiteProblem(v: string): string | null {
  if (v.trim() === '') return 'Type the address of the website.'
  try {
    const u = new URL(v.trim())
    return (u.protocol === 'https:' || u.protocol === 'http:') && u.username === '' && u.password === '' ? null : 'The address starts with https:// or http://.'
  } catch {
    return 'That is not a web address. It looks like https://example.com/gallery.'
  }
}

export type FieldId = 'name' | 'website' | 'folder' | 'most' | 'trigger' | 'fewest' | 'flaggedPercent' | 'strengths' | RentField
/** The boxes of the machine that may be rented: `rent` for the training, `captionRent` for captioning. */
export type RentSet = 'rent' | 'captionRent'
type RentPart = 'Price' | 'Hours' | 'Disk' | 'Data' | 'Look'
export type RentField = `${RentSet}${RentPart}`
export const rentFields = (set: RentSet): RentField[] => (['Price', 'Hours', 'Disk', 'Data', 'Look'] as const).map((part): RentField => `${set}${part}`)

/** What is wrong with each box the user fills, by box. The screen shows one only when the box is not empty (or is a number). */
export function fieldProblems(a: Answers): Partial<Record<FieldId, string>> {
  const out: Partial<Record<FieldId, string>> = {}
  const put = (k: FieldId, v: string | null): void => {
    if (v) out[k] = v
  }
  put('name', nameProblem(a.name))
  if (a.source === 'website') put('website', websiteProblem(a.website))
  else if (!a.folder) out.folder = 'Choose the folder with the pictures.'
  if (wholeIn(a.most, 1, 5000) === null) out.most = 'Most pictures is a whole number from 1 to 5000.'
  put('trigger', triggerProblem(a.trigger))
  if (wholeIn(a.fewest, 1, 5000) === null) out.fewest = 'Fewest pictures is a whole number from 1 to 5000.'
  if (numberIn(a.flaggedPercent, 0, 100) === null) out.flaggedPercent = 'Captions with a problem is a number from 0 to 100.'
  if (parseStrengths(a.strengths) === null) out.strengths = 'Strengths are 1 to 10 numbers above 0 and up to 2, such as 0.6, 0.8, 1.0.'
  const rent = (set: RentSet): void => {
    const r = a[set]
    if (!numberIn(r.price, 0, 100)) out[`${set}Price`] = 'Highest price is a number above 0, up to 100.'
    if (!numberIn(r.hours, 0, 168)) out[`${set}Hours`] = 'Longest is a number of hours above 0, up to 168.'
    if (wholeIn(r.disk, 1, 10_000) === null) out[`${set}Disk`] = 'Disk is a whole number from 1 to 10000.'
    if (numberIn(r.data, 0, 1000) === null) out[`${set}Data`] = 'Most for data is a number from 0 to 1000.'
    if (numberIn(r.look, 0, 168) === null) out[`${set}Look`] = 'Keep looking for is a number of hours from 0 to 168.'
  }
  if (a.captionOn === 'vast') rent('captionRent')
  if (a.trainOn === 'vast') rent('rent')
  return out
}

/** What is missing or wrong, in the order of the steps. `facts` and the lists may still be loading: that is not a problem yet. */
export function problemsOf(a: Answers, facts: Facts | null, lists: Lists): Problem[] {
  const out: Problem[] = []
  const stop = (step: Problem['step'], text: string, env?: true): void => void out.push({ step, text, level: 'stop', ...(env ? { env } : {}) })
  const f = fieldProblems(a)

  const app = (step: SetupId, id: string, kind: string): void => {
    if (!facts) return
    const x = facts.apps[id]
    if (!x || !x.installed) stop(step, `${appName(id)} is not installed.`, true)
    else if (!x.kinds.includes(kind)) stop(step, `${appName(id)} is too old for workflows. Update it first.`, true)
  }
  const list = (step: SetupId, id: ListId, have: Saved | null): void => {
    const l = lists[id]
    if (l.state === 'error') stop(step, l.message, true)
    else if (l.state === 'ready') {
      if (l.data.length === 0) stop(step, `${appName(LISTS[id].app)} has no ${LISTS[id].what} yet. Save one there first.`, true)
      else if (!have) stop(step, 'Choose one from the list.')
    }
  }

  app('collect', JOBS.collect.app, JOBS.collect.kind)
  if (f.website) stop('collect', f.website)
  if (f.folder) stop('collect', f.folder)
  if (f.most) stop('collect', f.most)

  app('prepare', JOBS.prepare.app, JOBS.prepare.kind)

  app('caption', JOBS.caption.app, JOBS.caption.kind)
  list('caption', 'caption', a.prompt)
  if (f.trigger) stop('caption', f.trigger)
  // (with two boxes of the same names, the line beside Start says which is meant)
  const both = a.captionOn === 'vast' && a.trainOn === 'vast'
  const rent = (step: SetupId, set: RentSet, what: string): void => {
    for (const id of rentFields(set)) if (f[id]) stop(step, both ? `${what}: ${f[id]}` : f[id])
  }
  if (a.captionOn === 'vast') {
    const no = noCaptionVast(facts, lists)
    if (no) stop('caption', `${no} Or choose This PC for captioning.`, true)
    // (also one from an earlier run: the Captioner takes only what its list has now)
    else if (lists.model.state === 'loading') stop('caption', 'The list of models is still being read.')
    else if (!a.captionModel) stop('caption', 'Choose a model from the list.')
    else if (lists.model.state === 'ready' && savedAt(lists.model.data, a.captionModel) < 0) stop('caption', 'The model of that run is not in the list any more. Choose one from the list.')
    rent('caption', 'captionRent', 'Captioning')
  }

  app('check', JOBS.check.app, JOBS.check.kind)
  if (f.fewest) stop('check', f.fewest)
  if (f.flaggedPercent) stop('check', f.flaggedPercent)

  app('train', JOBS.train.app, JOBS.train.kind)
  list('train', 'train', a.config)
  if (a.trainOn === 'vast') {
    const no = noVast(facts)
    if (no) stop('train', `${no} Or choose This PC for the training.`, true)
    rent('train', 'rent', 'Training')
  }
  if (f.name) stop('name', f.name)

  app('test', JOBS.test.app, JOBS.test.kind)
  list('test', 'test', a.prompts)
  if (f.strengths) stop('test', f.strengths)
  if (a.references.length > 100) stop('test', 'Use at most 100 reference folders.')

  if (facts && facts.gpus.length === 0) out.push({ step: 'caption', text: 'No NVIDIA graphics card was found on this PC. The steps that need one will say so when they start.', level: 'note', env: true })
  return out
}

/** The first problem that keeps Start off. */
export const firstStop = (p: Problem[]): Problem | null => p.find((x) => x.level === 'stop') ?? null

export const cropText = (crop: string): string => {
  const c = crop.trim()
  return c === '' ? 'Whole picture' : c === 'person' ? 'Around a person' : `Around ${c}`
}

const promptCount = (s: Saved | null): string => {
  if (!s) return 'Not chosen'
  const v = asObj(s.value)
  return Array.isArray(v.prompts) ? `${v.prompts.length} prompt${v.prompts.length === 1 ? '' : 's'}` : s.name
}

export interface SetupLook {
  id: SetupId
  n: number
  name: string
  /** Under the node of the path. */
  value: string
  /** On the ticket. */
  ticket: string
  /** Something in it keeps Start off. */
  bad: boolean
}

/** The eight steps of the set-up with what each is set to now. */
export function setupSteps(a: Answers, problems: Problem[]): SetupLook[] {
  const bad = (id: SetupId): boolean => problems.some((p) => p.level === 'stop' && (p.step === id || (id === 'train' && p.step === 'name')))
  const looks = a.lookAfterCollect && a.lookAfterCaption ? 'Twice' : a.lookAfterCollect || a.lookAfterCaption ? 'Once' : 'Off'
  const looksTicket = a.lookAfterCollect && a.lookAfterCaption ? 'Pictures, captions' : a.lookAfterCollect ? 'Pictures' : a.lookAfterCaption ? 'Captions' : 'None'
  const placeOf = (on: Answers['trainOn']): string => (on === 'vast' ? 'vast.ai' : 'This PC')
  const place = placeOf(a.trainOn)
  const rows: [SetupId, string, string, string][] = [
    ['collect', 'Collect', a.source === 'website' ? 'A website' : 'A folder', a.source === 'website' ? 'A website' : 'A folder'],
    ['look', 'Review', looks, looksTicket],
    ['prepare', 'Prepare', cropText(a.cropAround), cropText(a.cropAround)],
    ['caption', 'Caption', placeOf(a.captionOn), placeOf(a.captionOn)],
    ['check', 'Check', `${a.fewest.trim() || '?'} or more`, `${a.fewest.trim() || '?'} or more`],
    ['train', 'Train', place, place],
    ['test', 'Test', promptCount(a.prompts), place],
    ['finish', 'Finish', 'One page', 'One page']
  ]
  return rows.map(([id, name, value, ticket], i) => ({ id, n: i + 1, name, value, ticket, bad: bad(id) }))
}
