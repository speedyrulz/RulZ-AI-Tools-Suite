import {
  MAX_SEED,
  TEST_CONFIRM_CELLS,
  TEST_MAX_CELLS,
  type CheckpointGroup,
  type Family,
  type GpuChoice,
  type Job,
  type JobSettings,
  type LoraInfo,
  type PromptSet,
  type RecipeSummary,
  type ServerConfig,
  type ServerStatus,
  type TestAxis,
  type TestSpec,
  type TestStatus
} from '@shared/types'
import type { RentalView } from '@shared/rental'
import type { ExtendPreview } from '@shared/testExtend'
import { choicesFor, clampStrength, hasParam, onlineServerIds, visibleParams, findVariant } from './create'
import { isRentalId, rentalAlive } from './rental'
import { splitFile } from './format'

// Pure logic of the Test page: turns what the user chose into a TestSpec, and the small rules around it.

export type TestMode = 'strength' | 'checkpoints' | 'xy'

export const MODE_LABELS: Record<TestMode, string> = {
  strength: 'Strength sweep',
  checkpoints: 'Checkpoint compare',
  xy: 'X/Y grid'
}

export const DEFAULT_STRENGTHS = [0, 0.25, 0.5, 0.75, 1, 1.25]
export const MAX_TEST_SEEDS = 16
export const MAX_NAME = 80

// ---------------------------------------------------------------------------------------------
// Small parsers
// ---------------------------------------------------------------------------------------------
/** Numbers typed as '0, 0.5 1' (commas, spaces or semicolons). Anything that is not a number is left out. */
export function parseNumberList(text: string, opts: { min?: number; max?: number; integer?: boolean } = {}): number[] {
  const out: number[] = []
  for (const part of text.split(/[\s,;]+/)) {
    if (!part) continue
    let n = Number(part)
    if (!Number.isFinite(n)) continue
    if (opts.integer) n = Math.round(n)
    if (opts.min !== undefined) n = Math.max(opts.min, n)
    if (opts.max !== undefined) n = Math.min(opts.max, n)
    // Not for whole numbers: a seed times 1000 is past what a number holds exactly, so it would come back changed.
    if (!opts.integer) n = Math.round(n * 1000) / 1000
    if (!out.includes(n)) out.push(n)
  }
  return out
}

/** Adds numbers to a list without duplicates. */
export function addNumbers(list: number[], more: number[]): number[] {
  const out = [...list]
  for (const n of more) if (!out.includes(n)) out.push(n)
  return out
}

/** Prompt lines of the set editor: one per line, blank lines dropped. */
export function parsePromptLines(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
}

/** The set to select after a save: the one being edited, else the set whose id was not in the list before (two sets
 *  may have the same name, so the name does not tell). Empty when there is none. */
export function savedPromptSetId(before: string[], after: PromptSet[], editingId: string): string {
  if (editingId) return after.some((p) => p.id === editingId) ? editingId : ''
  const known = new Set(before)
  return after.find((p) => !known.has(p.id))?.id ?? ''
}

/** Why a prompt set cannot be saved, or null. */
export function promptSetProblem(name: string, prompts: string[]): string | null {
  if (!name.trim()) return 'Give the set a name.'
  if (prompts.length === 0) return 'Write at least one prompt, one per line.'
  if (prompts.length > 50) return `A set holds at most 50 prompts (this one has ${prompts.length}).`
  const long = prompts.findIndex((p) => p.length > 4000)
  if (long >= 0) return `Prompt ${long + 1} is longer than 4000 characters.`
  return null
}

// ---------------------------------------------------------------------------------------------
// Axes
// ---------------------------------------------------------------------------------------------
export type AxisKind = 'loraFile' | 'loraStrength' | 'variant' | 'steps' | 'guidance' | 'sampler' | 'seed' | 'promptReplace'

export const AXIS_LABELS: Record<AxisKind, string> = {
  loraFile: 'LoRA file',
  loraStrength: 'LoRA strength',
  variant: 'Model variant',
  steps: 'Steps',
  guidance: 'Guidance',
  sampler: 'Sampler',
  seed: 'Seed',
  promptReplace: 'Prompt find and replace'
}

export const AXIS_KINDS = Object.keys(AXIS_LABELS) as AxisKind[]

/** What the user is editing for one axis. One shape for every kind; buildAxis reads the fields its kind uses. */
export interface AxisDraft {
  kind: AxisKind
  /** Which LoRA of the base stack (loraFile, loraStrength). */
  loraIndex: number
  /** Numbers: strengths, steps, guidance, seeds. */
  numbers: number[]
  /** Variant ids, sampler names. */
  choices: string[]
  /** LoRA files; '' = no LoRA. */
  files: string[]
  find: string
  replacements: string[]
}

/** Why an axis kind cannot be chosen for these base settings, or null. */
export function axisUnavailable(kind: AxisKind, base: JobSettings | null, recipe: RecipeSummary | undefined): string | null {
  if (!base || !recipe) return 'Take settings first.'
  if (kind === 'loraFile' || kind === 'loraStrength') return base.loras.length === 0 ? 'The base settings have no LoRA.' : null
  if (kind === 'variant') return recipe.variants.length < 2 ? 'This recipe has one variant.' : null
  if (kind === 'steps' || kind === 'guidance' || kind === 'sampler') {
    const key = kind === 'steps' ? 'steps' : kind === 'guidance' ? 'guidance' : 'sampler'
    const shown = visibleParams(recipe, findVariant(recipe, base.variantId))
    if (!hasParam(shown, key)) return `The ${key} setting is not used by this variant.`
    if (kind === 'sampler' && choicesFor(hasParam(shown, key)!).length === 0) return 'No sampler names are known for this recipe.'
  }
  return null
}

export function availableAxisKinds(base: JobSettings | null, recipe: RecipeSummary | undefined): AxisKind[] {
  return AXIS_KINDS.filter((k) => axisUnavailable(k, base, recipe) === null)
}

function numberValue(v: string | number | undefined, fallback: number): number {
  const n = Number(v)
  return v !== undefined && v !== '' && Number.isFinite(n) ? n : fallback
}

export function newAxisDraft(kind: AxisKind, base: JobSettings | null, recipe: RecipeSummary | undefined): AxisDraft {
  const draft: AxisDraft = { kind, loraIndex: 0, numbers: [], choices: [], files: [], find: '', replacements: [''] }
  const v = base?.values ?? {}
  switch (kind) {
    case 'loraStrength':
      draft.numbers = [...DEFAULT_STRENGTHS]
      break
    case 'variant':
      draft.choices = recipe ? recipe.variants.map((x) => x.id) : []
      break
    case 'steps':
      draft.numbers = [numberValue(v.steps, 20)]
      break
    case 'guidance':
      draft.numbers = [numberValue(v.guidance, 1)]
      break
    case 'sampler':
      draft.choices = typeof v.sampler === 'string' && v.sampler ? [v.sampler] : []
      break
    case 'seed':
      draft.numbers = [numberValue(v.seed, 0)]
      break
    default:
      break
  }
  return draft
}

/** The axis for a draft, or the reason it is not ready. */
export function buildAxis(d: AxisDraft, base: JobSettings): { axis: TestAxis } | { error: string } {
  const label = AXIS_LABELS[d.kind]
  switch (d.kind) {
    case 'loraStrength': {
      if (d.loraIndex < 0 || d.loraIndex >= base.loras.length) return { error: 'Choose which LoRA of the base settings to change.' }
      if (d.numbers.length === 0) return { error: 'Add at least one strength.' }
      return { axis: { kind: 'loraStrength', loraIndex: d.loraIndex, values: d.numbers.map(clampStrength) } }
    }
    case 'loraFile': {
      if (d.loraIndex < 0 || d.loraIndex >= base.loras.length) return { error: 'Choose which LoRA of the base settings to change.' }
      if (d.files.length === 0) return { error: 'Pick at least one LoRA file.' }
      return { axis: { kind: 'loraFile', loraIndex: d.loraIndex, files: [...d.files] } }
    }
    case 'variant':
      return d.choices.length === 0 ? { error: 'Pick at least one model variant.' } : { axis: { kind: 'variant', variantIds: [...d.choices] } }
    case 'steps':
    case 'guidance':
    case 'seed':
      return d.numbers.length === 0 ? { error: `Add at least one value for ${label.toLowerCase()}.` } : { axis: { kind: d.kind, values: [...d.numbers] } }
    case 'sampler':
      return d.choices.length === 0 ? { error: 'Pick at least one sampler.' } : { axis: { kind: 'sampler', values: [...d.choices] } }
    case 'promptReplace':
      if (!d.find) return { error: 'Type the text to find in the prompt.' }
      if (d.replacements.length === 0) return { error: 'Add at least one replacement.' }
      return { axis: { kind: 'promptReplace', find: d.find, replacements: [...d.replacements] } }
  }
}

// ---------------------------------------------------------------------------------------------
// The spec
// ---------------------------------------------------------------------------------------------
export interface SpecInput {
  mode: TestMode
  /** Null until settings are taken. */
  base: JobSettings | null
  strength: { slot: number; values: number[] }
  checkpoints: { slot: number; files: string[]; includeNone: boolean }
  xy: { x: AxisDraft | null; y: AxisDraft | null }
  /** The chosen prompt set's prompts; none or empty = the base prompt. */
  prompts: string[]
  seeds: number[]
  gpu: GpuChoice
  /** The name the user typed; null = the default. */
  name: string | null
  loras: LoraInfo[]
  recipes: RecipeSummary[]
  /** For the default name. */
  now?: Date
}

export type SpecResult = { spec: TestSpec } | { error: string }

export function twoDigits(n: number): string {
  return String(n).padStart(2, '0')
}

export function dateStamp(d: Date): string {
  return `${d.getFullYear()}-${twoDigits(d.getMonth() + 1)}-${twoDigits(d.getDate())}`
}

export function loraDisplayName(file: string): string {
  return splitFile(file).name.replace(/\.safetensors$/i, '')
}

/** '<mode> · <LoRA or recipe> · <date>', at most 80 characters. */
export function defaultTestName(mode: TestMode, subject: string, now: Date): string {
  const text = `${MODE_LABELS[mode]} · ${subject} · ${dateStamp(now)}`
  return text.length <= MAX_NAME ? text : `${text.slice(0, MAX_NAME - 1).trimEnd()}…`
}

/** The base settings a checkpoint test really runs on: with no LoRA in the base, the first chosen file is added at 1.0. */
export function checkpointBase(base: JobSettings, files: string[], loras: LoraInfo[]): JobSettings {
  if (base.loras.length > 0) return base
  const first = files.find((f) => f !== '')
  if (!first) return base
  const info = loras.find((l) => l.file === first)
  return { ...base, loras: [{ file: first, strength: 1, triggers: [...(info?.triggers ?? [])] }] }
}

/** What the default test name is about: the LoRA under test, else the recipe. */
export function subjectFor(input: SpecInput): string {
  const { base } = input
  if (!base) return ''
  const recipeLabel = input.recipes.find((r) => r.id === base.recipeId)?.label ?? base.recipeId
  let loras = base.loras
  let slot = 0
  if (input.mode === 'strength') slot = input.strength.slot
  else if (input.mode === 'checkpoints') {
    loras = checkpointBase(base, input.checkpoints.files, input.loras).loras
    slot = input.checkpoints.slot
  }
  const lora = loras[Math.min(slot, loras.length - 1)]
  return lora ? loraDisplayName(lora.file) : recipeLabel
}

export function buildSpec(input: SpecInput): SpecResult {
  const { base } = input
  if (!base) return { error: 'Take the settings from Create first.' }
  const recipe = input.recipes.find((r) => r.id === base.recipeId)
  if (!recipe) return { error: `The recipe ${base.recipeId} is not installed any more.` }

  let effectiveBase = base
  let x: TestAxis
  let y: TestAxis | undefined

  if (input.mode === 'strength') {
    if (base.loras.length === 0) return { error: 'The base settings have no LoRA. Add one on the Create page, or use another kind of test.' }
    const slot = Math.min(input.strength.slot, base.loras.length - 1)
    const r = buildAxis({ ...newAxisDraft('loraStrength', base, recipe), loraIndex: slot, numbers: input.strength.values }, base)
    if ('error' in r) return r
    x = r.axis
  } else if (input.mode === 'checkpoints') {
    const files = input.checkpoints.includeNone ? ['', ...input.checkpoints.files] : [...input.checkpoints.files]
    if (!files.some((f) => f !== '')) return { error: 'Pick at least one LoRA file to compare.' }
    effectiveBase = checkpointBase(base, files, input.loras)
    const slot = Math.min(input.checkpoints.slot, effectiveBase.loras.length - 1)
    x = { kind: 'loraFile', loraIndex: slot, files }
  } else {
    if (!input.xy.x) return { error: 'Choose what to change across the columns.' }
    const rx = buildAxis(input.xy.x, base)
    if ('error' in rx) return { error: `Columns: ${rx.error}` }
    x = rx.axis
    if (input.xy.y) {
      // two different LoRAs of the stack may each have the same kind of axis (the main process allows that too)
      const otherLora = (input.xy.x.kind === 'loraStrength' || input.xy.x.kind === 'loraFile') && input.xy.y.loraIndex !== input.xy.x.loraIndex
      if (input.xy.y.kind === input.xy.x.kind && !otherLora) return { error: 'Columns and rows must change different things.' }
      const ry = buildAxis(input.xy.y, base)
      if ('error' in ry) return { error: `Rows: ${ry.error}` }
      y = ry.axis
    }
  }

  const seedVaries = x.kind === 'seed' || y?.kind === 'seed'
  const seeds = seedVaries ? [Number(base.values.seed ?? input.seeds[0] ?? 0)] : [...input.seeds]
  if (seeds.length < 1 || seeds.length > MAX_TEST_SEEDS) return { error: `Use between 1 and ${MAX_TEST_SEEDS} seeds.` }

  const name = (input.name ?? defaultTestName(input.mode, subjectFor(input), input.now ?? new Date())).trim()
  if (!name) return { error: 'Give the test a name.' }
  if (name.length > MAX_NAME) return { error: `The name is longer than ${MAX_NAME} characters.` }

  const spec: TestSpec = { name, base: effectiveBase, x, seeds, gpu: input.gpu }
  if (y) spec.y = y
  if (input.prompts.length > 0) spec.prompts = [...input.prompts]
  return { spec }
}

// ---------------------------------------------------------------------------------------------
// Set up again: a finished spec back into the form
// ---------------------------------------------------------------------------------------------
/** The prompt set choice that holds the prompts of the test being set up again (saved sets have other ids). */
export const TEST_PROMPTS_ID = 'from-test'

/** The prompts the chosen entry of the prompt set list stands for. */
export function promptsFor(sets: PromptSet[], id: string, testPrompts: string[] | null | undefined): string[] {
  if (id === TEST_PROMPTS_ID) return testPrompts ?? []
  return sets.find((p) => p.id === id)?.prompts ?? []
}

export function samePrompts(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((p, i) => p === b[i])
}

/** The draft an axis editor would hold to build this axis. A copy: editing it leaves the axis alone. */
export function draftFromAxis(axis: TestAxis, base: JobSettings, recipe: RecipeSummary | undefined): AxisDraft {
  const draft = newAxisDraft(axis.kind, base, recipe)
  switch (axis.kind) {
    case 'loraStrength':
      return { ...draft, loraIndex: axis.loraIndex, numbers: [...axis.values] }
    case 'loraFile':
      return { ...draft, loraIndex: axis.loraIndex, files: [...axis.files] }
    case 'variant':
      return { ...draft, choices: [...axis.variantIds] }
    case 'steps':
    case 'guidance':
    case 'seed':
      return { ...draft, numbers: [...axis.values] }
    case 'sampler':
      return { ...draft, choices: [...axis.values] }
    case 'promptReplace':
      return { ...draft, find: axis.find, replacements: [...axis.replacements] }
  }
}

/** The kind of test whose form holds this spec exactly. The two special kinds have no rows of their own, and
 *  Checkpoint compare can only put the column without the LoRA first; anything else is an X/Y grid. */
export function modeForSpec(spec: TestSpec): TestMode {
  if (!spec.y && spec.x.kind === 'loraStrength') return 'strength'
  if (!spec.y && spec.x.kind === 'loraFile' && spec.x.files.some((f) => f !== '') && spec.x.files.lastIndexOf('') <= 0) return 'checkpoints'
  return 'xy'
}

/** A name for the test that is run again. A default name is left to the page (it gets today's date); a name of the
 *  user's own gets '(again)', numbered until no test in the list has it. */
export function againName(old: string, taken: string[]): string | null {
  const isDefault = Object.values(MODE_LABELS).some((l) => old.startsWith(`${l} · `)) && /(\d{4}-\d{2}-\d{2}|…)$/.test(old)
  return isDefault ? null : numberedName(old, 'again', taken)
}

/** A name for the test that extends another one: never the old name, also not when that is a default one. */
export function extendedName(old: string, taken: string[]): string {
  return numberedName(old, 'extended', taken)
}

function numberedName(old: string, word: string, taken: string[]): string {
  const stem = old.replace(/ \((?:again|extended)(?: \d+)?\)$/, '')
  for (let n = 1; ; n++) {
    const suffix = n === 1 ? ` (${word})` : ` (${word} ${n})`
    const name = `${stem.slice(0, MAX_NAME - suffix.length).trimEnd()}${suffix}`
    if (!taken.includes(name)) return name
  }
}

// ---------------------------------------------------------------------------------------------
// Card (server) choice
// ---------------------------------------------------------------------------------------------
/** The owner's default: the online card whose name matches RTX 50xx (the 5060 Ti), else the first online one. */
export function defaultCard(servers: ServerConfig[], statuses: ServerStatus[]): GpuChoice {
  const online = onlineServerIds(servers, statuses)
  const byId = new Map(statuses.map((s) => [s.id, s]))
  const fifty = online.find((id) => /RTX\s*50/.test(byId.get(id)?.gpuName ?? ''))
  return fifty ?? online[0] ?? 'both'
}

/**
 * The card in effect: the user's choice when it is still usable, else the default. A rental that was chosen stays
 * chosen while it is only away (its connection is made again, or it is coming up: `rental`); a gone one falls back to
 * the default, an own card, and the Test page says so (stores/rentalChoice.ts).
 */
export function effectiveCard(choice: GpuChoice | null, servers: ServerConfig[], statuses: ServerStatus[], rental: RentalView | null = null): GpuChoice {
  const online = onlineServerIds(servers, statuses)
  if (choice && isRentalId(choice)) {
    return rentalAlive(rental, choice) ? choice : defaultCard(servers, statuses)
  }
  if (choice === 'both' && online.length > 0) return 'both'
  if (choice && choice !== 'both' && online.includes(choice)) return choice
  return defaultCard(servers, statuses)
}

// ---------------------------------------------------------------------------------------------
// Checkpoint groups
// ---------------------------------------------------------------------------------------------
export type GroupFit = 'fits' | 'unknown' | 'other'

/** 'fits': a file is known to be for this family; 'unknown': no file has a known family (shown with a note);
 *  'other': files are for another family only (hidden). */
export function groupFit(group: CheckpointGroup, loras: LoraInfo[], family: Family): GroupFit {
  const byFile = new Map(loras.map((l) => [l.file, l]))
  const known = group.files.map((f) => byFile.get(f.file)?.family).filter((f): f is Family => !!f)
  if (known.length === 0) return 'unknown'
  return known.includes(family) ? 'fits' : 'other'
}

export function visibleGroups(groups: CheckpointGroup[], loras: LoraInfo[], family: Family): { group: CheckpointGroup; fit: GroupFit }[] {
  return groups.map((group) => ({ group, fit: groupFit(group, loras, family) })).filter((g) => g.fit !== 'other')
}

/** Ticks or unticks a file; the ticked files stay in `order` (a group's ascending steps), others keep their place after. */
export function toggleFile(files: string[], file: string, order: string[]): string[] {
  if (files.includes(file)) return files.filter((f) => f !== file)
  const next = [...files, file]
  const rank = (f: string): number => {
    const i = order.indexOf(f)
    return i < 0 ? Number.MAX_SAFE_INTEGER : i
  }
  return next.map((f, i) => ({ f, i })).sort((a, b) => rank(a.f) - rank(b.f) || a.i - b.i).map((x) => x.f)
}

// ---------------------------------------------------------------------------------------------
// Count, estimate, progress
// ---------------------------------------------------------------------------------------------
export function needsConfirm(cells: number): boolean {
  return cells > TEST_CONFIRM_CELLS
}

export function tooMany(cells: number): boolean {
  return cells > TEST_MAX_CELLS
}

/** Average seconds one picture took on the queue lately (the last 30 finished jobs), or null when nothing is measured. */
export function measuredSecondsPerPicture(jobs: Job[]): number | null {
  const done = jobs
    .filter((j) => j.state === 'done' && j.startedAt !== undefined && j.finishedAt !== undefined)
    .sort((a, b) => (b.finishedAt ?? 0) - (a.finishedAt ?? 0))
    .slice(0, 30)
  if (done.length === 0) return null
  const total = done.reduce((sum, j) => sum + Math.max(0, ((j.finishedAt ?? 0) - (j.startedAt ?? 0)) / 1000), 0)
  return total / done.length
}

/** Seconds for `cells` pictures when `parallel` cards work at once, or null when unknown. */
export function estimateSeconds(cells: number, perPicture: number | null, parallel: number): number | null {
  if (perPicture === null || perPicture <= 0) return null
  return (cells * perPicture) / Math.max(1, parallel)
}

export function formatEstimate(seconds: number | null): string {
  if (seconds === null) return 'unknown'
  if (seconds < 90) return 'about 1 minute'
  const min = Math.round(seconds / 60)
  if (min < 90) return `about ${min} minutes`
  const h = seconds / 3600
  return `about ${h.toFixed(1)} hours`
}

export interface TestProgress {
  total: number
  done: number
  failed: number
  /** Cancelled, or gone from the library. */
  lost: number
  /** Not finished yet. */
  active: number
}

export function testProgress(status: TestStatus): TestProgress {
  const p: TestProgress = { total: status.cells.length, done: 0, failed: 0, lost: 0, active: 0 }
  for (const c of status.cells) {
    if (c.state === 'done') p.done++
    else if (c.state === 'failed') p.failed++
    else if (c.state === 'cancelled' || c.state === 'gone') p.lost++
    else p.active++
  }
  return p
}

/** A new random seed (0..MAX_SEED) that is not in the list. */
export function newTestSeed(existing: number[], rng: () => number = Math.random): number {
  for (let i = 0; i < 20; i++) {
    const n = Math.min(MAX_SEED, Math.floor(rng() * (MAX_SEED + 1)))
    if (!existing.includes(n)) return n
  }
  return Math.min(MAX_SEED, Math.max(0, ...existing) + 1)
}

// ---------------------------------------------------------------------------------------------
// Run button
// ---------------------------------------------------------------------------------------------
export type PreviewState =
  | { status: 'idle' }
  | { status: 'loading' }
  /** `extend`: the test takes over pictures of an older one. */
  | { status: 'ok'; cells: number; cols: string[]; rows: string[]; extend?: Pick<ExtendPreview, 'reused' | 'render' | 'why' | 'unknownDates'> }
  | { status: 'error'; message: string }

/** How many pictures Run puts in the queue. */
export function picturesToRender(p: PreviewState): number {
  return p.status !== 'ok' ? 0 : (p.extend?.render ?? p.cells)
}

/** Why Run is disabled, in plain words, or null when it can run. */
export function runBlocker(opts: { result: SpecResult; preview: PreviewState; onlineServers: number; running: boolean }): string | null {
  if (opts.running) return 'Starting the test'
  if ('error' in opts.result) return opts.result.error
  const p = opts.preview
  // a test of reused pictures alone needs no card
  const nothingToRender = p.status === 'ok' && p.extend?.render === 0
  if (opts.onlineServers === 0 && !nothingToRender) return 'No server is running. Start one with RulZ ComfyUI Launcher.'
  if (p.status === 'error') return p.message
  if (p.status !== 'ok') return 'Counting the pictures'
  if (p.cells < 1) return 'This test would make no pictures.'
  if (tooMany(p.cells)) return `This test would make ${p.cells} pictures. The most is ${TEST_MAX_CELLS}. Remove some values or seeds.`
  return null
}
