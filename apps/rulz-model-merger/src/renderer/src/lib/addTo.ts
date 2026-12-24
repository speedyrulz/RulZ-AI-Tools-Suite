// Pure helpers for "Add to this sweep" (no React, no IPC): what the dialog holds, what it sends, and what it says.
import { GRID_ASK_CELLS, GRID_MAX_PROMPTS, GRID_MAX_SEEDS, GRID_MAX_VALUES, isFileAxis, loraFileLabels, type GridJob } from '@shared/grid'
import { ADD_TWO_CARDS, seedsOf, type GridAddChanges, type GridAddPlan } from '@shared/gridAdd'
import {
  activePrompts,
  cellsDone,
  estimateSweep,
  estimateText,
  formatDate,
  formatValues,
  loraFilesError,
  modelsError,
  parseValues,
  promptsError,
  seedsError,
  validSeed,
  valuesError
} from './grid'
import { ZOOM_RUNNING } from './zoom'

export const ADD_TEXT = 'This starts a new sweep. Images that exist already are copied into it with their stars, and only the others are made. This sweep stays as it is.'
export const ADD_SAME_TEXT = 'The workflow, the negative prompt and all other settings are those of this sweep, not what the Merge and Sweep pages show now. Scores and Blind pick votes are not copied.'
export const ADD_NO_IMAGE = 'This sweep has no image that could be copied. Reopen it from History and start it as a new sweep.'
export const ADD_CHANGE = 'Add or remove something first.'
export const ADD_ONE_SEED = 'A sweep with several prompts has one seed. Leave one prompt to add seeds.'
export const ADD_ONE_PROMPT = 'A sweep with several seeds has one prompt. Leave one seed to add prompts.'

/** What the new sweep would have, as it is edited. `values` for numbers across, `files` for a sweep over files. */
export interface AddDraft {
  values: number[]
  files: string[]
  valuesY: number[]
  prompts: string[]
  seeds: number[]
}
/** Text in the fields that was not added yet. */
export interface AddTyped {
  values: string
  valuesY: string
  prompt: string
  seed: string
}
export const NOTHING_TYPED: AddTyped = { values: '', valuesY: '', prompt: '', seed: '' }

export function draftOf(job: GridJob): AddDraft {
  const { axis, axisY, prompts } = job.request
  const isFiles = isFileAxis(axis.kind)
  return {
    values: isFiles ? [] : axis.values.slice(),
    files: isFiles ? ((axis.kind === 'modelFile' ? axis.models : axis.loraFiles) ?? []).slice() : [],
    valuesY: axisY?.values.slice() ?? [],
    prompts: prompts.slice(),
    seeds: seedsOf(job.request).slice()
  }
}

/** Only the lists that differ from the sweep's; everything else the main process takes from the saved sweep. */
export function changesOf(job: GridJob, draft: AddDraft): GridAddChanges {
  const was = draftOf(job)
  const differ = (k: keyof AddDraft): boolean => JSON.stringify(was[k]) !== JSON.stringify(draft[k])
  return Object.fromEntries((Object.keys(was) as Array<keyof AddDraft>).filter(differ).map((k) => [k, draft[k].slice()]))
}

export const isChanged = (job: GridJob, draft: AddDraft): boolean => Object.keys(changesOf(job, draft)).length > 0

/** Images of the sweep the draft describes. */
export const draftCells = (job: GridJob, d: AddDraft): number =>
  (isFileAxis(job.request.axis.kind) ? d.files : d.values).length * (job.request.axisY ? d.valuesY.length : 1) * Math.max(d.prompts.length, d.seeds.length)

/** `value` where it belongs in a list that goes up or down, else at the end. */
export function putValue(values: number[], value: number): number[] {
  const steps = values.slice(1).map((v, i) => v - values[i])
  const at = steps.every((s) => s >= 0) ? values.findIndex((v) => v > value) : steps.every((s) => s <= 0) ? values.findIndex((v) => v < value) : -1
  return at < 0 ? [...values, value] : [...values.slice(0, at), value, ...values.slice(at)]
}

/** The values with the typed ones, or why they cannot be added. */
export function addTypedValues(values: number[], text: string): { values: number[]; error: string | null } {
  const typed = parseValues(text)
  if (typed.error) return { values, error: typed.error }
  if (!typed.values.length) return { values, error: 'Type a value, or several with commas between them.' }
  let out = values
  for (const v of typed.values) {
    if (out.includes(v)) return { values, error: `${v} is in the list already.` }
    out = putValue(out, v)
  }
  return { values: out, error: null }
}

export function addTypedPrompt(prompts: string[], text: string): { prompts: string[]; error: string | null } {
  const [prompt] = activePrompts([text])
  if (!prompt) return { prompts, error: 'Type a prompt first.' }
  return prompts.includes(prompt) ? { prompts, error: 'This prompt is in the list already.' } : { prompts: [...prompts, prompt], error: null }
}

export function addTypedSeed(seeds: number[], text: string): { seeds: number[]; error: string | null } {
  const seed = Number(text.trim())
  if (!text.trim() || !validSeed(seed)) return { seeds, error: 'Type a whole number from 0 up.' }
  return seeds.includes(seed) ? { seeds, error: 'This seed is in the list already.' } : { seeds: [...seeds, seed], error: null }
}

/** What is wrong with the draft itself, or null; then the main process is not asked. */
export function draftProblem(job: GridJob, d: AddDraft): string | null {
  const { axis, axisY } = job.request
  const x = axis.kind === 'modelFile' ? modelsError(d.files) : axis.kind === 'loraFile' ? loraFilesError(d.files) : valuesError(axis.kind, formatValues(d.values))
  if (x) return axisY && !isFileAxis(axis.kind) ? `First setting: ${x}` : x
  const y = axisY ? valuesError(axisY.kind, formatValues(d.valuesY)) : null
  if (y) return `Second setting: ${y}`
  return promptsError(d.prompts) ?? seedsError(d.seeds) ?? (d.prompts.length > 1 && d.seeds.length > 1 ? ADD_ONE_SEED : null)
}

/** The labels of the columns of the draft ("0.5", or the names of the files). */
export function columnLabels(job: GridJob, d: AddDraft): string[] {
  // Model files are named like LoRA files here: with their folder when two have the same name.
  return isFileAxis(job.request.axis.kind) ? loraFileLabels(d.files) : d.values.map(String)
}

/** Why no more can be added to a list, or null. */
export const fullText = (n: number, max: number, what: string): string | null => (n >= max ? `The list is full (${max} ${what}).` : null)

/** Why each field is switched off, or null: nothing can be typed into it or added from it then. */
export function fieldsOff(d: AddDraft): Record<keyof AddTyped, string | null> {
  return {
    values: fullText(d.values.length, GRID_MAX_VALUES, 'values'),
    valuesY: fullText(d.valuesY.length, GRID_MAX_VALUES, 'values'),
    prompt: d.seeds.length > 1 && d.prompts.length > 0 ? ADD_ONE_PROMPT : fullText(d.prompts.length, GRID_MAX_PROMPTS, 'prompts'),
    seed: d.prompts.length > 1 && d.seeds.length > 0 ? ADD_ONE_SEED : fullText(d.seeds.length, GRID_MAX_SEEDS, 'seeds')
  }
}

/** Why "Add to this sweep" is off, or null. */
export function addOffReason(grids: GridJob[], job: GridJob): string | null {
  if (grids.some((g) => g.status === 'running')) return ZOOM_RUNNING
  if (job.lanes || job.request.twoGpus) return ADD_TWO_CARDS
  return cellsDone(job) === 0 ? ADD_NO_IMAGE : null
}

const images = (n: number): string => `${n} ${n === 1 ? 'image' : 'images'}`

/** "Of the 12 images, 9 are copied and 3 are made. About 20 s (...)." */
export function planText(grids: GridJob[], job: GridJob, plan: GridAddPlan): string {
  const make = plan.cells - plan.reused
  const text = `Of the ${images(plan.cells)}, ${plan.reused} ${plan.reused === 1 ? 'is' : 'are'} copied and ${make} ${make === 1 ? 'is' : 'are'} made.`
  if (make === 0) return text
  // The source has the same workflow, so its times fit best.
  const time = estimateSweep([job], make) ?? estimateSweep(grids, make)
  return time ? `${text} ${estimateText(time)}.` : text
}

/** The question of a big sweep, as the Sweep page asks it, or null. */
export const bigText = (cells: number): string | null => (cells > GRID_ASK_CELLS ? `Yes, make a big sweep of ${cells} images` : null)

/** Why Start of the dialog is off, or null. */
export function addStartReason(s: {
  grids: GridJob[]
  job: GridJob
  draft: AddDraft
  typed: AddTyped
  plan: GridAddPlan | null
  checking: boolean
  starting: boolean
  busy: boolean
  ticks: string[]
  big: boolean
}): string | null {
  if (s.starting) return 'The images are being copied.'
  if (s.busy) return 'Another sweep is being started.'
  if (s.grids.some((g) => g.status === 'running')) return ZOOM_RUNNING
  // Text in a field that is switched off can be neither added nor cleared, so it does not count.
  const off = fieldsOff(s.draft)
  if ((Object.keys(off) as Array<keyof AddTyped>).some((k) => off[k] === null && s.typed[k].trim() !== '')) return 'Something you typed was not added yet. Press its Add button, or clear the field.'
  const problem = draftProblem(s.job, s.draft)
  if (problem) return problem
  if (!isChanged(s.job, s.draft)) return ADD_CHANGE
  if (s.checking) return 'The sweep is being checked.'
  if (!s.plan) return 'The sweep could not be checked.'
  if (s.plan.blocks.length) return 'See above why this cannot be done now.'
  if (s.plan.confirms.some((c) => !s.ticks.includes(c.code)) || (bigText(s.plan.cells) && !s.big)) return 'Tick every box above first.'
  return null
}

/** Said on Results about a sweep that was made this way, or null. */
export function addedText(job: GridJob, grids: GridJob[]): string | null {
  // None: the app stopped before the images were copied.
  if (!job.continuedFrom?.reused) return null
  const { id, reused } = job.continuedFrom
  const source = grids.find((g) => g.id === id)
  return `Made from ${source ? `the sweep of ${formatDate(source.createdAt)}` : 'an earlier sweep'} with Add to this sweep: ${images(reused)} ${reused === 1 ? 'was' : 'were'} copied from it.`
}
