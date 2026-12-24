// "Try this LoRA": pure helpers for the button on a finished LoRA merge or extract (no React, no IPC).
import { DEFAULT_RECIPE, type MergeRecipe, type MergeSourceKind } from '@shared/merge'
import type { HistoryEntry } from '@shared/history'
import { extractVerifyView } from './extract'
import { LORA_FILE_OPTION, NO_AXIS_KEY, formatValues, generateValues } from './grid'
import { verifyLine } from './loraMerge'
import { splitName, suggestOutputName } from './merge'

/** The two kinds of job that save a LoRA. A History entry is one of these as it is. */
export type TryLoraEntry = Extract<HistoryEntry, { kind: 'loraMerge' | 'extract' }>

export const NO_LORA_FILE_TEXT = 'This job has no file in the LoRA folder.'
export const NOT_CONNECTED_TEXT = 'Connect to ComfyUI on the Server page first.'
export const NO_BASE_TEXT = 'Choose a base model.'
export const CHECKING_TEXT = 'Checking the server lists.'
/** Only said for a merged LoRA with a checkpoint: the sweep changes the image network strength, not the text encoder one.
 *  An extracted LoRA has no text encoder part. */
export const CLIP_PART_TEXT = 'If the LoRA also changes the text encoder, that part stays on in every column, also at 0.'

export interface TryLoraSource {
  /** Name below models/loras, or null when the job has none. */
  loraName: string | null
  /** The saved file's own check, when it failed or warned. */
  warning: { tone: 'warn' | 'danger'; text: string } | null
}

/** null: no button (the job has not finished). Saved entries may hold anything, so every field is checked. */
export function tryLoraSource(entry: TryLoraEntry): TryLoraSource | null {
  if (entry.job?.status !== 'done') return null
  const out = entry.job.output
  const loraName = typeof out?.loraName === 'string' && out.loraName ? out.loraName : null
  const verify = out?.verify && typeof out.verify.ok === 'boolean' ? out.verify : null
  let warning: TryLoraSource['warning'] = null
  if (verify && !verify.ok) {
    warning =
      entry.kind === 'extract'
        ? { tone: 'danger', text: extractVerifyView({ verify })!.text }
        : { tone: 'warn', text: verifyLine(verify).text }
  }
  return { loraName, warning }
}

/** The base the dialog opens with: an extract's own base model; for a merged LoRA the Merge page's model A, if set. */
export function tryLoraPrefill(entry: TryLoraEntry, merge: Pick<MergeRecipe, 'kind' | 'a'>): { kind: MergeSourceKind; base: string } {
  if (entry.kind !== 'extract') return { kind: merge.kind, base: merge.a }
  const r = entry.job.recipe
  return { kind: r?.kind === 'checkpoint' ? 'checkpoint' : 'diffusion', base: typeof r?.a === 'string' ? r.a : '' }
}

/** Saved names use "/", a Windows server lists sub-folders with "\", and the recipe check wants the server's own
 *  spelling. null when the list does not have the file. */
export function findListed(name: string, list: readonly string[]): string | null {
  if (!name) return null
  if (list.includes(name)) return name
  const norm = (n: string): string => n.replace(/\\/g, '/')
  const wanted = norm(name)
  return list.find((n) => norm(n) === wanted) ?? null
}

export function notListedText(what: 'file' | 'base model', name: string): string {
  return `The server does not list the ${what} ${name}. It may use another models folder than this app, or the file was deleted.`
}

export function replaceSentence(base: string, lora: string): string {
  const file = (n: string): string => splitName(n).file
  return `This replaces the merge on the Merge page with ${base ? file(base) : 'the base model'} + ${file(lora)} (Bake LoRAs).`
}

/** The merge of the sweep: the base with this one LoRA at strength 1. */
export function loraSweepRecipe(kind: MergeSourceKind, base: string, lora: string): MergeRecipe {
  const recipe: MergeRecipe = { ...DEFAULT_RECIPE, kind, mode: 'bake', a: base, blocks: {}, loras: [{ name: lora, strength: 1, clipStrength: 1 }] }
  return { ...recipe, outputName: suggestOutputName(recipe) }
}

/** The Sweep form fields the setup changes (and Undo restores). Everything else stays. */
export const LORA_SWEEP_FIELDS = ['axisKey', 'from', 'to', 'steps', 'valuesText', 'axisYKey', 'loraFileKey'] as const

export const LORA_SWEEP_FORM = {
  axisKey: 'lora:0',
  from: 0,
  to: 1,
  steps: 5,
  valuesText: formatValues(generateValues(0, 1, 5)),
  axisYKey: NO_AXIS_KEY,
  // The LoRA whose place the files took belonged to the merge that is replaced.
  loraFileKey: LORA_FILE_OPTION.key
}

export type LoraSweepForm = typeof LORA_SWEEP_FORM

export function pickSweepForm(g: LoraSweepForm): LoraSweepForm {
  return Object.fromEntries(LORA_SWEEP_FIELDS.map((k) => [k, g[k]])) as unknown as LoraSweepForm
}
