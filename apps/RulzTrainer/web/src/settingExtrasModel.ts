// The readouts and shortcuts beside Train settings (parity release 4.105.0, slice K; docs/new-ui-contract.md, "Parity
// release: Train readouts"): which extra sits after which setting, the shapes of `GET /api/v1/train/extras`, and the
// writes the shortcut buttons make. Pure helpers; the components are in SettingExtras.tsx.
import { draftStore } from './trainData'

export const EXTRAS_URL = '/api/v1/train/extras'
/** How long the page waits after the draft changes before it asks again (typing in a box changes the draft often). */
export const EXTRAS_WAIT_MS = 350

export type ExtraKind = 'steps' | 'alpha' | 'clean' | 'sample' | 'still' | 'edit'
/** The readouts the server works out one by one (`?parts=`). */
export type ExtraPart = 'steps' | 'alpha' | 'clean' | 'sample' | 'edit'

/**
 * The settings an extra sits after: the first one a card shows (the same rule as the helper buttons), so an extra is
 * drawn once, and only in the card that has one. The classic page draws each under or beside these.
 */
export const EXTRA_ANCHORS: Record<ExtraKind, string[]> = {
  steps: ['steps'],
  alpha: ['lr_alpha_scale', 'learning_rate'],
  clean: ['clean_share'],
  sample: ['sample_downscale', 'sample_width'],
  still: ['still_lora_blocks', 'still_lora_targets'],
  edit: ['datasets']
}

/** The order the extras are drawn in when one setting holds several (none does today). */
const ORDER: ExtraKind[] = ['steps', 'alpha', 'clean', 'sample', 'still', 'edit']

/** The extras that sit after the setting `itemId` in a card that shows `shown` (the ids of its settings, in order). */
export function extrasAfter(itemId: string, shown: string[]): ExtraKind[] {
  return ORDER.filter((k) => EXTRA_ANCHORS[k].find((a) => shown.includes(a)) === itemId)
}

export interface CleanPreset {
  id: string
  label: string
  value: string
  tip: string
}

export interface Presets {
  clean: CleanPreset[]
  /** The MiniMax-H3-Image Likeness button: sets several settings, shown for that family only. */
  h3_likeness: { label: string; tip: string; note: string; family: string; set: Record<string, unknown> } | null
  still: { targets: string[]; tip: string }
}

export interface Extras {
  id: string
  rev: number
  family: string | null
  steps?: string
  alpha?: { text: string; warn: boolean } | null
  clean?: string
  sample?: string
  /** The note under the datasets when a ticked one has a control folder (edit training); null when there is none. */
  edit?: { text: string; warn: boolean } | { error: string } | null
  presets: Presets
}

/** The classic page words these two as a plain hint; they are the ones that say the schedule cannot be used. */
export function cleanIsProblem(text: string): boolean {
  return text.startsWith('Check the clean-end share') || text.startsWith('This model has no reference timestep recipe')
}

/** What "Feed-forward only" writes. */
export function stillFeedForward(presets: Presets): [string, unknown][] {
  return [['still_lora_targets', [...presets.still.targets]]]
}

/** What "Clear" writes: no layers and no blocks, so photos train what clips train. */
export function stillClear(): [string, unknown][] {
  return [['still_lora_targets', []], ['still_lora_blocks', '']]
}

/** What "H3 Image likeness" writes, in the classic order (the recipe's own: the schedule, then the optimizer and what hangs on it). */
export function likenessWrites(set: Record<string, unknown>): [string, unknown][] {
  return Object.entries(set).map(([k, v]) => [k, Array.isArray(v) ? [...v] : v])
}

/** Writes through the draft's store, as a typed value would go (one PATCH after the other, in this order). */
export function writeAll(writes: [string, unknown][]): void {
  for (const [k, v] of writes) draftStore.set(k, v)
}
