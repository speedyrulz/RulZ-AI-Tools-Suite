// The parts of a run, as the Train page names them in two places: the path across the top of Guided and the rows of the
// "Your run" ticket (docs/new-ui-contract.md, "The page (/app/train)"). Pure: a part's value is read from the draft's
// own values (never from the summary's text), and its state from the issues the page already counts per section.
import type * as Icons from './icons'
import { GUIDE_ICON, guidedSteps } from './guideModel'
import { emptyUses, optionLabel, type Layout, type SectionId } from './trainModel'
import type { Draft, GuideCatalog, Schema } from './trainTypes'

export type IconName = keyof typeof Icons
export type Tint = 'blue' | 'amber' | 'orange' | 'violet' | 'teal' | 'pink' | 'neutral'

/** A section's icon, its tint (the guide's section tints: the icon tile only), its short name and one line on what it holds. */
export const SECTION_LOOK: Record<SectionId, { icon: IconName; tint: Tint; short: string; about: string }> = {
  goal: { icon: 'Layers', tint: 'blue', short: 'Model', about: 'The model to train on and the files it needs.' },
  dataset: { icon: 'Image', tint: 'amber', short: 'Dataset', about: 'Your pictures, their sizes, crops and captions.' },
  training: { icon: 'Zap', tint: 'orange', short: 'Training', about: 'How long the run is, how fast it learns and how it fits in memory.' },
  adapter: { icon: 'SlidersHorizontal', tint: 'violet', short: 'Adapter', about: 'The kind of LoRA, its size and the layers it trains.' },
  likeness: { icon: 'Target', tint: 'teal', short: 'Likeness', about: 'References, regions and the probes that score the likeness.' },
  previews: { icon: 'Save', tint: 'pink', short: 'Saving', about: 'What is saved, how often, and the sample pictures.' },
  experiment: { icon: 'FlaskConical', tint: 'neutral', short: 'Experiment', about: 'Seeds, several runs as one set, and races between configurations.' },
  where: { icon: 'Cpu', tint: 'neutral', short: 'Where to run', about: 'The GPUs that do the work.' }
}

/** The parts the ticket always lists; Experiment and Where to run join them only while they hold an issue. */
const TICKET: SectionId[] = ['goal', 'dataset', 'training', 'adapter', 'likeness', 'previews']

export type PartState = 'ok' | 'warn'
export type Counts = Record<string, { changed: number; issues: number }>

export interface Part {
  id: SectionId
  name: string
  /** What the part is set to now, in a few words; '' when the draft does not say. */
  value: string
  state: PartState
}

export interface PathStep {
  /** 'what', a section id, or 'extras': the `data-step` of the card it leads to. */
  id: string
  n: number
  name: string
  value: string
  state: PartState
  icon: IconName
  tint: Tint
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
/** The last name of a folder path, with either kind of slash. */
export const folderName = (p: string): string => p.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || p
const count = (n: number, one: string, many: string) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

/** True while the draft has a datasets list and it is empty: the one thing a new run always needs first. */
export function noDataset(draft: Draft): boolean {
  const ds = draft.values.datasets
  return Array.isArray(ds) && ds.length === 0
}

/** The draft with each emptied number box as the default that the run uses, so a part does not read as if it were not set. */
export function filledDraft(draft: Draft, schema: Schema | null): Draft {
  return { ...draft, values: Object.fromEntries(Object.entries(draft.values).map(([k, v]) => [k, v ?? emptyUses(k, schema) ?? v])) }
}

/** A part's value now. Each line reads the controls the form has today and says nothing when one is not there. */
export function partValue(id: SectionId, draft: Draft, cat?: GuideCatalog | null): string {
  const v = draft.values
  const f = draft.fields
  switch (id) {
    case 'goal': {
      if (text(v.model_preset)) return optionLabel(f.model_preset?.options, v.model_preset)
      return text(v.model_path) ? folderName(text(v.model_path)) : ''
    }
    case 'dataset': {
      const ds = v.datasets
      if (!Array.isArray(ds)) return ''
      if (ds.length === 0) return 'Not picked yet'
      if (ds.length > 1) return count(ds.length, 'folder', 'folders')
      const one = ds[0] as unknown
      const path = typeof one === 'string' ? one : text((one as { path?: unknown } | null)?.path)
      return path ? folderName(path) : '1 folder'
    }
    case 'training': {
      const steps = num(v.steps)
      return steps == null ? '' : count(steps, 'step', 'steps')
    }
    case 'adapter': {
      const out: string[] = []
      if (v.network_type != null && v.network_type !== '') out.push(optionLabel(f.network_type?.options, v.network_type))
      const rank = num(v.lora_rank)
      if (rank != null && f.lora_rank?.visible !== false) out.push(`rank ${rank}`)
      return out.join(', ')
    }
    case 'likeness': {
      const g = draft.guide
      if (g?.set_up && g.goal === 'character') {
        const focus = cat?.focuses.find((x) => x.id === g.focus)
        if (focus) return focus.title
      }
      const every = num(v.probe_every)
      if (every == null) return ''
      if (every <= 0) return 'No probes'
      // (steps, the usual, read as the bare number; epochs say so)
      return v.probe_every_unit === 'epochs' ? `Probes every ${count(every, 'epoch', 'epochs')}` : `Probes every ${every.toLocaleString('en-US')}`
    }
    case 'previews': {
      const every = num(v.save_every)
      if (every == null || every <= 0) return ''
      const epochs = v.save_every_unit === 'epochs'
      return `Every ${count(every, epochs ? 'epoch' : 'step', epochs ? 'epochs' : 'steps')}`
    }
    case 'experiment':
      return draft.run_as?.mode === 'seeds' ? 'Several seeds' : 'One run'
    default:
      return ''
  }
}

const stateOf = (id: SectionId, draft: Draft, counts: Counts): PartState => ((counts[id]?.issues ?? 0) > 0 || (id === 'dataset' && noDataset(draft)) ? 'warn' : 'ok')

/** The ticket's rows: one per part of the run, with a tick or an amber mark. */
export function runParts(draft: Draft, layout: Layout, counts: Counts, cat?: GuideCatalog | null): Part[] {
  return layout.sections
    .filter((s) => TICKET.includes(s.id) || (counts[s.id]?.issues ?? 0) > 0)
    .map((s) => ({ id: s.id, name: SECTION_LOOK[s.id].short, value: partValue(s.id, draft, cat), state: stateOf(s.id, draft, counts) }))
}

/** How many experimental extras of the Guide are switched on. */
export function extrasOn(draft: Draft): number {
  return Object.values(draft.guide?.extras ?? {}).filter((e) => e.shown && e.on).length
}

/**
 * The Guided path: the goal, one step per section that has Guided settings (the cards the view draws, in their order and
 * with their numbers), then the extras. Start is not a step: the page adds its flag from the gate.
 */
export function pathSteps(draft: Draft, layout: Layout, counts: Counts, cat: GuideCatalog): PathStep[] {
  const g = draft.guide
  const goal = cat.goals.find((x) => x.id === g?.goal)
  const out: PathStep[] = [{
    id: 'what', n: 1, name: 'What', value: g?.set_up ? goal?.title ?? g.goal : 'Not picked yet', state: 'ok',
    icon: (goal && GUIDE_ICON[goal.icon]) || 'User', tint: 'neutral'
  }]
  for (const s of guidedSteps(layout, draft)) {
    const look = SECTION_LOOK[s.id]
    out.push({ id: s.id, n: out.length + 1, name: look.short, value: partValue(s.id, draft, cat), state: stateOf(s.id, draft, counts), icon: look.icon, tint: look.tint })
  }
  const on = extrasOn(draft)
  out.push({ id: 'extras', n: out.length + 1, name: 'Extras', value: on ? `${on} on` : 'None', state: 'ok', icon: 'FlaskConical', tint: 'neutral' })
  return out
}
