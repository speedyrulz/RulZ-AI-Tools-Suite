// The shapes of the Train page's routes (docs/new-ui-contract.md, "Phase 3, release 2: Train with All settings", as built).

export type ControlKind =
  | 'number' | 'text' | 'textarea' | 'select' | 'radio' | 'switch' | 'checkbox' | 'datasets' | 'race_rows' | 'merge_rows' | 'file' | 'folder'

/** One member of a race row's `settings` (schema `controls.race_configs.rows_of.settings`). */
export type RaceSettingSpec =
  | { control: true }
  | { type: 'number' | 'switch' | 'text'; label?: string }
  | { type: 'numbers'; label?: string }
  | { type: 'names'; label?: string; choices?: string[] }

/** A row editor's members (`rows_of`): race rows have `name` and `settings`, Merge LoRAs rows `path`, `strength` and `expert`. */
export interface RowsOf {
  name?: { kind?: string; label?: string }
  settings?: Record<string, RaceSettingSpec>
  path?: { kind?: string; label?: string }
  strength?: { kind?: string; label?: string; min?: number; max?: number; step?: number }
  expert?: { kind?: string; label?: string; option_pairs?: [string, string][] }
}

export interface ControlSpec {
  kind: ControlKind
  label?: string
  min?: number
  max?: number
  step?: number
  /** Not in the contract: a unit shown inside the box. Kept for the fixtures' sake; the server sends none. */
  suffix?: string
  rows?: number
  placeholder?: string
  multiple?: boolean
  rows_of?: RowsOf
}

export interface SchemaSetting {
  key: string
  type: string
  level: string
  section: string
  section_order: number
  subgroup: string
  order: number
  label: string
  hint: string
  notes?: string
  default?: unknown
  form_keys: string[]
  form_key: string | null
}

export interface SchemaSection {
  name: string
  order: number
}

export interface Schema {
  version: number
  sections: SchemaSection[]
  settings: SchemaSetting[]
  /** Every control of the form described (draft version 2). */
  controls: Record<string, ControlSpec>
  /** The Guided view's fixed texts (release 3a). A server without them has no Guided view. */
  guide?: GuideCatalog
}

// ---------------------------------------------------------------- Guided (release 3a)

export interface GuideGoal {
  id: string
  /** A Material icon name from the classic Wizard ("person"); the page maps it to a Lucide one. */
  icon: string
  title: string
  text: string
  kind?: string | null
}

export interface GuideFocus {
  id: string
  icon: string
  title: string
  text: string
  note: string
}

export interface GuideExtra {
  key: string
  group: string
  title: string
  /** An evidence id (a key of `guide.evidence`). */
  badge: string
  badge_text: string
  badge_tip: string
  short: string
  what: string
  tested: string
  cost: string
  control: string
  options?: Record<string, unknown>
  off?: unknown
  /** The extra's own settings: the draft's keys that show once it is on. */
  sub: string[]
}

export interface GuideCatalog {
  goals: GuideGoal[]
  focuses: GuideFocus[]
  evidence: Record<string, { badge: string; text: string }>
  extra_groups: string[]
  likeness_groups?: string[]
  extras: GuideExtra[]
}

export interface GuideGpu {
  index: number
  name: string
  /** MB, as `nvidia-smi` gives it (32607.0 for a 32 GB card). */
  total: number
}

export interface GuideScan {
  images: number
  captioned: number
  median_mp: number | null
  outliers: number
  missing: number
}

export interface GuideState {
  goal: string
  focus: string
  set_up: boolean
  extras_yes: boolean | null
  extras_open: boolean
  family?: string | null
  model_auto?: unknown
  extras: Record<string, { shown: boolean; on: boolean; off: boolean }>
  gpus: GuideGpu[]
  scan: GuideScan | null
}

export interface Offer {
  key: string
  value: unknown
  /** The value as the classic Wizard shows it. */
  text: string
  /** What the draft holds now, worded the same way ("0.25 MP" beside "0.25 MP, 0.5 MP, 1 MP"); a server before 4.145.0 sends none. */
  now?: string
  reason: string
  applied: boolean
  /** Use makes the key follow the app again. */
  auto: boolean
  /** The control is shown now. */
  visible: boolean
}

/** `GET /api/v1/recipes`: the built-in three (the goals) first, then the owner's by name. */
export interface RecipeInfo {
  id: string
  name: string
  builtin: boolean
  text?: string
  icon?: string
  goal?: string
  created?: string
  /** An own recipe: how many settings it holds. */
  count?: number
}

export interface RecipeList {
  recipes: RecipeInfo[]
  unreadable: string[]
}

export type OptionPair = [unknown, string]

export interface DraftField {
  enabled?: boolean
  visible?: boolean
  yours?: boolean
  follows?: string
  note?: string
  options?: OptionPair[]
  /** Only where it differs from the schema's `controls` label (today the single-file box on Wan 2.2 A14B). */
  label?: string
  /** `datasets`: which of a row's own fields the classic picker shows; `merge_loras`: whether the Expert choice shows. */
  shows?: { edit?: boolean; probe?: boolean; expert?: boolean }
  /** `race_configs`: the server's check text per row ('' for none). A notice, not a refusal. */
  checks?: string[]
  /** `lora_blocks`: how many blocks the picked model has (the block boxes' count; follows the model). */
  blocks?: number
}

export interface DraftIssue {
  field?: string
  key?: string
  message: string
}

/** A draft answer's notice: `type` (null or 'warning' ...) on a draft, `level` on Start's and a run action's notices. */
export interface Notice {
  type?: string | null
  level?: string
  message: string
}

export interface Draft {
  version: number
  id: string
  rev: number
  values: Record<string, unknown>
  fields: Record<string, DraftField>
  config?: Record<string, unknown> | null
  issues: DraftIssue[]
  base?: { source: string; name: string } | null
  undo?: { what: string; rev: number } | null
  notices?: Notice[]
  errors?: string[]
  /** Release 3a: the Guide's state and its recommendations. */
  guide?: GuideState
  offers?: Offer[]
  /**
   * Release 3b: one run or several seeds (a side value of the draft, not a setting; written through PATCH as the keys
   * `run_as_mode` and `run_as_seeds`, which `values` and `fields` also carry), and the runs a Start would make.
   */
  run_as?: RunAs
  run_set?: RunSet
}

export interface RunAs {
  mode: 'one' | 'seeds'
  seeds: string
}

export interface RunSet {
  count: number
  runs: { seed: number; job: string }[]
}

/** One line of `GET /draft/estimates`. */
export interface EstimateLine {
  text: string
  level: 'ok' | 'warn' | 'unknown'
  basis: string
}

export interface Estimates {
  id: string
  rev: number
  vram: EstimateLine
  time: EstimateLine
  disk: EstimateLine
}

export interface Skipped {
  key: string
  reason: string
}

export interface PatchAnswer extends Draft {
  skipped?: Skipped[]
  overridden?: string[]
}

export type IssueLevel = 'error' | 'warning' | 'info'

export interface SummaryIssue {
  level: IssueLevel
  message: string
  blocks?: string[]
}

export interface SummaryChange {
  key: string
  label: string
  value: unknown
  app: unknown
}

export interface Summary {
  id?: string
  rev?: number
  rows: { label: string; text: string }[]
  notes: { steps?: string; race?: string; noise?: string }
  issues: SummaryIssue[]
  changes: SummaryChange[]
  start: { can: boolean; why: string }
  queue: { can: boolean; why: string }
  /** What only the click checks, as one sentence. */
  later?: string
}

export interface TrainOptions {
  /** `label` is the id itself; `name` and `vram_gb` stay null in this release. */
  gpus: { id: string; label: string; name?: string | null; vram_gb?: number | null }[]
  configs?: string[]
  megapixels: number[]
  dataset_kinds: string[]
  race?: { groups: { name: string; keys: string[] }[] }
  merge_experts?: { value: string; label: string }[]
}

export interface DatasetInfo {
  path: string
  name: string
  images: number
  captioned: number
  mark?: string
  check?: { warnings: number; stale?: boolean } | null
}

/** One ticked dataset, as the draft holds it. */
export interface DatasetRow {
  path: string
  resolutions: number[]
  repeats: number
  trigger?: string
  class?: string
  kind?: string
  weight?: number
  samples?: number
  control_dir?: string
  probe_face_prompt?: string
  probe_body_prompt?: string
}

export interface MergeRow {
  path: string
  strength: number | null
  expert: string
}

export type RaceRow = { name: string } & Record<string, unknown>

// ---------------------------------------------------------------- config files and run actions

export interface LoadedReport {
  message: string
  appended: string[]
  defaults: string[]
  ignored: string[]
  note: string
}

export interface LoadAnswer {
  draft: Draft
  loaded: LoadedReport
}

export interface ToDraftAnswer {
  draft: Draft
  message: string
  warnings: { level: string; message: string }[]
}

export interface QueueAgainAnswer {
  queued: number
  refused: { id: string; message: string }[]
  message: string
}

export interface RunActions {
  again: boolean
  continue: boolean
  queue_again: boolean
}
