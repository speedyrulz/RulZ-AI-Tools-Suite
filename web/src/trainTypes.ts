// The shapes of the Train page's routes (docs/new-ui-contract.md, "The settings draft" and the phase 3 release 2 text).
// Everything the server may leave out is optional: the page reads a version 1 draft as well as a version 2 one.

export type ControlKind = 'number' | 'text' | 'textarea' | 'select' | 'radio' | 'switch' | 'checkbox' | 'path' | 'datasets' | 'race_rows' | 'merge_rows'

export interface ControlSpec {
  kind: ControlKind
  label?: string
  min?: number
  max?: number
  step?: number
  suffix?: string
  rows?: number
  placeholder?: string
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
  /** Draft version 2 and later: every control of the form described. Missing on the server of draft version 1. */
  controls?: Record<string, ControlSpec>
}

export type OptionPair = [unknown, string]

export interface DraftField {
  enabled?: boolean
  visible?: boolean
  yours?: boolean
  follows?: string
  note?: string
  options?: OptionPair[]
}

export interface DraftIssue {
  field?: string
  key?: string
  message: string
}

export interface Notice {
  type?: string
  message: string
}

export interface Draft {
  version?: number
  /** Draft version 2: the draft's own id. Missing on version 1 (then no id is sent). */
  id?: string
  rev: number
  values: Record<string, unknown>
  fields: Record<string, DraftField>
  config?: Record<string, unknown> | null
  issues: DraftIssue[]
  base?: { source: string; name: string } | null
  undo?: { what: string; rev: number } | null
  notices?: Notice[]
  errors?: string[]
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
}

export interface TrainOptions {
  gpus: { id: string; name: string; vram_gb?: number }[]
  configs?: string[]
  megapixels: number[]
  dataset_kinds: string[]
  race?: { groups: { name: string; keys: string[] }[] }
  merge_experts?: unknown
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
  strength: number
  expert: string
}

export type RaceRow = { name: string } & Record<string, unknown>
