import type { RunActions } from './trainTypes'
// The shapes of the phase 2 routes and topics (docs/new-ui-contract.md, "Phase 2: Runs").

export type RowState = 'running' | 'finished' | 'failed' | 'stopped'

export interface RunRow {
  id: string
  kind: 'history' | 'local'
  job: string
  label: string
  name: string
  state: RowState
  interrupted: boolean
  step: number | null
  total: number | null
  where: { place: string; detail: string }
  adapter: string
  lr: number | null
  model: string
  best: { score: number; step: number } | null
  last: { face: number | null; body: number | null; combined: number | null } | null
  started: number | null
  updated: number | null
  error: string | null
  experiment: { name: string; arm: string } | null
  files: boolean
  /** A race run (Compare does not take it in release 4a). */
  race?: boolean
  /** What may be done with the run in the Train page and the queue (the server's rules). */
  actions?: RunActions
}

export interface QueueRow {
  id: string
  entry: string
  job: string
  label: string
  added: number | null
  position: number
  steps: number | null
  model: string
  adapter: string
}

export interface AfterInfo {
  action: 'nothing' | 'sleep' | 'hibernate' | 'shutdown' | 'command'
  counting: boolean
  seconds_left: number | null
  notice: string
}

export interface QueueInfo {
  paused: boolean
  waiting: QueueRow[]
  recent: { job: string; started?: number; error?: string }[]
  after: AfterInfo | null
  autostop: { armed: boolean; seconds_left: number | null; can_stop?: boolean; text?: string } | null
}

export interface HistoryInfo {
  folder: string
  missing: boolean
  moving: boolean
}

export interface RunsList {
  rev: string
  runs: RunRow[]
  queue: QueueInfo
  history: HistoryInfo
}

/** The keys of status.json the Overview reads. Anything else the trainer writes stays in the index signature. */
export interface ProbeRec {
  step: number
  face?: number | null
  body?: number | null
  combined?: number | null
  face_ema?: number | null
  body_ema?: number | null
  combined_ema?: number | null
  face_norm?: number | null
  body_norm?: number | null
  face_norm_ema?: number | null
  body_norm_ema?: number | null
  gold_ema?: number | null
  gold_norm_ema?: number | null
  gold_select?: boolean
  images?: string[]
  [k: string]: unknown
}

export interface LikenessState {
  best?: number | null
  best_step?: number | null
  since_improve?: number
  lr_factor?: number
  face_bias?: number
  stopped?: boolean
  combined_ema?: number | null
  face_ema?: number | null
  body_ema?: number | null
  face_norm_ema?: number | null
  body_norm_ema?: number | null
  normalize?: boolean
  [k: string]: unknown
}

export interface RaceState {
  names?: string[]
  round?: number
  alive?: string[]
  dropped?: Record<string, number>
  manual?: string[]
  finished?: string[]
  drifted?: string[]
  follow?: boolean
  leader?: string | null
  winner?: string | null
  awaiting?: string | null
  active?: string | null
  lanes?: string[]
  parallel?: boolean
  scores?: Record<string, number | null>
  score_steps?: Record<string, number | null>
  face?: Record<string, [number | null, number | null]>
  body?: Record<string, [number | null, number | null]>
  prompt_drift?: Record<string, number | null>
  settings?: Record<string, string>
  estimate?: { total?: number } & Record<string, unknown>
  history?: { round?: number; final?: boolean; scores: Record<string, number | null>; spared?: Record<string, number> }[]
  [k: string]: unknown
}

export interface RunStatusData {
  stage?: string | null
  stage_since?: number | null
  stage_frac?: number | null
  resolution?: string | null
  step?: number
  total?: number
  loss?: number | null
  avg_loss?: number | null
  lr?: number | null
  lr_working?: number | null
  braked_share?: number | null
  eta?: number | null
  error?: string | null
  done?: boolean
  resume_notice?: string | null
  slowdown?: { message?: string; level?: string } | null
  losses?: (number | null)[]
  id_losses?: [number, number][]
  grad_norms?: (number | null)[]
  probes?: ProbeRec[]
  likeness?: LikenessState | null
  race?: RaceState | null
  race_step?: number
  [k: string]: unknown
}

export interface RecordSeries {
  face?: [number, number][]
  body?: [number, number][]
  combined?: [number, number][]
  racers?: Record<string, { face?: [number, number][]; body?: [number, number][]; combined?: [number, number][] }>
}

export interface RunRecord {
  identity?: { normalized?: boolean; face?: [number, number][]; body?: [number, number][] }
  probes?: RecordSeries
  state?: string
  step?: number
  total?: number
  config?: Record<string, unknown>
  [k: string]: unknown
}

export interface SecondGpuNote {
  title: string
  value: string
  detail: string
  sub: string
  dot: string
}

export interface StatusNotes {
  near_duplicates: string
  working_rate: string
  region_watch: string
  second_gpu: SecondGpuNote | null
}

export interface RunActivity {
  text: string | null
  line: string | null
  stale: boolean
  since?: number | null
  frac?: number | null
}

export interface StatusAnswer {
  id: string
  canonical: string
  kind: string
  state: RowState | 'idle' | 'queued'
  interrupted: boolean
  where: string | { place: string; detail: string }
  files: boolean
  status: RunStatusData | null
  record: RunRecord | null
  activity: RunActivity | null
  notes: StatusNotes
}

export interface StatusDiff {
  set?: Record<string, unknown>
  drop?: string[]
  slide?: Record<string, { drop: number; append: unknown[] }>
}

/** The changed members of the answer other than status, sent whole with a diff. */
export type StatusRest = Partial<Pick<StatusAnswer, 'state' | 'interrupted' | 'activity' | 'notes'>>

export interface PictureImage {
  url: string
  kind?: string
  media?: 'image' | 'video' | 'clip'
  poster?: string
  seed?: number
  person?: string
  racer?: string
  prompt?: string
  prompt_index?: number
  face?: number | null
  body?: number | null
  combined?: number | null
  score?: number | null
}

export interface PictureStep {
  step: number
  summary: string
  images: PictureImage[]
}

export interface Pictures {
  rev: string
  source: 'folder' | 'kept' | 'none'
  probes: PictureStep[]
  samples: PictureStep[]
  newest: { url: string; media: string; poster?: string; name: string; modified: number; score?: number | null }[]
}

export interface GpuInfo {
  index: number
  name: string
  vram_used: number | null
  vram_total: number | null
  load: number | null
  [k: string]: unknown
}

export interface GpusData {
  gpus: GpuInfo[]
  ram?: { used?: number; total?: number } | null
  bucket_download?: { state: string; gb?: number | null } | null
}

export interface LogAnswer {
  lines: string[]
  size: number
  url: string | null
  console?: string[] | null
}

export interface SavedFile {
  name: string
  url: string
  size: number
  modified: number | null
  step: number | null
  kind: string
  likeness: number | null
  best: boolean
}

export interface SavedAnswer {
  groups: { title: string; files: SavedFile[] }[]
  states: { name: string; size: number }[]
  zips: { loras: string | null; logs: string | null; probes: string | null; samples: string | null }
  comfyui: boolean
}

export interface ConfigAnswer {
  config: Record<string, unknown>
  missing: string[]
  changed: string[]
}

export interface TrimPlan {
  refused?: string | null
  keep?: number
  count?: number
  bytes?: number
  gb?: number
  files?: string[]
  summary?: string
  moved?: boolean
}

export interface ComfyCopyAnswer {
  ok?: boolean
  result?: 'copied' | 'same'
  targets?: string[]
  copied?: string[]
  note?: string
}
