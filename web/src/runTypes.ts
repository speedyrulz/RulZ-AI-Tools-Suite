import type { RunActions } from './trainTypes'
// The shapes of the phase 2 routes and topics (docs/new-ui-contract.md, "Phase 2: Runs").

export type RowState = 'running' | 'finished' | 'failed' | 'stopped'

/** Phase 6: how the relay sees a run on a vast.ai instance (docs/new-ui-contract-p6-relay.md). */
/** 'moving': SaladCloud took the machine away, and another one does not have the run yet. */
export type Connection = 'live' | 'stale' | 'unreachable' | 'instance_gone' | 'moving'
export type Capability = 'full' | 'old' | 'unknown'

/** The `remote` of a fleet row in the Runs list and of an entry of the `fleet` topic's runs. */
export interface RowRemote {
  /** vast.ai's number, or `salad:<name>` for a machine of SaladCloud. */
  instance: number | string | null
  label: string | null
  connection: Connection
  capability: Capability
  stale_since: number | null
}

export interface RemoteDownload {
  state: 'running' | 'done' | 'failed' | 'refused' | 'starting'
  files_done: number | null
  files_total: number | null
  bytes_done: number | null
  bytes_total: number | null
  kinds: string[] | null
  error: string | null
  manual: boolean | null
  /** where the files go; missing from an older server: this PC */
  to?: 'pc' | 'drive' | 'both'
}

export interface RemoteSummary {
  step: number | null
  total: number | null
  loss: number | null
  avg_loss: number | null
  lr: number | null
  eta: number | null
  elapsed: number | null
  stage: string | null
  cost: number | null
  best: number | null
  best_step: number | null
  last_probe: Record<string, number | null> | null
  losses: [number, number][]
  probes: { step?: number; face?: number | null; body?: number | null; combined?: number | null; [k: string]: unknown }[]
  error: string | null
}

/** The `remote` block of a fleet run's /status answer. */
export interface RemoteBlock extends RowRemote {
  gpu: string | null
  trainer: string | null
  checked_at: number | null
  error: string | null
  identity: 'ok' | 'pending' | 'mismatch' | 'unknown'
  note: string | null
  queued: boolean
  waiting_for_download: boolean
  summary: RemoteSummary
  history: string | null
  /** SaladCloud: what becomes of the machine (saladruns.machine_of). 'ours': its files come here and it ends after the run.
   *  'ending': it is being ended now. 'other': nobody here ends it. null: not known now. */
  machine?: 'ours' | 'ending' | 'ended' | 'other' | null
  /** SaladCloud: what the user must know about the machine now, such as a stop that is not confirmed. */
  alert?: string | null
  /** The last Stop run from this PC (it goes in the background after the 202). */
  stop: { state: 'sending' | 'sent' | 'refused'; error: string | null; reply: string | null; at: number | null } | null
  /** The last Save now or Sample now from this PC (in the background too), while the run goes. note: the instance's
      answer, or what to do about a lost one ("unknown"). */
  ask?: { what: 'save' | 'sample'; state: 'sending' | 'sent' | 'refused' | 'unknown'; note: string | null; error: string | null; at: number | null } | null
  download: RemoteDownload | null
  actions: { stop: boolean; download: boolean }
}

export interface RunRow {
  id: string
  kind: 'history' | 'local' | 'fleet'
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
  /** A run on a vast.ai instance (kind "fleet"): the relay's look at it. */
  remote?: RowRemote | null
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
  /** Why its last try to start failed, while the queue is paused (since 5.37.0). */
  error?: string | null
}

export interface AfterInfo {
  action: 'nothing' | 'sleep' | 'hibernate' | 'shutdown' | 'command'
  /** The saved command (kept with every action). */
  command?: string
  counting: boolean
  /** The countdown waits for a download from vast.ai (counting stays true, seconds_left is null). */
  held?: boolean
  seconds_left: number | null
  notice: string
}

export interface QueueInfo {
  paused: boolean
  /** What the next queued run waits for besides the run going now (an automatic LoRA test); "" for nothing. */
  hold?: string
  /** The queue file is damaged (and where it is kept) or cannot be read, in words; "" when it is fine. */
  problem?: string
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
  /** Clarity (4.106.0, logged only): the mean index of the probe's measured face / body pictures; null when not measured. */
  face_clarity?: number | null
  body_clarity?: number | null
  clarity_seeds?: ClaritySeeds | null
  clarity_detail?: ClarityDetail | null
  [k: string]: unknown
}

/** One index per picture, in seed order (null: unreadable or missing). */
export interface ClaritySeeds {
  face?: (number | null)[]
  body?: (number | null)[]
}

/** [raw, contrast, area] per picture (area = pixels measured). */
export interface ClarityDetail {
  face?: ([number, number, number] | null)[]
  body?: ([number, number, number] | null)[]
}

/** A clarity series of the run's record or of Compare: [step, value]. */
export type ClaritySeries = [number, number][]

/** What Compare / the run's record keep of one run's clarity. */
export interface ClarityRunSeries {
  face_clarity?: ClaritySeries
  body_clarity?: ClaritySeries
  clarity_area?: { face?: ClaritySeries; body?: ClaritySeries }
}

/** The clarity block of GET /compare/scale (and the race table's `status.race.clarity`): percent below the crispest, by kind, step and run. */
export interface ClarityCompare {
  runs: Record<string, ClarityRunSeries>
  soft: Partial<Record<'face' | 'body', Record<string, Record<string, number>>>>
  mixed: Partial<Record<'face' | 'body', number[]>>
}

/** `status.race.clarity`: the latest clarity per configuration, with the softer / not-comparable marks. */
export interface RaceClarity {
  rows?: Record<string, { face?: number | null; body?: number | null; step?: number | null }>
  soft?: Partial<Record<'face' | 'body', Record<string, Record<string, number>>>>
  mixed?: Partial<Record<'face' | 'body', number[]>>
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
  clarity?: RaceClarity | null
  settings?: Record<string, string>
  estimate?: { total?: number } & Record<string, unknown>
  history?: { round?: number; final?: boolean; scores: Record<string, number | null>; spared?: Record<string, number> }[]
  [k: string]: unknown
}

export interface LrPools {
  labels: string[]
  /** Each rate's share of the trained weights. */
  shares?: (number | null)[]
  rows: number[][]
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
  /** The rates a self-tuning optimizer adapts, over the run: a row is [step, one rate per label]. */
  lr_pools?: LrPools | null
  braked_share?: number | null
  eta?: number | null
  error?: string | null
  done?: boolean
  /** Save now and Sample now while the run trains its steps: '' when the trainer takes it, else why not. */
  requests?: { save?: string; sample?: string } | null
  resume_notice?: string | null
  likeness_notice?: string | null
  /** The newest side job (a save, a probe, a sample round) that failed while training went on; gone once the same job works again. */
  side_job_error?: string | null
  /** Which settings of this run are off or have no effect, and why. */
  training_notice?: string | null
  merge_notice?: string | null
  slowdown?: { message?: string; level?: string } | null
  timestep_stage?: { stage?: number; count?: number; sampling?: string; since?: number; starts?: number[]; source?: string } | null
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
  face_clarity?: ClaritySeries
  body_clarity?: ClaritySeries
  clarity_area?: { face?: ClaritySeries; body?: ClaritySeries }
  racers?: Record<string, {
    face?: [number, number][]; body?: [number, number][]; combined?: [number, number][]
    face_clarity?: ClaritySeries; body_clarity?: ClaritySeries; clarity_area?: { face?: ClaritySeries; body?: ClaritySeries }
  }>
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
  /** Only for a run on a vast.ai instance (kind "fleet"). */
  remote?: RemoteBlock
}

export interface StatusDiff {
  set?: Record<string, unknown>
  drop?: string[]
  slide?: Record<string, { drop: number; append: unknown[] }>
}

/** The changed members of the answer other than status, sent whole with a diff. */
export type StatusRest = Partial<Pick<StatusAnswer, 'state' | 'interrupted' | 'activity' | 'notes' | 'remote'>>

export interface PictureImage {
  url: string
  /** A fleet run's picture already on this PC (else it is fetched when asked for). */
  cached?: boolean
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
  /** Clarity index of this picture (1 decimal) and the area it was measured at; absent when not measured. */
  clarity?: number | null
  clarity_area?: number | null
}

export interface PictureStep {
  step: number
  summary: string
  images: PictureImage[]
}

export interface Pictures {
  rev: string
  /** The `run.images` topic's rev as it was just before this answer was read. */
  images_rev?: string
  source: 'folder' | 'kept' | 'none' | 'remote'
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
  /** A fleet run's log: how the relay stands. */
  remote?: { connection: Connection; stale_since: number | null; note: string | null; log_error?: string | null }
}

export interface SavedFile {
  name: string
  url: string
  size: number
  modified: number | null
  step: number | null
  kind: string
  likeness: number | null
  /** What a best file's score is of when it is not the combined likeness: "face", "body", "held-out". */
  likeness_of?: string | null
  best: boolean
  cached?: boolean
}

export interface SavedAnswer {
  groups: { title: string; files: SavedFile[] }[]
  states: { name: string; size: number }[]
  zips: { loras: string | null; logs: string | null; probes: string | null; samples: string | null }
  comfyui: boolean
  /** Send to RulZ Render is offered: this page is on this PC, and the launcher is set up (docs/send-to-contract.md). */
  send_studio?: boolean
  /** The files are on a vast.ai instance (a fleet run). */
  remote?: boolean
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
  /** The info card beside the copy (name.rulz.json); absent when it is switched off and there is nothing to say. */
  card?: { written: boolean; note: string }
}

/** POST /runs/{id}/send-to-studio: the copy's answer, plus what was asked of the launcher. */
export interface SendStudioAnswer extends ComfyCopyAnswer {
  sent?: boolean
  /** The name ComfyUI lists the copy by (below its loras folder). */
  lora?: string
  message?: string
}
