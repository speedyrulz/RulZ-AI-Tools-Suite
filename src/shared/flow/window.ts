// What the Workflows window may ask of the launcher: the `window.flow` object its own preload gives it (stage 3 of
// docs/workflow-pilot-plan.md). The launcher's main process answers; the window never sees the runner directly.
//
// Rule: **no call takes a path from the window.** A run is named by its RunId, a step by its id, a picture by its item id,
// and main finds the files itself. A folder the user chooses is picked in a dialog of main's, which hands back a token.
// Paths come to the window only to be shown (`label`).
import type { Rental } from './contract'
import type { LastLook } from './rentals'
import type { FlowRequest, Progress, RunState, Status, StepState, Workflow } from './run'

/** 16 lowercase hex characters made from a run folder. Main maps it back through `<userData>/flow/runs.json` only. */
export type RunId = string
export const RUN_ID = /^[0-9a-f]{16}$/

/** What the window shows: a run that should be working while no runner works on it is `interrupted`. */
export type Shown = Status | 'interrupted'

/** Either the answer, or one plain sentence that says why not. */
export type Result<T> = { ok: T } | { error: string }

// ---------- runs ----------

/** One run in the list of the Runs page and in the rail. */
export interface RunRow {
  id: RunId
  name: string
  shown: Shown
  /** The step it is at (the current one, or the last one when it is over), and its place: 1-based, of `steps`. */
  step: string
  stepNumber: number
  steps: number
  /** Every step is done, whatever became of its rented machine. */
  allDone?: true
  progress: Progress | null
  startedAt: number | null
  endedAt: number | null
  /** The run folder, to show. */
  label: string
  /** What of its rented machines the user has to know in the list. */
  machine?: RowMachine
}

/**
 * `left`: there is a machine, or one that is stopped. `unclear`: it is not known whether one was rented. `unread`: its files do
 * not say which machines it had. `none-found`: none was offered within the approval, so nothing was rented. `ending`: the
 * runner is ending its machines now; the others are only said while nobody works on it. `closed-left`: it was closed anyway, and
 * vast.ai still listed a machine then. The user knew, so it is only a quiet word.
 */
export type RowMachine = 'ending' | 'left' | 'unclear' | 'unread' | 'none-found' | 'closed-left'

export interface Overview {
  runs: RunRow[]
  /** The run a runner works on now; null when none is alive. */
  live: RunId | null
  /** A runner answers but its folder is not in the list, or the question could not be asked: starting is refused. */
  unknownRunner: boolean
}

/** A program of a step that may still run, after a stop or close that was not certain. */
export interface StillRunning {
  pid: number
  /** The program's file name, such as "python.exe". */
  program: string
  /** Milliseconds; null when not known. */
  startedAt: number | null
  /** It belongs to the step's long job (named in its `job.json`), such as the training. */
  longJob: boolean
}

/**
 * Set by the runner on the step when a stop or close could not end everything for certain, and cleared when a later
 * stop, close or resume ends it for certain. The window offers **Close anyway** only when `after` is `close`.
 */
export interface Unsure {
  after: 'stop' | 'close'
  at: number
  programs: StillRunning[]
}

/** StepState as the runner saves it from stage 3 on. Older state files have no `unsure`. */
export type StepStateV = StepState & { unsure?: Unsure }

/** A line of what happened, newest first in `RunView.log`. */
export interface LogLine {
  at: number
  level: 'info' | 'warning' | 'error'
  text: string
  /** The step it is about; null for the run as a whole. */
  step: string | null
}

/** What a step left in its `result.json`; null until it has one. */
export interface StepResult {
  done: number
  leftOut: number
  summary: Record<string, unknown>
}

export interface RunView {
  id: RunId
  name: string
  label: string
  workflow: Workflow
  state: RunState & { steps: Record<string, StepStateV> }
  shown: Shown
  alive: boolean
  /** What it was doing cannot be read any more: only Stop and Close are taken, which end its machines. */
  lost?: true
  /** At most the newest 200. */
  log: LogLine[]
  results: Record<string, StepResult | null>
  /** The training was stopped, and this many LoRA files it saved until then are in `saved-so-far` in the step's folder. */
  savedSoFar?: { step: string; files: number }
  /** The GPU each job step was set to, by its UUID, with its name and number as this PC shows them; null when it is gone. */
  gpus: Record<string, GpuFact | null>
  /** Only for a workflow with a step on vast.ai. */
  money?: MoneyView
}

// ---------- rented machines ----------

/** One machine the workflow rented, stopped and deleted ones too. In dollars, and ms since 1970. */
export interface RentalView {
  key: string
  /** The step that rented it. */
  step: string | null
  label: string
  /** `asked` and `unclear`: it is not known whether there is such a machine. */
  state: Rental['state']
  instance: number | null
  gpu: string
  /** The highest that was ever told, with the disk in it. */
  pricePerHour: number
  /** Null: not known. */
  diskPerDay: number | null
  /** What it costs per day as it is now: 0 when it is gone, null when that is not known. */
  perDay: number | null
  /** At most, up to now. Null: not known. */
  spent: number | null
  /** At most, until its own timer ends it. Null: not known. */
  worst: number | null
  startedAt: number | null
  /** Null until the machine's own timer is known to run: until then only this PC can end it. */
  timerEndsAt: number | null
  /** When it was first known to be stopped or gone; null while it is neither. It ended by then, maybe long before. */
  endedAt: number | null
  /** When it was deleted; null when it is not, or when that time is not known. */
  deletedAt: number | null
  /** It is kept for the test that comes next. */
  held: boolean
  /** vast.ai does not list it any more, and this workflow did not delete it. */
  vanished: boolean
}

/**
 * What the window can offer for one machine. The answer is `send(id, { request: 'rental', how: ask, key, label, instance })`
 * with the values of this very question. `end`: end it as approved, once more. `delete-anyway` and `dismiss` need a question
 * that names the machine: the first loses what is only on it, the second says that the user looked at vast.ai and it is not there.
 */
export interface RentalQuestion {
  ask: 'end' | 'delete-anyway' | 'dismiss'
  key: string
  label: string
  /** Null for `dismiss`, and for the `end` of a machine that was not found yet. */
  instance: number | null
  gpu: string
  perDay: number | null
  /** Files that are not on this PC, at most 100 of them. Null: nobody could say which, never that there are none. */
  missing: string[] | null
  missingCount: number | null
}

export interface MoneyView {
  /** What the user approved for the whole workflow. Null when that is not certain: `limitError` says why, and nothing is rented. */
  limit: number | null
  limitError: string | null
  /** All its rentals together, at most. */
  spent: number
  committed: number
  /** False: the cost of one of them is not known, so both sums are too low. */
  known: boolean
  rentals: RentalView[]
  /** Result folders in which a machine may be named that cannot be read; `steps`, `ends` or `jobs` for all of that folder. */
  unread: string[]
  /**
   * What vast.ai's own list said last. Null when it was not asked, or not since a machine was asked for: say that it is not
   * known yet, never that none is left. "None left" may be shown only when `sure` is true and `left` is empty. A machine in
   * `left` whose `billing` is null has a status that does not tell whether it costs its full price.
   */
  look: LastLook | null
  /** The runner is ending a machine now. */
  ending: boolean
  /** Why the workflow is `failed` (or closed anyway) although its steps may be done: a machine that is not ended. */
  error: string | null
  /** Empty while a runner works on the workflow, or when it was interrupted. */
  questions: RentalQuestion[]
}

// ---------- why a step stopped ----------

/** What a failed step left behind, for the run page. Every string is already cleaned (redact.ts): no key, login or user folder. */
export interface StepReport {
  step: string
  attempt: number
  /** The step's error, else what its check said; null when neither. */
  error: string | null
  /** The last lines its command printed. */
  log: string[]
  /** There is more before them. */
  logCut: boolean
  logState: 'ok' | 'none' | 'unreadable'
  /** The runner's own lines since this attempt began. */
  runner: string[]
}

// ---------- pictures ----------

/** One item of a step's result. Its pictures come through the `rulz:` protocol, from URLs main makes. */
export interface ItemView {
  id: string
  state: 'done' | 'left-out'
  reason: string | null
  /** The item it was made from in the step before; null for the first step. */
  from: string | null
  /** The text of its caption with the user's correction applied, at most 4,000 characters; null when it has none. */
  caption: string | null
  /** The caption is longer than that: it cannot be corrected here, because the rest of it would be lost. */
  captionCut: boolean
  /** What a check found wrong with its caption (`caption.problems` of the item, short sentences); empty when nothing. */
  problems: string[]
  /** A picture at most 512 pixels on its longer side. Only PNG, JPEG, WebP, GIF and BMP. */
  thumb: string
  /** What the step said of it besides: for `lora-test` `save`, `strength`, `prompt` and, when scored, `face`, `body`, `combined`. */
  more: Record<string, unknown>
}

// ---------- setting up ----------

export interface GpuFact {
  uuid: string
  /** As nvidia-smi numbers it. */
  index: number
  name: string
  totalMb: number
  freeMb: number
}

export interface AppFact {
  installed: boolean
  version: string | null
  /** The kinds its job command offers; empty when it has none or is too old. */
  kinds: string[]
}

export interface Facts {
  apps: Record<string, AppFact>
  /** Empty when there is no NVIDIA card or nvidia-smi cannot be read. */
  gpus: GpuFact[]
  /** Free space where new runs are saved; null when not known. */
  diskFreeMb: number | null
  /** Where new runs are saved, to show. */
  runsFolder: string
  /** Why this launcher may not rent a machine, as a sentence; null when it may. */
  noRent: string | null
}

/** A list a job command offers for one setting, as its `options` printed it. */
export type Options = Record<string, { name: string; value: unknown }[]>

/** A folder the user chose in main's dialog. The window puts `{ folderToken }` into a step's settings in its place. */
export interface FolderPick {
  token: string
  label: string
}

export interface FolderRef {
  folderToken: string
}

export type FolderPurpose = 'source' | 'references' | 'runs'

/**
 * A workflow to make. Its settings may hold `{ folderToken }` objects, which main swaps for the chosen folders, and
 * nowhere else a path: a string setting that names a folder or file of this PC is refused.
 */
export interface Draft {
  workflow: Workflow
  /**
   * What all rentals of the workflow together may cost, in dollars: needed when a step is on vast.ai. The user types it for
   * each workflow, so `draftFrom` never gives one. `mostCost` of a step is 0 in a draft: the runner works it out.
   */
  limit?: number
}

// ---------- settings ----------

export interface FlowSettings {
  /** Keeps this PC from going to sleep by itself while a workflow works. Default true. */
  keepAwake: boolean
  theme: 'dark' | 'light'
}

// ---------- the object ----------

export interface FlowApi {
  overview(): Promise<Overview>
  run(id: RunId): Promise<Result<RunView>>
  /** The items of a step's latest result. */
  items(id: RunId, step: string): Promise<Result<ItemView[]>>

  /** Why a begun job step stopped: its error and the end of its log. */
  stepReport(id: RunId, step: string): Promise<Result<StepReport>>

  facts(): Promise<Facts>
  /** Asks the app's job command for its lists; answered from a cache per app version. */
  options(app: string, kind: string): Promise<Result<Options>>
  chooseFolder(purpose: FolderPurpose): Promise<FolderPick | null>
  /** Makes the run folder and its workflow.json. Nothing runs before `send(id, { request: 'start' })`. */
  create(draft: Draft): Promise<Result<RunId>>
  /** A copy of a run's workflow to set up again, with its folders as new tokens. */
  draftFrom(id: RunId): Promise<Result<Draft>>
  /** Null when the runner took it, else why not. */
  send(id: RunId, request: FlowRequest): Promise<string | null>

  /** Opens the run folder, or one step's result folder, in Explorer. */
  openFolder(id: RunId, step: string | null): Promise<string | null>
  /** Opens the app of a step (RulZ AI Trainer for `train` and `lora-test`) at its result. */
  openInApp(id: RunId, step: string): Promise<string | null>
  /** Shows the Rentals page in the launcher's own window. */
  openRentals(): Promise<string | null>

  settings(): Promise<FlowSettings>
  setSettings(change: Partial<FlowSettings>): Promise<FlowSettings>
  /** Where new runs are saved, chosen in main's dialog. */
  setRunsFolder(pick: FolderPick): Promise<string | null>

  /** Called when the list of runs or a run changed. Returns the function that ends it. */
  onChanged(listener: (change: { overview: boolean; run: RunId | null }) => void): () => void
}

/** The IPC channels of the Workflows window. Main answers them only for messages from that window. */
export const FLOW_CHANNELS = {
  overview: 'flow:overview',
  run: 'flow:run',
  items: 'flow:items',
  stepReport: 'flow:step-report',
  facts: 'flow:facts',
  options: 'flow:options',
  chooseFolder: 'flow:choose-folder',
  create: 'flow:create',
  draftFrom: 'flow:draft-from',
  send: 'flow:send',
  openFolder: 'flow:open-folder',
  openInApp: 'flow:open-in-app',
  openRentals: 'flow:open-rentals',
  settings: 'flow:settings',
  setSettings: 'flow:set-settings',
  setRunsFolder: 'flow:set-runs-folder',
  changed: 'flow:changed'
} as const

declare global {
  interface Window {
    flow: FlowApi
  }
}
