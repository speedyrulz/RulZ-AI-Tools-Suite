// Types shared by the main process and the renderer.
import type { PdfAttachment } from './pdf'
import type { PointedElement } from './pointed'

export type Theme = 'dark' | 'light' | 'system'

/** How often the agent stops to ask before acting. */
export type ApprovalLevel = 'careful' | 'balanced' | 'handsoff'

export interface AppSettings {
  /** Server address the owner typed; empty = find it automatically. */
  serverUrl: string
  /** The address that worked last time (tried first when finding the server). */
  lastServerUrl: string
  apiKey: string
  /** Model id from /v1/models; empty = pick one automatically. */
  model: string
  /** Generation settings the owner changed, per model id; anything left out uses the recommended value. */
  modelSampling: Record<string, SamplingSettings>
  approval: ApprovalLevel
  maxSteps: number
  /** Default time limit for one command, in minutes. */
  commandTimeoutMin: number
  theme: Theme
  /** Where "New project" creates folders. */
  projectsDir: string
  /** The owner's own instructions, added to the system prompt in every project. */
  instructions: string
  firstRunDone: boolean
  /** Lets the RulZ Coding Agent phone app connect over Tailscale. */
  remoteEnabled: boolean
  remotePort: number
  /** Secret the phone sends to connect; made the first time phone access is turned on. */
  remoteToken: string
  /** Keep this computer awake the whole time phone access is on, so the phone can always connect. Only this computer changes it. */
  remoteStayAwake: boolean
  /** Leave the thought-process box open once the answer starts, instead of folding it away. */
  keepThinkingOpen: boolean
  /**
   * Have RulZ LLM Suite record each task as a reverse-engineering session (on its Reverse
   * Engineering page, where it is graded and exported for fine-tuning).
   */
  reRecording: boolean
  /**
   * The chosen model was on a rental (a rented computer) when it was chosen. Set by the main process
   * only; it lets the app say so when that model is gone, instead of quietly using another one.
   */
  modelRental: boolean
  /** The chosen model was an OpenRouter one when it was chosen (worked out from the model list, like `modelRental`). */
  modelCloud: boolean
  /** A Windows notification and a flashing taskbar button when the agent needs the owner or is done, while the window isn't in front. */
  notifyWhenNeeded: boolean
}

/** How the model writes its answers. Missing = the recommended value for that model. */
export interface SamplingSettings {
  temperature?: number
  topP?: number
  topK?: number
  repeatPenalty?: number
  /** Longest single answer, in tokens. */
  maxOutputTokens?: number
  /** Turn the template's thinking on or off; missing = the model's default. */
  thinking?: 'on' | 'off'
  /** For templates that take one (reasoning_effort); missing = the template's own. */
  reasoningEffort?: ReasoningEffort
  /** Most tokens to spend thinking before the answer is forced; 0 = skip thinking. */
  thinkingBudget?: number
  /** Text added when the thinking budget runs out, e.g. "Time to answer." */
  thinkingBudgetMessage?: string
}

export type ReasoningEffort = 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max'

// ---------- Connection to RulZ LLM Suite ----------

export interface ModelInfo {
  id: string
  /** True when the model is loaded in RulZ right now. */
  loaded: boolean
  /** Context length it is loaded with, when loaded. */
  loadedContext?: number
  maxContext?: number
  arch?: string
  quantization?: string
  /** Set while the model is loaded on a rental (a rented computer): what is sent to it leaves this PC. */
  rental?: ModelRental
  /** Set for a model from OpenRouter (LLM Suite 0.36): what is sent to it leaves this PC, and it may cost money. Never a rental. */
  cloud?: { provider: string; free: boolean }
}

/** A model loaded on a rented computer (from RulZ LLM Suite's `rental`, or a `vast/` path before 0.35). */
export interface ModelRental {
  label: string | null
  reconnecting: boolean
}

export type ConnectionStatus =
  /** Still looking. */
  | 'checking'
  | 'connected'
  /** Nothing answered. */
  | 'not-found'
  /** Something answered, but it isn't RulZ LLM Suite (usually LM Studio). */
  | 'other-server'
  /** RulZ answered but wants an API key (or a different one). */
  | 'needs-key'

export interface ConnectionInfo {
  status: ConnectionStatus
  url: string
  models: ModelInfo[]
  /** Address of the non-RulZ server that answered, for the "other-server" explanation. */
  otherUrl?: string
}

export type KvCacheType = 'f16' | 'bf16' | 'f32' | 'q8_0' | 'q5_1' | 'q5_0' | 'q4_1' | 'q4_0' | 'iq4_nl'

/** The load settings RulZ LLM Suite lets other apps change (GET/POST /v1/models/{id}/load-config). */
export interface LoadSettings {
  /** null = as much as fits in memory. */
  contextLength: number | null
  gpuLayers: 'auto' | 'all' | number
  flashAttention: 'auto' | 'on' | 'off'
  cacheTypeK: KvCacheType
  cacheTypeV: KvCacheType
  parallel: number
  /** GPU split; missing from RulZ LLM Suite before 0.3.7. */
  /** 'fill' (RulZ LLM Suite 0.83.0) = as many layers as fit on GPU `mainGpu` (up to fillLimitGb), then the other GPUs, then system RAM. */
  splitMode?: 'auto' | 'single' | 'custom' | 'fill'
  /** The GPU used when splitMode is 'single', and the one filled first when it is 'fill'. */
  mainGpu?: number
  /** Most VRAM in GB (0.5 to 1024) on GPU `mainGpu` when splitMode is 'fill'; null = automatic.
   *  Missing from RulZ LLM Suite before 0.83.0, which doesn't know 'fill'. */
  fillLimitGb?: number | null
  /** Proportions per GPU when splitMode is 'custom', e.g. "60,40". */
  tensorSplit?: string
  useDraft: boolean
  /** Draft (MTP) tuning; missing from RulZ LLM Suite before 0.3.7. null = llama.cpp's default. */
  draftTokens?: number | null
  draftMinTokens?: number | null
  draftPMin?: number | null
  draftSampling?: 'auto' | 'greedy' | 'probabilistic'
  draftGpu?: 'auto' | 'gpu' | 'cpu'
  draftCacheTypeK?: KvCacheType
  draftCacheTypeV?: KvCacheType
  /** Which draft: null = automatic, 'builtin' = the model's own MTP layers, or a DraftChoice id.
   *  Missing from RulZ LLM Suite before 0.3.9. */
  draftFile?: string | null
  /** MoE expert offload: 'all' keeps every expert in system RAM, N the experts of the first N layers.
   *  Missing from RulZ LLM Suite before 0.14.0. */
  cpuMoe?: 'off' | 'all' | number
}

/** A draft RulZ LLM Suite can use for a model: its built-in MTP layers or a draft file in the models folder. */
export interface DraftChoice {
  id: string
  name: string
  folder: string
  kind: string
  builtIn: boolean
}

export interface GpuInfo {
  index: number
  name: string
  memUsedMiB: number
  memTotalMiB: number
}

/** RulZ LLM Suite's memory estimate for a load config. */
export interface LoadEstimate {
  gpuBytes: number
  totalBytes: number
  verdict: 'fits' | 'partial' | 'tight' | 'unknown'
  perGpu: { index: number; name: string; share: number; bytes: number; freeBytes: number; totalBytes: number }[]
  /** Where the layers go when splitMode is 'fill'; missing when the load behaves like the automatic split. */
  fill?: FillEstimate
  /** The automatic GPU cache for experts is part of this load (RulZ LLM Suite's own setting). */
  moeCache?: boolean
}

/** What "Fill GPU n first" came to, as RulZ LLM Suite 0.83.0 reports it. */
export interface FillEstimate {
  gpus: { index: number; layers: number }[]
  /** Layers that run from system RAM. */
  cpuLayers: number
  contextLength: number | null
  /** The context was picked to fit (the setting was left empty). */
  autoContext: boolean
  /** Why layers are in system RAM: the GPUs are full, or only the limit on the filled GPU. */
  spill: 'none' | 'cap' | 'memory'
  /** The automatic GPU cache is on, but the whole model fits without it. */
  cacheUnneeded?: boolean
}

export interface ModelLoadInfo {
  /** What the model loads with next time. */
  config: LoadSettings
  /** False while the model still uses RulZ LLM Suite's general defaults. */
  custom: boolean
  maxContext?: number
  state: 'not-loaded' | 'loading' | 'ready' | 'stopping' | 'error'
  loadedContext?: number
  /** Whether the model comes with a draft (MTP) head; undefined when RulZ doesn't say. */
  hasDraft?: boolean
  /** What the automatic choice uses; null = nothing found. Undefined before RulZ LLM Suite 0.3.9. */
  defaultDraft?: { name: string; builtIn: boolean } | null
  /** Drafts that can be picked; undefined before RulZ LLM Suite 0.3.9. */
  draftChoices?: DraftChoice[]
  /** Layers with experts for a mixture-of-experts model; null for a dense one, undefined before RulZ LLM Suite 0.14.0. */
  moeLayers?: number | null
  gpus: GpuInfo[]
  estimate?: LoadEstimate
  /** Set when the answer is for one mode's load settings (RulZ LLM Suite 0.35). */
  mode?: AgentMode
  /** True when that mode has load settings of its own. */
  modeOwn?: boolean
  /** Settings were saved, but the model could not be reloaded now; this says why. */
  reloadBlocked?: string
}

// ---------- Modes (RulZ LLM Suite 0.35) ----------

/** The mode a task runs in: `re` for reverse-engineering tasks (also practice and batch), `coding` for the rest. */
export type AgentMode = 'coding' | 're'

/** One mode's settings for a model, as LLM Suite reports them (GET /v1/models/{id}/modes). */
export interface ModeSettings {
  ownLoad: boolean
  /** Request fields (temperature, top_k…) for /v1/chat/completions; null = the mode has no sampling of its own. */
  sampling: Record<string, unknown> | null
  /** The thinking fields of that sampling; null when sampling is null. */
  thinking: Record<string, unknown> | null
  /** Added to the agent's system prompt; '' = none. */
  systemPrompt: string
  /** Whether the running (or loading) settings are the ones this mode loads with; null = not loaded. */
  matches: boolean | null
}

export interface ModelModes {
  id: string
  state: 'not-loaded' | 'loading' | 'ready'
  /** Changes with every load; null when not loaded. */
  instance: string | null
  /** The all-modes API server sampling when its override is on: it replaces these fields in every request. */
  apiOverride: Record<string, unknown> | null
  modes: Record<AgentMode, ModeSettings>
}

/** What the model is doing right now, for the top bar. */
export type ModelActivity = 'idle' | 'loading' | 'working'

// ---------- Projects ----------

export interface ProjectInfo {
  path: string
  name: string
  lastOpened: number
  /**
   * Opened or created on this computer at least once (not only from the phone). Only such projects can be
   * browsed from the phone. Missing on entries written before this existed: they count as opened here.
   */
  openedHere?: boolean
}

export type StepStatus = 'running' | 'done' | 'error' | 'waiting' | 'refused' | 'skipped'

export interface Step {
  id: string
  taskId: string
  /** Plain-language title, e.g. "Installing the pieces your app needs". */
  title: string
  status: StepStatus
  /** Tool name, for the icon. */
  tool: string
  /** Exact technical detail (command, path) shown under "Show details". */
  detail?: string
  /** Command output or tool result, shown under "Show details". */
  output?: string
  /** The step has an output that was left out of this answer (see projects:current): task:stepOutput gives it. Never saved. */
  outputLeft?: true
  /** Why it was refused or failed, in plain words. */
  note?: string
}

export type FileChange = 'created' | 'changed' | 'deleted'

export interface ChangedFile {
  path: string
  change: FileChange
}

export type TimelineItem =
  | {
      id: string
      kind: 'user'
      text: string
      /** How the request was started, when not as a normal build: "Just ask", "Plan first", or "Build this" on an approved plan. */
      mode?: ReadOnlyMode | 'build'
      taskId: string
      /** Sent while the task ran; `cut` when it cut the model's reply short. */
      note?: 'queued' | 'cut'
      /** The owner's answer to a question of the running task, not a request of its own (missing in older files). */
      answer?: boolean
      /** PDFs attached to this request (older app versions and the older phone app ignore the field). */
      attachments?: PdfAttachment[]
      /** Parts of the page in the preview the owner pointed at (older app versions and the phone app ignore the field). */
      pointed?: PointedElement[]
    }
  | { id: string; kind: 'assistant'; text: string; taskId: string; /** The model's thinking before this reply, when it sent any. */ reasoning?: string }
  | {
      id: string
      kind: 'notice'
      text: string
      tone: 'info' | 'ok' | 'warn' | 'error'
      taskId?: string
      /** A file to show with a "Show in folder" button (e.g. the packaged app). */
      reveal?: string
      /**
       * Set on the notice of a "Check my app" task that found problems, and on the results notice of saved checks that found
       * broken ones: it gets a "Fix these" button (channel `run:fixCheck`, with `taskId`).
       */
      fixCheck?: boolean
      /** Set on a saved-checks results notice with broken checks: it gets a "This changed on purpose" button (channel `checks:changedOnPurpose`, with `taskId`). */
      changedOnPurpose?: boolean
      /** Set on the notice of a "Plan first" task that ended with a plan (TaskRecord.proposal): it gets a "Review plan" button. */
      reviewPlan?: boolean
      /**
       * A "Second look" report: the window shows TaskRecord.review of `taskId` in its place. `text` says the same in short,
       * for the phone app, which doesn't know the field.
       */
      review?: boolean
    }

/** How much of the model's context the conversation uses (the "Memory" meter). */
export interface ContextUsage {
  /** Tokens in the last request plus its reply. */
  used: number
  /** The model's context length. */
  size: number
  /** True when counted by the server; false when estimated. */
  exact: boolean
}

/** Speculative decoding (MTP / draft model) over a task's model turns, from llama.cpp's timings. */
export interface DraftStats {
  /** Tokens the draft proposed. */
  drafted: number
  /** Drafted tokens the model accepted. */
  accepted: number
  /** Tokens generated in the turns that drafted. */
  generated: number
  /** Generation time of those turns. */
  genMs: number
  /** Estimated generation time saved by drafting (negative when it slowed things down). */
  savedMs: number
  /** True when every turn's estimate used a measured no-drafting speed; false when some used the upper bound. */
  measured: boolean
}

export type TaskOutcome = 'running' | 'done' | 'stopped' | 'error'

/** One line of the agent's own checklist for a task (the set_plan tool). */
export interface PlanItem {
  text: string
  status: 'todo' | 'doing' | 'done'
}

/** A task that only reads the project: "Just ask" answers a question, "Plan first" ends with a plan to approve. */
export type ReadOnlyMode = 'ask' | 'plan'

export interface TaskRecord {
  id: string
  title: string
  startedAt: number
  endedAt?: number
  outcome: TaskOutcome
  /** Snapshot taken before the task, for Undo. */
  snapshot?: { kind: 'git'; commit: string } | { kind: 'copy'; dir: string }
  undone?: boolean
  /**
   * Set at the end of a task that verifiably changed nothing Undo could put back (no files, with a git restore point, and no saved
   * check added or retired): "Undo last task" in this computer's window passes over it. Missing = not known, so it is not passed over.
   */
  unchanged?: true
  /** The model never got the request (the task ended before that); missing in tasks saved by an older version. */
  unsent?: boolean
  /** What the model was asked when it differs from the shown request (a button's task), for running it again. For `readOnly` and `approvedPlan`: the owner's own words ('' when only files were attached). */
  request?: { text: string; howToRun?: boolean; share?: boolean; check?: boolean; attachments?: string[]; /** A task that only runs saved checks (no model): their ids, empty for all. */ savedChecks?: string[]; /** The task may only read the project (see ReadOnlyMode). */ readOnly?: ReadOnlyMode; /** "Build this": the approved plan the task follows; an edited request keeps it. */ approvedPlan?: string; /** The parts of the page the owner pointed at. */ pointed?: PointedElement[] }
  /** Set for a reverse-engineering task (from the RE panel). */
  re?: ReTaskInfo
  steps: Step[]
  files: ChangedFile[]
  draft?: DraftStats
  /** What the task's requests cost at OpenRouter, in dollars, summed from the servers' `usage.cost`; missing for models that report none. */
  cost?: number
  /** "Plan first": the plan the agent proposed, for the "Review plan" box; missing when the task ended without one. */
  proposal?: string
  /** The agent's checklist for this task, as it last wrote it; missing when it kept none. */
  plan?: PlanItem[]
  /** Ran with nobody watching (a batch or coding practice run); missing in tasks saved before 0.38.0. */
  unattended?: true
  /** "Second look": the report on this task's work. Removed when the task is undone, run again or deleted. */
  review?: ReviewReport
}

// ---------- "Second look" ----------

/** A file the second look did not show to the model, or only in part. */
export type LeftOut = { path: string; why: 'binary' | 'sensitive' | 'lines hidden' | 'too big' | 'no room' | 'unreadable' }

export type ReviewReport = {
  at: number
  status: 'done' | 'incomplete'
  text: string
  findings: number
  leftOut: LeftOut[]
  /** A plain sentence saying why the review is incomplete. */
  why?: string
  /** Commands ran and the restore point knows only the agent's own file changes (no Git): files are missing here. */
  unlisted?: true
}

/** The second look going on now: which task, and the status line's words. */
export interface ReviewProgress {
  taskId: string
  text: string
}

/** Everything the workspace needs when a project opens. */
/** A note the owner wrote while a task runs, waiting to go in before the agent's next step. */
export interface PendingNote {
  id: string
  text: string
}

/** An Undo that "Bring it back" can take back: its notice, and the tasks whose request can't be deleted without losing that. */
export interface UndoInfo {
  notice: string
  tasks: string[]
  /** Git isn't found now, so there is no button; it is there again once git is. */
  noGit?: true
  /** What it saved isn't there now, so there is no button. That can change until the request is deleted. */
  lost?: true
}

export interface ProjectState {
  project: ProjectInfo
  timeline: TimelineItem[]
  tasks: TaskRecord[]
  running: boolean
  prompt: PendingPrompt | null
  runCommand: string | null
  /** The owner's "Things to always remember" for this project. */
  memory: string
  context: ContextUsage | null
  /** Notes waiting for the agent's next step. */
  notes: PendingNote[]
  /** The second look going on now (since 0.38.0; older phone apps ignore it). */
  reviewing?: ReviewProgress | null
  /** The undos that can be brought back, newest (the only one with a button) last. Since 0.40.0; phone apps ignore it. */
  undos?: UndoInfo[]
}

// ---------- Questions the agent asks the owner ----------

export type RiskKind = 'install-global' | 'admin' | 'outside-project' | 'system-settings' | 'internet' | 'delete' | 'stop-programs' | 'hidden'

export interface ApprovalRequest {
  id: string
  kind: 'approval'
  /** What will happen, in plain words. */
  action: string
  /** Why the agent wants to do it (its own explanation). */
  why: string
  /** Extra warning for risky actions. */
  risk?: string
  /** The exact command or file under "Show details". */
  detail: string
  /** Asked every time, so "Allow for this task" would not apply and is not offered. */
  once?: boolean
}

export interface QuestionRequest {
  id: string
  kind: 'question'
  question: string
}

/** The loop guard or the step limit paused the task. */
export interface StuckRequest {
  id: string
  kind: 'stuck'
  message: string
  reason: 'repeating' | 'errors' | 'limit'
  /**
   * Other models that may carry on this task ("Get help from another model", sent since 0.29.0). Missing or empty: no such
   * choice (the step limit, practice, batch and "Check my app" tasks, or an older computer).
   */
  others?: StuckHelperModel[]
}

/** A model offered to carry on a stuck task. `where`: on this computer, on a rented one, or at OpenRouter (costs money). */
export interface StuckHelperModel {
  id: string
  label: string
  where: 'local' | 'rental' | 'cloud'
  vision?: boolean
}

export type PendingPrompt = ApprovalRequest | QuestionRequest | StuckRequest

export type PromptAnswer =
  | { kind: 'approval'; decision: 'allow' | 'allow-task' | 'deny' }
  /** `pointed`: parts of the page in the preview (this computer's window only). */
  | { kind: 'question'; text: string; pointed?: PointedElement[] }
  | { kind: 'stuck'; decision: 'continue' | 'change' | 'stop'; text?: string }
  /** Carry on this task with another of `others` (the settings model stays as it is). A rental's or OpenRouter model needs `offMachineOk: true`. */
  | { kind: 'stuck'; decision: 'helper'; model: string; offMachineOk?: boolean }

// ---------- Events from the agent ----------

export type AgentStatus =
  | { phase: 'idle' }
  | { phase: 'loading'; text: string }
  | { phase: 'thinking'; text: string }
  | { phase: 'working'; text: string }
  | { phase: 'waiting'; text: string }

export type AgentEvent =
  | { type: 'task-start'; projectPath: string; task: TaskRecord; item: TimelineItem }
  | { type: 'status'; projectPath: string; status: AgentStatus }
  | { type: 'item'; projectPath: string; item: TimelineItem }
  | { type: 'delta'; projectPath: string; itemId: string; text: string }
  | { type: 'reasoning'; projectPath: string; itemId: string; text: string }
  | { type: 'step'; projectPath: string; step: Step }
  | { type: 'output'; projectPath: string; stepId: string; chunk: string }
  | { type: 'files'; projectPath: string; taskId: string; files: ChangedFile[] }
  | { type: 'prompt'; projectPath: string; prompt: PendingPrompt | null }
  /** `runCommand`: how to run the app after the task (sent since 0.19.0; older versions leave it out). */
  | {
      type: 'task-end'
      projectPath: string
      task: TaskRecord
      runCommand?: string | null
      /** The model's replies kept getting cut off, so the task ended early (sent since 0.29.0). */
      cutOff?: true
      /** What the saved checks run at the end of the task found, when they ran (sent since 0.29.0). */
      checks?: { works: number; broken: number; couldNotRun: number }
    }
  | { type: 'tasks'; projectPath: string; tasks: TaskRecord[] }
  | { type: 'context'; projectPath: string; context: ContextUsage }
  | { type: 'draft'; projectPath: string; taskId: string; draft: DraftStats }
  /** What the task has cost at OpenRouter so far, in dollars (sent only for OpenRouter models; older apps ignore it). */
  | { type: 'cost'; projectPath: string; taskId: string; cost: number }
  | { type: 'notes'; projectPath: string; notes: PendingNote[] }
  /** "Second look" started, moved on or ended (null). Sent since 0.38.0; older apps ignore it. */
  | { type: 'review'; projectPath: string; review: ReviewProgress | null }
  /** What "Bring it back" can return changed (see ProjectState.undos). Sent since 0.40.0; phone apps ignore it. */
  | { type: 'undos'; projectPath: string; undos: UndoInfo[] }
  /** The agent wrote or updated its checklist (sent since 0.20.0). */
  | { type: 'plan'; projectPath: string; taskId: string; plan: PlanItem[] }

// ---------- Tool servers (set up in RulZ LLM Suite) ----------

export interface ToolServerStatus {
  name: string
  state: 'starting' | 'connected' | 'error'
  tools: number
  error?: string
  /** What the server printed (its stderr), for "Show details". */
  log: string[]
}

export interface ToolServersInfo {
  /** RulZ LLM Suite's mcp.json. */
  configPath: string
  /** Problem reading it, if any. */
  error: string | null
  /** Servers set up there (not switched off). */
  configured: string[]
  /** Servers started so far (they start the first time the agent needs a tool). */
  servers: ToolServerStatus[]
}

// ---------- Saved checks ("Keep what works working") ----------

/** How a saved check went: its steps ran and everything it expects was there, something failed, or it could not be run at all. */
export type CheckResultKind = 'works' | 'broken' | 'could-not-run'

/** A saved check as the Checks dialog lists it (this computer only; the phone gets only the results notices). */
export interface SavedCheckInfo {
  id: string
  name: string
  /** The page as stored: a path on the app's server ("/", "/cart?x=1") or an HTML file in the project. */
  page: string
  pageKind: 'file' | 'server'
  steps: number
  createdAt: number
  last?: { at: number; result: CheckResultKind; detail: string }
}

// ---------- Run my app ----------

export interface RunState {
  running: boolean
  command: string | null
  /** How the command was found, for "Show details". */
  source: 'saved' | 'detected' | 'none'
  output: string
  exitCode?: number | null
  /** A local web address seen in the output (dev servers). */
  url?: string
  /** For plain web pages: opened in the browser instead of run. The phone says "in the web browser", so never set for the preview. */
  opened?: string
  /** The owner pressed Stop (so a non-zero exit code is not an error). */
  stoppedByOwner?: boolean
  /** "Run my app" was clicked but no way to run the project was found. */
  unknown?: boolean
  /** The preview window on the computer (missing in older versions; the phone app leaves it alone). */
  preview?: RunPreview
}

/** A problem of the page in the preview, in the page's words (so data, never instructions). */
export interface PageProblem {
  /** 'script': an error in the page's code. 'missing': a file or answer of the app itself that failed. */
  kind: 'script' | 'missing'
  message: string
  source?: string
  line?: number
  /** How often it happened; counted up to 100. */
  count: number
}

export interface RunPreview {
  open: boolean
  /** 'file': a page in the project. 'server': the page of the app's own local server. */
  kind: 'file' | 'server'
  /** The page shown now: its path in the project, or on the server. */
  page: string
  /** The page did not load, crashed or stopped answering: a sentence for the owner. */
  problem?: string
  /** The problems of the page shown now, at most 20. */
  problems: PageProblem[]
  /** There are more than are listed. */
  moreProblems?: boolean
  /** The preview could not be opened, so the page was opened in the browser instead: a sentence for the owner. */
  instead?: string
}

/** The width of the page in run:screenshot: a phone's (390 x 844) or a computer's (1280 x 800). */
export type AppShotView = 'phone' | 'computer'

/** A picture of the open project's web page, as a fresh visit shows it: not signed in, first screen only. */
export interface AppShot {
  jpegBase64: string
  /** Size of the picture in pixels. */
  width: number
  height: number
  view: AppShotView
  takenAt: number
}

export type RunEvent =
  | { type: 'output'; projectPath: string; chunk: string }
  | { type: 'state'; projectPath: string; state: RunState }

export interface FileDiff {
  path: string
  before: string | null
  after: string | null
  binary: boolean
  tooLarge: boolean
}

// ---------- Wire format (OpenAI-compatible) ----------

export interface WireToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

/**
 * A piece of a message that has pictures. A picture is only a marker here (the id of a file in the attachment store, never
 * the bytes); the app turns it into the server's image format when it sends the request.
 */
export type ContentPart = { type: 'text'; text: string } | { type: 'image'; attachment: string; /** The file name, for the text that stands in for the picture when it is not sent. */ name?: string }

export interface WireMessage {
  role: 'system' | 'user' | 'assistant' | 'tool'
  /** Text, or (user messages only) text and picture markers. */
  content: string | ContentPart[]
  tool_calls?: WireToolCall[]
  tool_call_id?: string
  /** Kept here only, never sent: the task this message opens, and the timeline reply it holds. */
  task?: string
  item?: string
  /** Kept here only, never sent: set on a message the app made up to carry a page screenshot. It is no request of the owner's. */
  synthetic?: 'screenshot'
  /** Kept here only, never sent, on the message that opens a task: the app's notes its text starts with (they stay when the exchange is removed). */
  notes?: string[]
  /** Kept here only, never sent, on the message that opens a task: older steps of that task were folded into the summary. */
  folded?: boolean
}

/** Omit that works on each member of a union separately. */
export type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never


// ---------- Phone access (over Tailscale) ----------

export interface RemoteClient {
  id: string
  /** What the phone calls itself, e.g. "Pixel 9". */
  device: string
  address: string
  since: number
}

export interface RemoteStatus {
  enabled: boolean
  state: 'off' | 'starting' | 'on' | 'no-tailscale' | 'error'
  port: number
  /** This computer's Tailscale addresses (IPv4). */
  addresses: string[]
  /** This computer's Tailscale (MagicDNS) name, when known. */
  dnsName?: string
  clients: RemoteClient[]
  error?: string
}

/** What the phone needs to connect: a link (also shown as a QR code) and the parts to type by hand. */
export interface RemotePairing {
  url: string
  qrSvg: string
  host: string
  port: number
  token: string
}

/** One folder's subfolders, for choosing a folder from the phone. */
/** One entry of a project folder, for the phone's Files tab. */
export interface ProjectFileEntry {
  name: string
  kind: 'file' | 'folder'
  /** Bytes, for files (not following links). */
  size?: number
  /** A sensitive name (keys, secrets, .env, .git, ...): shown but never opened from the phone. */
  blocked?: true
  /** An installed or generated folder (node_modules, .git, ...): shown but not opened. */
  skipped?: true
}

export interface ProjectFileListing {
  /** Relative to the project, with forward slashes ("" = the project folder). */
  dir: string
  entries: ProjectFileEntry[]
  /** More entries than the list holds were left out. */
  truncated?: true
}

export type ProjectFileContent =
  | { path: string; size: number; kind: 'text'; text: string }
  /** binary: not text; tooLarge: over the size limit; blocked: a sensitive file. */
  | { path: string; size: number; kind: 'binary' | 'tooLarge' | 'blocked' }

export interface FolderListing {
  /** Empty for the list of drives. */
  path: string
  parent: string | null
  folders: string[]
}
// ---------- Reverse engineering (RE mode in RulZ LLM Suite) ----------

export type ReOutcome = 'unrated' | 'solved' | 'partial' | 'failed'
export type ReKind = 'analyse' | 'practice' | 'clone-pieces' | 'clone-full'

/** One RE session RulZ LLM Suite knows about (its own or another app's). */
export interface ReSessionSummary {
  id: string
  title: string
  /** "RulZ LLM Suite", or the app that ran it. */
  source: string
  kind: ReKind
  target: string
  goal: string
  outcome: ReOutcome
  practice?: { taskId: string; family: string; tier: string; answer?: string; expected?: string }
  responses: number
  toolRounds: number
  updatedAt: number
  /** The models the session ran with (keys); sent by RulZ LLM Suite 0.35. */
  models?: string[]
}

export interface RePracticeTaskStats {
  id: string
  family: string
  tier: string
  binary: string
  /** The task's question; {exe} stands for the program's path. */
  prompt: string
  attempts: number
  solved: number
  /** Tries graded as failed; sent by RulZ LLM Suite 0.35. */
  failed?: number
}

/** RulZ LLM Suite's RE sessions, practice tasks and prompt templates (GET /v1/re/overview). */
export interface ReOverview {
  recording: boolean
  sessions: ReSessionSummary[]
  /** `model` is there when the counts are for that one model (RulZ LLM Suite 0.35 with `?model=`); without it they cover all models. */
  practice: { kitDir: string; error?: string; model?: string; tasks: RePracticeTaskStats[] }
  /** {target} is replaced by the target path. */
  goals: { label: string; text: string }[]
  clonePieces: { label: string; text: string }[]
  /** '' = the same language as the original. */
  cloneLanguages: string[]
  /** Skills for RE tasks. Added by RulZ Coding Agent 0.26.0 and later; absent from an older computer app. */
  skills?: ReSkillsStatus
}

/** Whether RE tasks can use skills (methods the model loads with the load_skill tool), as the computer app sees it. */
export interface ReSkillsStatus {
  /** RulZ LLM Suite serves skills (0.44.0 or later) and has at least one. */
  available: boolean
  /** How many skills there are. */
  count: number
  /** RulZ LLM Suite's "Offer skills to the model": analyse and clone tasks get skills when this is on. */
  offer: boolean
  /** Why skills are not available, in the owner's words (an older RulZ LLM Suite, a failed read). */
  reason?: string
}

/** An RE task to start in the open project. `record` (default true) records it in RulZ LLM Suite. */
export type ReStartRequest =
  | { kind: 'analyse'; target: string; goal: string; record?: boolean }
  /** `skills` (default false) offers the model the skills: practice tasks are measured, so they are off unless asked for. */
  | { kind: 'practice'; taskId: string; record?: boolean; skills?: boolean }
  | { kind: 'clone'; target: string; scope: 'pieces' | 'full'; details: string; language: string; record?: boolean }

/** What a task started as an RE task was (kept on the task for recording and grading). */
export interface ReTaskInfo {
  kind: ReKind
  target: string
  goal: string
  record: boolean
  language?: string
  practice?: { taskId: string; family: string; tier: string; answer?: string | null; expected?: string; passed?: boolean }
  /** The task offered the model skills (decided at the start and kept, so running it again offers the same tools). */
  skills?: boolean
}

// ---------- Practice batch runs ----------
// Practice tasks run one after another in the open project with nobody watching, each graded, with
// a saved score per run (the scoreboard), so models can be compared on the same tasks. The run
// lives in the computer's app, so it carries on when the phone disconnects.

export type BatchItemStatus =
  | 'pending'
  | 'running'
  /** The final ANSWER line passed the task's check. */
  | 'solved'
  /** An ANSWER line that did not pass. */
  | 'wrong'
  /** A final reply without an ANSWER line. */
  | 'no-answer'
  /** Still working at the time limit. */
  | 'timeout'
  /** It could not run or be graded (task missing, model error, RulZ LLM Suite unreachable). */
  | 'error'
  /** The owner pressed Stop on this task (or "Stop now"); it does not count toward the score. */
  | 'stopped'

export interface BatchItem {
  taskId: string
  family: string
  tier: string
  /** 1 for the first try of this task in the run. */
  attempt: number
  status: BatchItemStatus
  /** The project task it ran as. */
  taskRecordId?: string
  startedAt?: number
  ms?: number
  /** Model replies that called tools. */
  toolRounds?: number
  answer?: string
  expected?: string
  error?: string
}

export interface BatchOptions {
  /** Only this task family; '' = every family. */
  family: string
  /** Leave out tasks an earlier session already solved. */
  onlyUnsolved: boolean
  /** At most this many tasks, spread over the families; 0 = all. */
  maxTasks: number
  /** Tries per task (1-10). */
  attempts: number
  /** A task still running after this long is stopped; 0 = no limit. */
  minutesPerTask: number
  /** Offer the model the skills in every task of the run (recorded, so runs with and without can be compared). */
  skills: boolean
}

export interface BatchRun {
  id: string
  /** The owner's note for telling runs apart ("base", "lora-v2"). */
  label: string
  createdAt: number
  finishedAt?: number
  /** 'running' in a saved run that is not running means the app closed during it. */
  status: 'running' | 'done' | 'stopped'
  projectPath: string
  /** The model the run started with. */
  modelName: string
  /** The run's model is an OpenRouter one: the run's `rentalOk` is then the owner's yes to OpenRouter. */
  modelCloud?: boolean
  kitDir: string
  /** Each task is recorded in RulZ LLM Suite for training. */
  record: boolean
  options: BatchOptions
  items: BatchItem[]
  /** The run was started with the owner's yes to use a model on a rented computer (or, with `modelCloud`, on OpenRouter). */
  rentalOk?: boolean
  /** Why the run stopped by itself, when it did (the model became a rental's, a rental failed…). */
  stopNote?: string
}

export interface BatchState {
  /** Saved runs, newest first. */
  runs: BatchRun[]
  /** The run going now, if any. */
  activeId: string | null
  /** A stop was asked for: 'after' finishes the task in progress first, 'now' stops it too. */
  stopping: 'after' | 'now' | null
}

// ---------- The task queue (requests that run one after another while the owner is away) ----------

/**
 * 'paused-here': the queue paused before this request started (the model check failed); it runs when the queue is
 * started again. 'stopped': its task was stopped. 'failed': its task failed, was cut off, or broke saved checks.
 */
export type QueueItemStatus = 'waiting' | 'running' | 'done' | 'stopped' | 'failed' | 'paused-here'

export interface QueueItem {
  id: string
  /** The request, as typed (at most 4,000 characters). */
  text: string
  /** Parts of the page in the preview the owner pointed at (the phone app ignores the field). */
  pointed?: PointedElement[]
  status: QueueItemStatus
  /** The task this request started, once it started. */
  taskId?: string
  /** Why it was stopped, failed or paused here. */
  note?: string
}

/** 'running' also between two requests; 'paused' after a problem or the owner's Pause/Stop. */
export type QueueRunState = 'idle' | 'running' | 'paused'

export interface QueueState {
  projectPath: string
  items: QueueItem[]
  state: QueueRunState
  /** Why the queue paused, in plain words. */
  pausedWhy?: string
  /** Pause was pressed: the queue pauses once the running task ends. */
  pausing?: boolean
}

// ---------- Save to GitHub (this computer only, never the phone) ----------

/** The private repository a project is saved to: one the app created, under the owner's GitHub login. */
export interface GithubRepoInfo {
  owner: string
  name: string
  /** GitHub's id for the repository: a rename or a transfer keeps it, a new repository with the same name doesn't. */
  id: number
  /** `owner/name` exactly as GitHub said when the app created it. */
  fullName: string
  url: string
  lastSavedAt?: number
  lastCommit?: string
}

export interface GithubStatus {
  repo: GithubRepoInfo | null
  /** Files and folders the owner chose to leave out (paths relative to the project, forward slashes). */
  leftOut: string[]
}

/** Something that stops a save: a secret, a file that is always left out, a file too big or outside the project. */
export interface GithubProblem {
  /** The file (relative path), or '' for the commit message. */
  file: string
  line?: number
  /** What is wrong, in plain words ("OpenAI API key", "over 50 MB"…). */
  what: string
  /** For a secret: its first 4 characters, then "…". */
  masked?: string
}

export type GithubPlan =
  /** The first save: the owner picks the repository's name (`why` says why the last one can't be used). */
  | { status: 'name'; login: string; proposed: string; why?: string }
  /** Nothing is sent: `why` in plain words, and each problem (the owner can leave a file out). */
  | { status: 'blocked'; why: string; problems: GithubProblem[] }
  /** Nothing changed since the last save. */
  | { status: 'nothing'; repo: GithubRepoInfo }
  | {
      status: 'ready'
      /** Pass it to github:save: the save sends exactly what was checked. */
      planId: string
      repo: { fullName: string; isNew: boolean; url?: string }
      files: number
      bytes: number
      /** Files read through for passwords and keys (every file that is sent). */
      checked: number
      leftOut: {
        /** Matched the app's fixed list (.env, keys, node_modules…). */
        fixed: string[]
        /** Left out by the owner. */
        owner: string[]
        /** Folders that are git projects of their own. */
        nested: string[]
        /** Sent binary files of a known kind (pictures, fonts, archives…): only the text inside them was checked. */
        binaries: string[]
      }
      message: string
      /** Task titles left out of the message because they look like they hold a key. */
      omittedTitles: number
    }

export interface GithubSaved {
  url: string
  fullName: string
  commit: string
  /** Something that went wrong but didn't stop the save (turning Actions off). */
  warning?: string
}

// ---------- Coding practice (built-in kit of small web-page tasks, graded by the app; computer only to start) ----------

export type CodingFamily = 'build' | 'fix'

/** One step-and-expect check of a kit task, shaped like a saved check on a file page (see main/agent/savedChecks.ts). */
export interface CodingKitCheck {
  name: string
  page: { kind: 'file'; path: string }
  actions: { do: string; target?: string; text?: string; seconds?: number }[]
  expectText: string[]
  expectAbsent: string[]
}

export interface CodingKitTask {
  id: string
  family: CodingFamily
  tier: 1 | 2 | 3
  title: string
  /** What the model is told: it names the file and every id, label and text the checks use. */
  prompt: string
  /** The starter folder (fix tasks), or null for an empty folder. */
  starter: string | null
  checks: CodingKitCheck[]
}

/** The built-in kit (resources/coding-kit/kit.json): the version never mixes in one score. */
export interface CodingKit {
  v: 1
  version: string
  tasks: CodingKitTask[]
}

/** Which tasks a run tries: every task, one family, or one task. */
export type CodingSelection = { kind: 'all' } | { kind: 'family'; family: CodingFamily } | { kind: 'task'; taskId: string }

/**
 * 'works': every check passed. 'broken': a check failed (counted against the model). 'could-not-run': a check could
 * not be done (the check window failed): not counted. 'error': the task could not run (the server, the connection, a
 * rental or OpenRouter refusing): not counted. 'stopped': the owner stopped it: not counted.
 */
export type CodingItemStatus = 'pending' | 'running' | 'works' | 'broken' | 'could-not-run' | 'error' | 'stopped'

export interface CodingItem {
  taskId: string
  family: CodingFamily
  tier: number
  /** 1 for the first try of this task in the run. */
  attempt: number
  status: CodingItemStatus
  /** The practice folder (under the app's data folder); set once the item started. */
  folder?: string
  /** The folder was deleted by the 30-day clean-up. */
  folderGone?: boolean
  /** The app's key for the folder's project data (project file, Undo snapshots): deleted with the folder. */
  projectKey?: string
  /** The model the task really used (checked against the run's model when the task resolved it). */
  model?: string
  /** The project task it ran as. */
  taskRecordId?: string
  startedAt?: number
  /** The model's time (the task), not the grading's. */
  ms?: number
  toolRounds?: number
  /** The task was stopped at the time limit (then graded as it was). */
  timedOut?: boolean
  /** Per check: its name, result and what went wrong. */
  checks?: { name: string; result: CheckResultKind; detail: string }[]
  error?: string
}

/** What the run measured: the model and the settings it ran with. Runs with the same model, fingerprint and kit version are scored together. */
export interface CodingIdentity {
  model: string
  /** A short hash of the effective coding settings (sampling incl. API override, the mode's prompt, context size, skills off). */
  fingerprint: string
  /** The same in words ("temperature 0.7 · top_p 0.8 · 64K context"). */
  settings: string
  /** The context size the model was loaded with, when known. */
  contextSize: number | null
  kitVersion: string
  appVersion: string
  rental?: boolean
  cloud?: boolean
}

export interface CodingRun {
  id: string
  createdAt: number
  finishedAt?: number
  /** 'running' in a saved run that is not running means the app closed during it. */
  status: 'running' | 'done' | 'stopped'
  selection: CodingSelection
  attempts: number
  /** Minutes each task may take. */
  minutesPerTask: number
  identity: CodingIdentity
  items: CodingItem[]
  /** Started with the owner's yes to use a model on a rented computer or at OpenRouter. */
  offMachineOk?: boolean
  /** Why the run stopped by itself (the model or its settings changed, the model was refused…). */
  stopNote?: string
}

export interface CodingState {
  runs: CodingRun[]
  activeId: string | null
  stopping: 'after' | 'now' | null
  /** The kit version on this computer (the scoreboard never mixes versions). */
  kitVersion: string | null
  /** Something the owner should know about the saved runs (a file of another version, left as it is). */
  notice?: string
}
