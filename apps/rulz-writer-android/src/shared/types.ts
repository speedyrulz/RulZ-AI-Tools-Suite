// Types shared by the main process, the preload bridge and the renderer.
import type { CloudModelTag } from './cloud'
import type { EngineBuildRecord } from './engineUpdate'
import type { ModelNameRule } from './modelRules'
import type { NinferCapacity, RemoteHost } from './remote'
import type { WebToolSettings } from './web'
import type { PythonToolSettings } from './python'
import type { RagSettings, RagSource } from './rag'
import type { VoiceSettings } from './voice'

export type Theme = 'dark' | 'light' | 'system'

export type KvCacheType = 'f16' | 'bf16' | 'f32' | 'q8_0' | 'q5_1' | 'q5_0' | 'q4_1' | 'q4_0' | 'iq4_nl'

export const KV_CACHE_TYPES: KvCacheType[] = ['f16', 'bf16', 'f32', 'q8_0', 'q5_1', 'q5_0', 'q4_1', 'q4_0', 'iq4_nl']

/** Settings used to start one llama-server instance for a model. */
export interface LoadConfig {
  /** null = let llama.cpp pick (fits to memory, up to the trained context). */
  contextLength: number | null
  /** 'auto' lets llama.cpp fit layers to free memory; 'all' forces everything onto the GPU. */
  gpuLayers: 'auto' | 'all' | number
  /**
   * Mixture-of-experts offload: keep expert weights in system RAM while attention and shared
   * weights stay on the GPU. 'all' = --cpu-moe, a number N = --n-cpu-moe N (experts of the first N layers).
   */
  cpuMoe: 'off' | 'all' | number
  /**
   * Automatic GPU cache for the experts (--moe-cache-fit): the experts stay in RAM and the free VRAM holds the ones used
   * most. While it is on, cpuMoe is not used for the launch. Only llama.cpp builds of the fork have it.
   */
  moeCache: boolean
  /**
   * With the automatic GPU cache: start it with the experts it held when the model was last unloaded (--moe-cache-file),
   * so the first replies do not have to fill it again. Only newer builds of the fork have it (0.88.0).
   */
  moeCacheKeep: boolean
  /** Custom tensor placement rules (--override-tensor), one "pattern=buffer" per line, e.g. "exps=CPU". */
  overrideTensors: string
  /** 'fill' = put as many layers as fit on GPU `mainGpu` (up to fillLimitGb), then the rest on the other GPUs, then in RAM. */
  splitMode: 'auto' | 'single' | 'custom' | 'fill'
  /** GPU index used when splitMode is 'single', and the one filled first when it is 'fill'. */
  mainGpu: number
  /** Proportions per GPU when splitMode is 'custom', e.g. "3,1". */
  tensorSplit: string
  /** Most VRAM, in GB (1024^3 bytes), the model may use on GPU `mainGpu` when splitMode is 'fill'; null = as much as is safely free. */
  fillLimitGb: number | null
  flashAttention: 'auto' | 'on' | 'off'
  cacheTypeK: KvCacheType
  cacheTypeV: KvCacheType
  threads: number | null
  batchSize: number | null
  ubatchSize: number | null
  useMmap: boolean
  useMlock: boolean
  useMmproj: boolean
  /** Keep the vision projector in system RAM (--no-mmproj-offload): frees its VRAM, encodes images more slowly. */
  mmprojOnCpu: boolean
  /** Use the model's draft sidecar (MTP etc.) for speculative decoding when one exists. */
  useDraft: boolean
  /** Which draft to use: null = the one found with the model, 'builtin' = the model's own MTP layers,
   *  or the path of a draft file anywhere in the models folder. */
  draftFile: string | null
  /** Tokens to draft per step (--spec-draft-n-max); 'auto' = by the kind of draft (AUTO_DRAFT_TOKENS), null = llama.cpp's default. */
  draftTokens: number | 'auto' | null
  /** Fewest tokens worth drafting (--spec-draft-n-min); null = llama.cpp's default (0). */
  draftMinTokens: number | null
  /** Stop drafting once the draft's confidence falls below this (--spec-draft-p-min); null = default. */
  draftPMin: number | null
  /** How the draft picks its tokens (--spec-draft-sampling); 'auto' = llama.cpp's default. */
  draftSampling: 'auto' | 'greedy' | 'probabilistic'
  /** Where the draft head runs (--spec-draft-ngl): 'gpu' = all layers, 'cpu' = none. */
  draftGpu: 'auto' | 'gpu' | 'cpu'
  /** Copy longer passages that already appeared in the chat (--spec-type ngram-suffix), also without a draft. Only builds of the fork have it. */
  ngramSuffix: boolean
  /**
   * Take the model's refusal direction out at run time (--decensor, fork only). 'auto' = the build works the map out from the
   * loaded model on first load and keeps it; 'file' = use the map at `decensorFile`.
   */
  decensor: 'off' | 'auto' | 'file'
  /** The refusal map (.gguf) used when `decensor` is 'file'. */
  decensorFile: string | null
  /** How much of the refusal direction is removed (--decensor-strength); 0.1 to 2.0, 1 = the build's default. */
  decensorStrength: number
  draftCacheTypeK: KvCacheType
  draftCacheTypeV: KvCacheType
  seed: number | null
  chatTemplateFile: string
  /** The llama.cpp build to load with: the folder of its llama-server (0.73.0). '' = the app's engine (Settings). Never used on a rental. */
  engineDir: string
  /** The model's thinking default (--reasoning on/off); 'auto' = the template's own. Requests that set it themselves win. */
  thinking: 'auto' | 'on' | 'off'
  /** Server-wide reasoning effort (--reasoning-effort); 'default' = none. Not sent while thinking is 'off'. */
  reasoningEffort: ReasoningEffort
  /** Server-wide thinking budget in tokens (--reasoning-budget); null = unlimited. Not sent while thinking is 'off'. */
  thinkingBudget: number | null
  parallel: number
  /** Free-form extra llama-server arguments, appended last. */
  extraArgs: string
  /** Sampling defaults for requests that reach this model through the API server. */
  sampling: ModelSampling
  /**
   * LoRA adapters loaded with the model (one --lora each), by AdapterEntry id, in this order. `scale` is
   * the default strength: what API requests and chats without their own adapter settings get.
   */
  adapters: LoadAdapter[]
  /** Settings only a Basalt model uses (shared/basalt.ts); a llama.cpp model ignores them. */
  basalt: BasaltLoad
}

/** A drafter a Basalt pack can carry. */
export type BasaltDrafter = 'dmtp' | 'dflash2' | 'mtp'

/**
 * The part of the load settings only Basalt has. A Basalt model also uses these shared fields: contextLength, parallel,
 * thinking, reasoningEffort, thinkingBudget, seed, sampling, adapters and extraArgs. The rest are llama.cpp's.
 */
export interface BasaltLoad {
  /** The main GPU by the app's number; null = the first one Basalt can run on (an RTX 50-series card). */
  gpu: number | null
  /** More GPUs that help (the app's numbers); empty = one card. */
  moreGpus: number[]
  /** How the GPUs share the work (--gpu-mode); used only with `moreGpus`. */
  gpuMode: 'peer' | 'split' | 'tensor'
  /** The KV cache's format (--kv), one of kvFormatsOf(architecture); 'auto' = the one Basalt recommends for the model. */
  kv: string
  /** The drafter inside the pack (--drafter); 'auto' = the pack's best, 'off' = no speculative decoding. */
  drafter: 'auto' | 'off' | BasaltDrafter
  /** Tokens per draft window (--spec), 2 to 32; null = Basalt's default for the model. */
  draftWindow: number | null
  /**
   * Faster repeated text: Basalt's prompt lookup (--suffix-draft), which drafts from an earlier repeat in the chat beside
   * the drafter. true = Basalt's own default, which has it on; false = --suffix-draft 0. Only some models have it
   * (BASALT_LOOKUP_ARCHS), and nothing drafts while `drafter` is 'off'.
   */
  suffixDraft: boolean
  /** The vision encoder: 'dynamic' = on the GPU only while it reads an image, 'gpu' = always on the GPU, 'cpu', or 'off'. */
  vision: 'dynamic' | 'gpu' | 'cpu' | 'off'
  /** VRAM left free on the main GPU, in MiB (--vram-reserve-mib); null = Basalt's default. */
  vramReserveMiB: number | null
  /** RAM left free, in MiB (--ram-reserve-mib); null = Basalt's default. */
  ramReserveMiB: number | null
  /** Most RAM the experts may take, in GiB (--resident-budget-gib); null = automatic. */
  expertRamGiB: number | null
  /** RAM for earlier conversations' KV, in MiB (--conversation-cache-mib); 0 = off. */
  conversationCacheMiB: number
}

/** What the app reads from a Basalt pack's header besides `info`. */
export interface BasaltPack {
  /** Sizes by what they are, from the pack's section table. */
  expertBytes: number
  visionBytes: number
  drafterBytes: number
  /**
   * The drafters the load settings can choose between. Empty does not mean that there is none: the other kinds (DSpark,
   * DFly2, a drafter among the model's own weights) only count in drafterBytes.
   */
  drafters: BasaltDrafter[]
  /** The pack has a vision encoder. */
  vision: boolean
  /** Files the pack is split into; 1 = a single file. */
  parts: number
}

/** An adapter by AdapterEntry id with a strength; 0 = off, 1 = as trained. */
export interface LoadAdapter {
  id: string
  scale: number
}

/** An adapter a running instance loaded. Its position in LoadedInstance.adapters is llama-server's adapter id. */
export interface InstanceAdapter {
  /** AdapterEntry id (path relative to the models folder). */
  id: string
  name: string
  path: string
  /** Default scale, set on the server after loading. */
  scale: number
}

/**
 * A model's own sampling defaults. Each value is passed to llama-server at load time, so a request
 * that leaves it out gets it; null = llama.cpp's default. The app's chat sends all of its own values.
 */
export interface ModelSampling {
  temperature: number | null
  topK: number | null
  topP: number | null
  minP: number | null
  repeatPenalty: number | null
  presencePenalty: number | null
  /** DRY: penalises text that would repeat an earlier passage; multiplier 0 = off. */
  dryMultiplier: number | null
  dryBase: number | null
  dryAllowedLength: number | null
  /** -1 = the whole context, 0 = off. */
  dryPenaltyLastN: number | null
  drySequenceBreakers: string[] | null
  /** XTC: now and then drops the likeliest tokens; probability 0 = off. */
  xtcProbability: number | null
  xtcThreshold: number | null
  /** Also replace the values API requests send (e.g. Claude Code's temperature), not only fill in missing ones. */
  override: boolean
}

export interface SamplingParams {
  temperature: number
  topK: number
  topP: number
  minP: number
  repeatPenalty: number
  presencePenalty: number
  frequencyPenalty: number
  /** DRY: penalises text that would repeat an earlier passage; 0 = off (typical 0.8). */
  dryMultiplier: number
  dryBase: number
  dryAllowedLength: number
  /** -1 = the whole context, 0 = off. */
  dryPenaltyLastN: number
  /** Tokens that reset DRY's repeat matching, e.g. newline, colon, quote, asterisk. */
  drySequenceBreakers: string[]
  /** XTC: now and then drops the likeliest tokens; 0 = off (typical 0.5). */
  xtcProbability: number
  /** Tokens above this chance are candidates for XTC; above 0.5 disables XTC. */
  xtcThreshold: number
  /** Words to discourage, sent as logit_bias. */
  avoidWords: string[]
  /** Bias applied to each avoided word: 5 means -5, 100 means effectively banned. */
  avoidStrength: number
  /** null = generate until the model stops or the context is full. */
  maxTokens: number | null
  stop: string[]
  seed: number | null
  /** JSON schema text for structured output; empty = disabled. */
  jsonSchema: string
  /** Turn the template's thinking on or off (enable_thinking); 'auto' = the model's default. */
  thinking: 'auto' | 'on' | 'off'
  /** Effort level for templates that take one (reasoning_effort); 'default' = the template's own. */
  reasoningEffort: ReasoningEffort
  /** Most tokens to spend thinking before the answer is forced; null = unlimited, 0 = skip thinking. */
  thinkingBudget: number | null
  /** Text added when the thinking budget runs out, e.g. "Time to answer."; empty = none. */
  thinkingBudgetMessage: string
}

export type ReasoningEffort = 'default' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max'

export const REASONING_EFFORTS: ReasoningEffort[] = ['default', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']

export type ContextOverflow = 'stop' | 'truncateMiddle'

export interface AppSettings {
  modelsDir: string
  /** Folder containing llama-server.exe (or the exe itself). Empty = auto-detect. */
  enginePath: string
  theme: Theme
  /** False until the user picks a look in the first-run "Choose your look" dialog (or changes the theme). */
  themeChosen: boolean
  unloadPreviousOnLoad: boolean
  /** Compare the models with their Hugging Face repositories once a day (0.71.0). Off by default: it tells the Hub which repositories you have. */
  checkModelUpdates: boolean
  /** The built-in web_search and fetch_url tools (0.77.0). Off by default: they send text to the internet. */
  web: WebToolSettings
  /** The built-in run_python tool (0.78.0): Python in a sandbox. Off by default. */
  python: PythonToolSettings
  /** Document folders (0.80.0): the embedding model and how many chunks a message gets. */
  rag: RagSettings
  /** Voice in and out (0.81.0). */
  voice: VoiceSettings
  defaultLoadConfig: LoadConfig
  defaultSampling: SamplingParams
  defaultSystemPrompt: string
  contextOverflow: ContextOverflow
  expandThinking: boolean
  /** Leave a reasoning block open once the answer starts, instead of folding it away. */
  keepThinkingOpen: boolean
  rightPanelOpen: boolean
  /** Minimizing hides the window to the system tray instead of the taskbar. */
  minimizeToTray: boolean
  /** The close button hides the window to the system tray; Quit from the tray menu exits. */
  closeToTray: boolean
  /** A Windows notification when a long job ends by itself while the window is not in front. */
  notifyWhenDone: boolean
  /** Writing mode: folder holding the novel projects; '' = <Documents>\RulZ Novels. */
  writingRoot: string
  /**
   * Guided writing (0.61.0): the last Planning and Writing model pair a guided story used. A new guided story starts from it
   * (main fills it in at guided:start). '' = none.
   */
  guidedModels: { planModelId: string; writingModelId: string }
  /** Phone access (RulZ Writer for Android): listen on the Tailscale address so the phone can connect. */
  phoneEnabled: boolean
  /** Port the phone connects to. */
  phonePort: number
  /** Pairing code: '' until phone access is first turned on. Never sent to the renderer except by phone:pairing. */
  phoneToken: string
  /** Offer MCP tools to the model in chats. */
  toolsEnabled: boolean
  /** Ask before each tool call unless the tool is in allowedTools. */
  confirmToolCalls: boolean
  /** Qualified tool names that run without asking. */
  allowedTools: string[]
  /** Qualified tool names hidden from the model. */
  disabledTools: string[]
  /** How tool descriptions reach the model; see ToolMode. */
  toolMode: ToolMode
  /** Token budget for tool descriptions in on-demand mode (and the threshold for auto). */
  toolBudgetTokens: number
  /** Send older tool results shortened to their beginning and end. */
  compactToolResults: boolean
  /** At least this many of the most recent tool results are sent in full (older ones are shortened in batches). */
  keepFullToolResults: number
  apiServer: ApiServerSettings
  /** The second local engine, for .basalt models (shared/basalt.ts). */
  basalt: BasaltSettings
  /** Fast resume: llama-server keeps the processed long prompts of models on this PC on disk between loads. */
  promptCache: PromptCacheSettings
  /** Reverse engineering mode. */
  re: ReSettings
  /** Builds the llama.cpp updater made (src/main/engine/updater.ts); main only, never set by the window. */
  engineBuilds: EngineBuildRecord[]
  /** The llama-server folder Switch back returns to ('' = none); main only. */
  previousEngineDir: string
}

export interface BasaltSettings {
  /** A Basalt folder of your own (a self-built or unpacked one); '' = the one the app installed. */
  folder: string
  /** The GitHub repository releases come from, "owner/name". */
  repo: string
}

export interface PromptCacheSettings {
  enabled: boolean
  /** Size limit of the saved files; the least recently used go first. */
  maxGB: number
}

/** Fast resume, for the Settings page. */
export interface PromptCacheStatus {
  /** Where the files are. */
  folder: string
  bytes: number
  files: number
  /** Whether the llama.cpp build in use has a disk prompt cache; 'unknown' when there is none or it did not answer. */
  engine: 'yes' | 'no' | 'unknown'
}

// ---------- Reverse engineering mode ----------

export interface ReSettings {
  /** Model used for new RE sessions (id relative to the models folder); empty = the loaded model. */
  modelId: string
  /** RE training kit folder (build/tasks.jsonl and build/bin/<task>/) for practice tasks. */
  kitDir: string
  /** Record what the model sees and writes in RE sessions, for fine-tuning. */
  collect: boolean
  /** Run REA's static-analysis tools (and calc) without asking. Tools that run or attach to programs still ask. */
  autoApproveStatic: boolean
  /** Rounds of tool calls an RE session may make before it has to answer. */
  maxToolRounds: number
  /** Token budget for loaded tool descriptions in RE sessions (on-demand tool loading). */
  toolBudgetTokens: number
  /** Record API requests that other apps (RulZ Coding Agent) mark as RE sessions. */
  recordApi: boolean
  /** Rounds of tool calls a clone session may make (rebuilding takes far more than answering). */
  cloneMaxToolRounds: number
  /** Offer skills (a list in the system prompt and the rulz__load_skill tool) in interactive RE and clone sessions. */
  skills: boolean
  /** Folder with the user's own skills (`<name>/SKILL.md`); theirs win over the bundled ones. Empty = none. */
  skillsDir: string
  /** The Practice tasks panel's "Start next task" offers skills (batch runs have their own switch). */
  practiceSkills: boolean
  /** Function triage (0.111.0): interactive RE and clone sessions get rulz__rank_functions and a line about it in the system prompt. */
  triage: boolean
}

/** A clone session rebuilds part or all of the target as new source code in `outputDir`. */
export interface ReClone {
  /** 'pieces': chosen parts only; 'full': the whole program. */
  scope: 'pieces' | 'full'
  /** What to rebuild (pieces), or what to keep or leave out (full). */
  details: string
  /** Language for the new code; '' = the model picks (usually the original's). */
  language: string
  /** Folder the new code is written to; the only place the session's write tool may write. */
  outputDir: string
}

export type ReOutcome = 'unrated' | 'solved' | 'partial' | 'failed'

/** Where a practice task comes from, as recorded when its session started; missing in older recordings. */
export interface RePracticeSource {
  /** Id of the task set, see RePracticeTask.set. */
  set?: string
  /** The kit's fingerprint of the program; missing for sets made before the kit had it. */
  fingerprint?: string
}

/** Set on a conversation that is a reverse-engineering session. */
export interface ReSession {
  /** File or folder being analysed. */
  target: string
  goal: string
  /** Record this session's requests for training. */
  collect: boolean
  outcome: ReOutcome
  /** The outcome came from a practice task's automatic check, not the user. */
  autoGraded?: boolean
  notes?: string
  /**
   * Practice task from the RE training kit. `kitDir` is the kit the task was copied from, so it is
   * graded against that kit even if the kit folder setting changes later.
   */
  practice?: { taskId: string; family: string; tier: string; answer?: string; expected?: string; kitDir?: string } & RePracticeSource
  /** Set for a clone session. */
  clone?: ReClone
  /** The session's system prompt lists skills and it has the rulz__load_skill tool. Absent = no skills (older sessions). */
  skills?: boolean
  /** The session has function triage: the rulz__rank_functions tool and a line about it in the system prompt. Absent = off. */
  triage?: boolean
}

/** What the skill library holds, for the system prompt and the settings line. */
export interface ReSkillsInfo {
  /** The system prompt section; '' when there are no skills. */
  section: string
  count: number
  bundled: number
  user: number
}

/** One RE session's recorded data, as listed on the Reverse Engineering page. */
export interface ReTraceInfo {
  conversationId: string
  /** Model responses recorded. */
  responses: number
  /** Responses that asked for tools. */
  toolRounds: number
  /** Context was trimmed at some point, so the sample lacks part of the session. */
  trimmed: boolean
  /** Names of the models that replied in the session; empty when nothing was recorded. */
  models: string[]
  bytes: number
  updatedAt: number
  /** Set for a session another app ran through the API server (it has no chat here). */
  api?: ApiReSession
}

/** An RE session recorded from the API server, described by the app that ran it. */
export interface ApiReSession {
  /** The app that ran it, e.g. "RulZ Coding Agent". */
  client: string
  title: string
  target: string
  goal: string
  outcome: ReOutcome
  notes?: string
  createdAt: number
  /** What kind of RE task it was; absent = analyse. */
  kind?: ReKind
  /** A practice task from the training kit, with the answer given and the expected one once graded. */
  practice?: { taskId: string; family: string; tier: string; answer?: string; expected?: string } & RePracticeSource
}

export type ReKind = 'analyse' | 'practice' | 'clone-pieces' | 'clone-full'

/** One RE session as other apps see it (GET /v1/re/overview). */
export interface ReSessionSummary {
  /** Conversation id here, or api-<id> for a session another app ran. */
  id: string
  title: string
  /** "RulZ LLM Suite", or the app that ran it. */
  source: string
  kind: ReKind
  target: string
  goal: string
  outcome: ReOutcome
  practice?: { taskId: string; family: string; tier: string; answer?: string; expected?: string }
  /** Keys (see modelKey) of the models that answered; empty when not known. */
  models: string[]
  /** Recorded model responses and tool rounds (0 when nothing was recorded). */
  responses: number
  toolRounds: number
  updatedAt: number
}

/** A practice task with how often it was tried and solved. */
export interface RePracticeTaskStats extends RePracticeTask {
  attempts: number
  solved: number
  /** Only in an overview asked for one model. */
  failed?: number
}

/** Everything other apps need to show and start RE tasks (GET /v1/re/overview). */
export interface ReOverview {
  object: 're.overview'
  /** Whether requests marked as RE sessions are recorded. */
  recording: boolean
  /** Newest first. */
  sessions: ReSessionSummary[]
  /** `model`: the model key the counts are for (see modelKey); present only when the overview was asked for one model. */
  practice: { kitDir: string; error?: string; warning?: string; model?: string; sets: RePracticeSet[]; tasks: RePracticeTaskStats[] }
  /** Prompt templates; {target} is replaced by the target path. */
  goals: { label: string; text: string }[]
  clonePieces: { label: string; text: string }[]
  cloneLanguages: string[]
}

export interface RePracticeTask {
  id: string
  family: string
  tier: string
  binary: string
  /** Prompt with {exe} filled in for the task's work folder. */
  prompt: string
  /** Id of the task set (folder of generated tasks) the task belongs to; 'original' is <kit>/build. */
  set: string
}

/** A folder of generated tasks: the original (<kit>/build) or one under <kit>/sets/<id>. */
export interface RePracticeSet {
  id: string
  label: string
  count: number
  created?: string
  families: string[]
  seed?: number
}

export interface RePracticeInfo {
  kitDir: string
  error?: string
  /** Set when something is odd but the list is usable (a task id in two sets). */
  warning?: string
  tasks: RePracticeTask[]
  /** Task sets, the original first. */
  sets: RePracticeSet[]
}

/** What re:generateSet takes (the main process checks every field again). */
export interface ReGenerateRequest {
  label: string
  perFamily: number
  families: string[]
  /** Integer 0..2^31-1; random when left out. */
  seed?: number
}

/** Progress of the running set generation (re:generateProgress). */
export interface ReGenerateProgress {
  done: number
  total: number
  line: string
}

export interface ReExportOptions {
  outDir: string
  /** Outcomes to include; 'solved' only is rejection sampling (train on verified successes). */
  outcomes: ReOutcome[]
  /** Leave out sessions whose context was trimmed. */
  skipTrimmed: boolean
  /** Practice tasks: keep at most this many sessions per task (fewest tool rounds first). */
  maxPerTask: number
  /** Models to leave out: a session in which one of them replied is not exported. */
  skipModels?: string[]
}

export interface ReExportResult {
  outDir: string
  kept: number
  dropped: Record<string, number>
  files: string[]
}

// ---------- Local API server ----------

export interface ApiServerSettings {
  /** Start the server when the app starts. */
  autoStart: boolean
  port: number
  /** 'localhost' = 127.0.0.1 only; 'lan' = all interfaces. */
  bind: 'localhost' | 'lan'
  /** Empty = no authentication. */
  apiKey: string
  cors: boolean
  /** Unload models the server loaded after this many idle minutes; 0 = never. */
  idleUnloadMinutes: number
  /** Model used when a request names none; empty = the loaded model, or an error. */
  defaultModelId: string
  /**
   * When a request names a model the library doesn't have (e.g. Claude Code asking for
   * "claude-sonnet-…"), answer with the loaded model or the default model instead of a 404.
   */
  unknownModelFallback: boolean
  /**
   * When a request's model would not fit in GPU memory and unloading idle models would make it fit, unload them and
   * load (true); otherwise the request is refused with 409 model_wont_fit. Absent = off.
   */
  autoUnloadIdle?: boolean
  /**
   * Limit a reply's thinking so that part of its token limit is left for the answer (requestFixes.ts). Absent = on.
   */
  answerRoom?: boolean
  /** Which local model answers a name that is no model's exact name; the first matching rule counts. Absent = none. */
  modelMap?: ModelNameRule[]
}

export interface ApiServerStatus {
  running: boolean
  host: string
  port: number
  error?: string
  startedAt?: number
  requestCount: number
  /** Instances the server loaded itself, with when they were last used. */
  jitInstances: { instanceId: string; lastUsedAt: number }[]
}

export interface ApiRequestLog {
  id: string
  at: number
  method: string
  path: string
  model?: string
  /** The model name the request asked for, when the server answered with a different one. */
  requestedModel?: string
  status?: number
  durationMs?: number
  stream?: boolean
  promptTokens?: number
  completionTokens?: number
  tokensPerSecond?: number
  /** Prompt tokens the model server took from its cache, part of promptTokens. */
  cachedTokens?: number
  /** Drafted and accepted tokens, when the request drafted (a draft model or MTP). */
  draftTokens?: number
  draftAccepted?: number
  /** The model server's own id for the request (its x-request-id header; NInfer sends one). */
  upstreamRequestId?: string
  error?: string
  /** What the server changed in the request before the model got it, in plain words (documents read, for one). */
  notes?: string[]
  /** 'loading' while the server waits for a model to load. */
  phase?: 'loading' | 'running' | 'done'
}

/**
 * 'all': every enabled tool is described in every request.
 * 'dynamic': the model searches and loads the tools it needs, within toolBudgetTokens.
 * 'auto': 'all' while the enabled tools fit the budget, otherwise 'dynamic'.
 */
export type ToolMode = 'auto' | 'all' | 'dynamic'

/** Which tools a chat request offers the model. */
export interface ToolRequest {
  mode: 'all' | 'dynamic'
  /** Loaded tools (qualified names) in dynamic mode. */
  active: string[]
  /** Clone sessions: offer the write/read file tools, limited to this scope. */
  files?: FileToolScope
  /** Practice sessions: leave out the built-in tools they never get (read_pdf). */
  practice?: boolean
  /** RE sessions with skills on: offer the rulz__load_skill tool. */
  skills?: boolean
  /** RE sessions with function triage on: offer the rulz__rank_functions tool. */
  triage?: boolean
  /** Dynamic mode: the tool budget in tokens. Models run by llama-server keep tools loaded later out of the list at the start, and this limits what is put back there when a step is trimmed. */
  budget?: number
  /** Set by the chat service for models run by llama-server: tools loaded later are described in the load result, and the note says so. */
  describing?: boolean
}

/** Where the built-in write_file and read_file tools may work (clone sessions only). */
export interface FileToolScope {
  /** The only folder write_file may write in. */
  writeRoot: string
  /** The analysed file or folder; read_file may read it too, and write_file never touches it. */
  target: string
}

export interface ToolSearchHit {
  name: string
  server: string
  summary: string
}

// ---------- MCP ----------

export interface McpServerConfig {
  command?: string
  args?: string[]
  env?: Record<string, string>
  cwd?: string
  url?: string
  headers?: Record<string, string>
  disabled?: boolean
}

export interface McpToolInfo {
  /** Name the model sees: "<server>__<tool>". */
  qualifiedName: string
  server: string
  name: string
  description?: string
  inputSchema: unknown
}

export interface McpServerStatus {
  name: string
  transport: 'stdio' | 'http' | 'builtin'
  state: 'disabled' | 'connecting' | 'connected' | 'error'
  error?: string
  tools: McpToolInfo[]
  log: string[]
}

/** mcp.json as the app last read it, and any problem reading or parsing it. */
export interface McpConfigState {
  text: string
  path: string
  /** Why the file couldn't be read or used; null when it loaded fine. */
  error: string | null
  /** True when the file couldn't be read at all, so `text` may not match what is on disk. */
  readFailed: boolean
}

export interface ToolCall {
  id: string
  /** Qualified tool name as the model called it. */
  name: string
  /** Raw JSON arguments from the model. */
  arguments: string
  status: 'pending' | 'running' | 'done' | 'error' | 'denied'
  result?: string
}

export interface ToolResult {
  text: string
  isError: boolean
}

// ---------- Models ----------

export interface GgufInfo {
  architecture: string
  type?: string
  name?: string
  sizeLabel?: string
  fileType?: number
  quantization?: string
  contextLength?: number
  blockCount?: number
  embeddingLength?: number
  headCount?: number
  headCountKv?: number
  keyLength?: number
  valueLength?: number
  expertCount?: number
  expertUsedCount?: number
  /** Bytes of routed-expert weights per layer (all shards), for the MoE offload estimate. */
  expertBytesByLayer?: number[]
  /**
   * Bytes of every tensor (all shards), for tensor overrides: layer tensors under "blk.#.<rest>" with one size per
   * layer, others under their own name with one size.
   */
  tensorSizes?: Record<string, number | number[]>
  slidingWindow?: number
  /** Share of layers using sliding-window attention (their KV cache is capped at the window). */
  slidingWindowFraction?: number
  /** Per-layer sliding-window flags (true = sliding window) when the GGUF lists them; the loop layout needs them per layer. */
  slidingWindowPattern?: boolean[]
  /**
   * Hybrid models (Qwen4, Qwen3.5, Qwen3-Next, ...): true for a layer with linear attention, which keeps a small fixed state
   * instead of a KV cache that grows with the context. `headCountKv` is then the one of the other layers. Unset when every layer has a KV cache.
   */
  recurrentLayers?: boolean[]
  /** Qwen4: elements per token the sparse-attention index caches for every layer with a KV cache, on top of it. */
  indexerCacheLength?: number
  /** Output vocabulary size (<arch>.vocab_size); sizes the logits scratch buffer of Inkling models. */
  vocabSize?: number
  /** inkling2_loop: layers [start, end) are run `count` times; llama.cpp keeps a KV cache slot for every pass. */
  loop?: { start: number; end: number; count: number; varying: boolean }
  hasChatTemplate: boolean
  /** Built-in multi-token-prediction layers (nextn), usable as a draft without a separate file. */
  mtpLayers?: number
  /** Adapter files: adapter.type ("lora", "alora"). */
  adapterType?: string
  /** Adapter files: adapter.lora.alpha. */
  loraAlpha?: number
  /** Adapter files: the base model it was trained on (general.base_model.0.name, else general.basename). */
  baseModelName?: string
}

/** A LoRA adapter GGUF (general.type = "adapter") found in the models folder. */
export interface AdapterEntry {
  /** Path relative to the models folder, with forward slashes. */
  id: string
  /** File name without .gguf. */
  name: string
  path: string
  sizeBytes: number
  /** general.architecture; adapters are offered to models with the same one. */
  architecture: string
  info: GgufInfo | null
  error?: string
  modifiedAt: number
}

/** Converting a Hugging Face PEFT LoRA folder to GGUF with llama.cpp's convert_lora_to_gguf.py. */
export interface AdapterConvertRequest {
  /** Folder with adapter_config.json and adapter_model.safetensors (or .bin). */
  peftDir: string
  /** Folder with the base model's config.json (weights not needed); empty = use baseModelId or the adapter config. */
  baseDir: string
  /** Hugging Face id of the base model, read from the Hub when baseDir is empty; empty = from adapter_config.json. */
  baseModelId: string
  outType: 'f32' | 'f16' | 'bf16' | 'q8_0' | 'auto'
  /** File name for the result, written into the models folder (".gguf" added when missing). */
  outName: string
}

export interface AdapterConvertResult {
  ok: boolean
  /** The written file, when ok. */
  outPath?: string
  error?: string
  /** Last lines of the converter's output. */
  logTail: string[]
}

export interface AdapterConverterStatus {
  available: boolean
  python: string | null
  /** Path of convert_lora_to_gguf.py, found next to the llama.cpp build the engine uses. */
  script: string | null
  /** Why it isn't available. */
  error?: string
}

/** Speculative-decoding head formats llama.cpp can load from a sidecar file. */
export type DraftKind = 'mtp' | 'eagle3' | 'dflash' | 'dspark'

export interface SidecarFile {
  path: string
  sizeBytes: number
  /** Set on draft sidecars; decides the --spec-type passed to llama-server. */
  kind?: DraftKind
  /** A draft made of MTP layers inside the model file itself (path is the model; no --spec-draft-model). */
  builtIn?: boolean
}

export interface ModelEntry {
  /** Path of the primary file relative to the models folder, with forward slashes. */
  id: string
  name: string
  /** Folder relative to the models folder ('' for the root). */
  folder: string
  path: string
  files: string[]
  sizeBytes: number
  mmproj?: SidecarFile
  /** A per-layer embedding (PLE) file in the same folder that the model needs to load (llama-server --ple). */
  ple?: SidecarFile
  /** The draft used by default: built-in MTP layers, or else the separate draft file. */
  draft?: SidecarFile
  /** A separate draft file in the same folder, even when built-in layers are preferred. */
  draftSidecar?: SidecarFile
  /** Every separate draft file in the models folder, also in folders without a model; the same list on each model. */
  libraryDrafts?: SidecarFile[]
  info: GgufInfo | null
  error?: string
  modifiedAt: number
  /** A Basalt pack (.basalt): it runs on Basalt instead of llama.cpp, on this PC only (docs/basalt-design.md). Absent = llama.cpp. */
  engine?: 'basalt'
  /** Set with `engine: 'basalt'`, unless the pack could not be read (`error`). */
  basalt?: BasaltPack
  /** Runs on a vast.ai rental (docs/vast-design.md); path, files and sidecars then describe the source, not files to load here. */
  remote?: boolean
  /** A remote Hugging Face model's architecture and name, read from the start of its file; `info` stays null for it. */
  remoteArch?: { architecture: string; name?: string }
  /** A remote model that runs on NInfer instead of llama-server (docs/ninfer-rental-plan.md). */
  remoteEngine?: 'ninfer'
  /** NInfer models: the room for context earlier loads reported, newest first. */
  ninferCapacity?: NinferCapacity[]
  /** An OpenRouter model (docs/cloud-design.md): not a file, no load settings; never set together with `remote`. */
  cloud?: CloudModelTag
}

export interface MemoryEstimate {
  calibration?: { kind: 'measured' | 'corrected'; rawGpuBytes: number; samples: number; newest: number; promptTokens: number; otherBuild: boolean; offsetBytes: number }
  weightsBytes: number
  kvBytes: number | null
  overheadBytes: number
  gpuBytes: number
  totalBytes: number
  contextLength: number | null
  /** Free VRAM summed over the GPUs this config would use, if known. */
  freeVramBytes: number | null
  freeRamBytes: number
  verdict: 'fits' | 'partial' | 'tight' | 'unknown'
  /** Per-GPU breakdown of gpuBytes for the GPUs the model would use; empty when GPUs are unknown. */
  perGpu: GpuEstimate[]
  /** Expert weights the MoE offload setting keeps in system RAM (0 when off or unknown). */
  cpuExpertBytes: number
  /** Other weights kept in system RAM: by the tensor override rules, and the per-layer embedding table (0 when none or unknown). */
  cpuOverrideBytes?: number
  /** The part of cpuOverrideBytes that is a per-layer embedding table no rule mentions: llama.cpp keeps it in RAM by itself. */
  cpuTableBytes?: number
  /** Layers a set number of GPU layers leaves on the CPU, with their KV cache (0 when all are on the GPU). */
  cpuLayerBytes?: number
  /** A per-layer embedding table in a file of its own, which stays in system RAM. */
  pleFileBytes?: number
  /** The vision projector and the draft model when they are set to the CPU: files that stay in system RAM. */
  cpuExtraBytes?: number
  /** LoRA adapter weights included in the totals (0 when none). */
  adapterBytes: number
  /** Inkling models: the prompt scratch buffer (relative-position bias) that is part of the GPU numbers. */
  scratch?: ScratchEstimate
  /** Inkling loop models: the --tensor-split LLM Suite passes so the weights land as the settings say. */
  loopSplit?: LoopSplitInfo
  /** The automatic GPU cache is part of this load: the rest of the free VRAM becomes the cache (the numbers are for the base placement). */
  moeCache?: boolean
  /** "Fill one GPU first": where the layers went (absent in the other modes, and when the load behaves like Auto). */
  fill?: FillEstimate
  /** A Basalt model: how its memory was worked out (then `cpuExpertBytes` is the experts that stay in RAM). */
  basalt?: BasaltEstimate
}

/** The Basalt part of a memory estimate. */
export interface BasaltEstimate {
  /** 'plan' = worked out by Basalt itself (--gpu-plan); 'file' = only the pack's size is known, so the verdict is 'unknown'. */
  source: 'plan' | 'file'
  /** The KV format the numbers are for. */
  kv: string | null
  /** All expert weights; those that do not fit on the GPU stay in RAM. */
  expertBytes: number
  /** The part of them that fits on the GPU with the free memory of now, before any context is used. */
  expertGpuBytes: number
  /** The part of them that lies in RAM once the whole context is in use: the KV cache grows into their room. Absent = not known, or it does not fit. */
  expertRamFullBytes?: number
  /** The longest context that starts with this KV format; null = not known, or it would not help to name it (the context was left open, or something else than the context is too big). */
  maxContext: number | null
  /** Why it does not fit, or why there is no plan, in Basalt's words or the app's; absent = nothing to say. */
  why?: string
}

/** What "Fill one GPU first" worked out for this load, for the form and the estimate view. */
export interface FillEstimate {
  /** The GPU filled first (its index). */
  mainGpu: number
  /** Layers on each GPU in device order (an Inkling loop model counts its physical layers). */
  gpus: { index: number; name: string; layers: number }[]
  /** Layers that run on the CPU, out of `layers`. */
  cpuLayers: number
  /** Layers of the model, the output layer included. */
  layers: number
  contextLength: number | null
  /** The context was picked by the fill (the setting was left empty). */
  autoContext: boolean
  /** The most the model may use on the filled GPU: the cap, or 95% of what is free. */
  limitBytes: number
  /** The cap that was set, in GB; null = automatic. */
  limitGb: number | null
  /** Why layers are on the CPU: 'memory' = the GPUs are too full, 'cap' = only the limit on the filled GPU, 'none' = none are. */
  spill: 'none' | 'cap' | 'memory'
  /** The automatic GPU cache is on, but the whole model fits without it, so it loads without. */
  cacheUnneeded?: boolean
}

export interface ScratchEstimate {
  /** The scratch buffer of the GPU that overflows, else the largest one on a GPU (all of it when GPUs are unknown). */
  bytes: number
  /** Micro-batch size the estimate used. */
  ubatch: number
  /** The GPU whose scratch buffer does not fit although its weights do; null when none. */
  overflowGpu: number | null
  /** Largest micro-batch (512, 256, 128, 64, 32) below the used one with which every GPU fits; null when none does or none is needed. */
  suggestedUbatch: number | null
}

export interface LoopSplitInfo {
  /** The value after --tensor-split. */
  passed: string
  /** The weight split the user asked for (or free memory gives), in whole percents per GPU. */
  percents: number[]
}

export interface GpuEstimate {
  index: number
  name: string
  /** Fraction of the split model this GPU holds (0..1). */
  share: number
  bytes: number
  freeBytes: number
  totalBytes: number
}

// ---------- Engine and instances ----------

export interface EngineDevice {
  id: string
  name: string
  totalMiB?: number
  freeMiB?: number
}

export interface EngineInfo {
  ok: boolean
  exePath: string | null
  version?: string
  devices: EngineDevice[]
  error?: string
  searched: string[]
}

/** A llama.cpp build a model can be pinned to (0.73.0). */
export interface EngineBuildChoice {
  /** The folder to store in LoadConfig.engineDir ('' = the app's engine). */
  dir: string
  /** 'app' = the engine set in Settings; 'updater' = a build the llama.cpp updater made; 'previous' = the build used before the last switch. */
  source: 'app' | 'updater' | 'previous'
  ok: boolean
  version?: string
  error?: string
}

export type InstanceStatus = 'loading' | 'ready' | 'stopping'

export interface LoadedInstance {
  instanceId: string
  modelId: string
  modelName: string
  port: number
  pid: number | null
  status: InstanceStatus
  /** 0..1 while loading. */
  progress: number
  stage: string
  config: LoadConfig
  startedAt: number
  /** Actual context size reported by the server once ready. */
  contextLength: number | null
  hasVision: boolean
  /**
   * What the model's chat template does with effort levels, as llama-server reports it: the levels it has and the ones
   * it refuses. Absent when the build does not say or the template has no levels.
   */
  effort?: { levels: string[]; rejected: string[] }
  estimate: MemoryEstimate | null
  /** Adapters this instance loaded, in llama-server id order (index = id). Empty when none. */
  adapters: InstanceAdapter[]
  /** The vast.ai rental it runs on; absent = this PC. */
  host?: RemoteHost
  /** Runs on Basalt instead of llama-server (this PC only); absent = llama.cpp. */
  engine?: 'basalt'
  /** Runs on NInfer instead of llama-server (a rental only): /props, /tokenize and the like are answered by the app. */
  remoteEngine?: 'ninfer'
  /** NInfer: the tokens of context its memory holds (all conversations and the prefix cache), from /monitor/info; null = not read. */
  tokenCapacity?: number | null
  /** The connection to the rental is being re-made; the model is still loaded. */
  reconnecting?: boolean
  /** A connected OpenRouter model: no process, no port (0), no GPU; requests go through InstanceManager.fetch. */
  cloud?: { provider: 'openrouter'; free: boolean }
  /** The automatic GPU cache of this server; absent when the load has none. */
  moeCache?: MoeCacheInfo
}

/** What a server says about its MoE GPU cache (GET /moe-cache). 'released' = its VRAM was given back. */
export interface MoeCacheInfo {
  state: 'active' | 'released'
  configuredMiB: number
  reclaimedMiB: number
}

/** The answer of instances:moeCache. */
export interface MoeCacheResult {
  ok: boolean
  moeCache: MoeCacheInfo
  /** Why it did not work, in a sentence. */
  error?: string
}

/** Whether the llama.cpp build in use has an option, for the load form. 'unknown' = it could not be asked. */
export interface EngineOptionSupport {
  moeCache: 'yes' | 'no' | 'unknown'
  moeCacheFile: 'yes' | 'no' | 'unknown'
  ngramSuffix: 'yes' | 'no' | 'unknown'
  decensor: 'yes' | 'no' | 'unknown'
}

export interface InstanceErrorEvent {
  modelName: string
  error: string
  logTail: string[]
}

/** One idle model a load on this PC would unload to make room (VRAM-aware auto-unload). */
export interface UnloadPlanItem {
  instanceId: string
  modelId: string
  modelName: string
  /** Estimated GPU memory it gives back (its own estimate, summed over its GPUs). */
  freesBytes: number
  /** The GPUs it runs on. */
  gpus: number[]
  /** When it was last used (ready or released by a request). */
  lastUsedAt: number
}

/**
 * The answer to a load from the window that would not fit in GPU memory while unloading some idle models would make it
 * fit: nothing was unloaded or loaded; the window asks and loads again with the chosen LoadUnloadChoice.
 */
export interface LoadNeedsUnload {
  needsUnload: true
  modelId: string
  modelName: string
  unload: UnloadPlanItem[]
  /** Asked again: the models confirmed before were no longer idle, loaded or enough. */
  changed?: boolean
  /** The question in one sentence (the API server's refusal says the same). */
  message: string
}

/**
 * How a load from the window treats a model that would not fit: 'ask' answers LoadNeedsUnload instead of loading,
 * 'unload' unloads exactly these idle instances first (checked again in the load's turn), 'anyway' loads as before.
 */
/** Extra checks a window load asks main for (instances:load / instances:ensure). */
export interface LoadGuard {
  /** Refuse, with nothing unloaded, a load that would replace an instance something is using. */
  refuseReloadInUse?: boolean
}

export type LoadUnloadChoice = { mode: 'ask' } | { mode: 'unload'; instanceIds: string[] } | { mode: 'anyway' }

export interface GpuStat {
  index: number
  name: string
  memUsedMiB: number
  memTotalMiB: number
  utilPct: number
}

export interface HardwareSnapshot {
  gpus: GpuStat[]
  ramUsedBytes: number
  ramTotalBytes: number
  at: number
}

// ---------- Chat ----------

export type Role = 'system' | 'user' | 'assistant'

export interface Attachment {
  id: string
  kind: 'image' | 'text'
  name: string
  mime: string
  sizeBytes: number
  dataUrl?: string
  text?: string
}

export interface GenerationStats {
  tokensPerSecond?: number
  predictedTokens?: number
  promptTokens?: number
  cachedTokens?: number
  /** Prompt processing speed (tokens actually processed, cached ones excluded, per second). */
  promptTokensPerSecond?: number
  ttftMs?: number
  totalMs?: number
  stopReason?: string
  modelName?: string
  /** What OpenRouter charged for this reply, in micro-dollars (cloud models only). */
  costMicro?: number
}

export interface ChatMessage {
  id: string
  role: Role
  content: string
  reasoning?: string
  reasoningMs?: number
  attachments?: Attachment[]
  stats?: GenerationStats
  error?: string
  /** Tool calls the assistant made in this turn, with their results once run. */
  toolCalls?: ToolCall[]
  /** The user stopped this reply to add a note (Send now); the next user message carries its thinking. */
  interrupted?: boolean
  /** The user's verdict on this assistant reply (thumbs up or down). Absent = unrated, which is what chats saved before ratings read as. */
  rating?: 'up' | 'down'
  /** The model's own text of this assistant reply, kept when the user first edited it (`content` is then the edited text). */
  originalContent?: string
  /** `originalContent` was cut off (stopped, error, token limit), so it never counts as a rejected answer. Absent when the edit was made before 0.98.0. */
  originalIncomplete?: boolean
  /** The other versions of this reply: ones the user regenerated away, or swapped out for this one (oldest first, at most REPLACED_REPLIES_MAX). */
  replacedReplies?: ReplacedReply[]
  /** How likely each token of the reply's answer was, when the chat asked for token probabilities (Conversation.tokenProbs). */
  tokenProbs?: TokenProb[]
  /** The document chunks added to the message this reply answers (0.80.0), best first. */
  ragSources?: RagSource[]
  /** Why document folders of the chat were not searched for this reply, for people. */
  ragNote?: string
  createdAt: number
}

/** One other token the model could have picked, and its probability (0 to 1). */
export interface TokenAlt {
  t: string
  p: number
}

/** One token of a reply: its text, its probability (0 to 1) and the likeliest other picks (most likely first). */
export interface TokenProb {
  t: string
  p: number
  alts?: TokenAlt[]
}

/** The most tokens one reply keeps probabilities for; a longer reply keeps the first ones. */
export const TOKEN_PROBS_MAX = 8000
/** How many other picks a token keeps. */
export const TOKEN_ALTS = 5

/**
 * Another version of a reply (one the user regenerated away, or swapped out for another version): what the chat needs to show
 * it and bring it back, and chat export to use it as the rejected side of a pair. Entries saved before 0.98.0 have only the
 * text, the thinking, the rating and `incomplete`. Token probabilities are not kept.
 */
export interface ReplacedReply {
  id: string
  content: string
  reasoning?: string
  reasoningMs?: number
  rating?: 'up' | 'down'
  /** The reply ended on an error, was stopped, or hit the token limit, so it never counts as a rejected answer. */
  incomplete?: boolean
  stats?: GenerationStats
  error?: string
  interrupted?: boolean
  /** The model's own text, when the user had edited this version (ChatMessage.originalContent). */
  originalContent?: string
  /** ChatMessage.originalIncomplete. */
  originalIncomplete?: boolean
  ragSources?: RagSource[]
  ragNote?: string
  createdAt: number
}

/** The most replaced replies one reply keeps. */
export const REPLACED_REPLIES_MAX = 8

/** The reply ended on an error, was stopped, or hit the token limit. */
function endedEarly(r: Pick<ChatMessage, 'error' | 'interrupted' | 'stats'>): boolean {
  return !!r.error || !!r.interrupted || r.stats?.stopReason === 'stopped' || r.stats?.stopReason === 'length'
}

const hasReplyText = (m: ChatMessage): boolean => !!m.content.trim() || !!m.reasoning?.trim()

/** Oldest first; entries of the same time keep their order. */
const byCreated = (list: readonly ReplacedReply[]): ReplacedReply[] => [...list].sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0))

/** A reply as an entry of `replacedReplies`. */
export function versionOf(m: ChatMessage): ReplacedReply {
  return {
    id: m.id,
    content: m.content,
    ...(m.reasoning ? { reasoning: m.reasoning } : {}),
    ...(m.reasoningMs !== undefined ? { reasoningMs: m.reasoningMs } : {}),
    ...(m.rating ? { rating: m.rating } : {}),
    ...(endedEarly(m) ? { incomplete: true } : {}),
    ...(m.stats ? { stats: m.stats } : {}),
    ...(m.error ? { error: m.error } : {}),
    ...(m.interrupted ? { interrupted: true } : {}),
    ...(m.originalContent !== undefined ? { originalContent: m.originalContent } : {}),
    ...(m.originalIncomplete !== undefined ? { originalIncomplete: m.originalIncomplete } : {}),
    ...(m.ragSources ? { ragSources: m.ragSources } : {}),
    ...(m.ragNote ? { ragNote: m.ragNote } : {}),
    createdAt: m.createdAt
  }
}

/** Every version of a reply, oldest first: the ones it replaced and itself (an empty reply is not a version). */
export function replyVersions(m: ChatMessage): ReplacedReply[] {
  return byCreated([...(m.replacedReplies ?? []), ...(hasReplyText(m) ? [versionOf(m)] : [])])
}

/**
 * The reply with another of its versions in place: built from that version's entry only, with every other version in
 * `replacedReplies`. A reply without text is dropped, as a regenerate does. An unknown id changes nothing.
 */
export function withVersion(m: ChatMessage, versionId: string): ChatMessage {
  const list = m.replacedReplies ?? []
  const at = list.findIndex((r) => r.id === versionId)
  if (at < 0) return m
  const { incomplete, ...chosen } = list[at]
  const others = byCreated([...list.filter((_, i) => i !== at), ...(hasReplyText(m) ? [versionOf(m)] : [])])
  return {
    ...chosen,
    role: 'assistant',
    // An entry that says only `incomplete` (saved before 0.98.0) becomes a stopped reply, which the export and older versions leave out.
    ...(incomplete && !endedEarly(chosen) ? { stats: { ...chosen.stats, stopReason: 'stopped' } } : {}),
    ...(others.length ? { replacedReplies: others } : {})
  }
}

/** What a regenerate keeps of the reply it removes (and of the ones that reply had already replaced), the newest ones; [] when it is not a plain text reply. */
export function replacedRepliesOf(removed: ChatMessage | undefined): ReplacedReply[] {
  if (!removed || removed.role !== 'assistant') return []
  // A tool-call turn or an empty reply has no entry of its own, but what it had replaced is carried on.
  const all = removed.toolCalls?.length ? byCreated(removed.replacedReplies ?? []) : replyVersions(removed)
  // The reply the chat had is never the one dropped, also when it is an old version the user brought back.
  let over = all.length - REPLACED_REPLIES_MAX
  return all.filter((r) => r.id === removed.id || over-- <= 0)
}

/** The message after the user edited its text: an assistant reply keeps the model's own text the first time it changes. */
export function editedReply(m: ChatMessage, content: string): ChatMessage {
  const keep = m.role === 'assistant' && !m.toolCalls?.length && m.originalContent === undefined && m.content !== content
  // The token probabilities were of the model's text; they no longer match an edited one.
  const { tokenProbs: _probs, ...rest } = m
  return { ...(m.content !== content ? rest : m), content, ...(keep ? { originalContent: m.content, originalIncomplete: endedEarly(m) } : {}) }
}

/**
 * A reply as Continue starts on it. Its new stats will not say that it had ended early, so a reply edited before 0.98.0
 * records now whether the model's own text was cut off.
 */
export function continuedReply(m: ChatMessage): ChatMessage {
  return { ...m, error: undefined, ...(m.originalContent !== undefined ? { originalIncomplete: m.originalIncomplete ?? endedEarly(m) } : {}) }
}

/** The user message that `messages[at]` is, or belongs to the answer of. */
export function promptOf(messages: readonly ChatMessage[], at: number): ChatMessage | undefined {
  return messages.slice(0, at + 1).findLast((m) => m.role === 'user')
}

/** Where a chat export reads its chats from. */
export type ChatExportScope = { type: 'chat'; id: string } | { type: 'folder'; folder: string } | { type: 'all' }

export interface ChatDocsExportRequest {
  scope: ChatExportScope
  format: 'markdown' | 'json'
}

export interface ChatDocsExportResult {
  /** The folder the files went into. */
  outDir: string
  files: string[]
  /** Chats that could not be read (id and why), left out. */
  skipped: { id: string; reason: string }[]
}

export interface ChatTrainingExportRequest {
  scope: ChatExportScope
}

export interface ChatTrainingExportResult {
  outDir: string
  /** Chats that could not be read, left out (also listed in manifest.json as `unreadable`). */
  skipped: { id: string; reason: string }[]
  train: number
  pairs: number
  chats: number
  dropped: Record<string, number>
}

export interface Conversation {
  id: string
  title: string
  folder: string | null
  pinned: boolean
  createdAt: number
  updatedAt: number
  modelId: string | null
  systemPrompt: string
  sampling: SamplingParams
  presetId: string | null
  messages: ChatMessage[]
  /** Set once the user has answered (or acted on) the "context nearly full" handoff prompt. */
  handoffPrompted?: boolean
  /** Keep each reply token's probability and its likeliest other picks (the chat's Token probabilities switch). */
  tokenProbs?: boolean
  /** Document folders attached to this chat (0.80.0), by id: each message gets their most relevant chunks. */
  ragFolders?: string[]
  /** Tools the model has loaded in on-demand mode, least recently used first. */
  activeTools?: string[]
  /** Reverse-engineering session details; absent for ordinary chats. */
  re?: ReSession
  /**
   * This chat's adapter strengths, by AdapterEntry id. Absent or null = the loaded model's defaults. An
   * adapter the model loaded but this list leaves out keeps its default; ids the model didn't load are ignored.
   */
  adapters?: LoadAdapter[] | null
  /** Goes up with every save by the practice pool; a window copy with an older number is stale and is not saved. */
  poolRev?: number
  /**
   * Replies a regenerate removed, waiting for the new reply to the message `afterId` (saved with the chat, so a failed load or a
   * restart keeps them). The new reply takes them as its `replacedReplies`; a later send makes them stale.
   * `prompt` = the text of the user message they answered, set when it was edited since: a reply to another text does not take them.
   */
  pendingReplaced?: { afterId: string; replies: ReplacedReply[]; prompt?: string }
}

export interface ConversationSummary {
  id: string
  title: string
  folder: string | null
  pinned: boolean
  updatedAt: number
  messageCount: number
  modelId: string | null
  /** Outcome of an RE session; absent for ordinary chats. */
  reOutcome?: ReOutcome
  reTarget?: string
  rePracticeTask?: string
}

export interface Preset {
  id: string
  name: string
  systemPrompt: string
  sampling: SamplingParams
  updatedAt: number
}

/** What a chat folder gives the chats started in it (folder-settings.json). Copied into a chat, never read live. */
export interface FolderProject {
  /** Added after the preset's or the model's own system prompt. */
  instructions?: string
  presetId?: string
  /** Document folders (RagFolder ids). */
  ragFolders?: string[]
  /** Preferred model. Never loaded or connected by itself. */
  modelId?: string
}

/** A folder's name and its project settings: pairs, so that a name like '__proto__' is only text. */
export type FolderProjectEntry = [folder: string, project: FolderProject]

/** OpenAI-style message as sent to llama-server. */
export type WireContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } }

export interface WireToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

export interface WireMessage {
  role: Role | 'tool'
  content: string | WireContentPart[]
  /** Assistant thinking sent back to the template (RE sessions, within the current tool loop). */
  reasoning_content?: string
  tool_calls?: WireToolCall[]
  tool_call_id?: string
}

export interface ChatRequest {
  requestId: string
  modelId: string
  /** Use this instance of the model (it may be loaded on several hosts); an error if it is gone. */
  instanceId?: string
  /**
   * Any string the caller keeps the same for one chat (a conversation id, a run id). The requests of one session
   * stay on the instance the first one used while that is ready, so a tool round finds its prompt cache. Ignored
   * when `instanceId` is set.
   */
  sessionKey?: string
  messages: WireMessage[]
  sampling: SamplingParams
  overflow: ContextOverflow
  /** Ask the chat template to skip reasoning (honoured by templates with an enable_thinking switch). */
  disableThinking?: boolean
  /** Tools to offer the model; omitted = no tools. */
  tools?: ToolRequest
  /** Record the request and reply for this conversation's RE training data. */
  record?: { conversationId: string }
  /** The conversation's adapter strengths (Conversation.adapters); sent to llama-server as `lora`. */
  adapters?: LoadAdapter[] | null
  /** The caller already fitted the messages to the context (Writing mode): do not trim; fail if too large. */
  prefitted?: boolean
  /**
   * Fast resume: what this request's text belongs to ('chat:<conversation id>', 'writing:<project id>', 'compare:<id>',
   * 'adventure:<id>', 'wbench:<run id>'), so that deleting it also deletes the saved files that may hold the text.
   */
  resumeKey?: string
  /**
   * The window's model-gate token (gate:take). A window request to a model on this PC or a rental is refused without the
   * current holder's token. Main strips it before the request runs.
   */
  gateToken?: string
  /**
   * Ask for each answer token's probability and this many likeliest picks (1 to 20). Only a llama-server sends them
   * (not OpenRouter), and never with tools, which llama-server does not stream probabilities for.
   */
  tokenProbs?: number
  /** Document folders (0.80.0): add the chunks of these folders nearest to the last user message. */
  rag?: { folderIds: string[] }
}

export type StreamEvent =
  | { type: 'progress'; requestId: string; processed: number; total: number }
  | { type: 'delta'; requestId: string; content?: string; reasoning?: string }
  | { type: 'done'; requestId: string; stats: GenerationStats; reasoningMs?: number; toolCalls?: WireToolCall[]; tokenProbs?: TokenProb[]; ragSources?: RagSource[]; ragNote?: string }
  /** `transport`: the server could not be reached or the connection broke; says nothing about the model. */
  /** `fatal`: the same request would fail again (spending limit, key, credits), so a batch run stops. */
  | { type: 'error'; requestId: string; error: string; stats?: GenerationStats; transport?: boolean; fatal?: boolean }
