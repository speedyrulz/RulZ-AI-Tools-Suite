// Interfaces between the main-process modules. Each module exports a factory that returns its interface, and takes
// its dependencies as arguments (so tests can pass fakes). The orchestrator owns this file.
import type {
  InputInfo,
  InputRef,
  ApiGraph,
  BatchRequest,
  CheckpointGroup,
  ClipInfo,
  ClipRef,
  ClipUpscaleHow,
  HandoffTargets,
  Job,
  JobListRequest,
  JobSettings,
  LibraryItem,
  LibraryPage,
  LoraInfo,
  OtherJob,
  PreviewFrame,
  PromptSet,
  Recipe,
  RecipeCheck,
  ServerConfig,
  ServerStatus,
  StudioSettings,
  TestRun,
  TestSpec,
  TestStatus
} from '@shared/types'
import type { RetryRequest } from '@shared/ipc'
import type { LoraEntry } from '@shared/loraFiles'
import type { ExtendPreview } from '@shared/testExtend'
import type { GalleryQuery, TournamentFolder } from '@shared/gallery'

// ---------------------------------------------------------------------------------------------
// src/main/comfy/client.ts  -> export function createComfyClient(baseUrl: string, opts?: { fetch?: typeof fetch;
//                              WebSocket?: typeof WebSocket; clientId?: string }): ComfyClient
// One instance per server. Copied from Model Merger's client and extended.
// ---------------------------------------------------------------------------------------------
export interface SystemStats {
  comfyVersion: string
  ramTotalGiB: number
  ramFreeGiB: number
  gpuName?: string
  vramTotalMiB?: number
  vramFreeMiB?: number
  argv: string[]
}

export interface QueueState {
  running: { promptId: string; clientId?: string }[]
  pending: { promptId: string; clientId?: string }[]
}

export interface HistoryOutputFile {
  filename: string
  subfolder: string
  type: 'output' | 'temp' | 'input'
  kind: 'image' | 'video' | 'animated'
  /** M4: the server's metadata of a video output (SaveVideo: width, height, duration, fps, frame_count), when given. */
  meta?: { width?: number; height?: number; duration?: number; fps?: number; frames?: number }
}

export interface HistoryEntry {
  promptId: string
  status: 'success' | 'error' | 'running' | 'unknown'
  error?: string
  /** node id -> files that node wrote (images, gifs, videos). */
  outputs: Record<string, HistoryOutputFile[]>
  execStartMs?: number
  execEndMs?: number
}

export type ComfyEvent =
  | { type: 'status'; queueRemaining: number }
  | { type: 'execution_start'; promptId: string }
  | { type: 'executing'; promptId: string; node: string | null }
  | { type: 'progress'; promptId: string; node: string; value: number; max: number }
  | { type: 'executed'; promptId: string; node: string }
  | { type: 'execution_success'; promptId: string }
  | { type: 'execution_error'; promptId: string; message: string; nodeId?: string; nodeType?: string }
  | { type: 'execution_interrupted'; promptId: string }
  | { type: 'execution_cached'; promptId: string; nodes: string[] }
  /** Binary frame types 1 (PREVIEW_IMAGE) and 4 (PREVIEW_IMAGE_WITH_METADATA). Type 1 carries no prompt id:
   *  the caller ties it to the job its socket last saw executing (G3). */
  | { type: 'preview'; promptId?: string; mime: 'image/jpeg' | 'image/png'; bytes: Uint8Array }
  | { type: 'socket'; state: 'open' | 'closed' }

export class ComfyHttpError extends Error {
  constructor(
    message: string,
    public status: number,
    public body: unknown
  ) {
    super(message)
  }
}

export interface ComfyClient {
  readonly baseUrl: string
  readonly clientId: string
  systemStats(): Promise<SystemStats>
  objectInfo(): Promise<Record<string, unknown>> // cached per instance; refresh() clears
  refresh(): void
  listModels(folder: string): Promise<string[]> // GET /models/<folder>
  /** GET /models: the names of the server's model folders. Optional so simple fakes may leave it out; without it the
   *  size of a workflow's models is not known. */
  modelFolders?(): Promise<string[]>
  /** The workflows saved on the server (GET /api/userdata): paths in its workflows folder. Optional like modelFolders. */
  listWorkflows?(): Promise<{ path: string; modified?: number }[]>
  /** One saved workflow (GET /api/userdata/<file>), parsed; null when it is not there. Its text may hold keys: no error
   *  quotes it. Throws on a path that leaves the workflows folder. */
  readWorkflow?(path: string): Promise<unknown>
  /** GET /view_metadata/loras?filename=... -> __metadata__ or null on 404. */
  viewMetadata(folder: string, file: string): Promise<Record<string, string> | null>
  /** POST /prompt with extra_data.preview_method and, when given, Studio's own prompt_id (a canonical lowercase
   *  UUID, chosen and saved before the POST so a lost answer can be matched later). Throws ComfyHttpError
   *  (body = node_errors) on 400. */
  queuePrompt(graph: ApiGraph, extra: { previewMethod?: string; promptId?: string }): Promise<{ promptId: string; number: number }>
  /** GET /history?max_items=1: the id of the latest finished prompt (any client's), null when empty. Optional so
   *  simple fakes may leave it out; without it the scheduler never trusts model affinity. */
  latestHistoryId?(): Promise<string | null>
  queue(): Promise<QueueState>
  history(promptId: string): Promise<HistoryEntry | null>
  /** Removes pending prompts by id. Only ever called with Studio's own prompt ids. */
  deletePending(promptIds: string[]): Promise<void>
  /** Interrupts the running prompt only if it is the given one (checked against /queue first). */
  interruptIfRunning(promptId: string): Promise<boolean>
  /** POST /free: the server lets go of the models it keeps, once nothing runs. Studio sends it by itself only to a
   *  rental, which runs nothing but its jobs; to the user's own server only when they ask (Scheduler.freeMemory), or
   *  before a clip is upscaled on this PC (Scheduler.freeLocal).
   *  Optional like modelFolders. */
  freeMemory?(): Promise<void>
  /** GET /view; resolves null on 404. */
  fetchFile(file: { filename: string; subfolder: string; type: string }): Promise<Uint8Array | null>
  /** POST /upload/image (and /upload/mask with original_ref). Not used in M1 pages but part of the client. */
  uploadImage(name: string, bytes: Uint8Array, opts?: { subfolder?: string; overwrite?: boolean }): Promise<{ name: string; subfolder: string }>
  /** Opens (and keeps re-opening with backoff) the WebSocket ws(s)://.../ws?clientId=<clientId>. */
  connect(onEvent: (e: ComfyEvent) => void): () => void
}

// ---------------------------------------------------------------------------------------------
// src/main/recipes/*  -> export function createRecipes(dir: string): RecipeService
// ---------------------------------------------------------------------------------------------
export interface BuiltJob {
  graph: ApiGraph
  sentPrompt: string
  /** Model files the job loads: folder + file. */
  models: { folder: string; file: string }[]
  /** Key that identifies the loaded model set for affinity: the base model files (diffusion, text encoder, VAE,
   *  checkpoint) as 'folder/file', sorted, joined with '|'. M3: no recipe or variant id, so an edit recipe on the same
   *  files counts as the same loaded models; upscale models and LoRAs are left out (small, they do not reload). A recipe with no base model (family
   *  'upscale-model') uses 'upscale_models/<file>'. */
  modelKey: string
  /** M3: the input refs the job reads (image and mask params; clip refs for an extension), for the scheduler to
   *  upload before sending. */
  inputs: (InputRef | ClipRef)[]
}

export interface RecipeService {
  list(): Recipe[]
  get(id: string): Recipe | undefined
  /** Fills a copy of the recipe graph: params by target, model files by slot, LoRA chain inserted, output prefix
   *  set to `RulZ Studio/<jobId>`. Never text substitution. Throws on an unknown param, a link target or a bad value
   *  type. */
  build(settings: JobSettings, jobId: string, loraInfo: (file: string) => LoraInfo | undefined): BuiltJob
  /** Checks a built graph (or the recipe with given models) against one server's object info and model lists:
   *  every class_type exists, every literal value fits the input's type/range/choices, every model file is listed. */
  check(graph: ApiGraph, objectInfo: Record<string, unknown>, modelLists: Record<string, string[]>, serverId: string): RecipeCheck
}

// ---------------------------------------------------------------------------------------------
// src/main/library/*  -> export function createLibrary(opts: { appDataDir: string; getSettings: () => StudioSettings;
//                          trash: (path: string) => Promise<void>;
//                          makeThumbnail: (src: string, dest: string, maxPx: number) => Promise<void>;
//                          now?: () => number }): Library
// (index.ts passes Electron's shell.trashItem and a nativeImage-based thumbnail maker; tests pass fakes.)
// The settings files are the truth; the index (node:sqlite, <appDataDir>/library.sqlite) is rebuilt from them.
// ---------------------------------------------------------------------------------------------
export interface NewResult {
  job: Job
  outputIndex: number // 1-based
  bytes: Uint8Array
  ext: 'png' | 'jpg' | 'webp' | 'mp4' | 'webm'
  /** M4: for a video, the facts the server gave (history metadata); the library fills the rest from the job. */
  video?: { width?: number; height?: number; fps?: number; frames?: number; durationS?: number }
  /** An extended clip (LibraryItem.clip). Its frames are never filled from the job's length setting: the library
   *  refuses a result with no frames here. */
  clip?: { joins: number[] }
  apiPrompt: ApiGraph
  server: { id: string; name: string; url: string; gpuName?: string }
  recipeLabel: string
  family: string
}

export interface Library {
  /** Writes <libraryDir>/Library/YYYY-MM-DD/HHMMSS_<recipeId>_<seed>[_n].<ext> + .json, indexes it. Idempotent per
   *  (jobId, outputIndex): a second call returns the existing item. */
  add(r: NewResult): Promise<LibraryItem>
  /** Files a test's grid picture: <libraryDir>/Library/YYYY-MM-DD/HHMMSS_test_<safe name>.png + .json (the sidecar
   *  also holds `test: TestRun`), kind 'grid', id '<run.id>-1', tags ['test', 'grid']. Refuses a second grid for the
   *  same test and bytes that are not a PNG. Rebuild restores grid items from their sidecars. */
  addGrid(r: { run: TestRun; png: Uint8Array; width: number; height: number; server: LibraryItem['server'] }): Promise<LibraryItem>
  /** Any output of the job filed, or (with outputIndex) that one output. */
  has(jobId: string, outputIndex?: number): boolean
  /** Whether this item is listed, without reading it. */
  hasItem(id: string): boolean
  /** `hideWorkflowText`: a text search passes over pictures made with a workflow. Their prompts stay on this computer, so
   *  a search from the phone must not tell them by matching. Kept out of LibraryQuery, which comes from outside. */
  /** `jobIds`: with a testId, also the pictures of these jobs (those the test reuses carry another test's id). */
  query(q: GalleryQuery, opts?: { hideWorkflowText?: boolean; jobIds?: string[] }): LibraryPage
  get(id: string): LibraryItem | null
  /** The pictures (no clips and no grids) a test shows, oldest first: its own and those of `jobIds`, which it may reuse. Only
   *  their ids, for the state of its cells: the settings of thousands of pictures would take seconds to read. */
  testPictures(testId: string, jobIds: string[]): { id: string; jobId: string }[]
  setRating(id: string, rating: number): Promise<LibraryItem>
  setTags(id: string, tags: string[]): Promise<LibraryItem>
  trash(ids: string[]): Promise<{ trashed: string[]; failed: { id: string; error: string }[] }>
  tags(): string[]
  filePath(id: string): string | null
  thumbnailPath(id: string): Promise<string | null> // cached small JPEG/PNG under <appDataDir>/thumbs
  /** Indexes the outputs of these jobs that are on disk but not in the index (the app ended between the two). */
  indexFiled(jobs: Pick<Job, 'id' | 'finishedAt'>[]): void
  /** Files a copy of a clip that RulZ Video Upscaler made from `source`, with the source's settings. Its size and length
   *  come from the file itself. Throws when `file` is not a whole .mp4. */
  addUpscaled(r: { source: LibraryItem; file: string; how: ClipUpscaleHow; now: number }): Promise<LibraryItem>
  /** Reads every settings file again. The app stays usable meanwhile: reads give the old index, changes wait. */
  rebuild(): Promise<{ items: number; skipped: { file: string; reason: string }[] }>
  close(): void
}

// ---------------------------------------------------------------------------------------------
// src/main/scheduler/*  -> export function createScheduler(deps: SchedulerDeps): Scheduler
// Feed rule: a server gets Studio's next job only while it has no Studio job pending (one running + at most one
// pending each). RAM rule before any job that would load a model the server does not hold: ramFreeGiB must be
// >= need + settings.ramMarginGiB, where need = sum of the job's model file sizes (deps.fileSize, GiB) or, when any
// size is unknown, variant.ramGiB; else the job waits with a reason. Free VRAM never makes a job wait (ComfyUI's
// dynamic VRAM keeps the last models on the card until the next job asks; seen live 2026-12-10).
// "Holds" is Studio's own record (heldModelKey). It is set only when a Studio prompt finished successfully there,
// and it is believed only when proven just before dispatch: the server's latest history entry is that prompt and
// its queue holds nothing but Studio jobs with the same models. It is cleared on a failed or interrupted run, on a
// cancel, on any socket close/reconnect or failed poll, when /system_stats shows another process, and when a cold
// job is sent there. A job that relies on it still needs ramFreeGiB >= its LoRA sizes + margin.
// A cancelled job keeps its RAM reservation until a fresh /queue no longer lists its prompt. A POST whose answer is
// lost (timeout, network) keeps the job queued under Studio's own prompt id until a poll finds it or proves it absent.
// Preference: server holding the same modelKey, then faster by measured seconds per job (recipe variant x server),
// then the other; prefersNvfp4 variants go to an RTX 50xx card when one is up. Only Studio's own prompts are ever
// cancelled or deleted. Jobs are saved to <appDataDir>/jobs.json at every state change so a restart can collect them.
// ---------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------
// src/main/inputs.ts  -> export function createInputStore(opts: { getSettings: () => StudioSettings;
//                          decodeImage: (bytes: Uint8Array) => { width: number; height: number } | null;
//                          toPng: (bytes: Uint8Array) => Uint8Array | null }): InputStore
// (index.ts passes nativeImage-based helpers; tests pass fakes.) Files: <libraryDir>/Inputs/<sha256>.png, plus
// <sha256>.json { kind, width, height } next to each. Written atomically (temp file + rename); an existing file with
// the same hash is kept as it is. Nothing here deletes inputs.
// ---------------------------------------------------------------------------------------------
export interface InputStore {
  /** Stores PNG bytes; returns the existing entry when the same bytes are already stored. Throws on a non-PNG, a
   *  side over INPUT_MAX_SIDE, or more than 256 MiB. */
  add(png: Uint8Array, kind: InputInfo['kind']): Promise<InputInfo>
  /** Converts (PNG or JPEG) to PNG with toPng, then add(). */
  addFile(path: string, kind: InputInfo['kind']): Promise<InputInfo>
  /** Stores an .mp4 clip (kept as '<sha256>.mp4' + '<sha256>.json' beside the pictures) for an extension to go on
   *  from; `joins` as in LibraryItem.clip. Width, height and frames come from the file itself (never its frame rate:
   *  a joined clip reads 24.003). Throws on a file that is not an mp4 or lacks those facts, or over 256 MiB. */
  addClip(path: string, joins: number[]): Promise<ClipInfo>
  /** Facts of a stored clip; null when missing or ref is not a ClipRef (a picture ref never opens a clip). */
  clipInfo(ref: ClipRef): ClipInfo | null
  /** Facts of a stored picture; null for a clip ref. */
  info(ref: InputRef): InputInfo | null
  /** Absolute path of the stored PNG (or, for a clip ref, the .mp4), or null when missing or the ref is neither. */
  path(ref: InputRef | ClipRef): string | null
  /** The stored bytes; null when missing. Throws when the file is there but cannot be read now (locked). */
  read(ref: InputRef | ClipRef): Promise<Uint8Array | null>
}

export interface ServerHandle {
  config: ServerConfig
  client: ComfyClient
}

export interface SchedulerDeps {
  appDataDir: string
  servers: () => ServerHandle[] // enabled servers
  recipes: RecipeService
  library: Library
  loraInfo: (file: string) => LoraInfo | undefined
  getSettings: () => StudioSettings
  /** M3: where the job's input files are read for upload. Optional so M1/M2 test fakes may leave it out; a job with
   *  inputs and no store fails with a plain message. */
  inputs?: InputStore
  /** Size in bytes of a model file on that server (stat on the server's Windows folder, or over \\wsl.localhost for WSL servers); undefined if unknown. */
  fileSize: (server: ServerHandle, folder: string, file: string) => Promise<number | undefined>
  onJobs: (jobs: Job[]) => void
  onPreview: (frame: PreviewFrame) => void
  onServers: (status: ServerStatus[]) => void
  onLibraryAdded: (items: LibraryItem[]) => void
  now?: () => number
  random?: () => number
  pollMs?: number // status poll, default 2000
}

export interface Scheduler {
  start(): Promise<void> // loads jobs.json, recovers unfinished jobs, connects sockets, starts polling
  /** Clears timers, closes sockets, writes jobs.json once, then waits (bounded, ~5 s) for collects and polls in
   *  flight; after it no job state changes. Close the library only after it resolves. */
  stop(): Promise<void>
  /** M3: when the recipe has image/mask params, every ref must be stored (inputs.info not null) or this throws in
   *  plain words; req.sourceItemId, when given, is copied to each job. Inputs are uploaded inside send(), after the
   *  server is chosen and before POST /prompt (client.uploadImage(name, bytes, { subfolder: 'rulz-studio',
   *  overwrite: true }), the name being inputUploadName(ref) without the folder). An upload that fails puts the job
   *  back to waiting with the reason (no RAM reservation kept, not counted as sent, no prompt-id search); a 4xx from
   *  the upload fails the job with the server's message. */
  submit(req: BatchRequest): { batchId: string; jobIds: string[] }
  /** One batch of jobs with their own settings (test cells), in the given order; seeds exactly as given; each job
   *  carries req.testId and req.tags. Throws on 0 or more than TEST_MAX_CELLS jobs. */
  submitJobs(req: JobListRequest): { batchId: string; jobIds: string[] }
  /** Puts a new job in the place of each failed or cancelled one (same batch, number, settings and seed; a new id).
   *  Throws in plain words, with nothing changed, when one of them cannot be queued again. Window only. */
  retry(req: RetryRequest): { jobIds: string[] }
  list(): Job[]
  others(): OtherJob[]
  status(): ServerStatus[]
  refresh(): Promise<ServerStatus[]>
  /** One job, or several as one step (jobs.json is written once, and none of them is sent meanwhile). */
  cancel(jobId: string | string[]): Promise<void>
  cancelBatch(batchId: string): Promise<void>
  cancelAll(): Promise<void>
  /** The user asks ComfyUI to unload the models it keeps, for a waiting job whose canFreeMemory is set. Asks only
   *  servers whose queue is empty at that moment; throws in plain words when none was asked. */
  freeMemory(jobId: string): Promise<void>
  /** Another program is about to use the cards of this PC (src/main/clipUpscale): no job is sent to its servers until
   *  releaseLocal(), and those that wait say `reason`. Rentals and servers on other computers go on. Never saved. */
  holdLocal(reason: string): void
  releaseLocal(): void
  /** How long (ms) the servers of this PC have had nothing to do, from any program, as far as the polls say. Offline ones
   *  count as idle. 0 while Render sends a job there, one runs, or memory is being freed. */
  localIdleFor(): number
  /** Whether a job waits only because of the hold. */
  localWaiting(): boolean
  /** Asks every idle server of this PC to unload its models. One that fails is only logged. */
  freeLocal(): Promise<void>
  clearFinished(): void
}

// ---------------------------------------------------------------------------------------------
// src/main/integrations/*
// ---------------------------------------------------------------------------------------------
/** launcher.ts: export function readLauncherServers(appData: string): ServerConfig[]  (reads
 *  %APPDATA%\RulZ ComfyUI Launcher\config.json; [] when missing or unreadable). */
export type ReadLauncherServers = (appData: string) => ServerConfig[]

/** loras.ts: export function createLoraCatalog(deps): LoraCatalog. Family rules in order: training notes
 *  (modelspec.architecture, ss_base_model), folder name, layer-name patterns from the header (read over
 *  \\wsl.localhost\<distro><wslComfyRoot>\models\loras\... when the server has wslComfyRoot, or <comfyRoot>\models\loras\...
 *  for a Windows folder). Trigger words: Studio's
 *  own list (<appDataDir>/triggers.json, by header hash then file name), Model Library (read-only), training notes. */
export interface LoraCatalog {
  list(server: ServerHandle): Promise<LoraEntry[]>
  get(file: string): LoraEntry | undefined // from the last list()
  setTriggers(file: string, words: string[]): Promise<LoraEntry>
}

/** handoff.ts: export function createHandoff(deps: { library: Library; openPath; openExternal; showItemInFolder;
 *  spawn }): Handoff */
export interface Handoff {
  targets(): HandoffTargets
  imageTournament(ids: string[]): Promise<void>
  tournamentFolder(): Promise<TournamentFolder>
  openTournamentFolder(): Promise<void>
  imageGrid(ids: string[]): Promise<void>
  openInComfy(item: LibraryItem, serverUrl: string): Promise<void>
}

// ---------------------------------------------------------------------------------------------
// src/main/tests/*  -> export function createTestService(deps: TestServiceDeps): TestService  (M2)
// expand.ts is pure (no Electron, no I/O): TestSpec -> cells with final JobSettings and labels. Cell order is
// row-major; rows = y values x prompts x seeds (outer to inner), columns = x values. Tests and prompt sets are kept
// in <appDataDir>/tests.json and <appDataDir>/prompt-sets.json (atomic writes, like jobs.json).
// ---------------------------------------------------------------------------------------------
export interface TestServiceDeps {
  appDataDir: string
  recipes: RecipeService
  scheduler: Scheduler
  library: Library
  /** The LoRA list of a server (online, or the first online one). `fresh`: read again, not from a cache. */
  loras: (serverId?: string, fresh?: boolean) => Promise<LoraEntry[]>
  onTests: (tests: TestStatus[]) => void
  /** True while the test's pictures wait for likeness scores: needsGrid stays false so the grid is drawn with them. */
  holdGrid?: (testId: string) => boolean
  now?: () => number
  random?: () => number
}

export interface TestService {
  /** Reads the LoRA list of the test's server first (trigger words, the rulz-combined check), so it is async. */
  run(spec: TestSpec): Promise<TestStatus>
  preview(spec: TestSpec): { cells: number; cols: string[]; rows: string[] }
  /** Extending a test: src/shared/testExtend.ts. */
  previewExtend(testId: string, spec: TestSpec): Promise<ExtendPreview>
  extend(testId: string, spec: TestSpec, expectRender: number): Promise<TestStatus>
  list(): TestStatus[]
  saveGrid(testId: string, png: Uint8Array): Promise<string>
  cancel(testId: string): Promise<void>
  remove(testId: string): void
  checkpointGroups(serverId?: string): Promise<CheckpointGroup[]>
  promptSets(): PromptSet[]
  savePromptSet(set: Omit<PromptSet, 'id'> & { id?: string }): PromptSet[]
  removePromptSet(id: string): PromptSet[]
  /** Called by index.ts whenever the scheduler's jobs or the library change; recomputes and emits onTests. */
  refresh(): void
}
