// Single source of truth for IPC channels between the renderer and the main process.
import type {
  AppSettings,
  ConnectionStatus,
  GpuInfo,
  PreflightReport,
  ServerCapabilities,
  ServerLogEvent,
  ServerState
} from './types'
import type { BlindState, BlindVote } from './blind'
import type { MergeCheck, MergeInspectRequest, MergeJob, MergeRecipe, MergeSourceKind } from './merge'
import type {
  LoraBlockTable,
  LoraBlockTableProgress,
  LoraBlockTableRequest,
  LoraMergeCheck,
  LoraMergeInspectRequest,
  LoraMergeJob,
  LoraMergeRecipe,
  LoraRankTable,
  LoraRankTableProgress,
  LoraRankTableRequest
} from './loraMerge'
import type { CombineCheck, CombineInspectRequest, CombineJob, CombineRecipe } from './combine'
import type { DiffInspectRequest, DiffInspection, DiffJob, DiffRecipe } from './diffmap'
import type { ExtractCheck, ExtractInspectRequest, ExtractJob, ExtractRecipe } from './extract'
import type { GridCellRef, GridJob, GridRequest, GridTemplateInfo, GridTwoGpuCheck, GridTwoGpuState } from './grid'
import type { GridAddChanges, GridAddPlan } from './gridAdd'
import type { GridFinishPlan } from './gridFinish'
import type { ZoomChanges } from './zoom'
import type { GridScores, LpipsInstallResult, LpipsStatus, ScoreJobState, ScoreReference } from './scores'
import type { HistoryEntry } from './history'
import type { LikenessJobState, LikenessPhoto, LikenessStatus, LikenessView } from './likeness'
import type { QueueAddRequest, QueueState } from './queue'
import type { TestSetContent, TestSetList, TestSetOpened } from './testSets'
import type {
  QuantJob,
  QuantLogEvent,
  QuantMeasureCheck,
  QuantMeasureJob,
  QuantMeasureRequest,
  QuantMix,
  QuantMixBuildRequest,
  QuantProbe,
  QuantReport,
  QuantReportMeta,
  QuantSourceInfo,
  QuantLpipsStatus,
  QuantVerifyCheck,
  QuantVerifyJob,
  QuantVerifyRequest,
  QuantKeyName,
  QuantKeysStatus,
  QuantRentalCheck,
  QuantRentalDestroy,
  QuantRentals,
  QuantVastOffer,
  VastMachinesList,
  QuickQuantRecipe
} from './quant'
import type { GridTemplateInfo as QuantWorkflowInfo } from './grid'

/** Request/response channels (renderer -> main). */
export interface IpcInvoke {
  'app:version': () => string
  'settings:get': () => AppSettings
  /** Shallow-merges top-level keys; `ownServer` is merged one level deeper. Returns the saved settings. */
  'settings:set': (patch: Partial<AppSettings>) => AppSettings
  'gpu:list': () => GpuInfo[]
  'server:preflight': () => PreflightReport
  /** `confirmed` lists the PreflightIssue codes the user accepted. Resolves when the server answers HTTP or fails. */
  'server:start': (confirmed: string[]) => ServerState
  'server:stop': () => ServerState
  'server:state': () => ServerState
  /** The last lines of the own server's log (for a page opened after start). */
  'server:log': () => string
  /** Checks the current connection (own server or URL) and returns its status. */
  'comfy:status': () => ConnectionStatus
  /** The user agreed to share the queue of a server the app did not start, for this session. */
  'comfy:acceptSharedQueue': (url: string) => ConnectionStatus
  'comfy:capabilities': () => ServerCapabilities
  /** Reads the source files' headers (own server) and checks they can be merged. Never loads weights. */
  'merge:inspect': (req: MergeInspectRequest) => MergeCheck
  /** Queues the merge on the current server. Rejects when the recipe is invalid or the queue was not accepted. */
  'merge:start': (recipe: MergeRecipe) => MergeJob
  /** Cancels a queued or running merge of this app (never other prompts). */
  'merge:cancel': (jobId: string) => MergeJob
  /** Merges of this session, newest first. */
  'merge:jobs': () => MergeJob[]
  /** Own server only: moves the saved file and its sidecar into <models>/<checkpoints|diffusion_models>/merged/ without overwriting. */
  'merge:moveToModels': (jobId: string) => MergeJob
  /** Reads the input LoRAs' headers from <models>/loras (WSL, own-server settings) and checks they can be merged. */
  'loraMerge:inspect': (req: LoraMergeInspectRequest) => LoraMergeCheck
  /** Starts a LoRA merge in the app (worker thread). Rejects when the recipe is invalid or a merge is running. */
  'loraMerge:start': (recipe: LoraMergeRecipe) => LoraMergeJob
  'loraMerge:cancel': (jobId: string) => LoraMergeJob
  /** The share of each layer's energy kept at a few target ranks, for the LoRAs as they are weighted (one LoRA is
   *  enough). Computed in the worker thread; progress comes on 'loraMerge:tableProgress'. Rejects when cancelled. */
  'loraMerge:rankTable': (req: LoraRankTableRequest) => LoraRankTable
  /** Stops the rank table being computed; true when there was one. */
  'loraMerge:rankTableCancel': () => boolean
  /** The size of each LoRA's change per block and how the LoRAs overlap there. Computed in the worker thread, in the
   *  same single slot as the rank table; progress comes on 'loraMerge:blockTableProgress'. Rejects when stopped. */
  'loraMerge:blockTable': (req: LoraBlockTableRequest) => LoraBlockTable
  /** Stops the block table being computed; true when there was one. */
  'loraMerge:blockTableCancel': () => boolean
  /** LoRA merges of this session, newest first. */
  'loraMerge:jobs': () => LoraMergeJob[]
  /** LoRA names in <models>/loras (relative, forward slashes), read from disk; works without a running server. */
  'loraMerge:list': () => string[]
  /** Model names in <models>/checkpoints or <models>/diffusion_models (relative, forward slashes), read from disk;
   *  works without a running server. */
  'extract:models': (kind: MergeSourceKind) => string[]
  /** Reads both models' headers and checks that a LoRA can be extracted. Never loads weights. */
  'extract:inspect': (req: ExtractInspectRequest) => ExtractCheck
  /** Starts an extract in WSL (CPU only). Rejects when the recipe is invalid, the check blocks, or one is running. */
  'extract:start': (recipe: ExtractRecipe) => ExtractJob
  'extract:cancel': (jobId: string) => ExtractJob
  /** Extracts of this session, newest first. */
  'extract:jobs': () => ExtractJob[]
  /** Reads the headers of the base model and the fine-tunes and checks that they can be combined. Never loads weights. The
   *  model names come from 'extract:models'. */
  'combine:inspect': (req: CombineInspectRequest) => CombineCheck
  /** Starts a TIES or DARE merge with ComfyUI's Python on Windows (CPU only). Rejects when the recipe is invalid, the check blocks, or a combine,
   *  extract or comparison runs. */
  'combine:start': (recipe: CombineRecipe) => CombineJob
  'combine:cancel': (jobId: string) => CombineJob
  /** Combines of this session, newest first. */
  'combine:jobs': () => CombineJob[]
  /** Reads both models' headers and checks that they can be compared, and returns the kept result when it still fits the
   *  files as they are now. Never loads weights. */
  'diff:inspect': (req: DiffInspectRequest) => DiffInspection
  /** Starts a comparison in WSL (CPU only, read only). Rejects when the check blocks or a comparison or extract runs. */
  'diff:start': (recipe: DiffRecipe) => DiffJob
  'diff:cancel': (jobId: string) => DiffJob
  /** The running comparison, or the last one that ended in this session; null when there was none. */
  'diff:state': () => DiffJob | null
  /** Reads and checks a template workflow (API-format JSON). With no path it opens a file dialog; null if cancelled. */
  'grid:loadTemplate': (path?: string) => GridTemplateInfo | null
  /** Starts a sample grid on the current server. Rejects when the request is invalid, the queue was not accepted, or a
   *  grid is already running. */
  'grid:start': (req: GridRequest) => GridJob
  /** Stops the running grid: deletes its pending prompts and interrupts its running one (never other prompts). On two cards
   *  each card is told on its own: when only the first card's cancel fails this rejects, the first card goes on, and a second
   *  call can finish it. */
  'grid:cancel': (gridId: string) => GridJob
  /** What "Finish missing images" would do for a stopped or partly failed sweep, and what is in its way. Changes nothing. */
  'grid:finishPlan': (gridId: string) => GridFinishPlan
  /** Makes the missing images in the same sweep. Checks everything again; rejects for a block, or a confirm of the plan whose
   *  code is not in `confirmed`, and then nothing is changed. */
  'grid:finish': (gridId: string, confirmed: string[]) => GridJob
  /** "Zoom in": starts a new sweep from a saved one, with its request and workflow and only these changes. */
  'grid:zoom': (sourceId: string, changes: ZoomChanges) => GridJob
  /** What "Add to this sweep" would copy and make with these changes, and what is in its way. Changes nothing. */
  'grid:addPlan': (sourceId: string, changes: GridAddChanges) => GridAddPlan
  /** "Add to this sweep": starts a new sweep from a saved one with these changes, copies the images that exist already and makes
   *  the rest. Checks everything again; rejects for a block, or a confirm of the plan whose code is not in `confirmed`. The
   *  source is never changed. While the images are copied grid:cancelStart stops it. */
  'grid:addTo': (sourceId: string, changes: GridAddChanges, confirmed: string[]) => GridJob
  /** True when the models, LoRAs or input files are known to have changed since this sweep was made. */
  'grid:filesChanged': (gridId: string) => boolean
  /** Whether this sweep can run on two cards, how its pages are split, and what the user must confirm. Starts nothing. The
   *  request may be unfinished. `secondIndex` picks the second card (default: the first other one). */
  'grid:checkTwoGpus': (req: GridRequest, secondIndex?: number | null) => GridTwoGpuCheck
  /** Cancels a grid:start with twoGpus or a grid:addTo that has not answered yet (it then rejects with GRID_START_CANCELLED) and
   *  stops the second server. False when there is no such start. */
  'grid:cancelStart': () => boolean
  /** What the second server is doing for a sweep right now (for a page opened later); null when nothing. */
  'grid:twoGpuState': () => GridTwoGpuState | null
  /** The second server (the other card), which only a sweep on two cards starts. The user never starts or stops it. */
  'server2:state': () => ServerState
  /** The last part of the second server's log. */
  'server2:log': () => string
  /** Grids of this session and earlier ones (read from the grid folders), newest first. */
  'grid:list': () => GridJob[]
  /** One cell image as a data: URL (image/png or the type ComfyUI returned). */
  'grid:image': (gridId: string, file: string) => string
  /** The bytes of one cell's clip (an mp4). Rejects with a plain message when it is missing or damaged. */
  'grid:clip': (gridId: string, file: string) => Uint8Array
  /** Saves a PNG the renderer composed (data: URL) through a save dialog; returns the path, or null if cancelled. */
  'grid:saveImage': (dataUrl: string, suggestedName: string) => string | null
  /** Opens the grid's folder in Explorer. */
  'grid:openFolder': (gridId: string) => void
  /** Deletes a grid folder (moves it to the Recycle Bin). */
  'grid:delete': (gridId: string) => void
  /** Saves the starred cells of a finished (or stopped) grid in its grid.json; returns the updated job. Cells outside
   *  the grid are dropped, duplicates removed. Rejects for a running grid. */
  'grid:setFavourites': (gridId: string, cells: GridCellRef[]) => GridJob
  /** The pictures and the blind votes that count (blind.json). Read only. */
  'grid:blind': (gridId: string) => BlindState
  /** Saves one blind vote; rejects for a running grid, a missing picture or a newer blind.json. */
  'grid:blindVote': (gridId: string, vote: BlindVote) => void
  /** Takes back the blind vote on these two cells. */
  'grid:blindUndo': (gridId: string, left: GridCellRef, right: GridCellRef) => void
  /** Forgets every blind vote of the grid. */
  'grid:blindClear': (gridId: string) => void
  /** Every finished merge, bake and LoRA merge (history.json) plus every grid (grid folders), newest first by
   *  createdAt. Jobs still running are not listed. */
  'history:list': () => HistoryEntry[]
  /** Removes a merge or LoRA merge entry from history.json (the saved file is not touched). For a grid use
   *  grid:delete. */
  'history:remove': (kind: 'merge' | 'loraMerge' | 'extract' | 'combine' | 'quantize' | 'quantMeasure' | 'quantVerify', jobId: string) => void
  /** Checks the bundled engine and ComfyUI's Python. `fresh` (the Check button): ask that Python now instead of using
   *  its last good answer. */
  'quant:probe': (fresh?: boolean) => QuantProbe
  /** Diffusion-model files in <models>/diffusion_models (relative, forward slashes), read from disk. */
  'quant:listModels': () => string[]
  /** Runs `mqo inspect` on one source file (CPU, reads the header only) and checks it can be quantized. */
  'quant:inspect': (name: string) => QuantSourceInfo
  /** Starts a quick quantize. Rejects when the recipe is invalid, the source check blocks, or a run is going. */
  'quant:start': (recipe: QuickQuantRecipe) => QuantJob
  /** Stops a running quantize of this app (SIGINT, then SIGKILL) and removes only its partial files. */
  'quant:cancel': (jobId: string) => QuantJob
  /** Quantize runs of this session, newest first. */
  'quant:jobs': () => QuantJob[]
  /** The log of one run of this session (for a page opened after it started); quick, mix and measure runs alike. */
  'quant:log': (jobId: string) => string
  /** Reads a calibration workflow (API-format JSON) like the Sweep page does. No path opens a file dialog; null if
   *  cancelled. */
  'quant:loadWorkflow': (path?: string) => QuantWorkflowInfo | null
  /** Checks a measurement before it starts: source, workflow, the files it loads, GPU and memory. Never loads weights. */
  /** `fresh` (the Check button): read the custom node packs now instead of using an answer of the last minute. */
  'quant:checkMeasure': (req: QuantMeasureRequest, fresh?: boolean) => QuantMeasureCheck
  /** Starts a measurement. Rejects when a check blocks, a confirm code is missing, or any quantize run is going. */
  'quant:startMeasure': (req: QuantMeasureRequest) => QuantMeasureJob
  'quant:cancelMeasure': (jobId: string) => QuantMeasureJob
  /** Measurements of this session, newest first. */
  'quant:measureJobs': () => QuantMeasureJob[]
  /** Deletes the calibration captures of a finished measurement (its report stays). Returns the updated job. */
  'quant:deleteCaptures': (jobId: string) => QuantMeasureJob
  /** Reports kept by the app, newest first. */
  'quant:reports': () => QuantReportMeta[]
  /** One report and its saved mixes. */
  'quant:report': (reportId: string) => { meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }
  /** Imports an mqo report.json (file dialog when no path; null if cancelled). */
  'quant:importReport': (path?: string) => QuantReportMeta | null
  /** Sets the source file of a report (relative to diffusion_models); the file's sha256 must match the report's. */
  'quant:setReportSource': (reportId: string, source: string) => QuantReportMeta
  /** Replaces the saved mixes of a report (names 1..80 characters, unique; at most 50 mixes). Returns what was kept. */
  'quant:saveMixes': (reportId: string, mixes: QuantMix[]) => QuantMix[]
  /** Removes a report and its mixes from the app (built files stay). */
  'quant:deleteReport': (reportId: string) => void
  /** Writes a mix's mqo recipe.json through a save dialog; returns the path, or null if cancelled. */
  'quant:exportRecipe': (reportId: string, mixId: string) => string | null
  /** Builds a saved mix into a model file (CPU), like a quick quantize; the job has kind 'mix'. */
  'quant:buildMix': (req: QuantMixBuildRequest) => QuantJob
  /** Quantized files this app built that can be verified (relative to diffusion_models; they have a .recipe.json). */
  'quant:verifiableFiles': () => string[]
  /** Checks a verification before it starts (target sidecar, source present and matching, workflow, files, GPU). */
  'quant:checkVerify': (req: QuantVerifyRequest) => QuantVerifyCheck
  /** Starts a verification. Rejects on a block, an unconfirmed confirm code, or any other quantize run going. */
  'quant:startVerify': (req: QuantVerifyRequest) => QuantVerifyJob
  'quant:cancelVerify': (jobId: string) => QuantVerifyJob
  /** Verifications of this session and earlier ones (read from <userData>/quant/verify/), newest first. */
  'quant:verifications': () => QuantVerifyJob[]
  /** One image of a finished verification as a data: URL. */
  'quant:verifyImage': (jobId: string, file: string) => string
  /** Deletes the all-int8 reference file a verification left in its run folder (results stay). */
  'quant:deleteVerifyFiles': (jobId: string) => QuantVerifyJob
  /** Removes a stored verification (its folder in the app's data); the quantized file stays. */
  'quant:deleteVerification': (jobId: string) => void
  /** Whether lpips is in the ComfyUI venv. */
  'quant:lpipsStatus': () => QuantLpipsStatus
  /** Runs `<python> -m pip install lpips` in the ComfyUI venv (only on this explicit request); log on quant:log with
   *  jobId 'lpips-install'. Resolves with the new status; rejects with pip's last lines on failure. */
  'quant:installLpips': () => QuantLpipsStatus
  /** Which cloud keys are stored (never their values) and the app SSH key. */
  'keys:status': () => QuantKeysStatus
  /** Stores one key encrypted (Electron safeStorage); refuses when encryption is not available. Empty value = clear. */
  'keys:set': (name: QuantKeyName, value: string) => QuantKeysStatus
  /** Reads VAST_API_KEY / HF_TOKEN / CIVITAI_TOKEN from a .env file (dialog when no path) and stores the ones found.
   *  Null when the dialog was cancelled. */
  'keys:importEnv': (path?: string) => QuantKeysStatus | null
  /** Makes the app SSH key pair (<app data>\ssh\id_ed25519) with Windows' ssh-keygen if it is missing; never overwrites. */
  'keys:createSshKey': () => QuantKeysStatus
  /** Adds the app SSH public key to the vast.ai account (POST /ssh/) on the user's explicit click; no-op if it is there. */
  'keys:addSshKeyToVast': () => QuantKeysStatus
  /** target "vast": the offer and cost mqo would rent now (`mqo run job.json --dry-run`); rents nothing. */
  'quant:vastDryRun': (req: QuantMeasureRequest) => QuantVastOffer
  /** Asks vast.ai whether the rental of this measurement is gone (all other open rentals are checked along with it). */
  'quant:checkRental': (jobId: string) => QuantRentalCheck
  /** The rentals that are not known to be over, and machines no record knows, as far as the app knows now. Asks nobody. */
  'quant:rentals': () => QuantRentals
  /** Asks vast.ai about all of them now. Also done after every rental run, at app start and when Windows wakes up. */
  'quant:checkRentals': () => QuantRentals
  /** Destroys one machine (`instanceId`, from QuantOpenRental.machines) of one open rental, after the user confirmed it.
   *  Rejects while that run is still going and for a machine that is not in the rental's record. */
  'quant:destroyRental': (rentalId: string, instanceId: number) => QuantRentalDestroy
  /** "I checked the vast.ai console": closes a rental whose state is unknown. Rejects while its machine is still listed. */
  'quant:dismissRental': (rentalId: string) => QuantRentals
  /** The shared lists of ignored and favorite vast.ai machines (read fresh; an unreadable file gives empty lists plus `error`). */
  'machines:list': () => VastMachinesList
  /** Ignores a machine (never stops or destroys anything); takes it off the favorites. Refuses when the file is damaged or newer. */
  'machines:ignore': (machineId: number, note?: string, gpu?: string | null) => VastMachinesList
  'machines:unignore': (machineId: number) => VastMachinesList
  /** Stars a machine (dph = total $/hour seen); takes it off the ignored list. */
  'machines:favorite': (machineId: number, note?: string, gpu?: string | null, dph?: number | null) => VastMachinesList
  'machines:unfavorite': (machineId: number) => VastMachinesList
  /** Diffusion-model files for the Sweep's "Model file" columns (relative to diffusion_models), from disk. */
  'grid:listModelFiles': () => string[]
  /** The saved scores of a grid (scores.json), the Model A alone images kept, and why scoring cannot run. Read only. */
  'grid:scores': (gridId: string) => GridScores
  /** Scores a finished or stopped sweep against a reference (a column, or Model A alone, which renders one image per page
   *  first when none is kept or `rerender` is true). One job at a time. Rejects with a plain message when it cannot start. */
  'grid:scoreStart': (gridId: string, reference: ScoreReference, rerender: boolean) => ScoreJobState
  /** Stops the running scoring or reference render of this grid; earlier saved scores stay. */
  'grid:scoreCancel': (gridId: string) => ScoreJobState | null
  /** The running job, or the last one that ended in this session (for a page opened later); null when none. */
  'grid:scoreState': () => ScoreJobState | null
  /** Whether RulZ AI Trainer can score likeness (runs its `check`), and the reference photos chosen last. */
  'likeness:status': () => LikenessStatus
  /** Opens a file dialog for the reference photos; the last list stays when it is cancelled. */
  'likeness:pickPhotos': () => LikenessPhoto[]
  /** The saved likeness scores of a grid, as far as they fit its images now. Read only. */
  'likeness:view': (gridId: string) => LikenessView
  /** Downloads the missing scoring models with the Trainer's own code. */
  'likeness:download': () => LikenessJobState
  /** Scores the finished images of a grid against the chosen photos, on the CPU. One run at a time. */
  'likeness:start': (gridId: string) => LikenessJobState
  'likeness:cancel': () => LikenessJobState | null
  /** The run that is going, or the last one that ended in this session; null when none. */
  'likeness:state': () => LikenessJobState | null
  /** Whether LPIPS is installed in the app's own folder (<app data>\python-libs\lpips), and whether an install runs. */
  'lpips:status': () => LpipsStatus
  /** Installs the lpips package into the app's own folder with ComfyUI's Python (`pip install --target`, no dependencies),
   *  never into ComfyUI's folder. Resolves with what happened; a failed install is a result with ok false. */
  'lpips:install': () => LpipsInstallResult
  /** The job queue: its entries, whether it runs, and what it waits for. */
  'queue:get': () => QueueState
  /** Adds a job (the same recipe the page's start button sends). Rejects when the recipe is not valid, the queue is full or
   *  locked, or the recipe's file cannot be read. Never starts the queue. */
  'queue:add': (req: QueueAddRequest) => QueueState
  /** Starts the queue: the waiting jobs run one after another until none is left, a job fails (when the queue stops then)
   *  or "pause" is pressed. Also cancels a pending "pause after this job". */
  'queue:start': () => QueueState
  /** The job going now ends normally, then the queue stops. */
  'queue:pause': () => QueueState
  /** Cancels the job going now (the service's own cancel); the queue goes on with the next one. */
  'queue:cancelCurrent': () => QueueState
  /** Removes a waiting or ended entry. */
  'queue:remove': (id: string) => QueueState
  /** Moves a waiting entry one place up (-1) or down (1) among the waiting ones. */
  'queue:move': (id: string, dir: -1 | 1) => QueueState
  /** Makes an ended entry wait again, at the end of the list, with a new stamp. */
  'queue:retry': (id: string) => QueueState
  /** Removes every ended entry. */
  'queue:clearFinished': () => QueueState
  'queue:setStopOnFailure': (value: boolean) => QueueState
  /** The Sweep page's saved test sets (test-sets.json). */
  'testSets:list': () => TestSetList
  /** One set, and whether its workflow file is still the saved one. */
  'testSets:open': (id: string) => TestSetOpened
  /** Saves a new set. Rejects for a taken or bad name, at the limit, or a workflow with a problem. */
  'testSets:save': (name: string, content: TestSetContent) => TestSetList
  /** Replaces what a set holds (its name stays) and stores the workflow as it is now. */
  'testSets:update': (id: string, content: TestSetContent) => TestSetList
  'testSets:rename': (id: string, name: string) => TestSetList
  'testSets:delete': (id: string) => TestSetList
}

/** Push channels (main -> renderer). */
export interface IpcEvents {
  'server:state': ServerState
  'server:log': ServerLogEvent
  'comfy:status': ConnectionStatus
  'merge:job': MergeJob
  'loraMerge:job': LoraMergeJob
  'loraMerge:tableProgress': LoraRankTableProgress
  'loraMerge:blockTableProgress': LoraBlockTableProgress
  'extract:job': ExtractJob
  'combine:job': CombineJob
  'diff:job': DiffJob
  'grid:job': GridJob
  /** The second server is being checked, started or stopped for a sweep; null when that is over. */
  'grid:twoGpuState': GridTwoGpuState | null
  'server2:state': ServerState
  'server2:log': ServerLogEvent
  /** The state of the scoring or reference render changed. */
  'grid:score': ScoreJobState
  /** The likeness scoring or the download of its models changed. */
  'likeness:job': LikenessJobState
  /** A merge or LoRA merge reached a final status and was added to history.json (grids: use grid:job). */
  'history:changed': null
  'quant:job': QuantJob
  'quant:log': QuantLogEvent
  'quant:measureJob': QuantMeasureJob
  'quant:verifyJob': QuantVerifyJob
  /** The open rentals or machines without a record changed, or a check began or ended. */
  'quant:rentalsChanged': QuantRentals
  /** The list of kept reports changed (a measurement finished, an import, a delete). */
  'quant:reportsChanged': null
  /** The whole queue state changed (progress of the job going stays on the job's own events). */
  'queue:state': QueueState
}

export type InvokeChannel = keyof IpcInvoke
export type EventChannel = keyof IpcEvents

export interface RulzApi {
  invoke<K extends InvokeChannel>(
    channel: K,
    ...args: Parameters<IpcInvoke[K]>
  ): Promise<Awaited<ReturnType<IpcInvoke[K]>>>
  on<K extends EventChannel>(channel: K, listener: (payload: IpcEvents[K]) => void): () => void
  /** Hands the unsaved quantization mixes to the main process while the window unloads (a synchronous call, so the page
   *  is not gone before it is sent). Returns false when the main process refused. */
  saveMixesOnUnload(reportId: string, mixes: QuantMix[]): boolean
}
