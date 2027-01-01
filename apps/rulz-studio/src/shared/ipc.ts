// The renderer's API: exposed by the preload as `window.studio`. Every call is an ipcRenderer.invoke on the
// channel `studio:<group>.<name>` (e.g. 'studio:queue.submit') with the arguments in order; events are sent on
// `studio:event.<name>`. The orchestrator owns this file.
import type { GalleryQuery, TournamentFolder } from './gallery'
import type { ClipUpscale, ClipUpscaleApi } from './clipUpscale'
import type { LikenessApi, LikenessRecord } from './likeness'
import type { Look, LookInput } from './looks'
import type { DatasetsApi } from './datasetExport'
import type { JobsChange } from './jobsFeed'
import type { LoraEntry } from './loraFiles'
import type { ComfyFolderResult, ModelsCheckApi } from './modelsCheck'
import type { NotificationPage, NotificationsApi } from './notifications'
import type { PhonePairing, PhoneStatus } from './phone'
import type { RentalApi, RentalState } from './rental'
import type { SendArrival } from './sendTo'
import type { ExtendTestsApi } from './testExtend'
import type { WildcardList } from './wildcards'
import type { WorkflowsApi } from './workflows'
import type {
  BatchRequest,
  CheckpointGroup,
  ClipInfo,
  GpuChoice,
  HandoffTargets,
  InputInfo,
  Job,
  JobSettings,
  LibraryItem,
  LibraryPage,
  LoraInfo,
  PreviewFrame,
  PromptHelperRequest,
  PromptHelperResult,
  PromptHelperStatus,
  PromptPattern,
  PromptSet,
  RecipeCheck,
  RecipeSummary,
  ServerConfig,
  ServerStatus,
  StudioSettings,
  TestSpec,
  TestStatus
} from './types'

/** Jobs to queue again with their own settings and seeds, on this card ('both': either own card, never a rental). */
export interface RetryRequest {
  /** 1 to TEST_MAX_CELLS ids, each once. */
  jobIds: string[]
  gpu: GpuChoice
}

/** A gallery item as the window gets it: without the graph ComfyUI ran, which is more than half of its size and which
 *  only the main process reads. */
export type WindowItem = Omit<LibraryItem, 'apiPrompt'>
export type WindowPage = Omit<LibraryPage, 'items'> & { items: WindowItem[] }

export interface StudioApi {
  servers: {
    list(): Promise<ServerConfig[]>
    status(): Promise<ServerStatus[]>
    refresh(): Promise<ServerStatus[]>
    addManual(name: string, url: string): Promise<ServerConfig[]>
    removeManual(id: string): Promise<ServerConfig[]>
    setEnabled(id: string, enabled: boolean): Promise<ServerConfig[]>
    /** Opens the server's own ComfyUI page in the default browser. */
    openPage(id: string): Promise<void>
    /** Sets the ComfyUI folder on this PC of a server on this PC (null or empty clears it). A folder that does not hold
     *  a `models` folder is not saved: the answer says why. */
    setComfyFolder(id: string, folder: string | null): Promise<ComfyFolderResult>
  }
  /** The Models check (Settings page). Window only. */
  modelsCheck: ModelsCheckApi
  recipes: {
    list(): Promise<RecipeSummary[]>
    /** Checks a recipe against every online server (nodes and model files present). */
    check(recipeId: string, variantId: string, models: Record<string, string>): Promise<RecipeCheck[]>
  }
  models: {
    /** Files of a model folder, from the first online server (or the one given). */
    list(folder: string, serverId?: string): Promise<string[]>
    loras(serverId?: string): Promise<LoraEntry[]>
    /** Forgets every cached model and LoRA list and what the servers said about their nodes, so the next reads see files
     *  that were added just now. Window only. */
    rescan(): Promise<void>
    /** Studio's own trigger words for a LoRA (kept by header hash, falling back to file name). */
    setTriggers(file: string, words: string[]): Promise<LoraInfo>
  }
  queue: {
    submit(req: BatchRequest): Promise<{ batchId: string; jobIds: string[] }>
    /** M5: one batch of 1..PROMPT_BATCH_MAX (64) jobs with their own settings (the prompt variations, or the pictures of a
     *  wildcard batch), seeds as given. A job may carry the promptPattern its prompt was picked from. */
    submitList(req: {
      jobs: { settings: JobSettings; promptPattern?: PromptPattern }[]
      gpu: GpuChoice
      sourceItemId?: string
    }): Promise<{ batchId: string; jobIds: string[] }>
    list(): Promise<Job[]>
    cancel(jobId: string): Promise<void>
    cancelBatch(batchId: string): Promise<void>
    cancelAll(): Promise<void>
    /** Queues failed or cancelled jobs again, each in the place of the old one. Refused as a whole, in plain words, when
     *  one of them cannot be. Window only. */
    retry(req: RetryRequest): Promise<{ jobIds: string[] }>
    /** The user's own click: ComfyUI unloads the models it keeps, so a job that waits for RAM can start. */
    freeMemory(jobId: string): Promise<void>
    /** Removes finished, failed and cancelled jobs from the list. */
    clearFinished(): Promise<void>
  }
  library: {
    query(q: GalleryQuery): Promise<WindowPage>
    get(id: string): Promise<WindowItem | null>
    setRating(id: string, rating: number): Promise<WindowItem>
    setTags(id: string, tags: string[]): Promise<WindowItem>
    /** Moves the pictures and their settings files to the Recycle Bin. */
    trash(ids: string[]): Promise<{ trashed: string[]; failed: { id: string; error: string }[] }>
    reveal(id: string): Promise<void>
    /** URL the renderer can put in <img src>: 'studio-media://item/<id>' (and '?thumb=1' for a small copy). */
    mediaUrl(id: string, thumb?: boolean): string
    tags(): Promise<string[]>
    rebuildIndex(): Promise<{ items: number; skipped: { file: string; reason: string }[] }>
  }
  handoff: {
    targets(): Promise<HandoffTargets>
    /** Hands over copies (see TournamentFolder): Image Tournament moves the losing pictures away. */
    imageTournament(ids: string[]): Promise<void>
    /** Where those copies are and what they take up; zeros while there are none. Window only. */
    tournamentFolder(): Promise<TournamentFolder>
    /** Opens that folder in Explorer (made first when it is not there). Window only. */
    openTournamentFolder(): Promise<void>
    imageGrid(ids: string[]): Promise<void>
    /** Opens the item's server page in the browser and shows the picture in Explorer to drop on it. */
    openInComfy(id: string): Promise<void>
  }
  /** With "Extend" and "Fill the gaps" (src/shared/testExtend.ts); those two are window only. */
  tests: ExtendTestsApi & {
    /** Checks, expands and queues a test (at most TEST_MAX_CELLS pictures; the page asks above TEST_CONFIRM_CELLS).
     *  Throws with a plain message when the spec is invalid (unknown LoRA index, variant, empty axis...).
     *  With a person, the pictures are scored when they are done, and the grid is drawn after that. */
    run(spec: TestSpec, scorePersonId?: string): Promise<TestStatus>
    /** How many pictures a spec makes, and its labels, without queueing anything. */
    preview(spec: TestSpec): Promise<{ cells: number; cols: string[]; rows: string[] }>
    list(): Promise<TestStatus[]> // newest first
    /** Saves the grid picture the page drew (PNG bytes) as the test's gallery item; returns its item id.
     *  Refused when the test already has a grid or the bytes are not a PNG.
     *  scoresAt: LikenessResult.at of the scores drawn on it. */
    saveGrid(testId: string, png: Uint8Array, scoresAt?: number): Promise<string>
    /** Cancels the test's unfinished cells. */
    cancel(testId: string): Promise<void>
    /** Forgets the test (its pictures stay in the gallery). */
    remove(testId: string): Promise<void>
    /** LoRA files grouped as saved steps of one run (groups of 2 or more), from the server's LoRA list. */
    checkpointGroups(serverId?: string): Promise<CheckpointGroup[]>
  }
  /** Likeness scores of LoRA tests (src/shared/likeness.ts). Window only: none of these is open to the phone. */
  likeness: LikenessApi
  /** Clips made bigger by RulZ Video Upscaler (src/shared/clipUpscale.ts). Window only. */
  clipUpscale: ClipUpscaleApi
  inputs: {
    /** Copies a gallery picture into the input store (Studio's own copy, so the edit can be made again later). */
    fromItem(itemId: string): Promise<InputInfo>
    /** Stores PNG bytes the window made (a painted mask, or a picture). Refused unless it is a PNG within
     *  INPUT_MAX_SIDE x INPUT_MAX_SIDE; a mask must be kind 'mask'. */
    add(png: Uint8Array, kind: InputInfo['kind']): Promise<InputInfo>
    /** Opens a file dialog (PNG or JPEG), converts the picture to PNG and stores it; null when cancelled. */
    pickFile(): Promise<InputInfo | null>
    /** Size and kind of a stored input; null when the file is gone. */
    info(ref: string): Promise<InputInfo | null>
    /** Copies one of Studio's own MiniMax H3 clips into the input store, for extending it. Refused in plain words for
     *  a workflow's video, another model's, and a clip extendProblem() turns down. */
    clipFromItem(itemId: string): Promise<ClipInfo>
    /** Facts of a stored clip; null when the file is gone. */
    clipInfo(ref: string): Promise<ClipInfo | null>
    /** URL for <img src> / <video src> / fetch: 'studio-media://input/<sha256>', for a clip 'studio-media://clip/<sha256>'. */
    mediaUrl(ref: string): string
  }
  promptSets: {
    list(): Promise<PromptSet[]>
    /** Adds (no id or unknown id) or replaces a set; returns the list. */
    save(set: Omit<PromptSet, 'id'> & { id?: string }): Promise<PromptSet[]>
    remove(id: string): Promise<PromptSet[]>
  }
  /** Saved looks of the Create page (src/shared/looks.ts). Window only: none of these is open to the phone. Each call
   *  returns the whole list, like promptSets. A name another look has (ignoring case) is refused. */
  looks: {
    list(): Promise<Look[]>
    /** Adds (no id or unknown id) or replaces a look; returns the list. */
    save(look: LookInput): Promise<Look[]>
    remove(id: string): Promise<Look[]>
  }
  /** Wildcard lists (src/shared/wildcards.ts). Window only: none of these is open to the phone. */
  wildcards: {
    list(): Promise<WildcardList[]>
    /** Adds (no id or unknown id) or replaces a list; returns the lists. A name another list has (ignoring case) is refused. */
    save(list: { id?: string; name: string; lines: string[] }): Promise<WildcardList[]>
    remove(id: string): Promise<WildcardList[]>
  }
  /** Saved ComfyUI workflows as forms (src/shared/workflows.ts). Window only: none of these is open to the phone. */
  workflows: WorkflowsApi
  /** M5: the prompt helper (RulZ LLM Suite on this PC). Requests run in the main process. */
  promptHelper: {
    /** Asks LLM Suite which models it shares (never throws: a down server is a status). */
    status(): Promise<PromptHelperStatus>
    /** Throws one plain sentence when LLM Suite is down, has no model, times out (2 min) or the request was cancelled. */
    run(req: PromptHelperRequest): Promise<PromptHelperResult>
    cancel(requestId: string): Promise<void>
  }
  settings: {
    get(): Promise<StudioSettings>
    set(patch: Partial<StudioSettings>): Promise<StudioSettings>
    chooseLibraryDir(): Promise<StudioSettings>
  }
  app: {
    version(): Promise<string>
    openExternal(url: string): Promise<void>
  }
  /** Phone access (RulZ Studio for Android over Tailscale). Window only: none of these is open to the phone. */
  phone: {
    status(): Promise<PhoneStatus>
    /** Turning it on makes the first pairing code and starts listening on the Tailscale address. */
    setEnabled(enabled: boolean): Promise<PhoneStatus>
    /** The link, QR code and parts to type by hand; the only call that carries the pairing code. */
    pairing(): Promise<PhonePairing>
    /** A new pairing code: phones paired with the old one are disconnected. */
    newCode(): Promise<PhonePairing>
    disconnect(clientId: string): Promise<void>
    /** 1024..65535; listening moves to the new port at once. */
    setPort(port: number): Promise<PhoneStatus>
  }
  /** "Send to": a LoRA another RulZ app handed over (docs/send-to-contract.md). Window only: none of these is open to the phone. */
  sendTo: {
    /** What arrived and is not done yet, oldest first. The page asks after it started, and again at each `on.sendTo`. */
    pending(): Promise<SendArrival[]>
    /** The page has dealt with this hand-over (added, shown, or dismissed by the user): the main process forgets it. */
    done(id: string): Promise<void>
    /** The LoRAs of a server (the first online one when none is given), read again: not from the 30 s cache. */
    loras(serverId?: string): Promise<LoraInfo[]>
  }
  /** The rented vast.ai card (src/shared/rental.ts). Window only: none of these is open to the phone. */
  rental: RentalApi
  notifications: NotificationsApi
  datasets: DatasetsApi
  on: {
    /** What changed in the job list since the notice before, throttled to at most 5 per second. */
    jobs(cb: (change: JobsChange) => void): () => void
    preview(cb: (frame: PreviewFrame) => void): () => void
    servers(cb: (status: ServerStatus[]) => void): () => void
    libraryAdded(cb: (items: WindowItem[]) => void): () => void
    /** Full list after any change (a cell finished, a grid saved, a test removed). */
    tests(cb: (tests: TestStatus[]) => void): () => void
    /** Full list after any change of a record. Sent before the `tests` event the change causes. */
    likeness(cb: (records: LikenessRecord[]) => void): () => void
    /** Full list after any change, newest first; at most a few per second. */
    clipUpscales(cb: (list: ClipUpscale[]) => void): () => void
    /** Phone access changed (on/off, Tailscale, a phone connected or left). */
    phoneStatus(cb: (status: PhoneStatus) => void): () => void
    /** Something new may be waiting in sendTo.pending(); the window also came forward. */
    sendTo(cb: () => void): () => void
    /** The rental changed (sent every few seconds while there is one: its cost goes on). */
    rental(cb: (state: RentalState) => void): () => void
    /** A notification was clicked: show this page. The window also came forward. */
    openPage(cb: (page: NotificationPage) => void): () => void
  }
}

declare global {
  interface Window {
    studio: StudioApi
  }
}
