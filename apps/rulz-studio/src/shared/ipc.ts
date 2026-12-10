// The renderer's API: exposed by the preload as `window.studio`. Every call is an ipcRenderer.invoke on the
// channel `studio:<group>.<name>` (e.g. 'studio:queue.submit') with the arguments in order; events are sent on
// `studio:event.<name>`. The orchestrator owns this file.
import type {
  BatchRequest,
  GpuChoice,
  HandoffTargets,
  Job,
  LibraryItem,
  LibraryPage,
  LibraryQuery,
  LoraInfo,
  OtherJob,
  PreviewFrame,
  RecipeCheck,
  RecipeSummary,
  ServerConfig,
  ServerStatus,
  StudioSettings
} from './types'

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
  }
  recipes: {
    list(): Promise<RecipeSummary[]>
    /** Checks a recipe against every online server (nodes and model files present). */
    check(recipeId: string, variantId: string, models: Record<string, string>): Promise<RecipeCheck[]>
  }
  models: {
    /** Files of a model folder, from the first online server (or the one given). */
    list(folder: string, serverId?: string): Promise<string[]>
    loras(serverId?: string): Promise<LoraInfo[]>
    /** Studio's own trigger words for a LoRA (kept by header hash, falling back to file name). */
    setTriggers(file: string, words: string[]): Promise<LoraInfo>
  }
  queue: {
    submit(req: BatchRequest): Promise<{ batchId: string; jobIds: string[] }>
    list(): Promise<Job[]>
    others(): Promise<OtherJob[]>
    cancel(jobId: string): Promise<void>
    cancelBatch(batchId: string): Promise<void>
    cancelAll(): Promise<void>
    /** Removes finished, failed and cancelled jobs from the list. */
    clearFinished(): Promise<void>
  }
  library: {
    query(q: LibraryQuery): Promise<LibraryPage>
    get(id: string): Promise<LibraryItem | null>
    setRating(id: string, rating: number): Promise<LibraryItem>
    setTags(id: string, tags: string[]): Promise<LibraryItem>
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
    imageTournament(ids: string[]): Promise<void>
    imageGrid(ids: string[]): Promise<void>
    /** Opens the item's server page in the browser and shows the picture in Explorer to drop on it. */
    openInComfy(id: string): Promise<void>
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
  on: {
    jobs(cb: (jobs: Job[]) => void): () => void // full list, throttled to at most 5 per second
    preview(cb: (frame: PreviewFrame) => void): () => void
    servers(cb: (status: ServerStatus[]) => void): () => void
    libraryAdded(cb: (items: LibraryItem[]) => void): () => void
  }
}

export type GpuChoiceLabel = { value: GpuChoice; label: string }

declare global {
  interface Window {
    studio: StudioApi
  }
}
