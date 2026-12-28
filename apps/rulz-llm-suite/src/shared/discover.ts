// Discover and download (docs/feature-plan-2026-12.md, feature 1): search Hugging Face for GGUF models or Basalt packs,
// list a repository's quantizations with a fit verdict for this PC, and download the chosen files into the models folder.
// The shapes below are the contract between the Discover page, its store and src/main/discover/.
import { isBasalt } from './basalt'
import type { MemoryEstimate } from './types'

// ---------- Formats ----------

/** What the page looks for: GGUF files, which run on llama.cpp, or .basalt packs, which run on Basalt. */
export type DiscoverFormat = 'gguf' | 'basalt'

/** The choices of one format. A repository can hold both, and the page shows only those it searched for. */
export const choicesOf = (files: Pick<DiscoverRepoFiles, 'choices'>, format: DiscoverFormat): DiscoverChoice[] =>
  files.choices.filter((c) => isBasalt(c) === (format === 'basalt'))

// ---------- Search ----------

export type DiscoverSort = 'downloads' | 'lastModified' | 'likes'

export interface DiscoverSearchRequest {
  /** Free text; '' lists the most popular repositories of the format. At most 200 characters. */
  query: string
  /** Absent = 'gguf'. */
  format?: DiscoverFormat
  sort: DiscoverSort
  /** 1 to 100, default 30. */
  limit?: number
  /** `nextCursor` of the previous answer, to get the next page. */
  cursor?: string | null
}

export interface DiscoverRepo {
  /** "owner/name". */
  id: string
  author: string
  /** The part after the slash. */
  name: string
  downloads: number | null
  likes: number | null
  /** ISO date of the last change, or null when the Hub did not say. */
  lastModified: string | null
  /** Needs accepted terms (and so a Hugging Face token) to download. */
  gated: boolean
  private: boolean
}

export interface DiscoverSearchResult {
  repos: DiscoverRepo[]
  /** Pass it as `cursor` to read the next page; null = no more. */
  nextCursor: string | null
}

// ---------- A repository's files ----------

export interface DiscoverFile {
  /** Path inside the repository, with forward slashes ("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf"). */
  path: string
  /** File name without folders. */
  name: string
  sizeBytes: number
  /** The Hub's LFS sha256 (lower case hex), or null for a file that is not stored with LFS. */
  sha256: string | null
}

/** A projector or a draft head offered next to the model. It is saved beside the model's first file. */
export interface DiscoverExtra extends DiscoverFile {
  kind: 'mmproj' | 'draft'
  /** For a draft: 'mtp', 'eagle3', 'dflash' or 'dspark'. */
  draftKind?: string
  /** Folder inside the repository ('' = the top). */
  folder: string
}

/** One way to get the model: one quantization, as one file or as all the shards of a split file; or one Basalt pack with all its files. */
export interface DiscoverChoice {
  /** The repository path of its first file; unique within the repository. Pass it back as `choiceId`. */
  id: string
  /** A Basalt pack; absent = GGUF. */
  engine?: 'basalt'
  /** What to show: the quantization ("Q4_K_M", "UD-Q4_K_M"), or the file name when the name has none. A pack always shows its name, because one repository can hold packs of several models. */
  label: string
  /** The quantization read from the file name, or null (always null for a pack, whose label is its name). */
  quantization: string | null
  /** Folder inside the repository ('' = the top). */
  folder: string
  /** The files to download, in shard order (one entry for an unsplit model). */
  files: DiscoverFile[]
  /** Total size of `files`. */
  sizeBytes: number
  /** False when a shard is missing from the repository; such a choice cannot be downloaded. */
  complete: boolean
  /** Repository paths of the missing shards. */
  missing: string[]
  /** Paths (in `DiscoverRepoFiles.extras`) that are in the same folder as the choice or at the top: the projector and draft heads that probably go with it. Empty for a pack, which holds its own. */
  suggestedExtras: string[]
  /** Every file of this choice is already in the models folder with the right size. */
  onDisk: boolean
}

export interface DiscoverRepoFiles {
  repo: string
  /** The commit the list was made from (a 40-character id). Pass it back as `revision`. */
  revision: string
  gated: boolean
  private: boolean
  /** Of both formats (see `choicesOf`), smallest first. */
  choices: DiscoverChoice[]
  /** Every projector (`mmproj*.gguf`) and draft head (MTP and the like) in the repository. */
  extras: DiscoverExtra[]
}

// ---------- Fit verdict ----------

export interface DiscoverVerdictRequest {
  repo: string
  /** From `DiscoverRepoFiles.revision`. */
  revision: string
  /** `DiscoverChoice.id`. */
  choiceId: string
}

export type DiscoverFit = 'fits' | 'partial' | 'wontFit' | 'unknown' | 'afterDownload' | 'cannotRun'

export interface DiscoverVerdict {
  repo: string
  revision: string
  choiceId: string
  /**
   * fits: all on the GPUs. partial: some layers on the CPU. wontFit: more than this PC has free. unknown: see `reason`.
   * A Basalt pack never gets the first two before it is downloaded, because only Basalt can work out what it needs:
   * afterDownload = nothing speaks against it; cannotRun = this PC has no card Basalt runs on.
   */
  state: DiscoverFit
  /** One or two short sentences for the user, with the numbers. */
  reason: string
  /** 'header' = worked out from the file's header; 'fileSize' = the header could not be read, so only the file size was used (never for a pack, which is not rated by its size). */
  basis: 'header' | 'fileSize'
  /** The estimate behind the verdict (the user's default load settings, free memory now); null when none could be made, and for a pack. */
  estimate: MemoryEstimate | null
  modelBytes: number
  /** Free GPU memory used, summed over the GPUs the default settings use (a pack: of the one card it would run on); null = no GPU known. */
  freeVramBytes: number | null
  /** Total memory of those GPUs; null = no GPU known. */
  totalVramBytes: number | null
  contextLength: number | null
  architecture: string | null
  layers: number | null
  checkedAt: number
}

// ---------- Downloads ----------

export type DiscoverDownloadState = 'queued' | 'downloading' | 'paused' | 'verifying' | 'done' | 'failed' | 'cancelled'

/** One file. A split model is one entry per shard, all with the same `group`. */
export interface DiscoverDownload {
  id: string
  repo: string
  revision: string
  /** Path in the repository. */
  path: string
  name: string
  role: 'model' | 'mmproj' | 'draft'
  /** `DiscoverChoice.id` of the choice this file was asked for with. */
  group: string
  /** Where the finished file goes (absolute). */
  localPath: string
  state: DiscoverDownloadState
  /** Bytes saved so far. */
  bytesDone: number
  bytesTotal: number
  /** Bytes per second over the last few seconds; 0 when not downloading. */
  speedBps: number
  /** While `state` is 'verifying': bytes checked so far (of `bytesTotal`). */
  verifiedBytes: number
  /** Parallel connections in use (1 when the server ignores ranges or the file is small). */
  connections: number
  /** The reason it failed (or why it was refused); null otherwise. Never holds a token. */
  error: string | null
  /** An extra remark: "Already in the models folder." */
  note: string | null
  /** When done: true = the sha256 matched the Hub's; false = not checked against a hash (the Hub gave none, or the file was already there). Null before done. */
  verified: boolean | null
  createdAt: number
}

export interface DiscoverDownloadRequest {
  repo: string
  /** From `DiscoverRepoFiles.revision`. */
  revision: string
  /** `DiscoverChoice.id`. All its files are queued. */
  choiceId: string
  /** Paths of `DiscoverRepoFiles.extras` to download next to the model (projector, draft). */
  extras?: string[]
}

// ---------- Model update notices (0.71.0) ----------

/** Where a file in the models folder came from: written when Discover finishes a download. */
export interface ModelSourceRecord {
  repo: string
  /** The commit it was downloaded from. */
  revision: string
  /** Path in the repository. */
  path: string
  /** The Hub's sha256 of the file that was downloaded; null when the Hub gave none. */
  sha256: string | null
  size: number
  at: number
}

/**
 * current: every file matches the repository's newest commit. updated: at least one file changed there. removed: a
 * file is no longer in the repository (and none changed). unknown: the repository could not be read (see `error`).
 */
export type ModelUpdateState = 'current' | 'updated' | 'removed' | 'unknown'

export interface ModelUpdateFile {
  /** Absolute path in the models folder. */
  localPath: string
  /** Path in the repository. */
  path: string
  role: 'model' | 'mmproj' | 'draft'
  state: 'same' | 'changed' | 'removed'
  /** How it was compared: 'sha256' (a Discover download) or 'size' (a file from elsewhere, compared by size only). */
  by: 'sha256' | 'size'
  localBytes: number
  /** Size of the newest version on the Hub; null when removed. */
  remoteBytes: number | null
}

export interface ModelUpdateStatus {
  /** `ModelEntry.id`. */
  modelId: string
  repo: string
  state: ModelUpdateState
  /** The newest commit of the repository (40 characters); null when unknown. */
  revision: string | null
  /** ISO date of the repository's last change, when the Hub said. */
  lastModified: string | null
  files: ModelUpdateFile[]
  error: string | null
  checkedAt: number
}

export interface ModelUpdateReport {
  /** One entry per model whose files came from a Hugging Face repository (by Discover, or by the folder name owner/repo). */
  models: ModelUpdateStatus[]
  /** Models that could not be tied to a repository. */
  skipped: number
  checkedAt: number | null
  running: boolean
}

// ---------- IPC ----------

export interface DiscoverIpcInvoke {
  /** Rejects with a short sentence when the Hub cannot be reached. */
  'discover:search': (req: DiscoverSearchRequest) => DiscoverSearchResult
  /** Lists the GGUF files and Basalt packs of "owner/name" (the newest commit unless `revision` is given). */
  'discover:repo': (repo: string, revision?: string) => DiscoverRepoFiles
  /** Reads the start of the choice's first file over HTTP and rates it against this PC (its free GPU memory; for a pack its card, disk and memory). No download. */
  'discover:verdict': (req: DiscoverVerdictRequest) => DiscoverVerdict
  /** Every download, queue order. Changes arrive as discover:changed events. */
  'discover:downloads': () => DiscoverDownload[]
  /** Queues the choice's files (and the extras). Rejects with a sentence when refused (not enough disk space, a different file is in the way, a gated repository). Returns the new or already queued entries. */
  'discover:download': (req: DiscoverDownloadRequest) => DiscoverDownload[]
  /** Stops a queued or running download and keeps what was saved. */
  'discover:pause': (id: string) => void
  /** Continues a paused or failed download. */
  'discover:resume': (id: string) => void
  /** Stops it and moves what was saved to the Recycle Bin. */
  'discover:cancel': (id: string) => void
  /** Removes finished (done) and cancelled entries from the list. */
  'discover:clear': () => void
  /** The last update check (kept between runs). */
  'discover:updates': () => ModelUpdateReport
  /** Compares the models' files with their Hugging Face repositories now (one model when `modelId` is given). */
  'discover:checkUpdates': (modelId?: string) => ModelUpdateReport
  /** Downloads the newest version of the model's changed files. Each old file goes to the Recycle Bin only once its replacement is checked. Refused while the model is loaded. */
  'discover:downloadUpdate': (modelId: string) => DiscoverDownload[]
}

export interface DiscoverIpcEvents {
  /** The whole download list, after any change. Progress arrives about twice a second. */
  'discover:changed': DiscoverDownload[]
  /** After an update check, or when a model's update finished. */
  'discover:updatesChanged': ModelUpdateReport
}
