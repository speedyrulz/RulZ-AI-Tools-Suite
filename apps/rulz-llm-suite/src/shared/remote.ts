// Models on rented vast.ai instances: types, pure helpers and the IPC contract (docs/vast-design.md).
import type { LoadConfig, LoadedInstance, MemoryEstimate } from './types'

/** Ids of remote models start with this; library ids are relative paths and never do. */
export const REMOTE_MODEL_PREFIX = 'vast/'
export const isRemoteModelId = (id: string | null | undefined): boolean => !!id && id.startsWith(REMOTE_MODEL_PREFIX)
export const REMOTE_SLUG = /^[a-z0-9][a-z0-9._-]{0,59}$/

/** Where an instance runs; absent on LoadedInstance = this PC. */
export interface RemoteHost {
  kind: 'vast'
  rentalId: number
  label: string
}

export const DEFAULT_ENGINE_TAG = 'b12407'
export const MAX_SESSIONS_PER_HOST = 8
export const MAX_LANES = 16
/** Seconds between a decision to stop by the app's own timer and the stop. */
export const STOP_COUNTDOWN_SECONDS = 60

// ---------- Remote models ----------

export type RemoteModelSource =
  /** A model in the local library, uploaded with its parts, projector, draft and adapters. */
  | { kind: 'local'; modelId: string }
  /** `repo` is "owner/name" of a model repo, or of a bucket when `bucket` is set. `file` may be the first part of a split GGUF. */
  | { kind: 'hf'; repo: string; bucket: boolean; revision: string; file: string; mmproj: string }

/** What was read from the start of a Hugging Face model's GGUF: enough to offer matching LoRA adapters. */
export interface RemoteModelArch {
  /** general.architecture */
  architecture: string
  /** general.name, when the file has it near the start. */
  name?: string
}

export interface RemoteModelDef {
  /** REMOTE_MODEL_PREFIX + slug. */
  id: string
  name: string
  source: RemoteModelSource
  createdAt: number
  /** Hugging Face sources only; read over HTTP from the first bytes of the file, absent until known (or when it cannot be read). */
  arch?: RemoteModelArch
  /** The engine that runs it; absent = llama-server. Follows from the source (a `.ninfer` file), never set on its own. */
  engine?: 'ninfer'
  /** NInfer models only: the room for context its loads reported, newest first (see NinferCapacity). Never set by the window. */
  ninferCapacity?: NinferCapacity[]
  /** NInfer models only: the last quality check per GPU, newest first. Never set by the window. */
  ninferQuality?: NinferQuality[]
}

// ---------- NInfer (docs/ninfer-rental-plan.md) ----------

export type RemoteEngine = 'llama' | 'ninfer'

/** A NInfer model the app knows how to run: where it is and what it needs. NInfer's own files are not GGUFs and say none of this. */
export interface NinferArtifact {
  repo: string
  /** The entry file; NInfer models made of several parts are not supported yet. */
  file: string
  name: string
  sizeBytes: number
  sha256: string
  /** The GPU NInfer was built for, as vast.ai names it. */
  gpuName: string
  /** Lowest `cuda_max_good` (driver's CUDA version) an offer may have. */
  minCuda: number
  /** VRAM an offer needs. Not from the file size: part of the file (Qwen4's PLE table) stays in system RAM. */
  minVramGb: number
  /** System RAM an offer needs, in GB. */
  minRamGb: number
  /** What NInfer puts on the GPU for the weights, as its start log says (the rest of the file stays in system RAM). */
  gpuWeightsBytes: number
  /** NInfer's speculative backend for this model (`--spec`) and its proposal head. */
  spec: 'mtp' | 'dflash' | 'dflash2' | 'dspark'
  proposalHead: 'full' | 'optimized'
  draftTokens: number
  vision: boolean
  /** The longest context the model takes (NInfer's per-request limit can be set lower). */
  maxContext: number
  /**
   * Perplexity of this file on NINFER_QUALITY_TEXT (fp8 KV cache, 4096-token windows, stride 2048) as Phase 0 measured
   * it on an RTX 5090, and of the GGUF it was compared with on llama.cpp (plan, section 2.1). Lower is better.
   */
  referencePerplexity?: { ninfer: number; gguf: number; ggufName: string }
}

/** The NInfer models the app offers. Qwen4-35B-A3B first (owner, 2026-12-21); measured in the plan's section 2.1. */
export const NINFER_ARTIFACTS: readonly NinferArtifact[] = [
  {
    repo: 'neroued/Qwen4-35B-A3B-NInfer',
    file: 'qwen4_35b_a3b.ninfer',
    name: 'Qwen4-35B-A3B (NInfer)',
    sizeBytes: 34_205_684_228,
    sha256: '7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072',
    gpuName: 'RTX 5090',
    minCuda: 13.1,
    minVramGb: 30,
    minRamGb: 28,
    // "weights 20.2 GiB" in NInfer's start log on a rented RTX 5090 (plan, section 5.4).
    gpuWeightsBytes: Math.round(20.2 * 2 ** 30),
    spec: 'dflash2',
    proposalHead: 'full',
    draftTokens: 7,
    vision: true,
    maxContext: 262144,
    referencePerplexity: { ninfer: 9.12339, gguf: 8.7842, ggufName: 'Q4_K_XL GGUF' }
  }
]

export const NINFER_FILE = /\.ninfer$/i

/** GPU memory NInfer keeps free beyond what it plans (its default headroom, 512 MiB). */
export const NINFER_HEADROOM_BYTES = 512 * 1048576

/**
 * Room for context a load of a NInfer model reported (`/monitor/info`, model.context_token_capacity_estimate): the
 * tokens of every conversation and the prefix cache together, in GPU and host memory. NInfer plans it at start from
 * what is left after the weights, so it goes with the GPU and the settings that take memory, kept as the key.
 */
export interface NinferCapacity {
  /** The rental's GPU, as vast.ai names it. */
  gpu: string
  /** NInfer's KV cache type: 'fp8' or 'bf16'. */
  kv: string
  vision: boolean
  draft: boolean
  /** Conversations at once (--max-concurrency). */
  parallel: number
  /** The context of that load (--max-context). */
  maxContext: number
  tokens: number
  at: number
}

/** Context when the load settings leave it to the engine: what Phase 0 measured with (plan, section 2.1). */
export const NINFER_DEFAULT_CONTEXT = 131072

/** At most this many capacity records per model. */
export const NINFER_CAPACITY_KEEP = 12

/** The key settings of a capacity record: a newer record with the same key replaces the older one. */
export const ninferCapacityKey = (c: Pick<NinferCapacity, 'gpu' | 'kv' | 'vision' | 'draft' | 'parallel'>): string =>
  JSON.stringify([c.gpu, c.kv, c.vision, c.draft, c.parallel])

/** Adds a record: it replaces one with the same key, newest first, at most NINFER_CAPACITY_KEEP. */
export function withCapacity(list: readonly NinferCapacity[] | undefined, rec: NinferCapacity): NinferCapacity[] {
  const key = ninferCapacityKey(rec)
  return [rec, ...(list ?? []).filter((c) => ninferCapacityKey(c) !== key)].slice(0, NINFER_CAPACITY_KEEP)
}

/** NInfer's KV cache type for llama.cpp's K and V types of the load settings; null = NInfer has none for them. */
export function ninferKvOf(k: string, v: string): 'bf16' | 'fp8' | null {
  const half = (t: string): boolean => t === 'f16' || t === 'bf16' || t === 'f32'
  if (half(k) && half(v)) return 'bf16'
  if (k === 'q8_0' && v === 'q8_0') return 'fp8'
  return null
}

/** A quality check of a NInfer model on a rental: `ninfer-perplexity` on NINFER_QUALITY_TEXT. */
export interface NinferQuality {
  gpu: string
  perplexity: number
  scoredTokens: number
  /** The whole check, download and load included. */
  seconds: number
  at: number
}

/** The last check per GPU, newest first. */
export function withQuality(list: readonly NinferQuality[] | undefined, rec: NinferQuality): NinferQuality[] {
  return [rec, ...(list ?? []).filter((q) => q.gpu !== rec.gpu)].slice(0, NINFER_CAPACITY_KEEP)
}

/**
 * What a loaded NInfer model has done since it started, from its /metrics counters: drafted tokens (its own MTP draft)
 * and how many were accepted, prompt tokens and how many came from its prefix cache, and finished requests.
 */
export interface NinferStats {
  draftTokens: number
  draftAccepted: number
  promptTokens: number
  cachedPromptTokens: number
  completedRequests: number
}

/**
 * The NInfer build the app installs on a rental: built by .github/workflows/ninfer-engine.yml from the pin in
 * resources/ninfer-engine.json (a test keeps the two equal) and published as the release `ninfer-engine-<12 hex>`.
 */
export const NINFER_ENGINE = { commit: '06013e643f84b02ed73b3b01a21ff26dfb3aa224', target: 'rtx5090' } as const
/** The engine folder name on the instance, beside llama.cpp's `b<number>` folders. */
export const NINFER_TAG = `n${NINFER_ENGINE.commit.slice(0, 12)}`
/** Where the build is published (this repository's releases). */
export const NINFER_RELEASE_REPO = 'speedyrulz/RulZ-AI-Tools-Suite'
export const ninferReleaseTag = (commit: string = NINFER_ENGINE.commit): string => `ninfer-engine-${commit.slice(0, 12)}`
export const ninferAssetName = (commit: string = NINFER_ENGINE.commit, target: string = NINFER_ENGINE.target): string => `ninfer-${commit.slice(0, 12)}-linux-x64-${target}.tar.gz`

/**
 * The text of the quality check: PG-19 streams 00 and 01 of NInfer's own perplexity corpus at the pinned commit
 * (eval/corpora/perplexity-1m, public-domain books), joined as Phase 0 joined them. The instance downloads them from
 * GitHub and checks the joined text against `sha256`.
 */
export const NINFER_QUALITY_TEXT = {
  urls: ['00', '01'].map((n) => `https://raw.githubusercontent.com/Neroued/ninfer/${NINFER_ENGINE.commit}/eval/corpora/perplexity-1m/data/pg19/${n}.txt`),
  bytes: 502_369,
  sha256: '05488c586d76d4fc727b30fc85699a6265d3cd75cbfc8eeef4137e4ef8294100',
  context: 4096,
  stride: 2048,
  kv: 'fp8'
} as const

/** The engine a source needs: a Hugging Face `.ninfer` file runs on NInfer, everything else on llama-server. */
export function engineOfSource(src: RemoteModelSource): RemoteEngine {
  return src.kind === 'hf' && NINFER_FILE.test(src.file.trim()) ? 'ninfer' : 'llama'
}

/** The known NInfer model a source names, if it is one. */
export function ninferArtifactOf(src: RemoteModelSource): NinferArtifact | undefined {
  if (src.kind !== 'hf' || src.bucket) return undefined
  const repo = src.repo.trim().toLowerCase()
  const file = src.file.trim()
  return NINFER_ARTIFACTS.find((a) => a.repo.toLowerCase() === repo && a.file === file)
}

/** Why a `.ninfer` source cannot be used, or null when it can (or is not a NInfer source). */
export function ninferSourceProblem(src: RemoteModelSource): string | null {
  if (engineOfSource(src) !== 'ninfer' || src.kind !== 'hf') return null
  if (src.mmproj.trim()) return 'A NInfer model has its vision part inside the .ninfer file. Leave the projector empty.'
  if (!ninferArtifactOf(src)) {
    const known = NINFER_ARTIFACTS.map((a) => `${a.file} from ${a.repo}`).join(', ')
    return `This NInfer model is not supported yet. Supported: ${known}.`
  }
  if (src.revision.trim() && src.revision.trim() !== 'main') return 'NInfer models are used from the main revision only.'
  return null
}

// ---------- Offers ----------

export const OFFER_SORTS = ['price', 'value', 'vram', 'reliability', 'down'] as const
/** `value` is DLPerf per $/hour. */
export type OfferSort = (typeof OFFER_SORTS)[number]

export interface OfferFilter {
  /** GB of VRAM over all GPUs of the offer. */
  minVramGb: number
  /** '' = any. */
  gpuName: string
  maxGpus: number
  maxDollarsPerHour: number | null
  diskGb: number
  /** 0..1 */
  minReliability: number
  minInetDownMbps: number
  /** Which offers vast.ai puts first: it returns at most 64 of the matches, a different selection on every search. */
  sort: OfferSort
  /** Set when searching for a NInfer model: only its GPU, with a new enough driver (NINFER_ARTIFACTS). */
  ninfer?: { gpuName: string; minCuda: number; minRamGb: number }
}

export const DEFAULT_OFFER_FILTER: OfferFilter = {
  minVramGb: 24,
  gpuName: '',
  maxGpus: 1,
  maxDollarsPerHour: 1,
  diskGb: 60,
  minReliability: 0.98,
  minInetDownMbps: 200,
  sort: 'price'
}

export interface RemoteOffer {
  id: number
  machineId: number
  gpuName: string
  numGpus: number
  /** Per GPU. */
  gpuRamMiB: number
  cpuCores: number
  cpuRamMiB: number
  /** Including the disk size asked for. */
  dollarsPerHour: number
  /** vast.ai's deep learning speed score of the whole offer; null = not reported. */
  dlperf: number | null
  reliability: number
  inetDownMbps: number
  inetUpMbps: number
  /** Price of a GB received / sent by the instance; null = not reported. */
  inetDownPerGb: number | null
  inetUpPerGb: number | null
  cudaMaxGood: number
  geolocation: string
  /** Longest the host rents it out, in days; null = not reported. */
  maxDays: number | null
  /** The machine is on the favorites list (set by the search). */
  favorite?: boolean
}

/** Result of an offer search: the offers to show, and the ones hidden because their machine is on the ignored list. */
export interface OfferSearch {
  offers: RemoteOffer[]
  hidden: RemoteOffer[]
  /** Set when the machine list could not be read (it then hides and pins nothing); shown once. */
  ignoreError: string | null
}

/** One entry of the ignored-machines list shared by all RulZ apps (docs/vast-ignore-contract.md). */
export interface IgnoredMachine {
  machineId: number
  /** ISO 8601 UTC. */
  added: string
  note: string
  /** Catalog id of the app that added it; '' = unknown. */
  app: string
  gpu: string
  hostId: number | null
}

/** A favorite; `dph` is the total $/hour seen when it was starred, null = not recorded. */
export interface FavoriteMachine extends IgnoredMachine {
  dph: number | null
}

export interface MachineLists {
  ignored: IgnoredMachine[]
  favorites: FavoriteMachine[]
  error: string | null
}

export interface MarkMachineRequest {
  machineId: number
  note: string
  gpu: string
  hostId: number | null
  /** Favorites only; null = not known. */
  dph: number | null
}

// ---------- Rentals ----------

export interface AutoStop {
  enabled: boolean
  idleMinutes: number
  /** Hours after start at which it stops whatever runs; null = no cap. */
  capHours: number | null
  /** Requests from the API server and the phone keep it running too. */
  apiCountsAsUse: boolean
}

export const DEFAULT_AUTO_STOP: AutoStop = { enabled: true, idleMinutes: 30, capHours: 12, apiCountsAsUse: false }
export const ATTACHED_AUTO_STOP: AutoStop = { enabled: false, idleMinutes: 30, capHours: null, apiCountsAsUse: false }

/** An instance of the account, as vast.ai lists it. */
export interface VastInstance {
  id: number
  /** vast.ai's machine_id (the physical computer); absent or 0 = not reported. */
  machineId?: number
  label: string
  /** vast's actual_status: running, loading, exited, offline, ... */
  status: string
  statusMessage: string
  gpuName: string
  numGpus: number
  gpuRamMiB: number
  dollarsPerHour: number
  /** What it costs while stopped (its disk); null = not reported. */
  storageDollarsPerHour: number | null
  diskGb: number
  /** Epoch ms; null = not reported. */
  startedAt: number | null
  image: string
}

export type RentalStatus = 'starting' | 'running' | 'stopping' | 'stopped' | 'gone' | 'unknown'
export type SetupState = 'none' | 'working' | 'ready' | 'failed'

export interface RemoteGpu {
  index: number
  name: string
  totalMiB: number
  usedMiB: number
  /** Percent. */
  utilization: number
}

export interface RentalModel {
  modelId: string
  state: SetupState
  bytesDone: number
  bytesTotal: number
  /** 'Downloading part 1 of 3', 'Checking', ... */
  stage: string
  error?: string
}

/** An instance the app uses: rented by it, or attached. */
export interface Rental extends VastInstance {
  origin: 'app' | 'attached'
  rentalStatus: RentalStatus
  /** `hostKeyChanged`: refused because the instance shows another ssh host key than before. */
  ssh: { state: 'unknown' | 'connecting' | 'ok' | 'failed'; error?: string; hostKeyChanged?: boolean }
  engine: { state: SetupState; tag: string; stage: string; error?: string }
  models: RentalModel[]
  gpus: RemoteGpu[]
  diskFreeBytes: number | null
  /** A compute process that is not this app's llama-server is on a GPU. */
  foreignProcesses: boolean
  autoStop: AutoStop
  watchdog: { state: 'armed' | 'not-armed' | 'unknown'; error?: string }
  /** What is using it now ("batch run", "setup", "chat"); empty = idle. */
  inUse: string[]
  /** When it last was in use (epoch ms). */
  lastUsedAt: number | null
  /** When the idle limit / the hard cap will stop it; null = not set or in use. */
  idleStopAt: number | null
  capAt: number | null
  /** The app is about to stop it: when and why. */
  countdown: { at: number; reason: string } | null
  /** Estimated cost of this running period so far. */
  spent: number
  /** What went wrong with it last. */
  error?: string
}

/** A rent request whose outcome is not known yet. */
export interface RentIntent {
  /** The unique label sent with the request. */
  label: string
  offerId: number
  dollarsPerHour: number
  createdAt: number
  state: 'sending' | 'checking' | 'unresolved'
  message: string
}

export interface RemoteSettings {
  /** '' = the same build as this PC's llama-server. */
  engineTag: string
  image: string
}

export const DEFAULT_REMOTE_SETTINGS: RemoteSettings = { engineTag: '', image: 'vastai/base-image:@vastai-automatic-tag' }

export interface RemoteState {
  /** Goes up with every state sent; a lower one is older. */
  rev: number
  rentals: Rental[]
  intents: RentIntent[]
  models: RemoteModelDef[]
  settings: RemoteSettings
  /** Where the key or token comes from, '' = none. Never the value. */
  vastKeySource: string
  hfTokenSource: string
  /** Account balance in dollars; null = not read. */
  credit: number | null
  ssh: { available: boolean; publicKeyPath: string | null; onAccount: boolean | null; error?: string }
  /** The engine tag a setup would install, resolved from the settings and this PC's llama-server. */
  resolvedEngineTag: string
  /** Last error talking to vast.ai. */
  error: string | null
}

export interface RentRequest {
  offerId: number
  /** The price the user agreed to. */
  shownDollarsPerHour: number
  filter: OfferFilter
  autoStop: AutoStop
  /** Set it up for this remote model once it runs; '' = not yet. */
  modelId: string
}

// ---------- Batch targets ----------

/** 'cloud' = OpenRouter (a cloud model has no other host). */
export type BatchHost = { kind: 'local' } | { kind: 'vast'; rentalId: number } | { kind: 'cloud' }

/** Where a batch run runs. */
export interface BatchTarget {
  hosts: BatchHost[]
  /** Tasks at once on each host. */
  sessionsPerHost: number
  /** Context of each session; null = the model's setting (one session only). */
  contextPerSession: number | null
  /** Stop the rentals of this run when it ends (after a countdown). */
  stopRentalsAfter: boolean
}

export const DEFAULT_BATCH_TARGET: BatchTarget = { hosts: [{ kind: 'local' }], sessionsPerHost: 1, contextPerSession: null, stopRentalsAfter: false }

/** A target from disk or the window with anything unusable replaced; duplicates of a host dropped. */
export function cleanBatchTarget(raw: unknown): BatchTarget {
  const d = DEFAULT_BATCH_TARGET
  if (!raw || typeof raw !== 'object') return { ...d, hosts: [...d.hosts] }
  const r = raw as Record<string, unknown>
  const hosts: BatchHost[] = []
  for (const h of Array.isArray(r.hosts) ? r.hosts : []) {
    const x = h as { kind?: unknown; rentalId?: unknown } | null
    if (x?.kind === 'local' && !hosts.some((y) => y.kind === 'local')) hosts.push({ kind: 'local' })
    else if (x?.kind === 'cloud' && !hosts.some((y) => y.kind === 'cloud')) hosts.push({ kind: 'cloud' })
    else if (x?.kind === 'vast' && Number.isSafeInteger(x.rentalId) && !hosts.some((y) => y.kind === 'vast' && y.rentalId === x.rentalId)) {
      hosts.push({ kind: 'vast', rentalId: x.rentalId as number })
    }
  }
  if (!hosts.length) hosts.push({ kind: 'local' })
  const most = Math.max(1, Math.min(MAX_SESSIONS_PER_HOST, Math.floor(MAX_LANES / hosts.length)))
  const n = typeof r.sessionsPerHost === 'number' && Number.isFinite(r.sessionsPerHost) ? Math.round(r.sessionsPerHost) : d.sessionsPerHost
  const ctx = typeof r.contextPerSession === 'number' && Number.isFinite(r.contextPerSession) && r.contextPerSession >= 1024 ? Math.round(r.contextPerSession) : null
  return {
    hosts: hosts.slice(0, MAX_LANES),
    sessionsPerHost: Math.min(most, Math.max(1, n)),
    contextPerSession: ctx,
    stopRentalsAfter: r.stopRentalsAfter === true
  }
}

// ---------- IPC ----------

export interface RemoteIpcInvoke {
  'remote:state': () => RemoteState
  /** Re-reads instances, credit and connections now. */
  'remote:refresh': () => RemoteState
  /** Saves (encrypted) or with '' forgets the key typed in the app. */
  'remote:setVastKey': (key: string) => RemoteState
  'remote:setHfToken': (token: string) => RemoteState
  'remote:saveSettings': (settings: RemoteSettings) => RemoteState
  /** Adds this PC's public ssh key to the vast.ai account. */
  'remote:addSshKey': () => RemoteState

  'remote:searchOffers': (filter: OfferFilter) => OfferSearch
  /** The ignored and favorite machines shared by all RulZ apps. None of these stops or destroys anything. */
  'remote:machineLists': () => MachineLists
  'remote:ignoreMachine': (req: MarkMachineRequest) => MachineLists
  'remote:unignoreMachine': (machineId: number) => MachineLists
  'remote:favoriteMachine': (req: MarkMachineRequest) => MachineLists
  'remote:unfavoriteMachine': (machineId: number) => MachineLists
  /** Every instance of the account. */
  'remote:instances': () => VastInstance[]

  // The four that change billing. Window only.
  'remote:rent': (req: RentRequest) => RemoteState
  'remote:start': (rentalId: number) => RemoteState
  /** `force` stops it although it is in use. */
  'remote:stop': (rentalId: number, force: boolean) => RemoteState
  /** Rentals made by the app only. `label` must be the rental's label. */
  'remote:destroy': (rentalId: number, label: string, force: boolean) => RemoteState

  /** Looks again for an unsettled rent. */
  'remote:checkIntent': (label: string) => RemoteState
  /** Forgets an unresolved rent after the user looked on vast.ai's site. */
  'remote:dismissIntent': (label: string) => RemoteState

  /** Uses an instance rented elsewhere. */
  'remote:attach': (instanceId: number) => RemoteState
  /** Stops using an attached instance (it keeps running), or forgets one that is gone. */
  'remote:detach': (rentalId: number) => RemoteState
  'remote:setAutoStop': (rentalId: number, patch: Partial<AutoStop>) => RemoteState
  /** Cancels a countdown and counts as use now. */
  'remote:keepRunning': (rentalId: number) => RemoteState
  'remote:extendCap': (rentalId: number, hours: number) => RemoteState

  /** Installs the engine and, with a model, its files. Progress arrives as remote:changed. */
  'remote:setup': (rentalId: number, modelId: string | null) => RemoteState
  'remote:cancelSetup': (rentalId: number) => RemoteState
  /** Deletes a model's files on the instance. */
  'remote:removeModelFiles': (rentalId: number, modelId: string) => RemoteState
  /**
   * Runs NInfer's quality check (ninfer-perplexity on NINFER_QUALITY_TEXT) for a set-up NInfer model on a rental where no
   * model is loaded, and keeps the result on the model (ninferQuality). Takes a few minutes; the window waits for it.
   */
  'remote:ninferQuality': (rentalId: number, modelId: string) => RemoteState
  /** Drops the remembered ssh host key of a rental that came back with another one, and connects again. */
  'remote:forgetHostKey': (rentalId: number) => RemoteState
  /** The rental's setup and connection log, newest last. */
  'remote:log': (rentalId: number) => string[]

  'remote:saveModel': (def: Omit<RemoteModelDef, 'id' | 'createdAt'> & { id?: string }) => RemoteState
  'remote:deleteModel': (modelId: string) => RemoteState
  /**
   * Loads a set-up model on a running rental. Refused while a job holds the model gate, unless `gateToken` is that job's
   * token (src/main/gateIpc.ts), like instances:load.
   */
  'remote:load': (rentalId: number, modelId: string, config: LoadConfig | null, gateToken?: string) => LoadedInstance
  'remote:estimate': (rentalId: number, modelId: string, config: LoadConfig) => MemoryEstimate | null
}

export interface RemoteIpcEvents {
  'remote:changed': RemoteState
}

/** The channels that start, stop or end billing (docs/vast-design.md, section 2). */
export const BILLING_CHANNELS = ['remote:rent', 'remote:start', 'remote:stop', 'remote:destroy'] as const
