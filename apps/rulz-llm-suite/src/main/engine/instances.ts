import type { ChildProcess } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { adapterPathUsable } from '@shared/adapters'
import { isBasalt, isLlamaInstance } from '@shared/basalt'
import { isLocalInstance } from '@shared/cloud'
import { DEFAULT_LOAD_CONFIG, SAVING_CHATS_STAGE } from '@shared/defaults'
import { loopShape } from '@shared/loopSplit'
import type { AppMode } from '@shared/modes'
import type { NinferStats, RemoteHost } from '@shared/remote'
import type { AdapterEntry, InstanceAdapter, InstanceErrorEvent, LoadAdapter, LoadConfig, LoadedInstance, LoadNeedsUnload, MemoryEstimate, ModelEntry, MoeCacheInfo, MoeCacheResult, SidecarFile, UnloadPlanItem } from '@shared/types'
import { basaltDefaults, basaltFetch } from '../basalt/api'
import { basaltFailure, buildBasaltArgs, withAdvice } from '../basalt/launch'
import { openContextOf } from '../basalt/planner'
import type { BasaltLaunch, BasaltPlan, BasaltRuntime } from '../basalt/runtime'
import type { CloudGateway } from '../cloud/contract'
import { addMoeCache, fitsPerGpu, pickUnloadSet, type MoeCacheSupport } from '../models/estimate'
import type { FillPlan } from '../models/fillSplit'
import { buildServerArgs } from './args'
import type { EngineService } from './engine'
import { checkDecensorFile, engineOptionsFor, NO_ENGINE_OPTIONS, type EngineOptions, type EngineOptionsPlan } from './engineOptions'
import { loadModeNote, wantsLoadMode } from './loadMode'
import { killOrphanProcesses, savePidFile, startLocalServer } from './localServer'
import { describeExitCode, describeLoadLog, engineEnv, freePort } from './process'
import { basaltHealth, creepProgress, creeps, LogLineSplitter, nextProgress, progressFromDots, type LoadProgress } from './progress'
import { PROMPT_CACHE_MIN_TOKENS, type PromptCache } from './promptCache'
import type { RemoteLaunch, RemoteLauncher, ServerHandle } from './serverHandle'
import { effortCapsOf } from '../server/requestFixes'
import { NinferApi, readNinferProps } from '../remote/ninferApi'
import { patientFetch } from '../util/patientFetch'

const MAX_LOG_LINES = 3000
/** How often the load bar creeps through NInfer's silent stages. */
const CREEP_TICK_MS = 500
const LOAD_TIMEOUT_MS = 20 * 60 * 1000
/** A big model can take long to read from a rental's disk, and a dropped tunnel is waited out. */
const REMOTE_LOAD_TIMEOUT_MS = 60 * 60 * 1000
/** Basalt's packs can be larger than the RAM and come from a slow disk, and it checks a pack before it loads it. */
const BASALT_LOAD_TIMEOUT_MS = 60 * 60 * 1000
/** How often Basalt is asked how far a load is; each answer can move the load bar. */
const BASALT_HEALTH_MS = 250
/** Short: a load waits for it, and Basalt's server answers it at once also without its engine. */
const BASALT_ENGINE_MS = 2000
/** A health check through the tunnel can take a while; a short timeout would read a slow answer as "not up". */
const REMOTE_HEALTH_TIMEOUT_MS = 10_000
const RECONNECT_POLL_MS = 2000
/** How long quitting waits for the models on this PC to save their long chats. */
const QUIT_CLOSE_MS = 20_000
/** And then, once the servers that took too long are killed, for what they saved to be recorded. */
const QUIT_SETTLE_MS = 3000
/** Giving the cache back or taking it again waits for the running batch of requests, which can be long. */
const MOE_CACHE_CHANGE_MS = 120_000
/** Short: the load waits for it, and a server that is up answers this at once. */
const MOE_CACHE_READ_MS = 2000
const MOE_CACHE_READ_TRIES = 3
/** An unload waits this long for the server to write which experts its cache holds; it is a small file. */
const MOE_CACHE_SAVE_MS = 5000
/** The log line of a load with the cache: the MiB each GPU holds, in llama.cpp's device order. */
const MOE_CACHE_SPLIT = /--moe-cache-split\s*:\s*([\d,\s.]+?)\s*\(MiB for each device\)/

type UseBy = 'window' | 'api' | 'phone'
/** What a reading of the GPUs said, per GPU. */
type GpuReading = { index: number; freeBytes: number; totalBytes: number }[]

interface Running {
  info: LoadedInstance
  /**
   * The estimate of the load without the GPU cache. `info.estimate` is derived from it (see refreshEstimate), because
   * auto-unload reads it as what unloading the instance frees.
   */
  baseEstimate: MemoryEstimate | null
  /** The load passed --moe-cache-fit, so the server's cache is read once it is up. */
  moeCacheAsked?: boolean
  /** The estimate for when the server ends up without a cache (llama.cpp then places the model as without the option). */
  noCacheEstimate?: MemoryEstimate | null
  /** The cache's MiB per GPU, kept from the load: its log line scrolls out of the kept log. */
  cacheSplit?: number[] | null
  /** A release or restore is under way. */
  moeBusy?: boolean
  /** The server was started with this --moe-cache-file: it is asked to write it before it is unloaded. */
  moeCacheFile?: string
  /** Null only while a remote server is still being started, or Basalt's memory plan is made (nothing to stop yet). */
  handle: ServerHandle | null
  host?: RemoteHost
  /** An OpenRouter model: no process, no port; it is its own host key and nothing on this PC touches it. */
  cloud?: boolean
  log: string[]
  ready: Promise<LoadedInstance>
  exited: boolean
  exitCode: number | null
  /** The sentence the handle gave for its exit, if any. */
  exitReason?: string
  /** Requests or chats using the instance right now; idle-unload leaves it alone while above 0. */
  users: number
  /** When it became ready or was last released by a user. */
  lastUsedAt: number
  /** Unloaded (or the app quit) before its server was started; a remote handle that arrives later is stopped. */
  cancelled: boolean
  cancel: { promise: Promise<never>; reject: (err: Error) => void }
  /** An unload in progress, so a second call joins it. */
  unloading?: Promise<void>
  /** What its log says already about requests that were changed for Basalt. */
  requestNotes?: Set<string>
  /** Fast resume: set when its server keeps long prompts on disk (only then is a normal close worth its time). */
  diskCache?: {
    /** A request with `PROMPT_CACHE_MIN_TOKENS` or more, or of unknown size, has run: there may be something to save. */
    long: boolean
    /** Requests under way; their size is not known yet. */
    open: number
    /** It is closing normally now, which can take a minute. */
    saving: boolean
    /** It was asked to close normally; that is done only once. */
    asked?: boolean
  }
}

/** Where an instance runs, as a map key: loads, queues and "unload the previous model" are per host. */
const hostKey = (host?: RemoteHost): string => (host ? `${host.kind}:${host.rentalId}` : 'local')
/** The host key of a running instance: OpenRouter is a host of its own, so it never counts as "this PC". */
const runKey = (r: { host?: RemoteHost; cloud?: boolean }): string => (r.cloud ? 'cloud' : hostKey(r.host))

/** How a load treats the other models of its host. */
export interface LoadOptions {
  /**
   * Model ids that stay loaded whatever "unload the previous model" says (a practice run with several models keeps
   * its other models). The model being loaded is never kept from its own reload.
   */
  keep?: readonly string[]
  /**
   * VRAM-aware auto-unload, for a load on this PC while "unload the previous model" is off. When the estimate says the
   * load will not fit on its GPUs and unloading some idle models (least recently used first) would make it fit:
   * 'ask' throws LoadNeedsUnloadError and changes nothing; 'auto' unloads them and loads; `confirmed` unloads exactly
   * those instances after checking again that they are still idle and still enough (else LoadNeedsUnloadError with
   * `changed`). After an unload free VRAM is read again, and the load stops with a message if it still won't fit.
   * Absent: the load goes as it always did.
   */
  autoUnload?: 'ask' | 'auto' | { confirmed: readonly string[] }
  /**
   * Refuse, before anything is unloaded, a load that would reload the model's own running instance or (with "unload the
   * previous model" on) unload another model of this host while something is using it, whatever the VRAM planner does.
   * Absent: the load goes as it always did.
   */
  refuseReloadInUse?: boolean
  /**
   * As refuseReloadInUse, and stricter: the load is also refused (nothing unloaded) while a model it would unload, for VRAM
   * or as the previous one, is still loading, is marked busy by the app (an API lease, a practice run; see the deps' `busy`) or
   * is held according to this function. For loads nobody asked for by name (the API server's model rules).
   */
  refuseUnloadHeld?: (instance: LoadedInstance) => boolean
  /**
   * Do not keep this load's prompts on disk (a benchmark's only fill the drive), and neither read nor write which experts
   * the GPU cache holds: every benchmark run starts with an empty cache, and its prompts are not what the model is used for.
   */
  noDiskCache?: boolean
}

/** A load that would not fit unless idle models are unloaded first; nothing was unloaded or started. */
export class LoadNeedsUnloadError extends Error {
  constructor(readonly plan: LoadNeedsUnload) {
    super(plan.message)
    this.name = 'LoadNeedsUnloadError'
  }
}

const GB = 1024 ** 3
const gb = (bytes: number): string => `${(bytes / GB).toFixed(1)} GB`
/** "a", "a and b", "a, b and c". */
const andList = (names: string[]): string => (names.length < 2 ? (names[0] ?? '') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`)

/** What a NInfer load reported about its room for context, with the settings that decide it. */
export interface NinferCapacityReport {
  modelId: string
  host: RemoteHost
  kv: string
  vision: boolean
  draft: boolean
  parallel: number
  maxContext: number
  tokens: number
}

export interface InstanceManagerDeps {
  engine: EngineService
  getModel: (id: string) => ModelEntry | undefined
  /** The draft this load uses (the chosen one, or the model's own); undefined = none. */
  draftFor: (model: ModelEntry, cfg: LoadConfig) => SidecarFile | undefined
  /** The load settings of a model, for a mode when given (that mode's own, else the model's defaults). */
  getDefaults: (id: string, mode?: AppMode) => LoadConfig
  unloadPreviousOnLoad: () => boolean
  /**
   * `kept`: models a load keeps loaded (they free no memory), see LoadOptions. `moeCache`: whether the build has the
   * automatic GPU cache, when it is known (a load knows it); without it the caller's own guess is used. `fillPlan`: the plan
   * "Fill one GPU first" worked out for this load (null = it behaves like Auto); the estimate then rates that plan and does
   * not work out another one. Left out in the other modes.
   */
  estimate: (model: ModelEntry, config: LoadConfig, kept?: readonly string[], moeCache?: MoeCacheSupport, fillPlan?: FillPlan | null) => MemoryEstimate | null
  /** This PC's GPUs with their free memory, for splits LLM Suite works out itself (Inkling loop models). */
  gpus?: (config: LoadConfig, kept?: readonly string[]) => { index: number; freeBytes: number }[]
  /**
   * "Fill one GPU first": the plan for a load, worked out from the last GPU reading with nothing added back (the caller
   * reads the GPUs first). Called once per load. Without it a fill load passes no split, like Auto.
   */
  fillPlan?: (model: ModelEntry, config: LoadConfig, kept: readonly string[], moeCache: MoeCacheSupport) => FillPlan | null
  /** The GPUs' free and total memory as the last reading shows them, nothing added back; a load that plans with it waits for it to settle after unloads. */
  gpuReading?: () => GpuReading
  /** An adapter file by id, for the adapters a load config names. */
  getAdapter?: (id: string) => AdapterEntry | undefined
  pidFile: string
  onChange: (instances: LoadedInstance[]) => void
  onError: (event: InstanceErrorEvent) => void
  /** Called once an instance's process is gone, so per-instance caches elsewhere can be dropped. */
  onGone?: (instanceId: string) => void
  /** A NInfer model on a rental is ready and said how much context its memory holds (kept with the model). */
  onNinferCapacity?: (report: NinferCapacityReport) => void
  /** Starts llama-server or Basalt; injectable for tests. */
  spawnServer?: (exe: string, args: string[], where: { cwd: string; env: NodeJS.ProcessEnv }) => ChildProcess
  /** Kills a server's process tree (`force` = synchronous); injectable for tests. */
  killProcess?: (proc: ChildProcess, force: boolean) => void
  /** Overrides the unload waits [first, after forcing] in ms; for tests. */
  unloadWaitMs?: [number, number]
  /** Starts llama-server on a vast.ai rental; without it remote models cannot be loaded. */
  launcher?: RemoteLauncher
  /**
   * Called for every acquire; the returned function ends that use. The rental side uses it to keep a rental
   * awake and to show what is using it (it should ignore instances without a `host`).
   */
  onUse?: (instance: LoadedInstance, by: UseBy, what: string) => () => void
  /** Milliseconds between checks of the tunnels of remote instances; for tests. */
  reconnectPollMs?: number
  /** The OpenRouter side; without it cloud models cannot be connected. */
  cloud?: CloudGateway
  /**
   * Auto-unload's estimate (calibrated, as `estimate`) of loading `model` on this PC as if the `freed` instances (and
   * those already stopping) were unloaded. Without it auto-unload never engages.
   */
  fitEstimate?: (model: ModelEntry, config: LoadConfig, freed: readonly string[]) => MemoryEstimate | null
  /**
   * Reads the GPUs' free memory again (nvidia-smi), not an older reading already under way. False when that reading
   * failed (the snapshot then still holds the previous one): auto-unload decides nothing on it.
   */
  refreshHardware?: () => Promise<boolean | void>
  /**
   * Resolves once the GPUs were read for the first time, or that failed: from then on their numbers and engineEnv() belong
   * together. A load on this PC waits for it before anything else. Runs no nvidia-smi when there is a reading already.
   */
  gpusReady?: () => Promise<void>
  /** Instances auto-unload must leave alone although nobody holds them right now (a batch run's, an API lease). */
  busy?: (instance: LoadedInstance) => boolean
  /** Wait between the free-VRAM readings after an unload, in ms; for tests. */
  vramSettleMs?: number
  /** How long auto-unload waits for other loads on this PC to finish starting before it reads free memory, in ms. */
  loadSettleMs?: number
  /** Fast resume; without it no load uses llama-server's disk prompt cache and every unload is a kill. */
  promptCache?: PromptCache
  /** What the llama.cpp build can do (automatic GPU cache, repeated-text speed-up); without it no load passes those options. */
  engineOptions?: EngineOptions
  /** The Basalt engine for .basalt models; without it they cannot be loaded. */
  basalt?: BasaltRuntime
  /** The folder with one small file per model that says which experts its GPU cache held; without it no load remembers them. */
  moeCacheDir?: string
  /** Asks a server to shut down normally; injectable for tests. */
  sendBreak?: (proc: ChildProcess) => Promise<boolean>
  /** Overrides the normal close limits [without progress, in total] in ms; for tests. */
  closeWaitMs?: [number, number]
  /** Overrides how long quitting waits for normal closes, in ms; for tests. */
  quitCloseMs?: number
  /** Overrides how long an unload waits for the server to write its cache's experts, in ms; for tests. */
  moeCacheSaveMs?: number
}

function sameConfig(a: LoadConfig, b: LoadConfig): boolean {
  // The adapter list is part of the config, so the same model with other adapters or strengths is a new load.
  return JSON.stringify(a) === JSON.stringify(b)
}

/** The GPU cache as a server reports it ({"moe_cache":{"state","configured_mib","reclaimed_mib"}}); null for no cache or an unreadable answer. */
export function parseMoeCache(body: unknown): MoeCacheInfo | null {
  const m = (body as { moe_cache?: { state?: unknown; configured_mib?: unknown; reclaimed_mib?: unknown } } | null)?.moe_cache
  if (!m || (m.state !== 'active' && m.state !== 'released')) return null
  const mib = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : 0)
  return { state: m.state, configuredMiB: mib(m.configured_mib), reclaimedMiB: mib(m.reclaimed_mib) }
}

/** The MiB per GPU the server's log gave for its cache (last such line), in device order; null when it gave none. */
export function latestCacheSplit(log: readonly string[]): number[] | null {
  for (let i = log.length - 1; i >= 0; i--) {
    const m = MOE_CACHE_SPLIT.exec(log[i])
    if (!m) continue
    const list = m[1].split(',').map((x) => Number(x.trim()))
    return list.length && list.every((n) => Number.isFinite(n) && n >= 0) ? list : null
  }
  return null
}

/**
 * The adapters a load passes to llama-server, in order, plus a log line for each one left out (not in
 * the library any more, or a path llama.cpp can't take). Their position is llama-server's adapter id.
 */
export function resolveAdapters(
  wanted: LoadAdapter[],
  getAdapter: (id: string) => AdapterEntry | undefined
): { loaded: InstanceAdapter[]; notes: string[] } {
  const loaded: InstanceAdapter[] = []
  const notes: string[] = []
  for (const w of wanted) {
    const a = getAdapter(w.id)
    if (!a) notes.push(`[adapter skipped] ${w.id}: not found in the models folder`)
    else if (!adapterPathUsable(a.path)) notes.push(`[adapter skipped] ${w.id}: llama.cpp can't load a path containing a comma; rename the file`)
    else loaded.push({ id: a.id, name: a.name, path: a.path, scale: w.scale })
  }
  return { loaded, notes }
}

/**
 * Runs one server per loaded model: a llama-server or Basalt process on this PC (its own localhost port) or, for a remote
 * model, a server on a vast.ai rental reached through a local tunnel port. Loads, queues and "unload the
 * previous model" are per host, so a rental never waits for this PC or the other way round.
 */
export class InstanceManager {
  private running = new Map<string, Running>()
  /** Answers what ninfer-serve has no endpoint for (/props, /tokenize, ...) for NInfer instances. */
  private readonly ninfer = new NinferApi(patientFetch)
  /**
   * Loads on one host take turns from "unload the previous model" to "process registered", so two overlapping
   * loads (UI + API) can't both pass unloadAll() and leave two models in VRAM. One queue per host.
   */
  private loadQueues = new Map<string, Promise<unknown>>()
  /** Loads queued or starting, so ensure() of a remote model finds the host a queued load is about to use. */
  private pending: { modelId: string; host?: RemoteHost }[] = []
  /** Counts the calls for a load, so that it can be told which of them came before a cancel. */
  private loadCalls = 0
  /** Basalt loads cancelled before their server was started, by model: calls made before that end with them. */
  private readonly droppedLoads = new Map<string, { asked: number; config: LoadConfig }>()
  /** The load whose turn it is on this PC has chosen its Basalt. */
  private basaltTurn = false
  /** Set when the app is quitting; no server may be started after that. */
  private disposed = false
  /** Set while the models are closed normally before the app quits: no server may be started any more. */
  private closing: Promise<void> | null = null
  private reconnectTimer: ReturnType<typeof setInterval> | null = null

  constructor(private readonly deps: InstanceManagerDeps) {}

  list(): LoadedInstance[] {
    return [...this.running.values()].map((r) => ({ ...r.info }))
  }

  /**
   * Names of the llama.cpp models on this PC that are loaded, loading, queued to load or still saving their chats (the
   * llama.cpp updater switches builds only when there are none). Basalt, rentals and OpenRouter models do not count.
   */
  localActivity(): string[] {
    const names = [...this.running.values()].filter((r) => isLlamaInstance(r.info) && (r.info.status !== 'stopping' || r.diskCache?.saving)).map((r) => r.info.modelName)
    for (const p of this.pending) {
      const model = this.deps.getModel(p.modelId)
      if (!p.host && !model?.cloud && !(model && isBasalt(model))) names.push(model?.name ?? p.modelId)
    }
    return [...new Set(names)]
  }

  /** A ready NInfer model's counters since it started (its /metrics); null for any other instance or when not read. */
  ninferStats(instanceId: string): Promise<NinferStats | null> {
    const info = this.running.get(instanceId)?.info
    if (!info || info.remoteEngine !== 'ninfer' || info.status !== 'ready') return Promise.resolve(null)
    return this.ninfer.stats(this.baseUrl(info))
  }

  getLog(instanceId: string): string[] {
    return this.running.get(instanceId)?.log.slice() ?? []
  }

  /** An instance by id, whatever its state; undefined once it is gone. */
  get(instanceId: string): LoadedInstance | undefined {
    return this.running.get(instanceId)?.info
  }

  /**
   * A ready instance serving `modelId`, if any. `prefer` wins when it is ready. Otherwise one whose connection is
   * not being re-made, then the one with the fewest users, then the newest.
   */
  readyFor(modelId: string, prefer?: string): LoadedInstance | undefined {
    const ready = [...this.running.values()].filter((r) => r.info.modelId === modelId && r.info.status === 'ready')
    if (!ready.length) return undefined
    if (prefer) {
      const hit = ready.find((r) => r.info.instanceId === prefer)
      if (hit) return hit.info
    }
    if (ready.length === 1) return ready[0].info
    const order = new Map(ready.map((r, i) => [r, i]))
    ready.sort(
      (a, b) =>
        Number(!!a.info.reconnecting) - Number(!!b.info.reconnecting) ||
        a.users - b.users ||
        b.info.startedAt - a.info.startedAt ||
        order.get(b)! - order.get(a)!
    )
    return ready[0].info
  }

  baseUrl(instance: LoadedInstance): string {
    return `http://127.0.0.1:${instance.port}`
  }

  /**
   * Every request to an instance goes through here: a fetch without time limits on its port for this PC and rentals, and
   * the OpenRouter gateway (in process, no port) for a cloud model. `by` tells the gateway who asks.
   */
  fetch(instance: LoadedInstance, path: string, init?: RequestInit, by: UseBy = 'window'): Promise<Response> {
    if (instance.remoteEngine === 'ninfer') return this.ninfer.fetch(instance, this.baseUrl(instance), path, init)
    if (instance.engine === 'basalt') {
      return basaltFetch(this.baseUrl(instance), path, init, { defaults: basaltDefaults(instance.config), onNotes: (notes) => this.logRequestNotes(instance.instanceId, notes) })
    }
    if (!instance.cloud) return patientFetch(`${this.baseUrl(instance)}${path}`, init)
    const gateway = this.deps.cloud
    if (!gateway) return Promise.reject(new Error('OpenRouter models are not available in this build.'))
    const body = init?.body
    if (body !== undefined && body !== null && typeof body !== 'string') return Promise.reject(new Error('A request to an OpenRouter model must have a text body.'))
    return gateway.fetch(instance.modelId, path, { method: init?.method, body: body ?? undefined, signal: init?.signal ?? undefined }, by)
  }

  /** Writes what was changed about a request for Basalt into the model's log, once each: all requests of a chat say the same. */
  private logRequestNotes(instanceId: string, notes: string[]): void {
    const run = this.running.get(instanceId)
    if (!run) return
    const said = (run.requestNotes ??= new Set())
    for (const note of notes) {
      if (said.has(note)) continue
      said.add(note)
      run.log.push(`[request] ${note}`)
    }
  }

  /**
   * The cloud models' limits or the list changed: connected ones read their context and vision again, and one that
   * is not in the list any more (or has lost its key) is ejected.
   */
  async refreshCloud(): Promise<void> {
    const gateway = this.deps.cloud
    if (!gateway) return
    let changed = false
    const gone: string[] = []
    for (const run of this.running.values()) {
      if (!run.cloud || run.info.status !== 'ready') continue
      try {
        gateway.check(run.info.modelId)
        const p = gateway.props(run.info.modelId)
        if (run.info.contextLength !== p.contextLength || run.info.hasVision !== p.hasVision || run.info.cloud?.free !== p.free) {
          run.info.contextLength = p.contextLength
          run.info.hasVision = p.hasVision
          run.info.cloud = { provider: 'openrouter', free: p.free }
          run.info.config = this.cloudConfig(p.contextLength)
          changed = true
        }
      } catch {
        gone.push(run.info.instanceId)
      }
    }
    if (changed) this.emit()
    await Promise.all(gone.map((id) => this.unload(id).catch(() => undefined)))
  }

  /** The settings of a cloud instance: plain defaults, since nothing is loaded and the API sampling override stays off. */
  private cloudConfig(contextLength: number): LoadConfig {
    const sampling = Object.freeze({ ...DEFAULT_LOAD_CONFIG.sampling, override: false })
    return Object.freeze({ ...DEFAULT_LOAD_CONFIG, contextLength, sampling, adapters: Object.freeze([]) as unknown as LoadAdapter[] }) as LoadConfig
  }

  /**
   * Loads a model. A remote model is loaded on `host`; without one, an instance of it that already exists is
   * reloaded on its own host, and when there is none the call fails (this never starts or rents anything).
   */
  load(modelId: string, config: LoadConfig | null, host?: RemoteHost, refuse?: () => string | null, opts?: LoadOptions): Promise<LoadedInstance> {
    return this.queueLoad(modelId, config, false, host, undefined, refuse, opts).then((r) => r.instance)
  }

  /**
   * The model's running or loading instance whatever its settings, or else a new one with its saved
   * defaults; `started` says whether this call started it. It takes its turn in the load queue, so
   * a load the UI has already queued is found rather than replaced. A remote model with no instance is an
   * error: only a click on the vast.ai page starts one. A new instance gets the settings of `mode` when it has some.
   */
  ensure(modelId: string, mode?: AppMode, opts?: LoadOptions): Promise<{ instance: LoadedInstance; started: boolean }> {
    return this.queueLoad(modelId, null, true, undefined, mode, undefined, opts)
  }

  /** The host a load goes to: this PC (undefined) or a rental. Throws the sentence for a request that cannot be placed. */
  private resolveHost(modelId: string, host: RemoteHost | undefined): RemoteHost | undefined {
    const model = this.deps.getModel(modelId)
    // A missing model is reported by the load itself.
    if (!model) return host
    if (model.cloud) {
      if (host) throw new Error(`${model.name} runs at OpenRouter, not on a rental.`)
      return undefined
    }
    if (!model.remote) {
      if (host) throw new Error(`${model.name} runs on this PC, not on a rental.`)
      return undefined
    }
    if (host) return host
    const mine = [...this.running.values()].filter((r) => r.info.modelId === modelId && r.info.status !== 'stopping')
    mine.sort((a, b) => Number(b.info.status === 'ready') - Number(a.info.status === 'ready') || b.info.startedAt - a.info.startedAt)
    const found = mine[0]?.host ?? this.pending.find((p) => p.modelId === modelId)?.host
    if (!found) throw new Error(`Load ${model.name} on a rental first (vast.ai page).`)
    return found
  }

  private queueLoad(
    modelId: string,
    config: LoadConfig | null,
    reuseAny: boolean,
    host?: RemoteHost,
    mode?: AppMode,
    refuse?: () => string | null,
    opts?: LoadOptions
  ): Promise<{ instance: LoadedInstance; started: boolean }> {
    let target: RemoteHost | undefined
    try {
      target = this.resolveHost(modelId, host)
    } catch (err) {
      return Promise.reject(err)
    }
    // A cloud model queues with other cloud models only: it never waits for a load on this PC.
    const key = this.deps.getModel(modelId)?.cloud ? 'cloud' : hostKey(target)
    const entry = { modelId, host: target }
    this.pending.push(entry)
    const asked = ++this.loadCalls
    const started = (this.loadQueues.get(key) ?? Promise.resolve()).then(async () => {
      try {
        return await this.startLoad(modelId, config, reuseAny, target, mode, refuse, opts, asked)
      } finally {
        // Loads on this PC take turns, so this is about the turn that ends here.
        if (key === hostKey()) this.basaltTurn = false
      }
    })
    // The queue only waits for the start; a failed start must not block the next load.
    this.loadQueues.set(key, started.catch(() => undefined))
    const done = (): void => {
      this.pending = this.pending.filter((p) => p !== entry)
    }
    started.then(done, done)
    // Waiting for the model to become ready happens outside the queue, so a long load can still be
    // replaced (the next load unloads it) or cancelled.
    return started.then(async (s) => ({ instance: await s.ready, started: s.started }))
  }

  /**
   * Marks an instance as in use until the returned function is called, so idle-unload leaves it
   * alone however long the use takes (a long stream, a chat turn with tool calls). Calling the
   * returned function more than once is harmless. `by` and `what` tell a rental who is using it.
   */
  acquire(instanceId: string, by: UseBy = 'window', what = 'chat'): () => void {
    const run = this.running.get(instanceId)
    if (!run) return () => undefined
    run.users++
    let end: (() => void) | undefined
    try {
      end = this.deps.onUse?.({ ...run.info }, by, what)
    } catch {
      // Keeping a rental awake is a side job; it must never fail the request.
    }
    let released = false
    return () => {
      if (released) return
      released = true
      run.users--
      run.lastUsedAt = Date.now()
      try {
        end?.()
      } catch {
        // see above
      }
    }
  }

  /**
   * What loading modelId on this PC with its saved settings for mode would do to memory while the kept models stay
   * loaded: the estimate's verdict, or 'unknown' when it cannot be told (no estimate, a cloud or rental model, an error).
   * Guided writing uses it to decide whether its two models fit together.
   */
  estimateLoad(modelId: string, mode: AppMode | undefined, kept: readonly string[]): MemoryEstimate['verdict'] {
    const found = this.deps.getModel(modelId)
    if (!found || found.cloud || found.remote) return 'unknown'
    try {
      const cfg = this.deps.getDefaults(modelId, mode)
      return this.deps.estimate({ ...found, draft: this.deps.draftFor(found, cfg) }, cfg, kept.filter((id) => id !== modelId))?.verdict ?? 'unknown'
    } catch {
      return 'unknown'
    }
  }

  /**
   * Fast resume: called before a request that may leave its prompt in a server's cache. Its owner (see promptCache.ts) is on
   * disk once this resolves. The returned function is called with the request's prompt plus reply tokens when it ended, or
   * with nothing when they are unknown. Does nothing for an instance without a disk cache. Never rejects.
   */
  async trackPrompt(instanceId: string, owner: string): Promise<(tokens?: number) => void> {
    const run = this.running.get(instanceId)
    const use = run?.diskCache
    if (!use) return () => undefined
    // Counted before anything is awaited: an unload from here on knows about it.
    use.open++
    await this.deps.promptCache!.noteOwner(instanceId, owner)
    let ended = false
    return (tokens) => {
      if (ended) return
      ended = true
      use.open--
      if (tokens === undefined || tokens >= PROMPT_CACHE_MIN_TOKENS) use.long = true
    }
  }

  /** Whether a load has chosen its Basalt and is not listed yet, because the models before it are still being unloaded. */
  basaltStarting(): boolean {
    return this.basaltTurn
  }

  /** How many requests or chats use an instance right now (acquire without release); 0 when it is gone. */
  usersOf(instanceId: string): number {
    return this.running.get(instanceId)?.users ?? 0
  }

  /** When a ready instance was last used; null while it is in use, loading or gone. */
  idleSince(instanceId: string): number | null {
    const run = this.running.get(instanceId)
    if (!run || run.users > 0 || run.info.status !== 'ready') return null
    return run.lastUsedAt
  }

  private checkDisposed(): void {
    if (this.disposed || this.closing) throw new Error('The app is closing.')
  }

  /**
   * Whether auto-unload may offer a running instance: on this PC, ready, used by nothing (in-use counter 0, and not
   * marked busy by the app), not kept by the caller and not the model being loaded.
   */
  private idleCandidate(r: Running, modelId: string, kept: readonly string[]): boolean {
    if (r.cloud || r.host || r.exited || r.info.status !== 'ready' || r.users > 0) return false
    if (r.info.modelId === modelId || kept.includes(r.info.modelId)) return false
    return !this.deps.busy?.({ ...r.info })
  }

  /** What auto-unload tells about the instances it would unload. */
  private unloadPlan(model: ModelEntry, ids: readonly string[], changed = false): LoadNeedsUnload {
    const unload: UnloadPlanItem[] = ids.flatMap((id) => {
      const r = this.running.get(id)
      if (!r) return []
      const per = r.info.estimate?.perGpu ?? []
      return [{
        instanceId: id,
        modelId: r.info.modelId,
        modelName: r.info.modelName,
        freesBytes: per.reduce((sum, g) => sum + g.bytes, 0),
        gpus: per.map((g) => g.index),
        lastUsedAt: r.lastUsedAt
      }]
    })
    const names = andList(unload.map((u) => `${u.modelName} (${gb(u.freesBytes)})`))
    const message = `${model.name} does not fit in GPU memory next to the loaded models. Unloading ${names}, idle now, would make room.`
    return { needsUnload: true, modelId: model.id, modelName: model.name, unload, ...(changed ? { changed } : {}), message }
  }

  /**
   * Whether VRAM-aware auto-unload applies to a load at all; decided without reading anything, so a load it does not
   * apply to keeps its old path exactly (no await between `refuse` and the first unload). It applies only when asked for,
   * on this PC, with "unload the previous model" off; not to a llama.cpp load that puts no layers on the GPU (its estimate
   * still carries a per-GPU overhead, so it would ask for room it does not need); and not to a reload whose old instance has no
   * known memory (what the reload gives back can't be told, so the app would offer needless unloads).
   */
  private autoUnloadApplies(model: ModelEntry, cfg: LoadConfig, host: RemoteHost | undefined, existing: Running | undefined, mode: LoadOptions['autoUnload']): boolean {
    if (!mode || host || model.remote || model.cloud || !this.deps.fitEstimate || this.deps.unloadPreviousOnLoad()) return false
    if (cfg.gpuLayers === 0 && !isBasalt(model)) return false
    if (existing && !existing.info.estimate?.perGpu?.length) return false
    return true
  }

  /**
   * Waits until no other load on this PC is still starting (`except`: the instance this load replaces), up to
   * `loadSettleMs`. A starting load has only part of its memory in nvidia-smi's reading, and no reading says which part,
   * so auto-unload reads only once they have settled. False when one is still starting after the wait.
   */
  private async otherLoadsSettled(except: string | undefined): Promise<boolean> {
    const limit = this.deps.loadSettleMs ?? 180_000
    const deadline = Date.now() + limit
    const starting = (): boolean =>
      [...this.running.values()].some((r) => !r.cloud && !r.host && r.info.status === 'loading' && r.info.instanceId !== except)
    while (starting()) {
      if (Date.now() >= deadline) return false
      await new Promise((r) => setTimeout(r, Math.min(250, Math.max(1, limit))))
      this.checkDisposed()
    }
    return true
  }

  /**
   * The planning half of VRAM-aware auto-unload, in the load's turn of this PC's queue; it unloads nothing. After other
   * loads here have settled and free memory was read again, it estimates the load (the instance of the same model it
   * replaces counts as gone) and, when it does not fit on its GPUs, picks the least recently used idle models whose
   * unloading makes it fit. Null: load as always (it fits, it can't be told, or no set of idle models is enough). 'ask'
   * throws LoadNeedsUnloadError; 'auto' returns the set; a confirmed set is returned when it is still idle and still
   * enough, asked about again (LoadNeedsUnloadError with `changed`) when another set would do, and refused with a
   * sentence otherwise. `held` (refuseUnloadHeld): such models are picked only when the others are not enough, so the load
   * is refused only when it really needs one of them.
   */
  private async planRoom(
    model: ModelEntry,
    cfg: LoadConfig,
    existing: Running | undefined,
    kept: readonly string[],
    mode: NonNullable<LoadOptions['autoUnload']>,
    held: LoadOptions['refuseUnloadHeld']
  ): Promise<Running[] | null> {
    const fitEstimate = this.deps.fitEstimate!
    if (!(await this.otherLoadsSettled(existing?.info.instanceId))) return null
    // A fresh reading: the decision must not rest on one taken minutes ago while the window was in the background. When
    // nvidia-smi fails the snapshot still holds the old reading, so nothing is decided on it.
    const fresh = await (this.deps.refreshHardware?.() ?? Promise.resolve()).catch(() => false)
    this.checkDisposed()
    if (fresh === false) return null
    const base = existing ? [existing.info.instanceId] : []
    const estimateWithout = (ids: readonly string[]): MemoryEstimate | null => fitEstimate(model, cfg, [...base, ...ids])
    const fitsWithout = (ids: readonly string[]): boolean => {
      const est = estimateWithout(ids)
      // Basalt can refuse a load for another reason than GPU memory, such as too little RAM: unloading does not help then.
      return fitsPerGpu(est) === true && !(isBasalt(model) && est?.verdict === 'tight')
    }
    const now = estimateWithout([])
    // Fits, or cannot be told (no estimate, no GPUs): the load goes as it always did.
    if (fitsPerGpu(now) !== false) return null
    // A load pinned to some GPUs is helped only by models on those GPUs; an automatic split uses every GPU. A Basalt load
    // is always pinned: its estimate names the cards it uses.
    const needed = !isBasalt(model) && (cfg.splitMode === 'auto' || cfg.splitMode === 'fill') ? null : new Set(now!.perGpu.filter((g) => g.share > 0).map((g) => g.index))
    const candidates = [...this.running.values()]
      .filter((r) => this.idleCandidate(r, model.id, kept) && (r.info.estimate?.perGpu ?? []).some((g) => g.bytes > 0 && (!needed || needed.has(g.index))))
      .sort((a, b) => (held ? Number(held({ ...a.info })) - Number(held({ ...b.info })) : 0) || a.lastUsedAt - b.lastUsedAt || a.info.startedAt - b.info.startedAt)
    const picked = pickUnloadSet(
      candidates.map((r) => r.info.instanceId),
      fitsWithout
    )
    if (typeof mode === 'object') {
      const ids = [...new Set(mode.confirmed)]
      const confirmed = ids.map((id) => this.running.get(id))
      const valid = ids.length > 0 && confirmed.every((r) => !!r && this.idleCandidate(r, model.id, kept))
      if (valid && fitsWithout(ids)) return confirmed as Running[]
      if (picked) throw new LoadNeedsUnloadError(this.unloadPlan(model, picked, true))
      const gone = confirmed.findIndex((r) => !r || r.info.status !== 'ready')
      const busy = confirmed.find((r) => !!r && !this.idleCandidate(r, model.id, kept))
      const why =
        gone >= 0
          ? `${confirmed[gone]?.info.modelName ?? 'a model you chose'} is no longer loaded`
          : busy
            ? `${busy.info.modelName} is in use now`
            : 'unloading the models you chose would no longer be enough'
      throw new Error(`Could not make room for ${model.name}: ${why}. Nothing was unloaded.`)
    }
    // No set of idle models makes it fit: the load goes as it always did (the estimate's warning stays).
    if (!picked) return null
    if (mode === 'ask') throw new LoadNeedsUnloadError(this.unloadPlan(model, picked))
    return picked.map((id) => this.running.get(id)!)
  }

  /**
   * Checked in the same synchronous step as the stops: every instance to unload is still this one, loaded and idle.
   * Throws a sentence (nothing unloaded) when one is not.
   */
  private recheckRoom(model: ModelEntry, runs: Running[], kept: readonly string[]): void {
    const changed = runs.find((r) => this.running.get(r.info.instanceId) !== r || !this.idleCandidate(r, model.id, kept))
    if (!changed) return
    const what = this.running.get(changed.info.instanceId) === changed && changed.info.status === 'ready' ? 'is in use now' : 'is no longer loaded'
    throw new Error(`Could not make room for ${model.name}: ${changed.info.modelName} ${what}. Nothing was unloaded.`)
  }

  /**
   * Unloads the instances auto-unload chose. Every stop starts at once, in the caller's synchronous step (each is marked
   * stopping before the first await), so nothing can start using them. When one cannot be stopped, the sentence says
   * which were unloaded all the same and that the new model was not loaded.
   */
  private async unloadForRoom(model: ModelEntry, runs: Running[]): Promise<string[]> {
    const ids = new Set(runs.map((r) => r.info.instanceId))
    try {
      await this.unloadWhere((r) => ids.has(r.info.instanceId))
    } catch (err) {
      const gone = runs.filter((r) => !this.running.has(r.info.instanceId)).map((r) => r.info.modelName)
      const left = runs.filter((r) => this.running.has(r.info.instanceId)).map((r) => r.info.modelName)
      const done = gone.length ? ` ${andList(gone)} ${gone.length > 1 ? 'were' : 'was'} unloaded;` : ''
      throw new Error(`Could not unload ${andList(left) || 'a model'} to make room for ${model.name}: ${(err as Error).message}.${done} ${model.name} was not loaded.`)
    }
    this.checkDisposed()
    return runs.map((r) => r.info.modelName)
  }

  /**
   * After auto-unload: free VRAM is read again (nvidia-smi) and the load stops with a message if it still won't fit. A
   * driver can take a moment to hand the memory back, so it reads up to three times. A failed reading repeats the old one
   * (from before the unload), so it is not judged; when no reading succeeded the load goes on, as it would have without
   * auto-unload.
   */
  private async checkRoomAfterUnload(model: ModelEntry, cfg: LoadConfig, unloaded: string[]): Promise<void> {
    const fitEstimate = this.deps.fitEstimate!
    let est: MemoryEstimate | null = null
    let judged = false
    for (let attempt = 0; attempt < 3; attempt++) {
      if (attempt) await new Promise((r) => setTimeout(r, this.deps.vramSettleMs ?? 500))
      const fresh = await (this.deps.refreshHardware?.() ?? Promise.resolve()).catch(() => false)
      this.checkDisposed()
      if (fresh === false) continue
      judged = true
      est = fitEstimate(model, cfg, [])
      if (fitsPerGpu(est) !== false) return
    }
    if (!judged) return
    const over = est!.perGpu.filter((g) => g.bytes > g.freeBytes * 0.95).map((g) => `GPU ${g.index}: needs ${gb(g.bytes)}, ${gb(g.freeBytes)} free`)
    // A fill load can be short of memory without any GPU being over: it then puts layers on the CPU instead.
    const detail = over.length ? over.join('; ') : `${est!.fill?.cpuLayers ?? 'some'} layers would run on the CPU`
    throw new Error(`Unloaded ${andList(unloaded)}, but ${model.name} still does not fit in GPU memory (${detail}). It was not loaded.`)
  }

  /**
   * Unloads what has to go and starts the server. The ready promise is wrapped so that awaiting the
   * start doesn't also wait for the model to load.
   */
  private async startLoad(
    modelId: string,
    config: LoadConfig | null,
    reuseAny: boolean,
    host: RemoteHost | undefined,
    mode?: AppMode,
    refuse?: () => string | null,
    opts?: LoadOptions,
    asked = 0
  ): Promise<{ ready: Promise<LoadedInstance>; started: boolean }> {
    this.checkDisposed()
    const found = this.deps.getModel(modelId)
    if (!found) throw new Error(`Model not found: ${modelId}`)
    // OpenRouter: before the engine, draft, estimate and settings steps, which are all about this PC.
    if (found.cloud) {
      if (host) throw new Error(`${found.name} runs at OpenRouter, not on a rental.`)
      return this.startCloud(found)
    }
    // Refused before anything is unloaded: a request that cannot be placed must not cost a running model.
    if (found.remote && !host) throw new Error(`Load ${found.name} on a rental first (vast.ai page).`)
    if (!found.remote && host) throw new Error(`${found.name} runs on this PC, not on a rental.`)
    // An unfinished or damaged pack: refused before anything is unloaded for it.
    if (isBasalt(found) && found.error) throw new Error(`${found.name} cannot be loaded. ${found.error}`)
    // Before anything uses a GPU number (the estimates, the plans and engineEnv() below).
    if (!found.remote && this.deps.gpusReady) {
      await this.deps.gpusReady().catch(() => undefined)
      this.checkDisposed()
    }
    let cfg = config ?? this.deps.getDefaults(modelId, mode)
    const model = { ...found, draft: this.deps.draftFor(found, cfg) }
    const key = hostKey(host)

    const existing = [...this.running.values()].find((r) => r.info.modelId === modelId && runKey(r) === key && r.info.status !== 'stopping')
    if (existing && (reuseAny || sameConfig(existing.info.config, cfg))) {
      if (!isBasalt(found) || !(await this.engineEnded(existing))) return { ready: existing.ready, started: false }
      // Replaced by one with the settings it had: whoever asks for the model with any settings would have got those too.
      cfg = existing.info.config
    }
    // A Basalt load keeps its turn while its memory is checked, so calls that would have joined it wait behind it. Cancelling
    // it ends those as well, as it does once a server is started.
    const dropped = this.droppedLoads.get(modelId)
    if (!existing && dropped && asked < dropped.asked && (reuseAny || sameConfig(dropped.config, cfg))) throw new Error('Load cancelled')
    // Before anything is unloaded: a Basalt that is not installed, or settings it cannot start with, must not cost a running model.
    let basalt = isBasalt(found) ? await this.basaltLaunch(found, cfg) : null
    if (basalt) this.basaltTurn = true
    this.checkDisposed()
    // Models the caller keeps (never the one being loaded) are left alone by "unload the previous model".
    const kept = (opts?.keep ?? []).filter((id) => id !== modelId)
    // "Fill one GPU first", Basalt and a loop model's automatic split plan from a reading taken after the unloads: what is on
    // the GPUs now, and which models hold it.
    const loopAuto = !!loopShape(found.info) && (cfg.splitMode === 'auto' || (cfg.splitMode === 'custom' && !cfg.tensorSplit.trim()))
    const leaving = (cfg.splitMode === 'fill' || basalt || loopAuto) && !found.remote ? [...this.running.values()].filter((r) => !r.cloud && !r.host) : []
    const before = leaving.length ? (this.deps.gpuReading?.() ?? []) : []
    const goes = (r: Running): boolean => runKey(r) === key && !kept.includes(r.info.modelId)
    // VRAM-aware auto-unload: planned here, in this host's load turn, before anything is unloaded. A load it does not apply
    // to awaits nothing here, so its `refuse` and first unload stay one synchronous step as before.
    const autoUnload = opts?.autoUnload
    let room: Running[] | null = null
    const planned = this.autoUnloadApplies(model, cfg, host, existing, autoUnload)
    if (planned) {
      // Asked before planning too, so a load that would be refused anyway never asks about unloading.
      const early = refuse?.()
      if (early) throw new Error(early)
      // The estimate below must be the one of what will really be launched, so the build is asked about the cache first, and
      // Basalt for its memory plan.
      if (basalt) await this.deps.basalt!.prime?.(found, cfg)
      else await this.askEngineOptions(cfg, model)
      this.checkDisposed()
      room = await this.planRoom(model, cfg, existing, kept, autoUnload!, opts?.refuseUnloadHeld)
      if (basalt) {
        // That can wait minutes for another load, long enough for Basalt to be updated or removed. Nothing is unloaded yet.
        basalt = await this.deps.basalt!.launch()
        this.checkDisposed()
      }
    }
    // Asked in the same step as the first unload, so nothing can start using a model in between; what has to go then goes
    // at once, not one after another. From here to the first stop nothing is awaited.
    const why = refuse?.()
    if (why) throw new Error(why)
    // A reload that planned: the old instance may have started serving a chat or a request while the question was open,
    // or while free memory was read (even when no question was needed). The window passes no `refuse`, so it is asked here.
    if (planned && existing && existing.users > 0) {
      throw new Error(`${model.name} is in use now, so it was not reloaded. Nothing was unloaded.`)
    }
    if (room) this.recheckRoom(model, room, kept)
    // refuseReloadInUse, refuseUnloadHeld: the in-use check of the model's own instance and of every instance "unload the
    // previous model" will evict, and the start of all their stops, are ONE synchronous step (nothing awaited between), so a
    // request cannot acquire one of them after the check: what is checked is what is marked stopping.
    let guarded: Promise<void> | null = null
    const heldFor = opts?.refuseUnloadHeld
    if (opts?.refuseReloadInUse || heldFor) {
      // The setting is read once: this one value decides both the victims checked here and what is evicted.
      const unloadPrevious = this.deps.unloadPreviousOnLoad()
      const victims = [...this.running.values()].filter((r) => r.info.status !== 'stopping' && (r === existing || (unloadPrevious && goes(r))))
      const busy = victims.find((r) => r.users > 0)
      if (busy) {
        throw new Error(busy === existing ? `${model.name} is in use now, so it was not reloaded. Nothing was unloaded.` : `${busy.info.modelName} is in use now, so ${model.name} was not loaded. Nothing was unloaded.`)
      }
      if (heldFor) {
        const loading = victims.find((r) => r.info.status === 'loading')
        if (loading) throw new Error(`${loading.info.modelName} is still loading, so ${model.name} was not loaded. Nothing was unloaded.`)
        const held = [...victims, ...(room ?? [])].find((r) => this.deps.busy?.({ ...r.info }) || heldFor({ ...r.info }))
        if (held) throw new Error(`${held.info.modelName} is reserved by another app, a practice run or a waiting request, so ${model.name} was not loaded. Nothing was unloaded.`)
      }
      guarded = this.unloadWhere((r) => victims.includes(r))
      // Awaited below; a failure must not count as unhandled meanwhile.
      guarded.catch(() => undefined)
    }
    const making = room ? this.unloadForRoom(model, room) : null
    // Awaited below; a failure must not count as unhandled while the old instance is being unloaded.
    making?.catch(() => undefined)
    // A guarded load (either option) has already started every stop it checked; nothing else is evicted after the await.
    if (guarded) await guarded
    else if (refuse && this.deps.unloadPreviousOnLoad()) await this.unloadWhere(goes)
    // Quitting during any of these waits must not leave a llama-server running after the app is gone.
    // (Only while auto-unload planned, or Basalt was looked for, can it have been ejected meanwhile; then it is not stopped twice.)
    else if (existing && existing.info.status !== 'stopping') await this.unload(existing.info.instanceId)
    const madeRoom = making ? await making : null
    this.checkDisposed()
    // Only the previous models of the same host go: a rental's model never makes room on this PC, nor the reverse.
    if (!guarded && this.deps.unloadPreviousOnLoad()) await this.unloadWhere(goes)
    this.checkDisposed()
    // A model being unloaded holds its memory until it is gone, which can take a minute when it saves its long chats.
    const ending = found.remote ? [] : [...this.running.values()].filter((r) => !r.cloud && !r.host && r.unloading)
    if (ending.length) await Promise.allSettled(ending.map((r) => r.unloading))
    this.checkDisposed()
    if (madeRoom) await this.checkRoomAfterUnload(model, cfg, madeRoom)
    this.checkDisposed()
    if (found.remote) return this.startRemote(model, cfg, host!)
    if (basalt) return this.startBasalt(found, cfg, kept, basalt, leaving, before)
    const exe = await (cfg.engineDir?.trim() ? this.deps.engine.resolveExeFor(cfg.engineDir) : this.deps.engine.resolveExe())
    this.checkDisposed()
    const instanceId = randomUUID()
    const { loaded: adapters, notes: adapterNotes } = resolveAdapters(cfg.adapters ?? [], this.deps.getAdapter ?? (() => undefined))
    // What the build can do, asked before the prompt cache run is begun: nothing here may throw after that.
    const engineOptions = await this.resolveEngineOptions(cfg, model, exe)
    this.checkDisposed()
    // Asked only when the settings need an argument; without a probe the current form is used.
    const loadMode = wantsLoadMode(cfg) ? await this.deps.engineOptions?.loadMode(exe) : undefined
    this.checkDisposed()
    const expertFile = engineOptions.moeCacheFile && !opts?.noDiskCache ? await this.expertFile(model) : null
    this.checkDisposed()
    const cache = opts?.noDiskCache ? undefined : this.deps.promptCache
    const cacheDisk = cache ? await cache.begin(instanceId, { exe, extraArgs: cfg.extraArgs, env: engineEnv() }) : null
    let port: number
    let args: string[]
    let handle: ServerHandle
    let fillPlan: FillPlan | null | undefined
    const fillNotes: string[] = []
    const modeNote = loadMode && loadModeNote(cfg, loadMode)
    try {
      this.checkDisposed()
      port = await freePort()
      this.checkDisposed()
      const gone = leaving.filter((r) => !this.running.has(r.info.instanceId))
      // The split of a loop model is passed as fixed numbers, so unlike llama.cpp's own it must not come from an old reading.
      if (loopAuto) await this.memoryBack(gone, before)
      // Worked out once, here, and handed to the arguments and to the stored estimate alike.
      if (cfg.splitMode === 'fill') {
        const made = await this.planFillLaunch(model, cfg, kept, engineOptions.moeCache ? 'yes' : 'no', gone, before)
        fillPlan = made.plan
        if (made.note) fillNotes.push(made.note)
        // Same form as the other left-out options: the benchmark skips a combination that asked for the cache and did not get it.
        if (engineOptions.moeCache && fillPlan?.cacheUnneeded) fillNotes.push('[option skipped] Automatic GPU cache: the whole model fits on the GPUs without it')
      }
      args = buildServerArgs({ model, config: cfg, port, alias: model.name, adapters, gpus: this.deps.gpus?.(cfg, kept), cacheDisk, engineOptions, fillPlan, moeCacheFile: expertFile, loadMode })
      handle = startLocalServer({
        exe,
        args,
        port,
        spawnServer: this.deps.spawnServer,
        killProcess: this.deps.killProcess,
        unloadWaitMs: this.deps.unloadWaitMs,
        sendBreak: this.deps.sendBreak,
        closeWaitMs: this.deps.closeWaitMs
      })
    } catch (err) {
      // No server, so no exit that would end the record.
      if (cacheDisk) void cache!.end(instanceId)
      throw err
    }

    const info: LoadedInstance = {
      instanceId,
      modelId,
      modelName: model.name,
      port,
      pid: handle.pid,
      status: 'loading',
      progress: 0.02,
      stage: 'Starting',
      config: cfg,
      startedAt: Date.now(),
      contextLength: null,
      hasVision: false,
      adapters,
      // For what is really launched: a cache that was left out is not in it.
      estimate: this.deps.estimate(model, cfg, kept, engineOptions.moeCache ? 'yes' : 'no', fillPlan)
    }
    const run = this.newRun(info, handle, [`$ llama-server ${args.join(' ')}`, ...fillNotes, ...adapterNotes, ...engineOptions.notes, ...(modeNote ? [modeNote] : [])])
    if (engineOptions.moeCache && !fillPlan?.cacheUnneeded) {
      run.moeCacheAsked = true
      if (expertFile) run.moeCacheFile = expertFile
      // Worked out now: once the model is loaded, the free memory it is based on is gone.
      // The same layers per GPU, with the experts on the GPU, for a server that ends up without the cache.
      if (info.estimate?.moeCache) run.noCacheEstimate = this.deps.estimate(model, { ...cfg, moeCache: false, cpuMoe: 'off' }, kept, 'no', fillPlan ? { ...fillPlan, cacheOn: false } : fillPlan)
    }
    if (cacheDisk) run.diskCache = { long: false, open: 0, saving: false }
    this.running.set(instanceId, run)
    this.attachHandle(run, handle)
    run.ready = this.waitReady(run)
    // Avoid an unhandled rejection when nobody awaits a failed background load.
    run.ready.catch(() => undefined)
    void this.savePids()
    this.emit()
    return { ready: run.ready, started: true }
  }

  /** The Basalt a load starts with. Throws the sentence for one that is not there, and for settings it cannot start with. */
  private async basaltLaunch(model: ModelEntry, cfg: LoadConfig): Promise<BasaltLaunch> {
    if (!this.deps.basalt) throw new Error('Basalt models cannot be loaded in this build.')
    const launch = await this.deps.basalt.launch(true)
    const { loaded: adapters } = resolveAdapters(cfg.adapters ?? [], this.deps.getAdapter ?? (() => undefined))
    buildBasaltArgs({ launch, model, config: cfg, port: 0, alias: model.name, contextLength: cfg.contextLength, adapters })
    return launch
  }

  /**
   * Whether the engine behind a ready Basalt model has ended. Its server stays, and starts the engine again only with the
   * next request; until then the model is listed as ready and holds no memory. A model in use is left to that request, and
   * a server that does not answer in time is taken to be fine. A model that was unloaded during the wait has ended too.
   */
  private async engineEnded(run: Running): Promise<boolean> {
    if (run.info.status !== 'ready') return false
    let ended = false
    try {
      const res = await fetch(`${this.baseUrl(run.info)}/health`, { signal: AbortSignal.timeout(BASALT_ENGINE_MS) })
      const body = (await res.json()) as { loaded?: unknown } | null
      ended = res.ok && body?.loaded === false && basaltHealth(body).progress === null
    } catch {
      // Nothing is known, so nothing is replaced.
    }
    return run.exited || !!run.unloading || (ended && run.users === 0)
  }

  /**
   * Starts a Basalt model, once everything that had to go is unloaded (`leaving`: the models that were on this PC when the
   * load began, `before`: the GPUs as they were then). It is listed as loading at once, so the window shows it, an unload
   * can cancel it and Basalt's files count as in use; the load keeps its turn until the server is started. One that is not
   * started leaves nothing behind.
   */
  private async startBasalt(model: ModelEntry, cfg: LoadConfig, kept: readonly string[], launch: BasaltLaunch, leaving: Running[], before: GpuReading): Promise<{ ready: Promise<LoadedInstance>; started: boolean }> {
    const { loaded: adapters, notes } = resolveAdapters(cfg.adapters ?? [], this.deps.getAdapter ?? (() => undefined))
    const info: LoadedInstance = {
      instanceId: randomUUID(),
      modelId: model.id,
      modelName: model.name,
      engine: 'basalt',
      // Chosen when the server is started.
      port: 0,
      pid: null,
      status: 'loading',
      progress: 0.01,
      stage: 'Checking memory',
      config: cfg,
      startedAt: Date.now(),
      contextLength: null,
      hasVision: false,
      // They apply to every request at these strengths: Basalt cannot change them per request.
      adapters,
      // It holds no memory yet, and an estimate would count as memory that it gives back.
      estimate: null
    }
    const run = this.newRun(info, null, notes)
    const started = this.bringUpBasalt(run, model, kept, launch, leaving, before)
    run.ready = started.then(() => this.waitReady(run))
    // Avoid an unhandled rejection when nobody awaits a failed background load.
    run.ready.catch(() => undefined)
    await started
    return { ready: run.ready, started: true }
  }

  /**
   * Lists a Basalt load, plans it and starts its server. Basalt says first whether the model fits into the memory that is
   * free now; without its answer the load goes ahead, and Basalt itself refuses what does not fit.
   */
  private async bringUpBasalt(run: Running, model: ModelEntry, kept: readonly string[], launch: BasaltLaunch, leaving: Running[], before: GpuReading): Promise<void> {
    const { info } = run
    const cfg = info.config
    this.running.set(info.instanceId, run)
    this.emit()
    try {
      const plan = await this.planBasalt(run, model, launch, leaving, before)
      const contextLength = cfg.contextLength ?? openContextOf(model, cfg, plan)
      const port = await this.unlessCancelled(run, freePort())
      // A map file that is gone would end the start, so it is checked here and the decensor left out instead, as for
      // llama.cpp (checkDecensorFile). The maps are kept outside the models folder, so nothing else would notice.
      const mapMissing = cfg.decensor === 'file' && !!cfg.decensorFile && !(await fs.stat(cfg.decensorFile).then((st) => st.isFile(), () => false))
      const { args, notes } = buildBasaltArgs({ launch, model, config: cfg, port, alias: model.name, contextLength, adapters: info.adapters, mapMissing })
      // The estimate is about the memory that is free now, before the server takes its part.
      await this.unlessCancelled(run, (this.deps.refreshHardware?.() ?? Promise.resolve()).catch(() => false))
      const estimate = this.deps.estimate(model, { ...cfg, contextLength }, kept)
      // In the same step as the start, so that no server starts for a load that is cancelled.
      this.checkCancelled(run)
      const handle = startLocalServer({
        exe: launch.exe,
        args,
        port,
        cwd: launch.dir,
        env: launch.env,
        spawnServer: this.deps.spawnServer,
        killProcess: this.deps.killProcess,
        unloadWaitMs: this.deps.unloadWaitMs
      })
      run.log.unshift(`$ basalt ${args.join(' ')}`, ...notes)
      run.log.push(...info.adapters.filter((a) => a.scale !== 0).map((a) => `[adapter] ${a.name} at strength ${a.scale}, for every request`))
      run.handle = handle
      run.baseEstimate = info.estimate = estimate
      info.port = port
      info.pid = handle.pid
      info.progress = 0.02
      info.stage = 'Starting'
      this.attachHandle(run, handle)
    } catch (err) {
      if (run.cancelled) {
        this.droppedLoads.set(info.modelId, { asked: ++this.loadCalls, config: cfg })
        throw new Error('Load cancelled')
      }
      this.onExit(run, null)
      throw err
    }
    void this.savePids()
    this.emit()
  }

  /** Throws when a load whose server is not started yet was cancelled, or the app is closing. */
  private checkCancelled(run: Running): void {
    if (run.cancelled) throw new Error('Load cancelled')
    this.checkDisposed()
  }

  /** Waits for a step of a load whose server is not started yet; a cancel ends the wait at once. */
  private async unlessCancelled<T>(run: Running, work: Promise<T>): Promise<T> {
    const done = await Promise.race([work, run.cancel.promise])
    this.checkCancelled(run)
    return done
  }

  /**
   * Basalt's memory plan for a load, with the memory free now. Another load still starting is waited for first: its memory
   * shows only in part. A driver can take a moment to hand back what this load unloaded, so a "no" is asked again then; a
   * context that is left open is as long as the free memory allows, so for one the memory is waited for before the plan.
   * Throws Basalt's reason when the model does not fit.
   */
  private async planBasalt(run: Running, model: ModelEntry, launch: BasaltLaunch, leaving: Running[], before: GpuReading): Promise<BasaltPlan | null> {
    const cfg = run.info.config
    await this.unlessCancelled(run, this.otherLoadsSettled(run.info.instanceId))
    const gone = leaving.filter((r) => !this.running.has(r.info.instanceId))
    if (cfg.contextLength === null && gone.length) await this.unlessCancelled(run, this.memoryBack(gone, before))
    let plan: BasaltPlan | null = null
    for (let tries = gone.length ? 3 : 1; tries > 0; tries--) {
      plan = await this.unlessCancelled(run, this.deps.basalt!.plan(launch, model, cfg))
      if (plan?.verdict !== 'no') return plan
      if (tries > 1) await this.unlessCancelled(run, new Promise((r) => setTimeout(r, this.deps.vramSettleMs ?? 500)))
    }
    throw new Error(`${model.name} was not loaded, because it does not fit into memory: ${withAdvice(plan?.why ?? 'Basalt gave no reason.')}`)
  }

  /**
   * Reads the GPUs until they show the memory of the models a load unloaded (`gone`) as free again, because nvidia-smi can
   * show it late. The reading is repeated (a short wait between, `vramSettleMs`, about 3 s at most) until each GPU shows
   * roughly what they held (80%), or it has come back in part and two readings are the same (what they held is an estimate);
   * two old readings that show nothing back yet do not count. Without such models it is one reading. False: none succeeded.
   */
  private async memoryBack(gone: Running[], before: GpuReading): Promise<boolean> {
    const deps = this.deps
    const held = new Map<number, number>()
    for (const r of gone) for (const g of r.info.estimate?.perGpu ?? []) held.set(g.index, (held.get(g.index) ?? 0) + g.bytes)
    const wait = deps.vramSettleMs ?? 500
    const deadline = Date.now() + 3000
    let judged = false
    let last: number[] | null = null
    for (let reads = 1; ; reads++) {
      const fresh = await (deps.refreshHardware?.() ?? Promise.resolve()).catch(() => false)
      this.checkDisposed()
      if (fresh !== false) {
        judged = true
        if (!held.size) break
        const now = deps.gpuReading?.() ?? []
        const free = now.map((g) => g.freeBytes)
        const back = [...held].every(([index, bytes]) => {
          const was = before.find((g) => g.index === index)
          const is = now.find((g) => g.index === index)
          return !was || !is || is.freeBytes >= Math.min(is.totalBytes, was.freeBytes + bytes * 0.8)
        })
        const steady = last !== null && last.length === free.length && last.every((v, i) => v === free[i])
        const begun = [...held.keys()].every((index) => (now.find((g) => g.index === index)?.freeBytes ?? 0) > (before.find((g) => g.index === index)?.freeBytes ?? -1))
        if (back || (steady && begun)) break
        last = free
      }
      if (reads >= 7 || Date.now() + wait > deadline) break
      await new Promise((r) => setTimeout(r, wait))
    }
    return judged
  }

  /**
   * The plan of a "Fill one GPU first" load, from a fresh reading of the GPUs, once the memory of what this load unloaded
   * (`gone`) is back (memoryBack). Another load still starting is waited for first: its memory shows only in part. No reading
   * at all: the plan is null and the load goes ahead as Auto, with a log line.
   */
  private async planFillLaunch(
    model: ModelEntry,
    cfg: LoadConfig,
    kept: readonly string[],
    moeCache: MoeCacheSupport,
    gone: Running[],
    before: GpuReading
  ): Promise<{ plan: FillPlan | null; note?: string }> {
    if (!this.deps.fillPlan) return { plan: null }
    await this.otherLoadsSettled(undefined)
    if (!(await this.memoryBack(gone, before))) return { plan: null, note: '[fill] Free GPU memory could not be read, so the model is loaded with the automatic split.' }
    return { plan: this.deps.fillPlan(model, cfg, kept, moeCache) }
  }

  /**
   * Asks the build about the options the load config wants (only then). Never rejects; the answer is also remembered, so
   * the memory estimate can use it.
   */
  private async askEngineOptions(cfg: LoadConfig, model: ModelEntry, exe?: string): Promise<EngineOptionsPlan | null> {
    const eo = this.deps.engineOptions
    if (!eo || !((cfg.moeCache && (model.info?.expertCount ?? 0) > 0) || cfg.ngramSuffix || (cfg.decensor && cfg.decensor !== 'off'))) return null
    try {
      const path = exe ?? (await (cfg.engineDir?.trim() ? this.deps.engine.resolveExeFor(cfg.engineDir) : this.deps.engine.resolveExe()))
      return await checkDecensorFile(engineOptionsFor(cfg, model, await eo.support(path), engineEnv()))
    } catch {
      return null
    }
  }

  /** What a load on this PC gets of the engine options, with a log line for each wanted one that is left out. Never rejects. */
  private async resolveEngineOptions(cfg: LoadConfig, model: ModelEntry, exe: string): Promise<EngineOptionsPlan> {
    return (await this.askEngineOptions(cfg, model, exe)) ?? NO_ENGINE_OPTIONS
  }

  /**
   * The file that says which experts a model's GPU cache held, one per model file whatever the load settings: llama-server
   * checks itself that a file is of the model it loads. Null (and the load goes on without it) when the folder cannot be made.
   */
  private async expertFile(model: ModelEntry): Promise<string | null> {
    const dir = this.deps.moeCacheDir
    if (!dir) return null
    try {
      await fs.mkdir(dir, { recursive: true })
      return join(dir, `${createHash('sha1').update(model.path).digest('hex').slice(0, 20)}.bin`)
    } catch {
      return null
    }
  }

  /**
   * Before a model with a remembered GPU cache is unloaded: asks its server to write which experts the cache holds, because
   * the unload is a kill and a killed server writes nothing. Never rejects; an unload does not wait long for it.
   */
  private async saveMoeCache(run: Running): Promise<void> {
    let said: string
    try {
      const res = await fetch(`${this.baseUrl(run.info)}/moe-cache`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'save' }),
        signal: AbortSignal.timeout(this.deps.moeCacheSaveMs ?? MOE_CACHE_SAVE_MS)
      })
      const body = res.ok ? ((await res.json().catch(() => null)) as { ok?: unknown } | null) : null
      if (!res.ok) said = `not kept for the next load (HTTP ${res.status})`
      else said = body?.ok === true ? 'kept for the next load' : 'not kept for the next load: it holds no experts yet'
    } catch (err) {
      said = `not kept for the next load: ${(err as Error).message}`
    }
    run.log.push(`[GPU cache] ${said}`)
  }

  /** The estimate of an instance with its GPU cache: in it while the cache is active, out of it once it is given back. */
  private refreshEstimate(run: Running): void {
    const base = run.baseEstimate
    const cache = run.info.moeCache
    if (!base || !cache) {
      run.info.estimate = base
      return
    }
    const { moeCache: _flag, ...plain } = base
    run.info.estimate = cache.state === 'active' ? addMoeCache(plain, cache.configuredMiB * 1024 ** 2, run.cacheSplit ?? null) : plain
  }

  /**
   * Reads the server's GPU cache once it is up (informational: a server without the route, or an answer that cannot be
   * read, leaves the instance without a cache and the load goes on). Tried a few times: without the answer auto-unload does
   * not know of the cache's memory and the window has no Free VRAM button.
   */
  private async readMoeCache(run: Running, base: string): Promise<void> {
    if (!run.moeCacheAsked) return
    for (let left = MOE_CACHE_READ_TRIES; left > 0 && !run.exited && !run.unloading; left--) {
      try {
        const res = await fetch(`${base}/moe-cache`, { signal: AbortSignal.timeout(MOE_CACHE_READ_MS) })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const body = (await res.json()) as { moe_cache?: { state?: unknown } } | null
        const info = parseMoeCache(body)
        if (info) {
          run.info.moeCache = info
        } else if (body?.moe_cache?.state !== 'disabled') throw new Error('the answer cannot be read')
        else if (run.noCacheEstimate) run.baseEstimate = run.noCacheEstimate
        this.refreshEstimate(run)
        return
      } catch (err) {
        if (left === 1) run.log.push(`[GPU cache not read] ${(err as Error).message}`)
        else await new Promise((r) => setTimeout(r, 300))
      }
    }
  }

  /**
   * Gives a loaded model's GPU cache back to the GPU ('release') or takes it again ('restore'). Local, ready instances with
   * a cache only; one change at a time. It is no use of the model (nothing is acquired), so it neither blocks an unload nor
   * counts as activity. A refused restore (the VRAM is taken) answers ok false and leaves the server working without it.
   */
  async setMoeCache(instanceId: string, action: 'release' | 'restore'): Promise<MoeCacheResult> {
    const run = this.running.get(instanceId)
    if (!run || run.cloud || run.host || run.info.status !== 'ready' || !run.info.moeCache) throw new Error('This model has no GPU cache to change.')
    if (run.moeBusy) throw new Error(`The GPU cache of ${run.info.modelName} is being changed already.`)
    run.moeBusy = true
    const name = run.info.modelName
    try {
      let res: Response
      try {
        res = await fetch(`${this.baseUrl(run.info)}/moe-cache`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action }),
          signal: AbortSignal.timeout(MOE_CACHE_CHANGE_MS)
        })
      } catch (err) {
        if (run.exited || this.running.get(instanceId) !== run) throw new Error(`${name} was unloaded meanwhile.`)
        throw new Error(`${name} did not answer in time: ${(err as Error).message}`)
      }
      if (run.exited || this.running.get(instanceId) !== run) throw new Error(`${name} was unloaded meanwhile.`)
      if (!res.ok) throw new Error(`The server of ${name} refused the change (HTTP ${res.status}).`)
      const body = (await res.json().catch(() => null)) as { ok?: unknown; moe_cache?: unknown } | null
      if (run.exited || this.running.get(instanceId) !== run) throw new Error(`${name} was unloaded meanwhile.`)
      const info = parseMoeCache(body)
      if (!info) throw new Error(`The server of ${name} gave an answer that cannot be read.`)
      const ok = body?.ok === true
      run.info.moeCache = info
      this.refreshEstimate(run)
      run.log.push(`[GPU cache] ${action}: ${ok ? 'done' : 'not done'} (${info.state})`)
      this.emit()
      return { ok, moeCache: info, ...(ok ? {} : { error: action === 'restore' ? 'The VRAM is still in use by another program.' : `The server of ${name} could not give the cache back.` }) }
    } finally {
      run.moeBusy = false
    }
  }

  /**
   * Connects an OpenRouter model: nothing is started, unloaded or waited for. One instance per model, so a second
   * connect returns it. The instance is ready at once (the gateway's check already said the key and the model are there).
   */
  private startCloud(model: ModelEntry): { ready: Promise<LoadedInstance>; started: boolean } {
    const gateway = this.deps.cloud
    if (!gateway) throw new Error('OpenRouter models are not available in this build.')
    const existing = [...this.running.values()].find((r) => r.cloud && r.info.modelId === model.id && r.info.status !== 'stopping')
    if (existing) return { ready: existing.ready, started: false }
    gateway.check(model.id)
    const props = gateway.props(model.id)
    const instanceId = randomUUID()
    const info: LoadedInstance = {
      instanceId,
      modelId: model.id,
      // The slug: stable and unique, so traces and scoreboards group by it.
      modelName: model.id.slice(model.id.indexOf('/') + 1),
      port: 0,
      pid: null,
      status: 'ready',
      progress: 1,
      stage: 'Ready',
      config: this.cloudConfig(props.contextLength),
      startedAt: Date.now(),
      contextLength: props.contextLength,
      hasVision: props.hasVision,
      adapters: [],
      estimate: null,
      cloud: { provider: 'openrouter', free: props.free }
    }
    const run = this.newRun(info, null, [`[cloud] Connected ${info.modelName} through OpenRouter (nothing is loaded on this PC)`])
    run.cloud = true
    run.ready = Promise.resolve({ ...info })
    this.running.set(instanceId, run)
    this.emit()
    return { ready: run.ready, started: true }
  }

  private newRun(info: LoadedInstance, handle: ServerHandle | null, log: string[], host?: RemoteHost): Running {
    let reject!: (err: Error) => void
    const promise = new Promise<never>((_, rej) => (reject = rej))
    promise.catch(() => undefined)
    return {
      info,
      baseEstimate: info.estimate,
      handle,
      host,
      log,
      ready: null!,
      exited: false,
      exitCode: null,
      users: 0,
      lastUsedAt: Date.now(),
      cancelled: false,
      cancel: { promise, reject }
    }
  }

  /** Registers a loading instance on a rental at once (so the window shows it and an unload can cancel it) and starts its server. */
  private startRemote(model: ModelEntry, cfg: LoadConfig, host: RemoteHost): { ready: Promise<LoadedInstance>; started: boolean } {
    const launcher = this.deps.launcher
    if (!launcher) throw new Error('Models on a vast.ai rental are not available in this build.')
    const instanceId = randomUUID()
    const { loaded: adapters, notes: adapterNotes } = resolveAdapters(cfg.adapters ?? [], this.deps.getAdapter ?? (() => undefined))
    const info: LoadedInstance = {
      instanceId,
      modelId: model.id,
      modelName: model.name,
      // The tunnel's port is only known once the server is started.
      port: 0,
      pid: null,
      status: 'loading',
      progress: 0.02,
      stage: 'Starting',
      config: cfg,
      startedAt: Date.now(),
      contextLength: null,
      hasVision: false,
      adapters,
      // The estimate would be about this PC's GPUs, not the rental's.
      estimate: null,
      host,
      ...(model.remoteEngine === 'ninfer' ? { remoteEngine: 'ninfer' as const } : {})
    }
    const run = this.newRun(info, null, [`[remote] Starting ${model.name} on ${host.label}`, ...adapterNotes], host)
    this.running.set(instanceId, run)
    const note = (line: string): void => {
      run.log.push(line)
      if (run.log.length > MAX_LOG_LINES) run.log.splice(0, run.log.length - MAX_LOG_LINES)
    }
    run.ready = this.bringUpRemote(run, launcher, host, { model, config: cfg, alias: model.name, adapters, instanceId, note })
    run.ready.catch(() => undefined)
    this.watchReconnect()
    this.emit()
    return { ready: run.ready, started: true }
  }

  private async bringUpRemote(run: Running, launcher: RemoteLauncher, host: RemoteHost, launch: RemoteLaunch): Promise<LoadedInstance> {
    const started = launcher.start(host.rentalId, launch)
    // A server that comes up after the load was cancelled (or the app closed) must not be left running.
    started.then(
      (h) => {
        if (run.cancelled || this.disposed) void h.stop().catch(() => undefined)
      },
      () => undefined
    )
    let handle: ServerHandle
    try {
      handle = await Promise.race([started, run.cancel.promise])
    } catch (err) {
      if (run.cancelled) throw new Error('Load cancelled')
      // The rental could not start it (not running, not set up, ...): the sentence is the answer.
      this.onExit(run, null)
      throw err
    }
    if (run.cancelled || this.disposed) {
      void handle.stop().catch(() => undefined)
      throw new Error('Load cancelled')
    }
    run.handle = handle
    run.info.port = handle.port
    run.info.pid = handle.pid
    this.attachHandle(run, handle)
    this.emit()
    return this.waitReady(run)
  }

  /** Feeds a server's output into the log and the load progress, and reacts to its exit. */
  private attachHandle(run: Running, handle: ServerHandle): void {
    const splitter = new LogLineSplitter()
    // Basalt says over HTTP how far a load is (waitReady); its log has other words than the ones looked for here.
    const readsLog = !isBasalt(run.info)
    let lastEmit = 0
    // Where the log last moved the bar, and when: NInfer's silent stages creep on from there (progress.ts).
    let anchor: { at: number; from: LoadProgress } | null = null
    let creepTimer: ReturnType<typeof setInterval> | null = null
    const stopCreep = (): void => {
      if (creepTimer) clearInterval(creepTimer)
      creepTimer = null
    }
    const creep = (): void => {
      if (run.exited || run.info.status !== 'loading' || !anchor || !creeps(anchor.from)) return stopCreep()
      const value = creepProgress(anchor.from, Date.now() - anchor.at)
      if (value > run.info.progress + 0.002) {
        run.info.progress = value
        lastEmit = Date.now()
        this.emit()
      }
    }
    const onData = (chunk: string): void => {
      const { lines, dots } = splitter.push(chunk)
      let p = { progress: run.info.progress, stage: run.info.stage }
      for (const line of lines) {
        run.log.push(line)
        // Read as it arrives: a long log drops its first lines.
        if (run.moeCacheAsked && line.includes('--moe-cache-split')) run.cacheSplit = latestCacheSplit([line]) ?? run.cacheSplit
        if (readsLog && run.info.status === 'loading') p = nextProgress(p, line)
      }
      if (run.log.length > MAX_LOG_LINES) run.log.splice(0, run.log.length - MAX_LOG_LINES)
      if (readsLog && run.info.status === 'loading' && dots !== null) {
        const fromDots = progressFromDots(dots)
        if (fromDots > p.progress) p = { progress: fromDots, stage: 'Loading weights' }
      }
      if (run.info.status === 'loading' && p.progress !== run.info.progress) {
        run.info.progress = p.progress
        run.info.stage = p.stage
        anchor = { at: Date.now(), from: p }
        if (creeps(p) && !creepTimer) {
          creepTimer = setInterval(creep, CREEP_TICK_MS)
          creepTimer.unref?.()
        }
        const now = Date.now()
        if (now - lastEmit > 150) {
          lastEmit = now
          this.emit()
        }
      }
    }
    handle.onOutput(onData)
    handle.onExit((exit) => {
      stopCreep()
      run.log.push(...splitter.flush())
      if (exit.reason) run.log.push(`[${exit.reason}]`)
      this.onExit(run, exit.code, exit.reason, exit.assumed)
    })
  }

  private onExit(run: Running, code: number | null, reason?: string, assumed?: boolean): void {
    if (run.exited) return
    run.exited = true
    if (run.diskCache) void this.deps.promptCache!.end(run.info.instanceId, assumed)
    run.exitCode = code
    run.exitReason = reason
    const wasReady = run.info.status === 'ready'
    const expected = run.info.status === 'stopping'
    this.running.delete(run.info.instanceId)
    void this.savePids()
    this.stopReconnectWatchIfIdle()
    this.emit()
    this.deps.onGone?.(run.info.instanceId)
    this.ninfer.forget(run.info.instanceId)
    if (wasReady && !expected) {
      this.deps.onError({
        modelName: run.info.modelName,
        error: reason ?? `${isBasalt(run.info) ? 'Basalt' : 'llama-server'} stopped unexpectedly (exit code ${code}).`,
        logTail: run.log.slice(-40)
      })
    }
  }

  private async waitReady(run: Running): Promise<LoadedInstance> {
    const remote = !!run.host
    const basalt = isBasalt(run.info)
    const base = this.baseUrl(run.info)
    const deadline = Date.now() + (remote ? REMOTE_LOAD_TIMEOUT_MS : basalt ? BASALT_LOAD_TIMEOUT_MS : LOAD_TIMEOUT_MS)
    let healthy = false
    while (!healthy && Date.now() < deadline) {
      this.checkStillLoading(run)
      try {
        const res = await fetch(`${base}/health`, { signal: AbortSignal.timeout(remote ? REMOTE_HEALTH_TIMEOUT_MS : 2000) })
        if (basalt) {
          const health = basaltHealth(await res.json())
          healthy = res.ok && health.loaded
          if (!healthy && health.progress) this.showProgress(run, health.progress)
        } else healthy = res.ok
      } catch {
        // not listening yet
      }
      // A model on this PC is asked often: up to 0.4 s of waiting shows on a small one.
      if (!healthy) await new Promise((r) => setTimeout(r, remote ? 400 : basalt ? BASALT_HEALTH_MS : 100))
    }
    if (!healthy) {
      await this.unload(run.info.instanceId).catch(() => undefined)
      throw new Error('Timed out waiting for the model to load.')
    }

    if (run.info.remoteEngine === 'ninfer') {
      // ninfer-serve has no /props: the context size and vision are read from its own endpoints.
      const p = await readNinferProps(base, (u, i) => fetch(u, i), REMOTE_HEALTH_TIMEOUT_MS)
      run.info.contextLength = p.contextLength
      run.info.hasVision = p.hasVision ?? false
      run.info.tokenCapacity = p.tokenCapacity
      if (p.contextLength === null) run.log.push('[ninfer] The context size could not be read (GET /v1/models)')
      if (p.tokenCapacity !== null && p.kv && p.contextLength !== null && run.host) {
        try {
          this.deps.onNinferCapacity?.({
            modelId: run.info.modelId,
            host: run.host,
            kv: p.kv,
            vision: p.hasVision ?? false,
            draft: run.info.config.useDraft,
            parallel: Math.max(1, Math.round(run.info.config.parallel || 1)),
            maxContext: p.contextLength,
            tokens: p.tokenCapacity
          })
        } catch {
          // Only a record for the load settings: the load itself went well.
        }
      }
    } else {
      await this.readProps(run, base, remote)
    }
    // Basalt was started with the strengths, and cannot be told others.
    if (!basalt) await this.applyAdapterScales(run, base)
    await this.readMoeCache(run, base)
    // An unload (or a crash) while /props was being read: report that, not a ready model, or the
    // exit that follows would look like an unexpected stop.
    this.checkStillLoading(run)
    run.info.status = 'ready'
    run.info.progress = 1
    run.info.stage = 'Ready'
    run.lastUsedAt = Date.now()
    this.emit()
    return { ...run.info }
  }

  /** Moves the bar of a load forward, never back. */
  private showProgress(run: Running, p: LoadProgress): void {
    if (run.info.status !== 'loading' || p.progress <= run.info.progress) return
    run.info.progress = p.progress
    run.info.stage = p.stage
    this.emit()
  }

  /** Context size, vision and effort levels from the server's /props; they are informational only. */
  private async readProps(run: Running, base: string, remote: boolean): Promise<void> {
    try {
      const props = (await (await fetch(`${base}/props`, { signal: AbortSignal.timeout(remote ? REMOTE_HEALTH_TIMEOUT_MS : 5000) })).json()) as {
        n_ctx?: number
        default_generation_settings?: { n_ctx?: number }
        modalities?: { vision?: boolean }
      }
      run.info.contextLength = props.default_generation_settings?.n_ctx ?? props.n_ctx ?? null
      run.info.hasVision = !!props.modalities?.vision
      const effort = effortCapsOf(props)
      if (effort) run.info.effort = effort
    } catch {
      // props are informational only
    }
  }

  /** Sets the adapters' default strengths (they load at 1); a failure is logged and the load goes on. */
  private async applyAdapterScales(run: Running, base: string): Promise<void> {
    const adapters = run.info.adapters
    if (!adapters.some((a) => a.scale !== 1)) return
    try {
      const res = await fetch(`${base}/lora-adapters`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(adapters.map((a, id) => ({ id, scale: a.scale }))),
        signal: AbortSignal.timeout(10000)
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
    } catch (err) {
      run.log.push(`[adapter scales not set] ${(err as Error).message}; the adapters run at strength 1`)
      // Report what the server really does, so the UI, batch records and request defaults match.
      for (const a of run.info.adapters) a.scale = 1
    }
  }

  private checkStillLoading(run: Running): void {
    if (run.info.status === 'stopping') throw new Error('Load cancelled')
    if (run.exited) throw new Error(this.failureMessage(run))
  }

  private failureMessage(run: Running): string {
    if (isBasalt(run.info)) return basaltFailure(run.log, run.exitCode, run.info.modelName)
    if (run.exitReason) return `Could not load ${run.info.modelName}: ${run.exitReason}`
    const errLines = run.log.filter((l) => /error|failed|out of memory|unable|cannot|invalid/i.test(l)).slice(-6)
    const detail =
      describeExitCode(run.exitCode) ??
      describeLoadLog(run.log) ??
      (errLines.length ? errLines.join('\n') : run.log.slice(-6).join('\n'))
    const full = run.info.config.splitMode === 'fill' && run.log.some((l) => /out of memory|failed to allocate|cudamalloc|cuda error/i.test(l))
    const hint = full ? `\nIt ran out of GPU memory. Set a lower limit for GPU ${run.info.config.mainGpu} ("Most VRAM to use" under the GPU setting) and load again.` : ''
    return `llama-server exited while loading ${run.info.modelName} (code ${run.exitCode}).\n${detail}${hint}`
  }

  /**
   * Ends an instance. For a remote one this rejects when its server may still be running (the instance then stays
   * listed, ready again); it is never reported gone when it is not.
   */
  async unload(instanceId: string): Promise<void> {
    const run = this.running.get(instanceId)
    if (!run) return
    if (run.cloud) {
      // Nothing to stop: the instance only goes. A request still running is aborted by whoever holds it (its instance is gone).
      run.info.status = 'stopping'
      run.info.stage = 'Unloading'
      this.onExit(run, null)
      return
    }
    if (run.host) return this.unloadRemote(run)
    return this.unloadLocal(run)
  }

  /** Whether an instance is asked to shut down normally, so that it saves its long chats, instead of being killed. */
  private closesNormally(run: Running): boolean {
    const use = run.diskCache
    const cache = this.deps.promptCache
    if (!use || use.asked || !cache || run.info.status !== 'ready') return false
    return (use.long || use.open > 0) && cache.enabled() && cache.keeps(run.info.instanceId)
  }

  private unloadLocal(run: Running): Promise<void> {
    if (run.unloading) return run.unloading
    const before = { status: run.info.status, stage: run.info.stage }
    const normal = this.closesNormally(run)
    if (normal) run.diskCache!.saving = run.diskCache!.asked = true
    const p = (async () => {
      run.info.status = 'stopping'
      run.info.stage = normal ? SAVING_CHATS_STAGE : 'Unloading'
      this.emit()
      const id = run.info.instanceId
      if (!run.handle) {
        // Its server is not started yet, so there is nothing to stop: the load ends at what it waits for.
        run.cancelled = true
        run.cancel.reject(new Error('Load cancelled'))
        this.onExit(run, null)
        return
      }
      if (run.moeCacheFile && run.info.moeCache && before.status === 'ready' && !run.exited) await this.saveMoeCache(run)
      try {
        await run.handle.stop(normal ? { progress: () => this.deps.promptCache!.progress(id) } : undefined)
      } catch (err) {
        if (!run.exited) {
          // It may still run: listed as before, so that it can be unloaded again (then by a kill).
          run.unloading = undefined
          if (run.diskCache) run.diskCache.saving = false
          run.info.status = before.status
          run.info.stage = before.stage
          this.resumeLoading(run)
          run.log.push(`[could not stop it: ${(err as Error).message}]`)
          this.emit()
          throw err
        }
      }
      if (!run.exited) this.onExit(run, null)
    })()
    // Every caller gets the same promise; nobody may be waiting for it when the app quits.
    p.catch(() => undefined)
    run.unloading = p
    return p
  }

  /**
   * The step before the app quits: the models on this PC that have long chats to save are closed normally, all at once, and
   * unloads already under way are waited for, for 20 s in total. No load starts from here on. killAllSync ends what is left.
   *
   * Every model with a disk cache ends here, one with nothing to save by a kill: saved files are recorded when a model ends,
   * and a model still on record at the next start counts as cut off by a crash, which would take the files another model
   * saved in the same folder since.
   */
  closeForQuit(): Promise<void> {
    if (this.closing) return this.closing
    let begin!: () => void
    const started = new Promise<void>((r) => (begin = r))
    // Set before anything is stopped, so nothing can be started in between.
    this.closing = started.then(() => undefined)
    // A model with a remembered GPU cache is unloaded here too: its server writes the cache's experts first.
    const runs = [...this.running.values()].filter((r) => !r.cloud && !r.host && (r.unloading || r.diskCache || (r.moeCacheFile && r.info.moeCache)))
    if (this.deps.promptCache || runs.length) {
      // Also without a model: one that was just unloaded may still have its files recorded.
      const done = Promise.allSettled(runs.map((r) => this.unloadLocal(r)))
        .then(() => this.deps.promptCache?.idle())
        .then(() => true, () => true)
      const within = (ms: number): Promise<boolean> => {
        let timer: ReturnType<typeof setTimeout>
        const limit = new Promise<boolean>((r) => (timer = setTimeout(() => r(false), ms)))
        return Promise.race([done, limit]).finally(() => clearTimeout(timer))
      }
      const all = async (): Promise<void> => {
        if (await within(this.deps.quitCloseMs ?? QUIT_CLOSE_MS)) return
        for (const run of runs) {
          if (run.exited) continue
          try {
            run.handle?.detachSync()
          } catch {
            // the others must still be handled
          }
        }
        await within(QUIT_SETTLE_MS)
      }
      void all().finally(begin)
    } else begin()
    return this.closing
  }

  private unloadRemote(run: Running): Promise<void> {
    if (run.unloading) return run.unloading
    const p = (async () => {
      const before = { status: run.info.status, stage: run.info.stage }
      run.info.status = 'stopping'
      run.info.stage = 'Unloading'
      this.emit()
      if (!run.handle) {
        // Still being started: nothing to stop yet; a server that arrives later is stopped when it does.
        run.cancelled = true
        run.cancel.reject(new Error('Load cancelled'))
        this.onExit(run, null)
        return
      }
      try {
        await run.handle.stop()
      } catch (err) {
        if (!run.exited) {
          run.info.status = before.status
          run.info.stage = before.stage
          this.resumeLoading(run)
          run.log.push(`[could not stop it: ${(err as Error).message}]`)
          this.emit()
          throw err
        }
      }
      if (!run.exited) this.onExit(run, null)
    })().finally(() => {
      run.unloading = undefined
    })
    run.unloading = p
    return p
  }

  /** After a failed unload: the wait for a model that was still loading ended with it, so it is taken up again. */
  private resumeLoading(run: Running): void {
    if (run.info.status !== 'loading') return
    // The old wait may not have noticed the unload at all; then it simply goes on.
    run.ready = run.ready.catch((err) => {
      if (run.exited || run.info.status !== 'loading') throw err
      return this.waitReady(run)
    })
    run.ready.catch(() => undefined)
  }

  /** Unloads the instances `pred` selects; every one is tried, and the first failure is thrown afterwards. */
  private async unloadWhere(pred: (run: Running) => boolean): Promise<void> {
    const ids = [...this.running.values()].filter(pred).map((r) => r.info.instanceId)
    const results = await Promise.allSettled(ids.map((id) => this.unload(id)))
    const failed = results.find((r): r is PromiseRejectedResult => r.status === 'rejected')
    if (failed) throw failed.reason
  }

  /** Unloads everything, on this PC and on rentals (the window's "eject all"). */
  async unloadAll(): Promise<void> {
    await this.unloadWhere(() => true)
  }

  /** Unloads what runs on this PC only; a rental's models stay (benchmarks and anything else that needs the GPUs here). */
  async unloadAllLocal(): Promise<void> {
    await this.unloadWhere((r) => isLocalInstance(r.info))
  }

  /**
   * Synchronous end for app shutdown; loads that are still starting are refused from here on. A local server is
   * killed; a remote one keeps running on its rental and is only disconnected.
   */
  killAllSync(): void {
    this.disposed = true
    for (const run of this.running.values()) {
      run.info.status = 'stopping'
      run.cancelled = true
      if (run.handle) {
        try {
          run.handle.detachSync()
        } catch {
          // the others must still be handled
        }
      } else run.cancel.reject(new Error('Load cancelled'))
    }
    this.running.clear()
    if (this.reconnectTimer) clearInterval(this.reconnectTimer)
    this.reconnectTimer = null
    void this.savePids()
  }

  /** Kills the servers left behind if the app crashed last time. */
  async cleanupOrphans(): Promise<void> {
    await killOrphanProcesses(this.deps.pidFile)
    await this.savePids()
  }

  private savePids(): Promise<void> {
    const pids = [...this.running.values()].map((r) => r.handle?.pid).filter((p): p is number => !!p)
    return savePidFile(this.deps.pidFile, pids)
  }

  /** While a remote instance exists, its tunnel is looked at every 2 s so the window can say "reconnecting". */
  private watchReconnect(): void {
    if (this.reconnectTimer || this.disposed) return
    this.reconnectTimer = setInterval(() => this.pollReconnect(), this.deps.reconnectPollMs ?? RECONNECT_POLL_MS)
    this.reconnectTimer.unref?.()
  }

  private pollReconnect(): void {
    let changed = false
    for (const run of this.running.values()) {
      if (!run.handle || !run.host) continue
      const now = run.handle.reconnecting()
      if (now === !!run.info.reconnecting) continue
      if (now) run.info.reconnecting = true
      else delete run.info.reconnecting
      changed = true
    }
    if (changed) this.emit()
    this.stopReconnectWatchIfIdle()
  }

  private stopReconnectWatchIfIdle(): void {
    if (!this.reconnectTimer) return
    if ([...this.running.values()].some((r) => r.host)) return
    clearInterval(this.reconnectTimer)
    this.reconnectTimer = null
  }

  private emit(): void {
    this.deps.onChange(this.list())
  }
}
