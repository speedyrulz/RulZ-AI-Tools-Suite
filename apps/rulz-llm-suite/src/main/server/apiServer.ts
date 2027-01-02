import { randomUUID } from 'node:crypto'
import { stat } from 'node:fs/promises'
import http, { type IncomingMessage, type ServerResponse } from 'node:http'
import { isAbsolute } from 'node:path'
import type { AdapterEntry, ApiReSession, ReOverview, RePracticeInfo, ApiRequestLog, ApiServerSettings, ApiServerStatus, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry, MoeCacheResult } from '@shared/types'
import { hasControlVector, hasLookup, isBasalt } from '@shared/basalt'
import { isCloudModelId, isLocalInstance } from '@shared/cloud'
import { fileName } from '@shared/draft'
import { modeLoad, modePromptExtra, reloadFor, type AppMode, type ModelModeDefaults } from '@shared/modes'
import { API_RE_ID, RE_OUTCOMES, RE_SESSION_HEADER } from '@shared/re'
import { SKILL_NAME, unknownSkillText, type Skill } from '@shared/skills'
import { basaltContext, basaltDefaults, basaltMissing, basaltOutsideSource, basaltPath, fitBasaltRequest } from '../basalt/api'
import { samplingRequestFields, type RecordedRound } from '../chat/service'
import { BatchApiError, type ReBatchApi } from '../re/batchApi'
import { LoadNeedsUnloadError, type InstanceManager } from '../engine/instances'
import type { PdfReader } from '../pdf/reader'
import { DOCUMENT_PATHS, DocumentCache, DocumentProblem, documentNote, expandDocuments, hasDocuments } from './documents'
import { answeredForNinfer, fitNinferRequest } from '../remote/ninferApi'
import { localMediaRefusal } from './mediaAddress'
import { ToolOrders, fixRequest } from './requestFixes'
import {
  adapterChoiceList,
  adaptersFromRemote,
  applyRemoteLoadPatch,
  authorized,
  basaltLoadPatch,
  draftChoices,
  draftFileFromRemote,
  errorBody,
  hoistSystemMessages,
  overrideSampling,
  parseRemoteLoadPatch,
  pickModel,
  publicModelId,
  publicModelIds,
  remoteLoadView,
  requestIdOf,
  resolveModel,
  type RemoteLoadPatch,
  SAMPLING_PATHS,
  UsageReader,
  withThinkingOffEffort
} from './helpers'
import { ChatReplyCapture } from './reCapture'

const MAX_BODY_BYTES = 64 * 1024 * 1024
/** How much of a too-large body is read and thrown away so the client can read the 413. */
const DRAIN_LIMIT_BYTES = 1024 * 1024 * 1024
const MAX_LOG = 300
const IDLE_CHECK_MS = 15_000
/** The longest a load-config answer waits for a Basalt model's memory plan: RulZ Coding Agent gives up on the answer after 10 s. */
const PRIME_WAIT_MS = 8000

/** Paths proxied to a model's llama-server as-is. Everything else under /v1 is rejected. */
const PROXY_POST = new Set([
  '/v1/chat/completions',
  '/v1/completions',
  '/v1/embeddings',
  '/v1/responses',
  '/v1/messages',
  '/v1/messages/count_tokens',
  '/v1/chat/completions/input_tokens',
  '/v1/responses/input_tokens',
  '/completion',
  '/completions',
  '/embedding',
  '/embeddings',
  '/tokenize',
  '/detokenize',
  '/apply-template',
  '/infill',
  '/reranking',
  '/rerank'
])
const PROXY_GET = new Set(['/props', '/slots', '/metrics', '/lora-adapters'])
/** Proxied POSTs that only count or format text: nothing of them stays in the model server's prompt cache. */
const NO_PROMPT_POST = new Set(['/tokenize', '/detokenize', '/apply-template', '/v1/messages/count_tokens', '/v1/chat/completions/input_tokens', '/v1/responses/input_tokens'])
/** GET or POST /v1/models/{id}/load-config reads or changes a model's saved load settings. */
const LOAD_CONFIG_SUFFIX = '/load-config'
/** POST /v1/models/{id}/unload stops every running instance of a model. */
const UNLOAD_SUFFIX = '/unload'
/** GET /v1/moe-cache reads, POST gives back or takes again the GPU cache of loaded models. */
const MOE_CACHE_PATH = '/v1/moe-cache'
/** GET or POST /v1/re/sessions/{id} reads or describes and grades an RE session another app runs. */
const RE_SESSIONS_PREFIX = '/v1/re/sessions/'
/** GET /v1/re/overview: every RE session, the practice tasks and the prompt templates. */
const RE_OVERVIEW = '/v1/re/overview'
const RE_SKILLS = '/v1/re/skills'
/** POST /v1/re/practice/{task}/prepare copies a task's binary into a work folder; .../grade checks an answer. */
const RE_PRACTICE_PREFIX = '/v1/re/practice/'
/** POST /v1/re/kit saves the shared RE training kit folder. */
const RE_KIT = '/v1/re/kit'
/** GET /v1/re/sets, POST /v1/re/sets, GET /v1/re/sets/{id}: the kit's task sets and set generation jobs. */
const RE_SETS = '/v1/re/sets'
/** GET/POST /v1/re/batches, GET /v1/re/batches/{id}, POST /v1/re/batches/{id}/stop: practice batch runs. */
const RE_BATCHES = '/v1/re/batches'
const isBatchRoute = (path: string): boolean => [RE_SETS, RE_BATCHES].some((p) => path === p || path.startsWith(`${p}/`))
const PRACTICE_ID = /^[\w-]{1,80}$/
/** The modes other apps may ask about and load with (header X-RulZ-Mode, the mode routes). */
const API_MODES = ['coding', 're'] as const
type ApiMode = (typeof API_MODES)[number]
const isApiMode = (m: unknown): m is ApiMode => typeof m === 'string' && (API_MODES as readonly string[]).includes(m)
/** A request with X-RulZ-Mode leaves a lease on its model until this long after its end (see leasedUntil). */
const LEASE_MS = 2 * 60_000
/** Paths whose request loads a model that is not loaded with the settings of the X-RulZ-Mode header. */
const MODE_LOAD_PATHS = new Set(['/v1/chat/completions', '/props'])

/** The new routes under /v1/models/{id}/: modes, reload and modes/{mode}/load-config. */
type ModeRoute =
  | { kind: 'modes'; id: string }
  | { kind: 'reload'; id: string }
  | { kind: 'loadConfig'; id: string; mode: string }

function parseModeRoute(method: string, path: string): ModeRoute | null {
  const prefix = '/v1/models/'
  if (!path.startsWith(prefix)) return null
  const rest = path.slice(prefix.length)
  if (method === 'GET' && rest.length > '/modes'.length && rest.endsWith('/modes')) return { kind: 'modes', id: rest.slice(0, -'/modes'.length) }
  if (method === 'POST' && rest.length > '/reload'.length && rest.endsWith('/reload')) return { kind: 'reload', id: rest.slice(0, -'/reload'.length) }
  if (method === 'GET' || method === 'POST') {
    const m = /^(.+)\/modes\/([^/]+)\/load-config$/.exec(rest)
    if (m) return { kind: 'loadConfig', id: m[1], mode: m[2] }
  }
  return null
}

/** What asking for a mode reload came to. 'matches' also covers a model that is not loaded: nothing happens then. */
export type ModeReloadResult = { status: 'not-loaded' } | { status: 'matches' } | { status: 'started' } | { status: 'blocked'; why: string }

/** A response header value that Node accepts: plain ASCII as it is, anything else percent-encoded. */
const headerSafe = (v: string): string => (/^[\x20-\x7e]*$/.test(v) ? v : encodeURIComponent(v))

export interface ApiServerDeps {
  instances: InstanceManager
  getModels: () => ModelEntry[]
  /** LoRA adapter files in the models folder. */
  getAdapters?: () => AdapterEntry[]
  getSettings: () => ApiServerSettings
  /** The model's saved load defaults (what a load without explicit settings uses). */
  getLoadDefaults: (modelId: string) => { config: LoadConfig; custom: boolean }
  setLoadDefaults: (modelId: string, config: LoadConfig) => Promise<void>
  estimate: (model: ModelEntry, config: LoadConfig) => MemoryEstimate | null
  /** For a Basalt model: asks Basalt what these settings need, so that `estimate` knows it. Without it the estimate says what it knows. */
  primeEstimate?: (model: ModelEntry, config: LoadConfig) => Promise<void>
  gpus: () => GpuStat[]
  onStatus: (s: ApiServerStatus) => void
  onRequest: (entry: ApiRequestLog) => void
  /** Clock for leases; tests. */
  now?: () => number
  /**
   * The model gate for loads, reloads and unloads this server starts (src/main/gateIpc.ts, guardServerLoad): the same
   * rule as a load from the window outside any job. `guard` runs one, refused (throws the holder's sentence) while a job
   * holds the gate, and otherwise holding 'load:' until it has settled. `busy` is that sentence now, or null. Requests
   * to a model that is already loaded never ask. Without it (tests of other parts) nothing is gated.
   */
  loadGate?: {
    guard: <T>(run: () => Promise<T>) => Promise<T>
    busy: () => string | null
  }
  /** Whether other apps may use an OpenRouter model now (ticked for other apps, and a key is saved); asked on every request. Without it none may. */
  cloudAllowed?: (modelId: string) => boolean
  /**
   * Per-mode settings and what a reload needs (docs/app-modes-design.md). Without it the mode routes answer 404 and the
   * X-RulZ-Mode header only leaves a lease.
   */
  modes?: {
    /** One model's settings per mode. */
    get: (modelId: string) => ModelModeDefaults
    /** Saves or removes (null) one mode's load settings only; its sampling and prompt stay. */
    setLoad: (modelId: string, mode: AppMode, load: LoadConfig | null | ((current: LoadConfig) => LoadConfig)) => Promise<void>
    /** Tells the window the mode settings changed. */
    changed?: () => void
    /** Why the instance cannot be reloaded right now, or null. `holding`: the gate's holder that asks, for which the gate is no reason. */
    reloadBlock?: (instanceId: string, holding?: string) => string | null
    /** Takes the model gate; the release function, or the sentence saying who holds it. */
    takeGate?: (holder: string) => (() => void) | string
  }
  /**
   * Reads the PDFs and Office files other apps send inside a request (documents.ts). Without it only text documents
   * are read, and a request with another kind is refused.
   */
  documentReader?: PdfReader
  /** RE sessions other apps run through the server (ids as the app sent them). */
  re?: {
    enabled: () => boolean
    record: (id: string, round: RecordedRound) => void
    session: (id: string) => Promise<ApiReSession | null>
    update: (id: string, patch: Partial<ApiReSession>) => Promise<ApiReSession>
    /** `model`: count practice for that model only (a library id, or the text the client sent). */
    overview: (model?: string) => Promise<ReOverview>
    skills?: () => Promise<{ offer: boolean; skills: Skill[] }>
    preparePractice: (taskId: string) => Promise<{ target: string; prompt: string; family: string; tier: string }>
    gradePractice: (taskId: string, target: string, text: string) => Promise<{ answer: string | null; passed: boolean; expected: string }>
    /** Saves the kit folder and returns that kit's practice list (error set when the kit has no tasks). */
    setKit: (kitDir: string) => Promise<RePracticeInfo>
    /** Task sets and batch runs (/v1/re/sets, /v1/re/batches); without it those routes answer 404. */
    batches?: ReBatchApi
  }
}

/**
 * OpenAI- and Anthropic-compatible HTTP server in front of the loaded models. Requests name a
 * model; if it isn't loaded the server loads it with its saved defaults, and models it loaded
 * are unloaded again after sitting idle.
 */
export class ApiServer {
  private server: http.Server | null = null
  /** The last start or stop asked for; the next one waits for it. */
  private turn: Promise<unknown> = Promise.resolve()
  private status: ApiServerStatus = { running: false, host: '127.0.0.1', port: 1234, requestCount: 0, jitInstances: [] }
  private log: ApiRequestLog[] = []
  /** Instances the server loaded itself (and so may unload when idle) → when it last used them. */
  private jit = new Map<string, number>()
  /** Server-loaded instances a reload is about to replace: tracked again when the reload fails and they still run. */
  private replacing = new Set<string>()
  /** Model id → its newest reload, while the instance that reload replaces was server-loaded: what it loads may be unloaded when idle too. */
  private jitReloads = new Map<string, object>()
  /** Changes of load settings go one after another: each is merged into what the one before it saved. */
  private loadSaves: Promise<unknown> = Promise.resolve()
  private idleTimer: NodeJS.Timeout | null = null
  private loading = new Map<string, Promise<LoadedInstance>>()
  /** Loads a model rule started: apart from `loading`, so a request that names the model itself never gets a rule's refusal. */
  private ruleLoading = new Map<string, Promise<LoadedInstance>>()
  /** Model id → requests that will go to it but do not hold it yet (its load, or their documents, are under way). */
  private waiting = new Map<string, number>()
  /** Model id → until when a request with X-RulZ-Mode keeps its model leased. */
  private leases = new Map<string, number>()
  /** Documents already read, by their bytes: a client resends a document on every turn of its conversation. */
  private readonly documents = new DocumentCache()
  /** The orders other programs sent their tools in, so the same tools in another order do not change the prompt's start. */
  private readonly toolOrders = new ToolOrders()

  constructor(private readonly deps: ApiServerDeps) {}

  getStatus(): ApiServerStatus {
    return { ...this.status, jitInstances: [...this.jit].map(([instanceId, lastUsedAt]) => ({ instanceId, lastUsedAt })) }
  }

  getLog(): ApiRequestLog[] {
    return this.log.slice()
  }

  clearLog(): void {
    this.log = []
  }

  /** Starts and stops run one after another: one that overlaps another would miss the server that is still opening. */
  private inTurn<T>(run: () => Promise<T>): Promise<T> {
    const p = this.turn.then(run)
    this.turn = p.catch(() => undefined)
    return p
  }

  start(): Promise<ApiServerStatus> {
    return this.inTurn(() => this.open())
  }

  stop(): Promise<ApiServerStatus> {
    return this.inTurn(() => this.close())
  }

  /** Listens on the address in the settings from now on. A server that is off stays off. */
  restart(): Promise<ApiServerStatus> {
    return this.inTurn(async () => {
      if (!this.server) return this.getStatus()
      await this.close()
      return this.open()
    })
  }

  private async open(): Promise<ApiServerStatus> {
    if (this.server) return this.getStatus()
    const s = this.deps.getSettings()
    const host = s.bind === 'lan' ? '0.0.0.0' : '127.0.0.1'
    const server = http.createServer((req, res) => {
      // Last resort: a request that fails outside the handler's own error handling still gets an answer.
      this.handle(req, res).catch((err: unknown) => {
        console.error('API request failed:', err)
        if (!res.headersSent) res.writeHead(500, { 'Content-Type': 'application/json' }).end(errorBody(String(err), 'server_error'))
        else res.destroy()
      })
    })
    server.keepAliveTimeout = 65_000
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(s.port, host, () => {
        server.off('error', reject)
        resolve()
      })
    }).catch((err: NodeJS.ErrnoException) => {
      const why =
        err.code === 'EADDRINUSE'
          ? `Port ${s.port} is already in use (LM Studio uses 1234 by default). Choose another port.`
          : err.message
      this.status = { ...this.status, running: false, host, port: s.port, error: why }
      this.emit()
      throw new Error(why)
    })
    this.server = server
    server.on('error', (err) => {
      this.status = { ...this.status, running: false, error: err.message }
      this.emit()
    })
    this.status = { running: true, host, port: s.port, startedAt: Date.now(), requestCount: 0, jitInstances: [] }
    this.idleTimer = setInterval(() => void this.unloadIdle(), IDLE_CHECK_MS)
    this.emit()
    return this.getStatus()
  }

  private async close(): Promise<ApiServerStatus> {
    if (this.idleTimer) clearInterval(this.idleTimer)
    this.idleTimer = null
    const server = this.server
    this.server = null
    if (server) {
      server.closeAllConnections?.()
      await new Promise<void>((resolve) => server.close(() => resolve()))
    }
    // Parsed documents are only for requests: nothing asks for them while the server is off.
    this.documents.clear()
    this.status = { ...this.status, running: false, error: undefined, startedAt: undefined }
    this.emit()
    return this.getStatus()
  }

  /** Called when the user ejects a model from the UI so it is no longer tracked as server-loaded. */
  forget(instanceId: string): void {
    // One that is being replaced: what the reload makes of it stays the server's.
    if (!this.replacing.delete(instanceId)) {
      const modelId = this.deps.instances.list().find((i) => i.instanceId === instanceId)?.modelId
      if (modelId) this.jitReloads.delete(modelId)
    }
    if (this.jit.delete(instanceId)) this.emit()
  }

  // ---------- request handling ----------

  private async handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const settings = this.deps.getSettings()
    let url: URL
    try {
      url = new URL(req.url ?? '/', 'http://localhost')
    } catch {
      // A target like "//[" isn't a URL at all.
      res.writeHead(400, { 'Content-Type': 'application/json' }).end(errorBody('Invalid request URL.', 'invalid_request_error'))
      return
    }
    const path = url.pathname.replace(/\/+$/, '') || '/'
    const method = (req.method ?? 'GET').toUpperCase()

    if (settings.cors) {
      res.setHeader('Access-Control-Allow-Origin', '*')
      res.setHeader('Access-Control-Allow-Headers', corsHeaders(req.headers['access-control-request-headers']))
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    }
    if (method === 'OPTIONS') {
      res.writeHead(204).end()
      return
    }

    const entry: ApiRequestLog = { id: randomUUID(), at: Date.now(), method, path, phase: 'running' }
    this.status.requestCount++
    // The first outcome sticks: an upstream error that follows a client disconnect stays a 499.
    const finish = (status: number, error?: string): void => {
      if (entry.phase === 'done') return
      entry.status = status
      entry.durationMs = Date.now() - entry.at
      entry.error = error
      entry.phase = 'done'
      this.record(entry)
    }
    const fail = (status: number, message: string, type?: string, code?: string): void => {
      res.writeHead(status, { 'Content-Type': 'application/json' }).end(errorBody(message, type, code))
      finish(status, message)
    }
    /** What the server changed in the request before sending it on, for the request log. */
    const note = (text: string): void => {
      entry.notes = [...(entry.notes ?? []), text]
    }
    /** The body as a JSON object; on anything else the request has been answered and this gives null. */
    const jsonBody = async (): Promise<Record<string, unknown> | null> => {
      // A body over the limit throws BodyTooLarge, answered with 413 below.
      const text = (await readBody(req)).toString('utf8')
      let parsed: unknown
      try {
        parsed = JSON.parse(text || '{}')
      } catch {
        fail(400, 'The request body is not valid JSON.')
        return null
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        fail(400, 'The request body must be a JSON object.')
        return null
      }
      return parsed as Record<string, unknown>
    }

    if (!authorized(settings.apiKey, req.headers as Record<string, string>)) {
      return fail(401, 'Invalid API key.', 'authentication_error')
    }
    // Reverse-engineering calls copy, run and grade programs and change the kit folder: only other apps may make
    // them, never a web page (browsers send Origin with every cross-site POST, form posts included).
    if (method === 'POST' && path.startsWith('/v1/re/') && fromWebPage(req, false)) {
      return fail(403, 'Reverse-engineering calls cannot come from a web page.', 'permission_error')
    }
    // Without a key anyone on the network could make them. Programs on this PC go on working. (Batch runs and sets have
    // their own, stricter rule below.)
    if (method === 'POST' && path.startsWith('/v1/re/') && !isBatchRoute(path) && settings.bind === 'lan' && !settings.apiKey && !fromThisComputer(req)) {
      return fail(403, 'Reverse-engineering calls from another computer need an API key when the server listens on the network. Set one in the API server settings.', 'permission_error')
    }

    // The mode routes carry system prompts and change load settings: only other apps may call them, never a web page
    // (CORS may be on), and a POST must be JSON, which a plain form cannot send.
    const modeRoute = this.deps.modes ? parseModeRoute(method, path) : null
    // A page that points its own name at this computer (DNS rebinding) sends no Origin with a GET; its Host gives it away.
    if (modeRoute && fromWebPage(req)) return fail(403, 'Mode calls cannot come from a web page.', 'permission_error')
    const skillRoute = method === 'GET' && (path === RE_SKILLS || path.startsWith(`${RE_SKILLS}/`))
    if (skillRoute && fromWebPage(req)) return fail(403, 'Skill calls cannot come from a web page.', 'permission_error')
    if (modeRoute && method === 'POST' && !/^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))) {
      return fail(415, 'Send the request as application/json.', 'invalid_request_error')
    }
    // Task sets and batch runs: they generate programs and make a model work on this PC, so only other apps may call
    // them (no Origin, an own Host), POSTs must be JSON, and on a network bind a POST needs the API key.
    const batchRoute = isBatchRoute(path)
    if (batchRoute) {
      if (fromWebPage(req)) return fail(403, 'Batch calls cannot come from a web page.', 'permission_error')
      if (method === 'POST') {
        if (settings.bind === 'lan' && !settings.apiKey) return fail(403, 'Starting or stopping batch runs and sets needs an API key when the server listens on the network. Set one in the API server settings.', 'permission_error')
        if (!/^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))) return fail(415, 'Send the request as application/json.', 'invalid_request_error')
      }
    }

    // The routes that change load settings, unload models or show RE sessions are for other apps too. Those apps worked
    // under any host name before this check, so the name only counts where it is the only sign of a page: on a GET
    // without a key (a page's POST always has an Origin, and a page does not know the key).
    if (method === 'POST' && (path === MOE_CACHE_PATH || (path.startsWith('/v1/models/') && (path.endsWith(LOAD_CONFIG_SUFFIX) || path.endsWith(UNLOAD_SUFFIX)))) && fromWebPage(req, false)) {
      return fail(403, 'Load settings, unloading and the GPU cache cannot be changed from a web page.', 'permission_error')
    }
    if (method === 'GET' && path.startsWith('/v1/re/') && fromWebPage(req, !settings.apiKey)) {
      return fail(403, 'Reverse-engineering calls cannot come from a web page.', 'permission_error')
    }

    // Watched from the start, so a client that leaves while its model loads is noticed too.
    let clientGone = false
    let onClientGone: (() => void) | null = null
    res.on('close', () => {
      if (res.writableFinished) return
      clientGone = true
      finish(499, 'Client disconnected')
      onClientGone?.()
    })

    let stopWaiting: (() => void) | null = null
    try {
      if (method === 'GET' && (path === '/' || path === '/health')) {
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ status: 'ok', app: 'RulZ LLM Suite' }))
        return finish(200)
      }
      if (method === 'GET' && (path === '/v1/models' || path === '/models' || path === '/api/v0/models')) {
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(this.listModels()))
        return finish(200)
      }
      if (modeRoute) {
        const modes = this.deps.modes!
        const rawMode = modeRoute.kind === 'loadConfig' ? decodeURIComponent(modeRoute.mode) : null
        if (rawMode !== null && !isApiMode(rawMode)) return fail(404, 'Unknown mode: only coding and re are available.', 'not_found_error')
        const model = this.resolveApi(decodeURIComponent(modeRoute.id))
        if (!model || (model.remote && !this.deps.instances.readyFor(model.id))) return fail(404, 'Model not found.', 'not_found_error')
        if (modeRoute.kind === 'modes') {
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(this.modesBody(model)))
          return finish(200)
        }
        if (modeRoute.kind === 'reload') {
          const json = await jsonBody()
          if (!json) return
          if (!isApiMode(json.mode)) return fail(400, 'mode must be "coding" or "re".', 'invalid_request_error')
          if (model.remote) return fail(409, remoteRefusal(model, 'reload it'), 'invalid_request_error')
          if (model.cloud) return fail(409, cloudRefusal(model, 'reload it'), 'invalid_request_error')
          const r = this.requestModeReload(model, json.mode)
          if (r.status === 'blocked') return fail(409, r.why, 'invalid_request_error')
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(this.modesBody(model, r.status === 'started')))
          return finish(200)
        }
        // GET or POST /v1/models/{id}/modes/{mode}/load-config
        const mode = rawMode as ApiMode
        // Changing the settings could reload the model, and the API never loads a rental's model.
        if (model.remote && method === 'POST') return fail(409, remoteRefusal(model, 'change its load settings'), 'invalid_request_error')
        if (model.cloud && method === 'POST') return fail(409, cloudRefusal(model, 'change its load settings'), 'invalid_request_error')
        let preview: LoadConfig | undefined
        let blocked: string | undefined
        if (method === 'POST') {
          const json = await jsonBody()
          if (!json) return
          const base = this.deps.getLoadDefaults(model.id).config
          let write: LoadConfig | null | ((current: LoadConfig) => LoadConfig) = null
          if (json.config === null) {
            // {"config": null} removes the mode's own load settings.
            if (json.dry_run === true) preview = base
          } else {
            const rawConfig = json.adapters !== undefined ? { ...((json.config as object | undefined) ?? {}), adapters: json.adapters } : (json.config ?? {})
            if (rawConfig && typeof rawConfig === 'object' && (rawConfig as { sampling?: unknown }).sampling !== undefined) {
              return fail(400, 'Invalid load setting sampling: the API server sampling belongs to all modes, set it on /load-config', 'invalid_request_error')
            }
            const checked = this.checkLoadPatch(rawConfig, model, modeLoad(base, modes.get(model.id), mode))
            if (!checked.ok) return fail(400, checked.error, 'invalid_request_error')
            // Merged when its turn to be saved comes, so a change saved just before is not undone.
            write = (current) => applyRemoteLoadPatch(current, checked.patch, isBasalt(model))
            if (json.dry_run === true) preview = write(modeLoad(base, modes.get(model.id), mode))
          }
          if (json.dry_run !== true) {
            await modes.setLoad(model.id, mode, write)
            modes.changed?.()
            // A reload is only started when asked for; one that is refused leaves the saved settings in place.
            if (json.reload === true) {
              const r = this.requestModeReload(model, mode)
              if (r.status === 'blocked') blocked = r.why
            }
          }
        }
        const entry = (await this.loadConfigEntry(model, preview, mode)) as Record<string, unknown>
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(blocked ? { ...entry, reload_blocked: blocked } : entry))
        return finish(200)
      }
      if (path.startsWith('/v1/models/') && path.endsWith(LOAD_CONFIG_SUFFIX) && (method === 'GET' || method === 'POST')) {
        const model = this.resolveApi(decodeURIComponent(path.slice('/v1/models/'.length, -LOAD_CONFIG_SUFFIX.length)))
        if (!model || (model.remote && !this.deps.instances.readyFor(model.id))) return fail(404, 'Model not found.', 'not_found_error')
        // Changing the settings would reload the model, and the API never loads a rental's model.
        if (model.remote && method === 'POST') return fail(409, remoteRefusal(model, 'change its load settings'), 'invalid_request_error')
        if (model.cloud && method === 'POST') return fail(409, cloudRefusal(model, 'change its load settings'), 'invalid_request_error')
        let preview: LoadConfig | undefined
        if (method === 'POST') {
          const json = await jsonBody()
          if (!json) return
          // `adapters` may sit beside `config` as well as in it.
          const raw = json.adapters !== undefined ? { ...((json.config as object | undefined) ?? {}), adapters: json.adapters } : (json.config ?? {})
          const current = this.deps.getLoadDefaults(model.id).config
          const checked = this.checkLoadPatch(raw, model, current)
          if (!checked.ok) return fail(400, checked.error, 'invalid_request_error')
          // dry_run only estimates memory for the changed settings, so a form can show it while editing.
          if (json.dry_run === true) preview = applyRemoteLoadPatch(current, checked.patch, isBasalt(model))
          else {
            // The reload would change the model under a job: refused before anything is saved.
            const busy = json.reload !== false && this.isLoaded(model.id) ? (this.deps.loadGate?.busy() ?? null) : null
            if (busy) return fail(503, `${busy} The load settings were not changed; try again when it has finished.`, 'server_error')
            // Merged when its turn to be saved comes, so a change another client saves right now is not undone.
            const saved = this.loadSaves.then(() => this.deps.setLoadDefaults(model.id, applyRemoteLoadPatch(this.deps.getLoadDefaults(model.id).config, checked.patch, isBasalt(model))))
            this.loadSaves = saved.catch(() => undefined)
            await saved
            if (json.reload !== false) this.reload(model.id)
          }
        }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(await this.loadConfigEntry(model, preview)))
        return finish(200)
      }
      if (path === MOE_CACHE_PATH && (method === 'GET' || method === 'POST')) {
        let action: 'release' | 'restore' | null = null
        let asked: unknown = url.searchParams.get('model') ?? undefined
        if (method === 'POST') {
          const json = await jsonBody()
          if (!json) return
          if (json.action !== 'release' && json.action !== 'restore') return fail(400, 'action must be "release" or "restore".', 'invalid_request_error')
          if (json.model !== undefined && (typeof json.model !== 'string' || !json.model.trim())) return fail(400, 'model must be a model id.', 'invalid_request_error')
          action = json.action
          asked = json.model
        }
        let only: ModelEntry | undefined
        if (typeof asked === 'string' && asked.trim()) {
          only = this.resolveApi(asked.trim())
          if (!only) return fail(404, 'Model not found.', 'not_found_error')
          if (only.remote) return fail(409, remoteRefusal(only, 'change its GPU cache'), 'invalid_request_error')
          if (only.cloud) return fail(409, cloudRefusal(only, 'change its GPU cache'), 'invalid_request_error')
        }
        const targets = this.deps.instances.list().filter((i) => isLocalInstance(i) && i.status === 'ready' && i.moeCache && (!only || i.modelId === only.id))
        if (only && !targets.length) {
          return fail(409, `${only.name} has no GPU cache loaded: it is not loaded, or the model has no experts, or the llama.cpp build or the settings do not give it one.`, 'invalid_request_error')
        }
        const row = (i: LoadedInstance, extra: object = {}): object => {
          const m = this.deps.getModels().find((x) => x.id === i.modelId)
          return { id: m ? publicModelId(m, this.deps.getModels()) : i.modelId, state: i.moeCache!.state, configured_mib: i.moeCache!.configuredMiB, reclaimed_mib: i.moeCache!.reclaimedMiB, ...extra }
        }
        if (method === 'GET') {
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ object: 'moe_cache', models: targets.map((i) => row(i)) }))
          return finish(200)
        }
        let results: PromiseSettledResult<MoeCacheResult>[] = []
        try {
          // Through the model gate, like an unload: refused (the holder's sentence) while a job holds it. One failing model
          // does not hide the others' results.
          const run = () => Promise.allSettled(targets.map((i) => this.deps.instances.setMoeCache(i.instanceId, action!)))
          results = targets.length ? (this.deps.loadGate ? await this.deps.loadGate.guard(run) : await run()) : []
        } catch (err) {
          return fail(503, (err as Error).message, 'server_error')
        }
        const models = targets.map((i, n) => {
          const r = results[n]
          const now = this.deps.instances.get(i.instanceId) ?? i
          if (r.status === 'rejected') return row(now, { ok: false, error: (r.reason as Error).message })
          return row({ ...now, moeCache: r.value.moeCache }, { ok: r.value.ok, ...(r.value.ok ? {} : { error: r.value.error }) })
        })
        const all = models.every((m) => (m as { ok: boolean }).ok)
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ object: 'moe_cache', ok: all, models }))
        return finish(200)
      }
      if (method === 'POST' && path.startsWith('/v1/models/') && path.endsWith(UNLOAD_SUFFIX)) {
        const model = this.resolveApi(decodeURIComponent(path.slice('/v1/models/'.length, -UNLOAD_SUFFIX.length)))
        if (!model) return fail(404, 'Model not found.', 'not_found_error')
        if (model.remote) return fail(409, remoteRefusal(model, 'unload it'), 'invalid_request_error')
        if (model.cloud) return fail(409, cloudRefusal(model, 'unload it'), 'invalid_request_error')
        let unloaded: number
        try {
          unloaded = await this.unloadModel(model.id)
        } catch (err) {
          // A job holds the model gate (its sentence).
          return fail(503, (err as Error).message, 'server_error')
        }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ ...(this.modelEntry(model) as object), unloaded }))
        return finish(200)
      }
      if (skillRoute) {
        if (!this.deps.re?.skills) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        let name: string | undefined
        if (path !== RE_SKILLS) {
          try {
            name = decodeURIComponent(path.slice(RE_SKILLS.length + 1))
          } catch {
            return fail(400, 'Invalid skill name.', 'invalid_request_error')
          }
          if (!SKILL_NAME.test(name)) return fail(400, 'Invalid skill name.', 'invalid_request_error')
        }
        const { offer, skills } = await this.deps.re.skills()
        if (name === undefined) {
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ offer, skills: skills.map(({ name, description, source }) => ({ name, description, source })) }))
        } else {
          const skill = skills.find((s) => s.name === name)
          if (!skill) return fail(404, unknownSkillText(name, skills.map((s) => s.name)), 'not_found_error')
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ name: skill.name, description: skill.description, body: skill.body }))
        }
        return finish(200)
      }
      if (batchRoute) {
        const api = this.deps.re?.batches
        if (!api) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        const rest = path.startsWith(`${RE_SETS}/`) ? path.slice(RE_SETS.length + 1) : path.startsWith(`${RE_BATCHES}/`) ? path.slice(RE_BATCHES.length + 1) : ''
        const parts = rest ? rest.split('/').map((p) => decodeURIComponent(p)) : []
        const isSets = path === RE_SETS || path.startsWith(`${RE_SETS}/`)
        let out: unknown
        try {
          if (isSets && method === 'GET' && !parts.length) out = await api.listSets()
          else if (isSets && method === 'POST' && !parts.length) {
            const body = await jsonBody()
            if (!body) return
            out = await api.startSet(body)
          } else if (isSets && method === 'GET' && parts.length === 1) out = await api.getSet(parts[0])
          else if (!isSets && method === 'GET' && !parts.length) out = await api.listBatches()
          else if (!isSets && method === 'POST' && !parts.length) {
            const body = await jsonBody()
            if (!body) return
            // A starting run waits for its model to load, maybe minutes: a caller that gives up must not leave a run behind.
            const gone = new AbortController()
            res.on('close', () => {
              if (!res.writableFinished) gone.abort()
            })
            out = await api.startBatch(body, gone.signal)
          } else if (!isSets && method === 'GET' && parts.length === 1) out = await api.getBatch(parts[0])
          else if (!isSets && method === 'POST' && parts.length === 2 && parts[1] === 'stop') {
            const body = await jsonBody()
            if (!body) return
            out = await api.stopBatch(parts[0], body)
          } else return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        } catch (e) {
          if (e instanceof BatchApiError) return fail(e.status, e.message, e.status === 404 ? 'not_found_error' : 'invalid_request_error')
          throw e
        }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(out))
        return finish(200)
      }
      if (path === RE_OVERVIEW && method === 'GET') {
        if (!this.deps.re) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        // ?model={id}: the practice counts are that model's only (see buildOverview).
        const model = url.searchParams.get('model')?.trim().slice(0, 1024)
        // Read before the headers go out, so a failure can still be answered as one.
        const overview = await this.deps.re.overview(model || undefined)
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(overview))
        return finish(200)
      }
      if (path === RE_KIT && method === 'POST') {
        const re = this.deps.re
        if (!re) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        // Web pages are refused above; a JSON content type also can't be sent from a plain form.
        if (!/^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))) {
          return fail(415, 'Send the kit folder as application/json.', 'invalid_request_error')
        }
        const json = await jsonBody()
        if (!json) return
        const kitDir = await parseKitDir(json)
        if (typeof kitDir !== 'string') return fail(400, kitDir.error, 'invalid_request_error')
        const out = await re.setKit(kitDir)
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(out))
        return finish(200)
      }
      if (path.startsWith(RE_PRACTICE_PREFIX) && method === 'POST') {
        const re = this.deps.re
        if (!re) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        const [rawId, action, ...rest] = path.slice(RE_PRACTICE_PREFIX.length).split('/')
        const taskId = decodeURIComponent(rawId ?? '')
        if (rest.length || (action !== 'prepare' && action !== 'grade')) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        if (!PRACTICE_ID.test(taskId)) return fail(400, 'Practice task ids are 1-80 letters, digits, _ or -.', 'invalid_request_error')
        const json = await jsonBody()
        if (!json) return
        let out: unknown
        try {
          if (action === 'prepare') out = await re.preparePractice(taskId)
          else {
            if (typeof json.target !== 'string' || typeof json.text !== 'string') return fail(400, 'target and text must be strings.', 'invalid_request_error')
            out = await re.gradePractice(taskId, json.target, json.text.slice(-20000))
          }
        } catch (e) {
          return fail(400, e instanceof Error ? e.message : String(e), 'invalid_request_error')
        }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(out))
        return finish(200)
      }
      if (path.startsWith(RE_SESSIONS_PREFIX) && (method === 'GET' || method === 'POST')) {
        const re = this.deps.re
        if (!re) return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
        const id = decodeURIComponent(path.slice(RE_SESSIONS_PREFIX.length))
        if (!API_RE_ID.test(id)) return fail(400, 'Session ids are 1-56 letters, digits, _ or -.', 'invalid_request_error')
        let session: ApiReSession | null
        if (method === 'POST') {
          const json = await jsonBody()
          if (!json) return
          const patch = parseReSessionPatch(json)
          if (typeof patch === 'string') return fail(400, patch, 'invalid_request_error')
          session = re.enabled() || patch.outcome ? await re.update(id, patch) : await re.session(id)
        } else {
          session = await re.session(id)
          if (!session) return fail(404, 'No such RE session.', 'not_found_error')
        }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ id, object: 're.session', recording: re.enabled(), ...session }))
        return finish(200)
      }
      if (method === 'GET' && path.startsWith('/v1/models/')) {
        const model = this.resolveApi(decodeURIComponent(path.slice('/v1/models/'.length)))
        if (!model || (model.remote && !this.deps.instances.readyFor(model.id))) return fail(404, 'Model not found.', 'not_found_error')
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(this.modelEntry(model)))
        return finish(200)
      }

      let body: Buffer | null = null
      // The body parsed once; written back to `body` only if something in it was changed.
      let json: Record<string, unknown> | null = null
      let rewritten = false
      let requestedModel: string | undefined
      let stream = false
      if (method === 'POST' && PROXY_POST.has(path)) {
        body = await readBody(req)
        let parsed: unknown
        try {
          parsed = JSON.parse(body.toString('utf8'))
        } catch {
          return fail(400, 'The request body is not valid JSON.')
        }
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return fail(400, 'The request body must be a JSON object.')
        json = parsed as Record<string, unknown>
        if (typeof json.model === 'string') requestedModel = json.model
        stream = json.stream === true
        if (path.startsWith('/v1/messages')) {
          const hoisted = hoistSystemMessages(json)
          if (hoisted) {
            json = hoisted
            rewritten = true
          }
        }
      } else if (method === 'GET' && PROXY_GET.has(path)) {
        requestedModel = url.searchParams.get('model') ?? undefined
      } else {
        return fail(404, `Unknown endpoint: ${method} ${path}`, 'not_found_error')
      }

      // One entry per model: a rental's model may be ready on several rentals.
      // (An OpenRouter instance is never in this list: the fallback and the single loaded model must not pick a paid model.)
      const ready = [...new Set(this.deps.instances.list().filter((i) => i.status === 'ready' && !i.cloud).map((i) => i.modelId))]
      // A rental's model counts as a model only while it is loaded there, so it can't take over a fuzzy name match.
      const picked = pickModel(this.visibleModels(), requestedModel, ready, settings, this.deps.getModels())
      // Whoever names an OpenRouter model that is not available gets no other model in its place, whatever the fallback.
      if (requestedModel && isCloudModelId(requestedModel.trim()) && (!picked || picked.fallback)) {
        return fail(403, `${requestedModel.trim().slice(0, 200)} is not available to other apps. In RulZ LLM Suite, add it on the OpenRouter page, tick "Allow other apps" and save a key.`, 'permission_error', 'cloud_not_allowed')
      }
      if (!picked) {
        const asked = requestedModel ? this.resolveApi(requestedModel) : undefined
        if (asked?.remote) return fail(409, remoteRefusal(asked, 'load it'), 'invalid_request_error')
        const hint = requestedModel
          ? settings.unknownModelFallback
            ? `Model "${requestedModel}" was not found, and there is no single loaded model or default model to use instead.`
            : `Model "${requestedModel}" was not found.`
          : 'No "model" given and no model is loaded.'
        return fail(404, `${hint} GET /v1/models lists the available ids.`, 'not_found_error')
      }
      const model = picked.model
      entry.model = publicModelId(model, this.deps.getModels())
      if (picked.fallback || picked.rule) entry.requestedModel = requestedModel
      if (picked.rule) note(`Model rule: ${picked.rule.pattern}`)
      entry.stream = stream

      // X-RulZ-Mode: a model that is not loaded is loaded with that mode's settings; a loaded one is used as it is.
      const modeHeader = headerValue(req, 'x-rulz-mode')
      const requestMode = isApiMode(modeHeader) ? modeHeader : undefined
      // Sent more than once, the values arrive as one list: a single deny in it counts.
      const denyRental = (headerValue(req, 'x-rulz-rental') ?? '').toLowerCase().split(',').some((v) => v.trim() === 'deny')

      if (model.cloud) {
        // OpenRouter is paid and the text leaves this computer: only a request that no web page could have made, and
        // (when the server listens on the network) only with the API key set. Asked again on every request.
        if (!this.deps.cloudAllowed?.(model.id)) return fail(404, 'Model not found.', 'not_found_error')
        if (fromWebPage(req)) return fail(403, 'OpenRouter models cannot be used from a web page.', 'permission_error')
        if (settings.bind === 'lan' && !settings.apiKey) return fail(403, 'OpenRouter models need an API key when the server listens on the network. Set one in the API server settings.', 'permission_error')
        if (method === 'POST' && !/^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))) return fail(415, 'Send the request as application/json.', 'invalid_request_error')
        if (!CLOUD_PATHS.has(`${method} ${path}`)) return fail(400, `${model.name} is an OpenRouter model: only chat completions, /props, /tokenize and /apply-template work with it.`, 'invalid_request_error')
        if (denyRental) return fail(409, `${model.name} is an OpenRouter model, and this request says it must not use a rental or another computer.`, 'invalid_request_error')
      }

      // Said before the model is loaded for it. Basalt's own answer to these is only "not found".
      const missing = isBasalt(model) ? basaltMissing(method, path) : null
      if (missing) return fail(404, missing, 'not_found_error')

      // The model server opens the web addresses of pictures itself, from this PC: a web page or another computer must not
      // reach this PC or the local network through it. (Basalt opens none; see basaltOutsideSource.)
      if (json && !model.cloud && !isBasalt(model) && (fromWebPage(req, false) || !fromThisComputer(req))) {
        const refused = await localMediaRefusal(json)
        if (refused) return fail(403, refused, 'permission_error')
        if (clientGone) return
      }

      stopWaiting = this.waitFor(model.id)
      let inst = this.deps.instances.readyFor(model.id)
      if (!inst && model.remote) return fail(409, remoteRefusal(model, 'load it'), 'invalid_request_error')
      // Reading or counting never loads a model through a rule, and is not answered with another model's numbers.
      if (!inst && picked.rule && (method === 'GET' || NO_PROMPT_POST.has(path))) {
        return fail(409, `The model rule "${picked.rule.pattern}" sends this name to ${model.name}, which is not loaded, and ${path} does not load a model through a rule. Load it in RulZ LLM Suite or send it a chat request first.`, 'invalid_request_error', 'model_not_loaded')
      }
      if (!inst) {
        entry.phase = 'loading'
        this.record(entry)
        try {
          inst = await this.ensureLoaded(model.id, requestMode && MODE_LOAD_PATHS.has(path) && !model.cloud ? requestMode : picked.rule?.mode, !!model.cloud, !!picked.rule)
        } catch (err) {
          if (clientGone) return
          if (err instanceof LoadNeedsUnloadError) {
            const all = this.deps.getModels()
            const ids = err.plan.unload.map((u) => {
              const m = all.find((x) => x.id === u.modelId)
              return m ? publicModelId(m, all) : u.modelName
            })
            return fail(
              409,
              `${err.plan.message} The API server does not unload models by itself: unload ${ids.length > 1 ? 'them' : 'it'} first (POST /v1/models/{id}/unload with ${ids.map((id) => `"${id}"`).join(', ')}), or turn on "Let the API server unload idle models to make room" in RulZ LLM Suite (Developer page, API server).`,
              'invalid_request_error',
              'model_wont_fit'
            )
          }
          return fail(503, model.cloud ? (err as Error).message : `Could not load ${model.name}: ${(err as Error).message}`, 'server_error')
        }
        // Nobody is waiting for the answer any more; don't make the model generate it.
        if (clientGone) return
        entry.phase = 'running'
      }
      if (clientGone) return
      // Checked on the instance that answers, right before the request goes to it: the one a load just made, or one that
      // replaced the one found above, can be a rental's too (the fallback for unknown names may pick a rental's model).
      const answering = inst.instanceId
      inst = this.deps.instances.list().find((i) => i.instanceId === answering) ?? inst
      if (denyRental && inst.host) {
        return fail(409, `${model.name} runs on the rental ${inst.host.label}, and this request says it must not use a rental.`, 'invalid_request_error')
      }

      // Documents become text and pictures here, once it is known whether the model that answers reads images. An
      // OpenRouter model gets the request as it was sent.
      if (json && !model.cloud && DOCUMENT_PATHS.has(path) && hasDocuments(path, json)) {
        const stop = new AbortController()
        onClientGone = () => stop.abort()
        try {
          const read = await expandDocuments(path, json, { reader: this.deps.documentReader, vision: !!inst.hasVision, signal: stop.signal, cache: this.documents })
          if (clientGone) return
          if (read) {
            json = read.json
            rewritten = true
            note(documentNote(read.stats))
          }
        } catch (err) {
          if (clientGone) return
          if (err instanceof DocumentProblem) return fail(400, err.message, 'invalid_request_error')
          throw err
        } finally {
          onClientGone = null
        }
      }
      // Small fixes that keep the model server's saved prompt usable and a reply from ending without an answer.
      if (json && !model.cloud && method === 'POST') {
        const fixed = fixRequest(path, json, {
          toolOrders: this.toolOrders,
          answerRoom: settings.answerRoom !== false,
          thinkingOff: inst.config.thinking === 'off',
          serverBudget: inst.config.thinkingBudget,
          effort: inst.effort,
          ...(inst.remoteEngine ? { engine: inst.remoteEngine } : isBasalt(inst) ? { engine: 'basalt' } : {})
        })
        if (fixed) {
          json = fixed.json
          rewritten = true
          for (const line of fixed.notes) note(line)
        }
      }
      if (json && inst.config.sampling.override && SAMPLING_PATHS.has(path)) {
        json = overrideSampling(json, inst.config.sampling)
        rewritten = true
      }
      // NInfer refuses sampling values outside its ranges and samplers it does not have; NinferApi fits the request
      // anyway, this only puts what it changes into the request log.
      if (json && inst.remoteEngine === 'ninfer' && method === 'POST') {
        const fitted = fitNinferRequest(path, json)
        if (fitted) {
          json = fitted.json
          rewritten = true
          for (const line of fitted.notes) note(line)
        }
      }
      if (json && path === '/v1/chat/completions' && !model.cloud) {
        const fixed = withThinkingOffEffort(json)
        if (fixed) {
          json = fixed
          rewritten = true
        }
      }
      // Basalt has other names for some of llama-server's fields and refuses values llama-server takes. Last, so that it
      // sees what the steps above wrote. This request goes to the port itself, not through InstanceManager.fetch, which
      // fits the app's own requests.
      if (json && isBasalt(inst)) {
        const stop = new AbortController()
        onClientGone = () => stop.abort()
        const ctx = basaltContext(this.deps.instances.baseUrl(inst), { signal: stop.signal, defaults: basaltDefaults(inst.config) })
        const fitted = await fitBasaltRequest(path, json, ctx)
        onClientGone = null
        if (clientGone) return
        if (fitted) {
          json = fitted.body
          for (const line of fitted.notes) note(line)
        }
        const outside = basaltOutsideSource(json, inst.config.extraArgs)
        if (outside) return fail(400, outside, 'invalid_request_error')
        // Written anew also when nothing changed: Basalt refuses a whole number written as 512.0, which this makes 512.
        rewritten = true
      }
      if (json && rewritten) body = Buffer.from(JSON.stringify(json), 'utf8')

      // An RE session another app runs: record the request and its reply, like an in-app round.
      let capture: ((reply: RecordedRound['response']) => void) | undefined
      const reId = req.headers[RE_SESSION_HEADER]
      const re = this.deps.re
      if (re && json && path === '/v1/chat/completions' && typeof reId === 'string' && API_RE_ID.test(reId) && re.enabled()) {
        const requestJson = json
        const at = Date.now()
        const model = entry.model
        capture = (response) =>
          re.record(reId, {
            requestId: entry.id,
            at,
            model,
            messages: Array.isArray(requestJson.messages) ? (requestJson.messages as RecordedRound['messages']) : [],
            tools: Array.isArray(requestJson.tools) ? requestJson.tools : [],
            trimmed: false,
            response
          })
      }

      // Held for the whole request, however long the stream runs, so idle-unload can't stop the model under it.
      const release = this.deps.instances.acquire(inst.instanceId, 'api', 'api request')
      stopWaiting()
      if (this.jit.has(inst.instanceId)) this.jit.set(inst.instanceId, Date.now())
      // Another app's task is between two requests most of the time: the lease keeps its model from being reloaded then.
      if (requestMode && !inst.cloud) this.lease(inst.modelId)
      this.emit()
      try {
        if (inst.cloud) await this.proxyCloud(res, inst, method, path, body, entry, finish, (abort) => (onClientGone = abort), capture, entry.model ?? inst.modelName)
        else if (inst.remoteEngine === 'ninfer' && answeredForNinfer(method, path)) {
          const ctrl = new AbortController()
          onClientGone = () => ctrl.abort()
          const answer = await this.deps.instances.fetch(inst, path, { method, body: body ? body.toString('utf8') : undefined, signal: ctrl.signal }, 'api')
          const text = await answer.text()
          if (clientGone) return
          res.writeHead(answer.status, { 'Content-Type': 'application/json', 'x-rulz-model': headerSafe(entry.model ?? inst.modelName), ...(inst.host ? { 'x-rulz-rental': '1' } : {}) }).end(text)
          finish(answer.status, answer.status >= 400 ? errorMessageFrom(text) : undefined)
        } else {
          // Fast resume: the server may save this text, so that it came from another app is on disk before it is sent.
          const ended = method === 'POST' && !NO_PROMPT_POST.has(path) ? await this.deps.instances.trackPrompt?.(inst.instanceId, 'api') : undefined
          try {
            // A client that left meanwhile: nothing is sent to the model.
            const target = path + url.search
            if (!clientGone) await this.proxy(req, res, inst, isBasalt(inst) ? basaltPath(target) : target, body, entry, finish, (abort) => (onClientGone = abort), capture, entry.model ?? inst.modelName)
          } finally {
            // The Messages API counts only the tokens that were not cached, so the size of the prompt is not known there.
            const known = path !== '/v1/messages' && entry.promptTokens !== undefined
            ended?.(known ? entry.promptTokens! + (entry.completionTokens ?? 0) : undefined)
          }
        }
      } finally {
        release()
        if (requestMode && !inst.cloud) this.lease(inst.modelId)
        this.touch(inst.instanceId)
      }
    } catch (err) {
      if (res.headersSent) {
        finish(res.statusCode, (err as Error).message)
        // The answer cannot be completed: closed, so the client does not wait for the rest of it.
        if (!res.writableEnded) res.destroy()
      } else if (err instanceof BodyTooLarge) {
        // No "Connection: close": closing while the client still sends resets the connection and
        // the client never reads the 413. readBody discards the rest of the body instead.
        fail(413, err.message, 'invalid_request_error')
      } else if (err instanceof URIError) fail(400, 'The request path has a malformed %-escape.', 'invalid_request_error')
      else fail(500, (err as Error).message, 'server_error')
    } finally {
      stopWaiting?.()
    }
  }

  /**
   * Answers a request for an OpenRouter model: the gateway is called in process (no port), and its Response is passed on
   * the way proxy() passes on a llama-server's, with the same usage log and RE capture. A client that leaves aborts the request.
   */
  private async proxyCloud(
    res: ServerResponse,
    inst: LoadedInstance,
    method: string,
    path: string,
    body: Buffer | null,
    entry: ApiRequestLog,
    finish: (status: number, error?: string) => void,
    onClientGone: (abort: () => void) => void,
    capture?: (reply: RecordedRound['response']) => void,
    publicId?: string
  ): Promise<void> {
    const ctrl = new AbortController()
    onClientGone(() => ctrl.abort())
    let upstream: Response
    try {
      upstream = await this.deps.instances.fetch(inst, path, { method, body: body ? body.toString('utf8') : undefined, signal: ctrl.signal }, 'api')
    } catch (err) {
      // Aborted: the client left, and its 499 is already logged.
      if (ctrl.signal.aborted) return
      const message = err instanceof Error ? err.message : String(err)
      if (!res.headersSent) res.writeHead(502, { 'Content-Type': 'application/json', 'x-rulz-cloud': '1' }).end(errorBody(message, 'server_error'))
      finish(502, message)
      return
    }
    const out: Record<string, string> = { 'x-rulz-cloud': '1' }
    for (const h of ['content-type', 'retry-after']) {
      const v = upstream.headers.get(h)
      if (v) out[h] = v
    }
    if (publicId) out['x-rulz-model'] = headerSafe(publicId)
    res.writeHead(upstream.status, out)
    const sse = /text\/event-stream/i.test(out['content-type'] ?? '')
    const usage = new UsageReader(sse)
    const reply = capture && upstream.status === 200 ? new ChatReplyCapture(sse) : null
    try {
      const reader = upstream.body?.getReader()
      for (;;) {
        const part = reader ? await reader.read() : { done: true as const, value: undefined }
        if (part.done) break
        const chunk = Buffer.from(part.value)
        // A client reading slower than the model writes would otherwise have the whole reply buffered here.
        if (!res.write(chunk) && !res.destroyed) {
          await new Promise<void>((resolve) => {
            const go = (): void => {
              res.off('drain', go)
              res.off('close', go)
              resolve()
            }
            res.on('drain', go)
            res.on('close', go)
          })
        }
        usage.push(chunk)
        reply?.push(chunk)
      }
    } catch (err) {
      if (ctrl.signal.aborted) return
      res.destroy()
      finish(502, err instanceof Error ? err.message : String(err))
      return
    }
    res.end()
    const r = reply?.result()
    if (r && capture) {
      try {
        capture(r)
      } catch (err) {
        console.error('Could not record an RE round:', err)
      }
    }
    Object.assign(entry, usage.end())
    finish(upstream.status, upstream.status >= 400 ? errorMessageFrom(usage.text()) : undefined)
  }

  private proxy(
    req: IncomingMessage,
    res: ServerResponse,
    inst: LoadedInstance,
    pathWithQuery: string,
    body: Buffer | null,
    entry: ApiRequestLog,
    finish: (status: number, error?: string) => void,
    /** Registers what to do if the client disconnects mid-request. */
    onClientGone: (abort: () => void) => void,
    /** Receives the reply of a successful chat completion (RE recording). */
    capture?: (reply: RecordedRound['response']) => void,
    /** The public id of the model that answers, sent back as X-RulZ-Model. */
    publicId?: string
  ): Promise<void> {
    return new Promise((resolve) => {
      const headers: Record<string, string> = { host: `127.0.0.1:${inst.port}` }
      for (const h of ['content-type', 'accept', 'anthropic-version', 'anthropic-beta']) {
        const v = req.headers[h]
        if (typeof v === 'string') headers[h] = v
      }
      if (body) headers['content-length'] = String(body.length)
      const upstream = http.request(
        { host: '127.0.0.1', port: inst.port, method: req.method, path: pathWithQuery, headers },
        (ures) => {
          const out: Record<string, string | string[]> = {}
          for (const [k, v] of Object.entries(ures.headers)) {
            if (v !== undefined && !['connection', 'keep-alive', 'transfer-encoding', 'access-control-allow-origin'].includes(k)) out[k] = v
          }
          // Which model answered, and whether that is a rented computer (the caller may not want its text to go there).
          if (publicId) out['x-rulz-model'] = headerSafe(publicId)
          if (inst.host) out['x-rulz-rental'] = '1'
          const upstreamId = requestIdOf(ures.headers['x-request-id'])
          if (upstreamId) entry.upstreamRequestId = upstreamId
          res.writeHead(ures.statusCode ?? 502, out)
          // What the model server sent decides how usage is read: an error to a streamed request is plain JSON.
          const sse = /text\/event-stream/i.test(String(ures.headers['content-type'] ?? ''))
          const usage = new UsageReader(sse)
          const reply = capture && ures.statusCode === 200 ? new ChatReplyCapture(sse) : null
          ures.on('data', (chunk: Buffer) => {
            // A client reading slower than the model writes (a big embeddings reply, say) would
            // otherwise have the whole reply buffered here.
            if (!res.write(chunk)) {
              ures.pause()
              res.once('drain', () => ures.resume())
            }
            usage.push(chunk)
            reply?.push(chunk)
          })
          ures.on('end', () => {
            res.end()
            const r = reply?.result()
            if (r && capture) {
              try {
                capture(r)
              } catch (err) {
                console.error('Could not record an RE round:', err)
              }
            }
            Object.assign(entry, usage.end())
            finish(ures.statusCode ?? 502, ures.statusCode && ures.statusCode >= 400 ? errorMessageFrom(usage.text()) : undefined)
            resolve()
          })
          ures.on('error', (err) => {
            res.destroy()
            finish(502, err.message)
            resolve()
          })
        }
      )
      upstream.on('error', (err) => {
        // A rental's tunnel can drop while the model stays loaded there; say so, so the client knows to try again.
        const message = inst.host
          ? `The connection to the rental ${inst.host.label} was lost (${err.message}). The model is still loaded there; try again in a moment.`
          : `Model server error: ${err.message}`
        if (!res.headersSent) res.writeHead(502, { 'Content-Type': 'application/json' }).end(errorBody(message, 'server_error'))
        else res.destroy()
        finish(502, inst.host ? message : err.message)
        resolve()
      })
      // A client that disconnects mid-stream stops generation on the model server too.
      onClientGone(() => {
        upstream.destroy()
        resolve()
      })
      if (body) upstream.end(body)
      else upstream.end()
    })
  }

  // ---------- models ----------

  /**
   * The model's instance for a request. One that is already loaded or loading (by the UI, say) is
   * used as it is, whatever its settings, and stays the user's: only a load started here is
   * unloaded again when idle. `byRule`: a model rule chose the model, so nothing in use or reserved is unloaded for it.
   */
  private ensureLoaded(modelId: string, mode?: AppMode, cloud = false, byRule = false): Promise<LoadedInstance> {
    const loads = byRule ? this.ruleLoading : this.loading
    let p = this.loading.get(modelId) ?? loads.get(modelId)
    if (!p) {
      // A load from here goes through the model gate (an OpenRouter model loads nothing on this PC). A model that would
      // only fit after unloading idle models is refused (409 model_wont_fit), unless the settings let the server unload them.
      const autoUnload = this.deps.getSettings().autoUnloadIdle ? 'auto' : 'ask'
      const ensure = () => this.deps.instances.ensure(modelId, mode, { autoUnload, ...(byRule ? { refuseUnloadHeld: (i: LoadedInstance) => this.isHeld(i.modelId) } : {}) })
      p = (cloud || !this.deps.loadGate ? ensure() : this.deps.loadGate.guard(ensure))
        .then(({ instance, started }) => {
          // An OpenRouter model has nothing to unload when idle, so it is never tracked as server-loaded.
          if (started && !instance.cloud) {
            this.jit.set(instance.instanceId, Date.now())
            this.emit()
          }
          return instance
        })
        .finally(() => loads.delete(modelId))
      loads.set(modelId, p)
    }
    return p
  }

  /** Counts a request that will go to a model until the returned function is called (more than once is harmless). */
  private waitFor(modelId: string): () => void {
    this.waiting.set(modelId, (this.waiting.get(modelId) ?? 0) + 1)
    let done = false
    return () => {
      if (done) return
      done = true
      const left = this.waiting.get(modelId)! - 1
      if (left) this.waiting.set(modelId, left)
      else this.waiting.delete(modelId)
    }
  }

  /** Whether a model must stay loaded although no request is running on it: one is about to, or it is leased. */
  private isHeld(modelId: string): boolean {
    return this.waiting.has(modelId) || this.leasedUntil(modelId) !== null
  }

  /** Restarts a loaded model so new load defaults take effect; does nothing if it isn't loaded. */
  private reload(modelId: string): void {
    const prev = this.deps.instances.list().find((i) => i.modelId === modelId && i.status !== 'stopping')
    // A rental's model is never reloaded from here.
    if (!prev || prev.host || prev.cloud) return
    const turn = this.beginReload(modelId, prev.instanceId)
    // Through the model gate: a job that took it after the request was answered keeps its model (the reload is dropped).
    const load = () => this.deps.instances.load(modelId, null)
    this.followReload(modelId, prev.instanceId, turn, this.deps.loadGate ? this.deps.loadGate.guard(load) : load())
  }

  /**
   * Keeps auto-unloading a model only if the server loaded it in the first place. During a reload the old instance is no
   * longer tracked and the new one not yet, so a second reload looks at `jitReloads`. Gives the reload's own mark.
   */
  private beginReload(modelId: string, instanceId: string): object {
    const turn = {}
    if (this.jit.delete(instanceId) || this.jitReloads.has(modelId)) {
      this.replacing.add(instanceId)
      this.jitReloads.set(modelId, turn)
    }
    return turn
  }

  /** Waits for a reload's load. One that a newer reload of the model has replaced leaves the newer one's entries alone. */
  private followReload(modelId: string, instanceId: string, turn: object, load: Promise<LoadedInstance>, done?: () => void): void {
    const p = load
      .then((inst) => {
        if (this.jitReloads.get(modelId) === turn) {
          this.jit.delete(instanceId)
          this.jit.set(inst.instanceId, this.deps.now?.() ?? Date.now())
        }
        this.emit()
        return inst
      })
      .finally(() => {
        done?.()
        this.endReload(modelId, instanceId, turn)
        if (this.loading.get(modelId) === p) this.loading.delete(modelId)
      })
    p.catch(() => undefined)
    this.loading.set(modelId, p)
  }

  private endReload(modelId: string, instanceId: string, turn: object): void {
    if (this.jitReloads.get(modelId) === turn) this.jitReloads.delete(modelId)
    this.afterReload(instanceId)
  }

  /** After a reload, done or refused: an instance the server loaded that still runs stays one it may unload when idle. */
  private afterReload(instanceId: string): void {
    if (!this.replacing.delete(instanceId) || this.jit.has(instanceId)) return
    if (!this.deps.instances.list().some((i) => i.instanceId === instanceId && i.status !== 'stopping')) return
    this.jit.set(instanceId, this.deps.now?.() ?? Date.now())
    this.emit()
  }

  /** Leaves (or extends) the lease of a model: until LEASE_MS after now. */
  private lease(modelId: string): void {
    this.leases.set(modelId, (this.deps.now?.() ?? Date.now()) + LEASE_MS)
  }

  /** Until when a model is leased by a request that named a mode (see LEASE_MS); null when it is not. */
  leasedUntil(modelId: string): number | null {
    const until = this.leases.get(modelId)
    if (until === undefined) return null
    if (until <= (this.deps.now?.() ?? Date.now())) {
      this.leases.delete(modelId)
      return null
    }
    return until
  }

  /**
   * Loads a loaded model again with the settings a mode has for it, when it runs with others (the reload bar's rule:
   * reloadFor). Refused while it loads, while something uses it or the app is busy (reloadBlock), and for a rental's
   * model. The model gate is held until the load has ended, and a model this server loaded stays one it may unload when
   * idle. `also` is a caller's own reason to refuse (the phone looks at leases), asked after the app's.
   */
  requestModeReload(model: ModelEntry, mode: AppMode, also?: () => string | null): ModeReloadResult {
    const modes = this.deps.modes
    const all = this.deps.instances.list().filter((i) => i.modelId === model.id && i.status !== 'stopping')
    if (!modes || !all.length) return { status: 'not-loaded' }
    if (model.remote) return { status: 'blocked', why: remoteRefusal(model, 'reload it') }
    if (model.cloud) return { status: 'blocked', why: cloudRefusal(model, 'reload it') }
    const inst = all.find((i) => i.status === 'ready') ?? all[0]
    if (inst.status === 'loading' || this.loading.has(model.id)) return { status: 'blocked', why: `${model.name} is still loading.` }
    const wanted = reloadFor(inst.config, this.deps.getLoadDefaults(model.id).config, modes.get(model.id), mode)
    if (!wanted) return { status: 'matches' }
    const why = modes.reloadBlock?.(inst.instanceId) ?? also?.() ?? null
    if (why) return { status: 'blocked', why }
    const holder = `reload:${model.id}`
    const gate = modes.takeGate?.(holder)
    if (typeof gate === 'string') return { status: 'blocked', why: gate }
    // The gate stays taken until the load has ended or failed.
    const turn = this.beginReload(model.id, inst.instanceId)
    let p: Promise<LoadedInstance>
    try {
      // Asked again when the load's turn comes: a load queued before it can leave time for a request to start.
      p = this.deps.instances.load(model.id, wanted, undefined, () => modes.reloadBlock?.(inst.instanceId, holder) ?? also?.() ?? null)
    } catch (err) {
      gate?.()
      this.endReload(model.id, inst.instanceId, turn)
      return { status: 'blocked', why: err instanceof Error ? err.message : String(err) }
    }
    this.followReload(model.id, inst.instanceId, turn, p, () => gate?.())
    return { status: 'started' }
  }

  private touch(instanceId: string): void {
    if (this.jit.has(instanceId)) {
      this.jit.set(instanceId, Date.now())
      this.emit()
    }
  }

  /** Unloads every instance of a model, loading or ready; resolves how many there were. */
  private async unloadModel(modelId: string): Promise<number> {
    // Never a rental's instance: only the window unloads those.
    const targets = this.deps.instances.list().filter((i) => i.modelId === modelId && i.status !== 'stopping' && isLocalInstance(i))
    // Through the model gate: refused (throws the holder's sentence) while a job holds it.
    const unload = () => Promise.all(targets.map((i) => this.deps.instances.unload(i.instanceId)))
    if (targets.length && this.deps.loadGate) await this.deps.loadGate.guard(unload)
    else await unload()
    for (const i of targets) this.jit.delete(i.instanceId)
    if (targets.length) this.emit()
    return targets.length
  }

  private isLoaded(modelId: string): boolean {
    return this.deps.instances.list().some((i) => i.modelId === modelId && i.status !== 'stopping' && isLocalInstance(i))
  }

  private async unloadIdle(): Promise<void> {
    const minutes = this.deps.getSettings().idleUnloadMinutes
    if (!minutes) return
    const cutoff = Date.now() - minutes * 60_000
    const all = this.deps.instances.list()
    const live = new Set(all.map((i) => i.instanceId))
    const remote = new Set(all.filter((i) => !isLocalInstance(i)).map((i) => i.instanceId))
    let changed = false
    for (const instanceId of [...this.jit.keys()]) {
      if (!live.has(instanceId)) {
        changed = this.jit.delete(instanceId) || changed
        continue
      }
      // Never unloaded here, whatever the idle time: a rental's model is the window's to unload.
      if (remote.has(instanceId)) {
        this.jit.delete(instanceId)
        changed = true
        continue
      }
      // Idle time counts from the last use by anyone (API requests and in-app chats alike); an
      // instance in use right now is never idle.
      const since = this.deps.instances.idleSince(instanceId)
      if (since === null || since >= cutoff) continue
      // A request that still reads its documents does not use the instance yet, and a leased model is between two requests.
      const modelId = all.find((i) => i.instanceId === instanceId)!.modelId
      if (this.isHeld(modelId)) continue
      // Through the model gate: while a job holds it, the model stays (it may be the job's next request), and the next
      // check tries again.
      const unload = async (): Promise<boolean> => {
        // Asked again when the unload's turn comes: a request may have arrived meanwhile.
        if (this.isHeld(modelId)) return false
        await this.deps.instances.unload(instanceId)
        return true
      }
      try {
        if (!(this.deps.loadGate ? await this.deps.loadGate.guard(unload) : await unload())) continue
      } catch {
        continue
      }
      this.jit.delete(instanceId)
      changed = true
    }
    if (changed) this.emit()
  }

  /** The models a client can use: the library's, a rental's only while it is loaded on one, and OpenRouter's only when ticked for other apps. */
  private visibleModels(all = this.deps.getModels()): ModelEntry[] {
    return all.filter((m) => (m.cloud ? !!this.deps.cloudAllowed?.(m.id) : !m.remote || !!this.deps.instances.readyFor(m.id)))
  }

  /** A model by the name a client sent; an OpenRouter one only by its exact id, and only while other apps may use it. */
  private resolveApi(requested: string): ModelEntry | undefined {
    const m = resolveModel(this.deps.getModels(), requested)
    return m && (!m.cloud || this.deps.cloudAllowed?.(m.id)) ? m : undefined
  }

  private listModels(): unknown {
    const all = this.deps.getModels()
    const ids = publicModelIds(all)
    return { object: 'list', data: this.visibleModels(all).map((m) => this.modelEntry(m, ids.get(m))) }
  }

  private modelEntry(m: ModelEntry, publicId?: string): unknown {
    if (m.cloud) {
      return {
        id: m.id,
        object: 'model',
        created: m.cloud.info.created || Math.floor(m.modifiedAt / 1000),
        owned_by: 'openrouter',
        path: m.id,
        max_context_length: m.cloud.info.contextLength,
        // Always usable: it connects with the first request.
        state: 'loaded',
        loaded_context_length: m.cloud.contextLimit,
        cloud: { provider: 'openrouter', free: m.cloud.info.free }
      }
    }
    const inst = this.deps.instances.readyFor(m.id)
    return {
      id: publicId ?? publicModelId(m, this.deps.getModels()),
      object: 'model',
      created: Math.floor(m.modifiedAt / 1000),
      owned_by: 'rulz',
      // Extra fields, in the spirit of LM Studio's /api/v0/models.
      path: m.id,
      arch: m.info?.architecture,
      quantization: m.info?.quantization,
      max_context_length: m.info?.contextLength,
      state: inst ? 'loaded' : 'not-loaded',
      loaded_context_length: inst?.contextLength ?? undefined,
      // Only while it is loaded on a rental: where its text goes.
      ...(inst?.host ? { rental: { label: inst.host.label, reconnecting: !!inst.reconnecting } } : {})
    }
  }

  /** A client's load-config patch for `current`, checked: unlike saved settings, bad values are refused. Errors are the 400 message. */
  private checkLoadPatch(raw: unknown, model: ModelEntry, current: LoadConfig): { ok: true; patch: RemoteLoadPatch } | { ok: false; error: string } {
    const parsed = parseRemoteLoadPatch(raw)
    if (!parsed.ok) return { ok: false, error: `Invalid load setting ${parsed.error}` }
    const fitted = isBasalt(model) ? basaltLoadPatch(parsed.patch, remoteLoadView(current, model), model.name, hasLookup(model.info?.architecture), hasControlVector(model.info?.architecture)) : parsed
    if (!fitted.ok) return fitted
    const patch = { ...fitted.patch }
    if (patch.draftFile !== undefined) {
      const draftFile = draftFileFromRemote(patch.draftFile, model, this.deps.getModels())
      if (draftFile === undefined) return { ok: false, error: 'Invalid load setting draftFile: not one of draft_choices' }
      patch.draftFile = draftFile
    }
    if (patch.adapters !== undefined) {
      const checked = adaptersFromRemote(patch.adapters, model, this.deps.getAdapters?.() ?? [])
      if (!checked.ok) return { ok: false, error: checked.error }
      patch.adapters = checked.adapters
    }
    return { ok: true, patch }
  }

  /** The body of GET /v1/models/{id}/modes. `reloading`: a reload was just started, whose new instance does not exist yet. */
  private modesBody(m: ModelEntry, reloading = false): unknown {
    const all = this.deps.modes?.get(m.id) ?? {}
    const base = this.deps.getLoadDefaults(m.id).config
    const list = this.deps.instances.list().filter((i) => i.modelId === m.id && i.status !== 'stopping')
    const ready = this.deps.instances.readyFor(m.id)
    const inst = reloading ? undefined : (ready ?? list.find((i) => i.status === 'loading'))
    const sampling = (inst?.config ?? base).sampling
    const entryOf = (mode: ApiMode): unknown => {
      const own = all[mode]
      const fields = own?.sampling ? samplingRequestFields(own.sampling) : null
      return {
        own_load: !!own?.load,
        sampling: fields?.sampling ?? null,
        thinking: fields?.thinking ?? null,
        system_prompt: modePromptExtra(all, mode),
        matches: m.cloud ? true : inst ? reloadFor(inst.config, base, all, mode) === null : null
      }
    }
    return {
      object: 'model.modes',
      id: publicModelId(m, this.deps.getModels()),
      state: reloading ? 'loading' : ready ? 'ready' : inst ? 'loading' : 'not-loaded',
      instance: inst?.instanceId ?? null,
      api_override: sampling.override ? overrideSampling({}, sampling) : null,
      modes: Object.fromEntries(API_MODES.map((mode) => [mode, entryOf(mode)]))
    }
  }

  private async loadConfigEntry(m: ModelEntry, preview?: LoadConfig, mode?: ApiMode): Promise<unknown> {
    const saved = this.deps.getLoadDefaults(m.id)
    const modes = mode ? this.deps.modes?.get(m.id) : undefined
    const config = preview ?? (mode ? modeLoad(saved.config, modes, mode) : saved.config)
    if (isBasalt(m) && this.deps.primeEstimate) {
      let timer: NodeJS.Timeout | undefined
      await Promise.race([this.deps.primeEstimate(m, config), new Promise((r) => (timer = setTimeout(r, PRIME_WAIT_MS)))])
      clearTimeout(timer)
    }
    const inst = this.deps.instances.list().find((i) => i.modelId === m.id && i.status !== 'stopping')
    return {
      id: publicModelId(m, this.deps.getModels()),
      object: 'model.load_config',
      // Only for Basalt: `config` keeps every field, but the ones of llama.cpp do nothing there (basaltLoadPatch).
      ...(isBasalt(m) ? { engine: 'basalt' } : {}),
      ...(mode ? { mode, mode_own: !!modes?.[mode]?.load } : {}),
      config: remoteLoadView(config, m),
      custom: saved.custom,
      dry_run: preview ? true : undefined,
      has_draft: !!m.draft?.kind,
      // What "automatic" (draftFile null) uses, and what else can be picked.
      default_draft: m.draft?.kind ? { name: m.draft.builtIn ? 'Built-in MTP layers' : fileName(m.draft.path), kind: m.draft.kind, built_in: !!m.draft.builtIn } : null,
      draft_choices: m.cloud ? [] : draftChoices(m, this.deps.getModels()),
      adapters: config.adapters ?? [],
      adapter_choices: m.cloud ? [] : adapterChoiceList(m, this.deps.getAdapters?.() ?? []),
      gpus: m.remote || m.cloud ? [] : this.deps.gpus().map(({ index, name, memUsedMiB, memTotalMiB }) => ({ index, name, memUsedMiB, memTotalMiB })),
      // The estimate is about this PC's memory, which says nothing about a rental.
      estimate: m.remote || m.cloud ? null : this.deps.estimate(m, config),
      max_context_length: m.cloud ? m.cloud.info.contextLength : m.info?.contextLength,
      // Layers whose experts cpuMoe can keep on the CPU; null for dense models, and for Basalt, which places them itself.
      moe_layers: m.info?.expertCount && !isBasalt(m) ? (m.info.expertBytesByLayer?.length ?? m.info.blockCount ?? null) : null,
      state: inst?.status ?? 'not-loaded',
      loaded_config: inst ? remoteLoadView(inst.config, m) : undefined,
      loaded_context_length: inst?.contextLength ?? undefined
    }
  }

  private record(entry: ApiRequestLog): void {
    const i = this.log.findIndex((e) => e.id === entry.id)
    if (i >= 0) this.log[i] = { ...entry }
    else {
      this.log.push({ ...entry })
      if (this.log.length > MAX_LOG) this.log.splice(0, this.log.length - MAX_LOG)
    }
    this.deps.onRequest({ ...entry })
  }

  private emit(): void {
    this.deps.onStatus(this.getStatus())
  }
}

/** A request header's value when it is a single string, trimmed. */
function headerValue(req: IncomingMessage, name: string): string | undefined {
  const v = req.headers[name]
  return typeof v === 'string' ? v.trim() : undefined
}

/** A Host that means this computer or a local network name, not a name on the internet a web page could point here. */
export function ownHost(host: string | undefined): boolean {
  const name = (host ?? '').trim().toLowerCase().replace(/:\d+$/, '').replace(/\.$/, '')
  if (!name || name.startsWith('[') || !name.includes('.')) return true
  return /^\d{1,3}(\.\d{1,3}){3}$/.test(name) || /\.(local|localhost|lan|home|internal|ts\.net)$/.test(name)
}

/**
 * The request headers a web page may send: the usual ones, and what its preflight asks for, since the OpenAI and Anthropic
 * packages add headers of their own (x-stainless-*) and a browser blocks the request when one is missing here. This
 * app's own headers (X-RulZ-Mode and so on) are for other apps and stay off the list.
 */
function corsHeaders(asked: string | undefined): string {
  const names = ['Content-Type', 'Authorization', 'x-api-key', 'anthropic-version', 'anthropic-beta', RE_SESSION_HEADER]
  const have = new Set(names.map((n) => n.toLowerCase()))
  for (const raw of (asked ?? '').split(',')) {
    const name = raw.trim().toLowerCase()
    if (!/^[a-z0-9_-]+$/.test(name) || name.startsWith('x-rulz-') || have.has(name)) continue
    have.add(name)
    names.push(name)
  }
  return names.join(', ')
}

/**
 * Whether a web page may have sent this request. Browsers send Origin with every POST and with every call to another site a page can read the answer of;
 * a page that points its own name at this computer (DNS rebinding) sends none with a GET, but its Host gives it away.
 * `checkHost` false leaves the Host out, for calls where a page always sends an Origin or could not know the API key.
 */
function fromWebPage(req: IncomingMessage, checkHost = true): boolean {
  return req.headers.origin !== undefined || (checkHost && !ownHost(req.headers.host))
}

/** Whether the program that sent this request runs on this PC, also when it used this PC's own network address. */
function fromThisComputer(req: IncomingMessage): boolean {
  const plain = (ip: string | undefined): string => (ip ?? '').replace(/^::ffff:/i, '')
  const from = plain(req.socket.remoteAddress)
  return from === '::1' || /^127\./.test(from) || (from !== '' && from === plain(req.socket.localAddress))
}

/** What an OpenRouter model answers to: a llama-server's chat, props, tokenize and template routes, as the gateway serves them. */
const CLOUD_PATHS = new Set(['POST /v1/chat/completions', 'POST /v1/chat/completions/input_tokens', 'GET /props', 'POST /tokenize', 'POST /apply-template'])

/** Why the API server won't reload, unload or change the settings of an OpenRouter model. */
function cloudRefusal(model: ModelEntry, what: string): string {
  return `${model.name} is an OpenRouter model, so nothing is loaded here and the API server cannot ${what}. Manage it on the OpenRouter page of the app.`
}

/** Why the API server won't load, unload or change a model that runs on a rented vast.ai instance. */
function remoteRefusal(model: ModelEntry, what: string): string {
  return `${model.name} runs on a rented vast.ai instance. The API server only uses it while it is loaded there and cannot ${what}; load it on the vast.ai page of the app.`
}

class BodyTooLarge extends Error {
  constructor() {
    super(`The request body is larger than ${MAX_BODY_BYTES / (1024 * 1024)} MiB.`)
  }
}

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let size = 0
    const onData = (c: Buffer): void => {
      size += c.length
      if (size > MAX_BODY_BYTES) {
        // Stop keeping it, but read the rest so the client finishes sending and then reads the 413.
        // Past DRAIN_LIMIT_BYTES more it is cut off: nobody is told anything about an endless body.
        req.off('data', onData)
        chunks.length = 0
        let drained = 0
        req.on('data', (d: Buffer) => {
          drained += d.length
          if (drained > DRAIN_LIMIT_BYTES) req.destroy()
        })
        req.resume()
        reject(new BodyTooLarge())
        return
      }
      chunks.push(c)
    }
    req.on('data', onData)
    req.on('end', () => {
      const body = Buffer.concat(chunks)
      // The listeners live as long as the request: without this the body stays in RAM twice until the reply ends.
      chunks.length = 0
      resolve(body)
    })
    req.on('error', reject)
  })
}

/**
 * kitDir from POST /v1/re/kit. Trimmed, the way the kit field saves it. A problem is `{ error }`.
 * An empty or unreadable kit is still a valid folder; the practice list reports that itself.
 */
async function parseKitDir(json: Record<string, unknown>): Promise<string | { error: string }> {
  const kitDir = json.kitDir
  if (typeof kitDir !== 'string' || kitDir.trim().length === 0 || kitDir.length > 1000) {
    return { error: 'kitDir must be a non-empty string of at most 1000 characters.' }
  }
  const dir = kitDir.trim()
  if (!isAbsolute(dir)) return { error: 'kitDir must be an absolute path to an existing folder.' }
  // A network share would let someone else supply the programs practice tasks run.
  if (/^[\\/]{2}/.test(dir)) return { error: 'kitDir must be a folder on this computer, not a network path.' }
  try {
    if (!(await stat(dir)).isDirectory()) return { error: 'kitDir must be an absolute path to an existing folder.' }
  } catch {
    return { error: 'kitDir must be an absolute path to an existing folder.' }
  }
  return dir
}

/** Checks the body of POST /v1/re/sessions/{id}; returns the problem as text. */
export function parseReSessionPatch(json: Record<string, unknown>): Partial<ApiReSession> | string {
  const patch: Partial<ApiReSession> = {}
  for (const k of ['client', 'title', 'target', 'goal', 'notes'] as const) {
    const v = json[k]
    if (v === undefined) continue
    if (typeof v !== 'string' || v.length > 4000) return `${k} must be a string of at most 4000 characters.`
    patch[k] = v
  }
  if (json.outcome !== undefined) {
    if (!(RE_OUTCOMES as readonly unknown[]).includes(json.outcome)) return `outcome must be one of ${RE_OUTCOMES.join(', ')}.`
    patch.outcome = json.outcome as ApiReSession['outcome']
  }
  if (json.kind !== undefined) {
    if (!['analyse', 'practice', 'clone-pieces', 'clone-full'].includes(json.kind as string)) return 'kind must be analyse, practice, clone-pieces or clone-full.'
    patch.kind = json.kind as ApiReSession['kind']
  }
  if (json.practice !== undefined) {
    const p = json.practice as Record<string, unknown> | null
    const str = (v: unknown, max: number): boolean => typeof v === 'string' && v.length <= max
    if (!p || typeof p !== 'object' || !str(p.taskId, 80) || !str(p.family, 80) || !str(p.tier, 40)) return 'practice needs taskId, family and tier strings.'
    if ((p.answer !== undefined && !str(p.answer, 4000)) || (p.expected !== undefined && !str(p.expected, 4000))) return 'practice answer and expected must be strings.'
    patch.practice = {
      taskId: p.taskId as string,
      family: p.family as string,
      tier: p.tier as string,
      ...(p.answer !== undefined ? { answer: p.answer as string } : {}),
      ...(p.expected !== undefined ? { expected: p.expected as string } : {})
    }
  }
  return patch
}

function errorMessageFrom(text: string): string | undefined {
  try {
    const j = JSON.parse(text) as { error?: { message?: string } | string }
    return typeof j.error === 'string' ? j.error : j.error?.message
  } catch {
    return text.trim().slice(0, 300) || undefined
  }
}
