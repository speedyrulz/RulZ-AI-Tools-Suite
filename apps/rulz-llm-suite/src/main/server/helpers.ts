// Pure helpers for the local API server (unit-tested separately from the HTTP code).
import { createHash, timingSafeEqual } from 'node:crypto'
import { sep } from 'node:path'
import { StringDecoder } from 'node:string_decoder'
import { z } from 'zod'
import { adapterBaseMatch, adapterChoices, clampScale } from '@shared/adapters'
import { hasLookup, isBasalt } from '@shared/basalt'
import { isCloudModelId, isLocalModel } from '@shared/cloud'
import { draftFiles, fileName } from '@shared/draft'
import { MAX_RULE_NAME, matchesModelPattern, type ModelNameRule } from '@shared/modelRules'
import { KV_CACHE_TYPES, REASONING_EFFORTS, type AdapterEntry, type DraftKind, type LoadAdapter, type LoadConfig, type ModelEntry, type ModelSampling } from '@shared/types'

/**
 * The id a model is listed under in GET /v1/models: its name, or its path when names collide. An OpenRouter model is
 * always listed under its own id (openrouter/<slug>), and its name never makes a local model's name ambiguous.
 */
export function publicModelId(model: ModelEntry, all: ModelEntry[]): string {
  if (model.cloud) return model.id
  const dupes = all.filter((m) => !m.cloud && m.name.toLowerCase() === model.name.toLowerCase())
  return publicIdOf(model, dupes.length)
}

/** publicModelId of every model of `all`, by entry, with the names counted once. */
export function publicModelIds(all: ModelEntry[]): Map<ModelEntry, string> {
  const named = new Map<string, number>()
  for (const m of all) if (!m.cloud) named.set(m.name.toLowerCase(), (named.get(m.name.toLowerCase()) ?? 0) + 1)
  return new Map(all.map((m) => [m, publicIdOf(m, named.get(m.name.toLowerCase()) ?? 0)]))
}

/** `sameName`: how many models that are not OpenRouter's have the model's name, itself included. */
const publicIdOf = (model: ModelEntry, sameName: number): string => (model.cloud || sameName > 1 ? model.id : model.name)

/** A model's name, id or file name in small letters, without the extension of a model file. */
const withoutExtension = (s: string): string => s.toLowerCase().replace(/\.(?:gguf|basalt)$/, '')

/**
 * Finds the model a request asked for. Accepts the public id, the library path, the file name
 * (with or without .gguf or .basalt), any of those case-insensitively, and finally a unique substring match.
 */
export function resolveModel(allModels: ModelEntry[], requested: string | undefined | null): ModelEntry | undefined {
  const q = (requested ?? '').trim()
  if (!q) return undefined
  // An OpenRouter model is found by its exact id only: a fuzzy match could send text to a paid cloud model by accident.
  if (isCloudModelId(q)) return allModels.find((m) => !!m.cloud && m.id === q)
  const lower = q.toLowerCase()
  // A name with an extension says which engine's file it means: "x.gguf" is never answered by x.basalt.
  const ext = /\.(gguf|basalt)$/.exec(lower)?.[1]
  const models = allModels.filter((m) => !m.cloud && (!ext || isBasalt(m) === (ext === 'basalt')))
  const strip = withoutExtension
  const unique = (hits: ModelEntry[]): ModelEntry | undefined => (hits.length === 1 ? hits[0] : undefined)
  // The library path is unique; a name is only accepted when exactly one model carries it.
  return (
    models.find((m) => m.id === q) ??
    unique(models.filter((m) => m.id.toLowerCase() === lower)) ??
    unique(models.filter((m) => strip(m.name) === strip(lower))) ??
    unique(models.filter((m) => strip(m.path.split(/[\\/]/).pop() ?? '') === strip(lower))) ??
    unique(models.filter((m) => m.name.toLowerCase().includes(lower) || m.id.toLowerCase().includes(lower)))
  )
}

/** Whether any model, of whatever kind, goes by exactly this id, name or file name (in any letter case). */
function isModelName(library: ModelEntry[], name: string): boolean {
  const strip = withoutExtension
  const q = strip(name)
  return library.some((m) => strip(m.id) === q || strip(m.name) === q || strip(m.path.split(/[\\/]/).pop() ?? '') === q)
}

/**
 * The first model rule that applies to a requested name. Never for an OpenRouter id or the exact name of a model in
 * `library`, and never to a model that is not on this PC. A rule without a usable model is skipped.
 */
function ruleFor(
  models: ModelEntry[],
  requested: string,
  readyModelIds: string[],
  rules: readonly ModelNameRule[],
  library: ModelEntry[]
): { model: ModelEntry; rule: ModelNameRule } | undefined {
  const name = requested.trim()
  if (!rules.length || !name || name.length > MAX_RULE_NAME || isCloudModelId(name) || isModelName(library, name)) return undefined
  for (const rule of rules) {
    if (!matchesModelPattern(rule.pattern, name) || (rule.onlyIfLoaded && !readyModelIds.includes(rule.modelId))) continue
    const model = models.find((m) => m.id === rule.modelId && isLocalModel(m))
    if (model) return { model, rule }
  }
  return undefined
}

/**
 * The model a request is answered with. A named model is looked up in the library; with no name,
 * or (when `fallback` is on) a name the library doesn't have, the single loaded model is used,
 * then the default model. `fallback` is true when a named model was replaced. The user's model rules come after exact
 * names and before partial ones; `rule` is the one that chose the model. `library`: every model there is, also those left
 * out of `models` (a rental that is not loaded), so a rule never answers for one of them.
 */
export function pickModel(
  models: ModelEntry[],
  requested: string | undefined,
  readyModelIds: string[],
  settings: { defaultModelId: string; unknownModelFallback: boolean; modelMap?: ModelNameRule[] },
  library: ModelEntry[] = models
): { model: ModelEntry; fallback: boolean; rule?: ModelNameRule } | undefined {
  if (requested) {
    const ruled = ruleFor(models, requested, readyModelIds, settings.modelMap ?? [], library)
    if (ruled) return { model: ruled.model, fallback: false, rule: ruled.rule }
    const named = resolveModel(models, requested)
    if (named) return { model: named, fallback: false }
    if (!settings.unknownModelFallback) return undefined
  }
  const fallback = !!requested
  // Never a cloud model: a fallback or a default must not start spending money.
  const ready = readyModelIds.length === 1 ? models.find((m) => !m.cloud && m.id === readyModelIds[0]) : undefined
  if (ready) return { model: ready, fallback }
  const def = settings.defaultModelId ? models.find((m) => !m.cloud && m.id === settings.defaultModelId) : undefined
  return def ? { model: def, fallback } : undefined
}

export interface UsageInfo {
  promptTokens?: number
  completionTokens?: number
  tokensPerSecond?: number
  /** Prompt tokens taken from the server's cache (timings.cache_n), part of promptTokens. */
  cachedTokens?: number
  /** Drafted and accepted tokens of a request that drafted (timings.draft_n / draft_n_accepted; llama-server and NInfer). */
  draftTokens?: number
  draftAccepted?: number
}

/** A model server's request id as the log keeps it: one printable header value, at most 200 characters. */
export function requestIdOf(v: string | string[] | undefined): string | undefined {
  const id = (Array.isArray(v) ? v[0] : v)?.trim()
  return id && id.length <= 200 && /^[\x21-\x7e]+$/.test(id) ? id : undefined
}

/** Non-streamed bodies are kept up to this size to read usage and error messages from. */
const MAX_USAGE_BODY_CHARS = 8 * 1024 * 1024
/** A single SSE line longer than this is skipped rather than kept in memory. */
const MAX_SSE_LINE_CHARS = 8 * 1024 * 1024

type UsageFields = {
  prompt_tokens?: number
  completion_tokens?: number
  input_tokens?: number
  output_tokens?: number
  // Anthropic: input_tokens leaves out what was read from or written to the cache.
  cache_read_input_tokens?: number | null
  cache_creation_input_tokens?: number | null
}

const count = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0

function applyUsage(out: UsageInfo, j: unknown): void {
  const o = j as {
    usage?: UsageFields
    // Responses API `response.completed` and Anthropic `message_start` nest it one level down.
    response?: { usage?: UsageFields }
    message?: { usage?: UsageFields }
    timings?: { prompt_n?: number; predicted_n?: number; predicted_per_second?: number; cache_n?: number; draft_n?: number; draft_n_accepted?: number }
  }
  if (!o || typeof o !== 'object') return
  for (const u of [o.response?.usage, o.message?.usage, o.usage]) {
    if (!u || typeof u !== 'object') continue
    const read = count(u.cache_read_input_tokens) ? u.cache_read_input_tokens : 0
    const written = count(u.cache_creation_input_tokens) ? u.cache_creation_input_tokens : 0
    out.promptTokens = u.prompt_tokens ?? (u.input_tokens !== undefined ? u.input_tokens + read + written : out.promptTokens)
    out.completionTokens = u.completion_tokens ?? u.output_tokens ?? out.completionTokens
    if (u.prompt_tokens === undefined && count(u.cache_read_input_tokens)) out.cachedTokens = u.cache_read_input_tokens
  }
  if (o.timings) {
    // Basalt writes null for a speed it could not measure.
    if (count(o.timings.prompt_n)) out.promptTokens = o.timings.prompt_n + (count(o.timings.cache_n) ? o.timings.cache_n : 0)
    if (count(o.timings.predicted_n)) out.completionTokens = o.timings.predicted_n
    if (count(o.timings.predicted_per_second)) out.tokensPerSecond = o.timings.predicted_per_second
    if (count(o.timings.cache_n)) out.cachedTokens = o.timings.cache_n
    // Both servers leave the draft counts out when the request drafted nothing.
    if (count(o.timings.draft_n) && o.timings.draft_n > 0 && count(o.timings.draft_n_accepted)) {
      out.draftTokens = o.timings.draft_n
      out.draftAccepted = Math.min(o.timings.draft_n_accepted, o.timings.draft_n)
    }
  }
}

/**
 * Reads token usage from a response as it is passed through. An SSE stream is read event by event
 * (usage can come early, as in Anthropic's message_start, or in one large final event, as in the
 * Responses API), so nothing depends on the end of the stream fitting in a buffer. A plain body is
 * kept whole, up to a cap, and parsed at the end.
 */
export class UsageReader {
  private readonly out: UsageInfo = {}
  private readonly decoder = new StringDecoder('utf8')
  private body = ''
  private bodyOverflow = false
  private line: string[] = []
  private lineChars = 0
  private skippingLine = false

  constructor(private readonly sse: boolean) {}

  push(chunk: Buffer | string): void {
    const text = typeof chunk === 'string' ? chunk : this.decoder.write(chunk)
    if (!this.sse) {
      if (this.bodyOverflow) return
      if (this.body.length + text.length > MAX_USAGE_BODY_CHARS) this.bodyOverflow = true
      else this.body += text
      return
    }
    let start = 0
    for (let nl = text.indexOf('\n'); nl >= 0; nl = text.indexOf('\n', start)) {
      this.addToLine(text.slice(start, nl))
      this.endLine()
      start = nl + 1
    }
    this.addToLine(text.slice(start))
  }

  /** Usage read so far; call after the last chunk. */
  end(): UsageInfo {
    const rest = this.decoder.end()
    if (rest) this.push(rest)
    if (this.sse) this.endLine()
    else if (!this.bodyOverflow) {
      try {
        applyUsage(this.out, JSON.parse(this.body))
      } catch {
        // not JSON
      }
    }
    return { ...this.out }
  }

  /** The plain body, for reading an error message from; empty for a stream or an oversized body. */
  text(): string {
    return this.bodyOverflow ? '' : this.body
  }

  private addToLine(part: string): void {
    if (!part || this.skippingLine) return
    if (this.lineChars + part.length > MAX_SSE_LINE_CHARS) {
      this.skippingLine = true
      this.line = []
      this.lineChars = 0
      return
    }
    this.line.push(part)
    this.lineChars += part.length
  }

  private endLine(): void {
    const line = this.line.join('')
    const skipped = this.skippingLine
    this.line = []
    this.lineChars = 0
    this.skippingLine = false
    if (skipped || !line.startsWith('data:')) return
    const payload = line.slice(5).trim()
    // Most events are token deltas; only parse the ones that can carry usage.
    if (!payload || payload === '[DONE]' || (!payload.includes('"usage"') && !payload.includes('"timings"'))) return
    try {
      applyUsage(this.out, JSON.parse(payload))
    } catch {
      // a cut-off or non-JSON line
    }
  }
}

/** Reads token usage from a whole completion response body, or from SSE text. */
export function parseUsage(text: string, stream: boolean): UsageInfo {
  const reader = new UsageReader(stream)
  reader.push(text)
  return reader.end()
}

const keyDigest = (s: string): Buffer => createHash('sha256').update(s, 'utf8').digest()

/** Constant-time comparison, so response timing doesn't reveal how much of a guessed key was right. */
function sameKey(given: string | undefined, apiKey: string): boolean {
  return given !== undefined && timingSafeEqual(keyDigest(given), keyDigest(apiKey))
}

/** True when the request's credentials match the configured key (any key passes when none is set). */
export function authorized(apiKey: string, headers: { authorization?: string; 'x-api-key'?: string }): boolean {
  if (!apiKey) return true
  const bearer = headers.authorization?.match(/^Bearer\s+(.+)$/i)?.[1]?.trim()
  // Both are checked every time, so which header was used doesn't change the timing either.
  const viaBearer = sameKey(bearer, apiKey)
  const viaHeader = sameKey(headers['x-api-key']?.trim(), apiKey)
  return viaBearer || viaHeader
}

type TextBlock = { type: 'text'; text: string }

/** An Anthropic `system` or message content as text blocks; other blocks and empty strings are dropped. */
function textBlocks(content: unknown): TextBlock[] {
  if (typeof content === 'string') return content ? [{ type: 'text', text: content }] : []
  if (!Array.isArray(content)) return []
  return content.filter((b): b is TextBlock => typeof b === 'object' && b !== null && b.type === 'text' && typeof b.text === 'string')
}

const isSystemMessage = (m: unknown): m is { content?: unknown } =>
  typeof m === 'object' && m !== null && (m as { role?: unknown }).role === 'system'

/**
 * A /v1/messages request with its `system` messages moved onto the end of the top-level `system`,
 * or null when it has none. Claude Code sends part of its system prompt as a system message after
 * the first user message, and some chat templates (Qwen 3.5's) refuse a system message that isn't first.
 */
export function hoistSystemMessages(json: { system?: unknown; messages?: unknown }): Record<string, unknown> | null {
  if (!Array.isArray(json.messages)) return null
  const late = json.messages.filter(isSystemMessage)
  if (late.length === 0) return null
  return {
    ...json,
    system: [...textBlocks(json.system), ...late.flatMap((m) => textBlocks(m.content))],
    messages: json.messages.filter((m) => !isSystemMessage(m))
  }
}

/** OpenAI-style error body. */
export function errorBody(message: string, type = 'invalid_request_error', code?: string): string {
  return JSON.stringify({ error: { message, type, ...(code ? { code } : {}) } })
}

/**
 * The load settings other apps may change over the API. File paths and free-form arguments are
 * left out on purpose: the server can listen on the LAN, and those would let a client point
 * llama-server at anything on disk.
 */
const remoteLoadPatchSchema = z
  .object({
    contextLength: z.number().int().min(512).max(4_194_304).nullable(),
    gpuLayers: z.union([z.literal('auto'), z.literal('all'), z.number().int().min(0).max(1000)]),
    flashAttention: z.enum(['auto', 'on', 'off']),
    cacheTypeK: z.enum(KV_CACHE_TYPES as [string, ...string[]]),
    cacheTypeV: z.enum(KV_CACHE_TYPES as [string, ...string[]]),
    parallel: z.number().int().min(1).max(64),
    cpuMoe: z.union([z.literal('off'), z.literal('all'), z.number().int().min(1).max(1000)]),
    moeCache: z.boolean(),
    moeCacheKeep: z.boolean(),
    splitMode: z.enum(['auto', 'single', 'custom', 'fill']),
    mainGpu: z.number().int().min(0).max(15),
    // "Fill one GPU first": most VRAM (GB of 1024^3 bytes) on the main GPU; null = automatic.
    fillLimitGb: z.number().min(0.5).max(1024).nullable(),
    // Proportions per GPU, e.g. "3,1" — numbers only, so nothing else reaches the command line. The
    // length check runs first and stops there; the pattern has no overlapping repeats, so even a
    // long near-miss is rejected in linear time.
    tensorSplit: z
      .string()
      .max(256, { abort: true })
      .regex(/^\s*(?:\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?){0,15}\s*)?$/, 'must be numbers separated by commas'),
    useDraft: z.boolean(),
    thinking: z.enum(['auto', 'on', 'off']),
    reasoningEffort: z.enum(REASONING_EFFORTS as [string, ...string[]]),
    thinkingBudget: z.number().int().min(0).max(1000000).nullable(),
    mmprojOnCpu: z.boolean(),
    // 'auto' = by the kind of draft, null = llama.cpp's own default.
    draftTokens: z.union([z.literal('auto'), z.number().int().min(1).max(64)]).nullable(),
    draftMinTokens: z.number().int().min(0).max(64).nullable(),
    draftPMin: z.number().min(0).max(1).nullable(),
    draftSampling: z.enum(['auto', 'greedy', 'probabilistic']),
    draftGpu: z.enum(['auto', 'gpu', 'cpu']),
    ngramSuffix: z.boolean(),
    // 'file' uses the map path saved in the app: a client cannot set a path.
    decensor: z.enum(['off', 'auto', 'file']),
    decensorStrength: z.number().min(0.1).max(2),
    draftCacheTypeK: z.enum(KV_CACHE_TYPES as [string, ...string[]]),
    draftCacheTypeV: z.enum(KV_CACHE_TYPES as [string, ...string[]]),
    // null, 'builtin' or the id of one of draft_choices; checked against the library before it is used.
    draftFile: z.string().min(1).max(1024).nullable(),
    // Ids from adapter_choices with a strength; [] removes them all. Ids are checked against the library by the server.
    adapters: z.array(z.object({ id: z.string().min(1).max(1024), scale: z.number().finite() }).strict()).max(16),
    // Any subset of the model's sampling defaults; null clears one.
    sampling: z
      .object({
        temperature: z.number().min(0).max(5).nullable(),
        topK: z.number().int().min(0).max(1000).nullable(),
        topP: z.number().min(0).max(1).nullable(),
        minP: z.number().min(0).max(1).nullable(),
        repeatPenalty: z.number().min(0).max(5).nullable(),
        presencePenalty: z.number().min(-2).max(2).nullable(),
        dryMultiplier: z.number().min(0).max(5).nullable(),
        dryBase: z.number().min(1).max(10).nullable(),
        dryAllowedLength: z.number().int().min(1).max(1000).nullable(),
        dryPenaltyLastN: z.number().int().min(-1).nullable(),
        drySequenceBreakers: z.array(z.string().max(64)).max(64).nullable(),
        xtcProbability: z.number().min(0).max(1).nullable(),
        xtcThreshold: z.number().min(0).max(1).nullable(),
        override: z.boolean()
      })
      .partial()
      .strict()
  })
  .partial()
  .strict()

const REMOTE_LOAD_KEYS = [
  'contextLength',
  'gpuLayers',
  'flashAttention',
  'cacheTypeK',
  'cacheTypeV',
  'parallel',
  'cpuMoe',
  'moeCache',
  'moeCacheKeep',
  'splitMode',
  'mainGpu',
  'fillLimitGb',
  'tensorSplit',
  'useDraft',
  'thinking',
  'reasoningEffort',
  'thinkingBudget',
  'mmprojOnCpu',
  'draftTokens',
  'draftMinTokens',
  'draftPMin',
  'draftSampling',
  'draftGpu',
  'ngramSuffix',
  'decensor',
  'decensorStrength',
  'draftCacheTypeK',
  'draftCacheTypeV',
  'draftFile',
  'adapters',
  'sampling'
] as const satisfies readonly (keyof LoadConfig)[]

export interface DraftChoice {
  /** 'builtin', or the draft file's path relative to the models folder (never an absolute path). */
  id: string
  name: string
  folder: string
  kind: DraftKind
  built_in: boolean
}

/**
 * The drafts a client may pick for `model`: its built-in MTP layers, then every draft file in the library. None for a Basalt
 * pack: the files are GGUFs, and a pack brings its own drafter.
 */
export function draftChoices(model: ModelEntry, models: ModelEntry[]): DraftChoice[] {
  if (isBasalt(model)) return []
  const root = model.path.slice(0, model.path.length - model.id.length)
  const out: DraftChoice[] = []
  if (model.info?.mtpLayers) out.push({ id: 'builtin', name: 'Built-in MTP layers', folder: '', kind: 'mtp', built_in: true })
  for (const d of draftFiles(models)) {
    if (!d.path.startsWith(root)) continue
    const id = d.path.slice(root.length).split(sep).join('/')
    out.push({ id, name: fileName(d.path), folder: id.split('/').slice(0, -1).join('/'), kind: d.kind ?? 'mtp', built_in: false })
  }
  return out
}

/** A saved draftFile as clients see it: null, 'builtin' or a choice id. */
export function draftFileToRemote(draftFile: string | null, model: ModelEntry): string | null {
  if (draftFile === null || draftFile === 'builtin') return draftFile
  const root = model.path.slice(0, model.path.length - model.id.length)
  return draftFile.startsWith(root) ? draftFile.slice(root.length).split(sep).join('/') : fileName(draftFile)
}

/** A draftFile sent by a client, as saved: undefined when it isn't one of the model's choices. */
export function draftFileFromRemote(value: string | null, model: ModelEntry, models: ModelEntry[]): string | null | undefined {
  if (value === null) return null
  const choice = draftChoices(model, models).find((c) => c.id === value)
  if (!choice) return undefined
  return choice.built_in ? 'builtin' : model.path.slice(0, model.path.length - model.id.length) + choice.id.split('/').join(sep)
}

export interface AdapterChoice {
  id: string
  name: string
  size_bytes: number
  base_model: string | null
  alpha: number | null
  base_match: 'match' | 'mismatch' | 'unknown'
}

/** The adapters a client may pick for `model`: same architecture, anywhere in the models folder. */
export function adapterChoiceList(model: ModelEntry, adapters: AdapterEntry[]): AdapterChoice[] {
  return adapterChoices(model, adapters).map((a) => ({
    id: a.id,
    name: a.name,
    size_bytes: a.sizeBytes,
    base_model: a.info?.baseModelName ?? null,
    alpha: a.info?.loraAlpha ?? null,
    base_match: adapterBaseMatch(a, model)
  }))
}

/** A client's adapter list as saved: every id must be one of the model's choices, none twice; strengths clamped. */
export function adaptersFromRemote(
  value: LoadAdapter[],
  model: ModelEntry,
  adapters: AdapterEntry[]
): { ok: true; adapters: LoadAdapter[] } | { ok: false; error: string } {
  const allowed = new Set(adapterChoices(model, adapters).map((a) => a.id))
  const seen = new Set<string>()
  for (const a of value) {
    if (!allowed.has(a.id)) return { ok: false, error: `Invalid load setting adapters: ${a.id} is not one of adapter_choices` }
    if (seen.has(a.id)) return { ok: false, error: `Invalid load setting adapters: ${a.id} is listed twice` }
    seen.add(a.id)
  }
  return { ok: true, adapters: value.map((a) => ({ id: a.id, scale: clampScale(a.scale) })) }
}

type RemoteLoadKey = (typeof REMOTE_LOAD_KEYS)[number]
export type RemoteLoadView = Pick<LoadConfig, RemoteLoadKey>
export type RemoteLoadPatch = Partial<Omit<RemoteLoadView, 'sampling'>> & { sampling?: Partial<ModelSampling> }

/**
 * A load config with a client's change applied; sampling is merged value by value. `basalt`: the model runs on Basalt, where
 * ngramSuffix (faster repeated text) is its prompt lookup, `basalt.suffixDraft`.
 */
export function applyRemoteLoadPatch(config: LoadConfig, patch: RemoteLoadPatch, basalt = false): LoadConfig {
  // A client that knows only cpuMoe means that setting: the automatic cache would hide it.
  const moeCache = patch.cpuMoe !== undefined && patch.moeCache === undefined ? { moeCache: false } : {}
  if (basalt && patch.ngramSuffix !== undefined) {
    const { ngramSuffix, ...rest } = patch
    return { ...config, ...rest, ...moeCache, sampling: { ...config.sampling, ...patch.sampling }, basalt: { ...config.basalt, suffixDraft: ngramSuffix } }
  }
  return { ...config, ...patch, ...moeCache, sampling: { ...config.sampling, ...patch.sampling } }
}

/** Checks a load-settings change sent to the API; unlike saved settings, bad values are refused, not replaced. */
export function parseRemoteLoadPatch(raw: unknown): { ok: true; patch: RemoteLoadPatch } | { ok: false; error: string } {
  const r = remoteLoadPatchSchema.safeParse(raw)
  if (r.success) return { ok: true, patch: r.data as RemoteLoadPatch }
  const issue = r.error.issues[0]
  const where = issue.path.join('.') || 'config'
  return { ok: false, error: `${where}: ${issue.message}` }
}

/** The API's load settings that a Basalt model has too (basalt/launch.ts). The others are llama.cpp's. */
const BASALT_LOAD_KEYS = new Set<string>(['contextLength', 'parallel', 'thinking', 'reasoningEffort', 'thinkingBudget', 'adapters', 'sampling'] satisfies RemoteLoadKey[])
/** Faster repeated text, for a Basalt model that has prompt lookup (hasLookup). */
const BASALT_LOOKUP_KEY: RemoteLoadKey = 'ngramSuffix'
/**
 * The decensor, for a Basalt model that takes a control vector (hasControlVector): the map's strength is the control
 * vector's scale. The map file itself is not among the API's keys, for llama.cpp either, so a client can switch the
 * decensor off, turn it on for a map already chosen in the app, or change its strength. 'auto' is refused below.
 */
const BASALT_CVEC_KEYS = new Set<string>(['decensor', 'decensorStrength'] satisfies RemoteLoadKey[])
const isDry = (key: string): boolean => key.startsWith('dry')
/** Basalt works no refusal map out itself, so only a map file chosen in the app's load settings steers it. */
const AUTO_MAP = (name: string): string =>
  `decensor 'auto' does nothing for ${name}, because Basalt cannot work a refusal map out itself. Send 'off', or 'file' with a map chosen in its load settings in RulZ LLM Suite.`

/**
 * A client's change for a Basalt model, without the settings only llama.cpp has. One that differs from `current` (what
 * the client was shown) is refused, because it would be saved and change nothing. The same value again asks for no change:
 * a form may send back all it was given. `lookup`: the model has Basalt's prompt lookup, which ngramSuffix turns on and off.
 * `cvec`: the model takes a control vector, so the decensor works there too.
 */
export function basaltLoadPatch(
  patch: RemoteLoadPatch,
  current: RemoteLoadView,
  name: string,
  lookup = false,
  cvec = false
): { ok: true; patch: RemoteLoadPatch } | { ok: false; error: string } {
  const changed: string[] = []
  const without = (values: object, shown: object, foreign: (key: string) => boolean, prefix = ''): object =>
    Object.fromEntries(
      Object.entries(values).filter(([key, v]) => {
        if (!foreign(key)) return true
        if (JSON.stringify(v) !== JSON.stringify((shown as Record<string, unknown>)[key])) changed.push(prefix + key)
        return false
      })
    )
  const out = without(
    patch,
    current,
    (key) => !BASALT_LOAD_KEYS.has(key) && !(lookup && key === BASALT_LOOKUP_KEY) && !(cvec && BASALT_CVEC_KEYS.has(key))
  ) as RemoteLoadPatch
  if (out.sampling) out.sampling = without(out.sampling, current.sampling, isDry, 'sampling.')
  if (!changed.length) return out.decensor === 'auto' ? { ok: false, error: AUTO_MAP(name) } : { ok: true, patch: out }
  const names = changed.length > 1 ? `${changed.slice(0, -1).join(', ')} and ${changed.at(-1)} do` : `${changed[0]} does`
  return {
    ok: false,
    error: `${names} nothing for ${name}, because it runs on Basalt and not on llama.cpp. Choose its GPUs, KV cache format, drafter and image encoder in its load settings in RulZ LLM Suite.`
  }
}

/** The part of a load config the API shows and accepts. A Basalt model's ngramSuffix is its prompt lookup. */
export function remoteLoadView(config: LoadConfig, model: ModelEntry): RemoteLoadView {
  const view = Object.fromEntries(REMOTE_LOAD_KEYS.map((k) => [k, config[k]])) as RemoteLoadView
  // The saved switch, so that a form that sends back what it was shown changes nothing; it does nothing while drafting is off.
  const ngramSuffix = isBasalt(model) ? hasLookup(model.info?.architecture) && config.basalt.suffixDraft : config.ngramSuffix
  return { ...view, ngramSuffix, draftFile: draftFileToRemote(config.draftFile, model) }
}

/** Generation endpoints whose request bodies take sampling values. */
export const SAMPLING_PATHS = new Set([
  '/v1/chat/completions',
  '/v1/completions',
  '/v1/messages',
  '/v1/responses',
  '/completion',
  '/completions'
])

/**
 * A chat completions body that turns thinking off through the template kwargs, with `reasoning_effort: 'none'` added
 * when it sets no effort itself. A server started with --reasoning-effort puts that level into every request's template
 * kwargs, and templates such as Qwen4's refuse thinking off next to it; llama-server reads "none" as thinking off and
 * drops the level. Returns null when the body needs no change.
 */
export function withThinkingOffEffort(body: Record<string, unknown>): Record<string, unknown> | null {
  const kwargs = body.chat_template_kwargs
  if (!kwargs || typeof kwargs !== 'object' || (kwargs as Record<string, unknown>).enable_thinking !== false) return null
  if ('reasoning_effort' in body) return null
  return { ...body, reasoning_effort: 'none' }
}

/**
 * A request body with the model's set sampling values written over the client's, for models whose
 * sampling defaults have `override` on. Values left empty keep whatever the client sent.
 */
export function overrideSampling(body: Record<string, unknown>, s: ModelSampling): Record<string, unknown> {
  const out = { ...body }
  if (s.temperature !== null) out.temperature = s.temperature
  if (s.topK !== null) out.top_k = s.topK
  if (s.topP !== null) out.top_p = s.topP
  if (s.minP !== null) out.min_p = s.minP
  if (s.repeatPenalty !== null) out.repeat_penalty = s.repeatPenalty
  if (s.presencePenalty !== null) out.presence_penalty = s.presencePenalty
  if (s.dryMultiplier !== null) out.dry_multiplier = s.dryMultiplier
  if (s.dryBase !== null) out.dry_base = s.dryBase
  if (s.dryAllowedLength !== null) out.dry_allowed_length = s.dryAllowedLength
  // -1 is the server's default and some llama-server builds refuse it in a request: left out.
  if (s.dryPenaltyLastN !== null && s.dryPenaltyLastN >= 0) out.dry_penalty_last_n = s.dryPenaltyLastN
  if (s.drySequenceBreakers !== null) out.dry_sequence_breakers = s.drySequenceBreakers
  if (s.xtcProbability !== null) out.xtc_probability = s.xtcProbability
  if (s.xtcThreshold !== null) out.xtc_threshold = s.xtcThreshold
  return out
}
