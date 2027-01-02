import { createHash } from 'node:crypto'
import { requestLora } from '@shared/adapters'
import { isBasalt } from '@shared/basalt'
import { isFatalCloudError, isLocalInstance } from '@shared/cloud'
import { describedTools } from '@shared/tools'
import {
  TOKEN_PROBS_MAX,
  type ChatRequest,
  type GenerationStats,
  type LoadedInstance,
  type SamplingParams,
  type StreamEvent,
  type TokenProb,
  type ToolRequest,
  type WireMessage,
  type WireToolCall
} from '@shared/types'
import type { RagSource } from '@shared/rag'
import type { InstanceManager } from '../engine/instances'
import { ownerOf } from '../engine/promptCache'
import { parseChatAdapters } from '../settings/schema'
import { countBody } from '../remote/ninferApi'
import { withSupportedEffort } from '../server/requestFixes'
import { fitToContext, IMAGE_TOKENS, imageCount, textOf, type ContextApi } from './context'
import { errorCodeFromBody, errorFromBody, interpretChunk, SseParser, statsFromTimings, statsFromUsage, ToolCallAccumulator, type ChunkUsage } from './sse'
import { jsonifyToolCallArgs, templateStringifiesArgs } from './toolArgs'

type UseBy = 'window' | 'api' | 'phone'

/** True while any model running on this PC is answering something (a chat reply, an API request, a tool turn, a Writing job). */
export function localModelInUse(instances: Pick<InstanceManager, 'list' | 'usersOf'>): boolean {
  return instances.list().some((i) => isLocalInstance(i) && instances.usersOf(i.instanceId) > 0)
}

/** Streamed text is sent to the renderer at most this often (one IPC message per token is wasteful). */
const DELTA_FLUSH_MS = 30

/**
 * Collects streamed text and sends it in batches. Anything else sent for the same request goes
 * through `before()` first so the renderer still sees events in order.
 */
export class DeltaBatcher {
  private content = ''
  private reasoning = ''
  private timer: ReturnType<typeof setTimeout> | null = null

  constructor(
    private readonly emit: (content: string, reasoning: string) => void,
    private readonly intervalMs = DELTA_FLUSH_MS
  ) {}

  push(content: string | undefined, reasoning: string | undefined): void {
    if (content) this.content += content
    if (reasoning) this.reasoning += reasoning
    this.timer ??= setTimeout(() => this.flush(), this.intervalMs)
  }

  flush(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    if (!this.content && !this.reasoning) return
    const { content, reasoning } = this
    this.content = ''
    this.reasoning = ''
    this.emit(content, reasoning)
  }
}

function hashOf(text: string): string {
  return createHash('sha1').update(text).digest('hex')
}

/** Message token counts remembered per loaded instance, so a long chat isn't re-tokenized every round. */
const COUNT_CACHE_SIZE = 4000
/** /tokenize requests in flight at once per instance; a long chat would otherwise send hundreds together. */
const TOKENIZE_CONCURRENCY = 4

/**
 * How long a count may take: 15 s, plus 5 s for every 20,000 characters, at most 2 minutes. A long prompt (a guided
 * scene draft fills the context) can take the server longer than 15 s to template and tokenize.
 */
export const countTimeoutMs = (chars: number): number => Math.min(120_000, 15_000 + Math.ceil(Math.max(0, chars) / 20_000) * 5_000)

/** Tokens a message costs in the template beyond its text (role markers, separators); generous on purpose. */
const TEMPLATE_TOKENS_PER_MESSAGE = 16

/**
 * A count without the template: each message's text counted by the model's tokenizer, plus a margin per message,
 * images and tool definitions. Null when even the text cannot be counted.
 */
export async function roughConversationTokens(messages: WireMessage[], api: ContextApi): Promise<number | null> {
  let total = 64
  for (const m of messages) {
    const n = await api.countText(textOf(m)).catch(() => null)
    if (n === null) return null
    total += n + TEMPLATE_TOKENS_PER_MESSAGE + imageCount(m) * IMAGE_TOKENS
  }
  return total + ((await api.countTools?.().catch(() => 0)) ?? 0)
}
/** Longest a model stays held between tool rounds without hearing from the renderer. */
const TURN_HOLD_MAX_MS = 30 * 60_000

/** Chats whose instance is remembered (see ChatRequest.sessionKey). */
const SESSION_MEMORY = 500

/** The connection to the server broke; says nothing about the model. */
class TransportError extends Error {}

/** An error OpenRouter's side reported, with the code of its error body (CloudErrorKind); never a transport error. */
class CloudRequestError extends Error {
  constructor(
    message: string,
    readonly code: string | undefined
  ) {
    super(message)
  }
}

const TRANSPORT_CODES = new Set(['ECONNRESET', 'ECONNREFUSED', 'ECONNABORTED', 'EPIPE', 'ETIMEDOUT', 'UND_ERR_SOCKET', 'UND_ERR_CLOSED', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_BODY_TIMEOUT'])

/** A failed fetch or a stream cut off in the middle (node reports both as a TypeError, with the socket error as its cause). */
export function isTransportError(err: unknown): boolean {
  if (err instanceof TransportError) return true
  if (!(err instanceof Error)) return false
  const code = (err as { code?: string }).code ?? (err.cause as { code?: string } | undefined)?.code
  if (code && TRANSPORT_CODES.has(code)) return true
  return err instanceof TypeError && /fetch failed|terminated|network|socket|closed|reset/i.test(err.message)
}

type Limiter = <T>(task: () => Promise<T>) => Promise<T>

/** Runs at most `n` tasks at once; the rest wait their turn. */
export function limiter(n: number): Limiter {
  let running = 0
  const waiting: (() => void)[] = []
  return async (task) => {
    if (running < n) running++
    else await new Promise<void>((r) => waiting.push(r))
    try {
      return await task()
    } finally {
      // Hand the slot straight to the next task, so a newcomer can't slip in between.
      const next = waiting.shift()
      if (next) next()
      else running--
    }
  }
}

/**
 * logit_bias entries that discourage each word, with and without a leading space (llama-server biases
 * every token of a string key). Empty and duplicate entries are skipped; strength 0 sends nothing.
 */
export function avoidWordsBias(words: string[], strength: number): [string, number][] {
  if (!(strength > 0)) return []
  const out: [string, number][] = []
  const seen = new Set<string>()
  for (const raw of words) {
    const w = raw.trim()
    if (!w) continue
    for (const key of [w, ' ' + w]) {
      if (seen.has(key)) continue
      seen.add(key)
      out.push([key, -strength])
    }
  }
  return out
}

/** The first sampler fields of every request (always sent). */
function baseSamplerFields(s: SamplingParams): Record<string, unknown> {
  return {
    temperature: s.temperature,
    top_k: s.topK,
    top_p: s.topP,
    min_p: s.minP,
    repeat_penalty: s.repeatPenalty,
    presence_penalty: s.presencePenalty,
    frequency_penalty: s.frequencyPenalty
  }
}

/** Fiction samplers and avoided words: only sent when on, so requests of people who never touch them stay as they were. */
function extraSamplerFields(s: SamplingParams): Record<string, unknown> {
  const body: Record<string, unknown> = {}
  if (s.dryMultiplier > 0) {
    body.dry_multiplier = s.dryMultiplier
    body.dry_base = s.dryBase
    body.dry_allowed_length = s.dryAllowedLength
    // -1 (the whole context) is llama-server's default, and some builds refuse it ("must be between 0 <= value"),
    // which failed every request with DRY on: leave it out then.
    if (s.dryPenaltyLastN >= 0) body.dry_penalty_last_n = s.dryPenaltyLastN
    if (s.drySequenceBreakers.length) body.dry_sequence_breakers = s.drySequenceBreakers
  }
  if (s.xtcProbability > 0) {
    body.xtc_probability = s.xtcProbability
    body.xtc_threshold = s.xtcThreshold
  }
  const bias = avoidWordsBias(s.avoidWords, s.avoidStrength)
  if (bias.length) body.logit_bias = bias
  return body
}

/** The thinking fields of a request: whether thinking is on, and how much of it. */
function thinkingFields(s: SamplingParams, disableThinking: boolean): Record<string, unknown> {
  const body: Record<string, unknown> = {}
  const thinking = disableThinking ? 'off' : s.thinking
  if (thinking !== 'auto') body.chat_template_kwargs = { enable_thinking: thinking === 'on' }
  // A server started with --reasoning-effort puts that level into every request's template kwargs, and templates
  // such as Qwen4's raise "Conflicting thinking settings" when enable_thinking is false next to it. llama-server
  // treats a body reasoning_effort of "none" as thinking off and drops the level from the kwargs; older builds ignore it.
  if (thinking === 'off') body.reasoning_effort = 'none'
  if (thinking !== 'off') {
    if (s.reasoningEffort !== 'default') body.reasoning_effort = s.reasoningEffort
    if (s.thinkingBudget !== null) body.thinking_budget_tokens = s.thinkingBudget
    if (s.thinkingBudget !== null && s.thinkingBudgetMessage.trim()) body.reasoning_budget_message = s.thinkingBudgetMessage
  }
  return body
}

/**
 * The request fields a sampling gives, apart from what belongs to one request or one chat (the model, messages,
 * streaming, JSON schema, reply length, stop words, seed, adapter strengths). The chat request is built from these, and
 * the API server shows them for a mode's own sampling, so the two cannot drift.
 */
export function samplingRequestFields(s: SamplingParams, disableThinking = false): { sampling: Record<string, unknown>; thinking: Record<string, unknown> } {
  return { sampling: { ...baseSamplerFields(s), ...extraSamplerFields(s) }, thinking: thinkingFields(s, disableThinking) }
}

export function buildRequestBody(
  alias: string,
  messages: WireMessage[],
  s: SamplingParams,
  disableThinking = false,
  lora: { id: number; scale: number }[] | null = null
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model: alias,
    messages,
    stream: true,
    return_progress: true,
    ...baseSamplerFields(s)
  }
  // Adapter strengths for this request only; llama-server runs the adapters it leaves out at 0.
  if (lora) body.lora = lora
  if (s.maxTokens !== null) body.max_tokens = s.maxTokens
  if (s.stop.length) body.stop = s.stop
  if (s.seed !== null) body.seed = s.seed
  Object.assign(body, extraSamplerFields(s), thinkingFields(s, disableThinking))
  if (s.jsonSchema.trim()) {
    body.response_format = { type: 'json_schema', json_schema: { name: 'output', schema: JSON.parse(s.jsonSchema) } }
  }
  return body
}

/**
 * Asks llama-server for each token's probability and its `top` likeliest picks (clamped to 1..20). Nothing for an
 * OpenRouter model or a request with tools: llama-server does not stream probabilities alongside tool calls.
 */
export function addTokenProbs(body: Record<string, unknown>, top: number | undefined, cloud: boolean): boolean {
  if (!top || cloud || body.tools) return false
  body.logprobs = true
  body.top_logprobs = Math.max(1, Math.min(20, Math.round(top)))
  return true
}

export interface ToolSet {
  defs: unknown[]
  /** Extra system-prompt text (the on-demand tool catalog). */
  note?: string
}

/** The tools of one request: what the prompt lists, and what the server accepts calls for. */
interface ToolPlan {
  /** Listed in the prompt: the request's tools, or the template's override when `override` is set. */
  defs: unknown[]
  note?: string
  /** The request's tools: the server's parser and grammar accept calls to these. */
  accepted: unknown[]
  /** `defs` go to the template in chat_template_kwargs.tools, because `accepted` has more. */
  override: boolean
  /** The server cannot override the template: everything is listed at the start, as before 0.84.0. */
  fallback: boolean
}

const defName = (d: unknown): string => (d as { function?: { name?: string } }).function?.name ?? ''

/** Rough tokens of one tool definition, counted the way toolTokens counts a tool. */
const defTokens = (d: unknown): number => {
  const f = (d as { function?: { name?: string; description?: string; parameters?: unknown } }).function ?? {}
  return Math.ceil(JSON.stringify({ name: f.name, description: f.description, parameters: f.parameters }).length / 3.5)
}

/** The default budget for the list at the start when a step that described tools was trimmed. */
const DEFAULT_TOOL_BUDGET = 6000

/** Appends `note` to the leading system message, or adds one. */
/** The last user message's text (what the document search looks for). */
export function lastUserText(messages: WireMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) if (messages[i].role === 'user') return textOf(messages[i])
  return ''
}

/** Puts the document block in front of the last user message's text (0.80.0). */
export function withRagBlock(messages: WireMessage[], block: string): WireMessage[] {
  if (!block) return messages
  let i = messages.length - 1
  while (i >= 0 && messages[i].role !== 'user') i--
  if (i < 0) return messages
  const m = messages[i]
  const content: WireMessage['content'] =
    typeof m.content === 'string'
      ? `${block}${m.content}`
      : [{ type: 'text', text: block }, ...m.content]
  return [...messages.slice(0, i), { ...m, content }, ...messages.slice(i + 1)]
}

/** Finds document chunks for a request: the block to add and the sources to show (empty when none), with a `note` when folders could not be searched. */
export type RagRetriever = (folderIds: string[], query: string, cloud: boolean, signal: AbortSignal) => Promise<{ block: string; sources: RagSource[]; note?: string }>

export function withSystemNote(messages: WireMessage[], note: string | undefined): WireMessage[] {
  if (!note) return messages
  const first = messages[0]
  if (first?.role === 'system' && typeof first.content === 'string') {
    return [{ ...first, content: `${first.content}\n\n${note}` }, ...messages.slice(1)]
  }
  return [{ role: 'system', content: note }, ...messages]
}

/** One model round of an RE session, as recorded for training data. */
export interface RecordedRound {
  requestId: string
  at: number
  model: string
  /** Exactly what llama-server received (after the tool note, context fitting and argument fixes). */
  messages: WireMessage[]
  /** What the prompt lists. */
  tools: unknown[]
  /** Every definition the model could call, when that is more than `tools` (tools described in the chat). */
  offered?: unknown[]
  /** The context was trimmed to fit, so `messages` lacks part of the session. */
  trimmed: boolean
  response: {
    content: string
    reasoning: string
    toolCalls: WireToolCall[]
    finishReason?: string
  }
}

export type RoundRecorder = (conversationId: string, round: RecordedRound) => void

/** Streams chat completions from a loaded instance and forwards them to the renderer. */
export class ChatService {
  private active = new Map<string, AbortController>()

  /** True while any chat request is running (the window's, the API's or a phone job's). */
  get busy(): boolean {
    return this.active.size > 0
  }
  /** Releases for models kept in use between tool rounds, by the request that asked for the tools. */
  private turnHolds = new Map<string, () => void>()

  constructor(
    private readonly instances: InstanceManager,
    private readonly send: (event: StreamEvent) => void,
    /** Tool definitions (and, in on-demand mode, a system note) for a request's tool selection. */
    private readonly getTools: (req: ToolRequest) => ToolSet = () => ({ defs: [] }),
    /** Receives finished rounds of requests that ask to be recorded (RE sessions). */
    private readonly recorder?: RoundRecorder
  ) {}

  /** Per loaded instance: does its chat template print tool-call arguments in Python form? */
  private argQuirk = new Map<string, Promise<boolean>>()

  /** Per loaded instance: does it print chat_template_kwargs.tools in place of the request's tools? */
  private toolsOverride = new Map<string, Promise<boolean>>()

  /** Drops what was cached for an instance that has been unloaded. */
  forget(instanceId: string): void {
    this.argQuirk.delete(instanceId)
    this.toolsOverride.delete(instanceId)
    this.toolTokenCache.delete(instanceId)
    this.countCache.delete(instanceId)
    this.tokenizeLimits.delete(instanceId)
  }

  private countCache = new Map<string, Map<string, Promise<number | null>>>()
  private tokenizeLimits = new Map<string, Limiter>()
  private rag: RagRetriever | null = null

  /** Document folders (0.80.0): set once at start-up. */
  setRagRetriever(r: RagRetriever): void {
    this.rag = r
  }

  /** Token count of `text` on an instance, remembered (least recently used goes first). */
  private cachedCount(instanceId: string, text: string, count: () => Promise<number | null>): Promise<number | null> {
    let cache = this.countCache.get(instanceId)
    if (!cache) this.countCache.set(instanceId, (cache = new Map()))
    const key = hashOf(text)
    const hit = cache.get(key)
    if (hit) {
      cache.delete(key)
      cache.set(key, hit)
      return hit
    }
    const p: Promise<number | null> = count().then((n) => {
      // Failures aren't remembered; the next round asks again.
      if (n === null && cache.get(key) === p) cache.delete(key)
      return n
    })
    cache.set(key, p)
    if (cache.size > COUNT_CACHE_SIZE) cache.delete(cache.keys().next().value!)
    return p
  }

  private stringifiesArgs(instance: LoadedInstance): Promise<boolean> {
    let p = this.argQuirk.get(instance.instanceId)
    if (!p) {
      // OpenRouter has no chat template to ask about; the adapter takes JSON arguments as they are. NInfer has no /props
      // and renders tool calls itself.
      if (instance.cloud || instance.remoteEngine === 'ninfer') return Promise.resolve(false)
      const mine: Promise<boolean> = fetch(`${this.instances.baseUrl(instance)}/props`, { signal: AbortSignal.timeout(10000) })
        .then(async (r) => {
          if (r.ok) return templateStringifiesArgs(((await r.json()) as { chat_template?: string }).chat_template)
          // A failed lookup is not remembered, so the next round asks again.
          if (this.argQuirk.get(instance.instanceId) === mine) this.argQuirk.delete(instance.instanceId)
          return false
        })
        .catch(() => {
          if (this.argQuirk.get(instance.instanceId) === mine) this.argQuirk.delete(instance.instanceId)
          return false
        })
      p = mine
      this.argQuirk.set(instance.instanceId, p)
    }
    return p
  }

  private toolSet(req: ToolRequest | null | undefined): ToolSet {
    return req ? this.getTools(req) : { defs: [] }
  }

  /**
   * Asks the server once whether chat_template_kwargs.tools replaces the tools the template prints: a template request with
   * one tool in `tools` and another in the kwargs must print only the second. A failed answer is not remembered.
   */
  private templateOverridesTools(instance: LoadedInstance, by: UseBy): Promise<boolean> {
    // NInfer has no /apply-template to ask, and takes the tools of a request only from `tools`.
    if (instance.remoteEngine === 'ninfer') return Promise.resolve(false)
    let p = this.toolsOverride.get(instance.instanceId)
    if (!p) {
      const probe = (name: string): unknown => ({ type: 'function', function: { name, description: 'probe', parameters: { type: 'object', properties: {} } } })
      const forget = (): void => {
        if (this.toolsOverride.get(instance.instanceId) === mine) this.toolsOverride.delete(instance.instanceId)
      }
      const mine: Promise<boolean> = this.instances
        .fetch(instance, '/apply-template', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], tools: [probe('rulz_probe_listed')], chat_template_kwargs: { tools: [probe('rulz_probe_override')] } }),
          signal: AbortSignal.timeout(15000)
        }, by)
        .then(async (r) => {
          const prompt = r.ok ? ((await r.json()) as { prompt?: unknown }).prompt : undefined
          if (typeof prompt !== 'string') {
            forget()
            return false
          }
          return prompt.includes('rulz_probe_override') && !prompt.includes('rulz_probe_listed')
        })
        .catch(() => {
          forget()
          return false
        })
      p = mine
      this.toolsOverride.set(instance.instanceId, p)
    }
    return p
  }

  /**
   * Dynamic mode on a model run by llama-server: `listed` are the tools the prompt lists at the start, `described` the tools
   * the chat describes in its load results. The server accepts calls to both, so when they differ the prompt's list goes to
   * the template as an override and the request's tools hold everything.
   */
  private async dynamicPlan(instance: LoadedInstance, tr: ToolRequest, listed: string[], described: ReadonlySet<string>, by: UseBy): Promise<ToolPlan> {
    const prompt = this.getTools({ ...tr, active: listed, describing: true })
    const all = this.getTools({ ...tr, active: [...new Set([...listed, ...described])], describing: true })
    const inPrompt = new Set(prompt.defs.map(defName))
    if (all.defs.length === prompt.defs.length && all.defs.every((d) => inPrompt.has(defName(d)))) {
      return { defs: prompt.defs, note: prompt.note, accepted: prompt.defs, override: false, fallback: false }
    }
    if (!(await this.templateOverridesTools(instance, by))) return { defs: all.defs, note: all.note, accepted: all.defs, override: false, fallback: true }
    return { defs: prompt.defs, note: prompt.note, accepted: all.defs, override: true, fallback: false }
  }

  /** The tools of a request, worked out from the messages that are sent. */
  private async toolsFor(
    instance: LoadedInstance,
    tr: ToolRequest | null | undefined,
    messages: WireMessage[],
    by: UseBy
  ): Promise<{ plan: ToolPlan; dynamic: boolean; described: Set<string>; base: string[] }> {
    if (!tr || tr.mode !== 'dynamic' || instance.cloud) {
      const set = this.toolSet(tr)
      return { plan: { defs: set.defs, note: set.note, accepted: set.defs, override: false, fallback: false }, dynamic: false, described: new Set(), base: [] }
    }
    const described = describedTools(messages)
    // The tools the chat describes are not listed at the start; the rest of the loaded ones are.
    const base = tr.active.filter((n) => !described.has(n))
    return { plan: await this.dynamicPlan(instance, tr, base, described, by), dynamic: true, described, base }
  }

  /**
   * The tools to list at the start once descriptions were trimmed away: of `pool` (the listed tools and the ones that lost
   * their description), the most recently used that fit the tool budget, and always at least the last one used. So a tool
   * the model has just loaded or called is always in the list.
   */
  private listWithinBudget(tr: ToolRequest, pool: ReadonlySet<string>): string[] {
    const names = tr.active.filter((n) => pool.has(n))
    const sizes = new Map(this.getTools({ ...tr, active: names, describing: true }).defs.map((d) => [defName(d), defTokens(d)] as const))
    const listed = new Set<string>()
    let used = 0
    for (const n of [...names].reverse()) {
      const size = sizes.get(n)
      if (size === undefined || (listed.size && used + size > (tr.budget ?? DEFAULT_TOOL_BUDGET))) continue
      used += size
      listed.add(n)
    }
    return names.filter((n) => listed.has(n))
  }

  /**
   * Keeps a model in use between tool rounds: the renderer runs the tools and may wait on the
   * user's approval, and an idle-unload then would force a full reload for the next round. The
   * renderer calls releaseTurn once the next round has started or the turn ended; the timer
   * covers a renderer that never does (reloaded mid-turn).
   */
  private holdTurn(requestId: string, release: () => void): void {
    let timer: ReturnType<typeof setTimeout> | undefined
    const done = (): void => {
      clearTimeout(timer)
      this.turnHolds.delete(requestId)
      release()
    }
    timer = setTimeout(done, TURN_HOLD_MAX_MS)
    timer.unref?.()
    this.turnHolds.set(requestId, done)
  }

  releaseTurn(requestId: string): void {
    this.turnHolds.get(requestId)?.()
  }

  abort(requestId: string): void {
    this.active.get(requestId)?.abort()
  }

  /** Token count of the tool definitions sent with each request: per instance, by hash of the tool set. */
  private toolTokenCache = new Map<string, Map<string, number>>()

  /**
   * `tools` are the definitions sent with the request; they take context space too. `signal` ends the counts: a
   * conversation count then throws, so that Stop does not wait for a slow server.
   */
  contextApi(instance: LoadedInstance, tools: unknown[] = [], by: UseBy = 'window', signal?: AbortSignal): ContextApi {
    const until = (chars: number): AbortSignal => {
      const timeout = AbortSignal.timeout(countTimeoutMs(chars))
      return signal ? AbortSignal.any([signal, timeout]) : timeout
    }
    const limit = this.tokenizeLimits.get(instance.instanceId) ?? limiter(TOKENIZE_CONCURRENCY)
    this.tokenizeLimits.set(instance.instanceId, limit)
    const tokenize = (content: string): Promise<number | null> =>
      limit(async () => {
        signal?.throwIfAborted()
        const res = await this.instances.fetch(instance, '/tokenize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content, add_special: true }),
          signal: until(content.length)
        }, by)
        if (!res.ok) return null
        const j = (await res.json()) as { tokens?: unknown[] }
        return j.tokens?.length ?? null
      })
    const toolTokens = async (): Promise<number> => {
      if (!tools.length) return 0
      const json = JSON.stringify(tools)
      const key = hashOf(json)
      let perInstance = this.toolTokenCache.get(instance.instanceId)
      if (!perInstance) this.toolTokenCache.set(instance.instanceId, (perInstance = new Map()))
      let n = perInstance.get(key)
      if (n === undefined) {
        n = (await tokenize(json).catch(() => null)) ?? Math.ceil(json.length / 3)
        // A stopped count is not remembered as the rough one.
        signal?.throwIfAborted()
        perInstance.set(key, n)
      }
      return n
    }
    return {
      countTools: toolTokens,
      countText: (text) => this.cachedCount(instance.instanceId, text, () => tokenize(text).catch(() => null)),
      countConversation: async (messages) => {
        try {
          // Images are replaced by a placeholder for counting; /apply-template only needs text.
          // Tool messages are counted as plain text so templates without tool support still apply.
          const textOnly = messages.map((m) => ({ role: m.role === 'tool' ? 'user' : m.role, content: textOf(m) }))
          const extra = messages.reduce((a, m) => a + imageCount(m) * IMAGE_TOKENS, 0)
          if (instance.remoteEngine === 'ninfer') {
            // NInfer counts a whole conversation with its own template (it has no /apply-template).
            const body = countBody(instance.modelName, textOnly)
            const n = body
              ? await this.instances.fetch(instance, '/v1/messages/count_tokens', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify(body),
                  signal: until(textOnly.reduce((a, m) => a + m.content.length, 0))
                }, by).then(async (r) => (r.ok ? ((await r.json()) as { input_tokens?: unknown }).input_tokens : null))
              : await tokenize(textOnly.map((m) => m.content).join('\n\n'))
            if (typeof n !== 'number' || !Number.isFinite(n)) return null
            return n + extra + (await toolTokens())
          }
          const res = await this.instances.fetch(instance, '/apply-template', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ messages: textOnly }),
            signal: until(textOnly.reduce((a, m) => a + m.content.length, 0))
          }, by)
          if (!res.ok) return null
          const { prompt } = (await res.json()) as { prompt?: string }
          if (typeof prompt !== 'string') return null
          const n = await tokenize(prompt)
          if (n === null) return null
          return n + extra + (await toolTokens())
        } catch {
          signal?.throwIfAborted()
          return null
        }
      }
    }
  }

  /**
   * The instance a request runs on: the pinned one (it must be ready), else the one this session used last while it
   * is ready, else the best ready one (docs/vast-design.md, section 7). A model may be loaded on several rentals.
   */
  private instanceFor(modelId: string, instanceId?: string, sessionKey?: string): LoadedInstance | undefined {
    if (instanceId) {
      const pinned = this.instances.get(instanceId)
      return pinned && pinned.status === 'ready' && pinned.modelId === modelId ? pinned : undefined
    }
    const inst = this.instances.readyFor(modelId, sessionKey ? this.sessions.get(sessionKey) : undefined)
    if (inst && sessionKey) {
      this.sessions.delete(sessionKey)
      this.sessions.set(sessionKey, inst.instanceId)
      if (this.sessions.size > SESSION_MEMORY) this.sessions.delete(this.sessions.keys().next().value!)
    }
    return inst
  }

  /** Session key → the instance its last request used (least recently used goes first). */
  private sessions = new Map<string, string>()

  async countTokens(modelId: string, messages: WireMessage[], tools: ToolRequest | null = null, instanceId?: string, by: UseBy = 'window'): Promise<number | null> {
    const inst = instanceId ? this.instanceFor(modelId, instanceId) : this.instances.readyFor(modelId)
    if (!inst) return null
    const { plan } = await this.toolsFor(inst, tools, messages, by)
    return this.contextApi(inst, plan.defs, by).countConversation(withSystemNote(messages, plan.note))
  }

  /** Token count of plain text on the loaded model (cached per instance); null if it can't count. */
  async countText(modelId: string, text: string, instanceId?: string, by: UseBy = 'window'): Promise<number | null> {
    const inst = instanceId ? this.instanceFor(modelId, instanceId) : this.instances.readyFor(modelId)
    if (!inst) return null
    return this.contextApi(inst, [], by).countText(text)
  }

  /** `by` says who asked, so a rental can tell its owner what keeps it running. */
  async start(req: ChatRequest, by: UseBy = 'window'): Promise<void> {
    const { requestId } = req
    const ctrl = new AbortController()
    this.active.set(requestId, ctrl)
    const t0 = performance.now()
    let firstTokenAt: number | null = null
    let reasoningStart: number | null = null
    let reasoningEnd: number | null = null
    let finishReason: string | undefined
    let stats: GenerationStats = {}
    let predicted = 0
    // The whole reply, for recording.
    let fullContent = ''
    let fullReasoning = ''
    // Each answer token's probability, when the request asked for them (at most TOKEN_PROBS_MAX).
    let probs: TokenProb[] | undefined
    // The document chunks added to this request (0.80.0).
    let ragSources: RagSource[] | undefined
    let ragNote: string | undefined
    const deltas = new DeltaBatcher((content, reasoning) =>
      this.send({ type: 'delta', requestId, content: content || undefined, reasoning: reasoning || undefined })
    )
    let release: (() => void) | undefined
    let inst: LoadedInstance | undefined
    // Fast resume: tells the instance how long the prompt and reply were, once the request has ended.
    let promptEnded: ((tokens?: number) => void) | undefined
    // The instance this chat was pinned to is gone: the connection to it is what failed, not the model.
    let pinnedGone = false

    try {
      inst = this.instanceFor(req.modelId, req.instanceId, req.sessionKey)
      if (!inst) {
        pinnedGone = !!req.instanceId
        throw new Error(req.instanceId ? 'The instance this chat was using is not available any more.' : 'The model for this chat is not loaded.')
      }
      // Marks the model in use, so the API server's idle-unload leaves it alone while this reply runs.
      release = this.instances.acquire(inst.instanceId, by, req.prefitted ? 'writing' : 'chat')
      stats.modelName = inst.modelName

      const server = inst
      // On a model run by llama-server in on-demand mode, tools loaded in the chat are described in the load results, not in
      // the list at the start: the list is worked out from the messages that are sent.
      const first = await this.toolsFor(server, req.tools, req.messages, by)
      let plan = first.plan
      let ragBlock = ''
      // Document folders: the chunks go in front of the last user message, before the context fitting, which keeps
      // that message whole.
      if (req.rag?.folderIds.length && this.rag) {
        const found = await this.rag(req.rag.folderIds, lastUserText(withSystemNote(req.messages, plan.note)), !!inst.cloud, ctrl.signal)
        ragBlock = found.block
        if (found.sources.length) ragSources = found.sources
        ragNote = found.note
      }
      const build = (p: ToolPlan): WireMessage[] => withRagBlock(withSystemNote(req.messages, p.note), ragBlock)
      let messages = build(plan)
      let trimmed = false
      if (inst.contextLength) {
        const contextLength = inst.contextLength
        // Room kept for the reply; capped so a large max-tokens setting can't crowd out the whole chat.
        const reserve = Math.min(req.sampling.maxTokens ?? Math.min(2048, Math.floor(contextLength / 4)), Math.floor(contextLength / 3))
        const fit = async (p: ToolPlan, sent: WireMessage[]): Promise<WireMessage[]> => {
          const api = this.contextApi(server, p.defs, by, ctrl.signal)
          // Tool definitions are resent with every message; if they alone eat most of the context,
          // no amount of trimming the chat helps, so say so plainly.
          const toolTokens = await api.countTools!()
          if (toolTokens > contextLength * 0.6) {
            throw new Error(
              `The enabled MCP tools take about ${toolTokens.toLocaleString()} tokens of descriptions, more than this model's ` +
                `${contextLength.toLocaleString()}-token context can hold alongside the chat. On the MCP Tools page, set Tool loading ` +
                'to "On demand" or "Auto", or disable some tools; or load the model with a larger context.'
            )
          }
          if (req.prefitted) {
            // The caller assembled the request to fit (Writing mode): never trim it, fail clearly instead.
            const max = req.sampling.maxTokens ?? reserve
            // The exact count (template applied); when the server cannot give it (a large prompt can be slow to template,
            // or the template refuses the counting request), the messages' own text plus a margin for the template.
            const used = (await api.countConversation(sent)) ?? (await roughConversationTokens(sent, api))
            if (used === null) throw new Error("Could not count the request's tokens (the model's server did not answer the count), so it was not sent.")
            if (used + max > contextLength) {
              throw new Error(`The request is larger than the model's context (${(used + max).toLocaleString()} of ${contextLength.toLocaleString()} tokens).`)
            }
            return sent
          }
          const fitted = await fitToContext(sent, contextLength, reserve, req.overflow, api)
          // Stopped while single messages were counted: those counts only come back as unknown.
          ctrl.signal.throwIfAborted()
          return fitted
        }
        let fitted = await fit(plan, messages)
        const tr = req.tools
        if (first.dynamic && tr && !plan.fallback && fitted !== messages) {
          // Fitting may drop the step that described a tool. Those tools go back to the list at the start, as far as the
          // tool budget allows, and the chat is fitted again with that list. The longer list can push out another
          // description, so this repeats until none is lost; every round adds a tool to the pool, so it ends.
          const pool = new Set(first.base)
          let listed = first.base
          let kept = describedTools(fitted)
          for (;;) {
            const lost = tr.active.filter((n) => first.described.has(n) && !kept.has(n) && !pool.has(n))
            if (!lost.length) break
            for (const n of lost) pool.add(n)
            listed = this.listWithinBudget(tr, pool)
            plan = await this.dynamicPlan(server, tr, listed, kept, by)
            messages = build(plan)
            fitted = await fit(plan, messages)
            kept = describedTools(fitted)
          }
          // What the server accepts calls for follows what is still described.
          plan = await this.dynamicPlan(server, tr, listed, kept, by)
        }
        trimmed = fitted !== messages
        messages = fitted
      }
      const tools = plan.defs

      // Some templates print earlier tool arguments as Python lists; send them as JSON text instead
      // so the model keeps writing JSON the server can parse.
      if (messages.some((m) => m.tool_calls?.length) && (await this.stringifiesArgs(inst))) {
        messages = jsonifyToolCallArgs(messages)
      }

      const built = buildRequestBody(inst.modelName, messages, req.sampling, req.disableThinking, requestLora(inst.adapters ?? [], parseChatAdapters(req.adapters)))
      // An effort level the model's template refuses is answered with an error, so the nearest level it has is sent.
      const body = (inst.cloud ? null : withSupportedEffort('/v1/chat/completions', built, inst.effort))?.json ?? built
      if (plan.accepted.length) body.tools = plan.accepted
      // The prompt lists fewer tools than the server accepts: the template prints this list instead of the request's.
      if (plan.override) body.chat_template_kwargs = { ...(body.chat_template_kwargs as Record<string, unknown> | undefined), tools: plan.defs }
      if (addTokenProbs(body, req.tokenProbs, !!inst.cloud)) probs = []
      // Who the text belongs to is on disk before the server gets it, so it can always be deleted with the chat.
      promptEnded = await this.instances.trackPrompt?.(inst.instanceId, ownerOf(req.resumeKey))
      const res = await this.instances.fetch(inst, '/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: ctrl.signal
      }, by)
      if (!res.ok || !res.body) {
        const text = await res.text()
        if (inst.cloud) throw new CloudRequestError(errorFromBody(res.status, text), errorCodeFromBody(text))
        throw new Error(errorFromBody(res.status, text))
      }

      const parser = new SseParser()
      const toolCalls = new ToolCallAccumulator()
      const decoder = new TextDecoder()
      const reader = res.body.getReader()
      let sawDone = false
      let usage: ChunkUsage | undefined
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        for (const data of parser.push(decoder.decode(value, { stream: true }))) {
          if (data === '[DONE]') {
            sawDone = true
            continue
          }
          let json: unknown
          try {
            json = JSON.parse(data)
          } catch {
            continue
          }
          const c = interpretChunk(json)
          if (c.error) throw inst.cloud ? new CloudRequestError(c.error, c.errorCode) : new Error(c.error)
          if (c.progress) {
            deltas.flush()
            this.send({ type: 'progress', requestId, ...c.progress })
          }
          if (c.reasoning || c.content) {
            const now = performance.now()
            firstTokenAt ??= now
            if (c.reasoning) reasoningStart ??= now
            if (c.content && reasoningStart !== null) reasoningEnd ??= now
            predicted++
            if (c.content) fullContent += c.content
            if (c.reasoning) fullReasoning += c.reasoning
            deltas.push(c.content, c.reasoning)
          }
          if (probs && c.probs && probs.length < TOKEN_PROBS_MAX) probs.push(...c.probs.slice(0, TOKEN_PROBS_MAX - probs.length))
          if (c.toolCalls) {
            firstTokenAt ??= performance.now()
            toolCalls.push(c.toolCalls)
          }
          if (c.finishReason) finishReason = c.finishReason
          if (c.timings) stats = statsFromTimings(c.timings, stats)
          // OpenRouter's usage is read, and Basalt's when its engine measured no times: a local server's own timings are
          // what its stats come from, and Basalt sends both in the same chunk.
          if (c.usage && (inst.cloud || (isBasalt(inst) && !c.timings))) usage = c.usage
        }
      }
      // A stream that just stops, with no finish reason and no [DONE], is a tunnel that broke mid-answer. On this PC
      // that has always ended as a done event, and stays so.
      if (inst.host && !finishReason && !sawDone && !ctrl.signal.aborted) {
        throw new TransportError(`The connection to ${inst.host.label} broke while the model was answering.`)
      }
      // A cloud answer that just stops is broken off. Not a transport error (nothing can be retried for free) and not fatal.
      if (inst.cloud && !finishReason && !sawDone && !ctrl.signal.aborted) throw new CloudRequestError('The answer from OpenRouter broke off.', undefined)
      if (usage) {
        const genSeconds = firstTokenAt !== null ? (performance.now() - firstTokenAt) / 1000 : 0
        stats = statsFromUsage(usage, stats, genSeconds)
      }
      const calls = toolCalls.result()
      if (req.record && this.recorder) {
        try {
          this.recorder(req.record.conversationId, {
            requestId,
            at: Date.now(),
            // An OpenRouter model is recorded under its whole id, as the API server does.
            model: inst.cloud ? inst.modelId : inst.modelName,
            messages,
            tools,
            ...(plan.override ? { offered: plan.accepted } : {}),
            trimmed,
            response: { content: fullContent, reasoning: fullReasoning, toolCalls: calls, finishReason }
          })
        } catch (err) {
          // Recording is a side job; it must never fail the reply.
          console.error('Could not record the RE round:', err)
        }
      }
      if (calls.length && release) {
        // The turn goes on after the tools run, so the model stays in use until then.
        this.holdTurn(requestId, release)
        release = undefined
      }
      deltas.flush()
      this.send({
        type: 'done',
        requestId,
        stats: this.finalStats(stats, t0, firstTokenAt, predicted, finishReason),
        reasoningMs: reasoningMs(),
        toolCalls: calls.length ? calls : undefined,
        ...(probs?.length ? { tokenProbs: probs } : {}),
        ...(ragSources ? { ragSources } : {}),
        ...(ragNote ? { ragNote } : {})
      })
    } catch (err) {
      deltas.flush()
      const final = this.finalStats(stats, t0, firstTokenAt, predicted, ctrl.signal.aborted ? 'stopped' : 'error')
      if (ctrl.signal.aborted) this.send({ type: 'done', requestId, stats: final, reasoningMs: reasoningMs(), ...(probs?.length ? { tokenProbs: probs } : {}), ...(ragSources ? { ragSources } : {}), ...(ragNote ? { ragNote } : {}) })
      else {
        // Only for rentals (and a pinned instance that vanished): this PC's server dying is reported as it always was.
        const now = inst ? this.instances.get(inst.instanceId) : undefined
        const transport = pinnedGone || (!!inst?.host && (isTransportError(err) || !now || !!now.reconnecting))
        const message = (err as Error).message
        const error = transport && inst?.host && !(err instanceof TransportError) && !pinnedGone ? `The connection to ${inst.host.label} was lost (${message}). The model is still loaded there.` : message
        const fatal = inst?.cloud && err instanceof CloudRequestError && isFatalCloudError(err.code)
        this.send({ type: 'error', requestId, error, stats: final, ...(transport ? { transport: true } : {}), ...(fatal ? { fatal: true } : {}) })
      }
    } finally {
      // A stopped or failed request left an unknown part of itself in the server's cache.
      const whole = finishReason !== undefined && stats.promptTokens !== undefined && stats.predictedTokens !== undefined
      promptEnded?.(whole ? stats.promptTokens! + stats.predictedTokens! : undefined)
      release?.()
      this.active.delete(requestId)
    }

    function reasoningMs(): number | undefined {
      if (reasoningStart === null) return undefined
      return Math.round((reasoningEnd ?? performance.now()) - reasoningStart)
    }
  }

  private finalStats(
    stats: GenerationStats,
    t0: number,
    firstTokenAt: number | null,
    predicted: number,
    stopReason: string | undefined
  ): GenerationStats {
    const end = performance.now()
    const genSeconds = firstTokenAt !== null ? (end - firstTokenAt) / 1000 : 0
    return {
      ...stats,
      ttftMs: firstTokenAt !== null ? Math.round(firstTokenAt - t0) : undefined,
      totalMs: Math.round(end - t0),
      predictedTokens: stats.predictedTokens ?? predicted,
      tokensPerSecond: stats.tokensPerSecond ?? (genSeconds > 0 ? predicted / genSeconds : undefined),
      stopReason: stopReason ?? stats.stopReason
    }
  }
}
