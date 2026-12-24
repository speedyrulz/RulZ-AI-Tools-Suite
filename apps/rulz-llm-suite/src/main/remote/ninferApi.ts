// What the app asks of a model server that ninfer-serve does not have (docs/ninfer-rental-plan.md, section 3.5).
// llama-server's /props, /tokenize and the other llama-only endpoints are answered here, before the tunnel: /props from
// what the load read, /tokenize with NInfer's own counter (POST /v1/messages/count_tokens), and the rest with a 404 that
// says why. Generation requests are fitted to NInfer's sampling ranges (fitNinferRequest); everything else goes to
// ninfer-serve as it is.

import type { NinferStats } from '@shared/remote'
import type { LoadedInstance } from '@shared/types'

/** llama-server endpoints NInfer has nothing like. */
const LLAMA_ONLY = new Set([
  '/slots',
  '/lora-adapters',
  '/moe-cache',
  '/v1/moe-cache',
  '/detokenize',
  '/apply-template',
  '/completion',
  '/completions',
  '/infill',
  '/embedding',
  '/embeddings',
  '/v1/embeddings',
  '/reranking',
  '/rerank',
  '/v1/rerank',
  '/v1/chat/completions/input_tokens'
])

/** True for a request NInfer has no endpoint for, which NinferApi answers itself. */
export function answeredForNinfer(method: string, path: string): boolean {
  return (method === 'GET' && path === '/props') || (method === 'POST' && path === '/tokenize') || LLAMA_ONLY.has(path)
}

/** What a load of a NInfer model learns from the server, for /props. */
export interface NinferProps {
  contextLength: number | null
  hasVision: boolean | null
  /** model.context_token_capacity_estimate of /monitor/info: room for context in GPU and host memory, in tokens. */
  tokenCapacity: number | null
  /** model.kv_cache of /monitor/info ('fp8', 'bf16'). */
  kv: string | null
}

type Fetch = (url: string, init?: RequestInit) => Promise<Response>

const json = (body: unknown, status = 200): Response => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** llama-server's error shape, so callers that read `error.message` show the sentence. */
export const ninferMissing = (path: string): Response =>
  json({ error: { code: 404, type: 'not_found_error', message: `This model runs on NInfer, which has no ${path}.` } }, 404)

/**
 * Reads the context size (`GET /v1/models`, max_model_len), whether vision is on (`GET /monitor/info`, configuration
 * "model.vision"), the room for context and the KV cache type (`/monitor/info`, model) of a ninfer-serve that is up.
 * Each is null when it cannot be read.
 */
export async function readNinferProps(base: string, fetchFn: Fetch, timeoutMs: number): Promise<NinferProps> {
  const read = async (path: string): Promise<unknown> => {
    try {
      const res = await fetchFn(`${base}${path}`, { signal: AbortSignal.timeout(timeoutMs) })
      return res.ok ? await res.json() : null
    } catch {
      return null
    }
  }
  const [models, info] = await Promise.all([read('/v1/models'), read('/monitor/info')])
  const first = (models as { data?: { max_model_len?: unknown }[] } | null)?.data?.[0]
  const len = first?.max_model_len
  const about = info as { configuration?: Record<string, unknown>; model?: Record<string, unknown> } | null
  const vision = about?.configuration?.['model.vision']
  const tokens = about?.model?.context_token_capacity_estimate
  const kv = about?.model?.kv_cache
  return {
    contextLength: typeof len === 'number' && Number.isInteger(len) && len > 0 ? len : null,
    hasVision: typeof vision === 'boolean' ? vision : null,
    tokenCapacity: typeof tokens === 'number' && Number.isSafeInteger(tokens) && tokens > 0 ? tokens : null,
    kv: typeof kv === 'string' && /^[a-z0-9_]{1,16}$/.test(kv) ? kv : null
  }
}

/** A conversation as the chat window counts it: text only, tool results as user messages. */
export interface CountMessage {
  role: string
  content: string
}

/**
 * The body of a NInfer count_tokens request for a text-only conversation. System messages become the top-level system
 * text (NInfer refuses one at most places inside `messages`); empty messages are left out (an empty text block is
 * refused). Null when no user or assistant text is left: count_tokens needs one message.
 */
export function countBody(model: string, messages: CountMessage[]): Record<string, unknown> | null {
  const system = messages.filter((m) => m.role === 'system' && m.content).map((m) => m.content)
  const rest = messages.filter((m) => m.role !== 'system' && m.content).map((m) => ({ role: m.role === 'assistant' ? 'assistant' : 'user', content: m.content }))
  if (!rest.length) return null
  return { model, ...(system.length ? { system: system.join('\n\n') } : {}), messages: rest }
}

/** Counts with NInfer's tokenizer and template; null when it does not answer with a number. */
export async function countTokens(base: string, body: Record<string, unknown>, fetchFn: Fetch, signal?: AbortSignal | null): Promise<number | null> {
  try {
    const res = await fetchFn(`${base}/v1/messages/count_tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      ...(signal ? { signal } : {})
    })
    if (!res.ok) return null
    const n = ((await res.json()) as { input_tokens?: unknown }).input_tokens
    return typeof n === 'number' && Number.isFinite(n) && n >= 0 ? n : null
  } catch {
    return null
  }
}

/** Paths whose request NInfer samples from: their sampling values must be in its ranges (fitNinferRequest). */
const GENERATION_PATHS = new Set(['/v1/chat/completions', '/v1/responses', '/v1/messages'])

const clamp = (v: unknown, lo: number, hi: number): unknown => (typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : v)

/**
 * A generation request made to fit what NInfer takes, which answers anything outside with 400 and so fails the whole
 * request. llama-server takes far more: the app's default top_k of 40 alone failed every chat on NInfer. Values out of
 * range are moved to the nearest one NInfer takes (top_k 1..20, 0 = NInfer's 20; temperature 0..2, 0..1 for Anthropic
 * requests; top_p and min_p 0..1; penalties -2..2). What it has no sampler for is left out: logit_bias (the app's
 * avoided words), token probabilities, stop strings past the fourth. Returns the request and a line for each change,
 * or null when it fits as it is. The request given is not changed.
 */
export function fitNinferRequest(path: string, json: Record<string, unknown>): { json: Record<string, unknown>; notes: string[] } | null {
  if (!GENERATION_PATHS.has(path)) return null
  const out: Record<string, unknown> = { ...json }
  const notes: string[] = []
  const fit = (key: string, lo: number, hi: number): void => {
    if (!(key in out)) return
    const v = clamp(out[key], lo, hi)
    if (v !== out[key]) {
      notes.push(`${key} ${String(out[key])} sent as ${String(v)} (NInfer takes ${lo} to ${hi})`)
      out[key] = v
    }
  }
  const anthropic = path === '/v1/messages'
  if (typeof out.top_k === 'number' && out.top_k < 0) {
    // llama.cpp's "no limit"; NInfer's widest is 20, which 0 asks for.
    notes.push(`top_k ${out.top_k} sent as 0 (NInfer's widest, 20)`)
    out.top_k = 0
  }
  fit('top_k', 0, 20)
  fit('temperature', 0, anthropic ? 1 : 2)
  fit('top_p', 0, 1)
  if (!anthropic) {
    fit('min_p', 0, 1)
    fit('presence_penalty', -2, 2)
    fit('frequency_penalty', -2, 2)
    const bias = out.logit_bias
    if (bias !== undefined && bias !== null && !(typeof bias === 'object' && !Array.isArray(bias) && Object.values(bias).every((b) => b === 0))) {
      delete out.logit_bias
      notes.push('logit_bias left out (NInfer has no such sampler; avoided words do not apply)')
    }
    if (out.logprobs === true || (typeof out.top_logprobs === 'number' && out.top_logprobs !== 0)) {
      delete out.logprobs
      delete out.top_logprobs
      notes.push('token probabilities left out (NInfer does not give them)')
    }
    if (Array.isArray(out.stop) && out.stop.length > 4) {
      out.stop = out.stop.slice(0, 4)
      notes.push(`stop strings past the fourth left out (NInfer takes 4)`)
    }
  }
  return notes.length ? { json: out, notes } : null
}

/** The /metrics counters NinferStats is made of (ninfer-serve's src/serve/metrics.cpp). */
const STAT_COUNTERS: Record<string, keyof NinferStats> = {
  ninfer_spec_decode_draft_tokens_total: 'draftTokens',
  ninfer_spec_decode_accepted_tokens_total: 'draftAccepted',
  ninfer_prompt_tokens_total: 'promptTokens',
  ninfer_prompt_tokens_cached_total: 'cachedPromptTokens',
  'ninfer_requests_total{outcome="completed"}': 'completedRequests'
}

/**
 * NinferStats from the text of ninfer-serve's /metrics (Prometheus text format). Null when it holds none of the
 * counters, which is not a NInfer server, or one whose metrics changed names. A counter that is missing reads 0.
 */
export function parseNinferMetrics(text: string): NinferStats | null {
  const out: NinferStats = { draftTokens: 0, draftAccepted: 0, promptTokens: 0, cachedPromptTokens: 0, completedRequests: 0 }
  let found = false
  for (const raw of text.split('\n')) {
    const line = raw.trim()
    if (!line || line.startsWith('#')) continue
    const space = line.lastIndexOf(' ')
    if (space < 0) continue
    const key = STAT_COUNTERS[line.slice(0, space).replace(/\s+/g, '')]
    if (!key) continue
    const v = Number(line.slice(space + 1))
    if (!Number.isFinite(v) || v < 0) continue
    out[key] = v
    found = true
  }
  if (!found) return null
  // Counters read a moment apart can disagree by a step: a share stays at most 100%.
  out.draftAccepted = Math.min(out.draftAccepted, out.draftTokens)
  out.cachedPromptTokens = Math.min(out.cachedPromptTokens, out.promptTokens)
  return out
}

/** The text used to measure the template's share of a one-message count: a single token in any tokenizer worth the name. */
const PROBE = 'x'

/**
 * Answers the requests ninfer-serve has no endpoint for, and passes the others on. `overheads` keeps, per instance, the
 * tokens the chat template adds around one user message (measured once with a one-token text), which /tokenize takes
 * off its count.
 */
export class NinferApi {
  private overheads = new Map<string, Promise<number | null>>()

  constructor(private readonly fetchFn: Fetch = (u, i) => fetch(u, i)) {}

  /** Forget what was measured for an instance that is gone. */
  forget(instanceId: string): void {
    this.overheads.delete(instanceId)
  }

  async fetch(instance: LoadedInstance, base: string, path: string, init?: RequestInit): Promise<Response> {
    const method = (init?.method ?? 'GET').toUpperCase()
    const bare = path.split('?')[0].replace(/\/+$/, '') || '/'
    if (answeredForNinfer(method, bare)) {
      if (bare === '/props') return json(this.props(instance))
      if (bare === '/tokenize') return this.tokenize(instance, base, init)
      return ninferMissing(bare)
    }
    if (method === 'POST' && GENERATION_PATHS.has(bare) && typeof init?.body === 'string') {
      let json: unknown
      try {
        json = JSON.parse(init.body)
      } catch {
        json = null
      }
      const fitted = json && typeof json === 'object' && !Array.isArray(json) ? fitNinferRequest(bare, json as Record<string, unknown>) : null
      if (fitted) return this.fetchFn(`${base}${path}`, { ...init, body: JSON.stringify(fitted.json) })
    }
    return this.fetchFn(`${base}${path}`, init)
  }

  /** The model's counters since it started (/metrics), or null when NInfer did not give them. */
  async stats(base: string, timeoutMs = 5000): Promise<NinferStats | null> {
    try {
      const res = await this.fetchFn(`${base}/metrics`, { signal: AbortSignal.timeout(timeoutMs) })
      if (!res.ok) return null
      return parseNinferMetrics(await res.text())
    } catch {
      return null
    }
  }

  /** llama-server's /props as far as NInfer's answers go. No chat template, no effort caps: NInfer takes every level. */
  props(instance: LoadedInstance): Record<string, unknown> {
    const n = instance.contextLength
    return {
      ...(n ? { n_ctx: n, default_generation_settings: { n_ctx: n } } : {}),
      modalities: { vision: instance.hasVision },
      model_alias: instance.modelName,
      chat_template: '',
      engine: 'ninfer'
    }
  }

  private async tokenize(instance: LoadedInstance, base: string, init?: RequestInit): Promise<Response> {
    let content: unknown
    try {
      content = (JSON.parse(typeof init?.body === 'string' ? init.body : '') as { content?: unknown }).content
    } catch {
      content = undefined
    }
    if (typeof content !== 'string') return json({ error: { code: 400, type: 'invalid_request_error', message: 'Tokenize needs a "content" text.' } }, 400)
    if (!content) return json({ tokens: [] })
    const model = instance.modelName
    const [whole, overhead] = await Promise.all([
      countTokens(base, { model, messages: [{ role: 'user', content }] }, this.fetchFn, init?.signal),
      this.overhead(instance, base, model)
    ])
    if (whole === null || overhead === null) return json({ error: { code: 502, type: 'server_error', message: 'NInfer did not count the text.' } }, 502)
    // NInfer has no token ids to give: the count is what callers read (as with an OpenRouter model).
    return json({ tokens: new Array<number>(Math.max(0, whole - overhead)).fill(0) })
  }

  private overhead(instance: LoadedInstance, base: string, model: string): Promise<number | null> {
    let p = this.overheads.get(instance.instanceId)
    if (!p) {
      const mine = countTokens(base, { model, messages: [{ role: 'user', content: PROBE }] }, this.fetchFn, AbortSignal.timeout(15_000)).then((n) => {
        // A failure is not kept: the next count asks again.
        if (n === null && this.overheads.get(instance.instanceId) === mine) this.overheads.delete(instance.instanceId)
        return n === null ? null : Math.max(0, n - 1)
      })
      p = mine
      this.overheads.set(instance.instanceId, p)
    }
    return p
  }
}
