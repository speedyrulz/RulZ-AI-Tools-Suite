// What the app asks of a model server that ninfer-serve does not have (docs/ninfer-rental-plan.md, section 3.5).
// llama-server's /props, /tokenize and the other llama-only endpoints are answered here, before the tunnel: /props from
// what the load read, /tokenize with NInfer's own counter (POST /v1/messages/count_tokens), and the rest with a 404 that
// says why. Everything else goes to ninfer-serve as it is.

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

/** What a load of a NInfer model learns from the server, for /props. */
export interface NinferProps {
  contextLength: number | null
  hasVision: boolean | null
}

type Fetch = (url: string, init?: RequestInit) => Promise<Response>

const json = (body: unknown, status = 200): Response => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** llama-server's error shape, so callers that read `error.message` show the sentence. */
export const ninferMissing = (path: string): Response =>
  json({ error: { code: 404, type: 'not_found_error', message: `This model runs on NInfer, which has no ${path}.` } }, 404)

/**
 * Reads the context size (`GET /v1/models`, max_model_len) and whether vision is on (`GET /monitor/info`,
 * configuration "model.vision") of a ninfer-serve that is up. Either is null when it cannot be read.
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
  const vision = (info as { configuration?: Record<string, unknown> } | null)?.configuration?.['model.vision']
  return {
    contextLength: typeof len === 'number' && Number.isInteger(len) && len > 0 ? len : null,
    hasVision: typeof vision === 'boolean' ? vision : null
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
    if (method === 'GET' && bare === '/props') return json(this.props(instance))
    if (method === 'POST' && bare === '/tokenize') return this.tokenize(instance, base, init)
    if (LLAMA_ONLY.has(bare)) return ninferMissing(bare)
    return this.fetchFn(`${base}${path}`, init)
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
