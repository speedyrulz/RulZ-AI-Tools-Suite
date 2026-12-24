import type { WireToolCall } from '@shared/types'

/** Incremental parser for text/event-stream bodies; returns each complete `data:` payload. */
export class SseParser {
  private buf = ''

  push(chunk: string): string[] {
    this.buf += chunk
    const out: string[] = []
    let idx: number
    while ((idx = this.buf.indexOf('\n')) >= 0) {
      let line = this.buf.slice(0, idx)
      this.buf = this.buf.slice(idx + 1)
      if (line.endsWith('\r')) line = line.slice(0, -1)
      if (line.startsWith('data:')) out.push(line.slice(5).trimStart())
      else if (line.startsWith('error:')) out.push(JSON.stringify({ error: safeJson(line.slice(6).trim()) }))
    }
    return out
  }

  /** At the end of the stream: a last line that came without its trailing newline. */
  flush(): string[] {
    // A newline completes that line; push() then handles it like any other.
    return this.buf ? this.push('\n') : []
  }
}

function safeJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return { message: text }
  }
}

interface Timings {
  prompt_n?: number
  prompt_ms?: number
  predicted_n?: number
  predicted_ms?: number
  predicted_per_second?: number
  cache_n?: number
  /** Speculative decoding: tokens the draft (MTP head or draft model) proposed, and how many the model accepted. */
  draft_n?: number
  draft_n_accepted?: number
}

/** One turn's generation numbers, for the draft stats. */
export interface GenTimings {
  generated: number
  genMs: number
  /** Absent when the server isn't drafting. */
  drafted?: number
  accepted?: number
}

export interface ToolCallDelta {
  index: number
  id?: string
  name?: string
  arguments?: string
}

export interface ChunkInfo {
  content?: string
  reasoning?: string
  toolCalls?: ToolCallDelta[]
  finishReason?: string
  /** Exact token counts, from llama.cpp's timings or an OpenAI-style usage block. */
  usage?: { prompt: number; completion: number }
  /** An OpenRouter answer's cost in dollars (`usage.cost` of the last chunk). */
  cost?: number
  gen?: GenTimings
  progress?: { processed: number; total: number }
  error?: string
  errorCode?: string
  /** An Anthropic-style stream's `message_stop`: the reply is complete (such streams send no [DONE]). */
  ended?: boolean
}

/**
 * Extracts what we need from one /v1/chat/completions stream chunk. Thinking can arrive as
 * reasoning_content (llama.cpp, DeepSeek), as reasoning (vLLM, LM Studio, OpenRouter), or as an
 * Anthropic-style thinking_delta; inline <think> tags stay in the content for splitThink.
 */
export function interpretChunk(json: unknown): ChunkInfo {
  // Valid JSON that is no chunk (`data: null`) says nothing.
  if (!json || typeof json !== 'object') return {}
  const j = json as {
    type?: string
    delta?: { type?: string; text?: string; thinking?: string }
    choices?: {
      delta?: {
        content?: string | null
        reasoning_content?: string | null
        reasoning?: string | null
        tool_calls?: ({ index?: number; id?: string; function?: { name?: string; arguments?: string } } | null)[]
      }
      finish_reason?: string | null
    }[]
    timings?: Timings
    usage?: { prompt_tokens?: number; completion_tokens?: number; cost?: unknown } | null
    prompt_progress?: { total?: number; processed?: number; cache?: number }
    error?: { message?: string; code?: string } | string
  }
  const out: ChunkInfo = {}
  if (j.error) {
    out.error = typeof j.error === 'string' ? j.error : (j.error.message ?? JSON.stringify(j.error))
    if (typeof j.error !== 'string' && typeof j.error.code === 'string') out.errorCode = j.error.code
    return out
  }
  if (j.type === 'message_stop') return { ended: true }
  if (j.type === 'content_block_delta') {
    if (j.delta?.type === 'thinking_delta' && j.delta.thinking) out.reasoning = j.delta.thinking
    if (j.delta?.type === 'text_delta' && j.delta.text) out.content = j.delta.text
    return out
  }
  const choice = j.choices?.[0]
  if (choice?.delta?.content) out.content = choice.delta.content
  const reasoning = choice?.delta?.reasoning_content || choice?.delta?.reasoning
  if (reasoning) out.reasoning = reasoning
  if (choice?.delta?.tool_calls?.length) {
    // An empty (null) entry is left out; the others keep their place.
    const calls = choice.delta.tool_calls.flatMap((t, i) => (t ? [{ index: t.index ?? i, id: t.id, name: t.function?.name, arguments: t.function?.arguments }] : []))
    if (calls.length) out.toolCalls = calls
  }
  if (choice?.finish_reason) out.finishReason = choice.finish_reason
  if (j.timings?.prompt_n !== undefined) {
    // prompt_n counts only the part that wasn't cached.
    out.usage = { prompt: (j.timings.cache_n ?? 0) + j.timings.prompt_n, completion: j.timings.predicted_n ?? 0 }
  } else if (typeof j.usage?.prompt_tokens === 'number') {
    out.usage = { prompt: j.usage.prompt_tokens, completion: j.usage.completion_tokens ?? 0 }
  }
  if (typeof j.usage?.cost === 'number' && Number.isFinite(j.usage.cost) && j.usage.cost > 0) out.cost = j.usage.cost
  if (j.timings?.predicted_n !== undefined && j.timings.predicted_ms !== undefined) {
    out.gen = { generated: j.timings.predicted_n, genMs: j.timings.predicted_ms }
    if (j.timings.draft_n !== undefined) {
      out.gen.drafted = j.timings.draft_n
      out.gen.accepted = j.timings.draft_n_accepted ?? 0
    }
  }
  if (j.prompt_progress?.total) {
    const cache = j.prompt_progress.cache ?? 0
    out.progress = {
      processed: Math.max(0, (j.prompt_progress.processed ?? 0) - cache),
      total: Math.max(1, j.prompt_progress.total - cache)
    }
  }
  return out
}

/** Merges streamed tool-call fragments (keyed by index) into complete calls. */
export class ToolCallAccumulator {
  private calls = new Map<number, { id: string; name: string; arguments: string }>()

  push(deltas: ToolCallDelta[]): void {
    for (const d of deltas) {
      const cur = this.calls.get(d.index) ?? { id: '', name: '', arguments: '' }
      if (d.id) cur.id = d.id
      // Some servers repeat the whole name in every delta; others split it. Append only when it differs.
      if (d.name && d.name !== cur.name) cur.name += d.name
      if (d.arguments) cur.arguments += d.arguments
      this.calls.set(d.index, cur)
    }
  }

  result(): WireToolCall[] {
    return [...this.calls.entries()]
      .sort(([a], [b]) => a - b)
      .filter(([, c]) => c.name)
      .map(([i, c]) => ({ id: c.id || `call_${i}`, type: 'function' as const, function: { name: c.name, arguments: c.arguments } }))
  }
}

/** The `error.code` of an error response body (LLM Suite's OpenRouter codes, `cloud_limit` and so on), if it has one. */
export function errorCodeFromBody(text: string): string | undefined {
  try {
    const code = (JSON.parse(text) as { error?: { code?: unknown } } | null)?.error?.code
    return typeof code === 'string' ? code.slice(0, 64) : undefined
  } catch {
    return undefined
  }
}

/** Pulls a readable message out of an error response body. */
export function errorFromBody(status: number, text: string): string {
  try {
    const j = JSON.parse(text) as { error?: { message?: string } | string; message?: string }
    const msg = typeof j.error === 'string' ? j.error : (j.error?.message ?? j.message)
    if (msg) return msg
  } catch {
    // not JSON
  }
  return text.trim() || `HTTP ${status}`
}
