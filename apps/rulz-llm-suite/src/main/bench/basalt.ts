// Measuring a model that runs on Basalt. Basalt has no raw completion with timings (llama-server's /completion), so the
// benchmark asks it with streamed chat requests (POST /v1/chat/completions); this file reads the figures out of the answer.
import type { BenchChatCounts } from '@shared/benchmark'

/** What one timed request measured, on either engine. */
export interface Measurement {
  ttftMs: number
  promptTps: number
  genTps: number
  /** Drafted tokens accepted / drafted in this request; null when it drafted nothing. */
  acceptance: number | null
}

export interface ChatMeasurement extends Measurement {
  promptTokens: number
  genTokens: number
  /** Prompt tokens Basalt took from an earlier conversation instead of reading them. */
  cachedTokens: number
  /** A speed is from the app's clock, because Basalt left its own out. */
  byClock: boolean
}

/**
 * The shortest reply a speed is taken from (or the wanted length, when that is shorter). A model can end its reply by itself,
 * and llama-server's ignore_eos has no counterpart in Basalt. Banning the end tokens with a logit_bias of -100 would do it, but
 * a request with a bias takes a slower path through the sampler on several models, so it would measure something else. A speed
 * is a rate, so a reply that ended early still gives one. Only a very short one does not: its first few draft windows, where
 * the drafter and the experts on the GPU still settle, would decide the figure.
 */
export const MIN_REPLY_TOKENS = 64

/** With the kind's sampling, what every request of the benchmark carries. */
export const CHAT_REQUEST = {
  chat_template_kwargs: { enable_thinking: false },
  // A few models still open a short thinking block with thinking off. Zero means no limit here: Basalt would otherwise cut the
  // block off to keep room for an answer, and go on with text of its own in the middle of a measurement.
  thinking_budget_tokens: 0
} as const

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const positive = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : undefined)
const count = (v: unknown): number | undefined => (v === 0 ? 0 : positive(v))

/** The sentence in an error of Basalt: the body of a refused request, or the error in a streamed answer. */
export function basaltErrorText(raw: unknown): string {
  let e = raw
  if (typeof raw === 'string') {
    try {
      e = JSON.parse(raw)
    } catch {
      return raw.slice(0, 200)
    }
  }
  if (isObj(e) && isObj(e.error)) e = e.error
  if (isObj(e) && typeof e.message === 'string') return e.message.slice(0, 500)
  return (typeof e === 'string' ? e : (JSON.stringify(e) ?? '')).slice(0, 200)
}

/** One streamed chat answer: takes its chunks as they arrive, then says what was measured. */
export class ChatReply {
  private firstAt: number | null = null
  private endAt = 0
  private timings: Record<string, unknown> = {}
  private usage: Record<string, unknown> = {}

  /** `sentAt`: when the request was sent, on the clock that chunk() is given. */
  constructor(private readonly sentAt: number) {}

  chunk(chunk: Record<string, unknown>, at: number): void {
    const choice: unknown = Array.isArray(chunk.choices) ? chunk.choices[0] : undefined
    const delta = isObj(choice) && isObj(choice.delta) ? choice.delta : {}
    // Thinking counts as text: it is written at the same speed, and the first token is the first token.
    const wrote = [delta.content, delta.reasoning_content].some((t) => typeof t === 'string' && t.length > 0)
    if (wrote) this.firstAt ??= at
    // The figures come with the chunk that ends the reply. Keep-alive chunks before it carry nothing.
    if (wrote || (isObj(choice) && choice.finish_reason)) this.endAt = at
    if (isObj(chunk.timings)) this.timings = chunk.timings
    if (isObj(chunk.usage)) this.usage = chunk.usage
  }

  /** Basalt's own timings where it gave them (they can be missing, or null), else the token counts over the clock. */
  measurement(): ChatMeasurement {
    const { timings: t, usage: u } = this
    if (this.firstAt === null) throw new Error('The model generated no text.')
    const details = isObj(u.prompt_tokens_details) ? u.prompt_tokens_details : {}
    const cachedTokens = count(t.cache_n) ?? count(details.cached_tokens) ?? 0
    const read = positive(t.prompt_n)
    const promptTokens = positive(u.prompt_tokens) ?? (read === undefined ? undefined : read + cachedTokens)
    const genTokens = positive(t.predicted_n) ?? positive(u.completion_tokens)
    if (promptTokens === undefined || genTokens === undefined) throw new Error('Basalt did not say how many tokens the request had.')
    const ttftMs = this.firstAt - this.sentAt
    const writingMs = this.endAt - this.firstAt
    const own = { prompt: positive(t.prompt_per_second), gen: positive(t.predicted_per_second) }
    // The first token is there when the clock starts, so it is not one of those written since.
    const genTps = own.gen ?? (writingMs > 0 ? positive(((genTokens - 1) * 1000) / writingMs) : undefined)
    if (genTps === undefined) throw new Error('Basalt did not report how fast it wrote, and the reply was too short to time it.')
    const promptTps = own.prompt ?? (ttftMs > 0 ? ((promptTokens - cachedTokens) * 1000) / ttftMs : 0)
    const drafted = count(t.draft_n) ?? 0
    return {
      ttftMs,
      promptTps,
      genTps,
      acceptance: drafted > 0 ? (count(t.draft_n_accepted) ?? 0) / drafted : null,
      promptTokens,
      genTokens,
      cachedTokens,
      byClock: own.prompt === undefined || own.gen === undefined
    }
  }
}

/** The token counts of a combination's timed requests, for the result. */
export function chatCounts(timed: readonly ChatMeasurement[]): BenchChatCounts | undefined {
  if (!timed.length) return undefined
  const range = (of: (m: ChatMeasurement) => number): { min: number; max: number } => ({ min: Math.min(...timed.map(of)), max: Math.max(...timed.map(of)) })
  return { promptTokens: range((m) => m.promptTokens), genTokens: range((m) => m.genTokens), ...(timed.some((m) => m.byClock) ? { byClock: true as const } : {}) }
}
