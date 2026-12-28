// Requests written for llama-server, fitted to Basalt. The app and other programs send llama-server's fields; Basalt has
// other names for some, refuses values llama-server takes, and silently ignores what it does not know. Used by
// InstanceManager.fetch (the app's own requests) and by the API server's proxy (other programs').
//
// The rules follow Basalt 0.11.0 (serve/config.py, serve/api, serve/handler_*.py and its engine's request parser) on one
// side and llama-server (tools/server/server-common.cpp and server-schema.cpp) on the other: a request keeps the meaning it
// has for llama-server wherever Basalt can give it. What llama-server refuses too (a grammar together with tools, say) goes
// on as it is, because Basalt's own error says what is wrong with it.

import { splitArgs } from '@shared/engineOptions'
import type { LoadConfig, ModelSampling } from '@shared/types'
import { patientFetch } from '../util/patientFetch'

/** What the loaded model takes of token biases (logit_bias). */
export interface BasaltBiasRules {
  /** False: a request with a bias is refused as a whole. Some models take none while they can answer several requests at once. */
  taken: boolean
  /** The size of the vocabulary: an id outside it is refused. Null = not known. */
  vocab: number | null
}

/** What the model was loaded with that also counts for a request that does not name it (basaltDefaults). */
export interface BasaltDefaults {
  /** The server was started with XTC on. */
  xtc: boolean
  /** The server was started with thinking off. */
  thinkingOff: boolean
}

/** What fitting needs from the loaded model. */
export interface BasaltFitContext {
  /** The token ids of a text, or null when they could not be asked for (then avoided words are left out). */
  tokenize: (text: string) => Promise<number[] | null>
  /** Asked only for a request with a bias; null, or without this: not known, so the bias is sent. */
  biasRules?: () => Promise<BasaltBiasRules | null>
  /** Without it: neither of the two. */
  defaults?: BasaltDefaults
}

export interface BasaltFit {
  body: Record<string, unknown>
  /** What was changed or left out and matters to the person, one sentence each. For the log. */
  notes: string[]
}

type Json = Record<string, unknown>
type Send = (url: string, init?: RequestInit) => Promise<Response>
/** Which program's request format a path takes. */
type Kind = 'chat' | 'completions' | 'messages' | 'responses'

/** The paths whose requests are fitted. The two that do not write only show or count the prompt of the request that follows. */
const FITTED: Record<string, { kind: Kind; writes: boolean }> = {
  '/v1/chat/completions': { kind: 'chat', writes: true },
  '/v1/completions': { kind: 'completions', writes: true },
  '/v1/messages': { kind: 'messages', writes: true },
  '/v1/responses': { kind: 'responses', writes: true },
  '/apply-template': { kind: 'chat', writes: false },
  '/v1/messages/count_tokens': { kind: 'messages', writes: false }
}

/** The most tokens Basalt's penalties look back at (serve/config.py, PENALTY_WINDOW_MAX). */
const PENALTY_WINDOW = 4096
/** The most tokens its XTC, typical and temperature shaping can look at (kSamplerNarrowMax). */
const NARROW_TOP_K = 64
/** The most `stop` strings and token alternatives it takes. */
const MAX_STOP = 4
const MAX_ALTERNATIVES = 20
/** Stands for top_p 0, which Basalt refuses: like 0 it leaves only the likeliest token. */
const TINY_TOP_P = 0.000001
/** The seeds that mean "a random one" for llama-server: -1, also when it was written as an unsigned number. */
const RANDOM_SEEDS = new Set([-1, 0xffffffff])

const isObject = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const isSet = (v: unknown): boolean => v !== undefined && v !== null
/** A path without its query and a slash at the end. */
const bare = (path: string): string => path.split('?')[0].replace(/\/+$/, '') || '/'

/** The request being fitted: a copy, what was said about it, and whether anything differs from what was given. */
class Draft {
  readonly out: Json
  readonly notes: string[] = []
  changed = false

  constructor(body: Json) {
    this.out = { ...body }
  }

  /** The field's value when it is a number. */
  num(key: string): number | null {
    const v = this.out[key]
    return typeof v === 'number' && Number.isFinite(v) ? v : null
  }

  set(key: string, value: unknown): void {
    if (this.out[key] === value) return
    this.out[key] = value
    this.changed = true
  }

  drop(...keys: string[]): void {
    for (const key of keys) {
      if (!(key in this.out)) continue
      delete this.out[key]
      this.changed = true
    }
  }

  clamp(key: string, lo: number, hi: number): void {
    const v = this.num(key)
    if (v !== null) this.set(key, Math.min(hi, Math.max(lo, v)))
  }
}

// ---------- Samplers ----------

/**
 * The samplers a request can list in `samplers`, by every spelling llama-server knows, in the fixed order Basalt runs
 * them, each with the values at which it does nothing. llama-server runs only the listed ones.
 */
const SAMPLERS: { name: RegExp; off: Json }[] = [
  { name: /^penalties$/i, off: { repetition_penalty: 1, presence_penalty: 0, frequency_penalty: 0 } },
  { name: /^top[-_]?k$/i, off: { top_k: 0 } },
  { name: /^(typ|typ[-_]?p|typical([-_]?p)?)$/i, off: { typical: 1 } },
  { name: /^(top[-_]?p|nucleus)$/i, off: { top_p: 1 } },
  { name: /^min[-_]?p$/i, off: { min_p: 0 } },
  { name: /^xtc$/i, off: { xtc_probability: 0 } },
  { name: /^temp(erature)?$/i, off: { temperature: 1, dynatemp_range: 0 } }
]

function fitSamplers(d: Draft, xtcByDefault: boolean): void {
  const absent: string[] = []

  // llama-server reads its own name first and takes the other one only without it.
  const repeat = d.num('repeat_penalty')
  if (repeat !== null) {
    d.drop('repeat_penalty')
    d.set('repetition_penalty', repeat)
  }
  const typical = d.num('typical_p')
  if (typical !== null) {
    d.drop('typical_p')
    if (typical > 0 && typical < 1) d.set('typical', typical)
  }

  const listed = Array.isArray(d.out.samplers) ? d.out.samplers.filter((s): s is string => typeof s === 'string') : []
  const places = listed.map((name) => SAMPLERS.findIndex((s) => s.name.test(name))).filter((i) => i >= 0)
  if (places.length) {
    SAMPLERS.forEach((s, i) => {
      if (!places.includes(i)) for (const [key, value] of Object.entries(s.off)) d.set(key, value)
    })
    if (places.some((p, i) => i > 0 && p < places[i - 1])) d.notes.push('The order of the samplers is not the one asked for: Basalt has a fixed order.')
  }
  d.drop('samplers')

  d.clamp('temperature', 0, Infinity)
  d.clamp('min_p', 0, 1)
  d.clamp('top_p', TINY_TOP_P, 1)
  const topK = d.num('top_k')
  // Below 0 is off, as 0 is; larger than any vocabulary too.
  if (topK !== null) d.set('top_k', topK < 0 || topK > 1e9 ? 0 : Math.trunc(topK))
  const repetition = d.num('repetition_penalty')
  if (repetition !== null && repetition <= 0) d.set('repetition_penalty', 1)

  const lastN = d.num('repeat_last_n') ?? d.num('penalty_last_n')
  if (lastN !== null) {
    d.drop('repeat_last_n')
    // -1 is the whole context.
    const cut = lastN < 0 || lastN > PENALTY_WINDOW
    d.set('penalty_last_n', cut ? PENALTY_WINDOW : Math.trunc(lastN))
    const penalizes = (d.num('repetition_penalty') ?? 1) !== 1 || !!d.num('presence_penalty') || !!d.num('frequency_penalty')
    if (cut && penalizes) d.notes.push(`The repeat penalties look back at ${PENALTY_WINDOW.toLocaleString('en-US')} tokens, the most Basalt takes.`)
  }

  const seed = d.num('seed')
  // Basalt takes -1 as a seed like any other, and would write the same reply every time.
  if (seed !== null && (RANDOM_SEEDS.has(seed) || seed < -(2 ** 63) || seed >= 2 ** 64)) d.drop('seed')
  else if (seed !== null) d.set('seed', Math.trunc(seed))

  // llama-server gives a range around the temperature, Basalt takes the two ends.
  const range = d.num('dynatemp_range')
  d.drop('dynatemp_range')
  if (range !== null && range > 0) {
    const temperature = d.num('temperature')
    if (temperature === null) d.notes.push('The dynamic temperature is left out: the request names no temperature for it to be around.')
    else if (temperature > 0) {
      d.set('dynatemp_min', Math.max(0, temperature - range))
      d.set('dynatemp_max', temperature + range)
    }
  }
  d.clamp('dynatemp_exponent', 0, Infinity)

  d.clamp('xtc_probability', 0, 1)
  const threshold = d.num('xtc_threshold')
  // No token but the likeliest can reach more than a half, so llama-server switches XTC off above it. Basalt refuses the value.
  if (threshold !== null && threshold > 0.5) {
    d.drop('xtc_threshold')
    d.set('xtc_probability', 0)
  } else d.clamp('xtc_threshold', 0, 0.5)

  const between = (key: string): boolean => (d.num(key) ?? 0) > 0 && d.num(key)! < 1
  const xtc = isSet(d.out.xtc_probability) ? (d.num('xtc_probability') ?? 0) > 0 : xtcByDefault
  const [low, high] = [d.num('dynatemp_min'), d.num('dynatemp_max')]
  const shaped = (low !== null && high !== null && low !== high) || (d.num('smoothing_factor') ?? 0) > 0
  const narrow = xtc ? 'XTC' : between('typical') ? 'Typical sampling' : between('tfs') ? 'Tail-free sampling' : (d.num('top_a') ?? 0) > 0 ? 'Top A' : shaped ? 'The dynamic temperature' : null
  if (narrow) {
    const k = d.num('top_k')
    // A request that names no top_k and no XTC has the server's own for both, and these fit each other.
    if ((k === null && !(xtc && !isSet(d.out.xtc_probability))) || (k !== null && (k < 1 || k > NARROW_TOP_K))) {
      d.set('top_k', NARROW_TOP_K)
      d.notes.push(`${narrow} looks at the ${NARROW_TOP_K} likeliest tokens at most on Basalt, so top_k is ${NARROW_TOP_K} for this request.`)
    }
  }

  if ((d.num('dry_multiplier') ?? 0) > 0 && (!listed.length || listed.some((s) => /^dry$/i.test(s)))) absent.push('DRY')
  d.drop('dry_multiplier', 'dry_base', 'dry_allowed_length', 'dry_penalty_last_n', 'dry_sequence_breakers')
  if ((d.num('mirostat') ?? 0) > 0) {
    // Basalt refuses the request rather than sample without it.
    d.drop('mirostat', 'mirostat_tau', 'mirostat_eta')
    absent.push('Mirostat')
  }
  if ((d.num('top_n_sigma') ?? 0) > 0) absent.push('top_n_sigma')
  if ((d.num('adaptive_target') ?? -1) >= 0) absent.push('adaptive_target')
  if (absent.length) d.notes.push(`Left out, because Basalt does not have ${absent.length > 1 ? 'them' : 'it'}: ${absent.join(', ')}.`)
  if (Array.isArray(d.out.lora) && d.out.lora.length) d.notes.push('The adapter strengths of the request are left out: on Basalt an adapter runs at the strength it was loaded with.')
  d.drop('lora')
}

// ---------- Avoided words (logit_bias) ----------

interface Bias {
  id?: number
  text?: string
  bias: number
}

/** The entries llama-server reads out of a logit_bias, in both of its forms; what it skips is skipped here too. */
function biasEntries(given: unknown): Bias[] {
  const out: Bias[] = []
  const add = (key: { id?: number; text?: string }, value: unknown): void => {
    // `false` bans a token.
    const bias = value === false ? -Infinity : typeof value === 'number' && Number.isFinite(value) ? value : null
    if (bias !== null) out.push({ ...key, bias })
  }
  if (Array.isArray(given)) {
    for (const entry of given as unknown[]) {
      if (!Array.isArray(entry) || entry.length !== 2) continue
      const [key, value] = entry as unknown[]
      if (typeof key === 'string' && key) add({ text: key }, value)
      else if (typeof key === 'number' && Number.isInteger(key) && key >= 0) add({ id: key }, value)
    }
  } else if (isObject(given)) {
    for (const [key, value] of Object.entries(given)) {
      if (/^\d+$/.test(key)) add({ id: Number(key) }, value)
      else if (key && !/^-\d+$/.test(key)) add({ text: key }, value)
    }
  }
  return out
}

/** Asks for the tokens of each word, a few at a time. */
async function tokensOf(words: string[], ctx: BasaltFitContext): Promise<Map<string, number[] | null>> {
  const out = new Map<string, number[] | null>()
  const open = [...new Set(words)]
  const next = async (): Promise<void> => {
    for (let word = open.shift(); word !== undefined; word = open.shift()) out.set(word, await ctx.tokenize(word))
  }
  await Promise.all(Array.from({ length: Math.min(8, open.length) }, next))
  return out
}

/**
 * The token biases as Basalt takes them: an object of token ids with numbers from -100 (never) to 100. As with
 * llama-server a word stands for every token it is made of, and the biases a token gets from several entries add up.
 */
async function fitBias(d: Draft, ctx: BasaltFitContext): Promise<void> {
  const given = d.out.logit_bias
  if (!isSet(given)) return
  const entries = biasEntries(given)
  const rules = entries.length ? ((await ctx.biasRules?.()) ?? null) : null
  if (rules && !rules.taken) {
    d.drop('logit_bias')
    d.notes.push('The avoided words (logit_bias) are left out: with this model Basalt takes them only when it is loaded for one parallel request.')
    return
  }
  const tokens = await tokensOf(entries.flatMap((e) => (e.text === undefined ? [] : [e.text])), ctx)
  const sums = new Map<number, number>()
  let missed = false
  for (const e of entries) {
    const ids = e.text === undefined ? [e.id!] : tokens.get(e.text)
    if (!ids) missed = true
    for (const id of ids ?? []) if (id < (rules?.vocab ?? 2 ** 31)) sums.set(id, (sums.get(id) ?? 0) + e.bias)
  }
  const fitted: Json = {}
  for (const [id, sum] of sums) if (sum) fitted[id] = Math.min(100, Math.max(-100, sum))
  if (missed) d.notes.push('Some avoided words (logit_bias) are left out: Basalt did not answer which tokens they are made of.')
  if (!Object.keys(fitted).length) d.drop('logit_bias')
  // Both have their ids in rising order, so equal ones have equal texts.
  else if (JSON.stringify(fitted) !== JSON.stringify(given)) d.set('logit_bias', fitted)
}

// ---------- Length, stop strings, token probabilities ----------

/** Where each format's limit goes, the fields it is read from (llama-server's order), and which of them Basalt knows. */
const LIMITS: Record<Kind, { to: string; own: string[] }> = {
  chat: { to: 'max_tokens', own: ['max_completion_tokens', 'max_tokens'] },
  completions: { to: 'max_tokens', own: ['max_completion_tokens', 'max_tokens'] },
  messages: { to: 'max_tokens', own: ['max_tokens'] },
  responses: { to: 'max_output_tokens', own: ['max_output_tokens'] }
}

function fitLimit(d: Draft, kind: Kind): void {
  const { to, own } = LIMITS[kind]
  const others = ['n_predict', ...(kind === 'responses' ? ['max_completion_tokens', 'max_tokens'] : [])]
  // n_predict comes before the others; the Responses format's own field comes before the chat ones.
  const from = ['n_predict', ...own, ...others].find((key) => d.num(key) !== null)
  if (!from) return
  const asked = d.num(from)!
  if (!own.includes(from)) d.drop(...others, ...own)
  const key = own.includes(from) ? from : to
  // Basalt reads 0 as "until the context is full"; llama-server writes nothing then, and one token comes closest.
  if (asked === 0) d.notes.push('A limit of 0 tokens is sent as 1: Basalt reads 0 as no limit.')
  if (asked >= 0) d.set(key, Math.max(1, Math.trunc(asked)))
  else if (kind === 'responses') d.drop(key)
  else d.set(key, -1)
}

function fitStop(d: Draft, kind: Kind): void {
  const given = d.out.stop
  if (!isSet(given)) return
  const texts = (v: unknown): string[] => (Array.isArray(v) ? v : [v]).filter((s): s is string => typeof s === 'string' && s !== '')
  const list = [...new Set(texts(given))]
  if (!list.length) return d.drop('stop')
  const fits = typeof given === 'string' || (Array.isArray(given) && given.length <= MAX_STOP && texts(given).length === given.length)
  if (kind === 'completions') {
    if (fits) return
    d.set('stop', list.slice(0, MAX_STOP))
    if (list.length > MAX_STOP) d.notes.push(`Stop strings past the ${MAX_STOP}th are left out: Basalt takes ${MAX_STOP} here.`)
    return
  }
  // A Messages request has its own field for them, and Basalt would read `stop` in its place.
  if (fits && kind !== 'messages') return
  // This field has no limit, and Basalt reads it for every format but the plain completions.
  d.drop('stop')
  d.set('stop_sequences', [...new Set([...(kind === 'messages' && isSet(d.out.stop_sequences) ? texts(d.out.stop_sequences) : []), ...list])])
}

function fitProbabilities(d: Draft, kind: Kind): void {
  // A number is the plain completions' way to ask, and n_probs llama-server's own name.
  const count = d.out.logprobs === true ? null : (d.num('n_probs') ?? d.num('logprobs'))
  if (kind === 'completions') {
    if (count !== null && count > 0) d.notes.push('Token probabilities are left out: Basalt gives them for chat requests only.')
    return
  }
  if (kind !== 'responses' && count !== null) {
    d.drop('n_probs', 'logprobs')
    if (count > 0) {
      d.set('logprobs', true)
      if (!isSet(d.out.top_logprobs)) d.set('top_logprobs', count)
    }
  }
  // Basalt refuses the number of alternatives without the switch, also when it is 0.
  if (kind !== 'responses' && d.out.logprobs !== true && isSet(d.out.top_logprobs)) d.drop('top_logprobs')
  const top = d.num('top_logprobs')
  if (top !== null) d.set('top_logprobs', Math.min(MAX_ALTERNATIVES, Math.max(0, Math.trunc(top))))
}

// ---------- Thinking ----------

/** What Basalt reads as thinking off (serve/frontend.py, EFFORT). */
const OFF_LEVELS = new Set(['none', 'off', 'disabled', 'false', 'no_think'])
const LEVELS = new Set(['low', 'medium', 'high', 'xhigh', 'max', 'maximum'])
const BUDGETS = ['reasoning_budget_tokens', 'thinking_budget_tokens']

/** An effort level as Basalt takes it, or undefined when there is nothing to send for it. */
function effortFor(d: Draft, asked: unknown): unknown {
  if (!isSet(asked) || asked === '' || asked === false) return asked
  const level = String(asked).trim().toLowerCase()
  // Basalt would switch thinking off for most models; the app's own lowest level is "low" there as well (basaltEffort).
  if (level === 'minimal') return 'low'
  if (OFF_LEVELS.has(level) || LEVELS.has(level) || (/^\d{1,3}$/.test(level) && Number(level) >= 1 && Number(level) <= 100)) return asked
  if (level !== 'auto' && level !== 'default') d.notes.push(`The reasoning effort "${String(asked).slice(0, 40)}" is left out: Basalt takes none, low, medium, high and max.`)
  return undefined
}

/** `holder` with its level fitted; the same object when nothing changes. */
function withEffort(d: Draft, holder: Json, key: string): Json {
  const level = effortFor(d, holder[key])
  if (level === holder[key]) return holder
  const { [key]: _old, ...rest } = holder
  return level === undefined ? rest : { ...rest, [key]: level }
}

const isOff = (level: unknown): boolean => level === false || (typeof level === 'string' && OFF_LEVELS.has(level.trim().toLowerCase()))

/** Switches thinking off in the fields the format has for it. */
function thinkingOff(d: Draft, kind: Kind): void {
  const kwargs = isObject(d.out.chat_template_kwargs) ? d.out.chat_template_kwargs : {}
  if (kind === 'chat') {
    const { reasoning_effort: _level, ...rest } = kwargs
    d.set('chat_template_kwargs', { ...rest, enable_thinking: false })
    d.set('reasoning_effort', 'none')
  } else if (kind === 'messages') d.set('thinking', { type: 'disabled' })
  else d.set('reasoning', { ...(isObject(d.out.reasoning) ? d.out.reasoning : {}), effort: 'none' })
  d.drop(...BUDGETS, 'reasoning_budget')
}

/**
 * Names a level for a request that switches thinking on without one, for a model loaded with thinking off. With
 * llama-server the request wins. Basalt reads the bare switch as no wish at all and stays off; only a level (or the budget
 * of a Messages request, which stands for one) turns thinking on. "high" is what most of its models think with when none is
 * named.
 */
function thinkingOn(d: Draft, kind: Kind, switches: Json, thinking: Json): void {
  if (switches.enable_thinking !== true && switches.thinking !== true && !(kind === 'messages' && thinking.type === 'enabled')) return
  const field = kind === 'messages' ? 'output_config' : 'reasoning'
  const holder = isObject(d.out[field]) ? d.out[field] : {}
  if (holder.effort) return
  if (kind === 'chat') {
    if (!d.out.reasoning_effort && !switches.reasoning_effort) d.set('reasoning_effort', 'high')
  } else if (kind !== 'messages' || !thinking.budget_tokens) d.set(field, { ...holder, effort: 'high' })
}

/**
 * The text of a reply the request has begun: a last message of the assistant with text only. llama-server goes on writing
 * it. Null when there is none; '' when it has no text yet.
 */
function begunReply(messages: unknown): string | null {
  const last: unknown = Array.isArray(messages) ? messages.at(-1) : undefined
  if (!isObject(last) || last.role !== 'assistant' || (Array.isArray(last.tool_calls) && last.tool_calls.length)) return null
  if (!isSet(last.content)) return ''
  if (typeof last.content === 'string') return last.content
  if (!Array.isArray(last.content)) return null
  let text = ''
  for (const part of last.content as unknown[]) {
    if (!isObject(part)) return null
    // Earlier thinking is not part of the text to go on from.
    if (part.type === 'thinking' || part.type === 'redacted_thinking') continue
    if (part.type !== 'text') return null
    text += typeof part.text === 'string' ? part.text : ''
  }
  return text
}

function fitThinking(d: Draft, kind: Kind, loadedOff: boolean): void {
  if (kind === 'completions') return
  let kwargs = d.out.chat_template_kwargs
  // llama-server reads anything but an object as none, and a switch that is null as not set. Basalt reads it as off.
  if (isSet(kwargs) && !isObject(kwargs)) d.drop('chat_template_kwargs')
  else if (isObject(kwargs)) {
    const kept = Object.fromEntries(Object.entries(kwargs).filter(([key, v]) => !(v === null && (key === 'enable_thinking' || key === 'thinking'))))
    const fitted = withEffort(d, Object.keys(kept).length < Object.keys(kwargs).length ? kept : kwargs, 'reasoning_effort')
    d.set('chat_template_kwargs', fitted)
    kwargs = fitted
  }
  const switches = isObject(kwargs) ? kwargs : {}

  if (kind === 'chat') {
    const level = effortFor(d, d.out.reasoning_effort)
    if (level === undefined) d.drop('reasoning_effort')
    else d.set('reasoning_effort', level)
  }
  if (kind !== 'messages' && isSet(d.out.reasoning)) {
    if (isObject(d.out.reasoning)) d.set('reasoning', withEffort(d, d.out.reasoning, 'effort'))
    else d.drop('reasoning')
  }
  if (kind !== 'chat') {
    // Basalt reads the chat format's fields for a level only in chat requests; llama-server reads them here too.
    const [field, holder] = kind === 'messages' ? ['output_config', d.out.output_config] : ['reasoning', d.out.reasoning]
    const own = isObject(holder) ? withEffort(d, holder, 'effort') : {}
    const level = effortFor(d, d.out.reasoning_effort) || switches.reasoning_effort
    if (isSet(own.effort) || !isSet(level)) {
      if (isObject(holder)) d.set(field, own)
    } else d.set(field, { ...own, effort: level })
  }

  // llama-server's 0 is "answer at once". Basalt thinks without a limit then. A negative budget is no limit for both.
  for (const key of BUDGETS) {
    const v = d.out[key]
    if (isSet(v) && d.num(key) === null) d.drop(key)
    else if (d.num(key) !== null) d.set(key, Math.trunc(d.num(key)!))
  }
  const thinking = isObject(d.out.thinking) ? d.out.thinking : {}
  const budget = d.num(BUDGETS[0]) ?? d.num(BUDGETS[1]) ?? (kind === 'messages' && thinking.type === 'enabled' ? thinking.budget_tokens : null)
  const message = d.out.reasoning_budget_message
  if (typeof message === 'string' && message.trim() && typeof budget === 'number' && budget > 0) {
    d.notes.push('The message at the end of the thinking budget is left out: Basalt writes its own.')
  }
  d.drop('reasoning_budget_message')
  const off = switches.enable_thinking === false || switches.thinking === false || isOff(kind === 'chat' ? d.out.reasoning_effort : null)
  if (budget === 0 || (off && kind !== 'chat')) thinkingOff(d, kind)
  else if (loadedOff && !off) thinkingOn(d, kind, switches, thinking)

  // Basalt goes on writing a begun reply only with thinking off; with it on the reply counts as finished and a new one
  // starts. The thinking of a reply that has text is over, so nothing is lost. Not for the Responses format, whose
  // programs send a conversation that ends with the assistant's message without asking for more of it.
  const begun = kind === 'responses' ? null : begunReply(d.out.messages)
  if (begun === null) return
  const messages = d.out.messages as unknown[]
  if (begun === '') {
    // Nothing to go on from: without the empty message the model answers as if it was not there, which is what llama-server does.
    if (messages.length > 1) d.set('messages', messages.slice(0, -1))
  } else if (budget !== 0 && !off && !(kind === 'messages' && thinking.type === 'disabled')) {
    thinkingOff(d, kind)
    d.notes.push('Thinking is off for this request: Basalt goes on with a begun reply only without it.')
  }
}

// ---------- Structured output ----------

/** A schema the way both servers mean it: an empty one is any object, and one with only `properties` is an object too. */
const rooted = (schema: Json): Json => (schema.type === undefined && (isObject(schema.properties) || !Object.keys(schema).length) ? { type: 'object', ...schema } : schema)

function fitFormat(d: Draft, kind: Kind): void {
  const grammar = d.out.grammar
  if (isSet(grammar) && (typeof grammar !== 'string' || !grammar.trim())) d.drop('grammar')
  const hasGrammar = isSet(d.out.grammar)
  const own = isObject(d.out.json_schema) ? d.out.json_schema : null
  d.drop('json_schema')
  if (kind !== 'chat') {
    if (own && !hasGrammar) d.set('grammar_schema', rooted(own))
    return
  }

  const format = d.out.response_format
  const type = isObject(format) ? format.type : undefined
  // llama-server reads a format without a type as none.
  if (isSet(format) && !type) d.drop('response_format')
  if (type && type !== 'text' && type !== 'json_object' && type !== 'json_schema') return
  let schema = own
  let wrapper: Json = {}
  if (isObject(format) && type === 'json_object' && (isObject(format.schema) || !own)) {
    schema = isObject(format.schema) ? format.schema : null
  } else if (isObject(format) && type === 'json_schema') {
    // The schema can stand directly in the format, and it does not need a name.
    wrapper = isObject(format.json_schema) ? format.json_schema : format
    schema = isObject(wrapper.schema) ? wrapper.schema : {}
  }
  if (!schema) return
  const root = rooted(schema)
  const named = typeof wrapper.name === 'string' && wrapper.name !== ''
  if (root.type === 'object') {
    if (type === 'json_schema' && isObject((format as Json).json_schema) && named && root === schema && (wrapper.strict === undefined || typeof wrapper.strict === 'boolean')) return
    d.set('response_format', {
      type: 'json_schema',
      json_schema: { name: named ? wrapper.name : 'output', schema: root, ...(typeof wrapper.strict === 'boolean' ? { strict: wrapper.strict } : {}) }
    })
    return
  }
  // Basalt's formats need an object at the root; its schema grammar takes any. Neither server takes one next to tools.
  if (Array.isArray(d.out.tools) && d.out.tools.length && d.out.tool_choice !== 'none') return
  d.drop('response_format')
  if (!hasGrammar) d.set('grammar_schema', root)
}

// ---------- The whole request ----------

/** Whether a model with these sampling defaults is started with XTC on (launch.ts). */
export const startsWithXtc = (s: Pick<ModelSampling, 'xtcProbability' | 'xtcThreshold'>): boolean => (s.xtcProbability ?? 0) > 0 && (s.xtcThreshold ?? 0) <= 0.5

/** The defaults a model with these load settings is started with: launch.ts passes the options for them under the same conditions. */
export const basaltDefaults = (config: LoadConfig): BasaltDefaults => ({
  xtc: startsWithXtc(config.sampling),
  thinkingOff: config.thinking === 'off' || config.thinkingBudget === 0
})

/** The request as Basalt takes it, or null when nothing had to change. `body` itself is not touched. */
export async function fitBasaltRequest(path: string, body: Record<string, unknown>, ctx: BasaltFitContext): Promise<BasaltFit | null> {
  const fitted = FITTED[bare(path)]
  if (!fitted) return null
  const { kind, writes } = fitted
  // llama-server takes its own settings of a Messages request in `extra_params`; Basalt takes them beside the others.
  const extra = kind === 'messages' && isObject(body.extra_params) ? body.extra_params : null
  const d = new Draft(extra ? { ...body, ...extra } : body)
  if (extra) d.drop('extra_params')

  // Any name is answered by the loaded model, but an empty one is not.
  if (typeof d.out.model === 'string' && !d.out.model.trim()) d.drop('model')
  fitThinking(d, kind, ctx.defaults?.thinkingOff === true)
  fitFormat(d, kind)
  // Without tools there is nothing to choose from, and Basalt refuses a choice that needs one.
  if (isSet(d.out.tool_choice) && d.out.tool_choice !== 'auto' && d.out.tool_choice !== 'none' && !(Array.isArray(d.out.tools) && d.out.tools.length)) d.drop('tool_choice')
  // Counting a Messages request checks these as well.
  fitStop(d, kind)
  if (writes) {
    fitSamplers(d, ctx.defaults?.xtc === true)
    fitLimit(d, kind)
    fitProbabilities(d, kind)
    if (isSet(d.out.stream_options) && !isObject(d.out.stream_options)) d.drop('stream_options')
    if (isSet(d.out.n) && d.out.n !== 1) {
      if ((d.num('n') ?? 1) > 1) d.notes.push('One reply is written instead of the number asked for: Basalt writes one per request.')
      d.drop('n')
    }
    // The other two formats do not read a bias on Basalt.
    if (kind === 'chat' || kind === 'completions') await fitBias(d, ctx)
    else if (kind === 'responses' && biasEntries(d.out.logit_bias).length) d.notes.push('The avoided words (logit_bias) are left out: Basalt does not take them in a Responses request.')
  }
  if (!d.changed && !d.notes.length) return null
  // The app's counting asks for a prompt often, and says nothing new about the request that follows.
  return { body: d.out, notes: writes ? d.notes : [] }
}

// ---------- Pictures, videos and files ----------

/** The parts of a message whose content Basalt loads (serve/frontend.py, serve/api/documents.py), and the fields that can name it. */
const MEDIA_PARTS: unknown[] = ['image', 'image_url', 'input_image', 'video', 'video_url', 'input_video', 'document', 'file', 'input_file']
const MEDIA_FIELDS = ['source', 'image_url', 'video_url', 'input_video', 'file', 'file_url']

/** The file paths and web addresses that a request's parts name, wherever a part can stand: also in a tool's result or a document. */
function namedSources(v: unknown): string[] {
  if (Array.isArray(v)) return v.flatMap(namedSources)
  if (!isObject(v)) return []
  const named = MEDIA_PARTS.includes(v.type) ? MEDIA_FIELDS.map((key) => v[key]).flatMap((from) => (isObject(from) ? [from.url, from.path, from.file_url] : [from])) : []
  return [...named.filter((from): from is string => typeof from === 'string' && from !== '' && !/^data:/i.test(from)), ...[v.content, v.output, v.source].flatMap(namedSources)]
}

/**
 * The sentence for another program's request that names a file path or a web address as a picture, video or file, or null.
 * Basalt would open it on this PC and answer with what is in it. It refuses that itself when it is started with
 * --image-remote-only (launch.ts), but in words for whoever runs the server. `extraArgs`: the ones the model was loaded
 * with; --image-dir and --image-url-host there allow paths and addresses, and Basalt then checks each one.
 */
export function basaltOutsideSource(body: Record<string, unknown>, extraArgs: string): string | null {
  const allows = (flag: string): boolean => splitArgs(extraArgs).some((token) => token.split('=')[0] === flag)
  const paths = allows('--image-dir')
  const addresses = allows('--image-url-host')
  if (Object.values(body).flatMap(namedSources).every((from) => (/^https?:/i.test(from) ? addresses : paths))) return null
  return 'File paths and web addresses are not opened for a Basalt model. Send the picture, video or file itself in the request, as a data: URL or as base64 data.'
}

// ---------- Paths ----------

const EMBEDDINGS = 'Basalt only writes text and has no embeddings or reranking. Load a GGUF model made for that; it runs on llama.cpp.'
const MISSING: Record<string, string> = {
  '/completion': 'Basalt has no /completion. Use /v1/completions for plain text, or /v1/chat/completions for a chat.',
  '/completions': 'Basalt has no /completions. Use /v1/completions for plain text, or /v1/chat/completions for a chat.',
  '/infill': 'Basalt has no /infill. Use /v1/completions with the text before the gap as "prompt" and the text after it as "suffix".',
  '/embedding': EMBEDDINGS,
  '/embeddings': EMBEDDINGS,
  '/v1/embeddings': EMBEDDINGS,
  '/reranking': EMBEDDINGS,
  '/rerank': EMBEDDINGS,
  '/v1/rerank': EMBEDDINGS,
  '/v1/reranking': EMBEDDINGS,
  '/lora-adapters': 'Basalt has no /lora-adapters. Its adapters and their strengths are set in the load settings of the model.',
  '/moe-cache': 'Basalt has no /moe-cache. It manages the experts on the GPU by itself.',
  '/v1/chat/completions/input_tokens': 'Basalt has no /v1/chat/completions/input_tokens. Use /v1/messages/count_tokens, or /apply-template and then /tokenize.',
  '/v1/responses/input_tokens': 'Basalt has no /v1/responses/input_tokens. Use /v1/messages/count_tokens, or /apply-template and then /tokenize.'
}

/** The sentence for a path llama-server has and Basalt does not, or null when Basalt answers it. */
export function basaltMissing(method: string, path: string): string | null {
  const at = bare(path)
  if (method.toUpperCase() === 'POST') {
    if (at === '/props') return 'Basalt has no POST /props. Its settings are set in the load settings of the model.'
    if (/^\/slots\/\d+$/.test(at)) return 'Basalt cannot save, restore or erase a slot. It keeps earlier chats by itself.'
  }
  return MISSING[at] ?? null
}

/**
 * The path to ask Basalt for. A model in the query is left out: it is the app's name for it, which Basalt answers with
 * 404, and the instance has only one. /metrics is asked for as text, as llama-server gives it, unless a format is named:
 * Basalt's own form is the JSON of its console.
 */
export function basaltPath(path: string): string {
  const [at, query = ''] = path.split(/\?(.*)/s)
  const kept = new URLSearchParams(query)
  kept.delete('model')
  if (bare(at) === '/metrics' && !kept.has('format')) kept.set('format', 'prometheus')
  return kept.size ? `${at}?${kept}` : at
}

// ---------- Asking the loaded model ----------

/** How long all questions of one request may take together; without an answer the request goes on without it. */
const ASK_MS = 10_000
const WORDS_KEPT = 5000
/** The tokens of the words asked for, per server. `started` tells a server from an earlier one on the same port. */
const wordTokens = new Map<string, { started: number; words: Map<string, number[]> }>()

/** What fitting asks the Basalt server at `base`. For one request: the answers can differ after the next load. */
export function basaltContext(base: string, opts: { send?: Send; signal?: AbortSignal | null; defaults?: BasaltDefaults } = {}): BasaltFitContext {
  const send = opts.send ?? patientFetch
  let limit: AbortSignal | undefined
  const ask = async (path: string, init?: RequestInit): Promise<unknown> => {
    limit ??= AbortSignal.any([AbortSignal.timeout(ASK_MS), ...(opts.signal ? [opts.signal] : [])])
    try {
      const res = await send(`${base}${path}`, { ...init, signal: limit })
      return res.ok ? await res.json() : null
    } catch {
      return null
    }
  }
  // The engine's facts as its /metrics has them for the console: INFO logit_bias (the vocabulary's size), batch_slots, slot_bias.
  let facts: Promise<{ engine: Json; words: Map<string, number[]> | null } | null> | undefined
  const factsOnce = (): NonNullable<typeof facts> =>
    (facts ??= ask('/metrics', { headers: { Accept: 'application/json' } }).then((m) => {
      if (!isObject(m) || !isObject(m.engine)) return null
      if (typeof m.started !== 'number') return { engine: m.engine, words: null }
      let kept = wordTokens.get(base)
      if (kept?.started !== m.started) wordTokens.set(base, (kept = { started: m.started, words: new Map() }))
      return { engine: m.engine, words: kept.words }
    }))
  return {
    ...(opts.defaults ? { defaults: opts.defaults } : {}),
    biasRules: async () => {
      const engine = (await factsOnce())?.engine
      if (!engine) return null
      const vocab = Number(engine.logit_bias)
      return { taken: !(Number(engine.batch_slots) > 0) || !!engine.slot_bias, vocab: vocab > 1 ? vocab : null }
    },
    tokenize: async (text) => {
      const words = (await factsOnce())?.words ?? null
      const known = words?.get(text)
      if (known) return known
      // A word that looks like a control token stays text, as in llama-server's own reading of a bias.
      const answer = await ask('/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ content: text, parse_special: false }) })
      const ids = isObject(answer) && Array.isArray(answer.tokens) ? answer.tokens : null
      if (!ids?.every((id): id is number => Number.isInteger(id))) return null
      if (words && words.size >= WORDS_KEPT) words.clear()
      words?.set(text, ids)
      return ids
    }
  }
}

/** llama-server's error shape, so callers that read `error.message` show the sentence. */
const missingAnswer = (message: string): Response =>
  new Response(JSON.stringify({ error: { code: 404, type: 'not_found_error', message } }), { status: 404, headers: { 'Content-Type': 'application/json' } })

/**
 * A request of the app to a Basalt server: fitted, sent without time limits; paths it does not have are answered here (404).
 * `defaults`: what the model was loaded with. `onNotes` gets what was changed or left out and matters to the person, before
 * the request is sent.
 */
export async function basaltFetch(
  base: string,
  path: string,
  init?: RequestInit,
  opts: { send?: Send; defaults?: BasaltDefaults; onNotes?: (notes: string[]) => void } = {}
): Promise<Response> {
  const send = opts.send ?? patientFetch
  const method = (init?.method ?? 'GET').toUpperCase()
  const missing = basaltMissing(method, path)
  if (missing) return missingAnswer(missing)
  const url = `${base}${basaltPath(path)}`
  if (method === 'POST' && typeof init?.body === 'string' && FITTED[bare(path)]) {
    let body: unknown
    try {
      body = JSON.parse(init.body)
    } catch {
      // Not JSON: Basalt says so itself.
    }
    const fitted = isObject(body) ? await fitBasaltRequest(path, body, basaltContext(base, { send, signal: init.signal, defaults: opts.defaults })) : null
    if (fitted?.notes.length) opts.onNotes?.(fitted.notes)
    if (fitted) return send(url, { ...init, body: JSON.stringify(fitted.body) })
  }
  return send(url, init)
}
