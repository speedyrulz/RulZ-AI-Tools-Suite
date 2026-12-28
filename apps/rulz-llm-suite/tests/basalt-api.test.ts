// Requests written for llama-server, fitted to Basalt (src/main/basalt/api.ts). The rules themselves were checked against
// Basalt 0.11.0; here a fake server answers what fitting asks for.
import { describe, expect, it } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { FICTION_SAMPLING } from '@shared/novelPrompts'
import type { SamplingParams, WireMessage } from '@shared/types'
import { basaltContext, basaltFetch, basaltMissing, basaltPath, fitBasaltRequest, startsWithXtc, type BasaltFitContext } from '../src/main/basalt/api'
import { addTokenProbs, buildRequestBody } from '../src/main/chat/service'

const CHAT = '/v1/chat/completions'
const HELLO = [{ role: 'user', content: 'hi' }]
const TOOLS = [{ type: 'function', function: { name: 'f', parameters: { type: 'object', properties: {} } } }]
const SCHEMA = { type: 'object', properties: { a: { type: 'string' } } }

/** One token per character, its code. */
const letters: BasaltFitContext = { tokenize: async (text) => [...text].map((c) => c.charCodeAt(0)) }
const fit = (body: Record<string, unknown>, path = CHAT, ctx = letters): ReturnType<typeof fitBasaltRequest> => fitBasaltRequest(path, body, ctx)
/** What Basalt is sent for these fields of a request. */
async function sent(body: Record<string, unknown>, path = CHAT, ctx = letters): Promise<Record<string, unknown>> {
  return (await fit(body, path, ctx))?.body ?? body
}
const notes = async (body: Record<string, unknown>, path = CHAT, ctx = letters): Promise<string[]> => (await fit(body, path, ctx))?.notes ?? []

describe('samplers', () => {
  it('leaves a request that Basalt takes as it is alone, with the fields it only ignores', async () => {
    const body = { model: 'm', messages: HELLO, temperature: 0, top_p: 0.9, top_k: 40, min_p: 0.05, seed: 5, max_tokens: 100, stop: ['a', 'b'], stream: true, cache_prompt: true, id_slot: -1, timings_per_token: true, return_progress: true }
    expect(await fit(body)).toBeNull()
  })

  it('does not change the request it was given', async () => {
    const body = { messages: HELLO, repeat_penalty: 1.1, chat_template_kwargs: { enable_thinking: null }, logit_bias: [['a', -1]], stop: ['', 'x'] }
    const before = JSON.stringify(body)
    expect(await fit(body)).not.toBeNull()
    expect(JSON.stringify(body)).toBe(before)
  })

  it('gives the repeat penalty its name there; llama-server’s own wins when both are sent', async () => {
    expect(await sent({ repeat_penalty: 1.1 })).toEqual({ repetition_penalty: 1.1 })
    expect(await sent({ repeat_penalty: 1.1, repetition_penalty: 1.3 })).toEqual({ repetition_penalty: 1.1 })
    // 0 would be refused, and does nothing in llama.cpp.
    expect(await sent({ repeat_penalty: 0 })).toEqual({ repetition_penalty: 1 })
    expect(await notes({ repeat_penalty: 1.1 })).toEqual([])
  })

  it('limits how far the penalties look back, and says so only when there is a penalty', async () => {
    expect(await sent({ repeat_last_n: 64 })).toEqual({ penalty_last_n: 64 })
    expect(await sent({ repeat_last_n: 0 })).toEqual({ penalty_last_n: 0 })
    expect(await sent({ repeat_last_n: -1 })).toEqual({ penalty_last_n: 4096 })
    expect(await sent({ repeat_last_n: 5000 })).toEqual({ penalty_last_n: 4096 })
    expect(await notes({ repeat_last_n: -1 })).toEqual([])
    expect(await notes({ repeat_last_n: -1, repeat_penalty: 1.1 })).toEqual([expect.stringContaining('4,096')])
    expect(await notes({ repeat_last_n: 64, repeat_penalty: 1.1 })).toEqual([])
  })

  it('leaves out the seeds that mean a random one', async () => {
    expect(await sent({ seed: -1 })).toEqual({})
    expect(await sent({ seed: 4294967295 })).toEqual({})
    expect(await sent({ seed: 0 })).toEqual({ seed: 0 })
  })

  it('brings values Basalt refuses to the nearest one with the same meaning', async () => {
    expect(await sent({ top_p: 0, min_p: -0.1, temperature: -1, top_k: -1 })).toEqual({ top_p: 0.000001, min_p: 0, temperature: 0, top_k: 0 })
    expect(await sent({ top_p: 1.5, min_p: 2, top_k: 40.7 })).toEqual({ top_p: 1, min_p: 1, top_k: 40 })
  })

  it('switches off what a samplers list does not name', async () => {
    const off = { repetition_penalty: 1, presence_penalty: 0, frequency_penalty: 0, typical: 1, top_p: 1, min_p: 0, xtc_probability: 0 }
    expect(await sent({ samplers: ['top_k', 'temperature'], top_k: 20, temperature: 0.7, top_p: 0.5, repeat_penalty: 1.2 })).toEqual({ ...off, top_k: 20, temperature: 0.7 })
    expect(await notes({ samplers: ['top_k', 'temperature'] })).toEqual([])
    expect(await notes({ samplers: ['temperature', 'top_k'] })).toEqual([expect.stringContaining('order of the samplers')])
    expect(await sent({ samplers: [], top_p: 0.5 })).toEqual({ top_p: 0.5 })
  })

  it('turns the dynamic temperature’s range into its two ends', async () => {
    expect(await sent({ temperature: 1, dynatemp_range: 0.5, top_k: 40 })).toEqual({ temperature: 1, top_k: 40, dynatemp_min: 0.5, dynatemp_max: 1.5 })
    expect(await sent({ dynatemp_range: 0 })).toEqual({})
    expect(await sent({ dynatemp_range: 0.5 })).toEqual({})
    expect(await notes({ dynatemp_range: 0.5 })).toEqual([expect.stringContaining('names no temperature')])
  })

  it('XTC gets a top_k it can work with, also when only the model’s defaults have it on', async () => {
    const xtc = { xtc_probability: 0.5, xtc_threshold: 0.1 }
    expect(await sent({ ...xtc, top_k: 0 })).toEqual({ ...xtc, top_k: 64 })
    expect(await sent({ ...xtc, top_k: 100 })).toEqual({ ...xtc, top_k: 64 })
    expect(await sent(xtc)).toEqual({ ...xtc, top_k: 64 })
    expect(await fit({ ...xtc, top_k: 40 })).toBeNull()
    expect(await notes({ ...xtc, top_k: 0 })).toEqual([expect.stringMatching(/^XTC .* top_k is 64/)])
    // Off: top_k stays.
    expect(await fit({ xtc_probability: 0, xtc_threshold: 0.1, top_k: 0 })).toBeNull()
    expect(await sent({ xtc_probability: 0.5, xtc_threshold: 0.6, top_k: 0 })).toEqual({ xtc_probability: 0, top_k: 0 })

    const loadedWithXtc = { ...letters, xtcByDefault: true }
    expect(await sent({ top_k: 0 }, CHAT, loadedWithXtc)).toEqual({ top_k: 64 })
    // Neither is named: the server's own two fit each other.
    expect(await fit({ temperature: 1 }, CHAT, loadedWithXtc)).toBeNull()
    expect(await fit({ top_k: 0, xtc_probability: 0 }, CHAT, loadedWithXtc)).toBeNull()
    expect(await fit({ top_k: 0 })).toBeNull()
  })

  it('knows which sampling defaults start a server with XTC on', () => {
    expect(startsWithXtc({ xtcProbability: 0.5, xtcThreshold: 0.1 })).toBe(true)
    expect(startsWithXtc({ xtcProbability: 0.5, xtcThreshold: null })).toBe(true)
    expect(startsWithXtc({ xtcProbability: 0.5, xtcThreshold: 0.6 })).toBe(false)
    expect(startsWithXtc({ xtcProbability: 0, xtcThreshold: 0.1 })).toBe(false)
    expect(startsWithXtc({ xtcProbability: null, xtcThreshold: null })).toBe(false)
  })

  it('leaves out what Basalt does not have, in one note, and only when it was on', async () => {
    expect(await sent({ dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: -1, dry_sequence_breakers: ['\n'], mirostat: 2, mirostat_tau: 5, mirostat_eta: 0.1 })).toEqual({})
    expect(await notes({ dry_multiplier: 0.8, mirostat: 2 })).toEqual(['Left out, because Basalt does not have them: DRY, Mirostat.'])
    expect(await notes({ dry_multiplier: 0.8 })).toEqual(['Left out, because Basalt does not have it: DRY.'])
    expect(await notes({ dry_multiplier: 0, dry_base: 1.75, mirostat: 0 })).toEqual([])
    expect(await sent({ lora: [{ id: 0, scale: 0.5 }] })).toEqual({})
    expect(await notes({ lora: [{ id: 0, scale: 0.5 }] })).toEqual([expect.stringContaining('adapter')])
    expect(await notes({ lora: [] })).toEqual([])
  })

  it('writes one reply when several are asked for, and says so', async () => {
    expect(await sent({ n: 3 })).toEqual({})
    expect(await notes({ n: 3 })).toEqual([expect.stringContaining('One reply')])
    expect(await fit({ n: 1 })).toBeNull()
  })
})

describe('avoided words', () => {
  const bias = async (logit_bias: unknown, ctx = letters): Promise<unknown> => (await sent({ logit_bias }, CHAT, ctx)).logit_bias

  it('bans or discourages every token of a word, and adds up what one token gets', async () => {
    expect(await bias([['ab', -5]])).toEqual({ 97: -5, 98: -5 })
    expect(await bias([['ab', -5], ['b', -3], [99, 2]])).toEqual({ 97: -5, 98: -8, 99: 2 })
    expect(await bias([['a', false]])).toEqual({ 97: -100 })
    expect(await bias({ a: -3, '98': -4 })).toEqual({ 97: -3, 98: -4 })
  })

  it('keeps an object of ids as it is, and brings numbers into the range Basalt takes', async () => {
    expect(await fit({ logit_bias: { '15': -10 } })).toBeNull()
    expect(await bias({ '15': 999, '16': -200, '17': false })).toEqual({ 15: 100, 16: -100, 17: -100 })
  })

  it('leaves out an empty list, and entries llama-server skips too', async () => {
    for (const none of [[], {}, [['a']], 'x', { '-5': 1 }, [['a', 'b']], [['a', 5], ['a', -5]]]) expect(await bias(none)).toBeUndefined()
  })

  it('leaves out ids outside the vocabulary', async () => {
    const small: BasaltFitContext = { ...letters, biasRules: async () => ({ taken: true, vocab: 98 }) }
    expect(await bias([['ab', -5]], small)).toEqual({ 97: -5 })
  })

  it('says when the words could not be read, or when the model takes none', async () => {
    const deaf: BasaltFitContext = { tokenize: async () => null }
    expect(await sent({ logit_bias: [['a', -5], [7, -1]] }, CHAT, deaf)).toEqual({ logit_bias: { 7: -1 } })
    expect(await notes({ logit_bias: [['a', -5]] }, CHAT, deaf)).toEqual([expect.stringContaining('did not answer')])
    const none: BasaltFitContext = { ...letters, biasRules: async () => ({ taken: false, vocab: null }) }
    expect(await sent({ logit_bias: [['a', -5]] }, CHAT, none)).toEqual({})
    expect(await notes({ logit_bias: [['a', -5]] }, CHAT, none)).toEqual([expect.stringContaining('one parallel request')])
  })

  it('asks the server for the words once, as plain text, and again after a new start', async () => {
    let started = 100
    const asked: unknown[] = []
    const send = async (url: string, init?: RequestInit): Promise<Response> => {
      if (url.endsWith('/metrics')) return Response.json({ started, engine: { logit_bias: 1000, batch_slots: 2, slot_bias: 1 } })
      const body = JSON.parse(String(init?.body)) as { content: string }
      asked.push(body)
      return Response.json({ tokens: [body.content.length] })
    }
    const ask = (): Promise<unknown> => bias([['word', -5], ['word', -1]], basaltContext('http://127.0.0.1:1', { send }))
    expect(await ask()).toEqual({ 4: -6 })
    expect(await ask()).toEqual({ 4: -6 })
    expect(asked).toEqual([{ content: 'word', parse_special: false }])
    started = 200
    await ask()
    expect(asked).toHaveLength(2)
  })

  it('reads from the server whether the model takes a bias', async () => {
    const rules = (engine: unknown): Promise<unknown> => basaltContext('http://127.0.0.1:2', { send: async () => Response.json({ started: 1, engine }) }).biasRules!()
    expect(await rules({ logit_bias: 1000 })).toEqual({ taken: true, vocab: 1000 })
    expect(await rules({ logit_bias: 1000, batch_slots: 4 })).toEqual({ taken: false, vocab: 1000 })
    expect(await rules({ logit_bias: 1000, batch_slots: 4, slot_bias: 1 })).toEqual({ taken: true, vocab: 1000 })
    expect(await rules(null)).toBeNull()
    const gone = basaltContext('http://127.0.0.1:3', { send: async () => Promise.reject(new Error('refused')) })
    expect(await gone.biasRules!()).toBeNull()
    expect(await gone.tokenize('a')).toBeNull()
  })
})

describe('length, stop strings and probabilities', () => {
  it('reads n_predict, and never sends 0, which Basalt reads as no limit', async () => {
    expect(await sent({ n_predict: 50 })).toEqual({ max_tokens: 50 })
    expect(await sent({ n_predict: 50, max_tokens: 9 })).toEqual({ max_tokens: 50 })
    expect(await sent({ max_tokens: 0 })).toEqual({ max_tokens: 1 })
    expect(await notes({ max_tokens: 0 })).toEqual([expect.stringContaining('0 tokens')])
    expect(await fit({ max_tokens: -1 })).toBeNull()
    expect(await sent({ max_output_tokens: -1 }, '/v1/responses')).toEqual({})
    expect(await sent({ max_tokens: 30 }, '/v1/responses')).toEqual({ max_output_tokens: 30 })
  })

  it('keeps every stop string: more than four go into the field without a limit', async () => {
    expect(await fit({ stop: ['a', 'b', 'c', 'd'] })).toBeNull()
    expect(await sent({ stop: ['a', 'b', 'c', 'd', 'e'] })).toEqual({ stop_sequences: ['a', 'b', 'c', 'd', 'e'] })
    expect(await sent({ stop: ['', 'a'] })).toEqual({ stop_sequences: ['a'] })
    for (const stop of ['', [], ['']]) expect(await sent({ stop })).toEqual({})
    // Next to its own field, a Messages request's `stop` would be read in place of it.
    expect(await sent({ stop: ['a'], stop_sequences: ['z'] }, '/v1/messages')).toEqual({ stop_sequences: ['z', 'a'] })
  })

  it('plain completions have only the field with the limit', async () => {
    expect(await sent({ prompt: 'x', stop: ['a', 'b', 'c', 'd', 'e'] }, '/v1/completions')).toEqual({ prompt: 'x', stop: ['a', 'b', 'c', 'd'] })
    expect(await notes({ prompt: 'x', stop: ['a', 'b', 'c', 'd', 'e'] }, '/v1/completions')).toEqual([expect.stringContaining('Stop strings past the 4th')])
  })

  it('asks for token probabilities the way Basalt does', async () => {
    expect(await fit({ logprobs: true, top_logprobs: 5 })).toBeNull()
    expect(await sent({ n_probs: 5 })).toEqual({ logprobs: true, top_logprobs: 5 })
    expect(await sent({ logprobs: true, top_logprobs: 50 })).toEqual({ logprobs: true, top_logprobs: 20 })
    expect(await sent({ logprobs: false, top_logprobs: 5 })).toEqual({ logprobs: false })
    expect(await sent({ logprobs: 0 })).toEqual({})
  })
})

describe('thinking', () => {
  const off = { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' }

  it('sends only effort levels Basalt has', async () => {
    expect(await fit({ reasoning_effort: 'high' })).toBeNull()
    expect(await sent({ reasoning_effort: 'minimal' })).toEqual({ reasoning_effort: 'low' })
    expect(await sent({ reasoning_effort: 'auto' })).toEqual({})
    expect(await notes({ reasoning_effort: 'auto' })).toEqual([])
    expect(await sent({ reasoning_effort: 'huge' })).toEqual({})
    expect(await notes({ reasoning_effort: 'huge' })).toEqual([expect.stringContaining('"huge"')])
    expect(await sent({ chat_template_kwargs: { reasoning_effort: 'minimal' } })).toEqual({ chat_template_kwargs: { reasoning_effort: 'low' } })
  })

  it('a budget of 0 is thinking off, and any other budget stays', async () => {
    expect(await sent({ thinking_budget_tokens: 0 })).toEqual(off)
    expect(await sent({ thinking_budget_tokens: 0 }, '/v1/messages')).toEqual({ thinking: { type: 'disabled' } })
    expect(await sent({ thinking: { type: 'enabled', budget_tokens: 0 } }, '/v1/messages')).toEqual({ thinking: { type: 'disabled' } })
    expect(await fit({ thinking_budget_tokens: -1 })).toBeNull()
    expect(await fit({ thinking_budget_tokens: 500 })).toBeNull()
  })

  it('a template switch that is null is not set: Basalt would read it as off', async () => {
    expect(await sent({ chat_template_kwargs: { enable_thinking: null, x: 1 } })).toEqual({ chat_template_kwargs: { x: 1 } })
    expect(await sent({ chat_template_kwargs: 'x' })).toEqual({})
    expect(await fit({ chat_template_kwargs: { enable_thinking: false } })).toBeNull()
  })

  it('the other formats get the chat fields’ level and switch in their own field', async () => {
    expect(await sent({ chat_template_kwargs: { enable_thinking: false } }, '/v1/messages')).toMatchObject({ thinking: { type: 'disabled' } })
    expect(await sent({ reasoning_effort: 'high' }, '/v1/messages')).toMatchObject({ output_config: { effort: 'high' } })
    expect(await sent({ chat_template_kwargs: { enable_thinking: false } }, '/v1/responses')).toMatchObject({ reasoning: { effort: 'none' } })
    expect(await sent({ reasoning: { effort: 'minimal', summary: 'auto' } }, '/v1/responses')).toEqual({ reasoning: { effort: 'low', summary: 'auto' } })
  })

  it('a begun reply is continued with thinking off, and the person is told', async () => {
    const messages = [...HELLO, { role: 'assistant', content: 'Once upon a' }]
    expect(await sent({ messages, reasoning_effort: 'high' })).toEqual({ messages, ...off })
    expect(await notes({ messages })).toEqual([expect.stringContaining('begun reply')])
    // Already off: nothing to do or to say.
    expect(await fit({ messages, ...off })).toBeNull()
    // The size of the prompt is counted the same way.
    expect(await fit({ messages }, '/apply-template')).toEqual({ body: { messages, ...off }, notes: [] })
    expect(await sent({ messages: [...HELLO, { role: 'assistant', content: [{ type: 'text', text: '{' }] }] }, '/v1/messages')).toMatchObject({ thinking: { type: 'disabled' } })
  })

  it('an empty begun reply is not there; one with tool calls is no begun reply', async () => {
    expect(await sent({ messages: [...HELLO, { role: 'assistant', content: '' }] })).toEqual({ messages: HELLO })
    expect(await fit({ messages: [...HELLO, { role: 'assistant', content: null, tool_calls: [{ id: '1' }] }] })).toBeNull()
    expect(await fit({ input: [...HELLO, { role: 'assistant', content: 'Done.' }] }, '/v1/responses')).toBeNull()
  })
})

describe('structured output', () => {
  const wrapped = { type: 'json_schema', json_schema: { name: 'output', schema: SCHEMA } }

  it('takes a schema from every place llama-server reads one', async () => {
    expect(await sent({ json_schema: SCHEMA })).toEqual({ response_format: wrapped })
    expect(await sent({ response_format: { type: 'json_object', schema: SCHEMA } })).toEqual({ response_format: wrapped })
    expect(await sent({ response_format: { type: 'json_schema', schema: SCHEMA } })).toEqual({ response_format: wrapped })
    expect(await sent({ response_format: { type: 'json_schema', json_schema: { schema: SCHEMA } } })).toEqual({ response_format: wrapped })
    expect(await fit({ response_format: { type: 'json_schema', json_schema: { name: 'x', schema: SCHEMA, strict: true } } })).toBeNull()
    expect(await fit({ response_format: { type: 'json_object' } })).toBeNull()
  })

  it('a schema without an object at its root goes to the grammar', async () => {
    const list = { type: 'array', items: { type: 'string' } }
    expect(await sent({ json_schema: list })).toEqual({ grammar_schema: list })
    expect(await sent({ prompt: 'x', json_schema: SCHEMA }, '/v1/completions')).toEqual({ prompt: 'x', grammar_schema: SCHEMA })
  })

  it('an empty grammar is none', async () => {
    expect(await sent({ grammar: '', tools: TOOLS })).toEqual({ tools: TOOLS })
    expect(await sent({ grammar: null })).toEqual({ grammar: null })
    expect(await fit({ grammar: 'root ::= "a"' })).toBeNull()
  })

  it('a tool choice without tools is left out', async () => {
    expect(await sent({ tool_choice: 'required' })).toEqual({})
    expect(await sent({ tool_choice: 'required', tools: [] })).toEqual({ tools: [] })
    expect(await fit({ tool_choice: 'required', tools: TOOLS })).toBeNull()
  })
})

describe('what the app sends', () => {
  const app = (over: Partial<SamplingParams>, thinkingOff = false): Record<string, unknown> => buildRequestBody('m', HELLO as WireMessage[], { ...DEFAULT_SAMPLING, ...over }, thinkingOff)
  /** The names of llama-server's fields that Basalt refuses or would silently ignore. */
  const OTHER_NAMES = ['repeat_penalty', 'repeat_last_n', 'typical_p', 'dynatemp_range', 'dry_multiplier', 'mirostat', 'json_schema', 'n_predict', 'samplers', 'lora']

  it('a Writing request with XTC, no top_k, DRY and avoided words works', async () => {
    const body = await sent(app({ ...FICTION_SAMPLING, xtcProbability: 0.5, xtcThreshold: 0.1, topK: 0, dryMultiplier: 0.8, avoidWords: ['ab'], avoidStrength: 5 }))
    expect(body).toMatchObject({ top_k: 64, xtc_probability: 0.5, xtc_threshold: 0.1, logit_bias: { 97: expect.any(Number), 98: expect.any(Number) } })
    for (const key of OTHER_NAMES) expect(body).not.toHaveProperty(key)
  })

  it('no request keeps a name Basalt does not know', async () => {
    const probs = app({})
    addTokenProbs(probs, 6, false)
    for (const body of [app({}), app({}, true), app({ thinking: 'on', reasoningEffort: 'minimal' }), app({ jsonSchema: JSON.stringify(SCHEMA) }), app({ repeatPenalty: 1.2, seed: -1 }), app({ stop: ['a', 'b', 'c', 'd', 'e'] }), probs]) {
      const fitted = await sent(body)
      for (const key of OTHER_NAMES) expect(fitted).not.toHaveProperty(key)
      expect(fitted.seed).not.toBe(-1)
    }
  })
})

describe('paths', () => {
  it('names what to use instead of a path Basalt does not have', () => {
    expect(basaltMissing('POST', '/completion')).toMatch(/\/v1\/completions/)
    expect(basaltMissing('POST', '/v1/embeddings')).toMatch(/embeddings/)
    expect(basaltMissing('GET', '/lora-adapters?model=x')).toMatch(/load settings/)
    expect(basaltMissing('POST', '/props')).toMatch(/POST \/props/)
    expect(basaltMissing('POST', '/slots/0?action=save')).toMatch(/slot/)
    for (const path of ['/props', '/slots', '/metrics', '/health', '/v1/models']) expect(basaltMissing('GET', path)).toBeNull()
    for (const path of [CHAT, '/v1/completions', '/v1/messages', '/v1/messages/count_tokens', '/v1/responses', '/tokenize', '/detokenize', '/apply-template']) expect(basaltMissing('POST', path)).toBeNull()
  })

  it('leaves the app’s model name out of the query, and asks for the metrics as text', () => {
    expect(basaltPath('/props')).toBe('/props')
    expect(basaltPath('/props?model=Qwen%2Fx')).toBe('/props')
    expect(basaltPath('/slots?model=x&fail_on_no_slot=1')).toBe('/slots?fail_on_no_slot=1')
    expect(basaltPath('/metrics')).toBe('/metrics?format=prometheus')
    expect(basaltPath('/metrics?format=json&model=x')).toBe('/metrics?format=json')
  })
})

describe('a request of the app to a Basalt server', () => {
  const recorder = (): { calls: { url: string; init?: RequestInit }[]; send: (url: string, init?: RequestInit) => Promise<Response> } => {
    const calls: { url: string; init?: RequestInit }[] = []
    return { calls, send: async (url, init) => (calls.push({ url, init }), new Response('ok')) }
  }

  it('sends the fitted body with everything else as given', async () => {
    const { calls, send } = recorder()
    const { signal } = new AbortController()
    const headers = { 'Content-Type': 'application/json' }
    await basaltFetch('http://b', CHAT, { method: 'POST', headers, body: JSON.stringify({ repeat_penalty: 1.1, stream: true }), signal }, send)
    expect(calls).toHaveLength(1)
    expect(calls[0].url).toBe(`http://b${CHAT}`)
    expect(calls[0].init).toMatchObject({ method: 'POST', headers })
    expect(calls[0].init?.signal).toBe(signal)
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({ repetition_penalty: 1.1, stream: true })
  })

  it('passes on what needs no fitting, and what is no JSON, untouched', async () => {
    const { calls, send } = recorder()
    const plain = { method: 'POST', body: '{"content":"x"}' }
    await basaltFetch('http://b', '/tokenize', plain, send)
    const broken = { method: 'POST', body: 'not json' }
    await basaltFetch('http://b', CHAT, broken, send)
    await basaltFetch('http://b', '/props?model=x', undefined, send)
    expect(calls.map((c) => c.url)).toEqual(['http://b/tokenize', `http://b${CHAT}`, 'http://b/props'])
    expect(calls[0].init).toBe(plain)
    expect(calls[1].init).toBe(broken)
  })

  it('answers a missing path itself, in llama-server’s error shape', async () => {
    const { calls, send } = recorder()
    const res = await basaltFetch('http://b', '/completion', { method: 'POST', body: '{}' }, send)
    expect(res.status).toBe(404)
    expect(await res.json()).toEqual({ error: { code: 404, type: 'not_found_error', message: expect.stringContaining('/v1/completions') } })
    expect(calls).toHaveLength(0)
  })
})
