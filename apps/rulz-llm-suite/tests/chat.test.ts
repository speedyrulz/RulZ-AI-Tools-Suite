import { jsonifyToolCallArgs, templateStringifiesArgs } from '../src/main/chat/toolArgs'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { buildRequestBody, DeltaBatcher } from '../src/main/chat/service'

describe('DeltaBatcher', () => {
  it('sends streamed text in batches and flushes on demand', () => {
    vi.useFakeTimers()
    try {
      const sent: [string, string][] = []
      const b = new DeltaBatcher((c, r) => sent.push([c, r]), 30)
      b.push('Hel', undefined)
      b.push('lo', 'hmm')
      expect(sent).toEqual([])
      vi.advanceTimersByTime(30)
      expect(sent).toEqual([['Hello', 'hmm']])
      b.push(' world', undefined)
      b.flush()
      b.flush()
      expect(sent).toEqual([['Hello', 'hmm'], [' world', '']])
      vi.advanceTimersByTime(100)
      expect(sent).toHaveLength(2)
    } finally {
      vi.useRealTimers()
    }
  })
})
import { errorFromBody, interpretChunk, SseParser, statsFromTimings } from '../src/main/chat/sse'
import { parseSampling, parseSettings } from '../src/main/settings/schema'
import { openAfterThinking } from '../src/renderer/src/lib/thinking'

describe('SseParser', () => {
  it('handles payloads split across chunks', () => {
    const p = new SseParser()
    expect(p.push('data: {"a":1}\n\nda')).toEqual(['{"a":1}'])
    expect(p.push('ta: {"b":2}\r\n\ndata: [DONE]\n')).toEqual(['{"b":2}', '[DONE]'])
  })
  it('turns error: lines into error payloads', () => {
    const [payload] = new SseParser().push('error: {"message":"boom"}\n')
    expect(interpretChunk(JSON.parse(payload)).error).toBe('boom')
  })
})

describe('interpretChunk', () => {
  it('extracts content, reasoning, finish reason, timings and progress', () => {
    expect(interpretChunk({ choices: [{ delta: { reasoning_content: 'hmm' } }] })).toEqual({ reasoning: 'hmm' })
    expect(interpretChunk({ choices: [{ delta: { content: 'Hi' }, finish_reason: 'stop' }] })).toEqual({ content: 'Hi', finishReason: 'stop' })
    expect(interpretChunk({ choices: [], prompt_progress: { total: 110, cache: 10, processed: 60 } }).progress).toEqual({ processed: 50, total: 100 })
    const stats = statsFromTimings({ predicted_per_second: 42, predicted_n: 10, prompt_n: 5, cache_n: 3 }, {})
    expect(stats).toEqual({ tokensPerSecond: 42, predictedTokens: 10, promptTokens: 8, cachedTokens: 3 })
  })
  it('fills the prompt speed from prompt_n / prompt_ms, cached tokens excluded', () => {
    const stats = statsFromTimings({ prompt_n: 200, prompt_ms: 400, predicted_per_second: 30, predicted_n: 60, cache_n: 50 }, {})
    expect(stats.promptTokensPerSecond).toBeCloseTo(500, 6)
    expect(stats.promptTokens).toBe(250)
    expect(statsFromTimings({ prompt_n: 0, prompt_ms: 5 }, {}).promptTokensPerSecond).toBeUndefined()
    expect(statsFromTimings({ prompt_n: 5, prompt_ms: 0 }, {}).promptTokensPerSecond).toBeUndefined()
    expect(statsFromTimings(undefined, {}).promptTokensPerSecond).toBeUndefined()
  })
  it('reads error bodies', () => {
    expect(errorFromBody(400, '{"error":{"message":"context exceeded"}}')).toBe('context exceeded')
    expect(errorFromBody(500, '')).toBe('HTTP 500')
  })
})

describe('buildRequestBody', () => {
  it('maps sampling params and optional fields', () => {
    const body = buildRequestBody('m', [], { ...DEFAULT_SAMPLING, maxTokens: 100, stop: ['###'], jsonSchema: '{"type":"object"}' })
    expect(body).toMatchObject({ model: 'm', stream: true, max_tokens: 100, stop: ['###'], top_k: 40, min_p: 0.05 })
    expect(body.response_format).toEqual({ type: 'json_schema', json_schema: { name: 'output', schema: { type: 'object' } } })
    expect(buildRequestBody('m', [], DEFAULT_SAMPLING)).not.toHaveProperty('max_tokens')
  })
  it('sends thinking settings only when they differ from the model default', () => {
    const plain = buildRequestBody('m', [], DEFAULT_SAMPLING)
    for (const key of ['chat_template_kwargs', 'reasoning_effort', 'thinking_budget_tokens', 'reasoning_budget_message']) {
      expect(plain).not.toHaveProperty(key)
    }
    const tuned = buildRequestBody('m', [], {
      ...DEFAULT_SAMPLING,
      thinking: 'on',
      reasoningEffort: 'high',
      thinkingBudget: 1024,
      thinkingBudgetMessage: 'Time to answer.'
    })
    expect(tuned).toMatchObject({
      chat_template_kwargs: { enable_thinking: true },
      reasoning_effort: 'high',
      thinking_budget_tokens: 1024,
      reasoning_budget_message: 'Time to answer.'
    })
  })
  it('sends nothing for DRY, XTC or avoided words with the default settings', () => {
    const plain = buildRequestBody('m', [], DEFAULT_SAMPLING)
    for (const key of Object.keys(plain)) expect(key).not.toMatch(/^dry_|^xtc_|^logit_bias$/)
  })
  it('sends DRY, XTC and the avoid list when they are on', () => {
    const body = buildRequestBody('m', [], {
      ...DEFAULT_SAMPLING,
      dryMultiplier: 0.8,
      dryAllowedLength: 3,
      drySequenceBreakers: ['\n', 'Aria'],
      xtcProbability: 0.5,
      xtcThreshold: 0.15,
      avoidWords: ['tapestry', ' ', 'tapestry', 'testament'],
      avoidStrength: 7
    })
    expect(body).toMatchObject({
      dry_multiplier: 0.8,
      dry_base: 1.75,
      dry_allowed_length: 3,
      dry_sequence_breakers: ['\n', 'Aria'],
      xtc_probability: 0.5,
      xtc_threshold: 0.15
    })
    // -1 (whole context) is the server default and some builds reject it in a request: left out; 0 and up are sent.
    expect(body).not.toHaveProperty('dry_penalty_last_n')
    const look = buildRequestBody('m', [], { ...DEFAULT_SAMPLING, dryMultiplier: 0.8, dryPenaltyLastN: 512 })
    expect(look.dry_penalty_last_n).toBe(512)
    expect(body.logit_bias).toEqual([
      ['tapestry', -7],
      [' tapestry', -7],
      ['testament', -7],
      [' testament', -7]
    ])
  })
  it('leaves DRY settings out while DRY is off, and XTC settings while XTC is off', () => {
    const body = buildRequestBody('m', [], { ...DEFAULT_SAMPLING, dryMultiplier: 0, dryBase: 3, xtcProbability: 0, xtcThreshold: 0.3 })
    expect(body).not.toHaveProperty('dry_base')
    expect(body).not.toHaveProperty('dry_sequence_breakers')
    expect(body).not.toHaveProperty('xtc_threshold')
  })
  it('loads sampling saved before DRY, XTC and avoid words existed', () => {
    const { dryMultiplier: _a, xtcProbability: _b, avoidWords: _c, ...old } = DEFAULT_SAMPLING
    expect(parseSampling(old)).toEqual(DEFAULT_SAMPLING)
    expect(parseSampling({ ...old, dryMultiplier: 'x', avoidWords: [1], xtcProbability: 7, drySequenceBreakers: 'no' })).toEqual(DEFAULT_SAMPLING)
    expect(parseSampling({ ...old, dryMultiplier: 0.8, avoidWords: ['tapestry'] })).toMatchObject({ dryMultiplier: 0.8, avoidWords: ['tapestry'] })
    expect(parseSettings({}).defaultSampling).toMatchObject({ dryMultiplier: 0, xtcProbability: 0, avoidWords: [], avoidStrength: 5 })
  })
  it('turns thinking off, including when a handoff asks for it', () => {
    const off = buildRequestBody('m', [], { ...DEFAULT_SAMPLING, thinking: 'off', reasoningEffort: 'high', thinkingBudget: 10 })
    expect(off.chat_template_kwargs).toEqual({ enable_thinking: false })
    // "none" keeps a server started with --reasoning-effort from refusing the request; the chosen effort is not sent.
    expect(off.reasoning_effort).toBe('none')
    expect(off).not.toHaveProperty('thinking_budget_tokens')
    const handoff = buildRequestBody('m', [], { ...DEFAULT_SAMPLING, thinking: 'on', reasoningEffort: 'high' }, true)
    expect(handoff.chat_template_kwargs).toEqual({ enable_thinking: false })
    expect(handoff.reasoning_effort).toBe('none')
  })
})

describe('tool-call arguments for templates that print Python values', () => {
  const qwenCoder =
    "{{- '<parameter=' + args_name + '>\n' }}{%- set args_value = args_value if args_value is string else args_value | string %}{{- args_value }}"
  const fixed =
    "{{- '<parameter=' + args_name + '>\n' }}{%- set args_value = args_value | tojson | safe if args_value is mapping else args_value | string %}"

  it('spots only the XML-parameter templates that use | string', () => {
    expect(templateStringifiesArgs(qwenCoder)).toBe(true)
    expect(templateStringifiesArgs(fixed)).toBe(false)
    expect(templateStringifiesArgs('{{ tool_call.arguments | tojson }}')).toBe(false)
    expect(templateStringifiesArgs(undefined)).toBe(false)
  })

  it('turns non-string values into JSON text and leaves the rest alone', () => {
    const out = jsonifyToolCallArgs([
      { role: 'user', content: 'hi' },
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { id: 'a', type: 'function', function: { name: 'load', arguments: '{"names":["x","y"],"deep":true,"path":"C:\\\\a"}' } },
          { id: 'b', type: 'function', function: { name: 'bad', arguments: 'not json' } }
        ]
      }
    ])
    const calls = out[1].tool_calls!
    expect(JSON.parse(calls[0].function.arguments)).toEqual({ names: '["x","y"]', deep: 'true', path: 'C:\\a' })
    expect(calls[1].function.arguments).toBe('not json')
    expect(out[0]).toEqual({ role: 'user', content: 'hi' })
  })
})

describe('reasoning block after thinking ends', () => {
  it('folds away by default', () => {
    expect(openAfterThinking(true, { defaultOpen: false, keepOpen: false })).toBe(false)
  })
  it('stays open with "Keep reasoning open after the answer" or "Expand reasoning blocks by default"', () => {
    expect(openAfterThinking(true, { defaultOpen: false, keepOpen: true })).toBe(true)
    expect(openAfterThinking(true, { defaultOpen: true, keepOpen: false })).toBe(true)
  })
  it('stays open when a search jumped to it', () => {
    expect(openAfterThinking(true, { defaultOpen: false, keepOpen: false, revealed: true })).toBe(true)
    expect(openAfterThinking(false, { defaultOpen: false, keepOpen: false, revealed: true })).toBe(false)
  })
  it('stays folded when the user closed it by hand', () => {
    expect(openAfterThinking(false, { defaultOpen: false, keepOpen: true })).toBe(false)
  })
  it('is off by default and saved with the other settings', () => {
    expect(parseSettings({}).keepThinkingOpen).toBe(false)
    expect(parseSettings({ keepThinkingOpen: true }).keepThinkingOpen).toBe(true)
    expect(parseSettings({ keepThinkingOpen: 'yes' }).keepThinkingOpen).toBe(false)
  })
})
