// Token probabilities (0.75.0): the request asks llama-server for them, the stream's answer tokens are read, the done
// event carries them, and the chat keeps, merges and branches from them. A fake llama-server; no model.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import { editedReply, TOKEN_PROBS_MAX, type ChatMessage, type ChatRequest, type LoadedInstance, type StreamEvent, type TokenProb } from '@shared/types'
import { ChatService, addTokenProbs } from '../src/main/chat/service'
import { interpretChunk, parseLogprobs, probOf } from '../src/main/chat/sse'
import type { InstanceManager } from '../src/main/engine/instances'
import { formatProb, joinTokens, mergeTokenProbs, messageWithPick, probBand, probSummary, showToken, textWithPick, tokensStart } from '../src/renderer/src/lib/tokenProbs'

const lp = (token: string, p: number, top: [string, number][] = []) => ({
  token,
  logprob: Math.log(p),
  top_logprobs: [[token, p] as [string, number], ...top].map(([t, q]) => ({ token: t, logprob: Math.log(q) }))
})

describe('reading probabilities', () => {
  it('turns log probabilities into rounded probabilities, junk into 0', () => {
    expect(probOf(Math.log(0.5))).toBe(0.5)
    expect(probOf(0)).toBe(1)
    expect(probOf(-Infinity)).toBe(0)
    expect(probOf('x')).toBe(0)
  })

  it('keeps each token with its other picks, likeliest first, without the token itself', () => {
    const out = parseLogprobs([lp(' cat', 0.6, [[' dog', 0.1], [' bird', 0.3]]), { token: 5 }, null])
    expect(out).toEqual([{ t: ' cat', p: 0.6, alts: [{ t: ' bird', p: 0.3 }, { t: ' dog', p: 0.1 }] }])
    expect(parseLogprobs('nope')).toEqual([])
  })

  it('reads them from an answer chunk, not from a reasoning one', () => {
    const answer = interpretChunk({ choices: [{ delta: { content: 'Hi' }, logprobs: { content: [lp('Hi', 0.9)] } }] })
    expect(answer.probs).toEqual([{ t: 'Hi', p: 0.9 }])
    const thinking = interpretChunk({ choices: [{ delta: { reasoning_content: 'hm' }, logprobs: { content: [lp('hm', 0.9)] } }] })
    expect(thinking.probs).toBeUndefined()
  })

  it('asks a llama-server only, never with tools, and clamps the number of picks', () => {
    const body: Record<string, unknown> = {}
    expect(addTokenProbs(body, 6, false)).toBe(true)
    expect(body).toMatchObject({ logprobs: true, top_logprobs: 6 })
    const big: Record<string, unknown> = {}
    addTokenProbs(big, 99, false)
    expect(big.top_logprobs).toBe(20)
    expect(addTokenProbs({}, 6, true)).toBe(false)
    expect(addTokenProbs({ tools: [{}] }, 6, false)).toBe(false)
    expect(addTokenProbs({}, undefined, false)).toBe(false)
  })
})

describe('a chat request with token probabilities', () => {
  let upstream: http.Server
  let port: number
  let bodies: Record<string, unknown>[]
  let instances: InstanceManager
  const SSE = (o: unknown): string => `data: ${JSON.stringify(o)}\n\n`
  const request = (over: Partial<ChatRequest> = {}): ChatRequest => ({ requestId: 'r', modelId: 'm', messages: [{ role: 'user', content: 'hi' }], sampling: DEFAULT_SAMPLING, overflow: 'stop', ...over })

  beforeEach(async () => {
    bodies = []
    upstream = http.createServer((req, res) => {
      let text = ''
      req.on('data', (c) => (text += c))
      req.on('end', () => {
        bodies.push(JSON.parse(text))
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        res.write(SSE({ choices: [{ delta: { reasoning_content: 'think' }, logprobs: { content: [lp('think', 0.5)] } }] }))
        res.write(SSE({ choices: [{ delta: { content: 'Hello' }, logprobs: { content: [lp('Hello', 0.8, [['Hi', 0.15]])] } }] }))
        res.write(SSE({ choices: [{ delta: { content: ' there' }, logprobs: { content: [lp(' there', 0.4, [[' you', 0.35]])] } }] }))
        res.write(SSE({ choices: [{ delta: {}, finish_reason: 'stop' }] }))
        res.end('data: [DONE]\n\n')
      })
    })
    await new Promise<void>((r) => upstream.listen(0, '127.0.0.1', () => r()))
    port = (upstream.address() as { port: number }).port
    const inst = { instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: DEFAULT_LOAD_CONFIG, adapters: [] } as unknown as LoadedInstance
    instances = {
      list: () => [inst],
      get: () => inst,
      readyFor: () => inst,
      acquire: () => () => undefined,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init)
    } as unknown as InstanceManager
  })
  afterEach(async () => {
    upstream.closeAllConnections()
    await new Promise<void>((r) => upstream.close(() => r()))
  })

  it('sends logprobs and puts the answer tokens on the done event', async () => {
    const events: StreamEvent[] = []
    await new ChatService(instances, (e) => events.push(e)).start(request({ tokenProbs: 6 }))
    expect(bodies[0]).toMatchObject({ logprobs: true, top_logprobs: 6 })
    const done = events.find((e) => e.type === 'done')
    expect(done?.type === 'done' && done.tokenProbs).toEqual([
      { t: 'Hello', p: 0.8, alts: [{ t: 'Hi', p: 0.15 }] },
      { t: ' there', p: 0.4, alts: [{ t: ' you', p: 0.35 }] }
    ])
  })

  it('without the switch, asks for nothing and sends none', async () => {
    const events: StreamEvent[] = []
    await new ChatService(instances, (e) => events.push(e)).start(request())
    expect(bodies[0].logprobs).toBeUndefined()
    const done = events.find((e) => e.type === 'done')
    expect(done && 'tokenProbs' in done).toBe(false)
  })
})

describe('the chat keeps them', () => {
  const tokens: TokenProb[] = [
    { t: 'The', p: 0.95 },
    { t: ' cat', p: 0.3, alts: [{ t: ' dog', p: 0.25 }, { t: ' bird', p: 0.1 }] },
    { t: ' sat', p: 0.7 }
  ]
  const reply: ChatMessage = { id: 'a', role: 'assistant', content: 'The cat sat', tokenProbs: tokens, rating: 'up', createdAt: 1 }

  it('a new reply keeps its tokens; a continued one adds to them; a reply that does not match keeps only the new', () => {
    expect(mergeTokenProbs('The cat sat', undefined, tokens)).toEqual(tokens)
    const more = [{ t: ' down', p: 0.6 }]
    expect(mergeTokenProbs('The cat sat down', tokens, more)).toEqual([...tokens, ...more])
    expect(mergeTokenProbs('Other text down', tokens, more)).toEqual(more)
    expect(mergeTokenProbs('The cat sat', tokens, undefined)).toEqual(tokens)
    expect(mergeTokenProbs('Edited', tokens, undefined)).toBeUndefined()
  })

  it('never keeps more than the cap', () => {
    const many = Array.from({ length: TOKEN_PROBS_MAX }, () => ({ t: 'a', p: 1 }))
    expect(mergeTokenProbs('a'.repeat(TOKEN_PROBS_MAX + 1), many, [{ t: 'a', p: 1 }])).toHaveLength(TOKEN_PROBS_MAX)
  })

  it('finds where the tokens start in the reply, and the text with another pick', () => {
    expect(tokensStart('Sure! The cat sat', tokens)).toBe(6)
    expect(tokensStart('changed', tokens)).toBeNull()
    expect(textWithPick('Sure! The cat sat', tokens, 1, ' dog')).toBe('Sure! The dog')
    expect(textWithPick('changed', tokens, 1, ' dog')).toBeNull()
  })

  it('a branch from another pick ends at that token, keeps the original as an alternative and drops the verdict', () => {
    const m = messageWithPick(reply, 1, { t: ' dog', p: 0.25 })!
    expect(m.content).toBe('The dog')
    expect(m.rating).toBeUndefined()
    expect(m.tokenProbs).toEqual([
      { t: 'The', p: 0.95 },
      { t: ' dog', p: 0.25, alts: [{ t: ' cat', p: 0.3 }, { t: ' bird', p: 0.1 }] }
    ])
    expect(joinTokens(m.tokenProbs!)).toBe(m.content)
    expect(messageWithPick({ ...reply, content: 'edited' }, 1, { t: ' dog', p: 0.25 })).toBeNull()
    // The text is the model's again, so nothing of an edit made before stays.
    const edited = messageWithPick({ ...reply, originalContent: 'x', originalIncomplete: true }, 1, { t: ' dog', p: 0.25 })
    expect(edited).not.toHaveProperty('originalContent')
    expect(edited).not.toHaveProperty('originalIncomplete')
  })

  it('an edited reply drops its probabilities; an unchanged one keeps them', () => {
    expect(editedReply(reply, 'Something else').tokenProbs).toBeUndefined()
    expect(editedReply(reply, 'The cat sat').tokenProbs).toEqual(tokens)
  })

  it('shows bands, percents, tokens and a summary', () => {
    expect([0.95, 0.6, 0.3, 0.05].map(probBand)).toEqual([0, 1, 2, 3])
    expect(formatProb(0.995)).toBe('99.5 %')
    expect(formatProb(0.42)).toBe('42 %')
    expect(formatProb(0.0001)).toBe('<0.1 %')
    expect(formatProb(1)).toBe('100 %')
    expect(showToken(' a\n')).toBe('·a⏎')
    expect(probSummary(tokens)).toEqual({ unsure: 1, mean: (0.95 + 0.3 + 0.7) / 3 })
  })
})
