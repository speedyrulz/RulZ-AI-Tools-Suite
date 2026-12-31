// An unattended practice session in the main process (src/main/re/session.ts), against a scripted model. The
// expectations are what the old loop did: lib/batchRunner.ts driving the chat store (startRe, startGeneration,
// handleEvent, runToolRound, gradePractice, failRePractice), read off that code before it was removed.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { isScored, itemResult, REMOTE_DENIAL, sessionStats, UNATTENDED_DENIAL } from '@shared/batch'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ModelModeDefaults } from '@shared/modes'
import { extractAnswer, RE_SYSTEM_PROMPT, reFirstMessage, reSampling, TRIAGE_PROMPT } from '@shared/re'
import { META_LOAD, META_SEARCH, META_UNLOAD, toolDefinition } from '@shared/tools'
import type { ChatRequest, Conversation, McpServerStatus, StreamEvent, ToolResult } from '@shared/types'
import { runSession, SAVE_RETRY_WAITS_MS, TRANSPORT_RETRY_MS, type InstanceState, type SessionDeps, type SessionSettings, type SessionSpec } from '../src/main/re/session'

// ---------- fakes ----------

interface Step {
  content?: string
  reasoning?: string
  tools?: { name: string; args?: string }[]
  /** The finish reason of the reply ('stop' when absent); 'length' = cut off at the token limit. */
  finish?: string
  /** The request fails with this text. */
  error?: string
  transport?: boolean
  /** The error is one the same request would meet again (spending limit, key, credits). */
  fatal?: boolean
  /** Never answers; it ends when the request is aborted. */
  hang?: boolean
}

const tool = (name: string, description = `${name} does a thing`) => ({
  qualifiedName: `rea__${name}`,
  server: 'rea',
  name,
  description,
  inputSchema: { type: 'object', properties: {} }
})
const TOOLS = ['open_binary', 'binary_overview', 'search_strings', 'search_procedures', 'procedure_pseudo_code', 'xrefs', 'start_gdb_session'].map((n) => tool(n))
const STARTER = ['rea__open_binary', 'rea__binary_overview', 'rea__search_strings', 'rea__search_procedures', 'rea__procedure_pseudo_code', 'rea__xrefs']
const SERVERS: McpServerStatus[] = [{ name: 'rea', transport: 'stdio', state: 'connected', tools: TOOLS, log: [] }]

const settings = (o: Partial<SessionSettings> = {}): SessionSettings => ({
  toolsEnabled: true,
  toolMode: 'auto',
  toolBudgetTokens: 6000,
  disabledTools: [],
  confirmToolCalls: true,
  allowedTools: [],
  defaultSampling: DEFAULT_SAMPLING,
  contextOverflow: 'truncateMiddle',
  compactToolResults: false,
  keepFullToolResults: 3,
  ...o,
  re: { maxToolRounds: 80, toolBudgetTokens: 16000, kitDir: 'C:\\kit', autoApproveStatic: true, collect: true, ...(o.re ?? {}) }
})

interface Harness {
  deps: SessionDeps
  spec: SessionSpec
  ctrl: AbortController
  requests: ChatRequest[]
  aborted: string[]
  released: string[]
  saves: { conv: Conversation; rev: number }[]
  live: Conversation[]
  toolCalls: { name: string; arguments: string }[]
  clock: { t: number }
  state: { value: InstanceState }
}

function harness(
  script: Step[],
  o: {
    settings?: SessionSettings
    results?: Record<string, ToolResult>
    hangTools?: boolean
    minutes?: number
    state?: () => InstanceState
    watched?: boolean
    grade?: SessionDeps['grade']
    maxToolRounds?: number
    contextLength?: number
  } = {}
): Harness {
  const requests: ChatRequest[] = []
  const aborted: string[] = []
  const released: string[] = []
  const saves: { conv: Conversation; rev: number }[] = []
  const live: Conversation[] = []
  const toolCalls: { name: string; arguments: string }[] = []
  const clock = { t: 1_000_000 }
  const state = { value: 'ready' as InstanceState }
  const hangs = new Map<string, () => void>()
  let step = 0
  let n = 0
  const ctrl = new AbortController()
  const deps: SessionDeps = {
    now: () => (o.minutes ? Date.now() : clock.t),
    sleep: async (ms) => {
      clock.t += ms
    },
    uid: () => `u${++n}`,
    settings: () => o.settings ?? settings(),
    servers: () => SERVERS,
    instance: () => ({ hasVision: false, contextLength: o.contextLength ?? null }),
    instanceState: () => (o.state ? o.state() : state.value),
    chat: {
      async start(req, onEvent) {
        requests.push(structuredClone(req))
        const s = script[step++] ?? { content: 'ANSWER: 42' }
        const emit = (e: StreamEvent): void => onEvent(e)
        if (s.hang) {
          await new Promise<void>((resolve) => hangs.set(req.requestId, resolve))
          emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stopped', promptTokens: 10, predictedTokens: 1 } })
          return
        }
        if (s.reasoning) emit({ type: 'delta', requestId: req.requestId, reasoning: s.reasoning })
        if (s.content) emit({ type: 'delta', requestId: req.requestId, content: s.content })
        if (s.error) {
          emit({ type: 'error', requestId: req.requestId, error: s.error, stats: { stopReason: 'error' }, ...(s.transport ? { transport: true } : {}), ...(s.fatal ? { fatal: true } : {}) })
          return
        }
        emit({
          type: 'done',
          requestId: req.requestId,
          stats: { stopReason: s.finish ?? 'stop', promptTokens: 100 * step, predictedTokens: 10 },
          ...(s.tools
            ? { toolCalls: s.tools.map((t, i) => ({ id: `call_${step}_${i}`, type: 'function' as const, function: { name: t.name, arguments: t.args ?? '{}' } })) }
            : {})
        })
      },
      abort: (id) => {
        aborted.push(id)
        hangs.get(id)?.()
      },
      releaseTurn: (id) => void released.push(id)
    },
    callTool: (call, signal) => {
      toolCalls.push(call)
      if (o.hangTools) {
        return new Promise<ToolResult>((resolve) => signal.addEventListener('abort', () => resolve({ text: 'The tool call was stopped.', isError: true })))
      }
      return Promise.resolve(o.results?.[call.name] ?? { text: `result of ${call.name}`, isError: false })
    },
    grade:
      o.grade ??
      (async (_kit, _id, _target, text) => {
        const answer = extractAnswer(text)
        return { answer, passed: answer === '42', expected: '42' }
      }),
    save: async (conv, rev) => void saves.push({ conv, rev }),
    onLive: (conv) => void live.push(conv),
    watched: () => o.watched ?? false
  }
  const spec: SessionSpec = {
    conversationId: 'chat-1',
    target: 'C:\\work\\xor-1\\1\\xor-1.exe',
    goal: 'Solve C:\\work\\xor-1\\1\\xor-1.exe',
    modelId: 'm/model.gguf',
    instanceId: 'inst-7',
    practice: { taskId: 'xor-1', family: 'xor', tier: 'easy', kitDir: 'C:\\kit' },
    minutesPerTask: o.minutes ?? 0,
    collect: true,
    signal: ctrl.signal,
    ...(o.maxToolRounds ? { maxToolRounds: o.maxToolRounds } : {})
  }
  return { deps, spec, ctrl, requests, aborted, released, saves, live, toolCalls, clock, state }
}

const assistants = (c: Conversation) => c.messages.filter((m) => m.role === 'assistant')

describe('a session on a rented instance', () => {
  const steps: Step[] = [
    { tools: [{ name: 'rea__open_binary', args: '{"path":"C:\\\\Users\\\\u\\\\secret.db"}' }, { name: 'rea__open_binary', args: '{"path":"C:\\\\work\\\\xor-1\\\\1\\\\xor-1.exe"}' }, { name: 'rea__start_gdb_session' }, { name: 'rea__xrefs', args: '{"address":"0x10"}' }] },
    { content: 'ANSWER: 42' }
  ]
  const loose = settings({ confirmToolCalls: false, allowedTools: ['rea__start_gdb_session', 'rea__open_binary'] })

  it('runs static analysis of the task folder only, whatever the approval settings are', async () => {
    for (const how of ['flag', 'model id'] as const) {
      const h = harness(structuredClone(steps), { settings: loose })
      const r = await runSession(h.deps, { ...h.spec, ...(how === 'flag' ? { remote: true } : { modelId: 'vast/m' }) })
      expect(h.toolCalls.map((c) => c.arguments)).toEqual(['{"path":"C:\\\\work\\\\xor-1\\\\1\\\\xor-1.exe"}', '{"address":"0x10"}'])
      const calls = r.conversation.messages.flatMap((m) => m.toolCalls ?? [])
      expect(calls.map((c) => c.status)).toEqual(['denied', 'done', 'denied', 'done'])
      expect(calls[0].result).toBe(REMOTE_DENIAL)
      expect(sessionStats(r.conversation)).toMatchObject({ denied: 2 })
      expect(r.conversation.re?.outcome).toBe('solved')
    }
  })

  it('fences a session by the model id of an OpenRouter model, without the remote flag', async () => {
    const h = harness(structuredClone(steps), { settings: loose })
    const r = await runSession(h.deps, { ...h.spec, modelId: 'openrouter/vendor/model' })
    expect(h.toolCalls.map((c) => c.arguments)).toEqual(['{"path":"C:\\\\work\\\\xor-1\\\\1\\\\xor-1.exe"}', '{"address":"0x10"}'])
    const calls = r.conversation.messages.flatMap((m) => m.toolCalls ?? [])
    expect(calls.map((c) => c.status)).toEqual(['denied', 'done', 'denied', 'done'])
    expect(calls[0].result).toBe(REMOTE_DENIAL)
    expect(r.fatal).toBeUndefined()
  })

  it('leaves a model on this PC with the approval settings', async () => {
    const h = harness(structuredClone(steps), { settings: loose })
    await runSession(h.deps, h.spec)
    expect(h.toolCalls).toHaveLength(4)
  })
})

describe('a practice session', () => {
  it('builds the chat the way the chat store did, and solves a task', async () => {
    const h = harness([{ reasoning: 'let me look', tools: [{ name: 'rea__xrefs', args: '{"a":1}' }] }, { content: 'The answer is below.\nANSWER: 42' }])
    const r = await runSession(h.deps, h.spec)
    const c = r.conversation
    // The conversation as startRe made it.
    expect(c).toMatchObject({
      id: 'chat-1',
      title: 'Practice: xor-1',
      folder: null,
      pinned: false,
      modelId: 'm/model.gguf',
      systemPrompt: RE_SYSTEM_PROMPT,
      sampling: reSampling(DEFAULT_SAMPLING),
      adapters: null,
      presetId: null,
      activeTools: STARTER
    })
    expect(c.re).toMatchObject({ target: h.spec.target, goal: h.spec.goal, collect: true, practice: { taskId: 'xor-1', family: 'xor', tier: 'easy', kitDir: 'C:\\kit' } })
    // First request: system prompt and the first message, the model pinned to its instance, recorded.
    const first = h.requests[0]
    expect(first.resumeKey).toBe('chat:chat-1')
    expect(first.messages).toEqual([
      { role: 'system', content: RE_SYSTEM_PROMPT },
      { role: 'user', content: reFirstMessage(h.spec.goal, h.spec.target) }
    ])
    expect(first).toMatchObject({ modelId: 'm/model.gguf', instanceId: 'inst-7', adapters: null, overflow: 'truncateMiddle', record: { conversationId: 'chat-1' } })
    // practice: the main process leaves read_pdf out of the definitions for practice sessions.
    expect(first.tools).toEqual({ mode: 'all', active: [], practice: true })
    // Second request: the tool call, its result, and the model's thinking kept (interleaved thinking).
    expect(h.requests[1].messages.slice(2)).toEqual([
      {
        role: 'assistant',
        content: '',
        reasoning_content: 'let me look',
        tool_calls: [{ id: 'call_1_0', type: 'function', function: { name: 'rea__xrefs', arguments: '{"a":1}' } }]
      },
      { role: 'tool', tool_call_id: 'call_1_0', content: 'result of rea__xrefs' }
    ])
    // Messages: the user's, the call (with stats), the final reply.
    expect(c.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'assistant'])
    const [callMsg, finalMsg] = assistants(c)
    expect(callMsg.toolCalls).toEqual([{ id: 'call_1_0', name: 'rea__xrefs', arguments: '{"a":1}', status: 'done', result: 'result of rea__xrefs' }])
    expect(callMsg.reasoning).toBe('let me look')
    expect(callMsg.stats).toMatchObject({ stopReason: 'stop', promptTokens: 100, predictedTokens: 10 })
    expect(finalMsg.content).toBe('The answer is below.\nANSWER: 42')
    // Graded, as gradePractice sets it.
    expect(c.re).toMatchObject({ outcome: 'solved', autoGraded: true, practice: { answer: '42', expected: '42' } })
    expect(r).toMatchObject({ end: 'done', timedOut: false, lost: false, aborted: null })
    expect(itemResult(c, r.end, { timedOut: r.timedOut })).toEqual({ status: 'solved', answer: '42' })
    expect(sessionStats(c)).toMatchObject({ toolRounds: 1, promptTokens: 200, outputTokens: 20, denied: 0 })
    // The model was held for the tool round and let go when the next round started.
    expect(h.released).toEqual([h.requests[0].requestId])
  })

  it('saves at the points the store did (a round start, a final reply, the grade), each as the next revision', async () => {
    const h = harness([{ tools: [{ name: 'rea__xrefs' }] }, { content: 'ANSWER: 42' }])
    await runSession(h.deps, h.spec)
    // round 1 start, round 2 start (with the tool results), final reply, grade.
    expect(h.saves.map((s) => s.rev)).toEqual([1, 2, 3, 4])
    expect(h.saves.map((s) => s.conv.poolRev)).toEqual([1, 2, 3, 4])
    // The saved chat of a round start has the user's message and no empty reply.
    expect(h.saves[0].conv.messages.map((m) => m.role)).toEqual(['user'])
    expect(h.saves[1].conv.messages.map((m) => m.role)).toEqual(['user', 'assistant'])
    expect(h.saves[3].conv.re?.outcome).toBe('solved')
  })

  describe('a save that fails', () => {
    it('is tried again after a short wait, and nothing is reported when it then works', async () => {
      const h = harness([{ content: 'ANSWER: 42' }])
      let failures = 2
      const written: number[] = []
      h.deps.save = async (_c, rev) => {
        if (failures-- > 0) throw new Error('EBUSY')
        written.push(rev)
      }
      const r = await runSession(h.deps, h.spec)
      expect(r.saveError).toBeUndefined()
      expect(written.length).toBeGreaterThan(0)
      expect(written.at(-1)).toBe(3)
      // At least the first wait went by (a newer copy may take over from a failed one).
      expect(h.clock.t - 1_000_000).toBeGreaterThanOrEqual(SAVE_RETRY_WAITS_MS[0])
    })

    it('is reported in the result when the final save keeps failing', async () => {
      const h = harness([{ content: 'ANSWER: 42' }])
      const warned: string[] = []
      h.deps.warn = (m) => void warned.push(m)
      h.deps.save = async () => Promise.reject(new Error('disk full'))
      const r = await runSession(h.deps, h.spec)
      expect(r.saveError).toBe('disk full')
      expect(r.end).toBe('done')
      expect(warned.some((m) => m.includes('disk full'))).toBe(true)
    })

    it('does not count an earlier failure when a later save is written', async () => {
      const h = harness([{ tools: [{ name: 'rea__xrefs' }] }, { content: 'ANSWER: 42' }])
      const written: number[] = []
      // Revision 1 never works, the rest do: the later copies hold everything revision 1 had.
      h.deps.save = async (_c, rev) => {
        if (rev === 1) throw new Error('locked')
        written.push(rev)
      }
      const r = await runSession(h.deps, h.spec)
      expect(r.saveError).toBeUndefined()
      expect(written.at(-1)).toBe(4)
    })
  })

  it('grades a wrong answer as wrong and a reply without ANSWER as no answer', async () => {
    const wrong = harness([{ content: 'ANSWER: 41' }])
    const w = await runSession(wrong.deps, wrong.spec)
    expect(w.conversation.re).toMatchObject({ outcome: 'failed', autoGraded: true, practice: { answer: '41', expected: '42' } })
    expect(itemResult(w.conversation, w.end)).toEqual({ status: 'wrong', answer: '41' })
    const none = harness([{ content: 'I could not tell.' }])
    const n = await runSession(none.deps, none.spec)
    expect(n.conversation.re).toMatchObject({ outcome: 'failed', autoGraded: true })
    expect(itemResult(n.conversation, n.end)).toEqual({ status: 'no-answer' })
  })

  it('leaves a session ungraded when grading fails', async () => {
    const h = harness([{ content: 'ANSWER: 42' }], { grade: async () => Promise.reject(new Error('kit gone')) })
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('done')
    expect(itemResult(r.conversation, r.end)).toEqual({ status: 'error', error: 'The final reply could not be graded.' })
  })

  it('stops at the round limit and fails what nobody graded', async () => {
    const h = harness(
      [{ tools: [{ name: 'rea__xrefs' }] }, { tools: [{ name: 'rea__xrefs' }] }, { tools: [{ name: 'rea__xrefs' }] }],
      { settings: settings({ re: { maxToolRounds: 2, toolBudgetTokens: 16000, kitDir: 'C:\\kit', autoApproveStatic: true, collect: true } }) }
    )
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('rounds')
    expect(h.requests).toHaveLength(2)
    expect(r.conversation.re).toMatchObject({ outcome: 'failed', autoGraded: true, notes: 'Batch run: no answer within the tool round limit.' })
    expect(itemResult(r.conversation, r.end)).toEqual({ status: 'rounds' })
  })

  it('ends a reply cut off at the token limit with a tool call as cutoff: no tool run, no further request, failed', async () => {
    const h = harness([{ tools: [{ name: 'rea__xrefs' }] }, { tools: [{ name: 'rea__xrefs', args: '{"names":["a","b' }], finish: 'length' }, { content: 'ANSWER: 42' }])
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('cutoff')
    expect(h.requests).toHaveLength(2)
    expect(h.toolCalls).toHaveLength(1)
    const cut = assistants(r.conversation).at(-1)!
    expect(cut.stats?.stopReason).toBe('length')
    expect(cut.toolCalls).toEqual([{ id: 'call_2_0', name: 'rea__xrefs', arguments: '{"names":["a","b', status: 'error', result: 'Not run: the reply was cut off at the token limit.' }])
    expect(r.conversation.re).toMatchObject({ outcome: 'failed', autoGraded: true, notes: 'Batch run: the reply was cut off at the token limit.' })
    // The chat service holds the model for a reply with tool calls; both holds are released by the end.
    expect(h.released).toEqual(h.requests.map((q) => q.requestId))
    const item = itemResult(r.conversation, r.end, { timedOut: r.timedOut })
    expect(item).toEqual({ status: 'cutoff' })
    expect(isScored(item.status)).toBe(true)
  })

  it('still grades a reply cut off at the token limit that has no tool call', async () => {
    const h = harness([{ content: 'thinking...\nANSWER: 42', finish: 'length' }])
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('done')
    expect(itemResult(r.conversation, r.end)).toEqual({ status: 'solved', answer: '42' })
    const none = harness([{ content: 'still thinking', finish: 'length' }])
    const n = await runSession(none.deps, none.spec)
    expect(itemResult(n.conversation, n.end)).toEqual({ status: 'no-answer' })
  })

  it('still ends a failed request as an error, not a cutoff', async () => {
    const h = harness([{ error: 'Failed to parse tool call arguments as JSON' }])
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('error')
    expect(itemResult(r.conversation, r.end).status).toBe('error')
  })

  describe('with a time limit', () => {
    beforeEach(() => vi.useFakeTimers())
    afterEach(() => vi.useRealTimers())

    it('stops a session that is still working at the limit, counted from its first request', async () => {
      const h = harness([{ hang: true }], { minutes: 2 })
      const p = runSession(h.deps, h.spec)
      await vi.advanceTimersByTimeAsync(119_000)
      expect(h.aborted).toEqual([])
      await vi.advanceTimersByTimeAsync(2000)
      const r = await p
      expect(h.aborted).toEqual([h.requests[0].requestId])
      expect(r).toMatchObject({ end: 'stopped', timedOut: true, aborted: 'timeout' })
      expect(r.conversation.re).toMatchObject({ outcome: 'failed', autoGraded: true, notes: 'Batch run: stopped at the 2-minute limit.' })
      expect(itemResult(r.conversation, r.end, { timedOut: r.timedOut })).toEqual({ status: 'timeout' })
    })

    it('cancels a tool call that is still running at the limit', async () => {
      const h = harness([{ tools: [{ name: 'rea__xrefs' }] }], { minutes: 1, hangTools: true })
      const p = runSession(h.deps, h.spec)
      await vi.advanceTimersByTimeAsync(61_000)
      const r = await p
      expect(r.timedOut).toBe(true)
      const call = assistants(r.conversation)[0].toolCalls![0]
      expect(call).toMatchObject({ status: 'denied', result: 'Stopped by the user.' })
    })

    it('lets a final reply that beat the limit be graded', async () => {
      // The grade takes longer than the limit: the answer is in, so it is graded and counts.
      let release!: () => void
      const gate = new Promise<void>((r) => (release = r))
      const h = harness([{ content: 'ANSWER: 42' }], {
        minutes: 1,
        grade: async () => {
          await gate
          return { answer: '42', passed: true, expected: '42' }
        }
      })
      const p = runSession(h.deps, h.spec)
      await vi.advanceTimersByTimeAsync(120_000)
      expect(h.aborted).toEqual([])
      release()
      const r = await p
      expect(r).toMatchObject({ end: 'done', timedOut: false })
      expect(itemResult(r.conversation, r.end, { timedOut: r.timedOut })).toEqual({ status: 'solved', answer: '42' })
    })

    it('has no limit at 0 minutes', async () => {
      const h = harness([{ content: 'ANSWER: 42' }], { minutes: 0 })
      const r = await runSession(h.deps, h.spec)
      expect(r.timedOut).toBe(false)
    })
  })

  it('records a failed request on the reply and ends as an error', async () => {
    const h = harness([{ content: 'partial', error: 'The model fell over.' }])
    const r = await runSession(h.deps, h.spec)
    expect(r.end).toBe('error')
    const [m] = assistants(r.conversation)
    expect(m).toMatchObject({ content: 'partial', error: 'The model fell over.' })
    expect(itemResult(r.conversation, r.end)).toEqual({ status: 'error', error: 'The model fell over.' })
  })

  it('refuses a tool that needs approval, tells the model, and goes on', async () => {
    const h = harness([{ tools: [{ name: 'rea__start_gdb_session' }, { name: 'xrefs' }] }, { content: 'ANSWER: 42' }])
    const r = await runSession(h.deps, h.spec)
    const calls = assistants(r.conversation)[0].toolCalls!
    expect(calls[0]).toMatchObject({ name: 'rea__start_gdb_session', status: 'denied', result: UNATTENDED_DENIAL })
    // A bare name is mapped to the real tool, and renamed on the message.
    expect(calls[1]).toMatchObject({ name: 'rea__xrefs', status: 'done' })
    expect(h.toolCalls).toEqual([{ name: 'rea__xrefs', arguments: '{}' }])
    expect(sessionStats(r.conversation).denied).toBe(1)
    expect(h.requests[1].messages.filter((m) => m.role === 'tool')[0].content).toBe(UNATTENDED_DENIAL)
  })

  it('runs a tool the user allowed, and reports unknown tools and tool errors', async () => {
    const h = harness([{ tools: [{ name: 'rea__start_gdb_session' }, { name: 'rea__nope' }, { name: 'rea__xrefs' }] }, { content: 'ANSWER: 42' }], {
      settings: settings({ allowedTools: ['rea__start_gdb_session'] }),
      results: { rea__xrefs: { text: 'boom', isError: true } }
    })
    const r = await runSession(h.deps, h.spec)
    const calls = assistants(r.conversation)[0].toolCalls!
    expect(calls[0].status).toBe('done')
    expect(calls[1]).toMatchObject({ status: 'error', result: 'Tool "rea__nope" is not available or is switched off.' })
    expect(calls[2]).toMatchObject({ status: 'error', result: 'boom' })
  })

  describe('on-demand tools', () => {
    const dynamic = (budget: number) => settings({ toolMode: 'dynamic', re: { maxToolRounds: 80, toolBudgetTokens: budget, kitDir: 'C:\\kit', autoApproveStatic: true, collect: true } })

    it('at OpenRouter: sends the loaded tools, searches, loads with least-recently-used eviction, and unloads', async () => {
      const total = (names: string[]) =>
        names.reduce((n, q) => n + Math.ceil(JSON.stringify({ name: q, description: `${q.slice(5)} does a thing`, parameters: { type: 'object', properties: {} } }).length / 3.5), 0)
      const all = [...STARTER, 'rea__start_gdb_session']
      // One short of everything: loading the 7th tool pushes out exactly the oldest.
      const h = harness(
        [
          { tools: [{ name: META_SEARCH, args: '{"query":"xrefs"}' }] },
          { tools: [{ name: META_LOAD, args: '{"names":["start_gdb_session","nonexistent"]}' }] },
          { tools: [{ name: META_UNLOAD, args: '{"names":["rea__xrefs"]}' }] },
          { content: 'ANSWER: 42' }
        ],
        { settings: dynamic(total(all) - 1) }
      )
      const r = await runSession(h.deps, { ...h.spec, modelId: 'openrouter/vendor/model' })
      expect(h.requests[0].tools).toEqual({ mode: 'dynamic', active: STARTER, budget: total(all) - 1, practice: true })
      const results = assistants(r.conversation).map((m) => m.toolCalls?.[0]?.result)
      expect(results[0]).toBe('- xrefs (rea) [loaded]: xrefs does a thing')
      expect(results[1]).toBe(
        'Loaded: rea__start_gdb_session. You can call them in your next step.\n' +
          'Unloaded to stay within the tool budget (least recently used): rea__open_binary.\n' +
          'Unknown tools: nonexistent.'
      )
      expect(results[2]).toBe('Unloaded: rea__xrefs.')
      expect(h.requests[2].tools).toEqual({
        mode: 'dynamic',
        active: STARTER.filter((n) => n !== 'rea__open_binary').concat('rea__start_gdb_session'),
        budget: total(all) - 1,
        practice: true
      })
      expect(r.conversation.activeTools).toEqual(['rea__binary_overview', 'rea__search_strings', 'rea__search_procedures', 'rea__procedure_pseudo_code', 'rea__start_gdb_session'])
      // The loader tools are not sent to the MCP servers.
      expect(h.toolCalls).toEqual([])
    })

    it('on a llama-server model: a load describes the new tool in its result, unloads nothing, and the next request starts the same', async () => {
      const h = harness(
        [
          { tools: [{ name: META_LOAD, args: '{"names":["start_gdb_session","rea__xrefs","nonexistent"]}' }] },
          { tools: [{ name: META_LOAD, args: '{"names":["start_gdb_session"]}' }] },
          { tools: [{ name: 'rea__start_gdb_session' }] },
          { content: 'ANSWER: 42' }
        ],
        // A budget that fits almost nothing: the old rule would unload most of the list at the start.
        { settings: dynamic(10) }
      )
      const r = await runSession(h.deps, h.spec)
      const results = assistants(r.conversation).map((m) => m.toolCalls?.[0]?.result)
      const def = JSON.stringify(toolDefinition(tool('start_gdb_session')))
      expect(results[0]).toBe(
        [
          'Loaded: rea__start_gdb_session. Call them directly by name from now on, like the tools listed at the start; do not load them again.',
          '<tools>',
          def,
          '</tools>',
          'Already loaded: rea__xrefs.',
          'Unknown tools: nonexistent.'
        ].join('\n')
      )
      expect(results[1]).toBe('rea__start_gdb_session is already loaded. Call it directly by name.')
      // Nothing was unloaded, and calling the described tool unloaded nothing either; it is the most recent.
      expect(r.conversation.activeTools).toEqual([...STARTER.filter((n) => n !== 'rea__xrefs'), 'rea__xrefs', 'rea__start_gdb_session'].filter((n, i, a) => a.indexOf(n) === i))
      expect(new Set(r.conversation.activeTools)).toEqual(new Set([...STARTER, 'rea__start_gdb_session']))
      expect(h.requests[1].tools?.active).toContain('rea__start_gdb_session')
      // Each request begins with the one before it, so the server can keep what it has read.
      for (let i = 1; i < h.requests.length; i++) {
        expect(h.requests[i].messages.slice(0, h.requests[i - 1].messages.length)).toEqual(h.requests[i - 1].messages)
      }
      const sent = h.requests[1].messages.find((m) => m.role === 'tool')
      expect(String(sent?.content)).toContain(def)
    })

    it('keeps a tool loaded that the model calls', async () => {
      const h = harness([{ tools: [{ name: 'rea__start_gdb_session' }] }, { content: 'ANSWER: 42' }], { settings: dynamic(100000) })
      const r = await runSession(h.deps, h.spec)
      // Denied (it asks), but calling it marks it loaded and most recent first.
      expect(r.conversation.activeTools?.at(-1)).toBe('rea__start_gdb_session')
    })

    it('reports bad loader arguments', async () => {
      const h = harness([{ tools: [{ name: META_LOAD, args: 'not json' }, { name: META_LOAD, args: '{"names":[]}' }] }, { content: 'ANSWER: 42' }], { settings: dynamic(100000) })
      const r = await runSession(h.deps, h.spec)
      const [a, b] = assistants(r.conversation)[0].toolCalls!
      expect(a).toMatchObject({ status: 'error', result: 'The arguments were not valid JSON: not json' })
      expect(b.status).toBe('error')
      expect(b.result).toMatch(/^No tool names arrived/)
    })
  })

  it('shortens old tool results as the settings say, keeping the newest whole', async () => {
    const big = (c: string): ToolResult => ({ text: c.repeat(2000), isError: false })
    const h = harness([{ tools: [{ name: 'rea__xrefs' }] }, { tools: [{ name: 'rea__search_strings' }] }, { content: 'ANSWER: 42' }], {
      settings: settings({ compactToolResults: true, keepFullToolResults: 1 }),
      results: { rea__xrefs: big('x'), rea__search_strings: big('y') },
      // Small enough that one old result is a fair share of it.
      contextLength: 2048
    })
    const r = await runSession(h.deps, h.spec)
    const toolMsgs = h.requests[2].messages.filter((m) => m.role === 'tool')
    expect(toolMsgs).toHaveLength(2)
    expect(String(toolMsgs[0].content)).toContain('older tool result omitted to save context')
    expect(String(toolMsgs[0].content).length).toBeLessThan(1000)
    expect(toolMsgs[1].content).toBe('y'.repeat(2000))
    // The chat itself keeps the whole result.
    expect(assistants(r.conversation)[0].toolCalls![0].result).toHaveLength(2000)
  })

  describe('a fatal error of a cloud model', () => {
    const SENTENCE = 'The daily spending limit is used up.'

    it('ends the session at once, with the sentence in the chat and on the result, and never sends the round again', async () => {
      // Whatever else is set: a transport flag, an instance that would come back.
      const h = harness([{ content: 'half', error: SENTENCE, fatal: true, transport: true }, { content: 'ANSWER: 42' }], { state: () => 'ready' })
      const r = await runSession(h.deps, { ...h.spec, modelId: 'openrouter/vendor/model', remote: true })
      expect(r).toMatchObject({ end: 'error', lost: false, fatal: SENTENCE })
      expect(h.requests).toHaveLength(1)
      expect(h.clock.t).toBe(1_000_000)
      expect(assistants(r.conversation)).toHaveLength(1)
      expect(assistants(r.conversation)[0].error).toBe(SENTENCE)
      expect(itemResult(r.conversation, r.end)).toEqual({ status: 'error', error: SENTENCE })
      expect(h.saves.at(-1)!.conv.messages.at(-1)!.error).toBe(SENTENCE)
    })

    it('is not waited on after a tool round either', async () => {
      const h = harness([{ tools: [{ name: 'rea__xrefs' }] }, { error: SENTENCE, fatal: true }, { content: 'ANSWER: 42' }])
      const r = await runSession(h.deps, { ...h.spec, modelId: 'openrouter/vendor/model' })
      expect(r).toMatchObject({ end: 'error', fatal: SENTENCE })
      expect(h.requests).toHaveLength(2)
    })

    it('is carried by a fatal error of a model on this PC too, and nothing is retried', async () => {
      const h = harness([{ error: SENTENCE, fatal: true, transport: true }, { content: 'ANSWER: 42' }], { state: () => 'reconnecting' })
      const r = await runSession(h.deps, h.spec)
      expect(r).toMatchObject({ end: 'error', lost: false, fatal: SENTENCE })
      expect(h.requests).toHaveLength(1)
    })

    it('never treats an error of a cloud model as a lost connection, fatal or not', async () => {
      const h = harness([{ error: 'The provider answered 500.', transport: true }, { content: 'ANSWER: 42' }], { state: () => 'reconnecting' })
      const r = await runSession(h.deps, { ...h.spec, modelId: 'openrouter/vendor/model' })
      expect(r).toMatchObject({ end: 'error', lost: false })
      expect(r.fatal).toBeUndefined()
      expect(h.requests).toHaveLength(1)
      expect(h.clock.t).toBe(1_000_000)
    })

    it('leaves an ordinary (not fatal) error of a session without a result field', async () => {
      const h = harness([{ error: 'bad request' }])
      const r = await runSession(h.deps, h.spec)
      expect(r.end).toBe('error')
      expect(r).not.toHaveProperty('fatal')
    })
  })

  describe('when the instance cannot be reached', () => {
    it('drops the partial reply, waits while it reconnects, and sends the round again', async () => {
      const seen: InstanceState[] = ['reconnecting', 'reconnecting', 'ready']
      const h = harness([{ content: 'half a reply', error: 'fetch failed', transport: true }, { content: 'ANSWER: 42' }], { state: () => seen.shift() ?? 'ready' })
      const r = await runSession(h.deps, h.spec)
      expect(r).toMatchObject({ end: 'done', lost: false })
      expect(h.requests).toHaveLength(2)
      // The same history, and no trace of the dropped reply.
      expect(h.requests[1].messages).toEqual(h.requests[0].messages)
      expect(assistants(r.conversation)).toHaveLength(1)
      expect(assistants(r.conversation)[0].content).toBe('ANSWER: 42')
      expect(h.requests.every((q) => q.instanceId === 'inst-7')).toBe(true)
    })

    it('gives up after 3 minutes and reports the session lost', async () => {
      const h = harness([{ error: 'fetch failed', transport: true }], { state: () => 'reconnecting' })
      const r = await runSession(h.deps, h.spec)
      expect(r).toMatchObject({ lost: true, end: 'error' })
      expect(h.clock.t - 1_000_000).toBeGreaterThanOrEqual(TRANSPORT_RETRY_MS)
      expect(h.requests).toHaveLength(1)
      expect(assistants(r.conversation)).toHaveLength(0)
    })

    it('is lost at once when the instance is gone', async () => {
      const h = harness([{ error: 'fetch failed', transport: true }], { state: () => 'gone' })
      const r = await runSession(h.deps, h.spec)
      expect(r.lost).toBe(true)
      expect(h.clock.t).toBe(1_000_000)
    })

    it('does not count the wait against the time limit', async () => {
      vi.useFakeTimers()
      try {
        let waited = 0
        // Reconnecting for 90 s: longer than the 1-minute limit.
        const h = harness([{ error: 'fetch failed', transport: true }, { content: 'ANSWER: 42' }], { minutes: 1, state: () => (waited >= 90_000 ? 'ready' : 'reconnecting') })
        h.deps.sleep = async (ms) => {
          await vi.advanceTimersByTimeAsync(ms)
          waited += ms
        }
        const r = await runSession(h.deps, h.spec)
        expect(r).toMatchObject({ end: 'done', timedOut: false, lost: false })
      } finally {
        vi.useRealTimers()
      }
    })
  })

  describe('stopping', () => {
    it('"skip" ends a reply being written, keeps what it had, and reports it stopped', async () => {
      const h = harness([{ hang: true }])
      const p = runSession(h.deps, h.spec)
      await Promise.resolve()
      h.ctrl.abort('skip')
      const r = await p
      expect(r).toMatchObject({ end: 'stopped', aborted: 'skip', timedOut: false })
      expect(itemResult(r.conversation, r.end)).toEqual({ status: 'stopped' })
      // A skipped task is not failed by the batch notes.
      expect(r.conversation.re?.outcome).toBe('unrated')
    })

    it('"stopNow" cancels the running tool call and marks the rest of the round stopped', async () => {
      const h = harness([{ tools: [{ name: 'rea__xrefs' }, { name: 'rea__binary_overview' }] }], { hangTools: true })
      const p = runSession(h.deps, h.spec)
      await new Promise((r) => setTimeout(r, 5))
      h.ctrl.abort('stopNow')
      const r = await p
      expect(r).toMatchObject({ end: 'stopped', aborted: 'stopNow' })
      const calls = assistants(r.conversation)[0].toolCalls!
      expect(calls.map((c) => c.status)).toEqual(['denied', 'denied'])
      expect(calls.map((c) => c.result)).toEqual(['Stopped by the user.', 'Stopped by the user.'])
      expect(h.toolCalls).toHaveLength(1)
    })

    it('does not start when it is already aborted', async () => {
      const h = harness([{ content: 'ANSWER: 42' }])
      h.ctrl.abort('stopNow')
      const r = await runSession(h.deps, h.spec)
      expect(r).toMatchObject({ end: 'stopped', aborted: 'stopNow' })
      expect(h.requests).toHaveLength(0)
    })
  })

  describe('live updates', () => {
    it('sends nothing when nobody watches', async () => {
      const h = harness([{ content: 'ANSWER: 42' }], { watched: false })
      await runSession(h.deps, h.spec)
      expect(h.live).toHaveLength(0)
    })

    it('sends the chat when it is watched, the streamed text included, at most 4 times a second', async () => {
      const h = harness([{ content: 'ANSWER: 42' }], { watched: true })
      // Many deltas in no time at all: still only a few updates.
      const start = h.deps.chat.start
      h.deps.chat.start = async (req, onEvent) => {
        queueMicrotask(() => {
          for (let i = 0; i < 200; i++) onEvent({ type: 'delta', requestId: req.requestId, content: 'x' })
        })
        return start(req, onEvent)
      }
      await runSession(h.deps, h.spec)
      expect(h.live.length).toBeGreaterThan(0)
      expect(h.live.length).toBeLessThan(10)
      expect(assistants(h.live.at(-1)!)[0].content).toContain('ANSWER: 42')
    })
  })
})

describe("the model's own Reverse engineering settings", () => {
  const own: ModelModeDefaults = { re: { load: null, sampling: { ...DEFAULT_SAMPLING, temperature: 0.2, topK: 5, jsonSchema: 'x' }, systemPrompt: ' Prefer short answers. ' } }

  it("uses the model's sampling and adds its prompt text after the built-in prompt", async () => {
    const h = harness([{ content: 'ANSWER: 42' }])
    const asked: string[] = []
    h.deps.modeDefaults = (id) => (asked.push(id), own)
    const r = await runSession(h.deps, h.spec)
    expect(asked).toEqual(['m/model.gguf'])
    expect(r.conversation.systemPrompt).toBe(`${RE_SYSTEM_PROMPT}\n\nPrefer short answers.`)
    expect(r.conversation.sampling).toMatchObject({ temperature: 0.2, topK: 5, jsonSchema: '' })
    expect(h.requests[0].sampling).toMatchObject({ temperature: 0.2, topK: 5 })
    expect(String(h.requests[0].messages[0].content)).toContain('Prefer short answers.')
  })

  it('keeps the practice sampling and prompt without own settings', async () => {
    for (const modeDefaults of [undefined, () => undefined, () => ({})] as SessionDeps['modeDefaults'][]) {
      const h = harness([{ content: 'ANSWER: 42' }])
      h.deps.modeDefaults = modeDefaults
      const r = await runSession(h.deps, h.spec)
      expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
      expect(r.conversation.sampling).toEqual(reSampling(DEFAULT_SAMPLING))
    }
  })

  it("other modes' settings of the model do not count", async () => {
    const h = harness([{ content: 'ANSWER: 42' }])
    h.deps.modeDefaults = () => ({ chat: { load: null, sampling: { ...DEFAULT_SAMPLING, topK: 1 }, systemPrompt: 'chatty' } })
    const r = await runSession(h.deps, h.spec)
    expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
    expect(r.conversation.sampling).toEqual(reSampling(DEFAULT_SAMPLING))
  })
})

describe('skills in a practice session', () => {
  const SKILLS = 'Skills\nYou have skills.\n- alpha: First skill\n- beta: Second skill\n\nHow to use them: call rulz__load_skill.'
  const rulz = { name: 'rulz', transport: 'builtin' as const, state: 'connected' as const, log: [], tools: ['load_skill', 'list_directory'].map((n) => ({ qualifiedName: `rulz__${n}`, server: 'rulz', name: n, description: n, inputSchema: { type: 'object', properties: {} } })) }
  const withRulz = (h: Harness): void => void (h.deps.servers = () => [...SERVERS, rulz])

  it('adds the skills section and the tool to a session whose run has skills on', async () => {
    const h = harness([{ tools: [{ name: 'rulz__load_skill', args: '{"name":"alpha"}' }] }, { content: 'ANSWER: 42' }])
    withRulz(h)
    h.deps.skillsSection = async () => SKILLS
    const r = await runSession(h.deps, { ...h.spec, skills: true })
    expect(r.conversation.systemPrompt).toBe(`${RE_SYSTEM_PROMPT}\n\n${SKILLS}`)
    expect(String(h.requests[0].messages[0].content)).toContain('- beta: Second skill')
    expect(r.conversation.re?.skills).toBe(true)
    expect(r.conversation.activeTools).toContain('rulz__load_skill')
    expect(h.requests[0].tools).toMatchObject({ skills: true, practice: true })
    // The call runs without asking (confirmToolCalls is on) and is part of the recorded chat like other calls.
    expect(h.toolCalls).toEqual([{ name: 'rulz__load_skill', arguments: '{"name":"alpha"}' }])
    const call = r.conversation.messages.flatMap((m) => m.toolCalls ?? [])[0]
    expect(call).toMatchObject({ name: 'rulz__load_skill', status: 'done', result: 'result of rulz__load_skill' })
    expect(r.conversation.re?.outcome).toBe('solved')
  })

  it('lets a model on a rented instance or at OpenRouter load a skill (it reads only local skill text)', async () => {
    for (const spec of [{ remote: true }, { modelId: 'vast/m' }, { modelId: 'openrouter/vendor/model' }]) {
      const h = harness([{ tools: [{ name: 'rulz__load_skill', args: '{"name":"alpha"}' }, { name: 'rulz__list_directory', args: '{"path":"C:\\\\Users"}' }] }, { content: 'ANSWER: 42' }])
      withRulz(h)
      h.deps.skillsSection = async () => SKILLS
      const r = await runSession(h.deps, { ...h.spec, ...spec, skills: true })
      const calls = r.conversation.messages.flatMap((m) => m.toolCalls ?? [])
      expect(calls.map((c) => c.status), JSON.stringify(spec)).toEqual(['done', 'denied'])
      expect(h.toolCalls.map((c) => c.name)).toEqual(['rulz__load_skill'])
    }
  })

  it('adds nothing and offers no tool when the run has skills off, or says nothing about them', async () => {
    for (const skills of [undefined, false]) {
      const h = harness([{ tools: [{ name: 'rulz__load_skill', args: '{"name":"alpha"}' }] }, { content: 'ANSWER: 42' }])
      withRulz(h)
      let asked = 0
      h.deps.skillsSection = async () => (asked++, SKILLS)
      const r = await runSession(h.deps, { ...h.spec, ...(skills === undefined ? {} : { skills }) })
      expect(asked).toBe(0)
      expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
      expect(r.conversation.re?.skills).toBeUndefined()
      expect(r.conversation.activeTools).not.toContain('rulz__load_skill')
      expect(h.requests[0].tools).not.toHaveProperty('skills')
      // A model that calls it anyway is told it is not there; nothing runs.
      expect(h.toolCalls).toEqual([])
      expect(r.conversation.messages.flatMap((m) => m.toolCalls ?? [])[0]).toMatchObject({ status: 'error', result: expect.stringContaining('not available') })
    }
  })

  it('starts without skills when none are found or reading them fails', async () => {
    for (const section of ['', 'throws']) {
      const h = harness([{ content: 'ANSWER: 42' }])
      withRulz(h)
      const warned: string[] = []
      h.deps.warn = (m) => void warned.push(m)
      h.deps.skillsSection = async () => {
        if (section) throw new Error('disk gone')
        return ''
      }
      const r = await runSession(h.deps, { ...h.spec, skills: true })
      expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
      expect(r.conversation.re?.skills).toBeUndefined()
      expect(h.requests[0].tools).not.toHaveProperty('skills')
      expect(warned.length).toBe(section ? 1 : 0)
      expect(r.conversation.re?.outcome).toBe('solved')
    }
  })
})

describe('function triage in a practice session', () => {
  const rulz = { name: 'rulz', transport: 'builtin' as const, state: 'connected' as const, log: [], tools: ['rank_functions', 'list_directory'].map((n) => ({ qualifiedName: `rulz__${n}`, server: 'rulz', name: n, description: n, inputSchema: { type: 'object', properties: {} } })) }
  const withRulz = (h: Harness): void => void (h.deps.servers = () => [...SERVERS, rulz])

  it('adds the line and the tool to a session whose run has triage on, and runs the tool unasked', async () => {
    const h = harness([{ tools: [{ name: 'rulz__rank_functions', args: '{"goal":"serial check"}' }] }, { content: 'ANSWER: 42' }])
    withRulz(h)
    const r = await runSession(h.deps, { ...h.spec, triage: true })
    expect(r.conversation.systemPrompt).toBe(`${RE_SYSTEM_PROMPT}\n\n${TRIAGE_PROMPT}`)
    expect(r.conversation.re?.triage).toBe(true)
    expect(r.conversation.activeTools).toContain('rulz__rank_functions')
    expect(h.requests[0].tools).toMatchObject({ triage: true, practice: true })
    expect(h.toolCalls).toEqual([{ name: 'rulz__rank_functions', arguments: '{"goal":"serial check"}' }])
  })

  it('lets a model on a rented instance rank functions too (the lane\'s REA is its own)', async () => {
    const h = harness([{ tools: [{ name: 'rulz__rank_functions', args: '{"goal":"C:\\\\Windows key check"}' }] }, { content: 'ANSWER: 42' }])
    withRulz(h)
    const r = await runSession(h.deps, { ...h.spec, remote: true, triage: true })
    expect(r.conversation.messages.flatMap((m) => m.toolCalls ?? []).map((c) => c.status)).toEqual(['done'])
  })

  it('adds nothing when the tool is switched off on the MCP page', async () => {
    const h = harness([{ content: 'ANSWER: 42' }])
    withRulz(h)
    const base = h.deps.settings
    h.deps.settings = () => ({ ...base(), disabledTools: ['rulz__rank_functions'] })
    const r = await runSession(h.deps, { ...h.spec, triage: true })
    expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
    expect(r.conversation.re?.triage).toBeUndefined()
  })

  it('adds nothing and offers no tool when the run has triage off, or says nothing about it', async () => {
    for (const triage of [undefined, false]) {
      const h = harness([{ tools: [{ name: 'rulz__rank_functions', args: '{"goal":"x"}' }] }, { content: 'ANSWER: 42' }])
      withRulz(h)
      const r = await runSession(h.deps, { ...h.spec, ...(triage === undefined ? {} : { triage }) })
      expect(r.conversation.systemPrompt).toBe(RE_SYSTEM_PROMPT)
      expect(r.conversation.re?.triage).toBeUndefined()
      expect(r.conversation.activeTools).not.toContain('rulz__rank_functions')
      expect(h.requests[0].tools).not.toHaveProperty('triage')
      expect(h.toolCalls).toEqual([])
    }
  })
})
