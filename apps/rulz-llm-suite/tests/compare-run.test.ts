// Side-by-side chat compare (feature 3), one turn: both candidates answer inside ONE hold of the model gate. Fake replies,
// the real ModelGate (src/main/modelGate.ts) behind the take, and a clock-free scheduler.
import { describe, expect, it } from 'vitest'
import { ModelGate } from '../src/main/modelGate'
import { GateIpc, WINDOW_HOLDER_PREFIXES } from '../src/main/gateIpc'
import { DEFAULT_SAMPLING } from '../src/shared/defaults'
import { emptyReply, type CompareCandidate, type CompareReply, type CompareSlot } from '../src/shared/compare'
import {
  runCompareTurn,
  runsInParallel,
  type CompareReplyHandle,
  type CompareReplyInput,
  type CompareReplyResult,
  type CompareRunDeps
} from '../src/renderer/src/lib/compareRunner'

const cand = (id: string, patch: Partial<CompareCandidate> = {}): CompareCandidate => ({ label: `Label ${id}`, modelId: `${id}.gguf`, modelName: id, sampling: { ...DEFAULT_SAMPLING }, systemPrompt: '', adapters: [], ...patch })
const msgs = { a: [{ role: 'user' as const, content: 'hi' }], b: [{ role: 'user' as const, content: 'hi' }] }

interface Rig {
  deps: CompareRunDeps
  gate: ModelGate
  takes: string[]
  releases: number
  /** Events in order: 'take', 'prepare:a', 'start:a', 'end:a', 'release'... */
  log: string[]
  replies: Record<CompareSlot, CompareReply>
  notes: Record<string, string | null>
  requests: CompareReplyInput[]
  /** Heldby seen at the start of every reply. */
  heldAtStart: (string | null)[]
}

interface Opts {
  /** Instance each candidate is ready on at the start (by model id); anything else is loaded by prepare. */
  ready?: Record<string, string>
  /** What a candidate's reply does: finishes on its own, or when `release(slot)` is called. */
  reply?: (input: CompareReplyInput, rig: Rig) => CompareReplyHandle
  prepare?: (c: CompareCandidate, signal: AbortSignal) => Promise<{ adapters: null; instanceId: string } | { failed: string } | null>
}

const ok = (text: string, extra: Partial<CompareReplyResult> = {}): CompareReplyResult => ({ text, reasoning: '', error: null, stopped: false, finish: 'stop', stats: { tokensPerSecond: 30, predictedTokens: 12 }, ...extra })
const instant = (res: CompareReplyResult): CompareReplyHandle => ({ done: Promise.resolve(res), abort: () => undefined })

function rig(opts: Opts = {}): Rig {
  const gate = new ModelGate()
  const r: Rig = {
    gate, takes: [], releases: 0, log: [], notes: {}, requests: [], heldAtStart: [],
    replies: { a: emptyReply(), b: emptyReply() },
    deps: undefined as unknown as CompareRunDeps
  }
  r.deps = {
    acquire: async () => {
      const got = gate.take('compare:test')
      if (typeof got === 'string') throw new Error(got)
      r.takes.push('compare:test')
      r.log.push('take')
      return { token: 'tok', release: () => { r.releases++; r.log.push('release'); got() } }
    },
    readyInstanceId: (c) => opts.ready?.[c.modelId],
    prepare: async (c, token, signal) => {
      expect(token).toBe('tok')
      r.log.push(`prepare:${c.modelName}`)
      return opts.prepare ? opts.prepare(c, signal) : { adapters: null, instanceId: opts.ready?.[c.modelId] ?? `inst-${c.modelId}` }
    },
    startReply: (input) => {
      r.requests.push(input)
      r.heldAtStart.push(gate.heldBy())
      r.log.push(`start:${input.slot}`)
      const h = opts.reply ? opts.reply(input, r) : instant(ok(`reply ${input.slot}`))
      void h.done.then(() => r.log.push(`end:${input.slot}`), () => r.log.push(`end:${input.slot}`))
      return h
    },
    patch: (slot, p) => { r.replies[slot] = { ...r.replies[slot], ...p } },
    note: (slot, text) => { r.notes[slot] = text },
    now: () => 1000
  }
  return r
}

const nextTick = (): Promise<void> => new Promise((res) => setTimeout(res, 0))

describe('one compare turn under the model gate', () => {
  it('takes the gate once, runs A then B inside it, and releases it once', async () => {
    const r = rig()
    const ctrl = new AbortController()
    const res = await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    expect(res.mode).toBe('sequential')
    expect(r.takes).toEqual(['compare:test'])
    expect(r.releases).toBe(1)
    expect(r.log).toEqual(['take', 'prepare:a', 'start:a', 'end:a', 'prepare:b', 'start:b', 'end:b', 'release'])
    expect(r.heldAtStart).toEqual(['compare:test', 'compare:test'])
    expect(r.gate.heldBy()).toBeNull()
    expect(r.replies.a).toMatchObject({ status: 'done', text: 'reply a', finish: 'stop', tokensPerSecond: 30, tokens: 12 })
    expect(r.replies.b.status).toBe('done')
    // Each side was asked with its own messages, sampling and adapters.
    expect(r.requests.map((q) => q.slot)).toEqual(['a', 'b'])
    expect(r.requests.every((q) => q.token === 'tok')).toBe(true)
  })

  it('keeps everything else out while it runs: another job is refused with a sentence that names the compare', async () => {
    let refused: string | { release: () => void } | undefined
    const r = rig({ reply: (input, rg) => { if (input.slot === 'a') refused = rg.gate.take('chat:other') as string; return instant(ok('x')) } })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(refused).toBe('LLM Suite is already writing a side-by-side compare on the computer.')
    expect(typeof r.gate.take('chat:later')).toBe('function')
  })

  it('does nothing when the gate is taken: the refusal sentence comes back and no reply is touched', async () => {
    const r = rig()
    const other = r.gate.take('adventure:1') as () => void
    const res = await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(res.refused).toBe('LLM Suite is already writing an adventure on the computer.')
    expect(r.requests).toEqual([])
    expect(r.replies.a.status).toBe('pending')
    expect(r.releases).toBe(0)
    expect(r.gate.heldBy()).toBe('adventure:1')
    other()
  })

  it('releases the gate when a request throws, and A failing does not take B away', async () => {
    const r = rig({
      reply: (input) => (input.slot === 'a' ? { done: Promise.reject(new Error('server fell over')), abort: () => undefined } : instant(ok('B is fine')))
    })
    const res = await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(res.refused).toBeUndefined()
    expect(r.replies.a).toMatchObject({ status: 'failed', error: 'server fell over' })
    expect(r.replies.b).toMatchObject({ status: 'done', text: 'B is fine' })
    expect(r.releases).toBe(1)
    expect(r.gate.heldBy()).toBeNull()
  })

  it('keeps B\'s reply when A ends with an error event, and keeps A\'s partial text', async () => {
    const r = rig({ reply: (input) => instant(input.slot === 'a' ? ok('half an answ', { error: 'out of memory', finish: null }) : ok('whole answer')) })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(r.replies.a).toMatchObject({ status: 'failed', text: 'half an answ', error: 'out of memory' })
    expect(r.replies.b).toMatchObject({ status: 'done', text: 'whole answer' })
  })

  it('fails only the side whose model cannot load, and still runs the other', async () => {
    const r = rig({ prepare: async (c) => (c.modelName === 'a' ? null : { adapters: null, instanceId: 'i' }) })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(r.replies.a).toMatchObject({ status: 'failed', error: 'Could not load a for Label a.' })
    expect(r.replies.b.status).toBe('done')
    expect(r.requests.map((q) => q.slot)).toEqual(['b'])
    expect(r.releases).toBe(1)
  })

  it('survives a prepare that throws', async () => {
    const r = rig({ prepare: async (c) => { if (c.modelName === 'b') throw new Error('disk gone'); return { adapters: null, instanceId: 'i' } } })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(r.replies.a.status).toBe('done')
    expect(r.replies.b).toMatchObject({ status: 'failed', error: 'disk gone' })
    expect(r.releases).toBe(1)
  })

  it('stop: aborts the reply in progress, leaves the other side untouched, and releases the gate once', async () => {
    const aborted: string[] = []
    let finishA: (r: CompareReplyResult) => void = () => undefined
    const r = rig({
      reply: (input) => {
        if (input.slot !== 'a') throw new Error('B must not start after a stop')
        return { done: new Promise<CompareReplyResult>((res) => (finishA = res)), abort: () => { aborted.push('a'); finishA(ok('partial', { stopped: true, finish: null })) } }
      }
    })
    const ctrl = new AbortController()
    const run = runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    await nextTick()
    expect(r.gate.heldBy()).toBe('compare:test')
    ctrl.abort()
    await run
    expect(aborted).toEqual(['a'])
    expect(r.replies.a).toMatchObject({ status: 'stopped', text: 'partial' })
    expect(r.replies.b.status).toBe('stopped')
    expect(r.replies.b.text).toBe('')
    expect(r.releases).toBe(1)
    expect(r.gate.heldBy()).toBeNull()
  })

  it('stopped before anything started: nothing is sent and the gate is still given back', async () => {
    const r = rig()
    const ctrl = new AbortController()
    ctrl.abort()
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    expect(r.requests).toEqual([])
    expect(r.replies.a.status).toBe('stopped')
    expect(r.releases).toBe(1)
  })

  it('the window may take a compare: holder, and gate:take for anything else stays refused', () => {
    expect(WINDOW_HOLDER_PREFIXES).toContain('compare:')
    const ipc = new GateIpc({ gate: new ModelGate(), broadcast: () => undefined })
    expect(ipc.take(1, 'compare:abc')).toHaveProperty('token')
    expect(ipc.status().reason).toBe('LLM Suite is already writing a side-by-side compare on the computer.')
  })
})

describe('parallel or one after the other', () => {
  it('two models loaded on two instances answer at the same time', async () => {
    const finish: Partial<Record<CompareSlot, (r: CompareReplyResult) => void>> = {}
    const r = rig({
      ready: { 'a.gguf': 'inst-gpu0', 'b.gguf': 'inst-gpu1' },
      reply: (input) => ({ done: new Promise<CompareReplyResult>((res) => (finish[input.slot] = res)), abort: () => undefined })
    })
    const run = runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    await nextTick()
    // Both requests are out before either has answered.
    expect(r.requests.map((q) => [q.slot, q.instanceId])).toEqual([['a', 'inst-gpu0'], ['b', 'inst-gpu1']])
    finish.b?.(ok('b first'))
    finish.a?.(ok('then a'))
    const res = await run
    expect(res.mode).toBe('parallel')
    expect(r.replies.a.text).toBe('then a')
    expect(r.replies.b.text).toBe('b first')
    expect(r.takes).toHaveLength(1)
    expect(r.releases).toBe(1)
    expect(r.notes.b ?? null).toBeNull()
  })

  it('when B is not loaded it answers after A, with a note that it waits for its load', async () => {
    const r = rig({ ready: { 'a.gguf': 'inst-1' } })
    const notes: (string | null)[] = []
    const note = r.deps.note
    r.deps.note = (slot, text) => { if (slot === 'b') notes.push(text); note(slot, text) }
    const res = await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(res.mode).toBe('sequential')
    expect(notes[0]).toBe('This side waits for its model to load after the first side has answered.')
    expect(notes.at(-1)).toBeNull()
    // A's request is out and answered before B's model is prepared.
    expect(r.log.indexOf('end:a')).toBeLessThan(r.log.indexOf('prepare:b'))
  })

  it('one model with different sampling is one instance: one after the other, no second load, B told it follows A', async () => {
    const r = rig({ ready: { 'm.gguf': 'inst-1' } })
    const a = cand('x', { modelId: 'm.gguf', sampling: { ...DEFAULT_SAMPLING, temperature: 0.1 } })
    const b = cand('y', { modelId: 'm.gguf', sampling: { ...DEFAULT_SAMPLING, temperature: 1.4 } })
    const notes: (string | null)[] = []
    const note = r.deps.note
    r.deps.note = (slot, text) => { if (slot === 'b') notes.push(text); note(slot, text) }
    const res = await runCompareTurn(r.deps, { a, b, messages: msgs, signal: new AbortController().signal })
    expect(res.mode).toBe('sequential')
    expect(notes[0]).toBe('This side starts after the first side has answered (the same model server).')
    expect(r.requests.map((q) => q.sampling.temperature)).toEqual([0.1, 1.4])
    expect(r.requests.map((q) => q.instanceId)).toEqual(['inst-1', 'inst-1'])
  })

  it('runsInParallel needs two different ready instances', () => {
    expect(runsInParallel('x', 'y')).toBe(true)
    expect(runsInParallel('x', 'x')).toBe(false)
    expect(runsInParallel('x', undefined)).toBe(false)
    expect(runsInParallel(undefined, undefined)).toBe(false)
  })

  it('a stop during a parallel run aborts both replies, and the gate is released once', async () => {
    const aborted: string[] = []
    const r = rig({
      ready: { 'a.gguf': 'i0', 'b.gguf': 'i1' },
      reply: (input) => {
        let fin: (x: CompareReplyResult) => void = () => undefined
        const done = new Promise<CompareReplyResult>((res) => (fin = res))
        return { done, abort: () => { aborted.push(input.slot); fin(ok(`cut ${input.slot}`, { stopped: true, finish: null })) } }
      }
    })
    const ctrl = new AbortController()
    const run = runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    await nextTick()
    ctrl.abort()
    await run
    expect(aborted.sort()).toEqual(['a', 'b'])
    expect(r.replies.a).toMatchObject({ status: 'stopped', text: 'cut a' })
    expect(r.replies.b).toMatchObject({ status: 'stopped', text: 'cut b' })
    expect(r.releases).toBe(1)
  })
})

describe('blind turns and preparation failures', () => {
  it('runs one after the other in COLUMN order: a flipped turn answers candidate b first, and the note names no model or label', async () => {
    const r = rig({ ready: { 'b.gguf': 'inst-1' } })
    const notes: string[] = []
    const note = r.deps.note
    r.deps.note = (slot, text) => { if (text) notes.push(`${slot}:${text}`); note(slot, text) }
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal, order: ['b', 'a'] })
    expect(r.requests.map((q) => q.slot)).toEqual(['b', 'a'])
    expect(notes).toHaveLength(1)
    expect(notes[0].startsWith('a:')).toBe(true)
    for (const n of notes) expect(n).not.toMatch(/Label|gguf|\b[ab]\b\.|A has/)
  })

  it('a side that cannot be prepared fails with its own sentence; the other side still answers', async () => {
    const r = rig({ prepare: async (c) => (c.modelName === 'a' ? { failed: 'Adapter x is gone.' } : { adapters: null, instanceId: 'i' }) })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal })
    expect(r.replies.a).toMatchObject({ status: 'failed', error: 'Adapter x is gone.' })
    expect(r.replies.b).toMatchObject({ status: 'done', text: 'reply b' })
    expect(r.releases).toBe(1)
  })

  it('a stop while a model prepares reaches prepare as an abort signal; the gate is held until prepare settles, then released once', async () => {
    let settle: (v: null) => void = () => undefined
    let seen: AbortSignal | undefined
    const r = rig({ prepare: (_c, signal) => { seen = signal; return new Promise((res) => { settle = res }) } })
    const ctrl = new AbortController()
    const run = runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    await nextTick()
    expect(r.gate.heldBy()).toBe('compare:test')
    ctrl.abort()
    expect(seen?.aborted).toBe(true)
    // The load is not over yet: the gate is still held.
    await nextTick()
    expect(r.releases).toBe(0)
    settle(null)
    await run
    expect(r.releases).toBe(1)
    expect(r.requests).toHaveLength(0)
    expect(r.replies.a.status).toBe('stopped')
    expect(r.replies.b.status).toBe('stopped')
  })

  it('a reply that has not ended after a stop keeps the gate until it does', async () => {
    const finishers: ((x: CompareReplyResult) => void)[] = []
    const r = rig({ ready: { 'a.gguf': 'i1', 'b.gguf': 'i2' }, reply: () => ({ done: new Promise<CompareReplyResult>((res) => finishers.push(res)), abort: () => undefined }) })
    const ctrl = new AbortController()
    const run = runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: ctrl.signal })
    await nextTick()
    ctrl.abort()
    await new Promise((res) => setTimeout(res, 30))
    expect(r.releases).toBe(0)
    expect(r.gate.heldBy()).toBe('compare:test')
    for (const f of finishers) f(ok('cut', { stopped: true, finish: null }))
    await run
    expect(r.releases).toBe(1)
  })
})

describe('a blind turn prepares both sides first', () => {
  it('every load happens before either side starts answering, in column order', async () => {
    const r = rig()
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal, order: ['b', 'a'], prepareFirst: true })
    expect(r.log).toEqual(['take', 'prepare:b', 'prepare:a', 'start:b', 'end:b', 'start:a', 'end:a', 'release'])
  })

  it('a side that failed to prepare still fails alone, and the other answers', async () => {
    const r = rig({ prepare: async (c) => (c.modelName === 'b' ? null : { adapters: null, instanceId: 'i' }) })
    await runCompareTurn(r.deps, { a: cand('a'), b: cand('b'), messages: msgs, signal: new AbortController().signal, prepareFirst: true })
    expect(r.replies.b.status).toBe('failed')
    expect(r.replies.a.status).toBe('done')
    expect(r.log.filter((l) => l.startsWith('prepare'))).toEqual(['prepare:a', 'prepare:b'])
  })
})
