// Judge model (0.76.0): reading verdicts, both orders, where verdicts are kept, the judge's own scoreboards, and the judge
// job with a fake chat, models and gate. No model.
import { describe, expect, it, vi } from 'vitest'
import { cleanSession, compareScores, newSession, type CompareCandidate, type CompareSession } from '../src/shared/compare'
import { DEFAULT_SAMPLING } from '../src/shared/defaults'
import { agreement, cleanJob, cleanVerdict, combineOrders, judgeMessages, parseJudgeAnswer, winnerOf, type JudgeProgress, type JudgeVerdict, type JudgeVerdictEvent } from '../src/shared/judge'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { addPairs, cleanRun, newRun, scores, type BenchCandidate } from '../src/shared/writingBench'
import { JudgeService, type JudgeEnded } from '../src/main/judge/service'
import { compareJudgeItems, wbenchJudgeItems } from '../src/renderer/src/lib/judgeItems'

const verdict = (winner: 'a' | 'b' | 'tie', at = '2026-12-17T10:00:00.000Z'): JudgeVerdict => ({ winner, reason: 'r', model: 'Judge', at })

describe('reading the judge', () => {
  it('reads a JSON verdict, the last one when there are several, after any thinking', () => {
    expect(parseJudgeAnswer('{"reason": "Clearer.", "winner": "2"}')).toEqual({ pick: '2', reason: 'Clearer.' })
    expect(parseJudgeAnswer('<think>{"winner":"1"}</think>Final: {"winner":"tie","reason":"Same."}')).toEqual({ pick: 'tie', reason: 'Same.' })
    expect(parseJudgeAnswer('```json\n{"winner": "Response 1", "reason": "x"}\n```')?.pick).toBe('1')
  })

  it('reads a plain "Winner: 2" line, and gives null when there is no verdict', () => {
    expect(parseJudgeAnswer('Both fine.\nWinner: 2')?.pick).toBe('2')
    expect(parseJudgeAnswer('I cannot decide.')).toBeNull()
    expect(parseJudgeAnswer('{"winner": "maybe"}')).toBeNull()
  })

  it('turns the shown order back into candidates, and two orders into one verdict', () => {
    expect(winnerOf('1', false)).toBe('a')
    expect(winnerOf('1', true)).toBe('b')
    expect(winnerOf('tie', true)).toBe('tie')
    expect(combineOrders({ winner: 'a', reason: 'x' }, { winner: 'a', reason: 'y' })).toEqual({ winner: 'a', reason: 'x', consistent: true })
    const flip = combineOrders({ winner: 'a', reason: 'x' }, { winner: 'b', reason: 'y' })
    expect(flip).toMatchObject({ winner: 'tie', consistent: false })
  })

  it('asks with the criteria, the task and both answers', () => {
    const m = judgeMessages('Write a haiku', 'first one', 'second one', 'Be strict.')
    expect(m[0].role).toBe('system')
    expect(String(m[1].content)).toMatch(/Be strict\.[\s\S]*<task>\nWrite a haiku[\s\S]*<response_1>\nfirst one[\s\S]*<response_2>\nsecond one/)
  })

  it('checks stored verdicts and jobs', () => {
    expect(cleanVerdict(verdict('a'))).toEqual(verdict('a'))
    expect(cleanVerdict({ ...verdict('a'), winner: 'x' })).toBeNull()
    expect(cleanVerdict('nope')).toBeNull()
    expect(() => cleanJob({ source: 'compare', sourceId: 's1', modelId: '', criteria: '', bothOrders: true, items: [] })).toThrow(/judge model/)
    expect(() => cleanJob({ source: 'other', sourceId: 's1', modelId: 'm', criteria: '', bothOrders: true, items: [] })).toThrow()
    expect(cleanJob({ source: 'wbench', sourceId: 'r1', modelId: 'm', criteria: 'x'.repeat(5000), bothOrders: 1 as never, items: [{ key: 'k', task: 't', a: 'a', b: 'b' }] })).toMatchObject({ bothOrders: false, criteria: 'x'.repeat(2000) })
  })

  it('counts agreement over pairs both decided, leaving skips out', () => {
    expect(agreement([
      { vote: 'a', judge: verdict('a') },
      { vote: 'b', judge: verdict('a') },
      { vote: 'skip', judge: verdict('a') },
      { vote: null, judge: verdict('b') },
      { vote: 'tie', judge: verdict('tie') }
    ])).toEqual({ both: 3, agree: 2 })
  })
})

const cand = (label: string, modelId: string): CompareCandidate => ({ label, modelId, modelName: modelId, sampling: DEFAULT_SAMPLING, systemPrompt: '', adapters: [] })
const done = (text: string) => ({ status: 'done' as const, text, reasoning: '', error: null, finish: 'stop' as const, ms: 1, tokens: 1, tokensPerSecond: null })

function session(blind = false): CompareSession {
  const s = newSession({ title: 't', blind, a: cand('A', 'm1'), b: cand('B', 'm2') }, '2026-12-17T09:00:00.000Z', 's1')
  return {
    ...s,
    turns: [
      { id: 't1', prompt: 'p1', createdAt: s.createdAt, a: done('a1'), b: done('b1'), flip: false, vote: 'b', votedAt: '2026-12-17T09:01:00.000Z', judge: verdict('a') },
      { id: 't2', prompt: 'p2', createdAt: s.createdAt, a: done('a2'), b: { ...done(''), status: 'failed' }, flip: false, vote: null, votedAt: null },
      { id: 't3', prompt: 'p3', createdAt: s.createdAt, a: done('a3'), b: done('b3'), flip: true, vote: null, votedAt: null, judge: verdict('b', '2026-12-17T10:05:00.000Z') }
    ]
  }
}

describe('verdicts in a compare session', () => {
  it('are kept through the file check, and a bad one is dropped without losing the session', () => {
    const s = session()
    const raw = JSON.parse(JSON.stringify(s))
    raw.turns[2].judge = { winner: 'nobody' }
    const r = cleanSession(raw)
    expect(r.ok && r.session.turns[0].judge).toEqual(verdict('a'))
    expect(r.ok && 'judge' in r.session.turns[2]).toBe(false)
  })

  it('have their own scoreboard; a blind turn counts once you voted on it', () => {
    const you = compareScores([session()])
    expect(you.find((x) => x.label === 'B')?.wins).toBe(1)
    const judge = compareScores([session()], 'judge')
    expect(judge.find((x) => x.label === 'A')).toMatchObject({ wins: 1, losses: 1 })
    const blind = compareScores([session(true)], 'judge')
    // Only t1 (voted) counts in a blind session.
    expect(blind.find((x) => x.label === 'A')).toMatchObject({ wins: 1, losses: 0 })
  })

  it('go to the judge only for turns with two finished replies, again only when asked', () => {
    expect(compareJudgeItems(session()).map((i) => i.key)).toEqual([])
    expect(compareJudgeItems(session(), true).map((i) => i.key)).toEqual(['t1', 't3'])
    const s = session()
    s.turns[0].judge = null
    expect(compareJudgeItems(s)).toEqual([{ key: 't1', task: 'p1', a: 'a1', b: 'b1' }])
  })
})

describe('verdicts in a writing benchmark run', () => {
  const bc = (id: string): BenchCandidate => ({ id, label: id.toUpperCase(), modelId: id, modelName: id, adapters: [], sampling: DEFAULT_SAMPLING, load: null })
  const run = () => {
    let r = newRun({ label: 'r', prompts: [{ id: 'p', title: 'P', text: 'Write it', builtin: false }], candidates: [bc('x'), bc('y')], seeds: [1], maxTokens: 10 }, '2026-12-17T09:00:00.000Z', 'run1')
    r = { ...r, outputs: r.outputs.map((o) => ({ ...o, status: 'done' as const, text: `by ${o.candidateId}`, finish: 'stop' as const, ms: 1 })) }
    return addPairs(r, () => 0.1)
  }

  it('are kept through the file check, a bad one dropped', () => {
    const r = run()
    const raw = JSON.parse(JSON.stringify({ ...r, pairs: r.pairs.map((p) => ({ ...p, judge: verdict('a') })) }))
    const ok = cleanRun(raw)
    expect(ok.ok && ok.run.pairs[0].judge).toEqual(verdict('a'))
    raw.pairs[0].judge = 5
    const dropped = cleanRun(raw)
    expect(dropped.ok && 'judge' in dropped.run.pairs[0]).toBe(false)
  })

  it('score the shown A side, and the pairs go to the judge with the prompt as the task', () => {
    const r = run()
    const p = r.pairs[0]
    const scored = scores({ ...r, pairs: [{ ...p, judge: verdict('a') }] }, 'judge')
    const winner = r.outputs.find((o) => o.key === p.a)!.candidateId
    expect(scored.find((s) => s.candidateId === winner)?.wins).toBe(1)
    expect(scores(r).every((s) => s.votes === 0)).toBe(true)
    expect(wbenchJudgeItems(r)).toEqual([{ key: p.id, task: 'Write it', a: `by ${winner}`, b: `by ${r.outputs.find((o) => o.key === p.b)!.candidateId}` }])
  })
})

function fakes(opts: { busyFirst?: number; cloud?: boolean } = {}) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  let busy = opts.busyFirst ?? 0
  let takes = 0
  return {
    requests,
    takes: () => takes,
    chat: {
      countText: async () => null,
      countTokens: async () => null,
      start: async (req: ChatRequest) => {
        requests.push(req)
        const h = handlers.get(req.requestId)!
        const user = String(req.messages[1].content)
        const first = user.match(/<response_1>\n([\s\S]*?)\n<\/response_1>/)![1]
        // GOOD wins; a BIASED task always picks the first shown; a MUTE task gets no verdict.
        const answer = user.includes('MUTE') ? 'Hard to say.' : user.includes('BIASED') ? '{"winner":"1","reason":"first"}' : `{"winner":"${first.includes('GOOD') ? '1' : '2'}","reason":"better"}`
        setTimeout(() => {
          h({ type: 'delta', requestId: req.requestId, content: answer })
          h({ type: 'done', requestId: req.requestId, stats: { stopReason: 'eos' } } as StreamEvent)
        }, 1)
      },
      abort: () => undefined,
      subscribe: (id: string, h: (e: StreamEvent) => void) => {
        handlers.set(id, h)
        return () => handlers.delete(id)
      }
    },
    models: {
      list: () => [{ id: 'judge', name: 'Judge model', ...(opts.cloud ? { cloud: { free: false } } : {}) }],
      ready: () => undefined,
      ensure: async (id: string) => ({ modelId: id, instanceId: `inst-${id}`, contextLength: 8192 })
    },
    gate: {
      take: (_h: string) => {
        takes++
        return busy-- > 0 ? 'LLM Suite is already writing a chat reply on the computer.' : () => undefined
      }
    }
  }
}

async function runJob(f: ReturnType<typeof fakes>, bothOrders: boolean, items: { key: string; task: string; a: string; b: string }[]) {
  const verdicts: JudgeVerdictEvent[] = []
  const progress: JudgeProgress[] = []
  let n = 0
  const s = new JudgeService({ chat: f.chat, models: f.models as never, gate: f.gate, onProgress: (p) => progress.push(p), onVerdict: (v) => verdicts.push(v), newId: () => `id${n++}`, sleep: async () => undefined, now: () => Date.parse('2026-12-17T12:00:00Z') })
  s.start({ source: 'compare', sourceId: 's1', modelId: 'judge', criteria: '', bothOrders, items })
  await s.stopAll().catch(() => undefined)
  for (let i = 0; i < 200 && !progress.at(-1)?.ended; i++) await new Promise((r) => setTimeout(r, 5))
  return { verdicts, progress, s }
}

describe('the judge job', () => {
  it('judges each pair in both orders, waits for the gate, and marks a judge that follows position as a tie', async () => {
    const f = fakes({ busyFirst: 2 })
    const verdicts: JudgeVerdictEvent[] = []
    const progress: JudgeProgress[] = []
    let n = 0
    const s = new JudgeService({ chat: f.chat, models: f.models as never, gate: f.gate, onProgress: (p) => progress.push(p), onVerdict: (v) => verdicts.push(v), newId: () => `id${n++}`, sleep: async () => undefined })
    s.start({ source: 'compare', sourceId: 's1', modelId: 'judge', criteria: '', bothOrders: true, items: [
      { key: 't1', task: 'x', a: 'plain', b: 'GOOD' },
      { key: 't2', task: 'BIASED', a: 'one', b: 'two' }
    ] })
    for (let i = 0; i < 400 && !progress.at(-1)?.ended; i++) await new Promise((r) => setTimeout(r, 5))
    expect(progress.at(-1)).toMatchObject({ ended: 'done', done: 2, total: 2 })
    expect(progress.some((p) => p.note?.startsWith('Waiting: '))).toBe(true)
    expect(verdicts.map((v) => [v.key, v.verdict.winner, v.verdict.consistent])).toEqual([['t1', 'b', true], ['t2', 'tie', false]])
    expect(f.requests).toHaveLength(4)
    expect(f.requests[0]).toMatchObject({ resumeKey: 'compare:s1', sampling: { temperature: 0 } })
    expect(verdicts[0].verdict.model).toBe('Judge model')
  })

  it('once per pair without both orders; a pair with no verdict is tried twice and then counted', async () => {
    const f = fakes()
    const progress: JudgeProgress[] = []
    const verdicts: JudgeVerdictEvent[] = []
    const s = new JudgeService({ chat: f.chat, models: f.models as never, gate: f.gate, onProgress: (p) => progress.push(p), onVerdict: (v) => verdicts.push(v), sleep: async () => undefined })
    s.start({ source: 'wbench', sourceId: 'r1', modelId: 'judge', criteria: '', bothOrders: false, items: [
      { key: 'p1', task: 'x', a: 'GOOD', b: 'meh' },
      { key: 'p2', task: 'MUTE', a: 'a', b: 'b' }
    ] })
    for (let i = 0; i < 400 && !progress.at(-1)?.ended; i++) await new Promise((r) => setTimeout(r, 5))
    expect(verdicts.map((v) => [v.key, v.verdict.winner, 'consistent' in v.verdict])).toEqual([['p1', 'a', false]])
    expect(f.requests).toHaveLength(3)
    expect(progress.at(-1)?.note).toMatch(/1 pair got no clear verdict/)
  })

  it('an OpenRouter judge never takes the gate; a second job for the same source is refused; stop ends it', async () => {
    const f = fakes({ cloud: true })
    const { verdicts, progress } = await runJob(f, false, [{ key: 'a', task: 't', a: 'GOOD', b: 'x' }])
    expect(f.takes()).toBe(0)
    expect(progress.at(-1)?.ended).toBeDefined()
    expect(verdicts.length).toBeLessThanOrEqual(1)
    const g = fakes()
    const s = new JudgeService({ chat: g.chat, models: g.models as never, gate: g.gate, onProgress: () => undefined, onVerdict: () => undefined, sleep: async () => undefined })
    s.start({ source: 'compare', sourceId: 's9', modelId: 'judge', criteria: '', bothOrders: false, items: [{ key: 'a', task: 't', a: 'x', b: 'y' }] })
    expect(() => s.start({ source: 'compare', sourceId: 's9', modelId: 'judge', criteria: '', bothOrders: false, items: [{ key: 'a', task: 't', a: 'x', b: 'y' }] })).toThrow(/already/)
    expect(() => s.start({ source: 'compare', sourceId: 's8', modelId: 'gone', criteria: '', bothOrders: false, items: [{ key: 'a', task: 't', a: 'x', b: 'y' }] })).toThrow(/not in your models/)
    await s.stopAll()
    expect(s.active()).toEqual([])
  })

  it('says once that it ended: by itself, by an error, or after Stop; and a throw there changes nothing', async () => {
    const told: JudgeEnded[] = []
    const pairs = [{ key: 'p1', task: 'x', a: 'GOOD', b: 'meh' }, { key: 'p2', task: 'MUTE', a: 'a', b: 'b' }]
    const run = async (f: ReturnType<typeof fakes>, stop = false): Promise<JudgeProgress> => {
      const progress: JudgeProgress[] = []
      const onEnded = (e: JudgeEnded): void => {
        told.push(e)
        throw new Error('no notifications')
      }
      const s = new JudgeService({ chat: f.chat, models: f.models as never, gate: f.gate, onProgress: (p) => progress.push(p), onVerdict: () => undefined, onEnded, sleep: async () => undefined })
      const n = told.length
      s.start({ source: 'wbench', sourceId: 'r1', modelId: 'judge', criteria: '', bothOrders: false, items: pairs })
      if (stop) await s.stopAll()
      await vi.waitFor(() => expect(told).toHaveLength(n + 1))
      await new Promise((r) => setTimeout(r, 20))
      expect(told).toHaveLength(n + 1)
      return progress.at(-1)!
    }
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    expect((await run(fakes())).ended).toBe('done')
    expect(told[0]).toEqual({ source: 'wbench', sourceId: 'r1', modelName: 'Judge model', stopped: false, failed: false, done: 2, noVerdict: 1, total: 2 })
    expect((await run(fakes(), true)).ended).toBe('stopped')
    expect(told[1]).toMatchObject({ stopped: true })
    const f = fakes()
    f.models.ensure = () => Promise.reject(new Error('out of memory'))
    expect((await run(f)).ended).toMatchObject({ error: expect.any(String) })
    expect(told[2]).toMatchObject({ stopped: false, failed: true, done: 0 })
    warn.mockRestore()
  })
})
