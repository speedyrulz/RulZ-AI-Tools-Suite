// Side-by-side chat compare (feature 3), shared logic: the Elo helper both the writing benchmark and the compare use,
// blind shuffle and reveal, the scoreboard across sessions, "Continue with A/B" as a chat file the chat loader accepts, and
// what the main-process store validates and lists.
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { existsSync } from 'node:fs'
import { afterAll, describe, expect, it, vi } from 'vitest'
import {
  adapterCapProblem,
  allRevealed,
  applyCompareVote,
  MAX_LOAD_ADAPTERS,
  candidateKey,
  cleanSession,
  columnsOf,
  compareScores,
  emptyReply,
  newSession,
  newTurn,
  HIDDEN_ERROR,
  sessionTitle,
  shownError,
  sideMessages,
  sideToConversation,
  turnRevealed,
  turnsWithReply,
  voteAsColumn,
  voteFromColumn,
  type CompareCandidate,
  type CompareReply,
  type CompareSession
} from '../src/shared/compare'
import { DEFAULT_SAMPLING } from '../src/shared/defaults'
import { applyEloVote, newEloStat, newRun, scores, type BenchCandidate } from '../src/shared/writingBench'

// Saves can be held back by a test, to see a delete land while one is still writing.
const hold: { writes: (() => Promise<void>) | null } = { writes: null }
vi.mock('../src/main/util/jsonFile', async (orig) => {
  const real = await orig<typeof import('../src/main/util/jsonFile')>()
  return { ...real, writeJsonAtomic: async (...args: Parameters<typeof real.writeJsonAtomic>) => { await hold.writes?.(); return real.writeJsonAtomic(...args) } }
})

// No Recycle Bin in tests (the conversation store imports electron).
vi.mock('electron', () => ({ shell: { trashItem: () => Promise.reject(new Error('no shell')) } }))
const { ConversationStore } = await import('../src/main/chat/conversations')
const { CompareStore } = await import('../src/main/compare/store')

const root = mkdtempSync(join(tmpdir(), 'rulz-compare-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const cand = (label: string, patch: Partial<CompareCandidate> = {}): CompareCandidate => ({ label, modelId: `${label}.gguf`, modelName: label, sampling: { ...DEFAULT_SAMPLING }, systemPrompt: '', adapters: [], ...patch })
const done = (text: string, tps = 20, tokens = 40): CompareReply => ({ ...emptyReply(), status: 'done', text, finish: 'stop', ms: 2000, tokens, tokensPerSecond: tps })
const T0 = Date.parse('2026-12-14T10:00:00.000Z')
const at = (n: number): string => new Date(T0 + n * 1000).toISOString()

/** A session with `turns` finished turns; `votes[i]` is the vote on turn i in candidate terms (null = none). */
function session(id: string, a: CompareCandidate, b: CompareCandidate, votes: (('a' | 'b' | 'tie' | 'skip') | null)[], blind = false, start = 0): CompareSession {
  let s = newSession({ title: id, blind, a, b }, at(start), id)
  votes.forEach((v, i) => {
    const turn = { ...newTurn(s, `prompt ${i}`, at(start + i), `${id}-t${i}`, () => 0.9), a: done(`${a.label} says ${i}`), b: done(`${b.label} says ${i}`) }
    s = { ...s, turns: [...s.turns, turn] }
    if (v) s = applyCompareVote(s, turn.id, v, T0 + (start + i + 100) * 1000)
  })
  return s
}

describe('the shared Elo helper', () => {
  it('moves both ratings by the same amount and counts the vote', () => {
    const a = newEloStat(), b = newEloStat()
    applyEloVote(a, b, 'a')
    expect(a).toMatchObject({ rating: 1016, wins: 1, losses: 0, ties: 0, votes: 1 })
    expect(b).toMatchObject({ rating: 984, wins: 0, losses: 1, ties: 0, votes: 1 })
    applyEloVote(a, b, 'tie')
    expect(a.ties).toBe(1)
    expect(a.rating + b.rating).toBeCloseTo(2000)
  })

  it('gives the writing benchmark the ratings it always had', () => {
    const c = (id: string): BenchCandidate => ({ id, label: id, modelId: `${id}.gguf`, modelName: id, adapters: [], sampling: DEFAULT_SAMPLING, load: null })
    const prompts = [{ id: 'p1', title: 'p', text: 't', builtin: false }]
    let run = newRun({ label: 'r', prompts, candidates: [c('x'), c('y'), c('z')], seeds: [1], maxTokens: 10 }, at(0), 'run1')
    run = { ...run, outputs: run.outputs.map((o) => ({ ...o, status: 'done' as const })) }
    const key = (id: string): string => `p1|${id}|1`
    const pair = (n: number, a: string, b: string, vote: 'a' | 'b' | 'tie' | 'skip', votedAt: string) => ({ id: `pair${n}`, promptId: 'p1', seed: 1, a: key(a), b: key(b), vote, votedAt })
    // Out of order on purpose: scores() counts votes oldest first.
    run = { ...run, pairs: [pair(2, 'y', 'z', 'a', at(2)), pair(1, 'x', 'y', 'a', at(1)), pair(3, 'x', 'z', 'tie', at(3)), pair(4, 'x', 'z', 'skip', at(4))] }
    // The same votes by hand with the original formula.
    const r: Record<string, number> = { x: 1000, y: 1000, z: 1000 }
    const play = (p: string, q: string, actual: number): void => {
      const change = 32 * (actual - 1 / (1 + 10 ** ((r[q] - r[p]) / 400)))
      r[p] += change
      r[q] -= change
    }
    play('x', 'y', 1)
    play('y', 'z', 1)
    play('x', 'z', 0.5)
    const got = Object.fromEntries(scores(run).map((s) => [s.candidateId, s]))
    for (const id of ['x', 'y', 'z']) expect(got[id].rating).toBeCloseTo(r[id], 9)
    expect(got.x).toMatchObject({ wins: 1, losses: 0, ties: 1, votes: 2 })
    expect(got.z).toMatchObject({ wins: 0, losses: 1, ties: 1, votes: 2 })
  })
})

describe('blind mode', () => {
  it('shuffles the sides per turn only in a blind session, and reveals the names after a vote (a skip counts)', () => {
    const blindS = newSession({ title: 't', blind: true, a: cand('a'), b: cand('b') }, at(0), 's')
    const plain = newSession({ title: 't', blind: false, a: cand('a'), b: cand('b') }, at(0), 's2')
    const flips = [0.1, 0.9, 0.4, 0.6].map((r, i) => newTurn(blindS, 'p', at(i), `t${i}`, () => r).flip)
    expect(flips).toEqual([true, false, true, false])
    expect([0.1, 0.9].map((r) => newTurn(plain, 'p', at(0), 't', () => r).flip)).toEqual([false, false])

    const turn = newTurn(blindS, 'p', at(0), 't1', () => 0.1)
    expect(columnsOf(turn)).toEqual({ A: 'b', B: 'a' })
    expect(turnRevealed(blindS, turn)).toBe(false)
    expect(turnRevealed(plain, newTurn(plain, 'p', at(0), 't', () => 0.9))).toBe(true)
    const withReplies = { ...blindS, turns: [{ ...turn, a: done('x'), b: done('y') }] }
    // Voting for column A while the sides are flipped is a vote for candidate b.
    expect(voteFromColumn(turn, 'a')).toBe('b')
    const voted = applyCompareVote(withReplies, 't1', voteFromColumn(turn, 'a'), T0)
    expect(voted.turns[0].vote).toBe('b')
    expect(voteAsColumn(voted.turns[0])).toBe('a')
    expect(turnRevealed(voted, voted.turns[0])).toBe(true)
    const skipped = applyCompareVote(withReplies, 't1', 'skip', T0)
    expect(turnRevealed(skipped, skipped.turns[0])).toBe(true)
  })

  it('records a vote once, and only when both replies are finished', () => {
    const s = session('s', cand('a'), cand('b'), [null])
    const first = applyCompareVote(s, 's-t0', 'a', T0)
    expect(first.turns[0].vote).toBe('a')
    expect(applyCompareVote(first, 's-t0', 'b', T0 + 5000)).toBe(first)
    expect(applyCompareVote(s, 'nope', 'a', T0)).toBe(s)
    const running = { ...s, turns: [{ ...s.turns[0], b: { ...emptyReply(), status: 'running' as const } }] }
    expect(applyCompareVote(running, 's-t0', 'a', T0)).toBe(running)
  })

  it('keeps vote times strictly increasing even inside one millisecond', () => {
    let s = session('s', cand('a'), cand('b'), [null, null])
    s = applyCompareVote(s, 's-t0', 'a', T0)
    s = applyCompareVote(s, 's-t1', 'b', T0)
    expect(Date.parse(s.turns[1].votedAt as string)).toBeGreaterThan(Date.parse(s.turns[0].votedAt as string))
  })
})

describe('scoreboard across sessions', () => {
  it('rates candidates over every session in vote order, and joins the same candidate across sessions', () => {
    const base = cand('base', { modelId: 'm.gguf', modelName: 'm' })
    const lora = cand('lora', { modelId: 'm.gguf', modelName: 'm', adapters: [{ id: 'l1', scale: 0.8 }] })
    const other = cand('other')
    const s1 = session('s1', base, lora, ['b', 'b', 'tie', 'skip'], false, 0)
    // The same base candidate (same settings, other label) meets another model in a later session.
    const s2 = session('s2', { ...base, label: 'base again' }, other, ['a', 'b'], true, 10)
    const rows = compareScores([s2, s1])
    const byLabel = Object.fromEntries(rows.map((r) => [r.label, r]))
    expect(rows).toHaveLength(3)
    // base: lost 2, tied 1 vs lora; then won 1, lost 1 vs other. Sessions: 2.
    expect(byLabel['base again']).toMatchObject({ wins: 1, losses: 3, ties: 1, votes: 5, sessions: 2 })
    expect(byLabel.lora).toMatchObject({ wins: 2, losses: 0, ties: 1, votes: 3, sessions: 1 })
    expect(byLabel.other).toMatchObject({ wins: 1, losses: 1, votes: 2 })
    expect(rows.map((r) => r.rating)).toEqual([...rows.map((r) => r.rating)].sort((x, y) => y - x))
    // The ratings come from the shared helper, played in vote order: replay by hand.
    const k = (c: CompareCandidate): string => candidateKey(c)
    const st = new Map([base, lora, other].map((c) => [k(c), newEloStat()]))
    const play = (x: CompareCandidate, y: CompareCandidate, v: 'a' | 'b' | 'tie'): void => applyEloVote(st.get(k(x)) as never, st.get(k(y)) as never, v)
    play(base, lora, 'b'); play(base, lora, 'b'); play(base, lora, 'tie'); play(base, other, 'a'); play(base, other, 'b')
    expect(byLabel['base again'].rating).toBeCloseTo((st.get(k(base)) as { rating: number }).rating, 9)
    expect(byLabel.other.rating).toBeCloseTo((st.get(k(other)) as { rating: number }).rating, 9)
    // The newest session names the candidate.
    expect(byLabel['base again'].modelName).toBe('m')
  })

  it('does not count skips or a vote between identical candidates, and lists a candidate that has no vote yet', () => {
    const same = session('same', cand('x'), cand('x'), ['a'])
    const rows = compareScores([same, session('sk', cand('p'), cand('q'), ['skip', null])])
    expect(rows.every((r) => r.votes === 0 && r.rating === 1000)).toBe(true)
    expect(rows.map((r) => r.label).sort()).toEqual(['p', 'q', 'x'])
  })

  it('averages speed as tokens over time, and leaves it empty when nothing was measured', () => {
    const s = session('v', cand('fast'), cand('slow'), [null])
    const t = s.turns[0]
    const s2 = { ...s, turns: [{ ...t, a: done('a', 40, 80), b: { ...done('b'), tokensPerSecond: null } }, { ...t, id: 'x2', a: done('a', 10, 100), b: { ...done('b'), tokensPerSecond: null } }] }
    const rows = Object.fromEntries(compareScores([s2]).map((r) => [r.label, r]))
    // 180 tokens over 2 s + 10 s = 15/s; a plain mean of the two rates would say 25.
    expect(rows.fast.tokensPerSecond).toBeCloseTo(180 / (80 / 40 + 100 / 10))
    expect(rows.slow.tokensPerSecond).toBeNull()
  })

  it('tells candidates apart by sampling, system prompt and adapter strengths, not by label', () => {
    const a = cand('one')
    expect(candidateKey(a)).toBe(candidateKey({ ...a, label: 'renamed' }))
    expect(candidateKey(a)).not.toBe(candidateKey({ ...a, sampling: { ...a.sampling, temperature: 0.1 } }))
    expect(candidateKey(a)).not.toBe(candidateKey({ ...a, systemPrompt: 'be brief' }))
    const l = { ...a, adapters: [{ id: 'x', scale: 1 }, { id: 'y', scale: 0.5 }] }
    expect(candidateKey(l)).toBe(candidateKey({ ...l, adapters: [...l.adapters].reverse() }))
    expect(candidateKey(l)).not.toBe(candidateKey({ ...l, adapters: [{ id: 'x', scale: 0.9 }, { id: 'y', scale: 0.5 }] }))
  })
})

describe('each side keeps its own history', () => {
  it('sends a side its system prompt, its own earlier replies and the new prompt', () => {
    const s = session('h', cand('a', { systemPrompt: 'Be terse.' }), cand('b'), [null, null, null])
    expect(sideMessages(s, 'a', 'h-t2')).toEqual([
      { role: 'system', content: 'Be terse.' },
      { role: 'user', content: 'prompt 0' }, { role: 'assistant', content: 'a says 0' },
      { role: 'user', content: 'prompt 1' }, { role: 'assistant', content: 'a says 1' },
      { role: 'user', content: 'prompt 2' }
    ])
    expect(sideMessages(s, 'b', 'h-t1').map((m) => m.content)).toEqual(['prompt 0', 'b says 0', 'prompt 1'])
  })

  it('leaves out a turn the side wrote nothing for, so the roles still alternate', () => {
    let s = session('h', cand('a'), cand('b'), [null, null])
    s = { ...s, turns: [{ ...s.turns[0], b: { ...emptyReply(), status: 'failed', error: 'boom' } }, s.turns[1]] }
    expect(turnsWithReply(s, 'b').map((t) => t.id)).toEqual(['h-t1'])
    expect(sideMessages(s, 'b', 'h-t1').map((m) => m.role)).toEqual(['user'])
    expect(sideMessages(s, 'a', 'h-t1').map((m) => m.role)).toEqual(['user', 'assistant', 'user'])
  })
})

describe('Continue with A / B', () => {
  it('makes a chat with that side\'s model, settings and replies, which the chat store loads', async () => {
    const a = cand('alpha', { systemPrompt: 'Be terse.', sampling: { ...DEFAULT_SAMPLING, temperature: 0.2 }, adapters: [{ id: 'lora/x.gguf', scale: 0.8 }] })
    const b = cand('beta')
    const s = session('c', a, b, ['a', null])
    let n = 0
    const conv = sideToConversation(s, 'a', 'conv1', T0, () => `m${++n}`)
    expect(conv).toMatchObject({ id: 'conv1', modelId: 'alpha.gguf', systemPrompt: 'Be terse.', folder: null, pinned: false, presetId: null, adapters: [{ id: 'lora/x.gguf', scale: 0.8 }] })
    expect(conv.sampling.temperature).toBe(0.2)
    expect(conv.messages.map((m) => [m.role, m.content])).toEqual([
      ['user', 'prompt 0'], ['assistant', 'alpha says 0'], ['user', 'prompt 1'], ['assistant', 'alpha says 1']
    ])
    expect(conv.messages.every((m) => typeof m.id === 'string' && Number.isFinite(m.createdAt))).toBe(true)
    expect(new Set(conv.messages.map((m) => m.id)).size).toBe(4)
    expect(conv.messages[1].stats).toMatchObject({ modelName: 'alpha', tokensPerSecond: 20, predictedTokens: 40 })
    // B's side has B's reply and none of A's settings.
    const other = sideToConversation(s, 'b', 'conv2', T0, () => `n${++n}`)
    expect(other.messages.map((m) => m.content)).toEqual(['prompt 0', 'beta says 0', 'prompt 1', 'beta says 1'])
    expect(other.systemPrompt).toBe('')
    // The existing chat loader accepts the file, and what it reads back is the conversation.
    const store = new ConversationStore(join(root, 'conversations'))
    const summary = await store.save(conv)
    expect(summary).toMatchObject({ id: 'conv1', messageCount: 4, modelId: 'alpha.gguf' })
    const loaded = await store.get('conv1')
    expect(loaded).toMatchObject({ id: 'conv1', modelId: 'alpha.gguf', systemPrompt: 'Be terse.' })
    expect(loaded?.messages).toHaveLength(4)
    expect(loaded?.adapters).toEqual([{ id: 'lora/x.gguf', scale: 0.8 }])
    expect((await store.list()).map((c) => c.id)).toContain('conv1')
  })

  it('marks a stopped reply as interrupted and skips a side that never answered', () => {
    let s = session('c', cand('a'), cand('b'), [null, null])
    s = { ...s, turns: [{ ...s.turns[0], a: { ...done('half'), status: 'stopped' } }, { ...s.turns[1], a: { ...emptyReply(), status: 'failed', error: 'x' } }] }
    const conv = sideToConversation(s, 'a', 'c', T0, (() => { let i = 0; return () => `i${i++}` })())
    expect(conv.messages.map((m) => m.content)).toEqual(['prompt 0', 'half'])
    expect(conv.messages[1].interrupted).toBe(true)
  })
})

describe('saved sessions', () => {
  it('writes a session, lists it again with both columns and the votes, and deletes it', async () => {
    const store = new CompareStore(mkdtempSync(join(root, 'u-')))
    const s = session('keep', cand('a'), cand('b'), ['b', null], true)
    const saved = await store.save(s)
    expect(saved.turns).toHaveLength(2)
    const listed = await store.list()
    expect(listed).toHaveLength(1)
    expect(listed[0]).toMatchObject({ ok: true })
    const back = (listed[0] as { session: CompareSession }).session
    expect(back.blind).toBe(true)
    expect(back.turns.map((t) => t.vote)).toEqual(['b', null])
    expect(back.turns[0].a.text).toBe('a says 0')
    expect(back.turns[0].flip).toBe(s.turns[0].flip)
    expect(back.a.sampling).toEqual(s.a.sampling)
    await store.delete('keep')
    expect(await store.list()).toEqual([])
  })

  it('lists a damaged file as damaged and never rewrites it; refuses to save an invalid session', async () => {
    const dir = mkdtempSync(join(root, 'd-'))
    const store = new CompareStore(dir)
    await store.save(session('ok', cand('a'), cand('b'), [null]))
    const { writeFileSync } = await import('node:fs')
    const bad = join(dir, 'compare', 'sessions', 'bad.json')
    writeFileSync(bad, '{"format":1,"id":"bad"}')
    const entries = await store.list()
    expect(entries.find((e) => !e.ok)).toMatchObject({ ok: false, id: 'bad' })
    expect(readFileSync(bad, 'utf8')).toBe('{"format":1,"id":"bad"}')
    await expect(store.save({ ...session('x', cand('a'), cand('b'), []), id: '../evil' })).rejects.toThrow(/Invalid/)
    await expect(store.delete('../evil')).rejects.toThrow(/Invalid/)
  })

  it('reads a reply that was still running when the app closed as stopped, and fills in old sampling fields', async () => {
    const s = session('cut', cand('a'), cand('b'), [null])
    const raw = JSON.parse(JSON.stringify(s)) as CompareSession
    raw.turns[0].b.status = 'running'
    const r = cleanSession(raw)
    expect(r.ok && r.session.turns[0].b.status).toBe('stopped')
    const dir = mkdtempSync(join(root, 'o-'))
    const old = { ...raw, a: { ...raw.a, sampling: { temperature: 0.3 } } }
    const { mkdirSync, writeFileSync } = await import('node:fs')
    mkdirSync(join(dir, 'compare', 'sessions'), { recursive: true })
    writeFileSync(join(dir, 'compare', 'sessions', 'cut.json'), JSON.stringify(old))
    const [entry] = await new CompareStore(dir).list()
    expect(entry.ok && entry.session.a.sampling.temperature).toBe(0.3)
    expect(entry.ok && entry.session.a.sampling.topP).toBe(DEFAULT_SAMPLING.topP)
  })

  it('rejects a session with a bad vote pair, a duplicate turn or a wrong format', () => {
    const s = session('v', cand('a'), cand('b'), ['a'])
    expect(cleanSession({ ...s, format: 2 }).ok).toBe(false)
    expect(cleanSession({ ...s, turns: [{ ...s.turns[0], votedAt: null }] }).ok).toBe(false)
    expect(cleanSession({ ...s, turns: [s.turns[0], s.turns[0]] }).ok).toBe(false)
    expect(cleanSession({ ...s, a: { ...s.a, adapters: [{ id: 1, scale: 1 }] } }).ok).toBe(false)
    expect(cleanSession(s).ok).toBe(true)
  })

  it('titles a session by its first prompt', () => {
    expect(sessionTitle('  Hello\n  world ')).toBe('Hello world')
    expect(sessionTitle('x'.repeat(100))).toHaveLength(60)
    expect(sessionTitle('   ')).toBe('Compare')
  })
})

describe('blind sessions keep names out until the vote', () => {
  const blindS = (votes: (('a' | 'b' | 'tie' | 'skip') | null)[]): CompareSession => session('bl', cand('a'), cand('b'), votes, true)

  it('an error text is shown only once its turn is revealed; before that a sentence without names stands in', () => {
    const s = blindS([null, 'skip'])
    const reply = { error: 'Could not load a.gguf for Label a.' }
    expect(shownError(s, s.turns[0], reply)).toBe(HIDDEN_ERROR)
    expect(HIDDEN_ERROR).not.toMatch(/gguf|Label/)
    expect(shownError(s, s.turns[1], reply)).toBe(reply.error)
    expect(shownError({ blind: false }, s.turns[0], reply)).toBe(reply.error)
    expect(shownError(s, s.turns[0], { error: null })).toBeNull()
  })

  it('every turn must be voted or skipped before the session counts as revealed', () => {
    expect(allRevealed(blindS([]))).toBe(true)
    expect(allRevealed(blindS(['a', null]))).toBe(false)
    expect(allRevealed(blindS(['a', 'skip']))).toBe(true)
    expect(allRevealed(session('pl', cand('a'), cand('b'), [null]))).toBe(true)
  })
})

describe('candidate identity', () => {
  it('an omitted adapter and the same adapter at strength 0 are one candidate, in any order', () => {
    const plain = cand('x')
    expect(candidateKey({ ...plain, adapters: [{ id: 'l.gguf', scale: 0 }] })).toBe(candidateKey(plain))
    const one = { ...plain, adapters: [{ id: 'a', scale: 0.5 }, { id: 'b', scale: 0 }] }
    const two = { ...plain, adapters: [{ id: 'a', scale: 0.5 }] }
    expect(candidateKey(one)).toBe(candidateKey(two))
    expect(candidateKey({ ...plain, adapters: [{ id: 'a', scale: 0.6 }] })).not.toBe(candidateKey(two))
  })

  it('the scoreboard counts them as one row, and a vote between them does not count', () => {
    const a = cand('x', { adapters: [{ id: 'l.gguf', scale: 0 }] })
    const b = cand('x')
    const rows = compareScores([session('i1', a, b, ['a']), session('i2', b, cand('y'), ['a'], false, 10)])
    expect(rows.filter((r) => r.label === 'x')).toHaveLength(1)
    expect(rows.find((r) => r.label === 'x')).toMatchObject({ votes: 1, wins: 1 })
  })
})

describe('deleting a session while a save is under way', () => {
  it('a delete asked for during a delayed save leaves no file, and a later save writes nothing', async () => {
    const store = new CompareStore(mkdtempSync(join(root, 'q-')))
    const s = session('late', cand('a'), cand('b'), ['a'])
    let open: () => void = () => undefined
    hold.writes = () => new Promise<void>((res) => (open = res))
    const dir = (store as unknown as { dir: string }).dir
    const saving = store.save(s)
    const queued = store.save({ ...s, title: 'again' })
    await new Promise((r) => setTimeout(r, 10))
    const deleting = store.delete('late')
    hold.writes = null
    open()
    await Promise.all([saving, queued, deleting])
    expect(existsSync(join(dir, 'late.json'))).toBe(false)
    // An autosave that arrives after the delete: the file does not come back.
    await store.save(s)
    expect(existsSync(join(dir, 'late.json'))).toBe(false)
    expect(await store.list()).toEqual([])
  })
})

describe('adapter cap at setup', () => {
  const many = (n: number, from = 0) => Array.from({ length: n }, (_, i) => ({ id: `ad${from + i}.gguf`, scale: 1 }))

  it('is the cap a load takes', async () => {
    const { MAX_ADAPTERS } = await import('../src/main/settings/schema')
    expect(MAX_LOAD_ADAPTERS).toBe(MAX_ADAPTERS)
  })

  it('refuses a candidate over the cap on its own, and two on one model over it together; others pass', () => {
    expect(adapterCapProblem(cand('a', { adapters: many(17) }), cand('b'))).toBe('a uses 17 adapters; a model can load at most 16. Use fewer.')
    const a = cand('a', { modelId: 'm.gguf', adapters: many(10) })
    const b = cand('b', { modelId: 'm.gguf', adapters: many(10, 5) })
    expect(adapterCapProblem(a, b)).toBeNull()
    expect(adapterCapProblem(a, { ...b, adapters: many(10, 7) })).toBe('These two candidates use 17 adapters together; a model can load at most 16. Use fewer.')
    expect(adapterCapProblem(a, { ...b, adapters: many(10, 8) })).toMatch(/^These two candidates use 18 adapters together/)
    // Two models load apart; strength 0 needs no load; the same adapters in both count once.
    expect(adapterCapProblem(cand('a', { adapters: many(10) }), cand('b', { adapters: many(10, 5) }))).toBeNull()
    expect(adapterCapProblem(a, { ...b, adapters: [...many(10), ...many(7, 10).map((x) => ({ ...x, scale: 0 }))] })).toBeNull()
  })
})

describe('a failed delete', () => {
  it('marks nothing deleted, throws, and saves queued behind it still write', async () => {
    const { mkdirSync, writeFileSync } = await import('node:fs')
    const store = new CompareStore(mkdtempSync(join(root, 'f-')))
    const dir = (store as unknown as { dir: string }).dir
    mkdirSync(join(dir, 'stuck.json'), { recursive: true })
    writeFileSync(join(dir, 'stuck.json', 'x'), 'x')
    const s = session('stuck', cand('a'), cand('b'), ['a'])
    await expect(store.delete('stuck')).rejects.toThrow()
    rmSync(join(dir, 'stuck.json'), { recursive: true, force: true })
    await store.save(s)
    expect(existsSync(join(dir, 'stuck.json'))).toBe(true)
    expect((await store.list())[0]).toMatchObject({ ok: true })
  })
})

describe('blind turns on the scoreboard', () => {
  it('an unrevealed blind turn adds no speed, row or session to the named rows; once revealed it does', () => {
    const fast = { ...done('x', 90, 90) }
    const mk = (vote: 'a' | null): CompareSession => {
      const s = session('bs', cand('p'), cand('q'), [vote], true)
      return { ...s, turns: s.turns.map((t) => ({ ...t, a: { ...fast }, b: { ...done('y', 10, 10) } })) }
    }
    expect(compareScores([mk(null)])).toEqual([])
    const rows = compareScores([mk('a')])
    expect(rows.find((r) => r.label === 'p')).toMatchObject({ tokensPerSecond: 90, sessions: 1 })
    // Another, unrevealed blind session of the same candidates changes nothing in those rows.
    const more = compareScores([mk('a'), { ...session('bs2', cand('p'), cand('q'), [null], true, 50) }])
    expect(more.find((r) => r.label === 'p')).toMatchObject({ tokensPerSecond: 90, sessions: 1 })
    // A session that is not blind still counts at once.
    expect(compareScores([session('pl', cand('p'), cand('q'), [null])])).toHaveLength(2)
  })
})
