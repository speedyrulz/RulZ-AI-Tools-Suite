import { describe, expect, it, vi } from 'vitest'
import {
  agreementRows, BlindAnswer, BlindOption, blindReduce, BlindState, canVote, defaultSides, doneLines, forgetText, keyChoice, keptNote,
  needsReveal, nearestStep, NO_COUNTS, rowRunId, shownNames, sidesProblem, staleAnswer, startState, votesNote, VotesAnswer
} from './blindModel'

const pair = (n: number) => ({ id: `p${n}`, label: 'Face probe, seed 1', x_img: `/x${n}`, y_img: `/y${n}` })
const answer = (index: number, total = 3, extra: Partial<BlindAnswer> = {}): BlindAnswer & { session: string } => ({
  session: 's1', total, index, counts: { ...NO_COUNTS }, done: index >= total, pair: index >= total ? null : pair(index + 1), revealed: false, ...extra
})
const begin = (a = answer(0)): BlindState => blindReduce(startState(), { t: 'begin', answer: a })
const names = { x: 'Run A step 100', y: 'Run B step 100' }

describe('the chooser', () => {
  const opt = (id: string, steps: number[], ok = true): BlindOption => ({ id, ok, note: ok ? '' : "Blind compare needs the run's kept pictures in its run record", steps, default: steps[0] ?? null })
  it('snaps a step to the nearest one with pictures, the lower when two are as near', () => {
    expect(nearestStep([100, 200, 300], 240)).toBe(200)
    expect(nearestStep([100, 200], 150)).toBe(100)
    expect(nearestStep([100, 200], 5000)).toBe(200)
    expect(nearestStep([], 5)).toBeNull()
  })
  it('starts with the first two usable runs at the slider step', () => {
    const o = { a: opt('a', [100, 200, 300]), b: opt('b', [50, 150, 250, 350]), c: opt('c', [], false) }
    expect(defaultSides(['c', 'a', 'b'], o, 300)).toEqual([{ run: 'a', step: 300 }, { run: 'b', step: 250 }])
  })
  it('gives one run two different steps', () => {
    const o = { a: opt('a', [100, 200, 300]) }
    expect(defaultSides(['a'], o, 100)).toEqual([{ run: 'a', step: 100 }, { run: 'a', step: 300 }])
    expect(defaultSides(['a'], o, 300)).toEqual([{ run: 'a', step: 300 }, { run: 'a', step: 100 }])
  })
  it('refuses the same run at the same step, a run without pictures and a step it has none at', () => {
    const o = { a: opt('a', [100, 200]), b: opt('b', [100]), c: opt('c', [], false) }
    expect(sidesProblem({ run: 'a', step: 100 }, { run: 'a', step: 100 }, o)).toMatch(/different/)
    expect(sidesProblem({ run: 'a', step: 100 }, { run: 'a', step: 200 }, o)).toBeNull()
    expect(sidesProblem({ run: 'a', step: 100 }, { run: 'c', step: null }, o)).toMatch(/kept pictures in its run record/)
    expect(sidesProblem({ run: 'a', step: 100 }, { run: 'b', step: 200 }, o)).toMatch(/Pick a step for Y/)
    expect(sidesProblem({ run: 'a', step: 100 }, { run: 'zzz', step: 1 }, o)).toMatch(/Pick a run for Y/)
  })
})

describe('keys', () => {
  it('1 to 4 vote, S skips', () => {
    expect(['1', '2', '3', '4', 's', 'S'].map((key) => keyChoice({ key }))).toEqual(['x', 'y', 'same', 'bad', 'skip', 'skip'])
    expect(keyChoice({ key: '5' })).toBeNull()
    expect(keyChoice({ key: 'a' })).toBeNull()
    expect(keyChoice({ key: 'Escape' })).toBeNull() // Esc is the dialog's own (Stop)
  })
  it('are ignored in text inputs, selects, textareas and editable text, and with a modifier', () => {
    expect(keyChoice({ key: '1', tag: 'INPUT', type: 'text' })).toBeNull()
    expect(keyChoice({ key: '1', tag: 'input', type: 'number' })).toBeNull()
    expect(keyChoice({ key: '2', tag: 'TEXTAREA' })).toBeNull()
    expect(keyChoice({ key: '2', tag: 'SELECT' })).toBeNull()
    expect(keyChoice({ key: '3', tag: 'DIV', editable: true })).toBeNull()
    expect(keyChoice({ key: '1', ctrlKey: true })).toBeNull()
    expect(keyChoice({ key: 's', metaKey: true })).toBeNull()
    expect(keyChoice({ key: '1', altKey: true })).toBeNull()
  })
  it('work on buttons and checkboxes', () => {
    expect(keyChoice({ key: '1', tag: 'BUTTON' })).toBe('x')
    expect(keyChoice({ key: '4', tag: 'INPUT', type: 'checkbox' })).toBe('bad')
  })
})

describe('the blind view state machine', () => {
  it('starts on the first pair', () => {
    const s = begin()
    expect(s.phase).toBe('voting')
    expect(s.pair?.id).toBe('p1')
    expect(s.total).toBe(3)
    expect(canVote(s)).toBe(true)
    expect(shownNames(s)).toBeNull()
  })

  it('allows one request at a time', () => {
    let s = begin()
    s = blindReduce(s, { t: 'send' })
    expect(s.inFlight).toBe(true)
    expect(canVote(s)).toBe(false)
    const again = blindReduce(s, { t: 'send' })
    expect(again).toBe(s) // a second vote while one is on its way changes nothing
    expect(blindReduce(s, { t: 'revealing' })).toBe(s)
    // a reply that nobody sent for is ignored
    expect(blindReduce(begin(), { t: 'voted', choice: 'x', answer: answer(1) }).index).toBe(0)
  })

  it('shows the names for a moment after a vote, then the next pair', () => {
    let s = blindReduce(begin(), { t: 'send' })
    s = blindReduce(s, { t: 'voted', choice: 'x', answer: answer(1, 3, { names, voted: true, counts: { ...NO_COUNTS, x: 1 } }) })
    expect(s.phase).toBe('after')
    expect(s.pair?.id).toBe('p1') // the pictures stay while the names show
    expect(s.index).toBe(0)
    expect(shownNames(s)).toEqual(names)
    expect(canVote(s)).toBe(false) // no vote during the names
    expect(blindReduce(s, { t: 'send' })).toBe(s)
    s = blindReduce(s, { t: 'advance' })
    expect(s.phase).toBe('voting')
    expect(s.pair?.id).toBe('p2')
    expect(s.index).toBe(1)
    expect(shownNames(s)).toBeNull()
    expect(canVote(s)).toBe(true)
    expect(s.counts.x).toBe(1)
  })

  it('a skip goes straight to the next pair with no names', () => {
    let s = blindReduce(begin(), { t: 'send' })
    s = blindReduce(s, { t: 'voted', choice: 'skip', answer: answer(1, 3, { names: null, voted: false, counts: { ...NO_COUNTS, skip: 1 } }) })
    expect(s.phase).toBe('voting')
    expect(s.pair?.id).toBe('p2')
    expect(s.counts.skip).toBe(1)
  })

  it('ends with this session counts', () => {
    let s = begin(answer(2))
    s = blindReduce(s, { t: 'send' })
    const last = answer(3, 3, { names, voted: true, counts: { x: 1, y: 1, same: 0, bad: 1, skip: 0 } })
    s = blindReduce(s, { t: 'voted', choice: 'bad', answer: last })
    expect(s.phase).toBe('after')
    s = blindReduce(s, { t: 'advance' })
    expect(s.phase).toBe('done')
    expect(s.pair).toBeNull()
    expect(doneLines(s.counts)).toEqual([{ label: 'X better', n: 1 }, { label: 'Y better', n: 1 }, { label: 'Same', n: 0 }, { label: 'Both bad', n: 1 }, { label: 'Skipped', n: 0 }])
    expect(canVote(s)).toBe(false)
  })

  it('marks a pair revealed before it can be voted while Show names is on, and keeps it revealed when the switch goes off', () => {
    let s = blindReduce(begin(), { t: 'toggle', on: true })
    expect(needsReveal(s)).toBe('p1')
    expect(canVote(s)).toBe(false) // the vote waits for the names, so it is recorded as it was seen
    s = blindReduce(s, { t: 'revealing' })
    expect(needsReveal(s)).toBeNull() // already on its way
    s = blindReduce(s, { t: 'revealed', pair: 'p1', names })
    expect(shownNames(s)).toEqual(names)
    expect(canVote(s)).toBe(true)
    s = blindReduce(s, { t: 'toggle', on: false })
    expect(shownNames(s)).toBeNull()
    expect(needsReveal(s)).toBeNull()
    expect(s.revealed.p1).toEqual(names) // the server keeps the pair revealed
    s = blindReduce(s, { t: 'toggle', on: true })
    expect(shownNames(s)).toEqual(names)
    expect(needsReveal(s)).toBeNull() // no second reveal call for the same pair
  })

  it('reveals the next pair too while the switch stays on', () => {
    let s = blindReduce(begin(), { t: 'toggle', on: true })
    s = blindReduce(blindReduce(s, { t: 'revealing' }), { t: 'revealed', pair: 'p1', names })
    s = blindReduce(s, { t: 'send' })
    s = blindReduce(s, { t: 'voted', choice: 'y', answer: answer(1, 3, { names, voted: true }) })
    s = blindReduce(s, { t: 'advance' })
    expect(s.pair?.id).toBe('p2')
    expect(needsReveal(s)).toBe('p2')
    expect(canVote(s)).toBe(false)
  })

  it('takes a resumed session back with its revealed pair and names', () => {
    const s = begin(answer(1, 3, { revealed: true, names }))
    expect(s.revealed.p2).toEqual(names)
  })

  it('resyncs on the pair the server is on after a 409', () => {
    let s = blindReduce(begin(), { t: 'send' })
    const body = { error: 'stale', message: 'x', ...answer(2, 3, { counts: { ...NO_COUNTS, x: 2 } }) }
    const a = staleAnswer(body)
    expect(a).not.toBeNull()
    s = blindReduce(s, { t: 'resync', answer: a!, note: 'That pair had already been answered' })
    expect(s.pair?.id).toBe('p3')
    expect(s.index).toBe(2)
    expect(s.inFlight).toBe(false)
    expect(s.note).toMatch(/already been answered/)
    expect(s.counts.x).toBe(2)
    expect(canVote(s)).toBe(true)
  })

  it('a 409 that is not a stale pair gives nothing to resync to', () => {
    expect(staleAnswer({ error: 'no_pairs' })).toBeNull()
    expect(staleAnswer(null)).toBeNull()
    expect(staleAnswer({ error: 'stale' })).toBeNull()
  })

  it('stops with the ended message when the session is gone', () => {
    let s = blindReduce(begin(), { t: 'send' })
    s = blindReduce(s, { t: 'gone' })
    expect(s.phase).toBe('gone')
    expect(s.inFlight).toBe(false)
    expect(s.pair).toBeNull()
    expect(canVote(s)).toBe(false)
    expect(blindReduce(s, { t: 'send' })).toBe(s)
  })

  it('keeps the pair and says so when a vote fails, and may vote again', () => {
    let s = blindReduce(begin(), { t: 'send' })
    s = blindReduce(s, { t: 'failed', message: 'Your votes file could not be read, so this vote was not saved.' })
    expect(s.phase).toBe('voting')
    expect(s.pair?.id).toBe('p1')
    expect(s.error).toMatch(/not saved/)
    expect(canVote(s)).toBe(true)
    expect(blindReduce(s, { t: 'send' }).error).toBeNull()
  })

  it('tells when an unreadable votes file was kept aside by a vote', () => {
    let s = blindReduce(begin(), { t: 'send' })
    s = blindReduce(s, { t: 'voted', choice: 'same', answer: answer(1, 3, { names, voted: true, kept: '_votes.unreadable-20261211-101500.json' }) })
    expect(s.note).toBe(keptNote('_votes.unreadable-20261211-101500.json'))
    expect(s.note).toMatch(/kept as _votes\.unreadable-20261211-101500\.json and a new one started/)
  })
})

describe('Your votes', () => {
  const answerOf = (extra: Partial<VotesAnswer> = {}): VotesAnswer => ({
    rows: [], counted: 0, unblind: 0, total: 0, all: false, combined_sentence: '', unreadable: null, kept_aside: null,
    agreement: { face: { n: 0, agree: 0, share: null, share_text: '-' }, body: { n: 0, agree: 0, share: null, share_text: '-' }, gold: { n: 0, agree: 0, share: null, share_text: '-' }, combined: { n: 0, agree: 0, share: null, share_text: '-' } },
    ...extra
  })
  it('lists only the scorers that have votes, in the classic order', () => {
    const a = answerOf({ agreement: { ...answerOf().agreement, combined: { n: 4, agree: 3, share: 0.75, share_text: '75%' }, face: { n: 2, agree: 1, share: 0.5, share_text: '50%' } } })
    expect(agreementRows(a)).toEqual([{ scorer: 'Face', n: 2, agree: 1, share: '50%' }, { scorer: 'Combined', n: 4, agree: 3, share: '75%' }])
    expect(agreementRows(null)).toEqual([])
  })
  it('words the note like the classic', () => {
    expect(votesNote(answerOf())).toBe('No blind votes yet. Showing the votes that involve the compared runs.')
    expect(votesNote(answerOf({ counted: 1, all: true, unblind: 2 }))).toBe('1 blind vote counted. Showing all your votes. 2 votes with the names shown are not counted.')
    expect(votesNote(answerOf({ counted: 3, unblind: 1 }))).toMatch(/1 vote with the names shown is not counted/)
  })
  it('names the count in the forget question', () => {
    expect(forgetText(37)).toBe('Forget all 37 votes? This also forgets Test LoRAs votes and cannot be undone.')
    expect(forgetText(1)).toMatch(/^Forget all 1 vote\?/)
  })
  it('puts a row on the page run it belongs to', () => {
    const row = { key: 'k', item: 'Elena step 100', run: 'finished-elena-1', step: 100, wins: 1, losses: 0, ties: 0, bad: 0, share: 1, share_text: '100%' }
    expect(rowRunId(row, [{ id: 'history:finished-elena-1' }, { id: 'history:other' }])).toBe('history:finished-elena-1')
    expect(rowRunId(row, [{ id: 'local:abc', recordId: 'finished-elena-1' }])).toBe('local:abc')
    expect(rowRunId(row, [{ id: 'history:other' }])).toBeNull()
    expect(rowRunId({ ...row, run: null }, [{ id: 'history:finished-elena-1' }])).toBeNull() // a Test LoRAs row
  })
})

describe('ending the server session', () => {
  it('sends a keepalive DELETE with the page token and never throws', async () => {
    const { endQuietly } = await import('./api')
    const calls: Array<[string, RequestInit]> = []
    vi.stubGlobal('document', { querySelector: () => ({ getAttribute: () => 'tok' }) })
    vi.stubGlobal('fetch', (u: string, init: RequestInit) => { calls.push([u, init]); return Promise.resolve(new Response('{}')) })
    endQuietly('/api/v1/compare/blind/abc')
    expect(calls).toHaveLength(1)
    expect(calls[0][0]).toBe('/api/v1/compare/blind/abc')
    expect(calls[0][1].method).toBe('DELETE')
    expect(calls[0][1].keepalive).toBe(true)
    expect((calls[0][1].headers as Record<string, string>)['X-RulZ-Token']).toBe('tok')
    vi.stubGlobal('fetch', () => { throw new Error('offline') })
    expect(() => endQuietly('/api/v1/compare/blind/abc')).not.toThrow()
    vi.stubGlobal('fetch', () => Promise.reject(new Error('offline')))
    expect(() => endQuietly('/api/v1/compare/blind/abc')).not.toThrow()
    vi.unstubAllGlobals()
  })
})
