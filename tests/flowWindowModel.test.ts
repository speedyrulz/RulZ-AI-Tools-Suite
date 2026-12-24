// The window's own rules that need no screen: addresses, the Close anyway rows, the result table, the search.
import { describe, expect, it } from 'vitest'
import { hrefOf, parseRoute, placeOf, type Route } from '../src/renderer/src/flow/route'
import { clock, duration, saveLabel, scoreText, strengthLabel, startedText, reportText } from '../src/renderer/src/flow/model'

const ID = 'a1b2c3d4e5f60001'

describe('addresses', () => {
  const routes: Route[] = [
    { page: 'setup' }, { page: 'runs' }, { page: 'run', id: ID }, { page: 'result', id: ID },
    { page: 'review', id: ID, step: 'look-pictures' }, { page: 'captions', id: ID, step: 'look-captions' }
  ]
  for (const r of routes) it(`${r.page} goes round`, () => expect(parseRoute(hrefOf(r))).toEqual(r))
  it('unknown addresses open the set-up screen', () => {
    for (const h of ['', '#', '#/nope', '#/run/x', `#/run/${ID}/review`, `#/run/${ID}/review/../x`, `#/run/${ID}/captions/A B`]) expect(parseRoute(h), h).toEqual({ page: 'setup' })
  })
  it('places', () => {
    expect(placeOf({ page: 'setup' })).toBe('workflows')
    expect(placeOf({ page: 'run', id: ID })).toBe('runs')
  })
})

describe('words and numbers', () => {
  it('clock and duration', () => {
    expect(clock(new Date(2026, 11, 1, 9, 5).getTime())).toBe('09:05')
    expect(duration(72 * 60000)).toBe('1 h 12 min')
    expect(duration(38 * 60000)).toBe('38 min')
  })
  it('started text is not empty for a run that never started', () => {
    expect(startedText(null, Date.now()).length).toBeGreaterThan(0)
  })
  it('saves, strengths and scores', () => {
    expect(saveLabel('final').length).toBeGreaterThan(0)
    expect(saveLabel('step-001500')).toBe('Step 1,500')
    expect(strengthLabel(0)).toBe('Without')
    expect(strengthLabel(0.8)).toBe('0.8')
    expect(scoreText(null)).toBe('–')
    expect(scoreText(78.44)).toBe('78.4')
  })
})

import { DRAFT_DAYS, dropOldDrafts, readDraft, reviewKey, shouldReset, writeDraft, type DraftStore } from '../src/renderer/src/flow/model'

function memory(): DraftStore & { map: Map<string, string> } {
  const map = new Map<string, string>()
  return { map, getItem: (k) => map.get(k) ?? null, setItem: (k, v) => void map.set(k, v) }
}

describe('what the user did on a review screen', () => {
  it('the key tells one review from another', () => {
    expect(reviewKey(ID, 'look-pictures', 1, 5)).not.toBe(reviewKey(ID, 'look-pictures', 2, 5))
    expect(reviewKey(ID, 'look-pictures', 1, 5)).not.toBe(reviewKey(ID, 'look-captions', 1, 5))
  })
  it('the selection is reset only for another review, never on a refresh of the same one', () => {
    const k = reviewKey(ID, 'look-pictures', 1, 5)
    expect(shouldReset(k, k)).toBe(false)
    expect(shouldReset(k, reviewKey(ID, 'look-pictures', 2, 5))).toBe(true)
    expect(shouldReset(null, k)).toBe(true)
  })
  it('a draft is written and read back, left-out pictures and captions both', () => {
    const s = memory()
    const k = reviewKey(ID, 'look-captions', 1, 5)
    expect(readDraft(s, k)).toEqual({ out: null, typed: {} })
    writeDraft(s, k, { out: ['a', 'b'], typed: { a: 'text' } })
    expect(readDraft(s, k)).toEqual({ out: ['a', 'b'], typed: { a: 'text' } })
    expect(readDraft(s, reviewKey(ID, 'look-captions', 2, 5))).toEqual({ out: null, typed: {} })
  })
  it('an empty selection is a draft too (the user ticked everything again)', () => {
    const s = memory()
    writeDraft(s, 'k', { out: [], typed: {} })
    expect(readDraft(s, 'k').out).toEqual([])
  })
  it('damaged or missing storage gives no draft and does not throw', () => {
    const s = memory()
    s.map.set('k', '{not json')
    expect(readDraft(s, 'k')).toEqual({ out: null, typed: {} })
    s.map.set('k', JSON.stringify({ out: [1], typed: { a: 2, b: 'x' } }))
    expect(readDraft(s, 'k')).toEqual({ out: null, typed: { b: 'x' } })
    expect(readDraft(null, 'k')).toEqual({ out: null, typed: {} })
    expect(() => writeDraft(null, 'k', { out: [], typed: {} })).not.toThrow()
  })
  it('another run in a folder of the same name does not get the draft of the one before', () => {
    expect(reviewKey(ID, 'look-pictures', 1, 5)).not.toBe(reviewKey(ID, 'look-pictures', 1, 6))
  })
  it('old and damaged drafts are dropped, others and what is not a draft stay', () => {
    const s = memory()
    const store = { ...s, get length() { return s.map.size }, key: (i: number) => [...s.map.keys()][i] ?? null, removeItem: (k: string) => void s.map.delete(k) }
    const now = 1_800_000_000_000
    const [fresh, old, damaged] = [1, 2, 3].map((n) => reviewKey(ID, 'look-pictures', n, 5))
    writeDraft(s, fresh, { out: ['a'], typed: {} }, now - 86_400_000)
    writeDraft(s, old, { out: ['a'], typed: {} }, now - (DRAFT_DAYS + 1) * 86_400_000)
    s.map.set(damaged, '{not json')
    s.map.set('other', 'kept')
    dropOldDrafts(store, now)
    expect([...s.map.keys()]).toEqual([fresh, 'other'])
    expect(() => dropOldDrafts(null)).not.toThrow()
  })
})

describe('the text of Copy report', () => {
  const parts = { name: 'anna', number: 6, step: 'Train', app: 'RulZ AI Trainer' }
  const report = { step: 'train', attempt: 2, error: 'No room left.', log: ['a', 'b'], logCut: false, logState: 'ok' as const, runner: ['r'] }
  it('has the workflow, the step, the app, the attempt, the error, the log and the runner\'s lines', () => {
    expect(reportText(parts, report)).toBe(
      "Workflow: anna\nStep 6: Train\nApp: RulZ AI Trainer\nAttempt: 2\n\nError\nNo room left.\n\nThe step's log\na\nb\n\nThe runner's own lines\nr"
    )
  })
  it('says what is not there', () => {
    const t = reportText(parts, { ...report, error: null, log: [], logState: 'none', runner: [] })
    expect(t).toContain('No error was written down.')
    expect(t).toContain('No log for this step.')
    expect(t).not.toContain('runner')
    expect(reportText(parts, { ...report, log: [], logState: 'unreadable' })).toContain('The log cannot be read.')
    expect(reportText(parts, { ...report, logCut: true })).toContain('earlier lines left out')
  })
})
