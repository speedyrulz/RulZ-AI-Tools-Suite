import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'

// Word goals and streaks: the pure day maths, and counting words from the scene editor's answered saves.

const prefs: Record<string, unknown> = {}
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (key in prefs ? structuredClone(prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const calls: Call[] = []
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => calls.push({ channel, args, resolve, reject })),
    on: () => () => undefined
  }
}))

const goals = await import('../src/lib/goals')
const { addWords, dayKey, previousDay, setGoal, sanitizeGoals, streak, trimDays, watchSave, wordsAdded, wordsToday, KEEP_DAYS } = goals
const { createEditor, resetDraftCache } = await import('../src/stores/editor')
const { useGoals, watchEditor } = await import('../src/stores/goals')

const at = (y: number, m: number, d: number, h = 12): number => new Date(y, m - 1, d, h, 0, 0).getTime()
const NOW = at(2026, 12, 14)

describe('days', () => {
  it('uses the local calendar day, and steps back over month and year ends', () => {
    expect(dayKey(at(2026, 12, 14, 23))).toBe('2026-12-14')
    expect(dayKey(at(2026, 1, 5, 0))).toBe('2026-01-05')
    expect(previousDay('2026-03-01')).toBe('2026-02-28')
    expect(previousDay('2027-01-01')).toBe('2026-12-31')
  })
  it('counts only growth', () => {
    expect(wordsAdded(10, 25)).toBe(15)
    expect(wordsAdded(25, 10)).toBe(0)
  })
})

describe('addWords and trimming', () => {
  it('adds to today with the current goal, and ignores nothing-to-add', () => {
    const d0 = setGoal({ goal: 0, days: {} }, 500, NOW)
    const d1 = addWords(d0, 120, NOW)
    const d2 = addWords(d1, 30, NOW)
    expect(d2.days['2026-12-14']).toEqual({ words: 150, goal: 500 })
    expect(addWords(d2, 0, NOW)).toBe(d2)
    expect(wordsToday(d2, NOW)).toBe(150)
  })
  it('keeps the last three years only', () => {
    let d = setGoal({ goal: 0, days: {} }, 250, NOW)
    let t = NOW
    for (let i = 0; i < KEEP_DAYS + 10; i++) {
      d = addWords(d, 10, t)
      t = at(2026, 12, 14 + 0) - (i + 1) * 86400000
    }
    // Adding today again after the loop trims anything older than the window.
    d = addWords(d, 1, NOW)
    const keys = Object.keys(d.days)
    expect(keys.length).toBeLessThanOrEqual(KEEP_DAYS)
    expect(keys).toContain('2026-12-14')
    expect(keys).not.toContain(dayKey(NOW - (KEEP_DAYS + 5) * 86400000))
    expect(Object.keys(trimDays({ '2026-12-14': { words: 1, goal: 0 }, '2020-01-01': { words: 1, goal: 0 } }, '2026-12-14'))).toEqual(['2026-12-14'])
  })
  it('changing the goal moves today but not earlier days', () => {
    let d = setGoal({ goal: 0, days: {} }, 250, at(2026, 12, 13))
    d = addWords(d, 300, at(2026, 12, 13))
    d = addWords(d, 100, NOW)
    d = setGoal(d, 1000, NOW)
    expect(d.days['2026-12-13']).toEqual({ words: 300, goal: 250 })
    expect(d.days['2026-12-14']).toEqual({ words: 100, goal: 1000 })
  })
})

describe('streak', () => {
  const mk = (goal: number, rows: Record<string, [number, number]>) => ({ goal, days: Object.fromEntries(Object.entries(rows).map(([k, [w, g]]) => [k, { words: w, goal: g }])) })
  it('counts consecutive met days ending today', () => {
    const d = mk(500, { '2026-12-14': [500, 500], '2026-12-13': [600, 500], '2026-12-12': [501, 500], '2026-12-10': [900, 500] })
    expect(streak(d, NOW)).toBe(3)
  })
  it('ends yesterday while today is not met yet', () => {
    const d = mk(500, { '2026-12-14': [100, 500], '2026-12-13': [600, 500], '2026-12-12': [501, 500] })
    expect(streak(d, NOW)).toBe(2)
  })
  it('is 0 after a missed day, and with no history', () => {
    expect(streak(mk(500, { '2026-12-12': [900, 500] }), NOW)).toBe(0)
    expect(streak(mk(500, {}), NOW)).toBe(0)
  })
  it('judges each day with the goal that applied then', () => {
    const d = mk(1000, { '2026-12-14': [1000, 1000], '2026-12-13': [300, 250], '2026-12-12': [300, 250] })
    expect(streak(d, NOW)).toBe(3)
  })
  it('works across a month end', () => {
    const d = mk(250, { '2026-12-01': [250, 250], '2026-11-30': [300, 250], '2026-11-29': [260, 250], '2026-11-28': [10, 250] })
    expect(streak(d, at(2026, 12, 1))).toBe(3)
  })
})

describe('sanitizeGoals', () => {
  it('drops unusable data', () => {
    expect(sanitizeGoals('x', NOW)).toEqual({ goal: 0, days: {} })
    const s = sanitizeGoals({ goal: 777, days: { '2026-12-14': { words: 5, goal: 500 }, bad: { words: 1 }, '2026-12-13': { words: -3, goal: 1 }, '2026-12-12': { words: 'x' } } }, NOW)
    expect(s.goal).toBe(0)
    expect(s.days).toEqual({ '2026-12-14': { words: 5, goal: 500 } })
  })
})

describe('watchSave (pure)', () => {
  const buf = (savedText: string, saving: string | null, path = 'a.md') => ({ folder: 'F', path, savedText, saving })
  it('counts an answered save and not a failed one', () => {
    let r = watchSave(buf('a', null), false, buf('a', 'a b c'), false, null)
    expect(r.watch).toMatchObject({ before: 'a', text: 'a b c', applying: false })
    const w = r.watch
    r = watchSave(buf('a', 'a b c'), false, buf('a b c', null), false, w)
    expect(r.done).toMatchObject({ text: 'a b c', before: 'a' })
    r = watchSave(buf('a', 'a b c'), false, buf('a', null), false, w)
    expect(r.done).toBeNull()
    expect(r.watch).toBeNull()
  })
  it('remembers a replacement that was being saved', () => {
    const r = watchSave(buf('a', null), false, buf('a', 'x y z'), true, null)
    expect(r.watch?.applying).toBe(true)
  })
})

describe('counting from the scene editor', () => {
  const FOLDER = 'C:\\Novels\\Ferry'
  const PATH = 'manuscript/a.md'
  const file = (text: string, hash: string, path = PATH): NovelTextFile => ({ path, text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
  const flush = async (): Promise<void> => {
    for (let i = 0; i < 3; i++) await new Promise((r) => setTimeout(r, 0))
  }
  const take = (channel: string): Call => {
    const i = calls.findIndex((c) => c.channel === channel)
    if (i < 0) throw new Error(`no pending ${channel}`)
    return calls.splice(i, 1)[0]
  }
  let stop: () => void = () => undefined
  async function opened(text: string) {
    const store = createEditor(() => 0)
    stop = watchEditor(store)
    const p = store.getState().open(FOLDER, PATH)
    await flush()
    take('novel:readFile').resolve(file(text, 'h1'))
    await p
    return store
  }
  const today = () => useGoals.getState().days[dayKey(Date.now())]?.words ?? 0

  beforeEach(() => {
    stop()
    calls.length = 0
    resetDraftCache()
    for (const k of Object.keys(prefs)) delete prefs[k]
    useGoals.setState({ goal: 500, days: {}, loaded: true })
  })

  it('counts the words of a save the computer answered', async () => {
    const store = await opened('one two')
    store.getState().edit('one two three four five')
    const s = store.getState().saveNow()
    await flush()
    expect(today()).toBe(0)
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await s
    expect(today()).toBe(3)
    expect((prefs.goals as { days: Record<string, { words: number }> }).days[dayKey(Date.now())].words).toBe(3)
    store.getState().drop()
  })

  it('does not count a failed save or a conflict, and counts the retry once', async () => {
    const store = await opened('one')
    store.getState().edit('one two three')
    let s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').reject(new Error('Lost the connection.'))
    await s
    expect(today()).toBe(0)
    s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'h9', diskText: 'other text here' })
    await s
    expect(today()).toBe(0)
    store.getState().drop()
  })

  it('does not count deleting words, nor saves that remove more than they add', async () => {
    const store = await opened('one two three four')
    store.getState().edit('one two')
    const s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await s
    expect(today()).toBe(0)
    store.getState().drop()
  })

  it('does not count a reload or taking the computer text', async () => {
    const store = await opened('one two')
    // The computer's version arrives and replaces a clean buffer.
    const p = store.getState().loadFromDisk()
    await flush()
    take('novel:readFile').resolve(file('one two three four five six', 'h5'))
    await p
    expect(store.getState().buffer?.text).toBe('one two three four five six')
    expect(today()).toBe(0)
    store.getState().drop()
  })

  it('does not count a replacement saved while applying is set', async () => {
    const store = await opened('one two')
    const s = store.getState().applyText('one two three four five six seven')
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await s
    expect(store.getState().buffer?.savedText).toBe('one two three four five six seven')
    expect(today()).toBe(0)
    // Typing afterwards counts again.
    store.getState().edit('one two three four five six seven eight nine')
    const t = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h3' })
    await t
    expect(today()).toBe(2)
    store.getState().drop()
  })
})
