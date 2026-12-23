import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'
import { canRedo, canUndo, emptyHistory, GROUP_MS, HISTORY_CHARS, HISTORY_MAX, recordStep, recordTyping, redoStep, undoStep, type History } from '../src/lib/undo'

const prefs: Record<string, unknown> = {}
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (key in prefs ? structuredClone(prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => void (prefs[key] = structuredClone(value))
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

const { createEditor, resetDraftCache } = await import('../src/stores/editor')

const FOLDER = 'C:\\Novels\\Ferry'
const PATH = 'manuscript/a.md'
const file = (text: string, hash: string, path = PATH): NovelTextFile => ({ path, text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const take = (channel: string): Call => {
  const i = calls.findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return calls.splice(i, 1)[0]
}

beforeEach(() => {
  calls.length = 0
  resetDraftCache()
  for (const k of Object.keys(prefs)) delete prefs[k]
  vi.useRealTimers()
})

describe('undo history (pure)', () => {
  it('groups typing until a pause of one second', () => {
    let h: History = emptyHistory
    h = recordTyping(h, 'a', 'ab', 0)
    h = recordTyping(h, 'ab', 'abc', 500)
    h = recordTyping(h, 'abc', 'abcd', 500 + GROUP_MS - 1)
    expect(h.past).toEqual(['a'])
    h = recordTyping(h, 'abcd', 'abcde', 500 + GROUP_MS - 1 + GROUP_MS)
    expect(h.past).toEqual(['a', 'abcd'])
  })

  it('makes a step its own and starts a new group after it', () => {
    let h = recordTyping(emptyHistory, 'a', 'ab', 0)
    h = recordStep(h, 'ab', 'AI')
    h = recordTyping(h, 'AI', 'AIx', 10)
    expect(h.past).toEqual(['a', 'ab', 'AI'])
  })

  it('undoes and redoes, and a new edit clears redo', () => {
    let h = recordStep(emptyHistory, 'a', 'b')
    h = recordStep(h, 'b', 'c')
    const u = undoStep(h, 'c')!
    expect(u.text).toBe('b')
    expect(canRedo(u.history)).toBe(true)
    const r = redoStep(u.history, 'b')!
    expect(r.text).toBe('c')
    expect(r.history.past).toEqual(['a', 'b'])
    const again = undoStep(r.history, 'c')!
    expect(recordTyping(again.history, 'b', 'bz', 99999).future).toEqual([])
    expect(undoStep(emptyHistory, 'x')).toBeNull()
    expect(redoStep(emptyHistory, 'x')).toBeNull()
    expect(canUndo(emptyHistory)).toBe(false)
  })

  it('keeps at most 100 steps, dropping the oldest', () => {
    let h: History = emptyHistory
    for (let i = 0; i < HISTORY_MAX + 20; i++) h = recordStep(h, `t${i}`, `t${i + 1}`)
    expect(h.past).toHaveLength(HISTORY_MAX)
    expect(h.past[0]).toBe('t20')
    expect(h.past[HISTORY_MAX - 1]).toBe(`t${HISTORY_MAX + 19}`)
  })
})

describe('undo in the editor store', () => {
  async function opened(text = 'Disk text.', hash = 'h1') {
    let clock = 0
    const store = createEditor(() => clock)
    const p = store.getState().open(FOLDER, PATH)
    await flush()
    take('novel:readFile').resolve(file(text, hash))
    await p
    return { store, tick: (ms: number) => (clock += ms) }
  }

  it('groups typing, undoes and redoes through the autosave', async () => {
    const { store, tick } = await opened('A')
    const s = store.getState()
    s.edit('AB')
    s.edit('ABC')
    tick(2000)
    s.edit('ABCD')
    expect(store.getState().canUndo).toBe(true)
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('ABC')
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('A')
    expect(store.getState().canUndo).toBe(false)
    expect(store.getState().canRedo).toBe(true)
    store.getState().redo()
    expect(store.getState().buffer?.text).toBe('ABC')
    // A new edit after an undo clears redo.
    store.getState().undo()
    store.getState().edit('Z')
    expect(store.getState().canRedo).toBe(false)
    // The undone text is saved like any edit.
    await flush()
    const save = store.getState().saveNow()
    await flush()
    expect((take('novel:saveFile').args[0] as { text: string }).text).toBe('Z')
    void save
  })

  it('undoes an accepted text and schedules a save of the old text', async () => {
    const { store } = await opened('Old.', 'h1')
    const accept = store.getState().applyText('AI text.')
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    expect(await accept).toBe(true)
    expect(store.getState().canUndo).toBe(true)
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('Old.')
    // Dirty again against the saved AI text, so an autosave is pending.
    expect(store.getState().buffer?.savedText).toBe('AI text.')
    const save = store.getState().saveNow()
    await flush()
    const req = take('novel:saveFile')
    expect((req.args[0] as { text: string; baseHash: string }).text).toBe('Old.')
    expect((req.args[0] as { baseHash: string }).baseHash).toBe('h2')
    req.resolve({ ok: true, hash: 'h3' })
    await save
    store.getState().redo()
    expect(store.getState().buffer?.text).toBe('AI text.')
  })

  it('leaves no step behind when an accept fails and rolls back', async () => {
    const { store } = await opened('Old.', 'h1')
    const accept = store.getState().applyText('AI text.')
    await flush()
    take('novel:saveFile').reject(new Error('offline'))
    expect(await accept).toBe(false)
    expect(store.getState().buffer?.text).toBe('Old.')
    expect(store.getState().canUndo).toBe(false)
    expect(store.getState().canRedo).toBe(false)
    // The lost save leaves a retry timer: let go so it cannot fire into another test.
    store.getState().drop()
  })

  it('sends the undone text when the file is left while a save of the typed text is in flight', async () => {
    const { store } = await opened('A', 'h1')
    store.getState().edit('AB')
    const save = store.getState().saveNow()
    await flush()
    const first = take('novel:saveFile')
    expect((first.args[0] as { text: string }).text).toBe('AB')
    // Undo back to the saved text: the buffer reads clean, but the computer is about to hold 'AB'.
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('A')
    const left = store.getState().leave()
    await flush()
    first.resolve({ ok: true, hash: 'h2' })
    await save
    await flush()
    const second = take('novel:saveFile')
    expect((second.args[0] as { text: string }).text).toBe('A')
    second.resolve({ ok: true, hash: 'h3' })
    expect(await left).toBe(true)
  })

  it('does nothing while the file is in conflict', async () => {
    const { store } = await opened('Old.', 'h1')
    store.getState().edit('Old. More.')
    const save = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'hx', diskText: 'Other.' })
    await save
    expect(store.getState().buffer?.conflict).not.toBeNull()
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('Old. More.')
  })

  it('clears the history when the computer text is taken, and when another file opens', async () => {
    const { store } = await opened('Old.', 'h1')
    store.getState().edit('Old. More.')
    const save = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'hx', diskText: 'Other.' })
    await save
    store.getState().useDisk()
    expect(store.getState().buffer?.text).toBe('Other.')
    expect(store.getState().canUndo).toBe(false)

    store.getState().edit('Other. Typed.')
    expect(store.getState().canUndo).toBe(true)
    const left = store.getState().leave()
    await flush()
    const s2 = take('novel:saveFile')
    s2.resolve({ ok: true, hash: 'h9' })
    await left
    expect(store.getState().canUndo).toBe(false)
    const again = store.getState().open(FOLDER, 'manuscript/b.md')
    await flush()
    take('novel:readFile').resolve(file('B.', 'hb', 'manuscript/b.md'))
    await again
    expect(store.getState().canUndo).toBe(false)
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('B.')
  })
})

describe('the size of the history', () => {
  it('drops the oldest steps of a very long text, and never the last one', () => {
    const text = (n: number): string => String(n).padEnd(HISTORY_CHARS / 4, '.')
    let hist = emptyHistory
    for (let i = 0; i < 10; i++) hist = recordStep(hist, text(i), text(i + 1))
    expect(hist.past).toHaveLength(4)
    expect(undoStep(hist, text(10))!.text).toBe(text(9))
    const huge = 'x'.repeat(HISTORY_CHARS + 1)
    hist = recordStep(hist, huge, 'Short.')
    expect(hist.past).toEqual([huge])
    hist = recordStep(hist, 'Short.', 'Other.')
    expect(hist.past).toEqual(['Short.'])
  })
})
