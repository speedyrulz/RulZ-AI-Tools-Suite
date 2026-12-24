import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Computer } from '../src/lib/computers'
import { fromSaved, toSaved, withoutComputers } from '../src/lib/savedDrafts'

// Unsent drafts kept on the phone: the real composer and link stores, with the phone's storage and the connection replaced.

const prefs = new Map<string, unknown>()
/** A read of the drafts waits for this, when set. */
let readGate: Promise<void> | null = null

vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (prefs.has(key) ? structuredClone(prefs.get(key)) : fallback),
  loadPrefKept: async (key: string, fallback: unknown) => {
    await readGate
    return prefs.has(key) ? structuredClone(prefs.get(key)) : fallback
  },
  savePref: async (key: string, value: unknown) => void prefs.set(key, structuredClone(value)),
  deviceName: async () => 'Pixel'
}))
vi.mock('../src/lib/remote', () => ({
  link: { state: { kind: 'idle' }, target: null, onState: () => () => undefined, connect() {}, hold() {}, disconnect() {}, setDevice() {} }
}))

const pc = (id: string): Computer => ({ id, name: id, host: `100.0.0.${id.length}`, port: 7420, token: 't', slot: 0 })
const P = 'C:\\Proj'
const key = (computer: string, path = P): string => `${computer}|${path.toLowerCase()}`
const stored = (): Record<string, { text: string; question?: string }> => (prefs.get('composerDrafts') ?? {}) as never

/** The app started afresh: the drafts load, then the computers. */
async function start(loadDrafts = true) {
  vi.resetModules()
  const composer = await import('../src/stores/composer')
  const { useLink } = await import('../src/stores/link')
  if (loadDrafts) {
    await composer.useComposer.getState().load()
    await useLink.getState().load()
  }
  return { ...composer, useLink, c: () => composer.useComposer.getState() }
}

beforeEach(() => {
  vi.useFakeTimers()
  prefs.clear()
  prefs.set('computers', [pc('a'), pc('bb')])
  prefs.set('currentComputer', 'a')
  readGate = null
})
afterEach(() => vi.useRealTimers())

describe('a draft survives the app being closed', () => {
  it('for its own computer and project, 400 ms after typing', async () => {
    const one = await start()
    one.c().setDraft(P, 'half a mes')
    vi.advanceTimersByTime(399)
    expect(stored()).toEqual({})
    vi.advanceTimersByTime(1)
    expect(stored()).toEqual({ [key('a')]: { text: 'half a mes' } })
    const two = await start()
    expect(two.draftOf(P)).toBe('half a mes')
    expect(two.draftOf('C:\\Other')).toBe('')
    two.useLink.getState().select('bb')
    expect(two.draftOf(P)).toBe('')
  })

  it('as the answer to its question only', async () => {
    const one = await start()
    one.c().setDraft(P, 'yes, blue', 'q1')
    one.flushDrafts()
    expect(stored()[key('a')]).toEqual({ text: 'yes, blue', question: 'q1' })

    const same = await start()
    same.c().dropOldAnswer(P, 'q1')
    expect(same.draftOf(P)).toBe('yes, blue')

    const other = await start()
    other.c().dropOldAnswer(P, 'q2')
    expect(other.draftOf(P)).toBe('')
    expect(stored()).toEqual({})

    prefs.set('composerDrafts', { [key('a')]: { text: 'yes, blue', question: 'q1' } })
    const later = await start() // no question open at first: it shows as an ordinary draft
    expect(later.draftOf(P)).toBe('yes, blue')
    later.c().dropOldAnswer(P, 'q2')
    expect(later.draftOf(P)).toBe('')
  })

  it('and ordinary text begun before a question is not dropped by one', async () => {
    const one = await start()
    one.c().setDraft(P, 'add a dark mode')
    one.flushDrafts()
    const two = await start()
    two.c().dropOldAnswer(P, 'q1')
    expect(two.draftOf(P)).toBe('add a dark mode')
  })
})

describe('when it is saved', () => {
  it('removes a sent or cleared draft at once', async () => {
    const one = await start()
    one.c().setDraft(P, 'send me')
    one.flushDrafts()
    one.c().setDraft(P, '')
    expect(stored()).toEqual({})
    one.c().setDraft(P, 'an answer', 'q1')
    one.flushDrafts()
    one.c().dropOldAnswer(P, 'q2')
    expect(stored()).toEqual({})
  })

  it('saves what was typed a moment before the app leaves the front', async () => {
    const one = await start()
    one.c().setDraft(P, 'quick')
    one.flushDrafts()
    expect(stored()[key('a')]).toEqual({ text: 'quick' })
    prefs.delete('composerDrafts')
    one.flushDrafts() // nothing waiting: nothing written
    expect(prefs.has('composerDrafts')).toBe(false)
  })

  it('writes nothing before the saved drafts have loaded, and what was typed meanwhile wins', async () => {
    prefs.set('composerDrafts', { [key('a')]: { text: 'old answer', question: 'q1' }, [key('bb')]: { text: 'other' } })
    prefs.set('currentComputer', 'a')
    let open = (): void => undefined
    readGate = new Promise((r) => (open = r))
    const one = await start(false)
    await one.useLink.getState().load()
    const loading = one.c().load()
    one.c().setDraft(P, 'newer')
    one.flushDrafts()
    vi.advanceTimersByTime(5000)
    expect(stored()[key('a')]).toEqual({ text: 'old answer', question: 'q1' })
    open()
    await loading
    expect(one.draftOf(P)).toBe('newer')
    expect(one.c().draftFor).toEqual({})
    vi.advanceTimersByTime(400)
    expect(stored()).toEqual({ [key('a')]: { text: 'newer' }, [key('bb')]: { text: 'other' } })
  })
})

describe('storage that can not be read at start', () => {
  it('is not written over: the drafts are there again next time', async () => {
    prefs.set('composerDrafts', { [key('a')]: { text: 'precious' } })
    readGate = Promise.reject(new Error('storage is busy'))
    const one = await start()
    one.c().setDraft(P, 'typed now')
    one.flushDrafts()
    vi.advanceTimersByTime(1000)
    one.c().setDraft(P, '')
    expect(stored()).toEqual({ [key('a')]: { text: 'precious' } })
    readGate = null
    expect((await start()).draftOf(P)).toBe('precious')
  })
})

describe('forgetting a computer', () => {
  beforeEach(() => {
    prefs.set('composerDrafts', { [key('a')]: { text: 'on a' }, [key('bb')]: { text: 'on bb', question: 'q' } })
  })

  it('removes only its drafts, also when it is not the one on screen', async () => {
    const one = await start()
    await one.useLink.getState().remove('bb')
    expect(stored()).toEqual({ [key('a')]: { text: 'on a' } })
    expect(one.c().drafts).toEqual({ [key('a')]: 'on a' })
    expect(one.c().draftFor).toEqual({})
  })

  it('does not happen for a list of computers that could not be read', async () => {
    prefs.delete('computers') // the list comes back empty
    prefs.delete('currentComputer')
    const one = await start()
    expect(one.useLink.getState().computers).toEqual([])
    one.c().setDraft(P, 'typed with no computer chosen')
    one.flushDrafts()
    expect(Object.keys(stored())).toEqual([key('a'), key('bb')])
  })
})

describe('what is kept', () => {
  it('leaves out text typed with no computer chosen', () => {
    expect(toSaved({ drafts: { 'c:\\p': 'x', 'a|c:\\p': 'y' }, draftFor: {} })).toEqual({ 'a|c:\\p': { text: 'y' } })
  })

  it('gives no drafts for damaged data, and no error', () => {
    for (const raw of [null, undefined, 3, 'x', [], [{ text: 'x' }]]) expect(fromSaved(raw)).toEqual({ drafts: {}, draftFor: {} })
    expect(fromSaved({ 'a|p': null, 'a|q': 'text', 'a|r': { text: 5 }, 'a|s': { text: 'answer', question: 7 }, nokey: { text: 'x' }, 'a|t': { text: 'kept' } })).toEqual({
      drafts: { 'a|t': 'kept' },
      draftFor: {}
    })
  })

  it('is the same object when a forgotten computer had no drafts', () => {
    const state = { drafts: { 'a|p': 'x' }, draftFor: {} }
    expect(withoutComputers(state, ['b'])).toBe(state)
  })

  it('loads damaged stored data as nothing', async () => {
    prefs.set('composerDrafts', 'nonsense')
    const one = await start()
    expect(one.c().drafts).toEqual({})
  })
})
