import { beforeEach, describe, expect, it, vi } from 'vitest'

// Saved instructions and retry notes: kept through a restart, never written over when they could not be read.

const h = vi.hoisted(() => ({ prefs: {} as Record<string, unknown>, failRead: false, failWrite: false, writes: 0, toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void, check?: (v: unknown) => { value: unknown }) => {
    if (h.failRead) {
      onTrouble?.('failed')
      return fallback
    }
    if (!(key in h.prefs)) return fallback
    const v = structuredClone(h.prefs[key])
    return check ? check(v).value : v
  },
  savePref: async (key: string, value: unknown) => {
    if (h.failWrite) return false
    h.writes++
    h.prefs[key] = structuredClone(value)
    return true
  }
}))

const { addToNote, sanitizeSaved } = await import('../src/lib/savedNotes')

async function start() {
  vi.resetModules()
  const { useSavedNotes } = await import('../src/stores/savedNotes')
  await useSavedNotes.getState().ready()
  return {
    store: useSavedNotes,
    s: () => useSavedNotes.getState(),
    texts: () => useSavedNotes.getState().notes.map((n) => n.text),
    flush: () => useSavedNotes.getState().flush()
  }
}
const stored = () => h.prefs.savedNotes as { notes: { id: string; text: string }[]; drafts: Record<string, string> }

beforeEach(() => {
  h.prefs = {}
  h.failRead = false
  h.failWrite = false
  h.writes = 0
  h.toast.error.mockClear()
})

describe('a chip', () => {
  it('adds to the note and never removes typed text', () => {
    expect(addToNote('', 'Shorter.')).toBe('Shorter.')
    expect(addToNote('My note', 'Shorter.')).toBe('My note\nShorter.')
    expect(addToNote('My note\n', 'Shorter.')).toBe('My note\nShorter.')
    expect(addToNote('My note ', 'Shorter.')).toBe('My note Shorter.')
    for (const note of ['  x', 'x\n\n', 'x. ']) expect(addToNote(note, 'y').startsWith(note)).toBe(true)
  })
})

describe('the list', () => {
  it('adds, edits and deletes, and is there after a restart', async () => {
    const a = await start()
    a.s().add('  Shorter.  ')
    a.s().add('Darker.')
    a.s().add('Shorter.')
    a.s().add('   ')
    expect(a.texts()).toEqual(['Shorter.', 'Darker.'])
    a.s().update(a.s().notes[0].id, 'Much shorter.')
    a.s().update(a.s().notes[1].id, ' ')
    a.s().remove(a.s().notes[1].id)
    await a.flush()
    const b = await start()
    expect(b.texts()).toEqual(['Much shorter.'])
  })
  it('keeps drafts through a restart', async () => {
    const a = await start()
    a.s().setDraft('retry:x', 'typed')
    await a.flush()
    const b = await start()
    expect(b.s().drafts['retry:x']).toBe('typed')
    b.s().setDraft('retry:x', undefined)
    await b.flush()
    expect(stored().drafts).toEqual({})
  })
  it('a failed read never writes over the stored list, and what was added joins it later', async () => {
    h.prefs.savedNotes = { notes: [{ id: '1', text: 'Old.' }], drafts: { k: 'd' } }
    h.failRead = true
    const a = await start()
    expect(a.s().unread).toBe(true)
    a.s().add('New.')
    await a.flush()
    expect(h.writes).toBe(0)
    expect(stored().notes).toEqual([{ id: '1', text: 'Old.' }])
    h.failRead = false
    await a.flush()
    expect(a.s().unread).toBe(false)
    expect(stored().notes.map((n) => n.text)).toEqual(['Old.', 'New.'])
    expect(stored().drafts).toEqual({ k: 'd' })
  })
  it('a draft dropped before the read stays dropped', async () => {
    h.prefs.savedNotes = { notes: [], drafts: { k: 'd' } }
    h.failRead = true
    const a = await start()
    a.s().setDraft('k', undefined)
    h.failRead = false
    await a.flush()
    expect(stored().drafts).toEqual({})
  })
  it('a half-typed instruction that could not be read is not lost to what is typed since', async () => {
    h.prefs.savedNotes = { notes: [], drafts: { new: 'Half typed' } }
    h.failRead = true
    const a = await start()
    a.s().setDraft('new', 'x')
    a.s().add('x')
    a.s().setDraft('new', undefined)
    h.failRead = false
    await a.flush()
    expect(stored().notes.map((n) => n.text)).toEqual(['x'])
    expect(stored().drafts).toEqual({ new: 'Half typed' })
  })
  it('a failed write is said once and tried again', async () => {
    const a = await start()
    h.failWrite = true
    a.s().add('One.')
    await a.flush()
    await a.flush()
    expect(h.toast.error).toHaveBeenCalledTimes(1)
    h.failWrite = false
    await a.flush()
    expect(stored().notes.map((n) => n.text)).toEqual(['One.'])
  })
  it('lets only the oldest retry notes go', async () => {
    const a = await start()
    a.s().setDraft('new', 'typing')
    for (let i = 0; i < 70; i++) a.s().setDraft(`retry:${i}`, 'n')
    const keys = Object.keys(a.s().drafts)
    expect(keys).toHaveLength(61)
    expect(keys).toContain('new')
    expect(keys).not.toContain('retry:9')
    expect(keys).toContain('retry:10')
  })
  it('drops what is not usable', () => {
    expect(sanitizeSaved({ notes: [{ id: '1', text: 'a' }, { id: 2 }], drafts: { a: 'b', c: 3 } })).toEqual({ value: { notes: [{ id: '1', text: 'a' }], drafts: { a: 'b' } }, sound: false })
    expect(sanitizeSaved(null).sound).toBe(false)
  })
})
