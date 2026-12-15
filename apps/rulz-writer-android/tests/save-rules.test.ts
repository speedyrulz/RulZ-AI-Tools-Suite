import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'

// Save rules, round 3: (1) an operation that waited checks it still owns the editor before it reads, sends or sets
// anything; (2) a buffer that holds something the computer has not confirmed (mustKeep) keeps its draft and is never
// replaced by an automatic reload. One test per review finding.

const prefs: Record<string, unknown> = {}
/** The drafts map the editor holds in memory (what a kill leaves behind once the debounced write ran). */
let liveDrafts: Record<string, { text: string; baseHash: string }> | null = null
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => {
    const v = key in prefs ? structuredClone(prefs[key]) : fallback
    if (key === 'drafts') liveDrafts = v as typeof liveDrafts
    return v
  },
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

const editorModule = await import('../src/stores/editor')
const { createEditor, resetDraftCache } = editorModule
const autosave = await import('../src/lib/autosave')
const { afterSave, draftKey, edit, loadBuffer, saving } = autosave

const FOLDER = 'C:\\Novels\\Ferry'
const PATH = 'manuscript/a.md'
const PATH2 = 'manuscript/b.md'
const file = (text: string, hash: string, path = PATH): NovelTextFile => ({ path, text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
const flush = async (): Promise<void> => {
  for (let i = 0; i < 3; i++) await new Promise((r) => setTimeout(r, 0))
}
const take = (channel: string): Call => {
  const i = calls.findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return calls.splice(i, 1)[0]
}
const pending = (channel: string): Call[] => calls.filter((c) => c.channel === channel)
type SaveArgs = { text: string; baseHash: string; snapshot?: boolean }
const sent = (c: Call): SaveArgs => c.args[0] as SaveArgs
const draftOf = (path = PATH) => liveDrafts?.[draftKey(FOLDER, path, 'pc1')]

beforeEach(() => {
  calls.length = 0
  resetDraftCache()
  liveDrafts = null
  for (const k of Object.keys(prefs)) delete prefs[k]
  vi.useRealTimers()
})

async function opened(text = 'A', hash = 'h1') {
  const store = createEditor(() => 0)
  const p = store.getState().open(FOLDER, PATH)
  await flush()
  take('novel:readFile').resolve(file(text, hash))
  await p
  return store
}

describe('finding 1: an undo back to the saved text while the typed text is being saved', () => {
  it('keeps a draft of the undone text, and stores it again on the new base when the typed text lands', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    const first = take('novel:saveFile')
    expect(sent(first).text).toBe('AB')
    store.getState().undo()
    await flush()
    // The computer is about to hold AB: the phone's A is not on the computer, so its draft stays.
    expect(draftOf()).toMatchObject({ text: 'A', baseHash: 'h1' })
    first.resolve({ ok: true, hash: 'h2' })
    await s
    await flush()
    // AB landed and A is still to be sent: the draft is based on the new hash. The app is killed now.
    expect(draftOf()).toMatchObject({ text: 'A', baseHash: 'h2' })
    store.getState().drop()
  })
})

describe('finding 2: a conflict on a buffer that reads clean', () => {
  async function conflictedClean() {
    const store = await opened('A', 'h1')
    store.getState().edit('B')
    const s1 = store.getState().saveNow()
    await flush()
    const first = take('novel:saveFile')
    store.getState().undo()
    // The answer to B was lost; another writer's X is on the computer by now. (B itself there would be the owner's own
    // save, which is no conflict: see tests/offline-editor.test.ts.)
    first.reject(new Error('Lost the connection.'))
    await s1
    const s2 = store.getState().saveNow()
    await flush()
    const retry = take('novel:saveFile')
    expect(sent(retry)).toMatchObject({ text: 'A', baseHash: 'h1' })
    retry.resolve({ ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'X' })
    await s2
    expect(store.getState().buffer).toMatchObject({ text: 'A', savedText: 'A', unconfirmed: false, conflict: { diskText: 'X' } })
    return store
  }

  it('keeps the conflict and the draft through a reconnect', async () => {
    const store = await conflictedClean()
    void store.getState().resync()
    await flush()
    expect(pending('novel:readFile')).toHaveLength(0)
    expect(store.getState().buffer).toMatchObject({ text: 'A', conflict: { diskText: 'X' } })
    expect(draftOf()).toMatchObject({ text: 'A' })
    store.getState().drop()
  })

  it('keeps the conflict and the draft through a change event', async () => {
    const store = await conflictedClean()
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h3' })
    await flush()
    expect(pending('novel:readFile')).toHaveLength(0)
    expect(store.getState().buffer).toMatchObject({ text: 'A', conflict: { diskText: 'X' } })
    expect(draftOf()).toMatchObject({ text: 'A' })
    store.getState().drop()
  })
})

describe('a conflict whose disk text is the text that was sent', () => {
  it('counts as saved (pure)', () => {
    const b = saving(edit(loadBuffer(FOLDER, file('A', 'h1')), 'B'))
    const after = afterSave({ ...b, unconfirmed: true }, 'B', { ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'B' })
    expect(after).toMatchObject({ conflict: null, baseHash: 'h2', savedText: 'B', unconfirmed: false, error: null, saving: null })
  })

  it('shows no conflict sheet after a lost answer whose save landed', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('B')
    const s1 = store.getState().saveNow()
    await flush()
    take('novel:saveFile').reject(new Error('Lost the connection.'))
    await s1
    const s2 = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'B' })
    await s2
    expect(store.getState().buffer).toMatchObject({ text: 'B', savedText: 'B', baseHash: 'h2', conflict: null, unconfirmed: false })
    await flush()
    expect(draftOf()).toBeUndefined()
  })
})

describe('finding 3: an accept waiting behind a save, after drop and reopen', () => {
  it('sends the newer accept once; the outdated one sends nothing', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s0 = store.getState().saveNow()
    await flush()
    const original = take('novel:saveFile')
    const r1 = store.getState().applyText('R1')
    await flush()
    store.getState().drop()
    const reopen = store.getState().open(FOLDER, PATH)
    await flush()
    // The reopen reads only after the save in flight is answered, so no newer accept can start behind it.
    expect(pending('novel:readFile')).toHaveLength(0)
    original.resolve({ ok: true, hash: 'h2' })
    await s0
    await flush()
    // The outdated accept woke first and sent nothing (the scene it belonged to is gone).
    expect(pending('novel:saveFile')).toHaveLength(0)
    expect(await r1).toBe(false)
    take('novel:readFile').resolve(file('AB', 'h2'))
    expect(await reopen).toBe(true)
    expect(store.getState().offer).toBeNull()
    const r2 = store.getState().applyText('R2')
    await flush()
    const own = pending('novel:saveFile')
    expect(own).toHaveLength(1)
    expect(sent(own[0])).toMatchObject({ text: 'R2', baseHash: 'h2', snapshot: true })
    take('novel:saveFile').resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    await flush()
    // Refused: rolled back, never sent a second time.
    expect(pending('novel:saveFile')).toHaveLength(0)
    expect(await r2).toBe(false)
    expect(store.getState().buffer).toMatchObject({ text: 'AB', error: 'Disk full.' })
    expect(store.getState().applying).toBe(false)
  })
})

describe('found by the random sequences (seed 204): a save that fails while an accept waits behind it', () => {
  it('keeps the draft of the owner’s text, never of the AI text that is not saved yet', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    const typed = take('novel:saveFile')
    await flush()
    expect(draftOf()).toMatchObject({ text: 'AB' })
    const accept = store.getState().applyText('R')
    await flush()
    typed.reject(new Error('Lost the connection.'))
    await s
    await flush()
    // The accept's save is on its way now; the app is killed before it is answered.
    expect(pending('novel:saveFile').map((c) => sent(c).text)).toEqual(['R'])
    expect(draftOf()).toMatchObject({ text: 'AB', baseHash: 'h1' })
    store.getState().drop()
    take('novel:saveFile').reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
  })
})

describe('found by the random sequences (seed 14212): reopening while a save of the dropped scene is in flight', () => {
  it('reads the file only after that save is answered, so a draft that matches the read is really on the computer', async () => {
    const store = await opened('AB', 'h1')
    store.getState().edit('A')
    const s = store.getState().saveNow()
    await flush()
    const old = take('novel:saveFile')
    expect(sent(old)).toMatchObject({ text: 'A', baseHash: 'h1' })
    // The owner types the text back; the draft keeps it. Then the scene is dropped and opened again.
    store.getState().edit('AB')
    await flush()
    expect(draftOf()).toMatchObject({ text: 'AB' })
    store.getState().drop()
    const reopen = store.getState().open(FOLDER, PATH)
    await flush()
    // Had the read gone out now, the computer would answer AB (it has not applied the old save yet).
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('AB', 'h1'))
    }
    await flush()
    old.resolve({ ok: true, hash: 'h2' })
    await s
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('A', 'h2'))
    }
    expect(await reopen).toBe(true)
    // The computer's own change event for the old save arrives.
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('A', 'h2'))
    }
    await flush()
    const st = store.getState()
    const kept = st.offer?.draft.text === 'AB' || (st.buffer?.conflict && st.buffer.text === 'AB') || draftOf()?.text === 'AB'
    expect(kept).toBe(true)
    // What changed the file is the phone's own save of A: not somebody else's change.
    expect(st.offer).toMatchObject({ draft: { text: 'AB' }, fileChanged: false })
  })
})

describe('finding 4: a restore whose preliminary save outlives the scene', () => {
  it('restores nothing on the reopened scene', async () => {
    const store = await opened('Now.', 'h1')
    store.getState().edit('Now, edited.')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    const prelim = take('novel:saveFile')
    store.getState().drop()
    const reopen = store.getState().open(FOLDER, PATH)
    await flush()
    // The reopen reads only after the preliminary save is answered.
    expect(pending('novel:readFile')).toHaveLength(0)
    prelim.resolve({ ok: true, hash: 'h2' })
    await flush()
    // The restore woke first, found its scene gone, and sent nothing.
    expect(pending('novel:saveFile')).toHaveLength(0)
    expect(await restore).not.toBeNull()
    take('novel:readFile').resolve(file('Now, edited.', 'h2'))
    expect(await reopen).toBe(true)
    expect(store.getState().offer).toBeNull()
    await flush()
    expect(pending('novel:saveFile')).toHaveLength(0)
    expect(store.getState().buffer).toMatchObject({ text: 'Now, edited.', baseHash: 'h2' })
    expect(store.getState().canUndo).toBe(false)
  })

  it('refuses a second restore while the first is in its preliminary save, without a "could not be saved" message', async () => {
    const store = await opened('Now.', 'h1')
    store.getState().edit('Now, edited.')
    const first = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    let secondResult: string | null | undefined
    const second = store.getState().restoreVersion(PATH, 'Old.').then((r) => (secondResult = r))
    await flush()
    // Answered at once, before the first restore's save is answered.
    expect(secondResult).toBeTypeOf('string')
    expect(secondResult).not.toMatch(/could not be saved/)
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await flush()
    const req = take('novel:saveFile')
    expect(sent(req)).toMatchObject({ text: 'Old.', snapshot: true })
    req.resolve({ ok: true, hash: 'h3' })
    expect(await first).toBeNull()
    await second
    await flush()
    expect(pending('novel:saveFile')).toHaveLength(0)
  })
})

describe('finding 5: a draft offer while the computer changes the file', () => {
  it('keeps the draft until the owner answers', async () => {
    prefs.drafts = { [draftKey(FOLDER, PATH, 'pc1')]: { text: 'Draft.', baseHash: 'h1', savedAt: 1 } }
    const store = await opened('Disk.', 'h1')
    expect(store.getState().offer?.draft.text).toBe('Draft.')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('Changed.', 'h2'))
    }
    await flush()
    expect(store.getState().offer?.draft.text).toBe('Draft.')
    expect(draftOf()).toMatchObject({ text: 'Draft.' })
    // Restoring it never overwrites the changed file silently: it is sent on a base the computer no longer has.
    store.getState().restoreDraft()
    const s = store.getState().saveNow()
    await flush()
    const req = take('novel:saveFile')
    expect(sent(req)).toMatchObject({ text: 'Draft.', baseHash: 'h1' })
    req.resolve({ ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'Changed.' })
    await s
    expect(store.getState().buffer?.conflict).not.toBeNull()
  })
})

describe('finding 6: leaving a file whose save is in flight, then drop and open another', () => {
  it('leaves the newly opened file alone', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const left = store.getState().leave()
    await flush()
    const save = take('novel:saveFile')
    store.getState().drop()
    const other = store.getState().open(FOLDER, PATH2)
    await flush()
    // The open waits for the save in flight; the old leave wakes first and must not touch the opening file.
    expect(pending('novel:readFile')).toHaveLength(0)
    save.resolve({ ok: true, hash: 'h2' })
    expect(await left).toBe(true)
    await flush()
    expect(store.getState()).toMatchObject({ loading: true, leaving: false })
    take('novel:readFile').resolve(file('Other.', 'hb', PATH2))
    expect(await other).toBe(true)
    store.getState().edit('Other. Typed.')
    expect(store.getState().canUndo).toBe(true)
    await flush()
    expect(store.getState().buffer).toMatchObject({ path: PATH2, text: 'Other. Typed.' })
    expect(store.getState().canUndo).toBe(true)
    expect(store.getState().leaving).toBe(false)
    store.getState().drop()
  })

  it('clears the loading flag when it lets go of a file that was still opening', async () => {
    const store = createEditor(() => 0)
    const p = store.getState().open(FOLDER, PATH)
    await flush()
    expect(store.getState().loading).toBe(true)
    expect(await store.getState().leave()).toBe(true)
    expect(store.getState().loading).toBe(false)
    take('novel:readFile').resolve(file('A', 'h1'))
    expect(await p).toBe(false)
    expect(store.getState()).toMatchObject({ buffer: null, loading: false })
  })
})

describe('finding 7: a refresh that brings the same text', () => {
  it('keeps the undo history', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await s
    expect(store.getState().canUndo).toBe(true)
    const r = store.getState().resync()
    await flush()
    take('novel:readFile').resolve(file('AB', 'h2'))
    await r
    expect(store.getState().canUndo).toBe(true)
  })

  it('clears it when the refresh changes the text', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await s
    const r = store.getState().resync()
    await flush()
    take('novel:readFile').resolve(file('Theirs.', 'h3'))
    await r
    expect(store.getState().buffer?.text).toBe('Theirs.')
    expect(store.getState().canUndo).toBe(false)
  })
})

describe('the Undo and Redo buttons follow what undo and redo accept', () => {
  it('reports locked in every state where undo does nothing', async () => {
    const historyLocked = (editorModule as Record<string, unknown>).historyLocked as ((s: unknown) => boolean) | undefined
    expect(historyLocked).toBeTypeOf('function')
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    expect(historyLocked!(store.getState())).toBe(false)
    const b = store.getState().buffer!
    const locked = [
      { buffer: null },
      { buffer: { ...b, readOnly: true } },
      { buffer: { ...b, conflict: { diskHash: 'h9', diskText: 'X' } } },
      { offer: { draft: { text: 'D', baseHash: 'h1', savedAt: 1 }, fileChanged: false } },
      { leaving: true },
      { applying: true }
    ]
    const base = store.getState()
    for (const patch of locked) {
      store.setState({ ...base, ...patch })
      expect(historyLocked!(store.getState())).toBe(true)
      store.getState().undo()
      expect(store.getState().buffer?.text ?? null).toBe(patch.buffer === null ? null : (patch.buffer?.text ?? 'AB'))
    }
    store.setState(base)
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('A')
    store.getState().drop()
  })
})

// Round 4: what a restart would see (Preferences as written, not the drafts map in memory), refreshes that must not
// hide a change on the computer, and the replacement's loose ends.

/** The draft as written to Preferences (what survives the app being killed now). */
const persistedDraft = () => (prefs.drafts as Record<string, { text: string; baseHash: string }> | undefined)?.[draftKey(FOLDER, PATH, 'pc1')]

/** The app is killed now (nothing more reaches Preferences), then started again and opens the file the computer holds. */
async function restart(disk: string, hash: string) {
  resetDraftCache()
  calls.length = 0
  return opened(disk, hash)
}

describe('round 4, A: a draft that differs from what the computer is about to hold is written at once', () => {
  it('writes the text of an undo during a save in flight to Preferences without the debounce', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    const typed = take('novel:saveFile')
    expect(sent(typed).text).toBe('AB')
    store.getState().undo()
    await flush()
    // The computer writes AB; the app is killed before any debounced write.
    expect(persistedDraft()).toMatchObject({ text: 'A' })
    void s
    store.getState().drop()
    const again = await restart('AB', 'h2')
    expect(again.getState().offer).toMatchObject({ draft: { text: 'A' } })
  })

  it('writes the rolled-back text of a replacement whose save threw to Preferences without the debounce', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    // The computer wrote R, but the answer was lost.
    take('novel:saveFile').reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    await flush()
    expect(store.getState().buffer?.text).toBe('A')
    expect(persistedDraft()).toMatchObject({ text: 'A' })
    store.getState().drop()
    const again = await restart('R', 'h2')
    expect(again.getState().offer).toMatchObject({ draft: { text: 'A' } })
  })

  it('writes typing that differs from a save in flight to Preferences without the debounce', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s = store.getState().saveNow()
    await flush()
    const typed = take('novel:saveFile')
    store.getState().edit('ABC')
    await flush()
    expect(persistedDraft()).toMatchObject({ text: 'ABC' })
    store.getState().drop()
    typed.reject(new Error('Lost the connection.'))
    await s
  })

  it('keeps ordinary typing debounced', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    await flush()
    expect(persistedDraft()).toBeUndefined()
    store.getState().drop()
  })
})

describe('round 4, B: throwing a draft away while the computer changed the file', () => {
  it('reads the file again, so the editor shows what the computer holds', async () => {
    prefs.drafts = { [draftKey(FOLDER, PATH, 'pc1')]: { text: 'Draft.', baseHash: 'h1', savedAt: 1 } }
    const store = await opened('Disk.', 'h1')
    expect(store.getState().offer?.draft.text).toBe('Draft.')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    await flush()
    // The refresh is skipped while the offer waits for an answer.
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('Changed.', 'h2'))
    }
    await flush()
    expect(store.getState().buffer?.text).toBe('Disk.')
    store.getState().discardDraft()
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('Changed.', 'h2'))
    }
    await flush()
    expect(store.getState().offer).toBeNull()
    expect(store.getState().buffer).toMatchObject({ text: 'Changed.', savedText: 'Changed.', baseHash: 'h2', changedOnDisk: 'none' })
    store.getState().drop()
  })
})

describe('round 4, C: an undo back to the saved text while an automatic refresh reads the file', () => {
  it('still takes the computer’s changed text (never a clean buffer on an old hash)', async () => {
    const store = await opened('A', 'h1')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    await flush()
    const read = take('novel:readFile')
    store.getState().edit('AC')
    store.getState().undo()
    expect(store.getState().buffer).toMatchObject({ text: 'A', savedText: 'A' })
    read.resolve(file('B', 'h2'))
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('B', 'h2'))
    }
    await flush()
    const b = store.getState().buffer!
    const shown = (b.text === 'B' && b.baseHash === 'h2') || b.changedOnDisk === 'changed'
    expect(shown).toBe(true)
    expect(b).toMatchObject({ text: 'B', baseHash: 'h2' })
    store.getState().drop()
  })

  it('keeps typing that is still unsaved and shows the banner', async () => {
    const store = await opened('A', 'h1')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    await flush()
    const read = take('novel:readFile')
    store.getState().edit('AC')
    read.resolve(file('B', 'h2'))
    await flush()
    expect(store.getState().buffer).toMatchObject({ text: 'AC', baseHash: 'h1', changedOnDisk: 'changed' })
    store.getState().drop()
  })
})

describe('round 4, D1: a replacement that rolls back after Keep mine', () => {
  it('keeps the snapshot that Keep mine asked for', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('Mine.')
    const s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'h9', diskText: 'Theirs.' })
    await s
    expect(store.getState().buffer?.conflict).not.toBeNull()
    const kept = store.getState().keepMine()
    await flush()
    const mine = take('novel:saveFile')
    expect(sent(mine)).toMatchObject({ text: 'Mine.', baseHash: 'h9', snapshot: true })
    const accept = store.getState().applyText('R')
    await flush()
    // Keep mine's save is lost (not written); the replacement goes out next and is refused.
    mine.reject(new Error('Lost the connection.'))
    await kept
    await flush()
    const rep = take('novel:saveFile')
    expect(sent(rep)).toMatchObject({ text: 'R', baseHash: 'h9', snapshot: true })
    rep.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    expect(await accept).toBe(false)
    expect(store.getState().buffer).toMatchObject({ text: 'Mine.', snapshotNext: true })
    const retry = store.getState().saveNow()
    await flush()
    const again = take('novel:saveFile')
    expect(sent(again)).toMatchObject({ text: 'Mine.', baseHash: 'h9', snapshot: true })
    again.resolve({ ok: true, hash: 'h10' })
    await retry
    store.getState().drop()
  })

  it('asks for no second snapshot when Keep mine’s save landed before the replacement was taken back out', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('Mine.')
    const s = store.getState().saveNow()
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'h9', diskText: 'Theirs.' })
    await s
    const kept = store.getState().keepMine()
    await flush()
    const mine = take('novel:saveFile')
    const accept = store.getState().applyText('R')
    await flush()
    mine.resolve({ ok: true, hash: 'h10' })
    await kept
    await flush()
    const rep = take('novel:saveFile')
    // The replacement replaces Mine. on the computer: it asks for its own snapshot.
    expect(sent(rep)).toMatchObject({ text: 'R', baseHash: 'h10', snapshot: true })
    rep.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    expect(await accept).toBe(false)
    expect(store.getState().buffer).toMatchObject({ text: 'Mine.', savedText: 'Mine.', baseHash: 'h10', snapshotNext: false })
    store.getState().edit('Mine. More.')
    const next = store.getState().saveNow()
    await flush()
    const typed = take('novel:saveFile')
    expect(sent(typed).snapshot).toBeUndefined()
    typed.resolve({ ok: true, hash: 'h11' })
    await next
    store.getState().drop()
  })
})

describe('round 4, D2: a replacement equal to the saved text', () => {
  it('sends nothing, asks for no snapshot later and forgets the draft of the text it replaced', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    await flush()
    expect(draftOf()).toMatchObject({ text: 'AB' })
    expect(await store.getState().applyText('A')).toBe(true)
    await flush()
    expect(pending('novel:saveFile')).toHaveLength(0)
    expect(store.getState().buffer).toMatchObject({ text: 'A', savedText: 'A', snapshotNext: false })
    expect(draftOf()).toBeUndefined()
    // The next typing is an ordinary save.
    store.getState().edit('AC')
    const s = store.getState().saveNow()
    await flush()
    const req = take('novel:saveFile')
    expect(sent(req)).toMatchObject({ text: 'AC', baseHash: 'h1' })
    expect(sent(req).snapshot).toBeUndefined()
    req.resolve({ ok: true, hash: 'h2' })
    await s
    store.getState().drop()
  })
})

describe('round 4, D3: "Use the computer’s text" while a replacement is being saved', () => {
  it('loads the computer’s text once the replacement is settled', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    expect(store.getState().buffer?.changedOnDisk).toBe('changed')
    const accept = store.getState().applyText('R')
    await flush()
    const rep = take('novel:saveFile')
    expect(sent(rep)).toMatchObject({ text: 'R', baseHash: 'h1' })
    const load = store.getState().loadFromDisk()
    await flush()
    rep.resolve({ ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'X' })
    expect(await accept).toBe(false)
    await flush()
    for (const r of pending('novel:readFile')) {
      calls.splice(calls.indexOf(r), 1)
      r.resolve(file('X', 'h2'))
    }
    await load
    await flush()
    expect(store.getState().buffer).toMatchObject({ text: 'X', savedText: 'X', baseHash: 'h2', conflict: null, changedOnDisk: 'none' })
    expect(store.getState().applying).toBe(false)
    store.getState().drop()
  })
})

describe('review of round 4: typing right after "Use the computer’s text"', () => {
  it('keeps the typing; the read that was started before it does not replace it', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    store.getState().onChange({ kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    const load = store.getState().loadFromDisk()
    store.getState().edit('ABC')
    await flush()
    take('novel:readFile').resolve(file('X', 'h2'))
    await load
    await flush()
    expect(store.getState().buffer?.text).toBe('ABC')
    expect(store.getState().buffer?.changedOnDisk).toBe('changed')
    store.getState().drop()
  })
})

describe('review of round 4: typing sent at once by an explicit save', () => {
  it('writes the draft to Preferences before the request goes out', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('A typed')
    await flush()
    void store.getState().saveNow()
    await flush()
    expect(sent(take('novel:saveFile')).text).toBe('A typed')
    expect(persistedDraft()?.text).toBe('A typed')
    store.getState().drop()
  })
})
