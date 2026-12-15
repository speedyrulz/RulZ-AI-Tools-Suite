import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'

// Save races in the editor store: a replacement (Accept, Restore) owns the save until it is settled, an outdated
// replacement never changes a newer one, a save that failed without an answer leaves the buffer unconfirmed (it
// counts as unsaved until the computer answers), and a failed replacement keeps its error message.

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
const { afterSave, draftKey, edit, isDirty, keepMine, loadBuffer, onChanged, reload, saveFailed, saveRequest, saving, takeDisk } = await import('../src/lib/autosave')

const FOLDER = 'C:\\Novels\\Ferry'
const PATH = 'manuscript/a.md'
const file = (text: string, hash: string): NovelTextFile => ({ path: PATH, text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
const flush = async (): Promise<void> => {
  for (let i = 0; i < 3; i++) await new Promise((r) => setTimeout(r, 0))
}
const take = (channel: string): Call => {
  const i = calls.findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return calls.splice(i, 1)[0]
}
const saves = (): Call[] => calls.filter((c) => c.channel === 'novel:saveFile')
const sentTexts: string[] = []
const takeSave = (): Call => {
  const c = take('novel:saveFile')
  sentTexts.push((c.args[0] as SaveArgs).text)
  return c
}
type SaveArgs = { text: string; baseHash: string; snapshot?: boolean }
const draftOf = (): { text: string; baseHash: string } | undefined =>
  (prefs.drafts as Record<string, { text: string; baseHash: string }> | undefined)?.[draftKey(FOLDER, PATH, 'pc1')]

beforeEach(() => {
  calls.length = 0
  sentTexts.length = 0
  resetDraftCache()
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

describe('a replacement owns the save until it is settled (finding 1)', () => {
  it('never sends the replacement again when its save is refused while the file is being left', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    const first = takeSave()
    expect((first.args[0] as SaveArgs).text).toBe('R')
    const left = store.getState().leave()
    await flush()
    first.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    expect(await accept).toBe(false)
    await flush()
    // Rolled back to the saved text: nothing to send, so nothing is sent.
    expect(saves()).toHaveLength(0)
    expect(await left).toBe(true)
    expect(sentTexts).toEqual(['R'])
    expect(draftOf()).toBeUndefined()
  })

  it('never sends the replacement again when its save is lost while the file is being left; the old text is sent on the old base', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    const first = takeSave()
    const left = store.getState().leave()
    await flush()
    first.reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    await flush()
    // The computer may hold R: the rolled-back text is sent once more on the old base, so it saves or conflicts.
    const second = takeSave()
    expect(second.args[0]).toMatchObject({ text: 'A', baseHash: 'h1' })
    expect((second.args[0] as SaveArgs).snapshot).toBeUndefined()
    second.reject(new Error('Lost the connection.'))
    expect(await left).toBe(true)
    expect(sentTexts).toEqual(['R', 'A'])
    // Not reachable again: a draft of the old text is kept, never R.
    expect(draftOf()).toMatchObject({ text: 'A', baseHash: 'h1' })
    store.getState().drop()
  })

  it('makes saveNow wait for the replacement to settle', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    const first = takeSave()
    const saved = store.getState().saveNow()
    await flush()
    first.reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    await flush()
    const second = takeSave()
    expect(second.args[0]).toMatchObject({ text: 'A', baseHash: 'h1' })
    second.resolve({ ok: true, hash: 'h1' })
    await saved
    expect(sentTexts).toEqual(['R', 'A'])
    expect(isDirty(store.getState().buffer!)).toBe(false)
  })
})

describe('a save already waiting when a replacement starts (finding 1)', () => {
  it('does not send the replacement from a saveNow that was waiting for a save in flight', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const s1 = store.getState().saveNow()
    await flush()
    const first = takeSave()
    // A second save (timer, Save button) waits for the one in flight; then an Accept starts.
    const s2 = store.getState().saveNow()
    const accept = store.getState().applyText('R')
    first.resolve({ ok: true, hash: 'h2' })
    await s1
    await flush()
    expect(saves()).toHaveLength(1)
    const replacement = takeSave()
    expect(replacement.args[0]).toMatchObject({ text: 'R', baseHash: 'h2' })
    replacement.reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    await flush()
    // The waiting save sends what is in the buffer after the rollback, never R.
    const after = takeSave()
    expect(after.args[0]).toMatchObject({ text: 'AB', baseHash: 'h2' })
    expect(sentTexts).toEqual(['AB', 'R', 'AB'])
    after.resolve({ ok: true, hash: 'h2' })
    await s2
    expect(isDirty(store.getState().buffer!)).toBe(false)
    store.getState().drop()
  })
})

describe('a save without an answer leaves the buffer unconfirmed (finding 2)', () => {
  it('sends the undone text after a lost save of the typed text, and again on that text when the computer holds it', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const autosave = store.getState().saveNow()
    await flush()
    const first = takeSave()
    expect((first.args[0] as SaveArgs).text).toBe('AB')
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('A')
    const left = store.getState().leave()
    await flush()
    // The computer wrote AB, then the connection dropped before the answer.
    first.reject(new Error('Lost the connection.'))
    await autosave
    await flush()
    const second = takeSave()
    expect(second.args[0]).toMatchObject({ text: 'A', baseHash: 'h1' })
    second.resolve({ ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'AB' })
    await flush()
    // AB is the owner's own lost save, not somebody else's change: no question, the undone text replaces it (and the
    // computer keeps a copy of AB).
    const third = takeSave()
    expect(third.args[0]).toMatchObject({ text: 'A', baseHash: 'h2', snapshot: true })
    expect(store.getState().buffer).toMatchObject({ text: 'A', conflict: null })
    third.resolve({ ok: true, hash: 'h3' })
    expect(await left).toBe(true)
  })

  it('keeps a draft of the undone text when it cannot be sent either', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('AB')
    const autosave = store.getState().saveNow()
    await flush()
    const first = takeSave()
    store.getState().undo()
    const left = store.getState().leave()
    await flush()
    first.reject(new Error('Lost the connection.'))
    await autosave
    await flush()
    takeSave().reject(new Error('Lost the connection.'))
    expect(await left).toBe(true)
    expect(draftOf()).toMatchObject({ text: 'A', baseHash: 'h1' })
    store.getState().drop()
  })

  it('keeps a lost save of the current text unsaved, retries it, and an answer makes it clean', async () => {
    const store = await opened('A', 'h1')
    store.getState().edit('B')
    const s1 = store.getState().saveNow()
    await flush()
    takeSave().reject(new Error('Lost the connection.'))
    await s1
    const lost = store.getState().buffer!
    expect(lost).toMatchObject({ text: 'B', savedText: 'A', unconfirmed: true })
    expect(isDirty(lost)).toBe(true)
    const s2 = store.getState().saveNow()
    await flush()
    const retry = takeSave()
    expect(retry.args[0]).toMatchObject({ text: 'B', baseHash: 'h1' })
    retry.resolve({ ok: true, hash: 'h2' })
    await s2
    expect(store.getState().buffer).toMatchObject({ text: 'B', savedText: 'B', baseHash: 'h2', unconfirmed: false, error: null })
    expect(isDirty(store.getState().buffer!)).toBe(false)
    expect(saves()).toHaveLength(0)
  })

  it('keeps a failed Accept unconfirmed after the rollback, so the old text is retried and an answer makes it clean', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    takeSave().reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    const rolled = store.getState().buffer!
    expect(rolled).toMatchObject({ text: 'A', savedText: 'A', unconfirmed: true })
    expect(isDirty(rolled)).toBe(true)
    const s = store.getState().saveNow()
    await flush()
    const retry = takeSave()
    expect(retry.args[0]).toMatchObject({ text: 'A', baseHash: 'h1' })
    retry.resolve({ ok: true, hash: 'h1' })
    await s
    expect(isDirty(store.getState().buffer!)).toBe(false)
    expect(store.getState().buffer?.error).toBeNull()
  })
})

describe('an outdated replacement never changes a newer one (finding 3)', () => {
  // The same text twice is the same job card accepted again: the old rollback check (`b.text === text`) matched it.
  const cases = (['refused', 'lost', 'saved'] as const).flatMap((settle) => [
    { settle, r1: 'R1', r2: 'R2' },
    { settle, r1: 'R', r2: 'R' }
  ])
  for (const { settle, r1, r2 } of cases) {
    it(`leaves the second Accept (${r2}) alone when the first one's save (${r1}) is ${settle} after drop and reopen`, async () => {
      const store = await opened('A', 'h1')
      const firstAccept = store.getState().applyText(r1)
      await flush()
      const firstSave = takeSave()
      // The open scene is let go (e.g. deleted) and opened again.
      store.getState().drop()
      expect(store.getState().applying).toBe(false)
      const reopen = store.getState().open(FOLDER, PATH)
      await flush()
      // (Round 3) The reopen reads only after the first Accept's save is answered, so the outdated Accept settles
      // before anything of the reopened scene exists; it must change nothing there.
      expect(saves()).toHaveLength(0)
      expect(calls.filter((c) => c.channel === 'novel:readFile')).toHaveLength(0)
      if (settle === 'refused') firstSave.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
      else if (settle === 'lost') firstSave.reject(new Error('Lost the connection.'))
      else firstSave.resolve({ ok: true, hash: 'hR1' })
      expect(await firstAccept).toBe(false)
      await flush()
      expect(saves()).toHaveLength(0)
      expect(store.getState()).toMatchObject({ applying: false, loading: true, buffer: null })
      // What the computer holds now (a lost save did not land here).
      const onDisk = settle === 'saved' ? file(r1, 'hR1') : file('A', 'h1')
      take('novel:readFile').resolve(onDisk)
      expect(await reopen).toBe(true)
      expect(store.getState().buffer).toMatchObject({ text: onDisk.text, baseHash: onDisk.hash, error: null, snapshotNext: false })
      expect(store.getState().canUndo).toBe(false)
      // A second Accept on the reopened scene works as usual.
      const secondAccept = store.getState().applyText(r2)
      await flush()
      if (onDisk.text === r2) {
        // The same text is already there: nothing to send.
        expect(await secondAccept).toBe(true)
        expect(saves()).toHaveLength(0)
      } else {
        expect(store.getState().applying).toBe(true)
        store.getState().edit('typed')
        expect(store.getState().buffer?.text).toBe(r2)
        const secondSave = takeSave()
        expect(secondSave.args[0]).toMatchObject({ text: r2, baseHash: onDisk.hash, snapshot: true })
        secondSave.resolve({ ok: true, hash: 'h2' })
        expect(await secondAccept).toBe(true)
        expect(store.getState().applying).toBe(false)
        expect(store.getState().buffer).toMatchObject({ text: r2, savedText: r2 })
        store.getState().undo()
        expect(store.getState().buffer?.text).toBe(onDisk.text)
      }
      store.getState().drop()
    })
  }
})

describe('a failed Accept keeps its message (finding 4)', () => {
  it('keeps the error of a refused save on a clean scene', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    takeSave().resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    expect(await accept).toBe(false)
    expect(store.getState().buffer).toMatchObject({ text: 'A', error: 'Disk full.' })
    expect(isDirty(store.getState().buffer!)).toBe(false)
  })

  it('keeps the error of a lost save on a clean scene', async () => {
    const store = await opened('A', 'h1')
    const accept = store.getState().applyText('R')
    await flush()
    takeSave().reject(new Error('Lost the connection.'))
    expect(await accept).toBe(false)
    expect(store.getState().buffer).toMatchObject({ text: 'A', error: 'Lost the connection.' })
    store.getState().drop()
  })
})

describe('the unconfirmed flag (pure functions)', () => {
  const A = (): ReturnType<typeof loadBuffer> => loadBuffer(FOLDER, file('A', 'h1'))
  /** Saved A, sent B, the answer was lost, then undone to A: the text equals the saved text. */
  const lostThenUndone = () => edit(saveFailed(saving(edit(A(), 'B')), 'Lost the connection.'), 'A')

  it('makes a buffer whose text equals the saved text unsaved, and sends it once', () => {
    const b = lostThenUndone()
    expect(b).toMatchObject({ text: 'A', savedText: 'A', unconfirmed: true })
    expect(isDirty(b)).toBe(true)
    expect(saveRequest(b)).toMatchObject({ text: 'A', baseHash: 'h1' })
    // Sending does not clear it; only an answer does.
    expect(saving(b).unconfirmed).toBe(true)
    const ok = afterSave(saving(b), 'A', { ok: true, hash: 'h1' })
    expect(ok.unconfirmed).toBe(false)
    expect(isDirty(ok)).toBe(false)
    expect(saveRequest(ok)).toBeNull()
  })

  it('is cleared by a conflict answer, kept by a refusal', () => {
    const b = saving(lostThenUndone())
    const conflict = afterSave(b, 'A', { ok: false, reason: 'conflict', diskHash: 'h2', diskText: 'B' })
    expect(conflict).toMatchObject({ unconfirmed: false, conflict: { diskHash: 'h2', diskText: 'B' } })
    expect(afterSave(b, 'A', { ok: false, reason: 'error', error: 'Disk full.' }).unconfirmed).toBe(true)
    expect(afterSave(b, 'A', { ok: false, reason: 'blocked' }).unconfirmed).toBe(true)
    // A refusal never sets it.
    expect(afterSave(saving(edit(A(), 'B')), 'B', { ok: false, reason: 'error', error: 'Disk full.' }).unconfirmed).toBe(false)
  })

  it('is cleared by Keep mine, Use the computer’s text and a reload', () => {
    const conflicted = { ...lostThenUndone(), conflict: { diskHash: 'h2', diskText: 'B' } }
    expect(keepMine(conflicted).unconfirmed).toBe(false)
    expect(takeDisk(conflicted).unconfirmed).toBe(false)
    expect(reload(lostThenUndone(), file('B', 'h2')).unconfirmed).toBe(false)
  })

  it('shows the banner instead of reloading when the computer reports a change', () => {
    const r = onChanged(lostThenUndone(), { kind: 'text', folder: FOLDER, path: PATH, hash: 'h2' })
    expect(r.action).toBe('banner')
    expect(r.buffer.changedOnDisk).toBe('changed')
  })

  it('reloads after an ok answer when the computer changed the file after our write', () => {
    const b = { ...saving(lostThenUndone()), pendingChangeHash: 'h3' }
    const after = afterSave(b, 'A', { ok: true, hash: 'h1' })
    expect(after).toMatchObject({ unconfirmed: false, needsReload: true, changedOnDisk: 'none' })
  })
})

describe('a snapshot asked for while a save is in flight', () => {
  it('is kept for the next save when the text moved on, and used up when the request carried it', () => {
    const b0 = loadBuffer(FOLDER, file('A', 'h1'))
    // B is sent; while it is in flight an accept puts R in and asks for a snapshot.
    const inFlight = { ...saving(edit(b0, 'B')), text: 'R', snapshotNext: true }
    const after = afterSave(inFlight, 'B', { ok: true, hash: 'h2' })
    expect(after.snapshotNext).toBe(true)
    expect(saveRequest(after)).toMatchObject({ text: 'R', baseHash: 'h2', snapshot: true })
    // The save that carried the snapshot and the current text uses it up.
    const done = afterSave(saving(after), 'R', { ok: true, hash: 'h3' })
    expect(done.snapshotNext).toBe(false)
  })
})
