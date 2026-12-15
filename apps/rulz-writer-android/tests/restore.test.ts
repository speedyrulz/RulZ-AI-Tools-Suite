import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'

// Restoring an earlier version of a scene (restoreVersion): unsaved edits are saved first, nothing happens when that
// save fails or the scene changed, a failed restore save leaves the scene as it was, and a restore can be undone.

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
type SaveArgs = { text: string; baseHash: string; snapshot?: boolean }

beforeEach(() => {
  calls.length = 0
  resetDraftCache()
  for (const k of Object.keys(prefs)) delete prefs[k]
})

async function opened(text = 'Now.', hash = 'h1') {
  const store = createEditor(() => 0)
  const p = store.getState().open(FOLDER, PATH)
  await flush()
  take('novel:readFile').resolve(file(text, hash))
  await p
  return store
}

describe('restoring an earlier version', () => {
  it('saves unsaved typing first, then saves the old text with a snapshot, and Undo brings the text back', async () => {
    const store = await opened('Now.', 'h1')
    store.getState().edit('Now, edited.')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    const first = take('novel:saveFile')
    expect((first.args[0] as SaveArgs).text).toBe('Now, edited.')
    first.resolve({ ok: true, hash: 'h2' })
    await flush()
    const second = take('novel:saveFile')
    expect((second.args[0] as SaveArgs).text).toBe('Old.')
    expect((second.args[0] as SaveArgs).snapshot).toBe(true)
    expect((second.args[0] as SaveArgs).baseHash).toBe('h2')
    second.resolve({ ok: true, hash: 'h3' })
    expect(await restore).toBeNull()
    expect(store.getState().buffer?.text).toBe('Old.')
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('Now, edited.')
  })

  it('restores nothing when the unsaved typing cannot be saved', async () => {
    const store = await opened('Now.', 'h1')
    store.getState().edit('Now, edited.')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'error', error: 'No connection.' })
    expect(await restore).toMatch(/could not be saved yet/)
    expect(store.getState().buffer?.text).toBe('Now, edited.')
    expect(calls.filter((c) => c.channel === 'novel:saveFile')).toHaveLength(0)
  })

  it('restores nothing when the save of the typing ends in a conflict', async () => {
    const store = await opened('Now.', 'h1')
    store.getState().edit('Now, edited.')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'hx', diskText: 'Other.' })
    expect(await restore).toMatch(/conflict/)
    expect(store.getState().buffer?.text).toBe('Now, edited.')
  })

  it('leaves the scene as it was when the restore save conflicts, with no undo step', async () => {
    const store = await opened('Now.', 'h1')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'conflict', diskHash: 'hx', diskText: 'Other.' })
    expect(await restore).toMatch(/could not be saved/)
    expect(store.getState().buffer?.text).toBe('Now.')
    expect(store.getState().canUndo).toBe(false)
  })

  it('ignores typing while a restore is being saved, so a failed restore leaves nothing behind', async () => {
    const store = await opened('Now.', 'h1')
    const restore = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    const req = take('novel:saveFile')
    expect(store.getState().applying).toBe(true)
    store.getState().edit('Old.x')
    store.getState().undo()
    expect(store.getState().buffer?.text).toBe('Old.')
    req.reject(new Error('offline'))
    expect(await restore).toMatch(/could not be saved/)
    expect(store.getState().applying).toBe(false)
    expect(store.getState().buffer?.text).toBe('Now.')
    expect(store.getState().canUndo).toBe(false)
    // The lost save leaves a retry timer: let go so it cannot fire into another test.
    store.getState().drop()
  })

  it('lets a second restore through after a restore save was refused, keeping the error', async () => {
    const store = await opened('Now.', 'h1')
    const first = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    take('novel:saveFile').resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    expect(await first).toMatch(/could not be saved/)
    // The message stays (the screen points to it); the scene is back to its saved, confirmed text.
    expect(store.getState().buffer).toMatchObject({ text: 'Now.', error: 'Disk full.', unconfirmed: false })
    const second = store.getState().restoreVersion(PATH, 'Older.')
    await flush()
    const req = take('novel:saveFile')
    expect(req.args[0]).toMatchObject({ text: 'Older.', baseHash: 'h1', snapshot: true })
    req.resolve({ ok: true, hash: 'h2' })
    expect(await second).toBeNull()
    expect(store.getState().buffer).toMatchObject({ text: 'Older.', error: null })
  })

  it('after a lost restore save, a second restore first sends the scene again on the old base', async () => {
    const store = await opened('Now.', 'h1')
    const first = store.getState().restoreVersion(PATH, 'Old.')
    await flush()
    take('novel:saveFile').reject(new Error('offline'))
    expect(await first).toMatch(/could not be saved/)
    // The computer may hold 'Old.': the scene is unconfirmed, and the error stays.
    expect(store.getState().buffer).toMatchObject({ text: 'Now.', error: 'offline', unconfirmed: true })
    const second = store.getState().restoreVersion(PATH, 'Older.')
    await flush()
    const again = take('novel:saveFile')
    expect(again.args[0]).toMatchObject({ text: 'Now.', baseHash: 'h1' })
    expect((again.args[0] as SaveArgs).snapshot).toBeUndefined()
    again.resolve({ ok: true, hash: 'h1' })
    await flush()
    const req = take('novel:saveFile')
    expect(req.args[0]).toMatchObject({ text: 'Older.', baseHash: 'h1', snapshot: true })
    req.resolve({ ok: true, hash: 'h2' })
    expect(await second).toBeNull()
    expect(store.getState().buffer).toMatchObject({ text: 'Older.', error: null, unconfirmed: false })
  })

  it('refuses a version of another file than the one open', async () => {
    const store = await opened('Now.', 'h1')
    expect(await store.getState().restoreVersion('manuscript/b.md', 'Old.')).toMatch(/Another scene/)
    expect(calls).toHaveLength(0)
    expect(store.getState().buffer?.text).toBe('Now.')
  })

  it('does nothing when the version is the current text', async () => {
    const store = await opened('Same.\n', 'h1')
    expect(await store.getState().restoreVersion(PATH, 'Same.\r\n')).toBeNull()
    expect(calls).toHaveLength(0)
  })
})
