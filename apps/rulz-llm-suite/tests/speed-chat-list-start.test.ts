// The list of chats is made ready while the window loads. index.ts needs Electron and cannot be loaded here, so its lines
// that open the window are taken out of the source and run with fakes.
import { promises as fs, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import ts from 'typescript'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ shell: { trashItem: async () => undefined } }))
import { ConversationStore } from '../src/main/chat/conversations'

/** Runs the lines from the creation of the window up to its first event handler. */
function openWindow(conversations: { list: () => Promise<unknown> }, log: string[]): void {
  const src = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8')
  const from = src.indexOf('  mainWindow = createWindow(')
  const to = src.indexOf("  mainWindow.on('minimize'")
  expect(from).toBeGreaterThan(0)
  expect(to).toBeGreaterThan(from)
  const js = ts.transpileModule(src.slice(from, to), { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText
  new Function('createWindow', 'settings', 'conversations', `let mainWindow = null\n${js}`)(() => void log.push('window'), { get: () => ({ theme: 'dark' }) }, conversations)
}

describe('the list of chats at start', () => {
  let dir: string
  beforeEach(async () => {
    dir = await fs.mkdtemp(join(tmpdir(), 'chat-list-'))
    await fs.mkdir(join(dir, 'conversations'))
  })
  afterEach(async () => {
    vi.restoreAllMocks()
    await fs.rm(dir, { recursive: true, force: true })
  })
  const chat = (id: string, updatedAt: number): Promise<void> =>
    fs.writeFile(join(dir, 'conversations', `${id}.json`), JSON.stringify({ id, title: `Chat ${id} é`, folder: null, pinned: false, createdAt: 1, updatedAt, modelId: null, messages: [] }))

  it('is asked for as soon as the window is there, and a failure is left to the page', async () => {
    const log: string[] = []
    openWindow({ list: () => (log.push('list'), Promise.reject(new Error('locked'))) }, log)
    expect(log).toEqual(['window', 'list'])
    // An unhandled rejection would fail the run.
    await new Promise((r) => setTimeout(r, 10))
  })

  it('is read once for the start and the page, also when the page asks before it is ready', async () => {
    for (let i = 0; i < 5; i++) await chat(`c${i}`, i)
    const stat = vi.spyOn(fs, 'stat')
    const store = new ConversationStore(join(dir, 'conversations'))
    openWindow(store, [])
    expect((await store.list()).map((s) => s.id)).toEqual(['c4', 'c3', 'c2', 'c1', 'c0'])
    expect((await store.list()).length).toBe(5)
    expect(stat.mock.calls.length).toBe(5)
  })

  it('is empty for a new user, and read again after a failed first try', async () => {
    const empty = new ConversationStore(join(dir, 'none'))
    openWindow(empty, [])
    expect(await empty.list()).toEqual([])

    await chat('c1', 1)
    const readdir = vi.spyOn(fs, 'readdir').mockRejectedValueOnce(new Error('EBUSY'))
    const store = new ConversationStore(join(dir, 'conversations'))
    openWindow(store, [])
    await vi.waitFor(() => expect(readdir).toHaveBeenCalledTimes(1))
    await new Promise((r) => setTimeout(r, 10))
    expect((await store.list()).map((s) => s.id)).toEqual(['c1'])
  })
})
