import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import type { ChatMessage, Conversation } from '@shared/types'

// No Recycle Bin in tests: the file is deleted instead.
vi.mock('electron', () => ({ shell: { trashItem: async (path: string) => (await import('node:fs')).rmSync(path) } }))
const { ConversationStore, DeletedConversationError, StaleConversationError } = await import('../src/main/chat/conversations')

const root = mkdtempSync(join(tmpdir(), 'rulz-convs-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const conv = (id: string, poolRev?: number): Conversation => ({ id, title: 't', messages: [], updatedAt: 1, ...(poolRev === undefined ? {} : { poolRev }) }) as unknown as Conversation

describe('ConversationStore', () => {
  it("doesn't bring a deleted chat back when a reply finishes after the delete", async () => {
    const store = new ConversationStore(join(root, 'conversations'))
    await store.save(conv('c1'))
    expect(existsSync(join(root, 'conversations', 'c1.json'))).toBe(true)
    await store.delete('c1')
    await expect(store.save(conv('c1'))).rejects.toBeInstanceOf(DeletedConversationError)
    expect(existsSync(join(root, 'conversations', 'c1.json'))).toBe(false)
    expect((await store.list()).map((s) => s.id)).toEqual([])
  })
})

describe('ConversationStore and the practice pool', () => {
  const fresh = () => new ConversationStore(join(mkdtempSync(join(root, 'p-')), 'conversations'))

  it('refuses the window\'s save and delete of a chat the pool owns, and takes saves again after release', async () => {
    const store = fresh()
    await store.save(conv('a'))
    store.own('a')
    expect(store.isOwned('a')).toBe(true)
    expect(store.ownedIds()).toEqual(['a'])
    await expect(store.save(conv('a'))).rejects.toBeInstanceOf(StaleConversationError)
    await expect(store.save(conv('a'))).rejects.toThrow(/The batch run is using this chat, so this copy was not saved\./)
    await expect(store.delete('a')).rejects.toThrow(/using this chat/)
    // The pool's own save is not refused, and does not need to be the window's.
    await store.savePool(conv('a', 1))
    store.release('a')
    expect(store.isOwned('a')).toBe(false)
    // The window's copy at the pool's last revision is the newest: accepted.
    await expect(store.save(conv('a', 1))).resolves.toMatchObject({ id: 'a' })
  })

  it('refuses a window copy older than the pool\'s newest save, for as long as the app runs', async () => {
    const store = fresh()
    await store.savePool(conv('b', 1))
    await store.savePool(conv('b', 2))
    await store.savePool(conv('b', 3))
    // A copy made before the pool's last save (revision 2, or none at all).
    await expect(store.save(conv('b', 2))).rejects.toThrow(/A batch run changed this chat after this copy was made, so this copy was not saved\./)
    await expect(store.save(conv('b'))).rejects.toBeInstanceOf(StaleConversationError)
    await expect(store.save(conv('b', 3))).resolves.toBeDefined()
    await expect(store.save(conv('b', 4))).resolves.toBeDefined()
    // A chat the pool never wrote saves as before.
    await expect(store.save(conv('plain'))).resolves.toBeDefined()
    await expect(store.save(conv('plain'))).resolves.toBeDefined()
  })

  it('never lowers the newest revision, and lists what the pool saved', async () => {
    const store = fresh()
    await store.savePool(conv('c', 5))
    await store.savePool(conv('c', 2))
    await expect(store.save(conv('c', 4))).rejects.toBeInstanceOf(StaleConversationError)
    expect((await store.list()).map((x) => x.id)).toEqual(['c'])
    expect((await store.get('c'))?.poolRev).toBe(2)
  })
})

describe('ConversationStore search', () => {
  const setup = () => {
    const dir = join(mkdtempSync(join(root, 's-')), 'conversations')
    return { dir, store: new ConversationStore(dir) }
  }
  const msg = (id: string, content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id, role: 'assistant', content, createdAt: 1, ...extra })
  const chat = (id: string, messages: ChatMessage[], updatedAt = 1): Conversation => ({ ...conv(id), title: `Title ${id}`, updatedAt, messages })
  const ids = async (store: InstanceType<typeof ConversationStore>, query: string) => (await store.search(query))!.results.map((r) => r.chatId)

  it('finds what was saved, newest chat first, with the newest three places and a total', async () => {
    const { store } = setup()
    await store.save(chat('old', [msg('m1', 'the llama-server started')], 1))
    await store.save(chat('new', [1, 2, 3, 4, 5].map((n) => msg(`m${n}`, `Llama-Server ${n}, llama-server`)), 2))
    await store.save(chat('other', [msg('m1', 'nothing')], 3))
    expect(await store.search('llama-server')).toEqual({
      truncated: false,
      unreadable: 0,
      results: [
        { chatId: 'new', title: 'Title new', updatedAt: 2, total: 5, hits: [5, 4, 3].map((n) => ({ messageId: `m${n}`, field: 'content', before: '', match: 'Llama-Server', after: ` ${n}, llama-server` })) },
        { chatId: 'old', title: 'Title old', updatedAt: 1, total: 1, hits: [{ messageId: 'm1', field: 'content', before: 'the ', match: 'llama-server', after: ' started' }] }
      ]
    })
    expect(await store.search('l')).toEqual({ results: [], truncated: false, unreadable: 0 })
  })

  it('follows a chat that is saved again, changed on disk or deleted', async () => {
    const { dir, store } = setup()
    await store.save(chat('a', [msg('m', 'first words')]))
    expect(await ids(store, 'first')).toEqual(['a'])
    await store.save(chat('a', [msg('m', 'other words')]))
    expect(await ids(store, 'first')).toEqual([])
    expect(await ids(store, 'other')).toEqual(['a'])
    writeFileSync(join(dir, 'a.json'), JSON.stringify(chat('a', [msg('m', 'words from elsewhere')])))
    expect(await ids(store, 'elsewhere')).toEqual(['a'])
    await store.delete('a')
    expect(await store.search('elsewhere')).toEqual({ results: [], truncated: false, unreadable: 0 })
  })

  it('leaves the chats, their dates and the folder as they were', async () => {
    const { dir, store } = setup()
    await store.save(chat('a', [msg('m', 'words')], 7))
    const path = join(dir, 'a.json')
    const before = [readFileSync(path, 'utf8'), statSync(path).mtimeMs, readdirSync(dir)]
    await store.search('words')
    await store.search('words')
    expect([readFileSync(path, 'utf8'), statSync(path).mtimeMs, readdirSync(dir)]).toEqual(before)
    expect((await store.list())[0].updatedAt).toBe(7)
  })

  it('goes on past a file that is damaged, gone or not a chat, and counts it', async () => {
    const { dir, store } = setup()
    for (const id of ['good', 'damaged', 'gone', 'odd']) await store.save(chat(id, [msg('m', 'words')]))
    writeFileSync(join(dir, 'damaged.json'), '{"id": "damaged", "messages": [')
    writeFileSync(join(dir, 'odd.json'), '{"id": "odd"}')
    rmSync(join(dir, 'gone.json'))
    const r = (await store.search('words'))!
    expect(r.results.map((x) => x.chatId)).toEqual(['good'])
    expect(r.unreadable).toBe(3)
  })

  it('never matches image data or token probabilities', async () => {
    const { store } = setup()
    const image = { id: 'i', kind: 'image' as const, name: 'p.png', mime: 'image/png', sizeBytes: 1, dataUrl: 'data:image/png;base64,QUJDsecretREVG' }
    await store.save(chat('a', [{ ...msg('u', 'look'), role: 'user', attachments: [image] }, msg('m', 'fine', { tokenProbs: [{ t: 'secret', p: 1, alts: [{ t: 'secret', p: 0 }] }] })]))
    expect(await ids(store, 'secret')).toEqual([])
    expect(await ids(store, 'base64')).toEqual([])
    expect(await ids(store, 'look')).toEqual(['a'])
  })

  it('stops a search when a newer one starts, and lets other work run between chats', async () => {
    const { store } = setup()
    for (let i = 0; i < 20; i++) await store.save(chat(`c${i}`, [msg('m', 'some words')], i))
    const first = store.search('some')
    const second = store.search('words')
    expect(await first).toBeNull()
    expect((await second)!.results).toHaveLength(20)
    let turns = 0
    let on = true
    const tick = (): void => void (on && (turns++, setImmediate(tick)))
    setImmediate(tick)
    await store.search('words')
    on = false
    expect(turns).toBeGreaterThanOrEqual(20)
  })

  it('lists at most 100 chats and says when there are more', async () => {
    const { store } = setup()
    for (let i = 0; i < 101; i++) await store.save(chat(`c${i}`, [msg('m', i ? 'words' : 'words last')], i))
    const r = (await store.search('words'))!
    expect(r.results).toHaveLength(100)
    expect(r.truncated).toBe(true)
    expect((await store.search('last'))!.truncated).toBe(false)
  })
})

describe('ConversationStore folder settings', () => {
  const setup = () => {
    const base = mkdtempSync(join(root, 'f-'))
    return { base, file: join(base, 'folder-settings.json'), open: () => new ConversationStore(join(base, 'conversations')) }
  }
  const full = { instructions: 'Be brief.', presetId: 'p1', ragFolders: ['r1', 'r2'], modelId: 'm.gguf' }

  it('saves settings in their own file and leaves folders.json a plain list', async () => {
    const { base, open } = setup()
    const store = open()
    expect(await store.folderSettings()).toEqual([])
    await store.saveFolders(['Work', 'Home'])
    await Promise.all([store.saveFolderSettings('Work', full), store.saveFolderSettings('Home', { modelId: 'x' })])
    expect(JSON.parse(readFileSync(join(base, 'folders.json'), 'utf8'))).toEqual(['Work', 'Home'])
    expect(await open().folderSettings()).toEqual([['Work', full], ['Home', { modelId: 'x' }]])
    await store.saveFolderSettings('Work', null)
    await store.saveFolderSettings('Home', { instructions: '  ' })
    expect(await open().folderSettings()).toEqual([])
  })

  it('keeps folder names such as __proto__ and constructor apart', async () => {
    const { open } = setup()
    const store = open()
    for (const name of ['__proto__', 'constructor', 'toString']) await store.saveFolderSettings(name, { instructions: name })
    const want = ['__proto__', 'constructor', 'toString'].map((n) => [n, { instructions: n }])
    expect(await open().folderSettings()).toEqual(want)
    await store.saveFolderSettings('__proto__', null)
    expect(await open().folderSettings()).toEqual(want.slice(1))
  })

  it('drops bad entries and fields, and keeps the rest', async () => {
    const { file, open } = setup()
    writeFileSync(file, JSON.stringify({ a: { instructions: 5, modelId: 'm' }, b: 'text', c: null, d: { ragFolders: ['r', 3, 'r', ''] }, ' ': { modelId: 'm' }, e: { other: 1 } }))
    expect(await open().folderSettings()).toEqual([['a', { modelId: 'm' }], ['d', { ragFolders: ['r'] }]])
  })

  it('moves a damaged file, or one of another kind, aside before anything is written', async () => {
    for (const text of ['{"Work": {"instr', '[1, 2]', 'null']) {
      const { base, file, open } = setup()
      writeFileSync(file, text)
      const store = open()
      expect(await store.folderSettings()).toEqual([])
      await store.saveFolderSettings('New', { modelId: 'm' })
      const aside = readdirSync(base).filter((n) => n.startsWith('folder-settings.json.corrupt-'))
      expect(aside).toHaveLength(1)
      expect(readFileSync(join(base, aside[0]), 'utf8')).toBe(text)
    }
  })

  it('never writes over a file it could not read, until it was read after all', async () => {
    const { file, open } = setup()
    // A folder in its place cannot be read as a file.
    mkdirSync(file)
    const store = open()
    await expect(store.folderSettings()).rejects.toThrow(/couldn't be read/)
    await expect(store.saveFolderSettings('Work', full)).rejects.toThrow(/weren't overwritten/)
    expect(statSync(file).isDirectory()).toBe(true)
    rmSync(file, { recursive: true })
    writeFileSync(file, JSON.stringify({ Old: { modelId: 'm' } }))
    // Readable again, but the window has not seen it yet.
    await expect(store.saveFolderSettings('Work', full)).rejects.toThrow(/weren't overwritten/)
    expect(await store.folderSettings()).toEqual([['Old', { modelId: 'm' }]])
    await store.saveFolderSettings('Work', full)
    expect(Object.keys(JSON.parse(readFileSync(file, 'utf8')))).toEqual(['Old', 'Work'])
  })
})
