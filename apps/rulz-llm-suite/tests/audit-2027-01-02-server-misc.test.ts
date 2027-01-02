// Stop while a chat is counted, the size limit of fetch_url, the "/" list of prompts, locked chat files, deleting a chat
// without a Recycle Bin, exports with many equal titles, the tool catalog and the output limit of run_python.
import { promises as fs } from 'node:fs'
import { existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { matchPrompts, slashQuery, type SavedPrompt } from '@shared/prompts'
import { toolCatalogNote } from '@shared/tools'
import type { LoadedInstance, McpToolInfo, StreamEvent } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'

const bin = vi.hoisted(() => ({ trash: async (_path: string): Promise<void> => undefined }))
vi.mock('electron', () => ({ shell: { trashItem: (path: string) => bin.trash(path) } }))
const { ChatService } = await import('../src/main/chat/service')
const { ConversationStore } = await import('../src/main/chat/conversations')
const { writeUniqueFile } = await import('../src/main/chat/export')
const { fetchUrlTool } = await import('../src/main/web/tools')
const { runInSandbox } = await import('../src/main/python/sandbox')

const ends: (() => void)[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const end of ends.splice(0)) end()
})
const listen = async (h: http.RequestListener): Promise<number> => {
  const s = http.createServer(h)
  ends.push(() => {
    s.closeAllConnections()
    s.close()
  })
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
  return (s.address() as AddressInfo).port
}
const tempDir = (): string => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-misc-'))
  ends.push(() => rmSync(dir, { recursive: true, force: true }))
  return dir
}

it('Stop ends a reply at once while the chat is still being counted', async () => {
  let asked!: () => void
  const counting = new Promise<void>((r) => (asked = r))
  // A server that takes 3 seconds for every count (busy, or behind a slow tunnel).
  const port = await listen((req, res) => {
    req.resume()
    asked()
    setTimeout(() => res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(req.url === '/tokenize' ? { tokens: [1] } : { prompt: 'x' })), 3000)
  })
  const i = { instanceId: 'i', modelId: 'm', modelName: 'M', port, status: 'ready', contextLength: 2048, hasVision: false, adapters: [], config: {} } as unknown as LoadedInstance
  const manager = {
    readyFor: () => i,
    get: () => i,
    list: () => [i],
    acquire: () => () => undefined,
    fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init)
  }
  const events: StreamEvent[] = []
  const chat = new ChatService(manager as unknown as InstanceManager, (e) => events.push(e))
  const done = chat.start({ requestId: 'r', modelId: 'm', messages: [{ role: 'user', content: 'word '.repeat(4000) }], sampling: DEFAULT_SAMPLING, overflow: 'truncate-middle' } as never)
  await counting
  const t = Date.now()
  chat.abort('r')
  await done
  expect(events.at(-1)?.type).toBe('done')
  expect(Date.now() - t).toBeLessThan(1500)
})

it('fetch_url says that a page over 3 MB was cut off', async () => {
  // Three bytes per letter, so that the cut falls inside one.
  const port = await listen((_req, res) => void res.writeHead(200, { 'content-type': 'text/plain' }).end('a' + '語'.repeat(1_200_000)))
  const deps = { settings: () => ({ enabled: true, allowLocal: true }), braveKey: () => null } as never
  const url = `http://127.0.0.1:${port}/big.txt`
  const first = await fetchUrlTool({ url }, deps)
  const total = Number(/ of ([\d,]+)\./.exec(first.text)![1].replace(/,/g, ''))
  // Everything up to the limit is there, without half a letter.
  expect(total).toBe(1 + Math.floor((3 * 1024 * 1024 - 1) / 3))
  expect(first.text).not.toContain('cut off')
  const last = await fetchUrlTool({ url, offset: total - 100, max_chars: 5000 }, deps)
  expect(last.text).toMatch(/語\n\n\[The page is larger than 3 MB, so it was cut off here\.\]$/)
})

describe('the "/" list of prompts', () => {
  const p = (title: string, uses = 0): SavedPrompt => ({ id: title, title, text: 'text', createdAt: 0, updatedAt: 0, uses })
  const list = [p('Summarize', 9), p('Translate', 5), p('Перевод'), p('要約')]
  const found = (typed: string) => matchPrompts(list, slashQuery(typed)!).map((x) => x.title)
  it('filters by titles in every script', () => {
    expect(found('/перев')).toEqual(['Перевод'])
    expect(found('/要')).toEqual(['要約'])
    expect(found('/summ')).toEqual(['Summarize'])
  })
  it('lists all for a bare slash and none for signs alone', () => {
    expect(found('/')).toHaveLength(4)
    expect(found('/--')).toEqual([])
  })
})

describe('chat files', () => {
  const chats = (...ids: string[]) => {
    const dir = join(tempDir(), 'conversations')
    return fs.mkdir(dir).then(() => {
      for (const id of ids) writeFileSync(join(dir, `${id}.json`), JSON.stringify({ id, title: id, messages: [], createdAt: 1, updatedAt: 1, sampling: DEFAULT_SAMPLING }))
      return { dir, store: new ConversationStore(dir) }
    })
  }

  it('one that was locked when the app started is listed once it can be read', async () => {
    const { store } = await chats('a', 'b')
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const real = fs.readFile
    let locked = true
    vi.spyOn(fs, 'readFile').mockImplementation(((path: string, ...rest: unknown[]) =>
      locked && String(path).endsWith('b.json') ? Promise.reject(Object.assign(new Error('locked'), { code: 'EBUSY' })) : (real as (...a: unknown[]) => unknown)(path, ...rest)) as never)
    expect((await store.list()).map((s) => s.id)).toEqual(['a'])
    expect(store.unreadIds()).toEqual(['b'])
    locked = false
    expect((await store.list()).map((s) => s.id).sort()).toEqual(['a', 'b'])
    expect(store.unreadIds()).toEqual([])
  })

  it('a delete keeps the chat when the Recycle Bin does not take it', async () => {
    const { dir, store } = await chats('a')
    bin.trash = () => Promise.reject(new Error('no Recycle Bin here'))
    await expect(store.delete('a')).rejects.toThrow(/Recycle Bin.*kept.*no Recycle Bin here/)
    expect(existsSync(join(dir, 'a.json'))).toBe(true)
    expect((await store.list()).map((s) => s.id)).toEqual(['a'])
    await expect(store.save((await store.get('a'))!)).resolves.toMatchObject({ id: 'a' })
    // A file that is gone already leaves the list.
    rmSync(join(dir, 'a.json'))
    await store.delete('a')
    expect(await store.list()).toEqual([])
  })
})

it('an export of many chats with one title does not try every number again for each', async () => {
  const dir = tempDir()
  writeFileSync(join(dir, 'New chat (3).md'), 'mine')
  const write = vi.spyOn(fs, 'writeFile')
  const next = new Map<string, number>()
  const paths: string[] = []
  for (let i = 0; i < 20; i++) paths.push(await writeUniqueFile(dir, 'New chat', '.md', String(i), next))
  expect(write.mock.calls.length).toBe(21)
  expect(new Set(paths).size).toBe(20)
  expect(await fs.readFile(join(dir, 'New chat (3).md'), 'utf8')).toBe('mine')
})

describe('the catalog of a server with very many tools', () => {
  const tool = (server: string, name: string): McpToolInfo => ({ server, name, qualifiedName: `${server}__${name}`, description: '', inputSchema: {} }) as McpToolInfo
  const many = (server: string) => Array.from({ length: 300 }, (_, i) => tool(server, `analyze_function_part_${i}`))
  it('names the server with the tools that fit, and every server after it', () => {
    const note = toolCatalogNote([...many('rea'), ...many('other'), tool('calc', 'calc')], [])
    expect(note).toMatch(/\n- rea: analyze_function_part_0, .*\.\.\. \(\d+ more\)\n- other: \(300 tools\)\n- calc: calc\n\(\d+ more tools not listed/)
    expect(note.length).toBeLessThan(7000)
    const listed = note.match(/analyze_function_part_\d+/g)!.length
    expect(note).toContain(`(${300 - listed} more)`)
    expect(note).toContain(`\n(${600 - listed} more tools not listed`)
  })
})

it('run_python keeps its speed once the output is full', async () => {
  const app = join(__dirname, '..')
  const paths = { execPath: process.execPath, runner: join(app, 'resources', 'python-sandbox', 'runner.cjs'), pyodideDir: realpathSync(join(app, 'node_modules', 'pyodide')) }
  const code = `import time
def t(n):
    s = time.perf_counter()
    for i in range(n): print("x" * 20)
    return time.perf_counter() - s
a = t(5000)
t(6000)
b = min(t(5000) for i in range(3))
f"{a} {b}"`
  const r = await runInSandbox(code, 60_000, paths)
  const [before, after] = r.result!.replace(/'/g, '').split(' ').map(Number)
  expect(r.stdout.length).toBeGreaterThan(0)
  expect(after).toBeLessThan(before * 4 + 0.05)
}, 90_000)
