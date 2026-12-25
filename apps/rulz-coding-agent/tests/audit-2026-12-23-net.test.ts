// Fixes from the 2026-12-23 audit: phone access, the LLM Suite client, tool servers, the secrets check, settings, the main window.
import { promises as fs } from 'node:fs'
import { createServer, type Server, type ServerResponse } from 'node:http'
import { connect, createServer as createTcp, type AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import type { EventChannel } from '../src/shared/ipc'
import type { AppSettings } from '../src/shared/types'
import { scanText } from '../src/main/github/secrets'
import { ToolServers } from '../src/main/mcp/toolServers'
import { PhoneAccess } from '../src/main/remote/access'
import { REMOTE_PATH, RemoteServer } from '../src/main/remote/server'
import * as clientModule from '../src/main/rulz/client'
import { friendlyServerError, RulzClient, ServerError, timeouts } from '../src/main/rulz/client'
import { interpretChunk } from '../src/main/rulz/sse'
import { parseSettings, SettingsStore } from '../src/main/settings'

// ---------- a stand-in for Electron, enough to start src/main/index.ts ----------

const el = vi.hoisted(() => {
  type Fn = (...args: any[]) => any
  const state = {
    userData: '',
    handlers: new Map<string, Fn>(),
    appEvents: new Map<string, Fn>(),
    sent: [] as { channel: string; payload: any }[],
    reloads: 0,
    dialogs: 0,
    answer: 1,
    destroyed: false,
    contents: new Map<string, Fn>()
  }
  class BrowserWindow {
    static all: BrowserWindow[] = []
    static getAllWindows = (): BrowserWindow[] => BrowserWindow.all
    webContents = {
      on: (name: string, fn: Fn) => void state.contents.set(name, fn),
      setWindowOpenHandler: () => undefined,
      send: (channel: string, payload: unknown) => void state.sent.push({ channel, payload }),
      reload: () => void state.reloads++,
      isDestroyed: () => state.destroyed,
      mainFrame: {}
    }
    constructor() {
      BrowserWindow.all.push(this)
    }
    on = (): void => undefined
    once = (): void => undefined
    setMenuBarVisibility = (): void => undefined
    setBackgroundColor = (): void => undefined
    isDestroyed = (): boolean => state.destroyed
    isVisible = (): boolean => false
    isMinimized = (): boolean => false
    isFocused = (): boolean => false
    loadFile = async (): Promise<void> => undefined
  }
  const electron = {
    app: {
      isPackaged: false,
      setPath: (_n: string, p: string) => void (state.userData = p),
      getPath: () => state.userData,
      getVersion: () => '9.9.9',
      requestSingleInstanceLock: () => true,
      setAppUserModelId: () => undefined,
      whenReady: async () => undefined,
      on: (name: string, fn: Fn) => void state.appEvents.set(name, fn),
      quit: () => undefined
    },
    BrowserWindow,
    ipcMain: { handle: (channel: string, fn: Fn) => void state.handlers.set(channel, fn) },
    dialog: {
      showMessageBox: async () => {
        state.dialogs++
        return { response: state.answer }
      }
    },
    nativeTheme: { shouldUseDarkColors: true },
    nativeImage: {},
    session: {},
    protocol: { registerSchemesAsPrivileged: () => undefined },
    powerSaveBlocker: { start: () => 1, stop: () => undefined },
    shell: {}
  }
  return { state, electron }
})
vi.mock('electron', () => ({ ...el.electron, default: el.electron }))

const cleanups: (() => unknown)[] = []
afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c()
})
const tempDir = async (): Promise<string> => {
  const d = await fs.mkdtemp(join(tmpdir(), 'rulz-net-'))
  cleanups.push(() => fs.rm(d, { recursive: true, force: true }))
  return d
}
const serve = async (fn: (url: string, res: ServerResponse) => void): Promise<string> => {
  const server: Server = createServer((req, res) => fn(req.url ?? '', res))
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  cleanups.push(() => (server.closeAllConnections(), new Promise((r) => server.close(r))))
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`
}
const within = <T>(p: Promise<T>, ms: number): Promise<T | 'still waiting'> => Promise.race([p, new Promise<'still waiting'>((r) => setTimeout(() => r('still waiting'), ms))])

// ---------- phone access ----------

const host = {
  version: '1',
  name: 'pc',
  invoke: async () => null,
  subscribe: (l: (c: EventChannel, p: unknown) => void) => {
    listeners.add(l)
    return () => listeners.delete(l)
  }
}
const listeners = new Set<(c: EventChannel, p: unknown) => void>()

describe('phone access', () => {
  const open = async (server: RemoteServer, token: string): Promise<{ ws: WebSocket; messages: any[]; closed: Promise<unknown> }> => {
    const ws = new WebSocket(`ws://127.0.0.1:${server.port}${REMOTE_PATH}`)
    ws.on('error', () => undefined)
    const messages: any[] = []
    ws.on('message', (d) => messages.push(JSON.parse(d.toString())))
    const closed = new Promise((r) => ws.once('close', r))
    await new Promise((r) => ws.once('open', r))
    if (token) ws.send(JSON.stringify({ t: 'hello', token, device: 'd', protocol: 1 }))
    return { ws, messages, closed }
  }
  const start = async (): Promise<RemoteServer> => {
    const server = new RemoteServer(host, () => undefined)
    await server.listen(['127.0.0.1'], 0, 'right')
    cleanups.push(() => server.close())
    return server
  }

  it('net-1: a bad frame from a locked-out device is no uncaught error', async () => {
    const server = await start()
    for (let i = 0; i < 10; i++) await (await open(server, 'wrong')).closed
    const uncaught: unknown[] = []
    const others = process.listeners('uncaughtException')
    process.removeAllListeners('uncaughtException')
    process.on('uncaughtException', (e) => uncaught.push(e))
    cleanups.push(() => {
      process.removeAllListeners('uncaughtException')
      others.forEach((l) => process.on('uncaughtException', l))
    })
    // A bare connection: a real WebSocket would answer the refusal by closing, and its bad frame would no longer be read.
    const raw = connect(server.port!, '127.0.0.1')
    raw.on('error', () => undefined)
    const ended = new Promise((r) => raw.once('close', r))
    let got = ''
    raw.on('data', (d) => (got += d.toString('latin1')))
    raw.write(`GET ${REMOTE_PATH} HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: MDEyMzQ1Njc4OWFiY2RlZg==\r\n\r\n`)
    // The phone still hears why.
    await vi.waitFor(() => expect(got).toContain('{"t":"denied","reason":"locked"}'))
    raw.write(Buffer.from([0xff, 0xff, 0xff, 0xff]))
    await vi.waitFor(() => expect(uncaught.length > 0 || raw.destroyed).toBe(true))
    raw.destroy()
    await ended
    expect(uncaught).toEqual([])
  })

  it('ui-2: settings:changed (it holds the API key and the pairing code) never goes to the phone', async () => {
    const server = await start()
    const c = await open(server, 'right')
    await vi.waitFor(() => expect(c.messages).toHaveLength(1))
    for (const l of listeners) {
      l('settings:changed', { ...DEFAULT_SETTINGS, apiKey: 'KEY', remoteToken: 'CODE' })
      l('model:activity', 'idle')
    }
    await vi.waitFor(() => expect(c.messages.at(-1)).toMatchObject({ channel: 'model:activity' }))
    expect(JSON.stringify(c.messages)).not.toMatch(/settings:changed|KEY|CODE/)
    c.ws.terminate()
  })

  it('net-8: a taken port says what the owner can do', async () => {
    const taken = createTcp()
    await new Promise<void>((r) => taken.listen(0, '127.0.0.1', r))
    cleanups.push(() => new Promise((r) => taken.close(r)))
    const port = (taken.address() as AddressInfo).port
    let s: AppSettings = { ...DEFAULT_SETTINGS, remotePort: port }
    const phone = new PhoneAccess({
      settings: { get: () => s, update: async (p) => (s = { ...s, ...p }) },
      host,
      emit: () => undefined,
      addresses: () => ['127.0.0.1'],
      dnsName: async () => undefined
    })
    cleanups.push(() => phone.dispose())
    expect((await phone.setEnabled(true)).error).toBe(`Port ${port} is already used by another program. Close that program; phone access tries again by itself.`)
  })
})

// ---------- the secrets check ----------

describe('net-2: the check for passwords and keys', () => {
  const V = 'k3J9xQ2mV7pL5tR8wZ1n'
  const kinds = (file: string, text: string): string[] => scanText(text, file).map((h) => h.kind)
  const found: [string, string][] = [
    ['settings.py', `SECRET_KEY = "${V}"`],
    ['a.js', `const secretKey = '${V}'`],
    ['a.json', `{"privateKey": "${V}"}`],
    ['a.ts', `const apiKey: string = "${V}"`],
    ['a.go', `password := "${V}"`],
    ['a.php', `'password' => '${V}',`],
    ['a.php', `$config['password'] = '${V}';`],
    ['.env.txt', `JWT_SECRET_KEY=${V}`],
    ['.env.txt', `ENCRYPTION_KEY=${V}`],
    ['a.yml', `DB_PASS: ${V}`],
    ['a.config', `Server=db;User=sa;Pwd=${V};Encrypt=true`],
    ['a.ipynb', `    "api_key = \\"${V}\\"\\n",`],
    ['a.py', `os.environ["OPENAI_API_KEY"] = "${V}"`],
    ['a.ipynb', `    "os.environ[\\"OPENAI_API_KEY\\"] = \\"${V}\\"\\n",`],
    // A backslash inside a password does not cut it short.
    ['a.ini', `password="k3J9x\\Q2mV7\\pL5tR8"`],
    // Base64 can hold a slash, and a password a dot or a line.
    ['a.py', 'SECRET_KEY = "/k3J9xQ2mV7pL5/tR8wZ1nQ+x="'],
    ['a.cs', `var c = "Server=db;User=sa;Pwd=${V};Encrypt=true";`],
    ['a.php', "'password' => 'k3J9x.Q2mV7|pL5tR8wZ1n'"]
  ]
  for (const [file, text] of found) it(`finds ${text} in ${file}`, () => expect(kinds(file, text)).toEqual(['password or key']))

  it('finds GitLab tokens and webhook addresses, and not their stand-ins', () => {
    expect(kinds('a.txt', `x glpat-${'aB3dE5fG7h'.repeat(2)}`)).toEqual(['GitLab token'])
    expect(kinds('a.txt', `https://hooks.slack.com/services/${'T0ABCDEF1/B0ABCDEF2'}/${V}aB3d`)).toEqual(['Slack webhook'])
    expect(kinds('a.txt', `https://discord.com/api/webhooks/123456789012345678/${V}${V}${V}_-aB3dE5`)).toEqual(['Discord webhook'])
    expect(kinds('a.txt', `https://hooks.slack.com/services/T00000000/B00000000/${'X'.repeat(24)} glpat-${'x'.repeat(20)}`)).toEqual([])
  })

  const clean: [string, string][] = [
    ['settings.py', `SECRET_KEY = 'django-insecure-${V}#$%^&${V}'`],
    // The public hash of the word "password" in new Laravel projects.
    ['UserFactory.php', `'password' => '$2y$10$92IXUNpkjO0rOQ5byMi.Ye4oKoEa3Ro9llC/.og/at2.uheWG/igi', // password`],
    ['a.js', 'const secretKey = makeKey2(crypto.randomBytes(32))'],
    ['a.js', 'users.find(secret => user2.hashedSecretValue === secret)'],
    ['a.js', 'cache[token] = response2.data.expiresAtTime'],
    ['a.go', 'password := config2.Database.PasswordValue'],
    ['a.py', 'SECRET_KEY = os.environ["DJANGO_SECRET_KEY_2"]'],
    ['a.sh', 'PWD=/home/user'],
    ['.env.txt', 'SECRET_KEY=your-secret-key-1234567'],
    // Where the key is, or how it is made, is not the key.
    ['.env.txt', 'PWD=/home/node/app1/server'],
    ['a.json', '{"pwd": "/home/anna/projects/shop2"}'],
    ['a.json', '{"pwd": "projects/anna/web-shop2"}'],
    ['a.yml', 'pwd: /home/runner/work/app1'],
    ['a.ts', 'const privateKey = keyPair2.privateKey'],
    ['a.ts', 'signingKey: this.config.signing2.key'],
    ['a.ts', 'const signingKey = derivedSigningKey2'],
    ['a.py', 'private_key = self.key_store2.private_key'],
    ['a.py', 'private_key = "keys/private_key_2048.pem"'],
    ['a.py', 'private_key = "C:\\\\keys2\\\\server_private"'],
    ['a.yml', 'private_key: /etc/ssl/private/server1.key'],
    ['a.tf', 'secret_key = var.aws_secret_key_v2'],
    ['a.php', "'password' => 'required|string|min:8|confirmed'"],
    ['a.php', "$rules['password'] = 'required|string|min:8|max:255'"],
    ['a.ts', "labels['password'] = 'form.password.label2.text'"],
    ['a.ts', "t['token'] = 'https://docs.shop2.org/tokens/how-to'"]
  ]
  for (const [file, text] of clean) it(`does not flag ${text}`, () => expect(kinds(file, text)).toEqual([]))

  it('stays quick on very long lines', () => {
    const at = Date.now()
    for (const s of ['secret_key: string = ', 'password => \\"', 'token]', '\\', 'pwd   ']) for (const f of ['a.js', 'a.txt']) scanText(`secret="${s.repeat(200_000)}`, f)
    expect(Date.now() - at).toBeLessThan(10_000)
  })
})

// ---------- the LLM Suite client ----------

describe('the RulZ LLM Suite client', () => {
  const turn = (url: string, signal = new AbortController().signal): Promise<unknown> =>
    new RulzClient(() => ({ url, apiKey: '' })).streamTurn({ model: 'm', messages: [{ role: 'user', content: 'x' }] }, signal).catch((e: unknown) => e)
  const stalling = (): Promise<string> =>
    serve((_u, res) => {
      res.writeHead(503)
      res.write('half')
    })

  it('net-3: an error answer whose text never ends is given up, with its status', async () => {
    const before = timeouts.streamIdleMs
    timeouts.streamIdleMs = 200
    cleanups.push(() => (timeouts.streamIdleMs = before))
    const e = await within(turn(await stalling()), 3000)
    expect(e).toBeInstanceOf(ServerError)
    expect(e).toMatchObject({ status: 503 })
  })

  it('net-3: Stop while such an answer is read is still Stop', async () => {
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 200)
    expect(await within(turn(await stalling(), stop.signal), 3000)).toMatchObject({ name: 'AbortError' })
  })

  it('net-4: a chunk or tool call that is null says nothing', () => {
    expect(interpretChunk(null)).toEqual({})
    expect(interpretChunk(7)).toEqual({})
    expect(interpretChunk({ choices: [{ delta: { tool_calls: [null] } }] })).toEqual({})
    expect(interpretChunk({ choices: [{ delta: { tool_calls: [null, { id: 'b', function: { name: 'f', arguments: '{}' } }] } }] }).toolCalls).toEqual([{ index: 1, id: 'b', name: 'f', arguments: '{}' }])
  })

  it('net-5: without a server every request says so in a plain sentence', async () => {
    const c = new RulzClient(() => ({ url: '', apiKey: '' }))
    const said = 'RulZ LLM Suite is not connected. Open it, start its server (Developer page), then try again.'
    for (const p of [c.loadSettings('m'), c.reloadMode('m', 'coding'), c.reOverview(), c.setReKit('k')]) await expect(p).rejects.toThrow(said)
    const e = await turn('')
    expect(friendlyServerError(e)).toBe(said)
    expect(clientModule.isNetworkError(e)).toBe(false)
    // Still never throws.
    expect(await c.describeReSession('s', {})).toBe(false)
  })

  it('net-5: a time limit has its own sentence', () => {
    expect(friendlyServerError(new DOMException('The operation was aborted due to timeout', 'TimeoutError'))).toMatch(/^RulZ LLM Suite took too long to answer/)
  })
})

// ---------- tool servers ----------

describe('tool servers', () => {
  it('net-6: a server that repeats its pages is asked no further, and each tool counts once', async () => {
    const d = await tempDir()
    const script = join(d, 'server.cjs')
    await fs.writeFile(
      script,
      `let n = 0
require('node:readline').createInterface({ input: process.stdin }).on('line', (l) => {
  const m = JSON.parse(l)
  const say = (result) => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: m.id, result }) + '\\n')
  if (m.method === 'initialize') say({ protocolVersion: m.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 's', version: '1' } })
  else if (m.method === 'tools/list') say({ tools: [{ name: process.argv[2] === 'new' ? 't' + n : 'same', inputSchema: { type: 'object' } }], nextCursor: process.argv[2] === 'new' ? 'c' + n++ : 'same' })
})`
    )
    const config = join(d, 'mcp.json')
    await fs.writeFile(config, JSON.stringify({ mcpServers: { rep: { command: process.execPath, args: [script] }, endless: { command: process.execPath, args: [script, 'new'] } } }))
    const servers = new ToolServers(config)
    cleanups.push(() => servers.dispose())
    expect(await within(servers.start(), 10_000)).toBeUndefined()
    const s = Object.fromEntries(servers.status().servers.map((x) => [x.name, x]))
    expect(s.rep).toMatchObject({ state: 'connected', tools: 1 })
    expect(s.rep.log.join()).toContain('did not end')
    expect(s.endless).toMatchObject({ state: 'connected', tools: 200 })
    expect(servers.find('same')?.server).toBe('rep')
  })
})

// ---------- settings ----------

describe('settings', () => {
  it('net-7: a key saved with an invisible or curly character is repaired when it is read', () => {
    expect(parseSettings({ apiKey: ' ab\u200bc\u201d ' }).apiKey).toBe('abc')
  })

  it('ui-12: a value that is not allowed leaves the setting as it is', async () => {
    const store = new SettingsStore(await tempDir())
    await store.init()
    await store.update({ approval: 'careful', maxSteps: 77, modelSampling: { m: { topK: 20, temperature: 0.5 } } })
    const next = await store.update({ approval: 'x', maxSteps: 1, theme: 'light', modelSampling: { m: { topK: 40.5, temperature: 0.7 } } } as unknown as Partial<AppSettings>)
    expect(next).toMatchObject({ approval: 'careful', maxSteps: 77, theme: 'light', modelSampling: { m: { topK: 20, temperature: 0.7 } } })
    // Not a list of models at all: kept too. A value left out is still cleared, and a model left out removed.
    expect((await store.update({ modelSampling: 5 } as unknown as Partial<AppSettings>)).modelSampling).toEqual({ m: { topK: 20, temperature: 0.7 } })
    expect((await store.update({ modelSampling: { m: { topK: undefined, temperature: 0.7 } } })).modelSampling.m.topK).toBeUndefined()
    expect((await store.update({ modelSampling: {} })).modelSampling).toEqual({})
  })
})

// ---------- the main process itself (index.ts), with the Electron stand-in ----------

describe('the main process', () => {
  const ask = (channel: string, ...args: unknown[]): Promise<any> => {
    // A request from the app's own window; any other is refused.
    const own = el.electron.BrowserWindow.all[0]?.webContents
    return Promise.resolve(el.state.handlers.get(channel)!({ sender: own, senderFrame: own?.mainFrame }, ...args))
  }
  let dir = ''
  beforeAll(async () => {
    dir = await fs.mkdtemp(join(tmpdir(), 'rulz-net-main-'))
    vi.stubEnv('RULZ_AGENT_USER_DATA', dir)
    vi.stubEnv('RULZ_AGENT_CANDIDATES', 'http://127.0.0.1:9')
    vi.stubEnv('RULZ_AGENT_MCP_CONFIG', join(dir, 'mcp.json'))
    await import('../src/main/index')
    await vi.waitFor(() => expect(el.state.contents.size).toBeGreaterThan(0), 20_000)
    await vi.waitFor(async () => expect((await ask('server:status')).status).toBe('not-found'), 20_000)
  }, 60_000)

  it('ui-2: a settings change is sent to the window', async () => {
    el.state.sent.length = 0
    const next = await ask('settings:update', { approval: 'handsoff' })
    expect(el.state.sent.filter((s) => s.channel === 'settings:changed')).toEqual([{ channel: 'settings:changed', payload: next }])
    expect(next.approval).toBe('handsoff')
  })

  it('net-7: the key is cleaned before it is saved, and the same key typed again is no change', async () => {
    expect((await ask('settings:update', { apiKey: 'abc\u200b' })).apiKey).toBe('abc')
    // A change of the key connects again (the screen says so); the same key does not.
    await ask('server:connect')
    const fetched = vi.spyOn(globalThis, 'fetch')
    cleanups.push(() => fetched.mockRestore())
    await ask('settings:update', { apiKey: 'abc\u200b' })
    expect(fetched).not.toHaveBeenCalled()
  })

  it('net-5: model settings and the RE overview explain a missing server; other refusals keep their words', async () => {
    const said = /^RulZ LLM Suite is not connected/
    for (const [channel, ...args] of [['models:loadSettings', 'm'], ['models:previewLoadSettings', 'm', {}], ['models:setLoadSettings', 'm', {}], ['models:modes', 'm'], ['models:reloadMode', 'm', 'coding'], ['re:overview'], ['re:setKit', 'k']] as [string, ...unknown[]][])
      await expect(ask(channel, ...args), channel).rejects.toThrow(said)
    await expect(ask('models:loadSettings', '')).rejects.toThrow(/^That is not a model\.$/)
  })

  it('net-5: a server that was closed since is a plain sentence too', async () => {
    const url = await serve((u, res) => {
      if (u === '/v1/models') res.end(JSON.stringify({ data: [{ id: 'm', owned_by: 'rulz', state: 'loaded' }] }))
      else res.destroy()
    })
    await ask('settings:update', { serverUrl: url })
    expect((await ask('server:connect')).status).toBe('connected')
    for (const [channel, ...args] of [['models:loadSettings', 'm'], ['re:overview'], ['re:setKit', 'k']] as [string, ...unknown[]][])
      await expect(ask(channel, ...args), channel).rejects.toThrow(/^I lost the connection to RulZ LLM Suite/)
  })

  it('files-1: with git only inside the project, a task still gets a restore point (by copying)', async () => {
    const project = join(dir, 'with-git')
    await fs.mkdir(join(project, 'bin'), { recursive: true })
    const own = join(project, 'bin', process.platform === 'win32' ? 'git.exe' : 'git')
    await fs.writeFile(own, '')
    await ask('projects:open', project)
    // The app also looks in the folders Git for Windows is installed in.
    for (const [name, value] of [['PATH', join(project, 'bin')], ...['ProgramFiles', 'ProgramFiles(x86)', 'ProgramW6432', 'LOCALAPPDATA'].map((n) => [n, join(dir, 'none')])]) {
      const before = process.env[name]
      vi.stubEnv(name, value)
      cleanups.push(() => vi.stubEnv(name, before))
    }
    el.state.sent.length = 0
    await ask('task:start', project, 'Build a shop')
    const ended = (): any => el.state.sent.map((s) => s.payload).find((p) => p?.type === 'task-end' || p?.event?.type === 'task-end')
    await vi.waitFor(() => expect(ended()).toBeTruthy(), 10_000)
    expect(JSON.stringify(el.state.sent)).not.toContain("couldn't save a restore point")
    expect((ended().task ?? ended().event.task).snapshot).toMatchObject({ kind: 'copy' })
    await ask('projects:close')
  })

  it('ui-3: a crashed window is shown again, at most twice a minute, then the owner is asked', async () => {
    const crash = async (reason = 'crashed'): Promise<number[]> => {
      el.state.contents.get('render-process-gone')?.({}, { reason, exitCode: 1 })
      await new Promise((r) => setTimeout(r, 5))
      return [el.state.reloads, el.state.dialogs]
    }
    expect(await crash('clean-exit')).toEqual([0, 0])
    expect(await crash()).toEqual([1, 0])
    expect(await crash('oom')).toEqual([2, 0])
    expect(await crash()).toEqual([2, 1])
    // "Show the window again" does.
    el.state.answer = 0
    expect(await crash()).toEqual([3, 1])
    expect(await crash()).toEqual([4, 1])
    expect(await crash()).toEqual([5, 2])
    el.state.destroyed = true
    expect(await crash()).toEqual([5, 2])
    el.state.destroyed = false
    // Closing the app: nothing is loaded again.
    el.state.appEvents.get('before-quit')!({ preventDefault: () => undefined })
    expect(await crash()).toEqual([5, 2])
    await new Promise((r) => setTimeout(r, 200))
    await fs.rm(dir, { recursive: true, force: true }).catch(() => undefined)
  })
})
