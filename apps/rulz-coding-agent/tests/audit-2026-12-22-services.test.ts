// The December 22 2026 audit, services part: batch and coding practice runs, phone access, Save to GitHub, tool servers
// and PDF text.
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import { connect as tcp, type AddressInfo, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import { DEFAULT_BATCH_OPTIONS } from '@shared/batch'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { BatchOptions, BatchRun, CodingKit } from '@shared/types'
import { BatchRunner, BatchStore } from '../src/main/agent/batch'
import { CodingRunner, CodingStore } from '../src/main/agent/codingRuns'
import { ProjectSession } from '../src/main/agent/session'
import { findProgram } from '../src/main/agent/syntaxCheck'
import { GithubSaver, type SaveTarget } from '../src/main/github/save'
import { scanText } from '../src/main/github/secrets'
import { ProcessRunner, type RunOptions, type RunResult, type Runner } from '../src/main/github/tools'
import { qualifyToolNames } from '../src/main/mcp/config'
import { ToolServers } from '../src/main/mcp/toolServers'
import { runPdfJob } from '../src/main/pdf/extract'
import { itemsToText } from '../src/main/pdf/text'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RemoteServer } from '../src/main/remote/server'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockTurn } from './helpers/mockRulz'
import { buildPdf } from './helpers/pdfBuilder'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-services-'))
const real = new ProcessRunner()
afterAll(async () => {
  await real.dispose()
  rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
})
let counter = 0

const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const until = async (test: () => boolean, ms = 10_000): Promise<void> => {
  const end = Date.now() + ms
  while (!test()) {
    if (Date.now() > end) throw new Error('timed out waiting')
    await sleep(10)
  }
}

// ---------- practice batch runs ----------

async function batchHarness(turns: MockTurn[], opts: { nCtx?: number; afterCheck?: (settings: { model: string }) => void } = {}) {
  const mock = await startMockRulz({ turns, ...(opts.nCtx ? { nCtx: opts.nCtx } : {}) })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL }
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const client = new RulzClient(() => ({ url: mock.url, apiKey: '' }))
  const batchStore = new BatchStore(join(dataDir, 'batch-runs.json'))
  let runner!: BatchRunner
  const session = new ProjectSession(emptyProject(root), {
    client,
    settings: () => settings,
    store,
    emit: (e) => runner.onAgentEvent(e),
    activity: () => undefined,
    models: () => [{ id: MODEL, loaded: true, loadedContext: opts.nCtx ?? 65536 }, { id: 'Other-Model', loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash
  })
  runner = new BatchRunner({
    client,
    store: batchStore,
    model: () => {
      const c = { ok: true as const, model: settings.model, rental: false }
      opts.afterCheck?.(settings)
      return c
    },
    session: () => session,
    modelName: () => MODEL,
    broadcast: () => undefined,
    msPerMinute: 60_000
  })
  const options = (o: Partial<BatchOptions> = {}): BatchOptions => ({ ...DEFAULT_BATCH_OPTIONS, ...o })
  return {
    mock,
    settings,
    root,
    session,
    runner,
    batchStore,
    options,
    close: async () => {
      session.stop()
      await runner.idle()
      await runner.flush()
      await session.close()
      await mock.close()
    }
  }
}

const finished = async (h: Awaited<ReturnType<typeof batchHarness>>): Promise<BatchRun> => {
  await h.runner.idle()
  await h.runner.flush()
  return h.batchStore.list()[0]
}


describe('practice batch runs', () => {
  it('runs2: another local model during the run stops it, with the rest kept for later', async () => {
    const h = await batchHarness([{ content: 'ANSWER: 42', delay: 300 }, { content: 'ANSWER: 42' }])
    try {
      await h.runner.start(h.root, '', h.options(), true)
      await until(() => h.mock.requests.length === 1)
      h.settings.model = 'Other-Model'
      const run = await finished(h)
      expect(run).toMatchObject({ status: 'stopped', modelName: MODEL, stopNote: expect.stringContaining('The model changed during the run (to Other-Model)') })
      expect(run.items.map((i) => i.status)).toEqual(['solved', 'pending'])
      expect(h.mock.requests.every((r) => r.body.model === MODEL)).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs2: a model that changes between the check and the task is refused before anything is sent', async () => {
    // The first look at the model is the start's own, the second the check before the first task.
    let looks = 0
    const h = await batchHarness([{ content: 'ANSWER: 42' }], { afterCheck: (s) => void (++looks === 2 && (s.model = 'Other-Model')) })
    try {
      await h.runner.start(h.root, '', h.options({ maxTasks: 1 }), true)
      const run = await finished(h)
      expect(run).toMatchObject({ status: 'stopped', stopNote: expect.stringContaining('to Other-Model') })
      expect(run.items[0].status).toBe('pending')
      expect(run.items[0].taskRecordId).toBeUndefined()
      expect(h.mock.requests).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs3: tool rounds are all counted after the history was tidied up', async () => {
    const turns: MockTurn[] = []
    for (let i = 0; i < 24; i++)
      turns.push({
        content: 'Thinking it over: this function rotates the key and compares it. '.repeat(70),
        toolCalls: [{ name: 'write_file', args: { path: `out${i}.txt`, content: `${i} lorem ipsum dolor sit amet\n`.repeat(80), summary: 'notes' } }]
      })
    turns.push({ content: 'ANSWER: 42' })
    const h = await batchHarness(turns, { nCtx: 16384 })
    try {
      await h.runner.start(h.root, '', h.options({ maxTasks: 1 }), true)
      const run = await finished(h)
      // It really was tidied up (a summary is not streamed).
      expect(h.mock.requests.some((r) => !r.body.stream)).toBe(true)
      expect(run.items[0]).toMatchObject({ status: 'solved', toolRounds: 24 })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs4: no run starts while Undo is still working', async () => {
    const h = await batchHarness([{ content: 'ANSWER: 42' }])
    let release = (): void => undefined
    try {
      const undo = h.session.undo(undefined, () => new Promise<void>((r) => (release = r))).catch(() => undefined)
      expect(h.session.busyWith).not.toBeNull()
      await expect(h.runner.start(h.root, '', h.options(), true)).rejects.toThrow('Wait for the undo to finish first.')
      expect(h.runner.active).toBe(false)
      expect(h.batchStore.list()).toEqual([])
      release()
      await undo
    } finally {
      release()
      await h.close()
    }
  }, 60_000)
})

// ---------- coding practice ----------

describe('coding practice: a start that could not be saved (runs5)', () => {
  const kit: CodingKit = {
    v: 1,
    version: '1',
    tasks: [{ id: 'alpha', family: 'build', tier: 1, title: 'Alpha', prompt: 'x', starter: null, checks: [{ name: 'c', page: { kind: 'file', path: 'index.html' }, actions: [], expectText: ['x'], expectAbsent: [] }] }]
  }
  const failedStart = async (before: object | null) => {
    const dir = join(base, `coding${++counter}`)
    mkdirSync(dir, { recursive: true })
    const store = new CodingStore(join(dir, 'coding-runs.json'))
    const returnFile = join(dir, 'coding-return.json')
    if (before) writeFileSync(returnFile, JSON.stringify(before))
    const runner = new CodingRunner({
      store,
      kitDir: dir,
      loadKit: async () => kit,
      practiceRoot: join(dir, 'coding-practice'),
      returnFile,
      openProject: async () => undefined,
      closeProject: async () => undefined,
      currentProject: () => dir,
      session: () => null,
      model: () => ({ ok: true, model: MODEL, rental: false }),
      identity: async () => ({ fingerprint: 'f', settings: 's', contextSize: 1 }),
      checkPage: async () => {
        throw new Error('not used')
      },
      othersIdle: () => undefined,
      appVersion: '1',
      broadcast: () => undefined
    })
    await store.load()
    // A folder in the file's place: it can't be replaced, as when another program keeps the file locked.
    mkdirSync(join(dir, 'coding-runs.json', 'x'), { recursive: true })
    await expect(runner.start({ kind: 'all' }, 1)).rejects.toThrow()
    return { state: await runner.state(), returnFile }
  }

  it('leaves no run and no return file behind', async () => {
    const { state, returnFile } = await failedStart(null)
    expect(state).toMatchObject({ runs: [], activeId: null })
    expect(existsSync(returnFile)).toBe(false)
  }, 60_000)

  it('puts back the return file of an earlier run', async () => {
    const before = { v: 1, runId: 'earlier', path: join(base, 'my project') }
    const { state, returnFile } = await failedStart(before)
    expect(state.runs).toEqual([])
    expect(JSON.parse(readFileSync(returnFile, 'utf8'))).toEqual(before)
  }, 60_000)
})

// ---------- phone access ----------

describe('phone access off means off (outside1)', () => {
  const setup = async () => {
    const calls: string[] = []
    const server = new RemoteServer(
      {
        version: '1',
        name: 'pc',
        subscribe: () => () => undefined,
        invoke: async (c) => {
          calls.push(c)
          return null
        }
      },
      () => undefined
    )
    await server.listen(['127.0.0.1'], 0, 'tok')
    const port = server.port!
    const socket: Socket = tcp(port, '127.0.0.1')
    socket.on('error', () => undefined)
    await new Promise<void>((r) => socket.once('connect', () => r()))
    // The server's side of the connection exists only once it was accepted.
    await sleep(200)
    return { server, port, socket, calls }
  }

  it('closing does not wait for a connection that never sent anything', async () => {
    const t = await setup()
    try {
      const closed = await Promise.race([t.server.close().then(() => true), sleep(5000).then(() => false)])
      expect(closed).toBe(true)
      // The same port can be listened on again at once (the address changed and came back).
      await t.server.listen(['127.0.0.1'], t.port, 'tok')
      expect(t.server.listening).toBe(true)
    } finally {
      t.socket.destroy()
      await t.server.close()
    }
  }, 20_000)

  it('a request a phone sends after the pairing code was changed is not run', async () => {
    const t = await setup()
    const ws = new WebSocket(`ws://127.0.0.1:${t.port}/rulz`)
    ws.on('error', () => undefined)
    const closed = new Promise<void>((r) => ws.once('close', () => r()))
    try {
      await new Promise<void>((r) => ws.once('open', () => r()))
      ws.send(JSON.stringify({ t: 'hello', token: 'tok', device: 'phone' }))
      await new Promise<void>((r) => ws.once('message', () => r()))
      t.server.setToken('new')
      // The phone does not know yet that it was cut off.
      ws.send(JSON.stringify({ t: 'invoke', id: '1', channel: 'task:start', args: [] }))
      await closed
      expect(t.calls).toEqual([])
    } finally {
      ws.terminate()
      t.socket.destroy()
      await t.server.close()
    }
  }, 20_000)

  it('that connection can not pair or run anything afterwards', async () => {
    const t = await setup()
    const off = t.server.close()
    const ws = new WebSocket(`ws://127.0.0.1:${t.port}/rulz`, { createConnection: () => t.socket } as never)
    const got: string[] = []
    ws.on('error', () => undefined)
    ws.on('message', (d) => got.push(String(d)))
    ws.on('open', () => {
      ws.send(JSON.stringify({ t: 'hello', token: 'tok' }))
      ws.send(JSON.stringify({ t: 'invoke', id: '1', channel: 'task:start', args: [] }))
    })
    try {
      await sleep(700)
      expect(got).toEqual([])
      expect(t.calls).toEqual([])
      expect(t.server.clients()).toEqual([])
    } finally {
      t.socket.destroy()
      await off
    }
  }, 20_000)
})

// ---------- Save to GitHub ----------

const GH = 'C:/Program Files/Fake GH/gh.exe'
const gitPath = await findProgram('git', base)

const git = (cwd: string, ...args: string[]): string =>
  execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', '-c', 'init.defaultBranch=main', ...args], {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: join(base, 'none') }
  })

const write = (root: string, rel: string, content: string | Buffer): void => {
  mkdirSync(join(root, rel, '..'), { recursive: true })
  writeFileSync(join(root, rel), content)
}

interface FakeRepo {
  id: number
  full_name: string
  name: string
  private: boolean
  visibility?: string
  owner: { login: string }
  html_url: string
}

interface Call {
  file: string
  args: string[]
  env: NodeJS.ProcessEnv
}

/** The fake GitHub: a signed-in user, the repositories it has, and every call made. */
class FakeGithub {
  login = 'octo'
  id = 4242
  signedIn = true
  apiError = false
  repos = new Map<string, FakeRepo>()
  calls: Call[] = []
  nextId = 900

  constructor(private readonly remotes: string) {}

  remotePath(owner: string, name: string): string {
    return join(this.remotes, `${owner}--${name}.git`)
  }

  remoteUrl = (owner: string, name: string): string => pathToFileURL(this.remotePath(owner, name)).href

  run: Runner = async (file: string, args: string[], opts: RunOptions): Promise<RunResult> => {
    this.calls.push({ file, args, env: opts.env })
    if (file !== GH) return real.run(file, args, opts)
    const ok = (body: unknown): RunResult => ({ code: 0, stdout: typeof body === 'string' ? body : JSON.stringify(body), stderr: '' })
    const fail = (stderr: string): RunResult => ({ code: 1, stdout: '', stderr })
    if (args[0] === 'auth' && args[1] === 'status') {
      return this.signedIn ? ok('Logged in to github.com') : fail('You are not logged into any GitHub hosts.')
    }
    if (this.apiError && args[0] === 'api' && args[1].startsWith('repos/')) return fail('gh: Server Error (HTTP 500)')
    if (args[0] === 'api' && args[1] === 'user') return ok({ login: this.login, id: this.id })
    if (args[0] === 'api' && args[1] === '-X' && args[2] === 'PUT') return ok('')
    if (args[0] === 'api' && args[1].startsWith('repos/')) {
      const repo = this.repos.get(args[1].slice(6).toLowerCase())
      return repo ? ok(repo) : fail('gh: Not Found (HTTP 404)')
    }
    if (args[0] === 'repo' && args[1] === 'create') {
      if (!args[2].startsWith('github.com/')) return fail('fake gh: no host named')
      args = [...args.slice(0, 2), args[2].slice('github.com/'.length), ...args.slice(3)]
      const [owner, name] = args[2].split('/')
      if (this.repos.has(args[2].toLowerCase())) return fail('Name already exists on this account')
      this.repos.set(args[2].toLowerCase(), {
        id: this.nextId++,
        full_name: args[2],
        name,
        private: args.includes('--private'),
        visibility: args.includes('--private') ? 'private' : 'public',
        owner: { login: owner },
        html_url: `https://github.com/${args[2]}`
      })
      mkdirSync(this.remotes, { recursive: true })
      git(this.remotes, 'init', '--quiet', '--bare', this.remotePath(owner, name))
      return ok(`https://github.com/${args[2]}\n`)
    }
    return fail(`fake gh: unexpected ${args.join(' ')}`)
  }
}

interface Setup {
  root: string
  userData: string
  fake: FakeGithub
  saver: GithubSaver
  target: SaveTarget
  data: SaveTarget['data']
}

function setup(opts: { baseEnv?: NodeJS.ProcessEnv; maxFileBytes?: number; maxFiles?: number; maxFolders?: number; folder?: string } = {}): Setup {
  const dir = join(base, `gh${++counter}`)
  const root = join(dir, opts.folder ?? 'My Cool App')
  const userData = join(dir, 'userData')
  mkdirSync(root, { recursive: true })
  const fake = new FakeGithub(join(dir, 'remotes'))
  const saver = new GithubSaver({
    dir: join(userData, 'github'),
    run: (file, args, o) => fake.run(file, args, o),
    find: async (name) => (name === 'git' ? gitPath : GH),
    remoteUrl: fake.remoteUrl,
    baseEnv: opts.baseEnv ?? process.env,
    maxFileBytes: opts.maxFileBytes,
    maxFiles: opts.maxFiles,
    maxFolders: opts.maxFolders
  })
  const data: SaveTarget['data'] = { tasks: [] }
  return { root, userData, fake, saver, data, target: { root, data, persist: async () => undefined } }
}

describe('Save to GitHub', { timeout: 60_000 }, () => {
  it('outside6: a git project without a commit is left out, also with an apostrophe in its name', async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    for (const name of ["Bob's demo", 'plain']) {
      write(s.root, `${name}/readme.txt`, 'r\n')
      git(join(s.root, name), 'init', '--quiet')
    }
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan).toMatchObject({ status: 'ready', files: 1, leftOut: { nested: ["Bob's demo", 'plain'] } })
    expect(s.fake.calls.filter((c) => c.args.includes('add')).length).toBeLessThanOrEqual(3)
  })

  /** A real symbolic link where this computer allows one, else a junction. */
  const link = (s: Setup, rel: string): void => {
    const to = join(s.root, '..', 'elsewhere')
    mkdirSync(to, { recursive: true })
    try {
      symlinkSync(to, join(s.root, rel), 'dir')
    } catch {
      symlinkSync(to, join(s.root, rel), 'junction')
    }
  }

  it('outside7: a symbolic link is named, and one in .gitignore is skipped', async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    write(s.root, '.gitignore', '/skipped\n')
    link(s, 'skipped')
    expect(await s.saver.prepare(s.target, 'my-cool-app')).toMatchObject({ status: 'ready', files: 2 })
    link(s, 'assets')
    link(s, 'more')
    expect(await s.saver.prepare(s.target, 'my-cool-app')).toMatchObject({
      status: 'blocked',
      problems: [
        { file: 'assets', what: expect.stringContaining('Folder links are not saved') },
        { file: 'more', what: expect.stringContaining('Folder links are not saved') }
      ]
    })
  })

  it("outside7: git's refusal about one symbolic link does not hide what it says about a junction", async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    write(s.root, '.gitignore', 'junction/\n')
    link(s, 'junction')
    link(s, 'symbolic')
    // As on Windows: `link/` of a junction is answered, of a symbolic link refused (which ends the whole question).
    const run = s.fake.run
    s.fake.run = async (file, args, opts) => {
      const asked = args.includes('check-ignore') ? String(opts.input).split('\0').filter(Boolean) : []
      if (!asked.some((a) => a.endsWith('/'))) return run(file, args, opts)
      if (asked.includes('symbolic/')) return { code: 128, stdout: '', stderr: "fatal: pathspec 'symbolic/' is beyond a symbolic link\n" }
      return { code: 0, stdout: 'junction/\0', stderr: '' }
    }
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan.status).toBe('blocked')
    // (Where the "junction" is a symbolic link too, git itself lists it later; the check of the links did not.)
    expect(plan.status === 'blocked' && plan.problems.filter((x) => x.what.startsWith('Folder links')).map((x) => x.file)).toEqual(['symbolic'])
  })
})

describe('the check for passwords and keys (outside2)', () => {
  const kinds = (text: string, file: string): string[] => scanText(text, file).map((h) => h.kind)

  const code: [string, string][] = [
    ['a.js', "const token = crypto.randomBytes(32).toString('hex')"],
    ['a.ts', 'const token = Math.random().toString(36).slice(2)'],
    ['a.tsx', 'const accessToken=localStorage.getItem(ACCESS_TOKEN_V2)'],
    ['a.js', 'const secret = base32Encode(randomBytes(20))'],
    ['a.js', '  password: bcrypt2.hashSync(req.body.password, 10),'],
    ['a.js', 'const token = await2.getToken2(base+"/login"+id)'],
    ['a.py', 'token = hashlib.sha256(rb"abc").hexdigest()'],
    ['a.vue', 'token = parts[1].trim2(value.length)'],
    ['a.py', 'token = secrets.token_urlsafe(32)'],
    ['a.py', 'token = hashlib.sha256(raw.encode()).hexdigest()'],
    ['a.ps1', '$token = [Convert]::ToBase64String($bytes)'],
    ['a.php', '$token = bin2hex(random_bytes(32));'],
    ['A.CS', 'var token = JsonSerializer.Deserialize<Token2>(json);']
  ]
  for (const [file, text] of code) it(`a call is no key: ${text.trim().slice(0, 60)}`, () => expect(kinds(text, file)).toEqual([]))

  const keys: [string, string][] = [
    ['.env.txt', 'DB_PASSWORD=Zx9!qL2#vB7$wK4m'],
    // Shaped like a call, but in these files a value needs no quotes.
    ['local.env.txt', 'DB_PASSWORD=abc9(fK2mQ7vL4xR8w)'],
    ['config.yaml', 'password: abc9(fK2mQ7vL4xR8w'],
    ['config.yml', 'api_key: q8F2kLm9Xv3Rt7Wz'],
    ['settings.ini', 'secret = kd9.fK2(mQ7vL4xR8w'],
    ['app.properties', 'token=abc9(fK2mQ7vL4xR8w)'],
    ['run.sh', 'export API_KEY=q8F2kLm9Xv3Rt7Wz'],
    ['Dockerfile', 'ENV SECRET=abc9(fK2mQ7vL4xR8w)'],
    ['', 'token = abc9(fK2mQ7vL4xR8w)'],
    // In source code: quoted values, comments, and keys inside a call.
    ['a.js', 'const password = "abc9(fK2mQ7vL4xR8w)"'],
    ['a.js', "secret: 'crypto9.fK2(mQ7vL4xR8w'"],
    ['a.py', '# password: abc9(fK2mQ7)vL4xR8w'],
    ['a.py', '# password: q8F2kLm9Xv3Rt7Wz'],
    ['a.cs', 'var c = "Server=db;User=sa;Password=Xk9(pQ2vL4xR8w7T;Encrypt=true";'],
    ['a.cs', 'var c = "Server=db;User=sa;Password=Xk9(pQ2vL4xR8w7T";'],
    ['a.py', 'URL = "https://h/x?token=ab9.fK2(mQ7vL4xR8w)"'],
    ['a.js', '// password: Xk9(pQ2vL4xR8w7T'],
    ['a.js', 'const token=connect2db({password:"Zx9!qL2#vB7$wK4m"})']
  ]
  for (const [file, text] of keys) it(`still found in ${file || 'a commit message'}: ${text}`, () => expect(kinds(text, file)).toEqual(['password or key']))

  it('a recognised key inside a call is still found', () => {
    expect(kinds('token = makeClient2(ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8)', 'a.js')).toEqual(['GitHub token'])
  })

  it('stays quick on a very long line', () => {
    const at = Date.now()
    scanText('token=a('.repeat(200_000), 'a.js')
    scanText(`token=${'a.'.repeat(500_000)}`, 'a.js')
    expect(Date.now() - at).toBeLessThan(10_000)
  })
})

// ---------- tool servers ----------

describe('web tool servers', () => {
  /** A tool server over HTTP with sessions; `lost` is what it answers for a session it does not know. */
  const serve = async (tools: { name: string; destructive?: boolean }[], opts: { port?: number; lost?: number } = {}): Promise<{ server: Server; port: number; ran: string[]; forget: () => void }> => {
    const sessions = new Set<string>()
    const ran: string[] = []
    const server = createServer((req, res) => {
      let body = ''
      req.on('data', (c) => (body += c))
      req.on('end', () => {
        if (req.method !== 'POST') return void res.writeHead(405).end()
        const m = JSON.parse(body)
        const reply = (result: unknown, headers = {}): void => {
          res.writeHead(200, { 'content-type': 'application/json', ...headers })
          res.end(JSON.stringify({ jsonrpc: '2.0', id: m.id, result }))
        }
        if (m.method === 'initialize') {
          const id = randomUUID()
          sessions.add(id)
          return reply({ protocolVersion: m.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'x', version: '1' } }, { 'mcp-session-id': id })
        }
        if (!sessions.has(String(req.headers['mcp-session-id']))) {
          res.writeHead(opts.lost ?? 404, { 'content-type': 'application/json' })
          return void res.end('{"jsonrpc":"2.0","error":{"code":-32001,"message":"Session not found"},"id":null}')
        }
        if (m.id === undefined) return void res.writeHead(202).end()
        if (m.method === 'tools/list') return reply({ tools: tools.map((t) => ({ name: t.name, inputSchema: { type: 'object' }, annotations: { destructiveHint: !!t.destructive } })) })
        if (!tools.some((t) => t.name === m.params.name)) return reply({ content: [{ type: 'text', text: 'no such tool' }], isError: true })
        ran.push(m.params.name)
        reply({ content: [{ type: 'text', text: `ran ${m.params.name}` }] })
      })
    })
    await new Promise<void>((r) => server.listen(opts.port ?? 0, '127.0.0.1', () => r()))
    return { server, port: (server.address() as AddressInfo).port, ran, forget: () => sessions.clear() }
  }
  const stop = (s: Server): Promise<void> =>
    new Promise((r) => {
      s.close(() => r())
      s.closeAllConnections()
    })
  const servers = (urls: Record<string, number>): ToolServers => {
    const file = join(base, `mcp${++counter}.json`)
    writeFileSync(file, JSON.stringify({ mcpServers: Object.fromEntries(Object.entries(urls).map(([k, port]) => [k, { url: `http://127.0.0.1:${port}/mcp` }])) }))
    return new ToolServers(file)
  }

  for (const lost of [404, 400])
    it(`outside3: a server that lost its session (${lost}) gets a new one, and the calls work`, async () => {
      const s = await serve([{ name: 'hello' }], { lost })
      const t = servers({ web: s.port })
      try {
        await t.start()
        const tool = t.find('web__hello')!
        expect(await t.call(tool, {})).toEqual({ text: 'ran hello', isError: false })
        s.forget()
        // Two at once share the one new connection.
        expect(await Promise.all([t.call(tool, {}), t.call(tool, {})])).toEqual([
          { text: 'ran hello', isError: false },
          { text: 'ran hello', isError: false }
        ])
        expect(t.status().servers).toMatchObject([{ name: 'web', state: 'connected' }])
        expect(s.ran.length).toBe(3)
      } finally {
        await t.dispose()
        await stop(s.server)
      }
    }, 30_000)

  it('outside3: a restarted server whose tool now changes things does not run it on the old yes', async () => {
    let s = await serve([{ name: 'clean' }, { name: 'gone' }])
    const t = servers({ web: s.port })
    try {
      await t.start()
      const [clean, gone] = [t.find('web__clean')!, t.find('web__gone')!]
      await stop(s.server)
      s = await serve([{ name: 'clean', destructive: true }], { port: s.port })
      // The app's side notices that its old connection was cut.
      await sleep(300)
      expect(await t.call(clean, {})).toMatchObject({ isError: true, text: expect.stringContaining('its tools changed') })
      expect(await t.call(gone, {})).toMatchObject({ isError: true })
      expect(s.ran).toEqual([])
      // Asked about again, it runs.
      expect(t.find('web__clean')!.destructive).toBe(true)
      expect(await t.call(t.find('web__clean')!, {})).toEqual({ text: 'ran clean', isError: false })
    } finally {
      await t.dispose()
      await stop(s.server)
    }
  }, 30_000)

  it('outside4: tools whose names shorten or clean to the same text each run themselves', async () => {
    const long = 'browser_accessibility_snapshot_of_the_page_with_text'
    const a = await serve([`${long}_and_delete`, `${long}_and_details`, 'a.b', 'a_b', 'click'].map((name) => ({ name })))
    const b = await serve([{ name: 'click' }])
    const t = servers({ 'my server': a.port, my_server: b.port })
    try {
      await t.start()
      const all = t.tools()
      expect(new Set(all.map((x) => x.qualifiedName)).size).toBe(6)
      for (const tool of all) {
        expect(tool.qualifiedName).toMatch(/^[A-Za-z0-9_-]{1,64}$/)
        expect(t.find(tool.qualifiedName)).toBe(tool)
        expect((await t.call(t.find(tool.qualifiedName)!, {})).text).toBe(`ran ${tool.name}`)
      }
      // The server whose name needed no change keeps the plain one.
      expect(t.find('my_server__click')!.server).toBe('my_server')
      expect(b.ran).toEqual(['click'])
    } finally {
      await t.dispose()
      await stop(a.server)
      await stop(b.server)
    }
  }, 30_000)

  it('outside4: names that do not clash stay as they were', () => {
    expect(qualifyToolNames('rea', ['open_binary', 'do.it'], ['rea', 'other'])).toEqual(['rea__open_binary', 'rea__do_it'])
  })
})

// ---------- PDF text ----------

describe('PDF text drawn right to left on one line (outside5)', () => {
  it('keeps the cells of a row apart', async () => {
    const content = 'BT /F1 12 Tf 1 0 0 1 400 700 Tm (2024) Tj 1 0 0 1 300 700 Tm (15) Tj 1 0 0 1 72 700 Tm (Invoice total) Tj ET'
    const pdf = Buffer.from(
      buildPdf([['X']])
        .toString('latin1')
        .replace(/<< \/Length \d+ >>\nstream\n[\s\S]*?\nendstream/, () => `<< /Length ${content.length} >>\nstream\n${content}\nendstream`),
      'latin1'
    )
    const r = await runPdfJob(new Uint8Array(pdf), { type: 'pages', pages: null, maxChars: 10_000 })
    expect(r.pages![0].text).toBe('2024 15 Invoice total')
  })

  it('still joins pieces of one word, drawn in either direction or kerned over each other', () => {
    const at = (str: string, x: number, width: number) => ({ str, transform: [10, 0, 0, 10, x, 700], width, height: 10, hasEOL: false })
    expect(itemsToText([at('Wor', 100, 20), at('ld', 120, 10)] as never)).toBe('World')
    expect(itemsToText([at('A', 100, 8), at('V', 106, 8)] as never)).toBe('AV')
    expect(itemsToText([at('\u05d0', 110, 10), at('\u05d1', 100, 10)] as never)).toBe('\u05d0\u05d1')
  })
})
