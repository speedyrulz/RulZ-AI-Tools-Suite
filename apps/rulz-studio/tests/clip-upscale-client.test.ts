// Upscaled clips: finding RulZ Video Upscaler, and talking to it over a real pipe (a socket off Windows).
import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type Server, type Socket } from 'node:net'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Aborted, appEnvironment, createUpscalerClient, Lost, NotRunning, Refused, Unreachable, type ClientDeps } from '../src/main/clipUpscale/client'
import { findUpscaler, NOT_INSTALLED, TOO_OLD } from '../src/main/clipUpscale/find'
import { makeTempDir, removeDir, waitFor } from './helpers/fakeClient'

const KEY = 'ab'.repeat(32)
const never = new AbortController().signal
let root: string
let dataDir: string
let servers: Server[]
let sockets: Socket[]

beforeEach(() => {
  root = makeTempDir()
  dataDir = join(root, 'data')
  mkdirSync(dataDir)
  servers = []
  sockets = []
})
afterEach(async () => {
  for (const s of sockets) s.destroy()
  await Promise.all(servers.map((s) => new Promise((r) => s.close(r))))
  removeDir(root)
})

type Ask = { id: number; key: string; cmd: string; args: Record<string, unknown>; only?: unknown }
const status = (over: object = {}): object => ({ stops: 2, starting: false, version: '0.6.0', file: null, engine: { status: 'ready', problem: null, models: 'ready', busy: null }, job: null, ...over })
const door = (value: unknown): void => writeFileSync(join(dataDir, 'command-line.json'), typeof value === 'string' ? value : JSON.stringify(value))

/** An upscaler that gives each ask to `reply`, and its door. */
async function serve(reply: (ask: Ask, socket: Socket) => unknown): Promise<Ask[]> {
  const asks: Ask[] = []
  const name = `rulz-upscaler-${'0123456789abcdef'.repeat(2)}`
  const pipe = process.platform === 'win32' ? `\\\\.\\pipe\\${name}` : join(dataDir, name)
  const server = createServer((socket) => {
    sockets.push(socket)
    socket.on('error', () => undefined)
    let got = ''
    socket.on('data', (c) => {
      got += String(c)
      if (!got.includes('\n')) return
      const ask = JSON.parse(got) as Ask
      asks.push(ask)
      const answer = reply(ask, socket)
      if (answer !== undefined) socket.write(typeof answer === 'string' ? answer : `${JSON.stringify({ id: ask.id, ...(answer as object) })}\n`)
    })
  })
  servers.push(server)
  await new Promise<void>((r) => server.listen(pipe, r))
  door({ version: 1, pipe, key: KEY, pid: 1 })
  return asks
}

const client = (over: Partial<ClientDeps> = {}) => createUpscalerClient({ upscaler: { file: join(root, 'app.exe'), args: ['x'], dataDir }, env: {}, launch: async () => undefined, ...over })
const error = async (p: Promise<unknown>): Promise<Error> => p.then(() => { throw new Error('it did not fail') }, (e: Error) => e)

describe('the pipe', () => {
  it('sends one command per connection with the key, and reads the status', async () => {
    const asks = await serve(() => ({ ok: true, value: status({ file: { name: 'a.mp4', path: '/a.mp4' }, job: { id: 'job-1', state: 'running', stage: 'Part 1', detail: 'x', percent: 42.5, left: 60, error: null, files: ['/r.mp4', 5] } }) }))
    expect(await client().status()).toEqual({ app: expect.stringMatching(/^[0-9a-f]{16}$/), stops: 2, starting: false, path: '/a.mp4', busy: null, job: { id: 'job-1', state: 'running', stage: 'Part 1', detail: 'x', percent: 42.5, left: 60, error: null, files: ['/r.mp4'] } })
    expect(asks).toEqual([{ id: 1, key: KEY, cmd: 'status', args: {} }])
  })

  it('sends exactly what the contract says, and never a download or a replace', async () => {
    const asks = await serve((a) => ({ ok: true, value: a.cmd === 'open' ? { turn: 7 } : status() }))
    const c = client()
    expect(await c.open('/clip.mp4', { stops: 2 }, never)).toBe(7)
    await c.setup({ size: '2k', speed: 'full' }, { open: 7, stops: 2 }, never)
    await c.start({ open: 7, stops: 2 }, never)
    await c.stop({ open: 7 })
    await c.quit()
    expect(asks.map(({ cmd, args, only }) => ({ cmd, args, only }))).toEqual([
      { cmd: 'open', args: { path: '/clip.mp4' }, only: { stops: 2 } },
      { cmd: 'set', args: { mode: 'upscale', size: '2k', speed: 'full', save: 'one', faithful: true }, only: { open: 7, stops: 2 } },
      { cmd: 'skin', args: { on: false }, only: { open: 7, stops: 2 } },
      { cmd: 'start', args: {}, only: { open: 7, stops: 2 } },
      { cmd: 'stop', args: {}, only: { open: 7 } },
      { cmd: 'quit', args: {} }
    ])
    expect(JSON.stringify(asks)).not.toMatch(/download|replace/)
  })

  it('gives the sentence and the reason of a refusal, without the key', async () => {
    await serve(() => ({ ok: false, message: `No ${KEY}.`, why: 'mode' }))
    const e = await error(client().status())
    expect(e).toBeInstanceOf(Refused)
    expect(e).toMatchObject({ message: 'No .', why: 'mode' })
  })

  it('reads an answer that comes in pieces', async () => {
    await serve((_a, socket) => {
      const whole = Buffer.from(`${JSON.stringify({ id: 1, ok: true, value: status({ file: { path: '/Ö.mp4' } }) })}\n`)
      const cut = whole.indexOf(0xc3) + 1 // in the middle of a letter
      socket.write(whole.subarray(0, cut))
      setImmediate(() => socket.write(whole.subarray(cut)))
      return undefined
    })
    expect((await client().status()).path).toBe('/Ö.mp4')
  })

  it('tells an app that left from one that does not run', async () => {
    expect(await error(client().status())).toBeInstanceOf(NotRunning)
    await serve((_a, socket) => void socket.destroy())
    const e = await error(client().status())
    expect(e).toBeInstanceOf(Lost)
    expect(e).not.toBeInstanceOf(NotRunning)
    await new Promise((r) => servers.pop()!.close(r)) // its file is still there, as after a crash
    expect(await error(client().status())).toBeInstanceOf(NotRunning)
  })

  it('refuses nonsense and an answer that is too long', async () => {
    let answer: unknown = 'nonsense\n'
    await serve(() => answer)
    const c = client()
    for (const next of ['nonsense\n', { ok: true, value: {} }, { ok: false }, `"${'x'.repeat(1024 * 1024 + 10)}`]) {
      answer = next
      expect((await error(c.status())).message).toContain('does not understand')
    }
  })

  it('a status that hangs ends in a plain sentence, an open does not end by itself', async () => {
    await serve(() => undefined)
    const c = client({ answerMs: 30 })
    const e = await error(c.status())
    expect(e).toBeInstanceOf(Unreachable)
    expect(e.message).toContain('does not answer')
    const abort = new AbortController()
    let over = false
    const opening = error(c.open('/a.mp4', {}, abort.signal)).finally(() => (over = true))
    await error(c.status()) // as long again as the limit
    await error(c.status())
    expect(over).toBe(false)
    abort.abort()
    expect(await opening).toBeInstanceOf(Aborted)
  })

  it('opens only a pipe of the documented form, and only for version 1', async () => {
    const good = `rulz-upscaler-${'a'.repeat(32)}`
    const win = (pipe: string, key = KEY) => {
      door({ version: 1, pipe, key })
      return error(client({ platform: 'win32' }).status())
    }
    for (const pipe of ['\\\\.\\pipe\\other', `\\\\server\\pipe\\${good}`, `\\\\.\\pipe\\${good}\\x`, `\\\\.\\pipe\\${good.toUpperCase()}`]) expect((await win(pipe)).message, pipe).toContain('does not understand')
    expect((await win(`\\\\.\\pipe\\${good}`, 'short')).message).toContain('does not understand')
    for (const pipe of [join(root, good), join(dataDir, 'other'), join(dataDir, 'x', good)]) {
      door({ version: 1, pipe, key: KEY })
      expect((await error(client({ platform: 'linux' }).status())).message, pipe).toContain('does not understand')
    }
    door({ version: 2, pipe: join(dataDir, good), key: KEY })
    const e = await error(client().status())
    expect(e.message).toContain('do not fit together')
    expect(e.message).not.toContain(KEY)
    door('{ half')
    expect(await error(client().status())).toBeInstanceOf(NotRunning)
  })
})

describe('starting the app', () => {
  it('leaves one that runs alone, and starts one minimized otherwise', async () => {
    const started: unknown[] = []
    const launch = vi.fn(async (file: string, args: string[], env: NodeJS.ProcessEnv) => {
      started.push({ file, args, env })
      await serve(() => ({ ok: true, value: status() }))
    })
    const c = client({ launch, env: { PATH: 'p', electron_run_as_node: '1', ELECTRON_RENDERER_URL: 'http://x' }, sleep: () => new Promise((r) => setImmediate(r)) })
    const onStart = vi.fn()
    expect((await c.ensure(never, onStart)).stops).toBe(2)
    expect(started).toEqual([{ file: join(root, 'app.exe'), args: ['x', '--minimized'], env: { PATH: 'p', ELECTRON_NO_ATTACH_CONSOLE: '1' } }])
    await c.ensure(never, onStart)
    expect(launch).toHaveBeenCalledTimes(1)
    expect(onStart).toHaveBeenCalledTimes(1)
  })

  it('gives up after a minute, when it cannot be started, and when nobody waits any more', async () => {
    let t = 0
    const sleep = async (ms: number): Promise<void> => void (t += ms)
    const launch = vi.fn(async () => undefined)
    expect((await error(client({ launch, sleep, now: () => t }).ensure(never, () => undefined))).message).toContain('within a minute')
    expect(t).toBe(60_000)
    expect(launch).toHaveBeenCalledTimes(1)
    const fails = client({ launch: async () => { throw new Error('spawn C:\\secret ENOENT') } })
    expect((await error(fails.ensure(never, () => undefined))).message).toMatch(/^RulZ Video Upscaler could not be started/)
    const abort = new AbortController()
    const e = error(client({ launch }).ensure(abort.signal, () => abort.abort()))
    expect(await e).toBeInstanceOf(Aborted)
  })

  it('waits for one that is closing, then starts it anew', async () => {
    let closing = true
    await serve(() => (closing ? { ok: false, message: 'The app is closing.' } : { ok: true, value: status() }))
    let looks = 0
    const launch = vi.fn(async () => void (closing = false))
    const sleep = async (): Promise<void> => {
      if (++looks !== 3) return
      rmSync(join(dataDir, 'command-line.json'))
      launch.mockImplementation(async () => {
        closing = false
        const pipe = process.platform === 'win32' ? `\\\\.\\pipe\\rulz-upscaler-${'0123456789abcdef'.repeat(2)}` : join(dataDir, `rulz-upscaler-${'0123456789abcdef'.repeat(2)}`)
        door({ version: 1, pipe, key: KEY })
      })
    }
    await client({ launch, sleep, now: () => 0 }).ensure(never, () => undefined)
    expect(launch).toHaveBeenCalledTimes(1)
    expect(looks).toBe(4)
  })

  it('runs the real program on its own', async () => {
    const out = join(root, 'ran.txt')
    const script = join(root, 'app.cjs')
    writeFileSync(script, `require('node:fs').writeFileSync(${JSON.stringify(out)}, JSON.stringify({ args: process.argv.slice(2), cwd: process.cwd() }))`)
    const { existsSync, readFileSync, realpathSync } = await import('node:fs')
    const abort = new AbortController()
    const c = createUpscalerClient({ upscaler: { file: process.execPath, args: [script], dataDir }, env: process.env })
    const e = error(c.ensure(abort.signal, () => undefined))
    await waitFor(() => existsSync(out) && readFileSync(out, 'utf8') !== '', 20_000, 'the program')
    abort.abort()
    expect(await e).toBeInstanceOf(Aborted)
    const ran = JSON.parse(readFileSync(out, 'utf8')) as { args: string[]; cwd: string }
    expect(ran.args).toEqual(['--minimized'])
    expect(realpathSync(ran.cwd)).toBe(realpathSync(dirname(process.execPath)))
  })

  it('cleans the environment', () => {
    expect(appEnvironment({ Electron_Run_As_Node: '1', A: 'b' })).toEqual({ A: 'b', ELECTRON_NO_ATTACH_CONSOLE: '1' })
  })
})

describe('finding it', () => {
  const exeIn = (dir: string, cmd = true): string => {
    mkdirSync(dir, { recursive: true })
    const exe = join(dir, 'RulZ Video Upscaler.exe')
    writeFileSync(exe, '')
    if (cmd) writeFileSync(join(dir, 'rulz-upscale.cmd'), '')
    return exe
  }
  const find = (env: NodeJS.ProcessEnv = {}, packaged = true) => findUpscaler({ appData: join(root, 'Roaming'), localAppData: join(root, 'Local'), env, packaged })
  const record = (launchPath: string): void => {
    mkdirSync(join(root, 'Roaming', 'RulZ AI Tools Suite'), { recursive: true })
    writeFileSync(join(root, 'Roaming', 'RulZ AI Tools Suite', 'installed.json'), JSON.stringify({ 'rulz-video-upscaler': { launchPath } }))
  }

  it('takes the one the launcher knows, else the usual folder', () => {
    expect(find()).toEqual({ ok: false, reason: NOT_INSTALLED })
    const usual = exeIn(join(root, 'Local', 'Programs', 'RulZ Video Upscaler'))
    const data = join(root, 'Roaming', 'RulZ Video Upscaler')
    expect(find()).toEqual({ ok: true, upscaler: { file: usual, args: [], dataDir: data } })
    const known = exeIn(join(root, 'elsewhere'))
    record(known)
    expect(find()).toEqual({ ok: true, upscaler: { file: known, args: [], dataDir: data } })
  })

  it('wants one with a command line', () => {
    record(exeIn(join(root, 'old'), false))
    expect(find()).toEqual({ ok: false, reason: TOO_OLD })
    expect(TOO_OLD).toContain('0.5.0 or newer')
  })

  it('follows the development variables only when it is not packaged', () => {
    const source = join(root, 'source')
    mkdirSync(join(source, 'node_modules', 'electron', 'dist'), { recursive: true })
    writeFileSync(join(source, 'node_modules', 'electron', 'path.txt'), 'electron\n')
    writeFileSync(join(source, 'node_modules', 'electron', 'dist', 'electron'), '')
    const env = { STUDIO_UPSCALER_APP: source, STUDIO_UPSCALER_DATA: dataDir }
    expect(find(env, false)).toEqual({ ok: true, upscaler: { file: join(source, 'node_modules', 'electron', 'dist', 'electron'), args: [source, `--user-data-dir=${dataDir}`], dataDir } })
    const exe = exeIn(join(root, 'dev'), false)
    expect(find({ STUDIO_UPSCALER_APP: exe }, false)).toMatchObject({ ok: true, upscaler: { file: exe, args: [] } })
    expect(find({ STUDIO_UPSCALER_APP: join(root, 'nothing') }, false)).toEqual({ ok: false, reason: NOT_INSTALLED })
    expect(find(env, true)).toEqual({ ok: false, reason: NOT_INSTALLED })
  })
})
