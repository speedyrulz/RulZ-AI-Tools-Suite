import { existsSync, mkdirSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { connect, type Socket } from 'node:net'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Answer } from '@shared/types'
import { CommandPipe, MAX_LINE, PIPE_FILE } from '../../src/main/commandPipe'
import { clip, later, put, release, startApp, tempFolder, until } from './helpers'

afterEach(() => vi.restoreAllMocks())

interface Found {
  version: number
  pipe: string
  key: string
  pid: number
}
const found = (dir: string): Found => JSON.parse(readFileSync(join(dir, PIPE_FILE), 'utf8'))

async function started(run: (given: { cmd: unknown; args: unknown }) => Promise<Answer<unknown>> = async ({ cmd }) => ({ ok: true, value: cmd })): Promise<{ dir: string; pipe: CommandPipe; at: Found }> {
  const dir = tempFolder()
  const pipe = new CommandPipe({ dataDir: dir, run })
  later(() => pipe.close())
  await pipe.start()
  return { dir, pipe, at: found(dir) }
}

interface Client {
  socket: Socket
  /** The answers so far. */
  got: any[]
  closed: () => boolean
  send: (...lines: unknown[]) => void
}

async function client(at: Found): Promise<Client> {
  const socket = connect(at.pipe)
  let text = ''
  let closed = false
  const got: any[] = []
  socket.setEncoding('utf8')
  socket.on('data', (more: string) => {
    const lines = (text + more).split('\n')
    text = lines.pop()!
    got.push(...lines.map((l) => JSON.parse(l)))
  })
  socket.on('error', () => undefined)
  socket.on('close', () => (closed = true))
  later(() => socket.destroy())
  await new Promise((done) => socket.once('connect', done as () => void))
  return { socket, got, closed: () => closed, send: (...lines) => void socket.write(lines.map((l) => `${JSON.stringify(l)}\n`).join('')) }
}

describe('command-line.json', () => {
  it('says where the pipe is, for this account only, is new at every start and is gone at the end', async () => {
    const { dir, pipe, at } = await started()
    expect(at).toEqual({ version: 1, pipe: expect.stringMatching(/rulz-upscaler-[0-9a-f]{32}$/), key: expect.stringMatching(/^[0-9a-f]{64}$/), pid: process.pid })
    if (process.platform === 'win32') expect(at.pipe).toMatch(/^\\\\\.\\pipe\\/)
    else for (const path of [join(dir, PIPE_FILE), at.pipe]) expect(statSync(path).mode & 0o777).toBe(0o600)
    pipe.close()
    pipe.close()
    expect(existsSync(join(dir, PIPE_FILE))).toBe(false)
    const next = new CommandPipe({ dataDir: dir, run: async () => ({ ok: true, value: 1 }) })
    later(() => next.close())
    await next.start()
    expect(found(dir).pipe).not.toBe(at.pipe)
    expect(found(dir).key).not.toBe(at.key)
    expect(readdirSync(dir).filter((n) => n.endsWith('.new'))).toEqual([])
  })

  it('takes the place of one that a crash left, and is not left when the app closes while it starts', async () => {
    const dir = join(tempFolder(), 'data')
    mkdirSync(dir)
    put(join(dir, PIPE_FILE), '{"version":1,"key":"old"}')
    const pipe = new CommandPipe({ dataDir: dir, run: async () => ({ ok: true, value: 1 }) })
    const start = pipe.start()
    pipe.close()
    await start
    const last = new CommandPipe({ dataDir: dir, run: async () => ({ ok: true, value: 1 }) })
    await last.start()
    expect(found(dir).key).toHaveLength(64)
    last.close()
    expect(existsSync(join(dir, PIPE_FILE))).toBe(false)
  })
})

describe('the pipe', () => {
  it('answers each ask with its number, whole letters in pieces too', async () => {
    const { at } = await started(async ({ args }) => ({ ok: true, value: args }))
    const c = await client(at)
    const line = Buffer.from(`${JSON.stringify({ id: 7, key: at.key, cmd: 'box', args: { name: 'Zoë 顔' } })}\n`)
    for (const byte of line) c.socket.write(Buffer.from([byte]))
    await until(() => c.got.length === 1)
    c.send({ id: 8, key: at.key, cmd: 'status' }, { id: 9, key: at.key, cmd: 'status', args: 1 })
    await until(() => c.got.length === 3)
    expect(c.got[0]).toEqual({ id: 7, ok: true, value: { name: 'Zoë 顔' } })
    expect(c.got.slice(1).map((g) => g.id)).toEqual([8, 9])
  })

  it('refuses a wrong key once, runs nothing and closes the line', async () => {
    const run = vi.fn(async () => ({ ok: true as const, value: 1 }))
    const log = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const { at } = await started(run)
    for (const key of ['', at.key.slice(0, 63), `${at.key.slice(0, 63)}x`, `${at.key}a`, undefined, 5, { length: 64 }]) {
      const c = await client(at)
      c.send({ id: 1, key, cmd: 'quit' }, { id: 2, key: at.key, cmd: 'quit' })
      await until(c.closed)
      expect(c.got).toEqual([{ id: 1, ok: false, message: expect.stringMatching(/^The key is wrong/) }])
      expect(JSON.stringify(c.got)).not.toContain(at.key)
    }
    expect([run.mock.calls, log.mock.calls]).toEqual([[], []])
  })

  it('closes the line on anything that is no ask', async () => {
    const run = vi.fn(async () => ({ ok: true as const, value: 1 }))
    const { at } = await started(run)
    const right = { key: at.key, cmd: 'status' }
    for (const bad of ['GET / HTTP/1.1\r\n\r\n', '\n', '[]\n', 'null\n', Buffer.from([0x7b, 0xff, 0x0a]), `${JSON.stringify(right)}\n`, `${JSON.stringify({ ...right, id: 'a' })}\n`]) {
      const c = await client(at)
      c.socket.write(bad)
      await until(c.closed)
      expect(c.got).toEqual([])
    }
    expect(run).not.toHaveBeenCalled()
  })

  it('takes lines of up to 1 MB, and closes the line on a longer one before its end comes', async () => {
    const { at } = await started(async ({ args }) => ({ ok: true, value: String(args).length }))
    const text = (length: number): string => {
      const bare = JSON.stringify({ id: 1, key: at.key, cmd: 'x', args: '' }).length
      return JSON.stringify({ id: 1, key: at.key, cmd: 'x', args: 'a'.repeat(length - bare) })
    }
    const c = await client(at)
    c.socket.write(`${text(MAX_LINE)}\n`)
    await until(() => c.got.length === 1)
    expect(c.got[0].ok).toBe(true)
    c.socket.write('b'.repeat(MAX_LINE + 1))
    await until(c.closed)
  })

  it('says so when an answer is too long', async () => {
    const { at } = await started(async () => ({ ok: true, value: 'a'.repeat(MAX_LINE) }))
    const c = await client(at)
    c.send({ id: 1, key: at.key, cmd: 'show' })
    await until(() => c.got.length === 1)
    expect(c.got[0]).toMatchObject({ id: 1, ok: false, message: expect.stringMatching(/too long/) })
  })

  it('serves many at once, and goes on with what somebody asked who left', async () => {
    const ends: unknown[] = []
    let go: () => void = () => undefined
    const gate = new Promise<void>((done) => (go = done))
    const { at } = await started(async ({ cmd }) => {
      if (cmd === 'follow') await gate
      ends.push(cmd)
      return { ok: true, value: cmd }
    })
    const gone = await client(at)
    gone.send({ id: 1, key: at.key, cmd: 'follow' })
    const others = await Promise.all(Array.from({ length: 20 }, () => client(at)))
    for (const [i, c] of others.entries()) c.send({ id: i, key: at.key, cmd: 'status' })
    await until(() => others.every((c) => c.got.length === 1))
    expect(others.map((c) => c.got[0].id)).toEqual(others.map((_c, i) => i))
    gone.socket.destroy()
    go()
    await until(() => ends.includes('follow'))
  })

  it('gives the last answer before it closes, and lets nobody new in', async () => {
    let go: () => void = () => undefined
    const gate = new Promise<void>((done) => (go = done))
    const { pipe, at } = await started(async () => (await gate, { ok: true, value: 'bye' }))
    const [c, idle] = [await client(at), await client(at)]
    c.send({ id: 1, key: at.key, cmd: 'quit' })
    await new Promise((done) => setTimeout(done, 30))
    pipe.close()
    await until(idle.closed)
    expect(c.closed()).toBe(false)
    // Windows lets a new one wait for as long as an old one is connected.
    if (process.platform !== 'win32') {
      const late = connect(at.pipe)
      await new Promise((done) => late.once('error', done))
    }
    go()
    await until(c.closed)
    expect(c.got).toEqual([{ id: 1, ok: true, value: 'bye' }])
  })

  it('works with the whole app: status while a long open runs', async () => {
    const a = await startApp({ how: { hold: true } })
    const dir = join(a.root, 'data')
    const pipe = new CommandPipe({ dataDir: dir, run: (given) => a.app.commands.run(given) })
    later(() => pipe.close())
    await pipe.start()
    const at = found(dir)
    const [one, two] = [await client(at), await client(at)]
    one.send({ id: 1, key: at.key, cmd: 'open', args: { path: clip(a.root) } })
    await until(() => a.state().source?.looking)
    two.send({ id: 1, key: at.key, cmd: 'status' })
    await until(() => two.got.length === 1)
    expect([two.got[0].value.file.looking, one.got]).toEqual([true, []])
    release(a)
    await until(() => one.got.length === 1)
    expect(one.got[0]).toMatchObject({ ok: true, value: { said: 'clip.mp4 is open.' } })
  })
})
