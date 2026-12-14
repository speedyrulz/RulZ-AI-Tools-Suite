// Regression tests for the 2026-12 audit: remote server sockets and lockout, the API key sent to guessed
// addresses, and replies cut off mid-stream.
import { createServer, type Server } from 'node:http'
import { connect, type AddressInfo } from 'node:net'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import { DEFAULT_SETTINGS, REMOTE_PROTOCOL } from '../src/shared/defaults'
import { REMOTE_PATH, RemoteServer, type RemoteHost } from '../src/main/remote/server'
import { findServer, RulzClient } from '../src/main/rulz/client'
import { SseParser } from '../src/main/rulz/sse'
import { startMockRulz } from './helpers/mockRulz'

const host: RemoteHost = {
  version: '9.9.9',
  name: 'test-pc',
  subscribe: () => () => undefined,
  invoke: async (channel, args) => (channel === 'settings:get' ? { ...DEFAULT_SETTINGS } : { echo: args })
}

let remote: RemoteServer | null = null
const toClose: { close: () => Promise<void> }[] = []
const sockets: Server[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  await remote?.close()
  remote = null
  for (const s of toClose.splice(0)) await s.close()
  for (const s of sockets.splice(0)) await new Promise<void>((r) => s.close(() => r()))
})

async function startRemote(token = 'right-code'): Promise<number> {
  remote = new RemoteServer(host, () => undefined)
  await remote.listen(['127.0.0.1'], 0, token)
  return remote.port!
}

/** Pairs once with `code` and resolves the reply (denied, or welcome). */
function hello(port: number, code: string): Promise<{ t: string; reason?: string }> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`ws://127.0.0.1:${port}${REMOTE_PATH}`)
    ws.once('error', reject)
    ws.once('message', (d) => {
      resolve(JSON.parse(d.toString()))
      ws.terminate()
    })
    ws.once('open', () => ws.send(JSON.stringify({ t: 'hello', token: code, device: 'Pixel', protocol: REMOTE_PROTOCOL })))
  })
}

describe('B7: a connection reset during the upgrade', () => {
  it('does not raise an uncaught error and the server keeps working', async () => {
    const port = await startRemote()
    const uncaught: unknown[] = []
    const onUncaught = (e: unknown): void => void uncaught.push(e)
    process.on('uncaughtException', onUncaught)
    try {
      for (const path of ['/wrong-path', REMOTE_PATH]) {
        await new Promise<void>((resolve) => {
          const s = connect(port, '127.0.0.1', () => {
            // A wrong path (404 and end), or a right one from a forbidden origin (403 and end), then an abrupt reset.
            s.write(`GET ${path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: https://evil.example\r\n\r\n`)
          })
          // Reset only after the server has answered and ended its side: that is when it has no error listener.
          s.once('data', () => s.resetAndDestroy())
          s.on('error', () => undefined)
          s.on('close', () => resolve())
        })
      }
      await new Promise((r) => setTimeout(r, 200))
      expect(uncaught).toEqual([])
      expect(await hello(port, 'right-code')).toMatchObject({ t: 'welcome' })
    } finally {
      process.off('uncaughtException', onUncaught)
    }
  })

})

describe('B11: pairing failures', () => {
  it('a new code clears the lockout of a phone that kept trying the old one', async () => {
    const port = await startRemote('code-one')
    for (let i = 0; i < 10; i++) expect(await hello(port, 'wrong')).toMatchObject({ t: 'denied' })
    expect(await hello(port, 'code-one')).toEqual({ t: 'denied', reason: 'locked' })
    remote!.setToken('code-two')
    expect(await hello(port, 'code-two')).toMatchObject({ t: 'welcome' })
  })

  it('wrong codes from more than ten minutes ago no longer count', async () => {
    const port = await startRemote()
    const real = Date.now()
    let offset = 0
    vi.spyOn(Date, 'now').mockImplementation(() => real + offset)
    for (let i = 0; i < 9; i++) expect(await hello(port, 'wrong')).toEqual({ t: 'denied', reason: 'wrong-code' })
    offset = 11 * 60_000
    // Old: this would be the tenth failure and lock the address. Now the count starts over.
    expect(await hello(port, 'wrong')).toEqual({ t: 'denied', reason: 'wrong-code' })
    expect(await hello(port, 'right-code')).toMatchObject({ t: 'welcome' })
  })
})

/** An LM Studio look-alike that records the Authorization header of every request. */
async function otherServer(): Promise<{ url: string; auth: (string | undefined)[] }> {
  const auth: (string | undefined)[] = []
  const server = createServer((req, res) => {
    auth.push(req.headers.authorization)
    res.writeHead(req.url === '/health' ? 200 : 401, { 'Content-Type': 'application/json' }).end(JSON.stringify({ status: 'ok' }))
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  sockets.push(server)
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, auth }
}

describe('B12: the API key goes to the owner\'s address, and to a guessed one only after it says it is RulZ', () => {
  it('does not send the key to another server on a guessed address', async () => {
    const lm = await otherServer()
    const info = await findServer([lm.url], 'secret-key')
    expect(info).toMatchObject({ status: 'other-server', otherUrl: lm.url })
    expect(lm.auth.filter(Boolean)).toEqual([])
  })

  it('still connects to a real RulZ server with a key, trusted or guessed', async () => {
    const rulz = await startMockRulz({ apiKey: 'secret-key' })
    toClose.push(rulz)
    expect(await findServer([rulz.url], 'secret-key')).toMatchObject({ status: 'connected', url: rulz.url })
    expect(await findServer([rulz.url], 'secret-key', [rulz.url])).toMatchObject({ status: 'connected', url: rulz.url })
    expect(await findServer([rulz.url], '')).toMatchObject({ status: 'needs-key' })
    expect(await findServer([rulz.url], 'wrong', [rulz.url])).toMatchObject({ status: 'needs-key' })
  })

  it('sends the key straight away to the owner\'s own address', async () => {
    const lm = await otherServer()
    await findServer([lm.url], 'secret-key', [lm.url])
    expect(lm.auth).toContain('Bearer secret-key')
  })

  it('does not take a guessed server whose model list only looks like RulZ\'s (review finding)', async () => {
    const auth: string[] = []
    const server = createServer((req, res) => {
      auth.push(req.headers.authorization ?? '')
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(req.url === '/v1/models' ? JSON.stringify({ data: [{ id: 'x', owned_by: 'rulz' }] }) : JSON.stringify({ status: 'ok' }))
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
    sockets.push(server)
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
    expect((await findServer([url], 'secret-key')).status).toBe('other-server')
    expect(auth.some((a) => a.includes('secret-key'))).toBe(false)
  })
})

/** A server that answers the chat request with exactly this raw body, then ends the connection cleanly. */
async function rawStream(body: string): Promise<string> {
  const server = createServer((req, res) => {
    req.resume()
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.end(body)
    })
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  sockets.push(server)
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`
}

const delta = (content: string, finish: string | null = null): string => `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason: finish }] })}\n\n`
const turn = (url: string) => new RulzClient(() => ({ url, apiKey: '' })).streamTurn({ model: 'm', messages: [{ role: 'user', content: 'hi' }] }, new AbortController().signal)

describe('B22 / B24: streams that end early', () => {
  it('a stream that ends after a delta, with no finish and no [DONE], is a lost connection', async () => {
    const url = await rawStream(delta('Half an ans'))
    await expect(turn(url)).rejects.toMatchObject({ code: 'ECONNRESET' })
  })

  it('a finish reason without [DONE] is a finished reply', async () => {
    const url = await rawStream(delta('Done.') + delta('', 'stop'))
    expect(await turn(url)).toMatchObject({ content: 'Done.', finishReason: 'stop' })
  })

  it('an Anthropic-style stream that ends with message_stop is a finished reply', async () => {
    const ev = (o: object): string => `data: ${JSON.stringify(o)}\n\n`
    const url = await rawStream(ev({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hello' } }) + ev({ type: 'message_stop' }))
    expect(await turn(url)).toMatchObject({ content: 'Hello' })
  })

  it('[DONE] without a finish reason is accepted too', async () => {
    const url = await rawStream(delta('Hi') + 'data: [DONE]\n\n')
    expect(await turn(url)).toMatchObject({ content: 'Hi', finishReason: '' })
  })

  it('a last data line without a newline is still read', async () => {
    const last = `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'end' }, finish_reason: 'stop' }] })}`
    const url = await rawStream(delta('The ') + last)
    expect(await turn(url)).toMatchObject({ content: 'The end', finishReason: 'stop' })
  })

  it('SseParser.flush returns a pending last line once', () => {
    const p = new SseParser()
    expect(p.push('data: a\n\ndata: b')).toEqual(['a'])
    expect(p.flush()).toEqual(['b'])
    expect(p.flush()).toEqual([])
  })
})
