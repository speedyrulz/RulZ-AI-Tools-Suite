// A language model for the tests: a real server on this PC that speaks as OpenAI's does and answers what the test wrote down.
import { createServer, type IncomingHttpHeaders, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import type { SafeStorage } from '../../../src/main/helper/key'
import { later } from '../helpers'

/** Stands for what Windows does with a secret. */
export const storage: SafeStorage = {
  isEncryptionAvailable: () => true,
  encryptString: (text) => Buffer.from(`locked:${[...text].reverse().join('')}`),
  decryptString: (data) => {
    if (!data.toString().startsWith('locked:')) throw new Error('not ours')
    return [...data.toString().slice(7)].reverse().join('')
  }
}

export interface Ask {
  method: string
  path: string
  headers: IncomingHttpHeaders
  /** As it came over the wire. */
  text: string
  body: any
}

export type Reply = (r: ServerResponse, ask: Ask) => void | Promise<void>

export interface FakeModel {
  url: string
  origin: string
  asks: Ask[]
  /** Only the questions. */
  chats: () => Ask[]
  /** What it answers, one after the other. When nothing is left it says "Fine." */
  replies: Reply[]
  models: Reply
  /** What Ollama says about the models it has loaded. */
  loaded: Reply
  /** What Ollama says about one model, and about all it has. */
  show: Reply
  tags: Reply
  unload: Reply
  /** Requests whose other side hung up before the end. */
  left: number
}

const piece = (delta: object, finish: string | null = null): string => `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`
const head = (r: ServerResponse): void => void r.writeHead(200, { 'content-type': 'text/event-stream' })
export const wait = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms))

/** Words, letter group by letter group. */
export const says =
  (text: string, ms = 0): Reply =>
  async (r) => {
    head(r)
    for (const part of text.match(/[^]{1,7}/g) ?? []) {
      r.write(piece({ content: part }))
      if (ms) await wait(ms)
    }
    r.end(`${piece({}, 'stop')}data: [DONE]\n\n`)
  }

let ids = 0
/** Calls, each with its values in two pieces. */
export const calls =
  (...wanted: [name: string, args?: object | string][]): Reply =>
  (r) => {
    head(r)
    wanted.forEach(([name, args = {}], index) => {
      const text = typeof args === 'string' ? args : JSON.stringify(args)
      r.write(piece({ tool_calls: [{ index, id: `c${++ids}`, type: 'function', function: { name, arguments: '' } }] }))
      for (const part of [text.slice(0, 3), text.slice(3)]) r.write(piece({ tool_calls: [{ index, function: { arguments: part } }] }))
    })
    r.end(`${piece({}, 'tool_calls')}data: [DONE]\n\n`)
  }

export const sends =
  (status: number, body: unknown, headers: Record<string, string> = {}): Reply =>
  (r) => {
    r.writeHead(status, { 'content-type': 'application/json', ...headers })
    r.end(typeof body === 'string' ? body : JSON.stringify(body))
  }
export const lines =
  (...all: string[]): Reply =>
  (r) => {
    head(r)
    r.end(all.join(''))
  }
/** It never answers. */
export const thinks: Reply = () => undefined

export async function fakeModel(...replies: Reply[]): Promise<FakeModel> {
  const server = createServer((q, r) => {
    const parts: Buffer[] = []
    q.on('data', (d: Buffer) => parts.push(d))
    q.on('end', () => {
      const text = Buffer.concat(parts).toString()
      const ask: Ask = { method: q.method!, path: q.url!, headers: q.headers, text, body: text ? JSON.parse(text) : null }
      me.asks.push(ask)
      r.on('close', () => void (r.writableEnded || me.left++))
      if (q.url!.endsWith('/models')) return void me.models(r, ask)
      if (q.url!.endsWith('/chat/completions')) return void (me.replies.shift() ?? says('Fine.'))(r, ask)
      if (q.url === '/api/ps') return void me.loaded(r, ask)
      if (q.url === '/api/show') return void me.show(r, ask)
      if (q.url === '/api/tags') return void me.tags(r, ask)
      if (q.url === '/api/generate') return void me.unload(r, ask)
      sends(404, { error: 'there is no such page' })(r, ask)
    })
  })
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done))
  later(() => {
    server.closeAllConnections()
    return new Promise((done) => server.close(done))
  })
  const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
  const me: FakeModel = { url: `${origin}/v1`, origin, asks: [], chats: () => me.asks.filter((a) => a.path.endsWith('/chat/completions')), replies, models: sends(200, { data: [{ id: 'small' }, { id: 'big' }] }), loaded: sends(200, { models: [] }), show: sends(200, { details: {} }), tags: sends(200, { models: [] }), unload: sends(200, { done: true }), left: 0 }
  return me
}
