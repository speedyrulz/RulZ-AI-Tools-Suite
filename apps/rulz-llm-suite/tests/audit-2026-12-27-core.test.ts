// Fixes from the audit of 2026-12-27: requests a model server leaves unanswered for long, web pages that use the OpenAI
// or Anthropic package, and starts and stops of the API server that overlap.
import http from 'node:http'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadedInstance } from '@shared/types'
import { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'

const cleanups: (() => unknown)[] = []
afterEach(async () => {
  while (cleanups.length) await cleanups.pop()!()
})

const freePort = async (): Promise<number> => {
  const s = http.createServer()
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
  const port = (s.address() as { port: number }).port
  await new Promise<void>((r) => s.close(() => r()))
  return port
}

describe('a request to a model server', () => {
  /** Node's fetch with its two limits of 5 minutes made short. */
  async function shortLimits(ms: number): Promise<void> {
    new Response('')
    const all = globalThis as unknown as Record<symbol, { constructor: new (o: object) => { close: () => Promise<void> } }>
    const names = [Symbol.for('undici.globalDispatcher.2'), Symbol.for('undici.globalDispatcher.1')].filter((n) => all[n])
    expect(names.length).toBeGreaterThan(0)
    const before = names.map((n) => all[n])
    const short = new before[0].constructor({ headersTimeout: ms, bodyTimeout: ms })
    for (const n of names) all[n] = short as never
    cleanups.push(async () => {
      names.forEach((n, i) => (all[n] = before[i]))
      await short.close()
    })
  }

  async function slowServer(): Promise<number> {
    const server = http.createServer((_req, res) => {
      // Nothing at all first (a busy slot), then a pause in the middle of the answer.
      setTimeout(() => {
        res.writeHead(200, { 'Content-Type': 'text/plain' })
        res.write('first ')
        setTimeout(() => res.end('second'), 1500)
      }, 1500)
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    cleanups.push(() => {
      server.closeAllConnections()
      return new Promise<void>((r) => server.close(() => r()))
    })
    return (server.address() as { port: number }).port
  }

  const manager = (): InstanceManager => new InstanceManager({} as never)

  it.each([['llama-server', {}], ['NInfer', { remoteEngine: 'ninfer' }]])('waits longer than the limits of fetch (%s)', async (_name, extra) => {
    await shortLimits(200)
    const port = await slowServer()
    // The limits do work: a plain fetch gives up.
    await expect(fetch(`http://127.0.0.1:${port}/`)).rejects.toThrow('fetch failed')
    const inst = { instanceId: 'i1', modelId: 'm', port, ...extra } as unknown as LoadedInstance
    const res = await manager().fetch(inst, '/v1/chat/completions', { method: 'POST', body: '{}' })
    expect(await res.text()).toBe('first second')
  }, 20_000)

  it('still ends when it is stopped', async () => {
    const port = await slowServer()
    const ctrl = new AbortController()
    const inst = { instanceId: 'i1', modelId: 'm', port } as unknown as LoadedInstance
    const res = manager().fetch(inst, '/v1/chat/completions', { method: 'POST', body: '{}', signal: ctrl.signal })
    ctrl.abort()
    await expect(res).rejects.toMatchObject({ name: 'AbortError' })
  })
})

function makeServer(address: { port: number }): ApiServer {
  const server = new ApiServer({
    instances: { list: () => [], readyFor: () => undefined } as never,
    getModels: () => [],
    getSettings: () => ({ autoStart: false, port: address.port, bind: 'localhost', apiKey: '', cors: true, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false }),
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async () => undefined,
    estimate: () => null,
    gpus: () => [],
    onStatus: () => undefined,
    onRequest: () => undefined
  })
  cleanups.push(() => server.stop())
  return server
}

const answers = (port: number): Promise<boolean> =>
  new Promise((resolve) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/health', agent: false }, (res) => {
      res.resume()
      resolve(res.statusCode === 200)
    })
    req.on('error', () => resolve(false))
  })

describe('the preflight of a web page', () => {
  const ask = async (headers: string): Promise<string[]> => {
    const port = await freePort()
    await makeServer({ port }).start()
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'OPTIONS',
      headers: { 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Headers': headers }
    })
    expect(res.status).toBe(204)
    return res.headers.get('access-control-allow-headers')!.toLowerCase().split(', ')
  }

  it('allows the headers the OpenAI and Anthropic packages add', async () => {
    const sent = ['authorization', 'content-type', 'x-stainless-lang', 'x-stainless-retry-count', 'anthropic-dangerous-direct-browser-access']
    const allowed = await ask(sent.join(','))
    expect(allowed).toEqual(expect.arrayContaining(sent))
    expect(new Set(allowed).size).toBe(allowed.length)
  })

  it('does not allow the headers meant for other apps, nor anything that is no header name', async () => {
    const allowed = await ask('x-rulz-mode, x-rulz-rental, *, a b')
    expect(allowed).toEqual(['content-type', 'authorization', 'x-api-key', 'anthropic-version', 'anthropic-beta', 'x-rulz-re-session'])
  })
})

describe('starts and stops of the API server that overlap', () => {
  it('a stop during a start leaves the server off', async () => {
    const port = await freePort()
    const server = makeServer({ port })
    const started = server.start()
    await server.stop()
    await started
    expect(server.getStatus().running).toBe(false)
    expect(await answers(port)).toBe(false)
  })

  it('two starts at once open it once', async () => {
    const port = await freePort()
    const server = makeServer({ port })
    const both = await Promise.all([server.start(), server.start()])
    expect(both.map((s) => s.running)).toEqual([true, true])
    expect(server.getStatus().error).toBeUndefined()
  })

  it('two changes of the address end on the last one', async () => {
    const [a, b, c] = [await freePort(), await freePort(), await freePort()]
    const address = { port: a }
    const server = makeServer(address)
    await server.start()
    address.port = b
    const first = server.restart()
    address.port = c
    await Promise.all([first, server.restart()])
    expect(server.getStatus()).toMatchObject({ running: true, port: c })
    expect(server.getStatus().error).toBeUndefined()
    expect([await answers(a), await answers(b), await answers(c)]).toEqual([false, false, true])
  })

  it('a new address does not start a server that is off', async () => {
    const port = await freePort()
    const server = makeServer({ port })
    expect((await server.restart()).running).toBe(false)
    expect(await answers(port)).toBe(false)
  })
})
