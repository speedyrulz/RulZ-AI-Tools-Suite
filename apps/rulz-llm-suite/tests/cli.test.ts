import { afterEach, describe, expect, it, vi } from 'vitest'
import http, { createServer, type Server } from 'node:http'
import { spawn } from 'node:child_process'
import { EventEmitter, once } from 'node:events'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { connectionSettings, main } from '../cli/rulz-llm.mjs'

const cli = fileURLToPath(new URL('../cli/rulz-llm.mjs', import.meta.url))
const servers: Server[] = []
type Call = { url?: string; method?: string; headers: Record<string, unknown>; body: any }
async function fake(handler: (call: Call, res: any) => void) {
  const calls: Call[] = []
  const server = createServer(async (req, res) => {
    let text = ''
    for await (const chunk of req) text += chunk
    const call = { url: req.url, method: req.method, headers: req.headers, body: text ? JSON.parse(text) : undefined }
    calls.push(call)
    handler(call, res)
  })
  servers.push(server)
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  return { calls, port: (server.address() as { port: number }).port }
}
function run(args: string[], input: string | Buffer[] = ''): Promise<{ code: number | null; stdout: string; stderr: string }> {
  return new Promise((done, reject) => {
    const child = spawn(process.execPath, [cli, ...args], { env: { ...process.env, APPDATA: resolve('nonexistent-cli-settings'), RULZ_LLM_API_KEY: '' }, stdio: 'pipe' })
    let stdout = '', stderr = ''
    child.stdout.setEncoding('utf8').on('data', s => { stdout += s })
    child.stderr.setEncoding('utf8').on('data', s => { stderr += s })
    child.on('error', reject)
    child.on('close', code => done({ code, stdout, stderr }))
    if (Array.isArray(input)) {
      for (const chunk of input) child.stdin.write(chunk)
      child.stdin.end()
    } else child.stdin.end(input)
  })
}
const reply = (res: any, value: unknown, status = 200) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(value)) }
afterEach(async () => { await Promise.all(servers.splice(0).map(s => new Promise<void>(resolve => s.close(() => resolve())))) })

describe('rulz-llm', () => {
  it('lists models and reports loaded state, with bearer auth and no Origin', async () => {
    const server = await fake((_, res) => reply(res, { data: [{ id: 'one', state: 'loaded' }, { id: 'two', state: 'not-loaded' }] }))
    const args = ['--port', String(server.port), '--api-key', 'test-key']
    const list = await run(['list', ...args, '--json'])
    expect(list.code).toBe(0)
    expect(JSON.parse(list.stdout)).toHaveLength(2)
    const status = await run(['status', ...args, '--json'])
    expect(JSON.parse(status.stdout).loaded_models.map((m: any) => m.id)).toEqual(['one'])
    expect(server.calls[0]).toMatchObject({ url: '/v1/models', headers: { authorization: 'Bearer test-key' } })
    expect(server.calls[0].headers.origin).toBeUndefined()
  })

  it('saves load overrides and starts an unloaded model', async () => {
    const server = await fake((call, res) => {
      if (call.url?.endsWith('/reload')) reply(res, { state: 'not-loaded' })
      else reply(res, {})
    })
    const result = await run(['load', 'folder/model.gguf', '--ctx', '4096', '--gpu-layers', '12', '--port', String(server.port), '--json'])
    expect(result.code).toBe(0)
    expect(JSON.parse(result.stdout).settings_saved).toBe(true)
    expect(server.calls.map(c => c.url)).toEqual(['/v1/models/folder%2Fmodel.gguf/modes', '/v1/models/folder%2Fmodel.gguf/load-config', '/v1/chat/completions'])
    expect(server.calls[1].body).toEqual({ config: { contextLength: 4096, gpuLayers: 12 }, reload: true })
    expect(server.calls[2]).toMatchObject({ body: { max_tokens: 1, stream: false } })
    expect((await run(['load', 'm', '--mode', 'coding', '--ctx', '4096'])).code).toBe(1)
  })

  it('does not wait for a restart when the loaded settings already match', async () => {
    const server = await fake((call, res) => {
      if (call.url?.endsWith('/modes')) reply(res, { state: 'ready', instance: 'same' })
      else if (call.url?.endsWith('/load-config')) reply(res, { state: 'ready', config: { contextLength: 4096 }, loaded_config: { contextLength: 4096 } })
      else reply(res, {})
    })
    const result = await run(['load', 'm', '--ctx', '4096', '--port', String(server.port), '--timeout', '5'])
    expect(result.code).toBe(0)
    expect(server.calls.map(c => c.url)).toEqual(['/v1/models/m/modes', '/v1/models/m/load-config', '/v1/chat/completions'])
  })

  it('waits for a mode reload to become ready', async () => {
    let polls = 0
    const server = await fake((call, res) => {
      if (call.url?.endsWith('/reload')) reply(res, { state: 'loading' })
      else if (call.url?.endsWith('/modes')) {
        polls++
        if (polls === 1) reply(res, { state: 'ready', instance: 'old' })
        else if (polls === 2) reply(res, { state: 'not-loaded', instance: null })
        else reply(res, { state: 'ready', instance: 'new', modes: { re: { matches: true } } })
      }
      else reply(res, {})
    })
    const result = await run(['load', 'm', '--mode', 're', '--port', String(server.port)])
    expect(result.code).toBe(0)
    expect(server.calls.map(c => c.url)).toEqual(['/v1/models/m/modes', '/v1/models/m/reload', '/v1/models/m/modes', '/v1/models/m/modes', '/v1/chat/completions'])
  })

  it('unloads all listed local loaded models', async () => {
    const server = await fake((call, res) => call.url === '/v1/models' ? reply(res, { data: [{ id: 'a', state: 'loaded' }, { id: 'b', state: 'not-loaded' }, { id: 'cloud', state: 'loaded', cloud: {} }] }) : reply(res, { id: 'a', unloaded: 1 }))
    const result = await run(['unload', '--all', '--port', String(server.port), '--json'])
    expect(result.code).toBe(0)
    expect(JSON.parse(result.stdout)[0].unloaded).toBe(1)
    expect(server.calls.map(c => c.url)).toEqual(['/v1/models', '/v1/models/a/unload'])
  })

  it('streams split SSE and keeps thinking off stdout', async () => {
    const server = await fake((_, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      res.write('data: {"choices":[{"delta":{"reasoning_content":"secret thought","content":"Hel')
      res.end('lo"}}]}\n\ndata: [DONE]\n\n')
    })
    const result = await run(['chat', 'm', '--mode', 're', '--show-thinking', '--port', String(server.port)], 'whole\nprompt')
    expect(result).toMatchObject({ code: 0, stdout: 'Hello\n' })
    expect(result.stderr).toContain('secret thought')
    expect(server.calls[0]).toMatchObject({ url: '/v1/chat/completions', headers: { 'x-rulz-mode': 're' }, body: { stream: true, messages: [{ role: 'user', content: 'whole\nprompt' }] } })
  })

  it('reports API and usage errors without leaking keys', async () => {
    const server = await fake((_, res) => reply(res, { error: { message: 'denied', code: 'bad_key' } }, 401))
    const result = await run(['list', '--api-key', 'test-key', '--port', String(server.port)])
    expect(result.code).toBe(3)
    expect(result.stderr).toContain('denied (bad_key)')
    expect(result.stderr).not.toContain('test-key')
    expect((await run(['load', 'm', '--ctx', 'bad'])).code).toBe(1)
  })

  it('returns connection failure when the server is unreachable', async () => {
    const server = await fake((_, res) => reply(res, {}))
    await new Promise<void>(resolve => servers.pop()!.close(() => resolve()))
    const result = await run(['status', '--port', String(server.port)])
    expect(result.code).toBe(2)
    expect(result.stderr).toContain('turn on the API server in the Developer tab')
  })

  it('skips cloud and rental models and continues after an unload failure', async () => {
    const server = await fake((call, res) => {
      if (call.url === '/v1/models') reply(res, { data: [
        { id: 'bad', state: 'loaded' }, { id: 'good', state: 'loaded' },
        { id: 'rental', state: 'loaded', rental: {} }, { id: 'cloud', state: 'loaded', cloud: {} }
      ] })
      else if (call.url?.includes('/bad/')) reply(res, { error: { message: 'busy' } }, 409)
      else reply(res, { id: 'good', unloaded: 1 })
    })
    const result = await run(['unload', '--all', '--port', String(server.port)])
    expect(result.code).toBe(3)
    expect(result.stderr).toContain('bad: busy')
    expect(result.stdout).toContain('good: unloaded 1')
    expect(server.calls.map(c => c.url)).toEqual(['/v1/models', '/v1/models/bad/unload', '/v1/models/good/unload'])
  })

  it('decodes split UTF-8 and rejects empty piped prompts', async () => {
    const server = await fake((_, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      res.end('data: [DONE]\n\n')
    })
    const bytes = Buffer.from('\uFEFFcafé')
    const result = await run(['--mode', 'coding', 'chat', 'm', '--port', String(server.port)], [bytes.subarray(0, 7), bytes.subarray(7)])
    expect(result.code).toBe(0)
    expect(server.calls[0].body.messages[0].content).toBe('café')
    expect((await run(['chat', 'm', '--port', String(server.port)], '  \n')).code).toBe(1)
    expect(server.calls).toHaveLength(1)
  })

  it('handles multiline CRLF events and reports error events and missing DONE', async () => {
    let count = 0
    const server = await fake((_, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      count++
      if (count === 1) res.end('data: {"choices":\r\ndata: [{"delta":{"content":"ok"}}]}\r\n\r\ndata: [DONE]\r\n\r\n')
      else if (count === 2) res.end('event: error\rdata: {"error":{"message":"broken"}}\r\r')
      else res.end('data: {"choices":[]}\n\n')
    })
    const args = ['chat', 'm', '--port', String(server.port)]
    expect((await run(args, 'hi')).stdout).toBe('ok\n')
    const error = await run(args, 'hi')
    expect(error.code).toBe(3)
    expect(error.stderr).toContain('broken')
    const incomplete = await run(args, 'hi')
    expect(incomplete.code).toBe(3)
    expect(incomplete.stderr).toContain('[DONE]')
  })

  it('reports HTTP 500 as an API error and protects saved keys for remote hosts', async () => {
    const server = await fake((_, res) => reply(res, { error: { message: 'server failed' } }, 500))
    const result = await run(['list', '--port', String(server.port)])
    expect(result.code).toBe(3)
    expect(result.stderr).toContain('server failed')
    expect(() => connectionSettings({ host: 'example.com' }, { apiKey: 'saved-secret' }, {})).toThrow(/requires/)
    expect(connectionSettings({ host: 'example.com', 'api-key': 'explicit' }, { apiKey: 'saved-secret' }, {}).apiKey).toBe('explicit')
  })

  it('says so and exits with 2 when the computer cannot be reached, whatever the error looks like', async () => {
    const tryWith = async (error: Error, args = ['list', '--host', 'pc', '--api-key', 'x']): Promise<{ code: number; stderr: string }> => {
      let stderr = ''
      const spies = [
        vi.spyOn(process.stderr, 'write').mockImplementation(((s: string) => ((stderr += s), true)) as never),
        vi.spyOn(http, 'request').mockImplementation((() => {
          const req = Object.assign(new EventEmitter(), { end: () => setImmediate(() => req.emit('error', error)) })
          return req
        }) as never)
      ]
      try {
        return { code: await main(args), stderr }
      } finally {
        spies.forEach((s) => s.mockRestore())
      }
    }
    for (const code of ['ETIMEDOUT', 'ENETUNREACH', 'EHOSTUNREACH', 'ENOTFOUND', 'EAI_AGAIN']) {
      const r = await tryWith(Object.assign(new Error(`connect ${code} 192.168.1.9:1234`), { code }))
      expect(r.code, code).toBe(2)
      expect(r.stderr).toContain(`Could not reach pc:1234 (${code})`)
    }
    // A name with several addresses gives one error with an empty message.
    const several = await tryWith(Object.assign(new AggregateError([new Error('a'), new Error('b')]), { code: 'ETIMEDOUT' }))
    expect(several).toMatchObject({ code: 2, stderr: expect.stringContaining('Could not reach pc:1234') })
    const unknown = await tryWith(Object.assign(new AggregateError([]), { code: 'EWEIRD' }))
    expect(unknown).toMatchObject({ code: 3, stderr: 'EWEIRD\n' })
  })

  it('does not restart for chat mode without overrides', async () => {
    const server = await fake((_, res) => reply(res, {}))
    expect((await run(['load', 'm', '--mode', 'chat', '--port', String(server.port)])).code).toBe(0)
    expect(server.calls.map(c => c.url)).toEqual(['/v1/chat/completions'])
  })
})
