// "rulz-llm load" when the new settings cannot be loaded (too many layers for the GPU, say): the model ends up not
// loaded, and the command must say so instead of waiting for its whole timeout.
import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, it } from 'vitest'

const cli = fileURLToPath(new URL('../cli/rulz-llm.mjs', import.meta.url))

it('ends when the reload failed', async () => {
  let polls = 0
  const server = createServer((req, res) => {
    req.resume()
    const send = (v: unknown): void => void res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(v))
    if (!req.url?.endsWith('/modes')) return send({ state: 'loading' })
    polls++
    if (polls === 1) return send({ state: 'ready', instance: 'old' })
    if (polls === 2) return send({ state: 'loading', instance: 'new' })
    // The load failed: nothing is loaded and nothing is loading any more.
    send({ state: 'not-loaded', instance: null })
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  const port = String((server.address() as { port: number }).port)
  const child = spawn(process.execPath, [cli, 'load', 'm', '--gpu-layers', '999', '--port', port, '--timeout', '12'], { env: { ...process.env, APPDATA: resolve('nonexistent-cli-settings'), RULZ_LLM_API_KEY: '' }, stdio: ['ignore', 'pipe', 'pipe'] })
  try {
    let stderr = ''
    child.stderr.setEncoding('utf8').on('data', (s) => (stderr += s))
    const code = await new Promise<number | null>((done) => child.on('close', done))
    expect(code).not.toBe(0)
    expect(stderr).not.toMatch(/timed out/i)
  } finally {
    child.kill()
    server.closeAllConnections()
    await new Promise<void>((r) => server.close(() => r()))
  }
}, 40_000)
