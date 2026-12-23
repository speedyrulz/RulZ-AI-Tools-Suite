// The owner starts the server in RulZ LLM Suite and comes back to this window: it shows at once, not at the next slow poll.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, expect, it } from 'vitest'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'

const appRoot = resolve(__dirname, '../..')
const userData = mkdtempSync(join(tmpdir(), 'rulz-focus-e2e-'))
let app: ElectronApplication
let page: Page
let suite: Server | null = null
let port = 0

const listen = (s: Server, p: number): Promise<void> => new Promise((r, j) => void s.once('error', j).listen(p, '127.0.0.1', r))

beforeAll(async () => {
  // A port nothing listens on for now.
  const free = createServer()
  await listen(free, 0)
  port = (free.address() as AddressInfo).port
  await new Promise((r) => free.close(r))
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ firstRunDone: true, projectsDir: userData }))
  app = await electron.launch({
    args: [...windowArgs(), appRoot, ...(process.platform === 'linux' ? ['--no-sandbox'] : [])],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: `http://127.0.0.1:${port}` } as Record<string, string>
  })
  page = await firstWindow(app)
})
afterAll(async () => {
  await app?.close()
  suite?.close()
  rmSync(userData, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

it('finds the server when the owner comes back to the window', async () => {
  const help = page.getByText(/I can't find RulZ LLM Suite/).first()
  await help.waitFor()
  // The owner is in the other program: polls that end now are 30 s apart.
  await app.evaluate(({ BrowserWindow }) => {
    BrowserWindow.getAllWindows()[0].isFocused = () => false
  })
  await page.waitForTimeout(7000)
  let asked = 0
  suite = createServer((q, s) => {
    asked++
    s.setHeader('content-type', 'application/json')
    s.end(JSON.stringify(q.url === '/health' ? { app: 'RulZ LLM Suite' } : { data: [{ id: 'my-model', path: 'C:\\m.gguf', state: 'loaded', loaded_context_length: 8192 }] }))
  })
  await listen(suite, port)
  await page.waitForTimeout(1500)
  expect(asked).toBe(0)
  await app.evaluate(({ BrowserWindow }) => {
    for (let i = 0; i < 5; i++) BrowserWindow.getAllWindows()[0].emit('focus')
  })
  await help.waitFor({ state: 'detached', timeout: 3000 })
  // Five events, one look.
  expect(asked).toBeLessThanOrEqual(2)
})
