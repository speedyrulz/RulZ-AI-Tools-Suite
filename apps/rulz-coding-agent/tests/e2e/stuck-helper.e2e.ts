// "Get help from another model" in the built app: the loop guard pauses a task, the owner picks the other model on the stuck
// card, the task finishes on it, and the next task is back on the first model.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { startMockRulz, type MockRequest, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-e2e-helper-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const MAIN = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const HELP = 'GLM-4.6-Air-Q4_K_M'

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

/** The first model reads the same missing file again and again (the loop guard trips on the third time); the helper finishes. */
function turn(req: MockRequest): MockTurn {
  const last = JSON.stringify(req.body.messages?.at(-1) ?? '')
  if (req.body.model === HELP) return { content: 'Finished by the helper model.' }
  if (last.includes('Say hello')) return { content: 'Hello from the first model.' }
  return { toolCalls: [{ name: 'read_file', args: { path: 'missing.txt', summary: 'Reading missing.txt' } }] }
}

beforeAll(async () => {
  mkdirSync(userData, { recursive: true })
  mkdirSync(projectsDir, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir }))
  mock = await startMockRulz({
    loadConfig: true,
    models: [
      { id: MAIN, state: 'loaded', loaded_context_length: 65536 },
      { id: HELP, state: 'loaded', loaded_context_length: 32768 }
    ],
    turns: (req) => turn(req)
  })
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({
    executablePath: electronPath,
    args: [...windowArgs(), appRoot],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, ELECTRON_RENDERER_URL: '' }
  })
  page = await firstWindow(app)
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

const streamed = (): MockRequest[] => mock.requests.filter((r) => r.body.stream)

describe('Get help from another model', () => {
  it('creates a project', async () => {
    await page.getByText('Welcome to RulZ Coding Agent').waitFor()
    for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Next' }).click()
    await page.getByRole('textbox').fill('Helper App')
    await page.getByRole('button', { name: 'Create project' }).click()
    await page.getByText('What should I build in “Helper App”?').waitFor()
  })

  it('switches a stuck task to the other model, which finishes it', async () => {
    const box = page.getByRole('textbox', { name: 'What should I build or change?' })
    await box.fill('Read the missing file')
    await box.press('Enter')
    await page.getByRole('button', { name: 'Get help from another model' }).click({ timeout: 60_000 })
    expect(streamed().map((r) => r.body.model)).toEqual([MAIN, MAIN, MAIN])
    await page.getByLabel('Model to get help from').selectOption(HELP)
    await page.getByRole('button', { name: 'Use this model' }).click()
    await page.getByText('Finished by the helper model.').waitFor({ timeout: 60_000 })
    await page.getByText(`Switched to ${HELP} for the rest of this task.`).waitFor()
    expect(streamed().at(-1)!.body.model).toBe(HELP)
    expect(streamed().map((r) => r.body.model)).toEqual([MAIN, MAIN, MAIN, HELP])
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden', timeout: 30_000 })
  })

  it('starts the next task on the first model again', async () => {
    const box = page.getByRole('textbox', { name: 'What should I build or change?' })
    await box.fill('Say hello')
    await box.press('Enter')
    await page.getByText('Hello from the first model.').waitFor({ timeout: 60_000 })
    expect(streamed().at(-1)!.body.model).toBe(MAIN)
  })
})
