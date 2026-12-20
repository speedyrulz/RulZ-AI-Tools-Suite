// The task queue in the built app: two requests run one after another (each waiting for its approval at Careful), each
// its own undoable task; a queue pauses on a task the server failed (keeping it to run again) and leaves the next request waiting.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { startMockRulz, type MockRequest, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-e2e-queue-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const project = join(projectsDir, 'Queue App')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

const call = (name: string, args: unknown) => ({ name, args })

/** Answers by the request the task is about: the last message the owner typed. */
function turn(req: MockRequest): MockTurn {
  const messages = req.body.messages ?? []
  // (After an Undo the next request starts with a "[Note: …]" line: it is still that request.)
  const request = [...messages].reverse().find((m) => m.role === 'user' && typeof m.content === 'string')
  const text = String(request?.content ?? '')
  const afterTool = messages.at(-1)?.role === 'tool'
  if (text.includes('Break please')) return { status: 500, error: 'The model server fell over.' }
  if (text.includes('First request')) return afterTool ? { content: 'First one done.' } : { content: 'Writing a.', toolCalls: [call('write_file', { path: 'a.txt', content: 'A', summary: 'Writing a.txt' })] }
  if (text.includes('Second request')) return afterTool ? { content: 'Second one done.' } : { content: 'Writing b.', toolCalls: [call('write_file', { path: 'b.txt', content: 'B', summary: 'Writing b.txt' })] }
  return { content: 'All done.' }
}

beforeAll(async () => {
  mkdirSync(userData, { recursive: true })
  mkdirSync(projectsDir, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, approval: 'careful' }))
  mock = await startMockRulz({ loadConfig: true, turns: (req) => turn(req) })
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

const box = (): ReturnType<Page['getByRole']> => page.getByRole('textbox', { name: 'What should I build or change?' })
const queuePanel = (): ReturnType<Page['getByRole']> => page.getByRole('region', { name: 'Queue' })
const asked = (needle: string): number =>
  mock.requests.filter((r) => r.body.stream && JSON.stringify(r.body.messages ?? []).includes(needle)).length

async function addToQueue(text: string): Promise<void> {
  await box().fill(text)
  await page.getByRole('button', { name: 'Add to queue' }).click()
  await queuePanel().getByText(text).waitFor()
  await expect.poll(() => box().inputValue()).toBe('')
}

describe('The task queue', () => {
  it('creates a project', async () => {
    await page.getByText('Welcome to RulZ Coding Agent').waitFor()
    for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Next' }).click()
    await page.getByRole('textbox').fill('Queue App')
    await page.getByRole('button', { name: 'Create project' }).click()
    await page.getByText('What should I build in “Queue App”?').waitFor()
  })

  it('runs two requests in order, each waiting for its approval, as two undoable tasks', async () => {
    await addToQueue('First request: write a.txt')
    await addToQueue('Second request: write b.txt')
    // Nothing runs until Start.
    expect(asked('First request')).toBe(0)
    await queuePanel().getByRole('button', { name: 'Start queue' }).click()
    await page.getByText(/The queue keeps the model busy until it ends\. At Careful and Balanced every command waits for you/).waitFor()
    // Careful: the first task's file change waits for a person.
    await page.getByRole('heading', { name: 'Is this OK?' }).waitFor({ timeout: 60_000 })
    expect(asked('Second request')).toBe(0)
    // (The approval dialog is modal: the queue panel behind it is hidden from the accessibility tree meanwhile.)
    await page.getByRole('button', { name: 'Allow', exact: true }).click()
    await page.getByText('First one done.').waitFor({ timeout: 60_000 })
    // The second request starts by itself and asks too.
    await page.getByRole('heading', { name: 'Is this OK?' }).waitFor({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Allow', exact: true }).click()
    await page.getByText('Second one done.').waitFor({ timeout: 60_000 })
    await page.getByText('The queue is finished.').waitFor({ timeout: 30_000 })
    await expect.poll(() => queuePanel().getByTestId('queue-summary').innerText()).toBe('Finished')
    await queuePanel().getByRole('listitem', { name: /^Done: First request/ }).waitFor()
    await queuePanel().getByRole('listitem', { name: /^Done: Second request/ }).waitFor()
    expect(existsSync(join(project, 'a.txt')) && existsSync(join(project, 'b.txt'))).toBe(true)
    // In order: the second request reached the model only after the first had finished.
    const firstEnd = mock.requests.findIndex((r) => r.body.stream && JSON.stringify(r.body.messages ?? []).includes('First request') && r.body.messages?.at(-1)?.role === 'tool')
    const secondStart = mock.requests.findIndex((r) => r.body.stream && JSON.stringify(r.body.messages ?? []).includes('Second request'))
    expect(firstEnd).toBeGreaterThanOrEqual(0)
    expect(secondStart).toBeGreaterThan(firstEnd)
    // Two tasks, each with its own Undo: undoing the last takes only b.txt away.
    await page.getByRole('button', { name: 'Undo last task', exact: true }).click()
    await page.getByRole('dialog').getByRole('button', { name: 'Undo' }).click()
    await page.getByText(/^Undone: "Second request: write b\.txt"/).waitFor()
    expect(existsSync(join(project, 'b.txt'))).toBe(false)
    expect(existsSync(join(project, 'a.txt'))).toBe(true)
    await page.getByRole('button', { name: 'Undo last task', exact: true }).click()
    await page.getByRole('dialog').getByRole('button', { name: 'Undo' }).click()
    await page.getByText(/^Undone: "First request: write a\.txt"/).waitFor()
    expect(existsSync(join(project, 'a.txt'))).toBe(false)
  })

  it('pauses on a server error, keeps that request to run again and leaves the next one waiting', async () => {
    await queuePanel().getByRole('button', { name: 'Clear finished' }).click()
    await addToQueue('Break please')
    await addToQueue('After the break')
    await queuePanel().getByRole('button', { name: 'Start queue' }).click()
    await queuePanel().getByText(/^Paused: The request could not run/).waitFor({ timeout: 60_000 })
    await queuePanel().getByRole('listitem', { name: /^Paused here: runs again on Start: Break please/ }).waitFor()
    await queuePanel().getByRole('listitem', { name: /^Waiting: After the break/ }).waitFor()
    await page.getByText(/^The queue paused\. The request could not run/).waitFor()
    // The next request never went to the model, and a typed task is allowed again.
    await new Promise((r) => setTimeout(r, 500))
    expect(asked('After the break')).toBe(0)
    await queuePanel().getByRole('button', { name: 'Start again' }).waitFor()
  })
})
