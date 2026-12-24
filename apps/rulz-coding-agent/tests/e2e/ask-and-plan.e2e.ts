// In the real window: "Just ask" answers without changing anything, "Plan first" builds only the plan the owner approved
// (as they changed it), only Build requests can be queued, and the message box fits the narrowest window.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz, type MockRequest } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-plan-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const root = join(projectsDir, 'Shop')
const shots = join(appRoot, 'test-results')
const EDITED = '1. Make a page called index.html that says Fruit stall.'

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

/** Calls the app the way its own screen does. */
const state = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current'))
const box = () => page.getByLabel('What should I build or change?')
const picker = () => page.getByLabel('What to do with this message')
const undoLast = () => page.getByRole('button', { name: 'Undo last task', exact: true })
/** Waits until task number `tasks` has ended. */
const ended = async (tasks: number): Promise<void> => {
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 30_000 }).toBe(tasks)
}
const send = async (text: string, tasks: number): Promise<void> => {
  await box().fill(text)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await ended(tasks)
}
/** The names of the tools a request offered the model. */
const offered = (r: MockRequest): string[] => ((r.body.tools ?? []) as { function: { name: string } }[]).map((t) => t.function.name)

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots]) mkdirSync(d, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true }))
  mock = await startMockRulz({
    turns: [
      { content: 'Let me note that down.', toolCalls: [{ name: 'write_file', args: { path: 'sneaky.txt', content: 'x', summary: 'Writing a note' } }] },
      { content: 'It is an empty shop project.' },
      { content: 'PLAN:\n1. Make a page with the shop name.' },
      { content: 'I will make the page.', toolCalls: [{ name: 'write_file', args: { path: 'index.html', content: '<h1>Fruit stall</h1>', summary: 'Making the page' } }] },
      { content: 'Your page is ready.' }
    ]
  })
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base), ELECTRON_RENDERER_URL: '' } as Record<string, string>
  })
  page = await firstWindow(app)
  const status = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('server:status').then((c) => c.status))
  while ((await status()) !== 'connected') await page.waitForTimeout(200)
  await page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:create', 'Shop', null))
  await page.reload()
  await page.getByRole('button', { name: 'Run my app' }).waitFor()
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

it('"Just ask" answers and changes nothing, even when the model tries to', async () => {
  await picker().selectOption('ask')
  expect(await box().getAttribute('placeholder')).toBe('What do you want to know about this project?')
  await send('what is in here?', 1)
  expect(existsSync(join(root, 'sneaky.txt'))).toBe(false)
  expect(offered(mock.requests[0])).toContain('read_file')
  expect(offered(mock.requests[0])).not.toContain('write_file')
  const s = (await state())!
  expect(s.tasks[0].request?.readOnly).toBe('ask')
  expect(s.tasks[0].files).toEqual([])
  expect(s.timeline.some((i) => i.kind === 'notice' && /read/i.test(i.text))).toBe(true)
  await page.getByText('Just asking', { exact: true }).waitFor()
  // The next message is a question too, and there is nothing to undo.
  expect(await picker().inputValue()).toBe('ask')
  expect(await undoLast().isDisabled()).toBe(true)
  await page.getByRole('button', { name: 'History', exact: true }).click()
  await page.getByTestId('history-row').getByText('Changed nothing').waitFor()
  await page.keyboard.press('Escape')
})

it('only Build requests can be queued', async () => {
  const queue = page.getByRole('button', { name: 'Add to queue' })
  await box().fill('and what else?')
  expect(await queue.isDisabled()).toBe(true)
  await picker().selectOption('build')
  expect(await queue.isDisabled()).toBe(false)
  await box().fill('')
})

it('"Plan first" builds only after "Build this", with the plan as the owner changed it', async () => {
  await picker().selectOption('plan')
  await send('make me a shop page', 2)
  expect(existsSync(join(root, 'index.html'))).toBe(false)
  await page.getByRole('button', { name: 'Review plan' }).click()
  const dialog = page.getByRole('dialog')
  const plan = dialog.getByRole('textbox', { name: 'The plan' })
  expect(await plan.inputValue()).toContain('Make a page with the shop name.')
  await plan.fill(EDITED)
  // Closing loses nothing.
  await dialog.getByRole('button', { name: 'Close', exact: true }).last().click()
  await dialog.waitFor({ state: 'hidden' })
  await page.getByRole('button', { name: 'Review plan' }).click()
  expect(await plan.inputValue()).toBe(EDITED)
  await plan.fill('x'.repeat(20_001))
  expect(await dialog.getByRole('button', { name: 'Build this' }).isDisabled()).toBe(true)
  await dialog.getByRole('alert').waitFor()
  await plan.fill(EDITED)
  await dialog.getByRole('button', { name: 'Build this' }).click()
  await dialog.waitFor({ state: 'hidden' })
  await ended(3)

  const build = mock.requests.find((r) => r.body.messages?.some((m) => m.role === 'user' && m.content.includes(`APPROVED PLAN:\n${EDITED}`)))!
  expect(build).toBeTruthy()
  expect(offered(build)).toContain('write_file')
  expect(readFileSync(join(root, 'index.html'), 'utf8')).toContain('Fruit stall')
  expect(await picker().inputValue()).toBe('build')
  await page.getByText('Building your approved plan', { exact: true }).waitFor()
  await page.getByRole('button', { name: 'The plan I follow' }).click()
  await page.getByText(EDITED, { exact: true }).waitFor()
  expect(await undoLast().isDisabled()).toBe(false)
})

it('the message box fits a window 940 px wide, with the memory meter', async () => {
  await page.setViewportSize({ width: 940, height: 860 })
  await page.getByRole('meter').waitFor()
  await box().fill('a question')
  for (const mode of ['build', 'ask', 'plan']) {
    await picker().selectOption(mode)
    await page.waitForTimeout(150)
    const card = await box().evaluate((el: any) => {
      const outer = el.parentElement
      const rect = (e: any) => e.getBoundingClientRect()
      return {
        left: rect(outer).left as number,
        right: rect(outer).right as number,
        controls: [...outer.querySelectorAll('button, select, [role="meter"]')].map((e: any) => {
          const r = rect(e)
          return { name: String(e.getAttribute('aria-label') ?? e.textContent).trim(), left: r.left as number, right: r.right as number, top: r.top as number, bottom: r.bottom as number }
        })
      }
    })
    await page.screenshot({ path: join(shots, `composer-940-${mode}.png`) })
    expect(card.right).toBeLessThanOrEqual(940)
    expect(card.controls.map((c) => c.name)).toEqual(expect.arrayContaining(['Attach PDFs and pictures', 'What to do with this message', 'Add to queue', 'Send']))
    for (const [i, a] of card.controls.entries()) {
      expect(a.left, `${a.name} sticks out to the left`).toBeGreaterThanOrEqual(card.left)
      expect(a.right, `${a.name} is cut off`).toBeLessThanOrEqual(card.right)
      for (const b of card.controls.slice(i + 1)) {
        const apart = a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top
        expect(apart, `${a.name} overlaps ${b.name}`).toBe(true)
      }
    }
  }
})
