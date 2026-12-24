// A project with a long conversation opens at its newest messages; the earlier ones come in while scrolling up.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { emptyProject, ProjectStore } from '../../src/main/project/store'
import type { TaskRecord, TimelineItem } from '../../src/shared/types'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { startMockRulz } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-long-e2e-'))
const TASKS = 200
let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

async function seed(userData: string, name: string, tasks: number, lastReplies = 0): Promise<void> {
  const root = join(base, name)
  mkdirSync(root, { recursive: true })
  const store = new ProjectStore(userData)
  const data = emptyProject(root)
  for (let i = 0; i < tasks; i++) {
    data.timeline.push(
      { id: `u${i}`, kind: 'user', taskId: `t${i}`, text: `Request ${i}` } as TimelineItem,
      { id: `a${i}`, kind: 'assistant', taskId: `t${i}`, text: `Reply ${i}\n\n${'Some **words** about it. '.repeat(5 + (i % 9) * 8)}\n\n\`\`\`js\nconst a = ${i}\n\`\`\`` } as TimelineItem,
      { id: `n${i}`, kind: 'notice', taskId: `t${i}`, tone: 'ok', text: `Notice ${i}` } as TimelineItem
    )
    data.tasks.push({ id: `t${i}`, title: `Request ${i}`, startedAt: i, endedAt: i, outcome: 'done', steps: [], files: [] } as TaskRecord)
  }
  // One long task: its request, and hundreds of short replies.
  for (let i = 0; i < lastReplies; i++) data.timeline.push({ id: `r${i}`, kind: 'assistant', taskId: `t${tasks - 1}`, text: `Step ${i}` } as TimelineItem)
  await store.save(data)
  await store.touch({ path: root, name, lastOpened: Date.now() }, true)
}

const box = () => page.locator('[data-task-request]').first().locator('xpath=ancestor::div[contains(@class,"overflow-y-auto")][1]')
const info = () =>
  box().evaluate((el) => ({ top: el.scrollTop, fromEnd: el.scrollHeight - el.scrollTop - el.clientHeight, requests: el.querySelectorAll('[data-task-request]').length }))
/** Closing takes a moment, and the project's name is at the top of its page too: a click on it must not come before the list is there. */
const close = async (): Promise<void> => {
  const back = page.getByRole('button', { name: 'Back to your projects' })
  if (await back.count()) await back.click()
  await back.waitFor({ state: 'detached' })
}
const open = async (name: string): Promise<void> => {
  await close()
  await page.getByText(name, { exact: true }).first().click()
  await page.locator('[data-task-request]').first().waitFor()
}

beforeAll(async () => {
  const userData = join(base, 'userData')
  mkdirSync(userData, { recursive: true })
  await seed(userData, 'long-one', TASKS)
  await seed(userData, 'short-one', 5)
  await seed(userData, 'one-huge-task', 4, 585)
  mock = await startMockRulz({ turns: [{ content: 'All done now.' }] })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ firstRunDone: true, projectsDir: base }))
  app = await electron.launch({
    args: [...windowArgs(), appRoot, ...(process.platform === 'linux' ? ['--no-sandbox'] : [])],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url } as Record<string, string>
  })
  page = await firstWindow(app)
})
afterAll(async () => {
  await app?.close()
  await mock?.close()
  rmSync(base, { recursive: true, force: true })
})

describe('a long conversation', () => {
  beforeEach(() => open('long-one'))

  it('opens at the end with only the newest messages', async () => {
    const i = await info()
    expect(i.requests).toBeLessThan(40)
    expect(i.fromEnd).toBeLessThan(5)
    expect(await page.getByText(`Request ${TASKS - 1}`, { exact: true }).count()).toBeGreaterThan(0)
  })

  it('scrolling up reaches the first message, and nothing jumps under the pointer', async () => {
    // A few steps per call: a slow computer needs more than one call's time limit for all of them.
    const scrollUp = () =>
      box().evaluate(async (el) => {
        const frame = () => new Promise((d) => (globalThis as any).requestAnimationFrame(() => setTimeout(d, 0)))
        let jumps = 0
        for (let steps = 0; el.scrollTop > 0 && steps < 25; steps++) {
          const seen = [...el.firstElementChild!.children].find((c) => c.getBoundingClientRect().bottom > 150)!
          const y = seen.getBoundingClientRect().top
          const want = Math.min(400, el.scrollTop)
          el.scrollTop -= 400
          await frame()
          await frame()
          if (Math.abs(seen.getBoundingClientRect().top - y - want) > 2) jumps++
        }
        return { jumps, top: el.scrollTop, requests: el.querySelectorAll('[data-task-request]').length }
      })
    let r = await scrollUp()
    let jumps = r.jumps
    let calls = 1
    for (; r.top > 0 && calls < 60; calls++) {
      r = await scrollUp()
      jumps += r.jumps
    }
    expect({ jumps, top: r.top, requests: r.requests }).toEqual({ jumps: 0, top: 0, requests: TASKS })
  })

  it('the Home key goes to the first message', async () => {
    await box().click({ position: { x: 5, y: 100 } })
    await page.keyboard.press('Home')
    await expect.poll(async () => (await info()).top, { timeout: 10_000 }).toBe(0)
    expect((await info()).requests).toBe(TASKS)
  })

  it('dragging the scroll bar goes to the first message', async () => {
    const b = (await box().boundingBox())!
    const bar = await box().evaluate((el) => (el as any).offsetWidth - el.clientWidth)
    if (!bar) return // scroll bars that lie over the page take no space and can't be told apart
    const x = b.x + b.width - bar / 2
    await page.mouse.move(x, b.y + b.height - bar - 12)
    await page.mouse.down()
    await page.mouse.move(x, b.y + b.height / 2, { steps: 5 })
    await page.mouse.move(x, b.y - 50, { steps: 5 })
    await page.mouse.up()
    await expect.poll(async () => (await info()).top, { timeout: 10_000 }).toBe(0)
    expect((await info()).requests).toBe(TASKS)
  })

  it('a jump to an early request finds it', async () => {
    await page.evaluate(() => {
      const w = globalThis as any
      w.dispatchEvent(new Event('rulz:show-all'))
      w.document.querySelector('[data-task-request="t3"]')!.scrollIntoView({ behavior: 'smooth', block: 'center' })
    })
    await expect.poll(() => page.locator('[data-task-request="t3"]').evaluate((e) => Math.abs(e.getBoundingClientRect().top - (globalThis as any).innerHeight / 2) < 400), { timeout: 10_000 }).toBe(true)
  })

  it('deleting a request with hundreds of replies leaves the earlier ones on the page', async () => {
    await close()
    await page.getByText('one-huge-task', { exact: true }).first().click()
    await page.getByText('Step 584', { exact: true }).waitFor()
    // The request itself is not on the page: delete it the way its button does, so that most stays hidden meanwhile.
    await page.evaluate(async (path) => (globalThis as any).rulz.invoke('task:deleteItem', path, 'u3'), join(base, 'one-huge-task'))
    await page.getByText('Step 584', { exact: true }).waitFor({ state: 'detached' })
    await page.getByText('Request 2', { exact: true }).first().waitFor()
    await page.getByRole('button', { name: 'Back to your projects' }).waitFor()
  })

  it('another project starts afresh, and a new task stays at the end', async () => {
    await open('short-one')
    expect((await info()).requests).toBe(5)
    await open('long-one')
    expect((await info()).requests).toBeLessThan(40)
    await page.locator('textarea').first().fill('One more')
    await page.keyboard.press('Enter')
    await page.getByText('All done now.').waitFor()
    await expect.poll(async () => (await info()).fromEnd).toBeLessThan(5)
  })
})
