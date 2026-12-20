// Pictures in the built app: attach a picture by drop, the refusal without a vision model, and a check_page screenshot.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { startMockRulz, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-e2e-img-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const NO_VISION = "The model in use can't see images. In RulZ LLM Suite, load a model that has a vision projector (mmproj)."

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>
let vision = false
let script: MockTurn[] = []
const call = (name: string, args: unknown) => ({ name, args })

/** Drops a picture made in the page (so it has no path and is sent in chunks) on the message box. */
async function dropPicture(name: string, type: string, draw: 'png' | 'jpeg' | 'webp'): Promise<void> {
  // A script for the page (a string, so this file needs no DOM types).
  await page.evaluate(`(async () => {
    const [name, type, draw] = ${JSON.stringify([name, type, draw])}
    const canvas = document.createElement('canvas')
    canvas.width = 64
    canvas.height = 48
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#c33'
    ctx.fillRect(0, 0, 64, 48)
    ctx.fillStyle = '#fff'
    ctx.fillRect(8, 8, 24, 16)
    const blob = await new Promise((res) => canvas.toBlob((b) => res(b), 'image/' + draw))
    const dt = new DataTransfer()
    dt.items.add(new File([blob], name, { type }))
    const box = document.querySelector('textarea[aria-label="What should I build or change?"]')
    box.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }))
    box.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }))
  })()`)
}

beforeAll(async () => {
  mkdirSync(userData, { recursive: true })
  mkdirSync(projectsDir, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir }))
  mock = await startMockRulz({ loadConfig: true, vision: () => vision, turns: () => script.shift() ?? { content: 'All done.' } })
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

describe('pictures in RulZ Coding Agent', () => {
  it('creates a project', async () => {
    await page.getByText('Welcome to RulZ Coding Agent').waitFor()
    for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Next' }).click()
    await page.getByRole('textbox').fill('Pic App')
    await page.getByRole('button', { name: 'Create project' }).click()
    await page.getByText('What should I build in “Pic App”?').waitFor()
    writeFileSync(join(projectsDir, 'Pic App', 'index.html'), '<!doctype html><title>Pics</title><h1 style="color:#c00">Red heading</h1>')
  })

  it('refuses a picture with the exact sentence when the model cannot see images, and sends nothing', async () => {
    vision = false
    await dropPicture('plan.png', 'image/png', 'png')
    await page.getByLabel('Attached files').getByText('plan.png').waitFor()
    const box = page.getByRole('textbox', { name: 'What should I build or change?' })
    await box.fill('What is in this picture?')
    await box.press('Enter')
    await page.getByText(NO_VISION).waitFor()
    await page.getByText(NO_VISION).waitFor({ state: 'hidden', timeout: 20_000 })
    expect(mock.requests).toHaveLength(0)
    // The chip stays so the owner can load a vision model and send again.
    await page.getByLabel('Attached files').getByText('plan.png').waitFor()
  })

  it('sends a PNG, then a JPEG and a WebP, as image_url data URLs to a model that sees', async () => {
    vision = true
    script = [{ content: 'A red picture.' }]
    const box = page.getByRole('textbox', { name: 'What should I build or change?' })
    await box.press('Enter')
    await page.getByText('A red picture.').waitFor({ timeout: 30_000 })
    const user = mock.requests[0].body.messages!.find((m) => m.role === 'user')!
    const parts = user.content as unknown as { type: string; text?: string; image_url?: { url: string } }[]
    const url = parts.find((p) => p.type === 'image_url')!.image_url!.url
    expect(url).toMatch(/^data:image\/(png|jpeg);base64,/)
    expect(Buffer.from(url.split(',')[1], 'base64').length).toBeGreaterThan(50)
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden', timeout: 30_000 })

    script = [{ content: 'Two pictures.' }]
    await page.getByPlaceholder('What should I build or change?').waitFor()
    await dropPicture('photo.jpg', 'image/jpeg', 'jpeg')
    await dropPicture('web.webp', 'image/webp', 'webp')
    await page.getByLabel('Attached files').getByText('photo.jpg').waitFor()
    await page.getByLabel('Attached files').getByText('web.webp').waitFor()
    await box.fill('And these?')
    await page.getByRole('button', { name: 'Send', exact: true }).click()
    await page.getByText('Two pictures.').waitFor({ timeout: 30_000 })
    const second = mock.requests[1].body.messages!.filter((m) => m.role === 'user').at(-1)!
    const urls = (second.content as unknown as { type: string; image_url?: { url: string } }[]).filter((p) => p.type === 'image_url').map((p) => p.image_url!.url)
    expect(urls).toHaveLength(2)
    // A WebP is stored as a PNG or JPEG: the server never sees WebP.
    for (const u of urls) expect(u).toMatch(/^data:image\/(png|jpeg);base64,/)
    // The picture of the first task is text now.
    expect(JSON.stringify(mock.requests[1].body.messages)).toContain('plan.png, no longer shown')
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden', timeout: 30_000 })
  })

  it('brings back a screenshot from check_page in the message after the tool result', async () => {
    script = [{ content: 'Looking.', toolCalls: [call('check_page', { page: 'index.html', screenshot: true, summary: 'Looking at the page' })] }, { content: 'The heading is red.' }]
    const before = mock.requests.length
    const box = page.getByRole('textbox', { name: 'What should I build or change?' })
    await box.fill('Look at the page and tell me its colour')
    await box.press('Enter')
    await page.getByText('The heading is red.').waitFor({ timeout: 60_000 })
    const first = mock.requests[before]
    expect(JSON.stringify(first.body.tools)).toContain('"screenshot"')
    const next = mock.requests[before + 1].body.messages!
    const toolIndex = next.map((m) => m.role).lastIndexOf('tool')
    expect(next[toolIndex].content).toContain('Screenshot taken; it is in the next message.')
    const shotMessage = next[toolIndex + 1]
    expect(shotMessage.role).toBe('user')
    const url = (shotMessage.content as unknown as { type: string; image_url?: { url: string } }[]).find((p) => p.type === 'image_url')!.image_url!.url
    expect(url).toMatch(/^data:image\/(png|jpeg);base64,/)
    expect(Buffer.from(url.split(',')[1], 'base64').length).toBeGreaterThan(500)
  })
})
