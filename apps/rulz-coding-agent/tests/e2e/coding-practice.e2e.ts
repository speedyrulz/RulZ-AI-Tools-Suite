// A coding practice run in the built app against the mock RulZ server: one kit task (the counter), whose model writes
// a correct index.html with a tool call. The app grades it "works" in its hidden check window, the owner's project
// opens again afterwards, and the dialog (with the live progress) stays open while the run switches projects.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { CodingState, ProjectInfo, ProjectState } from '@shared/types'
import { startMockRulz } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-coding-e2e-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const shots = join(appRoot, 'test-results')
const COUNTER = readFileSync(join(appRoot, 'tests', 'fixtures', 'coding-kit', 'build-counter', 'good-a', 'index.html'), 'utf8')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

const rulz = <T,>(channel: string, ...args: unknown[]): Promise<T> =>
  page.evaluate(([c, a]) => ((globalThis as unknown as { window: unknown }).window as { rulz: { invoke: (c: string, ...a: unknown[]) => Promise<unknown> } }).rulz.invoke(c as string, ...(a as unknown[])), [channel, args] as const) as Promise<T>

beforeAll(async () => {
  mkdirSync(userData, { recursive: true })
  mkdirSync(projectsDir, { recursive: true })
  mkdirSync(shots, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true, remotePort: 7432 }))
  mock = await startMockRulz({
    turns: (req) => {
      const msgs = req.body.messages ?? []
      if (msgs.at(-1)?.role === 'tool') return { content: 'The counter is ready.', delay: 1500 }
      const user = [...msgs].reverse().find((m) => m.role === 'user')?.content ?? ''
      if (user.includes('Build a counter')) {
        return { content: "I'll write the page.", delay: 1500, toolCalls: [{ name: 'write_file', args: { path: 'index.html', content: COUNTER, summary: 'Making the counter' } }] }
      }
      return { content: 'Hello.' }
    }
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

describe('coding practice', () => {
  it('runs one kit task, grades it works and reopens the owner\'s project', async () => {
    // The owner's project.
    await page.getByPlaceholder('Project name, e.g. Video Upscaler').fill('Owner App')
    await page.getByRole('button', { name: 'Create', exact: true }).click()
    await page.getByText('What should I build in “Owner App”?').waitFor()
    const owner = join(projectsDir, 'Owner App')

    await page.getByRole('button', { name: 'Coding practice' }).click()
    const dialog = page.getByTestId('coding-practice')
    await dialog.getByText('No coding practice runs yet.').waitFor()
    await dialog.getByText('This keeps the model (GPU) busy while it runs.').waitFor()
    await dialog.getByLabel('Tasks').selectOption({ label: 'One task: Counter' })
    await dialog.getByRole('button', { name: 'Start coding practice' }).click()

    // Live progress, while the practice folder is the open project.
    await dialog.getByTestId('coding-progress').waitFor()
    await expect.poll(async () => (await rulz<ProjectState | null>('projects:current'))?.project.path ?? '', { timeout: 30_000 }).toContain('coding-practice')
    // Hands off the practice task while the run goes: Stop on the task is refused (the run is stopped in Coding practice).
    const practicePath = (await rulz<ProjectState | null>('projects:current'))!.project.path
    await expect(rulz('task:stop', practicePath)).rejects.toThrow('A coding practice run is going. Stop it in Coding practice.')
    await page.screenshot({ path: join(shots, 'coding-practice-running.png') })

    // Graded by the app, then the owner's project again; the dialog stayed open throughout.
    await expect.poll(async () => (await rulz<CodingState>('coding:state')).activeId, { timeout: 90_000 }).toBeNull()
    const state = await rulz<CodingState>('coding:state')
    const run = state.runs[0]
    expect(run.status).toBe('done')
    expect(run.items).toHaveLength(1)
    expect(run.items[0]).toMatchObject({ taskId: 'build-counter', status: 'works' })
    expect(run.items[0].checks?.every((c) => c.result === 'works')).toBe(true)
    expect(run.identity).toMatchObject({ model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M', kitVersion: state.kitVersion })
    expect(readFileSync(join(run.items[0].folder!, 'index.html'), 'utf8')).toBe(COUNTER)
    expect((await rulz<ProjectState | null>('projects:current'))?.project.path).toBe(owner)
    expect(existsSync(join(userData, 'coding-return.json'))).toBe(false)
    await dialog.getByTestId('coding-scoreboard').getByText('1/1').first().waitFor()
    await page.screenshot({ path: join(shots, 'coding-practice-done.png') })
    // The practice folder never went on the recent list.
    const recent = await rulz<ProjectInfo[]>('projects:recent')
    expect(recent.map((p) => p.path)).toEqual([owner])
    const onDisk = JSON.parse(readFileSync(join(userData, 'recent-projects.json'), 'utf8')) as ProjectInfo[]
    expect(onDisk.some((p) => p.path.includes('coding-practice'))).toBe(false)
  })

  it('after a crash during a run, the next start reopens the owner\'s project and the window shows it', async () => {
    const owner = join(projectsDir, 'Owner App')
    await app.close()
    // What a run leaves on disk when the app dies mid-run.
    writeFileSync(join(userData, 'coding-return.json'), JSON.stringify({ v: 1, runId: 'cut', path: owner }))
    const electronPath = (await import('electron')).default as unknown as string
    app = await electron.launch({
      executablePath: electronPath,
      args: [...windowArgs(), appRoot],
      env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, ELECTRON_RENDERER_URL: '' }
    })
    page = await firstWindow(app)
    await page.getByText('What should I build in “Owner App”?').waitFor()
    expect((await rulz<ProjectState | null>('projects:current'))?.project.path).toBe(owner)
    expect(existsSync(join(userData, 'coding-return.json'))).toBe(false)
  })
})
