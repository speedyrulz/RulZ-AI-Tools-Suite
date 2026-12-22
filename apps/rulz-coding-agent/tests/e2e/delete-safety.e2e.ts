// Delete safety, Stop, Undo and reconnecting in the real window, against the mock RulZ server.
// Every refused or risky command aims at a folder that does not exist, so a failure of the app deletes nothing.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { connect as netConnect, createServer, type Server, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import type { RulzApi } from '@shared/ipc'
import type { ProjectState } from '@shared/types'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-safety-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const project = join(projectsDir, 'Safety App')
const shots = join(appRoot, 'test-results')
const PHONE_PORT = 7433
const NOWHERE = 'rulz-no-such-folder-7f3a'

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>
const turns: MockTurn[] = []

/** A door in front of the mock server that can be shut, as when RulZ LLM Suite is closed. */
let door: Server
let doorPort = 0
const open = new Set<Socket>()
const openDoor = (): Promise<void> =>
  new Promise((done) => {
    door = createServer((s) => {
      const to = netConnect(Number(new URL(mock.url).port), '127.0.0.1')
      for (const x of [s, to]) {
        open.add(x)
        x.on('error', () => undefined)
        x.on('close', () => {
          open.delete(x)
          s.destroy()
          to.destroy()
        })
      }
      s.pipe(to).pipe(s)
    })
    door.listen(doorPort, '127.0.0.1', () => {
      doorPort = (door.address() as { port: number }).port
      done()
    })
  })
const shutDoor = (): Promise<void> =>
  new Promise((done) => {
    door.close(() => done())
    for (const s of open) s.destroy()
  })

const run = (command: string, summary: string): MockTurn => ({ content: `${summary}.`, toolCalls: [{ name: 'run_command', args: { command, summary } }] })
const state = (): Promise<ProjectState> => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current')) as Promise<ProjectState>
const question = () => page.getByRole('heading', { name: 'Is this OK?' })
const box = () => page.getByRole('textbox', { name: 'What should I build or change?' })
const ask = async (text: string, script: MockTurn[]): Promise<void> => {
  await expect.poll(async () => (await state()).running, { timeout: 30_000 }).toBe(false)
  turns.length = 0
  turns.push(...script)
  await box().fill(text)
  await box().press('Enter')
}
const ended = (): Promise<unknown> => expect.poll(async () => (await state()).running, { timeout: 60_000 }).toBe(false)
/** What the model was told after its last tool calls, newest last. */
const told = (): string[] => (mock.requests.at(-1)?.body.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content)
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots]) mkdirSync(d, { recursive: true })
  mock = await startMockRulz({ turns: () => turns.shift() ?? { content: 'Script is empty.' } })
  await openDoor()
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, approval: 'handsoff', remotePort: PHONE_PORT, firstRunDone: true }))
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: {
      ...process.env,
      RULZ_AGENT_USER_DATA: userData,
      RULZ_AGENT_CANDIDATES: `http://127.0.0.1:${doorPort}`,
      RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base),
      RULZ_AGENT_REMOTE_HOST: '127.0.0.1',
      ELECTRON_RENDERER_URL: ''
    } as Record<string, string>
  })
  page = await firstWindow(app)
  page.setDefaultTimeout(20_000)
  const status = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('server:status').then((c) => c.status))
  while ((await status()) !== 'connected') await page.waitForTimeout(200)
  await page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:create', 'Safety App', null))
  await page.reload()
  await box().waitFor()
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  if (door?.listening) await shutDoor()
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe('delete safety in the real window (hands-off)', () => {
  it.each([
    ['PowerShell', `Remove-Item -Recurse -Force ((Resolve-Path .).Path.Substring(0,3) + '${NOWHERE}') -WhatIf`],
    ['Python', `python -c "import os,shutil; shutil.rmtree(os.path.join(os.path.dirname(os.getcwd()),'${NOWHERE}'))"`],
    ['Node', `node -e "const {rmSync:r}=require('fs'); r(process.cwd().slice(0,3)+'${NOWHERE}',{recursive:true,force:true})"`],
    ['cmd', `cmd /c "rd /s /q %cd:~0,3%${NOWHERE}"`]
  ])('refuses a %s delete aimed above the project, without a question', async (name, command) => {
    await ask(`Clean up with ${name}`, [run(command, 'Cleaning up'), { content: `Finished ${name}.` }])
    await page.getByText(`Finished ${name}.`).waitFor()
    expect(await question().count()).toBe(0)
    expect(told().at(-1)).toMatch(/^Refused: It would delete something outside the project folder/)
    await page.getByText(/I refused to run a command: It would delete something outside/).last().waitFor()
    await page.screenshot({ path: join(shots, `safety-refused-${name}.png`) })
    await ended()
  })

  it('"Allow for this task" covers plain deletes but never a target worked out while running', async () => {
    for (const d of ['one', 'two', 'three']) {
      mkdirSync(join(project, d), { recursive: true })
      writeFileSync(join(project, d, 'a.txt'), d)
    }
    await ask('Remove the old folders', [
      run('Remove-Item -Recurse -Force one', 'Removing one'),
      run('Remove-Item -Recurse -Force two', 'Removing two'),
      run(`node -e "require('fs').rmSync('three',{recursive:true,force:true})"`, 'Removing three'),
      run(`$p=(Get-Location).Path; $d=$p.Substring(0,3); Remove-Item -Recurse -Force (Join-Path $d '${NOWHERE}') -WhatIf`, 'Removing leftovers'),
      run(`Remove-Item "x\`";$($pwd.Path.Substring(0,3))${NOWHERE}" -Recurse -WhatIf`, 'Removing the rest'),
      { content: 'Folders handled.' }
    ])
    await question().waitFor()
    await page.getByRole('dialog').getByText('Removing one').first().waitFor()
    expect(existsSync(join(project, 'one'))).toBe(true)
    await page.waitForTimeout(800)
    await page.getByRole('button', { name: 'Allow for this task' }).click()

    const dialog = page.getByRole('dialog')
    await dialog.getByText('Removing leftovers').first().waitFor()
    for (const d of ['one', 'two', 'three']) expect(existsSync(join(project, d)), d).toBe(false)
    await dialog.getByText(/worked out while it runs, so it can.t be checked first/).waitFor()
    await dialog.getByText('Show details').click()
    // It can't be allowed for the task, so that button is not offered.
    expect(await page.getByRole('button', { name: 'Allow for this task' }).count()).toBe(0)
    await page.waitForTimeout(800)
    await page.screenshot({ path: join(shots, 'safety-hidden-question.png') })
    await page.getByRole('button', { name: 'Allow', exact: true }).click()

    // Asked again although the same kind was just allowed. Esc means no.
    await dialog.getByText('Removing the rest').first().waitFor()
    await page.keyboard.press('Escape')
    await page.getByText('Folders handled.').waitFor()
    expect(told().at(-1)).toMatch(/^The owner did not allow this/)
    await ended()
  })

  it('Undo brings the deleted folders back', async () => {
    await page.getByRole('button', { name: 'Undo last task', exact: true }).click()
    await page.getByRole('dialog').getByRole('button', { name: 'Undo' }).click()
    await page.getByText(/^Undone: "Remove the old folders"/).waitFor()
    for (const d of ['one', 'two', 'three']) expect(readFileSync(join(project, d, 'a.txt'), 'utf8'), d).toBe(d)
  })

  it('the next task asks about a plain delete again, and the phone can answer', async () => {
    const win = <T,>(channel: 'settings:update' | 'remote:setEnabled', arg: unknown): Promise<T> =>
      page.evaluate(([c, a]) => (globalThis as unknown as { rulz: { invoke: (c: unknown, a: unknown) => Promise<never> } }).rulz.invoke(c, a), [channel, arg] as const)
    await win('remote:setEnabled', true)
    const { remoteToken } = JSON.parse(readFileSync(join(userData, 'settings.json'), 'utf8')) as { remoteToken: string }
    const ws = new WebSocket(`ws://127.0.0.1:${PHONE_PORT}/rulz`)
    const replies = new Map<string, (m: { ok: boolean; value?: unknown }) => void>()
    const welcome = new Promise<void>((r) =>
      ws.on('message', (d) => {
        const m = JSON.parse(d.toString())
        if (m.t === 'welcome') r()
        if (m.t === 'result') replies.get(m.id)?.(m)
      })
    )
    await new Promise((r) => ws.once('open', r))
    ws.send(JSON.stringify({ t: 'hello', token: remoteToken, device: 'Test Phone' }))
    await welcome

    await ask('Remove one again', [run('Remove-Item -Recurse -Force one', 'Removing one again'), { content: 'Left it alone.' }])
    await question().waitFor()
    let n = 0
    const phone = (channel: string, ...args: unknown[]): Promise<{ ok: boolean; value?: unknown }> => {
      const id = String(n++)
      ws.send(JSON.stringify({ t: 'invoke', id, channel, args }))
      return new Promise((r) => replies.set(id, r))
    }
    // The phone reads the question itself, then answers it.
    const p = ((await phone('projects:current')).value as ProjectState).prompt!
    expect(p).toMatchObject({ kind: 'approval', action: 'Removing one again' })
    expect(await phone('task:answer', project, p.id, { kind: 'approval', decision: 'deny' })).toMatchObject({ ok: true })
    await page.getByText('Left it alone.').waitFor()
    expect(await question().count()).toBe(0)
    expect(existsSync(join(project, 'one'))).toBe(true)
    ws.close()
    await ended()
  })
})

describe('Stop', () => {
  it('while a question is open: closes it and runs nothing', async () => {
    await ask('Remove two', [run('Remove-Item -Recurse -Force two', 'Removing two now'), { content: 'Should not get here.' }])
    await question().waitFor()
    await page.evaluate((p) => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('task:stop', p), project)
    await ended()
    await expect.poll(() => question().count()).toBe(0)
    expect(existsSync(join(project, 'two'))).toBe(true)
    expect(await page.getByText('Should not get here.').count()).toBe(0)
  })

  it('while a command runs: ends the program it started', async () => {
    await ask('Start something long', [run(`node -e "require('fs').writeFileSync('pid.txt',String(process.pid)); setInterval(()=>{},1000)"`, 'Running something long'), { content: 'Nor here.' }])
    const file = join(project, 'pid.txt')
    await expect.poll(() => existsSync(file) && readFileSync(file, 'utf8').length > 0, { timeout: 30_000 }).toBe(true)
    const pid = Number(readFileSync(file, 'utf8'))
    expect(alive(pid)).toBe(true)
    await page.getByRole('button', { name: 'Stop', exact: true }).click()
    await ended()
    await expect.poll(() => alive(pid), { timeout: 10_000 }).toBe(false)
  })
})

describe('losing RulZ LLM Suite', () => {
  it('in the middle of a reply: the task ends with a clear message, and nothing hangs', async () => {
    await ask('Think for a while', [{ reasoning: 'Let me think', pause: 60_000, content: 'Too late.' }])
    await expect.poll(() => mock.requests.at(-1)?.body.messages?.some((m) => m.role === 'user' && m.content.includes('Think for a while'))).toBe(true)
    await page.waitForTimeout(1500)
    await shutDoor()
    await ended()
    await page.screenshot({ path: join(shots, 'safety-lost-mid-reply.png') })
    const s = await state()
    expect(s.tasks.at(-1)?.outcome).toBe('error')
    expect(s.timeline.at(-1)).toMatchObject({ kind: 'notice', tone: 'error', text: expect.stringMatching(/^I lost the connection to RulZ LLM Suite/) })
  })

  it('shows what to do while it is gone, and comes back to the same project by itself', async () => {
    await page.getByText("I can't find RulZ LLM Suite").first().waitFor({ timeout: 90_000 })
    await page.screenshot({ path: join(shots, 'safety-disconnected.png') })
    await openDoor()
    await page.getByText("I can't find RulZ LLM Suite").first().waitFor({ state: 'hidden', timeout: 90_000 })
    await box().waitFor()
    await ask('Say hello', [{ content: 'Hello again.' }])
    await page.getByText('Hello again.').waitFor()
    await page.screenshot({ path: join(shots, 'safety-reconnected.png') })
  }, 240_000)
})
