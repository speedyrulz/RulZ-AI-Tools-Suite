// Saved checks in the real hidden Electron window against a small local web app: one check that works, one that
// finds the feature broken, one on a project file, and one that runs out of time, judged exactly as the app judges
// them after a task. pageWindow.ts is bundled on its own and driven from a tiny Electron main script (as in
// page-actions.e2e.ts), so these run without the app's UI or a model.
import { createServer, type Server } from 'node:http'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { build } from 'esbuild'
import { _electron as electron, type ElectronApplication } from 'playwright-core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { PageAction, PageReport, PageTarget } from '../../src/main/agent/pageCheck'
import { checkTarget, judgeCheck, parseSaveCheck, resultsNotice, type SavedCheck } from '../../src/main/agent/savedChecks'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-saved-checks-'))
const project = join(base, 'List App')
let app: ElectronApplication
let server: Server
let origin = ''

async function run(target: PageTarget, actions: PageAction[], limitMs: number): Promise<PageReport> {
  return app.evaluate(
    async ({ app: electronApp }, arg) => {
      await electronApp.whenReady()
      const go = (globalThis as unknown as { __checkPage: (t: unknown, w: number, s: undefined, a: unknown, o: unknown) => Promise<unknown> }).__checkPage
      return go(arg.target, 0, undefined, arg.actions, { limitMs: arg.limitMs })
    },
    { target, actions, limitMs }
  ) as Promise<PageReport>
}

/** Saves a check the way save_check reads it, then runs it the way the app does after a task. */
async function saveAndRun(page: string, limitMs = 30_000): Promise<{ check: SavedCheck; result: ReturnType<typeof judgeCheck> }> {
  const parsed = await parseSaveCheck(project, {
    name: `Adding an item (${page})`,
    page,
    actions: JSON.stringify([
      { do: 'type', target: 'New item', text: 'milk' },
      { do: 'click', target: 'Add' }
    ]),
    expect_text: '["Item: milk"]',
    expect_absent: '["Something went wrong"]'
  })
  if ('error' in parsed) throw new Error(parsed.error)
  const check: SavedCheck = { v: 1, id: 'c1', ...parsed.draft, createdBy: 't', createdAt: 1 }
  const target = await checkTarget(project, check.page, origin)
  return { check, result: judgeCheck(await run(target, check.actions, limitMs), check, target) }
}

const LIST = (works: boolean): string =>
  '<!doctype html><meta charset="utf-8"><title>List</title><input placeholder="New item"><button>Add</button><ul></ul><script>' +
  (works
    ? "document.querySelector('button').onclick = () => { const li = document.createElement('li'); li.textContent = 'Item: ' + document.querySelector('input').value; document.querySelector('ul').append(li) }"
    : "document.querySelector('button').onclick = () => {}") +
  '</script>'

beforeAll(async () => {
  mkdirSync(project, { recursive: true })
  writeFileSync(join(project, 'index.html'), LIST(true))
  await build({
    entryPoints: [join(appRoot, 'src/main/project/pageWindow.ts')],
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node22',
    external: ['electron'],
    outfile: join(base, 'pageWindow.cjs'),
    logLevel: 'silent'
  })
  writeFileSync(join(base, 'driver.cjs'), "const { app } = require('electron')\napp.on('window-all-closed', () => {})\nglobalThis.__checkPage = require('./pageWindow.cjs').checkPageInWindow\n")
  // The app: no favicon (a 404 for it must not count), a working list, a broken one and a page that never answers.
  server = createServer((req, res) => {
    const path = req.url ?? ''
    if (path.startsWith('/slow')) {
      // Cleared when the check window gives up, so nothing keeps the server (and the test) waiting.
      const timer = setTimeout(() => res.end(LIST(true)), 20_000)
      req.on('close', () => clearTimeout(timer))
      return
    }
    if (path.startsWith('/list')) {
      res.setHeader('content-type', 'text/html')
      return void res.end(LIST(!path.includes('broken')))
    }
    res.statusCode = 404
    res.end('not found')
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } })
})

afterAll(async () => {
  // Electron gets a bounded time to quit, then it is killed.
  if (app) {
    const closed = app.close().then(
      () => true,
      () => false
    )
    const quit = await Promise.race([closed, new Promise<boolean>((r) => setTimeout(() => r(false), 10_000))])
    if (!quit) app.process().kill()
  }
  server?.closeAllConnections()
  await new Promise<void>((r) => (server ? server.close(() => r()) : r()))
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe('saved checks in the hidden window', () => {
  it('a check of a working server page works, stored with its path only', async () => {
    const { check, result } = await saveAndRun(`${origin}/list?mode=works`)
    expect(check.page).toEqual({ kind: 'server', path: '/list?mode=works' })
    expect(result).toEqual({ result: 'works', detail: 'Everything it expects was there.' })
  })

  it('a check of a broken feature says what is missing', async () => {
    const { result } = await saveAndRun(`${origin}/list?mode=broken`)
    expect(result).toEqual({ result: 'broken', detail: 'the text "Item: milk" never appeared' })
  })

  it('a check of a project file works', async () => {
    const { check, result } = await saveAndRun('index.html')
    expect(check.page).toEqual({ kind: 'file', path: 'index.html' })
    expect(result.result).toBe('works')
  })

  it('a page that never answers in time could not run (not broken)', async () => {
    const { result } = await saveAndRun(`${origin}/slow`, 4000)
    expect(result.result).toBe('could-not-run')
  })

  it('makes one notice of a run', async () => {
    const works = await saveAndRun(`${origin}/list?mode=works`)
    const broken = await saveAndRun(`${origin}/list?mode=broken`)
    const n = resultsNotice([
      { name: 'Adding an item', ...works.result },
      { name: 'Adding an item when the list is broken', ...broken.result }
    ])
    expect(n.text.split('\n').slice(0, 2)).toEqual(['1 of 2 saved checks still work.', '- **Adding an item when the list is broken**: the text "Item: milk" never appeared.'])
    expect(n.broken).toBe(1)
  })
})
