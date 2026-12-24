// Proof of the coding practice kit, in the real hidden Electron window the app grades with: for every task its checks
// fail on the starter (or the empty folder), pass on two differently written correct solutions, and fail on a
// plausible wrong one. The grading is the app's own (gradeFolder), only check_page is forwarded to a tiny Electron
// driver (as in saved-checks.e2e.ts). The solutions are in tests/fixtures/coding-kit and are not shipped.
import { cpSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { build } from 'esbuild'
import { _electron as electron, type ElectronApplication } from 'playwright-core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { CodingKit } from '@shared/types'
import { gradeFolder, loadCodingKit, prepareFolder, type CheckPageFn } from '../../src/main/agent/codingKit'
import type { PageReport } from '../../src/main/agent/pageCheck'

const appRoot = resolve(__dirname, '../..')
const kitDir = join(appRoot, 'resources', 'coding-kit')
const fixtures = join(appRoot, 'tests', 'fixtures', 'coding-kit')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-coding-kit-'))
let app: ElectronApplication
let kit: CodingKit
let n = 0

const checkPage: CheckPageFn = (target, waitMs, _signal, actions, opts) =>
  app.evaluate(
    async ({ app: electronApp }, arg) => {
      await electronApp.whenReady()
      const go = (globalThis as unknown as { __checkPage: (t: unknown, w: number, s: undefined, a: unknown, o: unknown) => Promise<unknown> }).__checkPage
      return go(arg.target, arg.waitMs, undefined, arg.actions, arg.opts)
    },
    { target, waitMs, actions: actions ?? [], opts: opts ?? {} }
  ) as Promise<PageReport>

/** A fresh folder (as a practice run makes one) with the task's starter, or a reference solution copied in. */
async function folderFor(taskId: string, solution: string | null): Promise<string> {
  const folder = join(base, `${taskId}-${++n}`)
  const task = kit.tasks.find((t) => t.id === taskId)!
  if (solution === null) await prepareFolder(kitDir, task, folder)
  else cpSync(join(fixtures, taskId, solution), folder, { recursive: true })
  return folder
}

async function grade(taskId: string, solution: string | null) {
  const task = kit.tasks.find((t) => t.id === taskId)!
  return gradeFolder(await folderFor(taskId, solution), task.checks, checkPage)
}

beforeAll(async () => {
  kit = await loadCodingKit(kitDir)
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
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } })
})

afterAll(async () => {
  if (app) {
    const closed = app.close().then(
      () => true,
      () => false
    )
    const quit = await Promise.race([closed, new Promise<boolean>((r) => setTimeout(() => r(false), 10_000))])
    if (!quit) app.process().kill()
  }
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

const TASKS = ['build-counter', 'build-todo', 'build-temperature', 'build-tip', 'build-tabs', 'build-signup-form', 'fix-cart-total', 'fix-filter-last']

describe('coding practice kit', () => {
  it('has exactly the tasks proved here, each with two good solutions and a wrong one', async () => {
    const k = await loadCodingKit(kitDir)
    expect(k.tasks.map((t) => t.id).sort()).toEqual([...TASKS].sort())
    for (const id of TASKS) for (const s of ['good-a', 'good-b', 'wrong']) expect(existsSync(join(fixtures, id, s, 'index.html')), `${id}/${s}`).toBe(true)
  })

  for (const id of TASKS) {
    it(`${id}: fails on the starter, passes on two good solutions, fails on the wrong one`, { timeout: 240_000 }, async () => {
      const starter = await grade(id, null)
      expect(starter.result, JSON.stringify(starter.checks)).toBe('broken')
      for (const good of ['good-a', 'good-b']) {
        const r = await grade(id, good)
        expect(r.result, `${good}: ${JSON.stringify(r.checks)}`).toBe('works')
      }
      const wrong = await grade(id, 'wrong')
      expect(wrong.result, JSON.stringify(wrong.checks)).toBe('broken')
    })
  }

  it('a page whose script never ends is broken, not "could not run"', { timeout: 240_000 }, async () => {
    const r = await grade('build-counter', 'wrong-hang')
    expect(r.result, JSON.stringify(r.checks)).toBe('broken')
    expect(r.checks.every((c) => c.result === 'broken'), JSON.stringify(r.checks)).toBe(true)
  })

  it('an empty folder is broken because index.html is missing', async () => {
    const r = await grade('build-tabs', null)
    expect(r.checks[0]).toEqual({ name: 'Opening the About tab', result: 'broken', detail: 'index.html is missing' })
  })
  it('a practice page gets nothing from a service on this computer (frame, picture, fetch); an ordinary check still can', { timeout: 120_000 }, async () => {
    const hits: string[] = []
    const server = createServer((req, res) => {
      hits.push(req.url ?? '')
      res.writeHead(200, { 'Content-Type': 'text/plain', 'Access-Control-Allow-Origin': '*' })
      res.end(`SECRET${req.url}`)
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
    const port = (server.address() as AddressInfo).port
    try {
      const folder = join(base, `local-service-${++n}`)
      mkdirSync(folder)
      const svc = `http://127.0.0.1:${port}`
      writeFileSync(
        join(folder, 'index.html'),
        `<!doctype html><body><p>page</p><iframe src="${svc}/frame"></iframe><img src="${svc}/img.png">` +
          `<script>fetch('${svc}/fetch').then((r) => r.text()).then((t) => document.body.append(' GOT:' + t)).catch(() => document.body.append(' NOFETCH'))</script></body>`
      )
      const page = { url: pathToFileURL(join(folder, 'index.html')).href, allowedPrefix: pathToFileURL(folder).href + '/' }
      const strict = await checkPage({ ...page, practiceFolder: folder }, 1500, undefined)
      expect(strict.text).toContain('page')
      expect(strict.text).not.toContain('SECRET')
      expect(strict.text).toContain('NOFETCH')
      expect(hits).toEqual([])
      expect((strict.blocked ?? []).map((b) => b.url).sort()).toEqual([`${svc}/fetch`, `${svc}/frame`, `${svc}/img.png`])
      // The same page as an ordinary check: the picture and the fetch reach the service (frames never could).
      const ordinary = await checkPage(page, 1500, undefined)
      expect(ordinary.text).toContain('GOT:SECRET/fetch')
      expect(hits.sort()).toEqual(['/fetch', '/img.png'])
    } finally {
      server.close()
    }
  })

  it('a practice page reads no file outside its folder, also not through a worker of its own or of a frame', { timeout: 120_000 }, async () => {
    const folder = join(base, `workers-${++n}`)
    mkdirSync(folder)
    writeFileSync(join(base, `outside-${n}.txt`), 'OUTSIDE')
    const file = pathToFileURL(join(base, `outside-${n}.txt`)).href
    // Each way asks for the file outside and writes what it got on the page; the shared one may not exist at all.
    const script = `
      const say = (t) => top.postMessage(t, '*')
      const get = "fetch('${file}').then((r) => r.text()).then(OUT, () => OUT('nothing'))"
      const blob = (code) => URL.createObjectURL(new Blob([code]))
      fetch('${file}').then((r) => r.text()).then((t) => say('page ' + t), () => say('page nothing'))
      new Worker(blob(get.replaceAll('OUT', 'postMessage'))).onmessage = (e) => say('worker ' + e.data)
      try { new SharedWorker(blob('onconnect = (c) => { const p = c.ports[0]; ' + get.replaceAll('OUT', '((t) => p.postMessage(t))') + ' }')).port.onmessage = (e) => say('shared ' + e.data) } catch { say('no shared') }`
    writeFileSync(join(folder, 'frame.html'), `<!doctype html><script>${script}</script>`)
    writeFileSync(
      join(folder, 'index.html'),
      `<!doctype html><body><p>page</p><script>onmessage = (e) => document.body.append(' [' + e.data + ']')</script><script>${script}</script><iframe src="frame.html"></iframe></body>`
    )
    const page = { url: pathToFileURL(join(folder, 'index.html')).href, allowedPrefix: pathToFileURL(folder).href + '/' }
    const strict = await checkPage({ ...page, practiceFolder: folder }, 1500, undefined)
    expect(strict.text).toContain('[page nothing]')
    expect(strict.text).not.toContain('OUTSIDE')
    // The same page as an ordinary check still runs its workers, which shows that the test above asks in a way that works.
    expect((await checkPage(page, 1500, undefined)).text).toContain('[worker OUTSIDE]')
  })
})
