// Trying out real Electron apps (helpers/desktopApps.ts): clicking and typing, what the report says when an app fails,
// hangs or waits at a box, and that no process and no folder is left afterwards. The driver runs in this test's own
// process, and once inside a real Electron program, as in the app. One app at a time.
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { build } from 'esbuild'
import { _electron } from 'playwright-core'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import { readDimensions, type ImageDecoder, type Raster } from '../../src/main/agent/imageProcess'
import { formatDesktopReport, ownerReport } from '../../src/main/agent/appCheck'
import { formatPageReport, pageCheckFailed, type PageAction } from '../../src/main/agent/pageCheck'
import type { DesktopTarget } from '../../src/main/project/desktopApp'
import { checkDesktopApp, type CheckDesktopOptions, type DesktopReport } from '../../src/main/project/desktopDriver'
import { APPS, writeApp } from '../helpers/desktopApps'
import { notedPids, stillRunning } from '../helpers/running'

const appRoot = resolve(__dirname, '../..')
const program = realpathSync.native(createRequire(import.meta.url)('electron') as string)
const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-desktop-e2e-')))
const dirs: Record<string, string> = {}
/** Chromium refuses to run as root with its sandbox on (this test in a container). */
const forTests = { args: process.platform === 'linux' && process.getuid?.() === 0 ? ['--no-sandbox'] : [], anyProgram: true }

const target = (name: string, more: Partial<DesktopTarget> = {}): DesktopTarget => ({ root: dirs[name], entry: dirs[name], program, onlyOneCopy: false, movesData: false, ...more })
const run = (name: string, actions: PageAction[] = [], opts: CheckDesktopOptions = {}, waitMs = 200): Promise<DesktopReport> => checkDesktopApp(target(name), waitMs, undefined, actions, { ...opts, forTests })
const click = (t: string): PageAction => ({ do: 'click', target: t })
const pids = (name: string): number[] => notedPids(join(dirs[name], 'pids'))
const left = (name: string): (number | string)[] => stillRunning(join(dirs[name], 'pids'))
/** Reads only the size, so this needs no Electron. */
const decoder: ImageDecoder = {
  decode: async (bytes, format) => {
    const size = readDimensions(bytes, format)!
    const raster: Raster = { ...size, resize: (width, height) => ({ ...raster, width, height }), png: () => bytes, jpeg: () => bytes, hasAlpha: () => false }
    return raster
  }
}

beforeAll(() => {
  for (const [name, files] of Object.entries(APPS)) dirs[name] = writeApp(base, name, files)
})
afterEach(() => {
  for (const name of Object.keys(dirs)) {
    expect(left(name), name).toEqual([])
    // All gone: the next test has only its own to look for.
    rmSync(join(dirs[name], 'pids'), { force: true })
  }
  expect(readdirSync(realpathSync.native(tmpdir())).filter((f) => /^rulz-app-check-[0-9a-f]{32}$/.test(f))).toEqual([])
})
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 }))

describe('using an app', () => {
  it('types, clicks, reads the answer and takes a picture, with a data folder of its own', async () => {
    const r = await run('Notes', [{ do: 'type', target: 'Note', text: 'milk "2"' }, click('Save'), { do: 'wait', seconds: 0.3 }], { screenshot: true, decoder })
    expect(r.crashed ?? r.loadError ?? r.leftRunning).toBeUndefined()
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done'])
    const file = /Saved "milk "2"" in (.*note\.txt)/.exec(r.text)?.[1] ?? ''
    expect(file).toMatch(/rulz-app-check-[0-9a-f]{32}/)
    expect(existsSync(file)).toBe(false)
    expect(r).toMatchObject({ title: 'Notes', window: 1, windows: [{ number: 1, title: 'Notes', open: true }], notes: [] })
    expect(r.changes?.disappeared).toContain('Nothing yet')
    expect(r.screenshot).toMatchObject({ mime: 'image/png' })
    expect(r.screenshot!.width).toBeGreaterThan(300)
    // What went wrong while it loaded.
    const errors = r.messages.filter((m) => m.level === 'error').map((m) => m.message).join('\n')
    expect(errors).toContain('early error')
    expect(errors).toMatch(/Uncaught ReferenceError: missingFunction is not defined/)
    expect(r.messages.some((m) => m.level === 'warning' && m.message === 'early warning')).toBe(true)
    expect(r.failedRequests).toMatchObject([{ url: expect.stringContaining('missing.png'), problem: 'net::ERR_FILE_NOT_FOUND' }])
    expect(formatPageReport(r)).toContain('type "milk "2"" in field (text) "Note": done')
  })

  it('gives the app only the arguments and variables it would normally get', async () => {
    process.env.ELECTRON_RUN_AS_NODE = '1'
    process.env.RULZ_AGENT_USER_DATA = 'ours'
    try {
      const r = await run('Notes', [click('Args'), { do: 'wait', seconds: 0.3 }])
      expect(r.text).toContain(JSON.stringify({ args: [dirs.Notes], ours: [] }))
    } finally {
      delete process.env.ELECTRON_RUN_AS_NODE
      delete process.env.RULZ_AGENT_USER_DATA
    }
  })

  it('answers alert and confirm, keeps print and file boxes away, and shows that prompt does not work', async () => {
    const r = await run('Notes', [click('Ask'), click('Print'), click('Picture'), click('Name')])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done', 'done'])
    expect(r.popups).toMatchObject([{ kind: 'alert', message: 'Careful', step: 1 }, { kind: 'confirm', message: 'Delete all?', answer: 'OK', step: 1 }, { kind: 'print', step: 2 }, { kind: 'file', step: 3 }])
    expect(r.text).toContain('deleted')
    expect(r.messages.filter((m) => m.step === 4).map((m) => m.message).join()).toMatch(/prompt\(\) is not supported/)
    expect(r.notes).toEqual([])
  })

  it('goes on in the newest window, or the one asked for, and not in the developer tools', async () => {
    const r = await run('Notes', [click('Second'), click('Apply'), { do: 'wait', seconds: 0 }])
    expect(r.steps?.[0].notes).toContain('the app opened window 2 ("Settings")')
    expect(r.steps?.[1]).toMatchObject({ status: 'done', notes: ['in window 2 ("Settings")'] })
    expect(r).toMatchObject({ window: 2, title: 'Settings', windows: [{ number: 1, title: 'Notes' }, { number: 2, title: 'Settings' }] })
    const first = await run('Notes', [click('Second'), click('Warn')], { window: 1 })
    expect(first.steps?.[1]).toMatchObject({ status: 'done', notes: ['in window 1 ("Notes")'] })
    expect(first.window).toBe(1)
    expect(first.mainOutput).toBe('main says hello')
    const byName = await run('Notes', [], { window: 'nope' })
    expect(byName.notes.join()).toContain('no window "nope". Open windows: window 1 ("Notes")')
    const tools = await run('Notes', [click('Tools'), { do: 'wait', seconds: 1 }, click('Warn')])
    expect(tools.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done'])
    expect(tools).toMatchObject({ window: 1, windows: [{ title: 'Notes' }] })
  })

  it('uses the window that can be seen, not a hidden one', async () => {
    const r = await run('Worker', [{ do: 'wait', seconds: 1 }, click('Quit')])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done'])
    expect(r).toMatchObject({ window: 1, title: 'Used', windows: [{ title: 'Used' }, { title: 'Hidden', hidden: true }] })
    expect(r.windows[0].hidden).toBeUndefined()
    // One that is shown a moment after it was made is the one to go on in.
    const late = await run('Worker', [click('Late'), click('Apply')])
    expect(late.steps?.map((s) => s.status)).toEqual(['done', 'done'])
    expect(late.title).toBe('Late')
    const never = await run('NeverShown')
    expect(never.crashed ?? never.loadError).toBeUndefined()
    expect(never.notes.join()).toMatch(/Window 1 .*is hidden/)
  })

  it("reports links and files the app wants to open, and starts none of the owner's programs", async () => {
    // Linux opens them with this program: a stand-in that writes down that it was started.
    const bin = join(base, 'bin')
    const opened = join(base, 'opened')
    mkdirSync(bin, { recursive: true })
    writeFileSync(join(bin, 'xdg-open'), `#!/bin/sh\necho "$1" >> "${opened}"\n`, { mode: 0o755 })
    const path = process.env.PATH
    if (process.platform === 'linux') process.env.PATH = `${bin}:${path}`
    try {
      const r = await run('Links', [click('Link'), { do: 'wait', seconds: 0.5 }, click('Page'), { do: 'wait', seconds: 0.5 }])
      expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done', 'done'])
      expect(existsSync(opened) ? readFileSync(opened, 'utf8') : '').toBe('')
      expect(r.changes?.appeared).toEqual(['page'])
      expect(r.steps?.[0].notes?.join()).toContain('the app wanted to open https://example.com/a in another program')
      const notes = r.notes.join('\n')
      for (const what of ['https://example.com/a', dirs.Links, 'https://example.com/b']) expect(notes).toContain(what)
    } finally {
      process.env.PATH = path
    }
  })

  it('reports an error in the main process that a click caused, and a window that closes', async () => {
    const r = await run('Notes', [click('Fail')])
    expect(r.messages.filter((m) => m.step === 1).map((m) => m.message).join('\n')).toMatch(/Error occurred in handler for 'fail': Error: the disk is full/)
    expect(r.mainOutput).toContain('the disk is full')
    expect(pageCheckFailed(r)).toBe(true)
    const closed = await run('Notes', [click('Close')])
    expect(closed.steps?.[0]).toMatchObject({ status: 'done' })
    expect(closed.crashed).toBeUndefined()
    expect(closed.notes.join()).toMatch(/The app closed during the steps/)
  })

  it('reloads a page that asks "Leave site?"', async () => {
    const r = await run('Breaks', [{ do: 'type', target: 'input', text: 'x' }, { do: 'reload' }])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done'])
    expect(r.popups).toMatchObject([{ kind: 'leave', step: 2 }])
  })
})

describe('an app that fails', () => {
  it('says why it did not start or load', async () => {
    expect((await run('NoPage')).loadError).toMatch(/ERR_FILE_NOT_FOUND.*gone\.html/)
    expect((await run('NoServer')).loadError).toMatch(/ERR_(CONNECTION_REFUSED|UNSAFE_PORT).*localhost:9/)
    const r = await run('ThrowsAtStart')
    expect(r.loadError).toMatch(/showed no window.*(bad start|error box)/)
    expect(r.messages[0]).toMatchObject({ level: 'error', message: expect.stringContaining('bad start') })
  })

  it('waits for a page that is still on its way, and does not take the empty window for it', async () => {
    const failed = await run('FailsLate')
    expect(failed.loadError).toMatch(/ERR_(EMPTY_RESPONSE|CONNECTION_RESET|CONNECTION_CLOSED).*127\.0\.0\.1/)
    expect(pageCheckFailed(failed)).toBe(true)
    const late = await run('LoadsLate')
    expect(late.crashed ?? late.loadError).toBeUndefined()
    expect(late).toMatchObject({ title: 'Slow', text: expect.stringContaining('Here at last') })
  })

  it('waits for the page of a window that a step opened', async () => {
    const second = await run('SecondFailsLate', [click('Second')])
    expect(second.steps?.[0]).toMatchObject({ status: 'failed', error: expect.stringMatching(/did not load.*ERR_/) })
  })

  it('accepts a window that is meant to stay empty', async () => {
    for (const name of ['StaysBlank', 'NoContent']) {
      const r = await run(name)
      expect(r.crashed ?? r.loadError, name).toBeUndefined()
      expect(r, name).toMatchObject({ window: 1, text: '' })
    }
  })

  it('names the page of a window that was empty at first', async () => {
    const failed = await run('FailsAfterwards')
    expect(failed.loadError).toMatch(/ERR_FILE_NOT_FOUND.*gone\.html/)
    expect(failed.url).toMatch(/gone\.html$/)
    const fine = await run('LoadsAfterwards')
    expect(fine.crashed ?? fine.loadError).toBeUndefined()
    expect(fine).toMatchObject({ title: 'LoadsAfterwards', url: expect.stringMatching(/index\.html$/) })
    const second = await run('SecondFailsAfterwards', [click('Second')])
    expect(second.steps?.[0]).toMatchObject({ status: 'failed', error: expect.stringMatching(/did not load.*ERR_FILE_NOT_FOUND.*gone\.html/) })
  })

  it('does not call a window without a page an endless loop', async () => {
    expect((await run('LoadsNothing')).crashed).toMatch(/^the window is empty: the app did not load a page in it/)
    expect((await run('NeverAnswers')).crashed).toMatch(/^the window took more than 20 seconds to load/)
  })

  it('says when it waits at a box nobody can answer', async () => {
    const ask = await run('Boxes', [click('Ask'), click('Choose')])
    expect(ask.steps).toMatchObject([{ status: 'done', notes: [expect.stringContaining('opened a message box ("Really delete?")')] }, { status: 'failed', error: expect.stringContaining("can't be answered") }])
    expect(ask.notes.join()).toContain('was not tried')
    const sync = await run('Boxes', [click('AskSync')])
    expect(sync.steps?.[0]).toMatchObject({ status: 'done', notes: [expect.stringContaining('Overwrite it?')] })
    expect(sync.notes.join()).toContain('could not be read')
    // While the check waits for a window to load, or for the app to end.
    const later = await run('BoxLater', [], {}, 1200)
    expect(later.crashed).toMatch(/waiting at a message box \("Welcome"\)/)
    const end = await run('BoxAtEnd', [click('Close')])
    expect(end.steps).toMatchObject([{ status: 'done' }])
    expect(end.notes.join()).toContain('a message box ("Really quit?")')
    const choose = await run('Boxes', [click('Choose'), click('Ask')])
    expect(choose.steps).toMatchObject([{ status: 'done', notes: [expect.stringContaining('box to choose a file ("Pick a file")')] }, { status: 'failed' }])
    const error = await run('Boxes', [click('Error')])
    expect(error.messages.map((m) => m.message).join()).toContain('Uncaught in the main process: Error: boom in main')
    expect(pageCheckFailed(error)).toBe(true)
  })

  it('says that what it read is from before the steps when a box or a loop keeps it from reading again', async () => {
    for (const label of ['Delete', 'Spin']) {
      const r = await run('Deletes', [click(label)])
      expect(r, label).toMatchObject({ beforeSteps: true, windows: [{ open: true }] })
      const text = formatDesktopReport(r)
      expect(text, label).toMatch(/before the steps \(its text\):\n[^]*OLD STATE/)
      expect(text, label).not.toMatch(/after the steps \(its text\)|^Important: the owner/m)
    }
    const fine = await run('Notes', [click('Save')])
    expect(fine).not.toHaveProperty('beforeSteps')
    const early = await run('BoxLater', [{ do: 'wait', seconds: 1 }], {}, 1500)
    expect(formatDesktopReport(early)).toMatch(/none of the steps were run\. (?!No window)/)
  })

  it('stopped right away: never says that the app was tried out', async () => {
    const stop = new AbortController()
    const check = checkDesktopApp(target('Notes'), 0, stop.signal, [click('Save')], { forTests })
    stop.abort()
    expect(ownerReport(await check, true)).toBe('This was stopped before a window of your app had opened, so nothing was tried out.')
  })

  it('survives an endless loop in a window and in the main process, and a crash', async () => {
    const loop = await run('Notes', [click('Loop'), click('Save')])
    expect(loop.steps).toMatchObject([{ status: 'failed', error: expect.stringMatching(/window stopped answering.*endless loop/) }, { status: 'not run' }])
    const main = await run('Breaks', [click('Loop'), click('Loop')])
    expect(main.crashed).toMatch(/the app stopped answering.*main process/)
    const crash = await run('Breaks', [click('Crash')])
    expect(crash.crashed).toMatch(/window 1.* crashed/)
    const exit = await run('Breaks', [click('Exit')])
    expect(exit.crashed).toMatch(/stopped unexpectedly \(code 5\)/)
  })
})

describe('nothing is left', () => {
  it('ends an app that hides, refuses to quit and has started a program', async () => {
    const r = await run('Stays', [click('Go')])
    expect(r.notes.join()).toMatch(/did not close within 3 seconds/)
    expect(pids('Stays').length).toBe(2)
  })

  it('ends an app that starts itself again', async () => {
    const polite = await run('Restarts', [click('Polite'), { do: 'wait', seconds: 1 }])
    expect(polite.notes.join()).toMatch(/asked to start itself again; that is not done/)
    expect(pids('Restarts').length).toBe(1)
    await run('Restarts', [click('Hard')])
    await new Promise((ok) => setTimeout(ok, 2500))
    // Also the copy, if it got as far as running its code (afterEach looks at all of them).
    expect(left('Restarts')).toEqual([])
  })

  it("leaves the owner's open copy alone", async () => {
    const env = { ...process.env }
    delete env.ELECTRON_RUN_AS_NODE
    const own = spawn(program, [...forTests.args, dirs.OneCopy], { stdio: 'ignore', env })
    try {
      for (let i = 0; i < 100 && !existsSync(join(dirs.OneCopy, 'real-data')); i++) await new Promise((ok) => setTimeout(ok, 100))
      await new Promise((ok) => setTimeout(ok, 1500))
      const seen = await checkDesktopApp(target('OneCopy', { onlyOneCopy: true, movesData: true }), 0, undefined, [], { forTests })
      expect(seen.loadError).toMatch(/already open.*not touched/)
      expect(pids('OneCopy').length).toBe(1)
      // An installed copy runs another program file, so it is only noticed when the app closes again at once.
      const late = await checkDesktopApp(target('OneCopy', { onlyOneCopy: true }), 0, undefined, [], { forTests })
      expect(late.loadError).toMatch(/probably open already/)
      expect(own.exitCode ?? own.signalCode).toBeNull()
    } finally {
      const gone = new Promise((ok) => own.once('exit', ok))
      own.kill('SIGKILL')
      await gone
    }
  })
})

describe('inside a real Electron program', () => {
  beforeAll(async () => {
    mkdirSync(join(base, 'host'))
    await build({ entryPoints: [join(appRoot, 'src/main/project/desktopDriver.ts')], bundle: true, platform: 'node', format: 'cjs', target: 'node22', external: ['electron'], outfile: join(base, 'host/driver.cjs'), logLevel: 'silent' })
    writeFileSync(join(base, 'host/main.cjs'), "const { app } = require('electron')\napp.on('window-all-closed', () => {})\nglobalThis.__check = require('./driver.cjs').checkDesktopApp\n")
  })

  it('takes a picture with its own picture code', async () => {
    const host = await _electron.launch({ executablePath: program, args: [...forTests.args, join(base, 'host/main.cjs')] })
    try {
      const r = await host.evaluate(
        async ({ app }, arg) => {
          await app.whenReady()
          const check = (globalThis as unknown as { __check: (...a: unknown[]) => Promise<{ screenshot?: { bytes: Buffer; width: number; mime: string }; screenshotProblem?: string; steps?: { status: string; error?: string }[] }> }).__check
          const report = await check(arg.target, 0, undefined, [{ do: 'type', target: 'Note', text: 'x' }], { screenshot: true, forTests: arg.forTests })
          return { ...report, screenshot: report.screenshot && { width: report.screenshot.width, mime: report.screenshot.mime, size: report.screenshot.bytes.length } }
        },
        { target: target('Notes'), forTests }
      )
      expect(r.screenshotProblem).toBeUndefined()
      expect(r.screenshot).toMatchObject({ mime: 'image/png' })
      expect(r.screenshot!.size).toBeGreaterThan(1000)
      expect(r.steps).toMatchObject([{ status: 'done' }])
    } finally {
      await host.close()
    }
  })
})
