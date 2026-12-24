// run:screenshot: the phone's picture of the project's web page. The phone chooses the project and the width, nothing else.
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, parse, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'
import type { RunState } from '@shared/types'
import type { PageReport, PageTarget } from '../src/main/agent/pageCheck'
import { appShotHandler, MAX_SHOT_BYTES, NO_PAGE_YET, RUN_FIRST } from '../src/main/project/appShot'
import { CHECK_BUSY, PageBusy } from '../src/main/project/pageGate'
import type { CheckPageOptions } from '../src/main/project/pageWindow'
import { pageFileAllowed, projectFileHandlers } from '../src/main/project/projectFiles'
import { AppRunner } from '../src/main/project/runApp'
import { fakeJpeg, fakePng } from './helpers/imageBuilder'

const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-shot-')))
afterAll(() => rmSync(base, { recursive: true, force: true }))
const home = join(base, 'home')
const outside = join(base, 'outside')
mkdirSync(join(home, 'code'), { recursive: true })
mkdirSync(outside)
writeFileSync(join(outside, 'private.png'), 'x')
writeFileSync(join(outside, 'page.html'), 'x')
let n = 0

const link = (to: string, from: string, dir: boolean): boolean => {
  try {
    symlinkSync(to, from, process.platform === 'win32' && dir ? 'junction' : dir ? 'dir' : 'file')
    return true
  } catch {
    return false
  }
}
const jpeg = (bytes = fakeJpeg(390, 844)): PageReport['screenshot'] => ({ bytes, mime: 'image/jpeg', ext: 'jpg', width: 390, height: 844 })

describe('run:screenshot', () => {
  let root: string
  let open: string | null
  let here: boolean
  let run: RunState
  let runner: AppRunner | null
  let answer: Partial<PageReport>
  let during: () => void
  let asked: { target: PageTarget; waitMs: number; opts: CheckPageOptions }[]
  const shoot = (path: unknown = root, ...rest: unknown[]) => {
    const session = (p: string): { root: string } => {
      if (!open || resolve(p).toLowerCase() !== resolve(open).toLowerCase()) throw new Error('That project is not open.')
      return { root: open }
    }
    const handler = appShotHandler({
      files: projectFileHandlers({ session, openedHere: async () => here, home: () => home }),
      runState: (p) => (session(p), runner?.get() ?? run),
      previewPage: async (p) => (session(p), runner?.previewPage() ?? null),
      shot: async (target, waitMs, opts) => {
        asked.push({ target, waitMs, opts })
        during()
        return { url: target.url, title: '', messages: [], failedRequests: [], text: '', controls: [], visuals: 0, screenshot: jpeg(), ...answer }
      }
    })
    return (handler as (...a: unknown[]) => ReturnType<typeof handler>)(path, ...rest)
  }

  beforeEach(() => {
    root = join(home, 'code', `app${++n}`)
    mkdirSync(root)
    writeFileSync(join(root, 'index.html'), '<h1>Shop</h1>')
    open = root
    here = true
    runner = null
    run = { running: true, command: 'npm start', source: 'detected', output: '', url: 'http://localhost:5173/' }
    answer = {}
    during = () => undefined
    asked = []
  })
  const opened = (page: string): RunState => ({ running: false, command: `open:${page}`, source: 'detected', output: '', opened: page })

  it('takes a picture of the running app at the width asked for', async () => {
    const before = Date.now()
    const shot = await shoot(root, 'phone')
    expect(shot).toMatchObject({ width: 390, height: 844, view: 'phone', jpegBase64: fakeJpeg(390, 844).toString('base64') })
    expect(shot.takenAt).toBeGreaterThanOrEqual(before)
    expect(asked[0].target).toEqual({ url: 'http://localhost:5173/', allowedPrefix: 'http://localhost:5173/' })
    expect(asked[0].opts).toMatchObject({ limitMs: 30_000, screenshot: 'jpeg', size: { width: 390, height: 844 } })
    expect((await shoot(root, 'computer')).view).toBe('computer')
    expect(asked[1].opts.size).toEqual({ width: 1280, height: 800 })
    // Anything else is a computer's width, never a size of the phone's own.
    expect((await shoot(root, { width: 9999, height: 9999 })).view).toBe('computer')
    expect(asked[2].opts.size).toEqual({ width: 1280, height: 800 })
  })

  it('takes a picture of a web page "Run my app" opened', async () => {
    run = opened('index.html')
    await shoot(root, 'phone')
    expect(asked[0].target.url).toBe(pathToFileURL(join(root, 'index.html')).href)
  })

  it('takes a picture of the page the preview window shows, also after it was closed', async () => {
    writeFileSync(join(root, 'about.html'), 'x')
    let shows: { open: boolean; page?: string } = { open: false }
    const preview = {
      get isOpen(): boolean { return shows.open },
      state: () => ({ errors: [], ...shows }),
      open: async (t: { rel?: string }) => void (shows = { open: true, page: t.rel }),
      reload: async () => undefined,
      close: async () => void (shows = { open: false })
    }
    runner = new AppRunner(root, () => undefined, async () => undefined, { make: () => preview as never, openUrl: async () => undefined })
    const state = await runner.start(null, false, true)
    expect([state.opened, state.preview?.page]).toEqual([undefined, 'index.html'])
    await shoot(root, 'phone')
    // The owner followed a link in the preview.
    shows = { open: true, page: 'about.html' }
    await shoot(root, 'phone')
    // An address the page gave itself is no page: the one it started with is shown.
    for (const page of ['', 'about', 'index.html/settings', 'http://localhost:1234/admin', '../app/index.html', 'notes.txt']) {
      writeFileSync(join(root, 'notes.txt'), 'x')
      shows = { open: true, page }
      await shoot(root, 'phone')
    }
    await runner.closePreview()
    await shoot(root, 'phone')
    expect(asked.map((a) => a.target.url)).toEqual(['index.html', 'about.html', ...Array<string>(7).fill('index.html')].map((p) => pathToFileURL(join(root, p)).href))
    // The window goes where a page leads it: the same names are kept from the phone.
    writeFileSync(join(root, 'passwords.html'), 'x')
    shows = { open: true, page: 'passwords.html' }
    await expect(shoot(root, 'phone')).rejects.toThrow(/may hold keys or passwords/)
    // A stopped server's address is not used, also when the preview showed it.
    runner = null
    run = { running: false, command: 'npm start', source: 'saved', output: '', url: 'http://localhost:5173/', preview: { open: true, kind: 'server', page: '/', problems: [] } }
    await expect(shoot(root, 'phone')).rejects.toThrow(RUN_FIRST)
  })

  it('says so when the running app has shown no address', async () => {
    run = { running: true, command: 'npm start', source: 'saved', output: '' } as RunState
    await expect(shoot(root, 'phone')).rejects.toThrow(NO_PAGE_YET)
    expect(asked).toEqual([])
  })

  it('asks to run the app first when nothing runs', async () => {
    for (const state of [
      { running: false, command: null, source: 'none', output: '' },
      // The address is kept after the app stopped: another program may answer there now.
      { running: false, command: 'npm start', source: 'saved', output: '', url: 'http://localhost:5173/', exitCode: 0 }
    ] as RunState[]) {
      run = state
      await expect(shoot(root, 'phone')).rejects.toThrow(RUN_FIRST)
    }
    expect(asked).toEqual([])
  })

  it('takes no page, address or anything else from the phone', async () => {
    await shoot(root, 'phone', 'http://localhost:9999/', { url: 'http://localhost:9999/' }, pathToFileURL(join(outside, 'page.html')).href)
    expect(asked).toHaveLength(1)
    expect(asked[0].target.url).toBe('http://localhost:5173/')
  })

  it('refuses an address that is not on this computer, and a page outside the project or gone', async () => {
    run = { ...run, url: 'http://example.com:80/' }
    await expect(shoot(root, 'phone')).rejects.toThrow("Your app's page did not open: it isn't there any more.")
    for (const page of ['../../../outside/page.html', 'gone.html', join(outside, 'page.html')]) {
      run = opened(page)
      await expect(shoot(root, 'phone')).rejects.toThrow("Your app's page did not open: it isn't there any more.")
    }
    expect(asked).toEqual([])
  })

  it('refuses a page with a sensitive name, also through a link', async (ctx) => {
    mkdirSync(join(root, 'secrets'))
    writeFileSync(join(root, 'secrets', 'index.html'), 'x')
    writeFileSync(join(root, 'passwords.html'), 'x')
    for (const page of ['secrets/index.html', 'passwords.html']) {
      run = opened(page)
      await expect(shoot(root, 'phone')).rejects.toThrow(/may hold keys or passwords/)
    }
    if (!link(join(root, 'secrets'), join(root, 'site'), true)) return ctx.skip()
    run = opened('site/index.html')
    await expect(shoot(root, 'phone')).rejects.toThrow(/may hold keys or passwords/)
    expect(asked).toEqual([])
  })

  it('keeps the rules of the Browse tab about projects', async () => {
    here = false
    await expect(shoot(root, 'phone')).rejects.toThrow('Open this project once on the computer to browse its files from the phone.')
    here = true
    open = home
    await expect(shoot(home, 'phone')).rejects.toThrow(/user folder can't be browsed/)
    open = parse(root).root
    await expect(shoot(open, 'phone')).rejects.toThrow(/whole drive|user folder/)
    open = null
    await expect(shoot(root, 'phone')).rejects.toThrow('That project is not open.')
    for (const bad of [undefined, 7, '', 'a\0b']) await expect(shoot(bad, 'phone')).rejects.toThrow(/project path is missing or not valid|not open/)
    expect(asked).toEqual([])
  })

  it('drops the picture when the project was closed or switched meanwhile', async () => {
    during = () => (open = null)
    await expect(shoot(root, 'phone')).rejects.toThrow('That project is not open.')
    open = root
    during = () => (open = join(home, 'code', 'another'))
    // Also when the page went with it.
    answer = { screenshot: undefined, loadError: 'ERR_CONNECTION_REFUSED (http://localhost:5173/)' }
    await expect(shoot(root, 'phone')).rejects.toThrow('That project is not open.')
  })

  it('says in plain words why there is no picture, without addresses or full paths', async () => {
    const where = pathToFileURL(join(root, 'index.html')).href
    const cases: [Partial<PageReport>, RegExp][] = [
      [{ loadError: 'ERR_CONNECTION_REFUSED (http://localhost:5173/)' }, /nothing answers at its address/],
      [{ loadError: `ERR_FILE_NOT_FOUND (${where})` }, /could not load it \(ERR_FILE_NOT_FOUND\)\.$/],
      [{ loadError: 'the address redirected to https://login.example/, which is outside the app, so check_page did not follow it' }, /leads to a place outside your app/],
      [{ crashed: 'the page took more than 20 seconds to load.' }, /it took too long/],
      [{ crashed: 'the check took more than 30 seconds, so it was ended (the page had not finished loading).' }, /it took too long/],
      [{ crashed: 'the page crashed (oom).' }, /crashed or stopped answering/],
      [{ crashed: `the page moved to another address, which did not load: ERR_BLOCKED_BY_CLIENT (${where}).` }, /crashed or stopped answering/],
      [{ crashed: 'check_page could not clear the saved data (and service workers) left by an earlier check (it took more than 3 seconds), so it did not open the page.' }, /window for it could not be set up/],
      [{ screenshotProblem: 'the capture failed' }, /picture could not be taken/],
      [{}, /picture could not be taken/]
    ]
    for (const [r, why] of cases) {
      answer = { screenshot: undefined, ...r }
      const e = (await shoot(root, 'phone').catch((x: Error) => x)) as Error
      expect(e.message).toMatch(/^Your app's page did not open: /)
      expect(e.message).toMatch(why)
      expect(e.message).not.toMatch(/check_page|file:|https?:/)
      expect(e.message).not.toContain(root)
    }
  })

  it('says a busy window as it is, and hides any other error', async () => {
    during = () => {
      throw new PageBusy(CHECK_BUSY)
    }
    await expect(shoot(root, 'phone')).rejects.toThrow(CHECK_BUSY)
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    during = () => {
      throw new Error(`EPERM: ${join(root, 'index.html')}`)
    }
    const e = (await shoot(root, 'phone').catch((x: Error) => x)) as Error
    expect(e.message).toBe("Your app's page did not open: the picture could not be taken. Try again.")
    expect(logged).toHaveBeenCalledTimes(1)
    logged.mockRestore()
  })

  it('sends a JPEG of at most 2 MB, nothing else', async () => {
    answer = { screenshot: { bytes: fakePng(), mime: 'image/png', ext: 'png', width: 390, height: 844 } }
    await expect(shoot(root, 'phone')).rejects.toThrow(/picture could not be taken/)
    answer = { screenshot: jpeg(Buffer.alloc(MAX_SHOT_BYTES + 1)) }
    await expect(shoot(root, 'phone')).rejects.toThrow(/too big to send/)
    answer = { screenshot: jpeg(Buffer.alloc(MAX_SHOT_BYTES)) }
    expect(Buffer.from((await shoot(root, 'phone')).jpegBase64, 'base64')).toHaveLength(MAX_SHOT_BYTES)
  })

  it('lets a file page load only the project\'s own files, and a page of a server none at all', async () => {
    writeFileSync(join(root, 'pic.png'), 'x')
    writeFileSync(join(root, '.env'), 'KEY=1')
    const own = pathToFileURL(join(root, 'pic.png')).href
    run = opened('index.html')
    await shoot(root, 'phone')
    const allow = asked[0].opts.allowFile!
    expect(await allow(own)).toBe(true)
    expect(await allow(pathToFileURL(join(root, '.env')).href)).toBe(false)
    expect(await allow(pathToFileURL(join(outside, 'private.png')).href)).toBe(false)
    run = { ...run, running: true, url: 'http://localhost:5173/' }
    await shoot(root, 'phone')
    expect(await asked[1].opts.allowFile!(own)).toBe(false)
  })
})

describe('files a pictured page may load', () => {
  const root = join(home, 'code', 'files')
  mkdirSync(join(root, 'dist', '.ssh'), { recursive: true })
  mkdirSync(join(root, 'node_modules', 'lib'), { recursive: true })
  for (const f of ['a b#1.png', 'style.css', '.env', '.env.local', 'server.key', 'id_rsa', 'my-secret.js', 'dist/app.js', 'dist/.ssh/x.png', 'node_modules/lib/i.js', 'Shop.lnk']) writeFileSync(join(root, f), 'x')
  const ok = (path: string): Promise<boolean> => pageFileAllowed(root, pathToFileURL(join(root, path)).href)

  it('allows ordinary files, in built and installed folders too', async () => {
    for (const f of ['a b#1.png', 'style.css', 'dist/app.js', 'node_modules/lib/i.js']) expect(await ok(f), f).toBe(true)
    expect(await pageFileAllowed(root, `${pathToFileURL(join(root, 'dist/app.js')).href}?v=2#x`)).toBe(true)
  })

  it('refuses sensitive names anywhere on the way, folders, shortcuts, files that are not there and other addresses', async () => {
    for (const f of ['.env', '.env.local', 'server.key', 'id_rsa', 'my-secret.js', 'dist/.ssh/x.png', '', 'dist', 'none.css', 'Shop.lnk', '../../../outside/private.png']) expect(await ok(f), f).toBe(false)
    expect(await pageFileAllowed(root, `${pathToFileURL(root).href}/%2Eenv`)).toBe(false)
    for (const url of ['file://server/share/a.png', 'file:////server/share/a.png', 'http://localhost/a.png', 'nonsense']) expect(await pageFileAllowed(root, url), url).toBe(false)
  })

  it('goes by the real path: links that lead out, or to a sensitive file, are refused', async (ctx) => {
    if (!link(outside, join(root, 'out'), true) || !link(join(root, 'dist', '.ssh'), join(root, 'pics'), true)) return ctx.skip()
    expect(await ok('out/private.png')).toBe(false)
    expect(await ok('pics/x.png')).toBe(false)
    if (!link(join(root, '.env'), join(root, 'logo.png'), false)) return ctx.skip()
    expect(await ok('logo.png')).toBe(false)
    // A link inside the project to an ordinary file of it is fine; one with a sensitive name of its own is not.
    link(join(root, 'dist', 'app.js'), join(root, 'app.js'), false)
    link(join(root, 'dist', 'app.js'), join(root, 'token.js'), false)
    expect(await ok('app.js')).toBe(true)
    expect(await ok('token.js')).toBe(false)
  })
})
