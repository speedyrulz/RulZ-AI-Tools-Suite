// Regressions from the 2026-12-22 audit: pages with a #route or a "#" in their path, plain numbers as expected texts,
// EXIF orientation, print and file dialogs in the report, and warnings that hid errors. (What needs a real page is in
// tests/e2e/audit-pages.e2e.ts.)
import type { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { jpegOrientation } from '../src/main/agent/imageProcess'
import { formatPageReport, pageTarget, popupScript, practicePageRefusal } from '../src/main/agent/pageCheck'
import { checkTarget, parseSaveCheck } from '../src/main/agent/savedChecks'
import { checkPageInWindow } from '../src/main/project/pageWindow'

const fake = vi.hoisted(() => ({ commands: [] as { method: string; params?: unknown }[], onLoad: (_wc: EventEmitter, _dbg: (method: string, params: unknown) => void): void => undefined }))

vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class WebContents extends EventEmitter {
    listener: (e: unknown, method: string, params: unknown) => void = () => undefined
    debugger = {
      attach: (): void => undefined,
      on: (_e: string, l: (e: unknown, method: string, params: unknown) => void): void => void (this.listener = l),
      sendCommand: async (method: string, params?: unknown): Promise<unknown> => (fake.commands.push({ method, params }), {}),
      isAttached: (): boolean => false
    }
    setAudioMuted(): void {}
    setWebRTCIPHandlingPolicy(): void {}
    setWindowOpenHandler(): void {}
    async executeJavaScript(): Promise<unknown> {
      return { title: 'My app', text: 'Hello', controls: [], visuals: 0 }
    }
  }
  class BrowserWindow {
    webContents = new WebContents()
    async loadURL(url: string): Promise<void> {
      if (url !== 'about:blank') fake.onLoad(this.webContents, (method, params) => this.webContents.listener({}, method, params))
    }
    isDestroyed(): boolean {
      return false
    }
    destroy(): void {}
  }
  const ses = Object.assign(new EventEmitter(), {
    clearStorageData: async () => undefined,
    clearCache: async () => undefined,
    setPermissionRequestHandler: () => undefined,
    webRequest: { onBeforeRequest: () => undefined, onCompleted: () => undefined, onErrorOccurred: () => undefined }
  })
  return { BrowserWindow, session: { fromPartition: () => ses } }
})

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit-pages-'))
const root = join(base, 'C# shop')
const href = (...p: string[]): string => pathToFileURL(join(root, ...p)).href

beforeAll(() => {
  mkdirSync(join(root, 'pages'), { recursive: true })
  mkdirSync(join(base, 'C'))
  writeFileSync(join(root, 'index.html'), '<h1>Shop</h1>')
  writeFileSync(join(root, 'pages', 'c#.html'), '<h1>C#</h1>')
  writeFileSync(join(base, 'secret.html'), 'no')
})
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

const steps = [{ do: 'click', target: 'Add' }]
const save = (args: Record<string, unknown>): ReturnType<typeof parseSaveCheck> => parseSaveCheck(root, { name: 'x', page: 'index.html', actions: steps, expect_text: 'ok', ...args })

describe('the page of a check', () => {
  it('keeps the #route and ?query of an HTML file', async () => {
    expect((await pageTarget(root, 'index.html#/cart')).url).toBe(`${href('index.html')}#/cart`)
    expect((await pageTarget(root, 'index.html?item=1#/cart?x=2')).url).toBe(`${href('index.html')}?item=1#/cart?x=2`)
    expect((await pageTarget(root, `${href('index.html')}?a=1#/cart`)).url).toBe(`${href('index.html')}?a=1#/cart`)
    expect((await pageTarget(root, 'index.html')).url).toBe(href('index.html'))
  })

  it('takes a "#" in a folder or file name as part of the name', async () => {
    expect((await pageTarget(root, join(root, 'index.html'))).url).toBe(href('index.html'))
    expect((await pageTarget(root, `${join(root, 'index.html')}#/cart`)).url).toBe(`${href('index.html')}#/cart`)
    expect((await pageTarget(root, 'pages/c#.html')).url).toBe(href('pages', 'c#.html'))
    expect((await pageTarget(root, 'pages/c#.html#top')).url).toBe(`${href('pages', 'c#.html')}#top`)
    expect(await practicePageRefusal(root, join(root, 'index.html'))).toBeNull()
    expect(await practicePageRefusal(root, 'index.html#/cart')).toBeNull()
  })

  it('still refuses what is outside the project, whatever the route says', async () => {
    for (const page of ['../secret.html', '../secret.html#/index.html', '../secret.html?x=index.html', 'x#/../../secret.html', `${join(base, 'secret.html')}#a`]) {
      await expect(pageTarget(root, page), page).rejects.toThrow(/outside the project/)
      expect(await practicePageRefusal(root, page), page).toMatch(/not a file inside this folder/)
      expect(await save({ page }), page).toHaveProperty('error', expect.stringMatching(/outside the project/))
    }
    // (With backslashes it is a network path only on Windows.)
    for (const page of ['//server/share/x.html#/a', ...(process.platform === 'win32' ? ['\\\\server\\share\\x.html?b'] : [])]) expect(await practicePageRefusal(root, page), page).toMatch(/not a file inside this folder/)
    // A file that isn't there is named without its route.
    await expect(pageTarget(root, 'missing.html#/cart')).rejects.toThrow('"missing.html" is not a file in the project')
    await expect(pageTarget(root, join(root, 'missing.html?v=1.2'))).rejects.toThrow('"missing.html" is not a file in the project')
  })

  it('stores the route with a saved check and opens it again; a check stored without one still opens', async () => {
    expect(await save({ page: 'index.html#/cart' })).toMatchObject({ draft: { page: { kind: 'file', path: 'index.html#/cart' } } })
    expect(await save({ page: join(root, 'pages', 'c#.html') })).toMatchObject({ draft: { page: { kind: 'file', path: 'pages/c#.html' } } })
    expect(await save({ page: `${href('index.html')}#/cart` })).toMatchObject({ draft: { page: { kind: 'file', path: 'index.html#/cart' } } })
    expect((await checkTarget(root, { kind: 'file', path: 'index.html#/cart' })).url).toBe(`${href('index.html')}#/cart`)
    expect((await checkTarget(root, { kind: 'file', path: 'index.html' })).url).toBe(href('index.html'))
    expect(await save({ page: 'file://%' })).toHaveProperty('error')
  })
})

describe('expected texts of a saved check', () => {
  it('takes a plain number, true or null as the text itself', async () => {
    for (const t of ['42', '1.50', 'true', 'null', 'ok']) expect(await save({ expect_text: t }), t).toMatchObject({ draft: { expectText: [t] } })
    expect(await save({ expect_text: 42 })).toMatchObject({ draft: { expectText: ['42'] } })
    expect(await save({ expect_text: '["a", 2]' })).toMatchObject({ draft: { expectText: ['a', '2'] } })
    expect(await save({ expect_text: '{"a": 1}' })).toHaveProperty('error', expect.stringMatching(/must be a JSON list/))
  })
})

describe('EXIF orientation', () => {
  const exif = (tiffHex: string): Buffer => {
    const body = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), Buffer.from(tiffHex, 'hex')])
    return Buffer.concat([Buffer.from([0xff, 0xe1, 0, body.length + 2]), body])
  }
  const jpeg = (...segments: Buffer[]): Buffer => Buffer.concat([Buffer.from([0xff, 0xd8]), Buffer.from('ffe000040000', 'hex'), ...segments, Buffer.from('ffda0004000000ffd9', 'hex')])

  it('reads both byte orders, and takes anything odd as upright', () => {
    expect(jpegOrientation(jpeg(exif('4d4d002a00000008000101120003000000010006000000000000')))).toBe(6)
    expect(jpegOrientation(jpeg(exif('49492a0008000000010012010300010000000800000000000000')))).toBe(8)
    expect(jpegOrientation(jpeg(exif('4d4d002a00000008000101120003000000010009000000000000')))).toBe(1)
    expect(jpegOrientation(jpeg(exif('4d4d002affffffff000101120003000000010006000000000000')))).toBe(1)
    expect(jpegOrientation(jpeg(exif('4d4d002a00000008ffff')))).toBe(1)
    expect(jpegOrientation(jpeg())).toBe(1)
    expect(jpegOrientation(Buffer.from([0xff, 0xd8, 0xff]))).toBe(1)
  })
})

describe('the hidden window', () => {
  it('keeps file dialogs off the screen and reports them', async () => {
    fake.commands.length = 0
    fake.onLoad = (_wc, dbg) => dbg('Page.fileChooserOpened', { mode: 'selectSingle' })
    const r = await checkPageInWindow({ url: href('index.html'), allowedPrefix: `${href()}/` }, 0)
    expect(fake.commands).toContainEqual({ method: 'Page.setInterceptFileChooserDialog', params: { enabled: true } })
    expect(r.popups).toEqual([{ kind: 'file', message: '', step: undefined }])
    expect(formatPageReport(r)).toContain('the page opened a file dialog: it was not shown and no file was chosen')
  })

  it('still reports an error after hundreds of warnings', async () => {
    fake.onLoad = (wc) => {
      for (let i = 0; i < 250; i++) wc.emit('console-message', { level: 'warning', message: `deprecated ${i}` })
      wc.emit('console-message', { level: 'error', message: 'Uncaught Error: broken for real' })
    }
    const r = await checkPageInWindow({ url: href('index.html'), allowedPrefix: `${href()}/` }, 0)
    expect(r.messages.filter((m) => m.level === 'warning')).toHaveLength(200)
    expect(r.messages.filter((m) => m.level === 'error').map((m) => m.message)).toEqual(['Uncaught Error: broken for real'])
  })
})

it("answers alert, confirm and prompt, but lets a page have its own (a fixed property would be a script error there)", () => {
  const logged: string[] = []
  const w: Record<string, any> = { alert: 'real', confirm: 'real', prompt: 'real', print: 'real', Document: class { execCommand(): void {} } }
  class Observer {
    observe(): void {}
  }
  new Function('window', 'console', 'document', 'MutationObserver', popupScript('T'))(w, { debug: (m: string) => logged.push(m) }, {}, Observer)
  w.alert('a')
  expect([w.confirm('b'), w.prompt('c', 'd')]).toEqual([true, 'd'])
  expect(logged).toEqual([
    'T{"kind":"alert","message":"a"}',
    'T{"kind":"confirm","message":"b","answer":"OK"}',
    'T{"kind":"prompt","message":"c","answer":"d"}'
  ])
  for (const k of ['alert', 'confirm', 'prompt', 'print']) expect(Object.getOwnPropertyDescriptor(w, k)).toMatchObject({ writable: true, enumerable: true, configurable: true })
})
