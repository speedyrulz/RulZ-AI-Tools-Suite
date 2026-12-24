// The Electron side of tests/e2e/preview-window.e2e.ts: a bare app with the preview window's class, driven over Node's
// message channel. Not through playwright: that attaches the DevTools protocol to every page, which answers its
// alert/confirm/prompt boxes and would hide what really happens.
import { app, BrowserWindow, Menu, session, webContents } from 'electron'
import { isBackgroundMode } from '../../src/main/backgroundMode'
import { previewPartition } from '../../src/main/project/previewPolicy'
import { PreviewWindow, registerPreviewScheme, type PreviewDeps, type PreviewState } from '../../src/main/project/previewWindow'

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function until<T>(what: string, check: () => T | Promise<T>, ms = 8000): Promise<NonNullable<T>> {
  const end = Date.now() + ms
  for (;;) {
    const v = await check()
    if (v) return v as NonNullable<T>
    if (Date.now() > end) throw new Error(`Waited too long for: ${what}`)
    await sleep(25)
  }
}

const log = { external: [] as string[], states: [] as PreviewState[], rejections: [] as string[] }
process.on('unhandledRejection', (e) => log.rejections.push(String(e)))
process.on('uncaughtException', (e) => log.rejections.push(String(e)))

const make = (deps: Partial<PreviewDeps> & { root: string }): PreviewWindow =>
  new PreviewWindow({
    projectName: 'Shop',
    projectKey: deps.root,
    openExternal: (url) => void log.external.push(url),
    onState: (s) => void log.states.push(s),
    ...deps
  })

/** The preview's window: the one that isn't a dialog. */
const main = (): Electron.BrowserWindow => {
  const win = BrowserWindow.getAllWindows().find((w) => !w.getParentWindow())
  if (!win) throw new Error('no preview window')
  return win
}
const inPage = <T>(code: string): Promise<T> => main().webContents.mainFrame.executeJavaScript(code) as Promise<T>

/** A real click (or key), as the window sees one, in the middle of an element. */
async function click(selector: string, win = main()): Promise<void> {
  // The browser drops clicks on a page it has not drawn yet; nobody can click what they don't see. A window that is never
  // drawn (off the screen) is clicked all the same.
  await until('the page to be drawn', () => win.webContents.executeJavaScript("performance.getEntriesByType('paint').length > 0") as Promise<boolean>, 3000).catch(() => undefined)
  const at = (await win.webContents.executeJavaScript(
    `(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return { x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height / 2) } })()`
  )) as { x: number; y: number }
  for (const type of ['mouseDown', 'mouseUp'] as const) win.webContents.sendInputEvent({ type, ...at, button: 'left', clickCount: 1 })
  await sleep(150)
}

const dialog = (): Promise<Electron.BrowserWindow> =>
  until('a dialog', async () => {
    const box = BrowserWindow.getAllWindows().find((w) => w.getParentWindow())
    return box && !box.webContents.isLoading() && (await box.webContents.executeJavaScript("!!document.getElementById('who')?.textContent").catch(() => false)) ? box : null
  })

const tools = { app, BrowserWindow, session, webContents, make, log, main, inPage, click, dialog, until, sleep, previewPartition }
export type PreviewTools = typeof tools

const userData = process.env.PREVIEW_TEST_USER_DATA
if (!userData) throw new Error('no folder for the test')
app.setPath('userData', userData)
app.on('window-all-closed', () => undefined)
Menu.setApplicationMenu(null)
// "The internet" of these tests: names that lead to servers of the test on this computer.
app.commandLine.appendSwitch('host-resolver-rules', 'MAP *.test 127.0.0.1')
app.commandLine.appendSwitch('no-proxy-server')
if (process.env.PREVIEW_TEST_NO_SCHEME !== '1') registerPreviewScheme()
if (isBackgroundMode()) {
  // Draws, far off the screen and without focus, instead of being minimized (see e2eWindow.ts).
  app.commandLine.appendSwitch('disable-features', 'CalculateNativeWinOcclusion')
  app.on('browser-window-created', (_e, win) =>
    setTimeout(() => {
      if (win.isDestroyed() || win.getParentWindow()) return
      const { width, height } = win.getBounds()
      win.setBounds({ x: -30_000, y: -30_000, width, height })
      win.showInactive()
      win.setBounds({ x: -30_000, y: -30_000, width, height })
    }, 50)
  )
}

process.on('message', (m: { id: number; code: string; arg: unknown }) => {
  void (async () => {
    try {
      const fn = (0, eval)(`(${m.code})`) as (t: PreviewTools, arg: unknown) => unknown
      process.send!({ id: m.id, value: await fn(tools, m.arg) })
    } catch (e) {
      process.send!({ id: m.id, error: e instanceof Error ? (e.stack ?? e.message) : String(e) })
    }
  })()
})
void app.whenReady().then(() => process.send!({ id: 0 }))
