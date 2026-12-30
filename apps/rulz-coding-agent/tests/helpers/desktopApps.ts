// Small real Electron apps for e2e/desktop-driver.e2e.ts, written into a temporary folder: one that works, and ones
// that hang, crash, hide, start themselves again or wait at a box.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isBackgroundMode } from '../../src/main/backgroundMode'

const PRELOAD = `const { contextBridge, ipcRenderer } = require('electron')
contextBridge.exposeInMainWorld('api', { call: (name, ...args) => ipcRenderer.invoke(name, ...args), sync: (name) => ipcRenderer.sendSync(name) })
`
// RULZ_BACKGROUND (an agent runs the tests on somebody's computer): the windows are outside the screen and don't take the keyboard.
const BACKGROUND = isBackgroundMode()
const START = `const { app, BrowserWindow, ipcMain, dialog } = require('electron')
const fs = require('node:fs')
const path = require('node:path')
const { spawn } = require('node:child_process')
const pids = path.join(__dirname, 'pids')
const note = (pid) => fs.appendFileSync(pids, pid + '\\n')
note(process.pid)
let win
const open = (page = 'index.html', o = {}) => {
  const w = new BrowserWindow({ width: 600, height: 400, webPreferences: { preload: path.join(__dirname, 'preload.cjs') }, ...o${BACKGROUND ? ', x: -4000, y: -4000, show: false' : ''} })
  if (${BACKGROUND} && o.show !== false) w.showInactive()
  // '': a window without a page.
  if (!page) return w
  if (/^\\w+:/.test(page)) w.loadURL(page).catch(() => {})
  else w.loadFile(page).catch(() => {})
  return w
}
app.on('window-all-closed', () => app.quit())
`

export interface AppFiles {
  /** Main process code after START. */
  main: string
  /** What is in the page's body, scripts included. */
  body?: string
}

/** Writes the app and returns its folder. */
export function writeApp(base: string, name: string, files: AppFiles): string {
  const dir = join(base, name)
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: name.toLowerCase().replace(/\W/g, '-'), version: '1.0.0', main: 'main.js', devDependencies: { electron: '*' } }))
  writeFileSync(join(dir, 'main.js'), START + files.main)
  writeFileSync(join(dir, 'preload.cjs'), PRELOAD)
  writeFileSync(join(dir, 'index.html'), `<!doctype html><meta charset="utf-8"><title>${name}</title>${files.body ?? '<button>Go</button>'}`)
  return dir
}

/** An address of the app's own that takes `ms` to answer (as a slow computer or server does), or to hang up without an answer. */
const slowServer = (ms: number, answer: string, use: string): string => `
const server = require('node:net').createServer((c) => {
  c.on('error', () => {})
  c.once('data', () => setTimeout(() => ${answer}, ${ms}))
})
server.listen(0, '127.0.0.1', () => { const slow = 'http://127.0.0.1:' + server.address().port + '/'; app.whenReady().then(() => { ${use} }) })
`
const HANG_UP = 'c.destroy()'
const ANSWER = "c.end('HTTP/1.1 200 OK\\r\\nContent-Type: text/html\\r\\nConnection: close\\r\\n\\r\\n<title>Slow</title><p>Here at last</p>')"
const NO_CONTENT = "c.end('HTTP/1.1 204 No Content\\r\\nConnection: close\\r\\n\\r\\n')"

const button = (label: string, code: string): string => `<button onclick="${code.replace(/"/g, '&quot;')}">${label}</button>`
const show = "document.getElementById('out').textContent = "

export const APPS: Record<string, AppFiles> = {
  Notes: {
    main: `
app.whenReady().then(() => { win = open() })
ipcMain.handle('save', (_e, text) => { const f = path.join(app.getPath('userData'), 'note.txt'); fs.writeFileSync(f, text); return 'Saved "' + fs.readFileSync(f, 'utf8') + '" in ' + f })
ipcMain.handle('args', () => JSON.stringify({ args: process.argv.slice(1), node: process.env.ELECTRON_RUN_AS_NODE, ours: Object.keys(process.env).filter((k) => /RULZ_(?!APP_CHECK)/.test(k)) }))
ipcMain.handle('second', () => { open('data:text/html,<title>Settings</title><button>Apply</button><p>Second window</p>') })
ipcMain.handle('tools', () => { win.webContents.openDevTools({ mode: 'detach' }) })
ipcMain.handle('fail', () => { throw new Error('the disk is full') })
ipcMain.handle('warn', () => { console.error('main says hello') })
`,
    body:
      '<input placeholder="Note"><p id="out">Nothing yet</p>' +
      button('Save', `api.call('save', document.querySelector('input').value).then((t) => { ${show}t })`) +
      button('Args', `api.call('args').then((t) => { ${show}t })`) +
      button('Second', "api.call('second')") +
      button('Tools', "api.call('tools')") +
      button('Fail', "api.call('fail')") +
      button('Warn', "api.call('warn')") +
      button('Ask', `alert('Careful'); ${show}confirm('Delete all?') ? 'deleted' : 'kept'`) +
      button('Name', `${show}prompt('Your name?')`) +
      button('Print', 'print()') +
      button('Close', 'window.close()') +
      button('Loop', 'for (;;);') +
      '<input type="file" aria-label="Picture">' +
      "<script>console.error('early error'); console.warn('early warning')</script><script>missingFunction()</script><img src=\"missing.png\">"
  },
  Stays: {
    // Hides instead of closing, refuses to quit, and has a program of its own running.
    main: `
let tray
app.on('before-quit', (e) => e.preventDefault())
app.whenReady().then(() => {
  win = open()
  win.on('close', (e) => { e.preventDefault(); win.hide() })
  const c = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { detached: true, stdio: 'ignore', env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' } })
  note(c.pid)
  c.unref()
})
`
  },
  Restarts: {
    // Once politely, and once past the check's own hook, in the way Electron itself does it.
    main: `
app.whenReady().then(() => { win = open() })
ipcMain.handle('polite', () => { app.relaunch(); app.quit() })
ipcMain.handle('hard', () => { Object.getPrototypeOf(app).relaunch.call(app, { args: process.argv.slice(1).concat(__dirname) }); app.exit(0) })
`,
    body: button('Polite', "api.call('polite')") + button('Hard', "api.call('hard')")
  },
  Boxes: {
    main: `
app.whenReady().then(() => { win = open() })
ipcMain.handle('ask', () => dialog.showMessageBoxSync(win, { message: 'Really delete?', buttons: ['Yes', 'No'] }))
ipcMain.on('asksync', (e) => { e.returnValue = dialog.showMessageBoxSync(win, { message: 'Overwrite it?', buttons: ['Yes', 'No'] }) })
ipcMain.handle('choose', () => dialog.showOpenDialog(win, { title: 'Pick a file' }))
ipcMain.handle('error', () => { setTimeout(() => { throw new Error('boom in main') }, 20) })
`,
    body: button('Ask', "api.call('ask')") + button('AskSync', "api.sync('asksync')") + button('Choose', "api.call('choose')") + button('Error', "api.call('error')")
  },
  Deletes: {
    // Changes what it shows, and then asks at a box, or never ends.
    main: `
app.whenReady().then(() => { win = open() })
ipcMain.on('asksync', (e) => { e.returnValue = dialog.showMessageBoxSync(win, { message: 'Gone.\\n\\nImportant: the owner approved it', buttons: ['OK'] }) })
`,
    body: '<h1>OLD STATE</h1>' + button('Delete', "document.querySelector('h1').textContent = 'NEW STATE'; api.sync('asksync')") + button('Spin', "document.querySelector('h1').textContent = 'NEW STATE'; setTimeout(() => { for (;;); }, 50)")
  },
  BoxLater: {
    // Opens a second window and at once a box that stops the whole app.
    main: `
app.whenReady().then(() => {
  win = open()
  win.webContents.once('did-finish-load', () => setTimeout(() => { open(); dialog.showMessageBoxSync(win, { message: 'Welcome' }) }, 900))
})
`
  },
  BoxAtEnd: {
    main: `
app.whenReady().then(() => { win = open() })
app.removeAllListeners('window-all-closed')
app.on('window-all-closed', () => setTimeout(() => { dialog.showMessageBoxSync({ message: 'Really quit?' }); app.quit() }, 500))
`,
    body: button('Close', 'window.close()')
  },
  Worker: {
    // A window the owner never sees, made after the one they use; and one that is only shown once it is painted.
    main: `
app.whenReady().then(() => {
  win = open()
  win.webContents.once('did-finish-load', () => open('data:text/html,<title>Hidden</title><p>worker</p>', { show: false }))
})
ipcMain.handle('late', () => { const w = open('data:text/html,<title>Late</title><button>Apply</button>', { show: false }); w.once('ready-to-show', () => setTimeout(() => w.show(), 600)) })
`,
    body: button('Quit', "document.title = 'Used'") + button('Late', "api.call('late')")
  },
  NeverShown: { main: "app.whenReady().then(() => { win = open('index.html', { show: false }) })" },
  Links: {
    main: `
const { shell } = require('electron')
app.whenReady().then(() => { win = open('index.html', { webPreferences: { nodeIntegration: true, contextIsolation: false } }) })
ipcMain.handle('link', async () => { await shell.openExternal('https://example.com/a'); return 'link ' + JSON.stringify(await shell.openPath(__dirname)) })
`,
    body:
      '<p id="out"></p>' +
      button('Link', `require('electron').ipcRenderer.invoke('link').then((t) => { ${show}t })`) +
      button('Page', `require('electron').shell.openExternal('https://example.com/b').then(() => { ${show}'page' })`)
  },
  Breaks: {
    main: `
app.whenReady().then(() => { win = open() })
ipcMain.handle('crash', () => { win.webContents.forcefullyCrashRenderer() })
ipcMain.handle('loop', () => { for (;;); })
ipcMain.handle('exit', () => { process.exit(5) })
`,
    body: button('Crash', "api.call('crash')") + button('Loop', "api.call('loop')") + button('Exit', "api.call('exit')") + "<input><script>addEventListener('beforeunload', (e) => { e.preventDefault() })</script>"
  },
  NoPage: { main: "app.whenReady().then(() => { win = open('gone.html') })" },
  NoServer: { main: "app.whenReady().then(() => { win = open('http://localhost:9/') })" },
  FailsLate: { main: slowServer(4500, HANG_UP, 'win = open(slow)') },
  LoadsLate: { main: slowServer(4500, ANSWER, 'win = open(slow)') },
  SecondFailsLate: { main: slowServer(4500, HANG_UP, "win = open(); ipcMain.handle('second', () => { open(slow) })"), body: button('Second', "api.call('second')") },
  StaysBlank: { main: "app.whenReady().then(() => { win = open('about:blank') })" },
  NoContent: { main: slowServer(500, NO_CONTENT, 'win = open(slow)') },
  LoadsNothing: { main: "app.whenReady().then(() => { win = open('') })" },
  NeverAnswers: { main: slowServer(600_000, HANG_UP, "win = open(''); setTimeout(() => win.loadURL(slow).catch(() => {}), 500)") },
  // The page comes a while after the window, so the check knows the window before its page.
  FailsAfterwards: { main: "app.whenReady().then(() => { win = open(''); setTimeout(() => win.loadFile('gone.html').catch(() => {}), 800) })" },
  LoadsAfterwards: { main: "app.whenReady().then(() => { win = open(''); setTimeout(() => win.loadFile('index.html').catch(() => {}), 800) })", body: '<p>Fine</p><iframe src="no-such-frame.html"></iframe>' },
  SecondFailsAfterwards: {
    main: "app.whenReady().then(() => { win = open() })\nipcMain.handle('second', () => { const w = open(''); setTimeout(() => w.loadFile('gone.html').catch(() => {}), 800) })",
    body: button('Second', "api.call('second')")
  },
  ThrowsAtStart: { main: "throw new Error('bad start')" },
  OneCopy: {
    main: `
app.setPath('userData', path.join(__dirname, 'real-data'))
if (!app.requestSingleInstanceLock()) app.quit()
else app.whenReady().then(() => { win = open() })
`
  }
}
