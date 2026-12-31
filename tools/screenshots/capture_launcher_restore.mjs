// The launcher's restore list (docs/screenshots/settings-restore.png), with made-up settings of the four demo apps.
//
//   node capture_launcher_restore.mjs <profileDir> <outDir> [--port 9361] [--inspect 9363]
//
// Make it with "--theme dark --version 1.0.0" (below, <profileDir>): without a theme the first-run dialog is in the way,
// without a version the list warns that versions cannot be compared.
// <profileDir> is a make_demo_launcher_profile.mjs profile with rulz-trainer, image-organizer, llm-suite and
// coding-agent installed, and the launcher must be running on it with --remote-debugging-port and --inspect. A launcher
// started with --user-data-dir reads and writes settings only under <profileDir>/demo-settings, never the real ones.
// The script seeds those files, presses Back up settings, changes the files, then opens the backup with Restore. The
// two file dialogs are answered through the main process's inspector, so none is opened.
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

const args = process.argv.slice(2)
const flag = (name, fallback) => {
  const i = args.indexOf(`--${name}`)
  return i < 0 ? fallback : args.splice(i, 2)[1]
}
const port = Number(flag('port', 9361))
const inspect = Number(flag('inspect', 9363))
if (args.length !== 2) throw new Error('usage: capture_launcher_restore.mjs <profileDir> <outDir> [--port n] [--inspect n]')
const profile = resolve(args[0])
const outDir = resolve(args[1])
const demo = join(profile, 'demo-settings')
const backup = join(outDir, 'backup.json')
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

const put = (file, text) => {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, text)
}
const json = (value) => JSON.stringify(value, null, 2) + '\n'

/** The settings of the four apps: as they are saved in the backup, or as they are "now" at restore time. */
function seed(saved) {
  put(join(demo, 'apps', 'rulz-trainer', '.rulz_settings.json'), json({ comfy_subfolders: saved }))
  put(join(demo, 'local', 'RulZ Image Organizer', 'settings.ini'), `[General]\ntheme=${saved ? 'light' : 'dark'}\n`)
  put(join(demo, 'roaming', 'RulZ LLM Suite', 'settings.json'), json({
    theme: saved ? 'light' : 'dark',
    themeChosen: true,
    expandThinking: saved,
    minimizeToTray: saved,
    toolsEnabled: saved,
    apiServer: { autoStart: saved, port: saved ? 1234 : 5000, bind: saved ? 'lan' : 'localhost', apiKey: 'demo-access-key' }
  }))
  put(join(demo, 'roaming', 'RulZ Coding Agent', 'settings.json'), json({
    theme: saved ? 'light' : 'dark',
    serverUrl: saved ? 'http://127.0.0.1:5001/v1' : 'http://127.0.0.1:1234/v1',
    approval: saved ? 'handsoff' : 'careful'
  }))
}

async function connect(debugPort, wanted) {
  let target
  for (let i = 0; i < 60 && !target; i++) {
    try {
      target = (await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json()).find(wanted)
    } catch {}
    if (!target) await sleep(500)
  }
  if (!target) throw new Error(`nothing to attach to on port ${debugPort}`)
  const ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej })
  let id = 0
  const pending = new Map()
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data)
    const p = pending.get(msg.id)
    if (!p) return
    pending.delete(msg.id)
    msg.error ? p.reject(new Error(JSON.stringify(msg.error))) : p.resolve(msg.result)
  }
  const send = (method, params = {}) => new Promise((res, rej) => {
    pending.set(++id, { resolve: res, reject: rej })
    ws.send(JSON.stringify({ id, method, params }))
  })
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, includeCommandLineAPI: true })
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text)
    return r.result.value
  }
  return { send, evaluate, close: () => ws.close() }
}

const page = await connect(port, (t) => t.type === 'page' && t.url.includes('index.html'))
const main = await connect(inspect, () => true)
// Another launcher may listen on these ports: only the one that runs on <profileDir>, on both ports, may be clicked.
const found = await main.evaluate(`(() => { const { app } = require('electron')
  return { userData: app.getPath('userData'), port: Number(app.commandLine.getSwitchValue('remote-debugging-port')) } })()`)
if (resolve(found.userData).toLowerCase() !== profile.toLowerCase() || found.port !== port) {
  throw new Error(`the program on port ${inspect} is not the launcher of ${profile} with port ${port}`)
}
// The page must be a window of that same program: leave a mark in its windows and look for it on the page.
const mark = `shot-${process.pid}-${Date.now()}`
await main.evaluate(`Promise.all(require('electron').BrowserWindow.getAllWindows().map((w) =>
  w.webContents.executeJavaScript("window.rulzShot = '${mark}'; 1"))).then(() => 'ok')`)
if ((await page.evaluate('window.rulzShot')) !== mark) throw new Error(`the page on port ${port} belongs to another program`)
mkdirSync(outDir, { recursive: true })
rmSync(backup, { force: true })
const path = JSON.stringify(backup)
await main.evaluate(`(() => { const d = require('electron').dialog
  d.showSaveDialog = async () => ({ canceled: false, filePath: ${path} })
  d.showOpenDialog = async () => ({ canceled: false, filePaths: [${path}] })
  return 'ok' })()`)

const click = async (find, what) => {
  const ok = await page.evaluate(`(() => { const b = ${find}; if (!b) return false; b.click(); return true })()`)
  if (!ok) throw new Error(`no ${what}`)
}
const button = (text) => `[...document.querySelectorAll('button')].find(b => b.textContent.trim().startsWith(${JSON.stringify(text)}))`

await page.send('Page.enable')
await page.send('Emulation.setDeviceMetricsOverride', { width: 1400, height: 900, deviceScaleFactor: 1, mobile: false })
await click(`document.querySelector('button[title="Maintenance"], button[aria-label="Maintenance"]')`, 'Maintenance button')
await sleep(1500)
seed(true)
await click(button('Back up settings'), 'Back up settings button')
await sleep(3000)
if (!existsSync(backup)) throw new Error('no backup was made')
seed(false)
await click(button('Restore'), 'Restore button')
await sleep(3000)
const list = await page.evaluate(`(() => { const d = document.querySelector('[role=dialog]'); if (!d) return ''
  const name = [...d.querySelectorAll('*')].find(e => e.children.length === 0 && e.textContent.trim() === 'RulZ LLM Suite')
  if (!name) return ''
  let s = name; while (s && !(s.scrollHeight > s.clientHeight + 4 && /auto|scroll/.test(getComputedStyle(s).overflowY))) s = s.parentElement
  if (s) s.scrollTop += name.getBoundingClientRect().top - s.getBoundingClientRect().top - 24
  return d.innerText.split(String.fromCharCode(10)).join(' | ') })()`)
if (!list) throw new Error('the restore list did not open')
console.log(list)
await sleep(800)
await page.evaluate(`document.querySelectorAll('[data-sonner-toast]').forEach(n => n.remove()); document.activeElement?.blur(); 'ok'`)
await sleep(300)
const { data } = await page.send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false })
writeFileSync(join(outDir, 'settings-restore.png'), Buffer.from(data, 'base64'))
console.log('saved', join(outDir, 'settings-restore.png'))
// Closed, not restored.
await click(button('Cancel'), 'Cancel button')
await page.send('Emulation.clearDeviceMetricsOverride')
page.close()
main.close()
