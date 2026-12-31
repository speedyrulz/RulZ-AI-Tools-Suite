// RulZ File Manager's four gallery pictures, with a made-up computer. Run from the suite's root after
// `npx electron-vite build` in apps/rulz-file-manager (Node 22+, Python with Pillow and numpy):
//   node tools/screenshots/capture_file_manager.mjs <work folder> <out folder> [electron.exe]
// The window is file-manager-main.cjs, not the app's main process: the page runs on its own stand-in for `window.files`,
// an in-memory tree (C:\Users\Demo, made-up drives). No real file is listed or touched. PYTHON names another python.
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const PORT = 9351
const WIDTH = 1440
const HEIGHT = 900
const HOME = 'C:\\Users\\Demo'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..', '..')
const [workArg, outArg, electronArg] = process.argv.slice(2)
if (!workArg || !outArg) {
  console.error('use: node capture_file_manager.mjs <work folder> <out folder> [electron.exe]')
  process.exit(2)
}
const work = resolve(workArg)
const out = resolve(outArg)
const electron = resolve(electronArg ?? join(root, 'node_modules', 'electron', 'dist', 'electron.exe'))
const page = join(root, 'apps', 'rulz-file-manager', 'out', 'renderer', 'index.html')
const python = process.env.PYTHON ?? 'python'
const env = { ...process.env, CUDA_VISIBLE_DEVICES: '-1' }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function py(args) {
  const r = spawnSync(python, ['-B', ...args], { env, encoding: 'utf8', timeout: 110_000 })
  if (r.status !== 0) throw new Error(`python failed: ${r.stderr || r.stdout || r.error}`)
}

if (!existsSync(page)) throw new Error(`no built page at ${page}: run "npx electron-vite build" in apps/rulz-file-manager`)
if (!existsSync(electron)) throw new Error(`no electron at ${electron}`)

// demo_guard: only a folder of our own is cleared, and no other program answers on the port
py(['-c', 'import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from demo_guard import own_folder, free_port; own_folder(Path(sys.argv[2])); free_port(int(sys.argv[3]))', here, work, String(PORT)])
for (const d of ['pictures', 'profile', 'home']) rmSync(join(work, d), { recursive: true, force: true })
for (const d of ['home/AppData/Roaming', 'home/AppData/Local']) mkdirSync(join(work, d), { recursive: true })
mkdirSync(out, { recursive: true })

// drawn pictures for the thumbnails of the made-up Pictures folder, in the shapes make_demo_images gives them
py([join(here, 'make_demo_images.py'), join(work, 'pictures'), '--count', '60', '--seed', '11', '--size', '384'])
const pictures = readdirSync(join(work, 'pictures')).filter((n) => n.endsWith('.jpg')).sort()
  .map((n) => 'data:image/jpeg;base64,' + readFileSync(join(work, 'pictures', n)).toString('base64'))

// Runs in the page before its own scripts: it wraps the stand-in when the app puts it on `window`.
const inject = `(() => {
  const pictures = ${JSON.stringify(pictures)}
  let files
  Object.defineProperty(window, 'files', {
    configurable: true,
    get: () => files,
    set: (api) => {
      const { onSearch, thumbnail } = api
      files = {
        ...api,
        // the stand-in always reports one unreadable folder; the made-up home folder has none
        onSearch: (listener) => onSearch((batch) => listener({ ...batch, skippedFolders: 0 })),
        thumbnail: (path, size, modified) => {
          const m = /\\\\Pictures\\\\Photo (\\d{3})\\./.exec(path)
          return m ? Promise.resolve(pictures[(Number(m[1]) - 1) % pictures.length]) : thumbnail(path, size, modified)
        }
      }
    }
  })
})()`

const shots = [
  { name: '01-details.png', theme: 'dark', start: `${HOME}\\Documents`, view: 'details', expect: ['11 items', 'Budget.xlsx'] },
  { name: '02-icons.png', theme: 'dark', start: `${HOME}\\Pictures`, view: 'icons', expect: ['61 items', 'Photo 001.jpg'], images: 20 },
  { name: '03-search.png', theme: 'dark', start: HOME, view: 'details', search: 'notes', expect: ['3 results', 'Shortcut notes.txt'] },
  { name: '04-light.png', theme: 'light', start: `${HOME}\\Documents`, view: 'details', expect: ['11 items', 'Budget.xlsx'] }
]

let child
let ws
try {
  child = spawn(python, ['-B', join(here, 'hidden_desktop.py'), '--desktop', process.env.SHOTS_DESKTOP ?? 'rulz-shots-electron', '--log', join(work, 'electron.log'), '--',
    electron, join(here, 'file-manager-main.cjs'), `--user-data-dir=${join(work, 'profile')}`, `--remote-debugging-port=${PORT}`, '--disable-gpu',
    '--force-device-scale-factor=1', '--lang=en-US', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'],
  { env: { ...env, USERPROFILE: join(work, 'home'), APPDATA: join(work, 'home', 'AppData', 'Roaming'), LOCALAPPDATA: join(work, 'home', 'AppData', 'Local') }, stdio: 'ignore' })

  let target
  for (let i = 0; i < 60 && !target; i++) {
    try {
      target = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === 'page')
    } catch {}
    if (!target) await sleep(500)
  }
  if (!target) throw new Error('the window did not open (see electron.log in the work folder)')

  ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej })
  let id = 0
  const pending = new Map()
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data)
    const p = pending.get(msg.id)
    if (!p) return
    pending.delete(msg.id)
    clearTimeout(p.timer)
    msg.error ? p.reject(new Error(JSON.stringify(msg.error))) : p.resolve(msg.result)
  }
  const send = (method, params = {}) => new Promise((res, reject) => {
    const n = ++id
    const timer = setTimeout(() => reject(new Error(`${method} did not answer`)), 30_000)
    pending.set(n, { resolve: res, reject, timer })
    ws.send(JSON.stringify({ id: n, method, params }))
  })
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text)
    return r.result.value
  }
  const until = async (expression, what) => {
    for (let i = 0; i < 60; i++) {
      if (await evaluate(expression)) return
      await sleep(250)
    }
    throw new Error(`timed out waiting for ${what}; on screen: ${await evaluate('document.body.innerText.slice(0, 600)')}`)
  }

  await send('Page.enable')
  await send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false })
  await send('Page.addScriptToEvaluateOnNewDocument', { source: inject })

  for (const shot of shots) {
    const url = pathToFileURL(page)
    url.search = new URLSearchParams({ theme: shot.theme, start: shot.start, view: shot.view }).toString()
    await send('Page.navigate', { url: 'about:blank' })
    await send('Page.navigate', { url: url.href })
    await until(`window.files?.version === 'fake' && !!document.querySelector('.fm-side') && document.documentElement.dataset.theme === '${shot.theme}'`, 'the page on its stand-in')
    if (shot.search) {
      await sleep(800)
      await evaluate(`document.querySelector('input[aria-label*="Ctrl+F"]').focus()`)
      await send('Input.insertText', { text: shot.search })
    }
    await until(`${JSON.stringify(shot.expect)}.every((t) => document.body.innerText.includes(t))`, shot.expect.join(', '))
    if (shot.images) await until(`[...document.images].filter((i) => i.src.startsWith('data:image/jpeg') && i.complete && i.naturalWidth).length >= ${shot.images}`, 'the thumbnails')
    await sleep(1500)
    const problem = await evaluate(`[...document.querySelectorAll('[role=alert], [role=dialog]')].map((e) => e.innerText.trim()).filter(Boolean).join(' | ')`)
    if (problem) throw new Error(`${shot.name}: a message is showing: ${problem}`)
    const { data } = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false })
    writeFileSync(join(out, shot.name), Buffer.from(data, 'base64'))
    console.log('saved', join(out, shot.name))
  }
  // RGB, optimized, no metadata, as the other pictures
  py(['-c', 'import sys; from pathlib import Path; from PIL import Image\nfor n in sys.argv[2:]:\n    p = Path(sys.argv[1]) / n; Image.open(p).convert("RGB").save(p, optimize=True)', out, ...shots.map((s) => s.name)])
  await send('Browser.close').catch(() => undefined)
} finally {
  ws?.close()
  if (child && child.exitCode === null) {
    for (let i = 0; i < 20 && child.exitCode === null; i++) await sleep(250)
    if (child.exitCode === null) spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'])
  }
}
