// Takes every picture of the RulZ Model Merger (13 for its README and wiki, three of them also for the launcher's gallery).
//
//   node capture_model_merger.mjs <workDir> <outDir> [--port 9341] [--only 01,04]
//
// Build the app first (npm ci, npx electron-vite build). The script makes its demo data with make_demo_merger.py in
// <workDir>/demo, opens the app on a desktop of its own (hidden_desktop.py), presses its buttons over the DevTools port
// and writes the pictures below <outDir> under their paths in the repository.
// No ComfyUI, no engine and no model runs. A file made here and loaded before the app's own code (preload.cjs) answers
// nvidia-smi with two made-up cards, gives the app folders in <workDir> instead of the user's, refuses every connection
// except to the stand-in ComfyUI on port 8389, and answers some of the page's questions from stubs.json.
import { execFileSync, spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { hostname, userInfo } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const args = process.argv.slice(2)
const flag = (name, fallback) => {
  const i = args.indexOf(`--${name}`)
  return i < 0 ? fallback : args.splice(i, 2)[1]
}
const port = Number(flag('port', 9341))
const only = flag('only', '').split(',').filter(Boolean)
if (args.length !== 2) throw new Error('usage: capture_model_merger.mjs <workDir> <outDir> [--port n] [--only 01,04]')
const here = dirname(fileURLToPath(import.meta.url))
const repo = resolve(here, '../..')
const app = join(repo, 'apps', 'rulz-model-merger')
const work = resolve(args[0])
const out = resolve(args[1])
const demo = join(work, 'demo')
const profile = join(demo, 'RulZ Model Merger')
const COMFY = 8389 // the port make_demo_merger.py writes in the settings; the pictures show the app's usual 8288
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const python = (...a) => execFileSync('python', ['-B', ...a], { encoding: 'utf8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } })

const electron = [join(app, 'node_modules/electron/dist/electron.exe'), join(repo, 'node_modules/electron/dist/electron.exe')].find(existsSync)
if (!electron) throw new Error('no electron.exe: run node node_modules/electron/install.js')
if (!existsSync(join(app, 'out/main/index.js'))) throw new Error('build the app first: npx electron-vite build')
for (const p of [port, COMFY]) {
  await new Promise((ok, no) => {
    const s = createServer()
    s.once('error', () => no(new Error(`port ${p} is already in use`)))
    s.listen(p, '127.0.0.1', () => s.close(ok))
  })
}
// demo_guard: makes the work folder, and stops when it holds files that no capture script made
python('-c', 'import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from demo_guard import own_folder; own_folder(Path(sys.argv[2]))', here, work)

// ---------------------------------------------------------------------------------------------- what is loaded into the app
const preload = `const DEMO = ${JSON.stringify(demo)}, REAL = ${JSON.stringify(realpathSync.native(work))}, COMFY = ${COMFY}
` + String.raw`const cp = require('node:child_process'), fs = require('node:fs'), net = require('node:net'), os = require('node:os'), path = require('node:path')
const { app, dialog, ipcMain, shell } = require('electron')
const note = (what) => fs.appendFileSync(path.join(DEMO, 'refused.txt'), what + '\n')

// Folders of the demo instead of the user's.
os.homedir = () => path.join(DEMO, 'home')
app.setPath('home', path.join(DEMO, 'home'))
app.setPath('appData', path.join(DEMO, 'appdata'))

// Programs: nvidia-smi is answered here, PowerShell looks up the stand-in's process, the demo's Python runs it. No others.
const CARDS = [['NVIDIA GeForce RTX 5090', '00000000:01:00.0', 1024, 32768, 3, 41, '12.0'], ['NVIDIA GeForce RTX 5060 Ti', '00000000:05:00.0', 410, 16384, 0, 35, '12.0']]
const smi = (query) => CARDS.map((c, i) => query.includes('compute_cap') ? [i, c[6]] : query.includes('uuid') ? [i, 'GPU-demo-' + i] : [i, ...c.slice(0, 6)]).map((r) => r.join(', ')).join('\n') + '\n'
const venv = path.join(DEMO, 'ComfyUI', 'venv', 'Scripts', 'python.exe').toLowerCase()
const allowed = (file) => path.normalize(file).toLowerCase() === venv || file === 'powershell.exe'
for (const name of ['execFile', 'spawn']) {
  const real = cp[name]
  cp[name] = (file, args, ...rest) => {
    const done = rest.at(-1)
    if (path.basename(file).startsWith('nvidia-smi') && typeof done === 'function') return void setImmediate(done, null, smi(args.join(' ')), '')
    if (allowed(file)) return real(file, args, ...rest)
    note('program ' + file)
    return real('refused-by-the-screenshot-script', args, ...rest)
  }
}

// Connections: only the stand-in ComfyUI (fetch and WebSocket both come through here).
const connect = net.Socket.prototype.connect
net.Socket.prototype.connect = function (...a) {
  const o = Array.isArray(a[0]) ? a[0][0] : a[0]
  if (o && typeof o === 'object' && !o.path && Number(o.port) === COMFY && ['127.0.0.1', 'localhost'].includes(o.host)) return connect.apply(this, a)
  if (o?.host !== '127.0.0.1') note('connection ' + JSON.stringify(o?.host ?? o?.path ?? o))
  process.nextTick(() => this.destroy(Object.assign(new Error('refused by the screenshot script'), { code: 'ECONNREFUSED' })))
  return this
}
shell.openExternal = async (url) => note('link ' + url)
dialog.showOpenDialog = async () => ({ canceled: true, filePaths: [] })
dialog.showSaveDialog = async () => ({ canceled: true })
dialog.showMessageBox = async (...a) => (note('message ' + a.at(-1).message), { response: 0, checkboxChecked: false })

// What the page gets: short paths instead of the demo folder's, and port 8288.
const replaceAll = (s, from, to) => s.replace(new RegExp(from.replace(/[.*+?^$()|[\]\\{}]/g, '\\$&'), 'gi'), () => to)
const each = (v, text, number) => typeof v === 'string' ? text(v) : typeof v === 'number' ? number(v)
  : Array.isArray(v) ? v.map((x) => each(x, text, number))
  : v && typeof v === 'object' && [Object.prototype, null].includes(Object.getPrototypeOf(v)) ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, each(x, text, number)])) : v
const drive = DEMO.slice(0, 2)
const outbound = (v) => each(v, (s) => s.startsWith('data:') ? s : replaceAll(replaceAll(replaceAll(s, path.join(REAL, 'demo'), drive), DEMO, drive), String(COMFY), '8288'), (n) => n === COMFY ? 8288 : n)
const inbound = (v) => each(v, (s) => (s.startsWith(drive + '\\') && !s.toLowerCase().startsWith(DEMO.toLowerCase()) ? DEMO + s.slice(2) : s).replace(':8288', ':' + COMFY), (n) => n === 8288 ? COMFY : n)
const stubs = () => JSON.parse(fs.readFileSync(path.join(DEMO, 'stubs.json'), 'utf8'))
const handle = ipcMain.handle.bind(ipcMain)
ipcMain.handle = (channel, fn) => handle(channel, async (event, ...args) => {
  const s = stubs()
  return outbound(channel in s ? s[channel] : await fn(event, ...inbound(args)))
})
app.on('web-contents-created', (_e, wc) => {
  const send = wc.send.bind(wc)
  wc.send = (channel, ...args) => send(channel, ...outbound(args))
})
`

// ---------------------------------------------------------------------------------------------- the page
async function connect() {
  let target
  for (let i = 0; i < 60 && !target; i++) {
    try {
      target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === 'page' && t.url.includes('index.html'))
    } catch {}
    if (!target) await sleep(500)
  }
  if (!target) throw new Error(`the app did not open (port ${port}); see ${join(work, 'app.log')}`)
  const ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no })
  let id = 0
  const pending = new Map()
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data)
    const p = pending.get(msg.id)
    if (!p) return
    pending.delete(msg.id)
    msg.error ? p.no(new Error(JSON.stringify(msg.error))) : p.ok(msg.result)
  }
  const send = (method, params = {}) => new Promise((ok, no) => {
    pending.set(++id, { ok, no })
    ws.send(JSON.stringify({ id, method, params }))
  })
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text)
    return r.result.value
  }
  return { send, evaluate, close: () => ws.close() }
}

let page
const js = JSON.stringify
const text = () => page.evaluate('document.body.innerText')
async function until(expression, what, seconds = 20) {
  for (let i = 0; i < seconds * 5; i++) {
    if (await page.evaluate(`Boolean(${expression})`).catch(() => false)) return
    await sleep(200)
  }
  throw new Error(`waited ${seconds} s for ${what}; the page shows: ${(await text()).slice(0, 1500)}`)
}
const says = (words, seconds) => until(`document.body.innerText.includes(${js(words)})`, `"${words}"`, seconds)
async function press(selector, words = '') {
  const find = `[...document.querySelectorAll(${js(selector)})].find((e) => (e.getAttribute('aria-label') ?? e.textContent).trim().startsWith(${js(words)}) && !e.disabled)`
  await until(find, `a ${selector} "${words}"`)
  await page.evaluate(`${find}.click()`)
  await sleep(400)
}
/** Chooses an option of a list, and types a number, the way React notices it. */
const enter = (kind, label, value) => page.evaluate(`(() => { const e = document.querySelector('${kind}[aria-label="${label}"]:not([type=range])')
  if (!e) throw new Error('no ${kind} ${label}')
  e.focus(); Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), 'value').set.call(e, ${js(value)})
  e.dispatchEvent(new Event(${js(kind === 'select' ? 'change' : 'input')}, { bubbles: true })); if (${kind !== 'select'}) e.blur() })()`)
const choose = async (label, value) => { await until(`document.querySelector('select[aria-label="${label}"] option[value="${value}"]')`, `${label} ${value}`); await enter('select', label, value); await sleep(800) }
const type = (label, value) => enter('input', label, value)
const go = (name) => press('nav[aria-label="Pages"] button', name)
/** Answers of the main process that are replaced. They count from the next question on, so load() opens the page anew. */
const stub = (values) => writeFileSync(join(demo, 'stubs.json'), JSON.stringify(values, null, 2))
async function load() {
  await page.send('Page.reload')
  await sleep(1200)
  await until(`document.querySelector('nav[aria-label="Pages"]')`, 'the side bar')
  await sleep(800)
}
const theme = async (name) => {
  await page.evaluate(`window.rulz.invoke('settings:set', { theme: ${js(name)} }).then(() => 1)`)
  await load()
  const light = await page.evaluate(`getComputedStyle(document.body).backgroundColor.match(/\\d+/g).slice(0, 3).every((n) => n > 128)`)
  if (light !== (name === 'light')) throw new Error(`the page is not ${name}`)
}

const secrets = [`\\${userInfo().username}\\`, `/${userInfo().username}/`, hostname(), realpathSync.native(work), work, String(COMFY)].map((s) => s.toLowerCase())
/** Saves the page. `tall`: the window is made as high as the page is long. `scroll`: a heading to scroll to first. */
async function shot(name, { tall = false, scroll = '', busy = false, also = [], height = 880 } = {}) {
  if (only.length && !only.some((o) => name.startsWith(o))) return
  const size = (h) => page.send('Emulation.setDeviceMetricsOverride', { width: 1360, height: h, deviceScaleFactor: 1, mobile: false })
  await size(height)
  await page.evaluate(`document.querySelector('main').scrollTop = 0; document.activeElement?.blur(); 1`)
  await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 700, y: 20 })
  await sleep(600)
  if (tall) {
    for (let i = 0; i < 3; i++) { // some cards grow with the window
      const need = await page.evaluate(`(() => { const m = document.querySelector('main'); return Math.ceil(m.getBoundingClientRect().top + m.firstElementChild.getBoundingClientRect().height + 1) })()`)
      await size(Math.max(height, need))
      await sleep(500)
    }
  }
  if (scroll) {
    await page.evaluate(`(() => { const m = document.querySelector('main'), h = [...m.querySelectorAll('h2, h3')].find((e) => e.textContent.trim() === ${js(scroll)})
      m.scrollTop += h.getBoundingClientRect().top - m.getBoundingClientRect().top - 16 })()`)
    await sleep(300)
  }
  await until(`[...document.images].every((i) => i.complete && i.naturalWidth)`, 'the pictures on the page')
  await until(`!document.querySelector('[data-sonner-toast]')`, 'the notices to go', 30)
  if (!busy) await until(`!document.querySelector('main .animate-spin') && !/Loading image/.test(document.body.innerText)`, 'the page to finish loading')
  const seen = (await page.evaluate(`document.body.innerText + [...document.querySelectorAll('input, select, textarea')].map((e) => e.value).join(' ')`)).toLowerCase()
  for (const s of secrets) if (seen.includes(s)) throw new Error(`${name}: the page shows ${s}`)
  const { data } = await page.send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false })
  for (const path of [`apps/rulz-model-merger/docs/screenshots/${name}.png`, ...also]) {
    const file = join(out, path)
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, Buffer.from(data, 'base64'))
    python('-c', 'import sys; from PIL import Image; Image.open(sys.argv[1]).convert("RGB").save(sys.argv[1], optimize=True)', file)
    console.log('saved', path)
  }
}

// ---------------------------------------------------------------------------------------------- the run
console.log(python(join(here, 'make_demo_merger.py'), demo).trim())
const forms = JSON.parse(readFileSync(join(demo, 'forms.json'), 'utf8'))
stub({})
writeFileSync(join(work, 'preload.cjs'), preload)
rmSync(join(work, 'app.log'), { force: true })

const env = { ...process.env, CUDA_VISIBLE_DEVICES: '-1', USERPROFILE: join(demo, 'home'), APPDATA: join(demo, 'appdata'), LOCALAPPDATA: join(demo, 'localappdata'),
  RULZ_EVENTS_DIR: join(demo, 'appdata', 'events'), RULZ_VAST_MACHINES_FILE: join(demo, 'appdata', 'machines.json') }
for (const key of ['VAST_API_KEY', 'HF_TOKEN', 'CIVITAI_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'ELECTRON_RUN_AS_NODE']) delete env[key]
const host = spawn('python', ['-B', join(here, 'hidden_desktop.py'), '--desktop', 'rulz-ten-merger', '--log', join(work, 'app.log'), '--detach', '--',
  electron, '-r', join(here, 'demo_machine_preload.cjs'), '-r', join(work, 'preload.cjs'), app, `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`,
  '--disable-gpu', '--force-device-scale-factor=1', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'],
{ env, stdio: ['ignore', 'pipe', 'inherit'] })
let pid = 0
host.stdout.on('data', (d) => { pid ||= Number(String(d).match(/\d+/)?.[0] ?? 0) })
const ended = new Promise((r) => host.once('exit', r))

/** Fills a page with one of the prepared recipes, the way a user does: Reopen on the History page. */
async function reopen(entry, extra = {}) {
  stub({ ...extra, 'history:list': [entry] })
  await load()
  await go('History')
  await press('button', 'Reopen')
  await sleep(1500)
}

try {
  page = await connect()
  await page.send('Page.enable')
  await page.send('Emulation.setFocusEmulationEnabled', { enabled: true })
  await until(`document.querySelector('nav[aria-label="Pages"]')`, 'the side bar')
  const version = JSON.parse(readFileSync(join(app, 'package.json'), 'utf8')).version
  if ((await page.evaluate(`window.rulz.invoke('app:version')`)) !== version) throw new Error(`the app does not say ${version}`)
  const gallery = (name) => [`catalog/model-merger/screenshots/${name}.png`]

  await theme('dark')
  await says('RTX 5090')
  await shot('01-server-dark', { also: gallery('01-server-dark') })
  await theme('light')
  await says('RTX 5090')
  await shot('02-server-light', { also: gallery('02-server-light') })
  await theme('dark')
  await press('main button', 'Check')
  await says('No problems found')
  await shot('03-checks', { scroll: 'Device', also: gallery('03-checks') })

  // Quantize: a run in the middle of its work, which is only an answer; the engine is not started.
  const now = Date.now(), GiB = 1024 ** 3
  const quick = forms.quantize.job.recipe
  const kept = [['img_in', 'narrower than 256'], ['txt_in', 'not inside a numbered block'], ['time_text_embed.timestep_embedder.linear_1', 'not inside a numbered block'],
    ['norm_out.linear', 'not inside a numbered block'], ['proj_out', 'narrower than 256']]
  const engine = JSON.parse(readFileSync(join(app, 'engine/MQO_VERSION.json'), 'utf8'))
  // The two notes the engine check always gives without lpips, in the app's own words.
  const logic = readFileSync(join(app, 'src/main/quant/logic.ts'), 'utf8')
  const notes = [/'(The lpips package is not installed\.[^']*)'/, /MEMORY_GUARD_NOTE =\s*"([^"]*)"/].map((r) => logic.match(r)?.[1])
  if (notes.includes(undefined)) throw new Error('the notes of the engine check were not found in logic.ts')
  const ready = { 'quant:lpipsStatus': { installed: false, version: null },
    'quant:probe': { ok: true, engineVersion: engine.version, engineCommit: engine.commit, installed: true, python: '3.12.10', torch: '2.15.0+cu132', cuda: true, comfyKitchen: '0.2.42',
      safetensors: '0.8.0', lpips: null, psutil: '7.1.0', gpus: ['NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 5060 Ti'], freeDiskBytes: 820 * GiB, freeRamBytes: 75 * GiB, problems: [], warnings: notes } }
  await go('Quantize')
  await press('button', 'Dismiss') // a note for people who used a version older than 0.27
  await reopen(forms.quantize, { ...ready,
    'quant:inspect': { name: quick.source, sizeBytes: 13.3 * GiB, quantizableLayers: 360, keptLayers: kept.map(([name, reason]) => ({ name, reason })), unfitLayers: {},
      inspect: { layers: [], total_params: 7.1e9, total_bytes: 13.3 * GiB, tensor_count: 1095, orig_dtype: 'bf16', arch: 'qwen_image', non_quantizable_bytes: 0.2 * GiB, already_quantized: false, notes: [] },
      estimates: { int8_convrot: 6.8 * GiB, w6a8: 5.3 * GiB, nvfp4: 3.9 * GiB }, problems: [], warnings: [] },
    'quant:jobs': [{ ...forms.quantize.job, id: 'q-demo-run', status: 'running', stage: 'build', createdAt: now - 96_000, finishedAt: null, progress: { done: 160, total: 360 } }, ...forms.session.quantize],
    'quant:log': Array.from({ length: 8 }, (_, i) => `[mqo] quantized ${20 * (i + 1)}/360 layers\n`).join('')
  })
  await says('160 of 360')
  await shot('07-quantize-dark', { tall: true, busy: true })

  stub(ready)
  await load()
  await go('Quantize')
  await press('[role=radio]', 'Mixes')
  await choose('Report', 'r-demo-klein')
  await says('Layers by block')
  await type('Error budget', '0.2')
  await until(`[...document.querySelectorAll('[role=gridcell]')].some((e) => e.textContent.trim() === '6')`, 'a layer in w6a8')
  await sleep(1000)
  await shot('08-quantize-mixes-dark', { tall: true })

  await go('Results')
  await press('[role=radio]', 'Verifications')
  await says('Mean SSIM')
  await sleep(2000)
  await shot('14-verify-results-dark', { tall: true })

  // From here on with the app's own server: the stand-in ComfyUI, started with Start server.
  await go('Server')
  await press('main button', 'Start server')
  await until(`document.querySelector('[aria-label^="Connection: Connected"]')`, 'the connection', 60)
  const trainer = { 'likeness:status': { scorer: { state: 'ready', trainerVersion: '5.37.4', secondFace: true, missingMB: 0 }, photos: [] } }
  stub(trainer)
  await load()
  await go('History')
  await says('harbor-light_v2_bf16')
  await shot('12-history-dark', { tall: true })
  for (const name of ['10-results-dark', '13-results-light']) {
    await theme(name.endsWith('light') ? 'light' : 'dark')
    await go('Results')
    await choose('Grid to show', 'g-demo-prompts')
    await says('mist over the water')
    await sleep(2500)
    await press('button', 'Pick Ratio 0.4')
    await press('button', 'Pick Ratio 0.8')
    await press('[role=radio]', 'Side by side')
    await shot(name, { tall: true })
  }
  await theme('dark')

  await reopen(forms.merge, { 'merge:jobs': forms.session.merge })
  await says('Connected')
  await shot('04-merge-dark', { tall: true })
  await reopen(forms.bake, { 'merge:jobs': forms.session.merge })
  await shot('05-bake-dark', { tall: true })
  await reopen(forms.loraMerge, { 'loraMerge:jobs': forms.session.loraMerge })
  await shot('06-lora-merge-dark', { tall: true })
  const grids = await page.evaluate(`window.rulz.invoke('grid:list')`)
  await reopen({ kind: 'grid', job: grids.find((g) => g.id === 'g-demo-seeds') })
  await sleep(3000)
  await shot('09-sweep-seeds-dark', { tall: true })
} finally {
  try {
    const v = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()
    const ws = new WebSocket(v.webSocketDebuggerUrl)
    await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no })
    ws.send(JSON.stringify({ id: 1, method: 'Browser.close' }))
  } catch {}
  await Promise.race([ended, sleep(30000)])
  if (host.exitCode === null && pid) spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'])
  if (existsSync(join(demo, 'refused.txt'))) console.log('refused by the preload:', [...new Set(readFileSync(join(demo, 'refused.txt'), 'utf8').trim().split('\n'))].join('; '))
}
