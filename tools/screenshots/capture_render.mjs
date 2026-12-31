// RulZ Render's three gallery pictures, with a drawn library and made-up servers. Run from the suite's root after
// `npx electron-vite build` in apps/rulz-studio (Node 22+, Python with Pillow and numpy):
//   node tools/screenshots/capture_render.mjs <work folder> <out folder> [electron.exe]
// The window is render-main.cjs, not the app's main process: the page runs on its own stand-in for `window.studio`, which
// this script fills with the pictures of render_demo_pictures.py. No ComfyUI is asked anything. PYTHON names another python.
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const PORT = 9352
const WIDTH = 1344
const HEIGHT = 841

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..', '..')
const [workArg, outArg, electronArg] = process.argv.slice(2)
if (!workArg || !outArg) {
  console.error('use: node capture_render.mjs <work folder> <out folder> [electron.exe]')
  process.exit(2)
}
const work = resolve(workArg)
const out = resolve(outArg)
const electron = resolve(electronArg ?? join(root, 'node_modules', 'electron', 'dist', 'electron.exe'))
const page = join(root, 'apps', 'rulz-studio', 'out', 'renderer', 'index.html')
const python = process.env.PYTHON ?? 'python'
const env = { ...process.env, CUDA_VISIBLE_DEVICES: '-1' }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function py(args) {
  const r = spawnSync(python, ['-B', ...args], { env, encoding: 'utf8', timeout: 110_000 })
  if (r.status !== 0) throw new Error(`python failed: ${r.stderr || r.stdout || r.error}`)
}

if (!existsSync(page)) throw new Error(`no built page at ${page}: run "npx electron-vite build" in apps/rulz-studio`)
if (!existsSync(electron)) throw new Error(`no electron at ${electron}`)

// demo_guard: only a folder of our own is cleared, and no other program answers on the port
py(['-c', 'import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from demo_guard import own_folder, free_port; own_folder(Path(sys.argv[2])); free_port(int(sys.argv[3]))', here, work, String(PORT)])
for (const d of ['pictures', 'profile', 'home']) rmSync(join(work, d), { recursive: true, force: true })
for (const d of ['home/AppData/Roaming', 'home/AppData/Local']) mkdirSync(join(work, d), { recursive: true })
mkdirSync(out, { recursive: true })
py([join(here, 'render_demo_pictures.py'), join(work, 'pictures')])
const pictures = JSON.parse(readFileSync(join(work, 'pictures', 'pictures.json'), 'utf8'))
  .map((p, i) => ({ ...p, url: 'data:image/jpeg;base64,' + readFileSync(join(work, 'pictures', `${i + 1}.jpg`)).toString('base64') }))

const CREATE_PROMPT = "Editorial photograph of a ceramic studio at golden hour: a potter's wheel with a half-thrown clay vase, shelves of glazed bowls in teal and rust, dust floating in warm sunlight from a tall window, shallow depth of field, natural film colors."

// Runs in the page before its own scripts: it fills the stand-in when the app puts it on `window`.
const inject = `(() => {
  const pictures = ${JSON.stringify(pictures)}
  const prompt = ${JSON.stringify(CREATE_PROMPT)}
  let studio
  Object.defineProperty(window, 'studio', {
    configurable: true,
    get: () => studio,
    set: (api) => {
      const state = api.fake.state
      const krea = state.recipes.find((r) => r.id === 'krea2-turbo-t2i')
      const ideogram = {
        ...structuredClone(krea), id: 'ideogram-4.6-t2i', family: 'ideogram-4.6', label: 'Ideogram 4.6',
        variants: [{ id: 'default', label: 'default', defaults: {}, hide: ['negative'],
          models: { diffusion: 'ideogram/example-ideogram-4.6.safetensors', textEncoder: 'example-ideogram-te.safetensors', vae: 'example-ideogram-vae.safetensors' } }]
      }
      state.recipes.push(ideogram)
      // two made-up cards with nothing to do
      const cards = ['RTX 4080', 'RTX 3090']
      state.servers.forEach((s, i) => { s.name = 'GPU ' + (i + 1) + ' (:' + (8188 + i) + ')' })
      state.statuses.forEach((s, i) => Object.assign(s, { gpuName: cards[i], queueRunning: 0, queuePending: 0, studioRunning: 0, studioPending: 0, otherJobs: 0 }))
      state.jobs = []
      const template = state.items.find((i) => i.kind === 'image')
      const newest = Date.UTC(2026, 11, 10, 12, 0, 0)
      state.items = pictures.map((p, i) => {
        const recipe = i === 0 ? ideogram : krea
        const at = newest - i * 3600000
        const id = '20261210-1200' + String(10 - i).padStart(2, '0') + '-demo-1'
        return {
          ...structuredClone(template), id, jobId: id.slice(0, -2), batchId: 'batch-demo-' + (i + 1), promptId: 'prompt-' + (i + 1),
          file: 'R:\\\\RulZ Render\\\\' + id + '.png', sidecar: 'R:\\\\RulZ Render\\\\' + id + '.json',
          width: p.width, height: p.height, createdAt: at, family: recipe.family, recipeLabel: recipe.label,
          settings: { recipeId: recipe.id, recipeVersion: 1, variantId: recipe.variants[0].id,
            values: { prompt: p.prompt, seed: 418200 + i, width: p.width, height: p.height, steps: i === 0 ? 12 : 8 },
            models: { ...recipe.variants[0].models }, loras: [] },
          sentPrompt: p.prompt, rating: 0, tags: [],
          server: { id: state.servers[0].id, name: state.servers[0].name, url: state.servers[0].url, gpuName: cards[0] },
          timings: { queuedAt: at, startedAt: at + 1500, finishedAt: at + 25000, execS: 23.5 }
        }
      })
      state.settings.libraryDir = 'R:\\\\RulZ Render'
      state.settings.last = { recipeId: krea.id, count: 1, seedMode: 'random', gpu: 'both',
        settings: { recipeId: krea.id, recipeVersion: 1, variantId: krea.variants[0].id, values: { prompt, seed: 1, width: 1024, height: 1024 }, models: { ...krea.variants[0].models }, loras: [] } }
      state.targets.imageGrid = 'C:\\\\Example\\\\ImageGrid.exe'
      const byId = new Map(state.items.map((item, i) => [item.id, pictures[i].url]))
      api.library.mediaUrl = (id) => byId.get(id)
      studio = api
    }
  })
})()`

const click = (label) => `(() => { const b = document.querySelector('nav button[aria-label="${label}"]'); if (!b) return false; b.click(); return true })()`
const imagesDone = (n) => `[...document.querySelectorAll('main img, [role="dialog"] img')].filter((i) => i.src.startsWith('data:image/jpeg') && i.complete && i.naturalWidth).length >= ${n}`
const shots = [
  // the order matters: the pictures are taken in one run of the page
  {
    name: '02-create-dark.png',
    // the column scrolled so that the Prompt card is at its top
    js: `(() => { const h = [...document.querySelectorAll('main h2, main h3')].find((e) => e.textContent.trim() === 'Prompt'); if (!h) return false; let s = h.parentElement; while (s && getComputedStyle(s).overflowY !== 'auto') s = s.parentElement; s.scrollTop += h.getBoundingClientRect().top - s.getBoundingClientRect().top - 2; return true })()`,
    ready: `document.body.innerText.includes('Nothing rendering yet') && document.body.innerText.includes('Generate') && [...document.querySelectorAll('textarea')].some((t) => t.value.startsWith('Editorial photograph'))`
  },
  { name: '03-gallery-dark.png', js: click('Gallery'), ready: `document.body.innerText.includes('6 pictures') && ${imagesDone(6)}` },
  {
    name: '01-detail-dark.png',
    js: `(() => { const b = document.querySelector('main button[aria-label^="Picture: A vintage travel poster"]'); if (!b) return false; b.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })); b.click(); return true })()`,
    ready: `!!document.querySelector('[role="dialog"]') && ['Ideogram 4.6 (default)', 'Mark', 'Make a video', 'Send to Image Grid'].every((t) => document.querySelector('[role="dialog"]').innerText.includes(t)) && ${imagesDone(1)}`,
    dialog: true
  }
]

let child
let ws
try {
  child = spawn(python, ['-B', join(here, 'hidden_desktop.py'), '--desktop', process.env.SHOTS_DESKTOP ?? 'rulz-shots-electron', '--log', join(work, 'electron.log'), '--',
    electron, join(here, 'render-main.cjs'), `--user-data-dir=${join(work, 'profile')}`, `--remote-debugging-port=${PORT}`, '--disable-gpu',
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
    throw new Error(`timed out waiting for ${what}; on screen: ${await evaluate('document.body.innerText.slice(0, 900)')}`)
  }

  await send('Page.enable')
  await send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false })
  await send('Page.addScriptToEvaluateOnNewDocument', { source: inject })
  const url = pathToFileURL(page)
  url.search = 'theme=dark'
  await send('Page.navigate', { url: url.href })
  await until(`!!window.studio?.fake && document.body.innerText.includes('2 of 2 servers running')`, 'the page on its stand-in')

  for (const shot of shots) {
    if (shot.js) await until(shot.js, `the step before ${shot.name}`)
    await until(shot.ready, shot.name)
    await sleep(1500)
    // no tooltip or focus ring left from a click
    await evaluate(`document.activeElement?.blur()`)
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: WIDTH - 2, y: HEIGHT - 2 })
    await sleep(500)
    const problem = await evaluate(`[...document.querySelectorAll('[data-sonner-toast], [role=alert]${shot.dialog ? '' : ', [role=dialog]'}')].map((e) => e.innerText.trim()).filter(Boolean).join(' | ')`)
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
