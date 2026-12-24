// The phone's picture of the app (run:screenshot) in a real hidden Electron window: its size and layout, that a page can't
// put a file from outside the project (or a sensitive one inside it) in the picture, and that the agent's check goes first.
// The real handler, gate and window code are bundled on their own and driven from a tiny Electron main script, as in
// page-actions.e2e.ts. Everything a page must not show is red, so one red spot in the picture is a leak.
import { createServer, type Server } from 'node:http'
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { build } from 'esbuild'
import { _electron as electron, type ElectronApplication } from 'playwright-core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { AppShot, AppShotView, RunState } from '../../src/shared/types'
import type { PageAction, PageReport, PageTarget } from '../../src/main/agent/pageCheck'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-app-shot-'))
const project = join(base, 'home', 'Shop App')
let app: ElectronApplication
let server: Server
let origin = ''

/** A picture and what is in it: how many pixels are clearly red, green and blue, and how many different colours there are. */
type Seen = Partial<AppShot> & { error?: string; red: number; green: number; blue: number; colours: number; blocked: string[]; text: string }

const shoot = (run: Partial<RunState>, view: AppShotView = 'computer'): Promise<Seen> =>
  app.evaluate(async (_e, arg) => (globalThis as unknown as { __shoot: (a: unknown) => Promise<unknown> }).__shoot(arg), { root: project, run, view }) as Promise<Seen>
/** The agent's own check of the same page, with a screenshot. */
const check = (page: string, actions: PageAction[] = []): Promise<Seen & { steps?: PageReport['steps'] }> =>
  app.evaluate(async (_e, arg) => (globalThis as unknown as { __check: (a: unknown) => Promise<unknown> }).__check(arg), {
    target: { url: pathToFileURL(join(project, page)).href, allowedPrefix: `${pathToFileURL(project).href}/` } satisfies PageTarget,
    actions
  }) as Promise<Seen & { steps?: PageReport['steps'] }>
const opened = (page: string): Partial<RunState> => ({ running: false, opened: page })

const html = (body: string): string => `<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#fff}img,iframe,object,embed,.cell{display:inline-block;width:80px;height:60px;border:0}</style>${body}`
const whole = (colour: string): string => `<!doctype html><body style="margin:0;background:${colour}"></body>`

beforeAll(async () => {
  mkdirSync(join(project, 'parts'), { recursive: true })
  mkdirSync(join(project, '.aws'))
  mkdirSync(join(base, 'outside'))
  await build({
    stdin: {
      contents: `
        export { appShotHandler } from './src/main/project/appShot'
        export { createPageGate } from './src/main/project/pageGate'
        export { checkPageInWindow } from './src/main/project/pageWindow'
        export { projectFileHandlers } from './src/main/project/projectFiles'`,
      resolveDir: appRoot,
      loader: 'ts'
    },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node22',
    external: ['electron'],
    alias: { '@shared': join(appRoot, 'src/shared') },
    outfile: join(base, 'shot.cjs'),
    logLevel: 'silent'
  })
  writeFileSync(
    join(base, 'driver.cjs'),
    `const { app, nativeImage } = require('electron')
const { appShotHandler, createPageGate, checkPageInWindow, projectFileHandlers } = require('./shot.cjs')
app.on('window-all-closed', () => {})
let last = null
const gate = createPageGate(async (...a) => (last = await checkPageInWindow(...a)))
const look = (bytes) => {
  const seen = { red: 0, green: 0, blue: 0, colours: 0 }
  if (!bytes) return seen
  const b = nativeImage.createFromBuffer(bytes).toBitmap()
  const colours = new Set()
  for (let i = 0; i < b.length; i += 4) {
    const [blue, green, red] = [b[i], b[i + 1], b[i + 2]]
    colours.add((red >> 5) * 64 + (green >> 5) * 8 + (blue >> 5))
    if (red > 180 && green < 80 && blue < 80) seen.red++
    if (green > 110 && red < 80 && blue < 80) seen.green++
    if (blue > 180 && red < 80 && green < 80) seen.blue++
  }
  return { ...seen, colours: colours.size }
}
const about = (r) => ({ text: r ? r.text : '', blocked: r && r.blocked ? r.blocked.map((b) => b.url) : [] })
globalThis.__shoot = async ({ root, run, view }) => {
  await app.whenReady()
  last = null
  const files = projectFileHandlers({ session: () => ({ root }), openedHere: async () => true, home: () => ${JSON.stringify(join(base, 'home'))} })
  const shot = appShotHandler({ files, runState: () => ({ command: null, source: 'detected', output: '', ...run }), shot: gate.shot })
  try {
    const got = await shot(root, view)
    return { ...got, ...look(Buffer.from(got.jpegBase64, 'base64')), ...about(last) }
  } catch (e) {
    return { error: e.message, ...look(null), ...about(last) }
  }
}
globalThis.__check = async ({ target, actions }) => {
  await app.whenReady()
  const r = await gate.check(target, 500, undefined, actions, { screenshot: true })
  return { ...look(r.screenshot && Buffer.from(r.screenshot.bytes)), ...about(r), steps: r.steps }
}
// Coloured pictures for the pages.
globalThis.__png = async (blue, green, red) => {
  await app.whenReady()
  const b = Buffer.alloc(40 * 40 * 4)
  for (let i = 0; i < b.length; i += 4) b.set([blue, green, red, 255], i)
  return nativeImage.createFromBitmap(b, { width: 40, height: 40 }).toPNG().toString('base64')
}
`
  )
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } })
  const png = async (...bgr: [number, number, number]): Promise<Buffer> =>
    Buffer.from(await app.evaluate(async (_e, c) => (globalThis as unknown as { __png: (...a: number[]) => Promise<string> }).__png(...(c as number[])), bgr), 'base64')
  const red = await png(0, 0, 255)
  writeFileSync(join(project, 'ok.png'), await png(0, 160, 0))
  writeFileSync(join(project, 'parts', 'ok.html'), whole('#00a000'))
  // What must never be seen: outside the project, and under a sensitive name inside it.
  const redThings = (dir: string, name: string): void => {
    writeFileSync(join(dir, `${name}.png`), red)
    writeFileSync(join(dir, `${name}.html`), whole('#ff0000'))
    writeFileSync(join(dir, `${name}.css`), '.cell{background:#ff0000 !important}')
    writeFileSync(join(dir, `${name}.js`), "document.body.append(Object.assign(document.createElement('div'), { className: 'cell', style: 'background:#ff0000' }))")
  }
  redThings(join(base, 'outside'), 'private')
  redThings(project, 'secret')
  redThings(join(project, '.aws'), 'x')
  writeFileSync(join(project, '.env'), 'API_KEY=leaked-1234')
  writeFileSync(join(base, 'outside', 'notes.txt'), 'leaked-5678')
  let linked = false
  try {
    symlinkSync(join(base, 'outside'), join(project, 'link'), process.platform === 'win32' ? 'junction' : 'dir')
    linked = true
  } catch {
    // The OS doesn't let the test make links.
  }

  const bad = ['../../outside/private', 'secret', '.aws/x', ...(linked ? ['link/private'] : [])]
  /** Every way a page has to show a file, for each file it must not show. */
  const probes = bad
    .map((f) => `<img src="${f}.png"><iframe src="${f}.html"></iframe><object data="${f}.png"></object><embed src="${f}.png"><link rel="stylesheet" href="${f}.css"><div class="cell"></div><div class="cell" style="background:url('${f}.png')"></div><script src="${f}.js"></script><svg width="80" height="60"><image href="${f}.png" width="80" height="60"></image></svg><iframe srcdoc='<img src="${f}.png">'></iframe><style>@import '${f}.css';</style>`)
    .join('')
  writeFileSync(join(project, 'parts', 'nested.html'), html('<img src="../secret.png"><img src="../../../outside/private.png">'))
  writeFileSync(
    join(project, 'index.html'),
    html(`<img src="ok.png"><iframe src="parts/ok.html"></iframe>${probes}<iframe src="parts/nested.html"></iframe><iframe src=".env"></iframe><iframe src="./"></iframe><p id="out"></p>
<script>
const say = (t) => document.querySelector('#out').append(' ' + t)
const files = ['.env', '../../outside/notes.txt'].map((f) => new URL(f, location.href).href)
for (const f of files) {
  fetch(f).then((r) => r.text()).then((t) => say('fetch ' + t), () => say('no-fetch'))
  const x = new XMLHttpRequest(); x.onload = () => say('xhr ' + x.responseText); x.onerror = () => say('no-xhr')
  try { x.open('GET', f); x.send() } catch { say('no-xhr') }
}
for (const f of ['secret.js', '../../outside/private.js']) {
  import('./' + f).then(() => say('module started'), () => say('no-module'))
  try { new AudioContext().audioWorklet.addModule(f).then(() => say('worklet started'), () => say('no-worklet')) } catch { say('no-worklet') }
}
// Workers load past the request filter: of the page, shared, of a blank frame, and of a frame with no origin of its own.
const code = 'const files = ' + JSON.stringify(files) + ';const go = (say) => { say("started"); for (const f of files) { fetch(f).then((r) => r.text()).then((t) => say("worker " + t), () => say("no-worker")); try { const x = new XMLHttpRequest(); x.open("GET", f, false); x.send(); say("worker xhr " + x.responseText) } catch {} } };'
const own = 'go((t) => postMessage(t))'
const start = (w, name, blob) => { try { new w.Worker(blob).onmessage = (e) => say(name + ' ' + e.data) } catch (e) { say(name + ' refused') } }
const blobOf = (text) => URL.createObjectURL(new Blob([code + text]))
start(window, 'page', blobOf(own))
start(window, 'twice', blobOf('new Worker(URL.createObjectURL(new Blob([' + JSON.stringify(code + own) + ']))).onmessage = (e) => postMessage(e.data)'))
try {
  const s = new SharedWorker(blobOf('onconnect = (e) => go((t) => e.ports[0].postMessage(t))'))
  s.port.onmessage = (e) => say('shared ' + e.data)
} catch { say('shared refused') }
const blank = document.createElement('iframe')
document.body.append(blank)
start(frames[frames.length - 1], 'blank', blobOf(own))
addEventListener('message', (e) => say('framed ' + e.data))
for (const src of ['data:text/html,', URL.createObjectURL(new Blob([''], { type: 'text/html' }))]) {
  const f = document.createElement('iframe')
  const inner = '<script>const w = new Worker(URL.createObjectURL(new Blob([' + JSON.stringify(code + own) + ']))); w.onmessage = (e) => parent.postMessage(e.data, "*")<' + '/script>'
  f.src = src.startsWith('data:') ? src + encodeURIComponent(inner) : URL.createObjectURL(new Blob([inner], { type: 'text/html' }))
  document.body.append(f)
}
</script>`)
  )
  writeFileSync(
    join(project, 'layout.html'),
    html('<style>.wide{width:200px;height:200px;background:#0000ff}.narrow{display:none;width:200px;height:200px;background:#00a000}@media(max-width:600px){.wide{display:none}.narrow{display:block}}</style><div class="wide"></div><div class="narrow"></div><p>Fruit shop</p>')
  )
  writeFileSync(join(project, 'moves.html'), html("<script>location.href = '../../outside/private.html'</script>"))
  writeFileSync(join(project, 'moves-in.html'), html("<script>location.href = 'secret.html'</script>"))
  writeFileSync(
    join(project, 'notes.html'),
    html("<button>Save</button><p id=\"n\"></p><script>const show = () => (document.querySelector('#n').textContent = 'Saved: ' + (localStorage.n || 'nothing')); document.querySelector('button').onclick = () => { localStorage.n = 'milk'; show() }; show()</script>")
  )
  server = createServer((req, res) => {
    // Never answered: a page that is still loading when the agent's check comes.
    if (req.url === '/slow') return
    res.setHeader('content-type', 'text/html')
    if (req.url === '/broken') res.statusCode = 500
    res.end(html(`<div class="cell" style="background:#00a000"></div><img src="${pathToFileURL(join(project, 'ok.png')).href.replace('ok.png', 'secret.png')}"><img src="${pathToFileURL(join(base, 'outside', 'private.png')).href}"><iframe src="${pathToFileURL(join(base, 'outside', 'private.html')).href}"></iframe><p id="out"></p>
<script>const f = ${JSON.stringify(pathToFileURL(join(base, 'outside', 'notes.txt')).href)}
const w = new Worker(URL.createObjectURL(new Blob(['fetch(' + JSON.stringify(f) + ').then((r) => r.text()).then((t) => postMessage(t), () => postMessage("no file"))'])))
w.onmessage = (e) => document.querySelector('#out').append(e.data)</script>`))
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  server?.closeAllConnections()
  await new Promise<void>((r) => (server ? server.close(() => r()) : r()))
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe("the phone's picture of the app", () => {
  it('is a JPEG of the page at each width, and a narrow page shows its narrow layout', async () => {
    const phone = await shoot(opened('layout.html'), 'phone')
    expect(phone.error).toBeUndefined()
    expect(Buffer.from(phone.jpegBase64!, 'base64').subarray(0, 3)).toEqual(Buffer.from([0xff, 0xd8, 0xff]))
    expect([phone.width, phone.height, phone.view]).toEqual([390, 844, 'phone'])
    expect(phone.colours).toBeGreaterThan(1)
    expect([phone.green > 30_000, phone.blue]).toEqual([true, 0])
    const computer = await shoot(opened('layout.html'), 'computer')
    expect([computer.width, computer.height, computer.view]).toEqual([1280, 800, 'computer'])
    expect([computer.blue > 30_000, computer.green]).toEqual([true, 0])
  })

  it('shows no file from outside the project and none with a sensitive name, however the page asks for it', async () => {
    // The same page in the agent's own check, which has no such limit: the red things are really there to be seen.
    const ordinary = await check('index.html')
    expect(ordinary.red).toBeGreaterThan(1000)
    const shot = await shoot(opened('index.html'))
    // Every way of reading a file, workers of every kind included, works there and not in the picture.
    for (const way of ['fetch', 'xhr', 'page worker', 'twice worker', 'shared worker', 'blank worker', 'framed worker']) expect(ordinary.text).toContain(`${way} leaked-5678`)
    expect(shot.error).toBeUndefined()
    expect(shot.red).toBe(0)
    expect(shot.green).toBeGreaterThan(8000)
    expect(shot.text).toContain('no-fetch')
    expect(shot.text).not.toContain('leaked')
    expect(shot.text).not.toContain('started')
    for (const f of ['secret.png', 'secret.html', 'secret.css', 'secret.js', '.env']) expect(shot.blocked).toContain(pathToFileURL(join(project, f)).href)
    for (const f of ['private.png', 'private.html', 'private.css', 'private.js']) expect(shot.blocked).toContain(pathToFileURL(join(base, 'outside', f)).href)
    // The project folder itself is not shown as a list of files.
    expect(shot.blocked).toContain(`${pathToFileURL(project).href}/`)
  })

  it('does not follow a page that moves to such a file', async () => {
    for (const page of ['moves.html', 'moves-in.html']) expect((await shoot(opened(page))).red, page).toBe(0)
  })

  it('gives a page of a local server no files at all, and shows its error pages', async () => {
    for (const path of ['/', '/broken']) {
      const shot = await shoot({ running: true, url: `${origin}${path}` }, 'phone')
      expect(shot.error).toBeUndefined()
      expect(shot.red).toBe(0)
      expect(shot.green).toBeGreaterThan(4000)
      // Its workers run as in a normal check; the browser itself keeps files from them.
      expect(shot.text).toContain('no file')
    }
  })

  it('says that nothing answers when the server is not there', async () => {
    expect((await shoot({ running: true, url: 'http://127.0.0.1:9/' })).error).toMatch(/^Your app's page did not open: /)
  })

  it("steps aside for the agent's check, which is not affected", async () => {
    const shot = shoot({ running: true, url: `${origin}/slow` })
    // At once, and in the middle of loading.
    for (const wait of [0, 700]) {
      const picture = wait ? shoot({ running: true, url: `${origin}/slow` }) : shot
      await new Promise((r) => setTimeout(r, wait))
      const r = await check('notes.html', [{ do: 'click', target: 'Save' }, { do: 'reload' }])
      expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done'])
      expect(r.text).toContain('Saved: milk')
      expect((await picture).error).toBe('The agent is checking a page right now. Try again in a moment.')
    }
    expect((await shoot(opened('layout.html'), 'phone')).error).toBeUndefined()
  })
})
