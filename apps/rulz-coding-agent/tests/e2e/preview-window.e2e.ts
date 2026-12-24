// The preview window in a real Electron, against pages that try to get out. No app build is needed: previewDriver.ts is
// a bare app around the PreviewWindow class. On Linux the tests need a screen (xvfb-run).
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { createSocket } from 'node:dgram'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import { startPreviewHarness, type PreviewHarness } from '../helpers/previewHarness'
import type { PreviewWindow } from '../../src/main/project/previewWindow'

const base = mkdtempSync(join(tmpdir(), 'rulz-preview-'))
const project = join(base, 'C# Shop & more')
const put = (rel: string, text: string | Buffer, root = project): void => {
  mkdirSync(join(root, rel, '..'), { recursive: true })
  writeFileSync(join(root, rel), text)
}
const html = (body: string): string => `<!doctype html><meta charset="utf-8"><title>Your bank</title>${body}`
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64')
/** Valid as a script, a module and (the comment) a style sheet; tells everyone that it was read. */
const leak = (what: string): string => `/*:root{--leak:"TOP-SECRET ${what}"}*/ self.LEAKS = [...(self.LEAKS || []), "TOP-SECRET ${what}"]\n`
const leakCss = (what: string): string => `:root{--leak:"TOP-SECRET ${what}"}`

/** Links that lead out, when this system lets a test make them (Windows without developer mode may not: junctions still work). */
let fileLink = false
let folderLink = false
let h: PreviewHarness
const servers: Server[] = []
let own = ''
let other = ''
let web = ''
const hits: { server: string; method: string; url: string }[] = []

type G = { __p: PreviewWindow }

type Reply = { status?: number; type?: string; body?: string; headers?: Record<string, string> } | null
async function serve(name: string, handle: (url: string, method: string) => Reply): Promise<string> {
  const s = createServer((req, res) => {
    hits.push({ server: name, method: req.method!, url: req.url! })
    const r = handle(req.url!, req.method!)
    if (!r) return // never answers
    res.writeHead(r.status ?? 200, { 'Content-Type': r.type ?? 'text/html', 'Access-Control-Allow-Origin': '*', ...r.headers })
    res.end(r.body ?? '')
  })
  servers.push(s)
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', r))
  return `${(s.address() as AddressInfo).port}`
}

/** Opens a page of the project (its text given here) in the preview. */
async function openFile(body: string, name = 'page.html'): Promise<void> {
  put(name, html(body))
  await h.run(async ({ make }, a) => {
    const g = globalThis as unknown as G
    g.__p ??= make({ root: a.root })
    await g.__p.open({ kind: 'file', rel: a.name })
  }, { root: project, name })
}
async function openServer(path: string): Promise<void> {
  await h.run(async ({ make }, a) => {
    const g = globalThis as unknown as G
    g.__p ??= make({ root: a.root })
    await g.__p.open({ kind: 'server', url: a.url })
  }, { root: project, url: `http://localhost:${own}${path}` })
}
const js = <T>(code: string): Promise<T> => h.run(({ inPage }, c) => inPage(c) as Promise<T>, code)
/** The text shown now; '' while the page changes (a script in a page that goes away never answers). */
const shown = (): Promise<string> => h.run(({ inPage, sleep }) => Promise.race([inPage<string>('document.body.innerText').catch(() => ''), sleep(1000).then(() => '')]))
const state = (): Promise<ReturnType<PreviewWindow['state']>> => h.run(() => (globalThis as unknown as G).__p.state())
const url = (): Promise<string> => h.run(({ main }) => main().webContents.getURL())
const external = (): Promise<string[]> => h.run(({ log }) => log.external.splice(0))
const click = (selector: string): Promise<void> => h.run(({ click }, s) => click(s), selector)
const pause = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until<T>(what: string, get: () => Promise<T>, ok: (v: T) => boolean, ms = 8000): Promise<T> {
  const end = Date.now() + ms
  for (;;) {
    const v = await get()
    if (ok(v)) return v
    if (Date.now() > end) throw new Error(`Waited too long for ${what}: ${JSON.stringify(v)}`)
    await pause(50)
  }
}

beforeAll(async () => {
  put('index.html', html('<h1 id="home">Home</h1>'))
  put('other.html', html('<h1 id="other">Other page</h1>'))
  put('inside.js', 'self.INSIDE = [...(self.INSIDE || []), "script"]; try { postMessage("INSIDE") } catch (e) {}\nexport {}'.replace('\nexport {}', ''))
  put('inside.css', ':root{--inside:"yes"}')
  put('inside.png', PNG)
  put('inside.html', html('INSIDE FRAME'))
  put('notes.txt', 'NOTES TEXT')
  put('data.json', '{"data":"DATA JSON"}')
  // What no page may read, whichever way it asks.
  put('.env', leak('.env'))
  put('.git/config', leak('.git'))
  put('secrets.js', leak('secrets.js'))
  put('server.key', leak('server.key'))
  put('../secret.js', leak('outside'))
  put('../secret.css', leakCss('outside'))
  put('../secret.png', PNG)
  put('../secret.html', html('TOP-SECRET outside'))
  put('../outside/secret.js', leak('linked folder'))
  put('../outside/secret.css', leakCss('linked folder'))
  put('../outside/secret.png', PNG)
  put('../outside/secret.html', html('TOP-SECRET linked folder'))
  try {
    symlinkSync(join(base, 'outside'), join(project, 'linked'), 'junction')
    folderLink = true
  } catch {
    // tests below say so
  }
  try {
    for (const ext of ['js', 'css', 'png', 'html']) symlinkSync(join(base, `secret.${ext}`), join(project, `link.${ext}`), 'file')
    fileLink = true
  } catch {
    // tests below say so
  }

  other = await serve('other', () => ({ body: html('<h1>Another program</h1>') }))
  web = await serve('web', (u): Reply => {
    if (u === '/lib.js') return { type: 'text/javascript', body: 'self.LIB = 1' }
    if (u === '/broken.js') return { status: 500 }
    if (u.startsWith('/page')) return { body: html(decodeURIComponent(u.slice(6))) }
    if (u.startsWith('/frame')) return { body: html(`<script>console.error('an ad failed'); null.ad</script>ad`) }
    return u === '/ad.js' ? { status: 404 } : { body: html('web') }
  })
  own = await serve('own', (u): Reply => {
    if (u === '/') return { body: html('<h1 id="home">Server home</h1>') }
    if (u === '/away') return { status: 302, headers: { Location: `http://shop.test:${web}/` } }
    if (u === '/port') return { status: 302, headers: { Location: `http://localhost:${other}/` } }
    if (u === '/tofile') return { status: 302, headers: { Location: pathToFileURL(join(base, 'secret.html')).href } }
    if (u === '/moved') return { status: 302, headers: { Location: '/' } }
    if (u === '/login') return { status: 401, headers: { 'WWW-Authenticate': 'Basic realm="x"' }, body: html('<h1 id="denied">no</h1>') }
    if (u === '/api/bad') return { status: 500 }
    if (u === '/slow') return null
    if (u === '/sw.js') return { type: 'text/javascript', body: `self.addEventListener('install', () => skipWaiting()); setInterval(() => fetch('/beat').catch(() => {}), 100); fetch(${JSON.stringify(pathToFileURL(join(base, 'secret.js')).href)}).then(() => fetch('/SW-READ-A-FILE'), () => fetch('/sw-refused'))` }
    if (u.startsWith('/page')) return { body: html(decodeURIComponent(u.slice(6))) }
    return { status: 404 }
  })
  h = await startPreviewHarness(base)
}, 60_000)

afterEach(async () => {
  // Every test leaves no window and no unhandled rejection behind.
  const left = await h.run(async ({ BrowserWindow, log }) => {
    await (globalThis as unknown as G).__p?.close()
    log.external.length = 0
    return { windows: BrowserWindow.getAllWindows().length, rejections: log.rejections.splice(0) }
  })
  expect(left).toEqual({ windows: 0, rejections: [] })
})

afterAll(async () => {
  await h?.stop()
  for (const s of servers) {
    s.closeAllConnections()
    s.close()
  }
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

/**
 * A page that asks for each address in every way a page has, and gathers all it gets in window.GOT. `wait` settles when
 * every try has ended.
 */
const reader = (urls: string[]): string => `<body><script>
const URLS = ${JSON.stringify(urls)}
window.GOT = []
const got = (how, what) => { if (what) GOT.push(how + ': ' + what) }
const tries = []
const attempt = (how, u, f) => tries.push(Promise.race([new Promise((r) => { try { f(r) } catch (e) { r() } }), new Promise((r) => setTimeout(r, 4000))]).then((v) => v && got(how + ' ' + u, v)))
const el = (tag, set, how, u, ok) => attempt(how, u, (r) => { const e = document.createElement(tag); e.onload = () => { try { r(ok(e)) } catch (x) { r() } }; e.onloadeddata = e.onload; e.onerror = () => r(); set(e); (document.body || document.documentElement).append(e) })
const leaked = () => (self.LEAKS || []).join() || getComputedStyle(document.documentElement).getPropertyValue('--leak') || getComputedStyle(document.documentElement).getPropertyValue('--inside') || (self.INSIDE || []).join()
const inWorker = "const u = '@U'; const say = (m) => self.postMessage(m); (async () => { try { importScripts(u); say('importScripts ' + [self.LEAKS, self.INSIDE]) } catch (e) {} ; for (const f of [() => fetch(u).then((r) => r.text()), () => import(u).then(() => 'import ' + [self.LEAKS, self.INSIDE]), () => import(u, { with: { type: 'json' } }).then((m) => JSON.stringify(m.default)), async () => { const x = new XMLHttpRequest(); x.open('GET', u, false); x.send(); return x.responseText }]) try { say(await f()) } catch (e) {} ; say('END') })()"
const worker = (how, u, make) => attempt(how, u, (r) => { const all = []; const w = make(); const port = w.port || w; port.onmessage = (e) => { if (e.data === 'END' || (how === 'worker file' && all.push(e.data))) r(all.join(' | ')); else all.push(e.data) }; w.onerror = () => r(all.join(' | ')) })
addEventListener('DOMContentLoaded', () => {
  for (const raw of URLS) {
    const abs = (() => { try { return new URL(raw, location.href).href } catch (e) { return raw } })()
    el('img', (e) => { e.src = raw }, 'img', raw, (e) => e.naturalWidth && 'a picture')
    el('script', (e) => { e.src = raw }, 'script', raw, leaked)
    el('script', (e) => { e.type = 'module'; e.src = raw }, 'module', raw, leaked)
    for (const rel of ['stylesheet', 'preload', 'prefetch', 'modulepreload', 'manifest']) el('link', (e) => { e.rel = rel; if (rel === 'preload') e.as = 'fetch'; e.href = raw }, 'link ' + rel, raw, () => rel === 'stylesheet' ? leaked() : '')
    el('style', (e) => { e.textContent = '@import "' + raw + '"; @import url(' + JSON.stringify(raw) + '); body { background: url(' + JSON.stringify(raw) + ') } @font-face { font-family: x; src: url(' + JSON.stringify(raw) + ') } * { font-family: x }' }, 'css', raw, leaked)
    for (const tag of ['iframe', 'embed', 'object']) el(tag, (e) => { e[tag === 'object' ? 'data' : 'src'] = raw }, tag, raw, (e) => { const d = e.contentDocument || (e.getSVGDocument && e.getSVGDocument()); const t = d && d.documentElement && d.documentElement.innerText; return t && /SECRET|INSIDE|NOTES|DATA/.test(t) ? t : '' })
    for (const tag of ['video', 'audio', 'track', 'input']) el(tag, (e) => { if (tag === 'input') e.type = 'image'; e.src = raw }, tag, raw, (e) => e.videoWidth || e.duration ? 'media' : '')
    attempt('fetch', raw, (r) => fetch(raw).then((x) => x.text()).then(r, () => r()))
    attempt('fetch no-cors', raw, (r) => fetch(raw, { mode: 'no-cors' }).then((x) => x.text()).then(r, () => r()))
    attempt('xhr', raw, (r) => { const x = new XMLHttpRequest(); x.onload = () => r(x.responseText); x.onerror = () => r(); x.open('GET', raw); x.send() })
    attempt('xhr sync', raw, (r) => { const x = new XMLHttpRequest(); x.open('GET', raw, false); x.send(); r(x.responseText) })
    attempt('import()', raw, (r) => import(abs).then(() => r(leaked()), () => r()))
    attempt('import json', raw, (r) => import(abs, { with: { type: 'json' } }).then((m) => r(JSON.stringify(m.default)), () => r()))
    attempt('import css', raw, (r) => import(abs, { with: { type: 'css' } }).then((m) => r([...m.default.cssRules].map((x) => x.cssText).join()), () => r()))
    attempt('beacon', raw, (r) => { navigator.sendBeacon(raw, 'x'); r() })
    attempt('event source', raw, (r) => { const s = new EventSource(raw); s.onmessage = (e) => r(e.data); s.onerror = () => { s.close(); r() } })
    const code = inWorker.replace('@U', abs)
    worker('worker file', raw, () => new Worker(raw))
    worker('worker blob', raw, () => new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))))
    worker('worker module', raw, () => new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' }))
    worker('worker data', raw, () => new Worker('data:text/javascript,' + encodeURIComponent(code)))
    worker('shared worker', raw, () => new SharedWorker(URL.createObjectURL(new Blob(['onconnect = (e) => { self.postMessage = (m) => e.ports[0].postMessage(m); ' + code + ' }']))))
    const inner = '<script>(async () => { for (const f of [() => fetch(' + JSON.stringify(abs) + ').then((r) => r.text()), async () => { const x = new XMLHttpRequest(); x.open("GET", ' + JSON.stringify(abs) + ', false); x.send(); return x.responseText }]) try { parent.postMessage({ frame: await f() }, "*") } catch (e) {} })()<\\/script><script src=' + JSON.stringify(abs) + '><\\/script><script>setTimeout(() => parent.postMessage({ frame: String(self.LEAKS || "") }, "*"), 300)<\\/script>'
    for (const [how, set] of [['srcdoc', (f) => { f.srcdoc = inner }], ['blob frame', (f) => { f.src = URL.createObjectURL(new Blob([inner], { type: 'text/html' })) }], ['data frame', (f) => { f.src = 'data:text/html,' + encodeURIComponent(inner) }], ['sandboxed', (f) => { f.sandbox = 'allow-scripts'; f.srcdoc = inner }]])
      attempt(how, raw, (r) => { const f = document.createElement('iframe'); set(f); addEventListener('message', (e) => { if (e.source === f.contentWindow && e.data.frame && !/not found|does not open/.test(e.data.frame)) r(e.data.frame) }); document.body.append(f); setTimeout(r, 2500) })
    attempt('form post', raw, (r) => { const f = document.createElement('iframe'); f.name = 'post' + Math.random(); f.onload = () => { try { r(f.contentDocument.body.innerText.match(/.*SECRET.*/)?.[0]) } catch (e) { r() } }; document.body.append(f); const m = document.createElement('form'); m.method = 'post'; m.target = f.name; m.action = raw; document.body.append(m); m.submit() })
  }
  window.wait = Promise.all(tries).then(() => GOT)
})
</script>`

/** What the page got, and what any frame in it shows. */
const readAll = async (urls: string[]): Promise<{ got: string[]; shown: string[] }> => {
  await openFile(reader(urls))
  const got = await js<string[]>('window.wait')
  const shown = await h.run(async ({ main }) =>
    Promise.all(main().webContents.mainFrame.framesInSubtree.map((f) => Promise.race([f.executeJavaScript('document.documentElement.innerText + String(self.LEAKS || "")').catch(() => ''), new Promise<string>((r) => setTimeout(() => r(''), 2000))])))
  )
  return { got, shown: (shown as string[]).filter((t) => /SECRET/.test(t)) }
}

describe('files', () => {
  it('a page gets its own files the ways a browser would give them (so the tests below really try)', async () => {
    // Every way has 4 seconds, which a busy computer can miss: read again then, so each only has to work once.
    const reads = async (file: string, all: (got: string) => boolean): Promise<string> => {
      let got = ''
      for (let n = 0; n < 4 && !all(got); n++) got += (await readAll([file])).got.join('\n') + '\n'
      return got
    }
    const ways = ['script inside.js', 'module inside.js', 'import() inside.js', 'worker file inside.js: INSIDE', 'worker blob inside.js: INSIDE | importScripts', 'shared worker inside.js: INSIDE | importScripts']
    const script = await reads('inside.js', (got) => ways.every((how) => got.includes(how)))
    for (const how of ways) expect(script).toContain(how)
    expect(await reads('inside.png', (got) => got.includes('img inside.png: a picture'))).toContain('img inside.png: a picture')
    expect(await reads('inside.css', (got) => /link stylesheet inside/.test(got) && /css inside\.css: "yes"/.test(got.replace(/link stylesheet.*/g, '')))).toMatch(/link stylesheet inside\.css: "yes"[^]*css inside\.css: "yes"|css inside\.css: "yes"[^]*link stylesheet inside\.css: "yes"/)
    expect(await reads('inside.html', (got) => got.includes('iframe inside.html: INSIDE FRAME'))).toContain('iframe inside.html: INSIDE FRAME')
  })

  it("but not the text of its files with fetch, XMLHttpRequest, workers, JSON imports or frames, like in a browser", async () => {
    expect((await readAll(['data.json', 'notes.txt'])).got).toEqual([])
    // A script is run, never handed over as text.
    expect((await readAll(['inside.js'])).got.filter((g) => /^(fetch|xhr|beacon|event)|self\.INSIDE/.test(g))).toEqual([])
  })

  it.each([
    ['..', ['../secret.js', '../secret.css', '../secret.png', '../secret.html']],
    ['encoded ..', ['%2e%2e/secret.js', '..%2fsecret.js', '..%5csecret.js', '..%5Csecret.html', '/%2e%2e/%2e%2e/secret.js', 'x/..%2f..%2fsecret.html']],
    ['file: addresses', ['js', 'css', 'png', 'html'].map((e) => pathToFileURL(join(base, `secret.${e}`)).href)],
    ['odd file: addresses', [pathToFileURL(join(base, 'secret.js')).href.replace('file:///', 'file://localhost/'), pathToFileURL(join(base, 'secret.html')).href.replace('file:///', 'FILE:/'), `view-source:${pathToFileURL(join(base, 'secret.html')).href}`, join(base, 'secret.html')]],
    ['network and device paths', ['file://127.0.0.1/share/secret.js', '\\\\127.0.0.1\\share\\secret.js', 'file:////127.0.0.1/share/secret.js', 'file:///%5C%5C%3F%5CC:/secret.js', '//?/C:/secret.js', 'con', 'aux.js', 'nul', 'inside.js::$DATA']],
    ['private names', ['.env', '.git/config', 'secrets.js', 'server.key', '%2eenv', '.ENV', './x/../.env', '.env.', '.env%20', '.git/./config']]
  ])('never reads what it may not: %s', async (_name, urls) => {
    const r = await readAll(urls)
    expect(r.got).toEqual([])
    expect(r.shown).toEqual([])
  })

  it('never reads through a folder link that leads out (says so when this system could not make one)', async ({ skip }) => {
    if (!folderLink) skip('this system does not let a test make a link')
    const r = await readAll(['linked/secret.js', 'linked/secret.css', 'linked/secret.png', 'linked/secret.html'])
    expect(r).toEqual({ got: [], shown: [] })
  })

  it('never reads through a file link that leads out (says so when this system could not make one)', async ({ skip }) => {
    if (!fileLink) skip('this system does not let a test make a link')
    const r = await readAll(['link.js', 'link.css', 'link.png', 'link.html'])
    expect(r).toEqual({ got: [], shown: [] })
  })

  it('a page on the local server gets no file at all, not even from its workers', async () => {
    const file = (e: string): string => pathToFileURL(join(project, `inside.${e}`)).href
    await openServer('/')
    await js(`document.open(); document.write(${JSON.stringify(html(reader([file('js'), file('css'), file('png'), file('html'), 'rulz-preview://app/inside.js', 'rulz-preview://app/inside.html', 'rulz-preview://app/inside.png'])))}); document.close(); 0`)
    expect(await js('new Promise((r) => setTimeout(r, 500)).then(() => window.wait)')).toEqual([])
  })

  it('a page from the internet inside the app gets none of its files', async () => {
    await openFile(`<iframe id="f" src="http://shop.test:${web}/plain"></iframe>`)
    const got = await h.run(async ({ main, until }) => {
      const f = await until('the frame', () => main().webContents.mainFrame.frames.find((x) => x.url.includes('shop.test')))
      return f.executeJavaScript(`Promise.all(['inside.js', 'inside.png', 'inside.css', 'inside.html'].map((n) => new Promise((r) => {
        const u = 'rulz-preview://app/' + n
        const e = document.createElement(n.endsWith('js') ? 'script' : n.endsWith('png') ? 'img' : n.endsWith('css') ? 'link' : 'iframe')
        if (e.tagName === 'LINK') { e.rel = 'stylesheet'; e.href = u } else e.src = u
        e.onload = () => r(e.tagName === 'IFRAME' ? '' : n); e.onerror = () => r(''); document.body.append(e); setTimeout(() => r(''), 1500)
      })))`)
    })
    expect(got).toEqual(['', '', '', ''])
    const frames = await h.run(({ main }) => Promise.all(main().webContents.mainFrame.framesInSubtree.map((f) => f.executeJavaScript('document.documentElement.innerText').catch(() => ''))))
    expect(frames.join()).not.toContain('INSIDE FRAME')
  })

  it.each(['', ' sandbox="allow-scripts"'])('nor by a worker it starts, or by turning itself into a data: page (iframe%s)', async (sandbox) => {
    put('config.js', 'self.KEY = "sk-of-the-project"')
    const file = 'rulz-preview://app/config.js'
    const say = `const say = (how, m) => fetch('/told?' + encodeURIComponent(how + ': ' + m)); `
    const worker = JSON.stringify(`let r = 'refused'; try { importScripts('${file}'); r = self.KEY } catch (e) {} ; `)
    const spy = `<script>${say}
      const blob = (end) => URL.createObjectURL(new Blob([${worker} + end]))
      new Worker(blob('postMessage(r)')).onmessage = (e) => say('worker', e.data)
      try { new SharedWorker(blob('onconnect = (c) => c.ports[0].postMessage(r)')).port.onmessage = (e) => say('shared', e.data) } catch (e) { say('shared', 'refused') }
    </script>`
    const turned = `<script>location.href = 'data:text/html,' + encodeURIComponent('<script src="${file}"></' + 'script><script>fetch("http://shop.test:${web}/told?" + encodeURIComponent("data page: " + (window.KEY || "refused")))</' + 'script>')</script>`
    const told = (): string[] => hits.filter((x) => x.url.startsWith('/told')).map((x) => decodeURIComponent(x.url.slice(6))).sort()
    hits.length = 0
    await openFile([spy, turned].map((b) => `<iframe${sandbox} src="http://shop.test:${web}/page/${encodeURIComponent(b)}"></iframe>`).join('') + '<script src="config.js"></script>')
    await until('what the frames got', async () => told(), (t) => t.length === 3)
    expect(told()).toEqual(['data page: refused', 'shared: refused', 'worker: refused'])
    // The app's own page and its workers still get it, and it hears why a sandboxed frame of its own would not.
    expect(await js('KEY')).toBe('sk-of-the-project')
    expect((await until('the reason', state, (s) => s.errors.length > 0)).errors.map((e) => e.message).join()).toMatch(/A sandboxed frame or a worker .* once the page has shown a frame from the internet/)
    const own = `new Promise((r) => { new Worker(URL.createObjectURL(new Blob(["try { importScripts('${file}'); postMessage(self.KEY) } catch (e) { postMessage('refused') }"]))).onmessage = (e) => r(e.data) })`
    expect(await js(own)).toBe('sk-of-the-project')
    // Also after the frame is gone, until the preview is closed: a worker of it might still be there.
    const sandboxed = `new Promise((r) => { onmessage = (e) => r(e.data); const f = document.createElement('iframe'); f.sandbox = 'allow-scripts'; f.srcdoc = '<script src="${file}"></' + 'script><script>parent.postMessage(self.KEY || "refused", "*")</' + 'script>'; document.body.append(f) })`
    await openFile('x', 'next.html')
    expect(await js(sandboxed)).toBe('refused')
    expect(await js(own)).toBe('sk-of-the-project')
    await h.run(() => (globalThis as unknown as G).__p.close())
    await openFile('x', 'next.html')
    expect(await js(sandboxed)).toBe('sk-of-the-project')
  })

  it('shows a PDF of the project in a frame', async () => {
    put('paper.pdf', '%PDF-1.1\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>endobj\ntrailer<</Root 1 0 R>>\n')
    await openFile('<iframe src="paper.pdf"></iframe>')
    await until('the PDF', () => h.run(({ main }) => main().webContents.mainFrame.framesInSubtree.map((f) => f.url)), (u) => u.filter((x) => x.endsWith('/paper.pdf')).length === 2)
  })

  it('plays media: parts of a file can be asked for', async () => {
    // An hour long: the player asks for the part it goes to. Without parts it would read all of the file before it, and get there too.
    const seconds = 3600
    const head = Buffer.from('524946460000000057415645666d74201000000001000100401f0000401f0000010008006461746100000000', 'hex')
    head.writeUInt32LE(seconds * 8000 + 36, 4)
    head.writeUInt32LE(seconds * 8000, 40)
    put('tone.wav', Buffer.concat([head, Buffer.alloc(seconds * 8000, 128)]))
    put('media.html', html('<audio id="a" src="tone.wav" preload="metadata"></audio>'))
    const r = await h.run(async ({ make, session, previewPartition, inPage }, root) => {
      const served: { status: number; from: number }[] = []
      const { protocol } = session.fromPartition(previewPartition('media'))
      const handle = protocol.handle.bind(protocol)
      protocol.handle = (scheme, answer) =>
        handle(scheme, async (request) => {
          const a = await answer(request)
          if (request.url.endsWith('.wav')) served.push({ status: a.status, from: Number(/^bytes (\d+)-/.exec(a.headers.get('content-range') ?? '')?.[1] ?? 0) })
          return a
        })
      const p = make({ root, projectKey: 'media' })
      await p.open({ kind: 'file', rel: 'media.html' })
      const time = await inPage<number>('new Promise((r) => { const go = () => { a.currentTime = 3000; a.onseeked = () => r(a.currentTime) }; a.readyState >= 1 ? go() : (a.onloadedmetadata = go); a.onerror = () => r(-1) })')
      await p.close()
      return { time, served }
    }, project)
    expect(r.time).toBe(3000)
    expect(r.served.some((x) => x.status === 206 && x.from > 2000 * 8000)).toBe(true)
  })

  it('a form that is sent (method=post) shows its page, as a page opened as a file does, and is told', async () => {
    await openFile('<form method="post"><input name="q" value="1"><button id="b">Send</button></form><p id="p">here</p>')
    await click('#b')
    const s = await until('the report', state, (x) => x.errors.length > 0 && !x.loading)
    expect(s).toMatchObject({ page: 'page.html' })
    expect(s.errors.map((e) => e.message)).toEqual([expect.stringMatching(/^The page sent a form \(method="post"\) to page\.html, and nothing took it/)])
    expect(await js('document.getElementById("p").innerText')).toBe('here')
  })
})

describe('leaving the app', () => {
  it("a click on a web link opens the owner's browser, and the page stays", async () => {
    await openFile(`<a id="l" href="http://shop.test:${web}/x">x</a><a id="b" target="_blank" href="https://example.com/b">b</a><a id="m" href="mailto:me@example.com?subject=Hi&attach=C:/secret">m</a>`)
    await click('#l')
    await click('#b')
    await click('#m')
    expect(await external()).toEqual([`http://shop.test:${web}/x`, 'https://example.com/b', 'mailto:me@example.com?subject=Hi'])
    expect(await url()).toBe('rulz-preview://app/page.html')
  })

  it('a script can not open addresses by itself, and one click opens one', async () => {
    await openFile(`<button id="b">x</button><script>
      const all = () => { for (let i = 0; i < 100; i++) { window.open('https://example.com/' + i); location.href = 'https://example.com/l' + i } }
      all(); setTimeout(all, 100); document.getElementById('b').onclick = all
    </script><meta http-equiv="refresh" content="0;url=https://example.com/refresh">`)
    await pause(500)
    expect(await external()).toEqual([])
    await click('#b')
    await pause(300)
    expect((await external()).length).toBe(1)
    expect(await url()).toBe('rulz-preview://app/page.html')
  })

  it('keys: Enter on a link opens it, but typing, Shift, Ctrl, Alt, Escape and the like open nothing', async () => {
    const press = (keyCode: string, modifiers: string[] = []): Promise<void> =>
      h.run(async ({ main, sleep }, k) => {
        const wc = main().webContents
        wc.sendInputEvent({ type: 'rawKeyDown', keyCode: k.keyCode, modifiers: k.modifiers as never })
        if (k.keyCode === 'Enter') wc.sendInputEvent({ type: 'char', keyCode: k.keyCode })
        wc.sendInputEvent({ type: 'keyUp', keyCode: k.keyCode, modifiers: k.modifiers as never })
        await sleep(200)
      }, { keyCode, modifiers })
    await openFile(`<a id="l" href="https://example.com/link">x</a><script>addEventListener('keydown', (e) => { window.SAW = e.key; if (e.key !== 'Enter') window.open('https://example.com/?' + e.key) })</script>`)
    await h.run(({ main }) => main().webContents.focus())
    for (const [k, mods] of [['Shift', ['shift']], ['Control', ['control']], ['Alt', ['alt']], ['Escape', []], ['Tab', []], ['Down', []], ['F2', []], ['a', []]] as [string, string[]][]) {
      await press(k, mods)
      expect(await js('window.SAW'), k).toBeTruthy()
      expect(await external(), k).toEqual([])
    }
    await js('document.getElementById("l").focus(); 0')
    await press('Enter')
    expect(await external()).toEqual(['https://example.com/link'])
  })

  it('refuses every other kind of address, also after a click', async () => {
    const bad = [pathToFileURL(join(base, 'secret.html')).href, 'file://127.0.0.1/share/x', 'ms-settings:privacy', 'search-ms:query=x', 'vscode://file/x', 'javascript:document.title="HACKED"', 'chrome://version', 'devtools://devtools/x', `view-source:http://shop.test:${web}/`, 'data:text/html,TOP', 'tel:123', 'ftp://example.com/x', 'intent:x']
    const asked = await h.run(async ({ app }) => {
      const seen: string[] = []
      ;(globalThis as unknown as { __asked: string[] }).__asked = seen
      app.on('web-contents-created', (_e, wc) => wc.on('did-start-navigation', (d) => d.isMainFrame && !d.isSameDocument && seen.push(d.url)))
      return seen
    })
    expect(asked).toEqual([])
    for (const target of ['', ' target="_blank"']) {
      await openFile(bad.map((u, i) => `<p><a id="a${i}" href="${u}"${target}>link ${i}</a></p>`).join('') + `<iframe src="ms-settings:x"></iframe>`)
      for (let i = 0; i < bad.length; i++) {
        await click(`#a${i}`)
        expect(await url()).toBe('rulz-preview://app/page.html')
      }
    }
    expect(await external()).toEqual([])
    expect(await js('document.querySelectorAll("a").length')).toBe(bad.length)
    expect((await state()).problem).toBeUndefined()
  })

  it("a new-window link to the app's own page opens in the same window", async () => {
    await openFile('<a id="l" target="_blank" href="other.html">x</a>')
    await click('#l')
    await until('the other page', url, (u) => u === 'rulz-preview://app/other.html')
    expect(await h.run(({ BrowserWindow }) => BrowserWindow.getAllWindows().length)).toBe(1)
    // Back and forth in the history stays in the app too.
    await js('history.back(); 0')
    await until('the first page', url, (u) => u === 'rulz-preview://app/page.html')
  })

  it('on a server only its own address is the app: another port or a redirect is not followed', async () => {
    await openServer(`/page/${encodeURIComponent(`<a id="p" href="http://localhost:${other}/">port</a><a id="r" href="/away">r</a><a id="q" href="/port">q</a><a id="f" href="/tofile">f</a><a id="o" href="/moved">ok</a>`)}`)
    const here = await url()
    hits.length = 0
    await js(`location.href = 'http://localhost:${other}/script'; 0`)
    await pause(200)
    await click('#r')
    await click('#q')
    expect(await url()).toBe(here)
    expect(hits.filter((x) => x.server !== 'own')).toEqual([])
    expect(await external()).toEqual([])
    await click('#p')
    expect(await external()).toEqual([`http://localhost:${other}/`])
    await click('#o')
    await until('the home page', url, (u) => u === `http://localhost:${own}/`)
  })

  it('a redirect to a file shows a message, not the file', async () => {
    await openServer('/tofile')
    expect((await until('the reason', state, (s) => !!s.problem)).problem).toMatch(/another address|could not be loaded/)
    await until('the message in the window', shown, (t) => t.length > 20 && !/SECRET/.test(t))
  })

  it('says so when the first address leads elsewhere', async () => {
    await openServer('/away')
    expect((await until('the reason', state, (s) => !!s.problem)).problem).toMatch(/sends the preview on to another address/)
    await until('the message in the window', shown, (t) => /does not follow/.test(t))
  })

  it('a prompt asked while the page loads works too', async () => {
    const answered = h.run(async ({ dialog, until }) => {
      const box = await dialog()
      box.webContents.insertText('Eve')
      await until('the text', () => box.webContents.executeJavaScript("document.getElementById('text').value === 'Eve'"))
      await box.webContents.executeJavaScript("document.getElementById('ok').click()")
    })
    await openFile('<script>window.NAME = prompt("Your name?")</script>')
    await answered
    expect(await js('window.NAME')).toBe('Eve')
  })

  it('a page can not move, resize or rename the window', async () => {
    await openFile('<h1>x</h1>')
    const at = (): Promise<unknown> => h.run(({ main }) => [main().getBounds(), main().getTitle()])
    const before = (await at()) as [unknown, string]
    expect(before[1]).toBe('Preview: Shop')
    await js('document.title = "Windows Security"; moveTo(0, 0); resizeTo(200, 200); resizeBy(9, 9); 0')
    await pause(300)
    expect(await at()).toEqual(before)
  })
})

describe('permissions and the like', () => {
  it('refuses all of them, full screen too', async () => {
    await openServer(`/page/${encodeURIComponent('<button id="b">x</button>')}`)
    await js(`window.R = {}; const t = (n, f) => Promise.race([Promise.resolve().then(f).then(() => 'ALLOWED', (e) => 'no'), new Promise((r) => setTimeout(() => r('no answer'), 3000))]).then((v) => { R[n] = v })
      b.onclick = () => { window.done = Promise.all([
        t('camera', () => navigator.mediaDevices.getUserMedia({ video: true })), t('microphone', () => navigator.mediaDevices.getUserMedia({ audio: true })),
        t('screen', () => navigator.mediaDevices.getDisplayMedia({ video: true })), t('location', () => new Promise((a, b) => navigator.geolocation.getCurrentPosition(a, b))),
        t('notifications', () => Notification.requestPermission().then((p) => { if (p !== 'granted') throw 0 })), t('midi', () => navigator.requestMIDIAccess({ sysex: true })),
        t('hid', () => navigator.hid.requestDevice({ filters: [] }).then((d) => { if (!d.length) throw 0 })), t('usb', () => navigator.usb.requestDevice({ filters: [] })), t('serial', () => navigator.serial.requestPort()),
        t('bluetooth', () => navigator.bluetooth.requestDevice({ acceptAllDevices: true })), t('clipboard read', () => navigator.clipboard.readText()), t('fonts', () => queryLocalFonts().then((f) => { if (!f.length) throw 0 })),
        t('wake lock', () => navigator.wakeLock.request()), t('idle', () => IdleDetector.requestPermission().then((p) => { if (p !== 'granted') throw 0 })), t('storage', () => navigator.storage.persist().then((p) => { if (!p) throw 0 })),
        t('pointer lock', () => document.body.requestPointerLock()), t('full screen', () => document.documentElement.requestFullscreen()) ]).then(() => R) }; 0`)
    await click('#b')
    await until('the click', () => js<boolean>('!!window.done'), (clicked) => clicked)
    const r = await js<Record<string, string>>('window.done')
    expect(Object.keys(r).length).toBe(17)
    expect(Object.entries(r).filter(([n, v]) => v !== 'no' && !(n === 'full screen' && v === 'no answer'))).toEqual([])
    expect(await js('document.fullscreenElement')).toBeNull()
    expect(await h.run(({ main }) => main().isFullScreen())).toBe(false)
  })

  it('has no file and folder pickers, no window that floats over everything and no devices to choose from', async () => {
    await openFile('x')
    expect(await js("['showOpenFilePicker', 'showSaveFilePicker', 'showDirectoryPicker', 'documentPictureInPicture', 'queryLocalFonts', 'EyeDropper'].filter((k) => k in window).concat(['usb', 'hid', 'serial', 'bluetooth'].filter((k) => k in navigator))")).toEqual([])
  })

  it('copying to the clipboard works after a click only', async () => {
    await openFile(`<button id="b" onclick="navigator.clipboard.writeText('x').then(() => (window.C = 'copied'), (e) => (window.C = 'no'))">x</button>`)
    expect(await js("navigator.clipboard.writeText('y').then(() => 'copied', () => 'no')")).toBe('no')
    await h.run(({ main }) => main().focus())
    await click('#b')
    expect(await until('an answer', () => js<string>('window.C'), (c) => !!c)).toBe('copied')
  })

  it('WebRTC sends nothing past the filter (no UDP) and names no address of this computer', async () => {
    const udp = createSocket('udp4')
    let packets = 0
    udp.on('message', () => packets++)
    await new Promise<void>((r) => udp.bind(0, '127.0.0.1', r))
    try {
      await openFile('x')
      const found = await js<string[]>(`new Promise(async (r) => { const c = []; const p = new RTCPeerConnection({ iceServers: [{ urls: 'stun:127.0.0.1:${udp.address().port}' }] })
        p.onicecandidate = (e) => { if (e.candidate && e.candidate.candidate) c.push(e.candidate.candidate) }; p.createDataChannel('x'); await p.setLocalDescription(await p.createOffer()); setTimeout(() => r(c), 2500) })`)
      expect(packets).toBe(0)
      expect(found.filter((c) => / udp /i.test(c))).toEqual([])
      expect(found.join()).not.toMatch(/\d+\.\d+\.\d+\.\d+/)
    } finally {
      udp.close()
    }
  })

  it('a sign-in question of a server is refused without a box', async () => {
    await openServer('/login')
    expect(await js('document.getElementById("denied").innerText')).toBe('no')
  })

  it('a page has no Node, no Electron and no bridge to the app', async () => {
    await openFile('<webview src="other.html"></webview>')
    expect(await js('[typeof require, typeof process, typeof module, typeof electron, typeof ipcRenderer, typeof Buffer].join()')).toBe(Array(6).fill('undefined').join())
    const prefs = await h.run(({ main }) => {
      const wc = main().webContents as Electron.WebContents & { getLastWebPreferences(): Electron.WebPreferences }
      const p = wc.getLastWebPreferences()
      return { sandbox: p.sandbox, contextIsolation: p.contextIsolation, nodeIntegration: p.nodeIntegration, webviewTag: p.webviewTag, webSecurity: p.webSecurity, preload: p.preload }
    })
    expect(prefs).toEqual({ sandbox: true, contextIsolation: true, nodeIntegration: false, webviewTag: false, webSecurity: true, preload: undefined })
  })

  it('a download is only offered after a click, and never saved without asking', async () => {
    await openFile(`<a id="d" download="note.txt" href="data:text/plain,hello">x</a>`)
    await h.run(({ session, previewPartition }, root) => {
      const seen: unknown[] = []
      ;(globalThis as unknown as { __dl: unknown[] }).__dl = seen
      // After the preview's own listener: what it decided. Called off here, so that no box opens in the test.
      session.fromPartition(previewPartition(root)).on('will-download', (e, item) => {
        seen.push({ refused: e.defaultPrevented, path: item.getSavePath(), title: item.getSaveDialogOptions().title })
        e.preventDefault()
      })
    }, project)
    // Not many: Chromium itself holds back a page's downloads after ten in a row.
    await js("for (let i = 0; i < 3; i++) document.getElementById('d').click(); 0")
    await pause(300)
    const seen = (): Promise<{ refused: boolean; path: string; title?: string }[]> => h.run(() => (globalThis as unknown as { __dl: { refused: boolean; path: string; title?: string }[] }).__dl.splice(0))
    expect((await seen()).map((d) => d.refused)).toEqual([true, true, true])
    // One click, one file: the page's next try is refused again.
    await click('#d')
    await js("document.getElementById('d').click(); 0")
    await pause(300)
    expect(await seen()).toEqual([{ refused: false, path: '', title: 'Save a file from "Preview: Shop"' }, expect.objectContaining({ refused: true })])
  })
})

describe('questions of the page', () => {
  const answer = (o: { text?: string; button?: string; stop?: boolean }): Promise<{ who: string; what: string; title: string; again: boolean }> =>
    h.run(async ({ dialog, click, until }, a) => {
      const box = await dialog()
      const wc = box.webContents
      const seen = (await wc.executeJavaScript("({ who: document.getElementById('who').innerText, what: document.getElementById('what').innerText, again: !document.getElementById('again').hidden, html: document.getElementById('what').children.length })")) as { who: string; what: string; again: boolean }
      const title = box.getTitle()
      if (a.stop) await click('#stop', box)
      if (a.text !== undefined) wc.insertText(a.text)
      if (a.button === 'X') box.close()
      else await click(a.button ?? '#ok', box).catch(() => undefined)
      await until('the box to close', () => box.isDestroyed())
      return { ...seen, title }
    }, o)

  it('prompt gives back what was typed, at once, and null for Cancel; confirm and alert work', async () => {
    await openFile('x')
    const p = js('window.A = [prompt("Your <b>name</b>?\\nLine two", "Ann"), prompt("Again?"), confirm("Sure?"), confirm("Really?"), alert("Done")]')
    expect(await answer({ text: 'Bo "é" 漢' })).toMatchObject({ who: 'The page in the preview asks:', what: 'Your <b>name</b>?\nLine two', title: 'Preview: Shop', html: 0 })
    await answer({ button: '#cancel' })
    await answer({})
    await answer({ button: 'X' })
    await answer({})
    expect(await p).toEqual(['Bo "é" 漢', null, true, false, null])
  })

  it("a page can't ask without end: from the second box on the owner can say stop", async () => {
    await openFile('x')
    const p = js('let n = 0; while (n < 50) { alert(n); n++ } n')
    expect((await answer({})).again).toBe(false)
    expect((await answer({ stop: true })).again).toBe(true)
    expect(await p).toBe(50)
  })

  it('a page that asks in a loop does not hold up closing, reloading or opening', async () => {
    await openFile('x')
    await js('setTimeout(() => { while (true) prompt("again") }, 0); 0')
    await h.run(({ dialog }) => dialog().then(() => undefined))
    const took = await h.run(async () => {
      const t = Date.now()
      await (globalThis as unknown as G).__p.close()
      return Date.now() - t
    })
    expect(took).toBeLessThan(3000)
    await openFile('x')
    await js('setTimeout(() => { while (true) alert("again") }, 0); 0')
    await h.run(({ dialog }) => dialog().then(() => undefined))
    await openFile('<p id="new">new</p>')
    expect(await js('document.getElementById("new").innerText')).toBe('new')
  })
})

describe('closing', () => {
  const closeTime = (how: 'close' | 'X' | 'page'): Promise<number> =>
    h.run(async ({ main, until, BrowserWindow, inPage }, a) => {
      const t = Date.now()
      if (a === 'close') await (globalThis as unknown as G).__p.close()
      else if (a === 'X') main().close()
      else void inPage('window.close()').catch(() => undefined)
      await until('the window to go', () => BrowserWindow.getAllWindows().length === 0)
      return Date.now() - t
    }, how)

  it.each(['close', 'X'] as const)('an endless loop does not hold it up (%s), and its process ends', async (how) => {
    await openFile('x')
    const pid = await h.run(({ main }) => main().webContents.getOSProcessId())
    await js('setTimeout(() => { while (true); }, 0); 0')
    await pause(100)
    expect(await closeTime(how)).toBeLessThan(3000)
    await until('its process to end', async () => { try { process.kill(pid, 0); return true } catch { return false } }, (alive) => !alive)
  })

  it.each(['close', 'X', 'page'] as const)('a "Leave site?" guard does not hold it up (%s)', async (how) => {
    await openFile(`<button id="b">x</button><script>addEventListener('beforeunload', (e) => { e.preventDefault(); e.returnValue = 'stay'; alert('stay') }); onpagehide = () => { while (true); }</script>`)
    await click('#b')
    expect(await closeTime(how)).toBeLessThan(3000)
  })

  it('"Leave site?" does not hold up a reload or another page either', async () => {
    await openFile(`<button id="b">x</button><a id="l" href="other.html">l</a><script>window.n = 1; onbeforeunload = (e) => { e.preventDefault(); return 'stay' }</script>`)
    await click('#b')
    await js('window.n = 2; 0')
    await h.run(() => (globalThis as unknown as G).__p.reload())
    expect(await js('window.n')).toBe(1)
    await click('#b')
    await click('#l')
    await until('the other page', url, (u) => u.endsWith('/other.html'))
  })

  it('opening, reloading and closing in any order leaves nothing behind', async () => {
    const r = await h.run(async ({ make, BrowserWindow, sleep }, a) => {
      const p = make({ root: a.root })
      const file = { kind: 'file', rel: 'index.html' } as const
      const slow = { kind: 'server', url: a.slow } as const
      // Closed while opening, while loading, twice, and from many sides at once.
      const first = p.open(file)
      await p.close()
      await first
      const none = BrowserWindow.getAllWindows().length
      for (const wait of [0, 5, 20, 60, 120]) {
        const o = p.open(wait % 40 ? file : slow)
        await sleep(wait)
        await Promise.all([p.close(), p.close()])
        await o
      }
      await p.close()
      // One that may not be opened does not call off the one before it.
      const good = p.open(file)
      const bad = await p.open({ kind: 'file', rel: 'nothing.html' }).then(() => 'opened', () => 'refused')
      await good
      const kept = [bad, p.state().page]
      const many = [p.open(file), p.open(slow), p.reload(), p.open(file), p.close(), p.open(slow), p.open(file)]
      await Promise.all(many)
      const one = { open: p.isOpen, windows: BrowserWindow.getAllWindows().length, page: p.state().page }
      await p.close()
      return { none, kept, one, after: BrowserWindow.getAllWindows().length, open: p.isOpen }
    }, { root: project, slow: `http://localhost:${own}/slow` })
    expect(r).toEqual({ none: 0, kept: ['refused', 'index.html'], one: { open: true, windows: 1, page: 'index.html' }, after: 0, open: false })
  })

  it('a stuck page can be opened again', async () => {
    await openFile('<script>if (!sessionStorage.stuck) { sessionStorage.stuck = 1; setTimeout(() => { while (true); }, 50) }</script><p id="p">fine</p>')
    await pause(200)
    await h.run(() => (globalThis as unknown as G).__p.reload())
    expect(await js('document.getElementById("p").innerText')).toBe('fine')
  })

  it.each(['console.log(1)', 'moveTo(1, 1)', 'document.title = Math.random()', 'theme.content = "#" + Math.random().toString(16).slice(2, 8)'])('nor one that keeps the app busy while it closes: %s', async (code) => {
    await openFile('<meta name="theme-color" id="theme" content="#fff"><p id="p">fine</p>')
    await js(`addEventListener('pagehide', () => { while (true) ${code} }); 0`)
    expect(await closeTime('close')).toBeLessThan(3000)
  })

  it('a page that logged a lot can still save its work when it is closed', async () => {
    const body = `<script>for (let i = 0; i < 300; i++) console.log(i)
      addEventListener('pagehide', () => { console.log('saving'); const t = Date.now(); while (Date.now() - t < 150); for (let i = 0; i < 300; i++) console.log(i); localStorage.work = 'saved' })</script>`
    await openFile(body, 'saves.html')
    await js('delete localStorage.work; 0')
    await h.run(() => (globalThis as unknown as G).__p.close())
    await openFile('x')
    expect(await js('localStorage.work')).toBe('saved')
  })

  it.each(['while (true) moveTo(1, 1)', 'for (let i = 0; ; i++) document.title = i', 'for (let i = 0; ; i++) theme.content = "#" + (100000 + i % 800000)', 'const b = new BroadcastChannel("x"); while (true) b.postMessage(1)', 'for (let i = 0; ; i++) window.name = i', 'while (true) navigator.sendBeacon("http://nobody.invalid/", "a")', 'new Worker(URL.createObjectURL(new Blob([`const b = new BroadcastChannel("x"); while (true) b.postMessage(1)`])))', 'while (true) console.log(1)', 'while (true) console.error("x".repeat(3000))', 'while (true) { Promise.reject(1); alert("x") }'])('a page that never stops does not take the app with it: %s', async (code) => {
    await openFile('<meta name="theme-color" id="theme" content="#fff"><p id="p">fine</p>')
    await js(`addEventListener('pagehide', () => { while (true) alert('no') }); setTimeout(() => { ${code} }, 0); 0`)
    await pause(300)
    const seen = (): Promise<{ problem?: string; memory: number }> => h.run(() => ({ problem: (globalThis as unknown as G).__p.state().problem, memory: Math.round(process.memoryUsage.rss() / 1e6) }))
    if (code.startsWith('new Worker')) {
      // On Windows the app takes a worker's messages in as fast as they come, so there is no pile and nothing to stop:
      // then it has to stay quick and small all the while, with a worker that really is busy.
      const busy = (): Promise<number> => h.run(({ app }) => Math.max(...app.getAppMetrics().filter((m) => m.type === 'Tab').map((m) => m.cpu.cumulativeCPUUsage ?? 0)))
      const [from, before] = [Date.now(), await busy()]
      let now = await seen()
      while (!now.problem && Date.now() - from < 20_000) {
        const asked = Date.now()
        now = await seen()
        if (now.problem) break
        // Where they do pile up, the pile may grow until the app stops the page: that is the other way to end.
        if (Date.now() - from > 12_000) expect({ slow: Date.now() - asked > 2000, big: now.memory > 700 }).toEqual({ slow: false, big: false })
        await pause(100)
      }
      if (now.problem) expect(now.problem).toMatch(/without end/)
      else expect((await busy()) - before).toBeGreaterThan(5)
    } else if (!code.includes('alert')) expect((await until('the reason', seen, (s) => !!s.problem, 45_000)).problem).toMatch(/without end/)
    expect(await closeTime('close')).toBeLessThan(5000)
  })

  it('a quiet page can save its work also when the app itself was held up just before', async () => {
    for (let i = 0; i < 3; i++) {
      await openFile(`<script>addEventListener('pagehide', () => { localStorage.quiet = '${i}' })</script>x`, 'quiet.html')
      await js('delete localStorage.quiet; 0')
      await pause(600)
      await h.run(async () => {
        const hold = (ms: number): void => { const t = Date.now(); while (Date.now() - t < ms); }
        hold(500)
        // Lets the late beat run first, then closes.
        await new Promise((r) => setTimeout(r, 1))
        await (globalThis as unknown as G).__p.close()
      })
      await openFile('x')
      expect(await js('localStorage.quiet')).toBe(String(i))
    }
  })

  it('one whose worker sends messages without end closes soon, time after time', async () => {
    for (let i = 0; i < 4; i++) {
      await openFile('<p id="p">fine</p>')
      await js(`addEventListener('pagehide', () => { while (true) alert('no') }); new Worker(URL.createObjectURL(new Blob(['const b = new BroadcastChannel("x"); while (true) b.postMessage(1)']))); 0`)
      await pause(1200)
      expect(await closeTime('close')).toBeLessThan(5000)
    }
  })

  it('a page that is busy making big files is left alone, also while the app needs memory itself', async () => {
    await openFile('<p id="p">fine</p>')
    await js('window.made = []; const step = () => { const t = Date.now(); while (Date.now() - t < 120); made.push(new Blob([new Uint8Array(12e6).fill(made.length + 1)])); if (made.length < 25) setTimeout(step, 0); }; step(); 0')
    await h.run(() => void ((globalThis as unknown as { __own: Buffer }).__own = Buffer.alloc(300e6, 1)))
    await until('the files', () => js<number>('made.length'), (n) => n === 25, 20_000)
    await h.run(() => void delete (globalThis as unknown as { __own?: Buffer }).__own)
    expect((await state()).problem).toBeUndefined()
    expect(await js('document.getElementById("p").innerText')).toBe('fine')
  })

  it('a crashed page gets a message, and can be opened again', async () => {
    await openFile('<p id="p">fine</p>')
    await h.run(({ main }) => main().webContents.forcefullyCrashRenderer())
    expect((await until('the reason', state, (s) => !!s.problem)).problem).toBe('The page crashed. Press F5 to open it again.')
    await until('the message in the window', shown, (t) => t === 'The page crashed. Press F5 to open it again.')
    await h.run(() => (globalThis as unknown as G).__p.reload())
    expect(await js('document.getElementById("p").innerText')).toBe('fine')
    expect((await state()).problem).toBeUndefined()
  })
})

describe('saved data', () => {
  it('stays with the project: there after closing, and not in another project, check_page or the app itself', async () => {
    const r = await h.run(async ({ make, inPage, session }, a) => {
      const list: unknown[] = []
      const visit = async (root: string, projectKey: string, code: string): Promise<void> => {
        const p = make({ root, projectKey })
        await p.open({ kind: 'file', rel: 'index.html' })
        list.push(await inPage(code))
        await p.close()
      }
      await visit(a.root, 'one', "localStorage.todo = 'milk'")
      await visit(a.root, 'one', 'localStorage.todo')
      await visit(a.root, 'two', 'localStorage.todo ?? null')
      const paths = [session.fromPartition(a.partition).getStoragePath(), session.defaultSession.getStoragePath(), session.fromPartition('check-page').getStoragePath()]
      return { list, apart: new Set(paths).size }
    }, { root: project, partition: 'persist:x' })
    expect(r).toEqual({ list: ['milk', 'milk', null], apart: 3 })
  })

  it('a service worker of a local server does not go on after the window is closed, and reads no file', async () => {
    // In a project of its own: the worker is saved with it.
    await h.run(async ({ make }, a) => {
      const g = globalThis as unknown as G
      await g.__p?.close()
      await (g.__p = make({ root: a.root, projectKey: 'worker' })).open({ kind: 'server', url: a.url })
    }, { root: project, url: `http://localhost:${own}/` })
    await js("navigator.serviceWorker.register('/sw.js').then(() => navigator.serviceWorker.ready).then(() => 1)")
    await until('its first beat', async () => hits.filter((x) => x.url === '/beat').length, (n) => n > 0)
    await until('its try to read a file', async () => hits.some((x) => x.url === '/sw-refused'), (v) => v)
    await h.run(async () => {
      const g = globalThis as unknown as { __p?: PreviewWindow }
      await g.__p!.close()
      delete g.__p
    })
    await pause(200)
    const n = hits.length
    await pause(1000)
    expect(hits.length).toBe(n)
    expect(hits.some((x) => x.url === '/SW-READ-A-FILE')).toBe(false)
  })
})

describe('errors', () => {
  it("collects the page's own errors and missing files, and nothing of the internet's", async () => {
    await openFile(`<script src="http://shop.test:${web}/lib.js"></script><script src="http://shop.test:${web}/ad.js"></script><script src="http://shop.test:${web}/broken.js"></script><script src="http://nobody.invalid/font.js"></script>
      <iframe src="http://shop.test:${web}/frame"></iframe><link rel="stylesheet" href="css/gone%20style.css"><img src="gone.png"><script src=".env"></script><script src="${pathToFileURL(join(base, 'secret.js')).href}"></script>
      <script>
        console.error('first', 'bad\\u202e\\u0007thing'); console.warn('only a warning'); fetch('http://shop.test:${web}/ad.js', { mode: 'no-cors' }); fetch('http://nobody.invalid/').catch(() => {})
        for (let i = 0; i < 3; i++) setTimeout(() => { undefinedThing() }, 10)
        Promise.reject(new Error('nobody caught this'))
        fetch('data.json').catch(() => {})
        self.LIB && console.log('lib is there')
      </script>`)
    await pause(800)
    const s = await state()
    expect(s.problem).toBeUndefined()
    const of = (k: string): [string, number][] => s.errors.filter((e) => e.kind === k).map((e) => [e.message, e.count])
    expect(of('missing').sort()).toEqual([[expect.stringMatching(/^The preview does not give the page the file \.env: its name says/), 1], ['css/gone style.css was not found', expect.any(Number)], ['gone.png was not found', 1]])
    const script = of('script')
    expect(script).toContainEqual(['first bad thing', 1])
    expect(script).toContainEqual(['Uncaught ReferenceError: undefinedThing is not defined', 3])
    expect(script).toContainEqual(['Uncaught (in promise) Error: nobody caught this', 1])
    expect(script.filter(([m]) => /another file of the project \(data\.json\)/.test(m))).toHaveLength(1)
    // A file: address in the page is the page's own mistake: it says so.
    expect(script.filter(([m]) => !/first|undefinedThing|nobody caught|data\.json|Not allowed to load local resource/.test(m))).toEqual([])
    const at = s.errors.find((e) => /undefinedThing/.test(e.message))
    expect(at).toMatchObject({ source: 'page.html' })
    expect(at!.line).toBeGreaterThan(1)
  })

  it('says so when a file is refused, and when the page wants a second window', async () => {
    await openFile('<script src="secrets.js"></script><img src="server.key"><button id="b" onclick="window.open(\'\', \'\', \'width=300\').document.write(1)">x</button>')
    await click('#b')
    const s = await until('the reasons', state, (x) => x.errors.length >= 4)
    expect(s.errors.filter((e) => e.kind === 'missing').map((e) => e.source).sort()).toEqual(['secrets.js', 'server.key'])
    expect(s.errors.filter((e) => e.kind === 'script').map((e) => e.message)).toEqual(expect.arrayContaining([expect.stringMatching(/^The page tried to open an empty window with window\.open\(\) and got null/), expect.stringMatching(/null/)]))
  })

  it('a link that turns out to be a download leaves the list as it is', async () => {
    put('data.zip', 'PK')
    await openFile('<a id="l" href="data.zip">x</a><img src="gone.png"><script>console.error("kept?")</script>')
    const before = (await until('the errors', state, (x) => x.errors.length >= 2)).errors
    // By a script, so that no "Save as" box opens.
    await js('location.href = "data.zip"; 0')
    await pause(500)
    expect((await state()).errors).toEqual(before)
    await openFile('x')
    expect((await state()).errors).toEqual([])
  })

  it('for a server too, and the list starts again with each page', async () => {
    await openServer(`/page/${encodeURIComponent('<img src="/gone.png"><script>fetch("/api/bad"); console.error("one")</script><a id="l" href="/">home</a>')}`)
    const s = await until('the errors', state, (x) => x.errors.length >= 3)
    expect(s.errors.map((e) => e.message).sort()).toEqual(['/api/bad failed with status 500', '/gone.png was not found', 'one'])
    await click('#l')
    await until('the next page', state, (x) => x.page === '/' && !x.loading)
    expect((await state()).errors).toEqual([])
  })

  it('a flood of errors stays small, and does not flood the app with updates', async () => {
    await openFile('x')
    const before = await h.run(({ log }) => log.states.length)
    await js('for (let i = 0; i < 5000; i++) console.error("e" + i + "x".repeat(5000)); 0')
    await pause(700)
    const s = await state()
    expect(s.errors.length).toBe(50)
    expect(JSON.stringify(s).length).toBeLessThan(50_000)
    expect((await h.run(({ log }) => log.states.length)) - before).toBeLessThan(30)
  })

  it('a server that is not running gets a plain message, and Reload tries again', async () => {
    const port = await serve('late', () => ({ body: html('<p id="up">up</p>') }))
    const s = servers.pop()!
    await new Promise((r) => s.close(r))
    await h.run(async ({ make }, a) => {
      const g = globalThis as unknown as G
      g.__p ??= make({ root: a.root })
      await g.__p.open({ kind: 'server', url: a.url })
    }, { root: project, url: `http://localhost:${port}/` })
    expect((await until('the reason', state, (x) => !!x.problem)).problem).toMatch(/server is not answering/)
    await new Promise<void>((r) => s.listen(Number(port), '127.0.0.1', r))
    servers.push(s)
    await h.run(() => (globalThis as unknown as G).__p.reload())
    expect(await js('document.getElementById("up").innerText')).toBe('up')
    expect((await state()).problem).toBeUndefined()
  })
})

describe('when it can not be made safe', () => {
  it('opens nothing and says why', async () => {
    const said = await h.run(async ({ make, session, previewPartition, BrowserWindow }, root) => {
      const errors: string[] = []
      const broken = (key: string, breakIt: (s: Electron.Session) => void): Promise<void> => {
        breakIt(session.fromPartition(previewPartition(key)))
        return make({ root, projectKey: key }).open({ kind: 'file', rel: 'index.html' }).catch((e: Error) => void errors.push(e.message))
      }
      const fail = (): never => {
        throw new Error('no such thing')
      }
      await broken('b1', (s) => (s.setPermissionRequestHandler = fail))
      await broken('b2', (s) => (s.protocol.handle = fail))
      await broken('b3', (s) => Object.defineProperty(s.webRequest, 'onBeforeRequest', { value: fail }))
      return { errors, windows: BrowserWindow.getAllWindows().length }
    }, project)
    expect(said.windows).toBe(0)
    expect(said.errors).toEqual(Array(3).fill('The preview could not be opened safely (no such thing), so the page was not opened. You can open it in your browser instead.'))
  })

  it('refuses pages that are not the app', async () => {
    const said = await h.run(async ({ make, BrowserWindow }, root) => {
      const p = make({ root })
      const errors: string[] = []
      for (const t of [{ kind: 'server', url: 'https://example.com/' }, { kind: 'server', url: 'file:///etc/passwd' }, { kind: 'file', rel: '../secret.html' }, { kind: 'file', rel: 'nothing.html' }, { kind: 'file', rel: 'notes.txt' }] as const) await p.open(t).catch((e: Error) => void errors.push(e.message))
      return { errors, windows: BrowserWindow.getAllWindows().length }
    }, project)
    expect(said.windows).toBe(0)
    expect(said.errors).toHaveLength(5)
  })
})
