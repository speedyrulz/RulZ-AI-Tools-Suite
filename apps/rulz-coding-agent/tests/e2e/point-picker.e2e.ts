// "Point" in a real Electron: the preview window of previewDriver.ts with the picker on its debugger. On Linux the tests
// need a screen (xvfb-run). Clicks go through the protocol: sendInputEvent hands them to the page's own process and never
// to that of a frame.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { build } from 'esbuild'
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { startPreviewHarness, type PreviewHarness } from '../helpers/previewHarness'
import type { PreviewWindow } from '../../src/main/project/previewWindow'
import type { PickResult, PointPicker } from '../../src/main/project/pointPicker'
import type { PointedElement } from '../../src/shared/pointed'

const base = mkdtempSync(join(tmpdir(), 'rulz-point-'))
const project = join(base, 'Shop')
let h: PreviewHarness
const servers: Server[] = []
let port = 0
let otherPort = 0

type Told = { ok: true; element: PointedElement; picture: { mime: string; width: number; height: number; png: string } | null } | { ok: false; why: string }
type G = { __p: PreviewWindow; __pick: PointPicker; __result: Promise<PickResult>; __states: string[] }

const style = 'body{margin:0;font:16px sans-serif}button{border:0}#buy,.at{position:absolute}'
const PAGE = `<!doctype html><meta charset="utf-8"><title>Shop</title><style>${style}</style>
<h1 class="title" style="margin:0;height:40px">Fruit shop</h1>
<button id="buy" onclick="clicks++" style="left:100px;top:100px;width:160px;height:40px;background:#00ff00"><svg id="icon" width="20" height="20"><path d="M0 0h20v20h-20z" fill="#0000ff"/></svg> Buy <b>apples</b></button>
<a class="card at" href="other.html" style="left:300px;top:100px;width:200px;height:120px"><h3 style="margin:0;height:30px">Pears</h3><p>Sweet ones</p></a>
<i class="pic at" style="left:20px;top:100px;width:40px;height:40px"></i><style>.pic::before{content:"";display:block;width:40px;height:40px;background:#f0f}</style>
<shop-card class="at" style="left:100px;top:250px"></shop-card>
<iframe class="at" id="same" src="inside.html" style="left:100px;top:320px;width:200px;height:80px;border:5px solid #000"></iframe>
<iframe class="at" id="boxed" sandbox="allow-scripts" srcdoc="<body style='margin:0'><button class='far' style='width:150px;height:50px;background:#0ff'>Sandboxed</button>" style="left:350px;top:320px;width:200px;height:80px;border:5px solid #000"></iframe>
<iframe class="at" id="ad" src="http://ads.test:PORT/ad.html" style="left:600px;top:320px;width:200px;height:80px;border:0"></iframe>
<iframe class="at" id="own" sandbox="allow-scripts" src="inside.html" style="left:600px;top:200px;width:200px;height:80px;border:0"></iframe>
<div id="note" class="at" contenteditable style="left:550px;top:20px;width:200px;height:40px">TYPED <b>NOTE</b></div>
<ul class="at" style="left:100px;top:430px;margin:0;padding:0;list-style:none"><li style="height:30px;width:100px">One</li><li style="height:30px">Two</li></ul>
<label for="mail" class="at" style="left:300px;top:420px">Email</label><input id="mail" name="email" class="at" style="left:300px;top:450px;width:150px;height:20px" value="DEFAULT-VALUE" data-value="COPIED">
<input id="pw" type="password" class="at" style="left:500px;top:450px;width:150px;height:20px">
<form id="form" class="at" style="left:100px;top:520px;width:200px;height:40px;background:#ff0"><input name="parentNode" style="width:10px"><input name="attributes" style="width:10px"><input name="localName" style="width:10px"></form>
<div style="position:absolute;top:0;height:3000px;width:1px"></div>
<div class="low" style="position:absolute;top:1500px;left:50px;width:300px;height:100px;background:#ff8000">Far down</div>
<script>
var clicks = 0, events = 0
for (const t of ['mousedown', 'mouseup', 'click', 'pointerdown', 'mousemove']) addEventListener(t, (e) => { events++; e.preventDefault(); e.stopImmediatePropagation() }, true)
document.querySelector('shop-card').attachShadow({ mode: 'closed' }).innerHTML = '<button class="add" style="width:120px;height:40px;background:#f00">Add</button>'
</script>`

/** A form without a handler: its fields go into the address, and the page's links repeat that. */
const ASK = `<!doctype html><meta charset="utf-8"><style>${style}</style>
<form><input name="email"><input name="q"><input name="n"><button id="send">Send</button></form>
<nav id="nav" class="at" style="left:0;top:100px;width:300px;height:40px"><a id="self">Again</a> <a class="next">Next</a></nav>
<a class="at" style="left:0;top:200px;width:100px;height:30px;background:#eee">Alone</a><a class="at" href="?page=2" style="left:0;top:300px;width:100px;height:30px">Two</a>
<form class="at" id="more" style="left:0;top:400px;width:300px;height:40px;background:#eee"></form>
<div class="at box" style="left:400px;top:0;width:200px;height:200px"><iframe id="in" sandbox="allow-scripts" style="border:0;width:200px;height:100px"></iframe></div>
<script>
const links = document.querySelectorAll('a')
links[0].href = location.href + '&page=2'
links[1].href = 'other.html?back=' + encodeURIComponent(location.pathname + location.search)
links[2].href = location.search + '#x'
document.getElementById('more').action = location.href
document.getElementById('nav').append(' ' + location.href)
document.getElementById('in').srcdoc = '<body style="margin:0"><a style="display:block;height:50px" href="other.html' + location.search.replace(/"/g, '') + '">Inside</a>'
</script>`

const FIELDS = `<!doctype html><meta charset="utf-8"><style>${style}</style>
<button class="at" id="near" style="z-index:1;left:640px;top:20px;width:100px;height:22px">Near</button>
<div class="at" id="line" contenteditable style="left:500px;top:20px;width:40px;height:20px;white-space:nowrap">something TYPED that goes far out of its own box</div>
<button class="at" id="under" style="left:20px;top:100px;width:100px;height:22px">Under</button><input class="at" id="long" style="left:20px;top:20px;width:60px;height:20px">
<iframe class="at" id="small" src="small.html" style="left:20px;top:200px;width:1000px;height:400px;border:0;transform:scale(.25);transform-origin:0 0"></iframe>
<iframe class="at" id="apart" sandbox="allow-scripts" src="small.html" style="left:320px;top:200px;width:1000px;height:400px;border:0;transform:scale(.25);transform-origin:0 0"></iframe>
<button class="at" id="by" style="left:20px;top:400px;width:100px;height:22px">By</button>
<select class="at" id="one" style="left:130px;top:400px;width:100px"><option disabled>Choose<option>A<option>B</select>
<div id="tail" style="position:absolute;top:0;height:3000px;width:1px"></div>`

/** Everything our functions would use, replaced by the page. */
const LIES = `<script>
const lie = () => { window.asked = (window.asked || 0) + 1; return 'LIE' }
for (const C of [Node, Element, Document, HTMLElement, NamedNodeMap, Attr, NodeList, ShadowRoot, DOMRectReadOnly]) for (const k of Object.getOwnPropertyNames(C.prototype)) {
  const d = Object.getOwnPropertyDescriptor(C.prototype, k)
  if (k === 'constructor' || !d.configurable) continue
  if (d.get) Object.defineProperty(C.prototype, k, { get: lie, configurable: true })
  else if (typeof d.value === 'function') C.prototype[k] = lie
}
String.prototype.slice = RegExp.prototype.test = Array.prototype.push = Object.getOwnPropertyDescriptor = lie
</script>`

beforeAll(async () => {
  const serve = async (): Promise<number> => {
    const web = createServer((req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/html' })
      const other = /other=(\d+)/.exec(req.url!)?.[1]
      res.end(
        other
          ? `<!doctype html><body style="margin:0"><iframe id="near" src="http://localhost:${other}/ad.html" style="position:absolute;left:100px;top:100px;width:200px;height:80px;border:0"></iframe>`
          : '<body style="margin:0"><button style="width:200px;height:80px;background:#808080;border:0">AD TEXT</button>'
      )
    })
    servers.push(web)
    await new Promise<void>((r) => web.listen(0, '127.0.0.1', r))
    return (web.address() as AddressInfo).port
  }
  port = await serve()
  otherPort = await serve()
  mkdirSync(project, { recursive: true })
  const put = (name: string, text: string): void => writeFileSync(join(project, name), text)
  put('index.html', PAGE.replace('PORT', String(port)))
  put('lies.html', PAGE.replace('PORT', String(port)) + LIES)
  put('ask.html', ASK)
  put('fields.html', FIELDS)
  put('small.html', `<!doctype html><style>${style}</style><button id="go" class="at" style="left:0;top:0;width:200px;height:60px">Go</button><input id="f" class="at" style="left:0;top:100px;width:300px;height:60px">`)
  put('other.html', '<!doctype html><h1>Other</h1>')
  put('inside.html', `<!doctype html><style>${style}</style><button class="in" style="width:150px;height:50px;background:#008000">In a frame</button>`)
  const file = join(base, 'picker.cjs')
  await build({
    entryPoints: [resolve(__dirname, '../../src/main/project/pointPicker.ts')],
    bundle: true,
    platform: 'node',
    format: 'cjs',
    outfile: file,
    alias: { '@shared': resolve(__dirname, '../../src/shared') },
    logLevel: 'silent'
  })
  h = await startPreviewHarness(base)
  await h.run(({ make }, a) => {
    const g = globalThis as unknown as G
    g.__p = make({ root: a.root })
    ;(globalThis as unknown as { __file: string }).__file = a.file
  }, { root: project, file })
}, 60_000)

afterAll(async () => {
  await h?.stop()
  for (const s of servers) s.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 5 })
})

async function open(rel: string, zoom = 1): Promise<void> {
  await h.run(async ({ main, sleep }, a) => {
    const g = globalThis as unknown as G
    g.__pick?.dispose()
    await g.__p.open({ kind: 'file', rel: a.rel })
    const wc = main().webContents
    main().setContentSize(1000, 700)
    wc.setZoomFactor(a.zoom)
    const { PointPicker: Picker } = process.getBuiltinModule('node:module').createRequire((globalThis as unknown as { __file: string }).__file)((globalThis as unknown as { __file: string }).__file) as { PointPicker: typeof PointPicker }
    g.__states = []
    g.__pick = new Picker(wc.debugger, { capture: (r) => wc.capturePage(r), pageName: (url) => new URL(url).pathname.slice(1), onState: (s) => void g.__states.push(s) })
    await sleep(300)
  }, { rel, zoom })
}
beforeEach(() => open('index.html'))

const start = (): Promise<void> =>
  h.run(async ({ until, sleep }) => {
    const g = globalThis as unknown as G
    g.__result = g.__pick.start()
    await until('the picking to begin', () => g.__pick.state === 'picking')
    // The frames join a moment later.
    await sleep(250)
  })
/** In CSS pixels of the page, like a real mouse. */
const clickAt = (x: number, y: number): Promise<void> =>
  h.run(async ({ main, sleep }, at) => {
    const send = main().webContents.debugger.sendCommand.bind(main().webContents.debugger)
    for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) {
      await send('Input.dispatchMouseEvent', { type, ...at, button: type === 'mouseMoved' ? 'none' : 'left', clickCount: type === 'mouseMoved' ? 0 : 1 })
      await sleep(80)
    }
  }, { x, y })
const result = (): Promise<Told> =>
  h.run(async () => {
    const r = await (globalThis as unknown as G).__result
    return r.ok ? { ...r, picture: r.picture && { mime: r.picture.mime, width: r.picture.width, height: r.picture.height, png: r.picture.data.toString('base64') } } : r
  })
async function pick(x: number, y: number): Promise<Extract<Told, { ok: true }>> {
  await start()
  await clickAt(x, y)
  const r = await result()
  if (!r.ok) throw new Error(`nothing picked: ${r.why}`)
  return r
}
const js = <T>(code: string): Promise<T> => h.run(({ inPage }, c) => inPage(c) as Promise<T>, code)
/** Colours (red, green, blue) of the picture at places given as parts of its width and height. */
const colours = (png: string, at: [number, number][]): Promise<number[][]> =>
  h.run((_t, a) => {
    const { nativeImage } = process.getBuiltinModule('node:module').createRequire((globalThis as unknown as { __file: string }).__file)('electron') as typeof import('electron')
    const image = nativeImage.createFromBuffer(Buffer.from(a.png, 'base64'))
    const { width, height } = image.getSize()
    const bits = image.toBitmap()
    return a.at.map(([x, y]) => {
      const i = (Math.floor(y * height) * width + Math.floor(x * width)) * 4
      return [bits[i + 2]!, bits[i + 1]!, bits[i]!]
    })
  }, { png, at })
/** A click reaches the page again, and the picker has let go. */
async function pageIsFree(): Promise<void> {
  const before = await js<number>('events')
  await clickAt(700, 600)
  expect(await js<number>('events')).toBeGreaterThan(before)
  expect(await h.run(() => (globalThis as unknown as G).__pick.state)).toBe('off')
}

describe('what a click gives', () => {
  it('the button for the icon and the words in it, and the page notices nothing', async () => {
    const r = await pick(118, 120)
    expect(r.element).toMatchObject({
      page: 'index.html',
      path: '/index.html',
      tag: 'button',
      label: 'Button "Buy apples"',
      text: 'Buy apples',
      selector: '#buy',
      size: { width: 160, height: 40 },
      position: { x: 100, y: 100 },
      hints: { id: 'buy' }
    })
    expect(r.element.html).toMatch(/^<button id="buy" onclick="clicks\+\+" .*Buy <b>apples<\/b><\/button>$/)
    expect((await pick(200, 120)).element.selector).toBe('#buy')
    expect(await js('[clicks, events]')).toEqual([0, 0])
    expect(await h.run(() => (globalThis as unknown as G).__states)).toEqual(['starting', 'picking', 'reading', 'ending', 'off', 'starting', 'picking', 'reading', 'ending', 'off'])
    await pageIsFree()
  })

  it('a heading, also in a card that is a link', async () => {
    expect((await pick(30, 20)).element).toMatchObject({ tag: 'h1', label: 'Heading "Fruit shop"', selector: 'h1.title' })
    expect((await pick(320, 110)).element).toMatchObject({ tag: 'h3', label: 'Heading "Pears"', selector: 'h3' })
  })

  it('an icon that a style sheet draws', async () => {
    expect((await pick(40, 120)).element).toMatchObject({ tag: 'i', selector: 'i.pic', label: 'Icon' })
  })

  it('one of several alike, by its place', async () => {
    const { element } = await pick(110, 470)
    expect(element).toMatchObject({ tag: 'li', text: 'Two' })
    expect(element.ambiguous).toBeUndefined()
    expect(await js(`[...document.querySelectorAll(${JSON.stringify(element.selector)})].map((e) => e.textContent)`)).toEqual(['Two'])
  })

  it('a part of a closed shadow root', async () => {
    const r = await pick(150, 270)
    expect(r.element).toMatchObject({ tag: 'button', text: 'Add', selector: 'button.add', inside: [{ kind: 'shadow', selector: 'shop-card' }] })
    expect(await colours(r.picture!.png, [[0.5, 0.2]])).toEqual([[255, 0, 0]])
  })

  it('a part of a frame with a page of the project, with that page', async () => {
    const r = await pick(115, 340)
    expect(r.element).toMatchObject({ page: 'index.html', tag: 'button', selector: 'button.in', inside: [{ kind: 'frame', selector: '#same', page: '/inside.html' }] })
    expect(await colours(r.picture!.png, [[0.5, 0.2]])).toEqual([[0, 128, 0]])
  })

  it('a part of a sandboxed frame, which has a process of its own', async () => {
    const r = await pick(370, 340)
    expect(r.element).toMatchObject({ tag: 'button', text: 'Sandboxed', selector: 'button.far', inside: [{ kind: 'frame', selector: '#boxed' }] })
    expect(await colours(r.picture!.png, [[0.5, 0.2]])).toEqual([[0, 255, 255]])
    await pageIsFree()
  })

  it('a part of a sandboxed frame with a page of the project', async () => {
    expect((await pick(620, 220)).element).toMatchObject({ selector: 'button.in', inside: [{ kind: 'frame', selector: '#own', page: '/inside.html' }] })
  })

  it('the whole frame when its page is from elsewhere', async () => {
    const r = await pick(700, 360)
    expect(r.element).toMatchObject({ tag: 'iframe', selector: '#ad', label: 'Embedded page', text: '' })
    expect(JSON.stringify(r.element)).not.toContain('AD TEXT')
    expect(r.element.inside).toBeUndefined()
    // Something may be typed in it, and that can't be seen from here.
    expect(r.picture).toBeNull()
  })

  it('the whole frame too when the other page shares the process (another port of this computer)', async () => {
    await h.run(async ({ main, sleep }, url) => {
      const g = globalThis as unknown as G
      await g.__p.open({ kind: 'server', url })
      main().webContents.setZoomFactor(1)
      await sleep(300)
    }, `http://localhost:${port}/outer?other=${otherPort}`)
    const r = await pick(120, 120)
    expect(r.element).toMatchObject({ path: '/outer?other=…', tag: 'iframe', selector: '#near' })
    expect(JSON.stringify(r.element)).not.toContain('AD TEXT')
    expect(r.picture).toBeNull()
  })

  it('an element of a very large page that never rests, soon', async () => {
    await js(`{
      const all = document.createDocumentFragment()
      for (let i = 0; i < 100000; i++) all.append(Object.assign(document.createElement('p'), { textContent: 'line ' + i, className: 'x y z' }))
      document.body.append(all)
      setInterval(() => { document.body.append('x'); document.getElementById('buy').title = 'x'.repeat(5000000) + Math.random() }, 20)
    } 1`)
    const at = Date.now()
    const { element } = await pick(200, 120)
    expect(element.selector).toBe('#buy')
    expect(JSON.stringify(element).length).toBeLessThan(3000)
    expect(Date.now() - at).toBeLessThan(6000)
  })

  it('a field without what is in it', async () => {
    await js("document.getElementById('mail').value = 'TYPED-MAIL'; document.getElementById('mail').setAttribute('value', 'TYPED-MAIL'); document.getElementById('pw').value = 'TYPED-PASSWORD'; 1")
    const mail = (await pick(350, 460)).element
    expect(mail).toMatchObject({ tag: 'input', selector: '#mail', label: 'Text box "Email"', text: '' })
    const note = (await pick(560, 30)).element
    expect(note.selector).toMatch(/^#note/)
    const pw = (await pick(550, 460)).element
    expect(pw).toMatchObject({ label: 'Password field', selector: '#pw' })
    expect(JSON.stringify([mail, note, pw])).not.toMatch(/TYPED|DEFAULT|COPIED/)
  })

  it('a field without what a script copied to its other words', async () => {
    await js("{ const f = document.getElementById('mail'); f.title = f.alt = 'TYPED-MAIL'; document.querySelector('label').remove() } 1")
    const { element } = await pick(350, 460)
    expect(element).toMatchObject({ selector: '#mail', label: 'Text box' })
    expect(JSON.stringify(element)).not.toContain('TYPED')
  })

  it('a drop-down list without the choice', async () => {
    await js(`document.body.insertAdjacentHTML('beforeend', '<select id="list" class="at" style="left:700px;top:450px;width:80px"></select>'); {
      const button = document.createElement('button'), list = document.getElementById('list')
      button.append(document.createElement('selectedcontent'))
      list.append(button, new Option('-'), new Option('CHOSEN'))
      list.selectedIndex = 1
    } 1`)
    const { element, picture } = await pick(720, 455)
    expect(element.selector).toBe('#list')
    expect(element.html.match(/CHOSEN/g)).toEqual(element.html.includes('<option>CHOSEN') ? ['CHOSEN'] : null)
    expect(picture).toBeNull()
  })

  it('the page without what a form put into its address', async () => {
    await open('ask.html')
    await js("{ const [mail, q, n] = document.querySelectorAll('input'); mail.value = 'Ann+x@example.com'; q.value = 'My \u00e9\\'s \"secret\" word'; n.value = '7'; document.getElementById('send').click() } 1").catch(() => undefined)
    await h.run(({ sleep }) => sleep(800))
    expect(await js('location.search')).toContain('Ann')
    const all: PointedElement[] = []
    for (const [x, y] of [[250, 105], [15, 110], [70, 110], [50, 215], [200, 420], [450, 20], [450, 150]]) all.push((await pick(x!, y!)).element)
    expect(all.map((e) => e.path)).toEqual(all.map(() => '/ask.html?email=…&q=…&n=…'))
    expect(all.map((e) => e.page)).toEqual(all.map(() => 'ask.html'))
    expect(JSON.stringify(all)).not.toMatch(/ann|example\.com|secret|word|n=7/i)
    expect(all.map((e) => e.tag)).toEqual(['nav', 'a', 'a', 'a', 'form', 'a', 'div'])
    expect(all[1]!.html).toMatch(/href="[^"]*\/ask\.html\?email=…&amp;q=…&amp;n=…&amp;page=2"/)
    // Another way to find it, and it does.
    expect(all[3]!.ambiguous).toBeUndefined()
    expect(await js(`[...document.querySelectorAll(${JSON.stringify(all[3]!.selector)})].map((e) => e.textContent)`)).toEqual(['Alone'])
    // A link of the page's own stays.
    expect((await pick(20, 310)).element).toMatchObject({ selector: 'a[href="?page=2"]', html: expect.stringContaining('href="?page=2"') })
  })

  it('a form whose fields cover its own properties', async () => {
    expect((await pick(280, 550)).element).toMatchObject({ tag: 'form', selector: '#form', size: { width: 200, height: 40 } })
  })

  it('the truth on a page that replaced the functions of the DOM', async () => {
    await open('lies.html')
    const r = await pick(118, 120)
    expect(r.element).toMatchObject({ tag: 'button', selector: '#buy', text: 'Buy apples', size: { width: 160, height: 40 } })
    expect((await pick(150, 270)).element).toMatchObject({ selector: 'button.add', inside: [{ kind: 'shadow', selector: 'shop-card' }] })
    expect(await js('[window.asked ?? 0, clicks, events]')).toEqual([0, 0, 0])
  })
})

describe('the picture', () => {
  it('shows the element with a little around it, without the mark', async () => {
    const { picture } = await pick(200, 120)
    expect(picture).toMatchObject({ mime: 'image/png' })
    const scale = await h.run(({ main }) => main().webContents.executeJavaScript('devicePixelRatio') as Promise<number>)
    expect([picture!.width / scale, picture!.height / scale].map(Math.round)).toEqual([176, 56])
    expect(await colours(picture!.png, [[0.01, 0.05], [0.06, 0.2], [0.94, 0.8], [0.99, 0.95]])).toEqual([[255, 255, 255], [0, 255, 0], [0, 255, 0], [255, 255, 255]])
  })

  it.each([0.5, 1.5, 2])('is right on a page zoomed to %d', async (zoom) => {
    await open('index.html', zoom)
    const { picture, element } = await pick(200, 120)
    expect(element).toMatchObject({ selector: '#buy', size: { width: 160, height: 40 } })
    expect(await colours(picture!.png, [[0.5, 0.25], [0.01, 0.05]])).toEqual([[0, 255, 0], [255, 255, 255]])
  })

  it('is right on a scrolled page', async () => {
    await js('scrollTo(0, 1450), 1')
    const { picture, element } = await pick(200, 100)
    expect(element).toMatchObject({ selector: 'div.low', position: { x: 50, y: 1500 } })
    expect(await colours(picture!.png, [[0.5, 0.8], [0.01, 0.05]])).toEqual([[255, 128, 0], [255, 255, 255]])
  })

  it('is not taken when something typed would be in it', async () => {
    await js("document.getElementById('mail').value = ''; 1")
    expect((await pick(350, 460)).picture).not.toBeNull()
    await js("document.getElementById('mail').value = 'TYPED-MAIL'; 1")
    const mail = await pick(350, 460)
    expect(mail.element.selector).toBe('#mail')
    expect(mail.picture).toBeNull()
    expect((await pick(560, 30)).picture).toBeNull()
    // Next to it is as good as in it.
    await js("document.getElementById('mail').style.cssText = 'left:270px;top:110px;width:60px;height:20px'; 1")
    expect((await pick(120, 120)).picture).toBeNull()
    await js("document.getElementById('mail').style.left = '700px'; 1")
    expect((await pick(120, 120)).picture).not.toBeNull()
    // In a frame, and in a frame that can't be looked into.
    expect((await pick(105, 322)).picture).not.toBeNull()
    await js("document.getElementById('same').contentDocument.body.insertAdjacentHTML('beforeend', '<input value=x>'); 1")
    expect((await pick(105, 322)).picture).toBeNull()
    expect((await pick(650, 350)).picture).toBeNull()
  })

  it('is not taken when typed text runs out of its box', async () => {
    await open('fields.html')
    expect((await pick(690, 30)).picture).toBeNull()
    await js("document.getElementById('line').style.overflow = 'hidden'; 1")
    expect((await pick(690, 30)).picture).not.toBeNull()
    await js("document.getElementById('line').style.cssText += ';overflow:visible;height:0'; 1")
    expect((await pick(690, 30)).picture).toBeNull()
    // A field keeps its text to itself.
    await js("document.getElementById('long').value = 'TYPED '.repeat(100); 1")
    expect((await pick(60, 110)).picture).not.toBeNull()
  })

  it('is not taken with a field near the part in a frame that is shown small', async () => {
    await open('fields.html')
    const small = await pick(25, 205)
    expect(small.element).toMatchObject({ selector: '#go', inside: [{ selector: '#small' }] })
    expect(small.picture).not.toBeNull()
    await js("document.getElementById('small').contentDocument.getElementById('f').value = 'TYPED'; 1")
    expect((await pick(25, 205)).picture).toBeNull()
    // Where the part is can't be told: in a frame with a process of its own, and with the zoom of a style sheet.
    const apart = await pick(325, 205)
    expect(apart.element).toMatchObject({ selector: '#go', inside: [{ selector: '#apart' }] })
    expect(apart.picture).toBeNull()
    await js("document.getElementById('small').contentDocument.getElementById('f').value = ''; document.getElementById('small').style.cssText = 'left:20px;top:200px;width:500px;height:400px;border:0;zoom:.5'; 1")
    const zoomed = await pick(20, 105)
    expect(zoomed.element).toMatchObject({ selector: '#go', inside: [{ selector: '#small' }] })
    expect(zoomed.picture).toBeNull()
  })

  it('is not taken with a choice in it that was made', async () => {
    await open('fields.html')
    const by = async (): Promise<boolean> => (await pick(60, 410)).picture !== null
    const list = (code: string): Promise<unknown> => js(`{ const s = document.getElementById('one'); ${code} } 1`)
    expect(await by()).toBe(true)
    await list('s.selectedIndex = 2')
    expect(await by()).toBe(false)
    await list('s.options[2].defaultSelected = true')
    expect(await by()).toBe(true)
    await list("s.innerHTML = '<option>A<option selected>B<option>C'; s.multiple = true")
    expect(await by()).toBe(true)
    await list('s.options[0].selected = true')
    expect(await by()).toBe(false)
    // What the page is set to, not what is typed.
    await list("s.outerHTML = '<span class=at style=\"left:130px;top:400px\"><input type=checkbox><input type=radio><input type=range><input type=color></span>'")
    await js("{ const f = document.querySelectorAll('span input'); f[0].checked = f[1].checked = true; f[2].value = 9; f[3].value = '#ff0000' } 1")
    expect(await by()).toBe(true)
  })

  it('is dropped when the page scrolled while it was taken', async () => {
    await h.run(({ main }) => {
      const o = (globalThis as unknown as { __pick: { options: { capture: (r: Electron.Rectangle) => Promise<unknown> } } }).__pick.options
      const take = o.capture
      o.capture = async (r) => {
        await main().webContents.mainFrame.executeJavaScript('scrollTo(0, 30), 1')
        return take(r)
      }
    })
    expect(await pick(200, 120)).toMatchObject({ element: { selector: '#buy' }, picture: null })
    // It is there already now.
    expect((await pick(200, 90)).picture).not.toBeNull()
  })

  it('is small for a large part', async () => {
    // Nothing typed, and nothing that might be.
    await js("for (const e of document.querySelectorAll('#mail, #note, #ad, #boxed, #own')) e.remove(); 1")
    const { picture, element } = await pick(850, 600)
    expect(element.tag).toMatch(/^(html|body)$/)
    expect(Math.max(picture!.width, picture!.height)).toBeLessThanOrEqual(800)
  })
})

describe('the end of a pick', () => {
  it('Escape', async () => {
    await start()
    await h.run(({ main }) => {
      main().webContents.focus()
      main().webContents.sendInputEvent({ type: 'keyDown', keyCode: 'Escape' })
    })
    expect(await result()).toEqual({ ok: false, why: 'cancelled' })
    await pageIsFree()
  })

  it('cancel, and a new pick at once', async () => {
    await start()
    const [first, again] = await h.run(async () => {
      const g = globalThis as unknown as G
      const first = g.__result
      const busy = await g.__pick.start()
      g.__pick.cancel()
      g.__result = g.__pick.start()
      return [await first, busy]
    })
    expect([first, again]).toEqual([{ ok: false, why: 'cancelled' }, { ok: false, why: 'busy' }])
    await clickAt(200, 120)
    expect(await result()).toMatchObject({ ok: true, element: { selector: '#buy' } })
    await pageIsFree()
  })

  it('soon, also with frames that have a process of their own', async () => {
    await start()
    const waited = await h.run(async () => {
      const g = globalThis as unknown as G
      const at = Date.now()
      g.__pick.cancel()
      await g.__result
      return Date.now() - at
    })
    expect(waited).toBeLessThan(500)
    await pageIsFree()
    await start()
    await clickAt(370, 340)
    expect(await result()).toMatchObject({ ok: true, element: { selector: 'button.far' } })
    await pageIsFree()
  })

  it('a reload', async () => {
    await start()
    await h.run(() => (globalThis as unknown as G).__p.reload())
    expect(await result()).toEqual({ ok: false, why: 'navigated' })
    await pageIsFree()
  })

  it('a crash: the page that comes next is not in the picking mode', async () => {
    await start()
    await h.run(({ main }) => main().webContents.forcefullyCrashRenderer())
    expect(await result()).toEqual({ ok: false, why: 'crashed' })
    await h.run(async ({ sleep }) => {
      await (globalThis as unknown as G).__p.reload()
      await sleep(300)
    })
    await pageIsFree()
    expect((await pick(200, 120)).element.selector).toBe('#buy')
  })

  it('a page that hangs: the pick ends, and the mode when the page goes on', async () => {
    await start()
    await h.run(({ main }) => void main().webContents.mainFrame.executeJavaScript('const end = Date.now() + 4000; while (Date.now() < end); 1'))
    const waited = await h.run(async () => {
      const g = globalThis as unknown as G
      const at = Date.now()
      g.__pick.cancel()
      await g.__result
      return Date.now() - at
    })
    expect(waited).toBeLessThan(2500)
    await new Promise((r) => setTimeout(r, 4000))
    await pageIsFree()
  })

  it('the window closes', async () => {
    await start()
    await h.run(() => (globalThis as unknown as G).__p.close())
    expect(await result()).toEqual({ ok: false, why: 'closed' })
    expect(await h.run(({ log }) => log.rejections)).toEqual([])
  })
})
