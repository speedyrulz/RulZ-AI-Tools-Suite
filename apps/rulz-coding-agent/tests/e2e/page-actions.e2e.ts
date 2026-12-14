// check_page's steps in a real hidden Electron window: clicking, typing into a real React app, pop-ups,
// several buttons with one label, a covered button, links, data sent to the internet, Enter in a form,
// reload, and the "Add to cart does nothing" case. pageWindow.ts is bundled on its own and driven from a
// tiny Electron main script, so these run without the app's UI or a model.
import { createServer, type Server } from 'node:http'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { build } from 'esbuild'
import { _electron as electron, type ElectronApplication } from 'playwright-core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { formatPageReport, pageCheckFailed, type PageAction, type PageReport, type PageTarget } from '../../src/main/agent/pageCheck'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-page-actions-'))
const project = join(base, 'Shop App')
let app: ElectronApplication
let server: Server
let origin = ''
const posted: { url: string; body: string }[] = []

const fileTarget = (name: string): PageTarget => ({ url: pathToFileURL(join(project, name)).href, allowedPrefix: `${pathToFileURL(project).href}/` })
const httpTarget = (path: string): PageTarget => ({ url: `${origin}${path}`, allowedPrefix: `${origin}/` })

async function check(target: PageTarget, actions: PageAction[] = []): Promise<PageReport> {
  return app.evaluate(
    async ({ app: electronApp }, arg) => {
      await electronApp.whenReady()
      const run = (globalThis as unknown as { __checkPage: (t: unknown, w: number, s: undefined, a: unknown) => Promise<unknown> }).__checkPage
      return run(arg.target, 0, undefined, arg.actions)
    },
    { target, actions }
  ) as Promise<PageReport>
}

const page = (name: string, html: string): void => writeFileSync(join(project, name), `<!doctype html><meta charset="utf-8">${html}`)

beforeAll(async () => {
  mkdirSync(project, { recursive: true })
  // The hidden-window code, bundled for Electron's main process.
  await build({
    entryPoints: [join(appRoot, 'src/main/project/pageWindow.ts')],
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node22',
    external: ['electron'],
    outfile: join(base, 'pageWindow.cjs'),
    logLevel: 'silent'
  })
  // A real React app (React has no browser build of its own any more, so it is bundled here, offline).
  await build({
    stdin: {
      contents: `
        import React, { useState } from 'react'
        import { createRoot } from 'react-dom/client'
        function App() {
          const [text, setText] = useState('')
          const [items, setItems] = useState([])
          return React.createElement('div', null,
            React.createElement('input', { placeholder: 'New item', value: text, onChange: (e) => setText(e.target.value) }),
            React.createElement('button', { onClick: () => { setItems([...items, text]); setText('') } }, 'Add'),
            React.createElement('ul', null, items.map((t, i) => React.createElement('li', { key: i }, 'Item: ' + t))))
        }
        createRoot(document.getElementById('root')).render(React.createElement(App))`,
      resolveDir: appRoot,
      loader: 'js'
    },
    bundle: true,
    format: 'iife',
    define: { 'process.env.NODE_ENV': '"production"' },
    outfile: join(project, 'react-app.js'),
    logLevel: 'silent'
  })
  writeFileSync(
    join(base, 'driver.cjs'),
    "const { app } = require('electron')\napp.on('window-all-closed', () => {})\nglobalThis.__checkPage = require('./pageWindow.cjs').checkPageInWindow\n"
  )

  page('react.html', '<title>List</title><div id="root"></div><script src="react-app.js"></script>')
  page(
    'cart.html',
    '<title>Shop</title><h1>Fruit shop</h1><p id="count">Cart: 0</p><button id="add">Add to cart</button>' +
      "<script>let n = 0; document.querySelector('#add').addEventListener('click', () => { n++; document.querySelector('#count').textContent = 'Cart: ' + n })</script>"
  )
  page('broken-cart.html', '<title>Shop</title><h1>Fruit shop</h1><p>Cart: 0</p><button>Add to cart</button>')
  page(
    'list.html',
    '<title>List</title><ul id="list"></ul><script>' +
      "for (const item of ['Buy milk', 'Buy bread', 'Buy jam']) {" +
      "  const li = document.createElement('li'); li.innerHTML = '<span></span> <button>Delete</button>'; li.querySelector('span').textContent = item;" +
      "  li.querySelector('button').onclick = () => { if (confirm('Delete ' + item + '?')) li.remove() }; document.querySelector('#list').append(li) }" +
      "alert('Welcome to your list')</script>"
  )
  page(
    'overlay.html',
    '<title>Pay</title><button>Pay now</button><div id="cookies" style="position:fixed;inset:0;background:#0008">Accept cookies</div>' +
      "<button disabled>Later</button><script>document.querySelector('button').onclick = () => document.body.append('Paid')</script>"
  )
  page('nav.html', '<title>Start</title><a href="nav2.html">Next page</a> <a href="https://example.com/">Example</a> <a href="#" onclick="window.open(\'https://example.org/\'); return false">Pop</a>')
  page('nav2.html', '<title>Second</title><h1>Second page</h1>')
  page(
    'form.html',
    '<title>Notes</title><form><input name="note" aria-label="Note"></form><ul id="notes"></ul><select aria-label="Colour"><option value="">Pick</option><option value="red">Red</option></select><p id="colour"></p>' +
      "<script>const show = () => { document.querySelector('#notes').innerHTML = ''; for (const n of JSON.parse(localStorage.notes || '[]')) { const li = document.createElement('li'); li.textContent = 'Note: ' + n; document.querySelector('#notes').append(li) } };" +
      "document.querySelector('form').onsubmit = (e) => { e.preventDefault(); const f = e.target.note; localStorage.notes = JSON.stringify([...JSON.parse(localStorage.notes || '[]'), f.value]); f.value = ''; show() };" +
      "document.querySelector('select').onchange = (e) => { document.querySelector('#colour').textContent = 'Colour: ' + e.target.value }; show()</script>"
  )

  // A local server: the page may send data to it (and to other servers on this computer), not to the internet.
  server = createServer((req, res) => {
    let body = ''
    req.on('data', (c) => (body += c))
    req.on('end', () => {
      if (req.method === 'POST') {
        posted.push({ url: req.url ?? '', body })
        res.end('saved')
        return
      }
      res.setHeader('content-type', 'text/html')
      res.end(
        '<!doctype html><title>Send</title><p id="out">Nothing sent</p><button>Send</button><script>' +
          "document.querySelector('button').onclick = async () => {" +
          "  await fetch('/save', { method: 'POST', body: 'order=1' });" +
          "  const r = await fetch('https://example.com/collect', { method: 'POST', body: 'secret' }).then(() => 'sent', () => 'not sent');" +
          "  document.querySelector('#out').textContent = 'Saved here; internet: ' + r }</script>"
      )
    })
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`

  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } })
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await new Promise((r) => server?.close(r))
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe('trying out a page in the hidden window', () => {
  it('types into a React field and clicks its button (typing with the browser\'s own value setter)', async () => {
    const r = await check(fileTarget('react.html'), [
      { do: 'type', target: 'New item', text: 'milk' },
      { do: 'click', target: 'Add' }
    ])
    expect(r.steps?.map((s) => [s.status, s.what])).toEqual([
      ['done', 'field (text) "New item"'],
      ['done', 'button "Add"']
    ])
    expect(r.text).toContain('Item: milk')
    expect(r.changes?.appeared).toEqual(['Item: milk'])
    expect(pageCheckFailed(r)).toBe(false)
  })

  it('proves "Add to cart" works, and shows plainly when it does nothing', async () => {
    const good = await check(fileTarget('cart.html'), [{ do: 'click', target: 'Add to cart' }, { do: 'click', target: 'add to cart' }])
    expect(good.text).toContain('Cart: 2')
    expect(good.changes).toEqual({ appeared: ['Cart: 2'], disappeared: ['Cart: 0'] })
    const broken = await check(fileTarget('broken-cart.html'), [{ do: 'click', target: 'Add to cart' }])
    expect(broken.steps?.[0].status).toBe('done')
    expect(formatPageReport(broken)).toContain('Nothing on the page changed')
  })

  it('answers pop-ups without showing them, and tells several "Delete" buttons apart', async () => {
    const r = await check(fileTarget('list.html'), [{ do: 'click', target: 'Delete' }])
    expect(r.steps?.[0].status).toBe('failed')
    expect(r.steps?.[0].error).toContain('"Delete" matches 3 buttons or fields.\n1. button "Delete" near "Buy milk"\n2. button "Delete" near "Buy bread"\n3. button "Delete" near "Buy jam"')
    // The alert while loading didn't block the window.
    expect(r.popups).toEqual([{ kind: 'alert', message: 'Welcome to your list' }])

    const ok = await check(fileTarget('list.html'), [
      { do: 'click', target: 'Delete near "milk"' },
      { do: 'click', target: 'Delete #2' }
    ])
    expect(ok.steps?.map((s) => s.status)).toEqual(['done', 'done'])
    expect(ok.popups).toEqual([
      { kind: 'alert', message: 'Welcome to your list' },
      { kind: 'confirm', message: 'Delete Buy milk?', answer: 'OK', step: 1 },
      { kind: 'confirm', message: 'Delete Buy jam?', answer: 'OK', step: 2 }
    ])
    expect(ok.text).toContain('Buy bread')
    expect(ok.text).not.toContain('Buy milk')
    expect(ok.text).not.toContain('Buy jam')
  })

  it('refuses to click a covered or disabled button, and stops there', async () => {
    const r = await check(fileTarget('overlay.html'), [{ do: 'click', target: 'Pay now' }, { do: 'reload' }])
    expect(r.steps?.[0]).toMatchObject({ status: 'failed', error: 'it is covered by div#cookies "Accept cookies", so a person could not click it' })
    expect(r.steps?.[1].status).toBe('not run')
    expect(r.text).not.toContain('Paid')
    expect(pageCheckFailed(r)).toBe(true)
    const off = await check(fileTarget('overlay.html'), [{ do: 'click', target: '#cookies' }, { do: 'click', target: 'Later' }])
    // The overlay itself can be clicked (a CSS selector); the disabled button can't.
    expect(off.steps?.map((s) => s.status)).toEqual(['done', 'failed'])
    expect(off.steps?.[1].error).toMatch(/disabled/)
  })

  it('follows a link in the project, and reports links and windows that leave it', async () => {
    const r = await check(fileTarget('nav.html'), [
      { do: 'click', target: 'Example' },
      { do: 'click', target: 'Pop' },
      { do: 'click', target: 'Next page' },
      { do: 'wait', seconds: 0 }
    ])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done', 'done'])
    expect(r.blocked).toEqual([
      { kind: 'link', url: 'https://example.com/', step: 1 },
      { kind: 'window', url: 'https://example.org/', step: 2 }
    ])
    expect(r.steps?.[2].notes).toEqual([`the page moved to ${fileTarget('nav2.html').url}`])
    expect(r.title).toBe('Second')
    expect(r.text).toContain('Second page')
  })

  it('lets the page save to its own server but blocks sending data to the internet', async () => {
    const r = await check(httpTarget('/'), [{ do: 'click', target: 'Send' }, { do: 'wait', seconds: 0.5 }])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done'])
    expect(posted).toEqual([{ url: '/save', body: 'order=1' }])
    expect(r.text).toContain('Saved here; internet: not sent')
    expect(r.blocked).toEqual([{ kind: 'request', url: 'https://example.com/collect', method: 'POST', step: 1 }])
    // Reported once, as blocked, not again as a failed request.
    expect(r.failedRequests).toEqual([])
    expect(formatPageReport(r)).toContain('sending data to https://example.com/collect (POST) was blocked')
  })

  it('submits a form with Enter, picks from a list, and keeps saved data over a reload', async () => {
    const r = await check(fileTarget('form.html'), [
      { do: 'type', target: 'Note', text: 'call mum' },
      { do: 'press', text: 'Enter' },
      { do: 'select', target: 'Colour', text: 'Red' },
      { do: 'reload' }
    ])
    expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done', 'done', 'done'])
    expect(r.text).toContain('Note: call mum')
    expect(r.changes?.appeared).toEqual(['Note: call mum'])
    const bad = await check(fileTarget('form.html'), [{ do: 'select', target: 'Colour', text: 'Blue' }])
    expect(bad.steps?.[0].error).toBe('it has no option "Blue". Its options are: "Pick", "Red"')
  })
})
