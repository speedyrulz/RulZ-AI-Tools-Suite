// Regressions from the 2026-12-22 audit that need a real page: check_page's steps in the hidden Electron window
// (print and file dialogs, smooth scrolling, near "text", wrapped links, styled toggles, keys) and turning a phone's
// photo upright. Driven like page-actions.e2e.ts, without the app's UI or a model.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { build } from 'esbuild'
import { _electron as electron, type ElectronApplication } from 'playwright-core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { formatPageReport, pageHasProblems, pageTarget, type PageAction, type PageReport } from '../../src/main/agent/pageCheck'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit-pages-'))
const project = join(base, 'C# Shop')
let app: ElectronApplication
let n = 0

/** Opens `html` (or `name`, when given, as it is) and runs the steps. */
async function check(html: string, actions: PageAction[], tail = ''): Promise<PageReport> {
  const name = `page${++n}.html`
  writeFileSync(join(project, name), `<!doctype html><meta charset="utf-8"><title>T</title>${html}`)
  const target = await pageTarget(project, join(project, name) + tail)
  return app.evaluate(
    async ({ app: electronApp }, arg) => {
      await electronApp.whenReady()
      const go = (globalThis as unknown as { __checkPage: (t: unknown, w: number, s: undefined, a: unknown) => Promise<unknown> }).__checkPage
      return go(arg.target, 0, undefined, arg.actions)
    },
    { target, actions }
  ) as Promise<PageReport>
}
const click = (target: string): PageAction => ({ do: 'click', target })
const ran = (r: PageReport): unknown[] => (r.steps ?? []).map((s) => s.error ?? s.status)

beforeAll(async () => {
  mkdirSync(project, { recursive: true })
  await build({
    entryPoints: { pageWindow: join(appRoot, 'src/main/project/pageWindow.ts'), nativeImages: join(appRoot, 'src/main/project/nativeImages.ts'), imageProcess: join(appRoot, 'src/main/agent/imageProcess.ts') },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node22',
    external: ['electron'],
    outdir: base,
    outExtension: { '.js': '.cjs' },
    logLevel: 'silent'
  })
  writeFileSync(
    join(base, 'driver.cjs'),
    "const { app } = require('electron')\napp.on('window-all-closed', () => {})\nglobalThis.__checkPage = require('./pageWindow.cjs').checkPageInWindow\n" +
      "globalThis.__store = async (b64) => { const r = await require('./imageProcess.cjs').processImage(Buffer.from(b64, 'base64'), require('./nativeImages.cjs').nativeDecoder); return { ...r, bytes: r.bytes.toString('base64') } }\n"
  )
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } })
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe('system dialogs', () => {
  // Only tests that no longer open a dialog: on the old code these would leave one on the screen.
  it('answers print without a dialog, and goes on', async () => {
    const r = await check(
      `<button onclick="print(); document.body.append(' printed')">Print</button><button onclick="document.execCommand('print'); document.body.append(' again')">Old print</button>` +
        "<script>addEventListener('afterprint', () => document.body.append(' after'))</script>",
      [click('Print'), click('Old print')]
    )
    expect(ran(r)).toEqual(['done', 'done'])
    expect(r.text).toMatch(/after printed after again/)
    expect(r.popups?.map((p) => [p.kind, p.step])).toEqual([['print', 1], ['print', 2]])
    expect(formatPageReport(r)).toContain('the print dialog was not shown and nothing was printed')
  })

  it("leaves a page's own print function alone", async () => {
    const r = await check('<button onclick="print(\'mine\')">Go</button><script>function print(t) { document.body.append(\' own \' + t) }</script>', [click('Go')])
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('own mine')
    expect(r.popups).toBeUndefined()
    expect(pageHasProblems(r)).toBe(false)
  })

  it("runs a page with its own confirm, alert or prompt as a browser does", async () => {
    const r = await check(
      "<button onclick=\"confirm('Sure?')\">Ask</button><button onclick=\"prompt('Name?')\">Name</button><button onclick=\"alert('Hi')\">Say</button>" +
        "<script>function confirm(t) { document.body.append(' own ' + t) }</script>" +
        "<script>const prompt = (t) => document.body.append(' own ' + t)</script>" +
        "<script>'use strict'; window.alert = (t) => document.body.append(' own ' + t)</script>",
      [click('Ask'), click('Name'), click('Say')]
    )
    expect(ran(r)).toEqual(['done', 'done', 'done'])
    expect(r.messages.filter((m) => m.level === 'error')).toEqual([])
    expect(r.text).toContain('own Sure? own Name? own Hi')
    expect(r.popups).toBeUndefined()
  })

  it('never shows a real dialog, also when the page takes the replacements away', async () => {
    const r = await check(
      "<button onclick=\"for (const k of ['alert', 'confirm', 'prompt', 'print']) { delete window[k]; try { window[k]('native ' + k) } catch (e) { document.body.append(' ' + k + ' gone') } } document.body.append(' end')\">Go</button>",
      [click('Go')]
    )
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('alert gone confirm gone prompt gone print gone end')
  })

  it('answers file fields and file pickers without a dialog', async () => {
    const r = await check(
      '<input type="file" aria-label="Photo"><button onclick="(window.showOpenFilePicker ? showOpenFilePicker() : Promise.reject({ name: \'AbortError\' })).catch((e) => document.body.append(\' \' + e.name))">Open</button>',
      [click('Photo'), click('Photo'), click('Open')]
    )
    expect(ran(r)).toEqual(['done', 'done', 'done'])
    expect(r.text).toContain('AbortError')
    expect(r.popups?.filter((p) => p.kind === 'file').map((p) => p.step)).toEqual(expect.arrayContaining([1, 2]))
  })
})

describe('reaching a control', () => {
  it('scrolls at once on a page with smooth scrolling', async () => {
    const r = await check('<style>html { scroll-behavior: smooth }</style><div style="height:3000px">Top</div><button onclick="document.body.append(\'Sent\')">Send</button><div style="height:900px"></div>', [click('Send')])
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('Sent')
  })

  it('clicks a link that wraps over two lines', async () => {
    // Fixed line breaks, so it does not depend on the fonts of the computer.
    const r = await check(
      '<p style="width:300px;font:16px monospace;white-space:pre">Please read all of our <a href="#x" onclick="document.body.append(\'Opened\')">long\nprivacy</a> first</p>',
      [click('long privacy')]
    )
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('Opened')
  })

  it('ticks a checkbox under the drawing in its label, but not through a link or something else on top', async () => {
    const toggle = (over: string): string =>
      '<style>.s { position:relative; display:inline-block; width:60px; height:34px } .s input, .o { position:absolute; inset:0; width:100%; height:100%; margin:0 } .o { background:#ccc }</style>' +
      `<label class="s"><input type="checkbox" aria-label="Dark mode" onchange="document.body.append('dark ' + this.checked)">${over}</label>`
    const good = await check(toggle('<span class="o"></span>'), [click('Dark mode')])
    expect(ran(good)).toEqual(['done'])
    expect(good.text).toContain('dark true')
    expect(ran(await check(toggle('<a class="o" href="#terms">Terms</a>'), [click('Dark mode')]))[0]).toMatch(/covered by a/)
    expect(ran(await check(`${toggle('')}<div style="position:fixed;inset:0;background:#0008">Wait</div>`, [click('Dark mode')]))[0]).toMatch(/covered by div/)
  })
})

describe('near "text"', () => {
  const done = 'onclick="document.body.append(\' did \' + (this.closest(\'[data-n]\').dataset.n))"'

  it('finds the row past the buttons beside the control', async () => {
    const row = (name: string): string => `<tr data-n="${name}"><td>${name}</td><td><button>Edit</button> <button ${done}>Delete</button></td></tr>`
    const html = `<table>${row('Milk')}${row('Bread')}</table>`
    const r = await check(html, [click('Delete near "Bread"')])
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('did Bread')
    expect(ran(await check(html, [click('Delete')]))[0]).toContain('1. button "Delete" near "Milk"\n2. button "Delete" near "Bread"')
  })

  it('leaves a short label inside the words of the row', async () => {
    const html = `<ul>${['Fix sink', 'Extra <b>b</b>ox'].map((t) => `<li data-n="${t.slice(0, 3)}">${t} <button ${done}>x</button></li>`).join('')}</ul>`
    const r = await check(html, [click('x near "Fix sink"')])
    expect(ran(r)).toEqual(['done'])
    expect(r.text).toContain('did Fix')
    expect(ran(await check(html, [click('x')]))[0]).toContain('1. button "x" near "Fix sink"\n2. button "x" near "Extra box"')
  })

  it('still finds what it found before: a row named by a link, and the text of the button beside it', async () => {
    const html = `<ul>${['Milk', 'Bread'].map((t) => `<li data-n="${t}"><a href="#${t}">${t}</a> <button ${done}>Delete</button></li>`).join('')}</ul>`
    expect((await check(html, [click('Delete near "Milk"')])).text).toContain('did Milk')
    expect(ran(await check(html, [click('Delete')]))[0]).toContain('1. button "Delete" near "Milk"')
    const pairs = `<div>${['Open', 'Pay'].map((t) => `<p data-n="${t}"><span>Order</span> <button>${t}</button> <button ${done}>More</button></p>`).join('')}</div>`
    expect((await check(pairs, [click('More near "Order Pay"')])).text).toContain('did Pay')
  })
})

describe('keys', () => {
  it('lets the page refuse Enter and Space in keypress', async () => {
    const r = await check(
      '<form><input placeholder="New item"><button>Add</button></form><input aria-label="Digits" onkeypress="if (event.key === \' \') event.preventDefault()" oninput="document.body.append(\' typed\')"><ul></ul>' +
        '<script>const f = document.querySelector("input"); f.onkeypress = (e) => { if (e.key === "Enter") { e.preventDefault(); document.querySelector("ul").innerHTML = "<li>Item: " + f.value + "</li>" } }</script>',
      [{ do: 'type', target: 'New item', text: 'milk' }, { do: 'press', target: 'New item', text: 'Enter' }, { do: 'press', target: 'Digits', text: 'Space' }]
    )
    expect(ran(r)).toEqual(['done', 'done', 'done'])
    expect(r.steps?.[1].notes).toBeUndefined()
    expect(r.text).toContain('Item: milk')
    expect(r.text).not.toContain('typed')
  })

  it('does not type Space into a read-only field, and still presses a button with it', async () => {
    const r = await check(
      '<input readonly value="x" aria-label="Code" oninput="document.body.append(\' changed\')"><button onkeypress="event.preventDefault()" onclick="document.body.append(\' pressed\')">Go</button>',
      [{ do: 'press', target: 'Code', text: 'Space' }, { do: 'press', target: 'Go', text: 'Space' }]
    )
    expect(ran(r)).toEqual(['done', 'done'])
    expect(r.text).toContain('pressed')
    expect(r.text).not.toContain('changed')
  })
})

describe('the page and its messages', () => {
  it('opens the #route of a file in a folder with "#" in its name, and links there still work', async () => {
    const r = await check('<p id="h"></p><a href="next.html">Next</a><script>h.textContent = "route " + location.hash + " query " + location.search</script>', [], '?a=1#/cart')
    expect(r.text).toContain('route #/cart query ?a=1')
    writeFileSync(join(project, 'next.html'), '<title>Next</title>Second page')
    const moved = await check('<a href="next.html">Next</a>', [click('Next')], '#/cart')
    expect(moved.text).toContain('Second page')
    expect(moved.blocked).toBeUndefined()
  })

  it('reports an error after hundreds of warnings', async () => {
    const r = await check('<button>Go</button><script>for (let i = 0; i < 250; i++) console.warn("deprecated " + i); document.querySelector("button").onclick = () => { throw new Error("broken for real") }</script>', [click('Go')])
    expect(formatPageReport(r)).toContain('broken for real')
    expect(pageHasProblems(r)).toBe(true)
  })
})

describe("a phone's photo", () => {
  it('is stored upright', async () => {
    // 40 x 20, the left half blue, with the tag that says: turn it to the right to view it.
    const plain = Buffer.from(
      await app.evaluate(async ({ app: electronApp, nativeImage }) => {
        await electronApp.whenReady()
        const b = Buffer.alloc(40 * 20 * 4, 255)
        for (let i = 0; i < 40 * 20; i++) if (i % 40 < 20) b[i * 4 + 1] = b[i * 4 + 2] = 0
        return nativeImage.createFromBitmap(b, { width: 40, height: 20 }).toJPEG(95).toString('base64')
      }),
      'base64'
    )
    const exif = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), Buffer.from('4d4d002a00000008000101120003000000010006000000000000', 'hex')])
    const photo = Buffer.concat([plain.subarray(0, 2), Buffer.from([0xff, 0xe1, 0, exif.length + 2]), exif, plain.subarray(2)])
    const stored = await app.evaluate(
      async ({ nativeImage }, photos) => {
        const go = (globalThis as unknown as { __store: (b: string) => Promise<{ width: number; height: number; mime: string; bytes: string }> }).__store
        const out = []
        for (const p of photos) {
          const r = await go(p)
          const bitmap = nativeImage.createFromBuffer(Buffer.from(r.bytes, 'base64')).toBitmap()
          // Red (BGRA) near the top left and the bottom left corner: high where it is white.
          out.push({ size: [r.width, r.height], mime: r.mime, top: bitmap[(2 * r.width + 2) * 4 + 2] > 128, bottom: bitmap[((r.height - 3) * r.width + 2) * 4 + 2] > 128 })
        }
        return out
      },
      [photo.toString('base64'), plain.toString('base64')]
    )
    expect(stored).toEqual([
      { size: [20, 40], mime: 'image/jpeg', top: false, bottom: true },
      { size: [40, 20], mime: 'image/jpeg', top: false, bottom: false }
    ])
  })
})
