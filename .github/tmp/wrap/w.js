const t0 = performance.now()
const { app, BrowserWindow, ipcMain } = require('electron')
const { Session } = require('node:inspector')
const fs = require('node:fs'), path = require('node:path')
const target = process.env.W_APP
const real = JSON.parse(fs.readFileSync(path.join(target, 'package.json'), 'utf8'))
app.getAppPath = () => target
app.getVersion = () => real.version
const ev = [], mark = (n) => ev.push([n, Math.round(performance.now()*10)/10])
mark('wrapper'); 
const t = performance.timeOrigin - process.getCreationTime()
ev.push(['node boot after creation', Math.round(t)])
let s
if (process.env.W_PROF) { s = new Session(); s.connect(); s.post('Profiler.enable'); s.post('Profiler.setSamplingInterval', { interval: 200 }); s.post('Profiler.start') }
app.whenReady().then(() => mark('ready'))
const h = ipcMain.handle.bind(ipcMain)
ipcMain.handle = (ch, fn) => h(ch, async (...a) => { mark('> ' + ch); try { return await fn(...a) } finally { mark('< ' + ch) } })
app.on('browser-window-created', (e, w) => {
  mark('window'); 
  w.webContents.on('did-start-navigation', () => mark('nav'))
  w.webContents.on('dom-ready', () => mark('dom-ready'))
  w.webContents.on('did-finish-load', () => mark('loaded'))
  w.once('ready-to-show', () => { mark('ready-to-show') })
})
if (process.env.W_IDLE) { const snap = () => app.getAppMetrics().map(m => [m.type + (m.name ? ':' + m.name : ''), m.cpu.cumulativeCPUUsage]); let a; setTimeout(() => (a = [snap(), process.cpuUsage()]), 6000); setTimeout(() => { const b = snap(); const c = process.cpuUsage(a[1]); console.log(JSON.stringify({ '"ev"': 'idle', main: (c.user + c.system) / 1e6, d: b.map((x, i) => [x[0], +(x[1] - (a[0][i]?.[1] ?? 0)).toFixed(3)]) })); app.exit(0) }, 36000) }
if (process.env.W_TOUR) setTimeout(async () => { const w = BrowserWindow.getAllWindows()[0]; try { console.log('TOUR ' + JSON.stringify(await w.webContents.executeJavaScript(fs.readFileSync(process.env.W_TOUR, 'utf8')))) } catch (e) { console.log('TOUR ' + e) } app.exit(0) }, 3000)
// event loop blocks
let last = performance.now(); setInterval(() => { const n = performance.now(); if (n - last > 40) ev.push(['BLOCK ' + Math.round(n - last), Math.round(n)]); last = n }, 5)
setTimeout(() => {
  const done = async () => { const c = process.cpuUsage(); const met = app.getAppMetrics(); const tab = met.filter(m => m.type === 'Tab').reduce((a, m) => a + m.cpu.cumulativeCPUUsage, 0)
    const w = BrowserWindow.getAllWindows()[0]; let page = null
    try { page = await w.webContents.executeJavaScript(`({ origin: performance.timeOrigin, dcl: performance.getEntriesByType('navigation')[0].domContentLoadedEventEnd, paints: performance.getEntriesByType('paint').map(p => p.startTime), heap: performance.memory.usedJSHeapSize })`) } catch (e) { page = String(e) }
    console.log(JSON.stringify({ ev, cpu: (c.user + c.system) / 1e6, tab, page, pageAfter: page && page.origin ? page.origin - performance.timeOrigin : null })); app.exit(0) }
  if (s) s.post('Profiler.stop', (e, r) => { fs.writeFileSync(process.env.W_PROF, JSON.stringify(r.profile)); done() })
  else done()
}, +(process.env.W_MS || 5000))
import(require('node:url').pathToFileURL(path.join(target, real.main)).href).then(() => mark('main imported'), (e) => { console.error(e); app.exit(1) })
