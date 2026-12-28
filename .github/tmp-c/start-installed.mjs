// node start-installed.mjs <exe> <data folder> <starts>: starts the installed app, waits for its page, ends it
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
const [exe, data, n] = process.argv.slice(2)
const files = (d) => (existsSync(d) ? readdirSync(d, { recursive: true }).map((f) => join(d, f)).filter((f) => statSync(f).isFile()) : [])
let bad = 0
for (let i = 1; i <= +n; i++) {
  const port = 9330 + i, t = Date.now()
  const p = spawn(exe, [`--remote-debugging-port=${port}`], { env: { ...process.env, RULZ_AGENT_USER_DATA: data }, stdio: ['ignore', 'pipe', 'pipe'] })
  let out = '', code = null; p.stdout.on('data', (d) => (out += d)); p.stderr.on('data', (d) => (out += d)); p.on('exit', (c) => (code = c))
  let page = null, text = 0
  while (Date.now() - t < 60000 && code === null && text < 200) {
    await new Promise((r) => setTimeout(r, 100))
    try {
      page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((x) => x.type === 'page')
      if (!page) continue
      const ws = new WebSocket(page.webSocketDebuggerUrl)
      text = await new Promise((ok) => {
        ws.onerror = () => ok(0); setTimeout(() => ok(0), 3000)
        ws.onopen = () => ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: 'document.getElementById("root")?.innerText.length ?? 0', returnByValue: true } }))
        ws.onmessage = (m) => ok(JSON.parse(m.data).result?.result?.value ?? 0)
      })
      ws.close()
    } catch { /* not there yet */ }
  }
  const ms = Date.now() - t, title = page?.title
  await new Promise((r) => setTimeout(r, 6000))
  const alive = code === null
  const win = spawnSync('powershell', ['-c', `(Get-Process -Id ${p.pid} -ErrorAction SilentlyContinue).MainWindowTitle`], { encoding: 'utf8' }).stdout.trim()
  try { // the app's own way out, as Quit in its menu
    const v = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(), ws = new WebSocket(v.webSocketDebuggerUrl)
    ws.onerror = () => {}; ws.onopen = () => ws.send(JSON.stringify({ id: 1, method: 'Browser.close' }))
  } catch (e) { console.log('RESULT close', e.message) }
  for (let k = 0; k < 100 && code === null; k++) await new Promise((r) => setTimeout(r, 100))
  const ended = code
  if (code === null) spawnSync('taskkill', ['/pid', String(p.pid), '/T', '/F'])
  await new Promise((r) => setTimeout(r, 1500))
  const cache = files(join(data, 'compile-cache')), ok = text >= 200 && alive
  if (!ok) bad++
  console.log(`RESULT start ${i}: ${ok ? 'ok' : 'FAILED'} page text ${text} characters after ${ms} ms, title "${title}", window "${win}", still running ${alive}, ended by itself with ${ended}, cache files ${cache.length}, ${Math.round(cache.reduce((a, f) => a + statSync(f).size, 0) / 1024)} KB`)
  if (!ok) console.log('RESULT output', out.slice(-1500))
}
process.exit(bad ? 1 : 0)
