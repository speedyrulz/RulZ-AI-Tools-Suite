// Temporary: File Manager in real Electron on Windows. A share that goes away, and a window closed during a copy.
const { _electron } = require('playwright-core')
const fs = require('fs'), path = require('path'), os = require('os'), { execSync } = require('child_process')
const app = path.resolve(process.argv[2])
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const ps = (c) => execSync(`powershell -NoProfile -Command "${c}"`, { stdio: 'pipe' }).toString().trim()
async function start(folder) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'fmp-'))
  const e = await _electron.launch({ executablePath: path.join(app, 'node_modules/electron/dist/electron.exe'), args: [app, `--user-data-dir=${profile}`, folder], cwd: app })
  const w = await e.firstWindow(); await w.waitForFunction(() => !!window.files); await sleep(3000)
  return { e, w }
}
async function closed() {
  const t = fs.mkdtempSync(path.join(os.tmpdir(), 'fmd-')), from = path.join(t, 'from'), to = path.join(t, 'to')
  fs.mkdirSync(from); fs.mkdirSync(to)
  const names = []
  for (let i = 0; i < 6; i++) { const p = path.join(from, `big${i}.bin`); fs.writeFileSync(p, Buffer.alloc(400e6, i + 1)); names.push(p) }
  const lost = path.join(from, 'zz-lost.txt'); fs.writeFileSync(lost, 'x'); names.push(lost)
  const { e, w } = await start(t)
  await w.evaluate((f) => window.files.newWindow(f), t); await sleep(4000)
  const wins = e.windows(); console.log('windows open:', wins.length)
  const other = wins.find((x) => x !== w)
  await w.evaluate(async ([s, to]) => { const c = await window.files.dropCheck(s, to); if (!c.ok) throw new Error(c.error); void window.files.paste(c.value, 'keep-both') }, [names, to])
  fs.unlinkSync(lost)
  const bw = await e.browserWindow(w); await bw.evaluate((b) => b.close()); await sleep(1000)
  console.log('windows after the close:', e.windows().length, '| copied so far:', fs.readdirSync(to).length)
  for (let i = 0; i < 60 && fs.readdirSync(to).filter((n) => n.startsWith('big')).length < 6; i++) await sleep(500)
  await sleep(4000)
  const text = await other.evaluate(() => document.body.innerText)
  console.log('copied at the end:', fs.readdirSync(to).length)
  console.log('RESULT the other window tells about the lost file:', /did not work/.test(text) && text.includes('zz-lost'))
  await e.evaluate(({ app }) => app.exit(0)).catch(() => {})
}
async function share() {
  const dir = 'C:\\nasprobe'; fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(dir + '\\a.txt', 'x')
  try { ps("New-SmbShare -Name nasprobe -Path C:\\nasprobe -FullAccess Everyone | Out-Null") } catch (x) { console.log(String(x).slice(0, 200)) }
  const unc = '\\\\127.0.0.1\\nasprobe'
  const { e, w } = await start(unc)
  console.log('list:', JSON.stringify(await w.evaluate((p) => window.files.list(p).then((r) => r.ok ? r.value.entries.length : r.error), unc)))
  await w.evaluate((p) => window.files.watch(p), unc)
  await e.evaluate(() => { const g = globalThis; g.gaps = []; let last = Date.now(); setInterval(() => { const n = Date.now(); if (n - last > 300) g.gaps.push(n - last); last = n }, 50) })
  await sleep(5000); console.log('gaps while it is there:', JSON.stringify(await e.evaluate(() => globalThis.gaps.splice(0))))
  ps('Stop-Service LanmanServer -Force')
  await sleep(60000)
  const g = await e.evaluate(() => globalThis.gaps.splice(0))
  console.log('RESULT main process stood still in 60 s without the share:', g.length, 'times,', g.reduce((a, b) => a + b, 0), 'ms together, longest', Math.max(0, ...g))
  let told = false; await w.exposeFunction('told', () => { told = true }); await w.evaluate(() => { window.files.onFolderChanged(() => window.told()) })
  ps('Start-Service LanmanServer'); await sleep(15000); fs.writeFileSync(dir + '\\b.txt', 'x'); await sleep(3000)
  console.log('RESULT the window hears of the folder again when it is back:', told)
  await e.evaluate(({ app }) => app.exit(0)).catch(() => {})
}
;(async () => { for (const f of [closed, share]) { try { await f() } catch (x) { console.log('FAILED', f.name, x.stack || x) } } process.exit(0) })()
