// Pictures of the Workflows window with its made-up runs (src/renderer/src/flow/fake): the built page in a hidden Chrome.
// Run from the suite's root after `electron-vite build`:
//   node tools/screenshots/capture_workflows.mjs tools/screenshots/workflows.plan.json ["?theme=light"]
// CHROME names another chrome.exe.
import { spawn, spawnSync } from 'node:child_process'
import { createServer } from 'node:http'
import { readFile, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, extname } from 'node:path'
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.svg': 'image/svg+xml', '.png': 'image/png' }
const s = createServer(async (q, a) => { try { const p = new URL(q.url, 'http://x').pathname; const b = await readFile(join('out/renderer', p)); a.writeHead(200, { 'content-type': types[extname(p)] ?? 'application/octet-stream' }); a.end(b) } catch { a.writeHead(404); a.end() } })
await new Promise((r) => s.listen(9372, '127.0.0.1', r))
const dir = await mkdtemp(join(tmpdir(), 'rulz-flow-'))
const c = spawn(process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe', ['--headless=new', `--user-data-dir=${dir}`, '--no-first-run', '--remote-debugging-port=9371', '--force-device-scale-factor=1', '--disable-gpu', `http://127.0.0.1:9372/flow.html${process.argv[3] ?? ''}`], { stdio: 'ignore' })
await new Promise((r) => setTimeout(r, 4000))
const p = spawn(process.execPath, ['tools/screenshots/cdp_capture.mjs', process.argv[2]], { stdio: 'inherit' })
const t = setTimeout(() => p.kill(), 60000)
await new Promise((r) => p.on('exit', r)); clearTimeout(t)
spawnSync('taskkill', ['/PID', String(c.pid), '/T', '/F']); s.close()
await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }).catch(() => undefined)
process.exit(p.exitCode ?? 1)
