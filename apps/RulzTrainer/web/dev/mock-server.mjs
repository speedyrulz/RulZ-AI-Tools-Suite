// A tiny stand-in for the Trainer's /app and /api/v1 for looking at web/dist (not part of the build or the stamp).
//   node dev/mock-server.mjs [scenario] [port]       scenario: idle | running | setup | setup-busy | failed | credit
// Speaks just enough WebSocket (hello, subscribe, event, ping) to drive the pill.
import { createServer } from 'node:http'
import { createHash } from 'node:crypto'
import { readFileSync, existsSync, statSync } from 'node:fs'
import { join, dirname, extname } from 'node:path'
import { fileURLToPath } from 'node:url'

const DIST = join(dirname(fileURLToPath(import.meta.url)), '..', 'dist')
const scenario = process.argv[2] || 'running'
const port = Number(process.argv[3] || 8791)
const TOKEN = 'mock-token-1'

const RUN = {
  id: 'local:abc123', job: 'elena_v3', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4,
  eta_seconds: 11100, setup: false, setup_frac: null,
  activity: { text: 'training 21 min · 41% CPU · status 2 s ago', line: 'step 1200 loss 0.081', stale: false }
}
const IDLE = { id: null, job: '', state: 'idle', stage: null, step: null, total: null, frac: null, eta_seconds: null, setup: false, setup_frac: null, activity: null }
const runs = {
  idle: IDLE,
  running: RUN,
  setup: { ...RUN, step: null, frac: null, setup: true, stage: 'Loading the model', setup_frac: 0.35, eta_seconds: null },
  'setup-busy': { ...RUN, step: null, frac: null, setup: true, stage: 'Caching latents', setup_frac: null, eta_seconds: null },
  failed: { ...RUN, state: 'failed', eta_seconds: null },
  credit: RUN,
  worst: { ...RUN, job: 'elena_flux2_klein_lora_v12_final', step: 1200, total: 30000, eta_seconds: 11100 }
}
const state = {
  version: '4.72.0', local: true, instance: (scenario === 'credit' || scenario === 'worst') ? { id: 1234 } : null,
  run: runs[scenario] ?? RUN,
  queue: { waiting: scenario === 'idle' ? 0 : 2, paused: false },
  autostop: { armed: false, seconds_left: null },
  machine: { free_gb: (scenario === 'credit' || scenario === 'worst') ? 61.2 : 412.3, level: (scenario === 'credit' || scenario === 'worst') ? 'warning' : 'ok', rows: [{ label: 'runs', free: 412.3, total: 1863, path: 'C:/runs' }] },
  credit: (scenario === 'credit' || scenario === 'worst') ? { dollars: 12.34, hours_left: 40.5 } : null
}
const TYPES = { '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png', '.html': 'text/html' }

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://x')
  if (url.pathname === '/api/v1/state') {
    res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' })
    return res.end(JSON.stringify(state))
  }
  if (url.pathname === '/') {
    res.writeHead(200, { 'content-type': 'text/plain' })
    return res.end('classic UI (mock)')
  }
  if (url.pathname === '/app') { res.writeHead(302, { location: '/app/' }); return res.end() }
  if (url.pathname.startsWith('/app/')) {
    const rel = url.pathname.slice(5)
    const file = join(DIST, rel)
    if (rel && file.startsWith(DIST) && existsSync(file) && statSync(file).isFile()) {
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-cache' })
      return res.end(readFileSync(file))
    }
    const html = readFileSync(join(DIST, 'index.html'), 'utf8').replace('__RULZ_TOKEN__', TOKEN)
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' })
    return res.end(html)
  }
  res.writeHead(404); res.end()
})

function frame(text) {
  const p = Buffer.from(text)
  const head = p.length < 126 ? Buffer.from([0x81, p.length]) : Buffer.from([0x81, 126, p.length >> 8, p.length & 255])
  return Buffer.concat([head, p])
}
function decode(buf) {
  const len = buf[1] & 127
  if (len > 125) return null
  const mask = buf.subarray(2, 6)
  const out = Buffer.alloc(len)
  for (let i = 0; i < len; i++) out[i] = buf[6 + i] ^ mask[i % 4]
  return out.toString()
}

server.on('upgrade', (req, socket) => {
  const key = req.headers['sec-websocket-key']
  const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64')
  socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`)
  socket.on('data', (buf) => {
    const op = buf[0] & 15
    if (op === 8) return socket.end()
    const t = decode(buf)
    if (!t) return
    const msg = JSON.parse(t)
    if (msg.type === 'hello') socket.write(frame(JSON.stringify({ type: 'hello', version: state.version })))
    if (msg.type === 'subscribe') {
      socket.write(frame(JSON.stringify({ type: 'event', topic: 'current', data: { run: state.run, queue: state.queue, autostop: state.autostop } })))
      socket.write(frame(JSON.stringify({ type: 'event', topic: 'machine', data: { machine: state.machine, credit: state.credit } })))
    }
  })
  socket.on('error', () => {})
})

server.listen(port, '127.0.0.1', () => console.log(`mock on http://127.0.0.1:${port}/app/ (${scenario})`))
