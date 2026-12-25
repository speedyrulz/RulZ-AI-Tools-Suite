// A stand-in for an Electron app (plain Node, so it runs anywhere): it answers the DevTools protocol on pipes 3 and 4
// as told by its first argument, badly when asked to. Its second argument is a file that gets the id of every process.
const fs = require('node:fs')
const net = require('node:net')
const { spawn } = require('node:child_process')
const [mode, pidFile] = process.argv.slice(2)
const hook = process.argv[process.argv.indexOf('-r') + 1]
const note = (pid) => fs.appendFileSync(pidFile, `${pid}\n`)
note(process.pid)
const start = (...args) => {
  const c = spawn(process.execPath, args, { detached: true, stdio: 'ignore' })
  c.unref()
  return c.pid
}

if (mode === 'idle') {
  setInterval(() => {}, 1000)
  return
}
if (mode === 'keeper') {
  // Starts its helper again whenever that is ended.
  const again = () => {
    const c = spawn(process.execPath, [__filename, 'idle', pidFile], { stdio: 'ignore' })
    c.on('exit', () => setTimeout(again, 50))
  }
  again()
  return
}
if (mode === 'starter') {
  // Starts a helper that is on its own a moment later.
  start(__filename, 'idle', pidFile)
  setTimeout(() => process.exit(), 600)
  return
}
if (mode === 'quit') process.exit(3)
if (mode === 'one-copy') process.exit(0)

const out = fs.createWriteStream(null, { fd: 4 })
const raw = (s) => out.write(s + '\0')
const send = (o) => raw(JSON.stringify(o))
const event = (method, params, sessionId) => send({ method, params, sessionId })
const long = 'x'.repeat(3_000_000)
const open = (n) => event('Target.attachedToTarget', { sessionId: `S${n}`, targetInfo: { type: 'page', targetId: `T${n}`, url: `file:///page${n}.html`, title: '' } })
const button = { kind: 'button', shown: 'Save', names: ['Save'], near: '', nearby: [''], visible: true }
let saved = 0

const evaluate = (expression) => {
  if (expression.startsWith('document.readyState')) return 'complete file:///page1.html'
  if (expression.includes('controls, visuals')) {
    if (mode === 'odd') return { title: { a: 1 }, text: long + '\ud800', controls: [5, null, long, 'ok', ...Array(5000).fill('more')], visuals: 'NaN' }
    if (mode === 'throws') return { title: 'Fake', text: 'ok', controls: [], visuals: { toString: 1, valueOf: 1 } }
    if (mode === 'env') return { title: 'Env', text: JSON.stringify({ env: Object.keys(process.env), args: process.argv, hook: fs.readFileSync(hook, 'utf8').length }), controls: [], visuals: 0 }
    return { title: 'Fake', text: `saved ${saved}`, controls: ['button "Save"'], visuals: 0 }
  }
  if (expression.includes('__rulzControls = els')) return mode === 'odd' ? { controls: 'none', css: [[[]]] } : { controls: [button], css: { valid: false, items: [] } }
  if (expression.includes("'unknown step'")) {
    saved++
    if (mode === 'exit') process.exit(0)
    if (mode === 'slow-exit' || mode === 'background') {
      event('Target.detachedFromTarget', { sessionId: 'S1', targetId: 'T1' })
      if (mode === 'slow-exit') setTimeout(() => process.exit(0), 2500)
    }
    if (mode === 'crash') process.exit(7)
    return { ok: true, notes: [] }
  }
  return undefined
}

const handle = (m) => {
  if (m.method === 'Target.setAutoAttach') {
    send({ id: m.id, result: {} })
    if (mode === 'no-window') return
    if (mode === 'odd') {
      raw('{"broken')
      raw('[]')
      raw('null')
      raw('{"id":"1","result":5}')
      raw(`{"__proto__":{"polluted":true},"method":"${long}"}`)
      event('Target.attachedToTarget', { sessionId: 5, targetInfo: null })
      event('Target.attachedToTarget', null)
      event('Page.frameNavigated', 'text', 'S9')
      raw('y'.repeat(60 * 1024 * 1024))
    }
    open(1)
    if (mode === 'many') for (let i = 2; i < 500; i++) open(i)
    if (mode === 'odd') {
      event('Page.frameNavigated', { frame: { id: 'T1', url: 'file:///page1.html' } }, 'S1')
      for (const p of [null, 5, {}, { args: 5 }, { type: 'error', args: [null, { value: { toJSON: 1 } }, { description: long }] }]) event('Runtime.consoleAPICalled', p, 'S1')
      event('Runtime.exceptionThrown', { exceptionDetails: { text: long, exception: 5, url: {}, lineNumber: 'x' } }, 'S1')
      event('Log.entryAdded', { entry: { level: 'error', text: ['no'] } }, 'S1')
      event('Network.loadingFailed', { requestId: { a: 1 }, errorText: long }, 'S1')
      event('Page.javascriptDialogOpening', { type: 'alert', message: long }, 'S1')
      for (let i = 0; i < 5000; i++) event('Runtime.consoleAPICalled', { type: 'error', args: [{ value: `again ${i}` }] }, 'S1')
      process.stderr.write(long + '\nError: from the main process\u202e\n')
    }
    if (mode === 'throws') {
      // Values that throw when they are made into text or a number, or that are nested too deep to write out.
      const bad = { toString: 1, valueOf: 1 }
      event('Network.responseReceived', { response: { url: bad, status: 500 } }, 'S1')
      event('Network.responseReceived', { response: { url: 'http://x/', status: bad } }, 'S1')
      event('Network.loadingFailed', { requestId: bad, errorText: 'net::ERR_FAILED' }, 'S1')
      raw(`{"method":"Runtime.consoleAPICalled","sessionId":"S1","params":{"type":"error","args":[{"value":${'['.repeat(200_000)}${']'.repeat(200_000)}}]}}`)
      event('Runtime.consoleAPICalled', { type: 'error', args: [{ value: 'still read' }] }, 'S1')
    }
    if (mode === 'relaunch') {
      const token = JSON.parse(/TOKEN = (.*)/.exec(fs.readFileSync(hook, 'utf8'))[1])
      process.stderr.write(`\n${token}{"kind":"relaunch"}`.repeat(50_000) + '\n')
    }
    if (mode === 'flood') {
      const more = () => {
        while (event('Runtime.consoleAPICalled', { type: 'log', args: [{ value: 'z'.repeat(1_000_000) }] }, 'S1') !== false);
        out.once('drain', more)
      }
      more()
    }
    if (mode === 'child') start(__filename, 'idle', pidFile)
    if (mode === 'keep') start(__filename, 'keeper', pidFile)
    if (mode === 'orphan') start(__filename, 'starter', pidFile)
  } else if (m.method === 'Runtime.evaluate') {
    if (mode === 'silent') return
    if (mode === 'spin' && m.params.expression.includes("'unknown step'")) for (;;);
    send({ id: m.id, sessionId: m.sessionId, result: { result: { value: evaluate(m.params.expression) } } })
  } else if (m.method === 'Browser.close') {
    if (mode === 'restart') start(...process.argv.slice(1))
    if (mode !== 'stay' && mode !== 'child' && mode !== 'keep') setTimeout(() => process.exit(0), 50)
  } else send({ id: m.id, sessionId: m.sessionId, result: {} })
}

let rest = ''
// A socket, not a file stream: a file read that never ends would keep process.exit waiting.
new net.Socket({ fd: 3, readable: true, writable: false }).on('data', (d) => {
  const parts = (rest + d).split('\0')
  rest = parts.pop()
  for (const p of parts) handle(JSON.parse(p))
})
// Not going away by itself when the pipe closes is what a hostile app would do.
setInterval(() => {}, 1000)
