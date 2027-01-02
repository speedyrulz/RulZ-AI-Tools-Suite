// RulZ LLM Suite: the run_python tool's sandbox (0.78.0). Started by the app as
//   <electron> --permission --allow-fs-read=<this folder> --allow-fs-read=<pyodide folder> runner.cjs <pyodide folder>
// with ELECTRON_RUN_AS_NODE=1 and an empty environment. Loads Pyodide (Python in WebAssembly, in-memory files only) and
// locks itself down, then reads {"code": "..."} on stdin, writes an empty line (it has the code), runs it and writes one
// JSON line {"ok", "stdout", "stderr", "result"} on stdout. One process runs one piece of code. The slow part comes
// before stdin is read, so the app can start a process ahead of the next call; when stdin closes without code (the app
// is gone), the process ends.
//
// Layers: Node's permission model (no file writes, no reads outside these folders, no child processes, workers or
// addons), then, once Pyodide has loaded, no way back to Node from Python: module loading, process bindings, built-in
// modules, fetch and the like are removed before the code is even read. The app kills the process at its time limit.
'use strict'
const MAX_OUT = 200_000

function reply(obj) {
  process.stdout.write(JSON.stringify(obj) + '\n')
}

async function main() {
  const perm = process.permission
  if (!perm || perm.has('fs.write') || perm.has('child') || perm.has('worker')) {
    reply({ ok: false, sandbox: false, stderr: 'The Python sandbox could not lock itself down (this Node has no permission model), so the code was not run.' })
    return
  }
  // The classes that open network connections: Python code can reach them through process.stdin, which is a socket on a
  // pipe. Taken here, while stdin still has its handle.
  const net = require('net')
  const connecting = [net.Socket.prototype, net.Server.prototype, require('dgram').Socket.prototype]
  for (const s of [process.stdin, process.stdout, process.stderr]) if (s._handle) connecting.push(Object.getPrototypeOf(s._handle))
  const pyodideDir = process.argv[2]
  // Pyodide's file system reads Node's fs constants through process.binding, which the permission model refuses.
  const fsConstants = require('fs').constants
  process.binding = (name) => {
    if (name === 'constants') return { fs: fsConstants }
    throw new Error('Not available in the sandbox.')
  }
  const Module = require('module')
  const { loadPyodide } = require(require('path').join(pyodideDir, 'pyodide.js'))
  let stdout = ''
  let stderr = ''
  // Once the text is full, a line costs nothing: joining it first would copy the whole text for every line.
  const grow = (text, s) => (text.length >= MAX_OUT ? text : text + (s + '\n').slice(0, MAX_OUT - text.length))
  const add = (which) => (s) => {
    if (which === 'out') stdout = grow(stdout, s)
    else stderr = grow(stderr, s)
  }
  const py = await loadPyodide({ indexURL: pyodideDir + require('path').sep, stdout: add('out'), stderr: add('err'), env: { HOME: '/home/pyodide' } })
  // Lock down: nothing of Node is reachable from Python after this.
  const deny = () => {
    throw new Error('Not available in the sandbox.')
  }
  if (typeof Module.registerHooks === 'function') {
    Module.registerHooks({ resolve: () => { throw new Error('Modules cannot be loaded in the sandbox.') } })
  } else {
    reply({ ok: false, sandbox: false, stderr: 'The Python sandbox could not block module loading here, so the code was not run.' })
    return
  }
  const write = process.stdout.write.bind(process.stdout)
  // Not in a try: when one of these cannot be blocked, the code does not run.
  for (const p of connecting) for (const k of ['connect', 'listen', 'bind', 'send', 'open']) if (k in p) p[k] = deny
  for (const k of ['getBuiltinModule', '_linkedBinding', 'dlopen', 'kill', '_kill', '_debugProcess', '_debugEnd', 'execve', 'loadEnvFile', 'initgroups', 'chdir', 'setuid', 'setgid', 'seteuid', 'setegid', 'setgroups', 'abort']) {
    try { process[k] = deny } catch { /* not writable: fine */ }
  }
  process.mainModule = undefined
  try { process.env = {} } catch { /* fine */ }
  for (const k of ['fetch', 'WebSocket', 'XMLHttpRequest', 'EventSource', 'Request', 'Response', 'Headers', 'FormData', 'Worker', 'SharedWorker', 'navigator']) {
    try { delete globalThis[k] } catch { /* fine */ }
  }
  const input = await new Promise((resolve, reject) => {
    let text = ''
    process.stdin.setEncoding('utf8')
    process.stdin.on('data', (c) => (text += c))
    process.stdin.on('end', () => resolve(text))
    process.stdin.on('error', reject)
  })
  // Closed without code: the app ended this spare process or is gone itself.
  if (!input) return
  const { code } = JSON.parse(input)
  // Code can end this process without an answer (sys.exit, too much memory): the app then knows that it did run.
  write('\n')
  let result = null
  let ok = true
  try {
    const value = await py.runPythonAsync(code)
    if (value !== undefined && value !== null) {
      // Booleans come back as JavaScript ones: show them the Python way.
      result = (typeof value === 'boolean' ? (value ? 'True' : 'False') : String(value && value.toString ? value.toString() : value)).slice(0, MAX_OUT)
      if (value && typeof value.destroy === 'function') value.destroy()
    }
  } catch (e) {
    ok = false
    // The Python traceback, without Pyodide's own frames at the top.
    const msg = String((e && e.message) || e)
    const tb = msg.split('\n')
    const userStart = tb.findIndex((l) => l.includes('File "<exec>"'))
    stderr = (stderr + (userStart > 0 ? ['Traceback (most recent call last):', ...tb.slice(userStart)].join('\n') : msg)).slice(0, MAX_OUT)
  }
  write(JSON.stringify({ ok, sandbox: true, stdout, stderr, result }) + '\n')
}

main().catch((e) => reply({ ok: false, sandbox: true, stderr: `The sandbox failed: ${(e && e.message) || e}` }))
