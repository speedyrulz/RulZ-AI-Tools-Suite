// RulZ LLM Suite: the run_python tool's sandbox (0.78.0). Started by the app as
//   <electron> --permission --allow-fs-read=<this folder> --allow-fs-read=<pyodide folder> runner.cjs <pyodide folder>
// with ELECTRON_RUN_AS_NODE=1 and an empty environment. Reads {"code": "..."} on stdin, runs it in Pyodide (Python in
// WebAssembly, in-memory files only), and writes one JSON line {"ok", "stdout", "stderr", "result"} on stdout.
//
// Layers: Node's permission model (no file writes, no reads outside these folders, no child processes, workers or
// addons), then, once Pyodide has loaded, no way back to Node from Python: module loading, process bindings, built-in
// modules, fetch and the like are removed before the code runs. The app kills the process at its time limit.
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
  const input = await new Promise((resolve, reject) => {
    let text = ''
    process.stdin.setEncoding('utf8')
    process.stdin.on('data', (c) => (text += c))
    process.stdin.on('end', () => resolve(text))
    process.stdin.on('error', reject)
  })
  const { code } = JSON.parse(input)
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
  const add = (which) => (s) => {
    if (which === 'out') stdout = (stdout + s + '\n').slice(0, MAX_OUT)
    else stderr = (stderr + s + '\n').slice(0, MAX_OUT)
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
