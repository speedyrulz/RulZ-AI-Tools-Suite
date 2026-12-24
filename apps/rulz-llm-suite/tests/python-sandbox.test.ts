// Python tool (0.78.0): the sandbox runs real Python (Pyodide from node_modules) in a locked-down Node process, the
// tool's switch and limits, and what the model reads. No network.
import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process'
import net from 'node:net'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_PYTHON_SETTINGS, RUN_PYTHON_TOOL } from '../src/shared/python'
import { isStaticReTool, PRACTICE_HIDDEN_TOOLS } from '../src/shared/re'
import { availableToolsOf } from '../src/shared/toolSession'
import type { McpServerStatus } from '../src/shared/types'
import { formatRun, runInSandbox, runPythonTool, type PythonDeps, type PythonSandboxPaths } from '../src/main/python/sandbox'
import { settingsSchema } from '../src/main/settings/schema'

const app = join(__dirname, '..')
const paths: PythonSandboxPaths = {
  // Node itself here; the app runs its own executable as Node.
  execPath: process.execPath,
  runner: join(app, 'resources', 'python-sandbox', 'runner.cjs'),
  pyodideDir: join(app, 'node_modules', 'pyodide')
}
const run = (code: string, ms = 60_000) => runInSandbox(code, ms, paths)
const SLOW = 90_000

describe('the Python sandbox', () => {
  it('runs Python and returns what it printed and the last value', async () => {
    const r = await run('import math, statistics\nprint(math.factorial(20))\nstatistics.mean([1, 2, 3, 4])')
    expect(r).toMatchObject({ ok: true, sandbox: true, result: '2.5' })
    expect(r.stdout).toBe('2432902008176640000\n')
  }, SLOW)

  it('reports a Python error with its traceback', async () => {
    const r = await run('def f():\n    return 1 / 0\nf()')
    expect(r.ok).toBe(false)
    expect(r.sandbox).toBe(true)
    expect(r.stderr).toContain('ZeroDivisionError')
  }, SLOW)

  it('only has its own in-memory files, and keeps nothing between runs', async () => {
    const a = await run('open("/tmp/x.txt", "w").write("hi")\nopen("/tmp/x.txt").read()')
    expect(a).toMatchObject({ ok: true, result: 'hi' })
    const b = await run('import os\nos.path.exists("/tmp/x.txt")')
    expect(b).toMatchObject({ ok: true, result: 'False' })
    // The real disk is not there: the app's own files are not visible either.
    const c = await run(`import os\nos.path.exists(${JSON.stringify(paths.runner)})`)
    expect(c).toMatchObject({ ok: true, result: 'False' })
  }, SLOW)

  it('gives JavaScript no way out: no require, no Node modules, no network', async () => {
    const js = (expr: string) => run(`from pyodide.code import run_js\nrun_js(${JSON.stringify(expr)})`)
    expect((await js('String(typeof require)')).result).toBe('undefined')
    expect((await js('String(typeof fetch)')).result).toBe('undefined')
    expect((await js('String(typeof WebSocket)')).result).toBe('undefined')
    const builtin = await js('process.getBuiltinModule("fs")')
    expect(builtin.ok).toBe(false)
    expect(builtin.stderr).toContain('Not available in the sandbox')
    const binding = await js('process.binding("fs")')
    expect(binding.ok).toBe(false)
  }, SLOW)

  it('cannot open a connection through the class of process.stdin', async () => {
    let connections = 0
    const server = net.createServer((s) => {
      connections++
      s.end('SECRET')
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    try {
      const port = (server.address() as net.AddressInfo).port
      const js = (expr: string) => run(`from pyodide.code import run_js\nawait run_js(${JSON.stringify(expr)})`)
      const c = await js(`new Promise((done, fail) => { const s = new process.stdin.constructor(); s.on('data', (d) => done(String(d))); s.on('error', fail); s.connect(${port}, '127.0.0.1') })`)
      expect(c.ok).toBe(false)
      expect(c.stderr).toContain('Not available in the sandbox')
      expect(connections).toBe(0)
      // The other ways out of the process that Node keeps on its process object.
      const left = await js(`Promise.resolve(['_debugProcess', '_kill', 'execve', 'loadEnvFile'].map((k) => { try { process[k](0); return k } catch (e) { return e.message } }).join())`)
      expect(left.result).toBe(Array(4).fill('Not available in the sandbox.').join())
    } finally {
      await new Promise<void>((r) => server.close(() => r()))
    }
  }, SLOW)

  it('is stopped at the time limit', async () => {
    const r = await run('while True:\n    pass', 4_000)
    expect(r).toMatchObject({ ok: false, timedOut: true })
    expect(r.stderr).toContain('time limit')
  }, SLOW)

  it('refuses to run without Node\'s permission model', async () => {
    const r = await new Promise<string>((resolve) => {
      const c = spawn(process.execPath, [paths.runner, paths.pyodideDir], { stdio: ['pipe', 'pipe', 'pipe'] })
      let out = ''
      c.stdout.on('data', (d) => (out += d))
      c.on('close', () => resolve(out))
      c.stdin.end(JSON.stringify({ code: 'print(1)' }))
    })
    expect(JSON.parse(r.trim().split('\n').pop()!)).toMatchObject({ ok: false, sandbox: false })
  }, SLOW)

  it('says so when the sandbox cannot start', async () => {
    const r = await runInSandbox('print(1)', 5_000, { ...paths, execPath: join(app, 'no-such-program') })
    expect(r).toMatchObject({ ok: false, sandbox: false })
    expect(r.stderr).toContain('could not start')
  })
})

describe('the run_python tool', () => {
  const deps = (over: Partial<PythonDeps> = {}, s = { enabled: true, timeoutSeconds: 20 }): PythonDeps => ({ paths: () => paths, settings: () => s, ...over })

  it('answers only to its own name and is off until switched on', async () => {
    expect(runPythonTool('grep', {}, deps())).toBeNull()
    expect(await runPythonTool('run_python', { code: 'print(1)' }, undefined)).toMatchObject({ isError: true })
    const off = await runPythonTool('run_python', { code: 'print(1)' }, deps({}, { enabled: false, timeoutSeconds: 20 }))
    expect(off).toMatchObject({ isError: true, text: expect.stringContaining('off') })
    expect(await runPythonTool('run_python', { code: '  ' }, deps())).toMatchObject({ isError: true })
    expect(await runPythonTool('run_python', { code: 'x'.repeat(100_001) }, deps())).toMatchObject({ isError: true })
  })

  it('keeps the time the model asks for within the limit in Settings', async () => {
    const seen: number[] = []
    // A fake process that never answers: the tool's timer ends it, and the message names the time used.
    const fake = (_cmd: string, _args: string[], _o: SpawnOptions): ChildProcess => {
      const c = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'])
      seen.push(Date.now())
      return c
    }
    const a = await runPythonTool('run_python', { code: 'x', timeout_seconds: 999 }, deps({ spawn: fake }, { enabled: true, timeoutSeconds: 2 }))
    expect(a!.text).toContain('Stopped after 2 seconds')
    const b = await runPythonTool('run_python', { code: 'x', timeout_seconds: 1 }, deps({ spawn: fake }, { enabled: true, timeoutSeconds: 2 }))
    expect(b!.text).toContain('Stopped after 1 seconds')
    expect(seen).toHaveLength(2)
  }, 20_000)

  it('runs code and shows the model its output', async () => {
    const r = await runPythonTool('run_python', { code: 'print(sum(range(101)))' }, deps())
    expect(r).toEqual({ text: '5050', isError: false })
  }, SLOW)
})

describe('what the model reads', () => {
  it('joins output, the last value and errors, and cuts long output', () => {
    expect(formatRun({ ok: true, sandbox: true, stdout: 'a\n', stderr: '', result: '3' })).toBe('a\n[last value] 3')
    expect(formatRun({ ok: false, sandbox: true, stdout: '', stderr: 'Traceback\n', result: null })).toBe('[stderr]\nTraceback')
    expect(formatRun({ ok: true, sandbox: true, stdout: '', stderr: '', result: null })).toBe('(no output)')
    expect(formatRun({ ok: true, sandbox: true, stdout: 'x'.repeat(30_000), stderr: '', result: null })).toContain('[output cut at 20,000 characters]')
  })
})

describe('the switch and approvals', () => {
  const t = (name: string) => ({ qualifiedName: `rulz__${name}`, server: 'rulz', name, inputSchema: { type: 'object' } })
  const servers: McpServerStatus[] = [{ name: 'rulz', transport: 'builtin', state: 'connected', tools: [t('list_directory'), t('run_python')], log: [] }]

  it('hides the tool until it is on, and in practice sessions', () => {
    const names = (python?: { enabled: boolean }, practice = false) => availableToolsOf(servers, { disabledTools: [], python }, { practice }).map((x) => x.qualifiedName)
    expect(names()).toEqual(['rulz__list_directory'])
    expect(names({ enabled: false })).toEqual(['rulz__list_directory'])
    expect(names({ enabled: true })).toEqual(['rulz__list_directory', RUN_PYTHON_TOOL])
    expect(names({ enabled: true }, true)).toEqual(['rulz__list_directory'])
    expect(PRACTICE_HIDDEN_TOOLS).toContain(RUN_PYTHON_TOOL)
  })

  it('always asks in RE sessions, like any tool that runs the model\'s code', () => {
    expect(isStaticReTool('rulz', 'run_python')).toBe(false)
    expect(isStaticReTool('rulz', 'list_directory')).toBe(true)
  })

  it('is off by default and keeps the time limit in range', () => {
    expect(DEFAULT_PYTHON_SETTINGS.enabled).toBe(false)
    expect(settingsSchema.parse({}).python).toEqual(DEFAULT_PYTHON_SETTINGS)
    expect(settingsSchema.parse({ python: { enabled: true, timeoutSeconds: 9999 } }).python).toEqual({ enabled: true, timeoutSeconds: 30 })
    expect(settingsSchema.parse({ python: { enabled: true, timeoutSeconds: 60 } }).python).toEqual({ enabled: true, timeoutSeconds: 60 })
  })
})
