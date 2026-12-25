// Starts the small Electron app of previewDriver.ts and runs functions in it.
import { fork, type ChildProcess } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { build } from 'esbuild'
import type { PreviewTools } from './previewDriver'

export interface PreviewHarness {
  /** Runs `fn` in Electron's main process. It is sent as text, so it can only use its two arguments. */
  run<T, A = undefined>(fn: (t: PreviewTools, arg: A) => T | Promise<T>, arg?: A): Promise<T>
  stop(): Promise<void>
}

export async function startPreviewHarness(base: string, env: Record<string, string> = {}): Promise<PreviewHarness> {
  const driver = join(base, 'previewDriver.cjs')
  await build({
    entryPoints: [resolve(__dirname, 'previewDriver.ts')],
    bundle: true,
    platform: 'node',
    format: 'cjs',
    target: 'node22',
    external: ['electron'],
    outfile: driver,
    alias: { '@shared': resolve(__dirname, '../../src/shared') },
    logLevel: 'silent'
  })
  const userData = join(base, 'user-data')
  mkdirSync(userData, { recursive: true })
  const electronPath = (await import('electron')).default as unknown as string
  // NODE_OPTIONS of the test runner is not for Electron, and ELECTRON_RUN_AS_NODE would start it as plain Node.
  const { NODE_OPTIONS: _options, ELECTRON_RUN_AS_NODE: _asNode, ...rest } = process.env
  const child: ChildProcess = fork(driver, [], { execPath: electronPath, execArgv: [], env: { ...rest, PREVIEW_TEST_USER_DATA: userData, ...env }, stdio: ['ignore', 'pipe', 'pipe', 'ipc'] })
  let output = ''
  for (const s of [child.stdout, child.stderr]) s?.on('data', (d: Buffer) => (output = (output + d.toString()).slice(-4000)))
  const waiting = new Map<number, { ok: (v: unknown) => void; fail: (e: Error) => void }>()
  const exited = new Promise<void>((r) =>
    child.once('exit', (code) => {
      for (const w of waiting.values()) w.fail(new Error(`Electron ended (${code}):\n${output}`))
      waiting.clear()
      r()
    })
  )
  child.on('message', (m: { id: number; value?: unknown; error?: string }) => {
    const w = waiting.get(m.id)
    waiting.delete(m.id)
    if (m.error !== undefined) w?.fail(new Error(m.error))
    else w?.ok(m.value)
  })
  let next = 0
  const reply = (id: number): Promise<unknown> => new Promise((ok, fail) => waiting.set(id, { ok, fail }))
  await reply(0)
  return {
    run: <T, A>(fn: (t: PreviewTools, arg: A) => T | Promise<T>, arg?: A) => {
      const id = ++next
      const done = reply(id) as Promise<T>
      child.send({ id, code: fn.toString(), arg })
      return done
    },
    stop: async () => {
      if (child.exitCode === null && child.connected) child.send({ id: ++next, code: '({ app }) => app.exit(0)', arg: null })
      const timer = setTimeout(() => child.kill('SIGKILL'), 5000)
      await exited
      clearTimeout(timer)
    }
  }
}
