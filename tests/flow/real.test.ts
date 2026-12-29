import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { builtinModules } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { build, type Rollup } from 'vite'
import type { RunState } from '@shared/flow/run'
import type { CatalogApp, InstalledInfo } from '@shared/types'
import config from '../../electron.vite.config'
import { Flow, SETTLE_MS, startDetached } from '../../src/main/flow'
import { actOnProcesses } from '../../src/main/process'
import { startCommand, type CommandEnd } from '../../src/runner/command'
import { askRunner, pipeName } from '../../src/runner/lock'
import { endTree, findRoot, listAll } from '../../src/runner/processes'
import { EXIT, serve } from '../../src/runner/service'

// With real programs, so few and short. Everything that is started here is ended by its own id.

const PRETEND = resolve(__dirname, 'pretend.mjs')
const win = process.platform === 'win32'
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
let dir: string

const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}
// (only whole lines: the file is there a moment before its first line is)
const lines = (file: string): Record<string, unknown>[] =>
  existsSync(join(dir, file)) ? readFileSync(join(dir, file), 'utf8').split('\n').slice(0, -1).map((l) => JSON.parse(l) as Record<string, unknown>) : []
const pidIn = (file: string): number => (JSON.parse(readFileSync(join(dir, file), 'utf8')) as { pid: number }).pid
async function until(what: () => boolean, ms = 20_000): Promise<void> {
  for (const from = Date.now(); !what(); await sleep(50)) if (Date.now() - from > ms) throw new Error(`waited too long for ${what.toString()}`)
}

beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-flow-real-'))))
afterEach(async () => {
  const files = ['long.pid', 'helper.pid', 'command.pid'].filter((f) => existsSync(join(dir, f)))
  const own = [...lines('started.jsonl'), ...files.map((f) => JSON.parse(readFileSync(join(dir, f), 'utf8')) as object)] as { pid: number; startedAt: number }[]
  // Never by the id alone: Windows soon gives the id of an ended program to another one. On CI this ended a PowerShell
  // that another test file had just started (2026-12-24).
  const maybe = own.filter((p) => alive(p.pid))
  const all = maybe.length ? await listAll([]) : null
  const left = maybe.flatMap((p) => (all && findRoot(all, { pid: p.pid, startedAt: p.startedAt - 10_000, startedBy: p.startedAt, program: process.execPath })) ?? [])
  await actOnProcesses(left.map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' })))
  await sleep(100)
  rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 })
}, 60_000)

describe.runIf(win)('a real command', () => {
  function start(...args: string[]): { c: ReturnType<typeof startCommand>; said: string[]; events: string[] } {
    const said: string[] = []
    const events: string[] = []
    const c = startCommand({ program: process.execPath, args: [PRETEND, ...args], cwd: dir, onLine: (l) => said.push(l), onEvent: (e) => events.push(e.event) })
    return { c, said, events }
  }
  function runArgs(plan: object): string[] {
    const where = { place: 'this-pc', gpu: null }
    const request = { contract: 1, kind: 'crawl', workflow: 'x', input: null, where, settings: { source: { website: 'https://example.com/' }, keep: '', most: 10, signIn: false } }
    writeFileSync(join(dir, 'request.json'), JSON.stringify(request))
    writeFileSync(join(dir, 'pretend.json'), JSON.stringify({ 'run crawl': [plan] }))
    return ['run', '--kind', 'crawl', '--request', join(dir, 'request.json'), '--out', join(dir, 'out'), '--watch-stdin']
  }

  it('has the right environment, and learns from its input that the runner is gone', async () => {
    process.env.ELECTRON_RUN_AS_NODE = '1'
    const { c, said } = start('env')
    delete process.env.ELECTRON_RUN_AS_NODE
    await until(() => said.includes('input open'))
    expect(JSON.parse(said[0])).toEqual({ RULZ_BACKGROUND: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', ELECTRON_RUN_AS_NODE: null })
    c.letGo()
    expect(await c.ended).toMatchObject({ code: 3 })
    expect(said.at(-1)).toBe('input closed')
  })

  it('survives rubbish and a line without an end', async () => {
    const { c, said, events } = start(...runArgs({ rubbish: true }))
    expect(await c.ended).toMatchObject({ code: 0, last: { event: 'done' } })
    expect(events).toEqual(['progress', 'item', 'progress', 'item', 'progress', 'item', 'done'])
    expect(Math.max(...said.map((l) => l.length))).toBe(64 * 1024)
  })

  it('is busy while another one works in its folder, and no longer once that one was ended hard', async () => {
    const args = runArgs({})
    writeFileSync(join(dir, 'pretend.json'), JSON.stringify({ 'run crawl': [{ items: 1000 }, {}] }))
    const first = start(...args)
    await until(() => first.events.includes('item'))
    expect(await start(...args).c.ended).toMatchObject({ code: 2, last: { event: 'error', code: 'busy', retry: true } })
    process.kill(first.c.pid!)
    await first.c.ended
    // (Windows may give the id of the ended one to a program that goes on, here this one: that keeps nobody out)
    writeFileSync(join(dir, 'out', 'job.lock'), String(process.pid))
    expect(await start(...args).c.ended).toMatchObject({ code: 0, last: { event: 'done' } })
  }, 30_000)

  it('has ended when its program has, also while something it left holds its output open', async () => {
    const { c, said, events } = start(...runArgs({ crash: 'start', child: true }))
    const end = await Promise.race([c.ended, sleep(15_000)])
    expect(end).toMatchObject({ code: 1 })
    expect(alive(lines('started.jsonl')[0].pid as number)).toBe(true)
    // it goes on printing, but speaks for the command no more
    const [told, printed] = [events.length, said.length]
    await until(() => said.length > printed + 2)
    expect(events).toHaveLength(told)
  }, 20_000)

  it('says when it cannot be started', async () => {
    const c = startCommand({ program: join(dir, 'none.exe'), args: [], cwd: dir, onLine: () => undefined, onEvent: () => undefined })
    expect(c.pid).toBeNull()
    expect((await c.ended).notStarted).toMatch(/ENOENT/)
  })

  it('is ended with all it started, besides its long job and the starter before that', async () => {
    const marks = [join(dir, 'request.json'), '--watch-stdin']
    const { c } = start('starter', 'tree', ...marks)
    let end: CommandEnd | null = null
    void c.ended.then((e) => (end = e))
    await until(() => ['long.pid', 'helper.pid', 'command.pid'].every((f) => existsSync(join(dir, f))))
    await sleep(200)
    const job = { contract: 1 as const, key: 'rulz-flow-9f3a51c27be04d18', state: 'started' as const, programs: [JSON.parse(readFileSync(join(dir, 'long.pid'), 'utf8'))], rentals: [] }
    const root = { pid: c.pid!, startedAt: c.startedAt, startedBy: c.startedBy, program: process.execPath, endedAt: null, own: true }
    // (by id and start time: a moment after a program has ended, its id can be another's)
    const ids = [pidIn('command.pid'), pidIn('helper.pid'), c.pid!]
    const before = (await listAll([]))!.filter((p) => ids.includes(p.pid))
    expect(before.map((p) => p.pid).sort()).toEqual([...ids].sort())
    expect(await endTree([root], marks, () => job, { list: listAll, act: actOnProcesses, sleep, now: Date.now })).toMatchObject({ clean: true })
    await until(() => end !== null)
    const starter = lines('started.jsonl').find((p) => (p.args as string[])[0] === 'starter')!.pid as number
    const now = (await listAll([]))!
    expect(before.filter((b) => now.some((p) => p.pid === b.pid && (p.created === b.created || !p.created)))).toEqual([])
    expect([starter, pidIn('long.pid')].map(alive)).toEqual([true, true])
  }, 60_000)
})

describe('the program file of the runner', () => {
  let out: string
  let chunks: Rollup.OutputChunk[]
  beforeAll(async () => {
    out = mkdtempSync(join(tmpdir(), 'rulz-flow-runner-'))
    const { main } = config as { main: { resolve: object; build: { rollupOptions: { input: Record<string, string> } } } }
    // (as electron-vite builds the launcher and the runner: both at once, so they may share parts)
    const built = await build({
      configFile: false, logLevel: 'silent', resolve: main.resolve, ssr: { noExternal: true },
      build: {
        ssr: true, outDir: out, emptyOutDir: false, minify: false, target: 'node24',
        rollupOptions: { input: main.build.rollupOptions.input, external: ['electron'], output: { format: 'cjs', entryFileNames: '[name].js', chunkFileNames: 'chunks/[name]-[hash].js' } }
      }
    })
    chunks = (built as Rollup.RollupOutput).output.filter((c): c is Rollup.OutputChunk => c.type === 'chunk')
  }, 120_000)
  afterAll(() => rmSync(out, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }))

  it('needs nothing but Node, and can list the machines on vast.ai but not rent, stop or delete one', () => {
    const found = new Set<string>()
    const outside = new Set<string>()
    const follow = (file: string): void => {
      const chunk = chunks.find((c) => c.fileName === file)
      if (!chunk) return void outside.add(file)
      if (found.has(file)) return
      found.add(file)
      for (const i of [...chunk.imports, ...chunk.dynamicImports]) follow(i)
    }
    follow('runner.js')
    for (const m of outside) expect(builtinModules, m).toContain(m.replace(/^node:/, ''))
    const modules = chunks.filter((c) => found.has(c.fileName)).flatMap((c) => c.moduleIds).map((m) => m.replaceAll('\\', '/').split('/src/').pop()!)
    expect(modules).toContain('runner/engine.ts')
    // (the check itself works: the launcher has both)
    expect(chunks.find((c) => c.fileName === 'index.js')!.imports).toContain('electron')
    // Its own client, which knows the list only, the key, and the rules of the record. Not the client of the Rentals page
    // (main/vastApi.ts, main/rentals.ts), which can stop and delete.
    expect(modules.filter((m) => /vast|rental|keys|electron|main\/(index|apps|ipc|store)/i.test(m)).sort()).toEqual(['main/keys.ts', 'runner/rentals.ts', 'runner/vastList.ts', 'shared/flow/rentals.ts'])
    const code = chunks.filter((c) => found.has(c.fileName)).map((c) => c.code).join('\n')
    expect(code).not.toMatch(/require\(["'`]electron|cloud\.vast\.ai/)
    // One address, one place that asks it, and only with GET.
    expect(code.match(/https:\/\/[^"'`\s)]*/g)).toEqual(['https://console.vast.ai/api'])
    expect(code.match(/\bfetch\(/g)).toHaveLength(1)
    // (main/process.ts asks the web pages of apps on this PC with node:http, which cannot reach an https address)
    expect(code.match(/node_http\.\w+/g)).toEqual(['node_http.get'])
    expect(code.match(/.*(= *require\(["'`](node:)?(https|http2|tls)["'`]\)|["'`](PUT|POST|PATCH|DELETE)["'`]|\/asks\/).*/g)).toBeNull()
    expect(code.match(/method: *["'`]\w+["'`]/g)).toEqual(['method: "GET"'])
    const paths = [...code.matchAll(/["'`](\/v\d\/[^"'`]*)/g)].map((m) => m[1].replace(/\$\{.*/, ''))
    expect(paths.sort()).toEqual(['/v0/instances/', '/v1/instances/?limit='])
  })

  it('writes an error that nothing caught into its log', () => {
    const folder = mkdtempSync(join(dir, 'flow-'))
    const trap = join(dir, 'trap.cjs')
    writeFileSync(trap, "process.nextTick(() => { throw new Error('out of the blue') })")
    const args = ['--require', trap, join(out, 'runner.js'), '--data', dir, '--folder', folder]
    expect(spawnSync(process.execPath, args, { windowsHide: true, timeout: 20_000 }).status).toBe(EXIT.error)
    expect(readFileSync(join(folder, 'runner.log'), 'utf8')).toMatch(/uncaughtException\): Error: out of the blue/)
  })

  // ---------- The launcher's side, the runner and the job commands, all of them real ----------

  const where = { place: 'this-pc', gpu: null }
  const steps = [
    { id: 'collect', type: 'job', app: 'web-crawler', kind: 'crawl', input: null, where, settings: { source: { website: 'https://example.com/' }, keep: '', most: 10, signIn: false } },
    { id: 'look', type: 'review', of: 'collect' },
    { id: 'train', type: 'job', app: 'web-crawler', kind: 'train', input: 'collect', where, settings: { config: { name: 'a', value: 1 }, name: 'mira', trigger: 'mira' } }
  ]
  const app = { id: 'web-crawler', name: 'Pretend', jobs: { file: 'jobs.json', module: 'pretend', python: 'node.exe', kinds: ['crawl', 'train'] } } as unknown as CatalogApp

  function launcher(): Flow {
    const userData = join(dir, 'data')
    mkdirSync(userData, { recursive: true })
    writeFileSync(join(dir, 'jobs.json'), JSON.stringify({ version: 1, kinds: ['crawl', 'train'] }))
    return new Flow({
      userData, program: process.execPath, runner: join(out, 'runner.js'), findApp: () => app, isBusy: () => false,
      installed: () => ({ dir, version: '1.0.0' }) as InstalledInfo,
      start: (args) => {
        // Node is no Python: the pretend app is this file instead of a module.
        const file = join(userData, 'flow', 'apps.json')
        const apps = JSON.parse(readFileSync(file, 'utf8')) as { apps: Record<string, object> }
        Object.assign(apps.apps['web-crawler'], { program: process.execPath, args: [PRETEND] })
        writeFileSync(file, JSON.stringify(apps))
        return startDetached(process.execPath, [join(out, 'runner.js'), ...args], userData)
      }
    })
  }

  it.runIf(win)('runs a workflow to its end, though it is ended hard in the middle of a training run', async () => {
    writeFileSync(join(dir, 'pretend.json'), JSON.stringify({ 'run train': [{ longMs: 6000 }] }))
    const flow = launcher()
    const folder = await flow.create(join(dir, 'runs'), { name: 'mira', steps })
    const state = (): RunState | null => (existsSync(join(folder, 'state.json')) ? (JSON.parse(readFileSync(join(folder, 'state.json'), 'utf8')) as RunState) : null)
    const pipe = pipeName(join(dir, 'data'))

    expect(await flow.send(folder, { request: 'start' })).toBeNull()
    await until(() => state()?.status === 'waiting-for-you')
    await until(() => state()?.command === null)
    while (await askRunner(pipe)) await sleep(50)

    expect(await flow.send(folder, { request: 'continue', step: 'look', attempt: 1, leaveOut: ['0002'], captions: {} })).toBeNull()
    await until(() => lines('started.jsonl').length === 1 && state()?.command !== null)
    const runner = await askRunner(pipe)
    if (!runner || runner === 'unknown') throw new Error('no runner')
    expect(runner).toMatchObject({ folder, apps: ['web-crawler'] })
    expect(runner.pid).not.toBe(process.pid)
    expect(await flow.blocks('web-crawler')).toMatch(/^The workflow mira is running and uses Pretend\./)
    expect(await flow.blocks('other')).toBeNull()
    // a second runner does not touch it
    expect(await serve({ userData: join(dir, 'data'), folder, version: '1', lockMs: 0, log: () => undefined })).toBe(EXIT.otherRunner)

    const command = state()!.command!
    process.kill(runner.pid)
    await until(() => !alive(runner.pid))
    // Node ends the command with it, so it never sees its input close. The long job was started apart, and lives on.
    await until(() => !alive(command.pid))
    expect(alive(lines('started.jsonl')[0].pid as number)).toBe(true)
    // (Windows needs a moment to take the pipe away)
    while (await askRunner(pipe)) await sleep(50)
    // (a request that was just taken counts for two seconds more)
    await sleep(SETTLE_MS)
    expect(await flow.blocks('web-crawler')).toBeNull()
    expect(state()?.status).toBe('working')

    expect(await flow.send(folder, { request: 'resume' })).toBeNull()
    // (this once took more than 40 s on CI: say what it was at)
    await until(() => state()?.status === 'done', 40_000).catch(async (e: Error) => {
      const files = readdirSync(folder, { recursive: true, encoding: 'utf8' }).filter((f) => /\.(log|jsonl)$|job\.json$/.test(f))
      const said = files.map((f) => `--- ${f}\n${readFileSync(join(folder, f), 'utf8').slice(-3000)}`)
      throw new Error([e.message, JSON.stringify(state()), `runner: ${JSON.stringify(await askRunner(pipe))}`, ...said].join('\n'))
    })
    expect(lines('started.jsonl')).toHaveLength(1)
    const made = readFileSync(join(dir, 'made.txt'), 'utf8').trim().split('\n')
    expect(new Set(made).size).toBe(made.length)
    expect(made).toHaveLength(6)
    while (await askRunner(pipe)) await sleep(50)
  }, 90_000)
})
