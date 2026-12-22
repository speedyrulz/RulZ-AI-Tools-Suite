// Regression tests of the 2026-12-22 audit: own server, Server URL card, cloud keys, queue, history and Re-run. The stores
// and the card need DOM types, so they are loaded by path at run time with a mocked window.rulz.
import { EventEmitter } from 'node:events'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RECIPE, type MergeJob } from '@shared/merge'
import { QUEUE_KINDS, type QueueAddRequest, type QueueKind } from '@shared/queue'
import { DEFAULT_SETTINGS } from '@shared/types'
import { ComfyClient } from '../src/main/comfy/client'
import { normalizeServerUrl } from '../src/main/comfy/parse'
import { HistoryStore, type StoredEntry } from '../src/main/history/store'
import { MergeRunner } from '../src/main/merge/runner'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { QueueService, type JobView, type QueueAdapter, type TargetNow } from '../src/main/queue/service'
import { OwnServer } from '../src/main/server/ownServer'
import { processQueryScript } from '../src/main/win/processInfo'
import { comfyCommandLine, FakeProcessTable, FakeServerProcess, MemServerFiles } from './fixtures/fakeServer'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
type Handler = (payload: unknown) => void
const invoke = vi.fn()
const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
function freshWindow(): void {
  vi.resetModules()
  invoke.mockReset()
  for (const f of Object.values(toast)) f.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: { invoke, on: (_ch: string, _h: Handler) => () => undefined },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
}
const flush = (ms = 0): Promise<void> => new Promise((r) => setTimeout(r, ms))

// ---- own server ----

describe('own server', () => {
  const PORT = 8288
  const BASE = 'C:\\b\\comfy'
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  function harness() {
    const procs: FakeServerProcess[] = []
    const table = new FakeProcessTable()
    const live = { up: true }
    const server = new OwnServer({
      settings: () => ({ ...DEFAULT_SETTINGS.ownServer, baseDir: BASE, stopTimeoutSec: 1 }),
      probe: async () => (live.up ? { argv: ['C:\\ai\\ComfyUI\\main.py', '--base-directory', BASE, '--port', String(PORT)], devices: ['cpu'] } : null),
      startProcess: (launch) => {
        const p = new FakeServerProcess(launch)
        procs.push(p)
        return p
      },
      queryProcess: (pid) => table.query(pid),
      sendCtrlC: async () => 0,
      killTree: async () => true,
      files: new MemServerFiles()
    })
    const boot = async (pid: number, text: string): Promise<void> => {
      await vi.advanceTimersByTimeAsync(0)
      table.add(pid, '2026-12-20T10:00:00.0000000Z', comfyCommandLine(BASE, PORT))
      procs[procs.length - 1].announce(pid)
      procs[procs.length - 1].say(text)
    }
    return { server, procs, live, boot }
  }

  it('the error of a failed start shows only the output of that start', async () => {
    const h = harness()
    const first = h.server.start(PORT)
    await h.boot(42, 'OLD RUN: out of memory\nOLD half line')
    await vi.advanceTimersByTimeAsync(1000)
    expect((await first).status).toBe('running')
    const stop = h.server.stop()
    await vi.advanceTimersByTimeAsync(5000)
    expect((await stop).status).toBe('stopped')

    h.live.up = false
    const second = h.server.start(PORT)
    await h.boot(43, 'NEW RUN: unrecognized arguments: --foo\n')
    h.procs[1].exit(2)
    await vi.advanceTimersByTimeAsync(2000)
    const st = await second
    expect(st.status).toBe('error')
    expect(st.error).toContain('NEW RUN')
    expect(st.error).not.toContain('OLD')
    expect(h.server.logTail()).not.toContain('OLD')
  })

  it('the message after an unconfirmed stop names only what the page offers', async () => {
    const h = harness()
    const start = h.server.start(PORT)
    await h.boot(42, 'x\n')
    await vi.advanceTimersByTimeAsync(1000)
    await start
    h.procs[0].stopEnds = 'never'
    const stop = h.server.stop()
    await vi.advanceTimersByTimeAsync(60000)
    const st = await stop
    expect(st.status).toBe('error')
    expect(st.error).toContain('could not be confirmed stopped')
    expect(st.error).not.toContain('Try Stop again')
    expect(st.error).toContain('start the server again')
  })

  it('asks PowerShell for UTF-8, and goes on without it when the console refuses', () => {
    const lines = processQueryScript(42).split('\n')
    const at = lines.findIndex((l) => l.includes('[Console]::OutputEncoding = [System.Text.Encoding]::UTF8'))
    expect(at).toBeGreaterThanOrEqual(0)
    expect(lines[at]).toMatch(/^try \{ .* \} catch \{ \}$/)
    expect(at).toBeLessThan(lines.findIndex((l) => l.includes('ConvertTo-Json')))
  })
})

// ---- Server URL card ----

describe('Server URL card', () => {
  async function show(typed: string, over: Record<string, unknown> = {}): Promise<string> {
    freshWindow()
    const { useApp } = await load('stores/app.ts')
    const { UrlCard } = await load('components/server/UrlCard.tsx')
    let status: Record<string, unknown> = { url: null, reachable: false, own: false, version: null, devices: [], sharedQueueAccepted: false, error: null }
    // What the main process answers for this text.
    try {
      status = { ...status, url: normalizeServerUrl(typed), reachable: true, version: '0.49' }
    } catch (e) {
      status = { ...status, error: (e as Error).message }
    }
    // A static render reads the initial state.
    Object.assign(useApp.getInitialState(), { status: { ...status, ...over } })
    return renderToStaticMarkup(createElement(UrlCard, { url: typed, onUrl: async () => undefined }))
  }

  it.each(['http://127.0.0.1:8188', '127.0.0.1:8188/', 'http://127.0.0.1:8188/#2f1c-workflow', 'http://127.0.0.1:8188/some/path?x=1', 'http://gpu-box:80', 'HTTP://GPU-Box:8188'])(
    'shows the status and the accept button for %s',
    async (typed) => {
      const html = await show(typed)
      expect(html).toContain('Reachable')
      expect(html).toContain('Use this server')
    }
  )
  it.each([
    ['ftp://127.0.0.1:8188', 'Only http:// and https:// addresses work'],
    ['http://127.0.0.1:81888', 'is not a valid server address']
  ])('shows why %s cannot be used', async (typed, text) => {
    expect(await show(typed)).toContain(text)
  })
  it('shows nothing for a status of another address, of other wrong text, of the own server, or for an empty field', async () => {
    expect(await show('http://127.0.0.1:8188', { url: 'http://127.0.0.1:8189' })).not.toContain('Reachable')
    expect(await show('http://127.0.0.1:81888', { error: 'Only http:// and https:// addresses work (got ftp://).' })).not.toContain('Not reachable')
    expect(await show('http://127.0.0.1:8188', { own: true })).not.toContain('Reachable')
    expect(await show('')).not.toContain('Not reachable')
  })
})

// ---- cloud keys ----

describe('import from a .env file', () => {
  it('says nothing when the file dialog was cancelled', async () => {
    freshWindow()
    const { useKeys } = await load('stores/keys.ts')
    const status = { set: { VAST_API_KEY: true }, from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null } }
    invoke.mockImplementation(async (ch: string) => (ch === 'keys:importEnv' ? null : status))
    await useKeys.getState().importEnv()
    expect(toast.info).not.toHaveBeenCalled()
    expect(toast.error).not.toHaveBeenCalled()
    expect(useKeys.getState()).toMatchObject({ busy: false, status })
  })
})

// ---- queue ----

describe('queue', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())
  const settle = (ms = 0): Promise<unknown> => vi.advanceTimersByTimeAsync(ms)

  function rig(kind: QueueKind, over: Partial<QueueAdapter>) {
    const jobs = new Map<string, JobView>()
    const make = (k: QueueKind): QueueAdapter => ({
      kind: k,
      needsTarget: k === 'merge' || k === 'grid',
      usesLocalFiles: () => false,
      changedText: 'changed',
      validate: (r) => r as never,
      title: () => k,
      stamp: async () => null,
      precheck: async () => ({ problems: [], memory: null }),
      start: async () => {
        const j: JobView = { id: 'j1', status: 'running', error: null }
        jobs.set(j.id, j)
        return j
      },
      find: (id) => jobs.get(id) ?? null,
      cancel: async () => undefined,
      onJob: () => () => undefined,
      ...(k === kind ? over : {})
    })
    const live = { target: { ok: true, target: { mode: 'own' } } as TargetNow }
    const q = new QueueService({
      store: { load: async () => ({ file: null, notice: null, locked: null }), save: async () => undefined, whenIdle: async () => undefined },
      adapters: Object.fromEntries(QUEUE_KINDS.map((k) => [k, make(k)])) as Record<QueueKind, QueueAdapter>,
      host: {
        busyWhat: () => null,
        target: async () => live.target,
        place: () => ({ mode: 'own' }),
        wsl: () => ({ comfyDir: '', modelsDir: '' }),
        freeOwnServer: async () => undefined
      },
      onState: () => undefined
    })
    return { q, live, jobs }
  }
  const add = (kind: QueueKind): QueueAddRequest => ({ kind, recipe: {} }) as unknown as QueueAddRequest

  it.each(['precheck', 'start'] as const)('keeps the job waiting when ComfyUI goes away during its %s', async (where) => {
    const r = rig('merge', {
      [where]: async () => {
        r.live.target = { ok: false, reason: 'The own server is not running.' }
        throw new Error('Could not reach http://127.0.0.1:8288/object_info: connect ECONNREFUSED')
      }
    })
    await r.q.add(add('merge'))
    r.q.start()
    await settle()
    expect(r.q.get()).toMatchObject({ running: false, pauseReason: 'The own server is not running.' })
    expect(r.q.get().entries[0]).toMatchObject({ status: 'waiting', error: null })
  })
  it.each(['precheck', 'start'] as const)('still fails a job that a server which answers refuses during its %s', async (where) => {
    const r = rig('merge', {
      [where]: async () => {
        throw new Error('That model is not on the server.')
      }
    })
    await r.q.add(add('merge'))
    r.q.start()
    await settle()
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: 'That model is not on the server.' })
  })
  it('a job that needs no server fails as before, also when no server answers', async () => {
    const r = rig('extract', {
      start: async () => {
        throw new Error('The disk is full.')
      }
    })
    r.live.target = { ok: false, reason: 'none' }
    await r.q.add(add('extract'))
    r.q.start()
    await settle()
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: 'The disk is full.' })
  })
  it('says on the entry that a cancel pressed during the start did not work', async () => {
    let go: () => void = () => undefined
    const r = rig('merge', {
      start: async () => {
        await new Promise<void>((done) => (go = done))
        const j: JobView = { id: 'j1', status: 'running', error: null }
        r.jobs.set('j1', j)
        return j
      },
      cancel: async () => {
        throw new Error('No answer after 10 s.')
      }
    })
    await r.q.add(add('merge'))
    r.q.start()
    await settle()
    await r.q.cancelCurrent()
    go()
    await settle()
    const e = r.q.get().entries[0]
    expect(e.status).toBe('running')
    expect(e.note).toBe('The cancel pressed while this job was starting did not work: No answer after 10 s.')
    void r.q.dispose()
  })
  it('keeps what a cancelled job says: the server may not have been told', async () => {
    const r = rig('merge', {})
    await r.q.add(add('merge'))
    r.q.start()
    await settle()
    r.jobs.set('j1', { id: 'j1', status: 'cancelled', error: 'The merge may still finish there.' })
    await settle(2000)
    expect(r.q.get().entries[0]).toMatchObject({ status: 'cancelled', error: null, note: 'The merge may still finish there.' })
  })
})

// ---- queue: a merge whose answer was lost ----

describe('a queued merge whose POST /prompt has no known outcome', () => {
  const objectInfo = { UNETLoader: { input: { required: { unet_name: [['a.safetensors', 'b.safetensors']] } } }, ModelSave: {}, ModelMergeSimple: {} }
  const recipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'big' }

  /** The real queue, adapters, runner and client on a server that answers the first POST /prompt with `first`. */
  async function lost(first: (res: ServerResponse, req: IncomingMessage) => void) {
    const s = { accepted: 0, silent: false }
    const srv = createServer((req, res) => {
      req.resume()
      req.on('end', () => {
        if (req.url === '/prompt') {
          if (++s.accepted > 1) return void res.end(JSON.stringify({ prompt_id: `p${s.accepted}`, number: 1 }))
          s.silent = true
          return first(res, req)
        }
        if (!s.silent) res.end(JSON.stringify(req.url === '/object_info' ? objectInfo : {}))
      })
    })
    await new Promise<void>((done) => srv.listen(0, '127.0.0.1', done))
    const url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`
    const runner = new MergeRunner({
      client: () => Object.assign(new ComfyClient(url, { timeoutMs: 300 }), { openEvents: () => ({ close: () => undefined }) }),
      getConnection: async () => ({ url, reachable: true, own: false, sharedQueueAccepted: true, version: '1' }),
      getOwnRecord: () => null,
      ownSettings: () => DEFAULT_SETTINGS.ownServer,
      appVersion: '0',
      pollMs: 3_600_000
    })
    const idle = new EventEmitter()
    const q = new QueueService({
      store: { load: async () => ({ file: null, notice: null, locked: null }), save: async () => undefined, whenIdle: async () => undefined },
      adapters: buildAdapters({ merge: runner, lora: idle, extract: idle, combine: idle, quant: idle, grids: idle, settings: () => DEFAULT_SETTINGS.ownServer, ownRecord: () => null } as unknown as AdapterServices),
      host: {
        busyWhat: () => null,
        target: async () => (s.silent ? { ok: false, reason: 'No answer from /system_stats' } : { ok: true, target: { mode: 'url', url } }),
        place: () => ({ mode: 'url', url }),
        wsl: () => ({ comfyDir: '', modelsDir: '' }),
        freeOwnServer: async () => undefined
      },
      onState: () => undefined,
      pollMs: 5
    })
    await q.add({ kind: 'merge', recipe } as unknown as QueueAddRequest)
    const close = async (): Promise<void> => {
      void q.dispose()
      srv.closeAllConnections()
      await new Promise((done) => srv.close(done))
    }
    return { q, s, close }
  }

  it.each<[string, (res: ServerResponse, req: IncomingMessage) => void]>([
    ['a timeout', () => undefined],
    ['a reset connection', (_res, req) => void req.socket.destroy()],
    ['a gateway that gave up', (res) => void res.writeHead(504).end('timeout')],
    ['an unreadable answer', (res) => void res.end('<html>')]
  ])('ends as an error after %s, and Start queue does not send it again', async (_what, first) => {
    const r = await lost(first)
    try {
      r.q.start()
      await vi.waitFor(() => expect(r.q.get().running).toBe(false), { timeout: 10_000 })
      expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: expect.stringContaining('may have accepted this merge') })
      r.s.silent = false
      r.q.start()
      await vi.waitFor(() => expect(r.q.get().running).toBe(false), { timeout: 10_000 })
      expect(r.s.accepted).toBe(1)
    } finally {
      await r.close()
    }
  })
  it('keeps the warning on an entry that was cancelled meanwhile', async () => {
    const r = await lost(() => undefined)
    try {
      r.q.start()
      await vi.waitFor(() => expect(r.s.accepted).toBe(1), { timeout: 10_000 })
      await r.q.cancelCurrent()
      await vi.waitFor(() => expect(r.q.get().running).toBe(false), { timeout: 10_000 })
      expect(r.q.get().entries[0]).toMatchObject({ status: 'cancelled', note: expect.stringContaining('may have accepted this merge') })
    } finally {
      await r.close()
    }
  })
  it('the client knows which failures cannot have queued the prompt', async () => {
    const srv = createServer((req, res) => {
      req.resume()
      res.writeHead(Number(req.headers['x-status'] ?? 500)).end('{}')
    })
    await new Promise<void>((done) => srv.listen(0, '127.0.0.1', done))
    const port = (srv.address() as AddressInfo).port
    const send = (status: number): Promise<unknown> =>
      new ComfyClient(`http://127.0.0.1:${port}`, { fetch: (u, i) => fetch(u, { ...i, headers: { 'x-status': String(status) } }) }).queuePrompt({}, 'c')
    for (const status of [400, 401, 500]) await expect(send(status)).rejects.toMatchObject({ maybeSent: false })
    for (const status of [200, 502, 503, 504, 524]) await expect(send(status)).rejects.toMatchObject({ maybeSent: true })
    srv.closeAllConnections()
    await new Promise((done) => srv.close(done))
    // A port nobody listens on, and never used before: no old connection is left in the pool. localhost can stand for two addresses.
    const unused = createServer()
    await new Promise<void>((done) => unused.listen(0, '127.0.0.1', done))
    const free = (unused.address() as AddressInfo).port
    await new Promise((done) => unused.close(done))
    for (const host of ['127.0.0.1', 'localhost']) {
      await expect(new ComfyClient(`http://${host}:${free}`).queuePrompt({}, 'c')).rejects.toMatchObject({ unreachable: true, maybeSent: false })
    }
  })
})

// ---- history ----

describe('history', () => {
  it('a removed entry does not come back when its job reports again (Move into models)', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'history-'))
    try {
      const entry = (id: string, movedTo: string | null): StoredEntry => ({
        kind: 'merge',
        job: { id, recipe: DEFAULT_RECIPE, status: 'done', createdAt: 1, finishedAt: 2, progress: null, error: null, output: { movedTo } } as unknown as MergeJob
      })
      const s = new HistoryStore({ dir })
      await s.record(entry('a', null))
      await s.record(entry('b', null))
      await s.remove('merge', 'a')
      expect(await s.record(entry('a', 'C:\\models\\a.safetensors'))).toBe(false)
      expect(await s.record(entry('b', 'C:\\models\\b.safetensors'))).toBe(true)
      expect((await s.list()).map((e) => e.job.id)).toEqual(['b'])
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})

// ---- Re-run ----

describe('Re-run stops when the form is edited while it waits', () => {
  const connected = { url: 'http://127.0.0.1:8188', reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null }
  const workflow = { path: 'C:\\w\\flow.json', name: 'flow.json', error: null, warnings: [], modelLoader: { nodeId: '1', classType: 'UNETLoader' }, promptInput: { nodeId: '2', input: 'text' }, seedInputs: [], imageOutputs: ['3'], defaultPrompt: null }
  const calls = (ch: string): unknown[][] => invoke.mock.calls.filter((c) => c[0] === ch)

  it.each([true, false])('quantize (edited: %s)', async (edited) => {
    freshWindow()
    const { useQuant } = await load('stores/quant.ts')
    const { useHistory } = await load('stores/history.ts')
    let probed: () => void = () => undefined
    invoke.mockImplementation(async (ch: string, a: unknown) => {
      if (ch === 'quant:probe') return new Promise((r) => (probed = () => r({ ok: true, problems: [] })))
      if (ch === 'quant:inspect') return { name: a, problems: [], warnings: [], layers: 10, blockedReason: null }
      if (ch === 'quant:start') return { id: 'n', recipe: a, status: 'running', createdAt: 2 }
      return []
    })
    const run = useHistory.getState().rerun({ kind: 'quantize', job: { id: 'x', recipe: { source: 'old.safetensors', format: 'int8_convrot', outputName: 'old_int8' }, status: 'done', createdAt: 1 } })
    await flush(5)
    if (edited) useQuant.getState().setSource('other.safetensors')
    await flush()
    probed()
    await run
    expect(calls('quant:start')).toHaveLength(edited ? 0 : 1)
    if (edited) expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/changed/))
  })

  it.each([true, false])('sweep, while its workflow file loads (edited: %s)', async (edited) => {
    freshWindow()
    ;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
    const { useApp } = await load('stores/app.ts')
    const { useMerge } = await load('stores/merge.ts')
    const { useGrid } = await load('stores/grid.ts')
    const { useHistory } = await load('stores/history.ts')
    useApp.setState({ status: connected })
    const start = vi.fn(async () => undefined)
    useGrid.setState({ start, loadList: async () => undefined })
    let loaded: () => void = () => undefined
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:loadTemplate') return new Promise((r) => (loaded = () => r(workflow)))
      if (ch === 'merge:inspect') return { a: null, b: null, c: null, problems: [], warnings: [], blockNodes: [], suggestedBlockNode: null, loras: [], ramNeededBytes: null, ramFreeBytes: null }
      return []
    })
    const recipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'm' }
    const run = useHistory.getState().rerun({
      kind: 'grid',
      job: { id: 'g', request: { recipe, axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['a cat'], seed: 1, templatePath: workflow.path } }
    })
    await flush()
    if (edited) useGrid.getState().setPrompt(0, 'edited meanwhile')
    loaded()
    await run
    expect(useMerge.getState().recipe.a).toBe('a.safetensors')
    expect(start).toHaveBeenCalledTimes(edited ? 0 : 1)
    if (edited) expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/changed/))
  })

  it.each([
    ['quantMeasure', true],
    ['quantMeasure', false],
    ['quantVerify', true],
    ['quantVerify', false]
  ] as const)('%s (edited: %s)', async (kind, edited) => {
    freshWindow()
    const { useQuant } = await load('stores/quant.ts')
    const { useMeasure } = await load('stores/quantMeasure.ts')
    const { useVerify } = await load('stores/quantVerify.ts')
    const store = kind === 'quantMeasure' ? useMeasure : useVerify
    const start = vi.fn(async () => undefined)
    store.setState({ start, startReason: () => null })
    let probed: () => void = () => undefined
    invoke.mockImplementation(async (ch: string, a: unknown) => {
      if (ch === 'quant:probe') return new Promise((r) => (probed = () => r({ ok: true, problems: [] })))
      if (ch === 'quant:inspect') return { name: a, problems: [], warnings: [], layers: 10, blockedReason: null }
      if (ch === 'quant:loadWorkflow') return workflow
      if (ch === 'quant:checkMeasure') return { issues: [], extraFiles: [{ comfyFolder: 'vae', name: 'v.safetensors' }] }
      if (ch === 'quant:checkVerify') return { issues: [] }
      return []
    })
    const base = { workflowPath: workflow.path, prompts: ['a cat'], seeds: [1], steps: 8, device: 'cuda:0', maxRamGb: null, minFreeRamGb: null, memCapGb: null, confirmed: [] }
    const run = store.getState().rerun(
      kind === 'quantMeasure'
        ? { ...base, source: 'old.safetensors', timestepSamples: 4, maxTokensPerLayer: 1024, benchmark: false, target: 'local' }
        : { ...base, target: 'old_int8.safetensors', referenceInt8: false }
    )
    await flush(5)
    if (edited) store.getState().setPrompt(0, 'edited meanwhile')
    probed()
    await run
    expect(start).toHaveBeenCalledTimes(edited ? 0 : 1)
    if (edited) expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/changed/))
    expect(useQuant.getState().probing).toBe(false)
  })
})
