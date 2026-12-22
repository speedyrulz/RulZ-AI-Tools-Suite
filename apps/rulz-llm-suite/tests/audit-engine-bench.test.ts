// Audit 2026-12-22, the load-settings benchmark: the context of parallel slots, build names, and Stop during a load's start.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { benchBuildLabels, shortBuildVersion, type BenchmarkRequest, type BenchmarkRun } from '@shared/benchmark'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import { BenchmarkRunner } from '../src/main/bench/runner'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager } from '../src/main/engine/instances'
import { shortVersion } from '../src/renderer/src/lib/engineBuilds'

const model: ModelEntry = {
  id: 'm',
  name: 'm',
  folder: '',
  path: 'C:\\LLM\\m.gguf',
  files: [],
  sizeBytes: 1e9,
  info: { architecture: 'llama', hasChatTemplate: true },
  modifiedAt: 0
}

class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
}

let dir: string
beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-audit-bench-'))))
afterEach(() => {
  vi.unstubAllGlobals()
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
})

const request = (parallel: number): BenchmarkRequest => ({
  modelId: 'm',
  base: { ...DEFAULT_LOAD_CONFIG, contextLength: 1536 * parallel, parallel },
  axes: [],
  prompt: { promptTokens: 1024, genTokens: 16, repeats: 1, kinds: ['structured'] },
  skipLikelyOom: false,
  label: ''
})

/** The real instance layer and the real runner, with a fake server process. */
function setup(resolveExe: () => Promise<string>): { runner: BenchmarkRunner; mgr: InstanceManager; last: () => BenchmarkRun } {
  const changes: BenchmarkRun[] = []
  const mgr = new InstanceManager({
    engine: { resolveExe } as unknown as EngineService,
    getModel: () => model,
    draftFor: () => undefined,
    getDefaults: () => DEFAULT_LOAD_CONFIG,
    unloadPreviousOnLoad: () => false,
    estimate: () => null,
    pidFile: join(dir, 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    spawnServer: () => new FakeServer() as unknown as ChildProcess,
    killProcess: (p) => void setTimeout(() => p.emit('exit', 0), 2)
  })
  const runner = new BenchmarkRunner({
    instances: mgr,
    getModel: () => model,
    estimate: () => null,
    draftFor: () => undefined,
    sampleGpus: async () => [],
    engineVersion: async () => undefined,
    onChange: (r) => void changes.push(r),
    store: { save: async () => undefined },
    settleMs: 0
  })
  return { runner, mgr, last: () => changes[changes.length - 1] }
}

describe('the benchmark and parallel slots', () => {
  it('does not divide the context by the slots a second time: /props already gives the context of one slot', async () => {
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/health')) return new Response('{}')
      // llama-server started with --ctx-size 3072 --parallel 2: default_generation_settings.n_ctx is the slot's.
      if (url.endsWith('/props')) return new Response(JSON.stringify({ total_slots: 2, default_generation_settings: { n_ctx: 1536 } }))
      if (url.endsWith('/tokenize')) return new Response(JSON.stringify({ tokens: String(JSON.parse(String(init?.body)).content).match(/\S+/g)?.map((_, i) => i) ?? [] }))
      return new Response('data: {"content":"x"}\n\ndata: {"content":"","stop":true,"timings":{"prompt_per_second":10,"predicted_per_second":5}}\n\n')
    })
    const { runner, last } = setup(async () => 'C:\\llama\\llama-server.exe')
    await runner.start(request(2))
    await vi.waitFor(() => expect(runner.isRunning()).toBe(false), { timeout: 4000 })
    expect(last().results[0].error).toBeUndefined()
    expect(last().results[0].status).toBe('ok')
  })
})

describe('stopping the benchmark while a load is being prepared', () => {
  it('ends at once: the server that starts afterwards is not waited for', async () => {
    // A server that takes long to load: /health says 503 until the test ends.
    let healthy = false
    vi.stubGlobal('fetch', async () => new Response('{}', { status: healthy ? 200 : 503 }))
    let found!: (exe: string) => void
    const resolving = vi.fn(() => new Promise<string>((r) => (found = r)))
    const { runner, mgr, last } = setup(resolving)
    await runner.start(request(1))
    await vi.waitFor(() => expect(resolving).toHaveBeenCalled())
    let over = false
    const stopped = runner.stop().then(() => void (over = true))
    // The build answers (its first --version and --list-devices take seconds) just after Stop was pressed.
    await new Promise((r) => setTimeout(r, 30))
    found('C:\\llama\\llama-server.exe')
    try {
      await vi.waitFor(() => expect(over).toBe(true), { timeout: 2500 })
      expect(last().status).toBe('stopped')
      expect(mgr.list()).toEqual([])
    } finally {
      healthy = true
      await stopped
    }
  })
})

describe('the name of a build', () => {
  const v = (n: number): string => `1.0.0-dev (build ${n}, commit d141011c2)`
  it('uses the build number of llama.cpp\'s newer version line, not the "1" of its version', () => {
    expect(shortBuildVersion(v(12681))).toBe('b12681')
    expect(shortVersion(v(12681))).toBe('b12681')
    expect(
      benchBuildLabels([
        { dir: '', source: 'app', ok: true, version: v(12681) },
        { dir: 'C:/engines/new', source: 'updater', ok: true, version: v(12990) }
      ])
    ).toEqual({ '': 'App engine b12681', 'C:/engines/new': 'b12990' })
    // The older line still works.
    expect(shortBuildVersion('13411 (a1b2c3d)')).toBe('b13411')
  })
})
