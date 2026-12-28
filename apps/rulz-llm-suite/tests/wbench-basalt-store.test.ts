// Saved writing benchmarks and the Basalt block of load settings: an app version from before Basalt does not know it, and
// takes a llama.cpp model whose settings have it for one that is loaded with other settings.
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import type { LoadConfig } from '@shared/types'
import { BUILTIN_PROMPTS, newRun, type WritingBenchRun } from '@shared/writingBench'
import { WritingBenchStore } from '../src/main/wbench/store'

const dirs: string[] = []
afterEach(() => Promise.all(dirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 }))))

const candidate = (id: string, modelId: string, load: LoadConfig | null) => ({ id, label: id, modelId, modelName: modelId, adapters: [], sampling: DEFAULT_SAMPLING, load })

describe('a saved writing benchmark', () => {
  it('holds the Basalt block for Basalt packs only, and reads back whole', async () => {
    const dir = await fs.mkdtemp(join(tmpdir(), 'wbench-basalt-'))
    dirs.push(dir)
    const store = new WritingBenchStore(dir)
    const packLoad: LoadConfig = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, kv: 'int8' } }
    const run: WritingBenchRun = newRun(
      {
        label: 'test',
        prompts: BUILTIN_PROMPTS.slice(0, 1),
        candidates: [candidate('file', 'l/model.gguf', { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }), candidate('pack', 'b/Pack.basalt', packLoad), candidate('saved', 'l/model.gguf', null)],
        seeds: [1],
        maxTokens: 600
      },
      'now',
      'run'
    )
    // The run goes on with what the save gives back, so nothing may be missing there.
    expect(await store.save(run)).toEqual(run)

    const saved = JSON.parse(await fs.readFile(join(dir, 'writing-bench', 'runs', 'run.json'), 'utf8')) as WritingBenchRun
    const { basalt: _basalt, ...llama } = DEFAULT_LOAD_CONFIG
    expect(saved.candidates[0].load).toEqual({ ...llama, contextLength: 4096 })
    expect(saved.candidates[1].load).toEqual(packLoad)
    expect(saved.candidates[2].load).toBeNull()

    expect(await store.list()).toEqual([{ ok: true, run }])
  })
})
