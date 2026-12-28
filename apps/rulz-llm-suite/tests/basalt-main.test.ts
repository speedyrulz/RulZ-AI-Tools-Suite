// What src/main/index.ts decides about Basalt models. index.ts needs Electron and cannot be loaded here, so the pieces are
// taken out of its source and run with fakes.
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { describe, expect, it } from 'vitest'
import { isBasalt } from '@shared/basalt'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
import { loadForTasks } from '../src/main/basalt/launch'
import type { FreeMemory } from '../src/main/models/estimate'
import { loadWithOverride } from '../src/main/re/adapterOverride'

const source = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8')
/** The part of index.ts from one text up to another, as JavaScript. */
function piece(from: string, to: string, wrap: (code: string) => string = (code) => code): string {
  const start = source.indexOf(from)
  const end = source.indexOf(to, start)
  expect(start, from).toBeGreaterThan(0)
  expect(end, to).toBeGreaterThan(start)
  return ts.transpileModule(wrap(source.slice(start, end)), { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText
}
/** Runs `code` with these names in reach and gives back `result`. */
const run = <T>(names: Record<string, unknown>, code: string, result: string): T => new Function(...Object.keys(names), `${code}\nreturn ${result}`)(...Object.values(names)) as T

const GB = 1024 ** 3
const PACK = { id: 'pack', name: 'Pack', engine: 'basalt' } as ModelEntry
const GGUF = { id: 'gguf', name: 'Gguf' } as ModelEntry

describe('the free memory a Basalt model is rated with', () => {
  /** 15 of the 16 GB are in use by the loaded models. */
  function freeFor(model: ModelEntry, loaded: { modelId: string; gb: number }[], unloadPreviousOnLoad: boolean, cfg: Partial<LoadConfig> = {}): number {
    const list = loaded.map(({ modelId, gb }) => ({ modelId, status: 'ready', estimate: { gpuBytes: gb * GB, perGpu: [{ index: 0, bytes: gb * GB }] } }) as LoadedInstance)
    let free: FreeMemory | null = null
    const names = {
      MiB: 1024 ** 2,
      hardware: { snapshot: () => ({ gpus: [{ index: 0, name: 'card', memTotalMiB: 16384, memUsedMiB: 15360 }], ramTotalBytes: 64 * GB, ramUsedBytes: 0 }) },
      instances: { list: () => list },
      isLocalInstance: () => true,
      settings: { get: () => ({ unloadPreviousOnLoad }) },
      basaltPlanner: { estimate: (_model: ModelEntry, _cfg: LoadConfig, given: FreeMemory) => (free = given) }
    }
    const code = piece('  const freeMemory = (', '  const draftFor = ') + piece('  const basaltEstimate = (', '  const rawEstimate = ')
    run<(m: ModelEntry, c: LoadConfig) => void>(names, code, 'basaltEstimate')(model, { ...DEFAULT_LOAD_CONFIG, ...cfg })
    return free!.gpus![0].freeBytes / GB
  }

  it('its own loaded instance counts as free, because a reload replaces it', () => {
    // Basalt fills the card with experts, so without this a running model would be shown as one that does not fit.
    expect(freeFor(PACK, [{ modelId: 'pack', gb: 14 }], false)).toBe(15)
    expect(freeFor(PACK, [{ modelId: 'pack', gb: 14 }], true)).toBe(15)
    // The split settings are for llama.cpp.
    expect(freeFor(PACK, [{ modelId: 'pack', gb: 14 }], false, { splitMode: 'single' })).toBe(15)
  })

  it('other models count only when the load unloads them', () => {
    const two = [{ modelId: 'pack', gb: 4 }, { modelId: 'other', gb: 10 }]
    expect(freeFor(PACK, two, false)).toBe(5)
    expect(freeFor(PACK, two, true)).toBe(15)
    expect(freeFor(PACK, [{ modelId: 'other', gb: 10 }], false)).toBe(1)
  })
})

describe('a batch run with several tasks at once', () => {
  type Load = { contextLength: number; parallel: number; reasoningBudget: number }
  type Prepare = (target: { hosts: { kind: string }[] }, modelId: string, load: Load | null, keep?: string[], adapters?: { name: string; scale: number }[]) => Promise<{ contextLength: number | null }[]>
  /** What the models are loaded with. The fake engines answer as the real ones: llama-server names a task's share, Basalt all of it. */
  function batch(): { prepare: Prepare; loads: LoadConfig[] } {
    const loads: LoadConfig[] = []
    const instances = {
      load: async (modelId: string, config: LoadConfig): Promise<LoadedInstance> => {
        loads.push(config)
        const contextLength = modelId === 'pack' ? config.contextLength! : config.contextLength! / config.parallel
        return { instanceId: 'i', modelId, modelName: modelId, contextLength, adapters: [], status: 'ready' } as unknown as LoadedInstance
      },
      readyFor: () => undefined,
      ensure: async () => ({ instance: await instances.load('pack', { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }) })
    }
    const names = {
      catalog: { get: (id: string) => [PACK, GGUF].find((m) => m.id === id) },
      instances,
      getDefaults: () => ({ ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }),
      library: { listAdapters: () => [] },
      remote: {},
      batchAdapters: () => undefined,
      loadForTasks,
      loadWithOverride
    }
    const code = piece('  const poolHost = (', '  const pool = new PracticePool(') + piece('    prepareHosts: (target', '    // After an API run: nothing stays loaded', (c) => `const deps = {${c}}`)
    return { prepare: run<{ prepareHosts: Prepare }>(names, code, 'deps').prepareHosts, loads }
  }
  const HERE = { hosts: [{ kind: 'local' }] }
  // As PracticePool asks for it: the context of a task, times the tasks at once.
  const FOUR: Load = { contextLength: 4 * 65536, parallel: 4, reasoningBudget: 100 }

  it.each([['with the saved adapters', undefined], ['with adapters of its own', []]])('%s: each task has the context that was set, on both engines', async (_, adapters) => {
    expect(isBasalt(PACK)).toBe(true)
    const { prepare, loads } = batch()
    const [pack] = await prepare(HERE, 'pack', FOUR, undefined, adapters)
    const [gguf] = await prepare(HERE, 'gguf', FOUR, undefined, adapters)
    // With Basalt every request can use the whole context, so all four together would be four times too much.
    expect(loads.map((c) => [c.contextLength, c.parallel])).toEqual([[65536, 4], [4 * 65536, 4]])
    // This is recorded with the run, so runs on both engines can be compared.
    expect([pack.contextLength, gguf.contextLength]).toEqual([65536, 65536])
  })

  it('one that keeps the model as it is loaded changes nothing', async () => {
    const { prepare, loads } = batch()
    expect((await prepare(HERE, 'pack', null))[0].contextLength).toBe(4096)
    expect(loads).toHaveLength(1)
  })
})
