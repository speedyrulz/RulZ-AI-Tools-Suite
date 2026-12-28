// Basalt packs in the model library, beside GGUF models that must not notice them, and the refusals of what only llama.cpp
// can do with a model.
import { mkdirSync, mkdtempSync, promises as fsp, readFileSync, renameSync, rmSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { isCloudModelId } from '../src/shared/cloud'
import { modelKey } from '../src/shared/practice'
import type { AdapterEntry, ModelEntry } from '../src/shared/types'
import { AdapterConverter } from '../src/main/models/convert'
import { displayName, ModelLibrary } from '../src/main/models/library'
import { QuantizeService } from '../src/main/models/quantize'
import { ServerEmbedder } from '../src/main/rag/embedder'
import { RemoteModelStore, validateSource } from '../src/main/remote/models'
import { draftChoices, pickModel, publicModelIds, resolveModel } from '../src/main/server/helpers'
import { buildBasalt, buildBasaltParts, QWEN4_KV } from './helpers/basaltFakes'
import { buildGguf, LLAMA_KV, type Kv } from './helpers/discoverFakes'

const dirs: string[] = []
const libs: ModelLibrary[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const l of libs.splice(0)) l.dispose()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

const CLIP_KV: Kv = { 'general.architecture': { t: 'str', v: 'clip' } }

function setup(files: Record<string, Buffer> = {}) {
  const root = mkdtempSync(join(tmpdir(), 'rulz-basalt-lib-'))
  dirs.push(root)
  const models = join(root, 'models')
  mkdirSync(models)
  const put = (rel: string, data: Buffer): string => {
    const path = join(models, ...rel.split('/'))
    mkdirSync(dirname(path), { recursive: true })
    writeFileSync(path, data)
    return path
  }
  for (const [rel, data] of Object.entries(files)) put(rel, data)
  const cachePath = join(root, 'cache.json')
  const changes: string[][] = []
  let adapters: AdapterEntry[] = []
  const make = (): ModelLibrary => {
    const l = new ModelLibrary(cachePath, () => models, (list) => changes.push(list.map((m) => m.id)), (a) => (adapters = a))
    libs.push(l)
    return l
  }
  return { models, cachePath, put, make, changes, adapters: () => adapters }
}

/** Counts the times a file is opened, by its name. */
function countOpens(): (name: string) => number {
  const opened: string[] = []
  const real = fsp.open.bind(fsp)
  vi.spyOn(fsp, 'open').mockImplementation(async (path, ...rest) => {
    opened.push(basename(String(path)))
    return real(path, ...rest)
  })
  return (name) => opened.filter((n) => n === name).length
}

const QWEN4 = (): Buffer => buildBasalt({ sections: { experts: 4000, 'mtp/dense': 20, dflash2: 30, 'vision/mmproj': 10 } })

describe('a pack in the models folder', () => {
  it('is a model of its own kind', async () => {
    const { models, make } = setup({ 'jesdga/Qwen4/Qwen4-35B-A3B-NVFP4.basalt': QWEN4() })
    const [m, ...rest] = await make().scan()
    expect(rest).toEqual([])
    const path = join(models, 'jesdga', 'Qwen4', 'Qwen4-35B-A3B-NVFP4.basalt')
    expect(m).toMatchObject({
      id: 'jesdga/Qwen4/Qwen4-35B-A3B-NVFP4.basalt',
      name: 'Qwen4-35B-A3B-NVFP4',
      folder: 'jesdga/Qwen4',
      path,
      files: [path],
      sizeBytes: QWEN4().length,
      engine: 'basalt',
      basalt: { expertBytes: 4000, drafterBytes: 50, visionBytes: 10, drafters: ['dflash2', 'mtp'], vision: true, parts: 1 }
    })
    expect(m.info).toMatchObject({ architecture: 'qwen4exp', quantization: 'NVFP4', contextLength: 1048576 })
    expect(m.error).toBeUndefined()
  })

  it('changes nothing about the GGUF models beside it, and takes nothing of theirs', async () => {
    const llama = buildGguf(LLAMA_KV)
    // The generic projector goes with the folder's one model; a second model would leave it without.
    const { put, make } = setup({ 'q/Qwen4-35B-A3B-Q4_K_M.gguf': llama, 'q/mmproj-BF16.gguf': buildGguf(CLIP_KV), 'q/mtp-Qwen4-35B-A3B.gguf': llama })
    const before = await make().scan()
    expect(before).toHaveLength(1)
    expect(before[0].mmproj && before[0].draft).toBeDefined()
    expect(before[0]).not.toHaveProperty('engine')
    put('q/Gemma-4-12B-it-F8.basalt', buildBasalt({ kv: { 'general.architecture': 'gemma4' } }))
    put('q/mmproj-mtp-Qwen4-35B-A3B.basalt', QWEN4())
    const after = await make().scan()
    expect(after.map((m) => m.id)).toEqual(['q/Gemma-4-12B-it-F8.basalt', 'q/mmproj-mtp-Qwen4-35B-A3B.basalt', 'q/Qwen4-35B-A3B-Q4_K_M.gguf'])
    expect(after[2]).toEqual(before[0])
    for (const pack of after.slice(0, 2)) for (const key of ['mmproj', 'ple', 'draft', 'draftSidecar', 'libraryDrafts']) expect(pack).not.toHaveProperty(key)
  })

  it('is never listed as an adapter', async () => {
    const { make, adapters } = setup({ 'x.basalt': buildBasalt({ kv: { ...QWEN4_KV, 'general.type': 'adapter' } }) })
    expect(await make().scan()).toHaveLength(1)
    expect(adapters()).toEqual([])
  })

  it('that cannot be read is listed with the reason', async () => {
    const whole = QWEN4()
    const { make } = setup({ 'cut.basalt': whole.subarray(0, whole.length - 10), 'other.basalt': Buffer.from('hello') })
    const [cut, other] = await make().scan()
    expect(cut).toMatchObject({ id: 'cut.basalt', engine: 'basalt', info: null })
    expect(cut.error).toMatch(/cut\.basalt is not complete/)
    expect(cut).not.toHaveProperty('basalt')
    expect(other.error).toBe('Not a Basalt pack.')
  })
})

describe('a split pack', () => {
  const [first, second] = buildBasaltParts([{ experts: 5000 }, { gguf: 3000 }])

  it('is one model with all its files', async () => {
    const { models, make } = setup({ 'd/Deep-01.basalt': first, 'd/Deep-02.basalt': second })
    const list = await make().scan()
    expect(list).toHaveLength(1)
    expect(list[0]).toMatchObject({
      id: 'd/Deep-01.basalt',
      name: 'Deep',
      files: [join(models, 'd', 'Deep-01.basalt'), join(models, 'd', 'Deep-02.basalt')],
      sizeBytes: first.length + second.length,
      basalt: { parts: 2 }
    })
  })

  it('has an error until its last file is complete', async () => {
    const { put, make } = setup({ 'Deep-01.basalt': first })
    const lib = make()
    expect((await lib.scan())[0].error).toMatch(/Deep-02\.basalt/)
    put('Deep-02.basalt', second.subarray(0, second.length - 1))
    const [half, ...more] = await lib.scan()
    expect(more).toEqual([])
    expect(half.error).toMatch(/Deep-02\.basalt is not complete/)
    put('Deep-02.basalt', second)
    const [m] = await lib.scan()
    expect(m.error).toBeUndefined()
    expect(m.info?.architecture).toBe('qwen4exp')
  })

  it('hides a later file, also one that is damaged or has lost its first', async () => {
    const damaged = setup({ 'Deep-01.basalt': first, 'Deep-02.basalt': Buffer.from('junk') })
    const list = await damaged.make().scan()
    expect(list.map((m) => m.id)).toEqual(['Deep-01.basalt'])
    expect(list[0].error).toMatch(/Deep-02\.basalt: Not a Basalt pack/)
    // Both are deleted with the model.
    expect(list[0].files).toHaveLength(2)
    expect(await setup({ 'Deep-02.basalt': second }).make().scan()).toEqual([])
  })

  it('does not take a whole pack that has the name of its missing file', async () => {
    const { make } = setup({ 'Deep-01.basalt': first, 'Deep-02.basalt': QWEN4() })
    const [split, other] = await make().scan()
    expect(split.error).toMatch(/Deep-02\.basalt belongs to another pack/)
    expect(split.files).toHaveLength(1)
    expect(other).toMatchObject({ id: 'Deep-02.basalt', basalt: { parts: 1 } })
  })

  it('leaves single packs with a number at the end alone', async () => {
    const { make } = setup({ 'Trained-02.basalt': QWEN4(), 'Trained-03.basalt': QWEN4() })
    expect((await make().scan()).map((m) => [m.name, m.error])).toEqual([['Trained-02', undefined], ['Trained-03', undefined]]) // prettier-ignore
  })
})

describe('the cache of a scan', () => {
  it('reads a pack once, also in the next run of the app, and again when it changed', async () => {
    const { put, make } = setup({ 'x.basalt': QWEN4() })
    const opens = countOpens()
    await make().scan()
    const once = opens('x.basalt')
    expect(once).toBeGreaterThan(0)
    const next = make()
    expect((await next.scan())[0]).toMatchObject({ info: { architecture: 'qwen4exp' }, basalt: { vision: true } })
    expect(opens('x.basalt')).toBe(once)
    put('x.basalt', buildBasalt({ sections: { experts: 7 } }))
    expect((await next.scan())[0].basalt).toMatchObject({ expertBytes: 7, vision: false })
    expect(opens('x.basalt')).toBe(once * 2)
  })

  it('keeps nothing of the description but the model information', async () => {
    const { cachePath, make } = setup({ 'x.basalt': buildBasalt({ kv: { ...QWEN4_KV, 'tokenizer.ggml.tokens': Array.from({ length: 20_000 }, (_, i) => `token${i}`) } }) })
    await make().scan()
    expect(readFileSync(cachePath).length).toBeLessThan(5000)
  })

  it('of an earlier version of the app still counts for the GGUF files', async () => {
    const { cachePath, put, make } = setup({ 'a.gguf': buildGguf(LLAMA_KV) })
    await make().scan()
    // What an app without Basalt has written: no entry has more than it knew.
    const [entry] = Object.values(JSON.parse(readFileSync(cachePath, 'utf8')) as Record<string, object>)
    expect(Object.keys(entry).sort()).toEqual(['info', 'mtimeMs', 'size', 'v'])
    expect(entry).toMatchObject({ v: 9 })
    put('b.basalt', QWEN4())
    const opens = countOpens()
    expect((await make().scan()).map((m) => m.id)).toEqual(['a.gguf', 'b.basalt'])
    expect(opens('a.gguf')).toBe(0)
  })

  it('does not keep the error of a file that was only locked', async () => {
    const { make } = setup({ 'x.basalt': QWEN4() })
    const locked = vi.spyOn(fsp, 'open').mockRejectedValue(Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' }))
    const lib = make()
    expect((await lib.scan())[0].error).toMatch(/EBUSY/)
    locked.mockRestore()
    expect((await lib.scan())[0].error).toBeUndefined()
  })

  it('forgets a pack that is gone', async () => {
    const { models, cachePath, make, changes } = setup({ 'x.basalt': QWEN4() })
    const lib = make()
    await lib.scan()
    renameSync(join(models, 'x.basalt'), join(models, 'x.basalt.part'))
    expect(await lib.scan()).toEqual([])
    expect(changes).toEqual([['x.basalt'], []])
    expect(JSON.parse(readFileSync(cachePath, 'utf8'))).toEqual({})
    unlinkSync(join(models, 'x.basalt.part'))
  })
})

const model = (id: string, extra: Partial<ModelEntry> = {}): ModelEntry => ({
  id,
  name: displayName(id.split('/').at(-1)!),
  folder: '',
  path: join('models', ...id.split('/')),
  files: [join('models', ...id.split('/'))],
  sizeBytes: 1000,
  info: null,
  modifiedAt: 1,
  ...(id.endsWith('.basalt') ? { engine: 'basalt' as const } : {}),
  ...extra
})

describe('names', () => {
  it('leaves the extension and the file number out of the name', () => {
    expect(displayName('Qwen4-35B-A3B-NVFP4.basalt')).toBe('Qwen4-35B-A3B-NVFP4')
    expect(displayName('DeepSeek-V4.1-Flash-1214-01.basalt')).toBe('DeepSeek-V4.1-Flash-1214')
    expect(displayName('big-00001-of-00003.gguf')).toBe('big')
    expect(displayName('model-01.gguf')).toBe('model-01')
  })

  it('counts practice under the same key for the name and the id', () => {
    for (const id of ['jesdga/Qwen4-35B-A3B-NVFP4.basalt', 'd/DeepSeek-V4.1-Flash-1214-01.basalt', 'a/model-01.gguf', 'a/big-00001-of-00003.gguf']) {
      expect(modelKey(id)).toBe(modelKey(displayName(id.split('/').at(-1)!)))
    }
  })

  it('does not take a file in a folder named openrouter for a cloud model', () => {
    expect(isCloudModelId('openrouter/Qwen4.basalt')).toBe(false)
    expect(isCloudModelId('openrouter/Qwen4.gguf')).toBe(false)
    expect(isCloudModelId('openrouter/qwen/qwen4')).toBe(true)
  })

  it('finds a pack for the API by its name, with or without the extension', () => {
    const list = [model('a/Qwen4-NVFP4.basalt'), model('b/Llama-Q8_0.gguf')]
    for (const q of ['Qwen4-NVFP4', 'qwen4-nvfp4.basalt', 'a/Qwen4-NVFP4.basalt', 'qwen4']) expect(resolveModel(list, q)?.id, q).toBe('a/Qwen4-NVFP4.basalt')
  })

  it('tells a pack and a GGUF of the same name apart by the extension', () => {
    const list = [model('a/Same-Q8_0.basalt'), model('b/Same-Q8_0.gguf')]
    expect([...publicModelIds(list).values()]).toEqual(['a/Same-Q8_0.basalt', 'b/Same-Q8_0.gguf'])
    expect(resolveModel(list, 'same-q8_0.gguf')?.id).toBe('b/Same-Q8_0.gguf')
    expect(resolveModel(list, 'same-q8_0.basalt')?.id).toBe('a/Same-Q8_0.basalt')
    expect(resolveModel(list, 'same-q8_0')).toBeUndefined()
    expect(resolveModel([list[0]], 'same-q8_0.gguf')).toBeUndefined()
  })

  it('keeps a model rule away from the exact file name of a pack', () => {
    const list = [model('a/Qwen4.basalt'), model('b/Llama.gguf')]
    const modelMap = [{ id: 'r', pattern: '*', modelId: 'b/Llama.gguf', onlyIfLoaded: false }]
    const settings = { defaultModelId: '', unknownModelFallback: false, modelMap: modelMap as never }
    expect(pickModel(list, 'qwen4.basalt', [], settings)?.model.id).toBe('a/Qwen4.basalt')
    expect(pickModel(list, 'gpt-5', [], settings)?.model.id).toBe('b/Llama.gguf')
  })

  it('offers no GGUF draft for a pack: it has its own drafter', () => {
    const draft = { path: join('models', 'mtp-x.gguf'), sizeBytes: 1, kind: 'mtp' as const }
    const gguf = model('Llama.gguf', { libraryDrafts: [draft] })
    const pack = model('Qwen4.basalt')
    expect(draftChoices(gguf, [gguf, pack]).map((d) => d.id)).toEqual(['mtp-x.gguf'])
    expect(draftChoices(pack, [gguf, pack])).toEqual([])
  })
})

describe('what only a GGUF model can do is refused for a pack', () => {
  it('quantizing, with or without a quality measurement', async () => {
    const { models, put } = setup()
    const spawned: string[] = []
    const service = new QuantizeService({
      resolveExe: async () => join(models, 'llama-server'),
      findPython: async () => null,
      models: () => [model('Qwen4.basalt', { path: put('Qwen4.basalt', QWEN4()) })],
      modelsDir: () => models,
      onProgress: () => undefined,
      onLog: () => undefined,
      onWritten: () => undefined,
      freeBytes: async () => null,
      findTool: (_exe, name) => name,
      findConverter: () => null,
      spawnProcess: (cmd) => {
        spawned.push(cmd)
        throw new Error('must not start')
      }
    })
    const text = put('text.txt', Buffer.from('text'))
    for (const measure of [undefined, { text, chunks: 8, gpuLayers: 0 }]) {
      const res = await service.start({
        source: { kind: 'gguf', modelId: 'Qwen4.basalt' },
        types: ['Q4_K_M'],
        imatrix: { kind: 'none' },
        outputTensorType: '',
        embeddingType: '',
        outFolder: '',
        baseName: '',
        threads: null,
        ...(measure ? { measure: measure as never } : {})
      })
      expect(res).toEqual({ ok: false, error: 'Qwen4 is a Basalt pack; only GGUF models can be quantized and measured.' })
    }
    expect(spawned).toEqual([])
  })

  it('converting a LoRA for it', async () => {
    const { models, put } = setup()
    put('lora/adapter_config.json', Buffer.from('{}'))
    const pack = put('Qwen4.basalt', QWEN4())
    const converter = new AdapterConverter({
      resolveExe: async () => join(models, 'llama-server'),
      getModelsDir: () => models,
      findPython: async () => ({ command: 'python', args: [], version: '3.12.0' }),
      findScript: () => join(models, 'convert_lora_to_gguf.py'),
      onLog: () => undefined,
      onConverted: () => undefined,
      spawnProcess: () => {
        throw new Error('must not start')
      }
    })
    for (const base of [{ baseDir: pack, baseModelId: '' }, { baseDir: '', baseModelId: pack }]) {
      const res = await converter.convert({ peftDir: join(models, 'lora'), outType: 'f16', outName: 'x', ...base })
      expect(res).toMatchObject({ ok: false, error: expect.stringMatching(/^The base model is a Basalt pack.*model id\.$/) })
    }
  })

  it('embedding the texts of document folders', async () => {
    const embedder = new ServerEmbedder({
      resolveExe: () => Promise.reject(new Error('must not start')),
      model: () => ({ path: join('models', 'Qwen4.basalt'), gpuLayers: 0 })
    })
    expect(embedder.name()).toBe('Qwen4')
    await expect(embedder.embed(['text'])).rejects.toThrow('Qwen4 is a Basalt pack; document folders need a GGUF model. Choose another embedding model in Settings ▸ Document folders.')
  })

  it('running it on a rental', async () => {
    const source = { kind: 'local', modelId: 'jesdga/Qwen4.basalt' }
    expect(() => validateSource(source)).toThrow('Qwen4.basalt is a Basalt pack, which runs on this PC only. Choose a GGUF model for a rental.')
    // A pack from Hugging Face is refused too: the files of a rental are GGUF or NInfer files.
    expect(() => validateSource({ kind: 'hf', repo: 'jesdga/Qwen4-35B-A3B-Basalt', file: 'Qwen4-35B-A3B-NVFP4.basalt' })).toThrow(/must be a \.gguf or \.ninfer file/)
    const { models } = setup()
    const store = new RemoteModelStore(join(models, 'remote-models.json'))
    await expect(store.save({ name: 'x', source } as never)).rejects.toThrow(/Basalt pack/)
    expect(store.list()).toEqual([])
  })
})
