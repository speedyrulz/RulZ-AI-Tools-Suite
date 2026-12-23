// The model library tells the window about its lists only when they changed, and without the tensor sizes, which only main reads.
import { mkdirSync, mkdtempSync, promises as fsp, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { AdapterEntry, GgufInfo, ModelEntry } from '../src/shared/types'
import { groupModels, ModelLibrary, type ScannedFile } from '../src/main/models/library'
import { withoutTensorSizes } from '../src/main/models/catalog'
import { buildGguf, LLAMA_KV, type Kv } from './helpers/discoverFakes'

const dirs: string[] = []
const libs: ModelLibrary[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const l of libs.splice(0)) l.dispose()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

const TENSORS: [string, number][] = [['token_embd.weight', 0], ['blk.0.attn_q.weight', 512]]
const MODEL = buildGguf(LLAMA_KV, TENSORS, 2048)
const ADAPTER_KV: Kv = { ...LLAMA_KV, 'general.type': { t: 'str', v: 'adapter' } }

function setup() {
  const root = mkdtempSync(join(tmpdir(), 'rulz-opt-lib-'))
  dirs.push(root)
  const a = join(root, 'a')
  const b = join(root, 'b')
  mkdirSync(a)
  mkdirSync(b)
  const at = { dir: a }
  const models: ModelEntry[][] = []
  const adapters: AdapterEntry[][] = []
  const lib = new ModelLibrary(join(root, 'cache.json'), () => at.dir, (m) => models.push(m), (l) => adapters.push(l))
  libs.push(lib)
  return { a, b, at, lib, models, adapters }
}

describe('publishing a scan', () => {
  it('says nothing when a scan finds the same as the one before', async () => {
    const { a, lib, models, adapters } = setup()
    writeFileSync(join(a, 'm.gguf'), MODEL)
    writeFileSync(join(a, 'lora.gguf'), buildGguf(ADAPTER_KV))
    await lib.scan()
    await lib.scan()
    await lib.scan()
    expect([models.length, adapters.length]).toEqual([1, 1])
    expect(models[0].map((m) => m.id)).toEqual(['m.gguf'])
    expect(adapters[0].map((m) => m.id)).toEqual(['lora.gguf'])
  })

  it('publishes the first scan of an empty folder', async () => {
    const { lib, models, adapters } = setup()
    await lib.scan()
    await lib.scan()
    expect([models, adapters]).toEqual([[[]], [[]]])
  })

  it('publishes a touched file, a new projector and a removed model, and only the list that changed', async () => {
    const { a, lib, models, adapters } = setup()
    const file = join(a, 'm.gguf')
    writeFileSync(file, MODEL)
    await lib.scan()
    utimesSync(file, new Date(1e12), new Date(1e12))
    await lib.scan()
    expect(models).toHaveLength(2)
    expect(models[1][0].modifiedAt).toBe(1e12)
    writeFileSync(join(a, 'mmproj-m.gguf'), buildGguf(LLAMA_KV))
    await lib.scan()
    expect(models).toHaveLength(3)
    expect(models[2][0].mmproj).toBeDefined()
    rmSync(file)
    await lib.scan()
    expect(models).toHaveLength(4)
    expect(models[3]).toEqual([])
    expect(adapters).toHaveLength(1)
  })

  it('publishes a file that was locked before and can be read now, though its size and date are the same', async () => {
    const { a, lib, models } = setup()
    writeFileSync(join(a, 'm.gguf'), MODEL)
    const spy = vi.spyOn(fsp, 'open').mockRejectedValue(Object.assign(new Error('busy'), { code: 'EBUSY' }))
    await lib.scan()
    expect(models[0][0].error).toMatch(/busy/)
    spy.mockRestore()
    await lib.scan()
    expect(models).toHaveLength(2)
    expect(models[1][0].info?.architecture).toBe('llama')
  })

  it('publishes a split model again when only its tensor sizes became known', async () => {
    const { a, lib, models } = setup()
    writeFileSync(join(a, 'm-00001-of-00002.gguf'), MODEL)
    writeFileSync(join(a, 'm-00002-of-00002.gguf'), buildGguf({}, [['blk.1.attn_q.weight', 0]], 1024))
    const real = fsp.open.bind(fsp)
    const spy = vi.spyOn(fsp, 'open').mockImplementation(async (path, ...rest) => {
      if (String(path).endsWith('00002-of-00002.gguf')) throw Object.assign(new Error('busy'), { code: 'EBUSY' })
      return real(path, ...rest)
    })
    await lib.scan()
    expect(models[0][0].info?.tensorSizes).toBeUndefined()
    spy.mockRestore()
    await lib.scan()
    expect(models).toHaveLength(2)
    expect(models[1][0].info?.tensorSizes).toBeDefined()
  })

  it('publishes after a change of folder, there and back, also when both hold the same', async () => {
    const { a, b, at, lib, models } = setup()
    await lib.scan()
    at.dir = b
    await lib.scan()
    at.dir = a
    await lib.scan()
    expect(models).toHaveLength(3)
  })
})

describe('the list for the window', () => {
  it('has no tensor sizes, and leaves the library its own', async () => {
    const { a, lib } = setup()
    writeFileSync(join(a, 'm.gguf'), MODEL)
    writeFileSync(join(a, 'broken.gguf'), 'x')
    await lib.scan()
    const before = structuredClone(lib.list())
    const sent = withoutTensorSizes(lib.list())
    expect(sent.map((m) => m.id)).toEqual(['broken.gguf', 'm.gguf'])
    expect(JSON.stringify(sent)).not.toContain('tensorSizes')
    const { tensorSizes, ...rest } = before[1].info as GgufInfo
    expect(tensorSizes).toBeDefined()
    expect(sent[1]).toEqual({ ...before[1], info: rest })
    expect(sent[0]).toEqual(before[0])
    expect(lib.list()).toEqual(before)
  })
})

describe('groupModels in one flat folder', () => {
  const info = (architecture: string, over: Partial<GgufInfo> = {}): GgufInfo => ({ architecture, hasChatTemplate: true, ...over })
  const file = (name: string, i: GgufInfo | null): ScannedFile => ({ path: join('/lib', name), sizeBytes: 1000, mtimeMs: 1, info: i })
  const name = (s: { path: string } | undefined): string | undefined => s && s.path.slice(join('/lib', 'x').length - 1)
  const files = [
    file('gemma-3-12b-it-Q4_K_M.gguf', info('gemma3')),
    file('gemma-3-12b-it-Q8_0.gguf', info('gemma3')),
    file('gemma-3-27b-it-Q4_K_M.gguf', info('gemma3', { name: 'Gemma 27' })),
    file('big-Q4_K_M-00002-of-00002.gguf', null),
    file('big-Q4_K_M-00001-of-00002.gguf', info('qwen3')),
    file('mmproj-BF16.gguf', info('clip')),
    file('mmproj-gemma-3-12b-it-f16.gguf', info('clip')),
    file('mmproj-gemma-3-12b-it-bf16.gguf', info('clip')),
    file('mmproj-other.gguf', info('clip', { name: 'gemma 27' })),
    file('mtp-big-Q4_K_M.gguf', info('qwen3')),
    file('big-PLE.gguf', info('qwen3', { tensorSizes: { 'per_layer_token_embd.weight': 5 } }))
  ]

  it('gives each model its own sidecars, the first of equal ones by name, whatever the order of the files', () => {
    const want = [
      ['big-Q4_K_M-00001-of-00002.gguf', 2, undefined, 'mtp-big-Q4_K_M.gguf', 'big-PLE.gguf'],
      ['gemma-3-12b-it-Q4_K_M.gguf', 1, 'mmproj-gemma-3-12b-it-bf16.gguf', undefined, undefined],
      ['gemma-3-12b-it-Q8_0.gguf', 1, 'mmproj-gemma-3-12b-it-bf16.gguf', undefined, undefined],
      ['gemma-3-27b-it-Q4_K_M.gguf', 1, 'mmproj-other.gguf', undefined, undefined]
    ]
    for (const list of [files, [...files].reverse()]) {
      expect(groupModels('/lib', list).map((m) => [m.id, m.files.length, name(m.mmproj), name(m.draftSidecar), name(m.ple)])).toEqual(want)
    }
  })
})
