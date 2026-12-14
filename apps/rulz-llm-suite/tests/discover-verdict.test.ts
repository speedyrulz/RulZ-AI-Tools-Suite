// Discover: the fit verdict. A GGUF header is read from a truncated buffer and over fake Range requests, then rated with
// the real estimateMemory against free memory that the test sets.
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import type { DiscoverChoice } from '../src/shared/discover'
import type { LoadConfig, ModelEntry } from '../src/shared/types'
import { estimateMemory } from '../src/main/models/estimate'
import { NeedMoreBytes, parseGgufBuffer } from '../src/main/models/gguf'
import { rate, readChoiceInfo, readRemoteHeader, VerdictService } from '../src/main/discover/verdict'
import { buildGguf, fakeHub, LLAMA_KV, type Kv } from './helpers/discoverFakes'

const GiB = 1024 ** 3

/** A header with a long token list (so it is a few KB), 4 layers of tensors, and a data section of `data` bytes. */
function model(data = 4096, tokens = 400): Buffer {
  const kv: Kv = { ...LLAMA_KV, 'tokenizer.ggml.tokens': { t: 'arr_str', v: Array.from({ length: tokens }, (_, i) => `token-${i}`) } }
  const tensors: [string, number][] = [['token_embd.weight', 0]]
  for (let l = 0; l < 4; l++) tensors.push([`blk.${l}.attn_q.weight`, 1024 * (l + 1)])
  return buildGguf(kv, tensors, data)
}
/** The length of the header alone (no padding, no data) of model(). */
const headerLength = (): number => model(0).length

describe('parseGgufBuffer', () => {
  it('parses a whole file and sizes the tensors to the end of the file', () => {
    const file = model()
    const h = parseGgufBuffer(file, file.length)
    expect(h.kv['general.architecture']).toBe('llama')
    expect(h.tensorSizes?.['token_embd.weight']).toBe(1024)
    expect(h.tensorSizes?.['blk.#.attn_q.weight']).toHaveLength(4)
  })

  it('asks for more bytes when the header is cut short, at any cut', () => {
    const file = model()
    const headerEnd = headerLength()
    for (const cut of [3, 20, 200, 1000, headerEnd - 200, headerEnd - 1]) {
      expect(() => parseGgufBuffer(file.subarray(0, cut), file.length), `cut at ${cut}`).toThrow(NeedMoreBytes)
    }
  })

  it('parses when the bytes end after the header, inside the data section', () => {
    const file = model()
    const h = parseGgufBuffer(file.subarray(0, headerLength() + 8), file.length)
    expect(h.kv['llama.block_count']).toBe(4)
  })

  it('refuses bytes that are not a GGUF', () => {
    expect(() => parseGgufBuffer(Buffer.from('this is not a gguf file at all'), 1000)).toThrow(/Not a GGUF/)
  })
})

describe('readRemoteHeader', () => {
  const sha = 'a'.repeat(40)

  it('reads more when the first read is too short, and stops at the cap', async () => {
    const file = model(4096, 2000)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': file } })
    const deps = { fetch: hub.fetch, token: async () => null }
    const h = await readRemoteHeader(deps, 'acme/model-GGUF', sha, 'm-Q4_K_M.gguf', file.length, 256, 1 << 20)
    expect(h.kv['llama.block_count']).toBe(4)
    const ranges = hub.storageRequests().map((r) => r.range)
    expect(ranges[0]).toBe('bytes=0-255')
    expect(ranges.length).toBeGreaterThan(1)
    expect(ranges[1]).toBe('bytes=0-1023')

    const hub2 = fakeHub({ files: { 'm.gguf': file } })
    await expect(readRemoteHeader({ fetch: hub2.fetch, token: async () => null }, 'acme/model-GGUF', sha, 'm.gguf', file.length, 256, 1024)).rejects.toThrow(/longer than/)
  })

  it('works when the server ignores Range and sends the whole file', async () => {
    const file = model()
    const hub = fakeHub({ files: { 'm.gguf': file }, noRange: true })
    const h = await readRemoteHeader({ fetch: hub.fetch, token: async () => null }, 'acme/model-GGUF', sha, 'm.gguf', file.length)
    expect(h.kv['general.name']).toBe('Test Model')
  })

  it('merges the tensor lists of every shard', async () => {
    const a = buildGguf(LLAMA_KV, [['token_embd.weight', 0], ['blk.0.attn_q.weight', 1000]], 2000)
    const b = buildGguf({ 'general.architecture': { t: 'str', v: 'llama' } }, [['blk.1.attn_q.weight', 0]], 3000)
    const hub = fakeHub({ files: { 'x-Q4_K_M-00001-of-00002.gguf': a, 'x-Q4_K_M-00002-of-00002.gguf': b } })
    const choice: Pick<DiscoverChoice, 'files'> = {
      files: [
        { path: 'x-Q4_K_M-00001-of-00002.gguf', name: 'x-Q4_K_M-00001-of-00002.gguf', sizeBytes: a.length, sha256: null },
        { path: 'x-Q4_K_M-00002-of-00002.gguf', name: 'x-Q4_K_M-00002-of-00002.gguf', sizeBytes: b.length, sha256: null }
      ]
    }
    const info = await readChoiceInfo({ fetch: hub.fetch, token: async () => null }, 'acme/model-GGUF', sha, choice)
    expect(info.architecture).toBe('llama')
    expect(info.quantization).toBe('Q4_K_M')
    const sizes = info.tensorSizes as Record<string, number | number[]>
    expect(sizes['token_embd.weight']).toBe(1000)
    expect(sizes['blk.#.attn_q.weight']).toEqual([1000 /* layer 0: up to the end of shard 1's data */, 3000])
  })
})

describe('the verdict', () => {
  const sha = 'a'.repeat(40)
  const cfg: LoadConfig = { ...DEFAULT_LOAD_CONFIG }
  const gpu = (free: number, total = 24 * GiB): { index: number; name: string; totalBytes: number; freeBytes: number } => ({ index: 0, name: 'Test GPU', totalBytes: total, freeBytes: free })
  const fitWith =
    (free: number, ram = 64 * GiB) =>
    (m: ModelEntry, c: LoadConfig) =>
      estimateMemory(m, c, { vramBytes: free, ramBytes: ram, gpus: [gpu(free)] })

  /** A choice that claims `sizeBytes` for its one file; the fake storage holds the small real header. */
  function choiceOf(sizeBytes: number): DiscoverChoice {
    return {
      id: 'm-Q4_K_M.gguf',
      label: 'Q4_K_M',
      quantization: 'Q4_K_M',
      folder: '',
      files: [{ path: 'm-Q4_K_M.gguf', name: 'm-Q4_K_M.gguf', sizeBytes, sha256: null }],
      sizeBytes,
      complete: true,
      missing: [],
      suggestedExtras: [],
      onDisk: false
    }
  }
  const hubDeps = (files: Record<string, Buffer>): { fetch: typeof fetch; token: () => Promise<null> } => ({ fetch: fakeHub({ files }).fetch, token: async () => null })

  it('says fits, partial and wontFit from the header and the free memory', async () => {
    const files = { 'm-Q4_K_M.gguf': model() }
    const make = (free: number, ram?: number): VerdictService => new VerdictService({ hub: hubDeps(files), defaultLoad: () => cfg, fit: fitWith(free, ram) })
    const choice = choiceOf(4 * GiB)

    const fits = await make(24 * GiB).verdict('acme/model-GGUF', sha, choice)
    expect(fits.state).toBe('fits')
    expect(fits.basis).toBe('header')
    expect(fits.architecture).toBe('llama')
    expect(fits.layers).toBe(4)
    expect(fits.freeVramBytes).toBe(24 * GiB)
    expect(fits.totalVramBytes).toBe(24 * GiB)
    expect(fits.estimate?.verdict).toBe('fits')

    const partial = await make(3 * GiB).verdict('acme/model-GGUF', sha, choice)
    expect(partial.state).toBe('partial')
    expect(partial.reason).toMatch(/CPU/)

    const wont = await make(3 * GiB, 1 * GiB).verdict('acme/model-GGUF', sha, choice)
    expect(wont.state).toBe('wontFit')
  })

  it('honours the default load settings (all layers on the GPU turns partial into wontFit)', async () => {
    const files = { 'm-Q4_K_M.gguf': model() }
    const svc = new VerdictService({ hub: hubDeps(files), defaultLoad: () => ({ ...cfg, gpuLayers: 'all' }), fit: fitWith(3 * GiB) })
    expect((await svc.verdict('acme/model-GGUF', sha, choiceOf(4 * GiB))).state).toBe('wontFit')
  })

  it('falls back to the file size when the header cannot be read, and says so', async () => {
    // The storage serves bytes that are not a GGUF.
    const files = { 'm-Q4_K_M.gguf': Buffer.from('definitely not a gguf header, just text'.repeat(10)) }
    const svc = new VerdictService({ hub: hubDeps(files), defaultLoad: () => cfg, fit: fitWith(24 * GiB) })
    const v = await svc.verdict('acme/model-GGUF', sha, choiceOf(4 * GiB))
    expect(v.basis).toBe('fileSize')
    expect(v.state).toBe('fits')
    expect(v.reason).toMatch(/file size only/)
    expect(v.layers).toBeNull()
  })

  it('is unknown when no GPU memory is known', async () => {
    const files = { 'm-Q4_K_M.gguf': model() }
    const svc = new VerdictService({ hub: hubDeps(files), defaultLoad: () => cfg, fit: (m, c) => estimateMemory(m, c, { vramBytes: null, ramBytes: 8 * GiB }) })
    const v = await svc.verdict('acme/model-GGUF', sha, choiceOf(4 * GiB))
    expect(v.state).toBe('unknown')
    expect(v.reason).toMatch(/not known/)
  })

  it('keeps the parsed header per commit but rates again with the memory free now', async () => {
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': model() } })
    let free = 24 * GiB
    const svc = new VerdictService({ hub: { fetch: hub.fetch, token: async () => null }, defaultLoad: () => cfg, fit: (m, c) => fitWith(free)(m, c) })
    expect((await svc.verdict('acme/model-GGUF', sha, choiceOf(4 * GiB))).state).toBe('fits')
    const requests = hub.storageRequests().length
    free = 1 * GiB
    expect((await svc.verdict('acme/model-GGUF', sha, choiceOf(4 * GiB))).state).not.toBe('fits')
    expect(hub.storageRequests().length).toBe(requests)
  })

  it('does not rate a LoRA adapter as a model', async () => {
    const kv: Kv = { 'general.architecture': { t: 'str', v: 'llama' }, 'general.type': { t: 'str', v: 'adapter' }, 'adapter.type': { t: 'str', v: 'lora' } }
    const svc = new VerdictService({ hub: hubDeps({ 'm-Q4_K_M.gguf': buildGguf(kv, [], 100) }), defaultLoad: () => cfg, fit: fitWith(24 * GiB) })
    const v = await svc.verdict('acme/model-GGUF', sha, choiceOf(10000))
    expect(v.state).toBe('unknown')
    expect(v.reason).toMatch(/adapter/)
  })

  it('writes the numbers into the reason', () => {
    const est = estimateMemory({ id: 'x', name: 'x', folder: '', path: 'x', files: ['x'], sizeBytes: 4 * GiB, info: null, modifiedAt: 0 }, cfg, { vramBytes: 24 * GiB, ramBytes: GiB, gpus: [gpu(24 * GiB)] })
    expect(rate(est, 'fileSize').reason).toMatch(/GB of GPU memory/)
  })
})
