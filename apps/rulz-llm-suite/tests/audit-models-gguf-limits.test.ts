// GGUF headers with impossible layer numbers (damaged or hostile, from disk or from Discover) must not fill the memory:
// running out of it ends the whole app, at every start.
import { expect, it } from 'vitest'
import { infoFromHeaders, parseGgufBuffer, toGgufInfo } from '../src/main/models/gguf'
import { readChoiceInfo } from '../src/main/discover/verdict'
import { buildGguf, fakeHub, LLAMA_KV, type Kv } from './helpers/discoverFakes'

const hybrid = (blocks: number): Kv => ({ 'general.architecture': { t: 'str', v: 'qwen3next' }, 'qwen3next.block_count': { t: 'u32', v: blocks } })
const parse = (b: Buffer): ReturnType<typeof parseGgufBuffer> => parseGgufBuffer(b, b.length)

// 200,000 layers: far beyond any model, but still harmless when the limit is missing.
it('ignores a layer count beyond any real model', () => {
  const info = infoFromHeaders(parse(buildGguf(hybrid(200_000))), [], 'bad.gguf')
  expect(info.architecture).toBe('qwen3next')
  expect(info.blockCount).toBeUndefined()
  expect(info.recurrentLayers).toBeUndefined()
  for (const n of [2.5, -1, NaN]) expect(toGgufInfo({ 'general.architecture': 'llama', 'llama.block_count': n }, 'm.gguf').blockCount).toBeUndefined()
  expect(infoFromHeaders(parse(buildGguf(hybrid(48))), [], 'good.gguf')).toMatchObject({ blockCount: 48, recurrentLayers: expect.any(Array) })
})

it('ignores the tensor sizes when a tensor names an impossible layer', () => {
  for (const name of ['blk.200000.attn_q.weight', 'blk.200000.ffn_up_exps.weight']) {
    const h = parse(buildGguf(LLAMA_KV, [['blk.0.attn_q.weight', 0], [name, 64]], 128))
    expect(h.tensorSizes).toBeUndefined()
    expect(h.expertBytes).toBeUndefined()
    expect(infoFromHeaders(h, [], 'm.gguf').blockCount).toBe(4)
  }
})

it('ignores the tensor sizes when many names each claim a high layer', () => {
  const many = Array.from({ length: 100 }, (_, i): [string, number] => [`blk.4000.t${i}.weight`, i * 32])
  expect(parse(buildGguf(LLAMA_KV, many, 3200)).tensorSizes).toBeUndefined()
})

it('applies to the remote headers Discover reads', async () => {
  const bad = buildGguf(hybrid(200_000), [['blk.200000.attn_q.weight', 0]], 64)
  const hub = fakeHub({ files: { 'bad.gguf': bad } })
  const info = await readChoiceInfo({ fetch: hub.fetch, token: async () => null }, 'acme/model-GGUF', 'a'.repeat(40), { files: [{ name: 'bad.gguf', path: 'bad.gguf', sizeBytes: bad.length } as never] })
  expect(info.blockCount).toBeUndefined()
  expect(info.recurrentLayers).toBeUndefined()
  expect(info.tensorSizes).toBeUndefined()
})
