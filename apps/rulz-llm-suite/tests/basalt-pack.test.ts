// Reading .basalt packs: the header, the model information made from the description, split packs, and damaged files. The
// section names, sizes and settings are those of published packs (headers read from Hugging Face).
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { BASALT_HEAD_BYTES, basaltInfo, basaltPartPath, basaltQuant, metaSection, parseBasaltHeader, readBasaltPack, type BasaltHeader } from '../src/main/basalt/pack'
import { formatBytes } from '../src/renderer/src/lib/format'
import { buildBasalt, buildBasaltParts, QWEN4_KV, type FakeBasalt } from './helpers/basaltFakes'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})
function folder(files: Record<string, Buffer>): string {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-basalt-pack-'))
  dirs.push(dir)
  for (const [name, data] of Object.entries(files)) writeFileSync(join(dir, name), data)
  return dir
}

const headOf = (pack: Buffer): Buffer => pack.subarray(0, BASALT_HEAD_BYTES)
const metaOf = (pack: Buffer, header: BasaltHeader): string => {
  const m = metaSection(header)
  return pack.toString('utf8', m.offset, m.offset + m.bytes)
}
function infoOf(o: FakeBasalt, fileName: string): ReturnType<typeof basaltInfo> {
  const pack = buildBasalt({ headOnly: true, ...o })
  const header = parseBasaltHeader(headOf(pack))
  return basaltInfo(header, metaOf(pack, header), fileName)
}

/** The sections of Qwen4-35B-A3B-NVFP4.basalt that say something about it, with their sizes in bytes. */
const QWEN4_NVFP4 = {
  dense: 128_849_019,
  experts: 18_119_393_280,
  'experts.layout': 2048,
  gguf: 12_058_172_000,
  'mtp/dense': 42_949_673,
  'mtp/experts': 225_485_783,
  'mtp/draft_vocab': 1_000_000,
  'vision/mmproj': 902_821_632,
  'vision/text_vocab': 20_000_000,
  dflash2: 547_608_330
}

describe('parseBasaltHeader', () => {
  it('reads the section table of a pack', () => {
    const pack = buildBasalt({ sections: { experts: Buffer.from('xyz'), 'tokenizer/vocab.json': '{}' } })
    const h = parseBasaltHeader(headOf(pack))
    expect(h).toMatchObject({ version: 2, part: 0, extraParts: 0, fileBytes: pack.length, laterBytes: [] })
    expect(h.sections.map((s) => s.name)).toEqual(['experts', 'tokenizer/vocab.json', 'meta'])
    expect(h.sections[0]).toEqual({ name: 'experts', offset: BASALT_HEAD_BYTES, bytes: 3, part: 0 })
  })

  it('reads a pack of one file in the version of split packs', () => {
    expect(parseBasaltHeader(headOf(buildBasalt({ version: 3 }))).version).toBe(3)
  })

  it('reads the header out of a larger buffer', () => {
    const pack = buildBasalt()
    const inside = Buffer.concat([Buffer.alloc(7, 1), pack])
    expect(parseBasaltHeader(new Uint8Array(inside.buffer, inside.byteOffset + 7, BASALT_HEAD_BYTES)).fileBytes).toBe(pack.length)
  })

  it('tells which file of a split pack it is, and where each section is', () => {
    const [first, second] = buildBasaltParts([{ experts: 5000 }, { gguf: 3000 }]).map((f) => parseBasaltHeader(headOf(f)))
    expect(first).toMatchObject({ version: 3, part: 0, extraParts: 1, laterBytes: [second.fileBytes] })
    expect(first.sections.map((s) => [s.name, s.part])).toEqual([['experts', 0], ['gguf', 1], ['meta', 1]]) // prettier-ignore
    expect(second).toMatchObject({ part: 1, extraParts: 1, packId: first.packId, laterBytes: [] })
    expect(second.sections.map((s) => s.name)).toEqual(['gguf', 'meta'])
  })

  const patched = (patch: (head: Buffer) => void): (() => BasaltHeader) => () => parseBasaltHeader(headOf(buildBasalt({ sections: { experts: 100 }, patch })))
  it.each<[string, () => BasaltHeader, RegExp]>([
    ['another file', () => parseBasaltHeader(Buffer.from('GGUF'.padEnd(BASALT_HEAD_BYTES, '\0'))), /^Not a Basalt pack\.$/],
    ['an empty file', () => parseBasaltHeader(new Uint8Array(0)), /^Not a Basalt pack\.$/],
    ['a file that ends in the header', () => parseBasaltHeader(buildBasalt().subarray(0, 5000)), /ends inside its header/],
    ['a newer version', patched((h) => h.writeUInt32LE(4, 8)), /format version 4, which is newer .* Update LLM Suite/],
    ['the old version', patched((h) => h.writeUInt32LE(1, 8)), /old format version 1/],
    ['more sections than fit', patched((h) => h.writeUInt32LE(0xffffffff, 12)), /lists 4294967295 sections/],
    ['a file number beyond the last', patched((h) => h.writeUInt8(1, 24)), /file numbers/],
    ['several files in version 2', patched((h) => h.writeUInt8(1, 25)), /file numbers/],
    ['a size no file can have', patched((h) => h.writeBigUInt64LE(0xffffffffffffffffn, 16)), /size cannot be right/],
    ['a section past the end', patched((h) => h.writeBigUInt64LE(1n << 62n, 64 + 72)), /section "experts" lies outside/],
    ['a section that starts past the end', patched((h) => h.writeBigUInt64LE(0xfffffffffffffff0n, 64 + 64)), /section "experts" lies outside/],
    ['a section in the header', patched((h) => h.writeBigUInt64LE(0n, 64 + 64)), /section "experts" lies outside/],
    ['a section in a file that does not exist', patched((h) => h.writeUInt8(9, 64 + 112)), /in a file the pack does not have/]
  ])('refuses %s with a sentence', (_what, read, message) => {
    expect(read).toThrow(message)
  })

  it('refuses a table whose later files do not fit in the header', () => {
    const [first] = buildBasaltParts([{ a: 1 }, { b: 1 }, { c: 1 }])
    first.writeUInt32LE(511, 12)
    expect(() => parseBasaltHeader(headOf(first))).toThrow(/section table is too long/)
  })
})

describe('metaSection', () => {
  it('refuses a pack without a description, or with one that is far too large', () => {
    expect(() => metaSection(parseBasaltHeader(headOf(buildBasalt({ meta: null }))))).toThrow(/no description/)
    const huge = { ...parseBasaltHeader(headOf(buildBasalt())), sections: [{ name: 'meta', offset: BASALT_HEAD_BYTES, bytes: 65 * 1024 * 1024, part: 0 }] }
    expect(() => metaSection(huge)).toThrow(/far too large/)
  })
})

describe('basaltQuant', () => {
  it.each([
    ['Qwen4-35B-A3B-NVFP4.basalt', 'NVFP4'],
    ['Qwen4-35B-A3B-MXFP8.basalt', 'MXFP8'],
    ['Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt', 'STQ 2.750bpw'],
    ['Muse-Glimmer-1.5-30B-3.50bpw-Attn4.00.basalt', '3.50bpw'],
    ['Qwen3.8-FN-NVFP4-DQ6_K.basalt', 'NVFP4-DQ6_K'],
    ['Qwen3.8-FN-NVFP4-DQ8.basalt', 'NVFP4-DQ8'],
    ['Qwen3.8-FN-UD-IQ1_M.basalt', 'UD-IQ1_M'],
    ['Qwen3.8-FN-UD-Q4_K_XL.basalt', 'UD-Q4_K_XL'],
    ['Qwen3.8-FN-Q8_0.basalt', 'Q8_0'],
    ['Gemma-4-12B-it-F8.basalt', 'F8'],
    ['Gemma-4-26B-A4B-it-NVFP4-F8.basalt', 'NVFP4-F8'],
    ['Inkling-2-Mini-NVFP4-MX8.basalt', 'NVFP4-MX8'],
    ['Mistral-5-Nano-Preview-MXFP4.basalt', 'MXFP4'],
    ['Qwen3.8-27B-QUASAR-NVFP4.basalt', 'NVFP4'],
    ['deep/folder/Big-Q8_0-01.basalt', 'Q8_0'],
    ['DeepSeek-V4.1-Flash-1214-01.basalt', undefined]
  ])('%s', (name, label) => {
    expect(basaltQuant(name)).toBe(label)
  })
})

describe('basaltInfo', () => {
  it('describes the default pack of Qwen4-35B-A3B', () => {
    const { info, pack } = infoOf({ sections: QWEN4_NVFP4 }, 'Qwen4-35B-A3B-NVFP4.basalt')
    expect(info).toMatchObject({ architecture: 'qwen4exp', contextLength: 1048576, blockCount: 40, embeddingLength: 2048, expertCount: 256, expertUsedCount: 8, headCountKv: 2 })
    // Its general.file_type is Q6_K's.
    expect(info.quantization).toBe('NVFP4')
    expect(info.fileType).toBeUndefined()
    // Neither the settings nor a section hold one: Basalt brings it.
    expect(info.hasChatTemplate).toBe(true)
    expect(info.sizeLabel).toBeUndefined()
    // A pack's drafter is not llama.cpp's built-in draft.
    expect(info.mtpLayers).toBeUndefined()
    expect(pack).toEqual({
      expertBytes: 18_119_393_280,
      visionBytes: 902_821_632 + 20_000_000,
      drafterBytes: 42_949_673 + 225_485_783 + 1_000_000 + 547_608_330,
      drafters: ['dflash2', 'mtp'],
      vision: true,
      parts: 1
    })
  })

  it('lists DMTP first when the pack has it', () => {
    expect(infoOf({ sections: { ...QWEN4_NVFP4, dmtp: 1000 } }, 'x.basalt').pack.drafters).toEqual(['dmtp', 'dflash2', 'mtp'])
  })

  it('counts a drafter and a vision encoder that are stored among the weights of the model', () => {
    const muse = infoOf(
      {
        kv: { 'general.architecture': 'museglimmer', 'museglimmer.vision.block_count': 24 },
        sections: { gguf: 10_000 },
        meta: {
          tensors: {
            'blk.0.attn_output.weight': { bytes: 5000, offset: 0 },
            'dflash.fc.0.weight': { bytes: 300, offset: 5000 },
            'dflash.norm.weight': { bytes: 20, offset: 5300, section: 'gguf' },
            'dflash.elsewhere': { bytes: 7000, offset: 0, section: 'dflash2' },
            'dflash.damaged': { bytes: 'many' },
            // STQ packs keep some weights in a section of their own.
            'dflash.blk.0.weight': { bytes: 40, offset: 0, section: 'stq' },
            'v.blk.0.weight': { bytes: 1000, offset: 6000 }
          }
        }
      },
      'Muse-Glimmer-1.5-30B-NVFP4.basalt'
    )
    // --drafter has nothing to choose there.
    expect(muse.pack).toMatchObject({ drafterBytes: 360, drafters: [], visionBytes: 1000, vision: true })
    const dspark = infoOf({ sections: { 'dspark/gguf': 900, dfly: 50 }, kv: { 'general.architecture': 'deepseek41' } }, 'x.basalt')
    expect(dspark.pack).toMatchObject({ drafterBytes: 950, drafters: [] })
  })

  it('takes the precision from the own name of a renamed pack, never from the file type', () => {
    expect(infoOf({ meta: { name: 'Qwen4-35B-A3B-STQ-2.500bpw-8GB' } }, 'mine.basalt').info.quantization).toBe('STQ 2.500bpw')
    expect(infoOf({ meta: { name: 'ckpt' } }, 'mine.basalt').info.quantization).toBeUndefined()
  })

  it('reads the settings of Hy4-flash, which are stored under another name', () => {
    const { info } = infoOf({ kv: { 'general.architecture': 'hy4flash', 'hy_v4_flash.context_length': 262144, 'hy_v4_flash.block_count': 42 } }, 'Hy4-flash-NVFP4.basalt')
    expect(info).toMatchObject({ architecture: 'hy4flash', contextLength: 262144, blockCount: 42 })
  })

  it('says a pack reads images by the rule of the server', () => {
    const vision = (architecture: string, sections: Record<string, number>, kv: Record<string, unknown> = {}): boolean =>
      infoOf({ kv: { 'general.architecture': architecture, ...kv }, sections, meta: { vision: { projector: 'x' } } }, 'x.basalt').pack.vision
    // The 12B pack of Gemma 4 describes a vision encoder in its meta, but does not hold it.
    expect(vision('gemma4', {})).toBe(false)
    expect(vision('gemma4', { 'vision/mmproj': 100 })).toBe(true)
    expect(vision('museglimmer', {}, { 'museglimmer.vision.block_count': 24 })).toBe(true)
    expect(vision('museglimmer', { 'vision/mmproj': 100 })).toBe(false)
    expect(vision('mistral5', {}, { 'mistral5.vision.block_count': 0 })).toBe(false)
  })

  it('keeps nothing of the vocabulary and the long texts', () => {
    const { info } = infoOf({ kv: { ...QWEN4_KV, 'tokenizer.ggml.tokens': ['a', 'b'], 'qwen4exp.attention.head_count_kv': Array(5000).fill(2), 'general.name': 'n'.repeat(100_000) } }, 'x.basalt')
    expect(info.name).toBeUndefined()
    // As in a GGUF: a list this long is not one of layers, so the head count is all that is known.
    expect(info.headCountKv).toBe(16)
  })

  it.each(['', 'not json', 'null', '[]', '{"gguf_kv":[]}', '{"gguf_kv":{"general.architecture":7}}', '{"gguf_kv":{"general.architecture":""}}'])('refuses the description %j with a sentence', (meta) => {
    const header = parseBasaltHeader(headOf(buildBasalt()))
    expect(() => basaltInfo(header, meta, 'x.basalt')).toThrow(/^(The description of the model|This pack does not say).*\.$/)
  })
})

describe('readBasaltPack', () => {
  it('reads a pack on disk', async () => {
    const dir = folder({ 'Qwen4-35B-A3B-NVFP4.basalt': buildBasalt({ sections: { experts: 4000, 'vision/mmproj': 10 } }) })
    const got = await readBasaltPack(join(dir, 'Qwen4-35B-A3B-NVFP4.basalt'))
    expect(got.info).toMatchObject({ architecture: 'qwen4exp', quantization: 'NVFP4' })
    expect(got.pack).toMatchObject({ expertBytes: 4000, vision: true, parts: 1 })
  })

  it('refuses a file shorter than its header says', async () => {
    const whole = buildBasalt({ sections: { experts: 4000 } })
    const dir = folder({ 'x.basalt': whole.subarray(0, whole.length - 1) })
    await expect(readBasaltPack(join(dir, 'x.basalt'))).rejects.toThrow(/x\.basalt is not complete: .* of .*download it again/)
  })

  it('counts the size of an unfinished pack like the size shown beside it', async () => {
    // Only the start is there; the header says how much there will be.
    const start = (experts: number): Buffer => buildBasalt({ headOnly: true, sections: { experts } })
    const dir = folder({ 'big.basalt': start(17e9), 'small.basalt': start(10.5e9) })
    await expect(readBasaltPack(join(dir, 'big.basalt'))).rejects.toThrow(`big.basalt is not complete: 0.00 GB of ${formatBytes(17e9)}.`)
    // Under 10 GB with one more digit.
    await expect(readBasaltPack(join(dir, 'small.basalt'))).rejects.toThrow('small.basalt is not complete: 0.00 GB of 9.78 GB.')
  })

  const NAMES = ['Deep-01.basalt', 'Deep-02.basalt']
  const split = (o: { packId?: number } = {}): [Buffer, Buffer] => buildBasaltParts([{ experts: 5000 }, { gguf: 3000, dspark: 9 }], o) as [Buffer, Buffer]

  it('reads the description of a split pack from its last file', async () => {
    const [a, b] = split()
    const got = await readBasaltPack(join(folder({ [NAMES[0]]: a, [NAMES[1]]: b }), NAMES[0]))
    expect(got.info.architecture).toBe('qwen4exp')
    expect(got.pack).toMatchObject({ expertBytes: 5000, drafterBytes: 9, drafters: [], parts: 2 })
  })

  it('names the file of a split pack that is missing, unfinished, damaged or of another pack', async () => {
    const [a, b] = split()
    const read = (files: Record<string, Buffer>, name = NAMES[0]): Promise<unknown> => readBasaltPack(join(folder(files), name))
    await expect(read({ [NAMES[0]]: a })).rejects.toThrow(/File 2 of the 2 files of this pack is missing: Deep-02\.basalt/)
    await expect(read({ [NAMES[0]]: a, [NAMES[1]]: b.subarray(0, b.length - 1) })).rejects.toThrow(/Deep-02\.basalt is not complete/)
    await expect(read({ [NAMES[0]]: a, [NAMES[1]]: b.subarray(0, 100) })).rejects.toThrow(/Deep-02\.basalt: The pack ends inside its header/)
    await expect(read({ [NAMES[0]]: a, [NAMES[1]]: split({ packId: 1 })[1] })).rejects.toThrow(/Deep-02\.basalt belongs to another pack/)
    await expect(read({ [NAMES[1]]: b }, NAMES[1])).rejects.toThrow(/Deep-02\.basalt is file 2 of a split pack/)
    await expect(read({ 'renamed.basalt': a, [NAMES[1]]: b }, 'renamed.basalt')).rejects.toThrow(/must end in -01\.basalt/)
  })

  it('finds the later files by the names Basalt gives them', () => {
    expect(basaltPartPath(join('m', 'Deep-01.basalt'), 1)).toBe(join('m', 'Deep-02.basalt'))
    expect(basaltPartPath(join('m', 'Deep-01.basalt'), 11)).toBe(join('m', 'Deep-12.basalt'))
    expect(basaltPartPath(join('m', 'Deep.basalt'), 1)).toBeNull()
  })
})
