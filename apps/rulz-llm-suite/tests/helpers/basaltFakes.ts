// A small .basalt pack for tests: the 64 KiB header with its section table, the sections, and the `meta` JSON, laid out as
// Basalt's tools/model_file.py writes them (but with sections packed closely, so that a pack takes kilobytes).

export const BASALT_HEAD = 64 * 1024

/** The settings of the Qwen4-35B-A3B packs, as their `meta.gguf_kv` holds them. */
export const QWEN4_KV: Record<string, unknown> = {
  'general.architecture': 'qwen4exp',
  'general.type': 'model',
  // Q6_K: the type of the weights the NVFP4 pack was made from, not of the pack.
  'general.file_type': 18,
  'qwen4exp.context_length': 1048576,
  'qwen4exp.block_count': 40,
  'qwen4exp.embedding_length': 2048,
  'qwen4exp.attention.head_count': 16,
  'qwen4exp.attention.head_count_kv': 2,
  'qwen4exp.attention.key_length': 256,
  'qwen4exp.attention.value_length': 256,
  'qwen4exp.expert_count': 256,
  'qwen4exp.expert_used_count': 8
}

export interface FakeBasalt {
  /** Sections besides `meta`: their content, or a size to fill with zeros. */
  sections?: Record<string, Buffer | string | number>
  /** `gguf_kv` of the meta. Default QWEN4_KV. */
  kv?: Record<string, unknown>
  /** More keys of the meta, or its whole text; null = no meta section. */
  meta?: Record<string, unknown> | string | null
  /** Default 2, or 3 for a split pack. */
  version?: number
  /**
   * Only the header and the meta are really there: the sections come after the meta, with the sizes given, and their bytes are
   * left out. For what reads a remote pack's header, where a real one's experts have 18 GB.
   */
  headOnly?: boolean
  /** Changes the finished header, to damage it. */
  patch?: (head: Buffer) => void
}

interface Placed {
  name: string
  offset: number
  bytes: number
  part: number
}

const SHA = Buffer.alloc(32, 0xab)

function header(o: { version: number; fileBytes: number; part: number; extraParts: number; packId: Buffer; sections: Placed[]; later: number[] }): Buffer {
  const head = Buffer.alloc(BASALT_HEAD)
  head.write('BASALTMF', 0, 'latin1')
  head.writeUInt32LE(o.version, 8)
  head.writeUInt32LE(o.sections.length, 12)
  head.writeBigUInt64LE(BigInt(o.fileBytes), 16)
  head.writeUInt8(o.part, 24)
  head.writeUInt8(o.extraParts, 25)
  o.packId.copy(head, 32)
  o.sections.forEach((s, i) => {
    const at = 64 + i * 128
    head.write(s.name, at, 64, 'utf8')
    head.writeBigUInt64LE(BigInt(s.offset), at + 64)
    head.writeBigUInt64LE(BigInt(s.bytes), at + 72)
    SHA.copy(head, at + 80)
    head.writeUInt8(s.part, at + 112)
  })
  o.later.forEach((bytes, i) => {
    const at = 64 + o.sections.length * 128 + i * 40
    head.writeBigUInt64LE(BigInt(bytes), at)
    o.packId.copy(head, at + 8)
  })
  return head
}

const dataOf = (v: Buffer | string | number): Buffer => (typeof v === 'number' ? Buffer.alloc(v) : Buffer.isBuffer(v) ? v : Buffer.from(v, 'utf8'))

function metaOf(o: FakeBasalt): Buffer | null {
  if (o.meta === null) return null
  if (typeof o.meta === 'string') return Buffer.from(o.meta, 'utf8')
  return Buffer.from(JSON.stringify({ format: 'basalt', version: 2, name: 'Test Model', gguf_kv: o.kv ?? QWEN4_KV, tensors: {}, ...o.meta }), 'utf8')
}

/** A pack of one file. */
export function buildBasalt(o: FakeBasalt = {}): Buffer {
  const meta = metaOf(o)
  const placed: Placed[] = []
  const data: Buffer[] = []
  let at = BASALT_HEAD
  const place = (name: string, bytes: number, content: Buffer | null): void => {
    placed.push({ name, offset: at, bytes, part: 0 })
    if (content) data.push(content)
    at += bytes
  }
  if (o.headOnly && meta) place('meta', meta.length, meta)
  for (const [name, v] of Object.entries(o.sections ?? {})) {
    if (o.headOnly) place(name, typeof v === 'number' ? v : dataOf(v).length, null)
    else place(name, dataOf(v).length, dataOf(v))
  }
  if (!o.headOnly && meta) place('meta', meta.length, meta)
  const head = header({ version: o.version ?? 2, fileBytes: at, part: 0, extraParts: 0, packId: Buffer.alloc(32), sections: placed, later: [] })
  o.patch?.(head)
  return Buffer.concat([head, ...data])
}

/**
 * A split pack: the files NAME-01.basalt, NAME-02.basalt, ... Each entry of `parts` holds the sections of one file; the meta
 * goes into the last one, as in the published pack of DeepSeek V4.1.
 */
export function buildBasaltParts(parts: Record<string, Buffer | string | number>[], o: Omit<FakeBasalt, 'sections' | 'headOnly' | 'patch'> & { packId?: number } = {}): Buffer[] {
  const packId = Buffer.alloc(32, o.packId ?? 0x5a)
  const meta = metaOf(o)
  const files = parts.map((sections, part) => {
    const all = Object.entries(sections).map(([name, v]) => [name, dataOf(v)] as const)
    if (meta && part === parts.length - 1) all.push(['meta', meta])
    let at = BASALT_HEAD
    const placed = all.map(([name, d]): Placed => {
      const s = { name, offset: at, bytes: d.length, part }
      at += d.length
      return s
    })
    return { placed, data: all.map(([, d]) => d), bytes: at }
  })
  const extraParts = parts.length - 1
  return files.map((f, part) =>
    Buffer.concat([
      header({
        version: o.version ?? 3,
        fileBytes: f.bytes,
        part,
        extraParts,
        packId,
        sections: part ? f.placed : files.flatMap((x) => x.placed),
        later: part ? [] : files.slice(1).map((x) => x.bytes)
      }),
      ...f.data
    ])
  )
}
