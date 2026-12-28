// Reads .basalt packs: the header with its section table (the first 64 KiB) and the `meta` section (JSON, 4 to 24 MB, near
// the end of the file), and makes the library's model information from them. Every number in a file is checked before it is
// used: a damaged or hostile one gives a sentence, never a crash or a huge read.
//
// The layout is the one of Basalt's tools/model_file.py (all numbers little-endian):
//   header, 64 bytes    magic, u32 version, u32 sections, u64 size of this file, u8 part, u8 files after the first, pack id
//   section, 128 bytes  64 bytes of name, u64 offset, u64 size, sha256, u8 part
//   later file, 40 bytes, only in the first file, after the sections: u64 size, pack id
import { promises as fs } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import type { BasaltDrafter, BasaltPack, GgufInfo } from '@shared/types'
import { toGgufInfo } from '../models/gguf'

/** The header and its section table always fit in this many bytes at the start of a file. */
export const BASALT_HEAD_BYTES = 64 * 1024

const MAGIC = 'BASALTMF'
/** Version 2 is a pack of one file; version 3 can be split into several. */
const OLDEST_VERSION = 2
const NEWEST_VERSION = 3
const HEADER_BYTES = 64
const SECTION_BYTES = 128
const PART_BYTES = 40
const NAME_BYTES = 64
const MAX_SECTIONS = Math.floor((BASALT_HEAD_BYTES - HEADER_BYTES) / SECTION_BYTES)
/** File names have two digits for the part. */
const MAX_PARTS = 99
/** Two to three times the largest `meta` of the published packs. */
const MAX_META_BYTES = 64 * 1024 * 1024
/** The same limit as for a GGUF's number lists; the tokenizer's are far longer and not needed here. */
const MAX_KEPT_ARRAY = 1024
/** Longer texts (the chat template, a licence) are not part of the model information. */
const MAX_KEPT_TEXT = 1000

export interface BasaltSection {
  name: string
  offset: number
  bytes: number
  /** The file of a split pack it is in: 0 = the first. */
  part: number
}

export interface BasaltHeader {
  version: number
  /** The size the file must have; a smaller file is an unfinished download. */
  fileBytes: number
  /** 0 = the first (or only) file of the pack. */
  part: number
  /** Files after the first. */
  extraParts: number
  /** Hex; the same in every file of a split pack. */
  packId: string
  sections: BasaltSection[]
  /** The sizes of the files after the first, in order. Only the first file lists them. */
  laterBytes: number[]
}

const damaged = (what: string): Error => new Error(`The pack's header is damaged: ${what}. Download the file again.`)

/** Reads the first BASALT_HEAD_BYTES of a file. Throws a sentence when it is not a pack this app can read. */
export function parseBasaltHeader(head: Uint8Array): BasaltHeader {
  const buf = Buffer.from(head.buffer, head.byteOffset, head.byteLength)
  if (buf.toString('latin1', 0, MAGIC.length) !== MAGIC) throw new Error('Not a Basalt pack.')
  if (buf.length < BASALT_HEAD_BYTES) throw new Error('The pack ends inside its header. Download the file again.')
  const version = buf.readUInt32LE(8)
  if (version > NEWEST_VERSION) throw new Error(`This pack has format version ${version}, which is newer than this app can read. Update LLM Suite.`)
  if (version < OLDEST_VERSION) throw new Error(`This pack has the old format version ${version}, which Basalt no longer reads. Download a newer pack of the model.`)

  const count = buf.readUInt32LE(12)
  const fileBytes = Number(buf.readBigUInt64LE(16))
  const part = buf.readUInt8(24)
  const extraParts = buf.readUInt8(25)
  if (count > MAX_SECTIONS) throw damaged(`it lists ${count} sections, and at most ${MAX_SECTIONS} are possible`)
  if (extraParts >= MAX_PARTS || part > extraParts || (extraParts && version === OLDEST_VERSION)) throw damaged('its file numbers cannot be right')
  if (!Number.isSafeInteger(fileBytes)) throw damaged('its size cannot be right')
  const partsAt = HEADER_BYTES + count * SECTION_BYTES
  const laterCount = part === 0 ? extraParts : 0
  if (partsAt + laterCount * PART_BYTES > BASALT_HEAD_BYTES) throw damaged('its section table is too long')
  const laterBytes = Array.from({ length: laterCount }, (_, i) => Number(buf.readBigUInt64LE(partsAt + i * PART_BYTES)))
  if (!laterBytes.every(Number.isSafeInteger)) throw damaged('its size cannot be right')

  const sections: BasaltSection[] = []
  for (let i = 0; i < count; i++) {
    const at = HEADER_BYTES + i * SECTION_BYTES
    const end = buf.subarray(at, at + NAME_BYTES).indexOf(0)
    const s: BasaltSection = {
      name: buf.toString('utf8', at, at + (end < 0 ? NAME_BYTES : end)),
      offset: Number(buf.readBigUInt64LE(at + NAME_BYTES)),
      bytes: Number(buf.readBigUInt64LE(at + NAME_BYTES + 8)),
      part: buf.readUInt8(at + 112)
    }
    // The first file lists every section of the pack; a later one only its own.
    const inBytes = s.part === part ? fileBytes : laterBytes[s.part - 1]
    if (inBytes === undefined) throw damaged(`the section "${s.name}" is in a file the pack does not have`)
    if (s.offset < BASALT_HEAD_BYTES || s.offset > inBytes || s.bytes > inBytes - s.offset) throw damaged(`the section "${s.name}" lies outside the file`)
    sections.push(s)
  }
  return { version, fileBytes, part, extraParts, packId: buf.toString('hex', 32, 64), sections, laterBytes }
}

/** Where the model's description (JSON) is. Throws a sentence when there is none or its size cannot be right. */
export function metaSection(header: BasaltHeader): BasaltSection {
  const meta = header.sections.find((s) => s.name === 'meta')
  if (!meta?.bytes) throw damaged('it has no description of the model')
  if (meta.bytes > MAX_META_BYTES) throw damaged('the description of the model is far too large')
  return meta
}

/** One tag of a precision, as packs name them: NVFP4, MXFP8, MX8, DQ6_K, F8, BF16, IQ1_M, Q4_K_XL. */
const TAG = '(?:NVFP\\d+|MXFP\\d+(?:_MOE)?|MX\\d+|DQ\\d+(?:_[A-Z0-9]+)*|BF16|FP?(?:8|16|32)|I?Q\\d+(?:_[A-Z0-9]+)*)'
/** One tag or several side by side (experts and the rest of the model): "NVFP4-F8", "UD-IQ1_M". */
const QUANT_IN_NAME = new RegExp(`(?:^|[-_. ])((?:UD-)?${TAG}(?:-${TAG})*)(?=$|[-_. ])`, 'gi')
/** Packs of mixed precision say the mean: "STQ-2.750bpw-12GB". */
const BITS_IN_NAME = /(?:^|[-_. ])(?:([A-Z][A-Z0-9]*)[-_. ])?(\d+(?:\.\d+)?)bpw(?=$|[-_. ])/i

/** The precision a pack's file name (or its own name) states; undefined when it states none. */
export function basaltQuant(name: string): string | undefined {
  const base = (name.split(/[\\/]/).at(-1) ?? '').replace(/(?:-\d\d)?\.basalt$/i, '')
  const bits = BITS_IN_NAME.exec(base)
  if (bits) return `${/^(?:STQ|EXL3)$/i.test(bits[1] ?? '') ? `${bits[1].toUpperCase()} ` : ''}${bits[2]}bpw`
  return [...base.matchAll(QUANT_IN_NAME)].at(-1)?.[1].toUpperCase()
}

/** Architectures whose settings are stored under another name than `general.architecture` says. */
const KV_PREFIX: Record<string, string> = { hy4flash: 'hy_v4_flash', glm5next: 'glm5-next' }

/** Models whose image encoder is stored among their other weights; its layer count says whether it is there. */
const VISION_LAYERS: Record<string, string> = { mistral5: 'mistral5.vision.block_count', museglimmer: 'museglimmer.vision.block_count' }

/**
 * The section that holds each drafter --drafter can choose. Only Qwen4 and Qwen3.8-Flash-Next have a choice; the one drafter
 * other models have (DSpark, DFly2, or stored among their own weights) counts in `drafterBytes` alone.
 */
const DRAFTER_SECTIONS: [BasaltDrafter, string][] = [
  ['dmtp', 'dmtp'],
  ['dflash2', 'dflash2'],
  ['mtp', 'mtp/dense']
]

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** The sections of a drafter or an image encoder, and how their weights are named when they are stored among the model's own. */
const DRAFTER = { section: /^(?:mtp\/|dmtp|dflash2|dspark|dfly)/, tensor: /^(?:mtp|dflash2?|dspark|assistant)\./ }
const VISION = { section: /^vision\//, tensor: /^v\./ }

/** Bytes of such weights outside their own sections, whose sizes are in the section table (`meta.tensors` lists every weight). */
function tensorBytes(tensors: unknown, what: { section: RegExp; tensor: RegExp }): number {
  let sum = 0
  for (const [key, t] of isObject(tensors) ? Object.entries(tensors) : []) {
    if (!what.tensor.test(key) || !isObject(t) || what.section.test(String(t.section))) continue
    if (Number.isSafeInteger(t.bytes) && (t.bytes as number) > 0) sum += t.bytes as number
  }
  return sum
}

/** The values the model information is made from, as the GGUF reader would give them: no vocabulary, no long texts. */
function usefulKv(kv: Record<string, unknown>, architecture: string): Record<string, unknown> {
  const prefix = KV_PREFIX[architecture]
  const kept = (v: unknown): boolean =>
    Number.isFinite(v) ||
    typeof v === 'boolean' ||
    (typeof v === 'string' && v.length <= MAX_KEPT_TEXT) ||
    (Array.isArray(v) && v.length <= MAX_KEPT_ARRAY && v.every((x) => Number.isFinite(x) || typeof x === 'boolean'))
  const out: [string, unknown][] = []
  for (const [key, v] of Object.entries(kv)) {
    if (!kept(v)) continue
    out.push([key, v])
    if (prefix && key.startsWith(`${prefix}.`)) out.push([architecture + key.slice(prefix.length), v])
  }
  return Object.fromEntries(out)
}

/** The model information from a header and the JSON text of its `meta` section. */
export function basaltInfo(header: BasaltHeader, meta: string, fileName: string): { info: GgufInfo; pack: BasaltPack } {
  let parsed: unknown
  try {
    parsed = JSON.parse(meta)
  } catch {
    throw new Error('The description of the model in this pack is damaged. Download the file again.')
  }
  const all = isObject(parsed) ? parsed : {}
  const kv = isObject(all.gguf_kv) ? all.gguf_kv : {}
  const architecture = kv['general.architecture']
  if (typeof architecture !== 'string' || !architecture || architecture.length > MAX_KEPT_TEXT) {
    throw new Error('This pack does not say which kind of model it holds. Download another pack of the model.')
  }
  const info = toGgufInfo(usefulKv(kv, architecture), fileName)
  // The file type is the one of the weights the pack was made from: it says Q6_K for the NVFP4 pack of Qwen4.
  info.fileType = undefined
  const ownName = typeof all.name === 'string' ? all.name.slice(0, MAX_KEPT_TEXT) : ''
  info.quantization = basaltQuant(fileName) ?? basaltQuant(ownName)
  // Basalt has a template of its own for the models whose packs hold none.
  info.hasChatTemplate = true

  const bytesOf = (is: (name: string) => boolean): number => header.sections.reduce((sum, s) => sum + (is(s.name) ? s.bytes : 0), 0)
  const has = (name: string): boolean => header.sections.some((s) => s.name === name)
  const visionLayers = VISION_LAYERS[architecture]
  return {
    info,
    pack: {
      expertBytes: bytesOf((n) => n === 'experts'),
      visionBytes: bytesOf((n) => VISION.section.test(n)) + (visionLayers ? tensorBytes(all.tensors, VISION) : 0),
      drafterBytes: bytesOf((n) => DRAFTER.section.test(n)) + tensorBytes(all.tensors, DRAFTER),
      drafters: DRAFTER_SECTIONS.filter(([, section]) => has(section)).map(([drafter]) => drafter),
      vision: visionLayers ? !!kv[visionLayers] : has('vision/mmproj'),
      parts: header.extraParts + 1
    }
  }
}

// ---------- Files on disk ----------

const FIRST_PART = '-01.basalt'

/** The path of a later file of a split pack (1 = the second), or null when the first is not named the way Basalt needs it. */
export function basaltPartPath(first: string, part: number): string | null {
  const name = basename(first)
  if (!name.endsWith(FIRST_PART)) return null
  return join(dirname(first), `${name.slice(0, -FIRST_PART.length)}-${String(part + 1).padStart(2, '0')}.basalt`)
}

const GB = 1024 ** 3
/** Counted like the sizes the window shows. */
const gb = (bytes: number): string => `${(bytes / GB).toFixed(bytes >= 10 * GB ? 1 : 2)} GB`

async function readAt(fh: fs.FileHandle, offset: number, bytes: number): Promise<Buffer> {
  const buf = Buffer.alloc(bytes)
  let got = 0
  while (got < bytes) {
    const { bytesRead } = await fh.read(buf, got, bytes - got, offset + got)
    if (!bytesRead) break
    got += bytesRead
  }
  return buf.subarray(0, got)
}

/** Reads the header of one file of a pack, whichever it is, and the size the file has. */
export async function readBasaltHeader(path: string): Promise<{ header: BasaltHeader; sizeBytes: number }> {
  const fh = await fs.open(path, 'r')
  try {
    return { header: parseBasaltHeader(await readAt(fh, 0, BASALT_HEAD_BYTES)), sizeBytes: (await fh.stat()).size }
  } finally {
    await fh.close()
  }
}

/** Throws a sentence when a later file of a split pack is missing, unfinished or of another pack. */
async function checkPart(first: string, header: BasaltHeader, part: number): Promise<void> {
  const path = basaltPartPath(first, part)
  if (!path) throw new Error(`The first file of a split pack must end in ${FIRST_PART}. Give the files their original names back.`)
  const name = basename(path)
  let got: Awaited<ReturnType<typeof readBasaltHeader>>
  try {
    got = await readBasaltHeader(path)
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ENOENT') throw new Error(`File ${part + 1} of the ${header.extraParts + 1} files of this pack is missing: ${name}. Download it into the same folder.`)
    if (code) throw err
    throw new Error(`${name}: ${(err as Error).message}`)
  }
  const bytes = header.laterBytes[part - 1]
  const h = got.header
  if (h.part !== part || h.extraParts !== header.extraParts || h.packId !== header.packId || h.fileBytes !== bytes) {
    throw new Error(`${name} belongs to another pack. Download all files of this pack again.`)
  }
  if (got.sizeBytes < bytes) throw new Error(unfinished(name, got.sizeBytes, bytes))
}

const unfinished = (name: string, have: number, want: number): string =>
  `${name} is not complete: ${gb(have)} of ${gb(want)}. Wait until its download has finished, or download it again.`

/** Reads a pack on disk (its first file). Throws a sentence when it cannot be read. */
export async function readBasaltPack(path: string): Promise<{ header: BasaltHeader; info: GgufInfo; pack: BasaltPack }> {
  const { header, sizeBytes } = await readBasaltHeader(path)
  const name = basename(path)
  if (header.part) throw new Error(`${name} is file ${header.part + 1} of a split pack. Use the first file, which ends in ${FIRST_PART}.`)
  if (sizeBytes < header.fileBytes) throw new Error(unfinished(name, sizeBytes, header.fileBytes))
  for (let part = 1; part <= header.extraParts; part++) await checkPart(path, header, part)
  const section = metaSection(header)
  const fh = await fs.open((section.part && basaltPartPath(path, section.part)) || path, 'r')
  let meta: string
  try {
    meta = (await readAt(fh, section.offset, section.bytes)).toString('utf8')
  } finally {
    await fh.close()
  }
  return { header, ...basaltInfo(header, meta, name) }
}
