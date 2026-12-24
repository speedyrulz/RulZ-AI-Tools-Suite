// LoRA catalog: file list from the server, family and adapter type from training notes, folder name and layer names,
// trigger words from Studio's own list, Model Library and training notes.
import { randomBytes } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { LoraEntry } from '@shared/loraFiles'
import type { AdapterType, Family, LoraInfo } from '@shared/types'
import type { LoraCatalog, ServerHandle } from '../contracts'
import { fileInfo, modelFilePath, readSafetensorsHeader, type FileInfo, type SafetensorsHeader } from './wslFiles'
import { readModelLibraryTriggers, splitTriggerWords, type ModelLibraryQuery } from './modelLibrary'

// ---- family ------------------------------------------------------------------------------------------------------
// Rules measured on 75 LoRAs (_research/studio-m0, G4): training notes first (63 of 75 name their architecture or base
// model), then the folder name, then layer-name patterns from the header. The first three ids match the recipes.

/** Names of a base model ("krea-2", "Flux.2-klein-9b", "p-h3-image", ...) -> family id; undefined when unknown. */
export function familyFromText(text: string): Family | undefined {
  const t = text.toLowerCase().replace(/[\s_/\\]+/g, '-')
  const compact = t.replace(/[^a-z0-9.]/g, '')
  if (/ph3image/.test(compact)) return 'p-h3-image'
  if (/minimax.?h3.?image|h3image/.test(compact)) return 'minimax-h3-image'
  if (/minimax.?h3|h3video/.test(compact)) return 'minimax-h3-video'
  if (/krea.?2/.test(compact)) return 'krea2'
  if (/qwen.?image.?2.?1|qwen21/.test(compact)) return 'qwen-image-2.1'
  if (/flux.?2.?klein|flux2klein/.test(compact)) return 'flux2-klein'
  if (/moss/.test(compact)) return 'moss-image'
  if (/z.?image|zimage/.test(compact)) return 'z-image'
  if (/ideogram/.test(compact)) return /4.?6/.test(compact) ? 'ideogram-4.6' : 'ideogram'
  if (/bria.?fibo/.test(compact)) return 'bria-fibo2'
  if (/flux.?3/.test(compact)) return 'flux3'
  if (/stable.?diffusion.?xl|sdxl/.test(compact)) return 'sdxl'
  return undefined
}

/** A readable id for a base model name no rule knows ("My-Model v2" -> "my-model-v2"). */
function slugFamily(text: string): Family | undefined {
  const s = text.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40)
  return s || undefined
}

/** Layer-name patterns. Only patterns that tell one family from the others; names shared by several families (the
 *  H3 image and video models, many `diffusion_model.blocks` layouts) give nothing. */
export function familyFromKeys(keys: string[]): Family | undefined {
  const has = (re: RegExp): boolean => keys.some((k) => re.test(k))
  if (has(/text_fusion\.layerwise_blocks/) || has(/blocks\.\d+\.attn\.gate\./)) return 'krea2'
  if (has(/audio_patch_proj/)) return 'minimax-h3-video'
  // Ideogram 4 / 4.6 (ComfyUI comfy/ldm/ideogram4/model.py): fused layers.N.attention.qkv, the output Linear is
  // attention.o (not .out), and the per-block modulation is the lower-case adaln_modulation. Ideogram 4 has the same
  // names, so its LoRAs are taken as 4.6 here too (a LoRA whose notes name "ideogram-4" is the family 'ideogram').
  if (has(/(^|[._])layers[._]\d+[._](attention[._]o|adaln_modulation)(?![a-z])/)) return 'ideogram-4.6'
  // MOSS Image (comfy/ldm/moss_image/model.py): layers.N.proj.{qkv|q,k,v|o|ffn_up_gate|ffn_down}, the shared block
  // modulation. A LoRA that trains only attention still has layers.N.proj.q/k/v/o or the fused qkv.
  if (has(/(^|[._])layers[._]\d+[._]proj[._](ffn_up_gate|ffn_down|qkv|q|k|v|o)(?![a-z])/) || has(/(^|[._])shared_block_modulation(?![a-z])/)) return 'moss-image'
  if (has(/content_mode_blocks/)) return 'flux3'
  if (has(/double_blocks\.\d+\.img_attn/) || has(/(^|\.)single_transformer_blocks\./)) return 'flux2-klein'
  if (has(/(^|\.)transformer_blocks\.\d+\.attn\.to_k/) && !has(/single_transformer_blocks/)) return 'qwen-image-2.1'
  if (has(/^lora_unet_(down_blocks|input_blocks|up_blocks|mid_block)/)) return 'sdxl'
  return undefined
}

export function adapterFromKeys(keys: string[]): AdapterType {
  if (keys.length === 0) return 'unknown'
  const has = (re: RegExp): boolean => keys.some((k) => re.test(k))
  if (has(/^rz2?_/)) return 'rulz-combined'
  if (has(/lokr_w1|lokr_/)) return 'lokr'
  if (has(/hada_w1/)) return 'loha'
  if (has(/boft/)) return 'boft'
  if (has(/oft_blocks|oft_R\b/)) return 'oft'
  if (has(/lora_A|lora_B|lora_down|lora_up|\.lora\.down|\.lora\.up/)) return 'lora'
  return 'unknown'
}

function resolveFamily(
  notes: Record<string, string> | null,
  file: string,
  keys: string[]
): { family?: Family; source: LoraInfo['familySource'] } {
  for (const k of ['modelspec.architecture', 'ss_base_model_version', 'ss_base_model']) {
    const v = notes?.[k]?.trim()
    if (!v) continue
    const f = familyFromText(v) ?? slugFamily(v)
    if (f) return { family: f, source: 'notes' }
  }
  const folder = file.includes('/') ? file.split('/')[0] : ''
  const fromFolder = folder ? familyFromText(folder) : undefined
  if (fromFolder) return { family: fromFolder, source: 'folder' }
  const fromKeys = familyFromKeys(keys)
  if (fromKeys) return { family: fromKeys, source: 'layers' }
  return { source: 'unknown' }
}

// ---- trigger words from training notes -----------------------------------------------------------------------------

/** `ss_tag_frequency` is `{ dataset: { tag: count } }` (as JSON text). A tag is offered only when it clearly leads:
 *  up to three tags within 5% of the top count, the next one under 90% of it, and the top count at least 5. */
export function triggersFromTagFrequency(text: string): string[] {
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    return []
  }
  if (data === null || typeof data !== 'object') return []
  const total = new Map<string, number>()
  for (const ds of Object.values(data as Record<string, unknown>)) {
    if (ds === null || typeof ds !== 'object') continue
    for (const [tag, n] of Object.entries(ds as Record<string, unknown>)) {
      if (typeof n === 'number') total.set(tag.trim(), (total.get(tag.trim()) ?? 0) + n)
    }
  }
  const sorted = [...total.entries()].filter(([t]) => t && t.length <= 40).sort((a, b) => b[1] - a[1])
  if (sorted.length === 0) return []
  const top = sorted[0][1]
  if (top < 5) return []
  const leaders = sorted.filter(([, n]) => n >= top * 0.95)
  const rest = sorted.find(([, n]) => n < top * 0.95)
  if (leaders.length > 3 || (rest && rest[1] > top * 0.9)) return []
  return leaders.map(([t]) => t)
}

/** `modelspec.trigger_phrase`, else a clearly leading tag. `ss_output_name` is not a trigger. */
export function triggersFromNotes(notes: Record<string, string> | null): string[] {
  if (!notes) return []
  const phrase = notes['modelspec.trigger_phrase']
  if (phrase) {
    const words = splitTriggerWords(phrase)
    if (words.length > 0) return words
  }
  return notes.ss_tag_frequency ? triggersFromTagFrequency(notes.ss_tag_frequency) : []
}

// ---- Studio's own trigger list ---------------------------------------------------------------------------------------

interface TriggerFile {
  version: 1
  byHash: Record<string, string[]>
  byFile: Record<string, string[]>
}

function parseTriggerFile(text: string): TriggerFile {
  const raw = JSON.parse(text) as Partial<TriggerFile>
  const words = (m: unknown): Record<string, string[]> => {
    const out: Record<string, string[]> = {}
    if (m && typeof m === 'object') {
      for (const [k, v] of Object.entries(m)) if (Array.isArray(v)) out[k] = v.filter((x): x is string => typeof x === 'string')
    }
    return out
  }
  return { version: 1, byHash: words(raw.byHash), byFile: words(raw.byFile) }
}

/** For showing words: any problem reads as an empty list. */
function readTriggerFile(path: string): TriggerFile {
  try {
    return parseTriggerFile(readFileSync(path, 'utf8'))
  } catch {
    return { version: 1, byHash: {}, byFile: {} }
  }
}

/** For changing the list: a missing file is empty; a file that cannot be parsed is moved aside (nothing is lost);
 *  a file that exists but cannot be read stops the change. */
function readTriggerFileForWrite(path: string): TriggerFile {
  let text: string
  try {
    text = readFileSync(path, 'utf8')
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code === 'ENOENT') return { version: 1, byHash: {}, byFile: {} }
    throw new Error(`Your trigger words file could not be read, so nothing was changed: ${e instanceof Error ? e.message : String(e)}`)
  }
  try {
    return parseTriggerFile(text)
  } catch {
    const aside = `${path}.corrupt-${new Date().toISOString().replace(/[:.]/g, '-')}`
    try {
      renameSync(path, aside)
    } catch (e) {
      throw new Error(`Your trigger words file is damaged and could not be moved aside, so nothing was changed: ${e instanceof Error ? e.message : String(e)}`)
    }
    return { version: 1, byHash: {}, byFile: {} }
  }
}

function writeAtomic(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true })
  const tmp = `${path}.${randomBytes(4).toString('hex')}.tmp`
  writeFileSync(tmp, text, 'utf8')
  renameSync(tmp, path)
}

// ---- the catalog ---------------------------------------------------------------------------------------------------------

export interface LoraCatalogDeps {
  appDataDir: string
  /** %APPDATA%\RulZ-Model-Library\index.sqlite; omit to skip Model Library. */
  modelLibraryIndexPath?: string
  /** Replaceable for tests. */
  readHeader?: (path: string) => Promise<SafetensorsHeader>
  readModelLibrary?: (q: ModelLibraryQuery) => string[]
  fileInfoOf?: (path: string) => Promise<FileInfo | undefined>
  concurrency?: number
}

interface Entry {
  info: LoraEntry
  /** Trigger words from the other sources, used when Studio's own list has none. */
  other: { triggers: string[]; source: LoraInfo['triggerSource'] }
}

export function createLoraCatalog(deps: LoraCatalogDeps): LoraCatalog {
  const triggersPath = join(deps.appDataDir, 'triggers.json')
  const readHeader = deps.readHeader ?? readSafetensorsHeader
  const library =
    deps.readModelLibrary ?? ((q: ModelLibraryQuery) => (deps.modelLibraryIndexPath ? readModelLibraryTriggers(deps.modelLibraryIndexPath, q) : []))
  const concurrency = deps.concurrency ?? 8
  const infoOf = deps.fileInfoOf ?? fileInfo
  const entries = new Map<string, Entry>()

  function studioWords(file: string, hash: string | undefined): string[] {
    const t = readTriggerFile(triggersPath)
    const byHash = hash ? t.byHash[hash] : undefined
    if (byHash && byHash.length > 0) return byHash
    const byFile = t.byFile[file]
    return byFile && byFile.length > 0 ? byFile : []
  }

  function applyTriggers(e: Entry): LoraEntry {
    const own = studioWords(e.info.file, e.info.headerHash)
    if (own.length > 0) return { ...e.info, triggers: own, triggerSource: 'studio' }
    return { ...e.info, triggers: e.other.triggers, triggerSource: e.other.triggers.length > 0 ? e.other.source : 'none' }
  }

  async function describe(server: ServerHandle, file: string): Promise<Entry> {
    const { wslComfyRoot, comfyRoot } = server.config
    const linuxPath = !comfyRoot && wslComfyRoot ? `${wslComfyRoot.replace(/\/+$/, '')}/models/loras/${file}` : undefined
    // where the file is on this PC's disk: a Windows folder, or the WSL one over \\wsl.localhost
    const unc = modelFilePath(server.config, 'loras', file)

    let notes: Record<string, string> | null = null
    try {
      notes = await server.client.viewMetadata('loras', file)
    } catch {
      /* the server may not answer for this file */
    }
    let header: SafetensorsHeader | undefined
    let onDisk: FileInfo | undefined
    if (unc) {
      try {
        header = await readHeader(unc)
      } catch {
        /* unreadable (a WSL or drive that does not answer): family and adapter come from the other rules */
      }
      onDisk = await infoOf(unc)
    }
    if (!notes && header && Object.keys(header.metadata).length > 0) notes = header.metadata
    const keys = header?.keys ?? []
    const { family, source } = resolveFamily(notes, file, keys)
    const info: LoraEntry = { file, familySource: source, adapter: adapterFromKeys(keys), triggers: [], triggerSource: 'none' }
    if (family) info.family = family
    if (header) info.headerHash = header.headerHash
    if (onDisk) info.sizeBytes = onDisk.size
    if (onDisk?.addedAt !== undefined) info.addedAt = onDisk.addedAt

    let other: Entry['other'] = { triggers: [], source: 'none' }
    const fromLibrary = linuxPath ? library({ linuxPath }) : comfyRoot && unc ? library({ winPath: unc }) : []
    if (fromLibrary.length > 0) other = { triggers: fromLibrary, source: 'model-library' }
    else {
      const fromNotes = triggersFromNotes(notes)
      if (fromNotes.length > 0) other = { triggers: fromNotes, source: 'notes' }
    }
    return { info, other }
  }

  async function list(server: ServerHandle): Promise<LoraEntry[]> {
    const files = await server.client.listModels('loras')
    const results: Entry[] = new Array(files.length)
    let next = 0
    const worker = async (): Promise<void> => {
      while (next < files.length) {
        const i = next++
        results[i] = await describe(server, files[i])
      }
    }
    await Promise.all(Array.from({ length: Math.min(concurrency, files.length) }, worker))
    // merged, not replaced: a LoRA that only another server has keeps its adapter and family
    for (const e of results) entries.set(e.info.file, e)
    return results.map(applyTriggers)
  }

  return {
    list,

    get(file: string): LoraEntry | undefined {
      const e = entries.get(file)
      return e ? applyTriggers(e) : undefined
    },

    async setTriggers(file: string, words: string[]): Promise<LoraEntry> {
      const clean = words.map((w) => w.trim()).filter((w, i, a) => w && a.indexOf(w) === i)
      let e = entries.get(file)
      if (!e) {
        e = { info: { file, familySource: 'unknown', adapter: 'unknown', triggers: [], triggerSource: 'none' }, other: { triggers: [], source: 'none' } }
        entries.set(file, e)
      }
      const t = readTriggerFileForWrite(triggersPath)
      const hash = e.info.headerHash
      const target = hash ? t.byHash : t.byFile
      const key = hash ?? file
      if (clean.length > 0) target[key] = clean
      else delete target[key]
      if (hash) delete t.byFile[file] // an older entry by file name would shadow nothing, but keep one place
      writeAtomic(triggersPath, `${JSON.stringify(t, null, 2)}\n`)
      return applyTriggers(e)
    }
  }
}
