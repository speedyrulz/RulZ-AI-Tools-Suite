// Inkling 2 PEFT adapters trained with Hugging Face Transformers: the base config fetch (Transformers 5.10 does not know
// inkling2_loop, so convert_lora_to_gguf.py cannot load it itself) and the tensor rename to the names llama.cpp maps.
import { promises as fs } from 'node:fs'
import { hfBearer } from '../remote/secrets'

/** Transformers' module names inside a tensor name, and the original checkpoint's names llama.cpp maps. 1:1 renames only. */
export const INKLING_RENAMES: readonly (readonly [string, string])[] = [
  ['.self_attn.q_proj.linear.', '.attn.wq_du.'],
  ['.self_attn.k_proj.linear.', '.attn.wk_dv.'],
  ['.self_attn.v_proj.linear.', '.attn.wv_dv.'],
  ['.self_attn.o_proj.linear.', '.attn.wo_ud.'],
  ['.self_attn.o_proj.gate_proj.', '.attn.gate_attn.']
]

/** target_modules entries: Transformers' module name to the short checkpoint name. */
export const INKLING_MODULES: Readonly<Record<string, string>> = {
  'q_proj.linear': 'wq_du',
  'k_proj.linear': 'wk_dv',
  'v_proj.linear': 'wv_dv',
  'o_proj.linear': 'wo_ud',
  gate_proj: 'gate_attn'
}

const stripBom = (s: string): string => (s.charCodeAt(0) === 0xfeff ? s.slice(1) : s)

export const isInklingType = (modelType: unknown): boolean => typeof modelType === 'string' && modelType.toLowerCase().startsWith('inkling2')

/** The model_type of a config.json text; '' when it cannot be read. */
export function configModelType(text: string): string {
  try {
    const v = (JSON.parse(stripBom(text)) as { model_type?: unknown } | null)?.model_type
    return typeof v === 'string' ? v : ''
  } catch {
    return ''
  }
}

/** A tensor name through the table: how many entries matched (it must be 0 or 1) and the name after the rename. */
export function mapInklingName(name: string): { name: string; hits: number } {
  let hits = 0
  let out = name
  for (const [from, to] of INKLING_RENAMES) {
    if (!name.includes(from)) continue
    hits++
    out = out.split(from).join(to)
  }
  return { name: out, hits }
}

/** A name that is still in Transformers form after the rename and that the table cannot map. */
const isUnmappable = (name: string): boolean => /\.self_attn\.(q|k|v|o)_proj/.test(name) || /\.mlp\./.test(name) || /experts/.test(name)

/**
 * The new name of every tensor. Empty map when no name needs the rename (the adapter goes through unchanged). Throws a
 * sentence naming one tensor when a name hits two entries, collides after the rename, or cannot be mapped.
 */
export function planInklingRename(names: string[]): Map<string, string> {
  const plan = new Map<string, string>()
  let renamed = 0
  for (const name of names) {
    const m = mapInklingName(name)
    if (m.hits > 1) throw new Error(`The tensor ${name} matches more than one Inkling 2 rename rule, so it cannot be converted safely.`)
    if (m.hits === 1) renamed++
    plan.set(name, m.name)
  }
  if (renamed === 0) return new Map()
  const seen = new Set<string>()
  for (const [from, to] of plan) {
    if (isUnmappable(to)) {
      throw new Error(
        `The adapter has the tensor ${from}, which is named the Hugging Face way and has no known llama.cpp name for Inkling 2. Only the attention weights can be renamed; train the adapter on those, or convert it another way.`
      )
    }
    if (seen.has(to)) throw new Error(`Two tensors would get the name ${to} after the rename (one is ${from}).`)
    seen.add(to)
  }
  return plan
}

/** adapter_config.json text with target_modules in the short checkpoint names; other fields and unknown modules kept. */
export function rewriteTargetModules(text: string): string {
  let cfg: Record<string, unknown>
  try {
    cfg = JSON.parse(stripBom(text)) as Record<string, unknown>
  } catch {
    return text
  }
  if (!cfg || typeof cfg !== 'object' || !Array.isArray(cfg.target_modules)) return text
  const mapOne = (m: unknown): unknown => {
    if (typeof m !== 'string') return m
    if (Object.hasOwn(INKLING_MODULES, m)) return INKLING_MODULES[m]
    // A longer path names the same module: the attention gate sits under o_proj (`self_attn.o_proj.gate_proj` -> `attn.gate_attn`).
    if (/(^|\.)o_proj\.gate_proj$/.test(m)) return m.replace(/(?:self_attn\.)?o_proj\.gate_proj$/, 'gate_attn')
    for (const [from, to] of Object.entries(INKLING_MODULES)) {
      if (m.endsWith(`.${from}`)) return m.slice(0, m.length - from.length) + to
    }
    return m
  }
  const mapped = (cfg.target_modules as unknown[]).map(mapOne)
  cfg.target_modules = [...new Set(mapped)]
  return JSON.stringify(cfg, null, 2) + '\n'
}

type Header = Record<string, unknown>
const MAX_HEADER = 256 * 1024 * 1024

/** The JSON header of a .safetensors file, and where its data starts. */
export async function readSafetensorsHeader(path: string): Promise<{ header: Header; dataStart: number }> {
  const fh = await fs.open(path, 'r')
  try {
    const lenBuf = Buffer.alloc(8)
    const first = await fh.read(lenBuf, 0, 8, 0)
    if (first.bytesRead < 8) throw new Error('adapter_model.safetensors is too short to be a safetensors file.')
    const len = Number(lenBuf.readBigUInt64LE(0))
    if (!Number.isSafeInteger(len) || len <= 0 || len > MAX_HEADER) throw new Error('adapter_model.safetensors has an invalid header.')
    const buf = Buffer.alloc(len)
    for (let off = 0; off < len; ) {
      const got = await fh.read(buf, off, len - off, 8 + off)
      if (got.bytesRead === 0) throw new Error('adapter_model.safetensors is cut off in its header.')
      off += got.bytesRead
    }
    let header: unknown
    try {
      header = JSON.parse(buf.toString('utf8'))
    } catch {
      throw new Error('adapter_model.safetensors has an unreadable header.')
    }
    if (!header || typeof header !== 'object' || Array.isArray(header)) throw new Error('adapter_model.safetensors has an invalid header.')
    return { header: header as Header, dataStart: 8 + len }
  } finally {
    await fh.close()
  }
}

/** The header bytes (length prefix included) with the tensors renamed by `plan`, padded with spaces to a multiple of 8. */
export function buildRenamedHeader(header: Header, plan: Map<string, string>): Buffer {
  const out: Header = {}
  if ('__metadata__' in header) out.__metadata__ = header.__metadata__
  for (const [k, v] of Object.entries(header)) if (k !== '__metadata__') out[plan.get(k) ?? k] = v
  let json = JSON.stringify(out)
  json += ' '.repeat((8 - (Buffer.byteLength(json) % 8)) % 8)
  const body = Buffer.from(json, 'utf8')
  const prefix = Buffer.alloc(8)
  prefix.writeBigUInt64LE(BigInt(body.length), 0)
  return Buffer.concat([prefix, body])
}

const CHUNK = 8 * 1024 * 1024

/**
 * Looks at a .safetensors file and, when it holds Transformers-named Inkling 2 tensors, writes a renamed copy to `dest`
 * (header rewritten, data bytes streamed unchanged). Returns the number of tensors renamed; 0 = nothing written.
 * Throws a sentence for a name the table cannot map.
 */
export async function renameInklingSafetensors(src: string, dest: string, isCancelled: () => boolean = () => false): Promise<number> {
  const { header, dataStart } = await readSafetensorsHeader(src)
  const names = Object.keys(header).filter((k) => k !== '__metadata__')
  const plan = planInklingRename(names)
  if (plan.size === 0) return 0
  let renamed = 0
  for (const [from, to] of plan) if (from !== to) renamed++
  const head = buildRenamedHeader(header, plan)
  const inFh = await fs.open(src, 'r')
  try {
    const outFh = await fs.open(dest, 'w')
    try {
      for (let off = 0; off < head.length; ) off += (await outFh.write(head, off, head.length - off)).bytesWritten
      const buf = Buffer.alloc(CHUNK)
      let pos = dataStart
      for (;;) {
        if (isCancelled()) throw new Error('The conversion was cancelled.')
        const { bytesRead } = await inFh.read(buf, 0, CHUNK, pos)
        if (bytesRead === 0) break
        let off = 0
        while (off < bytesRead) off += (await outFh.write(buf, off, bytesRead - off)).bytesWritten
        pos += bytesRead
      }
    } finally {
      await outFh.close()
    }
  } finally {
    await inFh.close()
  }
  return renamed
}

// --- the base config from Hugging Face ---

const CONFIG_MAX_BYTES = 1024 * 1024
const CONFIG_TIMEOUT_MS = 30_000
const MAX_HOPS = 4
type FetchFn = typeof fetch

/** `owner/name` of a Hugging Face repository, or null (a local path, a URL, anything else). */
export function hfRepoId(id: string): string | null {
  const t = id.trim()
  return /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(t) ? t : null
}

const isHfHost = (u: URL): boolean => u.protocol === 'https:' && u.hostname === 'huggingface.co' && u.port === ''

/** One GET, redirects followed by hand: the token goes to huggingface.co only, never to the host it redirects to. */
async function get(fetchFn: FetchFn, url: string, token: string | null, signal: AbortSignal): Promise<Response> {
  let at = url
  for (let hop = 0; ; hop++) {
    const here = new URL(at)
    const headers: Record<string, string> = { 'User-Agent': 'rulz-llm-suite' }
    if (token && isHfHost(here)) headers.Authorization = hfBearer(token)
    const res = await fetchFn(at, { method: 'GET', redirect: 'manual', headers, signal })
    const loc = res.status >= 300 && res.status < 400 ? res.headers.get('location') : null
    if (!loc) return res
    await res.body?.cancel().catch(() => undefined)
    const next = URL.canParse(loc, at) ? new URL(loc, at) : null
    if (!next || next.protocol !== 'https:' || hop >= MAX_HOPS) throw new Error('Hugging Face sent an address that cannot be followed.')
    at = next.href
  }
}

/** The text of config.json of a Hugging Face repository (at most 1 MB, 30 s). Throws a sentence when it cannot be had. */
export async function fetchHfConfig(repo: string, fetchFn: FetchFn, token: string | null): Promise<string> {
  const signal = AbortSignal.timeout(CONFIG_TIMEOUT_MS)
  const url = `https://huggingface.co/${repo}/resolve/main/config.json`
  // Asked without the token first; it is sent only when Hugging Face refuses (a gated or private repository).
  let res = await get(fetchFn, url, null, signal)
  if (token && (res.status === 401 || res.status === 403 || res.status === 404)) {
    await res.body?.cancel().catch(() => undefined)
    res = await get(fetchFn, url, token, signal)
  }
  if (res.status !== 200) {
    await res.body?.cancel().catch(() => undefined)
    throw new Error(`Hugging Face answered ${res.status} for config.json.`)
  }
  const declared = Number(res.headers.get('content-length') ?? '')
  if (Number.isFinite(declared) && declared > CONFIG_MAX_BYTES) {
    await res.body?.cancel().catch(() => undefined)
    throw new Error('config.json is larger than 1 MB.')
  }
  const reader = res.body?.getReader()
  if (!reader) {
    const text = await res.text()
    if (Buffer.byteLength(text) > CONFIG_MAX_BYTES) throw new Error('config.json is larger than 1 MB.')
    return text
  }
  const parts: Buffer[] = []
  let total = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    total += value.length
    if (total > CONFIG_MAX_BYTES) {
      await reader.cancel().catch(() => undefined)
      throw new Error('config.json is larger than 1 MB.')
    }
    parts.push(Buffer.from(value))
  }
  return Buffer.concat(parts).toString('utf8')
}
