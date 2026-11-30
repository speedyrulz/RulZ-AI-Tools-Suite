// The architecture of a Hugging Face remote model, read from the start of its GGUF (src/main/remote/hfArch.ts), kept on its
// definition, and used to offer LoRA adapters (src/shared/adapters.ts).
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { adapterBaseMatch, adapterChoices } from '@shared/adapters'
import type { AdapterEntry, GgufInfo, ModelEntry } from '@shared/types'
import { readGgufArchitecture } from '../src/main/models/gguf'
import { ARCH_READ_STEPS, readHfArchitecture } from '../src/main/remote/hfArch'
import { archSourceKey, cleanArch, RemoteModelStore, toModelEntry } from '../src/main/remote/models'

const MiB = 1024 * 1024

// ---------- A GGUF start ----------

const u32 = (n: number): Buffer => {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(n)
  return b
}
const u64 = (n: number): Buffer => {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(n))
  return b
}
const str = (s: string): Buffer => {
  const b = Buffer.from(s, 'utf8')
  return Buffer.concat([u64(b.length), b])
}
type Kv = [string, Buffer]
const kvStr = (k: string, v: string): Kv => [k, Buffer.concat([u32(8), str(v)])]
/** A uint8 array of `n` zeros: the reader skips it, so it pushes what follows `n` bytes further. */
const kvBlob = (k: string, n: number): Kv => [k, Buffer.concat([u32(9), u32(0), u64(n), Buffer.alloc(n)])]

function gguf(kvs: Kv[], tail = 0): Buffer {
  const parts: Buffer[] = [u32(0x46554747), u32(3), u64(0), u64(kvs.length)]
  for (const [k, v] of kvs) parts.push(str(k), v)
  parts.push(Buffer.alloc(tail))
  return Buffer.concat(parts)
}
const small = gguf([kvStr('general.architecture', 'qwen3'), kvStr('general.name', 'Qwen3 8B'), kvStr('general.quantized_by', 'x')])

// ---------- A Hugging Face that answers ranges ----------

interface Call {
  url: string
  range: string
  auth: string | undefined
}

interface Opts {
  /** Status for requests that carry no token. */
  noToken?: number
  /** Ignore Range and answer 200 with the whole file. */
  ignoreRange?: boolean
  /** Answer the hf address with a redirect to this address. */
  redirect?: string
}

function server(file: Buffer, opts: Opts = {}): { fetch: typeof fetch; calls: Call[]; sent: { bytes: number } } {
  const calls: Call[] = []
  const sent = { bytes: 0 }
  const fn = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = String(input)
    const h = (init?.headers ?? {}) as Record<string, string>
    calls.push({ url, range: h.Range, auth: h.Authorization })
    const onHf = new URL(url).hostname === 'huggingface.co'
    if (onHf && !h.Authorization && opts.noToken) return new Response('no', { status: opts.noToken })
    if (onHf && opts.redirect) return new Response(null, { status: 302, headers: { location: opts.redirect } })
    if (opts.ignoreRange) {
      // The body is handed out in 64 KiB pieces as it is read, so a reader that stops early is seen.
      let at = 0
      const body = new ReadableStream<Uint8Array>({
        pull(c) {
          if (at >= file.length) return c.close()
          const piece = file.subarray(at, Math.min(file.length, at + 65536))
          at += piece.length
          sent.bytes += piece.length
          c.enqueue(new Uint8Array(piece))
        }
      })
      return new Response(body, { status: 200 })
    }
    const m = /^bytes=(\d+)-(\d+)$/.exec(h.Range ?? '')
    if (!m) return new Response(new Uint8Array(file), { status: 200 })
    const from = Number(m[1])
    if (from >= file.length) return new Response('', { status: 416 })
    const piece = file.subarray(from, Math.min(file.length, Number(m[2]) + 1))
    sent.bytes += piece.length
    return new Response(new Uint8Array(piece), { status: 206 })
  }
  return { fetch: fn as typeof fetch, calls, sent }
}

const URL_ = 'https://huggingface.co/unsloth/Qwen3-GGUF/resolve/main/Qwen3-Q4_K_M.gguf'

describe('readGgufArchitecture', () => {
  it('reads the architecture and the name from the first bytes', () => {
    expect(readGgufArchitecture(small)).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
  })

  it('returns the architecture alone when the bytes end before the name', () => {
    const b = gguf([kvStr('general.architecture', 'llama'), kvBlob('big', 100)])
    expect(readGgufArchitecture(b.subarray(0, 100))).toEqual({ architecture: 'llama' })
  })

  it('returns null when the bytes end before the architecture, and throws for what is not a GGUF', () => {
    expect(readGgufArchitecture(gguf([kvBlob('big', 5000), kvStr('general.architecture', 'llama')]).subarray(0, 300))).toBeNull()
    expect(readGgufArchitecture(Buffer.alloc(2))).toBeNull()
    expect(() => readGgufArchitecture(Buffer.from('<html>not a model file at all</html>'))).toThrow(/Not a GGUF/)
  })

  it('does not read on for a name that is far from the architecture', () => {
    const many: Kv[] = [kvStr('general.architecture', 'llama')]
    for (let i = 0; i < 10; i++) many.push(kvStr(`k${i}`, 'v'))
    many.push(kvStr('general.name', 'late'))
    expect(readGgufArchitecture(gguf(many))).toEqual({ architecture: 'llama' })
  })
})

describe('readHfArchitecture', () => {
  it('finds it in the first chunk with one ranged request and no token', async () => {
    const s = server(small)
    expect(await readHfArchitecture(URL_, { fetch: s.fetch })).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
    expect(s.calls).toEqual([{ url: URL_, range: `bytes=0-${MiB - 1}`, auth: undefined }])
  })

  it('asks for the next range only when the first does not reach it', async () => {
    const s = server(gguf([kvBlob('tokenizer', 2 * MiB), kvStr('general.architecture', 'glm4'), kvStr('general.name', 'GLM')], 4096))
    expect(await readHfArchitecture(URL_, { fetch: s.fetch })).toEqual({ architecture: 'glm4', name: 'GLM' })
    expect(s.calls.map((c) => c.range)).toEqual([`bytes=0-${MiB - 1}`, `bytes=${MiB}-${4 * MiB - 1}`])
  })

  it('gives up at the cap without reading more than 32 MiB', async () => {
    const s = server(gguf([kvBlob('tokenizer', 40 * MiB), kvStr('general.architecture', 'llama')]))
    await expect(readHfArchitecture(URL_, { fetch: s.fetch })).rejects.toThrow(/not found in the first 32 MB/)
    expect(s.calls).toHaveLength(ARCH_READ_STEPS.length)
    expect(s.calls[s.calls.length - 1].range).toBe(`bytes=${16 * MiB}-${32 * MiB - 1}`)
    expect(s.sent.bytes).toBeLessThanOrEqual(32 * MiB)
  })

  it('stops when the file ends before the architecture', async () => {
    const s = server(Buffer.concat([u32(0x46554747), u32(3), u64(0), u64(5)]))
    await expect(readHfArchitecture(URL_, { fetch: s.fetch })).rejects.toThrow(/not found/)
    expect(s.calls).toHaveLength(1)
  })

  it('says so when Hugging Face refuses (401, 403) and no token is set, and when the file is missing', async () => {
    for (const status of [401, 403]) {
      const s = server(small, { noToken: status })
      await expect(readHfArchitecture(URL_, { fetch: s.fetch })).rejects.toThrow(/refused access/)
      expect(s.calls).toHaveLength(1)
    }
    await expect(readHfArchitecture(URL_, { fetch: server(small, { noToken: 404 }).fetch })).rejects.toThrow(/no such file/)
  })

  it('retries with the token after a refusal, and sends it to huggingface.co only', async () => {
    const s = server(small, { noToken: 401 })
    expect(await readHfArchitecture(URL_, { fetch: s.fetch, token: 'hf_secret' })).toMatchObject({ architecture: 'qwen3' })
    expect(s.calls.map((c) => c.auth)).toEqual([undefined, 'Bearer hf_secret'])

    // The address Hugging Face redirects to belongs to the storage host: no token there.
    const r = server(small, { noToken: 401, redirect: 'https://cdn-lfs.example.net/blob/abc' })
    expect(await readHfArchitecture(URL_, { fetch: r.fetch, token: 'hf_secret' })).toMatchObject({ architecture: 'qwen3' })
    const cdn = r.calls.filter((c) => c.url.startsWith('https://cdn-lfs.example.net/'))
    expect(cdn).toHaveLength(1)
    expect(cdn[0].auth).toBeUndefined()
    expect(r.calls.filter((c) => c.url.startsWith('https://huggingface.co/') && c.auth).length).toBe(1)
  })

  it('does not follow a redirect to plain http', async () => {
    const s = server(small, { redirect: 'http://cdn.example.net/blob' })
    await expect(readHfArchitecture(URL_, { fetch: s.fetch, token: 'hf_secret' })).rejects.toThrow(/cannot be followed/)
    expect(s.calls).toHaveLength(1)
  })

  it('copes with a server that ignores Range: reads from the one body and stops early', async () => {
    const s = server(gguf([kvStr('general.architecture', 'qwen3')], 20 * MiB), { ignoreRange: true })
    expect(await readHfArchitecture(URL_, { fetch: s.fetch })).toEqual({ architecture: 'qwen3' })
    expect(s.calls).toHaveLength(1)
    expect(s.sent.bytes).toBeLessThan(2 * MiB)
  })

  it('reads on in the same body when a server that ignores Range needs more than the first step', async () => {
    const s = server(gguf([kvBlob('tokenizer', 2 * MiB), kvStr('general.architecture', 'glm4')], 20 * MiB), { ignoreRange: true })
    expect(await readHfArchitecture(URL_, { fetch: s.fetch })).toEqual({ architecture: 'glm4' })
    expect(s.calls).toHaveLength(1)
    expect(s.sent.bytes).toBeLessThan(6 * MiB)
  })

  it('rejects what is not a GGUF', async () => {
    const s = server(Buffer.from('<!doctype html>'.padEnd(2000, ' ')))
    await expect(readHfArchitecture(URL_, { fetch: s.fetch })).rejects.toThrow(/Not a GGUF/)
  })

  it('reports another HTTP status and a network failure', async () => {
    await expect(readHfArchitecture(URL_, { fetch: (async () => new Response('x', { status: 503 })) as unknown as typeof fetch })).rejects.toThrow(/HTTP 503/)
    await expect(readHfArchitecture(URL_, { fetch: (async () => Promise.reject(new Error('getaddrinfo ENOTFOUND'))) as unknown as typeof fetch })).rejects.toThrow(/ENOTFOUND/)
  })

  it('refuses a part that does not start where the bytes held end', async () => {
    const file = gguf([kvBlob('big', 2 * MiB), kvStr('general.architecture', 'llama')])
    // Every answer is the start of the file, whatever range was asked for.
    const fn = (async (_u: string, init?: RequestInit) => {
      const h = (init?.headers ?? {}) as Record<string, string>
      const m = /^bytes=(\d+)-(\d+)$/.exec(h.Range ?? '')
      const len = Number(m?.[2]) - Number(m?.[1]) + 1
      return new Response(new Uint8Array(file.subarray(0, len)), { status: 206, headers: { 'content-range': `bytes 0-${len - 1}/${file.length}` } })
    }) as unknown as typeof fetch
    await expect(readHfArchitecture(URL_, { fetch: fn })).rejects.toThrow(/different part/)
  })
})

// ---------- The definition ----------

const tmp = (): string => join(mkdtempSync(join(tmpdir(), 'rulz-arch-')), 'remote-models.json')
const hfSource = (over: Record<string, unknown> = {}): { kind: 'hf'; repo: string; bucket: boolean; revision: string; file: string; mmproj: string } => ({
  kind: 'hf',
  repo: 'unsloth/Qwen3-GGUF',
  bucket: false,
  revision: 'main',
  file: 'Qwen3-Q4_K_M.gguf',
  mmproj: '',
  ...over
})

describe('RemoteModelStore and the architecture', () => {
  it('loads a file written before the field existed, and a stored one', async () => {
    const path = tmp()
    writeFileSync(
      path,
      JSON.stringify({
        version: 1,
        models: [
          { id: 'vast/old', name: 'Old', source: hfSource(), createdAt: 5 },
          { id: 'vast/new', name: 'New', source: hfSource({ file: 'b.gguf' }), createdAt: 6, arch: { architecture: ' qwen3 ', name: 'Qwen3 8B', extra: 1 } },
          { id: 'vast/bad', name: 'Bad', source: hfSource({ file: 'c.gguf' }), createdAt: 7, arch: { architecture: 'a b/../c' } }
        ]
      })
    )
    const store = new RemoteModelStore(path)
    await store.load()
    expect(store.get('vast/old')).toEqual({ id: 'vast/old', name: 'Old', source: hfSource(), createdAt: 5 })
    expect(store.get('vast/new')?.arch).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
    expect(store.get('vast/bad')?.arch).toBeUndefined()
  })

  it('stores the architecture with setArch, writes it to the file, and refuses it for a changed source', async () => {
    const path = tmp()
    const store = new RemoteModelStore(path)
    const def = await store.save({ name: 'Q', source: hfSource() })
    expect(def.arch).toBeUndefined()
    const key = archSourceKey(def.source)
    expect(await store.setArch(def.id, key, { architecture: 'qwen3', name: 'Qwen3 8B' })).toBe(true)
    expect(JSON.parse(readFileSync(path, 'utf8')).models[0].arch).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
    // Another store over the same file sees it.
    const again = new RemoteModelStore(path)
    await again.load()
    expect(again.get(def.id)?.arch).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
    // A read that finished after the file was changed is dropped.
    await store.save({ id: def.id, name: 'Q', source: hfSource({ file: 'other.gguf' }) })
    expect(await store.setArch(def.id, key, { architecture: 'llama' })).toBe(false)
    expect(store.get(def.id)?.arch).toBeUndefined()
    expect(await store.setArch('vast/none', key, { architecture: 'llama' })).toBe(false)
    expect(await store.setArch(def.id, archSourceKey(hfSource({ file: 'other.gguf' })), { architecture: '' })).toBe(false)
  })

  it('runs a save and a background setArch one after another, so neither writes over the other', async () => {
    const path = tmp()
    const store = new RemoteModelStore(path)
    const def = await store.save({ name: 'Q', source: hfSource() })
    const key = archSourceKey(def.source)
    // Started together: the source change goes first, so the stale read is dropped instead of restoring the old source.
    const [saved, set] = await Promise.all([store.save({ id: def.id, name: 'Q', source: hfSource({ file: 'other.gguf' }) }), store.setArch(def.id, key, { architecture: 'llama' })])
    expect(set).toBe(false)
    expect(store.get(def.id)?.source).toEqual(saved.source)
    expect(JSON.parse(readFileSync(path, 'utf8')).models[0].source.file).toBe('other.gguf')
    // Two reads at once both land.
    const b = await store.save({ name: 'R', source: hfSource({ file: 'r.gguf' }) })
    await Promise.all([store.setArch(saved.id, archSourceKey(saved.source), { architecture: 'qwen3' }), store.setArch(b.id, archSourceKey(b.source), { architecture: 'gemma3' })])
    const file = JSON.parse(readFileSync(path, 'utf8')).models
    expect(file.map((m: { arch?: { architecture: string } }) => m.arch?.architecture)).toEqual(['qwen3', 'gemma3'])
  })

  it('keeps the architecture on a save of the same file and drops it when the repo, file, revision or bucket changes', async () => {
    const store = new RemoteModelStore(tmp())
    const def = await store.save({ name: 'Q', source: hfSource() })
    await store.setArch(def.id, archSourceKey(def.source), { architecture: 'qwen3' })
    // A rename and a changed projector do not change the main file.
    expect((await store.save({ id: def.id, name: 'Renamed', source: hfSource({ mmproj: 'mm.gguf' }) })).arch).toEqual({ architecture: 'qwen3' })
    for (const over of [{ repo: 'other/Repo' }, { file: 'x.gguf' }, { revision: 'v2' }, { bucket: true }]) {
      await store.setArch(def.id, archSourceKey(store.get(def.id)!.source), { architecture: 'qwen3' })
      expect((await store.save({ id: def.id, name: 'Q', source: hfSource(over) })).arch, JSON.stringify(over)).toBeUndefined()
      await store.save({ id: def.id, name: 'Q', source: hfSource() })
    }
  })

  it('never takes the architecture from the caller, and has none for a library source', async () => {
    const store = new RemoteModelStore(tmp())
    const forged = await store.save({ name: 'F', source: hfSource(), arch: { architecture: 'forged' } })
    expect(forged.arch).toBeUndefined()
    const local = await store.save({ name: 'L', source: { kind: 'local', modelId: 'x/y.gguf' }, arch: { architecture: 'llama' } })
    expect(local.arch).toBeUndefined()
  })

  it('cleans an architecture', () => {
    expect(cleanArch({ architecture: 'qwen3moe' })).toEqual({ architecture: 'qwen3moe' })
    expect(cleanArch({ architecture: 'llama', name: '  ' })).toEqual({ architecture: 'llama' })
    expect(cleanArch({ architecture: 'x'.repeat(65) })).toBeUndefined()
    expect(cleanArch(null)).toBeUndefined()
    expect(cleanArch({ architecture: 5 })).toBeUndefined()
  })
})

// ---------- Adapter choices ----------

const adapter = (id: string, architecture: string, baseModelName?: string): AdapterEntry => ({
  id,
  name: id,
  path: `C:\\LLM\\${id}`,
  sizeBytes: 1,
  architecture,
  info: { architecture, type: 'adapter', baseModelName, hasChatTemplate: false } as GgufInfo,
  modifiedAt: 0
})
const adapters = [adapter('q.gguf', 'qwen3', 'Qwen3 8B'), adapter('l.gguf', 'llama', 'Llama 3 8B')]

describe('adapters for a remote Hugging Face model', () => {
  const def = { id: 'vast/q', name: 'Q on a rental', source: hfSource(), createdAt: 1 }

  it('toModelEntry exposes the architecture and leaves info null', () => {
    const none = toModelEntry(def, () => undefined)
    expect(none.remoteArch).toBeUndefined()
    const known = toModelEntry({ ...def, arch: { architecture: 'qwen3', name: 'Qwen3 8B' } }, () => undefined)
    expect(known.remoteArch).toEqual({ architecture: 'qwen3', name: 'Qwen3 8B' })
    expect(known.info).toBeNull()
    expect(known.sizeBytes).toBe(0)
  })

  it('adapterChoices falls back to it when info is null, and offers nothing when it is not known', () => {
    expect(adapterChoices(toModelEntry(def, () => undefined), adapters)).toEqual([])
    const known = toModelEntry({ ...def, arch: { architecture: 'qwen3' } }, () => undefined)
    expect(adapterChoices(known, adapters).map((a) => a.id)).toEqual(['q.gguf'])
  })

  it('prefers info when there is one, and treats an unknown architecture as none', () => {
    const base = toModelEntry({ ...def, arch: { architecture: 'qwen3' } }, () => undefined)
    const withInfo: ModelEntry = { ...base, info: { architecture: 'llama' } as GgufInfo }
    expect(adapterChoices(withInfo, adapters).map((a) => a.id)).toEqual(['l.gguf'])
    expect(adapterChoices({ ...base, remoteArch: { architecture: 'unknown' } }, adapters)).toEqual([])
  })

  it('adapterBaseMatch uses the name read from the file when info is null', () => {
    const m = toModelEntry({ ...def, name: 'My rental', arch: { architecture: 'qwen3', name: 'Qwen3 8B Instruct' } }, () => undefined)
    expect(adapterBaseMatch(adapters[0], m)).toBe('match')
    expect(adapterBaseMatch(adapters[1], m)).toBe('mismatch')
    // Without the name only the model's own name is compared.
    const noName = toModelEntry({ ...def, name: 'My rental', arch: { architecture: 'qwen3' } }, () => undefined)
    expect(adapterBaseMatch(adapters[0], noName)).toBe('mismatch')
    expect(adapterBaseMatch({ ...adapters[0], info: null }, noName)).toBe('unknown')
  })
})
