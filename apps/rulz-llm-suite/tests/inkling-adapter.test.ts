import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { AdapterConvertRequest } from '@shared/types'
import { AdapterConverter, isLocalDrivePath } from '../src/main/models/convert'
import {
  buildRenamedHeader,
  fetchHfConfig,
  hfRepoId,
  mapInklingName,
  planInklingRename,
  renameInklingSafetensors,
  rewriteTargetModules
} from '../src/main/models/inklingAdapter'

const made: string[] = []
const tmp = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'inkling-test-'))
  made.push(d)
  return d
}
afterEach(() => {
  for (const d of made.splice(0)) rmSync(d, { recursive: true, force: true })
})

const P = 'base_model.model.model.language_model.layers.0'
const ATTN_IN = `${P}.self_attn.k_proj.linear.lora_A.weight`
const ATTN_OUT = `${P}.attn.wk_dv.lora_A.weight`

/** A safetensors file: tensors are named raw byte runs. */
function writeSafetensors(path: string, tensors: Record<string, Buffer>, metadata?: Record<string, string>): void {
  const header: Record<string, unknown> = {}
  if (metadata) header.__metadata__ = metadata
  let at = 0
  for (const [name, data] of Object.entries(tensors)) {
    header[name] = { dtype: 'U8', shape: [data.length], data_offsets: [at, at + data.length] }
    at += data.length
  }
  let json = JSON.stringify(header)
  json += ' '.repeat((8 - (json.length % 8)) % 8)
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(json.length))
  writeFileSync(path, Buffer.concat([len, Buffer.from(json), ...Object.values(tensors)]))
}

function readSafetensors(path: string): { header: Record<string, { data_offsets: [number, number] }>; headerLen: number; data: Buffer } {
  const buf = readFileSync(path)
  const headerLen = Number(buf.readBigUInt64LE(0))
  return { header: JSON.parse(buf.subarray(8, 8 + headerLen).toString('utf8')), headerLen, data: buf.subarray(8 + headerLen) }
}

describe('Inkling 2 tensor names', () => {
  it('maps every table entry once and keeps the prefix', () => {
    expect(mapInklingName(`${P}.self_attn.q_proj.linear.lora_B.weight`)).toEqual({ name: `${P}.attn.wq_du.lora_B.weight`, hits: 1 })
    expect(mapInklingName(`${P}.self_attn.v_proj.linear.lora_A.weight`).name).toBe(`${P}.attn.wv_dv.lora_A.weight`)
    expect(mapInklingName(`${P}.self_attn.o_proj.linear.lora_A.weight`).name).toBe(`${P}.attn.wo_ud.lora_A.weight`)
    expect(mapInklingName(`${P}.self_attn.o_proj.gate_proj.lora_A.weight`).name).toBe(`${P}.attn.gate_attn.lora_A.weight`)
    expect(mapInklingName(ATTN_IN)).toEqual({ name: ATTN_OUT, hits: 1 })
  })

  it('passes names in checkpoint form through, and gives no rename when nothing matches', () => {
    expect(mapInklingName(ATTN_OUT)).toEqual({ name: ATTN_OUT, hits: 0 })
    expect(planInklingRename([ATTN_OUT]).size).toBe(0)
    // an adapter that only touches the experts has nothing to rename: it goes through unchanged
    expect(planInklingRename([`${P}.mlp.experts.0.lora_A.weight`]).size).toBe(0)
  })

  it('renames the attention tensors and leaves checkpoint-form ones', () => {
    const plan = planInklingRename([ATTN_IN, ATTN_OUT.replace('wk_dv', 'wq_du')])
    expect(plan.get(ATTN_IN)).toBe(ATTN_OUT)
    expect(plan.get(ATTN_OUT.replace('wk_dv', 'wq_du'))).toBe(ATTN_OUT.replace('wk_dv', 'wq_du'))
  })

  it('refuses a Transformers name it cannot map and names the tensor', () => {
    const bad = `${P}.self_attn.q_norm.weight`
    expect(() => planInklingRename([ATTN_IN, `${P}.self_attn.q_proj.lora_A.weight`])).toThrow(/self_attn\.q_proj\.lora_A\.weight/)
    expect(() => planInklingRename([ATTN_IN, `${P}.mlp.experts.gate_up_proj.lora_A.weight`])).toThrow(/mlp\.experts\.gate_up_proj/)
    expect(() => planInklingRename([ATTN_IN, `${P}.mlp.gate_proj.lora_A.weight`])).toThrow(/Only the attention weights/)
    expect(() => planInklingRename([ATTN_IN, bad])).not.toThrow()
  })

  it('refuses two tensors that would get one name', () => {
    expect(() => planInklingRename([ATTN_IN, ATTN_OUT])).toThrow(/Two tensors would get the name/)
  })
})

describe('target_modules rewrite', () => {
  it('maps the listed modules to the short names and keeps unknown ones', () => {
    const out = JSON.parse(
      rewriteTargetModules(
        JSON.stringify({ r: 8, target_modules: ['q_proj.linear', 'k_proj.linear', 'v_proj.linear', 'o_proj.linear', 'gate_proj', 'something_else'] })
      )
    )
    expect(out.target_modules).toEqual(['wq_du', 'wk_dv', 'wv_dv', 'wo_ud', 'gate_attn', 'something_else'])
    expect(out.r).toBe(8)
  })

  it('maps longer paths of the gate to gate_attn, and ignores Object.prototype names', () => {
    const out = JSON.parse(rewriteTargetModules(JSON.stringify({ target_modules: ['o_proj.gate_proj', 'self_attn.o_proj.gate_proj', 'self_attn.q_proj.linear', 'toString'] })))
    expect(out.target_modules).toEqual(['gate_attn', 'self_attn.wq_du', 'toString'])
  })

  it('leaves a regex string and unreadable text alone', () => {
    const regex = JSON.stringify({ target_modules: '.*q_proj.*' })
    expect(rewriteTargetModules(regex)).toBe(regex)
    expect(rewriteTargetModules('not json')).toBe('not json')
  })
})

describe('safetensors rename', () => {
  it('rewrites the header (8-aligned, metadata kept) and copies the data bytes unchanged', async () => {
    const dir = tmp()
    const a = Buffer.from([1, 2, 3, 4, 5])
    const b = Buffer.from(Array.from({ length: 20000 }, (_, i) => i % 251))
    writeSafetensors(join(dir, 'in.safetensors'), { [ATTN_IN]: a, [`${P}.attn.wq_du.lora_B.weight`]: b }, { format: 'pt' })
    const n = await renameInklingSafetensors(join(dir, 'in.safetensors'), join(dir, 'out.safetensors'))
    expect(n).toBe(1)
    const before = readSafetensors(join(dir, 'in.safetensors'))
    const after = readSafetensors(join(dir, 'out.safetensors'))
    expect(after.headerLen % 8).toBe(0)
    expect(Object.keys(after.header)).toEqual(['__metadata__', ATTN_OUT, `${P}.attn.wq_du.lora_B.weight`])
    expect((after.header as Record<string, unknown>).__metadata__).toEqual({ format: 'pt' })
    expect(after.header[ATTN_OUT].data_offsets).toEqual(before.header[ATTN_IN].data_offsets)
    expect(Buffer.compare(after.data, before.data)).toBe(0)
  })

  it('refuses a header that is not a JSON object', async () => {
    const dir = tmp()
    const body = Buffer.from('null    ')
    const len = Buffer.alloc(8)
    len.writeBigUInt64LE(BigInt(body.length))
    writeFileSync(join(dir, 'null.safetensors'), Buffer.concat([len, body]))
    await expect(renameInklingSafetensors(join(dir, 'null.safetensors'), join(dir, 'o.safetensors'))).rejects.toThrow(/invalid header/)
  })

  it('writes nothing when no name needs the rename, and throws for an unmappable one', async () => {
    const dir = tmp()
    writeSafetensors(join(dir, 'plain.safetensors'), { [ATTN_OUT]: Buffer.from([1]) })
    expect(await renameInklingSafetensors(join(dir, 'plain.safetensors'), join(dir, 'o.safetensors'))).toBe(0)
    expect(existsSync(join(dir, 'o.safetensors'))).toBe(false)
    writeSafetensors(join(dir, 'bad.safetensors'), { [ATTN_IN]: Buffer.from([1]), [`${P}.mlp.experts.0.lora_A.weight`]: Buffer.from([2]) })
    await expect(renameInklingSafetensors(join(dir, 'bad.safetensors'), join(dir, 'o2.safetensors'))).rejects.toThrow(/mlp\.experts\.0/)
    expect(existsSync(join(dir, 'o2.safetensors'))).toBe(false)
  })

  it('pads the header with spaces to a multiple of 8', () => {
    for (const name of ['a', 'ab', 'abc', 'abcdefg']) {
      const head = buildRenamedHeader({ [name]: { dtype: 'U8', shape: [1], data_offsets: [0, 1] } }, new Map())
      expect((head.length - 8) % 8).toBe(0)
      expect(Number(head.readBigUInt64LE(0))).toBe(head.length - 8)
    }
  })
})

describe('base config fetch', () => {
  const res = (status: number, body = '', headers: Record<string, string> = {}): Response => new Response(status === 204 ? null : body, { status, headers })

  it('only takes an owner/name id', () => {
    expect(hfRepoId('org/model-1.5')).toBe('org/model-1.5')
    expect(hfRepoId('C:\\models\\x')).toBeNull()
    expect(hfRepoId('/home/x/y')).toBeNull()
    expect(hfRepoId('model')).toBeNull()
    expect(hfRepoId('https://huggingface.co/a/b')).toBeNull()
  })

  it('asks without the token first and does not send it when the repository is public', async () => {
    const seen: (string | undefined)[] = []
    const f = (async (_url: string, init: RequestInit) => {
      seen.push((init.headers as Record<string, string>).Authorization)
      return res(200, '{"model_type":"inkling2_loop"}')
    }) as unknown as typeof fetch
    await fetchHfConfig('org/m', f, 'hf_secret')
    expect(seen).toEqual([undefined])
  })

  it('sends the token after a refusal, to huggingface.co only and not to the redirect host', async () => {
    const seen: { url: string; auth?: string }[] = []
    const f = (async (url: string, init: RequestInit) => {
      const auth = (init.headers as Record<string, string>).Authorization
      seen.push({ url, auth })
      if (url.startsWith('https://huggingface.co/')) return auth ? res(302, '', { location: 'https://cdn.example.com/blob' }) : res(401, 'gated')
      return res(200, '{"model_type":"inkling2_loop"}')
    }) as unknown as typeof fetch
    const text = await fetchHfConfig('org/m', f, 'hf_secret')
    expect(text).toContain('inkling2_loop')
    expect(seen[0]).toEqual({ url: 'https://huggingface.co/org/m/resolve/main/config.json', auth: undefined })
    expect(seen[1]).toEqual({ url: 'https://huggingface.co/org/m/resolve/main/config.json', auth: 'Bearer hf_secret' })
    expect(seen[2].url).toBe('https://cdn.example.com/blob')
    expect(seen[2].auth).toBeUndefined()
  })

  it('refuses a non-200 answer and more than 1 MB', async () => {
    await expect(fetchHfConfig('org/m', (async () => res(404)) as unknown as typeof fetch, null)).rejects.toThrow(/404/)
    await expect(fetchHfConfig('org/m', (async () => res(200, 'x'.repeat(1024 * 1024 + 1))) as unknown as typeof fetch, null)).rejects.toThrow(/1 MB/)
    await expect(fetchHfConfig('org/m', (async () => res(200, '{}', { 'content-length': String(5 * 1024 * 1024) })) as unknown as typeof fetch, null)).rejects.toThrow(/1 MB/)
    await expect(fetchHfConfig('org/m', (async () => res(302, '', { location: 'http://insecure.example.com/x' })) as unknown as typeof fetch, null)).rejects.toThrow(/cannot be followed/)
  })
})

class FakeProc extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  pid = undefined
}

describe('AdapterConverter with Inkling 2', () => {
  const setup = (opts: { fetchFn?: typeof fetch; token?: string | null; baseConfig?: string; adapterBase?: string; tensors?: Record<string, Buffer> } = {}) => {
    const dir = tmp()
    const modelsDir = join(dir, 'models')
    const peft = join(dir, 'peft')
    const temps = join(dir, 'temps')
    mkdirSync(modelsDir)
    mkdirSync(peft)
    mkdirSync(temps)
    writeFileSync(join(peft, 'adapter_config.json'), JSON.stringify({ base_model_name_or_path: opts.adapterBase ?? '', target_modules: ['k_proj.linear'] }))
    writeFileSync(join(peft, 'tokenizer_config.json'), '{}')
    writeSafetensors(join(peft, 'adapter_model.safetensors'), opts.tensors ?? { [ATTN_IN]: Buffer.from([9, 8, 7]) })
    const logs: string[] = []
    const calls: { args: string[]; seen: { base?: string; peft: string; baseFiles?: string[]; peftFiles: string[]; peftTensors: string[]; targets: string[] } }[] = []
    let behave: (proc: FakeProc, out: string) => void = (proc, out) => {
      writeFileSync(out, 'gguf')
      proc.emit('close', 0)
    }
    const conv = new AdapterConverter({
      resolveExe: async () => join(dir, 'llama-server.exe'),
      getModelsDir: () => modelsDir,
      findPython: async () => ({ command: 'python', args: [], version: '3.12.0' }),
      findScript: () => join(dir, 'convert_lora_to_gguf.py'),
      onLog: (l) => logs.push(l),
      onConverted: () => undefined,
      fetch: opts.fetchFn,
      hfToken: async () => opts.token ?? null,
      tempDir: () => temps,
      spawnProcess: (_c, args) => {
        // What the converter would see, captured while the temporary folders still exist.
        const peftArg = args[1]
        const bi = args.indexOf('--base')
        const base = bi >= 0 ? args[bi + 1] : undefined
        const tensors = existsSync(join(peftArg, 'adapter_model.safetensors')) ? Object.keys(readSafetensors(join(peftArg, 'adapter_model.safetensors')).header) : []
        calls.push({
          args,
          seen: {
            base,
            peft: peftArg,
            baseFiles: base ? readdirSync(base) : undefined,
            peftFiles: readdirSync(peftArg).sort(),
            peftTensors: tensors,
            targets: JSON.parse(readFileSync(join(peftArg, 'adapter_config.json'), 'utf8')).target_modules
          }
        })
        const proc = new FakeProc()
        const out = args[args.indexOf('--outfile') + 1]
        setTimeout(() => behave(proc, out), 5)
        return proc as unknown as ChildProcess
      }
    })
    if (opts.baseConfig !== undefined) {
      mkdirSync(join(dir, 'base'))
      writeFileSync(join(dir, 'base', 'config.json'), opts.baseConfig)
    }
    return { dir, peft, temps, logs, calls, conv, modelsDir, behave: (f: typeof behave) => (behave = f) }
  }
  const request = (peft: string, over: Partial<AdapterConvertRequest> = {}): AdapterConvertRequest => ({ peftDir: peft, baseDir: '', baseModelId: 'org/m', outType: 'f16', outName: 'style', ...over })
  const okFetch = (config: string, urls: string[] = [], auths: (string | undefined)[] = []): typeof fetch =>
    (async (url: string, init: RequestInit) => {
      urls.push(url)
      auths.push((init.headers as Record<string, string>).Authorization)
      return new Response(config, { status: 200 })
    }) as unknown as typeof fetch

  it('Inkling 2 base: fetches config.json into a temp folder, renames a copy and cleans up', async () => {
    const urls: string[] = []
    const auths: (string | undefined)[] = []
    const s = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}', urls, auths), token: 'hf_tok' })
    const r = await s.conv.convert(request(s.peft))
    expect(r.ok).toBe(true)
    expect(urls).toEqual(['https://huggingface.co/org/m/resolve/main/config.json'])
    // A public repository answers the first, token-less request: the token is never sent.
    expect(auths).toEqual([undefined])
    const c = s.calls[0]
    expect(c.args).toContain('--base')
    expect(c.args).not.toContain('--base-model-id')
    expect(c.seen.baseFiles).toEqual(['config.json'])
    expect(c.seen.peft).not.toBe(s.peft)
    expect(c.seen.peftTensors).toEqual([ATTN_OUT])
    expect(c.seen.targets).toEqual(['wk_dv'])
    expect(c.seen.peftFiles).toEqual(['adapter_config.json', 'adapter_model.safetensors', 'tokenizer_config.json'])
    expect(s.logs.some((l) => /renamed 1 tensors to llama\.cpp's names/.test(l))).toBe(true)
    // the user's folder is untouched, and every temporary folder is gone
    expect(Object.keys(readSafetensors(join(s.peft, 'adapter_model.safetensors')).header)).toEqual([ATTN_IN])
    expect(readdirSync(s.temps)).toEqual([])
  })

  it('takes the id from adapter_config.json when none is given, and skips a local path', async () => {
    const urls: string[] = []
    const s = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}', urls), adapterBase: 'owner/inkling' })
    await s.conv.convert(request(s.peft, { baseModelId: '' }))
    expect(urls).toEqual(['https://huggingface.co/owner/inkling/resolve/main/config.json'])
    const local = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}', urls), adapterBase: 'C:\\models\\inkling' })
    await local.conv.convert(request(local.peft, { baseModelId: '' }))
    expect(urls).toHaveLength(1)
  })

  it('never opens a UNC or device path named by the adapter', async () => {
    expect(isLocalDrivePath('C:\\models\\inkling', 'win32')).toBe(true)
    expect(isLocalDrivePath('\\\\attacker\\share\\x', 'win32')).toBe(false)
    expect(isLocalDrivePath('//attacker/share', 'win32')).toBe(false)
    expect(isLocalDrivePath('\\\\?\\C:\\x', 'win32')).toBe(false)
    expect(isLocalDrivePath('\\\\.\\pipe\\x', 'win32')).toBe(false)
    expect(isLocalDrivePath('\\models', 'win32')).toBe(false)
    expect(isLocalDrivePath('/home/x', 'linux')).toBe(true)
    expect(isLocalDrivePath('//host/x', 'linux')).toBe(false)
    const urls: string[] = []
    const s = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}', urls) })
    // The script would read base_model_name_or_path itself, so the conversion stops before Python starts.
    for (const path of ['\\\\attacker\\share\\inkling', '//attacker/share', '\\\\?\\UNC\\attacker\\share']) {
      writeFileSync(join(s.peft, 'adapter_config.json'), JSON.stringify({ base_model_name_or_path: path, target_modules: [] }))
      const r = await s.conv.convert(request(s.peft, { baseModelId: '' }))
      expect(r.ok).toBe(false)
      expect(!r.ok && r.error).toMatch(/neither a Hugging Face model id nor a folder on a local drive/)
    }
    expect(urls).toEqual([])
    expect(s.calls).toHaveLength(0)
    // Fail closed: a missing field, a file only Python would read (NaN), a padded id or a relative path never reach Python.
    for (const raw of ['{"target_modules":[]}', '{"base_model_name_or_path":"\\\\\\\\h\\\\s","r":NaN}', '{"base_model_name_or_path":" org/m"}', '{"base_model_name_or_path":"models/../x"}', '{"base_model_name_or_path":42}']) {
      writeFileSync(join(s.peft, 'adapter_config.json'), raw)
      const r = await s.conv.convert(request(s.peft, { baseModelId: '' }))
      expect(r.ok).toBe(false)
      expect(!r.ok && r.error).toMatch(/Choose the base model folder/)
    }
    expect(s.calls).toHaveLength(0)
    // A plain id named by the adapter is passed explicitly, so the script never reads the field itself.
    writeFileSync(join(s.peft, 'adapter_config.json'), JSON.stringify({ base_model_name_or_path: 'org/m' }))
    const pinnedId = await s.conv.convert(request(s.peft, { baseModelId: '' }))
    expect(pinnedId.ok).toBe(true)
    // (This fake Hugging Face answers an Inkling 2 config, so the id became a fetched --base folder.)
    const last = s.calls.at(-1)!.args
    expect(last.includes('--base') || last.includes('--base-model-id')).toBe(true)
    // Not an Inkling 2 base: the id itself goes as --base-model-id.
    const plain = setup({ fetchFn: okFetch('{"model_type":"llama"}') })
    writeFileSync(join(plain.peft, 'adapter_config.json'), JSON.stringify({ base_model_name_or_path: 'org/llama' }))
    expect((await plain.conv.convert(request(plain.peft, { baseModelId: '' }))).ok).toBe(true)
    expect(plain.calls[0].args).toEqual(expect.arrayContaining(['--base-model-id', 'org/llama']))
    // A base folder or model id chosen by the user wins: the script then never reads the adapter's own field.
    const chosen = await s.conv.convert(request(s.peft, { baseModelId: 'org/m', outName: 'chosen' }))
    expect(chosen.ok).toBe(true)
  })

  it('uses a local Inkling 2 base folder named by the adapter as the base folder, without fetching', async () => {
    const urls: string[] = []
    const s = setup({ fetchFn: okFetch('{"model_type":"llama"}', urls), baseConfig: '{"model_type":"inkling2_loop"}' })
    writeFileSync(join(s.peft, 'adapter_config.json'), JSON.stringify({ base_model_name_or_path: join(s.dir, 'base'), target_modules: ['k_proj.linear'] }))
    const r = await s.conv.convert(request(s.peft, { baseModelId: '' }))
    expect(r.ok).toBe(true)
    expect(urls).toEqual([])
    expect(s.calls[0].seen.base).toBe(join(s.dir, 'base'))
    expect(s.calls[0].seen.peftTensors).toContain(ATTN_OUT)
  })

  it('other model types keep the old arguments and log why', async () => {
    const s = setup({ fetchFn: okFetch('{"model_type":"llama"}') })
    await s.conv.convert(request(s.peft))
    expect(s.calls[0].args.slice(-2)).toEqual(['--base-model-id', 'org/m'])
    expect(s.calls[0].seen.peft).toBe(s.peft)
    expect(s.logs.some((l) => /not Inkling 2/.test(l))).toBe(true)
    expect(readdirSync(s.temps)).toEqual([])
  })

  it('a 404, an offline fetch or no fetch keep the old arguments', async () => {
    const notFound = setup({ fetchFn: (async () => new Response('', { status: 404 })) as unknown as typeof fetch })
    await notFound.conv.convert(request(notFound.peft))
    expect(notFound.calls[0].args.slice(-2)).toEqual(['--base-model-id', 'org/m'])
    expect(notFound.logs.some((l) => /Base config not fetched/.test(l))).toBe(true)
    const offline = setup({
      fetchFn: (async () => {
        throw new TypeError('fetch failed')
      }) as unknown as typeof fetch
    })
    await offline.conv.convert(request(offline.peft))
    expect(offline.calls[0].args.slice(-2)).toEqual(['--base-model-id', 'org/m'])
    const none = setup()
    await none.conv.convert(request(none.peft))
    expect(none.calls[0].args.slice(-2)).toEqual(['--base-model-id', 'org/m'])
    expect(none.calls[0].seen.peft).toBe(none.peft)
  })

  it('a base folder with an Inkling 2 config also gets the renamed copy, with that folder as --base', async () => {
    const s = setup({ baseConfig: '{"model_type":"inkling2_loop"}' })
    await s.conv.convert(request(s.peft, { baseDir: join(s.dir, 'base'), baseModelId: '' }))
    const c = s.calls[0]
    expect(c.args[c.args.indexOf('--base') + 1]).toBe(join(s.dir, 'base'))
    expect(c.seen.peftTensors).toEqual([ATTN_OUT])
    expect(readdirSync(s.temps)).toEqual([])
  })

  it('an adapter without Transformers names, or with only .bin, goes through unchanged', async () => {
    const plain = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}'), tensors: { [ATTN_OUT]: Buffer.from([1]) } })
    await plain.conv.convert(request(plain.peft))
    expect(plain.calls[0].seen.peft).toBe(plain.peft)
    expect(plain.calls[0].args).toContain('--base')
    const bin = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}') })
    rmSync(join(bin.peft, 'adapter_model.safetensors'))
    writeFileSync(join(bin.peft, 'adapter_model.bin'), 'x')
    await bin.conv.convert(request(bin.peft))
    expect(bin.calls[0].seen.peft).toBe(bin.peft)
    expect(readdirSync(bin.temps)).toEqual([])
  })

  it('stops with a sentence for an unmappable tensor, without starting Python, and cleans up', async () => {
    const s = setup({
      fetchFn: okFetch('{"model_type":"inkling2_loop"}'),
      tensors: { [ATTN_IN]: Buffer.from([1]), [`${P}.mlp.experts.0.lora_A.weight`]: Buffer.from([2]) }
    })
    const r = await s.conv.convert(request(s.peft))
    expect(r.ok).toBe(false)
    expect(r.error).toMatch(/mlp\.experts\.0\.lora_A\.weight/)
    expect(s.calls).toHaveLength(0)
    expect(readdirSync(s.temps)).toEqual([])
  })

  it('deletes the temporary folders when the converter fails and when it is cancelled', async () => {
    const failed = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}') })
    failed.behave((proc) => proc.emit('close', 1))
    expect((await failed.conv.convert(request(failed.peft))).ok).toBe(false)
    expect(readdirSync(failed.temps)).toEqual([])

    const cancelled = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}') })
    cancelled.behave((proc) => {
      cancelled.conv.cancel()
      proc.emit('close', 1)
    })
    const r = await cancelled.conv.convert(request(cancelled.peft))
    expect(r).toMatchObject({ ok: false, error: 'The conversion was cancelled.' })
    expect(readdirSync(cancelled.temps)).toEqual([])
  })

  it('disposeSync deletes the temporary folders while a conversion runs', async () => {
    const s = setup({ fetchFn: okFetch('{"model_type":"inkling2_loop"}') })
    s.behave((proc) => {
      expect(readdirSync(s.temps)).toHaveLength(1)
      s.conv.disposeSync()
      expect(readdirSync(s.temps)).toEqual([])
      proc.emit('close', 1)
    })
    await s.conv.convert(request(s.peft))
    expect(readdirSync(s.temps)).toEqual([])
  })
})
