// NInfer models on rentals (docs/ninfer-rental-plan.md): definitions, file lists and offer searches (step 2), the
// ninfer-serve arguments and the pinned build (step 3), and that llama-server is never handed a .ninfer file.
import { mkdtempSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { DEFAULT_OFFER_FILTER, engineOfSource, NINFER_ARTIFACTS, NINFER_ENGINE, NINFER_TAG, ninferArtifactOf, ninferAssetName, ninferReleaseTag, ninferSourceProblem, type RemoteModelDef } from '@shared/remote'
import { fileList, RemoteModelStore, toModelEntry, validateSource } from '../src/main/remote/models'
import { buildNinferArgs, buildRemoteArgs, NINFER_DEFAULT_CONTEXT } from '../src/main/remote/remoteArgs'
import { TAG_RE } from '../src/main/remote/ssh'
import { cleanOfferFilter, offerSearchBody } from '../src/main/remote/vastApi'
import { defaultModelName, offerFilterForModel, validateRemoteSource } from '../src/renderer/src/lib/remote'

const QWEN4 = NINFER_ARTIFACTS[0]
const ninfer = (over: Record<string, unknown> = {}): { kind: 'hf'; repo: string; bucket: boolean; revision: string; file: string; mmproj: string } => ({
  kind: 'hf',
  repo: QWEN4.repo,
  bucket: false,
  revision: 'main',
  file: QWEN4.file,
  mmproj: '',
  ...over
})
const gguf = ninfer({ repo: 'unsloth/Qwen4-35B-A3B-GGUF', file: 'Qwen4-Q4_K_M.gguf' })
const tmp = (): string => join(mkdtempSync(join(tmpdir(), 'rulz-ninfer-')), 'remote-models.json')
const defOf = (source: RemoteModelDef['source'], engine?: 'ninfer'): RemoteModelDef => ({ id: 'vast/q4', name: 'Qwen4', source, createdAt: 1, ...(engine ? { engine } : {}) })

describe('which sources run on NInfer', () => {
  it('a Hugging Face .ninfer file does, a GGUF and a library model do not', () => {
    expect(engineOfSource(ninfer())).toBe('ninfer')
    expect(engineOfSource(ninfer({ file: 'other.NINFER' }))).toBe('ninfer')
    expect(engineOfSource(gguf)).toBe('llama')
    expect(engineOfSource({ kind: 'local', modelId: 'a/b.gguf' })).toBe('llama')
  })

  it('only the known NInfer models are offered, from main, without a separate projector', () => {
    expect(ninferArtifactOf(ninfer())).toBe(QWEN4)
    expect(ninferArtifactOf(ninfer({ repo: QWEN4.repo.toLowerCase() }))).toBe(QWEN4)
    expect(ninferArtifactOf(ninfer({ bucket: true }))).toBeUndefined()
    expect(ninferSourceProblem(ninfer())).toBeNull()
    expect(ninferSourceProblem(gguf)).toBeNull()
    expect(ninferSourceProblem(ninfer({ file: 'qwen4_35b_a3b.ngram-q8.ninfer' }))).toMatch(/not supported yet/)
    expect(ninferSourceProblem(ninfer({ repo: 'someone/else' }))).toMatch(/not supported yet/)
    expect(ninferSourceProblem(ninfer({ mmproj: 'mmproj.gguf' }))).toMatch(/vision part inside/)
    expect(ninferSourceProblem(ninfer({ revision: 'abc123' }))).toMatch(/main revision/)
  })

  it('the main side accepts the same and refuses the rest with the same sentences', () => {
    expect(validateSource(ninfer())).toEqual(ninfer())
    expect(() => validateSource(ninfer({ file: 'x.ninfer' }))).toThrow(/not supported yet/)
    expect(() => validateSource(ninfer({ mmproj: 'mmproj.gguf' }))).toThrow(/vision part inside/)
    // A projector is still a GGUF, and other files still have to be one.
    expect(() => validateSource(ninfer({ file: 'model.bin' }))).toThrow(/\.gguf or \.ninfer/)
    expect(() => validateSource(gguf)).not.toThrow()
  })
})

describe('a saved NInfer model', () => {
  it('is marked as NInfer and never keeps an architecture', async () => {
    const store = new RemoteModelStore(tmp(), () => 5)
    await store.load()
    const saved = await store.save({ name: 'Qwen4 NInfer', source: ninfer(), arch: { architecture: 'qwen4' } })
    expect(saved.engine).toBe('ninfer')
    expect(saved.arch).toBeUndefined()
    // An architecture is only ever read from a GGUF: one arriving for a NInfer model is not stored.
    expect(await store.setArch(saved.id, JSON.stringify([QWEN4.repo, false, 'main', QWEN4.file]), { architecture: 'qwen4' })).toBe(false)
    const again = await store.save({ id: saved.id, name: 'Qwen4 NInfer', source: ninfer() })
    expect(again.arch).toBeUndefined()
    expect(again.engine).toBe('ninfer')
    const gg = await store.save({ name: 'Qwen4 GGUF', source: gguf })
    expect(gg.engine).toBeUndefined()
  })

  it('lists with its known size, no projector, and as a NInfer model', () => {
    const e = toModelEntry(defOf(ninfer(), 'ninfer'), () => undefined)
    expect(e.remoteEngine).toBe('ninfer')
    expect(e.sizeBytes).toBe(QWEN4.sizeBytes)
    expect(e.mmproj).toBeUndefined()
    expect(e.path).toBe(`hf:${QWEN4.repo}/${QWEN4.file}`)
    expect(toModelEntry(defOf(gguf), () => undefined).remoteEngine).toBeUndefined()
  })

  it('needs one file, whose size and sha256 are known before asking Hugging Face', () => {
    const files = fileList(defOf(ninfer(), 'ninfer'), { getModel: () => undefined, config: { ...DEFAULT_LOAD_CONFIG, useDraft: true, useMmproj: true } })
    expect(files).toEqual([
      {
        role: 'main',
        name: QWEN4.file,
        localPath: null,
        url: `https://huggingface.co/${QWEN4.repo}/resolve/main/${QWEN4.file}`,
        size: QWEN4.sizeBytes,
        sha256: QWEN4.sha256
      }
    ])
  })

  it('is never started with llama-server', () => {
    const model = toModelEntry(defOf(ninfer(), 'ninfer'), () => undefined)
    expect(() => buildRemoteArgs({ model, config: DEFAULT_LOAD_CONFIG, port: 8080, alias: 'm', paths: { main: '/w/models/q4/qwen4_35b_a3b.ninfer', adapters: [] } })).toThrow(
      /runs on NInfer, not llama-server/
    )
  })
})

describe('offers for a NInfer model', () => {
  it('the search asks for one RTX 5090 with a CUDA 13.1 driver and enough RAM', () => {
    const f = offerFilterForModel({ ...DEFAULT_OFFER_FILTER, gpuName: 'RTX 4090', minVramGb: 48, maxGpus: 4 }, defOf(ninfer(), 'ninfer'), QWEN4.sizeBytes)
    expect(f.gpuName).toBe('RTX 5090')
    expect(f.maxGpus).toBe(1)
    // Not worked out from the 34 GB file: its PLE table stays in system RAM, and a 32 GB card is what it needs.
    expect(f.minVramGb).toBe(QWEN4.minVramGb)
    expect(f.ninfer).toEqual({ gpuName: 'RTX 5090', minCuda: 13.1, minRamGb: QWEN4.minRamGb })
    const body = offerSearchBody(f)
    expect(body.gpu_name).toEqual({ eq: 'RTX 5090' })
    expect(body.cuda_max_good).toEqual({ gte: 13.1 })
    expect(body.num_gpus).toEqual({ eq: 1 })
    expect(body.cpu_ram).toEqual({ gte: QWEN4.minRamGb * 1000 })
    expect(body.gpu_ram).toEqual({ gte: Math.floor(QWEN4.minVramGb * 1000 * 0.98) })
  })

  it('a GGUF model searches as before, even after a NInfer search', () => {
    const after = offerFilterForModel({ ...DEFAULT_OFFER_FILTER, ninfer: { gpuName: 'RTX 5090', minCuda: 13.1, minRamGb: 28 } }, defOf(gguf), 20 * 2 ** 30)
    expect(after.ninfer).toBeUndefined()
    expect(after.minVramGb).toBe(Math.max(DEFAULT_OFFER_FILTER.minVramGb, Math.ceil(20 * 1.15 + 3)))
    const body = offerSearchBody(after)
    expect(body.cuda_max_good).toEqual({ gte: 12.8 })
    expect(body.cpu_ram).toBeUndefined()
  })

  it('a filter from the window keeps a valid NInfer part and drops a broken one', () => {
    expect(cleanOfferFilter({ ...DEFAULT_OFFER_FILTER, ninfer: { gpuName: 'RTX 5090', minCuda: 13.1, minRamGb: 28 } }).ninfer).toEqual({ gpuName: 'RTX 5090', minCuda: 13.1, minRamGb: 28 })
    expect(cleanOfferFilter({ ...DEFAULT_OFFER_FILTER, ninfer: { gpuName: 'RTX"5090', minCuda: 13.1 } }).ninfer).toBeUndefined()
    expect(cleanOfferFilter({ ...DEFAULT_OFFER_FILTER, ninfer: 'yes' }).ninfer).toBeUndefined()
    expect(cleanOfferFilter({ ...DEFAULT_OFFER_FILTER, ninfer: { gpuName: 'RTX 5090', minCuda: 2 } }).ninfer?.minCuda).toBe(12)
  })
})

describe('the add-model dialog', () => {
  it('names a NInfer model after the table and checks it like the main side does', () => {
    expect(defaultModelName(ninfer(), [])).toBe(QWEN4.name)
    expect(validateRemoteSource(ninfer())).toBeNull()
    expect(validateRemoteSource(ninfer({ file: 'x.ninfer' }))).toMatch(/not supported yet/)
  })
})

describe('the NInfer build', () => {
  it('is the commit the CI workflow builds, under a folder name the scripts accept', () => {
    const pin = JSON.parse(readFileSync(resolve(__dirname, '../resources/ninfer-engine.json'), 'utf8')) as { commit: string; target: string }
    expect(NINFER_ENGINE.commit).toBe(pin.commit)
    expect(NINFER_ENGINE.target).toBe(pin.target)
    expect(NINFER_TAG).toBe(`n${pin.commit.slice(0, 12)}`)
    expect(TAG_RE.test(NINFER_TAG)).toBe(true)
    expect(TAG_RE.test('b12407')).toBe(true)
    expect(TAG_RE.test('n06013e643f8')).toBe(false)
    expect(TAG_RE.test('nXYZ013e643f84')).toBe(false)
    // The names pack_ninfer.sh and ninfer-engine.yml give the release and its package.
    expect(ninferReleaseTag()).toBe('ninfer-engine-06013e643f84')
    expect(ninferAssetName()).toBe('ninfer-06013e643f84-linux-x64-rtx5090.tar.gz')
  })
})

describe('ninfer-serve arguments', () => {
  const model = toModelEntry(defOf(ninfer(), 'ninfer'), () => undefined)
  const PATH = '/w/rulz-llm/models/q4/qwen4_35b_a3b.ninfer'
  const args = (over: Partial<typeof DEFAULT_LOAD_CONFIG> = {}): string[] =>
    buildNinferArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, ...over }, port: '@RZ_PORT@', alias: 'qwen4', modelPath: PATH, artifact: QWEN4 })
  const value = (a: string[], flag: string): string | undefined => (a.includes(flag) ? a[a.indexOf(flag) + 1] : undefined)

  it('maps the load settings that have a NInfer counterpart, as Phase 0 ran it', () => {
    const a = args({ contextLength: 65536, parallel: 4, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', useDraft: true, draftTokens: null, useMmproj: true })
    expect(a[0]).toBe(PATH)
    expect(value(a, '--host')).toBe('127.0.0.1')
    expect(value(a, '--port')).toBe('@RZ_PORT@')
    expect(value(a, '--model-id')).toBe('qwen4')
    expect(value(a, '--max-context')).toBe('65536')
    expect(value(a, '--max-concurrency')).toBe('4')
    expect(value(a, '--kv-dtype')).toBe('fp8')
    expect(value(a, '--prefill-chunk')).toBe('4096')
    expect(a).toContain('--vision')
    expect(value(a, '--spec')).toBe('dflash2')
    expect(value(a, '--draft-tokens')).toBe('7')
    expect(value(a, '--proposal-head')).toBe('full')
    // Nothing of llama-server's.
    for (const f of ['-c', '-ngl', '--n-gpu-layers', '-np', '-fa', '--flash-attn', '-ctk', '--mmproj', '--alias', '--threads', '--model']) expect(a, f).not.toContain(f)
  })

  it('fills in what the settings leave open and keeps within the model', () => {
    expect(value(args({ contextLength: null }), '--max-context')).toBe(String(NINFER_DEFAULT_CONTEXT))
    expect(value(args({ contextLength: 10_000_000 }), '--max-context')).toBe(String(QWEN4.maxContext))
    expect(value(args({ parallel: 0 }), '--max-concurrency')).toBe('1')
    expect(value(args({ cacheTypeK: 'f16', cacheTypeV: 'bf16' }), '--kv-dtype')).toBe('bf16')
    // llama.cpp's draft length (2 by default) is not NInfer's: the model's own block length is used.
    expect(value(args({ draftTokens: 2 }), '--draft-tokens')).toBe(String(QWEN4.draftTokens))
  })

  it('turns vision, speculation and thinking off when the settings say so', () => {
    const a = args({ useMmproj: false, useDraft: false, thinking: 'off', thinkingBudget: 512, seed: 7 })
    expect(a).toContain('--no-vision')
    expect(value(a, '--spec')).toBe('none')
    expect(a).not.toContain('--draft-tokens')
    expect(a).toContain('--no-thinking')
    expect(a).not.toContain('--thinking-budget')
    expect(value(a, '--seed')).toBe('7')
    const on = args({ thinking: 'on', thinkingBudget: 512, seed: -1 })
    expect(on).toContain('--thinking')
    expect(value(on, '--thinking-budget')).toBe('512')
    expect(on).not.toContain('--seed')
  })

  it('passes extra arguments through, after its own', () => {
    const a = args({ extraArgs: '--memory-headroom 1GiB --no-prefix-reuse' })
    expect(a.slice(-3)).toEqual(['--memory-headroom', '1GiB', '--no-prefix-reuse'])
  })

  it('refuses settings that would do something else on NInfer, with a sentence', () => {
    expect(() => args({ adapters: [{ id: 'a', scale: 1 }] as never })).toThrow(/LoRA adapters/)
    expect(() => args({ chatTemplateFile: 'C:\\t.jinja' })).toThrow(/chat template/)
    expect(() => args({ overrideTensors: 'exps=CPU' })).toThrow(/tensor placement/)
    expect(() => args({ cacheTypeK: 'q4_0', cacheTypeV: 'q4_0' })).toThrow(/no KV cache type for q4_0\/q4_0/)
    expect(() => args({ cacheTypeK: 'q8_0', cacheTypeV: 'f16' })).toThrow(/KV cache/)
    for (const bad of ['--port 9', '--host=0.0.0.0', '--model-id x', '--api-key k', '--config c.toml', '--chat-template t.jinja']) expect(() => args({ extraArgs: bad }), bad).toThrow()
    expect(() => args({ extraArgs: '--ngram-table C:\\x.bin' })).toThrow(/path on this PC/)
  })

  it('ignores the GPU layout settings of llama.cpp instead of refusing a load over them', () => {
    expect(() => args({ gpuLayers: 20, splitMode: 'custom', tensorSplit: '3,1', cpuMoe: 'all', flashAttention: 'off', batchSize: 512, useMmap: false, threads: 8 })).not.toThrow()
  })
})
