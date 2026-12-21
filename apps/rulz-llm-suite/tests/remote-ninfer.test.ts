// NInfer models on rentals, step 2 of docs/ninfer-rental-plan.md: definitions, file lists, offer searches, and that
// llama-server is never handed a .ninfer file.
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { DEFAULT_OFFER_FILTER, engineOfSource, NINFER_ARTIFACTS, ninferArtifactOf, ninferSourceProblem, type RemoteModelDef } from '@shared/remote'
import { fileList, RemoteModelStore, toModelEntry, validateSource } from '../src/main/remote/models'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'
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
      /NInfer.*cannot load yet/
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
