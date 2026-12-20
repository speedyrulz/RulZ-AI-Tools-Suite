// Per-layer embedding (PLE) files: models such as Qwen4 ship the table as a GGUF of its own, loaded with --ple.
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { RemoteModelDef } from '@shared/remote'
import type { GgufInfo, ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import { estimateMemory } from '../src/main/models/estimate'
import { classifyFile, groupModels, isPleOnly, PLE_TENSOR, type ScannedFile } from '../src/main/models/library'
import { fileList, toModelEntry } from '../src/main/remote/models'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'

const root = 'C:\\LLM'
const info = (architecture: string, tensorSizes?: Record<string, number | number[]>): GgufInfo => ({ architecture, hasChatTemplate: true, ...(tensorSizes ? { tensorSizes } : {}) })
const pleInfo = (architecture = 'qwen4exp'): GgufInfo => info(architecture, { [PLE_TENSOR]: 21e9 })
const modelInfo = (architecture = 'qwen4exp'): GgufInfo => info(architecture, { 'token_embd.weight': 1e9, 'blk.#.attn_q.weight': [1, 1] })
const file = (rel: string, size: number, i: GgufInfo | null): ScannedFile => ({ path: join(root, rel), sizeBytes: size, mtimeMs: 1, info: i })

describe('PLE files in the library', () => {
  it('recognises a file whose only tensor is the per-layer embedding table', () => {
    expect(isPleOnly(pleInfo())).toBe(true)
    expect(isPleOnly(modelInfo())).toBe(false)
    expect(isPleOnly(info('qwen4exp', { [PLE_TENSOR]: 1, 'token_embd.weight': 1 }))).toBe(false)
    expect(isPleOnly(null)).toBe(false)
    expect(classifyFile('Qwen4-35B-A3B-PLE-Q8_0.gguf', pleInfo())).toBe('ple')
    expect(classifyFile('Qwen4-35B-A3B-PLE-Q8_0.gguf', null)).toBe('model')
  })

  it('attaches the table to the model beside it instead of listing it as a model', () => {
    const models = groupModels(root, [
      file('Q\\Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-IQ2_XXS.gguf', 13.7e9, modelInfo()),
      file('Q\\Qwen4-35B-A3B-PLE-Q8_0.gguf', 21.8e9, pleInfo())
    ])
    expect(models).toHaveLength(1)
    expect(models[0].ple).toEqual({ path: join(root, 'Q\\Qwen4-35B-A3B-PLE-Q8_0.gguf'), sizeBytes: 21.8e9 })
    expect(models[0].sizeBytes).toBe(13.7e9)
  })

  it('gives it to every quant of the model in a shared folder, but not to other models', () => {
    const models = groupModels(root, [
      file('Qwen4-35B-A3B-Q4_K_M.gguf', 20e9, modelInfo()),
      file('Qwen4-35B-A3B-IQ2_XXS.gguf', 13e9, modelInfo()),
      file('Qwen4-35B-A3B-PLE-Q8_0.gguf', 21.8e9, pleInfo()),
      file('gemma-3-12b-it-Q4_K_M.gguf', 7e9, modelInfo('gemma3'))
    ])
    expect(models.map((m) => [m.name, !!m.ple])).toEqual([
      ['gemma-3-12b-it-Q4_K_M', false],
      ['Qwen4-35B-A3B-IQ2_XXS', true],
      ['Qwen4-35B-A3B-Q4_K_M', true]
    ])
  })

  it('leaves it off a model of another architecture or one that holds the table itself', () => {
    const other = groupModels(root, [file('Q\\m.gguf', 1e9, modelInfo('gemma3n')), file('Q\\m-PLE.gguf', 1e9, pleInfo())])
    expect(other[0].ple).toBeUndefined()
    const own = groupModels(root, [file('Q\\m.gguf', 1e9, info('qwen4exp', { [PLE_TENSOR]: 5, 'token_embd.weight': 1 })), file('Q\\m-PLE.gguf', 1e9, pleInfo())])
    expect(own[0].ple).toBeUndefined()
  })
})

const model: ModelEntry = {
  id: 'Q/q.gguf',
  name: 'q',
  folder: 'Q',
  path: 'C:\\LLM\\Q\\q.gguf',
  files: ['C:\\LLM\\Q\\q.gguf'],
  sizeBytes: 13e9,
  ple: { path: 'C:\\LLM\\Q\\q-PLE.gguf', sizeBytes: 21e9 },
  info: { architecture: 'qwen4exp', blockCount: 40, headCountKv: 2, keyLength: 256, valueLength: 256, hasChatTemplate: true },
  modifiedAt: 0
}

describe('loading a model with a PLE file', () => {
  it('passes the file with --ple', () => {
    const args = buildServerArgs({ model, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' })
    expect(args[args.indexOf('--ple') + 1]).toBe('C:\\LLM\\Q\\q-PLE.gguf')
    const { ple: _, ...plain } = model
    expect(buildServerArgs({ model: plain, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' })).not.toContain('--ple')
  })

  it('counts the table in RAM, not on the GPU', () => {
    const { ple: _, ...plain } = model
    const free = { vramBytes: 30e9, ramBytes: 90e9 }
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }
    const withPle = estimateMemory(model, cfg, free)
    const without = estimateMemory(plain, cfg, free)
    expect(withPle.gpuBytes).toBe(without.gpuBytes)
    expect(withPle.totalBytes - without.totalBytes).toBe(21e9)
    expect(estimateMemory(model, cfg, { vramBytes: 30e9, ramBytes: 20e9 }).verdict).toBe('tight')
    expect(estimateMemory(plain, cfg, { vramBytes: 30e9, ramBytes: 20e9 }).verdict).toBe('fits')
  })

  it('uploads the file to a rental and points --ple at its copy there', () => {
    const def: RemoteModelDef = { id: 'vast/q', name: 'Q on vast', source: { kind: 'local', modelId: model.id }, createdAt: 1 }
    const deps = { getModel: (id: string) => (id === model.id ? model : undefined), localSize: () => 1 }
    expect(fileList(def, deps).map((f) => [f.role, f.localPath])).toEqual([
      ['main', 'C:\\LLM\\Q\\q.gguf'],
      ['ple', 'C:\\LLM\\Q\\q-PLE.gguf']
    ])
    const remote = toModelEntry(def, deps.getModel)
    const paths = { main: '/w/q/q.gguf', ple: '/w/q/q-PLE.gguf', adapters: [] }
    const args = buildRemoteArgs({ model: remote, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q', paths })
    expect(args[args.indexOf('--ple') + 1]).toBe('/w/q/q-PLE.gguf')
    expect(() => buildRemoteArgs({ model: remote, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q', paths: { main: '/w/q/q.gguf', adapters: [] } })).toThrow(/PLE/)
  })
})
