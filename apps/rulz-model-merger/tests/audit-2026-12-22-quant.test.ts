// Quantize fixes of the audit of 2026-12-22. Pure logic, so it runs on every system.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { QuantFormat, QuantInspect, QuantLayer, QuantReport } from '@shared/quant'
import { DEFAULT_OPTIMIZER_SETTINGS, computeAssignments, normalizeReport } from '@shared/quantOptimizer'
import { DIFFUSERS_PROBLEM, analyzeSource } from '../src/main/quant/logic'
import { nameClashes, shadowedFiles, workflowFiles } from '../src/main/quant/measure'
import { parseSidecar } from '../src/main/quant/verify'
import { layerErrorText, layerLines } from '../src/renderer/src/lib/quantMix'

const FORMATS: QuantFormat[] = ['bf16', 'int8_convrot', 'nvfp4']

describe('engine-5: files whose layers ComfyUI renames while loading', () => {
  const problems = (...names: string[]): string[] => {
    const layers = names.map((name): QuantLayer => ({ name, block: 'b', kind: 'k', shape: [64, 64], params: 4096, allowed: FORMATS, bytes: { bf16: 8192, int8_convrot: 4100, nvfp4: 2100 }, dtype: 'bf16', protected: null }))
    const insp: QuantInspect = { layers, total_params: 1, total_bytes: 1, tensor_count: 1, orig_dtype: 'bf16', arch: 'x', non_quantizable_bytes: 0, already_quantized: false, notes: [] }
    return analyzeSource('x.safetensors', 1, insp, null, null).problems
  }
  const LTX = ['adaln_single.emb.timestep_embedder.linear_1', 'caption_projection.linear_1', 'transformer_blocks.0.attn1.to_q', 'transformer_blocks.0.attn2.to_k']

  it.each([
    ['Flux', ['x_embedder', 'transformer_blocks.0.attn.to_q', 'single_transformer_blocks.0.attn.to_q']],
    ['Flux 2', ['x_embedder', 'transformer_blocks.0.attn.to_q', 'single_transformer_blocks.0.attn.to_qkv_mlp_proj']],
    ['SD3', ['context_embedder', 'time_text_embed.text_embedder.linear_1', 'transformer_blocks.0.attn.to_q', 'transformer_blocks.0.attn.add_q_proj']],
    ['AuraFlow', ['joint_transformer_blocks.0.attn.add_k_proj', 'single_transformer_blocks.0.attn.to_q']],
    ['PixArt', LTX],
    ['Z-Image', ['noise_refiner.0.attention.to_k', 'layers.0.attention.to_q']],
    ['SDXL', ['down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k', 'mid_block.attentions.0.proj_in']],
    ['a file with a prefix', ['model.diffusion_model.x_embedder', 'model.diffusion_model.single_transformer_blocks.0.attn.to_q']]
  ])('refuses diffusers %s', (_n, names) => {
    expect(problems(...names)).toEqual([DIFFUSERS_PROBLEM])
  })

  it.each([
    ['Qwen-Image', ['img_in', 'txt_in', 'time_text_embed.timestep_embedder.linear_1', 'transformer_blocks.0.attn.to_q', 'transformer_blocks.0.attn.add_q_proj', 'transformer_blocks.0.img_mlp.net.0.proj']],
    ['LTX', ['patchify_proj', ...LTX]],
    ['PAN 2', ['x_embedder', 'context_embedder.1', 'transformer_blocks.0.attn.to_q', 'transformer_blocks.0.ff_context.net.0.proj']],
    ['Flux', ['double_blocks.0.img_attn.qkv', 'single_blocks.0.linear1']],
    ['Z-Image', ['x_embedder', 'noise_refiner.0.attention.qkv', 'layers.0.attention.qkv']],
    ['OmniGen2', ['x_embedder', 'noise_refiner.0.attn.to_k', 'layers.0.attn.to_k']],
    ['SDXL', ['input_blocks.4.1.transformer_blocks.0.attn2.to_k', 'label_emb.0.0']],
    ['Stable Cascade', ['down_blocks.0.2.attention.attn.to_k', 'clip_txt_mapper']]
  ])('allows %s with the names ComfyUI itself uses', (_n, names) => {
    expect(problems(...names)).toEqual([])
  })
})

describe('quant-service-3: VAE choices that are no file in the vae folder', () => {
  const vae = (name: string) => workflowFiles({ '1': { class_type: 'VAELoader', inputs: { vae_name: name } } }, '9')
  it('pixel_space needs no file, taesd and the like are reported, video ones come from vae_approx', () => {
    expect(vae('pixel_space')).toEqual({ files: [], unknown: [], pairedVaes: [] })
    for (const n of ['taesd', 'taesdxl', 'taesd3', 'taef1', 'taef2', 'taeqi2_1']) expect(vae(n)).toEqual({ files: [], unknown: [], pairedVaes: [n] })
    expect(vae('taehv.safetensors').files[0]).toMatchObject({ comfyFolder: 'vae_approx', candidates: ['vae_approx/taehv.safetensors'] })
    expect(vae('sub/ae.safetensors').files[0]).toMatchObject({ comfyFolder: 'vae', candidates: ['vae/sub/ae.safetensors'] })
    // An unknown name without an ending is still looked up, so a wrong one is still found out.
    expect(vae('other').files).toHaveLength(1)
  })
})

describe('quant-service-4: loader names that differ only in case', () => {
  const clashes = (a: string, b: string): string[] =>
    nameClashes(workflowFiles({ '1': { class_type: 'LoraLoader', inputs: { lora_name: a } }, '2': { class_type: 'LoraLoader', inputs: { lora_name: b } } }, '9').files)
  it('two files clash, one file written in two ways does not', () => {
    expect(clashes('a\\Detail.safetensors', 'b\\detail.safetensors')).toEqual(['detail.safetensors'])
    expect(clashes('a\\Detail.safetensors', 'A/detail.safetensors')).toEqual([])
    expect(clashes('a\\one.safetensors', 'b\\two.safetensors')).toEqual([])
  })
})

describe('quant-service-1: a chosen file hidden by the folder of another chosen file', () => {
  const lora = (source: string, comfy_folder = 'loras') => ({ comfy_folder, name: source.split('\\').pop() as string, source })
  const check = (files: ReturnType<typeof lora>[], onDisk: string[]) => shadowedFiles(files, async (p) => onDisk.includes(p))
  const A = 'C:\\m\\loras\\a\\x.safetensors'
  const B = 'C:\\m\\loras\\b\\y.safetensors'

  it('finds files that hide each other, so that no search order loads both', async () => {
    const ay = 'C:\\m\\loras\\a\\y.safetensors'
    const bx = 'C:\\m\\loras\\b\\x.safetensors'
    expect(await check([lora(A), lora(B)], [A, B, ay, bx])).toEqual([{ name: 'y.safetensors', other: ay }, { name: 'x.safetensors', other: bx }])
  })
  it('follows a circle over three folders, and does not block the same folders without it', async () => {
    const at = (d: string, n: string) => `C:\\m\\loras\\${d}\\${n}.safetensors`
    const files = [lora(at('a', 'x')), lora(at('b', 'y')), lora(at('c', 'z'))]
    const chain = [...files.map((f) => f.source), at('b', 'x'), at('c', 'y'), at('c', 'x')]
    expect(await check(files, chain)).toEqual([])
    expect(await check([...files].reverse(), chain)).toEqual([])
    expect(await check(files, [...chain, at('a', 'z')])).toHaveLength(3)
  })
  it('r-quant-engine-1: a main folder and its sub-folder in either order', async () => {
    const files = [lora('C:\\m\\loras\\f0.safetensors'), lora('C:\\m\\loras\\1\\f1.safetensors')]
    const disk = [...files.map((f) => f.source), 'C:\\m\\loras\\1\\f0.safetensors']
    expect(await check(files, disk)).toEqual([])
    expect(await check([...files].reverse(), disk)).toEqual([])
  })
  it('leaves alone what loads the chosen file', async () => {
    expect(await check([lora(A), lora(B)], [A, B, 'C:\\m\\loras\\a\\y.safetensors'])).toEqual([])
    const A2 = 'C:\\m\\loras\\a\\z.safetensors'
    expect(await check([lora(A), lora(B), lora(A2)], [A, B, A2, 'C:\\m\\loras\\b\\x.safetensors'])).toEqual([])
    // Another kind of model has its own folders.
    expect(await check([lora(A), lora('C:\\m\\vae\\v.safetensors', 'vae')], [A, 'C:\\m\\vae\\x.safetensors'])).toEqual([])
  })
})

describe('quant-service-5: a model name that starts with a space', () => {
  it('is kept as it is in the recipe file', () => {
    const text = JSON.stringify({
      app: 'RulZ Model Merger',
      kind: 'quick-quantize',
      recipe: { source: ' a.safetensors', format: 'nvfp4', outputName: 'q' },
      sourceSha256: 'a'.repeat(64),
      mqoRecipe: { output_name: 'q.safetensors' }
    })
    expect(parseSidecar(text)).toMatchObject({ source: ' a.safetensors' })
  })
})

describe('quant-ui-optimizer-1: the two score rules of optimize.py', () => {
  const layer = (name: string, nvfp4: number, over: Record<string, unknown> = {}) => ({ name, allowed: FORMATS, params: 1e9, bytes: { bf16: 2e9, int8_convrot: 1e9, nvfp4: 5e8 }, error: { int8_convrot: { rel_mse: 0.0001 }, nvfp4: { rel_mse: nvfp4 } }, ...over })
  const report = (...layers: unknown[]): QuantReport => normalizeReport({ schema: 'mqo/1', kind: 'report', non_quantizable_bytes: 0, layers })
  const measured = layer('a', 0.02)
  const madeUp = layer('b', 0.004, { error_source: 'synthetic' })

  it('gives the same mixes as the engine for reports with made-up inputs and with model_mse', () => {
    // Random small reports with the assignments engine/mqo/optimize.py (_assign, metric auto) gave for them.
    const cases = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'quant', 'optimize-py-scores-golden.json'), 'utf8')) as Array<{ report: unknown; targetGb: number; speedWeight: number; weight: number; assignments: Record<string, QuantFormat> }>
    expect(cases.length).toBeGreaterThan(10)
    for (const c of cases) {
      const a = computeAssignments(normalizeReport(c.report), { ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: c.targetGb, speedWeight: c.speedWeight })
      expect(a.assignments).toEqual(c.assignments)
      expect(a.effectiveSpeedWeight).toBe(c.weight)
    }
  })
  it('keeps a made-up layer out of nvfp4 in both modes and says so; a pin still wins', () => {
    const r = report(measured, madeUp)
    for (const s of [{ mode: 'vram_target' as const, targetGb: 1.5 }, { mode: 'error_budget' as const, budget: 10 }]) {
      const a = computeAssignments(r, { ...DEFAULT_OPTIMIZER_SETTINGS, speedWeight: 0, ...s })
      expect(a.assignments).toEqual({ a: 'nvfp4', b: 'int8_convrot' })
      expect(a.notes.join(' ')).toMatch(/1 layer was not considered for nvfp4/)
      expect(computeAssignments(r, { ...DEFAULT_OPTIMIZER_SETTINGS, ...s, pins: { b: 'nvfp4' } }).assignments.b).toBe('nvfp4')
    }
  })
  it('does not promise that releasing the pin of such a layer frees space', () => {
    const a = computeAssignments(report(measured, madeUp), { ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: 1, pins: { b: 'int8_convrot' } })
    expect(a.notes[0]).toMatch(/below minimum achievable size/)
  })
})

describe('quant-ui-optimizer-2: a report without a shape or with a null error', () => {
  it('shows a text instead of throwing', () => {
    const r = normalizeReport({ schema: 'mqo/1', kind: 'report', layers: [{ name: 'a', allowed: FORMATS, bytes: { bf16: null }, error: { nvfp4: { rel_mse: null }, int8_convrot: { rel_mse: 0.5 } } }] })
    const lines = layerLines(r.layers[0], 'nvfp4', undefined)
    expect(lines[1]).toBe('other, shape unknown')
    expect(lines[2]).toContain('size unknown')
    expect(layerErrorText(r.layers[0], 'nvfp4')).toBe('-')
    expect(layerErrorText(r.layers[0], 'int8_convrot')).toBe('0.500')
    expect(layerErrorText({ error: {} }, 'nvfp4')).toBe('-')
  })
})
