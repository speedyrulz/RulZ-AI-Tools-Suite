// Block strengths in LoRA merges outside the maths: the names of the blocks, saved data, the queue, History and the page.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import { isLoraBlockKey, loraBlocksField, loraBlocksProblem, type LoraMergeBlock, type LoraMergeCheck, type LoraMergeJob, type LoraMergeRecipe } from '../src/shared/loraMerge'
import { HistoryStore } from '../src/main/history/store'
import { blockLabel, blockOf, blockStrength, compareBlocks } from '../src/main/loras/blocks'
import { normalizeLoraMatch } from '../src/main/loras/merge'
import { isTextEncoderLoraKey } from '../src/main/merge/inspect'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { stableStringify, validateLoraMergeRecipe } from '../src/main/queue/validate'
import { entryKindLabel, entrySummary, loraRowsFromRecipe } from '../src/renderer/src/lib/history'
import {
  blockFamilies,
  buildInspectRequest,
  buildRecipe,
  changedBlockCount,
  loraMergeBlockReason,
  moveRow,
  rankTableKey,
  recipeSummary,
  resetRowBlocks,
  rowBlockValue,
  setRow,
  setRowBlocks,
  suggestLoraOutputName,
  type LoraRow
} from '../src/renderer/src/lib/loraMerge'

const { toast } = vi.hoisted(() => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn(), warning: vi.fn() } }))
vi.mock('sonner', () => ({ toast }))

const polluted = JSON.parse('{"__proto__": 0}') as Record<string, number>
/** The block of a layer by the name it has in the file. */
const of = (base: string): string => blockOf({ match: normalizeLoraMatch(base), textEncoder: isTextEncoderLoraKey(base) })

describe('blockOf', () => {
  it.each([
    // SD 1.5 and SDXL, kohya with the original names
    ['lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q', 'input_blocks.4'],
    ['lora_unet_input_blocks_0_0', 'input_blocks.0'],
    ['lora_unet_middle_block_1_transformer_blocks_9_attn2_to_k', 'middle_block'],
    ['lora_unet_output_blocks_11_0_in_layers_2', 'output_blocks.11'],
    ['diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q', 'input_blocks.4'],
    ['diffusion_model.middle_block.0.in_layers.2', 'middle_block'],
    // The same models with the diffusers names, kohya and PEFT
    ['lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q', 'down_blocks.1.0'],
    ['lora_unet_down_blocks_1_resnets_0_conv1', 'down_blocks.1.0'],
    ['lora_unet_down_blocks_1_motion_modules_1_temporal_transformer_proj_in', 'down_blocks.1.1'],
    ['lora_unet_down_blocks_0_downsamplers_0_conv', 'down_blocks.0'],
    ['lora_unet_up_blocks_2_attentions_1_proj_in', 'up_blocks.2.1'],
    ['lora_unet_mid_block_attentions_0_transformer_blocks_3_ff_net_0_proj', 'mid_block'],
    ['unet.up_blocks.0.attentions.2.transformer_blocks.7.attn2.to_v', 'up_blocks.0.2'],
    ['base_model.model.unet.mid_block.resnets.1.conv2', 'mid_block'],
    // Flux: original, kohya, diffusers
    ['diffusion_model.double_blocks.7.img_attn.qkv', 'double_blocks.7'],
    ['model.diffusion_model.double_blocks.18.txt_mlp.0', 'double_blocks.18'],
    ['base_model.model.diffusion_model.single_blocks.37.linear1', 'single_blocks.37'],
    ['lora_unet_double_blocks_7_img_attn_qkv', 'double_blocks.7'],
    ['lora_unet_single_blocks_37_linear2', 'single_blocks.37'],
    ['lora_unet_single_transformer_blocks_3_attn_to_q', 'single_transformer_blocks.3'],
    ['transformer.single_transformer_blocks.3.attn.to_q', 'single_transformer_blocks.3'],
    ['transformer.transformer_blocks.18.attn.to_q', 'transformer_blocks.18'],
    ['lora_transformer_transformer_blocks_18_attn_to_q', 'transformer_blocks.18'],
    ['lycoris_transformer_blocks_4_attn_to_k', 'transformer_blocks.4'],
    // SD3, Wan, Qwen Image, Z-Image and Lumina, Cascade
    ['diffusion_model.joint_blocks.23.x_block.attn.qkv', 'joint_blocks.23'],
    ['diffusion_model.blocks.29.self_attn.q', 'blocks.29'],
    ['lora_unet_blocks_29_cross_attn_k_img', 'blocks.29'],
    ['diffusion_model.vace_blocks.3.self_attn.q', 'vace_blocks.3'],
    ['transformer_blocks.59.attn.add_q_proj', 'transformer_blocks.59'],
    ['diffusion_model.layers.12.attention.to_q', 'layers.12'],
    ['net.blocks.12.attn.to_q', 'blocks.12'],
    ['lora_unet_layers_29_attention_out', 'layers.29'],
    ['diffusion_model.noise_refiner.1.attention.qkv', 'noise_refiner.1'],
    ['lora_unet_context_refiner_0_attention_qkv', 'context_refiner.0'],
    ['lora_prior_unet_down_blocks_1_7_kv_mapper_1', 'down_blocks.1'],
    // Text encoders: one row for all of them, whatever their layers are called
    ['lora_te_text_model_encoder_layers_3_mlp_fc1', 'text_encoder'],
    ['lora_te1_text_model_encoder_layers_3_mlp_fc1', 'text_encoder'],
    ['lora_te2_text_model_encoder_layers_30_self_attn_q_proj', 'text_encoder'],
    ['lora_te3_encoder_block_3_layer_0_SelfAttention_q', 'text_encoder'],
    ['text_encoder.text_model.encoder.layers.3.mlp.fc1', 'text_encoder'],
    ['text_encoders.qwen25_7b.transformer.model.layers.3.mlp.up_proj', 'text_encoder'],
    // Outside the numbered blocks, also when a side part has blocks of its own
    ['diffusion_model.img_in', 'other'],
    ['lora_unet_txt_in', 'other'],
    ['diffusion_model.final_layer.linear', 'other'],
    ['lora_unet_final_layer_adaLN_modulation_1', 'other'],
    ['lora_unet_time_embed_0', 'other'],
    ['diffusion_model.time_in.in_layer', 'other'],
    ['diffusion_model.llm_adapter.blocks.0.self_attn.q_proj', 'other'],
    ['lora_unet_llm_adapter_blocks_0_self_attn_q_proj', 'other'],
    ['diffusion_model.txt_in.individual_token_refiner.blocks.0.mlp.fc1', 'other'],
    ['lora_unet_txt_in_individual_token_refiner_blocks_0_mlp_fc1', 'other'],
    ['lora_unet_distilled_guidance_layer_layers_2_in_layer', 'other'],
    ['something_else', 'other'],
    ['', 'other'],
    // Names that could not be saved are no block of their own
    ['diffusion_model.blocks.123456.q', 'other'],
    [`diffusion_model.${'x'.repeat(80)}_blocks.1.q`, 'other']
  ])('%s is in %s', (base, block) => {
    expect(of(base)).toBe(block)
    if (block !== 'other') expect(isLoraBlockKey(block)).toBe(true)
  })

  it('reads a leading zero as the same number', () => {
    expect(of('diffusion_model.blocks.007.q')).toBe('blocks.7')
  })

  it('gives labels and an order for the page', () => {
    const keys = ['other', 'single_blocks.10', 'double_blocks.10', 'double_blocks.2', 'text_encoder', 'zeta_blocks.0', 'single_blocks.0', 'down_blocks.1.1', 'down_blocks.1', 'down_blocks.0.1', 'mid_block']
    expect([...keys].sort(compareBlocks)).toEqual([
      'text_encoder', 'down_blocks.0.1', 'down_blocks.1', 'down_blocks.1.1', 'mid_block', 'double_blocks.2', 'double_blocks.10', 'single_blocks.0', 'single_blocks.10', 'zeta_blocks.0', 'other'
    ])
    expect(['text_encoder', 'other', 'mid_block', 'middle_block', 'double_blocks.7', 'down_blocks.1.0'].map(blockLabel)).toEqual([
      'Text encoder', 'Other layers', 'Middle block', 'Middle block', 'Double blocks 7', 'Down blocks 1.0'
    ])
  })

  it('finds the strength of a layer, own names only', () => {
    const l = { match: 'diffusion_model.blocks.3.q', textEncoder: false }
    expect(blockStrength({ 'blocks.3': 0 }, l)).toBe(0)
    expect(blockStrength({ 'blocks.4': 0 }, l)).toBe(1)
    expect(blockStrength(undefined, l)).toBe(1)
    expect(blockStrength(Object.create({ 'blocks.3': 5 }) as Record<string, number>, l)).toBe(1)
  })
})

describe('block strengths from saved data', () => {
  it('refuses names and values that are not valid', () => {
    for (const ok of [undefined, null, {}, { text_encoder: -10, 'down_blocks.1.0': 10, other: 0 }]) expect(loraBlocksProblem(ok)).toBeNull()
    for (const bad of ['x', 3, [], [1], polluted, { constructor: 1 }, { prototype: 1 }, { 'a.b': 1 }, { 'blocks.1.2.3': 1 }, { 'Blocks.1': 1 }, { '': 1 }, { 'blocks.1': '1' }, { 'blocks.1': null }, { 'blocks.1': NaN }, { 'blocks.1': Infinity }, { 'blocks.1': 10.01 }]) {
      expect(loraBlocksProblem(bad), JSON.stringify(bad)).toMatch(/strength/)
    }
    const many = (n: number): object => Object.fromEntries(Array.from({ length: n }, (_, i) => [`blocks.${i}`, 0]))
    expect(loraBlocksProblem(many(1000))).toBeNull()
    expect(loraBlocksProblem(many(1001))).toBe('There are too many block strengths.')
  })

  it('keeps only strengths other than 1, and never loses a bad one or touches a prototype', () => {
    for (const none of [undefined, null, {}, { 'blocks.1': 1 }] as Array<Record<string, number> | null | undefined>) expect(loraBlocksField(none)).toStrictEqual({})
    expect(JSON.stringify(loraBlocksField({ 'blocks.2': 0, 'blocks.1': 1, 'blocks.0': 2 }))).toBe('{"blocks":{"blocks.0":2,"blocks.2":0}}')
    const kept = loraBlocksField(polluted).blocks!
    expect(Object.keys(kept)).toEqual(['__proto__'])
    expect(Object.getPrototypeOf(kept)).toBe(Object.prototype)
    expect(loraBlocksProblem(kept)).not.toBeNull()
  })
})

const recipe = (inputs: unknown[], over: Partial<LoraMergeRecipe> = {}): LoraMergeRecipe => ({ inputs: inputs as LoraMergeRecipe['inputs'], mode: 'concat', rank: 64, dtype: 'source', outputName: 'm', ...over })
const A = { name: 'a.safetensors', weight: 1 }
const B = { name: 'b.safetensors', weight: 0.5 }
const BLOCKS = { 'double_blocks.2': 0, text_encoder: -1.5 }

describe('the queue', () => {
  it('keeps the strengths when a job is saved and read again', () => {
    const r = recipe([{ ...A, blocks: BLOCKS }, B])
    const once = validateLoraMergeRecipe(r)
    expect(once).toEqual(r)
    const saved = JSON.stringify(once)
    expect(JSON.stringify(validateLoraMergeRecipe(JSON.parse(saved)))).toBe(saved)
  })
  it('saves a recipe without strengths, or with all at 1, as before', () => {
    const plain = JSON.stringify(recipe([A, B]))
    expect(JSON.stringify(validateLoraMergeRecipe(recipe([A, B])))).toBe(plain)
    expect(JSON.stringify(validateLoraMergeRecipe(recipe([{ ...A, blocks: {} }, { ...B, blocks: { other: 1 } }])))).toBe(plain)
    expect(stableStringify(validateLoraMergeRecipe(recipe([{ ...A, blocks: null }, B])))).toBe(stableStringify(recipe([A, B])))
  })
  it('refuses strengths that are not valid', () => {
    for (const bad of ['x', [0], polluted, { constructor: 0 }, { 'a b': 0 }, { other: 'x' }, { other: NaN }, { other: 11 }]) expect(() => validateLoraMergeRecipe(recipe([{ ...A, blocks: bad }, B]))).toThrow(/strength/)
  })
  it('checks and starts the job with them', async () => {
    const inspect = vi.fn(async (_req: unknown) => ({ problems: [], estimatedBytes: null }))
    const start = vi.fn(async (_r: unknown) => ({ id: 'j', status: 'running', error: null }))
    const ad = buildAdapters({ lora: { inspect, start, jobs: () => [], on: vi.fn(), off: vi.fn() } } as unknown as AdapterServices).loraMerge
    const r = ad.validate(recipe([{ ...A, blocks: BLOCKS }, B]))
    await ad.precheck(r)
    expect(inspect.mock.calls[0][0]).toEqual({ names: [A.name, B.name], weights: [1, 0.5], blocks: [BLOCKS, null], mode: 'concat', rank: 64, dtype: 'source' })
    await ad.start(r)
    expect(start.mock.calls[0][0]).toEqual(recipe([{ ...A, blocks: BLOCKS }, B]))
    await ad.precheck(ad.validate(recipe([A, B])))
    expect(inspect.mock.calls[1][0]).toStrictEqual({ names: [A.name, B.name], weights: [1, 0.5], mode: 'concat', rank: 64, dtype: 'source' })
  })
})

const job = (r: LoraMergeRecipe): LoraMergeJob => ({ id: 'j1', recipe: r, status: 'done', createdAt: 1, finishedAt: 2, progress: null, error: null, output: null })

describe('History', () => {
  it('keeps the strengths in its file and gives them back to the form', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-hist-blocks-'))
    try {
      const r = recipe([{ ...A, blocks: BLOCKS }, B])
      await new HistoryStore({ dir }).record({ kind: 'loraMerge', job: job(r) })
      const [e] = await new HistoryStore({ dir }).list()
      expect(e.job).toMatchObject({ recipe: r })
      const rows = loraRowsFromRecipe((e.job as LoraMergeJob).recipe)
      expect(rows).toEqual([{ ...A, blocks: BLOCKS }, B])
      expect(buildRecipe(rows, r)).toEqual(r)
    } finally {
      rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  })
  it('gives one LoRA with strengths just its row, and leaves bad ones for the check to refuse', () => {
    expect(loraRowsFromRecipe(recipe([{ ...A, blocks: BLOCKS }]))).toHaveLength(1)
    expect(loraRowsFromRecipe(recipe([A]))).toHaveLength(2)
    expect(loraRowsFromRecipe(recipe([A, B]))).toStrictEqual([A, B])
    const bad = loraRowsFromRecipe(recipe([{ ...A, blocks: { other: 'x' } }, { ...B, blocks: polluted }]))
    expect(buildInspectRequest(bad, recipe([])).blocks!.map((b) => loraBlocksProblem(b) !== null)).toEqual([true, true])
  })
  it('names a re-weight', () => {
    const entry = (r: LoraMergeRecipe): HistoryEntry => ({ kind: 'loraMerge', job: job(r) })
    expect(entryKindLabel(entry(recipe([{ ...A, blocks: BLOCKS }])))).toBe('LoRA re-weight')
    expect(entryKindLabel(entry(recipe([{ ...A, blocks: BLOCKS }], { mode: 'shrink' })))).toBe('LoRA shrink')
    expect(entryKindLabel(entry(recipe([{ ...A, blocks: BLOCKS }, B])))).toBe('LoRA merge')
    expect(entrySummary(entry(recipe([{ ...A, blocks: BLOCKS }])))).toBe('Re-weight a (2 blocks changed)')
    expect(recipeSummary(recipe([{ ...B, blocks: { other: 0 } }]))).toBe('Re-weight b (weight 0.5, 1 block changed)')
    expect(recipeSummary(recipe([{ ...A, blocks: BLOCKS }], { mode: 'shrink', rank: 8 }))).toBe('Shrink a to rank 8 (2 blocks changed)')
    expect(recipeSummary(recipe([{ ...A, blocks: BLOCKS }, B]))).toBe('a × 1 with 2 blocks changed, b × 0.5 (every rank kept)')
    expect(recipeSummary(recipe([A, B]))).toBe('a × 1, b × 0.5 (every rank kept)')
  })
})

describe('the form', () => {
  const rows: LoraRow[] = [{ ...A }, { ...B }]
  it('sets, clears and counts strengths of one row', () => {
    const one = setRowBlocks(rows, 1, ['blocks.1', 'blocks.2'], 0.5)
    expect(one).toStrictEqual([A, { ...B, blocks: { 'blocks.1': 0.5, 'blocks.2': 0.5 } }])
    expect(changedBlockCount(one[1])).toBe(2)
    expect([rowBlockValue(one[1], 'blocks.1'), rowBlockValue(one[1], 'blocks.3'), rowBlockValue(one[1], 'constructor')]).toEqual([0.5, 1, 1])
    // Back to 1 is the same as never set.
    expect(setRowBlocks(one, 1, ['blocks.1', 'blocks.2'], 1)).toStrictEqual(rows)
    expect(resetRowBlocks(one, 1)).toStrictEqual(rows)
    expect(resetRowBlocks(rows, 1)).toBe(rows)
    expect(setRowBlocks(rows, 0, ['blocks.1'], 99)[0].blocks).toEqual({ 'blocks.1': 10 })
    expect(setRowBlocks(rows, 0, ['blocks.1'], NaN)).toBe(rows)
  })
  it('another LoRA in the row clears them; moving the row or changing its weight does not', () => {
    const set = setRowBlocks(rows, 0, ['blocks.1'], 0)
    expect(setRow(set, 0, { name: 'c.safetensors' })[0]).toStrictEqual({ name: 'c.safetensors', weight: 1 })
    expect(setRow(set, 0, { name: A.name })[0].blocks).toEqual({ 'blocks.1': 0 })
    expect(setRow(set, 0, { weight: 2 })[0].blocks).toEqual({ 'blocks.1': 0 })
    expect(moveRow(set, 0, 1)[1].blocks).toEqual({ 'blocks.1': 0 })
  })
  it('sends them, and nothing extra when there are none', () => {
    const set = [{ name: '', weight: 1 }, ...setRowBlocks(rows, 1, ['blocks.1'], 0)]
    const opts = { mode: 'concat', rank: 64, dtype: 'source', outputName: 'm' } as const
    expect(buildRecipe(set, opts)).toStrictEqual(recipe([A, { ...B, blocks: { 'blocks.1': 0 } }]))
    expect(buildInspectRequest(set, opts).blocks).toEqual([null, { 'blocks.1': 0 }])
    expect(JSON.stringify(buildRecipe([{ ...A, blocks: { other: 1 } }, B], opts))).toBe(JSON.stringify(recipe([A, B])))
    expect('blocks' in buildInspectRequest(rows, opts)).toBe(false)
    expect(rankTableKey(set)).not.toBe(rankTableKey(rows))
    expect(rankTableKey([{ ...A, blocks: { x_blocks: 0, other: 2 } }])).toBe(rankTableKey([{ ...A, blocks: { other: 2, x_blocks: 0 } }]))
    expect(rankTableKey([{ ...A, blocks: { other: 1 } }])).toBe(rankTableKey([A]))
  })
  it('lets one LoRA be merged and names the file after it', () => {
    const ok: LoraMergeCheck = { inputs: [], problems: [], warnings: [], totalModules: 1, sharedModules: 0, outputRank: null, estimatedBytes: null }
    const state = { check: ok, checking: false, checkError: null, jobs: [], starting: false, outputName: 'x', mode: 'concat' as const }
    const one = [{ ...A, blocks: { other: 0 } }]
    expect(loraMergeBlockReason({ ...state, rows: one })).toBeNull()
    expect(loraMergeBlockReason({ ...state, rows: [{ ...A, blocks: { other: 1 } }] })).toBe('Pick at least two LoRAs.')
    expect(loraMergeBlockReason({ ...state, rows: [...one, { name: '', weight: 1 }] })).toBe('Pick a LoRA in every row or remove the empty ones.')
    expect(suggestLoraOutputName(one, { mode: 'concat', rank: 8 })).toBe('a_blocks')
    expect(suggestLoraOutputName(one, { mode: 'shrink', rank: 8 })).toBe('a_r8')
    expect(suggestLoraOutputName([...one, B], { mode: 'concat', rank: 8 })).toBe('a_b')
  })
  it('groups the blocks of one input by family', () => {
    const block = (key: string, inputs: number[]): LoraMergeBlock => ({ key, label: blockLabel(key), layers: 3, inputs })
    const all = [block('text_encoder', [0]), block('down_blocks.0.1', [0, 1]), block('down_blocks.1', [1]), block('mid_block', [1])]
    expect(blockFamilies(all, 1)).toEqual([
      { id: 'down_blocks', label: 'Down blocks', blocks: [{ key: 'down_blocks.0.1', label: 'Down blocks 0.1', short: '0.1', layers: 3 }, { key: 'down_blocks.1', label: 'Down blocks 1', short: '1', layers: 3 }] },
      { id: 'mid_block', label: 'Middle block', blocks: [{ key: 'mid_block', label: 'Middle block', short: 'Middle block', layers: 3 }] }
    ])
    expect(blockFamilies(undefined, 0)).toEqual([])
  })
})

// ---------- stores, with a mocked window.rulz ----------

const invoke = vi.fn()
const RENDERER = resolve(__dirname, '../src/renderer/src')
async function freshStores() {
  vi.resetModules()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: { invoke, on: () => () => undefined },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
  // Not a literal path: the stores need DOM types, which this file is not checked with.
  const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
  return { useLoraMerge: (await load('stores/loraMerge.ts')).useLoraMerge, useHistory: (await load('stores/history.ts')).useHistory }
}
const calls = (ch: string): any[] => invoke.mock.calls.filter((c) => c[0] === ch).map((c) => c[1]) // eslint-disable-line @typescript-eslint/no-explicit-any

describe('the stores', () => {
  const okCheck = { inputs: [], problems: [], warnings: [], totalModules: 1, sharedModules: 0, outputRank: null, estimatedBytes: 1, blocks: [] }
  beforeEach(() => vi.clearAllMocks())
  const answer = (): void => {
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'loraMerge:inspect') return okCheck
      if (ch === 'loraMerge:start') return job(recipe([]))
      if (ch === 'loraMerge:rankTable') return { rows: [], layers: 1, maxRank: 4 }
      return []
    })
  }

  it('a changed strength checks again, follows the name and drops the rank table', async () => {
    const { useLoraMerge } = await freshStores()
    answer()
    useLoraMerge.setState({ rows: [{ ...A }] })
    await useLoraMerge.getState().computeRankTable()
    expect(calls('loraMerge:rankTable')[0]).not.toHaveProperty('blocks')
    expect(useLoraMerge.getState().rankTable.status).toBe('done')
    useLoraMerge.setState({ check: okCheck })
    useLoraMerge.getState().patchRows((r: LoraRow[]) => setRowBlocks(r, 0, ['blocks.1'], 0))
    // The answer stays on screen until the new one comes, so the list of blocks does not vanish while it is used.
    expect(useLoraMerge.getState()).toMatchObject({ outputName: 'a_blocks', checking: true, check: okCheck, rankTable: { status: 'idle' } })
    await vi.waitFor(() => expect(useLoraMerge.getState().checking).toBe(false), 3000)
    expect(calls('loraMerge:inspect').at(-1)).toMatchObject({ names: [A.name], blocks: [{ 'blocks.1': 0 }] })
    await useLoraMerge.getState().computeRankTable()
    expect(calls('loraMerge:rankTable')[1]).toMatchObject({ blocks: [{ 'blocks.1': 0 }] })
    await useLoraMerge.getState().start()
    expect(calls('loraMerge:start')[0].inputs).toEqual([{ ...A, blocks: { 'blocks.1': 0 } }])
  })

  it('Re-run of a one-LoRA re-weight and of a merge starts with the saved strengths', async () => {
    for (const r of [recipe([{ ...A, blocks: BLOCKS }], { outputName: 'a_blocks' }), recipe([{ ...A, blocks: BLOCKS }, B])]) {
      const { useHistory } = await freshStores()
      answer()
      await useHistory.getState().rerun({ kind: 'loraMerge', job: job(r) })
      expect(toast.error).not.toHaveBeenCalled()
      expect(calls('loraMerge:inspect').at(-1).blocks[0]).toEqual(BLOCKS)
      expect(calls('loraMerge:start')).toEqual([r])
    }
  })
})
