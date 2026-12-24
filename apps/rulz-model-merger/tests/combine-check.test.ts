import { describe, expect, it } from 'vitest'
import { combineMemoryProblem, DEFAULT_COMBINE_RECIPE, type CombineCheck, type CombineInspectRequest } from '@shared/combine'
import { DEFAULT_SETTINGS } from '@shared/types'
import { checkCombine, ramNeeded, type CombineSource } from '../src/main/combine/check'
import { planCombine, type CombinePlan } from '../src/main/combine/plan'
import { buildCombineSpec, combineMetadata, parseCombineLine, parseSummary } from '../src/main/combine/scripts'
import { describeModelFile } from '../src/main/merge/inspect'
import type { SafetensorsHeader } from '../src/main/models/safetensors'

const GIB = 1024 ** 3
type Shapes = Record<string, [string, number[]]>

function header(tensors: Shapes): SafetensorsHeader {
  const out: SafetensorsHeader = { tensors: {}, metadata: {}, headerBytes: 100, fileBytes: 0, headerSha256: 'x' }
  const size: Record<string, number> = { F64: 8, I64: 8, F32: 4, BF16: 2, F16: 2, I8: 1, U8: 1, F8_E4M3: 1, BOOL: 1 }
  let at = 0
  for (const [k, [dtype, shape]] of Object.entries(tensors)) {
    const n = shape.reduce((x, y) => x * y, 1) * size[dtype]
    out.tensors[k] = { dtype, shape, offsets: [at, at + n] }
    at += n
  }
  out.fileBytes = 108 + at
  return out
}

const model = (over: Shapes = {}, dtype = 'BF16'): SafetensorsHeader =>
  header({ 'blocks.0.weight': [dtype, [4, 4]], 'blocks.1.weight': [dtype, [4, 4]], 'blocks.0.bias': [dtype, [4]], 'final.weight': [dtype, [4, 2]], ...over })
const without = (h: SafetensorsHeader, ...keys: string[]): SafetensorsHeader => ({ ...h, tensors: Object.fromEntries(Object.entries(h.tensors).filter(([k]) => !keys.includes(k))) })
const source = (name: string, h: SafetensorsHeader): CombineSource => ({ info: describeModelFile(name, h), header: h })
const request = (over: Partial<CombineInspectRequest> = {}): CombineInspectRequest => {
  const { outputName: _, ...r } = DEFAULT_COMBINE_RECIPE
  return { ...r, a: 'a', tunes: [{ name: 't1', weight: 0.5 }, { name: 't2', weight: 0.5 }], ...over }
}

interface Files {
  a?: SafetensorsHeader | null
  tunes?: Array<SafetensorsHeader | null>
  names?: string[]
  disk?: number | null
  ram?: number | null
}
function check(over: Partial<CombineInspectRequest> = {}, f: Files = {}): CombineCheck {
  const a = f.a === undefined ? model() : f.a
  const tunes = f.tunes ?? [model(), model()]
  return checkCombine({
    req: request(over),
    a: a && source(f.names?.[0] ?? 'a', a),
    tunes: tunes.map((h, i) => h && source(f.names?.[i + 1] ?? `t${i + 1}`, h)),
    diskFreeBytes: f.disk === undefined ? 100 * GIB : f.disk,
    ramFreeBytes: f.ram === undefined ? 60 * GIB : f.ram
  }).check
}
const combined = (p: CombinePlan): string[] => p.tensors.filter((t) => t.from).map((t) => t.key)

describe('the plan', () => {
  it('combines every real-number layer of a diffusion model, in data order, and copies the rest', () => {
    const a = model({ count: ['I64', [1]], empty: ['F32', [0, 4]], 'betas': ['F32', [1000]], 'vae.x.weight': ['F32', [4, 4]] })
    // Listed in another order than the data.
    a.tensors = Object.fromEntries(Object.entries(a.tensors).reverse())
    const p = planCombine('diffusion', 'combine', a, [model(), model({}, 'F16')])
    expect(p.tensors.map((t) => t.key)).toEqual(['blocks.0.weight', 'blocks.1.weight', 'blocks.0.bias', 'final.weight', 'count', 'empty', 'betas', 'vae.x.weight'])
    expect(combined(p)).toEqual(['blocks.0.weight', 'blocks.1.weight', 'blocks.0.bias', 'final.weight'])
    expect(p.layers).toBe(4)
    expect(p.tunes).toEqual(Array(2).fill({ missing: [], otherShape: [], extra: 0, packed: null, double: null }))
  })

  it("matches layers by ComfyUI's names over prefixes and the norm spelling, and names them so", () => {
    const a = header({ 'model.diffusion_model.x.query_norm.scale': ['BF16', [8]], 'model.diffusion_model.x.weight': ['BF16', [8, 8]] })
    const t = header({ 'x.query_norm.weight': ['F32', [8]], 'x.weight': ['F32', [8, 8]] })
    const p = planCombine('diffusion', 'combine', a, [t, a])
    expect(p.tensors[0]).toEqual({
      key: 'model.diffusion_model.x.query_norm.scale',
      name: 'x.query_norm.weight',
      dtype: 'BF16',
      shape: [8],
      from: ['x.query_norm.weight', 'model.diffusion_model.x.query_norm.scale']
    })
    expect(p.tensors[1]).toMatchObject({ name: 'x.weight', from: ['x.weight', 'model.diffusion_model.x.weight'] })
  })

  const checkpoint = (over: Shapes = {}): SafetensorsHeader =>
    header({
      'model.diffusion_model.x.weight': ['F16', [4, 4]],
      'first_stage_model.decoder.weight': ['F32', [4, 4]],
      'conditioner.embedders.0.transformer.weight': ['F16', [6, 4]],
      'conditioner.embedders.0.transformer.position_ids': ['I64', [1, 77]],
      alphas_cumprod: ['F32', [1000]],
      ...over
    })
  const text = 'conditioner.embedders.0.transformer.weight'
  it('a checkpoint: the text encoder only when asked, never the VAE or schedule tables', () => {
    const both = planCombine('checkpoint', 'combine', checkpoint(), [checkpoint(), checkpoint()])
    expect(combined(both)).toEqual(['model.diffusion_model.x.weight', text])
    expect(both.tensors[2]).toMatchObject({ name: text, from: [text, text] })
    expect(both.textEncoder).toEqual({ use: 'combine' })
    const kept = planCombine('checkpoint', 'a', checkpoint(), [checkpoint(), checkpoint()])
    expect(combined(kept)).toEqual(['model.diffusion_model.x.weight'])
    expect(kept.textEncoder).toEqual({ use: 'none' })
  })
  it('a text encoder that does not fit in every file is kept whole, and says why', () => {
    const other = checkpoint({ [text]: ['F16', [8, 4]] })
    const packed = checkpoint({ [text]: ['F8_E4M3', [6, 4]] })
    const p = planCombine('checkpoint', 'combine', checkpoint(), [without(checkpoint(), text), other, packed])
    expect(p.textEncoder).toEqual({
      use: 'kept',
      because: [
        { file: 1, why: 'missing', tensor: text, detail: `${text} is missing in fine-tune 1` },
        { file: 2, why: 'otherShape', tensor: text, detail: `${text} has the shape [6, 4] in the base model and [8, 4] in fine-tune 2` },
        { file: 3, why: 'packed', tensor: text, detail: `${text} is stored as F16 in the base model and as F8_E4M3 in fine-tune 3` }
      ]
    })
    expect(combined(p)).toEqual(['model.diffusion_model.x.weight'])
    expect(planCombine('checkpoint', 'combine', packed, [checkpoint(), checkpoint()]).textEncoder).toEqual({
      use: 'kept',
      because: [{ file: 0, why: 'packed', tensor: text, detail: `${text} is stored as F8_E4M3 in the base model, which cannot be combined` }]
    })
  })
  it('names the tensor and the types when a whole-number tensor is stored as a float in the base model (position_ids)', () => {
    const pos = 'conditioner.embedders.0.transformer.position_ids'
    const base = checkpoint({ [pos]: ['F16', [1, 77]] })
    const tune = checkpoint()
    const p = planCombine('checkpoint', 'combine', base, [tune, checkpoint({ [pos]: ['F16', [1, 77]] })])
    // The decision is the same as before: the whole text encoder is kept, no text layer is combined.
    expect(p.textEncoder).toEqual({ use: 'kept', because: [{ file: 1, why: 'packed', tensor: pos, detail: `${pos} is stored as F16 in the base model and as I64 in fine-tune 1` }] })
    expect(combined(p)).toEqual(['model.diffusion_model.x.weight'])
    const c = check({ kind: 'checkpoint' }, { a: base, tunes: [tune, base] })
    const warning = c.warnings.find((w) => w.toLowerCase().includes(pos)) as string
    expect(warning).toBe(`Text encoder: ${pos} is stored as F16 in the base model and as I64 in fine-tune 1. The whole text encoder is not combined; the base model's is kept.`)
    expect(warning).not.toContain('not bf16')
  })
  it("the image encoder of a video checkpoint is not a text encoder", () => {
    const image = 'conditioner.embedders.0.open_clip.model.visual.proj.weight'
    const svd = checkpoint({ [image]: ['F16', [4, 4]] })
    expect(combined(planCombine('checkpoint', 'combine', svd, [svd, svd]))).not.toContain(image)
  })
})

describe('the check', () => {
  it('passes matching models, also in different types', () => {
    expect(check({}, { tunes: [model({}, 'F16'), model({}, 'F32')] })).toMatchObject({
      problems: [],
      warnings: [],
      layers: 4,
      estimatedBytes: model().fileBytes,
      ramNeededBytes: ramNeeded(2)
    })
  })

  it('asks for every file', () => {
    expect(check({}, { a: null, tunes: [null, model()] }).problems).toEqual(['Choose the base model.', 'Choose fine-tune 1.'])
    expect(check({ tunes: [{ name: 't1', weight: 1 }] }, { tunes: [model()] }).problems).toEqual(['Choose at least 2 fine-tunes.'])
    const six = Array.from({ length: 6 }, (_, i) => ({ name: `t${i + 1}`, weight: 1 }))
    expect(check({ tunes: six }, { tunes: six.map(() => model()) }).problems).toEqual(['At most 5 fine-tunes can be combined.'])
  })

  it('refuses the same file twice, however its path is written', () => {
    expect(check({}, { names: ['s/a', 't', 's\\a'] }).problems).toEqual(['Fine-tune 2 is the same file as the base model. Choose another model.'])
    expect(check({}, { names: ['a', 's/t', 's//t'] }).problems).toEqual(['Fine-tune 2 is the same file as fine-tune 1. Choose another model.'])
  })

  it('a file that cannot be read', () => {
    const broken: CombineSource = { info: describeModelFile('t1', null, 'no header'), header: null }
    const r = checkCombine({ req: request(), a: source('a', model()), tunes: [broken, source('t2', model())], diskFreeBytes: null, ramFreeBytes: null })
    expect(r.check).toMatchObject({ problems: ['Fine-tune 1 could not be read (no header).'], layers: null, ramNeededBytes: null })
    expect(r.plan).toBeNull()
  })

  it.each([
    ['fp8', { 'blocks.1.weight': ['F8_E4M3', [4, 4]] } as Shapes, 'is fp8.'],
    ['fp64', { 'blocks.1.weight': ['F64', [4, 4]] } as Shapes, 'is f64.'],
    ['int8', { 'blocks.1.weight': ['I8', [4, 4]], 'blocks.1.comfy_quant': ['U8', [10]] } as Shapes, 'is ']
  ])('refuses %s files by name', (_, over, text) => {
    const { problems: tune, warnings } = check({}, { tunes: [model(), model(over)] })
    // Its scales are extra layers, which needs no warning of its own.
    expect(warnings).toEqual([])
    expect(tune).toHaveLength(1)
    expect(tune[0]).toContain(`Fine-tune 2 ${text}`)
    expect(tune[0]).toContain('Only bf16, fp16 and fp32 models can be combined.')
    expect(check({}, { a: model(over) }).problems[0]).toContain(`The base model ${text}`)
  })

  it('another model, a missing layer, another shape, and extra layers', () => {
    const other = header({ 'y.weight': ['BF16', [4, 4]] })
    expect(check({}, { tunes: [model(), other] }).problems).toEqual([expect.stringContaining('The base model and fine-tune 2 look like different model types')])
    const many: Shapes = Object.fromEntries(Array.from({ length: 30 }, (_, i) => [`l.${i}.weight`, ['BF16', [2, 2]]]))
    expect(check({}, { a: model(many), tunes: [without(model(many), 'l.3.weight'), model(many)] }).problems).toEqual(['Fine-tune 1 lacks 1 layer of the base model (l.3.weight).'])
    expect(check({}, { tunes: [model({ 'final.weight': ['BF16', [4, 3]] }), model()] }).problems).toEqual([expect.stringContaining('1 layer with a different shape (for example final.weight)')])
    const extra = check({}, { tunes: [model({ 'new.weight': ['BF16', [2]] }), model()] })
    expect(extra.problems).toEqual([])
    expect(extra.warnings).toEqual(['Fine-tune 1 has 1 layer the base model does not have. It is left out.'])
  })

  it('two keys with one name cannot be matched', () => {
    const double = model({ 'q_norm.scale': ['BF16', [4]], 'q_norm.weight': ['BF16', [4]] })
    expect(check({}, { a: double, tunes: [double, double] }).problems[0]).toContain('two layers that ComfyUI loads under one name (q_norm.weight)')
  })

  it.each([
    [{ keep: 0 }, 'from 1% to 100%'],
    [{ keep: NaN }, 'from 1% to 100%'],
    [{ method: 'dare', drop: 0.96 }, 'from 0% to 95%'],
    [{ method: 'dare', seed: 1.5 }, 'whole number from 0 to 4294967295'],
    [{ method: 'dare', seed: 2 ** 32 }, 'whole number'],
    [{ method: 'slerp' as never }, 'Choose TIES or DARE.'],
    [{ tunes: [{ name: 't1', weight: 0 }, { name: 't2', weight: 1 }] }, 'The weight of fine-tune 1 must be above 0 and at most 2.'],
    [{ tunes: [{ name: 't1', weight: 1 }, { name: 't2', weight: 2.1 }] }, 'The weight of fine-tune 2'],
    [{ tunes: [{ name: 't1', weight: 1e-50 }, { name: 't2', weight: 1 }] }, 'The weight of fine-tune 1']
  ] as Array<[Partial<CombineInspectRequest>, string]>)('refuses the numbers %j', (over, text) => {
    expect(check(over).problems).toEqual([expect.stringContaining(text)])
  })
  it('does not look at the numbers of the other method', () => {
    expect(check({ drop: 7, seed: -1 }).problems).toEqual([])
    expect(check({ method: 'dare', keep: 7 }).problems).toEqual([])
  })

  it('warns about settings that do less or more than expected', () => {
    expect(check({ keep: 1 }).warnings).toEqual([expect.stringContaining('no change is trimmed')])
    expect(check({ method: 'dare', drop: 0 }).warnings).toEqual([expect.stringContaining('the seed has no effect')])
    const weights = (...w: number[]): Partial<CombineInspectRequest> => ({ method: 'dare', tunes: w.map((weight, i) => ({ name: `t${i + 1}`, weight })) })
    expect(check(weights(0.7, 0.8)).warnings).toEqual([expect.stringContaining('your weights add up to 1.5.')])
    expect(check(weights(0.7, 0.2, 0.1), { tunes: [model(), model(), model()] }).warnings).toEqual([])
    expect(check({ ...weights(1, 1), method: 'ties' }).warnings).toEqual([])
  })

  it('a checkpoint says what is kept', () => {
    const cp = (over: Shapes = {}): SafetensorsHeader => header({ 'model.diffusion_model.x.weight': ['F16', [4, 4]], 'cond_stage_model.t.weight': ['F16', [4]], ...over })
    expect(check({ kind: 'checkpoint' }, { a: cp(), tunes: [cp(), cp()] }).warnings).toEqual(["The VAE is not combined; the base model's is kept."])
    const r = check({ kind: 'checkpoint' }, { a: cp(), tunes: [cp(), without(cp(), 'cond_stage_model.t.weight')] })
    expect(r.problems).toEqual([])
    expect(r.warnings[0]).toBe("Text encoder: cond_stage_model.t.weight is missing in fine-tune 2. The whole text encoder is not combined; the base model's is kept.")
  })

  it('disk and memory; unknown numbers never block', () => {
    expect(check({}, { disk: 10 }).problems).toEqual([expect.stringContaining('Free some space.')])
    const need = ramNeeded(2)
    expect(check({}, { ram: need - 1 }).problems).toEqual([combineMemoryProblem(need, need - 1)])
    expect(check({}, { ram: need * 1.1 }).warnings).toEqual([expect.stringContaining('It may fail')])
    expect(check({}, { disk: null, ram: null }).problems).toEqual([])
    expect(ramNeeded(5)).toBeGreaterThan(ramNeeded(2))
  })
})

describe("the script's lines", () => {
  const ok = { bytes: 10, combined: 1, single: 1, unchanged: 0, copied: 2, kinds: 'c-s-' }
  it('are read, and a result that does not add up is none', () => {
    expect(parseCombineLine('RULZ_PROGRESS=5/10')).toEqual({ type: 'progress', done: 5, total: 10 })
    expect(parseCombineLine('RULZ_ERR=No.')).toEqual({ type: 'error', message: 'No.' })
    expect(parseCombineLine(`RULZ_RESULT=${JSON.stringify(ok)}`)).toEqual({ type: 'result', summary: ok })
    expect(parseCombineLine('RULZ_RESULT={')).toEqual({ type: 'result', summary: null })
    expect(parseCombineLine('anything')).toBeNull()
    for (const bad of [null, {}, { ...ok, combined: 2 }, { ...ok, copied: 1 }, { ...ok, bytes: 0 }, { ...ok, kinds: 'c-sx' }, { ...ok, kinds: '' }]) expect(parseSummary(JSON.stringify(bad))).toBeNull()
  })

  it('reads the layers of fine-tunes that hold no numbers, and refuses a list that is not one', () => {
    const nonFinite = [
      { tune: 1, layers: ['a.weight', 'b.weight'] },
      { tune: 3, layers: ['c.weight'] }
    ]
    expect(parseSummary(JSON.stringify({ ...ok, nonFinite }))).toEqual({ ...ok, nonFinite })
    expect(parseSummary(JSON.stringify({ ...ok, nonFinite: [] }))).toEqual({ ...ok, nonFinite: [] })
    for (const bad of [
      {},
      [{ tune: 0, layers: ['a'] }],
      [{ tune: 1.5, layers: ['a'] }],
      [{ tune: 2, layers: ['a'] }, { tune: 1, layers: ['b'] }],
      [{ tune: 1, layers: ['a'] }, { tune: 1, layers: ['b'] }],
      [{ tune: 1, layers: [] }],
      [{ tune: 1, layers: ['a', 'a'] }],
      [{ tune: 1, layers: [''] }],
      [{ tune: 1, layers: 'a' }],
      [null]
    ]) {
      expect(parseSummary(JSON.stringify({ ...ok, nonFinite: bad }))).toBeNull()
    }
  })

  it("keeps the base model's metadata but not what is wrong for the result", () => {
    expect(combineMetadata({ format: 'pt', 'modelspec.title': 'T', 'modelspec.hash_sha256': 'h', sshs_model_hash: 'h', rulz_model_merger: 'old', modelmerger_recipe: 'old', recipe: 'old' }, 'new')).toEqual({
      format: 'pt',
      'modelspec.title': 'T',
      rulz_model_merger: 'new'
    })
  })

  it("runs ComfyUI's Python on the CPU with a memory limit, in the job folder, with plain paths", () => {
    const s = { ...DEFAULT_SETTINGS.ownServer, comfyDir: "C:\\Comfy UI's", python: 'venv\\Scripts\\python.exe' }
    const t = buildCombineSpec(s, { jobDir: "D:\\it's\\job", scriptPath: "D:\\it's\\job\\combine_models.py", jobPath: "D:\\it's\\job\\job.json", memCapBytes: 2 * GIB }, { PATH: 'C:\\x', CUDA_VISIBLE_DEVICES: '0' })
    expect(t.python).toBe("C:\\Comfy UI's\\venv\\Scripts\\python.exe")
    expect(t.args).toEqual(["D:\\it's\\job\\combine_models.py", "D:\\it's\\job\\job.json", "C:\\Comfy UI's"])
    expect(t.cwd).toBe("D:\\it's\\job")
    expect(t.memLimitBytes).toBe(2 * GIB)
    // No GPU (-1), nothing written into ComfyUI's folder.
    expect(t.env).toMatchObject({ PATH: 'C:\\x', CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1' })
    expect(JSON.stringify(t)).not.toMatch(/wsl|bash|nice/i)
  })
})
