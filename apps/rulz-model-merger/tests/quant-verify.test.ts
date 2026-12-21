import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DEFAULT_VERIFY, type QuantVerifyRequest } from '@shared/quant'
import {
  buildDeleteVerifyFilesScript,
  buildLinkScript,
  buildListSidecarsScript,
  buildLpipsInstallScript,
  buildRefSizeScript,
  buildUpToDateScript,
  buildVerifyCleanupScript,
  buildVerifyJobJson,
  imageFileName,
  mapVerifyJson,
  parseSidecar,
  parseSidecarList,
  parseUpToDate,
  parseVerifyLine,
  referenceFileName,
  resultImages,
  safeLinkName,
  safeOutputName,
  validateVerifyRequest,
  verifyImages,
  verifyJobName
} from '../src/main/quant/verify'

const RUN = '/home/jeff/.rulz-model-merger/quant/q-test-1'
const SETTINGS = { ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python' }
const SHA = 'a'.repeat(64)

const req = (over: Partial<QuantVerifyRequest> = {}): QuantVerifyRequest => ({
  ...DEFAULT_VERIFY,
  target: 'quantized/x_int8.safetensors',
  workflowPath: 'C:\\w\\flow.json',
  prompts: ['a fox'],
  seeds: [11, 12],
  device: { kind: 'gpu', index: 0 },
  ...over
})

describe('validateVerifyRequest', () => {
  it('accepts a good request', () => {
    expect(validateVerifyRequest(req())).toEqual([])
    expect(validateVerifyRequest(req({ device: { kind: 'cpu' }, maxRamGb: 40, minFreeRamGb: 4, memCapGb: null }))).toEqual([])
  })
  it('says what is wrong, in plain sentences', () => {
    const bad = (over: Partial<QuantVerifyRequest>): string => validateVerifyRequest(req(over)).join(' | ')
    expect(bad({ target: '' })).toMatch(/Choose the quantized file/)
    expect(bad({ target: 'x.ckpt' })).toMatch(/\.safetensors/)
    expect(bad({ workflowPath: ' ' })).toMatch(/workflow file/)
    expect(bad({ prompts: [] })).toMatch(/1 to 8 prompts/)
    expect(bad({ prompts: ['a', ' '] })).toMatch(/Every prompt/)
    expect(bad({ seeds: [] })).toMatch(/1 to 8 seeds/)
    expect(bad({ seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9] })).toMatch(/1 to 8 seeds/)
    expect(bad({ seeds: [-1] })).toMatch(/whole numbers/)
    expect(bad({ seeds: [1.5] })).toMatch(/whole numbers/)
    expect(bad({ seeds: [2 ** 53] })).toMatch(/whole numbers/)
    expect(bad({ steps: 0 })).toMatch(/Steps/)
    expect(bad({ steps: 201 })).toMatch(/Steps/)
    expect(bad({ referenceInt8: 'yes' as never })).toMatch(/reference/)
    expect(bad({ device: { kind: 'gpu', index: -1 } })).toMatch(/GPU or the CPU/)
    expect(bad({ device: null as never })).toMatch(/GPU or the CPU/)
    expect(bad({ maxRamGb: 0 })).toMatch(/RAM limit/)
    expect(bad({ memCapGb: 99999 })).toMatch(/memory cap/)
    expect(bad({ confirmed: [1] as never })).toMatch(/confirmations/)
    expect(validateVerifyRequest(null as never)).toEqual(['No verification was given.'])
  })
  it('counts the images: seeds times original, target and the optional reference', () => {
    expect(verifyImages(req())).toBe(6)
    expect(verifyImages(req({ referenceInt8: false }))).toBe(4)
    expect(verifyImages({ seeds: [], referenceInt8: true })).toBe(0)
  })
})

describe('sidecar', () => {
  const good = {
    app: 'RulZ Model Merger',
    kind: 'mix-quantize',
    recipe: { source: 'sub/x.safetensors', format: 'mix', outputName: 'x_mix' },
    mix: { reportId: 'r', mixId: 'm', mixName: 'Small', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } },
    sourceSha256: SHA.toUpperCase(),
    mqoRecipe: { kind: 'recipe', output_name: 'x_mix.safetensors' }
  }
  it('reads what a verification needs', () => {
    const p = parseSidecar(JSON.stringify(good))
    expect(p).toMatchObject({ source: 'sub/x.safetensors', sourceSha256: SHA, outputName: 'x_mix.safetensors', label: 'mix: Small' })
    const q = parseSidecar(JSON.stringify({ ...good, kind: 'quick-quantize', recipe: { source: 'x.safetensors', format: 'nvfp4', outputName: 'x' } }))
    expect(q).toMatchObject({ label: 'nvfp4' })
    expect(parseSidecar(`\ufeff${JSON.stringify(good)}`)).toMatchObject({ source: 'sub/x.safetensors' })
  })
  it('refuses a file this app did not write or one that cannot be used', () => {
    const err = (v: unknown): string => (parseSidecar(typeof v === 'string' ? v : JSON.stringify(v)) as { error: string }).error
    expect(err('{ nope')).toMatch(/not valid JSON/)
    expect(err({ ...good, app: 'other' })).toMatch(/not written by this app/)
    expect(err({ ...good, mqoRecipe: null })).toMatch(/no mqo recipe/)
    expect(err({ ...good, mqoRecipe: [] })).toMatch(/no mqo recipe/)
    expect(err({ ...good, recipe: {} })).toMatch(/which model/)
    expect(err({ ...good, sourceSha256: 'abc' })).toMatch(/checksum/)
    expect(err({ ...good, kind: 'other' })).toMatch(/unknown kind/)
    for (const name of ['', '../x.safetensors', 'a/b.safetensors', '.hidden', 'a\\b', 'a\nb', 7]) {
      expect(err({ ...good, mqoRecipe: { output_name: name } })).toMatch(/output file/)
    }
  })
  it('safeOutputName: plain names only', () => {
    expect(safeOutputName('x_int8.safetensors')).toBe(true)
    expect(safeOutputName('my model v2.safetensors')).toBe(true)
    // only the names this app gives its outputs: no brackets, always .safetensors
    for (const n of ['my model (v2).safetensors', 'model.sha256.json.tmp', 'x.partial']) expect(safeOutputName(n)).toBe(false)
    expect(safeLinkName('x_mqo_all_int8_convrot.safetensors')).toBe(false)
    expect(safeLinkName('X_MQO_ALL_INT8_CONVROT.safetensors')).toBe(false) // the same name on Windows
    expect(safeLinkName('x_int8.safetensors')).toBe(true)
    // Windows device names with any extension are refused (fix round item 7); ':' and a trailing dot or space never pass.
    for (const bad of ['con.safetensors', 'NUL.safetensors', 'aux.x.safetensors', 'COM1.safetensors', 'lpt9.safetensors', 'prn.safetensors', 'x.safetensors:s', 'x .safetensors.']) {
      expect(safeLinkName(bad), bad).toBe(false)
    }
    for (const good of ['console.safetensors', 'com10.safetensors', 'nul_x.safetensors']) expect(safeLinkName(good), good).toBe(true)
    for (const n of ['', '.x', 'a/b', 'a\\b', 'a\0b', 'a\tb', 'x'.repeat(201), null, 3]) expect(safeOutputName(n)).toBe(false)
  })
  it("names mqo's reference file after the source's stem", () => {
    expect(referenceFileName('x.safetensors')).toBe('x_mqo_all_int8_convrot.safetensors')
    expect(referenceFileName('sub/flux 2.dev.safetensors')).toBe('flux 2.dev_mqo_all_int8_convrot.safetensors')
    expect(referenceFileName('noext')).toBe('noext_mqo_all_int8_convrot.safetensors')
    expect(referenceFileName('x.safetensors', 'nvfp4')).toBe('x_mqo_all_nvfp4.safetensors')
  })
})

describe('job.json', () => {
  const parts = { name: 'verify-x', modelPath: '/m/x.safetensors', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/home/jeff/ComfyUI', lpips: true }
  it('is an mqo/1 job with the verify block and the run folder as output', () => {
    expect(buildVerifyJobJson(req(), parts, false)).toEqual({
      schema: 'mqo/1',
      kind: 'job',
      name: 'verify-x',
      target: 'local',
      model: { source: '/m/x.safetensors' },
      workflow: 'workflow.json',
      extra_files: [],
      model_node: '1',
      calibration: { prompts: ['a fox'], steps: 8 },
      verify: { enabled: true, seeds: [11, 12], lpips: true, references: ['int8_convrot'] },
      output: { dir: RUN },
      // Old: no max_ram_gb (the default memory cap of 48 GiB went to systemd-run). Now the cap goes to the engine's guard.
      local: { comfy_root: '/home/jeff/ComfyUI', load_custom_nodes: false, cuda_device: 0, max_ram_gb: 48 }
    })
  })
  it('the memory cap and Max RAM: the smaller one is the engine guard limit; none set = the guard default', () => {
    const local = (over: Partial<QuantVerifyRequest>) => (buildVerifyJobJson(req(over), parts, false) as { local: Record<string, unknown> }).local
    expect(local({ maxRamGb: 40, memCapGb: 48 }).max_ram_gb).toBe(40)
    expect(local({ maxRamGb: 64, memCapGb: 48 }).max_ram_gb).toBe(48)
    expect(local({ maxRamGb: null, memCapGb: 30 }).max_ram_gb).toBe(30)
    expect(local({ maxRamGb: null, memCapGb: null })).not.toHaveProperty('max_ram_gb')
  })
  it('has no reference without the option, no cuda_device on the cpu, and the ram limits when set', () => {
    const j = buildVerifyJobJson(req({ referenceInt8: false, device: { kind: 'cpu' }, maxRamGb: 40, minFreeRamGb: 3 }), { ...parts, lpips: false }, true) as Record<string, Record<string, unknown>>
    expect(j.verify).toEqual({ enabled: true, seeds: [11, 12], lpips: false, references: [] })
    expect(j.local).toEqual({ comfy_root: '/home/jeff/ComfyUI', load_custom_nodes: true, max_ram_gb: 40, min_free_ram_gb: 3 })
    // no model_dir: mqo then puts the target at <run folder>/<output_name>, where the link is
    expect(j.output).toEqual({ dir: RUN })
  })
  it('names the job from the target file', () => {
    expect(verifyJobName('quantized/My Model (v2).safetensors')).toBe('verify-My-Model-v2')
    expect(verifyJobName('x.safetensors')).toBe('verify-x')
  })
})

describe('scripts', () => {
  it('lists the sidecars of files below diffusion_models, following links', () => {
    const s = buildListSidecarsScript('/home/jeff/ComfyUI/models/')
    expect(s).toContain("cd '/home/jeff/ComfyUI/models/diffusion_models'")
    expect(s).toContain('find -L .')
    expect(s).toContain('[ -f "$f.recipe.json" ]')
    expect(parseSidecarList('RULZ_SIDECAR|b/Z.safetensors\r\nRULZ_SIDECAR|a.safetensors\nRULZ_SIDECAR|../x.safetensors\nRULZ_SIDECAR|c.txt\nnoise\nRULZ_SIDECAR|a.safetensors\n')).toEqual(['a.safetensors', 'b/Z.safetensors'])
  })

  it('the link script makes one relative link in the run folder to an absolute target, and refuses bad names', () => {
    const s = buildLinkScript(RUN, 'x_int8.safetensors', '/m/diffusion_models/quantized/x_int8.safetensors')
    expect(s).toContain(`cd -- '${RUN}'`)
    expect(s).toContain("ln -s -- '/m/diffusion_models/quantized/x_int8.safetensors' 'x_int8.safetensors'")
    expect(s).toContain('already has a file named that')
    expect(s).not.toMatch(/rm /)
    expect(() => buildLinkScript('/home/jeff/models', 'x.safetensors', '/m/x.safetensors')).toThrow(/run folder/)
    expect(() => buildLinkScript(RUN, '../x.safetensors', '/m/x.safetensors')).toThrow(/output name/)
    expect(() => buildLinkScript(RUN, '.x.safetensors', '/m/x.safetensors')).toThrow(/output name/)
    expect(() => buildLinkScript(RUN, 'a/x.safetensors', '/m/x.safetensors')).toThrow(/output name/)
    expect(() => buildLinkScript(RUN, 'x.safetensors', 'relative/x.safetensors')).toThrow(/target path/)
  })

  it("the up-to-date script asks mqo's own check on the CPU and imports nothing else", () => {
    const s = buildUpToDateScript(SETTINGS, { runDir: RUN, installDir: '/i/abc', linkName: 'x_int8.safetensors', modelSha: SHA })
    expect(s).toContain('export CUDA_VISIBLE_DEVICES=\n')
    expect(s).toContain("export PYTHONPATH='/i/abc'")
    expect(s).toContain(`export RULZ_LINK='${RUN}/x_int8.safetensors'`)
    expect(s).toContain(`export RULZ_SHA='${SHA}'`)
    expect(s).toContain('pipeline._up_to_date(')
    expect(s).toContain("<<'RULZ_PY'")
    expect(() => buildUpToDateScript(SETTINGS, { runDir: RUN, installDir: '/i', linkName: 'x.safetensors', modelSha: "a'; rm -rf /" })).toThrow()
    expect(parseUpToDate('RULZ_UPTODATE=1\n')).toBe(true)
    expect(parseUpToDate('RULZ_UPTODATE=0\n')).toBe(false)
    expect(parseUpToDate('RULZ_UPTODATE=?\nRULZ_UPTODATE_WHY=x\n')).toBeNull()
    expect(parseUpToDate('')).toBeNull()
  })

  it('the delete script removes the reference and a link only, after the physical-path check', () => {
    const s = buildDeleteVerifyFilesScript(RUN, 'x_mqo_all_int8_convrot.safetensors', 'x_int8.safetensors')
    const real = s.indexOf('REAL="$(cd -P -- "$RUN"')
    const refuse = s.indexOf('if [ "$REAL" != "$RUN" ]')
    const rmRef = s.indexOf('rm -f -- "$R"')
    const isLink = s.indexOf('if [ -L "$L" ]; then rm -- "$L"')
    expect(real).toBeGreaterThan(-1)
    expect(refuse).toBeGreaterThan(real)
    expect(rmRef).toBeGreaterThan(refuse)
    expect(isLink).toBeGreaterThan(rmRef)
    expect(s).toContain('if [ -L "$R" ]')
    expect(s).not.toMatch(/rm -r|-rf|\*/)
    expect(buildDeleteVerifyFilesScript(RUN, 'r.safetensors', null)).not.toContain('"$L"')
    expect(() => buildDeleteVerifyFilesScript('/home/jeff/x', 'r.safetensors', null)).toThrow(/run folder/)
    expect(() => buildDeleteVerifyFilesScript(RUN, '../r.safetensors', null)).toThrow(/file name/)
    expect(() => buildDeleteVerifyFilesScript(RUN, 'r.safetensors', '../l')).toThrow(/output name/)
  })

  it('the size and cleanup scripts only touch plain files in the run folder', () => {
    const size = buildRefSizeScript(RUN, 'r.safetensors')
    expect(size).toContain('[ ! -L "$F" ]')
    expect(() => buildRefSizeScript(RUN, 'a/b')).toThrow()
    const clean = buildVerifyCleanupScript(RUN, ['x.safetensors', 'r.safetensors'])
    expect(clean).toContain("'x.safetensors.partial'")
    expect(clean).toContain("'r.safetensors.partial'")
    expect(clean).not.toMatch(/-rf|\*/)
    expect(() => buildVerifyCleanupScript(RUN, ['../x'])).toThrow()
    expect(() => buildVerifyCleanupScript('/x', ['x'])).toThrow()
  })

  it('the lpips script installs lpips and nothing else', () => {
    const s = buildLpipsInstallScript(SETTINGS)
    const exec = s.split('\n').find((l) => l.startsWith('exec '))
    expect(exec).toBe(`exec "$RULZ_COMFY"/'venv/bin/python' -m pip install lpips`)
    expect(s).not.toMatch(/sudo|apt|--upgrade|-U\b|torch|requirements/)
  })
})

describe('progress lines', () => {
  it('reads the three kinds of line mqo prints', () => {
    expect(parseVerifyLine('[mqo] quantized 20/300 layers')).toEqual({ stage: 'reference', done: 20, total: 300 })
    expect(parseVerifyLine('[mqo] verify int8_convrot seed=12')).toEqual({ stage: 'render', tag: 'int8_convrot', seed: 12 })
    expect(parseVerifyLine('[mqo] wrote /r/x.safetensors (5000 bytes)')).toEqual({ stage: 'wrote', path: '/r/x.safetensors' })
    expect(parseVerifyLine('[mqo] wrote /r/with space.safetensors (5000 bytes)\r')).toEqual({ stage: 'wrote', path: '/r/with space.safetensors' })
    expect(parseVerifyLine('[mqo] wrote /r/verify.json')).toBeNull()
    expect(parseVerifyLine('[mqo] calibration run 1/3 seed=1')).toBeNull()
    expect(parseVerifyLine('hello')).toBeNull()
  })
})

describe('verify.json mapping', () => {
  const labels = { original: 'Original', target: 'int8_convrot' }
  const base = (): Record<string, unknown> => ({
    kind: 'verify',
    model_bytes: 5,
    speed: { baseline_step_ms: 10, mixed_step_ms: 6, peak_vram_bytes: { bf16: 1, mixed: null }, sampling_vram: { bf16: { diffusion_bytes: 2, offloaded_bytes: 0 }, mixed: null } },
    samples: [{ seed: 3, prompt: 'p', baseline: 'verify/3_bf16.png', mixed: 'verify/3_mix.png', ssim: 0.9, lpips: null }],
    mean: { ssim: 0.9, lpips: null }
  })
  it('keeps unknowns as null and works without references or original_bytes (old files)', () => {
    const r = mapVerifyJson(JSON.stringify(base()), labels)
    expect(r.reference).toBeNull()
    expect(r.original).toMatchObject({ bytes: null, stepMs: 10, peakVramBytes: 1, samplingVramBytes: 2, offloadedBytes: 0 })
    expect(r.target).toMatchObject({ bytes: 5, stepMs: 6, peakVramBytes: null, samplingVramBytes: null, offloadedBytes: null, meanSsim: 0.9, meanLpips: null })
    expect(r.samples[0]).toMatchObject({ seed: 3, reference: null, referenceSsim: null, lpips: null })
    expect(r.notes).toEqual([])
    expect(resultImages(r).sort()).toEqual(['3_bf16.png', '3_mix.png'])
  })
  it('refuses anything that is not a verification result or names a path outside verify/', () => {
    expect(() => mapVerifyJson('{ x', labels)).toThrow(/not valid JSON/)
    expect(() => mapVerifyJson(JSON.stringify({ kind: 'report' }), labels)).toThrow(/not a verification result/)
    for (const bad of ['verify/../x.png', '../verify/x.png', 'verify/sub/x.png', '/etc/x.png', 'verify/x.jpg', 'verify/.x.png', 'verify/a b.png', 'C:\\x.png', 7]) {
      const j = base()
      ;(j.samples as Array<Record<string, unknown>>)[0].mixed = bad
      expect(() => mapVerifyJson(JSON.stringify(j), labels), String(bad)).toThrow(/outside the verify folder/)
    }
    const j = base()
    j.references = [{ format: 'int8_convrot', samples: [{ image: 'verify/../x.png' }] }]
    expect(() => mapVerifyJson(JSON.stringify(j), labels)).toThrow(/outside the verify folder/)
    expect(imageFileName('verify/11_int8_convrot.png')).toBe('11_int8_convrot.png')
    expect(imageFileName('verify/11_0_bf16.png')).toBe('11_0_bf16.png')
  })
})
