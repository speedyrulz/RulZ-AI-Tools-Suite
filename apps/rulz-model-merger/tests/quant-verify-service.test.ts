import { createHash } from 'node:crypto'
import { chmodSync, existsSync, linkSync, lstatSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VERIFY, type QuantRecord, type QuantVerifyJob, type QuantVerifyRequest } from '@shared/quant'
import { QuantService, type QuantServiceDeps } from '../src/main/quant/service'
import { pythonOf } from '../src/main/server/launch'
import { ENGINE_GUARD, GUARD, HELPERS, SHA, engineRun, manifest, putLpips, setupWin, tick, until, type WinFake } from './quant-win-fakes'
import { CTRL_C_EXIT, type FakeHosted } from './fixtures/fakeHosted'

// Verifying on Windows: the quantized file is hard-linked into the run folder, the engine (mqo_run.py through the process
// host, nothing started for real) renders, and the results are stored. The user's model files are only ever read.

const WF_PATH = 'C:\\w\\flow.json'
const TARGET = 'quantized/x_int8.safetensors'
const OUT_NAME = 'x_int8.safetensors'
const REF_NAME = 'x_mqo_all_int8_convrot.safetensors'

const workflow = (): Record<string, unknown> => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'enc.safetensors', type: 'qwen_image', device: 'default' } },
  '4': { class_type: 'CLIPTextEncode', inputs: { text: 'a fox', clip: ['2', 0] } },
  '5': { class_type: 'ConditioningZeroOut', inputs: { conditioning: ['4', 0] } },
  '6': { class_type: 'CFGGuider', inputs: { model: ['1', 0], positive: ['4', 0], negative: ['5', 0], cfg: 1 } },
  '7': { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
  '8': { class_type: 'ManualSigmas', inputs: { sigmas: '1.0, 0.5, 0' } },
  '9': { class_type: 'RandomNoise', inputs: { noise_seed: 1 } },
  '10': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '11': { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['9', 0], guider: ['6', 0], sampler: ['7', 0], sigmas: ['8', 0], latent_image: ['10', 0] } },
  '12': { class_type: 'VAEDecode', inputs: { samples: ['11', 0], vae: ['2', 0] } },
  '13': { class_type: 'SaveImage', inputs: { images: ['12', 0], filename_prefix: 'x' } }
})

const MQO_RECIPE = { schema: 'mqo/1', kind: 'recipe', model: { name: 'x.safetensors', sha256: SHA }, mode: 'reference', default_format: 'bf16', layers: { l0: 'int8_convrot', 'l.1e-05': 'nvfp4' }, output_name: OUT_NAME }

const sidecar = (over: Partial<QuantRecord> = {}): QuantRecord => ({
  app: 'RulZ Model Merger',
  appVersion: '0.9.0',
  kind: 'quick-quantize',
  createdAt: '2026-11-30T10:00:00.000Z',
  recipe: { source: 'x.safetensors', format: 'int8_convrot', outputName: 'x_int8' },
  engineCommit: manifest.commit,
  sourceSha256: SHA,
  mqoRecipe: MQO_RECIPE,
  ...over
})

const verifyJson = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
  schema: 'mqo/1',
  kind: 'verify',
  recipe: { output_name: OUT_NAME, mode: 'reference' },
  model_bytes: 5000,
  original_bytes: 9000,
  speed: {
    baseline_step_ms: 800,
    mixed_step_ms: 500,
    peak_vram_bytes: { bf16: 22, mixed: 14 },
    sampling_vram: {
      bf16: { peak_bytes: 1, working_bytes: 1, weights_bytes: 1, diffusion_bytes: 19, model_bytes: 9000, offloaded_bytes: 0 },
      mixed: { peak_bytes: 1, working_bytes: 1, weights_bytes: 1, diffusion_bytes: 11, model_bytes: 5000, offloaded_bytes: 7 }
    }
  },
  references: [
    {
      format: 'int8_convrot',
      output_name: REF_NAME,
      model_bytes: 6000,
      layers: { int8_convrot: 3 },
      step_ms: 600,
      peak_vram_bytes: 16,
      sampling_vram: { diffusion_bytes: 13, offloaded_bytes: 0 },
      samples: [
        { seed: 11, prompt: 'a fox', image: 'verify/11_int8_convrot.png', ssim: 0.98, lpips: null },
        { seed: 12, prompt: 'a cat', image: 'verify/12_int8_convrot.png', ssim: 0.97, lpips: null }
      ],
      mean: { ssim: 0.975, lpips: null }
    }
  ],
  samples: [
    { seed: 11, prompt: 'a fox', baseline: 'verify/11_bf16.png', mixed: 'verify/11_mix.png', ssim: 0.96, lpips: 0.04 },
    { seed: 12, prompt: 'a cat', baseline: 'verify/12_bf16.png', mixed: 'verify/12_mix.png', ssim: 0.95, lpips: 0.05 }
  ],
  mean: { ssim: 0.955, lpips: 0.045 },
  notes: ['x'],
  ...over
})

interface Fake extends WinFake {
  files: Record<string, string>
  /** The quantized file (models\diffusion_models\quantized\x_int8.safetensors). */
  target: string
  store: string
}

const made: Fake[] = []
afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})

/** The Windows fake with the original (x.safetensors), the quantized file and its sidecar, the text encoder and lpips. */
function setup(over: Partial<QuantServiceDeps> = {}): Fake {
  const files: Record<string, string> = { [WF_PATH]: JSON.stringify(workflow()) }
  const f = setupWin({
    files: ['text_encoders/enc.safetensors'],
    over: {
      readFileText: async (p) => {
        if (p in files) return files[p]
        throw new Error('ENOENT: no such file')
      },
      ...over
    }
  }) as Fake
  f.files = files
  f.target = win32.join(f.models, 'diffusion_models', 'quantized', 'x_int8.safetensors')
  f.store = win32.join(f.tree.dir, 'verify-store')
  // Content of their own, so a change to either would show in its checksum.
  writeFileSync(f.source, Buffer.from('original model bytes '.repeat(200)))
  mkdirSync(win32.dirname(f.target), { recursive: true })
  writeFileSync(f.target, Buffer.from('quantized model bytes '.repeat(100)))
  writeFileSync(`${f.target}.recipe.json`, JSON.stringify(sidecar()))
  putLpips(f)
  made.push(f)
  return f
}

const vreq = (over: Partial<QuantVerifyRequest> = {}): QuantVerifyRequest => ({
  ...DEFAULT_VERIFY,
  target: TARGET,
  workflowPath: WF_PATH,
  prompts: ['a fox', 'a cat'],
  seeds: [11, 12],
  device: { kind: 'gpu', index: 0 },
  ...over
})
const lastV = (f: Fake): QuantVerifyJob => f.verifyJobs[f.verifyJobs.length - 1]
const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)
const runFile = (f: Fake, name: string): string => win32.join(f.runDir, name)
const IMAGES = ['11_bf16', '11_mix', '11_int8_convrot', '12_bf16', '12_mix', '12_int8_convrot']

/** Size, modification time and sha256 of a file: what must not change on the user's model files. */
function fingerprint(path: string): { size: number; mtimeMs: number; sha256: string } {
  const st = statSync(path)
  return { size: st.size, mtimeMs: st.mtimeMs, sha256: createHash('sha256').update(readFileSync(path)).digest('hex') }
}

/** Starts a verification; returns the engine's run (`mqo verify`) once it was started. */
async function toMqo(f: Fake, req = vreq()): Promise<FakeHosted> {
  await f.svc.startVerify(req)
  await until(() => engineRun(f, 'verify') !== null, 'mqo verify')
  return engineRun(f, 'verify')!
}

/** What mqo verify leaves: verify.json, its images and the all-int8 reference file of 6000 bytes. */
function leaveResults(f: Fake, json: Record<string, unknown> = verifyJson(), skip: string[] = []): void {
  mkdirSync(runFile(f, 'verify'), { recursive: true })
  for (const n of IMAGES) if (!skip.includes(n)) writeFileSync(win32.join(runFile(f, 'verify'), `${n}.png`), `png-${n}`)
  writeFileSync(runFile(f, REF_NAME), Buffer.alloc(6000))
  writeFileSync(runFile(f, 'verify.json'), JSON.stringify(json))
}

/** The run ends well: the guard's line and the wrapper's marker, the results, exit 0. */
function finishVerify(f: Fake, h: FakeHosted, json?: Record<string, unknown>, skip?: string[]): void {
  h.err(`${ENGINE_GUARD}\n${GUARD}\n`)
  leaveResults(f, json, skip)
  h.exit(0)
}

/** The run folder's link is the quantized file itself (same volume and file id), and not a symbolic link. */
function isLinkToTarget(f: Fake): boolean {
  const link = runFile(f, OUT_NAME)
  if (!existsSync(link) || lstatSync(link).isSymbolicLink()) return false
  const a = statSync(link, { bigint: true })
  const b = statSync(f.target, { bigint: true })
  return a.dev === b.dev && a.ino === b.ino
}

describe('verifiableFiles', () => {
  it('lists the files with a valid sidecar, sorted', async () => {
    const f = setup()
    const dm = win32.join(f.models, 'diffusion_models')
    mkdirSync(win32.join(dm, 'plain'), { recursive: true })
    writeFileSync(win32.join(dm, 'plain', 'other.safetensors'), '')
    writeFileSync(win32.join(dm, 'plain', 'other.safetensors.recipe.json'), JSON.stringify({ app: 'someone else', mqoRecipe: {} }))
    writeFileSync(win32.join(dm, 'quantized', 'broken.safetensors'), '')
    writeFileSync(win32.join(dm, 'quantized', 'broken.safetensors.recipe.json'), '{ not json')
    writeFileSync(win32.join(dm, 'quantized', 'a_mix.safetensors'), '')
    writeFileSync(win32.join(dm, 'quantized', 'a_mix.safetensors.recipe.json'), JSON.stringify(sidecar()))
    // A sidecar without its model file lists nothing.
    writeFileSync(win32.join(dm, 'quantized', 'gone.safetensors.recipe.json'), JSON.stringify(sidecar()))
    expect(await f.svc.verifiableFiles()).toEqual(['quantized/a_mix.safetensors', TARGET])
    // Old: a `find -L .` script in WSL. Now the folder is walked on Windows.
    expect(f.rentalStarts).toBe(0)
  })
})

describe('checkVerify', () => {
  it('a good request has no issue; it reports the original, what the file is and the image count', async () => {
    const f = setup()
    const c = await f.svc.checkVerify(vreq())
    expect(codes(c)).toEqual([])
    expect(c.source).toBe('x.safetensors')
    expect(c.targetLabel).toBe('int8_convrot')
    expect(c.images).toBe(6)
    expect(c.extraFiles).toEqual([{ comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true }])
    expect((await f.svc.checkVerify(vreq({ referenceInt8: false }))).images).toBe(4)
    // The check starts nothing, hashes nothing and links nothing.
    expect(f.host.runs).toHaveLength(0)
    expect(f.hashCalls).toEqual([])
    expect(f.links).toEqual([])
    expect(existsSync(f.runDir)).toBe(false)
  })

  it('names a mix by its name', async () => {
    const f = setup()
    writeFileSync(`${f.target}.recipe.json`, JSON.stringify(sidecar({ kind: 'mix-quantize', recipe: { source: 'x.safetensors', format: 'mix', outputName: 'x_int8' }, mix: { reportId: 'r', mixId: 'm', mixName: 'Small', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } } })))
    expect((await f.svc.checkVerify(vreq())).targetLabel).toBe('mix: Small')
  })

  it('blocks a file this app did not build, a damaged recipe file, a missing original and a missing target', async () => {
    const f = setup()
    const side = `${f.target}.recipe.json`
    rmSync(side)
    const none = await f.svc.checkVerify(vreq())
    expect(codes(none)).toEqual(['block:no-recipe'])
    expect(none.issues[0].message).toBe('Only files this app built can be verified: x_int8.safetensors has no recipe file.')
    expect(none.source).toBeNull()
    writeFileSync(side, JSON.stringify({ app: 'other', mqoRecipe: {} }))
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:bad-recipe'])
    writeFileSync(side, JSON.stringify(sidecar({ mqoRecipe: { ...MQO_RECIPE, output_name: '../x.safetensors' } })))
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:bad-recipe'])
    writeFileSync(side, JSON.stringify(sidecar()))
    renameSync(f.source, `${f.source}.away`)
    const noSrc = await f.svc.checkVerify(vreq())
    expect(codes(noSrc)).toEqual(['block:source-missing'])
    expect(noSrc.source).toBe('x.safetensors')
    renameSync(`${f.source}.away`, f.source)
    renameSync(f.target, `${f.target}.away`)
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:target-missing'])
  })

  it('blocks an invalid request and a target outside the folder', async () => {
    const f = setup()
    expect(codes(await f.svc.checkVerify(vreq({ seeds: [] })))).toContain('block:invalid-request')
    expect(codes(await f.svc.checkVerify(vreq({ target: '../x.safetensors' })))).toEqual(['block:target'])
    expect(codes(await f.svc.checkVerify(vreq({ workflowPath: 'C:\\gone.json' })))).toEqual(['block:workflow'])
  })

  it('shows the lpips hint, confirms a cpu run and words both for verifying', async () => {
    const f = setup()
    // Old: RULZ_CHK_LPIPS= from a WSL check. Now the app's own lpips folder, read on every check.
    rmSync(f.lpipsDir, { recursive: true, force: true })
    const c = await f.svc.checkVerify(vreq({ device: { kind: 'cpu' } }))
    expect(codes(c)).toEqual(['confirm:cpu-slow', 'info:lpips-missing'])
    expect(c.issues[0].message).toMatch(/^Verifying on the CPU/)
    expect(c.issues[1].message).toBe('LPIPS will be empty: install lpips on the Engine card.')
  })

  it('blocks a card the ComfyUI server on port 8188 uses, before anything is linked or started', async () => {
    const f = setup()
    f.serverStats = { gpuIndexes: [0] }
    const c = await f.svc.checkVerify(vreq())
    expect(codes(c)).toEqual(['block:gpu-comfy-server'])
    expect(c.issues[0].message).toBe('Your ComfyUI server on port 8188 uses this card. Choose another card or the CPU.')
    await expect(f.svc.startVerify(vreq())).rejects.toThrow('Your ComfyUI server on port 8188 uses this card. Choose another card or the CPU.')
    expect(f.links).toEqual([])
    expect(f.host.runs).toHaveLength(0)
    expect(existsSync(f.runDir)).toBe(false)
    f.serverStats = { gpuIndexes: [1] }
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual([])
    const calls = f.serverCalls
    expect(codes(await f.svc.checkVerify(vreq({ device: { kind: 'cpu' } })))).toEqual(['confirm:cpu-slow'])
    expect(f.serverCalls).toBe(calls)
  })

  it('blocks while another run is going', async () => {
    const f = setup()
    const m = await toMqo(f)
    expect(codes(await f.svc.checkVerify(vreq()))).toContain('block:busy')
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/already going/)
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')
  })
})

describe('startVerify', () => {
  it('writes the run folder, links the target, runs mqo verify, maps verify.json and stores the images', async () => {
    const f = setup()
    const job = await f.svc.startVerify(vreq())
    expect(job).toMatchObject({ id: 'q-test-1', kind: 'verify', status: 'running', stage: 'install', runDir: f.runDir, source: 'x.safetensors', targetLabel: 'int8_convrot', referenceBytes: null, result: null })

    const at = (name: string): string => readFileSync(runFile(f, name), 'utf8')
    // recipe.json is the sidecar's mqo recipe, content for content
    expect(JSON.parse(at('recipe.json'))).toEqual(MQO_RECIPE)
    const wf = JSON.parse(at('workflow.json')) as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    expect(wf['13'].class_type).toBe('PreviewImage')
    expect(wf['4'].inputs.text).toBe('a fox')
    const jobJson = JSON.parse(at('job.json'))
    expect(jobJson).toMatchObject({
      schema: 'mqo/1',
      kind: 'job',
      target: 'local',
      model: { source: f.source },
      workflow: 'workflow.json',
      model_node: '1',
      extra_files: [{ comfy_folder: 'text_encoders', name: 'enc.safetensors', source: win32.join(f.models, 'text_encoders', 'enc.safetensors') }],
      calibration: { prompts: ['a fox', 'a cat'], steps: 8 },
      verify: { enabled: true, seeds: [11, 12], lpips: true, references: ['int8_convrot'] },
      output: { dir: f.runDir }
    })
    // Old: systemd-run around mqo. Now the memory cap is the engine guard's limit.
    expect(jobJson.local).toEqual({ comfy_root: f.tree.comfy, cuda_device: 0, load_custom_nodes: false, max_ram_gb: 48 })
    expect(JSON.stringify(jobJson)).not.toMatch(/hf_token|secret|password|api_key/i)
    // Old: `ln -s -- '<target>' '<output name>'` in the run folder. Now a hard link: the same file, not a symbolic link.
    expect(f.links).toEqual([{ from: f.target, to: runFile(f, OUT_NAME) }])
    expect(isLinkToTarget(f)).toBe(true)

    const m = await toMqoStarted(f)
    // Old: `sha256sum -- '<original>'` in WSL. Now the checksum of the original on Windows.
    expect(f.hashCalls).toEqual([f.source])
    expect(lastV(f).stage).toBe('prepare')
    // Old: the bash/python heredoc with RULZ_LINK='<run>/<output name>'. Now engine/win/verify_reuse.py, before mqo.
    expect(f.reuseCalls).toHaveLength(1)
    expect(f.reuseCalls[0].python).toBe(pythonOf(f.tree.settings))
    expect(f.reuseCalls[0].args).toEqual([win32.join(HELPERS, 'verify_reuse.py'), f.runDir, OUT_NAME, SHA, 'recipe.json'])
    expect(f.reuseCalls[0].env.CUDA_VISIBLE_DEVICES).toBe('-1')
    // Old: `cd -- '<run>'`, `-m mqo 'verify' 'job.json' '--recipe' 'recipe.json'` and systemd-run, no CUDA_VISIBLE_DEVICES.
    expect(m.spec.target).toEqual([pythonOf(f.tree.settings), win32.join(HELPERS, 'mqo_run.py'), 'verify', 'job.json', '--recipe', 'recipe.json'])
    expect(m.spec.cwd).toBe(f.runDir)
    expect(m.spec.env?.CUDA_VISIBLE_DEVICES).toBeUndefined()
    expect(m.spec.env?.RULZ_EXPECT_GPU).toBe('NVIDIA GeForce RTX 5090')
    // The card's UUID from nvidia-smi goes along (two cards of one model have the same name).
    expect(m.spec.env?.RULZ_EXPECT_GPU_UUID).toBe('GPU-11111111-2222-3333-4444-555555555555')
    // The app's lpips folder comes last on PYTHONPATH (nothing of ComfyUI's is shadowed).
    const pp = (m.spec.env?.PYTHONPATH ?? '').split(';')
    expect(pp[pp.length - 1]).toBe(f.lpipsDir)

    m.err(`${ENGINE_GUARD}\n${GUARD}\n`)
    m.err('[mqo] quantized 20/300 layers\n')
    await until(() => lastV(f).stage === 'reference', 'reference stage')
    expect(lastV(f).progress).toEqual({ done: 20, total: 300 })
    m.err(`[mqo] wrote ${runFile(f, REF_NAME)} (6000 bytes)\n`)
    m.err('[mqo] verify bf16 seed=11\n')
    await until(() => lastV(f).stage === 'render', 'render stage')
    expect(lastV(f).progress).toEqual({ done: 0, total: 6 })
    m.err('[mqo] verify bf16 seed=12\n[mqo] verify int8_convrot seed=11\n')
    await until(() => lastV(f).progress?.done === 2, 'render 3')
    m.err('[mqo] verify int8_convrot seed=12\n[mqo] verify mix seed=11\n[mqo] verify mix seed=12\n')
    await until(() => lastV(f).progress?.done === 5, 'render 6')
    expect(lastV(f).stage).toBe('render')
    m.err(`[mqo] wrote ${runFile(f, 'verify.json')} (900 bytes)\n`)
    leaveResults(f)
    m.exit(0)
    await until(() => lastV(f).status === 'done', 'done')

    const done = lastV(f)
    expect(done.error).toBeNull()
    expect(done.referenceBytes).toBe(6000)
    expect(done.finishedAt).toBe(1000)
    const r = done.result!
    expect(r.original).toMatchObject({ label: 'Original', bytes: 9000, stepMs: 800, peakVramBytes: 22, samplingVramBytes: 19, offloadedBytes: 0, meanSsim: null, meanLpips: null })
    expect(r.target).toMatchObject({ label: 'int8_convrot', bytes: 5000, stepMs: 500, peakVramBytes: 14, samplingVramBytes: 11, offloadedBytes: 7, meanSsim: 0.955, meanLpips: 0.045 })
    expect(r.reference).toMatchObject({ bytes: 6000, stepMs: 600, peakVramBytes: 16, samplingVramBytes: 13, meanSsim: 0.975, meanLpips: null })
    expect(r.samples[0]).toEqual({ seed: 11, prompt: 'a fox', original: '11_bf16.png', target: '11_mix.png', reference: '11_int8_convrot.png', ssim: 0.96, lpips: 0.04, referenceSsim: 0.98, referenceLpips: null })
    expect(r.notes).toEqual(['x'])

    // images and job.json are in the store; the png bytes are the originals'
    const folder = join(f.store, 'q-test-1')
    expect((await readdir(folder)).sort()).toEqual(['11_bf16.png', '11_int8_convrot.png', '11_mix.png', '12_bf16.png', '12_int8_convrot.png', '12_mix.png', 'job.json'])
    expect((await readFile(join(folder, '11_mix.png'))).toString()).toBe('png-11_mix')
    const stored = JSON.parse(await readFile(join(folder, 'job.json'), 'utf8')) as QuantVerifyJob
    expect(stored).toMatchObject({ id: 'q-test-1', status: 'done', referenceBytes: 6000 })
    expect(stored.result?.samples).toHaveLength(2)
    expect(f.svc.log('q-test-1')).toContain('[mqo] verify mix seed=12')
    expect(existsSync(runFile(f, 'run.log'))).toBe(true)
    // The link went once the engine had ended; the quantized file stays where it was. The reference file stays for re-use.
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
    expect(existsSync(f.target)).toBe(true)
    expect(existsSync(runFile(f, REF_NAME))).toBe(true)
    // a verification is neither a quantize job nor a measurement
    expect(f.svc.jobs()).toHaveLength(0)
    expect(f.svc.measureJobs()).toHaveLength(0)
    expect(f.rentalStarts).toBe(0)
    // and the slot is free again
    expect((await f.svc.checkVerify(vreq())).issues.some((i) => i.code === 'busy')).toBe(false)
  })

  it('refuses a block, an unconfirmed code and a request while busy; the slot is released after a refusal', async () => {
    const f = setup()
    await expect(f.svc.startVerify(vreq({ seeds: [] }))).rejects.toThrow(/seeds/)
    await expect(f.svc.startVerify(vreq({ device: { kind: 'cpu' } }))).rejects.toThrow(/Confirm first: Verifying on the CPU/)
    expect(await f.svc.verifications()).toHaveLength(0)
    rmSync(`${f.target}.recipe.json`)
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/has no recipe file/)
    writeFileSync(`${f.target}.recipe.json`, JSON.stringify(sidecar()))
    expect(f.links).toEqual([])
    const m = await toMqo(f, vreq({ device: { kind: 'cpu' }, confirmed: ['cpu-slow'] }))
    // Old: `export CUDA_VISIBLE_DEVICES=` in the script. Now the CPU run's environment hides every card.
    expect(m.spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(Object.keys(m.spec.env ?? {}).some((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU')).toBe(false)
    await expect(f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/already going/)
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/already going/)
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')
  })

  it('refuses a target on another drive than the run folder (no hard link), leaving nothing behind', async () => {
    // EISDIR: what fs.link gives on FAT/exFAT (as merge/modelFiles.ts treats it).
    for (const code of ['EXDEV', 'EPERM', 'EISDIR']) {
      const f = setup()
      f.linkError = Object.assign(new Error(`${code}: cannot link`), { code })
      await expect(f.svc.startVerify(vreq())).rejects.toThrow(/another drive than the base folder, or its drive does not support hard links/)
      expect(f.links).toHaveLength(1)
      expect(f.host.runs).toHaveLength(0)
      expect(existsSync(runFile(f, 'job.json'))).toBe(false)
      expect(existsSync(runFile(f, 'recipe.json'))).toBe(false)
      expect(existsSync(f.target)).toBe(true)
      expect(f.svc.isBusy()).toBe(false)
    }
    // Any other link error is refused with its own text.
    const g = setup()
    g.linkError = Object.assign(new Error('EACCES: permission denied'), { code: 'EACCES' })
    await expect(g.svc.startVerify(vreq())).rejects.toThrow('The quantized file could not be linked into the run folder: EACCES: permission denied')
  })

  it('stops with a plain message when the original is not the file the target was made from, without starting mqo', async () => {
    const f = setup()
    f.hash = 'c'.repeat(64)
    await f.svc.startVerify(vreq())
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/not the file this one was made from/)
    expect(engineRun(f, 'verify')).toBeNull()
    expect(f.reuseCalls).toEqual([])
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('stops before mqo when mqo says the target does not match its recipe; an unclear answer stops too (fail closed)', async () => {
    const f = setup()
    f.reuseOut = 'RULZ_UPTODATE=0\n'
    await f.svc.startVerify(vreq())
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/does not match the recipe file/)
    expect(engineRun(f, 'verify')).toBeNull()

    for (const out of ['RULZ_UPTODATE=?\nRULZ_UPTODATE_WHY=boom\n', '', 'garbage\n']) {
      const g = setup()
      g.reuseOut = out
      await g.svc.startVerify(vreq())
      await until(() => lastV(g).status === 'error', 'end')
      expect(lastV(g).error).toMatch(/could not confirm/)
      expect(engineRun(g, 'verify')).toBeNull() // mqo never started
    }
    // A check that cannot be run at all stops too.
    const h = setup({
      runPython: async () => {
        throw new Error('python not found')
      }
    })
    await h.svc.startVerify(vreq())
    await until(() => lastV(h).status === 'error', 'end')
    expect(lastV(h).error).toMatch(/could not confirm/)
    expect(engineRun(h, 'verify')).toBeNull()
  })

  it('fails and stops mqo when it writes the target itself; its other wrote lines do not count', async () => {
    const f = setup()
    const m = await toMqo(f)
    m.err(`${GUARD}\n`)
    m.err(`[mqo] wrote ${runFile(f, REF_NAME)} (6000 bytes)\n`)
    m.err('[mqo] verify bf16 seed=11\n')
    await until(() => lastV(f).stage === 'render', 'render')
    expect(lastV(f).status).toBe('running')
    writeFileSync(runFile(f, `${OUT_NAME}.partial`), 'half')
    m.err(`[mqo] wrote ${runFile(f, OUT_NAME)} (5000 bytes)\n`)
    // Old: `kill -s INT 222`. Now the host is stopped.
    await until(() => lastV(f).status === 'error', 'end')
    expect(m.stops).toHaveLength(1)
    expect(lastV(f).error).toBe('The target was built again instead of reused; its recipe no longer matches the file.')
    expect(lastV(f).result).toBeNull()
    // Old: `rm -f -- '<output name>.partial'`. Now that file is removed on Windows.
    expect(existsSync(runFile(f, `${OUT_NAME}.partial`))).toBe(false)
  })

  it('turns an mqo failure into a plain message, cleans only partial files and keeps the reference count', async () => {
    const f = setup()
    const m = await toMqo(f)
    writeFileSync(runFile(f, REF_NAME), Buffer.alloc(6000))
    writeFileSync(runFile(f, `${OUT_NAME}.partial`), 'half')
    writeFileSync(runFile(f, `${REF_NAME}.partial`), 'half')
    m.err('mqo: error: the workflow produced no image\n')
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toBe('mqo: the workflow produced no image')
    expect(lastV(f).referenceBytes).toBe(6000)
    // Old: one `rm -f --` of both .partial names, nothing recursive. Now exactly those two files go.
    expect(existsSync(runFile(f, `${OUT_NAME}.partial`))).toBe(false)
    expect(existsSync(runFile(f, `${REF_NAME}.partial`))).toBe(false)
    expect(existsSync(runFile(f, REF_NAME))).toBe(true)
    expect(existsSync(runFile(f, 'job.json'))).toBe(true)
    expect(await f.svc.verifications()).toHaveLength(1)
    // nothing stored for a failed run
    await expect(readdir(join(f.store, 'q-test-1'))).rejects.toThrow()
  })

  it('a verify.json that is not a result, or names an image outside verify/, fails the run', async () => {
    const f = setup()
    const m = await toMqo(f)
    finishVerify(f, m, verifyJson({ samples: [{ seed: 1, prompt: 'x', baseline: 'verify/../../x.png', mixed: 'verify/m.png', ssim: 1, lpips: null }] }))
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/outside the verify folder/)
    expect(lastV(f).error).toContain(runFile(f, 'verify.json'))
  })

  it('a copy that fails leaves no half-stored verification', async () => {
    const f = setup()
    const m = await toMqo(f)
    finishVerify(f, m, verifyJson(), ['12_mix'])
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/could not be stored/)
    await expect(readdir(join(f.store, 'q-test-1'))).rejects.toThrow()
  })

  it('a run that exits 0 without the wrapper marker fails and stores nothing', async () => {
    const f = setup()
    const m = await toMqo(f)
    leaveResults(f)
    m.exit(0)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toBe('The memory guard did not start, so the run was stopped.')
    expect(lastV(f).result).toBeNull()
    await expect(readdir(join(f.store, 'q-test-1'))).rejects.toThrow()
  })

  it('cancel stops the engine (Ctrl+C, closing the job, ending the host), then reports cancelled', async () => {
    const f = setup()
    const m = await toMqo(f)
    m.err(`${GUARD}\n`)
    f.svc.cancelVerify('q-test-1')
    await until(() => lastV(f).status === 'cancelled', 'cancelled')
    // Old: `kill -s INT 222` with the start time 6000. Now one stop of the host.
    expect(m.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    expect(lastV(f).error).toBeNull()
    expect(() => f.svc.cancel('q-test-1')).toThrow(/verification/)
    expect(() => f.svc.cancelMeasure('q-test-1')).toThrow(/not a measurement/)
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('a stop Windows does not confirm keeps the link (the process may still read it) and says so', async () => {
    const f = setup()
    const m = await toMqo(f)
    m.onStop = () => ({ exited: false, step: 'taskkill' })
    m.err(`${GUARD}\n`)
    writeFileSync(runFile(f, `${OUT_NAME}.partial`), 'half')
    f.svc.cancelVerify('q-test-1')
    await until(() => lastV(f).status !== 'running', 'end')
    expect(lastV(f).status).toBe('error')
    expect(lastV(f).error).toContain(`The run folder ${f.runDir} was kept, with the link to the quantized file, because the process may still be running.`)
    expect(isLinkToTarget(f)).toBe(true)
    expect(existsSync(runFile(f, `${OUT_NAME}.partial`))).toBe(true)
  })
})

describe("the user's model files are never changed", () => {
  const both = (f: Fake): unknown => ({ source: fingerprint(f.source), target: fingerprint(f.target), sidecar: fingerprint(`${f.target}.recipe.json`) })

  it('a normal verification leaves the original and the quantized file as they were', async () => {
    const f = setup()
    const before = both(f)
    const m = await toMqo(f)
    expect(isLinkToTarget(f)).toBe(true)
    finishVerify(f, m)
    await until(() => lastV(f).status === 'done', 'done')
    expect(both(f)).toEqual(before)
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('a cancelled verification leaves them as they were', async () => {
    const f = setup()
    const before = both(f)
    const m = await toMqo(f)
    m.err(`${GUARD}\n[mqo] verify bf16 seed=11\n`)
    await tick()
    f.svc.cancelVerify('q-test-1')
    await until(() => lastV(f).status === 'cancelled', 'cancelled')
    expect(both(f)).toEqual(before)
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('a failed reuse check leaves them as they were', async () => {
    const f = setup()
    const before = both(f)
    f.reuseOut = 'RULZ_UPTODATE=0\n'
    await f.svc.startVerify(vreq())
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/does not match the recipe file/)
    expect(both(f)).toEqual(before)
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('a link name that holds another file at the end (mqo replaced it) is reported as a leftover; Delete files removes only it', async () => {
    const f = setup()
    const before = both(f)
    const m = await toMqo(f)
    m.err(`${GUARD}\n`)
    // As mqo's os.replace would: a new file under the link's name; the quantized file behind the old name is untouched.
    unlinkSync(runFile(f, OUT_NAME))
    writeFileSync(runFile(f, OUT_NAME), 'rebuilt')
    m.err(`[mqo] wrote ${runFile(f, OUT_NAME)} (7 bytes)\n`)
    await until(() => lastV(f).status === 'error', 'end')
    expect(readFileSync(runFile(f, OUT_NAME), 'utf8')).toBe('rebuilt')
    expect(f.svc.log('q-test-1')).toContain(`${OUT_NAME} in the run folder is not the quantized file any more, so it was left there.`)
    // The job's message names the leftover with its path and size.
    const note = `The engine left a new file under the link's name: ${runFile(f, OUT_NAME)} (7 bytes). It is not the quantized file; Delete files removes it.`
    expect(lastV(f).error).toBe(`The target was built again instead of reused; its recipe no longer matches the file. ${note}`)
    expect(both(f)).toEqual(before)
    // Old: deleteVerifyFiles left it too. Now it deletes that file (another file id than the quantized file), and only it.
    await f.svc.deleteVerifyFiles('q-test-1')
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
    expect(both(f)).toEqual(before)
  })

  it('Delete files never deletes a file under the link name that this run did not see the engine write (it can be the last copy of a model)', async () => {
    const f = setup()
    const m = await toMqo(f)
    finishVerify(f, m)
    await until(() => lastV(f).status === 'done', 'done')
    // As after a crash: the link stayed. The user then deleted the model and made another one with the same name.
    linkSync(f.target, runFile(f, OUT_NAME))
    const old = fingerprint(f.target)
    unlinkSync(f.target)
    writeFileSync(f.target, 'a new model with the same name')
    await f.svc.deleteVerifyFiles('q-test-1')
    expect(fingerprint(runFile(f, OUT_NAME))).toEqual(old)
    expect(readFileSync(f.target, 'utf8')).toBe('a new model with the same name')
  })

  it('a reuse check whose process did not end keeps the run folder and the link', async () => {
    const f = setup({ runPython: async () => ({ code: null, stdout: '', stderr: 'The process did not end when it was stopped.', lost: true }) })
    const before = both(f)
    await f.svc.startVerify(vreq())
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/did not confirm that the engine process ended/)
    expect(lastV(f).error).toMatch(/was kept, with the link to the quantized file/)
    expect(isLinkToTarget(f)).toBe(true)
    expect(both(f)).toEqual(before)
    expect(f.svc.isBusy()).toBe(false)
  })

  it('a read-only quantized file stays read-only after a verification, a cancel and Delete files', async () => {
    const readOnly = (p: string): boolean => (statSync(p).mode & 0o200) === 0
    const f = setup()
    chmodSync(f.target, 0o444)
    try {
      const m = await toMqo(f)
      expect(isLinkToTarget(f)).toBe(true)
      finishVerify(f, m)
      await until(() => lastV(f).status === 'done', 'done')
      expect(readOnly(f.target)).toBe(true)
      await f.svc.deleteVerifyFiles('q-test-1')
      expect(readOnly(f.target)).toBe(true)
    } finally {
      chmodSync(f.target, 0o666)
    }
    const g = setup()
    chmodSync(g.target, 0o444)
    try {
      const m = await toMqo(g)
      m.err(`${GUARD}\n[mqo] verify bf16 seed=11\n`)
      await tick()
      g.svc.cancelVerify('q-test-1')
      await until(() => lastV(g).status === 'cancelled', 'cancelled')
      expect(existsSync(runFile(g, OUT_NAME))).toBe(false)
      expect(readOnly(g.target)).toBe(true)
    } finally {
      chmodSync(g.target, 0o666)
    }
    // A runtime that cleared the attribute while unlinking (not what Node 24 / Electron 44 do): it is put back.
    const h = setup({
      unlinkFile: async (p) => {
        chmodSync(p, 0o666)
        unlinkSync(p)
      }
    })
    chmodSync(h.target, 0o444)
    try {
      const m = await toMqo(h)
      finishVerify(h, m)
      await until(() => lastV(h).status === 'done', 'done')
      expect(existsSync(runFile(h, OUT_NAME))).toBe(false)
      expect(readOnly(h.target)).toBe(true)
    } finally {
      chmodSync(h.target, 0o666)
    }
  })

  it('links the file itself when the model is reached through a junction (realpath)', async () => {
    const f = setup()
    const via = win32.join(f.models, 'diffusion_models', 'via')
    symlinkSync(win32.dirname(f.target), via, 'junction')
    const m = await toMqo(f, vreq({ target: 'via/x_int8.safetensors' }))
    expect(f.links).toEqual([{ from: f.target, to: runFile(f, OUT_NAME) }])
    expect(isLinkToTarget(f)).toBe(true)
    finishVerify(f, m)
    await until(() => lastV(f).status === 'done', 'done')
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
  })

  it('a link whose identity check fails is removed again, so no stray name or run folder stays', async () => {
    const f = setup({
      // A link that is not the file (as a hard link to a symbolic link would be): another file under the name.
      linkFile: async (_from, to) => {
        await writeFile(to, 'not the quantized file')
      }
    })
    const before = fingerprint(f.target)
    await expect(f.svc.startVerify(vreq())).rejects.toThrow('The link in the run folder is not the quantized file, so the verification was not started.')
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
    expect(existsSync(f.runDir)).toBe(false)
    expect(fingerprint(f.target)).toEqual(before)
    expect(f.host.runs).toHaveLength(0)
    expect(f.svc.isBusy()).toBe(false)
  })
})

describe('stored verifications', () => {
  async function finished(f: Fake): Promise<void> {
    const m = await toMqo(f)
    finishVerify(f, m)
    await until(() => lastV(f).status === 'done', 'done')
  }

  it('lists session and stored runs newest first, skipping broken ones without deleting them', async () => {
    const f = setup()
    const root = f.store
    await mkdir(join(root, 'old-1'), { recursive: true })
    await writeFile(join(root, 'old-1', 'job.json'), JSON.stringify({ id: 'old-1', kind: 'verify', request: vreq(), status: 'done', createdAt: 5, result: { original: {}, target: {}, reference: null, notes: [], samples: [] } }))
    await mkdir(join(root, 'bad-1'), { recursive: true })
    await writeFile(join(root, 'bad-1', 'job.json'), '{ nope')
    await mkdir(join(root, 'bad-2'), { recursive: true })
    await mkdir(join(root, 'bad_3.x'), { recursive: true })
    await finished(f)
    const list = await f.svc.verifications()
    expect(list.map((j) => j.id)).toEqual(['q-test-1', 'old-1'])
    expect((await readdir(root)).sort()).toEqual(['bad-1', 'bad-2', 'bad_3.x', 'old-1', 'q-test-1'])
  })

  it('serves a stored image only for a name the samples hold, and never outside its folder', async () => {
    const f = setup()
    await finished(f)
    const url = await f.svc.verifyImage('q-test-1', '11_mix.png')
    expect(url).toBe(`data:image/png;base64,${Buffer.from('png-11_mix').toString('base64')}`)
    await expect(f.svc.verifyImage('q-test-1', 'job.json')).rejects.toThrow(/image name/)
    await expect(f.svc.verifyImage('q-test-1', '../job.png')).rejects.toThrow(/image name/)
    await expect(f.svc.verifyImage('q-test-1', '..\\x.png')).rejects.toThrow(/image name/)
    await expect(f.svc.verifyImage('q-test-1', '99_mix.png')).rejects.toThrow(/not part of this verification/)
    await expect(f.svc.verifyImage('../verify', '11_mix.png')).rejects.toThrow(/not known/)
    await expect(f.svc.verifyImage('nope-1', '11_mix.png')).rejects.toThrow(/no images/)
  })

  it('deleteVerification removes only that folder; ids must be plain', async () => {
    const f = setup()
    await finished(f)
    await mkdir(join(f.store, 'other-1'), { recursive: true })
    await expect(f.svc.deleteVerification('..')).rejects.toThrow(/not known/)
    await expect(f.svc.deleteVerification('a/b')).rejects.toThrow(/not known/)
    await expect(f.svc.deleteVerification('')).rejects.toThrow(/not known/)
    await f.svc.deleteVerification('q-test-1')
    expect((await readdir(f.store)).sort()).toEqual(['other-1'])
    expect(await f.svc.verifications()).toHaveLength(0)
    await f.svc.deleteVerification('q-test-1')
    // the run folder and the user's files stay
    expect(existsSync(runFile(f, 'job.json'))).toBe(true)
    expect(existsSync(f.target)).toBe(true)
  })

  it('deleteVerification refuses a running verification', async () => {
    const f = setup()
    const m = await toMqo(f)
    await expect(f.svc.deleteVerification('q-test-1')).rejects.toThrow(/still running/)
    await expect(f.svc.deleteVerifyFiles('q-test-1')).rejects.toThrow(/still running/)
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')
  })

  it('deleteVerifyFiles deletes the reference file and the link only, then records it', async () => {
    const f = setup()
    await finished(f)
    // A link left by an earlier version or a kept run: the very quantized file under the output name.
    linkSync(f.target, runFile(f, OUT_NAME))
    writeFileSync(runFile(f, `${REF_NAME}.partial`), 'half')
    const target = fingerprint(f.target)
    expect(lastV(f).referenceBytes).toBe(6000)
    const out = await f.svc.deleteVerifyFiles('q-test-1')
    expect(out.referenceBytes).toBeNull()
    expect(lastV(f).referenceBytes).toBeNull()
    // Old: a bash script with the cd -P check, R='<ref>' and L='<link>' (rm only when -L), no -r and never the target's
    // path. Now: the reference file and its .partial go, the link goes because it is the quantized file itself, and the
    // quantized file stays as it was; nothing else in the run folder is touched.
    expect(existsSync(runFile(f, REF_NAME))).toBe(false)
    expect(existsSync(runFile(f, `${REF_NAME}.partial`))).toBe(false)
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
    expect(fingerprint(f.target)).toEqual(target)
    // The app hands its checksum to the engine as model.sha256.json (the engine writes the same file when it hashes itself).
    expect(readdirSync(f.runDir).sort()).toEqual(['job.json', 'model.sha256.json', 'recipe.json', 'run.log', 'verify', 'verify.json', 'workflow.json'])
    const stored = JSON.parse(await readFile(join(f.store, 'q-test-1', 'job.json'), 'utf8')) as QuantVerifyJob
    expect(stored.referenceBytes).toBeNull()
    expect(stored.result).not.toBeNull()
    expect(f.rentalStarts).toBe(0)
  })

  it('deleteVerifyFiles refuses a reference file that is a link; a file under the link name that this run did not see the engine write stays, and so does a folder', async () => {
    const f = setup()
    await finished(f)
    rmSync(runFile(f, REF_NAME))
    const elsewhere = win32.join(f.tree.dir, 'elsewhere.safetensors')
    writeFileSync(elsewhere, 'keep')
    let linked = true
    try {
      symlinkSync(elsewhere, runFile(f, REF_NAME), 'file')
    } catch {
      linked = false // symbolic links need Developer Mode or admin rights on Windows
    }
    if (linked) {
      await expect(f.svc.deleteVerifyFiles('q-test-1')).rejects.toThrow(/reference file is a link/)
      expect(readFileSync(elsewhere, 'utf8')).toBe('keep')
      rmSync(runFile(f, REF_NAME))
    }
    // This run saw the engine write no file under the link name, so a file there is not known to be the app's: it stays.
    writeFileSync(runFile(f, OUT_NAME), 'another file')
    await f.svc.deleteVerifyFiles('q-test-1')
    expect(readFileSync(runFile(f, OUT_NAME), 'utf8')).toBe('another file')
    expect(existsSync(f.target)).toBe(true)
    rmSync(runFile(f, OUT_NAME))
    // A folder under that name is never removed; and with the quantized file gone, whatever has the name stays (it may
    // be the only copy).
    mkdirSync(runFile(f, OUT_NAME))
    await f.svc.deleteVerifyFiles('q-test-1')
    expect(existsSync(runFile(f, OUT_NAME))).toBe(true)
    rmSync(runFile(f, OUT_NAME), { recursive: true })
    writeFileSync(runFile(f, OUT_NAME), 'only copy')
    renameSync(f.target, `${f.target}.moved`)
    await f.svc.deleteVerifyFiles('q-test-1')
    expect(readFileSync(runFile(f, OUT_NAME), 'utf8')).toBe('only copy')
  })

  it('deleteVerifyFiles on a stored run of an earlier session works from job.json and announces nothing', async () => {
    const f = setup()
    await finished(f)
    // A new service (a later session) with the same folders and store, and no jobs of its own.
    const svc = new QuantService({ ...(f.svc as unknown as { d: QuantServiceDeps }).d })
    const events: string[] = []
    svc.on('verifyJob', () => events.push('verifyJob'))
    expect((await svc.verifications()).map((j) => j.id)).toEqual(['q-test-1'])
    const out = await svc.deleteVerifyFiles('q-test-1')
    expect(out.referenceBytes).toBeNull()
    expect(events).toEqual([])
    // Old: a RULZ_DELETED script ran. Now the reference file is gone from the run folder.
    expect(existsSync(runFile(f, REF_NAME))).toBe(false)
    await expect(svc.deleteVerifyFiles('nope-1')).rejects.toThrow(/not known/)
    await svc.dispose()
  })

  it('deleteVerifyFiles refuses a run folder that is not one of this app', async () => {
    const f = setup()
    const root = f.store
    for (const [id, runDir] of [
      ['evil-1', f.models],
      ['evil-2', '/home/jeff/models'],
      ['evil-3', win32.join(f.tree.base, 'quant', '..', 'quant-x')]
    ]) {
      await mkdir(join(root, id), { recursive: true })
      await writeFile(join(root, id, 'job.json'), JSON.stringify({ id, kind: 'verify', request: vreq(), source: 'x.safetensors', status: 'done', createdAt: 1, runDir, result: { original: {}, target: {}, samples: [] } }))
      await expect(f.svc.deleteVerifyFiles(id)).rejects.toThrow(/no run folder of this app/)
    }
    expect(existsSync(f.source)).toBe(true)
    expect(existsSync(f.target)).toBe(true)
  })
})

describe('lpips', () => {
  it('reports the installed version from the app folder, read each time', async () => {
    const f = setup()
    expect(await f.svc.lpipsStatus()).toEqual({ installed: true, version: '0.1.4' })
    // Old: cached for a minute like the WSL env check. Now the folder is read on each call.
    rmSync(f.lpipsDir, { recursive: true, force: true })
    expect(await f.svc.lpipsStatus()).toEqual({ installed: false, version: null })
    // the package without pip's dist-info folder still counts
    mkdirSync(win32.join(f.lpipsDir, 'lpips'), { recursive: true })
    writeFileSync(win32.join(f.lpipsDir, 'lpips', '__init__.py'), '')
    expect(await f.svc.lpipsStatus()).toEqual({ installed: true, version: 'installed' })
    // a dist-info folder without the package does not
    rmSync(win32.join(f.lpipsDir, 'lpips'), { recursive: true })
    mkdirSync(win32.join(f.lpipsDir, 'lpips-9.9.dist-info'), { recursive: true })
    expect((await f.svc.lpipsStatus()).installed).toBe(false)
  })

  it("installs only on the call, with the app's installer into its own folder; the log is under lpips-install", async () => {
    const f = setup()
    rmSync(f.lpipsDir, { recursive: true, force: true })
    expect(f.lpipsCalls).toBe(0)
    const logs: string[] = []
    f.svc.on('log', (ev: { jobId: string; text: string }) => logs.push(`${ev.jobId}:${ev.text}`))
    f.lpipsResult = { ok: true, message: 'LPIPS was installed.', missing: [], output: 'Collecting lpips\nSuccessfully installed lpips-0.1.4\n' }
    expect(await f.svc.installLpips()).toEqual({ installed: true, version: '0.1.4' })
    expect(f.lpipsCalls).toBe(1)
    expect(logs.join('')).toContain('lpips-install:Collecting lpips')
    expect(f.svc.log('lpips-install')).toContain('Successfully installed lpips-0.1.4')
    // Old: exactly `<ComfyUI>/venv/bin/python -m pip install lpips` in ComfyUI's folder. Now nothing runs in ComfyUI's
    // Python or venv: no engine run, no Python of the service, no WSL.
    expect(f.host.runs).toHaveLength(0)
    expect(f.pythonCalls).toEqual([])
    expect(f.rentalStarts).toBe(0)
    expect(await f.svc.lpipsStatus()).toEqual({ installed: true, version: '0.1.4' })
  })

  it('rejects with the last 20 lines of the installer on failure, and when lpips is still missing afterwards', async () => {
    const f = setup()
    rmSync(f.lpipsDir, { recursive: true, force: true })
    f.lpipsResult = { ok: false, message: 'pip exited with code 1.', missing: [], output: Array.from({ length: 30 }, (_, i) => `line ${i + 1}`).join('\n') }
    const err = await f.svc.installLpips().then(
      () => null,
      (e: Error) => e
    )
    expect(err?.message).toMatch(/^pip exited with code 1\./)
    expect(err?.message).toContain('line 30')
    expect(err?.message).toContain('line 11')
    expect(err?.message).not.toContain('line 10')
    expect(f.svc.isBusy()).toBe(false)

    // The installer says yes but the folder has no package.
    const g = setup({ installLpips: async () => ({ ok: true, message: 'ok', missing: [], output: '' }) })
    rmSync(g.lpipsDir, { recursive: true, force: true })
    await expect(g.svc.installLpips()).rejects.toThrow(/still cannot be found/)

    // The installer throws.
    const h = setup({
      installLpips: async () => {
        throw new Error('no python')
      }
    })
    await expect(h.svc.installLpips()).rejects.toThrow(/^no python/)
    expect(h.svc.isBusy()).toBe(false)
  })

  it('refuses while any quantize run goes, and refuses runs while it installs', async () => {
    const f = setup()
    const m = await toMqo(f)
    await expect(f.svc.installLpips()).rejects.toThrow(/already going/)
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')

    let release!: () => void
    let calls = 0
    const g = setup({
      installLpips: async () => {
        calls++
        if (calls === 1) await new Promise<void>((r) => (release = r))
        return { ok: true, message: 'ok', missing: [], output: '' }
      }
    })
    const p = g.svc.installLpips()
    await until(() => calls === 1, 'installer')
    await expect(g.svc.installLpips()).rejects.toThrow(/being installed/)
    await expect(g.svc.startVerify(vreq())).rejects.toThrow(/being installed/)
    await expect(g.svc.startMeasure({ ...DEFAULT_MEASURE, source: 'x.safetensors', workflowPath: WF_PATH, prompts: ['a'], seeds: [1], device: { kind: 'gpu', index: 0 } })).rejects.toThrow(/being installed/)
    await expect(g.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/being installed/)
    await expect(g.svc.buildMix({ reportId: 'r', mixId: 'm', outputName: 'o' })).rejects.toThrow(/being installed/)
    release()
    await p
    // free again
    await g.svc.installLpips()
    expect(calls).toBe(2)
  })

  it("no verification starts while the app's lpips installer works on its folder, and a verification tells the installer to wait", async () => {
    let installing = true
    const f = setup({ lpipsBusy: () => installing })
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:busy'])
    await expect(f.svc.startVerify(vreq())).rejects.toThrow('lpips is being installed. Wait for it to finish.')
    expect(f.svc.isBusy()).toBe(false)
    expect(f.links).toEqual([])
    installing = false
    expect(f.svc.usesLpipsFolder()).toBe(false)
    const m = await toMqo(f)
    expect(f.svc.usesLpipsFolder()).toBe(true)
    m.exit(2)
    await until(() => lastV(f).status === 'error', 'end')
    await until(() => !f.svc.isBusy(), 'free')
    expect(f.svc.usesLpipsFolder()).toBe(false)
    // A measurement does not read the lpips folder, and this service's own install is not counted.
    rmSync(f.lpipsDir, { recursive: true, force: true })
    let seen: boolean | null = null
    ;(f.svc as unknown as { d: QuantServiceDeps }).d.installLpips = async () => {
      seen = f.svc.usesLpipsFolder()
      return { ok: true, message: 'ok', missing: [], output: '' }
    }
    await expect(f.svc.installLpips()).rejects.toThrow(/still cannot be found/)
    expect(seen).toBe(false)
  })

  it("an install the installer stopped (its own 15-minute limit) is reported and frees the slot", async () => {
    // Old: the quant service stopped pip itself after lpipsTimeoutMs. Now the app's LpipsService owns the pip time limit
    // (PIP_TIMEOUT_MS, the runner stops the process) and answers with a failed result, which is passed on.
    const f = setup()
    rmSync(f.lpipsDir, { recursive: true, force: true })
    f.lpipsResult = { ok: false, message: 'pip did not finish within 15 minutes and was stopped.', missing: [], output: '' }
    await expect(f.svc.installLpips()).rejects.toThrow(/did not finish within 15 minutes/)
    expect(f.svc.isBusy()).toBe(false)
    expect(await f.svc.lpipsStatus()).toEqual({ installed: false, version: null })
  })
})

/** Like toMqo after startVerify was already called. */
async function toMqoStarted(f: Fake): Promise<FakeHosted> {
  await until(() => engineRun(f, 'verify') !== null, 'mqo verify')
  return engineRun(f, 'verify')!
}

describe('the reuse check runs through the process host (fix round item 8)', () => {
  const hostedReuse = (f: Fake): FakeHosted | null => f.host.runs.find((r) => /verify_reuse\.py$/i.test(r.spec.target[1] ?? '')) ?? null
  const useHost = (f: Fake): void => {
    ;(f.svc as unknown as { d: QuantServiceDeps }).d.runPython = undefined
  }

  it('a clear yes from the hosted check goes on to mqo verify', async () => {
    const f = setup()
    useHost(f)
    await f.svc.startVerify(vreq())
    await until(() => hostedReuse(f) !== null, 'reuse check')
    const r = hostedReuse(f)!
    expect(r.spec.target).toEqual([pythonOf(f.tree.settings), win32.join(HELPERS, 'verify_reuse.py'), f.runDir, OUT_NAME, SHA, 'recipe.json'])
    expect(r.spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    r.say('RULZ_UPTODATE=1\n')
    r.exit(0)
    await until(() => engineRun(f, 'verify') !== null, 'mqo verify')
    finishVerify(f, engineRun(f, 'verify')!)
    await until(() => lastV(f).status === 'done', 'done')
  })

  it('cancel stops a running reuse check; mqo verify never starts and the link goes', async () => {
    const f = setup()
    useHost(f)
    await f.svc.startVerify(vreq())
    await until(() => hostedReuse(f) !== null, 'reuse check')
    const r = hostedReuse(f)!
    f.svc.cancelVerify('q-test-1')
    await until(() => lastV(f).status === 'cancelled', 'cancelled')
    expect(r.stops).toHaveLength(1)
    expect(r.hasExited()).toBe(true)
    expect(engineRun(f, 'verify')).toBeNull()
    expect(existsSync(runFile(f, OUT_NAME))).toBe(false)
    expect(existsSync(f.target)).toBe(true)
  })

  it('dispose() during the reuse check stops it and waits for it', async () => {
    const f = setup()
    useHost(f)
    await f.svc.startVerify(vreq())
    await until(() => hostedReuse(f) !== null, 'reuse check')
    const r = hostedReuse(f)!
    r.onStop = (x) =>
      new Promise((resolve) =>
        setTimeout(() => {
          x.exit(CTRL_C_EXIT)
          resolve({ exited: true, step: 'ctrl-c' })
        }, 30)
      )
    await f.svc.dispose()
    expect(r.stops.length).toBeGreaterThanOrEqual(1)
    expect(r.hasExited()).toBe(true)
    expect(engineRun(f, 'verify')).toBeNull()
  })
})
