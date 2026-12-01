import { EventEmitter } from 'node:events'
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DEFAULT_MEASURE, DEFAULT_VERIFY, type QuantMeasureJob, type QuantRecord, type QuantVerifyJob, type QuantVerifyRequest } from '@shared/quant'
import { QuantService } from '../src/main/quant/service'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/jeff/ComfyUI/models'
const INSTALL = '/home/jeff/.rulz-model-merger/mqo/abcdef012345'
const RUNDIR = '/home/jeff/.rulz-model-merger/quant/q-test-1'
const SHA = 'a'.repeat(64)
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }
const WF_PATH = 'C:\\w\\flow.json'
const TARGET = 'quantized/x_int8.safetensors'
const TARGET_ABS = `${MODELS}/diffusion_models/${TARGET}`
const SOURCE_ABS = `${MODELS}/diffusion_models/x.safetensors`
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

interface Spawned {
  script: string
  out: (t: string) => void
  err: (t: string) => void
  close: (code: number | null) => void
}

interface Fake {
  svc: QuantService
  dir: string
  scripts: string[]
  spawned: Spawned[]
  written: Array<{ path: string; text: string }>
  vjobs: QuantVerifyJob[]
  mjobs: QuantMeasureJob[]
  present: Set<string>
  texts: Map<string, string>
  binaries: Map<string, Buffer>
  sidecars: string
  env: string
  upToDate: string
  refSize: string
  hashOut: string
  linkOut: string
  gpus: Array<{ index: number; name: string; busId: string; memoryUsedMiB: number; memoryTotalMiB: number; utilizationPct: number; temperatureC: number | null }>
  pip: { code: number }
}

let dirs: string[] = []
beforeEach(() => {
  dirs = []
})
afterEach(async () => {
  for (const d of dirs) await rm(d, { recursive: true, force: true })
})

async function setup(opts: { lpipsTimeoutMs?: number } = {}): Promise<Fake> {
  const f = {} as Fake
  f.dir = await mkdtemp(join(tmpdir(), 'qverify-'))
  dirs.push(f.dir)
  f.scripts = []
  f.spawned = []
  f.written = []
  f.vjobs = []
  f.mjobs = []
  f.present = new Set([SOURCE_ABS, TARGET_ABS, `${MODELS}/text_encoders/enc.safetensors`])
  f.texts = new Map()
  f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify(sidecar()))
  f.texts.set(`UNC:${RUNDIR}/verify.json`, JSON.stringify(verifyJson()))
  f.binaries = new Map()
  for (const n of ['11_bf16', '11_mix', '11_int8_convrot', '12_bf16', '12_mix', '12_int8_convrot']) f.binaries.set(`UNC:${RUNDIR}/verify/${n}.png`, Buffer.from(`png-${n}`))
  f.sidecars = `RULZ_SIDECAR|${TARGET}\nRULZ_SIDECAR|plain/other.safetensors\nRULZ_SIDECAR|quantized/broken.safetensors\n`
  f.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=0.1.4\n'
  f.upToDate = 'RULZ_UPTODATE=1\n'
  f.refSize = 'RULZ_REFSIZE=6000\n'
  f.hashOut = `${SHA}  x\n`
  f.linkOut = 'RULZ_LINKED=1\n'
  f.gpus = [{ index: 1, name: 'NVIDIA GeForce RTX 5090', busId: '0000:01:00.0', memoryUsedMiB: 500, memoryTotalMiB: 32000, utilizationPct: 0, temperatureC: 40 }]
  f.pip = { code: 0 }
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      if (script.includes('RULZ_RUNDIR')) return { code: 0, stdout: `RULZ_RUNDIR=${RUNDIR}\n`, stderr: '' }
      if (script.includes('RULZ_INSTALLED')) return { code: 0, stdout: `RULZ_INSTALL=${INSTALL}\nRULZ_INSTALLED=skip\n`, stderr: '' }
      if (script.includes('RULZ_COMFYROOT')) return { code: 0, stdout: 'RULZ_COMFYROOT=/home/jeff/ComfyUI\n', stderr: '' }
      if (script.includes('RULZ_CHK_')) return { code: 0, stdout: f.env, stderr: '' }
      if (script.includes('RULZ_SIDECAR')) return { code: 0, stdout: f.sidecars, stderr: '' }
      if (script.includes('RULZ_LINKED')) return { code: 0, stdout: f.linkOut, stderr: '' }
      if (script.includes('RULZ_UPTODATE')) return { code: 0, stdout: f.upToDate, stderr: '' }
      if (script.includes('RULZ_REFSIZE')) return { code: 0, stdout: f.refSize, stderr: '' }
      if (script.includes('RULZ_DELETED')) return { code: 0, stdout: 'RULZ_DELETED=1\n', stderr: '' }
      if (script.includes('RULZ_XFILE')) {
        const out: string[] = []
        script.split('\n').forEach((line) => {
          const m = /^for P in (.*); do if/.exec(line)
          if (!m) return
          const idx = /RULZ_XFILE\|(\d+)\|/.exec(line)![1]
          const cands = [...m[1].matchAll(/'([^']*)'/g)].map((x) => x[1])
          const hit = cands.find((c) => f.present.has(c))
          if (hit) out.push(`RULZ_XFILE|${idx}|${hit}`)
        })
        return { code: 0, stdout: `${out.join('\n')}\n`, stderr: '' }
      }
      if (script.includes('RULZ_SIZE')) {
        const file = /stat -L -c %s -- '([^']*)'/.exec(script)?.[1]
        return { code: 0, stdout: file && f.present.has(file) ? 'RULZ_SIZE=4000\nRULZ_AVAIL=999999999999\n' : 'RULZ_AVAIL=999999999999\n', stderr: '' }
      }
      if (script.startsWith('cat -- ')) return { code: 1, stdout: '', stderr: 'no such file' }
      if (script.includes('RULZ_GONE') || script.includes('rm -f --')) return { code: 0, stdout: '', stderr: '' }
      return { code: 0, stdout: `${MODELS}\n`, stderr: '' }
    },
    spawn: (_d, script) => {
      const child = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
      f.spawned.push({
        script,
        out: (t) => child.stdout.emit('data', Buffer.from(t)),
        err: (t) => child.stderr.emit('data', Buffer.from(t)),
        close: (code) => child.emit('close', code)
      })
      return child as never
    }
  }
  f.svc = new QuantService({
    wsl,
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '' }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    readManifest: () => JSON.stringify(manifest),
    newId: () => 'q-test-1',
    now: () => 1000,
    toUnc: (_d, p) => `UNC:${p}`,
    writeText: async (path, text) => {
      f.written.push({ path, text })
    },
    killMs: 20,
    logMs: 5,
    progressMs: 0,
    verifyDir: join(f.dir, 'verify'),
    lpipsTimeoutMs: opts.lpipsTimeoutMs,
    listGpus: async () => f.gpus,
    computeCaps: async () => ({}),
    ownServerGpu: () => null,
    readFileText: async (p) => {
      if (p === WF_PATH) return JSON.stringify(workflow())
      throw new Error('ENOENT: no such file')
    },
    readText: async (unc) => {
      const t = f.texts.get(unc)
      if (t === undefined) throw new Error('nope')
      return t
    },
    readBinary: async (unc) => {
      const b = f.binaries.get(unc)
      if (!b) throw new Error('no such image')
      return b
    }
  })
  f.svc.on('verifyJob', (j: QuantVerifyJob) => f.vjobs.push(j))
  f.svc.on('measureJob', (j: QuantMeasureJob) => f.mjobs.push(j))
  return f
}

const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 300; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

const vreq = (over: Partial<QuantVerifyRequest> = {}): QuantVerifyRequest => ({
  ...DEFAULT_VERIFY,
  target: TARGET,
  workflowPath: WF_PATH,
  prompts: ['a fox', 'a cat'],
  seeds: [11, 12],
  device: { kind: 'gpu', index: 1 },
  ...over
})
const lastV = (f: Fake): QuantVerifyJob => f.vjobs[f.vjobs.length - 1]
const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)

/** Starts a verification and answers its hash; returns once mqo is spawned. */
async function toMqo(f: Fake, req = vreq()): Promise<Spawned> {
  await f.svc.startVerify(req)
  await until(() => f.spawned.length === 1, 'hash spawn')
  f.spawned[0].out(f.hashOut)
  f.spawned[0].close(0)
  await until(() => f.spawned.length === 2, 'mqo spawn')
  return f.spawned[1]
}

describe('verifiableFiles', () => {
  it('lists the files with a valid sidecar, sorted', async () => {
    const f = await setup()
    f.texts.set(`UNC:${MODELS}/diffusion_models/plain/other.safetensors.recipe.json`, JSON.stringify({ app: 'someone else', mqoRecipe: {} }))
    f.texts.set(`UNC:${MODELS}/diffusion_models/quantized/broken.safetensors.recipe.json`, '{ not json')
    f.texts.set(`UNC:${MODELS}/diffusion_models/quantized/a_mix.safetensors.recipe.json`, JSON.stringify(sidecar()))
    f.sidecars += 'RULZ_SIDECAR|quantized/a_mix.safetensors\nRULZ_SIDECAR|../evil.safetensors\n'
    expect(await f.svc.verifiableFiles()).toEqual(['quantized/a_mix.safetensors', TARGET])
    expect(f.scripts.some((s) => s.includes('find -L .') && s.includes('RULZ_SIDECAR'))).toBe(true)
  })
})

describe('checkVerify', () => {
  it('a good request has no issue; it reports the original, what the file is and the image count', async () => {
    const f = await setup()
    const c = await f.svc.checkVerify(vreq())
    expect(codes(c)).toEqual([])
    expect(c.source).toBe('x.safetensors')
    expect(c.targetLabel).toBe('int8_convrot')
    expect(c.images).toBe(6)
    expect(c.extraFiles).toEqual([{ comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true }])
    expect((await f.svc.checkVerify(vreq({ referenceInt8: false }))).images).toBe(4)
    // The check starts nothing and hashes nothing.
    expect(f.spawned).toHaveLength(0)
  })

  it('names a mix by its name', async () => {
    const f = await setup()
    f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify(sidecar({ kind: 'mix-quantize', recipe: { source: 'x.safetensors', format: 'mix', outputName: 'x_int8' }, mix: { reportId: 'r', mixId: 'm', mixName: 'Small', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } } })))
    expect((await f.svc.checkVerify(vreq())).targetLabel).toBe('mix: Small')
  })

  it('blocks a file this app did not build, a damaged recipe file, a missing original and a missing target', async () => {
    const f = await setup()
    f.texts.delete(`UNC:${TARGET_ABS}.recipe.json`)
    const none = await f.svc.checkVerify(vreq())
    expect(codes(none)).toEqual(['block:no-recipe'])
    expect(none.issues[0].message).toBe('Only files this app built can be verified: x_int8.safetensors has no recipe file.')
    expect(none.source).toBeNull()
    f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify({ app: 'other', mqoRecipe: {} }))
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:bad-recipe'])
    f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify(sidecar({ mqoRecipe: { ...MQO_RECIPE, output_name: '../x.safetensors' } })))
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:bad-recipe'])
    f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify(sidecar()))
    f.present.delete(SOURCE_ABS)
    const noSrc = await f.svc.checkVerify(vreq())
    expect(codes(noSrc)).toEqual(['block:source-missing'])
    expect(noSrc.source).toBe('x.safetensors')
    f.present.add(SOURCE_ABS)
    f.present.delete(TARGET_ABS)
    expect(codes(await f.svc.checkVerify(vreq()))).toEqual(['block:target-missing'])
  })

  it('blocks an invalid request and a target outside the folder', async () => {
    const f = await setup()
    expect(codes(await f.svc.checkVerify(vreq({ seeds: [] })))).toContain('block:invalid-request')
    expect(codes(await f.svc.checkVerify(vreq({ target: '../x.safetensors' })))).toEqual(['block:target'])
    expect(codes(await f.svc.checkVerify(vreq({ workflowPath: 'C:\\gone.json' })))).toEqual(['block:workflow'])
  })

  it('shows the lpips hint, confirms a cpu run and words both for verifying', async () => {
    const f = await setup()
    f.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=\n'
    const c = await f.svc.checkVerify(vreq({ device: { kind: 'cpu' } }))
    expect(codes(c)).toEqual(['confirm:cpu-slow', 'info:lpips-missing'])
    expect(c.issues[0].message).toMatch(/^Verifying on the CPU/)
    expect(c.issues[1].message).toBe('LPIPS will be empty: install lpips on the Engine card.')
  })

  it('blocks while another run is going', async () => {
    const f = await setup()
    const m = await toMqo(f)
    expect(codes(await f.svc.checkVerify(vreq()))).toContain('block:busy')
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/already going/)
    m.close(2)
    await until(() => lastV(f).status === 'error', 'end')
  })
})

describe('startVerify', () => {
  it('writes the run folder, links the target, runs mqo verify, maps verify.json and stores the images', async () => {
    const f = await setup()
    const job = await f.svc.startVerify(vreq())
    expect(job).toMatchObject({ id: 'q-test-1', kind: 'verify', status: 'running', stage: 'install', runDir: RUNDIR, source: 'x.safetensors', targetLabel: 'int8_convrot', referenceBytes: null, result: null })

    const at = (name: string): string => f.written.find((w) => w.path === `UNC:${RUNDIR}/${name}`)!.text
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
      model: { source: SOURCE_ABS },
      workflow: 'workflow.json',
      model_node: '1',
      extra_files: [{ comfy_folder: 'text_encoders', name: 'enc.safetensors', source: `${MODELS}/text_encoders/enc.safetensors` }],
      calibration: { prompts: ['a fox', 'a cat'], steps: 8 },
      verify: { enabled: true, seeds: [11, 12], lpips: true, references: ['int8_convrot'] },
      output: { dir: RUNDIR },
      local: { comfy_root: '/home/jeff/ComfyUI', cuda_device: 1, load_custom_nodes: false }
    })
    expect(JSON.stringify(jobJson)).not.toMatch(/hf_token|secret|password|api_key/i)
    // the link: ln -s of the absolute target under the recipe's output name, in the run folder
    const link = f.scripts.find((s) => s.includes('RULZ_LINKED'))!
    expect(link).toContain(`cd -- '${RUNDIR}'`)
    expect(link).toContain(`ln -s -- '${TARGET_ABS}' '${OUT_NAME}'`)

    // 1st spawn: the checksum of the original
    await until(() => f.spawned.length === 1, 'hash spawn')
    expect(f.spawned[0].script).toContain(`sha256sum -- '${SOURCE_ABS}'`)
    f.spawned[0].out('RULZ_PID=11\nRULZ_START=5\n')
    f.spawned[0].out(f.hashOut)
    f.spawned[0].close(0)
    await until(() => f.spawned.length === 2, 'mqo spawn')
    expect(lastV(f).stage).toBe('prepare')
    // mqo's own up-to-date check ran before mqo
    expect(f.scripts.some((s) => s.includes('RULZ_UPTODATE') && s.includes(`RULZ_LINK='${RUNDIR}/${OUT_NAME}'`))).toBe(true)
    const m = f.spawned[1]
    expect(m.script).toContain(`cd -- '${RUNDIR}'`)
    expect(m.script).toContain(`-m mqo 'verify' 'job.json' '--recipe' 'recipe.json'`)
    expect(m.script).toContain('systemd-run --user --scope')
    expect(m.script).not.toContain('CUDA_VISIBLE_DEVICES')

    m.out('RULZ_PID=222\nRULZ_START=6000\n')
    m.out('[mqo] quantized 20/300 layers\n')
    await until(() => lastV(f).stage === 'reference', 'reference stage')
    expect(lastV(f).progress).toEqual({ done: 20, total: 300 })
    m.out('[mqo] wrote ' + `${RUNDIR}/${REF_NAME} (6000 bytes)\n`)
    m.out('[mqo] verify bf16 seed=11\n')
    await until(() => lastV(f).stage === 'render', 'render stage')
    expect(lastV(f).progress).toEqual({ done: 0, total: 6 })
    m.out('[mqo] verify bf16 seed=12\n[mqo] verify int8_convrot seed=11\n')
    await until(() => lastV(f).progress?.done === 2, 'render 3')
    m.out('[mqo] verify int8_convrot seed=12\n[mqo] verify mix seed=11\n[mqo] verify mix seed=12\n')
    await until(() => lastV(f).progress?.done === 5, 'render 6')
    expect(lastV(f).stage).toBe('render')
    m.out(`[mqo] wrote ${RUNDIR}/verify.json\n`)
    m.close(0)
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
    const folder = join(f.dir, 'verify', 'q-test-1')
    expect((await readdir(folder)).sort()).toEqual(['11_bf16.png', '11_int8_convrot.png', '11_mix.png', '12_bf16.png', '12_int8_convrot.png', '12_mix.png', 'job.json'])
    expect((await readFile(join(folder, '11_mix.png'))).toString()).toBe('png-11_mix')
    const stored = JSON.parse(await readFile(join(folder, 'job.json'), 'utf8')) as QuantVerifyJob
    expect(stored).toMatchObject({ id: 'q-test-1', status: 'done', referenceBytes: 6000 })
    expect(stored.result?.samples).toHaveLength(2)
    expect(f.svc.log('q-test-1')).toContain('[mqo] verify mix seed=12')
    expect(f.written.some((w) => w.path === `UNC:${RUNDIR}/run.log`)).toBe(true)
    // a verification is neither a quantize job nor a measurement
    expect(f.svc.jobs()).toHaveLength(0)
    expect(f.svc.measureJobs()).toHaveLength(0)
    // and the slot is free again
    expect((await f.svc.checkVerify(vreq())).issues.some((i) => i.code === 'busy')).toBe(false)
  })

  it('refuses a block, an unconfirmed code and a request while busy; the slot is released after a refusal', async () => {
    const f = await setup()
    await expect(f.svc.startVerify(vreq({ seeds: [] }))).rejects.toThrow(/seeds/)
    await expect(f.svc.startVerify(vreq({ device: { kind: 'cpu' } }))).rejects.toThrow(/Confirm first: Verifying on the CPU/)
    expect(await f.svc.verifications()).toHaveLength(0)
    f.texts.delete(`UNC:${TARGET_ABS}.recipe.json`)
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/has no recipe file/)
    f.texts.set(`UNC:${TARGET_ABS}.recipe.json`, JSON.stringify(sidecar()))
    await toMqo(f, vreq({ device: { kind: 'cpu' }, confirmed: ['cpu-slow'] }))
    expect(f.spawned[1].script).toContain('export CUDA_VISIBLE_DEVICES=')
    await expect(f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/already going/)
    await expect(f.svc.startVerify(vreq())).rejects.toThrow(/already going/)
    f.spawned[1].close(2)
    await until(() => lastV(f).status === 'error', 'end')
  })

  it('stops with a plain message when the original is not the file the target was made from, without starting mqo', async () => {
    const f = await setup()
    f.hashOut = `${'c'.repeat(64)}  x\n`
    await f.svc.startVerify(vreq())
    await until(() => f.spawned.length === 1, 'hash spawn')
    f.spawned[0].out(f.hashOut)
    f.spawned[0].close(0)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/not the file this one was made from/)
    expect(f.spawned).toHaveLength(1)
    expect(f.scripts.some((s) => s.includes('RULZ_UPTODATE'))).toBe(false)
  })

  it('stops before mqo when mqo says the target does not match its recipe; an unclear answer stops too (fail closed)', async () => {
    const f = await setup()
    f.upToDate = 'RULZ_UPTODATE=0\n'
    await f.svc.startVerify(vreq())
    await until(() => f.spawned.length === 1, 'hash spawn')
    f.spawned[0].out(f.hashOut)
    f.spawned[0].close(0)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/does not match the recipe file/)
    expect(f.spawned).toHaveLength(1)

    const g = await setup()
    g.upToDate = 'RULZ_UPTODATE=?\n'
    await g.svc.startVerify(vreq())
    await until(() => g.spawned.length === 1, 'hash spawn')
    g.spawned[0].out(g.hashOut)
    g.spawned[0].close(0)
    await until(() => lastV(g).status === 'error', 'end')
    expect(lastV(g).error).toMatch(/could not confirm/)
    expect(g.spawned).toHaveLength(1) // mqo never started
  })

  it('fails and stops mqo when it writes the target itself; its other wrote lines do not count', async () => {
    const f = await setup()
    const m = await toMqo(f)
    m.out('RULZ_PID=222\nRULZ_START=6000\n')
    m.out(`[mqo] wrote ${RUNDIR}/${REF_NAME} (6000 bytes)\n`)
    m.out('[mqo] verify bf16 seed=11\n')
    await until(() => lastV(f).stage === 'render', 'render')
    expect(lastV(f).status).toBe('running')
    m.out(`[mqo] wrote ${RUNDIR}/${OUT_NAME} (5000 bytes)\n`)
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 222')), 'SIGINT')
    m.close(130)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toBe('The target was built again instead of reused; its recipe no longer matches the file.')
    expect(lastV(f).result).toBeNull()
    expect(f.scripts.some((s) => s.includes(`'${OUT_NAME}.partial'`) && s.includes('rm -f --'))).toBe(true)
  })

  it('turns an mqo failure into a plain message, cleans only partial files and keeps the reference count', async () => {
    const f = await setup()
    const m = await toMqo(f)
    m.err('mqo: error: the workflow produced no image\n')
    m.close(2)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toBe('mqo: the workflow produced no image')
    expect(lastV(f).referenceBytes).toBe(6000)
    const clean = f.scripts.find((s) => s.includes('.partial') && s.includes('rm -f --') && !s.includes('RULZ_DELETED'))!
    expect(clean).toContain(`'${OUT_NAME}.partial'`)
    expect(clean).toContain(`'${REF_NAME}.partial'`)
    expect(clean).not.toContain('-rf')
    expect(await f.svc.verifications()).toHaveLength(1)
    // nothing stored for a failed run
    await expect(readdir(join(f.dir, 'verify', 'q-test-1'))).rejects.toThrow()
  })

  it('a verify.json that is not a result, or names an image outside verify/, fails the run', async () => {
    const f = await setup()
    f.texts.set(`UNC:${RUNDIR}/verify.json`, JSON.stringify(verifyJson({ samples: [{ seed: 1, prompt: 'x', baseline: 'verify/../../x.png', mixed: 'verify/m.png', ssim: 1, lpips: null }] })))
    const m = await toMqo(f)
    m.close(0)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/outside the verify folder/)
    expect(lastV(f).error).toContain(`${RUNDIR}/verify.json`)
  })

  it('a copy that fails leaves no half-stored verification', async () => {
    const f = await setup()
    f.binaries.delete(`UNC:${RUNDIR}/verify/12_mix.png`)
    const m = await toMqo(f)
    m.close(0)
    await until(() => lastV(f).status === 'error', 'end')
    expect(lastV(f).error).toMatch(/could not be stored/)
    await expect(readdir(join(f.dir, 'verify', 'q-test-1'))).rejects.toThrow()
  })

  it('cancel sends SIGINT to the recorded pid and start time, then reports cancelled', async () => {
    const f = await setup()
    const m = await toMqo(f)
    m.out('RULZ_PID=222\nRULZ_START=6000\n')
    f.svc.cancelVerify('q-test-1')
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 222') && s.includes('6000')), 'SIGINT')
    m.close(130)
    await until(() => lastV(f).status === 'cancelled', 'cancelled')
    expect(lastV(f).error).toBeNull()
    expect(() => f.svc.cancel('q-test-1')).toThrow(/verification/)
    expect(() => f.svc.cancelMeasure('q-test-1')).toThrow(/not a measurement/)
  })
})

describe('stored verifications', () => {
  async function finished(f: Fake): Promise<void> {
    const m = await toMqo(f)
    m.close(0)
    await until(() => lastV(f).status === 'done', 'done')
  }

  it('lists session and stored runs newest first, skipping broken ones without deleting them', async () => {
    const f = await setup()
    const root = join(f.dir, 'verify')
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
    const f = await setup()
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
    const f = await setup()
    await finished(f)
    await mkdir(join(f.dir, 'verify', 'other-1'), { recursive: true })
    await expect(f.svc.deleteVerification('..')).rejects.toThrow(/not known/)
    await expect(f.svc.deleteVerification('a/b')).rejects.toThrow(/not known/)
    await expect(f.svc.deleteVerification('')).rejects.toThrow(/not known/)
    await f.svc.deleteVerification('q-test-1')
    expect((await readdir(join(f.dir, 'verify'))).sort()).toEqual(['other-1'])
    expect(await f.svc.verifications()).toHaveLength(0)
    await f.svc.deleteVerification('q-test-1')
  })

  it('deleteVerification refuses a running verification', async () => {
    const f = await setup()
    const m = await toMqo(f)
    await expect(f.svc.deleteVerification('q-test-1')).rejects.toThrow(/still running/)
    await expect(f.svc.deleteVerifyFiles('q-test-1')).rejects.toThrow(/still running/)
    m.close(2)
    await until(() => lastV(f).status === 'error', 'end')
  })

  it('deleteVerifyFiles deletes the reference file and the link only, then records it', async () => {
    const f = await setup()
    await finished(f)
    f.texts.set(`UNC:${RUNDIR}/recipe.json`, JSON.stringify(MQO_RECIPE))
    const n = lastV(f)
    expect(n.referenceBytes).toBe(6000)
    const out = await f.svc.deleteVerifyFiles('q-test-1')
    expect(out.referenceBytes).toBeNull()
    expect(lastV(f).referenceBytes).toBeNull()
    const s = f.scripts.find((x) => x.includes('RULZ_DELETED'))!
    expect(s).toContain(`REAL="$(cd -P -- "$RUN" 2>/dev/null && pwd -P)"`)
    expect(s).toContain('if [ "$REAL" != "$RUN" ]')
    expect(s).toContain(`R='${RUNDIR}/${REF_NAME}'`)
    expect(s).toContain(`L='${RUNDIR}/${OUT_NAME}'`)
    expect(s.indexOf('if [ -L "$L" ]; then rm -- "$L"')).toBeGreaterThan(-1)
    // the target's own path never appears in the delete script, and nothing is recursive
    expect(s).not.toContain(TARGET_ABS)
    expect(s).not.toContain('-r')
    const stored = JSON.parse(await readFile(join(f.dir, 'verify', 'q-test-1', 'job.json'), 'utf8')) as QuantVerifyJob
    expect(stored.referenceBytes).toBeNull()
    expect(stored.result).not.toBeNull()
  })

  it('deleteVerifyFiles on a stored run of an earlier session works from job.json and announces nothing', async () => {
    const f = await setup()
    await finished(f)
    const g = await setup()
    // g has no jobs of its own; point it at f's store
    const svc = new QuantService({ ...(g.svc as unknown as { d: ConstructorParameters<typeof QuantService>[0] }).d, verifyDir: join(f.dir, 'verify') })
    const events: string[] = []
    svc.on('verifyJob', () => events.push('verifyJob'))
    expect((await svc.verifications()).map((j) => j.id)).toEqual(['q-test-1'])
    const out = await svc.deleteVerifyFiles('q-test-1')
    expect(out.referenceBytes).toBeNull()
    expect(events).toEqual([])
    expect(g.scripts.some((x) => x.includes('RULZ_DELETED'))).toBe(true)
    await expect(svc.deleteVerifyFiles('nope-1')).rejects.toThrow(/not known/)
  })

  it('deleteVerifyFiles refuses a run folder that is not one of this app', async () => {
    const f = await setup()
    const root = join(f.dir, 'verify')
    await mkdir(join(root, 'evil-1'), { recursive: true })
    await writeFile(join(root, 'evil-1', 'job.json'), JSON.stringify({ id: 'evil-1', kind: 'verify', request: vreq(), source: 'x.safetensors', status: 'done', createdAt: 1, runDir: '/home/jeff/models', result: { original: {}, target: {}, samples: [] } }))
    await expect(f.svc.deleteVerifyFiles('evil-1')).rejects.toThrow(/no run folder of this app/)
    expect(f.scripts.some((x) => x.includes('RULZ_DELETED'))).toBe(false)
  })
})

describe('lpips', () => {
  it('reports the installed version and caches it like the env check', async () => {
    const f = await setup()
    expect(await f.svc.lpipsStatus()).toEqual({ installed: true, version: '0.1.4' })
    const g = await setup()
    g.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=\n'
    expect(await g.svc.lpipsStatus()).toEqual({ installed: false, version: null })
    g.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=9.9\n'
    expect((await g.svc.lpipsStatus()).installed).toBe(false)
  })

  it('installs only on the call: exactly `-m pip install lpips` in the ComfyUI folder, log under lpips-install', async () => {
    const f = await setup()
    f.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=\n'
    expect(f.spawned).toHaveLength(0)
    const logs: string[] = []
    f.svc.on('log', (ev: { jobId: string; text: string }) => logs.push(`${ev.jobId}:${ev.text}`))
    const p = f.svc.installLpips()
    await until(() => f.spawned.length === 1, 'pip spawn')
    const sc = f.spawned[0].script
    expect(sc).toContain(`RULZ_COMFY="$(cd '/home/jeff/ComfyUI'`)
    expect(sc).toContain('cd -- "$RULZ_COMFY"')
    expect(sc).toMatch(/exec "\$RULZ_COMFY"\/'venv\/bin\/python' -m pip install lpips\n/)
    expect(sc).not.toMatch(/sudo|--upgrade|--force|--index-url|-U /)
    f.spawned[0].out('RULZ_PID=77\nRULZ_START=9\nCollecting lpips\n')
    f.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=0.1.4\n'
    f.spawned[0].err('Successfully installed lpips-0.1.4\n')
    f.spawned[0].close(0)
    expect(await p).toEqual({ installed: true, version: '0.1.4' })
    expect(logs.join('')).toContain('lpips-install:Collecting lpips')
    expect(f.svc.log('lpips-install')).toContain('Successfully installed lpips-0.1.4')
    // the status after the install is read fresh, not from the cache
    expect(await f.svc.lpipsStatus()).toEqual({ installed: true, version: '0.1.4' })
  })

  it('rejects with the last 20 lines of pip on failure, and when lpips is still missing afterwards', async () => {
    const f = await setup()
    const p = f.svc.installLpips()
    await until(() => f.spawned.length === 1, 'pip spawn')
    for (let i = 1; i <= 30; i++) f.spawned[0].err(`line ${i}\n`)
    f.spawned[0].close(1)
    const err = await p.then(
      () => null,
      (e: Error) => e
    )
    expect(err?.message).toMatch(/exit code 1/)
    expect(err?.message).toContain('line 30')
    expect(err?.message).toContain('line 11')
    expect(err?.message).not.toContain('line 10\n')
    expect(err?.message).not.toContain('line 10')

    const g = await setup()
    g.env = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=\n'
    const q = g.svc.installLpips()
    await until(() => g.spawned.length === 1, 'pip spawn')
    g.spawned[0].close(0)
    await expect(q).rejects.toThrow(/still cannot be found/)
  })

  it('refuses while any quantize run goes, and refuses runs while it installs', async () => {
    const f = await setup()
    const m = await toMqo(f)
    await expect(f.svc.installLpips()).rejects.toThrow(/already going/)
    m.close(2)
    await until(() => lastV(f).status === 'error', 'end')

    const g = await setup()
    const p = g.svc.installLpips()
    await until(() => g.spawned.length === 1, 'pip spawn')
    await expect(g.svc.installLpips()).rejects.toThrow(/being installed/)
    await expect(g.svc.startVerify(vreq())).rejects.toThrow(/being installed/)
    await expect(g.svc.startMeasure({ ...DEFAULT_MEASURE, source: 'x.safetensors', workflowPath: WF_PATH, prompts: ['a'], seeds: [1], device: { kind: 'gpu', index: 1 } })).rejects.toThrow(/being installed/)
    await expect(g.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/being installed/)
    await expect(g.svc.buildMix({ reportId: 'r', mixId: 'm', outputName: 'o' })).rejects.toThrow(/being installed/)
    g.spawned[0].close(0)
    await p
    // free again
    const h = g.svc.installLpips()
    await until(() => g.spawned.length === 2, 'second pip')
    g.spawned[1].close(0)
    await h
  })

  it('stops pip after the timeout', async () => {
    const f = await setup({ lpipsTimeoutMs: 30 })
    const p = f.svc.installLpips()
    await until(() => f.spawned.length === 1, 'pip spawn')
    f.spawned[0].out('RULZ_PID=77\nRULZ_START=9\n')
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 77')), 'SIGINT')
    f.spawned[0].close(130)
    await expect(p).rejects.toThrow(/did not finish within 15 minutes/)
  })
})
