import { existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import {
  DEFAULT_MEASURE,
  type QuantInspect,
  type QuantJob,
  type QuantMeasureJob,
  type QuantMeasureRequest,
  type QuantMix,
  type QuantReport,
  type QuantReportMeta
} from '@shared/quant'
import type { GpuInfo } from '@shared/types'
import { createServer, type AddressInfo } from 'node:net'
import { safeModelName } from '../src/main/quant/measure'
import { askComfyServerStats, type QuantOptimizerApi, type QuantReportsApi } from '../src/main/quant/service'
import { GUARD_MISSING_MESSAGE } from '../src/main/quant/winEngine'
import { pythonOf } from '../src/main/server/launch'
import { ENGINE_GUARD, GPUS, GUARD, HELPERS, SHA, engineRun, putLpips, setupWin, tick, until, type WinFake } from './quant-win-fakes'
import type { FakeHosted } from './fixtures/fakeHosted'

// The local measurement on Windows (the engine through mqo_run.py and the process host, nothing started for real) and the
// report store. Rentals are in quant-vast-service.test.ts. Each test has its own temp folder (ComfyUI, models, base).

const WF_PATH = 'C:\\w\\flow.json'

const workflow = (): Record<string, unknown> => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'enc.safetensors', type: 'qwen_image', device: 'default' } },
  '3': { class_type: 'VAELoader', inputs: { vae_name: 'sub/vae.safetensors' } },
  '4': { class_type: 'CLIPTextEncode', inputs: { text: 'a fox', clip: ['2', 0] } },
  '5': { class_type: 'ConditioningZeroOut', inputs: { conditioning: ['4', 0] } },
  '6': { class_type: 'CFGGuider', inputs: { model: ['1', 0], positive: ['4', 0], negative: ['5', 0], cfg: 1 } },
  '7': { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
  '8': { class_type: 'ManualSigmas', inputs: { sigmas: '1.0, 0.5, 0' } },
  '9': { class_type: 'RandomNoise', inputs: { noise_seed: 1 } },
  '10': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '11': { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['9', 0], guider: ['6', 0], sampler: ['7', 0], sigmas: ['8', 0], latent_image: ['10', 0] } },
  '12': { class_type: 'VAEDecode', inputs: { samples: ['11', 0], vae: ['3', 0] } },
  '13': { class_type: 'SaveImage', inputs: { images: ['12', 0], filename_prefix: 'x' } }
})

const inspectData = (over: Partial<QuantInspect> = {}): QuantInspect => ({
  layers: [
    { name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null }
  ],
  total_params: 64,
  total_bytes: 128,
  tensor_count: 1,
  orig_dtype: 'bf16',
  arch: 'x',
  non_quantizable_bytes: 10,
  already_quantized: false,
  notes: [],
  ...over
})

const reportObj = (): QuantReport => ({
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'x.safetensors', sha256: SHA },
  non_quantizable_bytes: 10,
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, error: {} }]
})

function fakeReports(): QuantReportsApi & { added: Array<{ text: string; opts: unknown }>; items: Map<string, { meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }>; failAdd: boolean } {
  const items = new Map<string, { meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }>()
  const added: Array<{ text: string; opts: unknown }> = []
  const api = {
    added,
    items,
    failAdd: false,
    async list() {
      return [...items.values()].map((i) => i.meta)
    },
    async get(id: string) {
      const i = items.get(id)
      if (!i) throw new Error('That report is not known.')
      return i
    },
    async add(text: string, opts: { origin: 'measured' | 'imported'; source: string | null; measureJobId: string | null }) {
      if (api.failAdd) throw new Error('disk full')
      added.push({ text, opts })
      const report = JSON.parse(text) as QuantReport
      const meta: QuantReportMeta = {
        id: `r-${items.size + 1}`,
        name: 'x',
        origin: opts.origin,
        source: opts.source,
        modelName: report.model.name,
        modelSha256: report.model.sha256,
        reportSha256: 'c'.repeat(64),
        createdAt: 1,
        layers: report.layers.length,
        hasTiming: false,
        measureJobId: opts.measureJobId
      }
      items.set(meta.id, { meta, report, mixes: [] })
      return meta
    },
    async setSource(id: string, source: string | null) {
      const i = items.get(id)!
      i.meta = { ...i.meta, source }
      return i.meta
    },
    async saveMixes(id: string, mixes: QuantMix[]) {
      items.get(id)!.mixes = mixes
      return mixes
    },
    async remove(id: string) {
      items.delete(id)
    }
  }
  return api
}

const fakeOptimizer: QuantOptimizerApi = {
  computeAssignments: () => ({ assignments: { l0: 'nvfp4' }, notes: [], effectiveSpeedWeight: 0 }),
  computeEstimates: () => ({ bytes: 1234, bf16Bytes: 5000, stepMs: 7, baselineStepMs: 9, sumRelMse: 0.02, counts: { bf16: 0, int8_convrot: 0, nvfp4: 1 }, slowerLayers: 0 }),
  makeRecipe: (_r, reportSha, settings, _a, stem) => ({ schema: 'mqo/1', kind: 'recipe', layers: { l0: 'nvfp4' }, report_sha256: reportSha, mode: settings.mode, output_name: `${stem}.safetensors`, model: { name: 'x.safetensors', sha256: SHA } })
}

interface Fake extends WinFake {
  reports: ReturnType<typeof fakeReports>
  files: Record<string, string>
  saved: Array<{ path: string; text: string }>
  picks: { open: string | null; save: string | null }
  gpus: GpuInfo[]
  ownGpu: number | null
  events: string[]
}

const made: Fake[] = []
afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})

/** The Windows fake with the workflow's extra files in the models folder and lpips in the app's folder. */
function setup(): Fake {
  const reports = fakeReports()
  const files: Record<string, string> = { [WF_PATH]: JSON.stringify(workflow()) }
  const saved: Array<{ path: string; text: string }> = []
  const picks: Fake['picks'] = { open: null, save: null }
  // Card 0 is a Blackwell card, so a GPU run raises no speed note.
  const gpus: GpuInfo[] = GPUS.map((g) => ({ ...g }))
  let f!: Fake
  f = setupWin({
    files: ['text_encoders/enc.safetensors', 'vae/sub/vae.safetensors'],
    over: {
      reports,
      optimizer: fakeOptimizer,
      listGpus: async () => gpus,
      computeCaps: async () => ({}),
      ownServerGpu: () => f.ownGpu,
      readFileText: async (p) => {
        if (p in files) return files[p]
        throw new Error('ENOENT: no such file')
      },
      pickOpen: async () => picks.open,
      pickSave: async () => picks.save,
      writeLocal: async (path, text) => {
        saved.push({ path, text })
      }
    }
  }) as Fake
  Object.assign(f, { reports, files, saved, picks, gpus, ownGpu: null, events: [] })
  f.inspectJson = JSON.stringify({ ...inspectData(), metadata: {} })
  putLpips(f)
  f.svc.on('job', (j: QuantJob) => f.events.push(`job:${j.status}`))
  f.svc.on('measureJob', (j: QuantMeasureJob) => f.events.push(`measureJob:${j.status}`))
  f.svc.on('reportsChanged', () => f.events.push('reportsChanged'))
  made.push(f)
  return f
}

const mreq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: WF_PATH,
  prompts: ['a red fox', 'a cat'],
  seeds: [1, 2, 3],
  device: { kind: 'gpu', index: 0 },
  ...over
})
const lastM = (f: Fake): QuantMeasureJob => f.measureJobs[f.measureJobs.length - 1]
const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)
const runFile = (f: Fake, name: string): string => win32.join(f.runDir, name)
const modelFile = (f: Fake, rel: string): string => win32.join(f.models, ...rel.split('/'))

/** The engine run of the measurement (`mqo run job.json`), once it was started. */
async function measuring(f: Fake): Promise<FakeHosted> {
  await until(() => engineRun(f, 'run') !== null, 'engine run')
  return engineRun(f, 'run')!
}

/** What mqo leaves in the run folder: layer captures of 4096 bytes and, unless told otherwise, report.json. */
function leaveFiles(f: Fake, report: string | null = JSON.stringify(reportObj())): void {
  mkdirSync(runFile(f, 'calibration'), { recursive: true })
  writeFileSync(win32.join(runFile(f, 'calibration'), 'l0.pt'), Buffer.alloc(4096))
  if (report !== null) writeFileSync(runFile(f, 'report.json'), report)
}

/** The run ends well: the guard's line and the wrapper's marker on stderr, the files, exit 0. */
function finishMeasure(f: Fake, h: FakeHosted): void {
  h.err(`${ENGINE_GUARD}\n${GUARD}\n`)
  leaveFiles(f)
  h.exit(0)
}

describe('loadWorkflow', () => {
  it('reads a workflow like the Sweep page and rewords its warnings', async () => {
    const f = setup()
    const info = (await f.svc.loadWorkflow(WF_PATH))!
    expect(info.error).toBeNull()
    expect(info.modelLoader).toEqual({ id: '1', classType: 'UNETLoader' })
    expect(info.promptInput?.id).toBe('4')
    expect(info.warnings.join(' ')).not.toMatch(/merge|grid/)
  })
  it('says what is wrong with a checkpoint workflow, a bad file and a cancelled dialog', async () => {
    const f = setup()
    const wf = workflow()
    wf['1'] = { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'c.safetensors' } }
    wf['2'] = { class_type: 'CLIPLoader', inputs: { clip_name: 'enc.safetensors' } }
    f.files[WF_PATH] = JSON.stringify(wf)
    expect((await f.svc.loadWorkflow(WF_PATH))!.error).toMatch(/Load Diffusion Model/)
    f.files[WF_PATH] = 'not json'
    expect((await f.svc.loadWorkflow(WF_PATH))!.error).toMatch(/not valid JSON/)
    expect((await f.svc.loadWorkflow('C:\\nope.json'))!.error).toMatch(/ENOENT/)
    expect(await f.svc.loadWorkflow()).toBeNull()
    f.picks.open = WF_PATH
    expect((await f.svc.loadWorkflow())!.name).toBe('flow.json')
  })
})

describe('checkMeasure', () => {
  it('blocks missing and unsafe workflow inputs before starting', async () => {
    const f = setup()
    const wf = workflow() as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    wf['21'] = { class_type: 'LoadImage', inputs: { image: 'pasted/x.png [output]' } }
    wf['12'].inputs.image = ['21', 0]
    f.files[WF_PATH] = JSON.stringify(wf)
    const missing = await f.svc.checkMeasure(mreq())
    expect(codes(missing)).toContain('block:input-missing')
    expect(missing.issues.find((i) => i.code === 'input-missing')?.message).toContain("pasted/x.png from ComfyUI's output folder")
    wf['21'].inputs.image = '../x.png'
    f.files[WF_PATH] = JSON.stringify(wf)
    expect(codes(await f.svc.checkMeasure(mreq()))).toContain('block:input-name')
  })
  it('a good request has no block; it lists the extra files and the runs', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(mreq())
    expect(codes(c)).toEqual([])
    expect(c.runs).toBe(3)
    expect(c.extraFiles).toEqual([
      { comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true },
      { comfyFolder: 'vae', name: 'sub/vae.safetensors', found: true }
    ])
    // The check starts nothing but `mqo inspect` of the source, asks WSL nothing, and a local measure never runs node-packs.
    // Old: no spawn, and no script with node-packs.
    expect(f.host.runs.map((r) => r.spec.target[2])).toEqual(['inspect'])
    expect(f.rentalStarts).toBe(0)
    expect(existsSync(f.runDir)).toBe(false)
  })

  it('blocks an invalid request, a missing file, an unreadable workflow and a quantized source', async () => {
    const f = setup()
    expect(codes(await f.svc.checkMeasure(mreq({ prompts: [] })))).toContain('block:invalid-request')
    const vae = modelFile(f, 'vae/sub/vae.safetensors')
    rmSync(vae)
    const missing = await f.svc.checkMeasure(mreq())
    expect(codes(missing)).toEqual(['block:file-missing'])
    expect(missing.issues[0].message).toContain('sub/vae.safetensors')
    expect(missing.extraFiles[1].found).toBe(false)
    writeFileSync(vae, '')
    expect(codes(await f.svc.checkMeasure(mreq({ workflowPath: 'C:\\gone.json' })))).toEqual(['block:workflow'])
    // Another file now: the answer for the old one is not asked for again.
    writeFileSync(f.source, Buffer.alloc(4001))
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['block:source'])
  })

  it('blocks files whose folders hide each other, and needs no file for pixel_space', async () => {
    const f = setup()
    const wf = workflow() as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    wf['21'] = { class_type: 'LoraLoaderModelOnly', inputs: { model: ['1', 0], lora_name: 'a/x.safetensors', strength_model: 1 } }
    wf['22'] = { class_type: 'LoraLoaderModelOnly', inputs: { model: ['21', 0], lora_name: 'b/y.safetensors', strength_model: 1 } }
    wf['6'].inputs.model = ['22', 0]
    wf['3'].inputs.vae_name = 'pixel_space'
    f.files[WF_PATH] = JSON.stringify(wf)
    for (const n of ['a/x', 'b/y']) {
      mkdirSync(win32.dirname(modelFile(f, `loras/${n}.safetensors`)), { recursive: true })
      writeFileSync(modelFile(f, `loras/${n}.safetensors`), '')
    }
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
    // One copy too many is fine: the engine searches folder a first.
    writeFileSync(modelFile(f, 'loras/b/x.safetensors'), '')
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
    writeFileSync(modelFile(f, 'loras/a/y.safetensors'), '')
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['block:file-shadowed', 'block:file-shadowed'])
    wf['3'].inputs.vae_name = 'taesd'
    f.files[WF_PATH] = JSON.stringify(wf)
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['info:vae-approx', 'block:file-shadowed', 'block:file-shadowed'])
  })

  it('blocks a source whose layer names ComfyUI converts', async () => {
    const f = setup()
    const layer = inspectData().layers[0]
    f.inspectJson = JSON.stringify(inspectData({ layers: ['x_embedder', 'single_transformer_blocks.0.attn.to_q'].map((name) => ({ ...layer, name })) }))
    const c = await f.svc.checkMeasure(mreq())
    expect(codes(c)).toEqual(['block:source'])
    expect(c.issues[0].message).toContain('diffusers')
  })

  it('finds a text encoder in the older clip folder', async () => {
    const f = setup()
    rmSync(modelFile(f, 'text_encoders/enc.safetensors'))
    mkdirSync(modelFile(f, 'clip'), { recursive: true })
    writeFileSync(modelFile(f, 'clip/enc.safetensors'), '')
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
  })

  it('asks for a confirmation on cpu, own server and a busy card, and shows info', async () => {
    const f = setup()
    expect(codes(await f.svc.checkMeasure(mreq({ device: { kind: 'cpu' } })))).toEqual(['confirm:cpu-slow'])
    f.ownGpu = 0
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['confirm:gpu-own-server'])
    f.ownGpu = null
    f.gpus[0].memoryUsedMiB = 30000
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['confirm:gpu-busy'])
    f.gpus[0].memoryUsedMiB = 0
    // Old: no systemd-run with a memory cap asked to confirm 'no-mem-cap', and the tool check was cached for a minute.
    // Now the cap always goes to the engine's guard (no confirm), and the lpips folder is read on every check.
    rmSync(f.lpipsDir, { recursive: true, force: true })
    f.gpus[0].name = 'NVIDIA GeForce RTX 4090'
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['info:no-nvfp4-speed', 'info:lpips-missing'])
    expect(codes(await f.svc.checkMeasure(mreq({ memCapGb: null })))).toEqual(['info:no-nvfp4-speed', 'info:lpips-missing'])
  })

  it('blocks a card the ComfyUI server on port 8188 uses; another card, no server and the CPU are fine', async () => {
    const f = setup()
    f.serverStats = { gpuIndexes: [0] }
    const c = await f.svc.checkMeasure(mreq())
    expect(codes(c)).toEqual(['block:gpu-comfy-server'])
    expect(c.issues[0].message).toBe('Your ComfyUI server on port 8188 uses this card. Choose another card or the CPU.')
    await expect(f.svc.startMeasure(mreq())).rejects.toThrow('Your ComfyUI server on port 8188 uses this card. Choose another card or the CPU.')
    expect(engineRun(f, 'run')).toBeNull()
    expect(existsSync(f.runDir)).toBe(false)
    expect(f.svc.measureJobs()).toHaveLength(0)
    f.serverStats = { gpuIndexes: [1] }
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
    // null: nothing listens on 8188 (the connection was refused), so there is no server to share the card with.
    f.serverStats = null
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
    // Old: a server that throws was no reason to refuse. Now a throw means the server is there but its card is unknown
    // (a timeout, a reply that is not OK or not ComfyUI's): a GPU run is blocked.
    const unknown = 'Your ComfyUI server on port 8188 did not answer in time, so the card it uses is unknown. Try again, or choose another card or the CPU.'
    const d = (f.svc as unknown as { d: { comfyServerStats: () => Promise<unknown> } }).d
    d.comfyServerStats = async () => {
      throw new Error('The operation was aborted due to timeout')
    }
    const blocked = await f.svc.checkMeasure(mreq())
    expect(codes(blocked)).toEqual(['block:gpu-comfy-server'])
    expect(blocked.issues[0].message).toBe(unknown)
    await expect(f.svc.startMeasure(mreq())).rejects.toThrow(unknown)
    expect(engineRun(f, 'run')).toBeNull()
    expect(existsSync(f.runDir)).toBe(false)
    // ... and a CPU run is not asked, so it goes on.
    expect(codes(await f.svc.checkMeasure(mreq({ device: { kind: 'cpu' } })))).toEqual(['confirm:cpu-slow'])
    // The CPU does not ask the server at all.
    let asked = 0
    d.comfyServerStats = async () => {
      asked++
      return { gpuIndexes: [0, 1] }
    }
    expect(codes(await f.svc.checkMeasure(mreq({ device: { kind: 'cpu' } })))).toEqual(['confirm:cpu-slow'])
    expect(asked).toBe(0)
  })

  it('blocks while another run is going', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    expect(codes(await f.svc.checkMeasure(mreq()))).toContain('block:busy')
    f.svc.cancelMeasure('q-test-1')
    await until(() => lastM(f).status === 'cancelled', 'cancel')
    expect(h.stops).toHaveLength(1)
  })
})

describe('startMeasure', () => {
  it('sends workflow inputs and rewrites their names in the saved workflow', async () => {
    const f = setup()
    const wf = workflow() as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    wf['21'] = { class_type: 'LoadImage', inputs: { image: 'pasted/x.png' } }
    wf['22'] = { class_type: 'LoadImage', inputs: { image: 'x.png [output]' } }
    wf['12'].inputs.image = ['21', 0]
    wf['12'].inputs.other = ['22', 0]
    f.files[WF_PATH] = JSON.stringify(wf)
    const inPasted = win32.join(f.tree.comfy, 'input', 'pasted', 'x.png')
    const inOutput = win32.join(f.tree.comfy, 'output', 'x.png')
    mkdirSync(win32.dirname(inPasted), { recursive: true })
    mkdirSync(win32.dirname(inOutput), { recursive: true })
    writeFileSync(inPasted, 'png')
    writeFileSync(inOutput, 'png')
    await f.svc.startMeasure(mreq())
    // Old: the WSL paths /home/jeff/ComfyUI/input/pasted/x.png and .../output/x.png. Now the real Windows paths.
    const job = JSON.parse(readFileSync(runFile(f, 'job.json'), 'utf8'))
    expect(job.input_files).toEqual([
      { source: inPasted, name: 'x.png' },
      { source: inOutput, name: '2_x.png' }
    ])
    const saved = JSON.parse(readFileSync(runFile(f, 'workflow.json'), 'utf8'))
    expect(saved['21'].inputs.image).toBe('x.png')
    expect(saved['22'].inputs.image).toBe('2_x.png')
    const h = await measuring(f)
    h.exit(2)
    await until(() => lastM(f).status === 'error', 'end')
  })
  it('refuses a block and an unconfirmed confirm code, accepts a confirmed one', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(mreq({ prompts: [] }))).rejects.toThrow(/prompts/)
    await expect(f.svc.startMeasure(mreq({ device: { kind: 'cpu' } }))).rejects.toThrow(/Confirm first: Measuring on the CPU/)
    expect(f.svc.measureJobs()).toHaveLength(0)
    expect(existsSync(f.runDir)).toBe(false)
    // the failed starts released the run slot
    const job = await f.svc.startMeasure(mreq({ device: { kind: 'cpu' }, confirmed: ['cpu-slow'] }))
    expect(job.kind).toBe('measure')
    const h = await measuring(f)
    // A CPU run sees no GPU and is not asked to check one.
    expect(h.spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(Object.keys(h.spec.env ?? {}).some((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU')).toBe(false)
    expect(JSON.parse(readFileSync(runFile(f, 'job.json'), 'utf8')).local).not.toHaveProperty('cuda_device')
    h.exit(2)
    await until(() => lastM(f).status === 'error', 'end')
  })

  it('writes workflow.json and job.json, runs mqo, follows the stages, stores the report and measures the captures', async () => {
    const f = setup()
    const job = await f.svc.startMeasure(mreq())
    expect(job).toMatchObject({ id: 'q-test-1', kind: 'measure', status: 'running', stage: 'install', runDir: f.runDir, reportId: null, captureBytes: null })

    const wf = JSON.parse(readFileSync(runFile(f, 'workflow.json'), 'utf8')) as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    expect(wf['13'].class_type).toBe('PreviewImage')
    expect(wf['3'].inputs.vae_name).toBe('vae.safetensors')
    expect(wf['4'].inputs.text).toBe('a red fox')
    const jobJson = JSON.parse(readFileSync(runFile(f, 'job.json'), 'utf8'))
    expect(jobJson).not.toHaveProperty('input_files')
    expect(jobJson).not.toHaveProperty('custom_node_packs')
    expect(jobJson).toMatchObject({
      schema: 'mqo/1',
      kind: 'job',
      target: 'local',
      model: { source: f.source },
      workflow: 'workflow.json',
      model_node: '1',
      extra_files: [
        { comfy_folder: 'text_encoders', name: 'enc.safetensors', source: modelFile(f, 'text_encoders/enc.safetensors') },
        { comfy_folder: 'vae', name: 'vae.safetensors', source: modelFile(f, 'vae/sub/vae.safetensors') }
      ],
      calibration: { prompts: ['a red fox', 'a cat'], seeds: [1, 2, 3], steps: 8, max_tokens_per_layer: 512, timestep_samples: 4 },
      output: { dir: f.runDir }
    })
    // Old: `systemd-run --user --scope` with MemoryMax around mqo. Now the memory cap is the engine guard's limit.
    expect(jobJson.local).toEqual({ comfy_root: f.tree.comfy, cuda_device: 0, load_custom_nodes: false, max_ram_gb: 48 })
    expect(JSON.stringify(jobJson)).not.toMatch(/hf_token|secret|password|api_key/i)

    const p = await measuring(f)
    // Old: `cd -- '<run>'` and `-m mqo 'run' 'job.json'` in a bash script. Now the wrapper with the run folder as cwd.
    expect(p.spec.target).toEqual([pythonOf(f.tree.settings), win32.join(HELPERS, 'mqo_run.py'), 'run', 'job.json'])
    expect(p.spec.cwd).toBe(f.runDir)
    expect(p.spec.memLimitBytes ?? 0).toBe(0)
    // Old: no CUDA_VISIBLE_DEVICES in the script. Now none either, and the wrapper checks the card's name.
    expect(p.spec.env?.CUDA_VISIBLE_DEVICES).toBeUndefined()
    expect(p.spec.env).toMatchObject({ RULZ_EXPECT_GPU: 'NVIDIA GeForce RTX 5090', HF_HUB_OFFLINE: '1', RULZ_MQO_USER_DIR: runFile(f, 'comfy-user') })
    expect(f.verifyCalls).toHaveLength(1)

    p.err(`${ENGINE_GUARD}\n${GUARD}\n`)
    p.err('[mqo] 300 quantizable layers in x.safetensors\n[mqo] calibration run 1/3 seed=1\n')
    await until(() => lastM(f).stage === 'calibrate', 'calibrate stage')
    expect(lastM(f).progress).toEqual({ done: 0, total: 3 })
    p.err('[mqo] calibration run 3/3 seed=3\n')
    await until(() => lastM(f).progress?.done === 2, 'run 3')
    p.err('[mqo] measured 10/300 layers\n')
    await until(() => lastM(f).stage === 'measure', 'measure stage')
    expect(lastM(f).progress).toEqual({ done: 10, total: 300 })
    p.err('[mqo] done: x\n')
    leaveFiles(f)
    p.exit(0)
    await until(() => lastM(f).status === 'done', 'done')

    const done = lastM(f)
    expect(done.reportId).toBe('r-1')
    // Old: the size came from `du` in WSL (RULZ_DU=4096). Now the calibration folder is counted on Windows.
    expect(done.captureBytes).toBe(4096)
    expect(done.error).toBeNull()
    expect(f.reports.added).toHaveLength(1)
    expect(f.reports.added[0].opts).toEqual({ origin: 'measured', source: 'x.safetensors', measureJobId: 'q-test-1' })
    // the report was stored before the job reached done
    expect(f.events.indexOf('reportsChanged')).toBeLessThan(f.events.indexOf('measureJob:done'))
    expect(f.svc.measureJobs()).toHaveLength(1)
    expect(f.svc.jobs()).toHaveLength(0)
    expect(f.svc.log('q-test-1')).toContain('[mqo] measured 10/300 layers')
    expect(readFileSync(runFile(f, 'run.log'), 'utf8')).toContain('[mqo] measured 10/300 layers')
    expect(f.rentalStarts).toBe(0)
  })

  it('on a PC with little memory the default memory cap is not sent, so the guard keeps its own lower limit', async () => {
    const f = setup()
    // 32 GiB: the guard's default (70 %, 22.4 GB) is below the default cap of 48 GiB, which would have raised it.
    ;(f.svc as unknown as { d: { totalMemory: () => number } }).d.totalMemory = () => 32 * 1024 ** 3
    await f.svc.startMeasure(mreq())
    expect(JSON.parse(readFileSync(runFile(f, 'job.json'), 'utf8')).local).not.toHaveProperty('max_ram_gb')
    const h = await measuring(f)
    h.exit(2)
    await until(() => lastM(f).status === 'error', 'end')
    const g = setup()
    ;(g.svc as unknown as { d: { totalMemory: () => number } }).d.totalMemory = () => 32 * 1024 ** 3
    await g.svc.startMeasure(mreq({ memCapGb: 16 }))
    expect(JSON.parse(readFileSync(runFile(g, 'job.json'), 'utf8')).local.max_ram_gb).toBe(16)
    const k = await measuring(g)
    k.exit(2)
    await until(() => lastM(g).status === 'error', 'end')
  })

  it('a GPU run is refused when the card is not in the list of cards (its name is needed)', async () => {
    const f = setup()
    // checkMeasure blocks a missing card; startMeasure must also never start a GPU run without the card's name.
    await expect(f.svc.startMeasure(mreq({ device: { kind: 'gpu', index: 7 } }))).rejects.toThrow()
    expect(engineRun(f, 'run')).toBeNull()
    expect(existsSync(f.runDir)).toBe(false)
  })

  it('one run at a time across quick, mix and measure', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    await expect(f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/already going/)
    await expect(f.svc.startMeasure(mreq())).rejects.toThrow(/already going/)
    await expect(f.svc.buildMix({ reportId: 'r', mixId: 'm', outputName: 'o' })).rejects.toThrow(/already going/)
    const h = await measuring(f)
    h.exit(2)
    await until(() => lastM(f).status === 'error', 'end')
  })

  it('turns exit codes into plain messages and still measures the captures', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    h.err(`${ENGINE_GUARD}\n${GUARD}\n`)
    leaveFiles(f, null)
    h.err('mqo: RAM guard stopped the run (exit 86): out of memory\n')
    h.exit(86)
    await until(() => lastM(f).status === 'error', 'end')
    // Old: /^mqo stopped to protect WSL's memory\./. Now the guard's limit from the wrapper's marker.
    expect(lastM(f).error).toMatch(/^The memory guard stopped the run before this PC ran out of memory \(its limit: stop at 30\.0 GB used by mqo or under 4\.0 GB available\)\./)
    expect(lastM(f).error).toContain('out of memory')
    expect(lastM(f).captureBytes).toBe(4096)
    expect(f.reports.added).toHaveLength(0)

    const g = setup()
    await g.svc.startMeasure(mreq())
    const k = await measuring(g)
    k.err('mqo: error: no prompt text input could be located\n')
    k.exit(2)
    await until(() => lastM(g).status === 'error', 'end')
    expect(lastM(g).error).toBe('mqo: no prompt text input could be located')

    const w = setup()
    await w.svc.startMeasure(mreq())
    const n = await measuring(w)
    n.err('mqo_run: memory guard did not start\n')
    n.exit(88)
    await until(() => lastM(w).status === 'error', 'end')
    expect(lastM(w).error).toMatch(/^The memory guard could not be set up, so the run was refused: memory guard did not start\./)
  })

  it('a run without the wrapper marker on stderr fails and stores no report, even with a fake marker on stdout', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    // stdout carries model and node output: a marker there never counts, and a progress line before the real one stops the run.
    h.say(`${GUARD}\n`)
    h.err('[mqo] calibration run 1/3 seed=1\n')
    await until(() => lastM(f).status !== 'running', 'stopped')
    expect(h.stops).toHaveLength(1)
    expect(lastM(f).status).toBe('error')
    expect(lastM(f).error).toBe(GUARD_MISSING_MESSAGE)
    expect(f.reports.added).toHaveLength(0)

    const g = setup()
    await g.svc.startMeasure(mreq())
    const k = await measuring(g)
    leaveFiles(g)
    k.exit(0)
    await until(() => lastM(g).status !== 'running', 'end')
    expect(lastM(g).error).toBe(GUARD_MISSING_MESSAGE)
    expect(g.reports.added).toHaveLength(0)
    expect(lastM(g).reportId).toBeNull()
  })

  it('cancel stops the engine (Ctrl+C, closing the job, ending the host), then reports cancelled', async () => {
    const f = setup()
    const job = await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    h.err(`${GUARD}\n[mqo] calibration run 1/3 seed=1\n`)
    leaveFiles(f, null)
    await tick()
    f.svc.cancelMeasure(job.id)
    await until(() => lastM(f).status === 'cancelled', 'cancelled')
    // Old: `kill -s INT 222` guarded by the start time 6000, and no `kill -s KILL`. Now one stop of the host, each step
    // waiting killMs; Ctrl+C ended it, so nothing harder was needed.
    expect(h.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    expect(lastM(f).error).toBeNull()
    expect(lastM(f).captureBytes).toBe(4096)
    expect(() => f.svc.cancel(job.id)).toThrow(/measurement/)
  })

  it('a stop Windows does not confirm keeps the run folder and says so', async () => {
    const f = setup()
    const job = await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    h.onStop = () => ({ exited: false, step: 'taskkill' })
    h.err(`${GUARD}\n`)
    f.svc.cancelMeasure(job.id)
    await until(() => lastM(f).status !== 'running', 'end')
    expect(lastM(f).status).toBe('error')
    expect(lastM(f).error).toContain(`The run folder ${f.runDir} was kept because the process may still be running.`)
    expect(lastM(f).captureBytes).toBeNull()
    expect(existsSync(runFile(f, 'job.json'))).toBe(true)
  })

  it('keeps the way to report.json when the report cannot be stored or read', async () => {
    const f = setup()
    f.reports.failAdd = true
    await f.svc.startMeasure(mreq())
    finishMeasure(f, await measuring(f))
    await until(() => lastM(f).status === 'error', 'end')
    expect(lastM(f).error).toContain('could not be stored: disk full')
    expect(lastM(f).error).toContain(runFile(f, 'report.json'))
    expect(lastM(f).reportId).toBeNull()
  })

  it('a report that is not there is an error that names its path; nothing is asked of WSL', async () => {
    // Old: 'reads the report through WSL when the UNC path cannot be read' (`cat -- <run>/report.json`). Now the run
    // folder is on Windows: the report is read from it directly, and a missing one says where it was expected.
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    h.err(`${GUARD}\n`)
    leaveFiles(f, null)
    h.exit(0)
    await until(() => lastM(f).status === 'error', 'end')
    expect(lastM(f).error).toMatch(/^The measurement finished but its report could not be read: /)
    expect(lastM(f).error).toContain(`It is in ${runFile(f, 'report.json')}.`)
    expect(f.rentalStarts).toBe(0)
  })
})

describe('deleteCaptures', () => {
  it('deletes only the calibration folder of a finished measurement of this session', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    await expect(f.svc.deleteCaptures('q-test-1')).rejects.toThrow(/still running/)
    finishMeasure(f, h)
    await until(() => lastM(f).status === 'done', 'done')
    await expect(f.svc.deleteCaptures('nope')).rejects.toThrow(/not known/)
    const j = await f.svc.deleteCaptures('q-test-1')
    expect(j.captureBytes).toBe(0)
    expect(lastM(f).captureBytes).toBe(0)
    // Old: one `RULZ_DELETED` script naming '<run>/calibration' and not report.json. Now the folder itself is removed.
    expect(existsSync(runFile(f, 'calibration'))).toBe(false)
    expect(existsSync(runFile(f, 'report.json'))).toBe(true)
    expect(existsSync(runFile(f, 'job.json'))).toBe(true)
    expect(existsSync(runFile(f, 'workflow.json'))).toBe(true)
    expect(f.rentalStarts).toBe(0)
  })

  it('a calibration folder that is a link (junction) is refused, and what it points to stays', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    const h = await measuring(f)
    h.err(`${GUARD}\n`)
    leaveFiles(f)
    rmSync(runFile(f, 'calibration'), { recursive: true, force: true })
    const elsewhere = win32.join(f.tree.dir, 'elsewhere')
    mkdirSync(elsewhere, { recursive: true })
    writeFileSync(win32.join(elsewhere, 'keep.bin'), 'keep')
    symlinkSync(elsewhere, runFile(f, 'calibration'), 'junction')
    h.exit(0)
    await until(() => lastM(f).status === 'done', 'done')
    await expect(f.svc.deleteCaptures('q-test-1')).rejects.toThrow(/is a link/)
    expect(readFileSync(win32.join(elsewhere, 'keep.bin'), 'utf8')).toBe('keep')
  })
})

describe('reports and mixes', () => {
  // setReportSource and buildMix (the checksum, the build and the mix sidecar) run on Windows and are tested in
  // quant-win-service.test.ts ('report source and mix builds on Windows').
  it('imports a report (dialog or path), marks it imported and broadcasts', async () => {
    const f = setup()
    expect(await f.svc.importReport()).toBeNull()
    f.picks.open = 'C:\\r\\report.json'
    f.files['C:\\r\\report.json'] = JSON.stringify(reportObj())
    const meta = (await f.svc.importReport())!
    expect(meta.origin).toBe('imported')
    expect(f.reports.added[0].opts).toEqual({ origin: 'imported', source: null, measureJobId: null })
    expect(f.events).toContain('reportsChanged')
    await expect(f.svc.importReport('C:\\r\\none.json')).rejects.toThrow(/ENOENT/)
    expect(await f.svc.reports()).toHaveLength(1)
    expect((await f.svc.report(meta.id)).report.model.name).toBe('x.safetensors')
    await f.svc.deleteReport(meta.id)
    expect(await f.svc.reports()).toHaveLength(0)
  })

  it('refuses an imported report the optimizer cannot use, before storing it', async () => {
    const f = setup()
    const bad = reportObj() as { layers: Array<{ allowed: string[] }> }
    bad.layers[0].allowed = ['fp6_future']
    f.files['C:\\r\\bad.json'] = JSON.stringify(bad)
    await expect(f.svc.importReport('C:\\r\\bad.json')).rejects.toThrow(/allows no known format/)
    f.files['C:\\r\\junk.json'] = '{ not json'
    await expect(f.svc.importReport('C:\\r\\junk.json')).rejects.toThrow(/not valid JSON/)
    expect(f.reports.added).toHaveLength(0)
  })

  const withMix = async (f: Fake, source: string | null = 'x.safetensors'): Promise<{ meta: QuantReportMeta; mix: QuantMix }> => {
    f.files['C:\\r\\x.json'] = JSON.stringify(reportObj())
    const meta = (await f.svc.importReport('C:\\r\\x.json'))!
    if (source) await f.reports.setSource(meta.id, source)
    const mix: QuantMix = {
      id: 'm-1',
      name: 'Small',
      settings: { mode: 'error_budget', budget: 0.08, targetGb: 0, speedWeight: 0.25, int8Threshold: 0.01, pins: {} },
      createdAt: 1,
      updatedAt: 1
    }
    await f.svc.saveMixes(meta.id, [mix])
    return { meta: f.reports.items.get(meta.id)!.meta, mix }
  }

  it('exports a mix recipe made by the optimizer, through a save dialog', async () => {
    const f = setup()
    const { meta } = await withMix(f)
    expect(await f.svc.exportRecipe(meta.id, 'm-1')).toBeNull()
    f.picks.save = 'C:\\out\\recipe.json'
    expect(await f.svc.exportRecipe(meta.id, 'm-1')).toBe('C:\\out\\recipe.json')
    const recipe = JSON.parse(f.saved[0].text)
    expect(recipe).toMatchObject({ kind: 'recipe', report_sha256: 'c'.repeat(64), output_name: 'x_Small.safetensors' })
    expect(f.saved[0].text.endsWith('}\n')).toBe(true)
    await expect(f.svc.exportRecipe(meta.id, 'nope')).rejects.toThrow(/not known/)
  })

  it('the page cannot start a build with format mix through quant:start', async () => {
    const f = setup()
    await expect(f.svc.start({ source: 'x.safetensors', format: 'mix', outputName: 'o' })).rejects.toThrow(/int8_convrot, w6a8 or nvfp4/)
  })
})

describe('askComfyServerStats: only a refused connection means no server (fix round item 1)', () => {
  const ok = (body: unknown, status = 200): typeof fetch =>
    (async () => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status })) as unknown as typeof fetch
  const stats = { system: { argv: ['main.py'] }, devices: [{ name: 'cuda:0 NVIDIA GeForce RTX 3090 : cudaMallocAsync' }] }

  it('a ComfyUI reply gives the cards it uses', async () => {
    expect(await askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: ok(stats) })).toEqual({ gpuIndexes: [1] })
  })

  it('a device that is neither a CPU nor a listed card leaves the card unknown (throws)', async () => {
    const ask = (devices: unknown[]) => askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: ok({ system: {}, devices }) })
    expect(await ask([{ name: 'cpu' }])).toEqual({ gpuIndexes: [] })
    for (const bad of [[], [{ name: 'cuda:0 Unknown GPU' }], [{}], [{ name: 'cpu' }, { name: 'cuda:1 Unknown GPU' }], [{ name: 'cuda:0 NVIDIA GeForce RTX 3090' }, 7]]) {
      await expect(ask(bad), JSON.stringify(bad)).rejects.toThrow(/not in the list of cards/)
    }
  })

  it('a refused connection (as undici reports it, also as an AggregateError) is null', async () => {
    const refused = (err: unknown): typeof fetch => (async () => {
      throw err
    }) as unknown as typeof fetch
    const one = new TypeError('fetch failed', { cause: Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:8188'), { code: 'ECONNREFUSED' }) })
    const both = new TypeError('fetch failed', {
      cause: Object.assign(new AggregateError([Object.assign(new Error('a'), { code: 'ECONNREFUSED' }), Object.assign(new Error('b'), { code: 'ECONNREFUSED' })]), { code: undefined })
    })
    expect(await askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: refused(one) })).toBeNull()
    expect(await askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: refused(both) })).toBeNull()
  })

  it('a real port with nothing listening is refused, so null (a free local port, never 8188)', async () => {
    const srv = createServer()
    await new Promise<void>((r) => srv.listen(0, '127.0.0.1', () => r()))
    const port = (srv.address() as AddressInfo).port
    await new Promise<void>((r) => srv.close(() => r()))
    expect(port).not.toBe(8188)
    // At the app's own timeout (1500 ms): a refused loopback connect was measured at 1-24 ms here.
    expect(await askComfyServerStats(`http://127.0.0.1:${port}`, GPUS)).toBeNull()
  })

  it('a timeout, a reply that is not OK, not JSON or not ComfyUI throws (the card is unknown)', async () => {
    const hang = (async (_u: unknown, init?: RequestInit) =>
      new Promise((_r, reject) => init?.signal?.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' }))))) as unknown as typeof fetch
    await expect(askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: hang, timeoutMs: 20 })).rejects.toThrow()
    await expect(askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: ok('busy', 503) })).rejects.toThrow(/HTTP 503/)
    await expect(askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: ok('<html>') })).rejects.toThrow()
    await expect(askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: ok({ hello: 1 }) })).rejects.toThrow(/not a ComfyUI reply/)
    const reset = (async () => {
      throw new TypeError('fetch failed', { cause: Object.assign(new Error('read ECONNRESET'), { code: 'ECONNRESET' }) })
    }) as unknown as typeof fetch
    await expect(askComfyServerStats('http://127.0.0.1:8188', GPUS, { fetch: reset })).rejects.toThrow()
  })
})

describe('safeModelName: names Windows cannot hold (fix round item 7)', () => {
  it('refuses device names with any extension, ":" streams and a trailing dot or space', () => {
    for (const bad of ['con.safetensors', 'NUL.safetensors', 'sub/aux.x.safetensors', 'com1.safetensors', 'LPT9.safetensors', 'prn', 'a.safetensors:evil', 'x.safetensors.', 'x.safetensors ', 'dir./x.safetensors', 'dir /x.safetensors']) {
      expect(safeModelName(bad), bad).toBe(false)
    }
    for (const good of ['x.safetensors', 'sub/x.safetensors', 'console.safetensors', 'com10.safetensors', '..x.safetensors', 'my model.safetensors']) {
      expect(safeModelName(good), good).toBe(true)
    }
  })
})
