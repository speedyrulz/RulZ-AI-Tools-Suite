import { EventEmitter } from 'node:events'
import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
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
import { QuantService, type QuantOptimizerApi, type QuantReportsApi } from '../src/main/quant/service'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/jeff/ComfyUI/models'
const INSTALL = '/home/jeff/.rulz-model-merger/mqo/abcdef012345'
const RUNDIR = '/home/jeff/.rulz-model-merger/quant/q-test-1'
const SHA = 'a'.repeat(64)
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }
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

interface Spawned {
  script: string
  out: (t: string) => void
  err: (t: string) => void
  close: (code: number | null) => void
}

interface Fake {
  svc: QuantService
  reports: ReturnType<typeof fakeReports>
  scripts: string[]
  spawned: Spawned[]
  written: Array<{ path: string; text: string }>
  jobs: QuantJob[]
  mjobs: QuantMeasureJob[]
  events: string[]
  present: Set<string>
  inspectJson: string
  systemd: string
  duOut: string
  statOut: string
  hashOut: string
  files: Record<string, string>
  reportText: string | null
  saved: Array<{ path: string; text: string }>
  picks: { open: string | null; save: string | null }
  gpus: Array<{ index: number; name: string; busId: string; memoryUsedMiB: number; memoryTotalMiB: number; utilizationPct: number; temperatureC: number | null }>
  ownGpu: number | null
}

function setup(): Fake {
  const f = {} as Fake
  f.reports = fakeReports()
  f.scripts = []
  f.spawned = []
  f.written = []
  f.jobs = []
  f.mjobs = []
  f.events = []
  f.saved = []
  f.picks = { open: null, save: null }
  f.present = new Set([`${MODELS}/text_encoders/enc.safetensors`, `${MODELS}/vae/sub/vae.safetensors`])
  f.inspectJson = JSON.stringify({ ...inspectData(), metadata: {} })
  f.systemd = 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=0.1.4\n'
  f.duOut = 'RULZ_DU=4096\n'
  f.statOut = 'RULZ_SIZE=4000\nRULZ_AVAIL=999999999999\n'
  f.hashOut = `${SHA}  x\n`
  f.files = { [WF_PATH]: JSON.stringify(workflow()) }
  f.reportText = JSON.stringify(reportObj())
  f.gpus = [{ index: 1, name: 'NVIDIA GeForce RTX 5090', busId: '0000:01:00.0', memoryUsedMiB: 500, memoryTotalMiB: 32000, utilizationPct: 0, temperatureC: 40 }]
  f.ownGpu = null
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      if (script.includes('RULZ_RUNDIR')) return { code: 0, stdout: `RULZ_RUNDIR=${RUNDIR}\n`, stderr: '' }
      if (script.includes('RULZ_INSTALLED')) return { code: 0, stdout: `RULZ_INSTALL=${INSTALL}\nRULZ_INSTALLED=skip\n`, stderr: '' }
      if (script.includes('RULZ_COMFYROOT')) return { code: 0, stdout: 'RULZ_COMFYROOT=/home/jeff/ComfyUI\n', stderr: '' }
      if (script.includes('RULZ_CHK_')) return { code: 0, stdout: f.systemd, stderr: '' }
      if (script.includes('RULZ_XFILE')) {
        const out: string[] = []
        script.split('\n').forEach((line) => {
          // input files: P=<path>; B=<folder>; ... (a present path is inside its folder in these fakes)
          const input = /^P='([^']*)'; B='[^']*';.*RULZ_XFILE\|(\d+)\|/.exec(line)
          if (input) {
            if (f.present.has(input[1])) out.push(`RULZ_XFILE|${input[2]}|${input[1]}`)
            return
          }
          const m = /^for P in (.*); do if/.exec(line)
          if (!m) return
          const idx = /RULZ_XFILE\|(\d+)\|/.exec(line)![1]
          const cands = [...m[1].matchAll(/'([^']*)'/g)].map((x) => x[1])
          const hit = cands.find((c) => f.present.has(c))
          if (hit) out.push(`RULZ_XFILE|${idx}|${hit}`)
        })
        return { code: 0, stdout: `${out.join('\n')}\n`, stderr: '' }
      }
      if (script.includes('RULZ_SIZE')) return { code: 0, stdout: f.statOut, stderr: '' }
      if (script.includes('-m mqo')) return { code: 0, stdout: f.inspectJson, stderr: '' }
      if (script.includes('RULZ_DU=')) return { code: 0, stdout: f.duOut, stderr: '' }
      if (script.includes('RULZ_DELETED')) return { code: 0, stdout: 'RULZ_DELETED=1\n', stderr: '' }
      // The move script names its part file with sha256sum: route it before the hash check.
      if (script.includes('mv -n')) {
        return { code: 0, stdout: `RULZ_SIDECAR=${MODELS}/diffusion_models/quantized/out.safetensors.recipe.json\nRULZ_MOVED=${MODELS}/diffusion_models/quantized/out.safetensors\n`, stderr: '' }
      }
      if (script.includes('sha256sum')) return { code: 0, stdout: f.hashOut, stderr: '' }
      if (script.startsWith('cat -- ')) return { code: 0, stdout: f.reportText ?? '', stderr: '' }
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
    reports: f.reports,
    optimizer: fakeOptimizer,
    listGpus: async () => f.gpus,
    computeCaps: async () => ({}),
    ownServerGpu: () => f.ownGpu,
    readFileText: async (p) => {
      if (p in f.files) return f.files[p]
      throw new Error('ENOENT: no such file')
    },
    readText: async () => {
      if (f.reportText === null) throw new Error('nope')
      return f.reportText
    },
    pickOpen: async () => f.picks.open,
    pickSave: async () => f.picks.save,
    writeLocal: async (path, text) => {
      f.saved.push({ path, text })
    }
  })
  f.svc.on('job', (j: QuantJob) => {
    f.jobs.push(j)
    f.events.push(`job:${j.status}`)
  })
  f.svc.on('measureJob', (j: QuantMeasureJob) => {
    f.mjobs.push(j)
    f.events.push(`measureJob:${j.status}`)
  })
  f.svc.on('reportsChanged', () => f.events.push('reportsChanged'))
  return f
}

const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 200; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

const mreq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: WF_PATH,
  prompts: ['a red fox', 'a cat'],
  seeds: [1, 2, 3],
  device: { kind: 'gpu', index: 1 },
  ...over
})
const lastM = (f: Fake): QuantMeasureJob => f.mjobs[f.mjobs.length - 1]
const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)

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
    // The check never starts anything and a local measure never runs node-packs.
    expect(f.spawned).toHaveLength(0)
    expect(f.scripts.some((s) => s.includes('node-packs'))).toBe(false)
  })

  it('blocks an invalid request, a missing file, an unreadable workflow and a quantized source', async () => {
    const f = setup()
    expect(codes(await f.svc.checkMeasure(mreq({ prompts: [] })))).toContain('block:invalid-request')
    f.present.delete(`${MODELS}/vae/sub/vae.safetensors`)
    const missing = await f.svc.checkMeasure(mreq())
    expect(codes(missing)).toEqual(['block:file-missing'])
    expect(missing.issues[0].message).toContain('sub/vae.safetensors')
    expect(missing.extraFiles[1].found).toBe(false)
    f.present.add(`${MODELS}/vae/sub/vae.safetensors`)
    expect(codes(await f.svc.checkMeasure(mreq({ workflowPath: 'C:\\gone.json' })))).toEqual(['block:workflow'])
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['block:source'])
  })

  it('finds a text encoder in the older clip folder', async () => {
    const f = setup()
    f.present.delete(`${MODELS}/text_encoders/enc.safetensors`)
    f.present.add(`${MODELS}/clip/enc.safetensors`)
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual([])
  })

  it('asks for a confirmation on cpu, own server, a busy card and a missing memory cap, and shows info', async () => {
    const f = setup()
    expect(codes(await f.svc.checkMeasure(mreq({ device: { kind: 'cpu' } })))).toEqual(['confirm:cpu-slow'])
    f.ownGpu = 1
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['confirm:gpu-own-server'])
    f.ownGpu = null
    f.gpus[0].memoryUsedMiB = 30000
    expect(codes(await f.svc.checkMeasure(mreq()))).toEqual(['confirm:gpu-busy'])
    f.gpus[0].memoryUsedMiB = 500
    f.systemd = 'RULZ_CHK_SYSTEMD=0\nRULZ_CHK_LPIPS=\n'
    // the tool check is cached for a minute, so the next case uses a fresh service
    const g = setup()
    g.systemd = 'RULZ_CHK_SYSTEMD=0\nRULZ_CHK_LPIPS=\n'
    g.gpus[0].name = 'NVIDIA GeForce RTX 4090'
    expect(codes(await g.svc.checkMeasure(mreq()))).toEqual(['info:no-nvfp4-speed', 'confirm:no-mem-cap', 'info:lpips-missing'])
  })

  it('blocks while another run is going', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    expect(codes(await f.svc.checkMeasure(mreq()))).toContain('block:busy')
    f.svc.cancelMeasure('q-test-1')
    f.spawned[0].close(130)
    await until(() => lastM(f).status === 'cancelled', 'cancel')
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
    f.present.add('/home/jeff/ComfyUI/input/pasted/x.png')
    f.present.add('/home/jeff/ComfyUI/output/x.png')
    await f.svc.startMeasure(mreq())
    const job = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/job.json`)!.text)
    expect(job.input_files).toEqual([
      { source: '/home/jeff/ComfyUI/input/pasted/x.png', name: 'x.png' },
      { source: '/home/jeff/ComfyUI/output/x.png', name: '2_x.png' }
    ])
    const saved = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/workflow.json`)!.text)
    expect(saved['21'].inputs.image).toBe('x.png')
    expect(saved['22'].inputs.image).toBe('2_x.png')
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].close(2)
    await until(() => lastM(f).status === 'error', 'end')
  })
  it('refuses a block and an unconfirmed confirm code, accepts a confirmed one', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(mreq({ prompts: [] }))).rejects.toThrow(/prompts/)
    await expect(f.svc.startMeasure(mreq({ device: { kind: 'cpu' } }))).rejects.toThrow(/Confirm first: Measuring on the CPU/)
    expect(f.svc.measureJobs()).toHaveLength(0)
    // the failed starts released the run slot
    const job = await f.svc.startMeasure(mreq({ device: { kind: 'cpu' }, confirmed: ['cpu-slow'] }))
    expect(job.kind).toBe('measure')
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].close(2)
    await until(() => lastM(f).status === 'error', 'end')
  })

  it('writes workflow.json and job.json, runs mqo, follows the stages, stores the report and measures the captures', async () => {
    const f = setup()
    const job = await f.svc.startMeasure(mreq())
    expect(job).toMatchObject({ id: 'q-test-1', kind: 'measure', status: 'running', stage: 'install', runDir: RUNDIR, reportId: null, captureBytes: null })

    const wf = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/workflow.json`)!.text) as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    expect(wf['13'].class_type).toBe('PreviewImage')
    expect(wf['3'].inputs.vae_name).toBe('vae.safetensors')
    expect(wf['4'].inputs.text).toBe('a red fox')
    const jobJson = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/job.json`)!.text)
    expect(jobJson).not.toHaveProperty('input_files')
    expect(jobJson).not.toHaveProperty('custom_node_packs')
    expect(f.scripts.some((s) => s.includes('node-packs'))).toBe(false)
    expect(jobJson).toMatchObject({
      schema: 'mqo/1',
      kind: 'job',
      target: 'local',
      model: { source: `${MODELS}/diffusion_models/x.safetensors` },
      workflow: 'workflow.json',
      model_node: '1',
      extra_files: [
        { comfy_folder: 'text_encoders', name: 'enc.safetensors', source: `${MODELS}/text_encoders/enc.safetensors` },
        { comfy_folder: 'vae', name: 'vae.safetensors', source: `${MODELS}/vae/sub/vae.safetensors` }
      ],
      calibration: { prompts: ['a red fox', 'a cat'], seeds: [1, 2, 3], steps: 8, max_tokens_per_layer: 512, timestep_samples: 4 },
      output: { dir: RUNDIR },
      local: { comfy_root: '/home/jeff/ComfyUI', cuda_device: 1, load_custom_nodes: false }
    })
    expect(JSON.stringify(jobJson)).not.toMatch(/hf_token|secret|password|api_key/i)

    await until(() => f.spawned.length === 1, 'spawn')
    const sc = f.spawned[0].script
    expect(sc).toContain(`cd -- '${RUNDIR}'`)
    expect(sc).toContain(`-m mqo 'run' 'job.json'`)
    expect(sc).toContain('systemd-run --user --scope')
    expect(sc).not.toContain('CUDA_VISIBLE_DEVICES')

    const p = f.spawned[0]
    p.out('RULZ_PID=222\nRULZ_START=6000\n')
    p.out('[mqo] 300 quantizable layers in x.safetensors\n[mqo] calibration run 1/3 seed=1\n')
    await until(() => lastM(f).stage === 'calibrate', 'calibrate stage')
    expect(lastM(f).progress).toEqual({ done: 0, total: 3 })
    p.out('[mqo] calibration run 3/3 seed=3\n')
    await until(() => lastM(f).progress?.done === 2, 'run 3')
    p.out('[mqo] measured 10/300 layers\n')
    await until(() => lastM(f).stage === 'measure', 'measure stage')
    expect(lastM(f).progress).toEqual({ done: 10, total: 300 })
    p.out('[mqo] done: /x\n')
    p.close(0)
    await until(() => lastM(f).status === 'done', 'done')

    const done = lastM(f)
    expect(done.reportId).toBe('r-1')
    expect(done.captureBytes).toBe(4096)
    expect(done.error).toBeNull()
    expect(f.reports.added).toHaveLength(1)
    expect(f.reports.added[0].opts).toEqual({ origin: 'measured', source: 'x.safetensors', measureJobId: 'q-test-1' })
    // the report was stored before the job reached done
    expect(f.events.indexOf('reportsChanged')).toBeLessThan(f.events.indexOf('measureJob:done'))
    expect(f.svc.measureJobs()).toHaveLength(1)
    expect(f.svc.jobs()).toHaveLength(0)
    expect(f.svc.log('q-test-1')).toContain('[mqo] measured 10/300 layers')
    expect(f.written.some((w) => w.path === `UNC:${RUNDIR}/run.log`)).toBe(true)
    // calibration folder size was asked for
    expect(f.scripts.some((s) => s.includes('RULZ_DU=') && s.includes(`${RUNDIR}/calibration`))).toBe(true)
  })

  it('one run at a time across quick, mix and measure', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    await expect(f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/already going/)
    await expect(f.svc.startMeasure(mreq())).rejects.toThrow(/already going/)
    await expect(f.svc.buildMix({ reportId: 'r', mixId: 'm', outputName: 'o' })).rejects.toThrow(/already going/)
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].close(2)
    await until(() => lastM(f).status === 'error', 'end')
  })

  it('turns exit codes into plain messages and still measures the captures', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].err('mqo: RAM guard stopped the run (exit 86): out of memory\n')
    f.spawned[0].close(86)
    await until(() => lastM(f).status === 'error', 'end')
    expect(lastM(f).error).toMatch(/^mqo stopped to protect WSL's memory\./)
    expect(lastM(f).captureBytes).toBe(4096)
    expect(f.reports.added).toHaveLength(0)

    const g = setup()
    await g.svc.startMeasure(mreq())
    await until(() => g.spawned.length === 1, 'spawn')
    g.spawned[0].err('mqo: error: no prompt text input could be located\n')
    g.spawned[0].close(2)
    await until(() => lastM(g).status === 'error', 'end')
    expect(lastM(g).error).toBe('mqo: no prompt text input could be located')
  })

  it('cancel sends SIGINT to the recorded pid and start time, then reports cancelled', async () => {
    const f = setup()
    const job = await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].out('RULZ_PID=222\nRULZ_START=6000\n[mqo] calibration run 1/3 seed=1\n')
    await tick()
    f.svc.cancelMeasure(job.id)
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 222')), 'SIGINT')
    expect(f.scripts.find((s) => s.includes('kill -s INT 222'))).toContain(`[ "$ST" = '6000' ]`)
    f.spawned[0].close(130)
    await until(() => lastM(f).status === 'cancelled', 'cancelled')
    expect(lastM(f).error).toBeNull()
    expect(lastM(f).captureBytes).toBe(4096)
    expect(f.scripts.some((s) => s.includes('kill -s KILL'))).toBe(false)
    expect(() => f.svc.cancel(job.id)).toThrow(/measurement/)
  })

  it('keeps the way to report.json when the report cannot be stored or read', async () => {
    const f = setup()
    f.reports.failAdd = true
    await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].close(0)
    await until(() => lastM(f).status === 'error', 'end')
    expect(lastM(f).error).toContain('could not be stored: disk full')
    expect(lastM(f).error).toContain(`${RUNDIR}/report.json`)
    expect(lastM(f).reportId).toBeNull()
  })

  it('reads the report through WSL when the UNC path cannot be read', async () => {
    const f = setup()
    const svc = f.svc as unknown as { d: { readText: () => Promise<string> } }
    svc.d.readText = async () => {
      throw new Error('no unc')
    }
    await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    f.spawned[0].close(0)
    await until(() => lastM(f).status === 'done', 'done')
    expect(f.scripts.some((s) => s.startsWith(`cat -- '${RUNDIR}/report.json'`))).toBe(true)
  })
})

describe('deleteCaptures', () => {
  it('deletes only the calibration folder of a finished measurement of this session', async () => {
    const f = setup()
    await f.svc.startMeasure(mreq())
    await until(() => f.spawned.length === 1, 'spawn')
    await expect(f.svc.deleteCaptures('q-test-1')).rejects.toThrow(/still running/)
    f.spawned[0].close(0)
    await until(() => lastM(f).status === 'done', 'done')
    await expect(f.svc.deleteCaptures('nope')).rejects.toThrow(/not known/)
    const j = await f.svc.deleteCaptures('q-test-1')
    expect(j.captureBytes).toBe(0)
    expect(lastM(f).captureBytes).toBe(0)
    const del = f.scripts.filter((s) => s.includes('RULZ_DELETED'))
    expect(del).toHaveLength(1)
    expect(del[0]).toContain(`'${RUNDIR}/calibration'`)
    expect(del[0]).not.toContain('report.json')
  })
})

describe('reports and mixes', () => {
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

  it('sets the source only when the file exists and its sha256 matches', async () => {
    const f = setup()
    const meta = await f.svc.importReport('C:\\r\\x.json').catch(() => null)
    expect(meta).toBeNull()
    f.files['C:\\r\\x.json'] = JSON.stringify(reportObj())
    const m = (await f.svc.importReport('C:\\r\\x.json'))!
    f.hashOut = `${'b'.repeat(64)}  x\n`
    await expect(f.svc.setReportSource(m.id, 'x.safetensors')).rejects.toThrow(/checksum differs/)
    f.hashOut = `${SHA}  x\n`
    f.statOut = ''
    await expect(f.svc.setReportSource(m.id, 'x.safetensors')).rejects.toThrow(/not found/)
    f.statOut = 'RULZ_SIZE=4000\n'
    await expect(f.svc.setReportSource(m.id, '../x.safetensors')).rejects.toThrow(/not a name inside/)
    const next = await f.svc.setReportSource(m.id, 'sub//x.safetensors')
    expect(next.source).toBe('sub/x.safetensors')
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

  it('buildMix refuses a report without a source, then builds the recipe the main process made', async () => {
    const f = setup()
    const { meta } = await withMix(f, null)
    await expect(f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })).rejects.toThrow('Pick the model file this report was measured on first.')
    await expect(f.svc.buildMix({ reportId: meta.id, mixId: 'nope', outputName: 'out' })).rejects.toThrow(/not known/)
    await f.reports.setSource(meta.id, 'x.safetensors')

    const job = await f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })
    expect(job).toMatchObject({
      kind: 'mix',
      recipe: { source: 'x.safetensors', format: 'mix', outputName: 'out' },
      mix: { reportId: meta.id, mixId: 'm-1', mixName: 'Small', estimate: { bytes: 1234, stepMs: 7, sumRelMse: 0.02 } }
    })
    await until(() => f.spawned.length === 1, 'hash spawn')
    f.spawned[0].out(`RULZ_PID=1\nRULZ_START=5\n${SHA}  x\n`)
    f.spawned[0].close(0)
    await until(() => f.spawned.length === 2, 'build spawn')
    const written = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/recipe.json`)!.text)
    expect(written).toMatchObject({ layers: { l0: 'nvfp4' }, output_name: 'out.safetensors', report_sha256: 'c'.repeat(64) })
    f.spawned[1].err('[mqo] quantized 1/1 layers\n')
    f.spawned[1].out('{"bytes": 999, "layers": {"nvfp4": 1}}\n')
    f.spawned[1].close(0)
    await until(() => f.jobs[f.jobs.length - 1].status === 'done', 'done')
    const side = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/out.safetensors.recipe.json`)!.text)
    expect(side).toMatchObject({ kind: 'mix-quantize', mix: { mixId: 'm-1', mixName: 'Small' }, sourceSha256: SHA })
    expect(side.mqoRecipe.layers).toEqual({ l0: 'nvfp4' })
    expect(f.jobs[f.jobs.length - 1].output?.modelName).toBe('quantized/out.safetensors')
  })

  it('buildMix stops before building when the source file is not the measured one', async () => {
    const f = setup()
    const { meta } = await withMix(f)
    await f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })
    await until(() => f.spawned.length === 1, 'hash spawn')
    f.spawned[0].out(`${'d'.repeat(64)}  x\n`)
    f.spawned[0].close(0)
    await until(() => f.jobs[f.jobs.length - 1].status === 'error', 'error')
    expect(f.jobs[f.jobs.length - 1].error).toMatch(/not the one this report was measured on/)
    expect(f.spawned).toHaveLength(1)
  })

  it('the page cannot start a build with format mix through quant:start', async () => {
    const f = setup()
    await expect(f.svc.start({ source: 'x.safetensors', format: 'mix', outputName: 'o' })).rejects.toThrow(/int8_convrot or nvfp4/)
  })
})
