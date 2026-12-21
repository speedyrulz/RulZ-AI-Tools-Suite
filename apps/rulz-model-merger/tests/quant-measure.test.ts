import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DEFAULT_MEASURE, DEFAULT_VAST, type QuantMeasureRequest } from '@shared/quant'
import { buildMeasureWorkflow, inspectTemplate } from '../src/main/grid/template'
import {
  buildCaptureSizeScript,
  buildCheckEnvScript,
  buildDeleteCapturesScript,
  buildFindFilesScript,
  buildFindInputFilesScript,
  buildJobJson,
  effectiveMaxRamGb,
  buildMeasureScript,
  buildNodePacksScript,
  buildSourceCheckScript,
  parseSourceCheck,
  deviceIssues,
  flattenLoaderNames,
  flattenInputNames,
  formatNodePacksConfirm,
  formatPackBytes,
  measureRuns,
  measureWarnings,
  nameClashes,
  parseCaptureSize,
  parseCheckEnv,
  parseComputeCaps,
  parseFoundFiles,
  parseFoundInputFiles,
  parseMeasureLine,
  parseNodePacks,
  safeModelName,
  validateMeasureRequest,
  workflowFiles,
  workflowInputFiles,
  nodePacksConfirmCode,
  type NodePackInfo
} from '../src/main/quant/measure'
import { buildVerifyJobJson } from '../src/main/quant/verify'

const s = { ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '' }
const RUN = '/home/jeff/.rulz-model-merger/quant/q-1'

const qwenWorkflow = (): Record<string, unknown> => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'sub/enc.safetensors', type: 'qwen_image', device: 'default' } },
  '3': { class_type: 'VAELoader', inputs: { vae_name: 'vae.safetensors' } },
  '4': { class_type: 'CLIPTextEncode', inputs: { text: 'a fox', clip: ['2', 0] } },
  '5': { class_type: 'ConditioningZeroOut', inputs: { conditioning: ['4', 0] } },
  '6': { class_type: 'CFGGuider', inputs: { model: ['1', 0], positive: ['4', 0], negative: ['5', 0], cfg: 1 } },
  '7': { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
  '8': { class_type: 'ManualSigmas', inputs: { sigmas: '1.0, 0.5, 0' } },
  '9': { class_type: 'RandomNoise', inputs: { noise_seed: 1 } },
  '10': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '11': { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['9', 0], guider: ['6', 0], sampler: ['7', 0], sigmas: ['8', 0], latent_image: ['10', 0] } },
  '12': { class_type: 'VAEDecode', inputs: { samples: ['11', 0], vae: ['3', 0] } },
  '13': { class_type: 'SaveImage', inputs: { images: ['12', 0], filename_prefix: 'x' } },
  '20': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['1', 0], lora_name: 'unused.safetensors', strength_model: 1 } }
})

const req = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: 'C:\\w.json',
  prompts: ['a fox'],
  seeds: [1, 2],
  device: { kind: 'gpu', index: 1 },
  ...over
})

describe('validateMeasureRequest', () => {
  it('accepts a good request', () => {
    expect(validateMeasureRequest(req())).toEqual([])
    expect(measureRuns(req({ prompts: ['a', 'b', 'c'], seeds: [1] }))).toBe(3)
  })
  it('rejects every out-of-range field', () => {
    const bad: Array<Partial<QuantMeasureRequest>> = [
      { prompts: [] },
      { prompts: ['a', ' '] },
      { prompts: Array(9).fill('x') },
      { seeds: [] },
      { seeds: [1.5] },
      { seeds: [-1] },
      { seeds: Array(9).fill(1) },
      { steps: 0 },
      { steps: 201 },
      { timestepSamples: 9 },
      { timestepSamples: 0 },
      { maxTokensPerLayer: 15 },
      { maxTokensPerLayer: 4097 },
      { device: { kind: 'gpu', index: -1 } },
      { maxRamGb: 0 },
      { memCapGb: -3 },
      { source: ' ' },
      { workflowPath: '' }
    ]
    for (const o of bad) expect(validateMeasureRequest(req(o)), JSON.stringify(o)).not.toEqual([])
    expect(validateMeasureRequest(req({ seeds: [Number.MAX_SAFE_INTEGER] }))).toEqual([])
  })
})

describe('workflow files', () => {
  it('finds and rewrites supported inputs, annotations, duplicates and case-insensitive clashes', () => {
    const nodes = {
      '1': { class_type: 'LoadImage', inputs: { image: 'pasted/x.png' } },
      '2': { class_type: 'LoadImageMask', inputs: { image: 'pasted/x.png [input]' } },
      '3': { class_type: 'LoadImage', inputs: { image: 'x.png [output]' } },
      '4': { class_type: 'LoadImageOutput', inputs: { image: 'X.png' } },
      '5': { class_type: 'LoadVideo', inputs: { file: 'v.mp4 [temp]' } },
      '6': { class_type: 'LoadAudio', inputs: { audio: 'a.wav' } },
      '7': { class_type: 'VHS_LoadVideo', inputs: { video: 'v2.mp4' } },
      '8': { class_type: 'VHS_LoadAudioUpload', inputs: { audio: 'b.wav' } },
      '9': { class_type: 'VHS_LoadImagesPath', inputs: { directory: 'ignored' } }
    }
    const files = workflowInputFiles(nodes)
    expect(files.map((f) => [f.folder, f.relativePath, f.name])).toEqual([
      ['input', 'pasted/x.png', 'x.png'], ['output', 'x.png', '2_x.png'], ['output', 'X.png', '3_X.png'],
      ['temp', 'v.mp4', 'v.mp4'], ['input', 'a.wav', 'a.wav'], ['input', 'v2.mp4', 'v2.mp4'], ['input', 'b.wav', 'b.wav']
    ])
    expect(files[0].readers).toEqual([{ nodeId: '1', input: 'image' }, { nodeId: '2', input: 'image' }])
    const flat = flattenInputNames(nodes, files) as typeof nodes
    expect(flat['2'].inputs.image).toBe('x.png')
    expect(flat['3'].inputs.image).toBe('2_x.png')
    expect(nodes['3'].inputs.image).toBe('x.png [output]')
    const find = buildFindInputFilesScript([{ path: "/c/input/it's.png", base: '/c/input' }])
    expect(find).toContain("'/c/input/it'\\''s.png'")
    // only a real path inside its own ComfyUI folder counts (a symlink out of ComfyUI/input is not sent)
    expect(find).toContain('realpath -e -- "$P"')
    expect(find).toContain('case "$R" in "$RB"/*)')
    // names clash the way mqo's casefold sees them
    const fold = workflowInputFiles({
      '1': { class_type: 'LoadImage', inputs: { image: 'a/Straße.png' } },
      '2': { class_type: 'LoadImage', inputs: { image: 'b/strasse.png' } }
    } as never)
    expect(fold.map((f) => f.name)).toEqual(['Straße.png', '2_strasse.png'])
    expect(parseFoundInputFiles('RULZ_XFILE|0|/c/input/x.png\n').get(0)).toBe('/c/input/x.png')
  })
  it('lists the loaders of the pruned workflow, not the unused LoRA, and flattens folder names', () => {
    const wf = qwenWorkflow()
    const info = inspectTemplate(wf, 'C:\\w.json')
    expect(info.error).toBeNull()
    const pruned = buildMeasureWorkflow(wf, info, 'hello')
    expect(Object.keys(pruned)).not.toContain('20')
    expect((pruned['13'] as { class_type: string }).class_type).toBe('PreviewImage')
    expect((pruned['4'] as { inputs: { text: string } }).inputs.text).toBe('hello')
    const found = workflowFiles(pruned as never, '1')
    expect(found.unknown).toEqual([])
    expect(found.files.map((f) => `${f.comfyFolder}:${f.name}`)).toEqual(['text_encoders:sub/enc.safetensors', 'vae:vae.safetensors'])
    expect(found.files[0].candidates).toEqual(['text_encoders/sub/enc.safetensors', 'clip/sub/enc.safetensors'])
    const flat = flattenLoaderNames(pruned, found.files) as Record<string, { inputs: Record<string, unknown> }>
    expect(flat['2'].inputs.clip_name).toBe('enc.safetensors')
    expect(flat['1'].inputs.unet_name).toBe('a.safetensors')
  })

  it('names unknown loader classes, rejects bad names and clashes', () => {
    const nodes = {
      '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors' } },
      '2': { class_type: 'MysteryLoader', inputs: { thing_name: 'm.safetensors' } },
      '3': { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
      '4': { class_type: 'LoraLoader', inputs: { lora_name: 'x/l.safetensors' } },
      '5': { class_type: 'LoraLoader', inputs: { lora_name: 'y/l.safetensors' } }
    }
    const found = workflowFiles(nodes, '1')
    expect(found.unknown).toEqual(['MysteryLoader'])
    // any node naming a model file counts, not only "...Loader" classes; prompts with line breaks do not
    const more = workflowFiles(
      {
        ...nodes,
        '6': { class_type: 'SomePatchKJ', inputs: { tiny_vae: 'taeh3.safetensors' } },
        '7': { class_type: 'CLIPTextEncode', inputs: { text: 'a cat\nsaved as cat.safetensors' } },
        '8': { class_type: 'LoadImage', inputs: { image: 'ref.png' } }
      },
      '1'
    )
    expect(more.unknown).toEqual(['MysteryLoader', 'SomePatchKJ'])
    expect(nameClashes(found.files)).toEqual(['l.safetensors'])
    for (const n of ['../a.safetensors', '/abs/a.safetensors', 'C:\\a.safetensors', 'a/../b', '', 'a//b']) expect(safeModelName(n), n).toBe(false)
    expect(safeModelName('sub\\dir/a.safetensors')).toBe(true)
  })

  it('checks the first existing candidate per file in one script', () => {
    const script = buildFindFilesScript('/m/', [['text_encoders/a.safetensors', "clip/it's.safetensors"], ['vae/v.safetensors']])
    expect(script).toContain("for P in '/m/text_encoders/a.safetensors' '/m/clip/it'\\''s.safetensors'; do")
    expect(script).toContain('RULZ_XFILE|1|$P')
    expect(parseFoundFiles('RULZ_XFILE|0|/m/clip/a.safetensors\r\nnoise\nRULZ_XFILE|1|/m/vae/v.safetensors\n')).toEqual(
      new Map([
        [0, '/m/clip/a.safetensors'],
        [1, '/m/vae/v.safetensors']
      ])
    )
  })
})

describe('job.json', () => {
  it('adds input files only when supplied for measure and verify', () => {
    const parts = { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }
    const inputs = [{ source: '/c/input/x.png', name: 'x.png' }]
    expect(buildJobJson(req(), parts, false)).not.toHaveProperty('input_files')
    expect(buildJobJson(req(), { ...parts, inputFiles: inputs }, false).input_files).toEqual(inputs)
    const verifyReq = { ...req(), referenceInt8: false } as never
    expect(buildVerifyJobJson(verifyReq, { ...parts, lpips: false }, false)).not.toHaveProperty('input_files')
    expect(buildVerifyJobJson(verifyReq, { ...parts, inputFiles: inputs, lpips: false }, false).input_files).toEqual(inputs)
  })
  it('follows the mqo contract and holds no secret', () => {
    const job = buildJobJson(
      req({ maxRamGb: 40, minFreeRamGb: 8, prompts: [' a ', 'b'] }),
      { name: 'measure-x', modelPath: '/m/diffusion_models/x.safetensors', modelNode: '1', extraFiles: [{ comfy_folder: 'vae', name: 'v.safetensors', source: '/m/vae/v.safetensors' }], runDir: RUN, comfyRoot: '/home/jeff/ComfyUI' },
      true
    )
    expect(job).toEqual({
      schema: 'mqo/1',
      kind: 'job',
      name: 'measure-x',
      target: 'local',
      model: { source: '/m/diffusion_models/x.safetensors' },
      workflow: 'workflow.json',
      extra_files: [{ comfy_folder: 'vae', name: 'v.safetensors', source: '/m/vae/v.safetensors' }],
      model_node: '1',
      calibration: { prompts: ['a', 'b'], seeds: [1, 2], steps: 8, max_tokens_per_layer: 512, timestep_samples: 4 },
      measure: { formats: ['int8_convrot', 'nvfp4'], benchmark: true, bench_iters: 20 },
      verify: { enabled: false },
      output: { dir: RUN },
      local: { comfy_root: '/home/jeff/ComfyUI', load_custom_nodes: true, cuda_device: 1, max_ram_gb: 40, min_free_ram_gb: 8 }
    })
    // Old: { comfy_root, load_custom_nodes } only (the default memory cap of 48 GiB went to systemd-run, not job.json).
    // Now the cap is the engine guard's limit: the smaller of Max RAM and the cap.
    const cpu = buildJobJson(req({ device: { kind: 'cpu' } }), { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }, false) as { local: Record<string, unknown> }
    expect(cpu.local).toEqual({ comfy_root: '/c', load_custom_nodes: false, max_ram_gb: 48 })
    const none = buildJobJson(req({ device: { kind: 'cpu' }, memCapGb: null }), { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }, false) as { local: Record<string, unknown> }
    expect(none.local).toEqual({ comfy_root: '/c', load_custom_nodes: false })
    const smaller = buildJobJson(req({ maxRamGb: 64, memCapGb: 30 }), { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }, false) as { local: Record<string, unknown> }
    expect(smaller.local.max_ram_gb).toBe(30)
    // A rental has no local block at all: the cap is not sent to a rented machine.
    expect(buildJobJson(req({ target: 'vast', vast: { ...DEFAULT_VAST } }), { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }, false)).not.toHaveProperty('local')
  })

  it('a memory cap only lowers the engine guard limit; Max RAM is sent as set', () => {
    const GiB = 1024 ** 3
    // mqo's max_ram_gb replaces the guard default (70 % of the memory): a cap above that default is not sent.
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: 48 }, 128 * GiB)).toBe(48)
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: 48 }, 32 * GiB)).toBeNull()
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: 16 }, 32 * GiB)).toBe(16)
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: 22.4 }, 32 * GiB)).toBeNull()
    // unknown memory: the cap as it is
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: 48 })).toBe(48)
    // Max RAM is the user's own limit: the smaller of it and the cap, whatever the memory
    expect(effectiveMaxRamGb({ maxRamGb: 40, memCapGb: 48 }, 32 * GiB)).toBe(40)
    expect(effectiveMaxRamGb({ maxRamGb: 40, memCapGb: 30 }, 32 * GiB)).toBe(30)
    expect(effectiveMaxRamGb({ maxRamGb: 40, memCapGb: null }, 32 * GiB)).toBe(40)
    expect(effectiveMaxRamGb({ maxRamGb: null, memCapGb: null }, 32 * GiB)).toBeNull()
    expect(effectiveMaxRamGb({ maxRamGb: 0, memCapGb: -1 }, 32 * GiB)).toBeNull()
    const parts = { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }
    const local = (total: number | null): Record<string, unknown> => (buildJobJson(req(), { ...parts, totalRamBytes: total }, false) as { local: Record<string, unknown> }).local
    expect(local(32 * GiB)).not.toHaveProperty('max_ram_gb')
    expect(local(128 * GiB).max_ram_gb).toBe(48)
  })

  it('adds custom_node_packs only for vast runs when non-empty', () => {
    const parts = { name: 'n', modelPath: '/m/x', modelNode: '1', extraFiles: [], runDir: RUN, comfyRoot: '/c' }
    const packs = [{ name: 'ComfyUI-KJNodes', source: '/c/custom_nodes/ComfyUI-KJNodes' }]
    const vastReq = req({ target: 'vast', vast: { ...DEFAULT_VAST } })
    expect(buildJobJson(vastReq, parts, false)).not.toHaveProperty('custom_node_packs')
    expect(buildJobJson(vastReq, { ...parts, customNodePacks: [] }, false)).not.toHaveProperty('custom_node_packs')
    expect(buildJobJson(vastReq, { ...parts, customNodePacks: packs }, false).custom_node_packs).toEqual(packs)
    // Local measures never carry custom_node_packs.
    expect(buildJobJson(req(), { ...parts, customNodePacks: packs }, false)).not.toHaveProperty('custom_node_packs')
  })
})

describe('source check', () => {
  const installDir = "/home/u/dir with space/mqo's"
  it('buildSourceCheckScript quotes every source, adds --tokens only when asked and holds no token text', () => {
    const sources = ["hf:o/r/it's.safetensors", 'civitai:123;rm -rf x']
    const off = buildSourceCheckScript(s, { installDir, sources, tokens: false })
    expect(off).toContain(`export PYTHONPATH='/home/u/dir with space/mqo'\\''s'`)
    expect(off).toContain('export PYTHONUNBUFFERED=1')
    expect(off).toContain(`"$RULZ_COMFY"/'venv/bin/python' -m mqo check-sources 'hf:o/r/it'\\''s.safetensors' 'civitai:123;rm -rf x'`)
    expect(off).not.toContain('--tokens')
    expect(off).toContain('RULZ_SOURCE_CHECK_START')
    expect(off).toContain('RULZ_SOURCE_CHECK_END')
    expect(off).toContain('exit "$RULZ_RC"')
    expect(off).not.toMatch(/HF_TOKEN|CIVITAI_TOKEN|VAST_API_KEY/)
    expect(off).not.toContain('\r')
    const on = buildSourceCheckScript(s, { installDir, sources, tokens: true })
    expect(on).toContain(' -m mqo check-sources --tokens ')
    expect(on).not.toMatch(/HF_TOKEN|CIVITAI_TOKEN|VAST_API_KEY/)
  })

  const entry = (source: string, status = 'ok', detail = '') => ({ source, status, detail })
  const payload = (sources: unknown[], over: Record<string, unknown> = {}) => JSON.stringify({ schema: 'mqo/1', kind: 'source-check', sources, ...over })

  it('parseSourceCheck reads the JSON between the markers among log noise', () => {
    const out = `warning: something\n{"not": "it"}\nRULZ_SOURCE_CHECK_START\nchecking...\n${payload([entry('hf:a/b/c.safetensors', 'not-found', 'HTTP 404'), entry('civitai:5', 'skipped')])}\n\nRULZ_SOURCE_CHECK_END\n`
    expect(parseSourceCheck(out)).toEqual([
      { source: 'hf:a/b/c.safetensors', status: 'not-found', detail: 'HTTP 404' },
      { source: 'civitai:5', status: 'skipped', detail: '' }
    ])
    expect(parseSourceCheck(`${payload([entry('hf:a/b/c.safetensors')])}\n`)).toHaveLength(1)
  })

  it('parseSourceCheck rejects no JSON, a wrong kind or schema and bad entries', () => {
    expect(() => parseSourceCheck('RULZ_SOURCE_CHECK_START\nTraceback\nRULZ_SOURCE_CHECK_END\n')).toThrow(/no valid JSON/)
    expect(() => parseSourceCheck(payload([], { kind: 'node-packs' }))).toThrow(/unexpected result/)
    expect(() => parseSourceCheck(payload([], { schema: 'mqo/2' }))).toThrow(/unexpected result/)
    expect(() => parseSourceCheck(payload([entry('x')], { sources: 'nope' }))).toThrow(/unexpected result/)
    expect(() => parseSourceCheck(payload(['text']))).toThrow(/invalid entry/)
    expect(() => parseSourceCheck(payload([{ status: 'ok', detail: '' }]))).toThrow(/without a source/)
    expect(() => parseSourceCheck(payload([entry('hf:a/b/c', 'fine')]))).toThrow(/unknown status/)
    expect(() => parseSourceCheck(payload([{ source: 'hf:a/b/c', status: 'ok' }]))).toThrow(/without a detail/)
  })
})

describe('node packs', () => {
  it('buildNodePacksScript shell-quotes paths and sets CUDA_VISIBLE_DEVICES empty for the command only', () => {
    const sc = buildNodePacksScript(s, {
      comfyRoot: "/home/u/it's ComfyUI",
      workflowPath: "/home/u/.rulz-model-merger/quant/packs-1/it's flow.json",
      installDir: "/home/u/dir with space/mqo's"
    })
    expect(sc).toContain(`RULZ_COMFY='/home/u/it'\\''s ComfyUI'`)
    expect(sc).toContain(`export PYTHONPATH='/home/u/dir with space/mqo'\\''s'`)
    expect(sc).not.toContain('export CUDA_VISIBLE_DEVICES')
    expect(sc).toContain(
      `CUDA_VISIBLE_DEVICES= "$RULZ_COMFY"/'venv/bin/python' -m mqo node-packs --comfy-root '/home/u/it'\\''s ComfyUI' --workflow '/home/u/.rulz-model-merger/quant/packs-1/it'\\''s flow.json'`
    )
    expect(sc).toContain('RULZ_NODE_PACKS_START')
    expect(sc).toContain('RULZ_NODE_PACKS_END')
    expect(sc).toContain('exit "$RULZ_RC"')
    expect(sc).not.toContain('\r')
  })

  it('parseNodePacks parses good JSON among log noise, handles modified, and rejects bad output', () => {
    const payload = {
      schema: 'mqo/1',
      kind: 'node-packs',
      packs: [
        {
          name: 'ComfyUI-KJNodes',
          path: '/home/u/ComfyUI/custom_nodes/ComfyUI-KJNodes',
          method: 'git',
          files: 123,
          bytes: 4567,
          classes: ['ModelPreviewOverrideKJ'],
          modified: ['nodes/a.py', 'web/b.js'],
          problem: null
        },
        {
          name: 'BadPack',
          path: '/home/u/ComfyUI/custom_nodes/BadPack',
          method: null,
          files: 0,
          bytes: 0,
          classes: ['SecretNode'],
          // Missing "modified" (older engine) defaults to [].
          problem: 'Pack config contains an API key.'
        }
      ],
      missing: ['MissingClass'],
      builtin: 17
    }
    const expectedPacks = [
      payload.packs[0],
      { ...payload.packs[1], modified: [] }
    ]
    const noisy = [
      'Importing ComfyUI custom nodes...',
      'Warning: {unclosed brace in log',
      '{"noise": true}',
      'RULZ_NODE_PACKS_START',
      '[KJNodes] ready {ok}',
      JSON.stringify(payload, null, 2),
      'RULZ_NODE_PACKS_END',
      ''
    ].join('\n')
    expect(parseNodePacks(noisy)).toEqual({
      packs: expectedPacks,
      missing: ['MissingClass'],
      builtin: 17
    })
    // The result must end the output: a print after it, or a cut-off result after an earlier complete object, fails
    // instead of letting an earlier object stand in for it.
    expect(() => parseNodePacks(noisy.replace('RULZ_NODE_PACKS_END', 'trailing custom node print\nRULZ_NODE_PACKS_END'))).toThrow(/no valid JSON/i)
    const empty = JSON.stringify({ schema: 'mqo/1', kind: 'node-packs', packs: [], missing: [], builtin: 1 })
    const cut = JSON.stringify(payload, null, 2).slice(0, 120)
    expect(() => parseNodePacks(`RULZ_NODE_PACKS_START\n${empty}\n${cut}\nRULZ_NODE_PACKS_END\n`)).toThrow(/no valid JSON/i)
    // Also works without wrapper markers.
    expect(parseNodePacks(`some log line\n${JSON.stringify(payload)}\n`)).toEqual({
      packs: expectedPacks,
      missing: ['MissingClass'],
      builtin: 17
    })
    expect(formatPackBytes(500)).toBe('500 B')
    expect(formatPackBytes(4567)).toBe('4.5 KB')
    expect(formatPackBytes(5 * 1024 * 1024)).toBe('5.0 MB')
    expect(formatPackBytes(1.5 * 1024 ** 3)).toBe('1.5 GB')

    expect(() => parseNodePacks('')).toThrow(/no valid JSON/i)
    expect(() => parseNodePacks('not json at all')).toThrow(/no valid JSON/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"other"}')).toThrow(/unexpected result/i)
    expect(() => parseNodePacks('{"schema":"mqo/2","kind":"node-packs","packs":[],"missing":[],"builtin":1}')).toThrow(/unexpected result/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[{"name":"A","path":"","method":"git","files":1,"bytes":1,"classes":[],"problem":null}],"missing":[],"builtin":1}')).toThrow(/empty path/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[{"name":"A","path":"/a","method":"weird","files":1,"bytes":1,"classes":[],"problem":null}],"missing":[],"builtin":1}')).toThrow(/unknown method/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[],"missing":[123],"builtin":1}')).toThrow(/missing node list/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[{"name":"A","path":"/a","method":"git","files":1,"bytes":1,"classes":[],"modified":null,"problem":null}],"missing":[],"builtin":1}')).toThrow(/modified/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[{"name":"A","path":"/a","method":"git","files":1,"bytes":1,"classes":[],"modified":"a.py","problem":null}],"missing":[],"builtin":1}')).toThrow(/modified/i)
    expect(() => parseNodePacks('{"schema":"mqo/1","kind":"node-packs","packs":[{"name":"A","path":"/a","method":"git","files":1,"bytes":1,"classes":[],"modified":["a.py",1],"problem":null}],"missing":[],"builtin":1}')).toThrow(/modified/i)
  })

  it('formatNodePacksConfirm lists counts, sizes, modified paths and caps modified at 5', () => {
    const suffix = "Only each pack's own files are sent (git-tracked files or the pack's registry file list); files that look like keys or passwords are refused."
    expect(
      formatNodePacksConfirm([
        { name: 'ComfyUI-KJNodes', path: '/p/kj', method: 'git', files: 77, bytes: Math.round(3.1 * 1024 * 1024), classes: ['A'], modified: [], problem: null },
        { name: 'ComfyUI-RulZnodes', path: '/p/rz', method: 'git', files: 74, bytes: Math.round(1.9 * 1024 * 1024), classes: ['B'], modified: ['nodes/a.py', 'web/b.js'], problem: null }
      ])
    ).toBe(
      `Send these node packs to the rented machine and install them there: ComfyUI-KJNodes (77 files, 3.1 MB), ComfyUI-RulZnodes (74 files, 1.9 MB, 2 files changed since the last commit: "nodes/a.py", "web/b.js"). ${suffix}`
    )
    expect(
      formatNodePacksConfirm([
        { name: 'Solo', path: '/p/s', method: 'git', files: 1, bytes: 512, classes: ['S'], modified: ['only.py'], problem: null }
      ])
    ).toBe(
      `Send this node pack to the rented machine and install it there: Solo (1 file, 512 B, 1 file changed since the last commit: "only.py"). ${suffix}`
    )
    const many = formatNodePacksConfirm([
      {
        name: 'Many',
        path: '/p/m',
        method: 'git',
        files: 12,
        bytes: 2048,
        classes: ['M'],
        modified: ['a.py', 'b.py', 'c.py', 'd.py', 'e.py', 'f.py', 'g.py'],
        problem: null
      }
    ])
    expect(many).toContain('Many (12 files, 2.0 KB, 7 files changed since the last commit: "a.py", "b.py", "c.py", "d.py", "e.py", and 2 more)')
    // a path holding ", " stays one quoted path
    const comma: NodePackInfo = { name: 'C', path: '/c', method: 'git', files: 1, bytes: 1, classes: [], problem: null, modified: ['nodes/a.py, web/b.js'] }
    expect(formatNodePacksConfirm([comma])).toContain('1 file changed since the last commit: "nodes/a.py, web/b.js")')
    // the confirm code changes with what the user saw (names, counts, sizes, changed files)
    const code = nodePacksConfirmCode([comma])
    expect(code).toMatch(/^node-packs-[0-9a-f]{12}$/)
    expect(nodePacksConfirmCode([comma])).toBe(code)
    expect(nodePacksConfirmCode([{ ...comma, bytes: 2 }])).not.toBe(code)
    expect(nodePacksConfirmCode([{ ...comma, modified: [] }])).not.toBe(code)
    expect(nodePacksConfirmCode([comma, { ...comma, name: 'D', path: '/d' }])).not.toBe(code)
    expect(many).not.toContain('f.py')
  })
})

describe('run script', () => {
  const base = { cwd: RUN, installDir: '/i/abc', args: ['run', 'job.json'] }
  it('GPU run keeps CUDA_VISIBLE_DEVICES to mqo and uses PCI bus order', () => {
    const sc = buildMeasureScript(s, { ...base, device: { kind: 'gpu', index: 1 }, memCapGb: null, systemdRun: true })
    expect(sc).not.toContain('CUDA_VISIBLE_DEVICES')
    expect(sc).toContain('export CUDA_DEVICE_ORDER=PCI_BUS_ID')
    expect(sc).toContain('export PYTHONPATH=\'/i/abc\'')
    expect(sc).toContain('export MQO_COMFY_ROOT="$RULZ_COMFY"')
    expect(sc.indexOf('RULZ_PID=')).toBeLessThan(sc.indexOf('exec '))
    expect(sc).toContain(`exec "$RULZ_COMFY"/'venv/bin/python' -m mqo 'run' 'job.json'`)
    expect(sc).not.toContain('systemd-run')
    expect(sc).not.toContain('\r')
  })
  it('CPU run empties CUDA_VISIBLE_DEVICES; a cap wraps the command in systemd-run only when it works', () => {
    const cpu = buildMeasureScript(s, { ...base, device: { kind: 'cpu' }, memCapGb: 48, systemdRun: true })
    expect(cpu).toContain('export CUDA_VISIBLE_DEVICES=\n')
    expect(cpu).toContain(`exec systemd-run --user --scope -q -p MemoryMax=48G -p MemorySwapMax=0 -- "$RULZ_COMFY"/'venv/bin/python' -m mqo`)
    expect(buildMeasureScript(s, { ...base, device: { kind: 'cpu' }, memCapGb: 48, systemdRun: false })).not.toContain('systemd-run')
  })
  it('check, capture and delete scripts', () => {
    expect(buildCheckEnvScript(s)).toContain('RULZ_CHK_SYSTEMD')
    expect(parseCheckEnv('RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=0.1.4\n')).toEqual({ systemdRun: true, lpips: '0.1.4' })
    expect(parseCheckEnv('RULZ_CHK_SYSTEMD=0\nRULZ_CHK_LPIPS=\n')).toEqual({ systemdRun: false, lpips: null })
    expect(buildCaptureSizeScript(RUN)).toContain(`'${RUN}/calibration'`)
    expect(parseCaptureSize('RULZ_DU=1234\n')).toBe(1234)
    const del = buildDeleteCapturesScript(RUN)
    expect(del).toContain(`'${RUN}/calibration'`)
    expect(del).not.toMatch(/rm -rf -- "\$D"\/|\*/)
    // Nothing is deleted when the run folder's physical path is no longer the recorded one (a link in its parents).
    expect(del).toContain('cd -P -- "$RUN"')
    expect(del.indexOf('"$REAL" != "$RUN"')).toBeLessThan(del.indexOf('rm -rf'))
  })
})

describe('progress and device issues', () => {
  it('parses calibration and measure lines', () => {
    expect(parseMeasureLine('[mqo] calibration run 2/6 seed=1')).toEqual({ stage: 'calibrate', done: 1, total: 6 })
    expect(parseMeasureLine('[mqo] measured 10/312 layers')).toEqual({ stage: 'measure', done: 10, total: 312 })
    expect(parseMeasureLine('[mqo] quantized 10/312 layers')).toBeNull()
  })

  const gpu = (over = {}) => ({ index: 1, name: 'NVIDIA GeForce RTX 5090', busId: 'x', memoryUsedMiB: 1000, memoryTotalMiB: 32000, utilizationPct: 0, temperatureC: 40, ...over })
  const facts = (over = {}) => ({ gpus: [gpu()], computeCaps: {}, ownServerGpu: null, systemdRun: false, lpips: '0.1', ...over })
  const codes = (r: QuantMeasureRequest, f = facts()) => deviceIssues(r, f).map((i) => `${i.level}:${i.code}`)

  it('a healthy Blackwell card gives no issue', () => {
    expect(codes(req())).toEqual([])
  })
  it('cpu, own server, busy card, no cap, missing lpips, non-Blackwell', () => {
    expect(codes(req({ device: { kind: 'cpu' } }))).toEqual(['confirm:cpu-slow'])
    expect(codes(req(), facts({ ownServerGpu: 1 }))).toEqual(['confirm:gpu-own-server'])
    const busy = deviceIssues(req(), facts({ gpus: [gpu({ memoryUsedMiB: 30000 })] }))
    expect(busy.map((i) => i.code)).toEqual(['gpu-busy'])
    expect(busy[0].message).toContain('29.3 GiB of 31.3 GiB')
    // Old: a memory cap without systemd-run asked to confirm 'no-mem-cap'. Now the cap always applies (the engine's
    // guard), so neither a cap nor no cap raises anything.
    expect(codes(req(), facts({ systemdRun: false }))).toEqual([])
    expect(codes(req({ memCapGb: null }), facts({ systemdRun: false }))).toEqual([])
    expect(codes(req(), facts({ lpips: null }))).toEqual(['info:lpips-missing'])
    expect(codes(req(), facts({ gpus: [gpu({ name: 'NVIDIA GeForce RTX 4090' })] }))).toEqual(['info:no-nvfp4-speed'])
    expect(codes(req({ benchmark: false }), facts({ gpus: [gpu({ name: 'NVIDIA GeForce RTX 4090' })] }))).toEqual([])
    // compute capability wins over the name
    expect(codes(req(), facts({ gpus: [gpu({ name: 'Mystery' })], computeCaps: { 1: 12 } }))).toEqual([])
    expect(codes(req(), facts({ gpus: [gpu({ name: 'RTX 5090' })], computeCaps: { 1: 8.9 } }))).toEqual(['info:no-nvfp4-speed'])
    expect(codes(req({ device: { kind: 'gpu', index: 7 } }))).toEqual(['block:gpu-missing'])
    expect(parseComputeCaps('0, 8.9\n1, 12.0\nbad\n')).toEqual({ 0: 8.9, 1: 12 })
  })
  it('rewords the Sweep warnings for a measurement', () => {
    expect(
      measureWarnings([
        'The template loads a diffusion model (UNETLoader), so only diffusion-model merges fit it.',
        'The template has its own LoRA loaders. They run after the merge and are applied on top of it.',
        'The prompt comes from X; the grid replaces it with your prompts.',
        'Only 13 (SaveImage) is rendered; other outputs are left out.'
      ])
    ).toEqual([
      'The workflow has its own LoRA loaders; they are part of the model that is measured.',
      'The prompt comes from X; the measurement replaces it with your prompts.',
      'Only 13 (SaveImage) is rendered; other outputs are left out.'
    ])
  })
})
