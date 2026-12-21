import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import {
  DEFAULT_MEASURE,
  DEFAULT_VAST,
  type QuantKeyName,
  type QuantKeysStatus,
  type QuantMeasureJob,
  type QuantMeasureRequest,
  type QuantReport,
  type QuantReportMeta
} from '@shared/quant'
import { KeyStore, type KeyEncryption } from '../src/main/keys'
import { QuantService, type QuantKeysApi, type QuantReportsApi } from '../src/main/quant/service'
import type { HttpFn } from '../src/main/quant/vast'
import type { WslOptions, WslRunner } from '../src/main/server/wsl'

// Fakes only: no WSL, no vast.ai, no network. The key values below are made up for the tests.
const VAST_KEY = 'vastkey-0123456789abcdef'
const HF_KEY = 'hf_tokenvalue987654321'
// The confirm code of the default fake keys: an app-saved Hugging Face token, no Civitai token.
const TOKENS = 'vast-tokens-sent:hf=app,civitai=none'
const MODELS = '/home/jeff/ComfyUI/models'
const INSTALL = '/home/jeff/.rulz-model-merger/mqo/abcdef012345'
const RUNDIR = '/home/jeff/.rulz-model-merger/quant/q-vast-1'
const SHA = 'a'.repeat(64)
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }
const WF_PATH = 'C:\\w\\flow.json'
const PUB = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIabc/def+ghi rulz-model-merger'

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

const inspectJson = JSON.stringify({
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null }],
  total_params: 64,
  total_bytes: 128,
  tensor_count: 1,
  orig_dtype: 'bf16',
  arch: 'x',
  non_quantizable_bytes: 10,
  already_quantized: false,
  notes: [],
  metadata: {}
})

const reportObj = (): QuantReport => ({
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'x.safetensors', sha256: SHA },
  non_quantizable_bytes: 10,
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, error: {} }]
})

interface Call {
  script: string
  distro?: string
  opts?: WslOptions & { timeoutMs?: number }
}
interface Spawned extends Call {
  out: (t: string) => void
  err: (t: string) => void
  close: (code: number | null) => void
}

interface Fake {
  svc: QuantService
  machineLists?: { ignored: number[]; favorites: number[]; error: string | null }
  runs: Call[]
  spawned: Spawned[]
  written: Array<{ path: string; text: string }>
  mjobs: QuantMeasureJob[]
  logs: string[]
  added: Array<{ text: string; opts: { source: string | null } }>
  keys: Partial<Record<QuantKeyName, string>>
  encryption: boolean
  vchk: string
  present: Set<string>
  dryOut: { code: number; stdout: string; stderr: string }
  nodePacksOut: { code: number; stdout: string; stderr: string }
  workflowObj: Record<string, unknown>
  /** Answers of the fake source check per source (default: ok), or one raw answer for every call. */
  sourceAnswers: Record<string, { status?: string; detail?: string }>
  sourceOut: { code: number; stdout: string; stderr: string } | null
  rentalOut: string
  /** Whether a rental check prints its RULZ_RENTAL_END line (a finished check does). */
  rentalEnd: boolean
  openOut: string
  sshOut: string
  reportText: string | null
  uploadsText: string | null
  http: Array<{ method: string; url: string; headers: Record<string, string>; body?: string }>
  httpAnswer: (method: string) => { status: number; text: string }
  history: Map<string, QuantMeasureJob>
  /** When set, every read of the settings answers another distribution (to see which reads a step uses). */
  distroSeq?: () => string
  clock: number
  /** What a delivered stop script prints. Empty means WSL did not take the signal. */
  stopOut: string
  /** App-start folder list: ok, a non-zero exit, or a throw. */
  openFail: 'ok' | 'code' | 'throw'
}

function setup(over: { disposeWaitMs?: number; openRetryMs?: number; keys?: QuantKeysApi } = {}): Fake {
  const f = {} as Fake
  f.runs = []
  f.spawned = []
  f.written = []
  f.mjobs = []
  f.logs = []
  f.added = []
  f.keys = { VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY }
  f.encryption = true
  f.vchk = 'RULZ_VCHK_SSH=1\nRULZ_VCHK_SCP=1\nRULZ_VCHK_AGENT=1\nRULZ_VCHK_ADD=1\nRULZ_VCHK_KEY=1\nRULZ_VCHK_REQUESTS=2.32.3\nRULZ_VCHK_HUB=1.5.0 1\n'
  f.present = new Set([`${MODELS}/text_encoders/enc.safetensors`, `${MODELS}/vae/sub/vae.safetensors`])
  f.dryOut = { code: 0, stdout: 'Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n[mqo] /x\n', stderr: '' }
  f.nodePacksOut = {
    code: 0,
    stdout: `RULZ_NODE_PACKS_START\n${JSON.stringify({ schema: 'mqo/1', kind: 'node-packs', packs: [], missing: [], builtin: 13 })}\nRULZ_NODE_PACKS_END\n`,
    stderr: ''
  }
  f.workflowObj = workflow()
  f.sourceAnswers = {}
  f.sourceOut = null
  f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'destroyed', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [], instance: 555, cost: 0.4321 })}\n`
  f.rentalEnd = true
  f.openOut = ''
  f.sshOut = `RULZ_SSH_PUB=${PUB}\nRULZ_SSH_FP=256 SHA256:abc rulz-model-merger (ED25519)\n`
  f.reportText = JSON.stringify(reportObj())
  f.uploadsText = null
  f.http = []
  // by default the vast.ai account lists the app SSH key (the price check refuses otherwise)
  f.httpAnswer = () => ({ status: 200, text: JSON.stringify({ ssh_keys: [{ id: 1, public_key: PUB }] }) })
  f.history = new Map()
  f.clock = 1000
  f.stopOut = 'RULZ_SENT\n'
  f.openFail = 'ok'
  const wsl: WslRunner = {
    run: async (_d, script, opts) => {
      f.runs.push({ script, opts, distro: _d })
      if (script.includes('RULZ_RUNDIR')) return { code: 0, stdout: `RULZ_RUNDIR=${RUNDIR}\n`, stderr: '' }
      if (script.includes('RULZ_INSTALLED')) return { code: 0, stdout: `RULZ_INSTALL=${INSTALL}\nRULZ_INSTALLED=skip\n`, stderr: '' }
      if (script.includes('RULZ_COMFYROOT')) return { code: 0, stdout: 'RULZ_COMFYROOT=/home/jeff/ComfyUI\n', stderr: '' }
      if (script.includes('check-sources')) {
        if (f.sourceOut) return f.sourceOut
        const given = [...script.matchAll(/'((?:hf|civitai):[^']*)'/g)].map((m) => m[1])
        const sources = given.map((source) => ({ source, status: 'ok', detail: '', ...f.sourceAnswers[source] }))
        return { code: 0, stdout: `RULZ_SOURCE_CHECK_START\n${JSON.stringify({ schema: 'mqo/1', kind: 'source-check', sources })}\n\nRULZ_SOURCE_CHECK_END\n`, stderr: '' }
      }
      if (script.includes('node-packs')) return f.nodePacksOut
      if (script.includes('RULZ_VCHK_')) return { code: 0, stdout: f.vchk, stderr: '' }
      if (script.includes('RULZ_RENTAL|')) return { code: 0, stdout: f.rentalOut + (f.rentalEnd ? `${f.rentalOut && !f.rentalOut.endsWith('\n') ? '\n' : ''}RULZ_RENTAL_END\n` : ''), stderr: '' }
      if (script.includes('RULZ_OPEN|')) {
        if (f.openFail === 'throw') throw new Error(`open failed ${VAST_KEY}`)
        if (f.openFail === 'code') return { code: 1, stdout: `RULZ_OPEN|${RUNDIR}\n`, stderr: 'wsl died' }
        return { code: 0, stdout: f.openOut, stderr: '' }
      }
      if (script.includes('RULZ_SSH_PUB')) return { code: 0, stdout: f.sshOut, stderr: '' }
      if (script.includes('--dry-run')) return f.dryOut
      if (script.includes('RULZ_FSIZE')) {
        const n = (script.match(/RULZ_FSIZE/g) ?? []).length
        return { code: 0, stdout: Array.from({ length: n }, (_, i) => `RULZ_FSIZE|${i}|1000`).join('\n') + '\n', stderr: '' }
      }
      if (script.includes('RULZ_XFILE')) {
        const out: string[] = []
        for (const line of script.split('\n')) {
          const m = /^for P in (.*); do if/.exec(line)
          if (!m) continue
          const idx = /RULZ_XFILE\|(\d+)\|/.exec(line)![1]
          const hit = [...m[1].matchAll(/'([^']*)'/g)].map((x) => x[1]).find((c) => f.present.has(c))
          if (hit) out.push(`RULZ_XFILE|${idx}|${hit}`)
        }
        return { code: 0, stdout: `${out.join('\n')}\n`, stderr: '' }
      }
      if (script.includes('RULZ_SIZE')) return { code: 0, stdout: 'RULZ_SIZE=3000000000\nRULZ_AVAIL=999999999999\n', stderr: '' }
      if (script.includes('-m mqo') && script.includes('inspect')) return { code: 0, stdout: inspectJson, stderr: '' }
      if (script.includes('RULZ_DU=')) return { code: 0, stdout: 'RULZ_DU=0\n', stderr: '' }
      if (script.startsWith('cat -- ')) {
        if (script.includes('uploads.json') && f.uploadsText !== null) return { code: 0, stdout: f.uploadsText, stderr: '' }
        return { code: f.reportText === null ? 1 : 0, stdout: f.reportText ?? '', stderr: '' }
      }
      if (script.includes('RULZ_GONE')) return { code: 0, stdout: f.stopOut, stderr: '' }
      return { code: 0, stdout: `${MODELS}\n`, stderr: '' }
    },
    spawn: (_d, script, opts) => {
      const child = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
      f.spawned.push({
        script,
        opts,
        distro: _d,
        out: (t) => child.stdout.emit('data', Buffer.from(t)),
        err: (t) => child.stderr.emit('data', Buffer.from(t)),
        close: (code) => child.emit('close', code)
      })
      return child as never
    }
  }
  const reports: QuantReportsApi = {
    list: async () => [],
    get: async () => {
      throw new Error('no')
    },
    add: async (text, opts) => {
      f.added.push({ text, opts })
      return { id: `r-${f.added.length}`, name: 'x', origin: opts.origin, source: opts.source, modelName: 'x', modelSha256: SHA, reportSha256: 'c'.repeat(64), createdAt: 1, layers: 1, hasTiming: false, measureJobId: opts.measureJobId } as QuantReportMeta
    },
    setSource: async () => {
      throw new Error('no')
    },
    saveMixes: async (_id, m) => m,
    remove: async () => undefined
  }
  const http: HttpFn = async (method, url, headers, body) => {
    f.http.push({ method, url, headers, body })
    return f.httpAnswer(method)
  }
  f.svc = new QuantService({
    wsl,
    // These tests drive the rental code itself: rentals are switched on (the app's default is off).
    vastAvailable: true,
    // Never the real ComfyUI server on port 8188, nor the real nvidia-smi.
    comfyServerStats: async () => null,
    gpuUuids: async () => ({}),
    machineLists: () => f.machineLists ?? { ignored: [], favorites: [], error: null },
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, ...(f.distroSeq ? { distro: f.distroSeq() } : {}), comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '' }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    readManifest: () => JSON.stringify(manifest),
    newId: () => 'q-vast-1',
    now: () => f.clock,
    toUnc: (_d, p) => `UNC:${p}`,
    writeText: async (path, text) => {
      f.written.push({ path, text })
    },
    killMs: 20,
    logMs: 5,
    progressMs: 0,
    spendMs: 10,
    createWaitMs: 60,
    disposeWaitMs: over.disposeWaitMs ?? 2000,
    ...(over.openRetryMs !== undefined ? { openRetryMs: over.openRetryMs } : {}),
    reports,
    readFileText: async (p) => {
      if (p === WF_PATH) return JSON.stringify(f.workflowObj)
      throw new Error('ENOENT')
    },
    readText: async (unc) => {
      if (unc.endsWith('uploads.json')) {
        if (f.uploadsText === null) throw new Error('nope')
        return f.uploadsText
      }
      if (f.reportText === null) throw new Error('nope')
      return f.reportText
    },
    keys: over.keys ?? {
      status: (): QuantKeysStatus => ({
        encryptionAvailable: f.encryption,
        set: { VAST_API_KEY: !!f.keys.VAST_API_KEY, HF_TOKEN: !!f.keys.HF_TOKEN, CIVITAI_TOKEN: !!f.keys.CIVITAI_TOKEN },
        from: { VAST_API_KEY: f.keys.VAST_API_KEY ? 'app' : null, HF_TOKEN: f.keys.HF_TOKEN ? 'app' : null, CIVITAI_TOKEN: f.keys.CIVITAI_TOKEN ? 'app' : null },
        envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
        appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
        sshKey: { exists: false, publicKey: null, fingerprint: null }
      }),
      get: (n) => f.keys[n] ?? null,
      read: (n) => ({ value: f.keys[n] ?? null, from: f.keys[n] ? 'app' : null, envVar: null })
    },
    http,
    historyJob: async (id) => f.history.get(id) ?? null
  })
  f.svc.on('measureJob', (j: QuantMeasureJob) => f.mjobs.push(j))
  f.svc.on('log', (e: { text: string }) => f.logs.push(e.text))
  return f
}

const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

const vreq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: WF_PATH,
  prompts: ['a red fox'],
  seeds: [1],
  device: { kind: 'gpu', index: 0 },
  target: 'vast',
  // Most tests cover the tokens-sent path; the default (off) has its own test below.
  vast: { ...DEFAULT_VAST, sendTokens: true },
  confirmedCapUsd: DEFAULT_VAST.maxTotalUsd,
  confirmed: [TOKENS],
  ...over
})
const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)
const last = (f: Fake): QuantMeasureJob => f.mjobs[f.mjobs.length - 1]
const stops = (f: Fake): string[] => f.runs.filter((r) => r.script.includes('RULZ_GONE')).map((r) => (/kill -s (\w+)/.exec(r.script) ?? [])[1])
const everything = (f: Fake): string =>
  [
    ...f.runs.map((r) => r.script),
    ...f.spawned.map((s) => s.script),
    ...f.written.map((w) => w.text),
    ...f.logs,
    ...f.mjobs.map((j) => JSON.stringify(j))
  ].join('\n')

async function startRun(f: Fake, over: Partial<QuantMeasureRequest> = {}): Promise<Spawned> {
  await f.svc.startMeasure(vreq(over))
  await until(() => f.spawned.length === 1, 'spawn')
  const p = f.spawned[0]
  p.out('RULZ_PID=4242\nRULZ_START=99\n')
  return p
}

describe('vastAvailable off (the app default)', () => {
  it('every rental entry point refuses before any WSL script, upload, HTTP call or job', async () => {
    const f = setup()
    ;(f.svc as unknown as { d: { vastAvailable?: boolean } }).d.vastAvailable = undefined
    const refused = 'vast.ai rentals are not available on Windows yet.'
    await expect(f.svc.startMeasure(vreq())).rejects.toThrow(refused)
    await expect(f.svc.vastDryRun(vreq())).rejects.toThrow(refused)
    await expect(f.svc.checkRental('q-vast-1')).rejects.toThrow(refused)
    await expect(f.svc.checkEarlierRentals()).rejects.toThrow(refused)
    await expect(f.svc.createSshKey()).rejects.toThrow(refused)
    await expect(f.svc.addSshKeyToVast()).rejects.toThrow(refused)
    const check = await f.svc.checkMeasure(vreq())
    expect(codes(check)).toEqual(['block:vast-unavailable'])
    const keys = await f.svc.keysStatus()
    expect(keys.sshKey).toEqual({ exists: false, publicKey: null, fingerprint: null })
    expect(f.runs).toEqual([])
    expect(f.spawned).toEqual([])
    expect(f.written).toEqual([])
    expect(f.http).toEqual([])
    expect(f.mjobs).toEqual([])
    expect(f.svc.isBusy()).toBe(false)
  })
})

describe('checkMeasure on vast.ai', () => {
  it('a good request: no device or memory checks, the token note to confirm, upload bytes, no spawn', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq())
    expect(codes(c)).toEqual([`confirm:${TOKENS}`, 'info:upload-large'])
    // model (3e9 from stat) + two extra files (1000 each)
    expect(c.uploadBytes).toBe(3000002000)
    expect(f.spawned).toHaveLength(0)
    expect(f.runs.some((r) => r.script.includes('nvidia-smi') || r.script.includes('RULZ_CHK_SYSTEMD'))).toBe(false)
  })

  it('sends no tokens by default, so there is no token note to confirm', async () => {
    expect(DEFAULT_VAST.sendTokens).toBe(false)
    const f = setup()
    const c = await f.svc.checkMeasure(vreq({ vast: { ...DEFAULT_VAST }, confirmed: [] }))
    expect(codes(c)).toEqual(['info:upload-large'])
  })

  it('a remote model and a remote extra file need no local file', async () => {
    const f = setup()
    f.present.delete(`${MODELS}/vae/sub/vae.safetensors`)
    const c = await f.svc.checkMeasure(vreq({ source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } }))
    expect(codes(c)).toEqual([`confirm:${TOKENS}`])
    expect(c.uploadBytes).toBe(1000)
    // The local model file is not inspected.
    expect(f.runs.some((r) => r.script.includes('inspect'))).toBe(false)
  })

  it('with no remote source and no local source, returns extraFiles from the workflow and blocks with model-source-missing', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq({ source: '', remoteSource: undefined }))
    expect(c.extraFiles).toEqual([
      { comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true },
      { comfyFolder: 'vae', name: 'sub/vae.safetensors', found: true }
    ])
    const missing = c.issues.find((i) => i.level === 'block' && i.code === 'model-source-missing')
    expect(missing?.message).toBe("Give the model's remote source, or pick This file.")
    expect(c.issues.filter((i) => i.code === 'invalid-request')).toEqual([])
    expect(f.runs.some((r) => r.script.includes('inspect'))).toBe(false)
    expect(f.runs.some((r) => r.script.includes('node-packs'))).toBe(false)

    const cNull = await f.svc.checkMeasure(vreq({ source: '', remoteSource: null }))
    expect(cNull.issues.some((i) => i.level === 'block' && i.code === 'model-source-missing')).toBe(true)
    expect(cNull.extraFiles).toEqual(c.extraFiles)

    await expect(f.svc.vastDryRun(vreq({ source: '', remoteSource: undefined }))).rejects.toThrow(/Give the model's remote source/)
    await expect(f.svc.startMeasure(vreq({ source: '', remoteSource: undefined }))).rejects.toThrow(/Give the model's remote source/)
  })

  it('blocks a missing key, SSH key, tools, requests, and builds without HF_TOKEN or bucket', async () => {
    const f = setup()
    f.keys = {}
    f.vchk = 'RULZ_VCHK_SSH=1\nRULZ_VCHK_SCP=0\nRULZ_VCHK_AGENT=1\nRULZ_VCHK_ADD=1\nRULZ_VCHK_KEY=0\nRULZ_VCHK_REQUESTS=\nRULZ_VCHK_HUB=\n'
    const c = await f.svc.checkMeasure(vreq({ build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } }))
    expect(codes(c)).toEqual(expect.arrayContaining(['block:vast-key-missing', 'block:hf-token-missing', 'block:ssh-missing', 'block:ssh-key-missing', 'block:python-requests', 'block:hf-hub-missing']))
    f.keys = { VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY }
    const bad = await f.svc.checkMeasure(vreq({ vast: { ...DEFAULT_VAST, sendTokens: false, maxTotalUsd: 0 }, build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'nope' } }))
    const msgs = bad.issues.filter((i) => i.code === 'invalid-request').map((i) => i.message).join(' ')
    expect(msgs).toMatch(/spend cap/)
    expect(msgs).toMatch(/bucket/)
    expect(msgs).toMatch(/tokens must be sent/)
  })

  it('requires confirmation for custom node packs with counts, sizes and modified files; dry run works without ticks, start requires confirmation', async () => {
    const f = setup()
    // Add an unused custom node to verify the pruned workflow (without it) is sent to node-packs.
    f.workflowObj['99'] = { class_type: 'UnusedCustomNode', inputs: {} }
    f.nodePacksOut = {
      code: 0,
      stdout:
        'RULZ_NODE_PACKS_START\n' +
        JSON.stringify({
          schema: 'mqo/1',
          kind: 'node-packs',
          packs: [
            {
              name: 'ComfyUI-KJNodes',
              path: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-KJNodes',
              method: 'git',
              files: 77,
              bytes: 5 * 1024 * 1024,
              classes: ['ModelPreviewOverrideKJ'],
              modified: [],
              problem: null
            },
            {
              name: 'ComfyUI-RulZnodes',
              path: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-RulZnodes',
              method: 'git',
              files: 74,
              bytes: 4096,
              classes: ['RulZNode'],
              modified: ['nodes/a.py', 'web/b.js'],
              problem: null
            }
          ],
          missing: [],
          builtin: 11
        }) +
        '\nRULZ_NODE_PACKS_END\n',
      stderr: ''
    }
    const c = await f.svc.checkMeasure(
      vreq({ source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } })
    )
    const confirm = c.issues.find((i) => i.code.startsWith('node-packs-'))!
    expect(confirm.code).toMatch(/^node-packs-[0-9a-f]{12}$/)
    expect(codes(c)).toEqual([`confirm:${TOKENS}`, `confirm:${confirm.code}`])
    expect(confirm.message).toBe(
      `Send these node packs to the rented machine and install them there: ComfyUI-KJNodes (77 files, 5.0 MB), ComfyUI-RulZnodes (74 files, 4.0 KB, 2 files changed since the last commit: "nodes/a.py", "web/b.js"). Only each pack's own files are sent (git-tracked files or the pack's registry file list); files that look like keys or passwords are refused.`
    )
    // 1000 (one local extra file) + 5 MiB + 4 KiB
    expect(c.uploadBytes).toBe(1000 + 5 * 1024 * 1024 + 4096)
    const npCall = f.runs.find((r) => r.script.includes('node-packs'))!
    expect(npCall.opts?.timeoutMs).toBe(120000)
    const writtenWf = JSON.parse(f.written.find((w) => w.path.endsWith('/workflow.json'))!.text)
    expect(writtenWf).not.toHaveProperty('99')

    // Dry run works before the user ticks confirm boxes (finds an offer only) and writes custom_node_packs to job.json.
    f.written.length = 0
    const offer = await f.svc.vastDryRun(vreq({ confirmed: [] }))
    expect(offer.offerId).toBe('77')
    const dryJob = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(dryJob.custom_node_packs).toEqual([
      { name: 'ComfyUI-KJNodes', source: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-KJNodes' },
      { name: 'ComfyUI-RulZnodes', source: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-RulZnodes' }
    ])

    // Real start refuses without the pack list's code in confirmed.
    await expect(f.svc.startMeasure(vreq({ confirmed: [TOKENS] }))).rejects.toThrow(/Confirm first/)
    expect(f.spawned).toHaveLength(0)

    // A tick for an older list does not cover a changed one: the code differs.
    await expect(f.svc.startMeasure(vreq({ confirmed: [TOKENS, 'node-packs-000000000000'] }))).rejects.toThrow(/Confirm first/)
    expect(f.spawned).toHaveLength(0)

    // Real start succeeds with the list's code in confirmed and writes custom_node_packs to job.json.
    f.written.length = 0
    const p = await startRun(f, { confirmed: [TOKENS, confirm.code] })
    const startJob = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(startJob.custom_node_packs).toEqual([
      { name: 'ComfyUI-KJNodes', source: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-KJNodes' },
      { name: 'ComfyUI-RulZnodes', source: '/home/jeff/ComfyUI/custom_nodes/ComfyUI-RulZnodes' }
    ])
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('caps listed modified files at 5 with "and N more" in the node-packs confirm message', async () => {
    const f = setup()
    f.nodePacksOut = {
      code: 0,
      stdout: JSON.stringify({
        schema: 'mqo/1',
        kind: 'node-packs',
        packs: [
          {
            name: 'DirtyPack',
            path: '/home/jeff/ComfyUI/custom_nodes/DirtyPack',
            method: 'git',
            files: 20,
            bytes: 10 * 1024,
            classes: ['DirtyNode'],
            modified: ['a.py', 'b.py', 'c.py', 'd.py', 'e.py', 'f.py', 'g.py'],
            problem: null
          }
        ],
        missing: [],
        builtin: 10
      }),
      stderr: ''
    }
    const c = await f.svc.checkMeasure(vreq())
    const confirm = c.issues.find((i) => i.level === 'confirm' && i.code.startsWith('node-packs-'))!
    expect(confirm.message).toContain(
      'DirtyPack (20 files, 10.0 KB, 7 files changed since the last commit: "a.py", "b.py", "c.py", "d.py", "e.py", and 2 more)'
    )
    expect(confirm.message).not.toContain('f.py')
  })

  it('blocks missing node classes, pack problems, oversized packs, and node-packs command failures (masking keys)', async () => {
    const f = setup()
    f.nodePacksOut = {
      code: 0,
      stdout: JSON.stringify({
        schema: 'mqo/1',
        kind: 'node-packs',
        packs: [{ name: 'OkPack', path: '/c/custom_nodes/OkPack', method: 'git', files: 5, bytes: 100, classes: ['Ok'], modified: [], problem: null }],
        missing: ['MysteryNode'],
        builtin: 10
      }),
      stderr: ''
    }
    const miss = await f.svc.checkMeasure(vreq())
    expect(codes(miss)).toContain('block:node-missing')
    expect(codes(miss)).not.toContain('confirm:node-packs')
    expect(miss.issues.find((i) => i.code === 'node-missing')!.message).toBe(
      'The workflow uses MysteryNode, which is not installed in your ComfyUI either, so a rented machine cannot run it.'
    )

    f.nodePacksOut = {
      code: 0,
      stdout: JSON.stringify({
        schema: 'mqo/1',
        kind: 'node-packs',
        packs: [{ name: 'LeakyPack', path: '/c/custom_nodes/LeakyPack', method: 'git', files: 5, bytes: 100, classes: ['X'], modified: [], problem: 'LeakyPack has an API token in config.json.' }],
        missing: [],
        builtin: 10
      }),
      stderr: ''
    }
    const prob = await f.svc.checkMeasure(vreq())
    expect(codes(prob)).toContain('block:pack-problem')
    expect(codes(prob)).not.toContain('confirm:node-packs')
    expect(prob.issues.find((i) => i.code === 'pack-problem')!.message).toBe('LeakyPack has an API token in config.json.')

    f.nodePacksOut = {
      code: 0,
      stdout: JSON.stringify({
        schema: 'mqo/1',
        kind: 'node-packs',
        packs: [{ name: 'HugePack', path: '/c/custom_nodes/HugePack', method: 'git', files: 10, bytes: 801 * 1024 * 1024, classes: ['Big'], modified: [], problem: null }],
        missing: [],
        builtin: 10
      }),
      stderr: ''
    }
    const big = await f.svc.checkMeasure(vreq())
    expect(codes(big)).toContain('block:packs-too-large')
    expect(codes(big)).not.toContain('confirm:node-packs')

    f.nodePacksOut = { code: 2, stdout: '', stderr: `mqo: error: bad workflow ${VAST_KEY}\n` }
    const fail = await f.svc.checkMeasure(vreq())
    expect(codes(fail)).toContain('block:node-packs-failed')
    const failMsg = fail.issues.find((i) => i.code === 'node-packs-failed')!.message
    expect(failMsg).not.toContain(VAST_KEY)
    // stderr is left out entirely: a custom node's error could hold a key of its own that no masker knows
    expect(failMsg).not.toContain('bad workflow')
    expect(failMsg).toContain('exit code 2')

    f.nodePacksOut = { code: 0, stdout: 'garbage output', stderr: '' }
    const badJson = await f.svc.checkMeasure(vreq())
    expect(codes(badJson)).toContain('block:node-packs-failed')
  })

  it('omits custom_node_packs and extra issues when the workflow uses no pack nodes', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(
      vreq({ source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } })
    )
    expect(codes(c)).toEqual([`confirm:${TOKENS}`])
    const p = await startRun(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors' })
    const job = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(job).not.toHaveProperty('custom_node_packs')
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
  })
})

describe('source check before renting', () => {
  const MODEL = 'hf:Comfy-Org/MiniMax-H3/diffusion_models/m.safetensors'
  const VAE_NAME = 'vae/sub/vae.safetensors'
  const BAD_VAE = 'hf:Comfy-Org/MiniMax-H3/vae/vae/minimax_h3_sol_vae_int8_convrot.safetensors'
  const rq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest =>
    vreq({ source: '', remoteSource: MODEL, extraSources: { [VAE_NAME]: BAD_VAE }, vast: { ...DEFAULT_VAST }, confirmed: [], ...over })
  const checks = (f: Fake): Call[] => f.runs.filter((r) => r.script.includes('check-sources'))

  it('blocks a source that was not found, naming the file and the source', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    const c = await f.svc.checkMeasure(rq())
    expect(codes(c)).toEqual(['block:source-not-found'])
    expect(c.issues[0].message).toBe(`${VAE_NAME}: ${BAD_VAE} was not found (HTTP 404). Check the path.`)
    // the model is labelled "the model"
    const g = setup()
    g.sourceAnswers[MODEL] = { status: 'not-found', detail: 'HTTP 404' }
    const c2 = await g.svc.checkMeasure(rq())
    expect(c2.issues.map((i) => i.message)).toContain(`the model: ${MODEL} was not found (HTTP 404). Check the path.`)
  })

  it('runs even when another problem blocks, but not for an invalid request', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    f.vchk = 'RULZ_VCHK_SSH=0\n'
    const c = await f.svc.checkMeasure(rq())
    expect(codes(c)).toEqual(expect.arrayContaining(['block:ssh-missing', 'block:source-not-found']))
    const g = setup()
    await g.svc.checkMeasure(rq({ prompts: [] }))
    expect(checks(g)).toHaveLength(0)
  })

  it('denied: blocks, and with tokens off and a token set adds the tick hint', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'denied', detail: 'HTTP 401' }
    const off = await f.svc.checkMeasure(rq())
    expect(codes(off)).toEqual(['block:source-denied'])
    expect(off.issues[0].message).toBe(`${VAE_NAME}: ${BAD_VAE} cannot be downloaded (HTTP 401). The rental gets no tokens: tick the box that sends your Hugging Face and Civitai tokens.`)
    // tokens on: no hint (cache is keyed by the token flag, so this probes again)
    const on = await f.svc.checkMeasure(rq({ vast: { ...DEFAULT_VAST, sendTokens: true }, confirmed: [TOKENS] }))
    const denied = on.issues.find((i) => i.code === 'source-denied')!
    expect(denied.message).toBe(`${VAE_NAME}: ${BAD_VAE} cannot be downloaded (HTTP 401).`)
    // no matching token stored: no hint
    const g = setup()
    g.keys = { VAST_API_KEY: VAST_KEY }
    g.sourceAnswers[BAD_VAE] = { status: 'denied', detail: 'HTTP 401' }
    const none = await g.svc.checkMeasure(rq())
    expect(none.issues.find((i) => i.code === 'source-denied')!.message).not.toContain('tick the box')
  })

  it('invalid blocks', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'invalid', detail: 'no file name' }
    const c = await f.svc.checkMeasure(rq())
    expect(codes(c)).toEqual(['block:source-invalid'])
  })

  it('unreachable and a failed WSL run give info only, masking keys and showing no stderr', async () => {
    const f = setup()
    f.sourceAnswers[MODEL] = { status: 'unreachable', detail: `timeout ${HF_KEY}` }
    const c = await f.svc.checkMeasure(rq())
    expect(codes(c)).toEqual(['info:source-unchecked'])
    expect(c.issues[0].message).toMatch(new RegExp(`^the model: ${MODEL.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')} could not be checked \\(.+\\); it is checked again before renting\\.$`))
    expect(c.issues[0].message).not.toContain(HF_KEY)
    const g = setup()
    g.sourceOut = { code: 3, stdout: '', stderr: `Traceback ${HF_KEY} secret` }
    const w = await g.svc.checkMeasure(rq())
    expect(codes(w)).toEqual(['info:source-unchecked'])
    expect(w.issues[0].message).toContain('exit code 3')
    expect(w.issues[0].message).not.toContain('Traceback')
    expect(w.issues[0].message).not.toContain(HF_KEY)
    const h = setup()
    h.sourceOut = { code: 0, stdout: 'not json', stderr: '' }
    expect(codes(await h.svc.checkMeasure(rq()))).toEqual(['info:source-unchecked'])
  })

  it('passes no token env when tokens are off, and HF_TOKEN without VAST_API_KEY when on', async () => {
    const f = setup()
    await f.svc.checkMeasure(rq())
    const off = checks(f)
    expect(off).toHaveLength(1)
    expect(off[0].opts?.env ?? {}).toEqual({})
    expect(off[0].opts?.timeoutMs).toBe(45000)
    expect(off[0].script).not.toContain('--tokens')
    const g = setup()
    await g.svc.checkMeasure(rq({ vast: { ...DEFAULT_VAST, sendTokens: true }, confirmed: [TOKENS] }))
    const on = checks(g)[0]
    expect(on.script).toContain('--tokens')
    // All three names go, so mqo's .env file cannot fill a gap; the vast.ai key and an unset token are empty.
    expect(on.opts?.env).toEqual({ VAST_API_KEY: '', HF_TOKEN: HF_KEY, CIVITAI_TOKEN: '' })
    expect(on.opts?.wslenv).toEqual(['VAST_API_KEY/u', 'HF_TOKEN/u', 'CIVITAI_TOKEN/u'])
    expect(on.script).not.toContain(HF_KEY)
    expect(on.script).not.toContain(VAST_KEY)
  })

  it('needs no vast.ai key', async () => {
    const f = setup()
    f.keys = {}
    const c = await f.svc.checkMeasure(rq())
    expect(codes(c)).toContain('block:vast-key-missing')
    expect(checks(f)).toHaveLength(1)
  })

  it('caches ok for 10 minutes and others for 45 seconds, probing only what is not cached', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    await f.svc.checkMeasure(rq())
    await f.svc.checkMeasure(rq())
    expect(checks(f)).toHaveLength(1) // both answers are cached for the second call
    f.sourceAnswers[BAD_VAE] = { status: 'ok' }
    f.clock += 30000
    expect(codes(await f.svc.checkMeasure(rq()))).toEqual(['block:source-not-found'])
    expect(checks(f)).toHaveLength(1) // the 404 is still cached at 30 s
    f.clock += 20000
    expect(codes(await f.svc.checkMeasure(rq()))).toEqual([]) // expired at 50 s: probed again, now ok
    expect(checks(f)).toHaveLength(2)
    expect(checks(f)[1].script).not.toContain(MODEL) // only the uncached source is probed
    expect(checks(f)[1].script).toContain(BAD_VAE)
    f.clock += 9 * 60000
    await f.svc.checkMeasure(rq())
    expect(checks(f)).toHaveLength(2) // ok answers are still cached at 9.8 minutes
    f.clock += 60000
    await f.svc.checkMeasure(rq())
    expect(checks(f)).toHaveLength(3) // and expired after 10
    expect(checks(f)[2].script).toContain(MODEL)
  })

  it('does not share the cache between tokens off and on', async () => {
    const f = setup()
    await f.svc.checkMeasure(rq())
    await f.svc.checkMeasure(rq({ vast: { ...DEFAULT_VAST, sendTokens: true }, confirmed: [TOKENS] }))
    expect(checks(f)).toHaveLength(2)
  })

  it('with tokens on, an ok answer is not reused after a stored token changes, and is reused when nothing changed', async () => {
    const f = setup()
    const on = (): QuantMeasureRequest => rq({ vast: { ...DEFAULT_VAST, sendTokens: true }, confirmed: [TOKENS] })
    await f.svc.checkMeasure(on())
    await f.svc.checkMeasure(on())
    expect(checks(f)).toHaveLength(1)
    f.keys = { ...f.keys, HF_TOKEN: 'hf_another_token_value' }
    await f.svc.checkMeasure(on())
    expect(checks(f)).toHaveLength(2)
    expect(checks(f)[1].opts?.env?.HF_TOKEN).toBe('hf_another_token_value')
    await f.svc.checkMeasure(on())
    expect(checks(f)).toHaveLength(2)
    // the digest is never shown
    const c = await f.svc.checkMeasure(on())
    expect(JSON.stringify(c)).not.toMatch(/[0-9a-f]{16}/)
    // tokens off ignore the token values: a change does not matter there
    const g = setup()
    await g.svc.checkMeasure(rq())
    g.keys = { ...g.keys, HF_TOKEN: 'hf_another_token_value' }
    await g.svc.checkMeasure(rq())
    expect(checks(g)).toHaveLength(1)
  })

  it('masks a stored key anywhere in the issue message, such as in a source path', async () => {
    const f = setup()
    const leaky = `hf:owner/${HF_KEY}/x.safetensors`
    f.sourceAnswers[leaky] = { status: 'not-found', detail: 'HTTP 404' }
    const c = await f.svc.checkMeasure(rq({ extraSources: { [VAE_NAME]: leaky } }))
    const issue = c.issues.find((i) => i.code === 'source-not-found')!
    expect(issue).toBeTruthy()
    expect(issue.message).not.toContain(HF_KEY)
    expect(issue.message).toBe('[hidden] (this line held a key)') // the masker hides the whole line
  })

  it('two quick checks share one probe', async () => {
    const f = setup()
    await Promise.all([f.svc.checkMeasure(rq()), f.svc.checkMeasure(rq())])
    expect(checks(f)).toHaveLength(1)
  })

  it('runs nothing when no source is hf: or civitai:', async () => {
    const f = setup()
    await f.svc.checkMeasure(vreq())
    await f.svc.checkMeasure(vreq({ source: '', remoteSource: 'hf-bucket:owner/b/x.safetensors' }))
    expect(checks(f)).toHaveLength(0)
  })

  it('checks civitai: sources too', async () => {
    const f = setup()
    f.sourceAnswers['civitai:123'] = { status: 'not-found', detail: 'HTTP 404' }
    const c = await f.svc.checkMeasure(rq({ extraSources: { [VAE_NAME]: 'civitai:123' } }))
    expect(codes(c)).toEqual(['info:civitai-token-unset', 'block:source-not-found'])
  })
})

describe('startMeasure on vast.ai', () => {
  it('requires the confirmed cap to equal vast.maxTotalUsd, each start', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(vreq({ confirmedCapUsd: null }))).rejects.toThrow(/spend cap/)
    await expect(f.svc.startMeasure(vreq({ confirmedCapUsd: 2.5 }))).rejects.toThrow(/up to \$3/)
    expect(f.spawned).toHaveLength(0)
    // The token note must be confirmed too.
    await expect(f.svc.startMeasure(vreq({ confirmed: [] }))).rejects.toThrow(/Confirm first/)
  })

  it('writes the vast job.json (mqo names, remote sources, build), keeps keys out of every text and passes them by WSLENV', async () => {
    const f = setup()
    const p = await startRun(f, {
      remoteSource: 'hf:owner/repo/x.safetensors',
      extraSources: { 'vae/sub/vae.safetensors': 'hf-bucket:me/b/vae.safetensors' },
      build: { targets: [{ kind: 'all', format: 'nvfp4' }, { kind: 'vram_target', targetGb: 12.5, speedWeight: 0.25, tag: '12p5gb' }], upload: 'hf-bucket:me/bucket/out' }
    })
    const job = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(job.target).toBe('vast')
    expect(job.local).toBeUndefined()
    expect(job.model).toEqual({ source: 'hf:owner/repo/x.safetensors' })
    expect(job.output).toEqual({ dir: RUNDIR })
    expect(job.extra_files).toEqual([
      { comfy_folder: 'text_encoders', name: 'enc.safetensors', source: `${MODELS}/text_encoders/enc.safetensors` },
      { comfy_folder: 'vae', name: 'vae.safetensors', source: 'hf-bucket:me/b/vae.safetensors' }
    ])
    expect(job.vast).toEqual({
      gpu_names: ['RTX 5090'], max_dph: 0.9, max_total_usd: 3, max_hours: 2, min_vram_gb: 32, min_ram_gb: 48, disk_gb: 100,
      exclude_countries: ['CN'], send_tokens: true, comfy_repo: 'https://github.com/speedyrulz/ComfyUI', comfy_ref: 'master', fetch_calibration: false
    })
    expect(job.build).toEqual({
      targets: [{ kind: 'all', format: 'nvfp4' }, { kind: 'vram_target', target_gb: 12.5, speed_weight: 0.25, tag: '12p5gb' }],
      upload: 'hf-bucket:me/bucket/out'
    })
    // The run script: private ssh-agent with the app key, Python keeps the shell's pid, no systemd-run, no key.
    expect(p.script).toContain('exec ssh-agent -- bash -c')
    expect(p.script).toContain('.rulz-model-merger/ssh/id_ed25519')
    expect(p.script).toMatch(/echo "RULZ_PID=\$\$"[\s\S]*exec ssh-agent/)
    expect(p.script).not.toContain('systemd-run')
    // A token that is not set is passed as an empty string, never left out (mqo would read it from its .env file).
    expect(p.opts?.env).toEqual({ VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY, CIVITAI_TOKEN: '' })
    expect(p.opts?.wslenv).toEqual(['VAST_API_KEY/u', 'HF_TOKEN/u', 'CIVITAI_TOKEN/u'])
    // Never detached: a detached wsl.exe delivered no output on Windows (2026-12-01 harness).
    expect(p.opts && 'detached' in p.opts).toBe(false)
    expect(everything(f)).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(HF_KEY)
    const started = last(f)
    expect(started.rental).toMatchObject({ offer: null, instanceId: null, destroyed: null })
    expect(JSON.stringify(started.request)).not.toContain(VAST_KEY)
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('follows the stages forward only, tracks the rental and spend, stores the report with source null, confirms the destroy', async () => {
    const f = setup()
    f.uploadsText = JSON.stringify({ schema: 'mqo/1', kind: 'uploads', files: [{ name: 'x_mqo_all_nvfp4.safetensors', remote_path: 'out/x_mqo_all_nvfp4.safetensors', bytes: 10, status: 'uploaded' }] })
    const p = await startRun(f, { remoteSource: 'hf:owner/repo/x.safetensors', source: '', build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } })
    expect(last(f).stage).toBe('rent')
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n')
    await until(() => last(f).rental?.offer?.offerId === '77', 'offer')
    p.out('Vast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await until(() => last(f).stage === 'upload', 'upload')
    expect(last(f).rental).toMatchObject({ instanceId: 555, label: 'mqo-measure-x-ab12cd34', rate: 0.62, rentedAt: 1000 })
    p.out('Instance rate $0.600/hour (used for the spend cap)\n')
    f.clock = 1000 + 3600000
    await until(() => last(f).rental?.spentUsd === 0.6, 'spend')
    p.out('starting\n')
    await until(() => last(f).stage === 'prepare', 'prepare')
    p.out('running\n[mqo] calibration run 1/1 seed=1\n[mqo] measured 3/10 layers\n')
    await until(() => last(f).stage === 'measure' && last(f).progress?.done === 3, 'measure')
    // The log tail comes again: old lines never move the stage back.
    p.out('running\n[mqo] calibration run 1/1 seed=1\n[mqo] measured 2/10 layers\n')
    await tick(20)
    expect(last(f).stage).toBe('measure')
    expect(last(f).progress?.done).toBe(3)
    p.out('[mqo] wrote /root/mqo-work/build/x_mqo_all_nvfp4.safetensors (10 bytes)\n')
    await until(() => last(f).stage === 'build', 'build')
    p.out('[mqo] uploaded out/x_mqo_all_nvfp4.safetensors\n')
    await until(() => last(f).progress?.done === 1, 'build progress')
    p.out('complete\n')
    await until(() => last(f).stage === 'fetch', 'fetch')
    p.close(0)
    await until(() => last(f).status !== 'running', 'end')
    const done = last(f)
    expect(done.status).toBe('done')
    expect(done.error).toBeNull()
    expect(done.reportId).toBe('r-1')
    expect(f.added[0].opts.source).toBeNull()
    expect(done.rental).toMatchObject({ destroyed: true, spentUsd: 0.4321, instanceId: 555 })
    expect(done.rental?.uploads).toEqual([{ name: 'x_mqo_all_nvfp4.safetensors', remotePath: 'out/x_mqo_all_nvfp4.safetensors', bytes: 10, status: 'uploaded', error: null }])
    // The check ran mqo's own lookup, with the key in the environment only.
    const check = f.runs.find((r) => r.script.includes('_find_by_label'))!
    expect(check.script).toContain('vast._label(')
    expect(check.script).toContain(`dir=${RUNDIR}`)
    expect(check.script).not.toContain(VAST_KEY)
    expect(check.opts?.env).toEqual({ VAST_API_KEY: VAST_KEY, HF_TOKEN: '', CIVITAI_TOKEN: '' })
  })

  it('marks a run whose destroy is not confirmed', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'active', label: 'mqo-measure-x-ab12cd34', listed: [555], alive: [555] })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.err('mqo: error: Remote job failed\n')
    p.close(2)
    await until(() => last(f).status !== 'running', 'end')
    const j = last(f)
    expect(j.status).toBe('error')
    expect(j.rental?.destroyed).toBe(false)
    expect(j.error).toMatch(/Remote job failed/)
    expect(j.error).toMatch(/not confirmed destroyed/i)
    expect(j.error).toMatch(/instance 555/)
  })

  it('nothing rented: destroyed stays null and no API check runs', async () => {
    const f = setup()
    const p = await startRun(f)
    p.err('mqo: error: No matching Vast offer\n')
    p.close(2)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.destroyed).toBeNull()
    expect(f.runs.some((r) => r.script.includes('_find_by_label'))).toBe(false)
  })

  it('hides a key in log lines and in the error', async () => {
    const f = setup()
    const p = await startRun(f)
    p.err(`Traceback: Authorization: Bearer ${VAST_KEY}\n`)
    p.out(`token=${HF_KEY} leaked\n`)
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
    const j = last(f)
    expect(j.status).toBe('error')
    expect(j.error).toContain('[hidden]')
    expect(f.svc.log(j.id)).toContain('[hidden]')
    expect(everything(f)).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(HF_KEY)
    expect(f.svc.log(j.id)).not.toContain(VAST_KEY)
    const runLog = f.written.find((w) => w.path.endsWith('run.log'))!
    expect(runLog.text).not.toContain(VAST_KEY)
  })

  it('cancel sends SIGINT once and never SIGKILL', async () => {
    const f = setup()
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await until(() => last(f).stage === 'upload', 'upload')
    f.svc.cancelMeasure('q-vast-1')
    await until(() => stops(f).length === 1, 'sigint')
    f.svc.cancelMeasure('q-vast-1')
    await tick(80) // well past killMs
    expect(stops(f)).toEqual(['INT'])
    p.close(130)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(true)
    expect(stops(f)).toEqual(['INT'])
  })

  it('a cancel while the create call is out waits for its answer before the SIGINT', async () => {
    const f = setup()
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n')
    await until(() => last(f).rental?.offer !== null, 'offer')
    f.svc.cancelMeasure('q-vast-1')
    await tick(30)
    expect(stops(f)).toEqual([])
    p.out('Vast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await until(() => stops(f).length === 1, 'sigint after create')
    await tick(100) // past createWaitMs: still only one
    expect(stops(f)).toEqual(['INT'])
    p.close(130)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('a SIGINT that went out while the create call was out leaves the rental unconfirmed', async () => {
    const f = setup()
    f.rentalOut = ''
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n')
    await until(() => last(f).rental?.offer !== null, 'offer')
    f.svc.cancelMeasure('q-vast-1')
    await until(() => stops(f).length === 1, 'sigint after the wait') // createWaitMs passed without an answer
    p.close(130)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    expect(last(f).error).toMatch(/vast\.ai console/)
  })

  it('a stop signal WSL did not take can be sent again; still never a kill', async () => {
    const f = setup()
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await until(() => last(f).stage === 'upload', 'upload')
    const run = f.svc['d'].wsl.run
    let fail = true
    f.svc['d'].wsl.run = async (d, script, opts) => {
      if (fail && script.includes('RULZ_GONE')) {
        fail = false
        f.runs.push({ script, opts })
        return { code: null, stdout: '', stderr: 'Timed out' }
      }
      return run(d, script, opts)
    }
    f.svc.cancelMeasure('q-vast-1')
    await until(() => stops(f).length === 1, 'first try')
    await tick(20)
    expect(f.svc.log('q-vast-1')).toMatch(/could not be delivered/)
    f.svc.cancelMeasure('q-vast-1')
    await until(() => stops(f).length === 2, 'second try')
    f.svc.cancelMeasure('q-vast-1')
    await tick(40)
    expect(stops(f)).toEqual(['INT', 'INT'])
    p.close(130)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('a cancel before the pid is known is sent once the pid and start time arrive', async () => {
    const f = setup()
    await f.svc.startMeasure(vreq())
    await until(() => f.spawned.length === 1, 'spawn')
    f.svc.cancelMeasure('q-vast-1')
    f.spawned[0].out('RULZ_PID=4242\nRULZ_START=99\n')
    await until(() => stops(f).length === 1, 'sigint')
    await tick(40)
    expect(stops(f)).toEqual(['INT'])
    f.spawned[0].close(130)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('dispose sends SIGINT once, waits for the run to finish, and never kills', async () => {
    const f = setup()
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    const disposing = f.svc.dispose()
    await until(() => stops(f).length === 1, 'sigint')
    setTimeout(() => p.close(130), 50)
    await disposing
    expect(stops(f)).toEqual(['INT'])
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(true)
  })

  it('dispose gives up waiting after its bound, without a kill, and marks the rental unconfirmed', async () => {
    const f = setup({ disposeWaitMs: 50 })
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await f.svc.dispose()
    expect(stops(f)).toEqual(['INT'])
    expect(last(f).status).toBe('error')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/vast\.ai console/)
  })

  it('refuses a vast request with no device before any run folder is made', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(vreq({ device: null as never }))).rejects.toThrow(/GPU or the CPU/)
    expect(f.runs.some((r) => r.script.includes('RULZ_RUNDIR'))).toBe(false)
    expect(f.spawned).toHaveLength(0)
  })

  it('an unclear create stays unconfirmed when the label list is empty', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, state: 'active', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [], instance: null, instanceGone: null })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n')
    p.out('Vast create response unclear; looking for instance labelled mqo-measure-x-ab12cd34\n')
    p.err('RuntimeError: Vast create response was unclear and no instance labelled mqo-measure-x-ab12cd34 was found; check the vast.ai console and destroy it if present\n')
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/unclear/)
    expect(last(f).error).toMatch(/cloud\.vast\.ai\/instances/)
    expect(last(f).error).not.toMatch(/lists no machine/)
    const pending = f.runs.filter((r) => r.script.startsWith('rm -f -- ') && r.script.includes('.rulz-rental-pending'))
    expect(pending).toHaveLength(1)
    expect(pending[0].script).toContain(`printf %s 'mqo-measure-x-ab12cd34'`)
    expect(pending[0].script).not.toContain(VAST_KEY)
  })

  it('masks every stored key occurrence in a remote report without damaging its JSON', async () => {
    const f = setup()
    f.reportText = JSON.stringify({ ...reportObj(), note: `${VAST_KEY} before ${HF_KEY} and ${VAST_KEY}` })
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.close(0)
    await until(() => last(f).status !== 'running', 'end')
    expect(JSON.parse(f.added[0].text).note).toBe('[hidden] before [hidden] and [hidden]')
  })

  it('an empty label list after a create is not proof the machine is gone', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'active', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [], instance: 555, instanceGone: null })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.close(2)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    expect(last(f).error).not.toMatch(/lists no machine/)
  })

  it('a known instance that reaper calls gone is destroyed, and one that is not is alive', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'active', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [], instance: 555, instanceGone: true })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.close(0)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.destroyed).toBe(true)
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'active', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [], instance: 555, instanceGone: false })}\n`
    const again = await f.svc.checkRental('q-vast-1')
    expect(again).toMatchObject({ destroyed: false, instances: [555] })
    expect(last(f).rental?.destroyed).toBe(false)
  })

  it('masks a key in an upload error before it is stored', async () => {
    const f = setup()
    f.uploadsText = JSON.stringify({
      schema: 'mqo/1',
      kind: 'uploads',
      files: [{ name: `x-${VAST_KEY}.safetensors`, remote_path: `out/${HF_KEY}`, bytes: 4, status: 'failed', error: `upload failed ${VAST_KEY}` }]
    })
    const p = await startRun(f, { build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } })
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.close(0)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.uploads).toEqual([
      { name: '[hidden] (this line held a key)', remotePath: '[hidden] (this line held a key)', bytes: 4, status: 'failed', error: '[hidden] (this line held a key)' }
    ])
    expect(everything(f)).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(HF_KEY)
  })

  it('a delivered SIGINT is the only signal: no SIGTERM later (it could cut mqo\'s destroy short), never SIGKILL', async () => {
    const f = setup()
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    await until(() => last(f).stage === 'upload', 'upload')
    f.svc.cancelMeasure('q-vast-1')
    await until(() => stops(f).length === 1, 'sigint')
    await tick(120)
    expect(stops(f)).toEqual(['INT'])
    p.close(130)
    await until(() => last(f).status !== 'running', 'end')
    expect(stops(f)).toEqual(['INT'])
  })
})

describe('vastDryRun', () => {
  it('refuses before any rental when the app SSH key is not on the vast.ai account', async () => {
    const f = setup()
    f.httpAnswer = () => ({ status: 200, text: '{"ssh_keys": []}' })
    await expect(f.svc.vastDryRun(vreq())).rejects.toThrow(/not on your vast.ai account/)
    expect(f.runs.some((r) => r.script.includes('--dry-run'))).toBe(false)
    expect(f.http.every((h) => h.method === 'GET')).toBe(true)
  })

  it('returns the offer, with keys only in the environment', async () => {
    const f = setup()
    const offer = await f.svc.vastDryRun(vreq())
    expect(offer).toEqual({ offerId: '77', gpuName: 'RTX 5090', dph: 0.62, estimateHours: 1.4, estimateUsd: 0.87, capUsd: 3 })
    const dry = f.runs.find((r) => r.script.includes('--dry-run'))!
    expect(dry.script).not.toContain(VAST_KEY)
    expect(dry.script).not.toContain('ssh-agent')
    expect(dry.opts?.env?.VAST_API_KEY).toBe(VAST_KEY)
    expect(f.spawned).toHaveLength(0)
    expect(everything(f)).not.toContain(VAST_KEY)
  })

  it('puts the ignored and favorite ids from one read into job.json', async () => {
    const f = setup()
    f.machineLists = { ignored: [12, 13], favorites: [20], error: null }
    const offer = await f.svc.vastDryRun(vreq())
    expect(offer.machineListError).toBeUndefined()
    const job = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(job.ignore_machines).toEqual([12, 13])
    expect(job.favorite_machines).toEqual([20])
  })

  it('a list that cannot be read still prices, with empty lists and the error in the result', async () => {
    const f = setup()
    f.machineLists = { ignored: [], favorites: [], error: 'The vast.ai machine list could not be read: the file is not valid JSON' }
    const offer = await f.svc.vastDryRun(vreq())
    expect(offer.machineListError).toMatch(/could not be read/)
    const job = JSON.parse(f.written.find((w) => w.path.endsWith('/job.json'))!.text)
    expect(job.ignore_machines).toEqual([])
    expect(job.favorite_machines).toEqual([])
  })

  it('a list that cannot be read is also named when the price check finds no offer', async () => {
    const f = setup()
    f.machineLists = { ignored: [], favorites: [], error: 'The vast.ai machine list could not be read: the file is not valid JSON.' }
    f.dryOut = { code: 2, stdout: '', stderr: 'mqo: error: No matching Vast offer\n' }
    const err = await f.svc.vastDryRun(vreq()).catch((e: Error) => e)
    expect((err as Error).message).toMatch(/No vast\.ai offer matches/)
    expect((err as Error).message).toMatch(/machine list could not be read: the file is not valid JSON\. This check ignored/)
    f.dryOut = { code: 2, stdout: '', stderr: 'mqo: error: something odd\n' }
    const err2 = await f.svc.vastDryRun(vreq()).catch((e: Error) => e)
    expect((err2 as Error).message).toMatch(/could not be read/)
  })

  it('says plainly when there is no offer, without the key', async () => {
    const f = setup()
    f.dryOut = { code: 2, stdout: '', stderr: 'mqo: error: No matching Vast offer\n' }
    await expect(f.svc.vastDryRun(vreq())).rejects.toThrow(/No vast\.ai offer matches/)
    f.dryOut = { code: 2, stdout: '', stderr: `mqo: error: bad thing ${VAST_KEY}\n` }
    const err = await f.svc.vastDryRun(vreq()).catch((e: Error) => e)
    expect((err as Error).message).not.toContain(VAST_KEY)
    f.keys = {}
    await expect(f.svc.vastDryRun(vreq())).rejects.toThrow(/vast\.ai API key/)
  })
})

describe('rental checks', () => {
  it('rebuilds an unresolved pending-only rental at startup and checks it again', async () => {
    const f = setup()
    f.openOut = `RULZ_OPEN|${RUNDIR}\n`
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, state: 'pending', label: 'mqo-pending', listed: [], alive: [] })}\n`
    await f.svc.checkEarlierRentals()
    expect(f.svc.measureJobs()[0]).toMatchObject({ runDir: RUNDIR, rental: { label: 'mqo-pending', destroyed: false } })
    expect((await f.svc.checkRental('q-vast-1')).destroyed).toBe(false)
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, state: 'pending', label: 'mqo-pending', listed: [8], alive: [] })}\n`
    expect((await f.svc.checkRental('q-vast-1')).destroyed).toBe(true)
  })
  it('a rental check that printed rows but no end line is not an answer', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'destroyed', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [] })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    f.rentalEnd = false
    p.close(2)
    await until(() => last(f).status !== 'running', 'end')
    // The rows alone say "destroyed", but the check was cut off: the destroy is not confirmed.
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    f.rentalEnd = true
    expect((await f.svc.checkRental('q-vast-1')).destroyed).toBe(true)
  })
  it('checkRental asks again for a finished run and updates the job', async () => {
    const f = setup()
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'active', label: 'mqo-measure-x-ab12cd34', listed: null, alive: null })}\n`
    const p = await startRun(f)
    p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\nVast instance 555 created (mqo-measure-x-ab12cd34)\n')
    p.close(2)
    await until(() => last(f).status !== 'running', 'end')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: RUNDIR, run: 'ab12cd34', state: 'destroyed', label: 'mqo-measure-x-ab12cd34', listed: [], alive: [] })}\n`
    const c = await f.svc.checkRental('q-vast-1')
    expect(c).toMatchObject({ jobId: 'q-vast-1', label: 'mqo-measure-x-ab12cd34', instances: [], destroyed: true })
    expect(last(f).rental?.destroyed).toBe(true)
    // The stale warning is gone; the run's own error stays.
    expect(last(f).error).not.toMatch(/not confirmed destroyed/i)
    expect(last(f).error).toMatch(/mqo crashed|mqo stopped/)
    expect(f.svc.measureJobs()[0].rental?.destroyed).toBe(true)
    expect(f.svc.measureJobs()[0].error).not.toMatch(/not confirmed destroyed/i)
    await expect(f.svc.checkRental('nope')).rejects.toThrow(/no rental/)
  })

  it('at app start, lists an earlier rental that is not confirmed gone and updates a confirmed one in history', async () => {
    const f = setup()
    const OTHER = '/home/jeff/.rulz-model-merger/quant/q-old-2'
    const OLD = '/home/jeff/.rulz-model-merger/quant/q-old-1'
    f.openOut = `RULZ_OPEN|${OLD}\nRULZ_OPEN|${OTHER}\nRULZ_OPEN|/etc/evil\n`
    f.rentalOut = [
      `RULZ_RENTAL|${JSON.stringify({ dir: OLD, run: 'aa', state: 'active', label: 'mqo-measure-a-aa', listed: [9], alive: [9] })}`,
      `RULZ_RENTAL|${JSON.stringify({ dir: OTHER, run: 'bb', state: 'destroyed', label: 'mqo-measure-b-bb', listed: [], alive: [] })}`
    ].join('\n')
    const stored: QuantMeasureJob = {
      id: 'q-old-2', kind: 'measure', request: vreq(), status: 'done', stage: 'fetch', createdAt: 5, finishedAt: 6, progress: null, error: null,
      runDir: OTHER, captureBytes: null, reportId: 'r-9', rental: { offer: null, instanceId: 8, label: 'mqo-measure-b-bb', rate: 0.5, rentedAt: 1, spentUsd: 0.1, destroyed: false, uploads: [] }
    }
    f.history.set('q-old-2', stored)
    await f.svc.checkEarlierRentals()
    const check = f.runs.find((r) => r.script.includes('_find_by_label'))!
    expect(check.script).not.toContain('/etc/evil')
    expect(check.script).not.toContain(VAST_KEY)
    const listed = f.svc.measureJobs()
    expect(listed.map((j) => j.id)).toEqual(['q-old-1'])
    expect(listed[0]).toMatchObject({ status: 'error', runDir: OLD, rental: { destroyed: false, label: 'mqo-measure-a-aa' } })
    expect(listed[0].error).toMatch(/instance 9/)
    const updated = f.mjobs.find((j) => j.id === 'q-old-2')!
    expect(updated).toMatchObject({ reportId: 'r-9', status: 'done', rental: { destroyed: true, instanceId: 8 } })
  })

  it('at app start without open rentals asks nothing', async () => {
    const f = setup()
    await f.svc.checkEarlierRentals()
    expect(f.runs.some((r) => r.script.includes('_find_by_label') || r.script.includes('RULZ_INSTALLED'))).toBe(false)
  })

  it('retries a failed folder list and does not treat it as no open rentals', async () => {
    const f = setup({ openRetryMs: 0 })
    f.openFail = 'code'
    await f.svc.checkEarlierRentals()
    expect(f.runs.filter((r) => r.script.includes('RULZ_OPEN|'))).toHaveLength(3)
    // The folder the failed scan did list is still checked (one bad folder must not hide the others).
    expect(f.runs.some((r) => r.script.includes('_find_by_label') && r.script.includes(RUNDIR))).toBe(true)
    const j = f.svc.measureJobs().find((x) => x.id === 'rental-check-1000')!
    expect(j).toMatchObject({ id: 'rental-check-1000', status: 'error', runDir: null, rental: { destroyed: false } })
    expect(j.request.target).toBe('vast')
    expect(j.error).toMatch(/could not be checked/)
    expect(j.error).toMatch(/https:\/\/cloud\.vast\.ai\/instances\//)
    expect(j.error).toMatch(/wsl died/)
    await expect(f.svc.checkRental(j.id)).rejects.toThrow(/no run folder/)
    await expect(f.svc.checkRental('nope')).rejects.toThrow(/no rental/)
    f.openFail = 'throw'
    f.runs.length = 0
    await f.svc.checkEarlierRentals()
    expect(f.runs.filter((r) => r.script.includes('RULZ_OPEN|'))).toHaveLength(3)
    const j2 = f.svc.measureJobs().find((x) => x.id === 'rental-check-1000-b')!
    expect(j2.runDir).toBeNull()
    expect(j2.rental?.destroyed).toBe(false)
    expect(j2.error).toMatch(/could not be checked/)
    expect(j2.error).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(VAST_KEY)
  })

  it('masks a key carried in a rental check row', async () => {
    const f = setup()
    const OLD = '/home/jeff/.rulz-model-merger/quant/q-old-1'
    f.openOut = `RULZ_OPEN|${OLD}\n`
    f.rentalOut = `RULZ_RENTAL|${JSON.stringify({ dir: OLD, run: 'aa', state: 'active', label: `mqo-${HF_KEY}`, listed: [9], alive: [9], error: `boom ${VAST_KEY}` })}\n`
    await f.svc.checkEarlierRentals()
    const j = f.svc.measureJobs()[0]
    expect(j.rental?.label).toBe('[hidden] (this line held a key)')
    expect(j.error).not.toContain(VAST_KEY)
    expect(j.error).not.toContain(HF_KEY)
    expect(everything(f)).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(HF_KEY)
  })
})

describe('the app SSH key', () => {
  it('makes the key and reports it', async () => {
    const f = setup()
    const st = await f.svc.createSshKey()
    expect(st.sshKey).toEqual({ exists: true, publicKey: PUB, fingerprint: '256 SHA256:abc rulz-model-merger (ED25519)' })
    const script = f.runs.find((r) => r.script.includes('ssh-keygen -q -t ed25519'))!.script
    expect(script).toContain('chmod 700')
    expect(script).toContain('chmod 600')
    expect(script).toContain('if [ ! -f "$K" ]')
    f.sshOut = 'RULZ_ERR=ssh-keygen is not installed in WSL (sudo apt install openssh-client).\n'
    await expect(f.svc.createSshKey()).rejects.toThrow(/ssh-keygen is not installed/)
  })

  it('adds it to vast.ai only when it is not listed, and errors carry no key or body', async () => {
    const f = setup()
    // Raw JSON with escaped slashes, as some servers send it.
    f.httpAnswer = (m) => (m === 'GET' ? { status: 200, text: `[{"id": 1, "public_key": "${PUB.replace(/\//g, '\\/')}"}]` } : { status: 200, text: '{}' })
    await f.svc.addSshKeyToVast()
    expect(f.http.map((h) => h.method)).toEqual(['GET'])
    f.http = []
    f.httpAnswer = (m) => (m === 'GET' ? { status: 200, text: '{"ssh_keys": []}' } : { status: 200, text: '{"success": true}' })
    await f.svc.addSshKeyToVast()
    expect(f.http.map((h) => h.method)).toEqual(['GET', 'POST'])
    expect(f.http[1].url).toBe('https://console.vast.ai/api/v0/ssh/')
    expect(JSON.parse(f.http[1].body!)).toEqual({ ssh_key: PUB })
    expect(f.http[1].headers.Authorization).toBe(`Bearer ${VAST_KEY}`)
    f.httpAnswer = () => ({ status: 401, text: `secret body ${VAST_KEY}` })
    const err = (await f.svc.addSshKeyToVast().catch((e: Error) => e)) as Error
    expect(err.message).toMatch(/HTTP 401/)
    expect(err.message).not.toContain(VAST_KEY)
    expect(err.message).not.toContain('secret body')
    f.keys = {}
    await expect(f.svc.addSshKeyToVast()).rejects.toThrow(/API key/)
  })
})

describe('keys from the environment or the files on this PC, with a real KeyStore on a temporary home', () => {
  // Never the real profile: a temporary home and a plain object for the environment.
  let available = true
  const fakeEncryption = (): KeyEncryption => ({
    isEncryptionAvailable: () => available,
    encryptString: (s) => Buffer.from(`enc:${s.split('').reverse().join('')}`),
    decryptString: (b) => b.toString().slice(4).split('').reverse().join('')
  })
  const PC_HF = 'hf_pc_file_token_0123456789'
  const withStore = async (
    fn: (make: (env?: Record<string, string>) => { store: KeyStore; home: string }) => Promise<void>
  ): Promise<void> => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-svc-keys-'))
    available = true
    try {
      await fn((env = {}) => {
        const home = join(root, 'home')
        mkdirSync(home, { recursive: true })
        return { store: new KeyStore(join(root, 'userData'), fakeEncryption(), { home, env }), home }
      })
    } finally {
      rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  }
  const tokenFile = (home: string, text: string): void => {
    mkdirSync(join(home, '.cache', 'huggingface'), { recursive: true })
    writeFileSync(join(home, '.cache', 'huggingface', 'token'), text)
  }
  const tokensSent = (c: { issues: Array<{ code: string; message: string }> }): { code: string; message: string } | undefined =>
    c.issues.find((i) => i.code.startsWith('vast-tokens-sent'))

  it('a Hugging Face token saved on this PC gets a confirm that names it, and the code names the source', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      tokenFile(home, `${PC_HF}\n`)
      const f = setup({ keys: store })
      const t = tokensSent(await f.svc.checkMeasure(vreq()))!
      expect(t.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      expect(t.message).toContain('the Hugging Face token is the one saved on this PC (shared with the suite launcher and other RulZ apps)')
      expect(t.message).not.toContain(PC_HF)
      // The confirm of an app-saved token (or none) does not cover it.
      await expect(f.svc.startMeasure(vreq({ confirmed: [TOKENS] }))).rejects.toThrow(/Confirm first: .*saved on this PC/)
      await expect(f.svc.startMeasure(vreq({ confirmed: [] }))).rejects.toThrow(/Confirm first/)
      expect(f.spawned).toHaveLength(0)
      const p = await startRun(f, { confirmed: [t.code] })
      p.close(1)
      await until(() => last(f).status !== 'running', 'end')
    })
  })

  it('names the environment variable when the token comes from the environment', async () => {
    await withStore(async (make) => {
      const { store } = make({ HUGGING_FACE_HUB_TOKEN: 'hf_env_token_0123456789' })
      store.set('VAST_API_KEY', VAST_KEY)
      const f = setup({ keys: store })
      const t = tokensSent(await f.svc.checkMeasure(vreq()))!
      expect(t.code).toBe('vast-tokens-sent:hf=env:HUGGING_FACE_HUB_TOKEN,civitai=none')
      expect(t.message).toContain('the Hugging Face token comes from the environment variable HUGGING_FACE_HUB_TOKEN')
      expect(t.message).not.toContain('hf_env_token_0123456789')
    })
  })

  it("the app's own token adds no PC note, and a vast.ai key from this PC is no longer reported missing", async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('HF_TOKEN', HF_KEY)
      mkdirSync(join(home, '.config', 'vastai'), { recursive: true })
      writeFileSync(join(home, '.config', 'vastai', 'vast_api_key'), `${VAST_KEY}\n`)
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq())
      expect(codes(c)).not.toContain('block:vast-key-missing')
      const t = tokensSent(c)!
      expect(t.code).toBe(TOKENS)
      expect(t.message).not.toContain('Not stored in this app')
    })
  })

  it('a malformed fallback token is not set, so no token is sent and no confirm is asked', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      tokenFile(home, 'two words in the file')
      const f = setup({ keys: store })
      expect(tokensSent(await f.svc.checkMeasure(vreq()))).toBeUndefined()
      expect(store.get('HF_TOKEN')).toBeNull()
    })
  })

  it('clearing the app token after confirming (the PC one takes over) needs a fresh confirm', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      store.set('HF_TOKEN', HF_KEY)
      tokenFile(home, `${PC_HF}\n`)
      const f = setup({ keys: store })
      const first = tokensSent(await f.svc.checkMeasure(vreq()))!
      expect(first.code).toBe(TOKENS)
      store.set('HF_TOKEN', '')
      const second = tokensSent(await f.svc.checkMeasure(vreq()))!
      expect(second.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      await expect(f.svc.startMeasure(vreq({ confirmed: [first.code] }))).rejects.toThrow(/Confirm first/)
      expect(f.spawned).toHaveLength(0)
    })
  })

  it('a token that appears after the check but before the rental is refused without its confirm', async () => {
    const f = setup({
      keys: {
        // The check sees only the vast.ai key; the rental then reads a Hugging Face token as well.
        status: () => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => (n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? PC_HF : null),
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? PC_HF : null, from: n === 'VAST_API_KEY' ? 'app' : n === 'HF_TOKEN' ? 'pc' : null, envVar: null })
      }
    })
    expect(tokensSent(await f.svc.checkMeasure(vreq()))).toBeUndefined()
    await expect(f.svc.startMeasure(vreq({ confirmed: [] }))).rejects.toThrow(/Confirm first: .*saved on this PC/)
    expect(f.spawned).toHaveLength(0)
    const p = await startRun(f, { confirmed: ['vast-tokens-sent:hf=pc,civitai=none'] })
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('renting works without encryption when the keys come from the environment or the PC files', async () => {
    await withStore(async (make) => {
      const { store, home } = make({ VAST_API_KEY: VAST_KEY })
      tokenFile(home, `${PC_HF}\n`)
      available = false
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq())
      expect(codes(c).filter((x) => x.startsWith('block:'))).toEqual([])
      expect(tokensSent(c)!.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      const p = await startRun(f, { confirmed: [tokensSent(c)!.code] })
      p.close(1)
      await until(() => last(f).status !== 'running', 'end')
    })
  })

  it('without encryption and with no other source, the vast.ai key is missing and the text says how to give it', async () => {
    await withStore(async (make) => {
      const { store } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      available = false
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq())
      const block = c.issues.find((i) => i.code === 'vast-key-missing')!
      expect(block.level).toBe('block')
      expect(block.message).toContain('cannot be read')
      expect(block.message).toContain('VAST_API_KEY environment variable')
      expect(block.message).not.toContain('stored or used')
    })
  })

  it('one key that cannot be read never stops the others from being masked or the lookup from running anonymously for it', async () => {
    const keys = {
      status: () => {
        throw new Error('not used here')
      },
      get: (n: QuantKeyName): string | null => {
        if (n === 'HF_TOKEN') throw new Error('cannot read')
        return n === 'VAST_API_KEY' ? VAST_KEY : 'civitai_token_0123456789'
      },
      read: (n: QuantKeyName) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : null, from: null, envVar: null })
    } as unknown as QuantKeysApi
    const f = setup({ keys })
    const masker = (f.svc as unknown as { storedKeysMasker(): (t: string) => string }).storedKeysMasker()
    expect(masker(`a ${VAST_KEY} b`)).not.toContain(VAST_KEY)
    expect(masker('x civitai_token_0123456789 y')).not.toContain('civitai_token_0123456789')
    const secrets = (f.svc as unknown as { readSecrets(): Array<string | null> }).readSecrets()
    expect(secrets).toEqual([VAST_KEY, null, 'civitai_token_0123456789'])
  })

  it('an unreadable Hugging Face token is not given to an authenticated source check', async () => {
    const f = setup({
      keys: {
        status: (): QuantKeysStatus => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: 'app', CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => {
          if (n === 'HF_TOKEN') throw new Error('cannot read')
          return n === 'VAST_API_KEY' ? VAST_KEY : null
        },
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : null, from: n === 'VAST_API_KEY' ? 'app' : null, envVar: null })
      }
    })
    await f.svc.checkMeasure(
      vreq({ source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: {}, vast: { ...DEFAULT_VAST, sendTokens: true } })
    )
    const looked = f.runs.filter((r) => r.script.includes('check-sources'))
    expect(looked).toHaveLength(1)
    expect(looked[0].opts?.env?.HF_TOKEN).toBe('')
  })
})

describe('one read of the vast.ai key for the SSH check and the rental', () => {
  // A key store whose vast.ai key is a new value on every read: whatever is checked must be what is used.
  function rotating(): { api: QuantKeysApi; reads: () => string[] } {
    const seen: string[] = []
    const next = (): string => {
      const v = `vastkey-read-${seen.length + 1}-0123456789`
      seen.push(v)
      return v
    }
    const api: QuantKeysApi = {
      status: (): QuantKeysStatus => ({
        encryptionAvailable: true,
        set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
        from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
        envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
        appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
        sshKey: { exists: false, publicKey: null, fingerprint: null }
      }),
      get: (n) => (n === 'VAST_API_KEY' ? 'vastkey-from-get-0123456789' : null),
      read: (n) => (n === 'VAST_API_KEY' ? { value: next(), from: 'app', envVar: null } : { value: null, from: null, envVar: null })
    }
    return { api, reads: () => seen }
  }
  const bearer = (f: Fake): string[] => f.http.map((h) => h.headers.Authorization ?? '')

  it('the dry run checks the SSH key with the key it then uses, from a single read', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    await f.svc.vastDryRun(vreq())
    expect(r.reads()).toHaveLength(1)
    expect(bearer(f)).toEqual([`Bearer ${r.reads()[0]}`])
    const dry = f.runs.find((x) => x.script.includes('--dry-run'))!
    expect(dry.opts?.env?.VAST_API_KEY).toBe(r.reads()[0])
  })

  it('a rental runs the same SSH check with the key it rents with, from a single read', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    const p = await startRun(f, { confirmed: [] })
    expect(r.reads()).toHaveLength(1)
    expect(bearer(f)).toEqual([`Bearer ${r.reads()[0]}`])
    expect(p.opts?.env?.VAST_API_KEY).toBe(r.reads()[0])
    p.close(1)
    await until(() => last(f).status !== 'running', 'end')
  })

  it('a rental is refused, and nothing is started, when the app SSH key is not on the account of that key', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    f.httpAnswer = () => ({ status: 200, text: '{"ssh_keys": []}' })
    await expect(f.svc.startMeasure(vreq({ confirmed: [] }))).rejects.toThrow(/not on your vast.ai account/)
    expect(f.spawned).toHaveLength(0)
    expect(f.written.some((w) => w.path.endsWith('/job.json'))).toBe(false)
    // and when the app SSH key does not exist at all
    const g = setup({ keys: rotating().api })
    g.sshOut = ''
    await expect(g.svc.startMeasure(vreq({ confirmed: [] }))).rejects.toThrow(/make the app SSH key first/)
    expect(g.spawned).toHaveLength(0)
  })
})

describe('the SSH check and a key typed into a source use the same snapshot as the rental', () => {
  it('the SSH check of the dry run and of the rental use the distribution of the settings snapshot of that run', async () => {
    const f = setup()
    let n = 0
    f.distroSeq = () => `distro-${++n}`
    await f.svc.vastDryRun(vreq())
    const ssh = f.runs.filter((r) => r.script.includes('RULZ_SSH_PUB'))
    const dry = f.runs.find((r) => r.script.includes('--dry-run'))!
    expect(ssh).toHaveLength(1)
    expect(ssh[0].distro).toBe(dry.distro)
    const g = setup()
    let m = 0
    g.distroSeq = () => `distro-${++m}`
    const p = await startRun(g)
    const gssh = g.runs.filter((r) => r.script.includes('RULZ_SSH_PUB'))
    expect(gssh).toHaveLength(1)
    expect(gssh[0].distro).toBe(p.distro)
    p.close(1)
    await until(() => last(g).status !== 'running', 'end')
  })

  const TYPED = 'hf_typed_into_a_path_0123456789'
  const fromSource = (): Partial<QuantMeasureRequest> => ({ source: '', remoteSource: `hf:owner/repo/${HF_KEY}/x.safetensors`, extraSources: {} })

  it('blocks a source that holds one of the keys, without saying which', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(fromSource()))
    const block = c.issues.find((i) => i.code === 'key-in-source')!
    expect(block.level).toBe('block')
    expect(block.message).toBe('A source contains one of your keys. Remove it from the path; the app uses the saved key itself.')
    expect(JSON.stringify(c)).not.toContain(TYPED)
    expect(block.message).not.toContain(HF_KEY)
    await expect(f.svc.startMeasure(vreq(fromSource()))).rejects.toThrow(/contains one of your keys/)
    expect(f.spawned).toHaveLength(0)
    // a key in the name of an extra file is found as well, and a source without a key is not
    const g = setup()
    expect(codes(await g.svc.checkMeasure(vreq({ extraSources: { [`vae/${VAST_KEY}.safetensors`]: 'hf:owner/repo/v.safetensors' } })))).toContain('block:key-in-source')
    expect(codes(await g.svc.checkMeasure(vreq()))).not.toContain('block:key-in-source')
  })

  it('is checked again with the keys read for the rental', async () => {
    const LATE = 'late_token_0123456789abcdef'
    const f = setup({
      keys: {
        // The check sees no Hugging Face token; the rental reads one, and the source holds it.
        status: () => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => (n === 'VAST_API_KEY' ? VAST_KEY : null),
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? LATE : null, from: n === 'VAST_API_KEY' ? 'app' : n === 'HF_TOKEN' ? 'pc' : null, envVar: null })
      }
    })
    const req = vreq({ source: '', remoteSource: `hf:owner/repo/${LATE}.safetensors`, extraSources: {}, confirmed: ['vast-tokens-sent:hf=pc,civitai=none'] })
    expect(codes(await f.svc.checkMeasure(req))).not.toContain('block:key-in-source')
    await expect(f.svc.startMeasure(req)).rejects.toThrow(/contains one of your keys/)
    expect(f.spawned).toHaveLength(0)
    expect(f.written.some((w) => w.path.endsWith('/job.json'))).toBe(false)
  })
})
