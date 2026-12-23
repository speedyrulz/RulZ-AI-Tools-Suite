// The setup of the vast.ai tests: the real service on a real temp folder (ComfyUI, models, base folder, app data), with
// stand-ins for every program. Nothing is started, nobody is asked over the network, and the keys are made up.
// - a rental run is a FakeRental: the test says what the engine prints and when it ends, and counts the stop requests;
// - the short engine calls (inspect, check-sources, node-packs, --dry-run, rental_check.py) answer by themselves from
//   the fields of the fake, and every one is kept with its arguments and environment.
import { EventEmitter } from 'node:events'
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import {
  DEFAULT_MEASURE,
  DEFAULT_VAST,
  type QuantKeyName,
  type QuantKeysStatus,
  type QuantMeasureJob,
  type QuantMeasureRequest,
  type QuantRentals,
  type QuantReport,
  type QuantReportMeta
} from '@shared/quant'
import { QuantService, type QuantKeysApi, type QuantReportsApi, type QuantServiceDeps } from '../src/main/quant/service'
import type { HttpFn } from '../src/main/quant/vast'
import type { HostedExit, HostedProcess, HostedSpec, RentalProcess, RentalSpec, RentalStop, WinhostInfo } from '../src/main/win/processHost'
import { FakeHosted, INFO } from './fixtures/fakeHosted'
import { makeModelsTree, type ModelsTree } from './fixtures/modelsTree'

export const VAST_KEY = 'vastkey-0123456789abcdef'
export const HF_KEY = 'hf_tokenvalue987654321'
/** The confirm code of the default fake keys: an app-saved Hugging Face token, no Civitai token. */
export const TOKENS = 'vast-tokens-sent:hf=app,civitai=none'
export const SHA = 'a'.repeat(64)
export const PUB = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIabc/def+ghi rulz-model-merger'
export const FINGERPRINT = '256 SHA256:abc rulz-model-merger (ED25519)'
export const HELPERS = 'C:\\app\\engine\\win'
export const OFFER = 'Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n'
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.4.2', files: { 'mqo/a.py': 'b'.repeat(64) } }

export const workflow = (): Record<string, unknown> => ({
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

export const reportObj = (): QuantReport => ({
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'x.safetensors', sha256: SHA },
  non_quantizable_bytes: 10,
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, error: {} }]
})

/** A run that rents, as the service sees it: it can be asked to stop and be let go. The test plays the engine. */
export class FakeRental extends EventEmitter implements RentalProcess {
  readonly started: Promise<WinhostInfo>
  readonly done: Promise<HostedExit>
  /** Stop requests that reached the host, and times it was let go. */
  stops = 0
  letGos = 0
  /** What the host answers to a stop: delivered, not delivered, or nothing yet (the test calls answerStop). */
  onStop: 'sent' | 'lost' | 'hold' = 'sent'
  private delivered = false
  private exitValue: HostedExit | null = null
  private infoValue: WinhostInfo | null = null
  private never = false
  private held: ((r: RentalStop) => void) | null = null
  private resolveStarted!: (i: WinhostInfo) => void
  private rejectStarted!: (e: Error) => void
  private resolveDone!: (e: HostedExit) => void

  constructor(
    readonly spec: RentalSpec,
    /** The records and job.json that were on the disk at the moment the engine was started. */
    readonly atStart: { records: Record<string, unknown>[]; job: Record<string, any> }
  ) {
    super()
    this.started = new Promise((res, rej) => {
      this.resolveStarted = res
      this.rejectStarted = rej
    })
    this.started.catch(() => undefined)
    this.done = new Promise((res) => (this.resolveDone = res))
  }
  named(): void {
    this.infoValue = INFO
    this.resolveStarted(INFO)
  }
  failStart(message: string): void {
    this.never = true
    this.rejectStarted(new Error(message))
    this.close(3)
  }
  out(t: string): void {
    this.emit('stdout', t)
  }
  err(t: string): void {
    this.emit('stderr', t)
  }
  close(code: number | null): void {
    if (this.exitValue) return
    this.exitValue = { code, signal: null }
    this.rejectStarted(new Error('The program ended before it started.'))
    this.held?.({ delivered: false, ended: true })
    this.emit('exit', this.exitValue)
    this.resolveDone(this.exitValue)
  }
  info(): WinhostInfo | null {
    return this.infoValue
  }
  hasExited(): boolean {
    return this.exitValue !== null
  }
  neverStarted(): boolean {
    return this.never
  }
  async requestStop(): Promise<RentalStop> {
    await Promise.race([this.started.catch(() => undefined), this.done])
    if (this.exitValue) return { delivered: this.delivered, ended: true }
    if (this.delivered) return { delivered: true, ended: false }
    this.stops++
    if (this.onStop === 'hold') return new Promise((res) => (this.held = res))
    this.delivered = this.onStop === 'sent'
    return { delivered: this.delivered, ended: false }
  }
  answerStop(delivered: boolean): void {
    this.delivered = delivered
    this.held?.({ delivered, ended: false })
    this.held = null
  }
  letGo(): void {
    this.letGos++
  }
}

export interface ShortCall {
  /** inspect, check-sources, node-packs, dry-run, rental-check, rental-destroy. */
  what: string
  /** The arguments after the script. */
  args: string[]
  spec: HostedSpec
  /** job.json / workflow.json of the working folder, or the request file, as they were when it started. */
  files: Record<string, any>
}
export interface RentalRequest {
  entries: Array<{ id: string; label: string; instances: number[] }>
  namespace: string
}
type Answer = { code: number; stdout: string; stderr?: string }

export interface VastFake {
  svc: QuantService
  tree: ModelsTree
  userData: string
  rentalsDir: string
  workflowPath: string
  rentals: FakeRental[]
  calls: ShortCall[]
  mjobs: QuantMeasureJob[]
  views: QuantRentals[]
  logs: string[]
  awake: boolean[]
  added: Array<{ text: string; opts: { source: string | null } }>
  keys: Partial<Record<QuantKeyName, string>>
  encryption: boolean
  machineLists?: { ignored: number[]; favorites: number[]; error: string | null }
  /** What ComfyUI's Python says about its packages. */
  tools: string
  dryOut: Answer
  nodePacksOut: Answer
  sourceAnswers: Record<string, { status?: string; detail?: string }>
  sourceOut: Answer | null
  /** What vast.ai "says": the machines it lists, and everything about the answer that can go wrong. */
  vast: { machines: Array<{ id: number; label: string; status?: string; dph?: number }>; account: number | null; complete: boolean; error: string | null; unknown: number[]; raw: Answer | null; hold: Promise<void> | null }
  destroyOut: ((id: number) => Answer) | null
  ssh: { exists: boolean; problem: string | null; created: number }
  http: Array<{ method: string; url: string; headers: Record<string, string>; body?: string }>
  httpAnswer: (method: string, url: string) => { status: number; text: string }
  history: Map<string, QuantMeasureJob>
  clock: number
  /** Hold the host's first line of the next rental back. */
  holdName: boolean
}

export interface VastOptions {
  keys?: QuantKeysApi
  /** Another service on the folders of this fake: the app after a crash or a restart. */
  on?: VastFake
  over?: Partial<QuantServiceDeps>
}

const readJson = (p: string): any => {
  try {
    return JSON.parse(readFileSync(p, 'utf8'))
  } catch {
    return undefined
  }
}

export function records(f: Pick<VastFake, 'rentalsDir'>): Record<string, any>[] {
  let names: string[] = []
  try {
    names = readdirSync(f.rentalsDir)
  } catch {
    return []
  }
  return names.filter((n) => /^[A-Za-z0-9-]+\.json$/.test(n)).map((n) => readJson(win32.join(f.rentalsDir, n)))
}

export function setupVast(opts: VastOptions = {}): VastFake {
  const tree = opts.on?.tree ?? makeModelsTree()
  if (!opts.on) {
    mkdirSync(win32.join(tree.comfy, 'comfy'), { recursive: true })
    for (const [name, bytes] of [['diffusion_models/x.safetensors', 3000], ['text_encoders/enc.safetensors', 1000], ['vae/sub/vae.safetensors', 1000]] as const) {
      const p = win32.join(tree.models, ...name.split('/'))
      mkdirSync(win32.dirname(p), { recursive: true })
      writeFileSync(p, Buffer.alloc(bytes))
    }
    writeFileSync(win32.join(tree.dir, 'flow.json'), JSON.stringify(workflow()))
    // Windows' OpenSSH, as far as the check looks at it
    mkdirSync(win32.join(tree.dir, 'OpenSSH'))
    for (const n of ['ssh.exe', 'scp.exe']) writeFileSync(win32.join(tree.dir, 'OpenSSH', n), '')
  }
  const userData = win32.join(tree.dir, 'userData')
  mkdirSync(win32.join(tree.dir, 'temp'), { recursive: true })
  const f = {
    tree,
    userData,
    rentalsDir: win32.join(userData, 'quant', 'rentals'),
    workflowPath: win32.join(tree.dir, 'flow.json'),
    rentals: [],
    calls: [],
    mjobs: [],
    views: [],
    logs: [],
    awake: [],
    added: [],
    keys: { VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY },
    encryption: true,
    tools: 'RULZ_VCHK_REQUESTS=2.32.3\nRULZ_VCHK_HUB=1.5.0 1\n',
    dryOut: { code: 0, stdout: `${OFFER}[mqo] C:\\x\n` },
    nodePacksOut: { code: 0, stdout: `${JSON.stringify({ schema: 'mqo/1', kind: 'node-packs', packs: [], missing: [], builtin: 13 })}\n` },
    sourceAnswers: {},
    sourceOut: null,
    vast: opts.on?.vast ?? { machines: [], account: 42, complete: true, error: null, unknown: [], raw: null, hold: null },
    destroyOut: null,
    ssh: { exists: true, problem: null, created: 0 },
    http: [],
    // by default the vast.ai account lists the app SSH key (a rental is refused otherwise)
    httpAnswer: (_m: string, url: string) => (url.endsWith('users/current/') ? { status: 200, text: '{"id": 42, "email": "private"}' } : { status: 200, text: JSON.stringify({ ssh_keys: [{ id: 1, public_key: PUB }] }) }),
    history: opts.on?.history ?? new Map(),
    clock: opts.on?.clock ?? 1000,
    holdName: false
  } as unknown as VastFake

  const rentalAnswer = (req: RentalRequest): string => {
    const labels = new Set(req.entries.map((e) => e.label))
    const shown = (m: VastFake['vast']['machines'][number]): object => ({ id: m.id, status: m.status ?? 'running', dph: m.dph ?? 0.6 })
    return `RULZ_RENTALS ${JSON.stringify({
      account: f.vast.account,
      complete: f.vast.complete,
      error: f.vast.error,
      entries: req.entries.map((e) => ({
        id: e.id,
        listed: f.vast.machines.filter((m) => m.label === e.label).map(shown),
        known: e.instances.map((id) => ({ id, state: f.vast.machines.some((m) => m.id === id) ? 'alive' : f.vast.unknown.includes(id) || !f.vast.complete ? 'unknown' : 'gone' }))
      })),
      strangers: f.vast.machines.filter((m) => m.label.startsWith(req.namespace) && !labels.has(m.label)).map((m) => ({ ...shown(m), label: m.label }))
    })}\n`
  }
  const start = (spec: HostedSpec): HostedProcess => {
    const h = new FakeHosted(spec)
    const [, script, ...args] = spec.target
    const check = /rental_check\.py$/.test(script)
    const what = check ? (args[0] === '--destroy' ? 'rental-destroy' : 'rental-check') : args.includes('--dry-run') ? 'dry-run' : args[0]
    const cwd = spec.cwd ?? ''
    const files = check ? (args[0] === '--request' ? { request: readJson(args[1]) } : {}) : { job: readJson(win32.join(cwd, 'job.json')), workflow: readJson(win32.join(cwd, 'workflow.json')) }
    f.calls.push({ what, args, spec, files })
    h.named()
    const answer = async (): Promise<Answer> => {
      if (what === 'inspect') return { code: 0, stdout: inspectJson }
      if (what === 'dry-run') return f.dryOut
      if (what === 'node-packs') return f.nodePacksOut
      if (what === 'check-sources') {
        if (f.sourceOut) return f.sourceOut
        const sources = args.slice(1).filter((a) => a !== '--tokens').map((source) => ({ source, status: 'ok', detail: '', ...f.sourceAnswers[source] }))
        return { code: 0, stdout: `${JSON.stringify({ schema: 'mqo/1', kind: 'source-check', sources })}\n` }
      }
      if (what === 'rental-check') {
        if (f.vast.hold) await f.vast.hold
        if (f.vast.raw) return f.vast.raw
        // As the real script answers a request file it cannot read (a test's folder that is gone already).
        const unread = { account: null, complete: false, error: 'The request file could not be read', entries: [], strangers: [] }
        return { code: 0, stdout: files.request ? rentalAnswer(files.request as RentalRequest) : `RULZ_RENTALS ${JSON.stringify(unread)}\n` }
      }
      if (what === 'rental-destroy') {
        const id = Number(args[1])
        if (f.destroyOut) return f.destroyOut(id)
        const m = f.vast.machines.find((x) => x.id === id)
        if (!m || m.label !== args[3]) return { code: 0, stdout: 'RULZ_DESTROY {"ok": false, "error": "another label"}\n' }
        f.vast.machines = f.vast.machines.filter((x) => x.id !== id)
        return { code: 0, stdout: 'RULZ_DESTROY {"ok": true, "error": null}\n' }
      }
      throw new Error(`no answer for ${what}`)
    }
    setTimeout(() => {
      void answer().then((a) => {
        if (a.stderr) h.err(a.stderr)
        if (a.stdout) h.say(a.stdout)
        h.exit(a.code)
      })
    }, 0)
    return h as unknown as HostedProcess
  }
  const reports: QuantReportsApi = {
    list: async () => [],
    get: async () => {
      throw new Error('no')
    },
    add: async (text, o) => {
      f.added.push({ text, opts: o })
      return { id: `r-${f.added.length}`, name: 'x', origin: o.origin, source: o.source, modelName: 'x', modelSha256: SHA, reportSha256: 'c'.repeat(64), createdAt: 1, layers: 1, hasTiming: false, measureJobId: o.measureJobId } as QuantReportMeta
    },
    setSource: async () => {
      throw new Error('no')
    },
    saveMixes: async (_id, m) => m,
    remove: async () => undefined
  }
  const http: HttpFn = async (method, url, headers, body) => {
    f.http.push({ method, url, headers, body })
    return f.httpAnswer(method, url)
  }
  const sshKey = (): QuantKeysStatus['sshKey'] => (f.ssh.exists ? { exists: true, publicKey: PUB, fingerprint: FINGERPRINT } : { exists: false, publicKey: null, fingerprint: null })
  let ids = opts.on ? 500 : 0
  f.svc = new QuantService({
    start,
    startRental: (spec) => {
      const r = new FakeRental(spec, { records: records(f), job: readJson(win32.join(spec.cwd ?? '', 'job.json')) })
      f.rentals.push(r)
      if (!f.holdName) r.named()
      return r
    },
    rentalsDir: f.rentalsDir,
    hasRentalCheck: async () => true,
    keepAwake: (on) => f.awake.push(on),
    opensshDir: win32.join(tree.dir, 'OpenSSH'),
    sshKeys: {
      file: win32.join(userData, 'ssh', 'id_ed25519'),
      status: async () => sshKey(),
      create: async () => {
        f.ssh.created++
        f.ssh.exists = true
        return sshKey()
      },
      problem: async () => f.ssh.problem
    },
    runPython: async () => ({ code: 0, stdout: f.tools, stderr: '' }),
    verifyEngine: async () => undefined,
    // Never the real ComfyUI server on port 8188, nor the real nvidia-smi.
    comfyServerStats: async () => null,
    gpuUuids: async () => ({}),
    freeSpace: async () => 999999999999,
    machineLists: () => f.machineLists ?? { ignored: [], favorites: [], error: null },
    settings: () => ({ ...tree.settings }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    helpersDir: HELPERS,
    readManifest: () => JSON.stringify(manifest),
    newId: () => `q-vast-${++ids}`,
    now: () => f.clock,
    killMs: 20,
    logMs: 5,
    progressMs: 0,
    spendMs: 10,
    createWaitMs: 300,
    disposeWaitMs: 2000,
    // One quick second look; the tests of the growing pauses set their own.
    rentalRetryMs: [],
    dismissedRetryMs: [],
    tempDir: win32.join(tree.dir, 'temp'),
    reports,
    keys: opts.keys ?? {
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
    historyJob: async (id) => f.history.get(id) ?? null,
    log: () => undefined,
    ...opts.over
  })
  f.svc.on('measureJob', (j: QuantMeasureJob) => {
    f.mjobs.push(j)
    // as index.ts does: a finished run is kept in History
    if (j.status !== 'running') f.history.set(j.id, structuredClone(j))
  })
  f.svc.on('rentals', (r: QuantRentals) => f.views.push(r))
  f.svc.on('log', (e: { text: string }) => f.logs.push(e.text))
  return f
}

export const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))
export async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

export const vreq = (f: Pick<VastFake, 'workflowPath'>, over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: f.workflowPath,
  prompts: ['a red fox'],
  seeds: [1],
  device: { kind: 'gpu', index: 0 },
  target: 'vast',
  // Most tests cover the tokens-sent path; the default (off) has its own test.
  vast: { ...DEFAULT_VAST, sendTokens: true },
  confirmedCapUsd: DEFAULT_VAST.maxTotalUsd,
  confirmed: [TOKENS],
  ...over
})

export const codes = (c: { issues: Array<{ level: string; code: string }> }): string[] => c.issues.map((i) => `${i.level}:${i.code}`)
export const last = (f: VastFake): QuantMeasureJob => f.mjobs[f.mjobs.length - 1]
export const called = (f: VastFake, what: string): ShortCall[] => f.calls.filter((c) => c.what === what)
export const ended = (f: VastFake): Promise<void> => until(() => f.mjobs.length > 0 && last(f).status !== 'running', 'end')

export interface Run {
  p: FakeRental
  id: string
  label: string
  runDir: string
}
export async function startRun(f: VastFake, over: Partial<QuantMeasureRequest> = {}): Promise<Run> {
  const n = f.rentals.length
  const job = await f.svc.startMeasure(vreq(f, over))
  await until(() => f.rentals.length === n + 1, 'the engine')
  const p = f.rentals[n]
  return { p, id: job.id, label: p.atStart.job.vast.label as string, runDir: job.runDir as string }
}
/** The engine found its offer and sends the request that rents (mqo_run.py's mark on stderr). */
export function asks(p: FakeRental): void {
  p.out(OFFER)
  p.err('RULZ_RENT_ASKED\n')
}
/** The engine rented a machine: vast.ai lists it from now on. */
export async function rented(f: VastFake, r: Run, id = 555): Promise<void> {
  asks(r.p)
  f.vast.machines.push({ id, label: r.label })
  r.p.err(`RULZ_RENT_ID ${id}\n`)
  r.p.out(`Vast instance ${id} created (${r.label})\n`)
  await until(() => last(f).rental?.instanceId === id, 'created')
}
/** The engine destroyed its machine and ended. */
export function destroyed(f: VastFake, r: Run, code: number): void {
  f.vast.machines = f.vast.machines.filter((m) => m.label !== r.label)
  r.p.close(code)
}

function filesBelow(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = win32.join(dir, n)
    return statSync(p).isDirectory() ? filesBelow(p) : [p]
  })
}
/** Everything a key must never reach: every file on the disk, every argument, log line, job, record view and report. */
export function everything(f: VastFake): string {
  return [
    ...filesBelow(f.tree.dir).map((p) => `${p}\n${readFileSync(p, 'latin1')}`),
    ...f.calls.flatMap((c) => [...c.spec.target, c.spec.cwd ?? '']),
    ...f.rentals.flatMap((r) => [...r.spec.target, r.spec.cwd ?? '']),
    ...f.logs,
    ...f.mjobs.map((j) => JSON.stringify(j)),
    ...f.views.map((v) => JSON.stringify(v)),
    ...[...f.history.values()].map((j) => JSON.stringify(j)),
    ...f.added.map((a) => a.text)
  ].join('\n')
}
