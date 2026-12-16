// A vast.ai account, a rented computer, Hugging Face and a clock, all played in memory, for the tests of the rental
// manager. The scripts are the real ones: the played rental reads what it needs out of their text and answers in the
// real format. Nothing here opens a connection.
import { mkdtempSync, promises as fs, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { MachineLists, RentalChoice, RentalOffer, RentalState, RentRequest } from '../src/shared/rental'
import { DEFAULT_RENTAL_OFFER_FILTER } from '../src/shared/rental'
import type { Recipe } from '../src/shared/types'
import type { RentalJobs } from '../src/main/rental/contract'
import type { HfFetch } from '../src/main/rental/hfLinks'
import type { LoraUpload } from '../src/main/rental/loras'
import { loadManifest, type Manifest, type ManifestFile } from '../src/main/rental/manifest'
import { RentalManager, TICK_MS, type RentalSsh, type TunnelLike } from '../src/main/rental/manager'
import { SecretStore } from '../src/main/rental/secrets'
import { fileId } from '../src/main/rental/setupScript'
import { SshError, type RentalDirectory, type RunResult, type SshProcess, type SshRoute, type TunnelProc, type TunnelState } from '../src/main/rental/ssh'
import { VastApiError, type VastApiClient, type VastInstanceDetail } from '../src/main/rental/vastApi'

export const VAST_KEY = 'vast-key-0123456789-SECRET'
export const HF_TOKEN = 'hf_token-0123456789-SECRET'
export const PUBLIC_KEY = 'ssh-ed25519 AAAAC3Nza me@pc'
export const HOUR = 3_600_000
export const MINUTE = 60_000
export const SECOND = 1000
const GB = 1e9

const file = (folder: string, name: string, size: number, gated = false): ManifestFile => ({
  folder,
  name,
  repo: 'someone/models',
  path: name,
  revision: 'a'.repeat(40),
  size,
  sha256: 'b'.repeat(64),
  gated
})

export const FILES = {
  model: file('diffusion_models', 'a/model.safetensors', 20 * GB),
  gated: file('diffusion_models', 'gated.safetensors', 8 * GB, true),
  vae: file('vae', 'vae.safetensors', 1 * GB),
  upscaler: file('upscale_models', 'up.safetensors', 1 * GB),
  listedLora: file('loras', 'video/listed.safetensors', 2 * GB)
}

export const manifest: Manifest = {
  schema: 1,
  pins: loadManifest(join(__dirname, '..', 'rentals')).pins,
  files: Object.values(FILES)
}
export const CONSTRAINTS = 'numpy==2.3.1\n'

const slot = (name: string, folder: string): Recipe['modelSlots'][number] => ({ slot: name, label: name, target: { node: '1', input: name }, folder: folder as Recipe['modelSlots'][number]['folder'] })
const recipe = (id: string, label: string, variants: { id: string; models: Record<string, string> }[]): Recipe =>
  ({
    id,
    label,
    modelSlots: [slot('diffusion', 'diffusion_models'), slot('vae', 'vae')],
    variants: variants.map((v) => ({ ...v, label: v.id.toUpperCase(), defaults: {}, ramGiB: 1, vramMiB: 1 }))
  }) as unknown as Recipe

export const recipes: Recipe[] = [
  recipe('plain', 'Plain', [{ id: 'one', models: { diffusion: FILES.model.name, vae: FILES.vae.name } }]),
  recipe('mixed', 'Mixed', [
    { id: 'gated', models: { diffusion: FILES.gated.name, vae: FILES.vae.name } },
    { id: 'own', models: { diffusion: 'my-own.safetensors', vae: FILES.vae.name } }
  ])
]
export const PLAIN: RentalChoice = { recipeId: 'plain', variantId: 'one' }
export const GATED: RentalChoice = { recipeId: 'mixed', variantId: 'gated' }

export const offer = (over: Partial<RentalOffer> = {}): RentalOffer => ({
  id: 77,
  machineId: 157507,
  hostId: 12,
  gpuName: 'RTX 5070 Ti',
  gpuRamMiB: 16303,
  cpuCores: 11,
  ramMB: 128000,
  hostRamMB: 256000,
  dollarsPerHour: 0.3,
  storageDollarsPerHour: 0.02,
  dlperf: 100,
  reliability: 0.99,
  inetDownMbps: 5000,
  inetUpMbps: 1000,
  downloadPerGb: 0.002,
  uploadPerGb: 0.002,
  cudaVersion: 13.2,
  geolocation: 'Sweden, SE',
  maxDays: 30,
  ...over
})

export const ROUTE: SshRoute = { route: 'direct', host: '203.0.113.7', port: 40022 }

/** The account. `down` makes every call fail the way a lost connection does. */
export class FakeVast implements VastApiClient {
  offer: RentalOffer | null = offer()
  instances = new Map<number, VastInstanceDetail>()
  calls: string[] = []
  onstart: string[] = []
  down = false
  /** ok; refused: a definite no; lost: rented, but the answer is lost; nothing: not rented and no answer. */
  rentMode: 'ok' | 'refused' | 'taken' | 'lost' | 'nothing' = 'ok'
  /** The contract's price, when it is not the offer's. */
  contractPrice: number | null = null
  keys = [`${PUBLIC_KEY} other comment`]
  /** Status of a new instance, and whether a stop, start or destroy does anything. */
  boots = true
  obeys = true
  nextId = 9001

  private call(name: string): void {
    this.calls.push(name)
    if (this.down) throw new VastApiError('Could not reach vast.ai.', 'network', false)
  }
  count(name: string): number {
    return this.calls.filter((c) => c === name).length
  }
  only(): VastInstanceDetail {
    const [i] = [...this.instances.values()]
    if (!i) throw new Error('no instance')
    return i
  }
  add(label: string, over: Partial<VastInstanceDetail> = {}): VastInstanceDetail {
    const id = this.nextId++
    const i: VastInstanceDetail = {
      id,
      machineId: 157507,
      hostId: 12,
      label,
      status: this.boots ? 'running' : 'loading',
      statusMessage: '',
      gpuName: 'RTX 5070 Ti',
      numGpus: 1,
      gpuRamMiB: 16303,
      dollarsPerHour: this.contractPrice ?? this.offer?.dollarsPerHour ?? 0.3,
      storageDollarsPerHour: 0.02,
      downloadPerGb: 0.002,
      uploadPerGb: 0.002,
      diskGb: 60,
      startedAt: null,
      image: 'x',
      intended: 'running',
      routes: [ROUTE],
      ...over
    }
    this.instances.set(id, i)
    return i
  }
  async searchOffers(): ReturnType<VastApiClient['searchOffers']> {
    this.call('search')
    return { offers: this.offer ? [this.offer] : [], hidden: [], ignoreError: null }
  }
  async findOffer(): Promise<RentalOffer | null> {
    this.call('find')
    return this.offer
  }
  /** Runs while the rent request is under way. */
  onRent: () => void | Promise<void> = () => undefined
  async rent(r: { offerId: number; image: string; diskGb: number; label: string; onstart: string }): Promise<{ contractId: number }> {
    this.call('rent')
    this.onstart.push(r.onstart)
    await this.onRent()
    if (this.rentMode === 'refused') throw new VastApiError(`vast.ai refused the rent: no credit (${VAST_KEY}).`, 'client', true)
    if (this.rentMode === 'taken') throw new VastApiError('vast.ai said no: error 404/3603: no_such_ask', 'client', true, 404)
    if (this.rentMode === 'nothing') throw new VastApiError('vast.ai did not answer in time.', 'network', false)
    const i = this.add(r.label)
    if (this.rentMode === 'lost') throw new VastApiError('vast.ai did not answer in time.', 'network', false)
    return { contractId: i.id }
  }
  async showInstance(id: number): Promise<VastInstanceDetail | null> {
    this.call('show')
    const i = this.instances.get(id)
    return i ? structuredClone(i) : null
  }
  async listInstances(): Promise<VastInstanceDetail[]> {
    this.call('list')
    return structuredClone([...this.instances.values()])
  }
  async startInstance(id: number): Promise<void> {
    this.call('start')
    const i = this.instances.get(id)
    if (i && this.obeys) i.status = 'running'
  }
  async stopInstance(id: number): Promise<void> {
    this.call('stop')
    const i = this.instances.get(id)
    if (i && this.obeys) i.status = 'exited'
  }
  async destroyInstance(id: number): Promise<void> {
    this.call('destroy')
    if (this.obeys) this.instances.delete(id)
  }
  async sshKeys(): Promise<string[]> {
    this.call('keys')
    return this.keys
  }
  async addSshKey(k: string): Promise<void> {
    this.call('addKey')
    this.keys.push(k)
  }
  async currentUser(): Promise<{ credit: number | null }> {
    this.call('user')
    return { credit: 12.5 }
  }
}

/** The rented computer: what its disk and its watchdog hold. */
export class FakeRental {
  scripts: string[] = []
  kept: string[] = []
  /** Its clock is this many seconds ahead. */
  clockAhead = 0
  cap: number | null = null
  /** armed; cannot: the limits are saved, but it cannot reach vast.ai; deaf: nothing is saved. */
  arm: 'armed' | 'cannot' | 'deaf' = 'armed'
  watchdog = true
  install: 'none' | 'running' | 'done' | 'failed' = 'none'
  /** How an install that is started ends up. */
  installs: 'done' | 'running' | 'failed' = 'done'
  /** done / failed: reason. Absent = not there. */
  files = new Map<string, { state: 'running' | 'done' | 'failed'; bytes: number; reason?: string }>()
  downloading = false
  /** What a started download does with a file. */
  downloads: (id: string) => 'done' | 'running' | string = () => 'done'
  /** The links it was given, by file id. */
  links: Map<string, string>[] = []
  comfy: 'none' | 'up' = 'none'
  comfyAnswers = true
  diskFree = 100 * GB
  /** Set: every ssh connection ends like this. */
  sshError: SshError | null = null

  constructor(private readonly now: () => number) {}

  installStarts(): number {
    return this.scripts.filter((s) => s.includes('rz_begin install')).length
  }

  run(script: string): string {
    if (this.sshError) throw this.sshError
    this.scripts.push(script)
    const clock = Math.round(this.now() / 1000 + this.clockAhead)
    const rz = (o: Record<string, string | number>): string =>
      Object.entries(o)
        .map(([k, v]) => `@rz ${k}=${v}\n`)
        .join('')
    if (script.includes('emit ARMED')) {
      const m = /printf 'idle=%s\\ncap=%s\\n' (\d+) (\d+)/.exec(script)
      if (!m) throw new Error('no limits in the script')
      if (this.arm !== 'deaf') this.cap = Number(m[2])
      const base = { NOW: clock, CAP: this.cap ?? '', IDLE: m[1] }
      return this.arm === 'armed' ? rz({ ...base, ARMED: 1 }) : rz({ ...base, ERR: 'The rental could not reach vast.ai (http 500), so it cannot stop itself now.', ARMED: 0 })
    }
    if (script.includes('emit WATCHDOG_RUNNING')) {
      return rz({ ROOT: '/workspace/rulz-studio', NOW: clock, DISK_FREE: this.diskFree, WATCHDOG_RUNNING: this.watchdog ? 1 : 0, CAP: this.cap ?? '', IDLE: 30 })
    }
    if (script.includes('RZ_STEPS')) return this.status(script)
    if (script.includes('rz_begin install')) {
      if (this.install === 'running') return 'RZ_RESULT already-running\n'
      this.install = this.installs
      return 'RZ_RESULT started\n'
    }
    if (script.includes('rz_begin download')) {
      if (this.downloading) return 'RZ_RESULT already-running\n'
      const links = new Map([...script.matchAll(/secret\/([0-9a-f]{16})\.curl" <<'[^']+'\nurl = "([^"]+)"/g)].map((m) => [m[1], m[2]] as const))
      this.links.push(links)
      for (const id of links.keys()) {
        const how = this.downloads(id)
        this.files.set(id, how === 'done' ? { state: 'done', bytes: 0 } : how === 'running' ? { state: 'running', bytes: 0 } : { state: 'failed', bytes: 0, reason: how })
      }
      this.downloading = [...this.files.values()].some((f) => f.state === 'running')
      return 'RZ_RESULT started\n'
    }
    if (script.includes('rz_begin comfy')) {
      if (this.comfy === 'up') return 'RZ_RESULT already-running\n'
      this.comfy = 'up'
      return 'RZ_RESULT up 20\n'
    }
    throw new Error('a script the played rental does not know')
  }

  private status(script: string): string {
    const part = (tag: string): string[][] =>
      (new RegExp(`done <<'${tag}'\\n([\\s\\S]*?)\\n${tag}`).exec(script)?.[1] ?? '')
        .split('\n')
        .filter(Boolean)
        .map((l) => l.split('\t'))
    const out: string[] = []
    part('RZ_STEPS').forEach(([name], i) => {
      const state = this.install === 'done' ? 'done' : this.install === 'failed' && i === 0 ? 'failed' : this.install === 'running' && i === 0 ? 'running' : 'waiting'
      out.push(`step\t${name}\t${state}\t${state === 'failed' ? 'Could not create the Python environment on the rental.' : ''}`)
    })
    for (const [id, folder, name, size] of part('RZ_FILES')) {
      const f = this.files.get(id)
      out.push(`file\t${folder}\t${name}\t${f?.state ?? 'waiting'}\t${f?.state === 'done' ? size : (f?.bytes ?? 0)}\t${size}\t${f?.reason ?? ''}`)
    }
    out.push(`worker\tinstall\t${this.install === 'running' ? 1 : 0}`, `worker\tdownload\t${this.downloading ? 1 : 0}`, `worker\tcomfy\t${this.comfy === 'up' ? 1 : 0}`, `disk\t${this.diskFree}`, 'end')
    return out.map((l) => `RZS\t${l}\n`).join('')
  }

  /** Ends the download that runs. */
  finish(f: ManifestFile, failure?: string): void {
    this.files.set(fileId(f.folder, f.name), failure ? { state: 'failed', bytes: f.size / 2, reason: failure } : { state: 'done', bytes: f.size })
    this.downloading = [...this.files.values()].some((x) => x.state === 'running')
  }
}

export class FakeTunnel implements TunnelLike {
  private state: TunnelState = { up: false, localPort: null, error: null }
  private fns = new Set<(s: TunnelState) => void>()
  stopped = false
  constructor(readonly port: number) {}
  private set(s: TunnelState): void {
    this.state = s
    for (const fn of this.fns) fn(s)
  }
  start(): void {
    this.set({ up: true, localPort: this.port, error: null })
  }
  stop(): void {
    this.stopped = true
    this.set({ up: false, localPort: null, error: null })
  }
  cut(): void {
    this.set({ up: false, localPort: null, error: 'The rental does not answer yet.' })
  }
  back(port: number): void {
    this.set({ up: true, localPort: port, error: null })
  }
  current(): TunnelState {
    return { ...this.state }
  }
  onState(fn: (s: TunnelState) => void): () => void {
    this.fns.add(fn)
    return () => void this.fns.delete(fn)
  }
}

export const REQUEST: RentRequest = {
  offerId: 77,
  shownDollarsPerHour: 0.3,
  filter: DEFAULT_RENTAL_OFFER_FILTER,
  choices: [PLAIN],
  limits: { hours: 4, dollars: 5 }
}

/**
 * rental.json is written and renamed for real, but not flushed to the disk: that guards against a power cut, which no
 * test plays, and takes up to 0.2 s on Windows, hundreds of times over the hours played here.
 */
async function withoutFlush(dir: string): Promise<void> {
  const h = await fs.open(join(dir, 'x'), 'w')
  const proto = Object.getPrototypeOf(h) as { sync: () => Promise<void> }
  proto.sync = async () => undefined
  await h.close()
  await fs.rm(join(dir, 'x'))
}

export class World {
  readonly dir = mkdtempSync(join(tmpdir(), 'rulz-rental-'))
  t = Date.UTC(2026, 11, 16, 12)
  readonly vast = new FakeVast()
  readonly pc = new FakeRental(() => this.t)
  jobs: RentalJobs = { open: 0, done: 0, missing: 0 }
  tunnels: FakeTunnel[] = []
  port = 50001
  /** Every request to Hugging Face. */
  hf: { url: string; auth: string | undefined }[] = []
  hfAnswer: (n: number) => { status: number; location: string | null } = (n) => ({ status: 302, location: `https://cas-bridge.xethub.hf.co/file?X-Sig=signed${n}` })
  localLora: (file: string) => Promise<string | null> = async () => null
  uploads: LoraUpload[] = []
  /** Set while a test holds an upload back: it is not waited for. */
  slowUploads = false
  upload: (u: LoraUpload) => Promise<{ size: number; sha256: string }> = async () => ({ size: 5, sha256: 'c'.repeat(64) })
  forgotten: number[] = []
  machineCalls: string[] = []
  seen: RentalState[] = []
  secretFile: string | null = null
  env: Record<string, string | undefined> = { VAST_API_KEY: VAST_KEY, HF_TOKEN }
  svc!: RentalManager
  private ticks: (() => void) | null = null
  private labels = 0

  constructor() {
    this.make()
  }

  get file(): string {
    return join(this.dir, 'rental.json')
  }
  onDisk(): { version: number; rental: Record<string, unknown> | null } {
    return JSON.parse(readFileSync(this.file, 'utf8'))
  }

  private make(): void {
    const lists: MachineLists = { ignored: [], favorites: [], error: null }
    const mark = (what: string) => async (): Promise<MachineLists> => {
      this.machineCalls.push(what)
      return lists
    }
    const hfFetch: HfFetch = async (url, init) => {
      this.hf.push({ url, auth: init.headers.Authorization })
      const a = this.hfAnswer(this.hf.length)
      return { status: a.status, headers: { get: (n) => (n.toLowerCase() === 'location' ? a.location : null) } }
    }
    const secrets = new SecretStore({
      available: () => true,
      encrypt: (p) => Buffer.from(`x${p}`),
      decrypt: (d) => d.toString().slice(1),
      readFile: async (p) => (p === 'secrets' ? this.secretFile : null),
      writeFile: async (_p, d) => void (this.secretFile = JSON.stringify(d)),
      env: this.env,
      homedir: 'home',
      join: (...p) => p.join('/'),
      filePath: 'secrets'
    })
    this.svc = new RentalManager({
      userDataDir: this.dir,
      api: this.vast,
      secrets,
      sshKey: () => ({ available: true, publicKeyPath: 'id.pub', publicKey: PUBLIC_KEY }),
      ssh: (d) => this.ssh(d),
      tunnel: (_ssh, _id, port) => {
        const t = new FakeTunnel(port ?? this.port)
        this.tunnels.push(t)
        return t
      },
      upload: (u) => {
        this.uploads.push(u)
        return this.upload(u)
      },
      hfFetch,
      comfyProbe: async () => this.pc.comfy === 'up' && this.pc.comfyAnswers,
      machines: { read: mark('read'), ignore: mark('ignore'), unignore: mark('unignore'), favorite: mark('favorite'), unfavorite: mark('unfavorite') },
      recipes: () => recipes,
      manifest,
      constraints: CONSTRAINTS,
      now: () => this.t,
      timers: {
        every: (_ms, fn) => {
          this.ticks = fn
          return () => void (this.ticks = null)
        },
        after: (ms, fn) => {
          const h = setTimeout(fn, ms)
          return () => clearTimeout(h)
        }
      },
      newLabel: () => `rulz-studio-${(++this.labels).toString(16).padStart(8, '0')}`
    })
    this.svc.onState((s) => this.seen.push(s))
  }

  private ssh(d: RentalDirectory): RentalSsh {
    const check = (id: number): void => {
      const info = d.info(id)
      if (!info?.running || !info.routes.length) throw new SshError('not-running', 'The rental is not running. Start it first.')
    }
    return {
      run: async (id, script, opts): Promise<RunResult> => {
        check(id)
        if (opts?.signal?.aborted) throw new SshError('aborted', 'Cancelled.')
        return { code: 0, stdout: `Welcome to vast.ai!\n${this.pc.run(script)}`, stderr: '' }
      },
      open: (id): SshProcess => {
        check(id)
        if (this.pc.sshError) throw this.pc.sshError
        let end: (r: RunResult) => void = () => undefined
        const done = new Promise<RunResult>((r) => (end = r))
        const close = (): void => end({ code: 0, stdout: '', stderr: '' })
        return { write: (t) => void this.pc.kept.push(t), end: close, kill: close, done }
      },
      forgetHostKey: (id) => {
        this.forgotten.push(id)
        this.pc.sshError = null
      },
      tunnel: (): TunnelProc => {
        throw new Error('the tunnel is played')
      },
      routeFailed: () => undefined,
      routeWorked: () => undefined
    }
  }

  async begin(): Promise<void> {
    await withoutFlush(this.dir)
    await this.svc.begin({ jobs: () => this.jobs, localLora: (f) => this.localLora(f) })
    await this.settle()
  }

  /** Until everything that was started has ended; uploads may go on. */
  async settle(): Promise<void> {
    const but = this.slowUploads ? ['lora'] : []
    await this.svc.idle(but)
    await new Promise((r) => setImmediate(r))
    await this.svc.idle(but)
  }

  tick(ms: number): void {
    this.t += ms
    this.ticks?.()
  }

  /** Lets time pass. Over a long stretch the ticks come further apart, so that an hour does not take long to play. */
  async run(ms: number): Promise<void> {
    const step = ms > 5 * MINUTE ? 3 * TICK_MS : TICK_MS
    for (let left = ms; left > 0; left -= step) {
      this.tick(step)
      await this.settle()
    }
  }

  /** Studio ends without a word (a crash) and starts again `ms` later on the same folder. */
  async restart(ms = 0): Promise<void> {
    await this.settle()
    this.ticks = null
    this.t += ms
    this.make()
    await this.begin()
  }

  /** Begin, search, rent. */
  async rented(over: Partial<RentRequest> = {}): Promise<RentalState> {
    await this.begin()
    await this.svc.searchOffers(REQUEST.filter, REQUEST.choices)
    const s = await this.svc.rent({ ...REQUEST, ...over })
    await this.settle()
    return s
  }

  async ready(over: Partial<RentRequest> = {}): Promise<void> {
    await this.rented(over)
    await this.run(MINUTE)
    const r = (await this.svc.state()).rental
    if (r?.phase !== 'ready' || !r.connected) throw new Error(`not ready: ${JSON.stringify(r)}\n${(await this.svc.log()).join('\n')}`)
  }

  async rental(): Promise<NonNullable<RentalState['rental']>> {
    const r = (await this.svc.state()).rental
    if (!r) throw new Error('there is no rental')
    return r
  }
  get id(): string {
    return `rental:${this.vast.only().label}`
  }

  async close(): Promise<void> {
    await this.svc.dispose()
    rmSync(this.dir, { recursive: true, force: true })
  }
}
