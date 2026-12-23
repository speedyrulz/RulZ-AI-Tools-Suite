// A sweep on two cards without a card: the real GridService, SecondServer and both OwnServers over fake processes and one fake
// ComfyUI per server. Every image says which card made it, so a test sees at once when a page landed on the wrong one.
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { GridCard, GridJob, GridRequest, GridTwoGpus, GridTwoGpuState } from '@shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import { DEFAULT_SETTINGS, type GpuInfo, type OwnServerSettings, type RunningServer } from '@shared/types'
import type { ComfyEventHandlers, HistoryEntry, HistoryImage } from '../../src/main/comfy/client'
import type { GridClient } from '../../src/main/grid/render'
import { GridService } from '../../src/main/grid/service'
import type { MergeConnection } from '../../src/main/merge/runner'
import { OwnServer } from '../../src/main/server/ownServer'
import { SecondServer } from '../../src/main/server/secondServer'
import { FakeProcessTable, FakeServerProcess, MemServerFiles } from './fakeServer'

export const CARD1: GridCard = { index: 0, name: 'NVIDIA GeForce RTX 4060 Ti' }
export const CARD2: GridCard = { index: 1, name: 'NVIDIA GeForce RTX 5060 Ti' }
export const BASE = 'C:\\b\\comfy'
export const PORT1 = 8288
export const GIB = 1024 ** 3

/** What /object_info must hold for a merge sweep with the workflow below. */
export const objectInfo = (models: string[] = ['a.safetensors', 'b.safetensors']): Record<string, unknown> => ({
  UNETLoader: { input: { required: { unet_name: [models, {}], weight_dtype: [['default', 'fp8_e4m3fn'], {}] } } },
  ModelMergeSimple: { input: { required: { model1: ['MODEL'], model2: ['MODEL'], ratio: ['FLOAT', {}] } } },
  ModelSave: { input: { required: { model: ['MODEL'] } } },
  LoraLoaderModelOnly: { input: { required: { model: ['MODEL'], lora_name: [['l.safetensors'], {}], strength_model: ['FLOAT', {}] } } },
  CLIPLoader: { input: { required: { clip_name: [['clip.safetensors'], {}] } } },
  CLIPTextEncode: { input: { required: { text: ['STRING', {}], clip: ['CLIP'] } } },
  EmptyLatentImage: { input: { required: {} } },
  KSampler: { input: { required: {} } },
  VAELoader: { input: { required: { vae_name: [['vae.safetensors'], {}] } } },
  VAEDecode: { input: { required: {} } },
  SaveImage: { input: { required: {} } },
  PreviewImage: { input: { required: {} } }
})

export const WORKFLOW = {
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'clip.safetensors' } },
  '3': { class_type: 'CLIPTextEncode', inputs: { text: 'a cat', clip: ['2', 0] } },
  '4': { class_type: 'CLIPTextEncode', inputs: { text: '', clip: ['2', 0] } },
  '5': { class_type: 'EmptyLatentImage', inputs: { width: 64, height: 64, batch_size: 1 } },
  '6': {
    class_type: 'KSampler',
    inputs: { model: ['1', 0], positive: ['3', 0], negative: ['4', 0], latent_image: ['5', 0], seed: 1, steps: 1, cfg: 1, sampler_name: 'euler', scheduler: 'simple', denoise: 1 }
  },
  '7': { class_type: 'VAELoader', inputs: { vae_name: 'vae.safetensors' } },
  '8': { class_type: 'VAEDecode', inputs: { samples: ['6', 0], vae: ['7', 0] } },
  '9': { class_type: 'SaveImage', inputs: { images: ['8', 0], filename_prefix: 'x' } }
}

type Nodes = Record<string, { class_type: string; inputs: Record<string, unknown> }>

/** What an image shows: the merge ratio (or "A" for model A alone), the prompt and the seed. */
export function describePrompt(prompt: Record<string, unknown>): string {
  const nodes = Object.values(prompt as Nodes)
  const merge = nodes.find((n) => n.class_type === 'ModelMergeSimple')
  const text = nodes.filter((n) => n.class_type === 'CLIPTextEncode').map((n) => n.inputs.text).find((t) => t !== '')
  return `${merge ? merge.inputs.ratio : 'A'}|${text}|${nodes.find((n) => n.class_type === 'KSampler')?.inputs.seed}`
}

/** One ComfyUI: renders at once, or holds a prompt until the test lets it go. */
export class FakeComfy {
  info = objectInfo()
  /** Everything rendered or queued, as describePrompt says it. */
  readonly seen: string[] = []
  readonly deleted: string[][] = []
  readonly interrupted: Array<string | undefined> = []
  /** Prompts from this one on (counted from 1) are held: they run until released or stopped. */
  holdFrom = Infinity
  /** Every call fails, as with a server that is gone. */
  dead = false
  /** Neither the delete nor the interrupt works, and the prompt stays in the queue. */
  stopFails = false
  /** Its answers to a look at a prompt are lost, while it goes on rendering and still takes requests. */
  lost = false
  /** Prompts that end in an error. */
  failWhen: (what: string) => boolean = () => false
  private handlers: ComfyEventHandlers | null = null
  private readonly histories = new Map<string, HistoryEntry>()
  private readonly held = new Map<string, string>()

  constructor(readonly tag: string) {}

  get holding(): number {
    return this.held.size
  }

  private check(): void {
    if (this.dead) throw new Error(`${this.tag} is gone`)
  }

  private end(id: string, what: string): void {
    if (this.dead) return
    if (this.failWhen(what)) {
      this.handlers?.onError?.({ promptId: id, message: `could not render ${what}`, nodeId: null })
      return
    }
    this.histories.set(id, { promptId: id, completed: true, statusStr: 'success', images: [{ nodeId: '9', image: { filename: `${id}.png`, subfolder: '', type: 'temp' } }], error: null })
    this.names.set(`${id}.png`, what)
    this.handlers?.onSuccess?.(id)
  }
  private readonly names = new Map<string, string>()

  /** Lets the held prompts end and holds nothing any more. */
  release(): void {
    this.holdFrom = Infinity
    for (const [id, what] of [...this.held]) {
      this.held.delete(id)
      this.end(id, what)
    }
  }

  /** The server is gone: calls fail and the websocket closes. */
  die(): void {
    this.dead = true
    this.handlers?.onClose?.()
  }

  progress(value: number, max: number): void {
    for (const id of this.held.keys()) this.handlers?.onProgress?.({ promptId: id, node: '6', value, max })
  }

  readonly client: GridClient = {
    objectInfo: async () => {
      this.check()
      return structuredClone(this.info)
    },
    queuePrompt: async (prompt: Record<string, unknown>) => {
      this.check()
      const what = describePrompt(prompt)
      this.seen.push(what)
      const id = `${this.tag}-p${this.seen.length}`
      if (this.seen.length >= this.holdFrom) {
        this.held.set(id, what)
        setTimeout(() => this.handlers?.onExecuting?.({ promptId: id, node: '6' }), 0)
      } else setTimeout(() => this.end(id, what), 0)
      return { promptId: id, number: this.seen.length }
    },
    history: async (id: string) => {
      this.check()
      if (this.lost) throw new Error('no answer')
      return this.histories.get(id) ?? null
    },
    queue: async () => {
      this.check()
      return { running: [...this.held.keys()], pending: this.stopFails ? [...this.held.keys()] : [] }
    },
    deletePending: async (ids: string[]) => {
      this.check()
      if (this.stopFails) throw new Error('delete refused')
      this.deleted.push(ids)
    },
    interrupt: async (id?: string) => {
      this.check()
      if (this.stopFails) throw new Error('interrupt refused')
      this.interrupted.push(id)
      if (id && this.held.delete(id)) this.handlers?.onError?.({ promptId: id, message: 'Interrupted', nodeId: null })
    },
    viewImage: async (img: HistoryImage) => {
      this.check()
      return Buffer.from(`${this.tag}:${this.names.get(img.filename)}`)
    },
    openEvents: (_id: string, h: ComfyEventHandlers) => {
      this.handlers = h
      return { close: () => undefined }
    }
  } as unknown as GridClient
}

export interface Rig {
  root: string
  gridsDir: string
  live: { own: OwnServerSettings; mode: 'own' | 'url' }
  gpus: GpuInfo[]
  caps: Record<number, number>
  procs: FakeServerProcess[]
  table: FakeProcessTable
  files: MemServerFiles
  comfy1: FakeComfy
  comfy2: FakeComfy
  /** Which servers answer (a server that does not is still starting). */
  answers: { one: boolean; two: boolean }
  versions: { one: string | null; two: string | null }
  /** Servers the app did not start, by port. */
  others: Map<number, RunningServer>
  memory: { free: number | null; sizes: Record<string, number> }
  /** What another job of the app does on card 2. */
  held: string | null
  /** How the next processes end when they are stopped. */
  stopEnds: FakeServerProcess['stopEnds']
  first: OwnServer
  secondOwn: OwnServer
  second: SecondServer
  grids: GridService
  jobs: GridJob[]
  states: Array<GridTwoGpuState | null>
  startFirst(): Promise<void>
  /** The process of the second server (the last one started for the second base folder). */
  proc2(): FakeServerProcess | undefined
  req(over?: Partial<GridRequest>, two?: Partial<GridTwoGpus>): GridRequest
  /** The same sweep on one card. */
  oneCard(over?: Partial<GridRequest>): GridRequest
  ended(id: string): Promise<GridJob>
  cleanUp(): Promise<void>
}

export const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'out' }

export async function until(cond: () => boolean | Promise<boolean>, what = 'the condition'): Promise<void> {
  const end = Date.now() + 15_000
  while (Date.now() < end) {
    if (await cond()) return
    await new Promise((r) => setTimeout(r, 2))
  }
  throw new Error(`Timed out waiting for ${what}.`)
}

const portOf = (url: string): number => Number(new URL(url).port)

export async function makeRig(): Promise<Rig> {
  const root = await mkdtemp(join(tmpdir(), 'two-gpu-'))
  const gridsDir = join(root, 'grids')
  const templatePath = join(root, 'workflow.json')
  await writeFile(templatePath, JSON.stringify(WORKFLOW))
  let pid = 100
  let grid = 0
  const gpu = (c: GridCard): GpuInfo => ({ index: c.index, name: c.name, memoryTotalMiB: 16380, memoryUsedMiB: 500 }) as GpuInfo

  const r = {
    root,
    gridsDir,
    live: { own: { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI', baseDir: BASE, stopTimeoutSec: 1, portStart: PORT1, device: { kind: 'gpu', ...CARD1 } } as OwnServerSettings, mode: 'own' },
    gpus: [gpu(CARD1), gpu(CARD2)],
    caps: {},
    procs: [],
    table: new FakeProcessTable(),
    files: new MemServerFiles(),
    comfy1: new FakeComfy('card1'),
    comfy2: new FakeComfy('card2'),
    answers: { one: true, two: true },
    versions: { one: '0.49.0', two: '0.49.0' },
    others: new Map(),
    memory: { free: 64 * GIB, sizes: {} },
    held: null,
    stopEnds: 'ctrl-c',
    jobs: [],
    states: []
  } as unknown as Rig

  const isSecond = (p: FakeServerProcess): boolean => p.launch.baseDir.endsWith('-2')
  const procAt = (port: number): FakeServerProcess | undefined => r.procs.find((p) => !p.exited && p.launch.args.includes(String(port)))
  const server = (settings: () => OwnServerSettings, inputDirectory?: () => string | null): OwnServer =>
    new OwnServer({
      settings,
      ...(inputDirectory ? { inputDirectory } : {}),
      probe: async (url) => {
        const p = procAt(portOf(url))
        if (!p || !(isSecond(p) ? r.answers.two : r.answers.one)) return null
        const index = p.launch.args[p.launch.args.indexOf('--cuda-device') + 1]
        const card = r.gpus.find((g) => String(g.index) === index)
        return { argv: p.launch.args, devices: [`cuda:0 ${card?.name} : cudaMallocAsync`] }
      },
      startProcess: (launch) => {
        const p = new FakeServerProcess(launch)
        p.stopEnds = r.stopEnds
        r.procs.push(p)
        const id = ++pid
        r.table.add(id, `2026-12-22T10:00:00.${String(id).padStart(7, '0')}Z`, [`"${launch.python}"`, ...launch.args.map((a) => `"${a}"`)].join(' '))
        p.on('exit', () => r.table.remove(id))
        setTimeout(() => p.announce(id), 0)
        return p
      },
      queryProcess: r.table.query,
      sendCtrlC: async () => 0,
      killTree: async () => true,
      files: r.files,
      pollMs: 2,
      readyTimeoutMs: 20_000
    })

  r.first = server(() => r.live.own)
  r.second = new SecondServer({
    first: r.first,
    make: (settings, input) => (r.secondOwn = server(settings, input)),
    listGpus: async () => r.gpus,
    computeCaps: async () => r.caps,
    probe: async (url) => {
      const port = portOf(url)
      const other = r.others.get(port)
      if (other) return other
      const p = procAt(port)
      if (!p) return null
      return { url, port, version: isSecond(p) ? r.versions.two : r.versions.one, devices: [], cudaDevice: null, gpuIndexes: [], own: false }
    },
    gpuHeldByApp: (index) => (index === CARD2.index ? r.held : null),
    retryMs: 5,
    isFile: async () => true,
    scanPorts: async (start, reserved) => {
      let port = start
      while (reserved.includes(port)) port++
      return { port, listening: new Set([...r.others.keys()]) }
    },
    freeMemory: () => r.memory.free,
    fileSize: async (path) => r.memory.sizes[path.split(/[\\/]/).pop() as string] ?? null,
    modelsDir: async () => 'C:\\models'
  })
  const conn = async (): Promise<MergeConnection> => {
    const st = r.first.state()
    if (r.live.mode === 'url') return { url: 'http://192.168.1.5:8188', reachable: true, own: false, sharedQueueAccepted: true, version: '0.49.0' } as MergeConnection
    const up = st.status === 'running'
    return { url: up ? st.url : null, reachable: up, own: true, sharedQueueAccepted: true, version: up ? r.versions.one : null } as MergeConnection
  }
  r.grids = new GridService({
    client: (url) => (portOf(url) === r.first.state().port ? r.comfy1.client : r.comfy2.client),
    getConnection: conn,
    appVersion: '9.9.9',
    gridsDir,
    pickFile: async () => null,
    pickSavePath: async () => null,
    trashItem: async () => undefined,
    openPath: async () => undefined,
    newId: () => `g${++grid}`,
    pollMs: 5,
    historyRetryMs: 1,
    progressIntervalMs: 0,
    second: r.second
  })
  r.grids.on('job', (j: GridJob) => r.jobs.push(j))
  r.grids.on('twoGpuState', (s: GridTwoGpuState | null) => r.states.push(s))

  r.startFirst = async () => {
    const st = await r.first.start(PORT1)
    if (st.status !== 'running') throw new Error(`The first server did not start: ${st.error}`)
  }
  r.proc2 = () => r.procs.filter(isSecond).pop()
  r.oneCard = (over = {}) => ({
    recipe,
    axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] },
    prompts: ['one', 'two', 'three', 'four'],
    seed: 5,
    templatePath,
    ...over
  })
  r.req = (over = {}, two = {}) => ({ ...r.oneCard(over), twoGpus: { first: CARD1, second: CARD2, confirmed: [], references: false, ...two } })
  r.ended = async (id) => {
    let job: GridJob | null = null
    await until(async () => {
      job = (await r.grids.list()).find((j) => j.id === id) ?? null
      return job !== null && job.status !== 'running'
    }, `sweep ${id} to end`)
    return job as unknown as GridJob
  }
  r.cleanUp = async () => {
    r.grids.close()
    r.stopEnds = 'ctrl-c'
    for (const p of r.procs) p.stopEnds = 'ctrl-c'
    await Promise.all([r.first.dispose(), r.second.dispose()])
    await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 20 })
  }
  return r
}
