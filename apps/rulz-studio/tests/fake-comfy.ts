// A fake ComfyUI server for tests (HTTP + WebSocket), shared by the client, scheduler and end-to-end tests.
//
//   const fake = await startFakeComfy({ objectInfo, models: { loras: ['example_lora.safetensors'] } })
//   fake.url                       'http://127.0.0.1:<port>'
//   fake.state                     everything it holds (history, queue, files, calls it received)
//   fake.setRam(gib) / setVram(mib)  what /system_stats reports from now on
//   fake.addOtherJob()             a job of "another program": it runs and holds the queue, its events go to nobody
//   fake.restart()                 as a real restart: forgets history and the queue, drops every socket, keeps files
//   fake.stop()                    closes everything
//
// What it does, like ComfyUI 0.48: POST /prompt validates class types against the object info (400 with node_errors),
// runs one prompt at a time, and sends to the SUBMITTING client's socket only: execution_start, executing per node,
// progress per sampler step with a binary preview frame (only when extra_data.preview_method was sent and is not
// 'none'), executed, executing(null) and execution_success. The result is written under the SaveImage node's
// filename_prefix (`RulZ Studio/abc` -> subfolder `RulZ Studio`, file `abc_00001_.png`). It also broadcasts a
// `crystools.monitor` message now and then, which clients must ignore.
// A prompt that extends a clip (a LoadVideo and a ConcatenateVideo) writes the joined clip: the frames of the uploaded
// file plus the render length minus the 39 that are cut, read at 24.003 fps like a clip joined on a real server, and
// its history lists the LoadVideo's own input file as an output of that node with type 'input', as ComfyUI does.
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { WebSocketServer, type WebSocket } from 'ws'
import { EXTEND_OVERLAP } from '@shared/video'
import { readMp4Facts } from '../src/main/workflows/mp4'
import { makeFactsMp4 } from './helpers/mp4'

/** A 1x1 PNG. */
export const TINY_PNG = Uint8Array.from(
  Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64')
)
/** The first bytes of a JPEG (enough for a client that only sniffs the type). */
export const TINY_JPEG = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0xff, 0xd9])

const SAMPLER = /Sampler/
const VIDEO_BYTES = Uint8Array.from([0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x6d, 0x70, 0x34, 0x32])

export interface FakeComfyOptions {
  /** The /object_info answer; POST /prompt checks class types against its keys. Default: a few common nodes. */
  objectInfo?: Record<string, unknown>
  comfyVersion?: string
  gpuName?: string // raw device string, default 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync'
  ramTotalGiB?: number
  ramFreeGiB?: number
  vramTotalMiB?: number
  vramFreeMiB?: number
  /** folder -> file names for GET /models/<folder>. */
  models?: Record<string, string[]>
  /** 'folder/file' -> training notes for GET /view_metadata/<folder>?filename=<file>; a file not listed gives 404. */
  metadata?: Record<string, Record<string, string>>
  /** Delay between steps, ms (default 3). */
  stepDelayMs?: number
  /** Steps per sampler node when the node has no numeric `steps` input (default 3). */
  steps?: number
  /** Preview frames: type 1, type 4 (with metadata), or none (default 'type1'). */
  previewFrames?: 'type1' | 'type4' | 'none'
  /** Interval of the crystools.monitor broadcast, ms (default 40; 0 = off). */
  monitorEveryMs?: number
  /** The user's saved workflows: path in the workflows folder -> the file's JSON (a string is served as it is). Read at
   *  each request, so a test can change one while the server runs. Without it the folder does not exist (404). */
  workflows?: Record<string, unknown>
  /** What a save node writes as a video (default: the first bytes of an .mp4). */
  videoBytes?: Uint8Array
}

export interface FakeJob {
  number: number
  promptId: string
  clientId: string | null
  prompt: Record<string, { class_type: string; inputs: Record<string, unknown> }>
  extraData: Record<string, unknown>
}

export interface FakeState {
  history: Record<string, unknown>
  running: FakeJob | null
  pending: FakeJob[]
  /** '<type>/<subfolder>/<filename>' -> bytes, served by /view. */
  files: Map<string, Uint8Array>
  /** Everything the server received, for assertions. */
  received: {
    prompts: { promptId: string; clientId: string | null; extraData: Record<string, unknown>; prompt: FakeJob['prompt'] }[]
    deletes: string[][]
    interrupts: ({ prompt_id?: string } | null)[]
    uploads: { name: string; subfolder: string; bytes: number }[]
    requests: string[] // 'GET /queue' ...
  }
  /** Prompt ids that were interrupted while running. */
  interrupted: string[]
  /** Open sockets by client id. */
  sockets: Map<string, Set<WebSocket>>
  ramFreeGiB: number
  vramFreeMiB: number
}

export interface FakeComfy {
  url: string
  port: number
  state: FakeState
  setRam(freeGiB: number): void
  setVram(freeMiB: number): void
  /** A job from another client: runs when its turn comes, nothing is sent to anybody. Returns its prompt id. */
  addOtherJob(opts?: { clientId?: string; prefix?: string }): string
  /** Resolves when nothing runs or waits. */
  idle(): Promise<void>
  restart(): void
  stop(): Promise<void>
}

const DEFAULT_OBJECT_INFO: Record<string, unknown> = {
  CheckpointLoaderSimple: { input: { required: { ckpt_name: [['example_model.safetensors']] } } },
  CLIPTextEncode: { input: { required: { text: ['STRING', {}], clip: ['CLIP'] } } },
  EmptyLatentImage: { input: { required: { width: ['INT', {}], height: ['INT', {}], batch_size: ['INT', {}] } } },
  KSampler: { input: { required: { seed: ['INT', {}], steps: ['INT', {}] } } },
  VAEDecode: { input: { required: {} } },
  SaveImage: { input: { required: { images: ['IMAGE'], filename_prefix: ['STRING', {}] } } },
  SaveVideo: { input: { required: { filename_prefix: ['STRING', {}] } } }
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    req.on('data', (c: Buffer) => chunks.push(c))
    req.on('end', () => resolve(Buffer.concat(chunks)))
    req.on('error', reject)
  })
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms))
}

function json(res: ServerResponse, status: number, body: unknown): void {
  const text = JSON.stringify(body)
  res.writeHead(status, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(text) })
  res.end(text)
}

export async function startFakeComfy(opts: FakeComfyOptions = {}): Promise<FakeComfy> {
  const objectInfo = opts.objectInfo ?? DEFAULT_OBJECT_INFO
  const stepDelay = opts.stepDelayMs ?? 3
  const stepsDefault = opts.steps ?? 3
  const previewMode = opts.previewFrames ?? 'type1'
  const ramTotalGiB = opts.ramTotalGiB ?? 78.5
  const vramTotalMiB = opts.vramTotalMiB ?? 16283
  const state: FakeState = {
    history: {},
    running: null,
    pending: [],
    files: new Map(),
    received: { prompts: [], deletes: [], interrupts: [], uploads: [], requests: [] },
    interrupted: [],
    sockets: new Map(),
    ramFreeGiB: opts.ramFreeGiB ?? 70,
    vramFreeMiB: opts.vramFreeMiB ?? 14945
  }
  let counter = 0
  let epoch = 0 // bumped by restart(): a running prompt of an older epoch stops quietly
  let draining = false
  let abortRunning = false
  const idleWaiters: (() => void)[] = []

  // ---- sockets -----------------------------------------------------------------------------
  function toClient(clientId: string | null, data: string | Uint8Array, binary = false): void {
    if (!clientId) return
    for (const ws of state.sockets.get(clientId) ?? []) if (ws.readyState === ws.OPEN) ws.send(data, { binary })
  }
  function event(clientId: string | null, type: string, data: Record<string, unknown>): void {
    toClient(clientId, JSON.stringify({ type, data }))
  }
  function broadcast(type: string, data: unknown): void {
    const text = JSON.stringify({ type, data })
    for (const set of state.sockets.values()) for (const ws of set) if (ws.readyState === ws.OPEN) ws.send(text)
  }

  function previewFrame(job: FakeJob, nodeId: string): Uint8Array {
    if (previewMode === 'type4') {
      const meta = Buffer.from(JSON.stringify({ prompt_id: job.promptId, node_id: nodeId, image_type: 'image/png' }))
      const head = Buffer.alloc(8)
      head.writeUInt32BE(4, 0)
      head.writeUInt32BE(meta.length, 4)
      return Buffer.concat([head, meta, TINY_PNG])
    }
    const head = Buffer.alloc(8)
    head.writeUInt32BE(1, 0)
    head.writeUInt32BE(2, 4) // 2 = PNG
    return Buffer.concat([head, TINY_PNG])
  }

  // ---- running a prompt --------------------------------------------------------------------
  function outputName(prefix: string, ext: string): { subfolder: string; filename: string } {
    const clean = prefix.replace(/\\/g, '/')
    const slash = clean.lastIndexOf('/')
    const subfolder = slash >= 0 ? clean.slice(0, slash) : ''
    const stem = slash >= 0 ? clean.slice(slash + 1) : clean
    let n = 1
    for (;;) {
      const filename = `${stem}_${String(n).padStart(5, '0')}_.${ext}`
      if (!state.files.has(`output/${subfolder}/${filename}`)) return { subfolder, filename }
      n++
    }
  }

  async function runJob(job: FakeJob): Promise<void> {
    const myEpoch = epoch
    const cid = job.clientId
    const ts = (): number => Date.now()
    const messages: unknown[] = [['execution_start', { prompt_id: job.promptId, timestamp: ts() }]]
    const outputs: Record<string, unknown> = {}
    event(cid, 'execution_start', { prompt_id: job.promptId, timestamp: ts() })
    event(cid, 'execution_cached', { nodes: [], prompt_id: job.promptId, timestamp: ts() })
    messages.push(['execution_cached', { nodes: [], prompt_id: job.promptId, timestamp: ts() }])
    const sendPreviews = typeof job.extraData.preview_method === 'string' && job.extraData.preview_method !== 'none'
    for (const [nodeId, node] of Object.entries(job.prompt)) {
      event(cid, 'executing', { node: nodeId, display_node: nodeId, prompt_id: job.promptId })
      if (SAMPLER.test(node.class_type)) {
        const steps = typeof node.inputs.steps === 'number' ? node.inputs.steps : stepsDefault
        for (let i = 1; i <= steps; i++) {
          await sleep(stepDelay)
          if (epoch !== myEpoch) return
          if (abortRunning) {
            abortRunning = false
            state.interrupted.push(job.promptId)
            event(cid, 'execution_interrupted', { prompt_id: job.promptId, node_id: nodeId, node_type: node.class_type, executed: [] })
            messages.push(['execution_interrupted', { prompt_id: job.promptId, node_id: nodeId, node_type: node.class_type, timestamp: ts() }])
            state.history[job.promptId] = {
              prompt: [job.number, job.promptId, job.prompt, job.extraData, []],
              outputs: {},
              status: { status_str: 'error', completed: false, messages }
            }
            return
          }
          event(cid, 'progress', { value: i, max: steps, prompt_id: job.promptId, node: nodeId })
          if (sendPreviews && previewMode !== 'none') toClient(cid, previewFrame(job, nodeId), true)
          broadcast('crystools.monitor', { cpu_utilization: 3.5, ram_used: 1 })
        }
      } else if (node.class_type === 'SaveImage' || node.class_type === 'SaveVideo' || node.class_type === 'VHS_VideoCombine') {
        const prefix = typeof node.inputs.filename_prefix === 'string' ? node.inputs.filename_prefix : 'ComfyUI'
        const video = node.class_type !== 'SaveImage'
        const joined = node.class_type === 'SaveVideo' ? joinedVideo(job) : undefined
        const { subfolder, filename } = outputName(prefix, video ? 'mp4' : 'png')
        state.files.set(`output/${subfolder}/${filename}`, video ? (joined?.bytes ?? opts.videoBytes ?? VIDEO_BYTES) : TINY_PNG)
        const list = node.class_type === 'SaveImage' ? 'images' : node.class_type === 'SaveVideo' ? 'videos' : 'gifs'
        const out = { [list]: [{ filename, subfolder, type: 'output' }] }
        outputs[nodeId] = out
        if (joined) {
          // what the server says of the clip it was given
          const slash = joined.load.file.lastIndexOf('/')
          outputs[joined.load.node] = { videos: [{ filename: joined.load.file.slice(slash + 1), subfolder: joined.load.file.slice(0, Math.max(0, slash)), type: 'input' }] }
        }
        event(cid, 'executed', { node: nodeId, display_node: nodeId, output: out, prompt_id: job.promptId })
      } else {
        await sleep(1)
        if (epoch !== myEpoch) return
      }
    }
    event(cid, 'executing', { node: null, prompt_id: job.promptId })
    event(cid, 'execution_success', { prompt_id: job.promptId, timestamp: ts() })
    messages.push(['execution_success', { prompt_id: job.promptId, timestamp: ts() }])
    state.history[job.promptId] = {
      prompt: [job.number, job.promptId, job.prompt, job.extraData, []],
      outputs,
      status: { status_str: 'success', completed: true, messages }
    }
  }

  /** The joined clip of an extension prompt, or undefined for any other prompt. */
  function joinedVideo(job: FakeJob): { bytes: Uint8Array; load: { node: string; file: string } } | undefined {
    const nodes = Object.entries(job.prompt)
    const load = nodes.find(([, n]) => n.class_type === 'LoadVideo')
    const render = nodes.find(([, n]) => n.class_type === 'MiniMaxH3ReferenceToVideo')
    if (!load || !render || !nodes.some(([, n]) => n.class_type === 'ConcatenateVideo')) return undefined
    const file = String(load[1].inputs.file)
    const old = state.files.get(`input/${file}`)
    const facts = old ? readMp4Facts(old) : undefined
    if (!facts?.frames || !facts.width || !facts.height) return undefined
    const frames = facts.frames + Number(render[1].inputs.length) - EXTEND_OVERLAP
    return { bytes: makeFactsMp4({ width: facts.width, height: facts.height, frames, fps: 24.003, marker: 9 }), load: { node: load[0], file } }
  }

  function notifyIdle(): void {
    if (!state.running && state.pending.length === 0) for (const w of idleWaiters.splice(0)) w()
  }

  async function drain(): Promise<void> {
    if (draining) return
    draining = true
    try {
      while (state.pending.length > 0) {
        const job = state.pending.shift() as FakeJob
        state.running = job
        const myEpoch = epoch
        await runJob(job)
        if (epoch === myEpoch) state.running = null
      }
    } finally {
      draining = false
      state.running = null
      notifyIdle()
    }
  }

  function enqueue(job: FakeJob): void {
    state.pending.push(job)
    event(job.clientId, 'status', { status: { exec_info: { queue_remaining: state.pending.length + (state.running ? 1 : 0) } } })
    void drain()
  }

  // ---- HTTP --------------------------------------------------------------------------------
  function validate(prompt: unknown): { ok: true; prompt: FakeJob['prompt'] } | { ok: false; body: unknown } {
    if (!prompt || typeof prompt !== 'object' || Array.isArray(prompt) || Object.keys(prompt).length === 0) {
      return { ok: false, body: { error: { type: 'no_prompt', message: 'No prompt provided', details: '', extra_info: {} }, node_errors: {} } }
    }
    const nodeErrors: Record<string, unknown> = {}
    for (const [id, node] of Object.entries(prompt as FakeJob['prompt'])) {
      const cls = node?.class_type
      if (typeof cls !== 'string' || !Object.prototype.hasOwnProperty.call(objectInfo, cls)) {
        nodeErrors[id] = {
          errors: [{ type: 'missing_node_type', message: `Node '${String(cls)}' not found`, details: '', extra_info: {} }],
          dependent_outputs: [],
          class_type: String(cls)
        }
      }
    }
    if (Object.keys(nodeErrors).length > 0) {
      return {
        ok: false,
        body: { error: { type: 'prompt_outputs_failed_validation', message: 'Prompt outputs failed validation', details: '', extra_info: {} }, node_errors: nodeErrors }
      }
    }
    return { ok: true, prompt: prompt as FakeJob['prompt'] }
  }

  function queueItem(j: FakeJob): unknown[] {
    return [j.number, j.promptId, j.prompt, { ...j.extraData, client_id: j.clientId }, []]
  }

  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = new URL(req.url ?? '/', 'http://fake')
    const path = url.pathname
    const method = req.method ?? 'GET'
    state.received.requests.push(`${method} ${path}`)

    if (method === 'GET' && path === '/system_stats') {
      return json(res, 200, {
        system: {
          os: 'posix',
          ram_total: ramTotalGiB * 1024 ** 3,
          ram_free: state.ramFreeGiB * 1024 ** 3,
          comfyui_version: opts.comfyVersion ?? '0.48.0',
          python_version: '3.12',
          embedded_python: false,
          argv: ['main.py', '--cuda-device', '0']
        },
        devices: [
          {
            name: opts.gpuName ?? 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync',
            type: 'cuda',
            index: 0,
            vram_total: vramTotalMiB * 1024 ** 2,
            vram_free: state.vramFreeMiB * 1024 ** 2
          }
        ]
      })
    }
    if (method === 'GET' && path === '/object_info') return json(res, 200, objectInfo)
    if (method === 'GET' && path === '/models') return json(res, 200, Object.keys(opts.models ?? {}))
    if (method === 'GET' && path === '/api/userdata') {
      if (!opts.workflows) return json(res, 404, { error: 'Directory not found' })
      const files = Object.entries(opts.workflows).map(([p, w], i) => ({ path: p, size: JSON.stringify(w).length, modified: 1_765_000_000_000 + i }))
      return json(res, 200, files)
    }
    if (method === 'GET' && path.startsWith('/api/userdata/')) {
      // like ComfyUI's route: one path part, so the slashes of the file's path must come encoded
      const raw = (req.url ?? '').split('?')[0].slice('/api/userdata/'.length)
      const file = decodeURIComponent(raw)
      const body = raw.includes('/') || !file.startsWith('workflows/') ? undefined : opts.workflows?.[file.slice('workflows/'.length)]
      if (body === undefined) return json(res, 404, {})
      if (typeof body !== 'string') return json(res, 200, body)
      res.writeHead(200, { 'Content-Type': 'application/json' })
      return void res.end(body)
    }
    if (method === 'GET' && path.startsWith('/models/')) {
      const list = opts.models?.[decodeURIComponent(path.slice('/models/'.length))]
      return list ? json(res, 200, list) : json(res, 404, {})
    }
    if (method === 'GET' && path.startsWith('/view_metadata/')) {
      const folder = decodeURIComponent(path.slice('/view_metadata/'.length))
      const meta = opts.metadata?.[`${folder}/${url.searchParams.get('filename') ?? ''}`]
      return meta ? json(res, 200, meta) : json(res, 404, {})
    }
    if (method === 'POST' && path === '/prompt') {
      let body: Record<string, unknown>
      try {
        body = JSON.parse((await readBody(req)).toString('utf8'))
      } catch {
        return json(res, 400, { error: { type: 'invalid_json', message: 'bad json' }, node_errors: {} })
      }
      const v = validate(body.prompt)
      if (!v.ok) return json(res, 400, v.body)
      // as ComfyUI 0.48: a client-chosen prompt_id must be a canonical lowercase UUID
      if (body.prompt_id !== undefined && body.prompt_id !== null) {
        if (typeof body.prompt_id !== 'string' || !UUID.test(body.prompt_id)) {
          return json(res, 400, { error: { type: 'invalid_prompt_id', message: 'prompt_id must be a valid UUID' }, node_errors: {} })
        }
      }
      ++counter
      const promptId = typeof body.prompt_id === 'string' ? body.prompt_id : `fake-${counter}-${Math.random().toString(36).slice(2, 8)}`
      const extra = (body.extra_data && typeof body.extra_data === 'object' ? body.extra_data : {}) as Record<string, unknown>
      const clientId = typeof body.client_id === 'string' ? body.client_id : null
      state.received.prompts.push({ promptId, clientId, extraData: extra, prompt: v.prompt })
      enqueue({ number: counter, promptId, clientId, prompt: v.prompt, extraData: extra })
      return json(res, 200, { prompt_id: promptId, number: counter, node_errors: {} })
    }
    if (method === 'GET' && path === '/queue') {
      return json(res, 200, {
        queue_running: state.running ? [queueItem(state.running)] : [],
        queue_pending: state.pending.map(queueItem)
      })
    }
    if (method === 'POST' && path === '/queue') {
      const body = JSON.parse((await readBody(req)).toString('utf8') || '{}') as { delete?: string[] }
      const ids = body.delete ?? []
      state.received.deletes.push(ids)
      state.pending = state.pending.filter((j) => !ids.includes(j.promptId))
      return json(res, 200, {})
    }
    if (method === 'POST' && path === '/interrupt') {
      const text = (await readBody(req)).toString('utf8')
      let body: { prompt_id?: string } | null = null
      try {
        body = text ? JSON.parse(text) : {}
      } catch {
        body = {}
      }
      state.received.interrupts.push(body)
      const target = body?.prompt_id
      if (state.running && (!target || state.running.promptId === target)) abortRunning = true
      res.writeHead(200)
      return void res.end()
    }
    if (method === 'GET' && path === '/history') {
      const max = url.searchParams.get('max_items')
      const keys = Object.keys(state.history)
      const shown = max === null ? keys : keys.slice(Math.max(0, keys.length - Number(max)))
      return json(res, 200, Object.fromEntries(shown.map((k) => [k, state.history[k]])))
    }
    if (method === 'GET' && path.startsWith('/history/')) {
      const id = decodeURIComponent(path.slice('/history/'.length))
      return json(res, 200, id in state.history ? { [id]: state.history[id] } : {})
    }
    if (method === 'GET' && path === '/view') {
      const key = `${url.searchParams.get('type') ?? 'output'}/${url.searchParams.get('subfolder') ?? ''}/${url.searchParams.get('filename') ?? ''}`
      const bytes = state.files.get(key)
      if (!bytes) {
        res.writeHead(404)
        return void res.end()
      }
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': bytes.length })
      return void res.end(Buffer.from(bytes))
    }
    if (method === 'POST' && path === '/upload/image') {
      const body = await readBody(req)
      const form = await new Request('http://fake/', { method: 'POST', headers: { 'content-type': String(req.headers['content-type']) }, body }).formData()
      const image = form.get('image')
      if (!(image instanceof File)) return json(res, 400, { error: 'no image' })
      const subfolder = String(form.get('subfolder') ?? '')
      const bytes = new Uint8Array(await image.arrayBuffer())
      state.files.set(`input/${subfolder}/${image.name}`, bytes)
      state.received.uploads.push({ name: image.name, subfolder, bytes: bytes.length })
      return json(res, 200, { name: image.name, subfolder, type: 'input' })
    }
    res.writeHead(404)
    res.end()
  }

  const server: Server = createServer((req, res) => {
    handle(req, res).catch((e: unknown) => {
      if (!res.headersSent) json(res, 500, { error: String(e) })
      else res.end()
    })
  })
  const wss = new WebSocketServer({ noServer: true })
  server.on('upgrade', (req, socket, head) => {
    const url = new URL(req.url ?? '/', 'http://fake')
    if (url.pathname !== '/ws') return void socket.destroy()
    wss.handleUpgrade(req, socket, head, (ws) => {
      const clientId = url.searchParams.get('clientId') ?? `anon-${Math.random().toString(36).slice(2)}`
      let set = state.sockets.get(clientId)
      if (!set) state.sockets.set(clientId, (set = new Set()))
      set.add(ws)
      ws.on('close', () => state.sockets.get(clientId)?.delete(ws))
      ws.on('error', () => undefined)
      ws.send(JSON.stringify({ type: 'status', data: { status: { exec_info: { queue_remaining: 0 } }, sid: clientId } }))
    })
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port

  const monitor =
    (opts.monitorEveryMs ?? 40) > 0
      ? setInterval(() => broadcast('crystools.monitor', { cpu_utilization: 1.5, gpus: [] }), opts.monitorEveryMs ?? 40)
      : undefined

  return {
    url: `http://127.0.0.1:${port}`,
    port,
    state,
    setRam: (g) => void (state.ramFreeGiB = g),
    setVram: (m) => void (state.vramFreeMiB = m),
    addOtherJob(o = {}) {
      const promptId = `other-${++counter}-${Math.random().toString(36).slice(2, 8)}`
      const prompt: FakeJob['prompt'] = {
        '1': { class_type: 'KSampler', inputs: { seed: 1, steps: stepsDefault } },
        '2': { class_type: 'SaveImage', inputs: { filename_prefix: o.prefix ?? 'other/job' } }
      }
      enqueue({ number: counter, promptId, clientId: o.clientId ?? 'other-client', prompt, extraData: {} })
      return promptId
    },
    idle: () => (!state.running && state.pending.length === 0 ? Promise.resolve() : new Promise<void>((r) => idleWaiters.push(r))),
    restart() {
      epoch++
      abortRunning = false
      state.history = {}
      state.pending = []
      state.running = null
      for (const set of state.sockets.values()) for (const ws of set) ws.terminate()
      state.sockets.clear()
      notifyIdle()
    },
    async stop() {
      if (monitor) clearInterval(monitor)
      epoch++
      state.pending = []
      for (const set of state.sockets.values()) for (const ws of set) ws.terminate()
      wss.close()
      server.closeAllConnections()
      await new Promise<void>((resolve) => server.close(() => resolve()))
    }
  }
}
