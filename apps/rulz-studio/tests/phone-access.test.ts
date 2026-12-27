// Phone access (RulZ Studio for Android): the transport, the channels, uploads, events, and that nothing with a path
// reaches the phone. A real ws client talks to the server on 127.0.0.1; the host runs over fakes whose files live in a
// temp folder with a name that is easy to look for in everything the phone is sent.
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import {
  PHONE_CHUNK_BYTES,
  PHONE_INVOKE,
  PHONE_PAGE_MAX,
  PHONE_PATH,
  PHONE_PROTOCOL,
  PHONE_UPLOAD_MAX_BYTES,
  PHONE_UPLOADS_MAX,
  type PhoneChunk,
  type PhoneItem,
  type PhoneItemPage,
  type PhoneJob
} from '../src/shared/phone'
import type { InputInfo, Job, LibraryItem, LibraryQuery } from '../src/shared/types'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { loadSettings, type PhoneAccessSettings } from '../src/main/settings'
import { PhoneAccess } from '../src/main/phone/access'
import { createStudioPhoneHost, opaqueServerId, phoneJobs, scrubAddresses, scrubPaths, serverView, type PhoneHostDeps } from '../src/main/phone/host'
import { HTTP_LIMITS, MAX_IN_FLIGHT, originAllowed, PhoneServer, type PhoneHost } from '../src/main/phone/server'
import { onSessionEnd, phoneWindowHandlers, shouldHideOnClose } from '../src/main/phone/window'

type Msg = Record<string, unknown>

class Phone {
  readonly messages: Msg[] = []
  readonly all: string[] = []
  private waiters: ((m: Msg) => void)[] = []
  closed: Promise<number>
  constructor(readonly ws: WebSocket) {
    ws.on('message', (d) => {
      const raw = d.toString()
      this.all.push(raw)
      const m = JSON.parse(raw) as Msg
      this.messages.push(m)
      this.waiters.splice(0).forEach((w) => w(m))
    })
    this.closed = new Promise((r) => ws.on('close', (code) => r(code)))
  }
  static async connect(port: number, origin?: string): Promise<Phone> {
    const ws = new WebSocket(`ws://127.0.0.1:${port}${PHONE_PATH}`, origin ? { origin } : undefined)
    const phone = new Phone(ws)
    await new Promise((r, j) => ws.once('open', r).once('error', j).once('unexpected-response', (_req, res) => j(new Error(`HTTP ${res.statusCode}`))))
    return phone
  }
  send(m: Msg): void {
    this.ws.send(JSON.stringify(m))
  }
  next(pred: (m: Msg) => boolean = () => true, ms = 4000): Promise<Msg> {
    const found = this.messages.find(pred)
    if (found) {
      this.messages.splice(this.messages.indexOf(found), 1)
      return Promise.resolve(found)
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('no such message')), ms)
      const wait = (m: Msg): void => {
        if (pred(m)) {
          clearTimeout(timer)
          this.messages.splice(this.messages.indexOf(m), 1)
          resolve(m)
        } else this.waiters.push(wait)
      }
      this.waiters.push(wait)
    })
  }
  async invoke(channel: string, ...args: unknown[]): Promise<Msg> {
    const id = Math.random().toString(36).slice(2)
    this.send({ t: 'invoke', id, channel, args })
    return this.next((m) => m.t === 'result' && m.id === id)
  }
  /** The value of a call that must succeed. */
  async ok<T = unknown>(channel: string, ...args: unknown[]): Promise<T> {
    const r = await this.invoke(channel, ...args)
    if (r.ok !== true) throw new Error(`${channel} failed: ${String(r.error)}`)
    return r.value as T
  }
  async fails(channel: string, ...args: unknown[]): Promise<string> {
    const r = await this.invoke(channel, ...args)
    if (r.ok !== false) throw new Error(`${channel} should have failed`)
    return String(r.error)
  }
}

const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
function fakePng(extra = 64): Uint8Array {
  const b = new Uint8Array(PNG_SIG.length + extra)
  b.set(PNG_SIG)
  for (let i = PNG_SIG.length; i < b.length; i++) b[i] = (i * 31) & 0xff
  return b
}

const settingsOf = (prompt: string, seed: number) => ({
  recipeId: 'krea2-t2i',
  recipeVersion: 1,
  variantId: 'int8',
  values: { prompt, seed },
  models: { diffusion: 'krea2/example.safetensors' },
  loras: [{ file: 'krea2/person.safetensors', strength: 0.8, triggers: ['ex'] }]
})

function makeJob(n: number, over: Partial<Job> = {}): Job {
  return {
    id: `20261213-1200${String(n).padStart(2, '0')}-ab${n}`,
    batchId: `b${n}`,
    index: 0,
    settings: settingsOf(`prompt ${n}`, n),
    sentPrompt: `ex, prompt ${n}`,
    state: 'done',
    promptId: 'secret-prompt-id',
    createdAt: 1000 + n,
    finishedAt: 2000 + n,
    resultIds: [],
    ...over
  }
}

/** A Studio phone host over fakes. Its library lives in a temp folder named with LEAK so every answer can be searched for it. */
function makeHost(opts: Partial<PhoneHostDeps> & { bigBytes?: number; extraRecipes?: unknown[] } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'StudioPhoneLEAK-'))
  const libDir = join(root, 'Library')
  const thumbs = join(root, 'thumbs')
  const data = join(root, 'userData')
  mkdirSync(libDir, { recursive: true })
  mkdirSync(thumbs, { recursive: true })
  mkdirSync(data, { recursive: true })

  const big = new Uint8Array(opts.bigBytes ?? 5 * 1024 * 1024 + 123)
  for (let i = 0; i < big.length; i++) big[i] = (i * 7 + (i >> 9)) & 0xff
  const files: Record<string, Uint8Array> = { 'a.png': fakePng(500), 'big.png': big, 'empty.png': new Uint8Array(0), 'clip.mp4': Uint8Array.from([1, 2, 3, 4]) }
  for (const [n, b] of Object.entries(files)) writeFileSync(join(libDir, n), b)

  const item = (id: string, file: string, over: Partial<LibraryItem> = {}): LibraryItem => ({
    id,
    file: join(libDir, file),
    sidecar: join(libDir, file.replace(/\.\w+$/, '.json')),
    kind: 'image',
    width: 1024,
    height: 768,
    createdAt: 5000,
    jobId: id.replace(/-\d+$/, ''),
    batchId: 'b1',
    promptId: 'p1',
    settings: settingsOf('a cat', 5),
    sentPrompt: 'ex, a cat',
    family: 'krea2',
    recipeLabel: 'Krea 2',
    server: { id: 'launcher:5060', name: '5060 Ti (:8188)', url: 'http://127.0.0.1:8188', gpuName: 'RTX 5060 Ti' },
    timings: { execS: 12.5 },
    rating: 0,
    tags: ['x'],
    apiPrompt: { '1': { class_type: 'LoadImage', inputs: { image: join(libDir, 'a.png') } } },
    ...over
  })
  const items: LibraryItem[] = [
    item('j1-1', 'a.png'),
    item('j2-1', 'big.png'),
    item('j3-1', 'empty.png'),
    item('j4-1', 'clip.mp4', { kind: 'video', video: { fps: 24, frames: 97, durationS: 4 } })
  ]
  const queries: LibraryQuery[] = []
  const library = {
    get: (id: string) => items.find((i) => i.id === id) ?? null,
    query: (q: LibraryQuery) => {
      queries.push(q)
      const list = items.filter((i) => !q.kind || i.kind === q.kind)
      const off = q.offset ?? 0
      return { items: list.slice(off, off + (q.limit ?? 200)), total: list.length }
    },
    filePath: (id: string) => items.find((i) => i.id === id)?.file ?? null,
    thumbnailPath: async (id: string) => {
      const it = items.find((i) => i.id === id)
      if (!it || it.kind === 'video') return null
      const p = join(thumbs, `${id}.jpg`)
      writeFileSync(p, Uint8Array.from([0xff, 0xd8, 0xff, 1, 2, 3]))
      return p
    },
    setRating: vi.fn(async (id: string, rating: number) => {
      const it = items.find((i) => i.id === id)!
      it.rating = rating
      return it
    }),
    trash: vi.fn(async () => ({ trashed: [], failed: [] })),
    setTags: vi.fn(),
    tags: () => [],
    rebuild: vi.fn()
  }
  let jobs: Job[] = [makeJob(1, { state: 'running', finishedAt: undefined, progress: { value: 3, max: 8, node: '12' } })]
  const added: { png: Uint8Array; kind: string }[] = []
  const inputs = {
    add: vi.fn(async (png: Uint8Array, kind: InputInfo['kind']): Promise<InputInfo> => {
      if (png.length < 8 || !PNG_SIG.every((b, i) => png[i] === b)) throw new Error('The picture is not a PNG.')
      added.push({ png, kind })
      return { ref: `input:${'a'.repeat(64)}`, kind, width: 10, height: 10, bytes: png.length }
    }),
    addFile: vi.fn(async (): Promise<InputInfo> => ({ ref: `input:${'b'.repeat(64)}`, kind: 'image', width: 4, height: 4, bytes: 99 })),
    info: () => null,
    path: () => null,
    read: async () => null
  }
  const servers = {
    list: () => [
      { id: 'launcher:5060', name: '5060 Ti (:8188)', url: 'http://127.0.0.1:8188', source: 'launcher' as const, enabled: true, wslComfyRoot: '/home/x/ComfyUI' },
      { id: 'manual:http://10.0.0.2:8188', name: 'Other', url: 'http://10.0.0.2:8188', source: 'manual' as const, enabled: false }
    ],
    config: () => undefined,
    addManual: vi.fn(() => []),
    removeManual: vi.fn(() => []),
    setEnabled: vi.fn(() => [])
  }
  const scheduler = {
    list: () => jobs,
    status: () => [{ id: 'launcher:5060', online: true, checkedAt: 1, queueRunning: 0, queuePending: 0, studioRunning: 0, studioPending: 0, otherJobs: 0 }],
    submit: vi.fn(() => ({ batchId: 'nb', jobIds: ['nj'] })),
    cancel: vi.fn(async () => undefined),
    cancelBatch: vi.fn(async () => undefined),
    refresh: vi.fn(async () => [])
  }
  const settings = { get: () => ({ defaultGpu: 'launcher:5060', libraryDir: libDir }), set: vi.fn() }
  const ipcDeps = {
    servers,
    scheduler,
    recipes: {
      list: () => [
        ...(opts.extraRecipes ?? []),
        {
          id: 'krea2-t2i',
          version: 1,
          family: 'krea2',
          label: 'Krea 2 Turbo',
          task: 'text-to-image',
          params: [{ key: 'prompt', label: 'Prompt', type: 'text' }],
          modelSlots: [{ id: 'diffusion', label: 'Model', folder: 'diffusion_models' }],
          variants: [{ id: 'int8', label: 'int8', models: { diffusion: 'krea2/example.safetensors' } }],
          sizes: [{ width: 1024, height: 1024 }],
          graph: { '1': { class_type: 'X', inputs: {} } }
        }
      ]
    },
    models: {
      list: vi.fn(async () => ['krea2/a.safetensors']),
      loras: vi.fn(async () => [
        { file: 'krea2/person.safetensors', family: 'krea2', familySource: 'notes', adapter: 'lora', triggers: ['ex'], triggerSource: 'studio', headerHash: 'ab', sizeBytes: 1000 }
      ]),
      check: vi.fn(async (): Promise<unknown[]> => [
        { serverId: 'launcher:5060', ok: false, missingNodes: ['X'], missingModels: [{ folder: 'diffusion_models', file: 'krea2/missing.safetensors' }], badValues: [] }
      ]),
      forgetLoras: () => undefined
    },
    loras: { setTriggers: vi.fn() },
    library,
    tests: {},
    handoff: {},
    inputs,
    settings,
    promptHelper: {},
    version: '0.7.0',
    chooseDirectory: async () => null,
    chooseInputFile: async () => null,
    openExternal: vi.fn(),
    serverUrls: () => [],
    revealFile: vi.fn(),
    serversChanged: vi.fn()
  }
  const handlers = createHandlers(ipcDeps as unknown as IpcDeps)
  const made: string[] = []
  const host = createStudioPhoneHost({
    handlers,
    library,
    scheduler,
    servers,
    settings: settings as never,
    inputs,
    makeThumbnail: async (src, dest) => {
      made.push(dest)
      copyFileSync(src, dest)
    },
    videoThumb: async () => Uint8Array.from([0xff, 0xd8, 0xff, 9]),
    dataDir: data,
    version: '0.7.0',
    name: 'test-pc',
    ...opts
  })
  return {
    root,
    libDir,
    data,
    files,
    items,
    queries,
    library,
    inputs,
    added,
    scheduler,
    servers,
    handlers,
    host,
    made,
    models: ipcDeps.models,
    setJobs: (next: Job[]) => (jobs = next)
  }
}

async function startServer(host: ConstructorParameters<typeof PhoneServer>[0], token = 'right-code-for-tests') {
  const server = new PhoneServer(host, () => undefined)
  await server.listen(['127.0.0.1'], 0, token)
  const phones: Phone[] = []
  const pair = async (code = token, device = 'Pixel'): Promise<Phone> => {
    const p = await Phone.connect(server.port!)
    phones.push(p)
    p.send({ t: 'hello', token: code, device, protocol: PHONE_PROTOCOL })
    return p
  }
  /** A paired phone, after its welcome. */
  const paired = async (device = 'Pixel'): Promise<Phone> => {
    const p = await pair(token, device)
    const w = await p.next()
    if (w.t !== 'welcome') throw new Error(`not welcomed: ${JSON.stringify(w)}`)
    return p
  }
  const stop = async (): Promise<void> => {
    phones.forEach((p) => p.ws.terminate())
    await server.close()
  }
  return { server, pair, paired, phones, stop }
}


const cleanups: (() => Promise<void> | void)[] = []
afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c()
})

async function setup(opts: Parameters<typeof makeHost>[0] = {}) {
  const h = makeHost(opts)
  const s = await startServer(h.host)
  cleanups.push(() => s.stop(), () => h.host.dispose())
  return { ...h, ...s }
}

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms))
async function until(fn: () => boolean, ms = 3000): Promise<void> {
  const end = Date.now() + ms
  while (!fn()) {
    if (Date.now() > end) throw new Error('timed out')
    await wait(10)
  }
}

describe('phone server transport', () => {
  it('answers a plain request with only who it is', async () => {
    const t = await setup()
    const res = await fetch(`http://127.0.0.1:${t.server.port}/`)
    expect(await res.json()).toEqual({ app: 'rulz-studio', protocol: PHONE_PROTOCOL })
  })

  it('turns away a wrong code, and locks the address out after 10 wrong codes', async () => {
    const t = await setup()
    const first = await t.pair('wrong')
    expect(await first.next()).toEqual({ t: 'denied', reason: 'wrong-code' })
    expect(await first.closed).toBe(4001)
    for (let i = 2; i <= 9; i++) {
      const p = await t.pair('wrong')
      expect((await p.next()).reason).toBe('wrong-code')
    }
    const tenth = await t.pair('wrong')
    expect((await tenth.next()).reason).toBe('locked')
    // now even the right code is refused from this address
    const right = await t.pair()
    expect(await right.next()).toEqual({ t: 'denied', reason: 'locked' })
    expect(t.server.clients()).toEqual([])
  })

  it('lets the phone app in and keeps web pages out (origin check)', async () => {
    const t = await setup()
    expect(originAllowed(undefined)).toBe(true)
    expect(originAllowed('http://localhost')).toBe(true)
    expect(originAllowed('https://localhost')).toBe(true)
    expect(originAllowed('capacitor://localhost')).toBe(true)
    // review fix 6: no port, so another local web server's page cannot connect
    expect(originAllowed('https://localhost:8080')).toBe(false)
    expect(originAllowed('http://localhost:5173')).toBe(false)
    expect(originAllowed('https://evil.example')).toBe(false)
    expect(originAllowed('http://localhost.evil.example')).toBe(false)
    await expect(Phone.connect(t.server.port!, 'https://evil.example')).rejects.toThrow(/403/)
    const ok = await Phone.connect(t.server.port!, 'http://localhost')
    ok.ws.terminate()
  })

  it('welcomes a paired phone with Studio version and name', async () => {
    const t = await setup()
    const p = await t.pair()
    expect(await p.next()).toEqual({ t: 'welcome', protocol: PHONE_PROTOCOL, version: '0.7.0', name: 'test-pc' })
  })
})

describe('phone channels', () => {
  it('refuses every channel that is not in PHONE_INVOKE, without running it', async () => {
    const t = await setup()
    const p = await t.paired()
    for (const [channel, args] of [
      ['library.trash', [['j1-1']]],
      ['settings.set', [{ theme: 'light' }]],
      ['settings.get', []],
      ['servers.addManual', ['x', 'http://1.2.3.4:1']],
      ['library.reveal', ['j1-1']],
      ['app.openExternal', ['https://example.com']],
      ['phone.status', []],
      ['phone.setEnabled', [false]],
      ['phone.pairing', []],
      ['__proto__', []],
      ['constructor', []]
    ] as const) {
      expect(await p.fails(channel, ...args), channel).toBe('The phone may not do that.')
    }
    expect(t.library.trash).not.toHaveBeenCalled()
    expect(t.servers.addManual).not.toHaveBeenCalled()
  })

  it('maps every non-phone channel to an existing window handler, and window phone.* calls are never phone channels', () => {
    const t = makeHost()
    cleanups.push(() => t.host.dispose())
    for (const ch of PHONE_INVOKE) {
      if (ch.startsWith('phone.')) continue
      expect(typeof t.handlers[ch], ch).toBe('function')
    }
    const win = phoneWindowHandlers({} as never)
    for (const ch of Object.keys(win)) expect(PHONE_INVOKE.has(ch), ch).toBe(false)
  })

  it('runs the window handlers with their own checks and maps setRating to a PhoneItem', async () => {
    const t = await setup()
    const p = await t.paired()
    expect(await p.ok('app.version')).toBe('0.7.0')
    const rated = await p.ok<PhoneItem>('library.setRating', 'j1-1', 4)
    expect(rated.rating).toBe(4)
    expect(rated.bytes).toBe(t.files['a.png'].length)
    expect(rated.mime).toBe('image/png')
    expect(Object.keys(rated)).not.toContain('file')
    expect(await p.fails('library.setRating', 'j1-1', 9)).toMatch(/rating/i)
    expect(await p.fails('library.setRating', '../x', 1)).toMatch(/not valid/)
    expect(await p.fails('queue.submit', { bogus: 1 })).toBeTruthy()
    expect(t.scheduler.submit).not.toHaveBeenCalled()
    expect(await p.ok('inputs.fromItem', 'j1-1')).toMatchObject({ ref: expect.stringMatching(/^input:/) })
    expect(await p.fails('inputs.fromItem', 'j4-1')).toMatch(/video/i)
  })

  it('gives read-only settings and server names, no addresses', async () => {
    const t = await setup()
    const p = await t.paired()
    expect(await p.ok('phone.settings')).toEqual({ defaultGpu: 'launcher:5060' })
    expect(await p.ok('phone.servers')).toEqual([
      { id: 'launcher:5060', name: '5060 Ti (:8188)', enabled: true },
      { id: opaqueServerId('manual:http://10.0.0.2:8188'), name: 'Other', enabled: false }
    ])
    expect(opaqueServerId('manual:http://10.0.0.2:8188')).toMatch(/^manual:[0-9a-f]{12}$/)
    expect(JSON.stringify(await p.ok('phone.servers'))).not.toContain('10.0.0.2')
  })

  it('lists unfinished jobs and the newest 100 finished, newest first, slim', () => {
    const jobs = [
      makeJob(1, { state: 'running', finishedAt: undefined, sampling: { startedAt: 1, doneAt: 2 }, testId: 't1', settings: { ...makeJob(1).settings, values: { prompt: 'p'.repeat(500), seed: 7 } } }),
      ...Array.from({ length: 150 }, (_, i) => makeJob(10 + i, { finishedAt: 10_000 + i })),
      makeJob(2, { state: 'waiting', finishedAt: undefined, waitReason: 'Waiting for memory' }),
      makeJob(3, { state: 'done', sampling: { startedAt: 1, doneAt: 2 } })
    ]
    const out = phoneJobs(jobs)
    expect(out.filter((j) => j.state === 'done')).toHaveLength(100)
    expect(out.some((j) => j.id === jobs[0].id) && out.some((j) => j.id === jobs[151].id)).toBe(true)
    for (let i = 1; i < out.length; i++) expect(out[i - 1].createdAt).toBeGreaterThanOrEqual(out[i].createdAt)
    const running = out.find((j) => j.id === jobs[0].id)!
    expect(running.prompt).toHaveLength(200)
    expect(running.decoding).toBe(true)
    expect(running.test).toBe(true)
    expect(running.seed).toBe(7)
    expect(out.find((j) => j.state === 'waiting')!.waitReason).toBe('Waiting for memory')
    for (const j of out) {
      expect(Object.keys(j)).not.toEqual(expect.arrayContaining(['settings']))
      expect(j).not.toHaveProperty('sentPrompt')
      expect(j).not.toHaveProperty('promptId')
    }
    expect(out.find((j) => j.state === 'done' && j.id === jobs[jobs.length - 1].id)?.decoding ?? false).toBe(false)
  })

  it('queries the gallery as the library defines it, with page limits', async () => {
    const t = await setup()
    const p = await t.paired()
    const all = await p.ok<PhoneItemPage>('phone.query', {})
    expect(all.total).toBe(4)
    expect(t.queries.at(-1)).toEqual({ limit: PHONE_PAGE_MAX })
    const pics = await p.ok<PhoneItemPage>('phone.query', { kind: 'image', limit: 2, offset: 1, minRating: 0, sort: 'oldest', text: 'cat' })
    expect(t.queries.at(-1)).toEqual({ kind: 'image', limit: 2, offset: 1, minRating: 0, sort: 'oldest', text: 'cat' })
    expect(pics.items).toHaveLength(2)
    const big = pics.items[0]
    expect(big).toMatchObject({ id: 'j2-1', bytes: t.files['big.png'].length, mime: 'image/png', serverName: '5060 Ti (:8188)', gpuName: 'RTX 5060 Ti', execS: 12.5 })
    const video = (await p.ok<PhoneItemPage>('phone.query', { kind: 'video' })).items[0]
    expect(video).toMatchObject({ kind: 'video', mime: 'video/mp4', video: { fps: 24, frames: 97, durationS: 4 } })
    for (const bad of [{ limit: 0 }, { limit: PHONE_PAGE_MAX + 1 }, { limit: 1.5 }, { kind: 'grid' }, { offset: -1 }, { sort: 'size' }, { minRating: 6 }, 'x']) {
      expect(await p.fails('phone.query', bad), JSON.stringify(bad)).toBeTruthy()
    }
    expect(await p.ok('phone.item', 'nope')).toBeNull()
    expect(await p.ok<PhoneItem>('phone.item', 'j1-1')).toMatchObject({ id: 'j1-1' })
  })

  it('sends thumbnails and makes previews once, keeping at most the set number', async () => {
    const t = await setup({ previewsKeep: 2 })
    const p = await t.paired()
    expect(await p.ok('phone.thumb', 'j1-1')).toBe(Buffer.from([0xff, 0xd8, 0xff, 1, 2, 3]).toString('base64'))
    expect(await p.ok('phone.thumb', 'gone')).toBeNull()
    expect(await p.ok('phone.thumb', 'j4-1')).toBe(Buffer.from([0xff, 0xd8, 0xff, 9]).toString('base64'))
    const prev = await p.ok<string>('phone.preview', 'j1-1')
    expect(Buffer.from(prev, 'base64')).toEqual(Buffer.from(t.files['a.png']))
    await p.ok('phone.preview', 'j1-1')
    expect(t.made).toHaveLength(1) // made once, reused
    expect(await p.ok('phone.preview', 'j4-1')).toBe(Buffer.from([0xff, 0xd8, 0xff, 9]).toString('base64'))
    await p.ok('phone.preview', 'j2-1')
    await p.ok('phone.preview', 'j3-1').catch(() => null)
    await until(() => readdirSync(join(t.data, 'phone-previews')).length <= 2)
    expect(await p.fails('phone.preview', '../../x')).toMatch(/not valid/)
  })

  it('reads file pieces within bounds and the pieces put together equal the file', async () => {
    const t = await setup()
    const p = await t.paired()
    const parts: Buffer[] = []
    let offset = 0
    let total = -1
    while (total < 0 || offset < total) {
      const c = await p.ok<PhoneChunk>('phone.chunk', 'j2-1', offset)
      expect(c.offset).toBe(offset)
      expect(c.mime).toBe('image/png')
      const b = Buffer.from(c.data, 'base64')
      expect(b.length).toBeLessThanOrEqual(PHONE_CHUNK_BYTES)
      expect(b.length).toBeGreaterThan(0)
      parts.push(b)
      offset += b.length
      total = c.total
    }
    expect(parts.length).toBe(3)
    expect(Buffer.concat(parts).equals(Buffer.from(t.files['big.png']))).toBe(true)
    expect(await p.ok('phone.chunk', 'j3-1', 0)).toEqual({ data: '', offset: 0, total: 0, mime: 'image/png' })
    expect(await p.fails('phone.chunk', 'j3-1', 1)).toMatch(/past the end/)
    expect(await p.fails('phone.chunk', 'j2-1', -1)).toMatch(/whole number/)
    expect(await p.fails('phone.chunk', 'j2-1', 1.5)).toMatch(/whole number/)
    expect(await p.fails('phone.chunk', 'j2-1', '0')).toMatch(/whole number/)
    expect(await p.fails('phone.chunk', 'j2-1', t.files['big.png'].length)).toMatch(/past the end/)
    expect(await p.fails('phone.chunk', 'unknown-1', 0)).toMatch(/not in the library/)
    expect(await p.fails('phone.chunk', 'C:\\Windows\\win.ini', 0)).toMatch(/not valid/)
  })
})

describe('phone uploads', () => {
  const b64 = (b: Uint8Array) => Buffer.from(b).toString('base64')
  const partsDir = (data: string) => join(data, 'phone-uploads')

  it('stores a PNG sent in pieces as an input picture and deletes the temp file', async () => {
    const t = await setup()
    const p = await t.paired()
    const png = fakePng(3000)
    const { uploadId } = await p.ok<{ uploadId: string }>('phone.uploadStart', png.length)
    expect(await p.ok('phone.uploadChunk', uploadId, 0, b64(png.subarray(0, 1000)))).toEqual({ received: 1000 })
    expect(await p.ok('phone.uploadChunk', uploadId, 1000, b64(png.subarray(1000)))).toEqual({ received: png.length })
    const info = await p.ok('phone.uploadFinish', uploadId)
    expect(info).toMatchObject({ ref: expect.stringMatching(/^input:/), kind: 'image', bytes: png.length })
    expect(Buffer.from(t.added[0].png).equals(Buffer.from(png))).toBe(true)
    expect(readdirSync(partsDir(t.data))).toEqual([])
    expect(await p.fails('phone.uploadChunk', uploadId, png.length, b64(png))).toMatch(/not in progress/)
  })

  it('refuses bad sizes, a second upload per phone, and more than the limit overall', async () => {
    const t = await setup()
    const p = await t.paired()
    expect(await p.fails('phone.uploadStart', 0)).toMatch(/whole number/)
    expect(await p.fails('phone.uploadStart', PHONE_UPLOAD_MAX_BYTES + 1)).toMatch(/whole number/)
    expect(await p.fails('phone.uploadStart', 1.5)).toMatch(/whole number/)
    await p.ok('phone.uploadStart', 100)
    expect(await p.fails('phone.uploadStart', 100)).toMatch(/already sending/)
    const others: Phone[] = []
    for (let i = 1; i < PHONE_UPLOADS_MAX; i++) {
      const o = await t.paired(`Phone ${i}`)
      others.push(o)
      await o.ok('phone.uploadStart', 100)
    }
    const extra = await t.paired('One too many')
    expect(await extra.fails('phone.uploadStart', 100)).toMatch(/Too many/)
    expect(t.host.uploadCount()).toBe(PHONE_UPLOADS_MAX)
  })

  it('checks offsets, sizes, owner and finish', async () => {
    const t = await setup()
    const p = await t.paired()
    const q = await t.paired('Other')
    const png = fakePng(100)
    const { uploadId } = await p.ok<{ uploadId: string }>('phone.uploadStart', png.length)
    expect(await p.fails('phone.uploadChunk', uploadId, 5, b64(png.subarray(0, 10)))).toMatch(/start at byte 0/)
    expect(await p.fails('phone.uploadChunk', uploadId, 0, b64(fakePng(200)))).toMatch(/longer than its size/)
    expect(await p.fails('phone.uploadChunk', uploadId, 0, 'not base64!')).toMatch(/base64/)
    expect(await p.fails('phone.uploadChunk', uploadId, 0, 42)).toMatch(/base64/)
    expect(await p.fails('phone.uploadChunk', uploadId, 0, 'A'.repeat(Math.ceil(PHONE_CHUNK_BYTES / 3) * 4 + 8))).toMatch(/at most/)
    expect(await q.fails('phone.uploadChunk', uploadId, 0, b64(png))).toMatch(/not in progress/)
    expect(await q.fails('phone.uploadFinish', uploadId)).toMatch(/not in progress/)
    expect(await p.fails('phone.uploadChunk', 'not-an-id', 0, b64(png))).toMatch(/not valid/)
    await p.ok('phone.uploadChunk', uploadId, 0, b64(png.subarray(0, 50)))
    expect(await p.fails('phone.uploadFinish', uploadId)).toMatch(/Only 50 of/)
    await p.ok('phone.uploadCancel', uploadId)
    expect(t.host.uploadCount()).toBe(0)
    expect(readdirSync(partsDir(t.data))).toEqual([])
  })

  it('refuses a picture that is not a PNG and still deletes the temp file', async () => {
    const t = await setup()
    const p = await t.paired()
    const notPng = Buffer.from('GIF89a this is not a png at all')
    const { uploadId } = await p.ok<{ uploadId: string }>('phone.uploadStart', notPng.length)
    await p.ok('phone.uploadChunk', uploadId, 0, notPng.toString('base64'))
    expect(await p.fails('phone.uploadFinish', uploadId)).toMatch(/not a PNG/)
    expect(readdirSync(partsDir(t.data))).toEqual([])
    expect(t.host.uploadCount()).toBe(0)
  })

  it('drops the upload and its temp file when the phone disconnects', async () => {
    const t = await setup()
    const p = await t.paired()
    const { uploadId } = await p.ok<{ uploadId: string }>('phone.uploadStart', 1000)
    await p.ok('phone.uploadChunk', uploadId, 0, b64(fakePng(10)))
    expect(readdirSync(partsDir(t.data))).toHaveLength(1)
    p.ws.terminate()
    await until(() => t.host.uploadCount() === 0 && readdirSync(partsDir(t.data)).length === 0)
  })

  it('drops an upload that stays idle', async () => {
    const t = await setup({ uploadIdleMs: 80 })
    const p = await t.paired()
    await p.ok('phone.uploadStart', 1000)
    expect(t.host.uploadCount()).toBe(1)
    await until(() => t.host.uploadCount() === 0 && readdirSync(partsDir(t.data)).length === 0)
  })
})

describe('phone events', () => {
  it('sends jobs throttled, slim, and always the latest state last', async () => {
    const t = await setup({ jobsEventMs: 300 })
    const p = await t.paired()
    // one burst: the first is sent at once, the rest fold into one event with the latest state
    for (let i = 0; i < 10; i++) t.host.jobsChanged([makeJob(1, { state: 'running', finishedAt: undefined, progress: { value: i, max: 9 } })])
    await p.next((m) => m.t === 'event' && m.channel === 'jobs' && (m.payload as PhoneJob[])[0].progress?.value === 9, 3000)
    await wait(100)
    const all = p.all.map((r) => JSON.parse(r) as Msg).filter((m) => m.t === 'event' && m.channel === 'jobs')
    expect(all.map((m) => (m.payload as PhoneJob[])[0].progress)).toEqual([
      { value: 0, max: 9 },
      { value: 9, max: 9 }
    ])
    expect((all[1].payload as PhoneJob[])[0]).not.toHaveProperty('settings')
  })

  it('sends new gallery items as PhoneItems and servers as they are', async () => {
    const t = await setup()
    const p = await t.paired()
    t.host.libraryAdded([t.items[0]])
    const ev = await p.next((m) => m.t === 'event' && m.channel === 'libraryAdded')
    expect((ev.payload as PhoneItem[])[0]).toMatchObject({ id: 'j1-1', bytes: t.files['a.png'].length })
    t.host.serversChanged(t.scheduler.status() as never)
    const sv = await p.next((m) => m.t === 'event' && m.channel === 'servers')
    expect(sv.payload).toEqual(t.scheduler.status())
  })

  it('builds no events while no phone is connected', async () => {
    let built = 0
    const t = makeHost({ hasClients: () => false, jobsEventMs: 1 })
    cleanups.push(() => t.host.dispose())
    t.host.subscribe(() => built++)
    t.host.jobsChanged([makeJob(1)])
    t.host.libraryAdded([t.items[0]])
    await wait(30)
    expect(built).toBe(0)
  })
})

describe('nothing with a path reaches the phone', () => {
  const FORBIDDEN_KEYS = new Set(['sidecar', 'apiPrompt', 'url', 'promptId', 'wslComfyRoot', 'libraryDir', 'graph'])
  function walk(v: unknown, path: string[], problems: string[]): void {
    if (Array.isArray(v)) return v.forEach((x, i) => walk(x, [...path, String(i)], problems))
    if (v && typeof v === 'object') {
      for (const [k, x] of Object.entries(v)) {
        if (FORBIDDEN_KEYS.has(k)) problems.push(`${[...path, k].join('.')}`)
        // a gallery item's own 'file' (an absolute path) must never be sent; server-relative model and LoRA names may
        if (k === 'file' && 'id' in v) problems.push(`${[...path, k].join('.')}`)
        walk(x, [...path, k], problems)
      }
      return
    }
    if (typeof v === 'string' && (/(^|[^A-Za-z])[A-Za-z]:[\\/]/.test(v) || v.includes('\\\\') || v.includes('StudioPhoneLEAK'))) problems.push(`${path.join('.')}=${v.slice(0, 80)}`)
  }

  it('checks every answer, error and event of a busy session', async () => {
    const t = await setup({ jobsEventMs: 1 })
    const p = await t.paired()
    t.setJobs([
      makeJob(1, { state: 'failed', error: `Could not write ${join(t.libDir, 'x.png')}` }),
      makeJob(2, { state: 'waiting', finishedAt: undefined, waitReason: `Reading \\\\wsl.localhost\\Ubuntu\\home\\x` })
    ])
    const calls: [string, ...unknown[]][] = [
      ['app.version'],
      ['servers.status'],
      ['recipes.list'],
      ['recipes.check', 'krea2-t2i', 'int8', { diffusion: 'krea2/missing.safetensors' }],
      ['models.list', 'diffusion_models'],
      ['models.loras'],
      ['library.setRating', 'j2-1', 3],
      ['inputs.fromItem', 'j1-1'],
      ['phone.settings'],
      ['phone.servers'],
      ['phone.jobs'],
      ['phone.query', {}],
      ['phone.item', 'j4-1'],
      ['phone.thumb', 'j1-1'],
      ['phone.preview', 'j1-1'],
      ['phone.chunk', 'j1-1', 0],
      ['phone.chunk', 'j1-1', 99999],
      ['phone.chunk', 'nope', 0],
      ['library.setRating', 'nope', 3],
      ['phone.uploadFinish', '00000000-0000-4000-8000-000000000000'],
      ['settings.get']
    ]
    for (const [ch, ...args] of calls) await p.invoke(ch, ...args)
    t.host.jobsChanged(t.scheduler.list())
    t.host.libraryAdded(t.items)
    await p.next((m) => m.t === 'event' && m.channel === 'jobs')
    await p.next((m) => m.t === 'event' && m.channel === 'libraryAdded')
    const problems: string[] = []
    for (const raw of p.all) {
      expect(raw.includes(t.root), raw.slice(0, 120)).toBe(false)
      expect(raw.includes(t.root.replace(/\\/g, '\\\\')), raw.slice(0, 120)).toBe(false)
      expect(raw.includes(t.root.replace(/\\/g, '/')), raw.slice(0, 120)).toBe(false)
      walk(JSON.parse(raw), [], problems)
    }
    expect(problems).toEqual([])
    // the job error kept its sentence but not its path
    const jobs = p.all.map((r) => JSON.parse(r)).find((m) => m.t === 'event' && m.channel === 'jobs')!.payload as PhoneJob[]
    expect(jobs.find((j) => j.state === 'failed')!.error).toMatch(/^Could not write \(a file on the computer\)$/)
  })

  it('turns a file-system error (whose text names the path) into a plain sentence', async () => {
    const t = await setup()
    const p = await t.paired()
    // the file vanished after the library listed it
    rmSync(join(t.libDir, 'a.png'))
    const err = await p.fails('phone.chunk', 'j1-1', 0)
    expect(err).toBe('A file could not be read or written on the computer.')
  })
})

describe('phone settings', () => {
  function store() {
    const dir = mkdtempSync(join(tmpdir(), 'studio-phone-settings-'))
    const file = join(dir, 'settings.json')
    return { file, s: loadSettings(file, { defaultLibraryDir: join(dir, 'lib') }) }
  }

  it('keeps the pairing code out of every settings answer the window gets', async () => {
    const { file, s } = store()
    s.setPhone({ phoneEnabled: true, phoneToken: 'A'.repeat(43) })
    expect(JSON.parse(readFileSync(file, 'utf8')).phoneToken).toBe('A'.repeat(43))
    const h = createHandlers({
      settings: s,
      serversChanged: () => undefined,
      chooseDirectory: async () => join(tmpdir(), 'x'),
      inputs: {},
      library: { rebuild: async () => ({ items: 0, skipped: [] }) }
    } as unknown as IpcDeps)
    const answers = [h['settings.get'](), h['settings.set']({ theme: 'light' }), await h['settings.chooseLibraryDir']()]
    for (const a of answers) {
      const json = JSON.stringify(a)
      expect(json).not.toContain('phoneToken')
      expect(json).not.toContain('A'.repeat(43))
      expect(json).not.toContain('phoneEnabled')
    }
    for (const patch of [{ phoneToken: 'x' }, { phoneEnabled: false }, { phonePort: 9999 }]) expect(() => h['settings.set'](patch)).toThrow(/cannot be changed/)
    // a settings change from the window keeps the code
    expect(s.phone().phoneToken).toBe('A'.repeat(43))
    expect(loadSettings(file, { defaultLibraryDir: 'x' }).phone()).toMatchObject({ phoneEnabled: true, phoneToken: 'A'.repeat(43) })
  })

  it('fills phone defaults and refuses bad values', () => {
    const { s } = store()
    expect(s.phone()).toEqual({ phoneEnabled: false, phonePort: 7422, phoneToken: '', trayNoteShown: false })
    expect(s.setPhone({ phonePort: 80 }).phonePort).toBe(7422)
    expect(s.setPhone({ phonePort: 8123 }).phonePort).toBe(8123)
  })

  it('window phone calls check their arguments', async () => {
    const seen: unknown[] = []
    const h = phoneWindowHandlers({
      status: () => ({}) as never,
      setEnabled: async (v) => (seen.push(v), {}) as never,
      pairing: async () => ({}) as never,
      newToken: async () => ({}) as never,
      disconnect: (id) => void seen.push(id),
      setPort: async (n) => (seen.push(n), {}) as never
    })
    expect(() => h['phone.setEnabled']('yes')).toThrow()
    expect(() => h['phone.setPort'](80)).toThrow()
    expect(() => h['phone.setPort'](70000)).toThrow()
    expect(() => h['phone.setPort'](8000.5)).toThrow()
    expect(() => h['phone.disconnect']('../x')).toThrow()
    await h['phone.setEnabled'](true)
    await h['phone.setPort'](8000)
    h['phone.disconnect']('00000000-0000-4000-8000-000000000001')
    expect(seen).toEqual([true, 8000, '00000000-0000-4000-8000-000000000001'])
  })

  it('closing the window hides it only while phone access is on', () => {
    expect(shouldHideOnClose({ phoneEnabled: true, quitting: false, sessionEnding: false })).toBe(true)
    expect(shouldHideOnClose({ phoneEnabled: false, quitting: false, sessionEnding: false })).toBe(false)
    expect(shouldHideOnClose({ phoneEnabled: true, quitting: true, sessionEnding: false })).toBe(false)
    expect(shouldHideOnClose({ phoneEnabled: true, quitting: false, sessionEnding: true })).toBe(false)
  })
})

describe('phone access switch', () => {
  it('makes a code on first enable, pairs, and a new code disconnects paired phones', async () => {
    let s: PhoneAccessSettings = { phoneEnabled: false, phonePort: 0, phoneToken: '', trayNoteShown: false }
    const settings = { phone: () => ({ ...s }), setPhone: (p: Partial<PhoneAccessSettings>) => (s = { ...s, ...p }) }
    const h = makeHost()
    const statuses: string[] = []
    const access = new PhoneAccess({ settings, host: h.host, emit: (st) => statuses.push(st.state), addresses: () => ['127.0.0.1'], dnsName: async () => 'example-pc.tail0.ts.net' })
    cleanups.push(() => access.dispose(), () => h.host.dispose())
    expect(access.status()).toMatchObject({ enabled: false, state: 'off' })
    const on = await access.setEnabled(true)
    expect(on).toMatchObject({ enabled: true, state: 'on', addresses: ['127.0.0.1'], dnsName: 'example-pc.tail0.ts.net' })
    expect(s.phoneToken).toMatch(/^[A-Za-z0-9_-]{43}$/)
    const pairing = await access.pairing()
    expect(pairing).toMatchObject({ host: '127.0.0.1', token: s.phoneToken, name: 'example-pc' })
    expect(pairing.url.startsWith('rulzstudio://pair?')).toBe(true)
    expect(pairing.qrSvg).toContain('<svg')
    const phone = await Phone.connect(access.listeningPortNow!)
    phone.send({ t: 'hello', token: pairing.token, device: 'Pixel', protocol: PHONE_PROTOCOL })
    expect((await phone.next()).t).toBe('welcome')
    await until(() => access.clientCount() === 1)
    const fresh = await access.newToken()
    expect(fresh.token).not.toBe(pairing.token)
    // cut off at once (review fix 1), not after a close handshake
    expect(access.clientCount()).toBe(0)
    await phone.closed
    const off = await access.setEnabled(false)
    expect(off).toMatchObject({ enabled: false, state: 'off' })
    expect(statuses).toContain('starting')
    expect(existsSync(h.data)).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
// Review fixes (2026-12-13): each test failed on the first version
// ---------------------------------------------------------------------------------------------
describe('review fixes', () => {
  /** A phone host whose 'slow' calls wait until released, and whose 'big' and 'bigint' answers are odd. */
  function gatedHost() {
    const ran: string[] = []
    const gates: (() => void)[] = []
    const host: PhoneHost = {
      version: '0.7.0',
      name: 'test-pc',
      subscribe: () => () => undefined,
      invoke: async (_owner, channel) => {
        ran.push(channel)
        if (channel === 'slow') await new Promise<void>((r) => gates.push(r))
        if (channel === 'big') return 'x'.repeat(20 * 1024 * 1024)
        if (channel === 'bigint') return { n: 10n }
        return 'ok'
      }
    }
    return { host, ran, open: () => gates.splice(0).forEach((g) => g()) }
  }

  it('1. a new pairing code or Disconnect cuts the phone off at once, and nothing it sends after runs', async () => {
    const t = await setup()
    const p = await t.paired()
    const q = await t.paired('Other')
    t.server.setToken('a-brand-new-code')
    expect(t.server.clients()).toEqual([])
    p.send({ t: 'invoke', id: 'late', channel: 'queue.cancel', args: ['j1'] })
    await p.closed
    await q.closed
    await wait(100)
    expect(t.scheduler.cancel).not.toHaveBeenCalled()

    const r = await startServer(t.host, 'a-brand-new-code')
    cleanups.push(() => r.stop())
    const a = await r.paired()
    r.server.disconnect(r.server.clients()[0].id)
    expect(r.server.clients()).toEqual([])
    a.send({ t: 'invoke', id: 'late', channel: 'queue.cancel', args: ['j1'] })
    await a.closed
    await wait(100)
    expect(t.scheduler.cancel).not.toHaveBeenCalled()
  })

  it('2. a phone may have at most 8 requests running; one more is answered without running', async () => {
    const g = gatedHost()
    const s = await startServer(g.host)
    cleanups.push(() => s.stop())
    const p = await s.paired()
    const pending = Array.from({ length: MAX_IN_FLIGHT }, () => p.invoke('slow'))
    await until(() => g.ran.length === MAX_IN_FLIGHT)
    expect(await p.invoke('other')).toMatchObject({ ok: false, error: 'Too many requests at once.' })
    expect(g.ran).not.toContain('other')
    g.open()
    for (const r of await Promise.all(pending)) expect(r.ok).toBe(true)
    expect(await p.ok('other')).toBe('ok')
  })

  it('2. a phone that does not read its answers is dropped', async () => {
    const g = gatedHost()
    const s = await startServer(g.host)
    cleanups.push(() => s.stop())
    const p = await s.paired()
    p.ws.pause()
    for (let i = 0; i < 4; i++) p.send({ t: 'invoke', id: `b${i}`, channel: 'big', args: [] })
    await until(() => s.server.clients().length === 0, 8000)
  })

  it('3. a finishing upload keeps its slot until the input store has answered', async () => {
    const t = makeHost()
    cleanups.push(() => t.host.dispose())
    let answer!: () => void
    t.inputs.add.mockImplementationOnce(
      (png: Uint8Array, kind: InputInfo['kind']) =>
        new Promise<InputInfo>((r) => (answer = () => r({ ref: `input:${'c'.repeat(64)}`, kind, width: 1, height: 1, bytes: png.length })))
    )
    const png = fakePng(10)
    const { uploadId } = (await t.host.invoke('phone:a', 'phone.uploadStart', [png.length])) as { uploadId: string }
    await t.host.invoke('phone:a', 'phone.uploadChunk', [uploadId, 0, Buffer.from(png).toString('base64')])
    const finishing = t.host.invoke('phone:a', 'phone.uploadFinish', [uploadId])
    await until(() => t.inputs.add.mock.calls.length === 1)
    expect(t.host.uploadCount()).toBe(1)
    await expect(t.host.invoke('phone:a', 'phone.uploadStart', [10])).rejects.toThrow(/already sending/)
    answer()
    await finishing
    expect(t.host.uploadCount()).toBe(0)
  })

  it('4. takes every kind of path out of messages for the phone', () => {
    const cases = [
      'Could not open C:\\Program Files\\Comfy UI\\models\\x y.safetensors',
      'Bad file D:/My Pictures/a b.png',
      'At \\\\?\\C:\\Users\\me\\x.png',
      'Share \\\\server\\share\\some folder\\x.png',
      'Loaded file:///C:/Users/me/a%20b.png',
      'Missing /home/jeff/ComfyUI/models/loras/a.safetensors',
      'In /mnt/c/Users/me/x.png and /root/x and /Users/me/x and /tmp/x and /opt/x and /usr/x and /var/x and /workspace/x'
    ]
    for (const c of cases) {
      const out = scrubPaths(c)
      expect(out, c).toContain('(a file on the computer)')
      expect(out, c).not.toMatch(/Program Files|Comfy UI|My Pictures|Users|home|jeff|server|share|mnt|root|workspace|tmp|opt|usr|var\b/)
    }
    // not paths: kept
    expect(scrubPaths('Waiting for 11.3 GiB on 5060 Ti (:8188), http://127.0.0.1:8188/prompt')).toBe('Waiting for 11.3 GiB on 5060 Ti (:8188), http://127.0.0.1:8188/prompt')
    expect(scrubPaths("Could not write 'C:\\a b\\c.png' now")).toBe("Could not write '(a file on the computer)' now")
  })

  it('4. scrubs server errors (answer and event) and recipe check values', async () => {
    const t = await setup()
    const p = await t.paired()
    const status = [{ id: 'launcher:5060', online: false, error: 'Cannot read /home/jeff/ComfyUI/user/x.json', checkedAt: 1, queueRunning: 0, queuePending: 0, studioRunning: 0, studioPending: 0, otherJobs: 0 }]
    t.scheduler.status = () => status
    const answer = await p.ok<{ error: string }[]>('servers.status')
    expect(answer[0].error).toBe('Cannot read (a file on the computer)')
    t.host.serversChanged(status as never)
    const ev = await p.next((m) => m.t === 'event' && m.channel === 'servers')
    expect((ev.payload as { error: string }[])[0].error).toBe('Cannot read (a file on the computer)')
    t.models.check.mockResolvedValueOnce([
      { serverId: 'launcher:5060', ok: false, missingNodes: [], missingModels: [], badValues: [{ node: '1', input: 'image', value: 'C:\\Users\\me\\pic.png', reason: 'Not found in /mnt/c/x' }] }
    ])
    const checks = await p.ok<{ badValues: { value: string; reason: string }[] }[]>('recipes.check', 'krea2-t2i', 'int8', {})
    expect(checks[0].badValues[0]).toMatchObject({ value: '(a file on the computer)', reason: 'Not found in (a file on the computer)' })
  })

  it('7. an answer that cannot be turned into JSON becomes a plain error', async () => {
    const g = gatedHost()
    const s = await startServer(g.host)
    cleanups.push(() => s.stop())
    const p = await s.paired()
    expect(await p.invoke('bigint')).toMatchObject({ ok: false, error: 'The answer could not be sent.' })
    expect(await p.ok('other')).toBe('ok')
  })

  it('8. disconnected phones are not remembered forever', async () => {
    const t = makeHost()
    cleanups.push(() => t.host.dispose())
    for (let i = 0; i < 200; i++) await t.host.release!(`phone:${i}`)
    expect(t.host.closedCount()).toBe(0)
    // one that disconnects while a request runs is refused until that request ends, then forgotten
    let answer!: () => void
    t.inputs.add.mockImplementationOnce(() => new Promise<InputInfo>((r) => (answer = () => r({ ref: `input:${'d'.repeat(64)}`, kind: 'image', width: 1, height: 1, bytes: 9 }))))
    const png = fakePng(1)
    const { uploadId } = (await t.host.invoke('phone:x', 'phone.uploadStart', [png.length])) as { uploadId: string }
    await t.host.invoke('phone:x', 'phone.uploadChunk', [uploadId, 0, Buffer.from(png).toString('base64')])
    const running = t.host.invoke('phone:x', 'phone.uploadFinish', [uploadId])
    await until(() => t.inputs.add.mock.calls.length === 1)
    await t.host.release!('phone:x')
    expect(t.host.closedCount()).toBe(1)
    await expect(t.host.invoke('phone:x', 'phone.jobs', [])).rejects.toThrow(/disconnected/)
    answer()
    await running
    expect(t.host.closedCount()).toBe(0)
    expect(t.host.uploadCount()).toBe(0)
  })

  it('9. sends whole batches: a long batch keeps its early jobs when 100 newer ones finished', () => {
    const batch = Array.from({ length: 64 }, (_, i) =>
      makeJob(500 + i, {
        batchId: 'long',
        index: i,
        createdAt: 100,
        state: i < 10 ? 'done' : i < 63 ? 'done' : 'running',
        finishedAt: i < 10 ? 200 + i : i < 63 ? 50_000 + i : undefined
      })
    )
    const newer = Array.from({ length: 100 }, (_, i) => makeJob(i, { batchId: `n${i}`, createdAt: 300 + i, finishedAt: 10_000 + i }))
    const out = phoneJobs([...batch, ...newer])
    expect(out.filter((j) => j.batchId === 'long')).toHaveLength(64)
    for (let i = 1; i < out.length; i++) expect(out[i - 1].createdAt).toBeGreaterThanOrEqual(out[i].createdAt)
    const long = out.filter((j) => j.batchId === 'long').map((j) => j.index)
    expect(long).toEqual([...long].sort((a, b) => a - b))
  })
})

describe('review fixes, round 2', () => {
  /** A gate: entered() resolves when someone waits on it; open() lets them all go. */
  function gate() {
    let opened = false
    let release: () => void = () => undefined
    const shut = new Promise<void>((r) => (release = r))
    let waiting = 0
    return {
      wait: async (): Promise<void> => {
        waiting++
        if (!opened) await shut
      },
      waiting: () => waiting,
      open: () => {
        opened = true
        release()
      }
    }
  }

  it('1. logoff saves the queue and quits once, even when the stop throws', () => {
    const calls: string[] = []
    onSessionEnd({ markEnding: () => calls.push('mark'), stopScheduler: () => calls.push('stop'), quit: () => calls.push('quit') })
    expect(calls).toEqual(['mark', 'stop', 'quit'])
    const calls2: string[] = []
    expect(() =>
      onSessionEnd({
        markEnding: () => calls2.push('mark'),
        stopScheduler: () => {
          throw new Error('disk gone')
        },
        quit: () => calls2.push('quit')
      })
    ).toThrow('disk gone')
    expect(calls2).toEqual(['mark', 'quit'])
  })

  it('2. at most 2 pictures are made at once over all phones; a gone phone\'s waiting ones never run', async () => {
    const g = gate()
    let active = 0
    let most = 0
    const ran: string[] = []
    const t = makeHost({
      makeThumbnail: async (src, dest) => {
        ran.push(dest)
        active++
        most = Math.max(most, active)
        await g.wait()
        copyFileSync(src, dest)
        active--
      }
    })
    cleanups.push(() => t.host.dispose())
    const base = t.items[0]
    for (let i = 1; i <= 8; i++) t.items.push({ ...base, id: `p${i}-1` })
    const a = [1, 2, 3, 4].map((i) => t.host.invoke('phone:A', 'phone.preview', [`p${i}-1`]).catch((e: Error) => e))
    const b = [5, 6, 7, 8].map((i) => t.host.invoke('phone:B', 'phone.preview', [`p${i}-1`]).catch((e: Error) => e))
    await until(() => g.waiting() === 2)
    await wait(50)
    expect(active).toBe(2)
    await t.host.release!('phone:A') // A's waiting p3, p4 are dropped
    g.open()
    const results = await Promise.all([...a, ...b])
    expect(most).toBe(2)
    expect(ran.some((p) => /p[34]-1/.test(p))).toBe(false)
    expect(ran.filter((p) => /p[5-8]-1/.test(p))).toHaveLength(4)
    expect(results.slice(2, 4).every((r) => r instanceof Error)).toBe(true)
    expect(results.slice(4).every((r) => typeof r === 'string')).toBe(true)
  })

  it('3. a phone that leaves during a held piece write leaves no .part file', async () => {
    const g = gate()
    const t = makeHost({ uploadHooks: { beforeWrite: g.wait } })
    cleanups.push(() => t.host.dispose())
    const png = fakePng(100)
    const { uploadId } = (await t.host.invoke('phone:a', 'phone.uploadStart', [png.length])) as { uploadId: string }
    const piece = t.host.invoke('phone:a', 'phone.uploadChunk', [uploadId, 0, Buffer.from(png).toString('base64')]).catch((e: Error) => e)
    await until(() => g.waiting() === 1)
    const left = t.host.release!('phone:a')
    g.open()
    await left
    await piece
    await until(() => t.host.uploadCount() === 0)
    expect(readdirSync(join(t.data, 'phone-uploads'))).toEqual([])
  })

  it('3. a cancel during a held finish read stores nothing and the finish fails', async () => {
    const g = gate()
    const t = makeHost({ uploadHooks: { beforeRead: g.wait } })
    cleanups.push(() => t.host.dispose())
    const png = fakePng(100)
    const { uploadId } = (await t.host.invoke('phone:a', 'phone.uploadStart', [png.length])) as { uploadId: string }
    await t.host.invoke('phone:a', 'phone.uploadChunk', [uploadId, 0, Buffer.from(png).toString('base64')])
    const finish = t.host.invoke('phone:a', 'phone.uploadFinish', [uploadId]).catch((e: Error) => e)
    await until(() => g.waiting() === 1)
    const cancel = t.host.invoke('phone:a', 'phone.uploadCancel', [uploadId])
    await wait(20)
    g.open()
    const r = await finish
    await cancel
    expect(r).toBeInstanceOf(Error)
    expect((r as Error).message).toMatch(/cancelled/)
    expect(t.inputs.add).not.toHaveBeenCalled()
    expect(t.added).toHaveLength(0)
    expect(t.host.uploadCount()).toBe(0)
    expect(readdirSync(join(t.data, 'phone-uploads'))).toEqual([])
  })

  it('4. the listening socket has connection and time limits, and an idle raw socket is closed', async () => {
    const h = makeHost()
    cleanups.push(() => h.host.dispose())
    const normal = new PhoneServer(h.host, () => undefined)
    await normal.listen(['127.0.0.1'], 0, 'code')
    cleanups.push(() => normal.close())
    expect(normal.httpLimits()).toEqual([HTTP_LIMITS])
    expect(HTTP_LIMITS.maxConnections).toBe(32)
    expect(HTTP_LIMITS.headersTimeoutMs).toBeLessThanOrEqual(10_000)

    const short = new PhoneServer(h.host, () => undefined, { maxConnections: 32, headersTimeoutMs: 300, requestTimeoutMs: 300, keepAliveTimeoutMs: 100 })
    await short.listen(['127.0.0.1'], 0, 'code')
    cleanups.push(() => short.close())
    const { connect } = await import('node:net')
    const start = Date.now()
    const got: string[] = []
    let closedAt = 0
    await new Promise<void>((done) => {
      const sock = connect(short.port!, '127.0.0.1', () => sock.write('GET / HTTP/1.1\r\nHost: x\r\n')) // headers never finished
      sock.on('data', (d) => got.push(String(d)))
      sock.on('error', () => undefined)
      sock.on('close', () => {
        closedAt = Date.now()
        done()
      })
      setTimeout(done, 3000)
    })
    expect(closedAt, 'the idle socket was not closed').toBeGreaterThan(0)
    expect(closedAt - start).toBeLessThan(3000)
    expect(got.join('')).toMatch(/^HTTP\/1\.1 408/)
  })

  it('5. hand-added servers reach the phone only by an opaque id and their name, never their address', async () => {
    const t = await setup()
    const p = await t.paired()
    const opaque = opaqueServerId('manual:http://10.0.0.2:8188')
    t.setJobs([
      makeJob(1, { state: 'waiting', finishedAt: undefined, serverId: 'manual:http://10.0.0.2:8188', waitReason: 'Waiting for http://10.0.0.2:8188 to answer' }),
      makeJob(2, { state: 'failed', serverId: 'manual:http://10.0.0.2:8188', error: 'ComfyUI at 10.0.0.2:8188 refused the prompt' })
    ])
    const jobs = await p.ok<{ serverId?: string; waitReason?: string; error?: string }[]>('phone.jobs')
    expect(jobs.map((j) => j.serverId)).toEqual([opaque, opaque])
    expect(jobs.find((j) => j.waitReason)?.waitReason).toBe('Waiting for Other to answer')
    expect(jobs.find((j) => j.error)?.error).toBe('ComfyUI at Other refused the prompt')
    const raw = p.all.join('\n')
    expect(raw).not.toContain('10.0.0.2')
  })

  it('5. a job the phone submits with the opaque id reaches the scheduler with the real id', async () => {
    const t = await setup()
    const p = await t.paired()
    const opaque = opaqueServerId('manual:http://10.0.0.2:8188')
    const req = { settings: settingsOf('a dog', 3), count: 1, seedMode: 'fixed', gpu: opaque }
    await p.ok('queue.submit', req)
    expect(t.scheduler.submit).toHaveBeenCalledTimes(1)
    const sent = (t.scheduler.submit.mock.calls[0] as unknown[])[0] as { gpu: string }
    expect(sent.gpu).toBe('manual:http://10.0.0.2:8188')
    expect(await p.fails('queue.submit', { ...req, gpu: 'manual:000000000000' })).toMatch(/not in the list/)
    // launcher ids and 'both' pass as they are
    await p.ok('queue.submit', { ...req, gpu: 'both' })
    expect(((t.scheduler.submit.mock.calls[1] as unknown[])[0] as { gpu: string }).gpu).toBe('both')
  })
})

describe('review fixes, round 3', () => {
  it('1. gallery items carry the same opaque server id as phone.servers', async () => {
    const t = await setup()
    const it0 = t.items[0]
    it0.server = { ...it0.server, id: 'manual:http://10.0.0.2:8188', name: 'Other' }
    const p = await t.paired()
    const opaque = opaqueServerId('manual:http://10.0.0.2:8188')
    const page = await p.ok<{ items: { id: string; serverId: string; serverName: string }[] }>('phone.query', {})
    expect(page.items.find((i) => i.id === it0.id)).toMatchObject({ serverId: opaque, serverName: 'Other' })
    expect((await p.ok<{ serverId: string }>('phone.item', it0.id)).serverId).toBe(opaque)
    expect((await p.ok<{ serverId: string }>('library.setRating', it0.id, 3)).serverId).toBe(opaque)
    const ids = (await p.ok<{ id: string }[]>('phone.servers')).map((s) => s.id)
    expect(ids).toContain(opaque)
    t.host.libraryAdded([it0])
    const ev = await p.next((m) => m.t === 'event' && m.channel === 'libraryAdded')
    expect(JSON.stringify(ev)).toContain(opaque)
    expect(p.all.join('\n')).not.toContain('10.0.0.2')
  })

  it('2. a cancel once the input store has the picture says it is too late', async () => {
    const t = makeHost()
    cleanups.push(() => t.host.dispose())
    let answer!: () => void
    t.inputs.add.mockImplementationOnce(() => new Promise<InputInfo>((r) => (answer = () => r({ ref: `input:${'e'.repeat(64)}`, kind: 'image', width: 1, height: 1, bytes: 9 }))))
    const png = fakePng(10)
    const { uploadId } = (await t.host.invoke('phone:a', 'phone.uploadStart', [png.length])) as { uploadId: string }
    await t.host.invoke('phone:a', 'phone.uploadChunk', [uploadId, 0, Buffer.from(png).toString('base64')])
    const finish = t.host.invoke('phone:a', 'phone.uploadFinish', [uploadId])
    await until(() => t.inputs.add.mock.calls.length === 1)
    await expect(t.host.invoke('phone:a', 'phone.uploadCancel', [uploadId])).rejects.toThrow('The picture is already being stored.')
    answer()
    expect(await finish).toMatchObject({ ref: `input:${'e'.repeat(64)}` })
    expect(t.host.uploadCount()).toBe(0)
  })

  it('3. takes any absolute POSIX path out, but not URLs or fractions', () => {
    const F = '(a file on the computer)'
    expect(scrubPaths('missing /data/models/x.safetensors')).toBe(`missing ${F}`)
    expect(scrubPaths('read "/etc/passwd" failed')).toBe(`read "${F}" failed`)
    expect(scrubPaths('(/srv/comfy/out.png)')).toBe(`(${F}`)
    expect(scrubPaths('dir=/srv/x/y')).toBe(`dir=${F}`)
    expect(scrubPaths('file:/srv/a/b')).toBe(`file:${F}`)
    expect(scrubPaths('/opt2/thing/z')).toBe(F)
    for (const keep of [
      'see http://example.com/a/b for help',
      'https://huggingface.co/org/model/resolve/main/x.safetensors',
      'step 1/2 done, 3/4 of the way',
      'CFG 4.5 and/or LoRA',
      'Out of memory: 12/16 GB used',
      'a plain sentence with no paths.'
    ]) expect(scrubPaths(keep)).toBe(keep)
  })

  it('4. addresses of servers no longer in the list become "a server"; public names stay', () => {
    const cases: [string, string][] = [
      ['ComfyUI at http://10.0.0.9:8188 did not answer', 'ComfyUI at a server did not answer'],
      ['ComfyUI at http://localhost:8190/prompt failed', 'ComfyUI at a server/prompt failed'],
      ['ws://box.tail1234.ts.net:8188/ws closed', 'a server/ws closed'],
      ['https://gpubox:8188 refused', 'a server refused'],
      ['http://[fd7a:115c::5]:8188 timed out', 'a server timed out'],
      ['connect ECONNREFUSED 192.168.1.20:8188', 'connect ECONNREFUSED a server'],
      ['download from https://huggingface.co/x/y failed', 'download from https://huggingface.co/x/y failed'],
      ['version 1.2.3.4 is fine', 'version 1.2.3.4 is fine']
    ]
    for (const [inp, out] of cases) expect(scrubAddresses(inp)).toBe(out)
    // through the phone's view too, with the known server still named
    const v = serverView([{ id: 'manual:http://10.0.0.2:8188', name: 'Other', url: 'http://10.0.0.2:8188', source: 'manual', enabled: true }])
    expect(v.text('http://10.0.0.2:8188 and http://10.0.0.3:8188')).toBe('Other and a server')
  })
})

describe('phone: extending a clip is for the computer', () => {
  const EXT = { id: 'minimax-h3-video-extend', version: 1, family: 'minimax-h3-video', label: 'MiniMax H3 video (extend a clip)', task: 'extend-video', params: [], modelSlots: [], variants: [], sizes: [], graph: {} }
  const refused = /only be extended on the computer/

  it('leaves the extend recipe out of its list, and refuses to check or queue it, or any job that carries a clip', async () => {
    const t = await setup({ extraRecipes: [EXT] })
    const p = await t.paired()
    const list = await p.ok<{ id: string }[]>('recipes.list')
    expect(list.map((r) => r.id)).toEqual(['krea2-t2i'])
    expect(await p.fails('recipes.check', 'minimax-h3-video-extend', 'default', {})).toMatch(refused)
    const clip = `clip:${'c'.repeat(64)}`
    const req = { settings: { ...settingsOf('x', 1), recipeId: 'minimax-h3-video-extend' }, count: 1, seedMode: 'fixed', gpu: 'both' }
    expect(await p.fails('queue.submit', req)).toMatch(refused)
    const other = { ...req, settings: { ...settingsOf('x', 1), values: { prompt: 'x', seed: 1, clip } } }
    expect(await p.fails('queue.submit', other)).toMatch(refused)
    expect(t.scheduler.submit).not.toHaveBeenCalled()
    // an ordinary job still goes through
    await p.ok('queue.submit', { settings: { ...settingsOf('x', 1), values: { prompt: 'x', seed: 1, clip: '' } }, count: 1, seedMode: 'fixed', gpu: 'both' })
    expect(t.scheduler.submit).toHaveBeenCalledTimes(1)
  })

  it('has no channel for the clip store', () => {
    for (const c of ['inputs.clipFromItem', 'inputs.clipInfo']) expect(PHONE_INVOKE.has(c)).toBe(false)
  })
})

describe('phone: data use', () => {
  it('sends a long job list compressed, and it arrives whole', async () => {
    const t = await setup()
    const p = await t.paired()
    const socket = (p.ws as unknown as { _socket: { bytesRead: number } })._socket
    const before = socket.bytesRead
    t.host.jobsChanged(Array.from({ length: 100 }, (_, i) => makeJob(i)))
    const ev = await p.next((m) => m.t === 'event' && m.channel === 'jobs')
    expect(ev.payload).toHaveLength(100)
    const text = p.all.find((r) => r.includes('"jobs"'))!.length
    const sent = socket.bytesRead - before
    expect(text).toBeGreaterThan(20_000)
    expect(sent).toBeLessThan(text / 5)
  })
})
