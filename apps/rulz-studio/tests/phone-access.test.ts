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
import { createStudioPhoneHost, phoneJobs, type PhoneHostDeps } from '../src/main/phone/host'
import { originAllowed, PhoneServer } from '../src/main/phone/server'
import { phoneWindowHandlers, shouldHideOnClose } from '../src/main/phone/window'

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
function makeHost(opts: Partial<PhoneHostDeps> & { bigBytes?: number } = {}) {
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
      check: vi.fn(async () => [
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
    expect(originAllowed('https://localhost:8080')).toBe(true)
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
      { id: 'manual:http://10.0.0.2:8188', name: 'Other', enabled: false }
    ])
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
    expect(await phone.closed).toBe(4001)
    const off = await access.setEnabled(false)
    expect(off).toMatchObject({ enabled: false, state: 'off' })
    expect(statuses).toContain('starting')
    expect(existsSync(h.data)).toBe(true)
  })
})
