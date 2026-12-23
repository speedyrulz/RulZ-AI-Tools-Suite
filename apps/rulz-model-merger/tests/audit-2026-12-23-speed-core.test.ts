// Speed audit of 2026-12-23, main process: the shared /object_info cache, the copy to another drive, the folder walk,
// the header a finished merge kept, and what the installer packs.
import { mkdirSync, mkdtempSync, promises, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridRequest } from '@shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import { DEFAULT_SETTINGS } from '@shared/types'
import type { ComfyEventHandlers } from '../src/main/comfy/client'
import { ObjectInfoCache } from '../src/main/comfy/objectInfoCache'
import { GridService, type GridClient } from '../src/main/grid/service'
import { moveNoOverwrite } from '../src/main/merge/modelFiles'
import { MergeRunner, type MergeClient, type MergeConnection } from '../src/main/merge/runner'
import { walkFiles } from '../src/main/win/walk'

const headers = vi.hoisted(() => ({ byName: new Map<string, unknown>() }))
vi.mock('../src/main/models/safetensors', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../src/main/models/safetensors')>()),
  readSafetensorsHeader: async (p: string) => {
    const h = headers.byName.get(p.split(/[\\/]/).pop() ?? '')
    if (!h) throw new Error(`no such file ${p}`)
    return h
  }
}))

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-speed-'))
  headers.byName.clear()
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

type Info = Record<string, unknown>
const URL_A = 'http://127.0.0.1:8288'

/** A server whose /object_info answers are given by hand, in any order. */
function manual() {
  const calls: Array<{ resolve: (i: Info) => void; reject: (e: Error) => void }> = []
  return { calls, client: { objectInfo: () => new Promise<Info>((resolve, reject) => calls.push({ resolve, reject })) } }
}

describe('ObjectInfoCache', () => {
  it('two gets at the same time make one request, and a later one none until the time is over', async () => {
    const { calls, client } = manual()
    let now = 0
    const c = new ObjectInfoCache({ ttlMs: 100, now: () => now })
    expect(c.has(URL_A)).toBe(false)
    const both = Promise.all([c.get(URL_A, client), c.get(URL_A, client)])
    // Joining a request counts as cached: the answer can miss a file added since it was asked.
    expect(c.has(URL_A)).toBe(true)
    expect(c.has('http://other')).toBe(false)
    const info = { x: 1 }
    calls[0].resolve(info)
    expect(await both).toEqual([info, info])
    now = 99
    expect(await c.get(URL_A, client)).toBe(info)
    expect(calls).toHaveLength(1)
    now = 100
    expect(c.has(URL_A)).toBe(false)
    void c.get(URL_A, client)
    expect(calls).toHaveLength(2)
  })

  it('a fresh get never joins an older request, and the older answer does not replace the newer one', async () => {
    const { calls, client } = manual()
    const c = new ObjectInfoCache()
    const old = c.get(URL_A, client)
    const fresh = c.get(URL_A, client, true)
    expect(calls).toHaveLength(2)
    calls[1].resolve({ v: 'new' })
    expect(await fresh).toEqual({ v: 'new' })
    calls[0].resolve({ v: 'old' })
    expect(await old).toEqual({ v: 'old' })
    expect(await c.get(URL_A, client)).toEqual({ v: 'new' })
    expect(calls).toHaveLength(2)
  })

  it('clear() during a request: its answer is not kept, and nobody joins it any more', async () => {
    const { calls, client } = manual()
    const c = new ObjectInfoCache()
    const first = c.get(URL_A, client)
    c.clear()
    expect(c.has(URL_A)).toBe(false)
    const second = c.get(URL_A, client)
    expect(calls).toHaveLength(2)
    calls[0].resolve({ v: 'before' })
    expect(await first).toEqual({ v: 'before' })
    calls[1].resolve({ v: 'after' })
    await second
    expect(await c.get(URL_A, client)).toEqual({ v: 'after' })
  })

  it('a failed request is not kept: the next get asks again', async () => {
    const { calls, client } = manual()
    const c = new ObjectInfoCache()
    const both = Promise.allSettled([c.get(URL_A, client), c.get(URL_A, client)])
    calls[0].reject(new Error('down'))
    expect((await both).map((r) => r.status)).toEqual(['rejected', 'rejected'])
    expect(c.has(URL_A)).toBe(false)
    const again = c.get(URL_A, client)
    calls[1].resolve({ ok: true })
    expect(await again).toEqual({ ok: true })
  })
})

const nodes = (files: string[]): Info => ({
  UNETLoader: { input: { required: { unet_name: [files] } } },
  ModelSave: {},
  ModelMergeSimple: {}
})
const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'merged' }
const template = {
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '7': { class_type: 'CLIPTextEncode', inputs: { text: 'no', clip: ['34', 0] } },
  '8': { class_type: 'VAEDecode', inputs: { samples: ['31', 0], vae: ['32', 0] } },
  '9': { class_type: 'SaveImage', inputs: { filename_prefix: 'f', images: ['8', 0] } },
  '23': { class_type: 'CLIPTextEncode', inputs: { text: 'yes', clip: ['34', 0] } },
  '24': { class_type: 'EmptyLatentImage', inputs: { width: 64, height: 64, batch_size: 1 } },
  '31': { class_type: 'KSampler', inputs: { seed: 1, steps: 20, model: ['1', 0], positive: ['23', 0], negative: ['7', 0], latent_image: ['24', 0] } },
  '32': { class_type: 'VAELoader', inputs: { vae_name: 'v.safetensors' } },
  '34': { class_type: 'DualCLIPLoader', inputs: { clip_name1: 'a', clip_name2: 'b' } }
}

/** A server that answers `lists` in turn (the last one again and again) and never finishes a prompt by itself. */
function fakeServer(lists: Info[]) {
  const f = { infoCalls: 0, handlers: null as ComfyEventHandlers | null }
  const client = {
    objectInfo: async () => lists[Math.min(f.infoCalls++, lists.length - 1)],
    queuePrompt: async () => ({ promptId: 'p1', number: 1 }),
    history: async () => null,
    queue: async () => ({ running: [], pending: ['p1'] }),
    deletePending: async () => undefined,
    interrupt: async () => undefined,
    viewImage: async () => Buffer.from('PNG'),
    openEvents: (_id: string, h: ComfyEventHandlers) => {
      f.handlers = h
      return { close: () => undefined }
    }
  }
  return Object.assign(f, { client: client as unknown as MergeClient & GridClient })
}
const conn = (own: boolean): MergeConnection => ({ url: URL_A, reachable: true, own, sharedQueueAccepted: true, version: '0.46.0' })

function services(server: ReturnType<typeof fakeServer>, objectInfoCache: ObjectInfoCache): { runner: MergeRunner; grids: GridService; request: GridRequest } {
  const templatePath = join(dir, 'tpl.json')
  writeFileSync(templatePath, JSON.stringify(template))
  return {
    runner: new MergeRunner({
      client: () => server.client,
      getConnection: async () => conn(false),
      getOwnRecord: () => null,
      ownSettings: () => DEFAULT_SETTINGS.ownServer,
      appVersion: '0',
      newId: () => 'job-1',
      pollMs: 3_600_000,
      objectInfoCache
    }),
    grids: new GridService({
      client: () => server.client,
      getConnection: async () => conn(false),
      appVersion: '0',
      gridsDir: join(dir, 'grids'),
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: async () => undefined,
      openPath: async () => undefined,
      newId: () => 'g1',
      pollMs: 5,
      historyRetryMs: 1,
      objectInfoCache
    }),
    request: {
      recipe,
      axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] },
      prompts: ['one'],
      seed: 5,
      templatePath
    }
  }
}
const inspectRequest = { kind: 'diffusion' as const, mode: 'weighted' as const, a: 'a.safetensors', b: 'b.safetensors', c: null, loras: [] }

describe('the node lists are downloaded once for the pages, a merge and a sweep', () => {
  it('capabilities, merge check, merge start and sweep start share one request', async () => {
    const server = fakeServer([nodes(['a.safetensors', 'b.safetensors'])])
    const cache = new ObjectInfoCache()
    const { runner, grids, request } = services(server, cache)
    await cache.get(URL_A, server.client, true) // comfy:capabilities
    await runner.inspect(inspectRequest)
    const merge = await runner.start(recipe)
    const grid = await grids.start(request)
    expect(server.infoCalls).toBe(1)
    await runner.cancel(merge.id).catch(() => undefined)
    await grids.cancel(grid.id).catch(() => undefined)
  })

  it('a file added after the capabilities were read is still found by a merge', async () => {
    const server = fakeServer([nodes(['a.safetensors']), nodes(['a.safetensors', 'b.safetensors'])])
    const cache = new ObjectInfoCache()
    const { runner } = services(server, cache)
    await cache.get(URL_A, server.client, true)
    const job = await runner.start(recipe)
    expect(job.status).toBe('queued')
    expect(server.infoCalls).toBe(2)
    await runner.cancel(job.id).catch(() => undefined)
  })

  it('and by a sweep, also when the sweep joined the request that was under way', async () => {
    const server = fakeServer([nodes(['a.safetensors']), nodes(['a.safetensors', 'b.safetensors'])])
    const cache = new ObjectInfoCache()
    const { grids, request } = services(server, cache)
    let answer = (): void => undefined
    const slow = { objectInfo: () => new Promise<Info>((r) => (answer = () => r(nodes(['a.safetensors'])))) }
    server.infoCalls = 1 // the slow request is the first one
    const caps = cache.get(URL_A, slow, true)
    const started = grids.start(request)
    // Held back long enough for the sweep to read its template and join.
    await new Promise((r) => setTimeout(r, 100))
    expect(server.infoCalls).toBe(1)
    answer()
    await caps
    const job = await started
    expect(server.infoCalls).toBe(2)
    await grids.cancel(job.id).catch(() => undefined)
  })
})

describe('a finished merge lets go of model A’s header', () => {
  const hdr = (keys: string[], metadata: Record<string, string> = {}): unknown => ({
    tensors: Object.fromEntries(keys.map((k) => [k, { dtype: 'BF16', shape: [1], offsets: [0, 2] }])),
    metadata,
    headerBytes: 100,
    fileBytes: 1000,
    headerSha256: 'sha'
  })
  const keys = ['diffusion_model.x.weight', 'diffusion_model.y.weight']
  const setup = () => {
    headers.byName.set('a.safetensors', hdr(keys))
    headers.byName.set('b.safetensors', hdr(keys))
    headers.byName.set('merged_00001_.safetensors', hdr(['diffusion_model.x.weight', 'diffusion_model.z.weight'], { modelmerger_recipe: JSON.stringify({ jobId: 'job-1' }) }))
    const server = fakeServer([nodes(['a.safetensors', 'b.safetensors'])])
    const f = { server, saved: false, hold: null as Promise<void> | null }
    const runner = new MergeRunner({
      client: () => server.client,
      getConnection: async () => conn(true),
      getOwnRecord: () => ({ baseDir: 'C:\\base' }),
      ownSettings: () => DEFAULT_SETTINGS.ownServer,
      appVersion: '0',
      newId: () => 'job-1',
      writeText: async () => undefined,
      pollMs: 3_600_000,
      findRetryMs: 1,
      files: {
        resolveModelsDir: async () => 'C:\\models',
        freeMemoryBytes: async () => null,
        listOutputCandidates: async () => {
          if (!f.saved) return []
          await f.hold
          return [{ name: 'merged_00001_.safetensors', path: 'C:\\base\\output\\diffusion_models\\merged_00001_.safetensors', sizeBytes: 1000, mtime: 1 }]
        }
      }
    })
    const kept = (): unknown => (runner as unknown as { list: Array<{ aHeader: unknown }> }).list[0].aHeader
    return { f, runner, kept }
  }

  it('after the saved file was compared with it', async () => {
    const { f, runner, kept } = setup()
    await runner.start(recipe)
    expect(kept()).not.toBeNull()
    f.saved = true
    f.server.handlers!.onSuccess!('p1')
    await vi.waitFor(() => expect(runner.jobs()[0].status).toBe('done'))
    expect(runner.jobs()[0].output!.verify).toMatchObject({ ok: false, missingKeys: 1, extraKeys: 1 })
    expect(kept()).toBeNull()
  })

  it('a merge cancelled while its file is being checked stays cancelled', async () => {
    const { f, runner, kept } = setup()
    await runner.start(recipe)
    let release = (): void => undefined
    f.hold = new Promise((r) => (release = r))
    f.saved = true
    f.server.handlers!.onSuccess!('p1')
    await vi.waitFor(() => expect(runner.jobs()[0].status).toBe('verifying'))
    await runner.cancel('job-1')
    const status = runner.jobs()[0].status
    release()
    await new Promise((r) => setTimeout(r, 20))
    expect(status).toBe('cancelled')
    expect(runner.jobs()[0]).toMatchObject({ status: 'cancelled', output: null, error: null })
    expect(kept()).toBeNull()
  })
})

describe('the copy to another drive', () => {
  it('is byte for byte the same for a size that is no multiple of the chunk', async () => {
    const src = join(dir, 'src', 'm_00001_.safetensors')
    const dst = join(dir, 'dst')
    mkdirSync(join(dir, 'src'))
    mkdirSync(dst)
    const data = Buffer.alloc(9 * 1024 * 1024 + 12_345)
    for (let i = 0; i + 4 <= data.length; i += 4) data.writeUInt32LE(Math.imul(i, 2654435761) >>> 0, i)
    writeFileSync(src, data)
    const r = await moveNoOverwrite(src, dst, { fs: { volumeOf: async (d) => (d.toLowerCase().includes('dst') ? 2 : 1) } })
    expect(readFileSync(r.path).equals(data)).toBe(true)
    expect(readdirSync(dst)).toEqual(['m_00001_.safetensors'])
  })
})

describe('walkFiles', () => {
  it('asks the file system only about files that can be kept, and still follows links and folders named like a model', async () => {
    const root = join(dir, 'models')
    const put = (...p: string[]): void => {
      mkdirSync(join(root, ...p, '..'), { recursive: true })
      writeFileSync(join(root, ...p), 'x')
    }
    for (const n of ['B', 'a', 'c']) for (const ext of ['safetensors', 'json', 'txt', 'preview.png']) put(`${n}.${ext}`)
    put('dir.safetensors', 'inner.safetensors')
    put('dir.safetensors', 'inner.json')
    mkdirSync(join(dir, 'elsewhere'))
    writeFileSync(join(dir, 'elsewhere', 'far.safetensors'), 'xx')
    symlinkSync(join(dir, 'elsewhere'), join(root, 'linked'), 'junction')
    // A link to a file needs extra rights on Windows.
    let fileLink = true
    try {
      symlinkSync(join(dir, 'elsewhere', 'far.safetensors'), join(root, 'd.safetensors'), 'file')
    } catch {
      fileLink = false
    }
    const stat = vi.spyOn(promises, 'stat')
    const got = await walkFiles(root, { include: (_rel, name) => name.endsWith('.safetensors') })
    expect(got.map((f) => f.rel)).toEqual([
      'a.safetensors',
      'B.safetensors',
      'c.safetensors',
      ...(fileLink ? ['d.safetensors'] : []),
      'dir.safetensors\\inner.safetensors',
      'linked\\far.safetensors'
    ])
    const asked = stat.mock.calls.map((c) => String(c[0]))
    expect(asked.length).toBeGreaterThan(0)
    expect(asked.filter((p) => /\.(json|txt|png)$/.test(p))).toEqual([])
  })
})

describe('the installer', () => {
  it('leaves the Python tests of engine/win out, and no helper has a name like one', () => {
    const app = join(__dirname, '..')
    const yml = readFileSync(join(app, 'electron-builder.yml'), 'utf8').replace(/\r\n/g, '\n')
    const entry = /- from: engine\/win\n[\s\S]*?(?=\n\S)/.exec(yml)![0]
    expect(entry).toContain("- '!**/test_*.py'")
    const used = readdirSync(join(app, 'src', 'main'), { recursive: true, encoding: 'utf8' })
      .filter((f) => f.endsWith('.ts'))
      .filter((f) => /['"\\/]test_\w+\.py/.test(readFileSync(join(app, 'src', 'main', f), 'utf8')))
    expect(used).toEqual([])
  })
})
