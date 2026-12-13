// Regression tests for the 2026-12-13 audit findings in the grid, inspect, server and IPC code.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob, GridRequest, GridTemplateInfo } from '@shared/grid'
import { DEFAULT_RECIPE, type BlockNodeOption, type MergeRecipe } from '@shared/merge'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '@shared/types'
import { comboOptions } from '../src/main/comfy/parse'
import type { ComfyEventHandlers, HistoryEntry, HistoryImage } from '../src/main/comfy/client'
import { GridService, type GridClient } from '../src/main/grid/service'
import { blockNodeOptions, normalizeKeys } from '../src/main/merge/inspect'
import type { MergeConnection } from '../src/main/merge/runner'
import type { SafetensorsHeader, SafetensorsTensor } from '../src/main/models/safetensors'
import { OwnServer } from '../src/main/server/ownServer'
import type { WslResult, WslRunner } from '../src/main/server/wsl'

// ------------------------------------------------------------------ P2: blockNodeOptions

function header(keys: string[]): SafetensorsHeader {
  const t: Record<string, SafetensorsTensor> = {}
  for (const k of keys) t[k] = { dtype: 'BF16', shape: [2], offsets: [0, 0] }
  return { tensors: t, metadata: {}, headerBytes: 10, fileBytes: 1000, headerSha256: 'x' }
}

/** The function as it was before the audit (O(keys x inputs)), the reference for the new one. */
function oldBlockNodeOptions(objectInfo: Record<string, unknown>, aHeader: SafetensorsHeader | null): BlockNodeOption[] {
  const rec = (v: unknown): Record<string, unknown> => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})
  const keyList = aHeader ? [...normalizeKeys(aHeader).keys.keys()] : null
  const out: BlockNodeOption[] = []
  for (const [name, raw] of Object.entries(objectInfo)) {
    if (!name.startsWith('ModelMerge') || ['ModelMergeSimple', 'ModelMergeAdd', 'ModelMergeSubtract'].includes(name)) continue
    const input = rec(rec(raw).input)
    const required = rec(input.required)
    const floats: string[] = []
    for (const group of [required, rec(input.optional)]) {
      for (const [k, spec] of Object.entries(group)) if (Array.isArray(spec) && spec[0] === 'FLOAT') floats.push(k)
    }
    const isModel = (k: string): boolean => Array.isArray(required[k]) && (required[k] as unknown[])[0] === 'MODEL'
    if (!isModel('model1') || !isModel('model2') || floats.length === 0) continue
    let match: number | null = null
    let activeInputs = floats
    if (keyList) {
      activeInputs = floats.filter((f) => keyList.some((k) => k.startsWith(f)))
      const covered = keyList.filter((k) => floats.some((f) => k.startsWith(f))).length
      match = keyList.length > 0 ? covered / keyList.length : 0
    }
    out.push({ node: name, inputs: floats, match, activeInputs })
  }
  out.sort((x, y) => {
    if (x.match === null && y.match !== null) return 1
    if (x.match !== null && y.match === null) return -1
    if (x.match !== null && y.match !== null && x.match !== y.match) return y.match - x.match
    return x.node.localeCompare(y.node)
  })
  return out
}

function nodeWith(inputs: string[]): unknown {
  const required: Record<string, unknown> = { model1: ['MODEL'], model2: ['MODEL'] }
  for (const i of inputs) required[i] = ['FLOAT', {}]
  return { input: { required } }
}

function rng(seed: number): () => number {
  let s = seed
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296
    return s / 4294967296
  }
}

describe('P2 blockNodeOptions with sorted keys', () => {
  it('gives the same result as the old per-input scan on random key sets (prefix semantics kept)', () => {
    const r = rng(7)
    const words = ['double_blocks.', 'single_blocks.', 'input_blocks.', 'middle_block.', 'output_blocks.', 'x.', 'a', 'ab', '']
    const pick = (n: number): number => Math.floor(r() * n)
    for (let round = 0; round < 200; round++) {
      const keys: string[] = []
      for (let i = 0, n = pick(40); i < n; i++) keys.push(`${words[pick(words.length)]}${pick(14)}.${words[pick(words.length)]}w${pick(3)}`)
      const objectInfo: Record<string, unknown> = {}
      for (let n = 0; n < 4; n++) {
        const inputs: string[] = []
        for (let i = 0, c = 1 + pick(12); i < c; i++) {
          // includes inputs without a trailing dot ("double_blocks.1" also covers "double_blocks.10.x"), the empty prefix and repeats
          inputs.push(`${words[pick(words.length)]}${r() < 0.8 ? pick(14) : ''}${r() < 0.5 ? '.' : ''}`)
        }
        objectInfo[`ModelMergeN${n}`] = nodeWith([...new Set(inputs)])
      }
      const h = header(keys)
      expect(blockNodeOptions(objectInfo, h)).toEqual(oldBlockNodeOptions(objectInfo, h))
    }
    expect(blockNodeOptions({ ModelMergeA: nodeWith(['double_blocks.1']) }, header(['double_blocks.10.x', 'double_blocks.2.x']))[0]).toMatchObject({
      match: 0.5,
      activeInputs: ['double_blocks.1']
    })
  })

  it('timing: 3,000 keys, 60 inputs, 15 nodes (numbers are printed, not asserted)', () => {
    const keys: string[] = []
    for (let b = 0; b < 60; b++) for (let k = 0; k < 50; k++) keys.push(`blocks.${b}.layer.${k}.weight`)
    const h = header(keys)
    const info: Record<string, unknown> = {}
    for (let n = 0; n < 15; n++) info[`ModelMergeBig${n}`] = nodeWith(Array.from({ length: 60 }, (_, i) => `blocks.${i}.`))
    const time = (fn: () => unknown): number => {
      const t = performance.now()
      fn()
      return performance.now() - t
    }
    const before = time(() => oldBlockNodeOptions(info, h))
    const after = time(() => blockNodeOptions(info, h))
    process.stderr.write(`blockNodeOptions 3000 keys x 60 inputs x 15 nodes: before ${before.toFixed(1)} ms, after ${after.toFixed(1)} ms\n`)
    expect(blockNodeOptions(info, h)).toEqual(oldBlockNodeOptions(info, h))
  })
})

// ------------------------------------------------------------------ grid service fixtures

const png = (tag: string): Buffer => Buffer.from(`PNG-${tag}`)
const okEntry = (id: string): HistoryEntry => ({
  promptId: id,
  completed: true,
  statusStr: 'success',
  images: [{ nodeId: '9', image: { filename: 'out.png', subfolder: '', type: 'temp' } }],
  error: null
})

const OBJECT_INFO = (unets: string[], combo = false): Record<string, unknown> => ({
  UNETLoader: { input: { required: { unet_name: combo ? ['COMBO', { options: unets }] : [unets, {}] } } },
  ModelMergeSimple: { input: { required: { model1: ['MODEL'], model2: ['MODEL'], ratio: ['FLOAT', {}] } } }
})

interface Fake {
  client: GridClient & { handlers: ComfyEventHandlers | null; queued: number; objectInfoCalls: number; info: Record<string, unknown> }
  conn: MergeConnection
}

function makeFake(): Fake {
  const conn: MergeConnection = { url: 'http://127.0.0.1:8188', reachable: true, own: true, sharedQueueAccepted: true, version: '0.46' }
  const histories = new Map<string, HistoryEntry>()
  const client: Fake['client'] = {
    handlers: null,
    queued: 0,
    objectInfoCalls: 0,
    info: OBJECT_INFO(['a.safetensors', 'b.safetensors']),
    async objectInfo() {
      client.objectInfoCalls++
      return client.info
    },
    async queuePrompt() {
      const id = `p${++client.queued}`
      setTimeout(() => {
        histories.set(id, okEntry(id))
        client.handlers?.onSuccess?.(id)
      }, 1)
      return { promptId: id, number: client.queued }
    },
    async history(id) {
      return histories.get(id) ?? null
    },
    async queue() {
      return { running: [], pending: [] }
    },
    async deletePending() {},
    async interrupt() {},
    async viewImage(img: HistoryImage) {
      return png(img.filename)
    },
    openEvents(_cid, handlers) {
      client.handlers = handlers
      return { close() {} }
    }
  }
  return { client, conn }
}

let root: string
let gridsDir: string
let tplPath: string
let fake: Fake
let seq: number

const tplInfo = (path: string): GridTemplateInfo => ({
  path,
  name: 'tpl.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: null
})
const PROMPT = { '1': { class_type: 'UNETLoader', inputs: {} }, '9': { class_type: 'PreviewImage', inputs: {} } }

function service(extra: Partial<ConstructorParameters<typeof GridService>[0]> = {}): GridService {
  return new GridService({
    client: () => fake.client,
    getConnection: async () => fake.conn,
    appVersion: '9.9.9',
    gridsDir,
    pickFile: async () => null,
    pickSavePath: async () => null,
    trashItem: async () => {},
    openPath: async () => {},
    now: () => 1_000_000 + seq * 1000,
    newId: () => `g${++seq}`,
    template: {
      inspectTemplate: (_json, path) => tplInfo(path),
      checkTemplateForRecipe: () => null,
      buildGridPrompt: () => PROMPT,
      buildModelFilePrompt: () => PROMPT,
      checkTemplateForModelFile: () => null
    },
    pollMs: 5,
    historyRetryMs: 1,
    ...extra
  })
}

const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }
const req = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe,
  axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] },
  prompts: ['one'],
  seed: 5,
  templatePath: tplPath,
  ...over
})

async function waitDone(svc: GridService, id: string): Promise<GridJob> {
  for (let i = 0; i < 600; i++) {
    const j = (await svc.list()).find((x) => x.id === id)
    if (j && j.status !== 'running') return j
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('grid did not finish')
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'audit1213-'))
  gridsDir = join(root, 'grids')
  tplPath = join(root, 'tpl.json')
  await writeFile(tplPath, JSON.stringify(PROMPT))
  fake = makeFake()
  seq = 0
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

describe('B10 one failed look at a finished cell is not a lost connection', () => {
  it('survives one failed history() after success', async () => {
    const real = fake.client.history
    let failedOnce = false
    fake.client.history = async (id) => {
      // waitForPrompt gets its answer from the websocket, so the first history call is the one after success
      if (!failedOnce) {
        failedOnce = true
        throw new Error('socket hang up')
      }
      return real(id)
    }
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    expect(failedOnce).toBe(true)
    expect(done.status).toBe('done')
    expect(done.cells.every((c) => c.status === 'done')).toBe(true)
  })

  it('names a failed history read when the last looks failed, not "no image"', async () => {
    const looks = new Map<string, number>()
    fake.client.history = async (id) => {
      const n = (looks.get(id) ?? 0) + 1
      looks.set(id, n)
      if (n <= 6) return null // not written yet
      throw new Error('socket hang up') // the last two of eight looks fail
    }
    const svc = service({ historyRetryMs: 1 })
    const done = await waitDone(svc, (await svc.start(req())).id)
    expect(done.cells[0].error).toMatch(/history could not be read: socket hang up/)
    expect(done.cells[0].error).not.toMatch(/without returning an image/)
  })

  it('survives one viewImage() timeout without an HTTP status, but not three in a row', async () => {
    const real = fake.client.viewImage
    let calls = 0
    fake.client.viewImage = async (img) => {
      if (++calls === 1) throw new Error('timeout of 10000 ms')
      return real(img)
    }
    const svc = service()
    const done = await waitDone(svc, (await svc.start(req())).id)
    expect(done.status).toBe('done')

    fake.client.viewImage = async () => {
      throw new Error('timeout of 10000 ms')
    }
    const svc2 = service()
    const bad = await waitDone(svc2, (await svc2.start(req())).id)
    expect(bad.status).toBe('error')
    expect(bad.error).toMatch(/Lost the connection.*timeout/)
  })

  it('an HTTP status from viewImage() still fails only that cell', async () => {
    let n = 0
    const real = fake.client.viewImage
    fake.client.viewImage = async (img) => {
      if (++n === 1) throw Object.assign(new Error('404'), { status: 404 })
      return real(img)
    }
    const svc = service()
    const done = await waitDone(svc, (await svc.start(req())).id)
    expect(done.status).toBe('done')
    expect(done.cells.map((c) => c.status).sort()).toEqual(['done', 'error'])
  })
})

describe('B11 favourites of a grid from an earlier session', () => {
  it('two overlapping calls leave a valid grid.json and no stray temp file', async () => {
    const first = service()
    const job = await first.start(req())
    await waitDone(first, job.id)
    const second = service()
    const results = await Promise.all([
      second.setFavourites(job.id, [{ col: 0, row: 0 }]),
      second.setFavourites(job.id, [{ col: 1, row: 0 }]),
      second.setFavourites(job.id, [{ col: 0, row: 0 }, { col: 1, row: 0 }])
    ])
    expect(results).toHaveLength(3)
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as { job: GridJob }
    expect(rec.job.favourites).toEqual([{ col: 0, row: 0 }, { col: 1, row: 0 }])
    expect((await readdir(join(gridsDir, job.id))).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('many quick calls are saved in the order they were made: the last one wins', async () => {
    const first = service()
    const job = await first.start(req())
    await waitDone(first, job.id)
    const second = service()
    const picks = Array.from({ length: 12 }, (_, i) => [{ col: i % 2, row: 0 }])
    await Promise.all(picks.map((p) => second.setFavourites(job.id, p)))
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as { job: GridJob }
    expect(rec.job.favourites).toEqual(picks[11])
  }, 30_000) // 13 grid writes: slow on a busy machine
})

describe('B12 a model file added less than 60 s ago', () => {
  it('is found after one refetch of the node list', async () => {
    const svc = service({ objectInfoTtlMs: 600_000 })
    const warm = await svc.start(req())
    await waitDone(svc, warm.id)
    const calls = fake.client.objectInfoCalls
    fake.client.info = OBJECT_INFO(['a.safetensors', 'b.safetensors', 'new.safetensors'])
    const job = await svc.start(req({ recipe: { ...recipe, b: 'new.safetensors' } }))
    expect(fake.client.objectInfoCalls).toBe(calls + 1)
    expect((await waitDone(svc, job.id)).status).toBe('done')
  })

  it('looks again when the LoRA list was empty and the recipe names a LoRA (Grok review)', async () => {
    const svc = service({ objectInfoTtlMs: 600_000 })
    await waitDone(svc, (await svc.start(req())).id)
    const calls = fake.client.objectInfoCalls
    const lora = { name: 'first.safetensors', strength: 1, clipStrength: 1 }
    fake.client.info = {
      ...OBJECT_INFO(['a.safetensors', 'b.safetensors']),
      LoraLoader: { input: { required: { lora_name: [['first.safetensors'], {}] } } },
      LoraLoaderModelOnly: { input: { required: { lora_name: [['first.safetensors'], {}] } } }
    }
    const job = await svc.start(req({ recipe: { ...recipe, loras: [lora] } })).catch(() => null)
    expect(fake.client.objectInfoCalls).toBe(calls + 1)
    // Let a started job finish before the temp folder is removed.
    if (job) await waitDone(svc, job.id)
  })

  it('still reports a file that really is missing, after one refetch only', async () => {
    const svc = service({ objectInfoTtlMs: 600_000 })
    await waitDone(svc, (await svc.start(req())).id)
    const calls = fake.client.objectInfoCalls
    await expect(svc.start(req({ recipe: { ...recipe, b: 'nope.safetensors' } }))).rejects.toThrow(/nope\.safetensors/)
    expect(fake.client.objectInfoCalls).toBe(calls + 1)
  })
})

describe('B15 the UNETLoader list in the newer COMBO form', () => {
  const mf = (models: string[]): GridRequest =>
    req({ axis: { kind: 'modelFile', loraIndex: null, values: models.map((_, i) => i), models } })

  it('comboOptions is exported and reads both encodings', () => {
    expect(comboOptions([['a', 'b'], {}])).toEqual(['a', 'b'])
    expect(comboOptions(['COMBO', { options: ['a', 'b'] }])).toEqual(['a', 'b'])
    expect(comboOptions(undefined)).toEqual([])
  })

  it('a model that the COMBO list does not have is reported (other server)', async () => {
    fake.conn.own = false
    fake.client.info = OBJECT_INFO(['x.safetensors', 'y.safetensors'], true)
    await expect(service().start(mf(['x.safetensors', 'z.safetensors']))).rejects.toThrow(/Not found.*z\.safetensors/)
    const svc = service()
    const ok = await svc.start(mf(['x.safetensors', 'y.safetensors']))
    expect(ok.status).toBe('running')
    await waitDone(svc, ok.id)
  })

  it('no list at all still skips the check', async () => {
    fake.conn.own = false
    fake.client.info = { UNETLoader: { input: { required: {} } } }
    const svc = service()
    const job = await svc.start(mf(['x.safetensors', 'z.safetensors']))
    expect((await waitDone(svc, job.id)).status).toBe('done')
  })
})

describe('B18 a cancel does not turn the running cell into an error', () => {
  it('marks the interrupted cell cancelled', async () => {
    fake.client.queuePrompt = async () => ({ promptId: `p${++fake.client.queued}`, number: 1 })
    fake.client.interrupt = async (id) => {
      // ComfyUI's websocket reports the interruption before the HTTP answer of /interrupt arrives
      fake.client.handlers?.onError?.({ promptId: id as string, message: 'Interrupted', nodeId: null, nodeType: null } as never)
      await new Promise((r) => setTimeout(r, 30))
    }
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 200 && fake.client.queued === 0; i++) await new Promise((r) => setTimeout(r, 5))
    const out = await svc.cancel(job.id)
    expect(out.status).toBe('cancelled')
    const done = await waitDone(svc, job.id)
    expect(done.cells.map((c) => c.status)).toEqual(['cancelled', 'cancelled'])
    expect(done.cells.some((c) => c.error)).toBe(false)
  })
})

describe('P3 list reads many grids', () => {
  it('returns every grid, newest first, skipping broken records', async () => {
    const svc = service()
    const ids: string[] = []
    for (let i = 0; i < 40; i++) {
      const id = `old${i}`
      ids.push(id)
      const dir = join(gridsDir, id)
      await import('node:fs/promises').then((fs) => fs.mkdir(dir, { recursive: true }))
      const job = {
        id,
        request: { recipe, axis: { kind: 'ratio', loraIndex: null, values: [0.1, 0.2] }, prompts: ['p'], seed: 1, templatePath: 't' },
        templateName: 't',
        status: 'done',
        serverUrl: 'u',
        own: true,
        createdAt: 1000 + i,
        finishedAt: 2000,
        cells: [],
        progress: null,
        error: null
      }
      await writeFile(join(dir, 'grid.json'), i === 7 ? '{ broken' : JSON.stringify({ app: 'x', job }))
    }
    const list = await svc.list()
    expect(list.map((j) => j.id)).toEqual(ids.filter((id) => id !== 'old7').reverse())
  })
})

// ------------------------------------------------------------------ B16 own server log

class FakeChild extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  kill(): boolean {
    this.emit('exit', null)
    this.emit('close', null)
    return true
  }
  say(text: string): void {
    this.stdout.emit('data', Buffer.from(text))
  }
}

describe('B16 the own server log is capped in bytes', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('keeps only the last 8 KB of a very long carriage-return line and of the partial line', async () => {
    const children: FakeChild[] = []
    let alive = false
    const wsl: WslRunner = {
      run: async (_d, script): Promise<WslResult> => ({ code: 0, stdout: script.includes('echo RULZ_ALIVE') && alive ? 'RULZ_ALIVE\n' : '', stderr: '' }),
      spawn: () => {
        const c = new FakeChild()
        children.push(c)
        return c as unknown as ChildProcess
      }
    }
    let n = 0
    const settings = { ...DEFAULT_SETTINGS.ownServer, stopTimeoutSec: 1 } as OwnServerSettings
    const server = new OwnServer({
      wsl,
      settings: () => settings,
      probe: async () => (++n >= 2 ? { argv: ['main.py', '--base-directory', '/b/comfy', '--port', '8288', '--listen', '127.0.0.1'] } : null)
    })
    const p = server.start(8288)
    await vi.advanceTimersByTimeAsync(0)
    alive = true
    children[0].say('RULZ_BASE=/b/comfy\nRULZ_PID=42\nRULZ_START=1000\n')
    // 100,000 progress updates on one line, then a finished line of the same kind, then another unfinished one
    const bar = '\r 50%|#####     | 5/10 [00:01<00:01]'
    children[0].say(bar.repeat(100_000).slice(1) + '\n')
    children[0].say(bar.repeat(100_000))
    await vi.advanceTimersByTimeAsync(2000)
    await p
    const tail = server.logTail()
    expect(tail.length).toBeLessThan(2 * 8192 + 300)
    expect(tail).toContain('…')
  })
})

// ------------------------------------------------------------------ B13 IPC sender check

describe('B13 ipc handle() checks the sender', () => {
  it('refuses a sub frame and a missing frame, accepts the top frame', async () => {
    vi.resetModules()
    const registered = new Map<string, (event: unknown, ...a: unknown[]) => unknown>()
    vi.doMock('electron', () => ({
      BrowserWindow: { getAllWindows: () => [], fromWebContents: (wc: unknown) => (wc === 'ours' ? {} : null) },
      ipcMain: { handle: (ch: string, fn: (event: unknown, ...a: unknown[]) => unknown) => registered.set(ch, fn) }
    }))
    const { handle } = await import('../src/main/ipc')
    const fn = vi.fn(() => 'ok')
    handle('app:version' as never, fn as never)
    const h = registered.get('app:version')!
    expect(h({ senderFrame: { parent: null } })).toBe('ok')
    expect(() => h({ senderFrame: { parent: {} } })).toThrow(/did not come from the app window/)
    expect(() => h({ senderFrame: null, sender: 'other' })).toThrow(/did not come from the app window/)
    expect(() => h({ sender: 'other' })).toThrow(/did not come from the app window/)
    // A frame already gone (a save sent while the page unloads) from one of our windows still counts.
    expect(h({ senderFrame: null, sender: 'ours' })).toBe('ok')
    expect(fn).toHaveBeenCalledTimes(2)
    vi.doUnmock('electron')
  })
})
