import { createHash } from 'node:crypto'
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridAxis, GridJob, GridRecord, GridRequest, GridTemplateInfo } from '@shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import type { ComfyEventHandlers, HistoryEntry, HistoryImage } from '../src/main/comfy/client'
import type { OwnFolders } from '../src/main/grid/inputs'
import { GridService, type GridClient } from '../src/main/grid/service'
import type { MergeConnection } from '../src/main/merge/runner'

const validate = vi.fn<(...a: unknown[]) => string[]>(() => [])
vi.mock('../src/main/merge/graph', () => ({
  validateRecipe: (...a: unknown[]) => validate(...a),
  completeBlocks: (r: MergeRecipe, inputs: string[]) => ({ ...r, blocks: { ...Object.fromEntries(inputs.map((i) => [i, r.ratio])), ...r.blocks } })
}))
// The inputs of the block node the server reports; null = the server gives none (the node is not listed).
let blockInputsReported: string[] | null = ['input', 'middle', 'out']
vi.mock('../src/main/merge/inspect', async (importOriginal) => ({
  // A sweep with LoRAs on the own server reads their headers: the real reader of them.
  describeLoraFile: (await importOriginal<typeof import('../src/main/merge/inspect')>()).describeLoraFile,
  blockNodeOptions: () => (blockInputsReported ? [{ node: 'ModelMergeBlocks', inputs: blockInputsReported }] : [])
}))

const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }
const TEMPLATE = { '1': { class_type: 'UNETLoader', inputs: {} }, '9': { class_type: 'PreviewImage', inputs: {} } }

const info = (path: string): GridTemplateInfo => ({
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

type Script = (n: number, promptId: string, h: ComfyEventHandlers, fake: Fake['client']) => void

interface Fake {
  client: GridClient & {
    handlers: ComfyEventHandlers | null
    closed: number
    queued: Array<{ prompt: Record<string, unknown>; id: string }>
    deleted: string[][]
    interrupted: Array<string | undefined>
    histories: Map<string, HistoryEntry | null>
    script: Script
    queueThrows: Error | null
    historyThrows: Error | null
  }
  conn: MergeConnection
}

const png = (tag: string): Buffer => Buffer.from(`PNG-${tag}`)
const okEntry = (id: string, nodeId = '9', filename = 'out.png'): HistoryEntry => ({
  promptId: id,
  completed: true,
  statusStr: 'success',
  images: [{ nodeId, image: { filename, subfolder: '', type: 'temp' } }],
  error: null
})
const succeed: Script = (_n, id, h, f) => {
  f.histories.set(id, okEntry(id))
  h.onSuccess?.(id)
}

function makeFake(): Fake {
  const conn: MergeConnection = { url: 'http://127.0.0.1:8188', reachable: true, own: true, sharedQueueAccepted: true, version: '0.46' }
  const client: Fake['client'] = {
    handlers: null,
    closed: 0,
    queued: [],
    deleted: [],
    interrupted: [],
    histories: new Map(),
    script: succeed,
    queueThrows: null,
    historyThrows: null,
    async objectInfo() {
      return {}
    },
    async queuePrompt(prompt) {
      if (client.queueThrows) throw client.queueThrows
      const id = `p${client.queued.length + 1}`
      client.queued.push({ prompt, id })
      const n = client.queued.length
      setTimeout(() => client.handlers && client.script(n, id, client.handlers, client), 1)
      return { promptId: id, number: n }
    },
    async history(id) {
      if (client.historyThrows) throw client.historyThrows
      return client.histories.get(id) ?? null
    },
    async queue() {
      return { running: [], pending: [] }
    },
    async deletePending(ids) {
      client.deleted.push(ids)
    },
    async interrupt(id) {
      client.interrupted.push(id)
    },
    async viewImage(img: HistoryImage) {
      return png(img.filename)
    },
    openEvents(_cid, handlers) {
      client.handlers = handlers
      return {
        close() {
          client.closed++
        }
      }
    }
  }
  return { client, conn }
}

let root: string
let gridsDir: string
let tplPath: string
let fake: Fake
let seq: number
let trashed: string[]
let opened: string[]
let savePath: string | null
let picked: string | null
let tplCheck: string | null
const built: Array<{ recipe: MergeRecipe; prompt: string; seed: number }> = []

function service(extra: Partial<ConstructorParameters<typeof GridService>[0]> = {}): GridService {
  return new GridService({
    client: () => fake.client,
    getConnection: async () => fake.conn,
    appVersion: '9.9.9',
    gridsDir,
    pickFile: async () => picked,
    pickSavePath: async () => savePath,
    trashItem: async (p) => {
      trashed.push(p)
    },
    openPath: async (p) => {
      opened.push(p)
    },
    now: () => 1_000_000 + seq * 1000,
    newId: () => `g${++seq}`,
    template: {
      inspectTemplate: (_json, path) => info(path),
      checkTemplateForRecipe: () => tplCheck,
      buildGridPrompt: (_t, _i, r, prompt, seed) => {
        built.push({ recipe: r, prompt, seed })
        if (prompt === 'BAD') throw new Error('The template does not fit.')
        return { '1': { class_type: 'UNETLoader', inputs: {} }, '9': { class_type: 'PreviewImage', inputs: {} } }
      }
    },
    pollMs: 5,
    historyRetryMs: 1,
    progressIntervalMs: 200,
    ...extra
  })
}

const req = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe,
  axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] },
  prompts: ['one', 'two'],
  seed: 5,
  templatePath: tplPath,
  ...over
})

// A deadline, not a number of looks: a busy CI runner needs seconds for a grid, a stuck one still fails.
vi.setConfig({ testTimeout: 30_000 })
async function waitDone(svc: GridService, id: string): Promise<GridJob> {
  const end = Date.now() + 20_000
  while (Date.now() < end) {
    const j = (await svc.list()).find((x) => x.id === id)
    if (j && j.status !== 'running') return j
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('grid did not finish')
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'grid-svc-'))
  gridsDir = join(root, 'grids')
  tplPath = join(root, 'tpl.json')
  await writeFile(tplPath, JSON.stringify(TEMPLATE))
  fake = makeFake()
  seq = 0
  trashed = []
  opened = []
  savePath = null
  picked = null
  tplCheck = null
  built.length = 0
  blockInputsReported = ['input', 'middle', 'out']
  validate.mockReset()
  validate.mockImplementation(() => [])
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

describe('loadTemplate', () => {
  it('returns null when the dialog is cancelled', async () => {
    expect(await service().loadTemplate()).toBeNull()
  })
  it('uses the dialog path when none is given', async () => {
    picked = tplPath
    expect((await service().loadTemplate())?.path).toBe(tplPath)
  })
  it('reports a parse error as an info with an error', async () => {
    const bad = join(root, 'bad.json')
    await writeFile(bad, '{ nope')
    const r = await service().loadTemplate(bad)
    expect(r?.error).toMatch(/not valid JSON/)
    expect(r?.name).toBe('bad.json')
  })
  it('refuses a file over 5 MB and a missing file', async () => {
    const big = join(root, 'big.json')
    await writeFile(big, Buffer.alloc(5 * 1024 * 1024 + 1, 0x20))
    expect((await service().loadTemplate(big))?.error).toMatch(/5 MB/)
    expect((await service().loadTemplate(join(root, 'none.json')))?.error).toMatch(/could not be read/)
  })
})

describe('start validation', () => {
  const bad = async (over: Partial<GridRequest>, re: RegExp): Promise<void> => {
    await expect(service().start(req(over))).rejects.toThrow(re)
    expect(fake.client.queued).toHaveLength(0)
  }
  it('a sweep whose checks are running when the app closes sends nothing', async () => {
    const svc = service()
    const p = svc.start(req())
    svc.close()
    await expect(p).rejects.toThrow('The app is closing.')
    expect(fake.client.queued).toHaveLength(0)
  })
  it('asks for the connection before it reads the workflow file', async () => {
    let asked = false
    const svc = service({
      getConnection: async () => {
        asked = true
        return { url: null, reachable: false, own: true, sharedQueueAccepted: false, version: null }
      }
    })
    const p = svc.start(req())
    expect(asked).toBe(true)
    await expect(p).rejects.toThrow(/reachable/)
  })
  it('rejects the wrong number of values and non-finite values', async () => {
    await bad({ axis: { kind: 'ratio', loraIndex: null, values: [0.5] } }, /2 to 8 values/)
    await bad({ axis: { kind: 'ratio', loraIndex: null, values: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] } }, /2 to 8 values/)
    await bad({ axis: { kind: 'ratio', loraIndex: null, values: [0.1, Number.NaN] } }, /must be a number/)
  })
  it('checks ranges per axis', async () => {
    await bad({ axis: { kind: 'ratio', loraIndex: null, values: [0.1, 1.2] } }, /ratio must be between 0 and 1/)
    await bad({ recipe: { ...recipe, mode: 'addDifference', c: 'c.safetensors' }, axis: { kind: 'multiplier', loraIndex: null, values: [0, 2.5] } }, /multiplier must be between 0 and 2/)
    await bad({ recipe: { ...recipe, loras: [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }] }, axis: { kind: 'loraStrength', loraIndex: 0, values: [-11, 1] } }, /strength must be between -10 and 10/)
  })
  it('ties each axis to its mode', async () => {
    await bad({ recipe: { ...recipe, mode: 'addDifference' } }, /ratio can only vary in weighted or blocks/)
    await bad({ axis: { kind: 'multiplier', loraIndex: null, values: [0, 1] } }, /multiplier can only vary in add difference/)
    await bad({ axis: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } }, /Choose which LoRA/)
    await bad({ axis: { kind: 'loraStrength', loraIndex: null, values: [0, 1] } }, /Choose which LoRA/)
  })
  it('checks prompts and the seed', async () => {
    await bad({ prompts: [] }, /1 to 4 prompts/)
    await bad({ prompts: ['a', 'b', 'c', 'd', 'e'] }, /1 to 4 prompts/)
    await bad({ prompts: ['a', '  '] }, /needs text/)
    await bad({ prompts: ['x'.repeat(2001)] }, /at most 2000/)
    await bad({ seed: -1 }, /seed/)
    await bad({ seed: 1.5 }, /seed/)
    await bad({ seed: 2 ** 53 }, /seed/)
  })
  it('refuses a template that does not load or does not fit the recipe', async () => {
    await bad({ templatePath: join(root, 'missing.json') }, /could not be read/)
    tplCheck = 'The template has no sampler.'
    await bad({}, /no sampler/)
  })
  it('refuses a template with an error', async () => {
    await expect(
      service({ template: { inspectTemplate: (_j, p) => ({ ...info(p), error: 'No loader.' }), checkTemplateForRecipe: () => null, buildGridPrompt: () => ({}) } }).start(req())
    ).rejects.toThrow(/No loader/)
  })
  it('reports recipe problems and ignores the output name', async () => {
    validate.mockImplementation(() => ['Pick model B.'])
    await bad({}, /Pick model B/)
    validate.mockImplementation(() => [])
    const svc = service()
    const job = await svc.start(req({ recipe: { ...recipe, outputName: '' } }))
    expect((validate.mock.calls.at(-1)?.[0] as MergeRecipe).outputName).toBe('grid')
    await waitDone(svc, job.id)
  })
  it('ignores the missing ModelSave / CheckpointSave problem, since grids save no model', async () => {
    validate.mockImplementation(() => ['The server has no ModelSave node.', 'The server has no CheckpointSave node.'])
    const svc = service()
    const job = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, job.id)
    fake.client.queued.length = 0
    validate.mockImplementation(() => ['The server has no ModelSave node.', 'The server has no UNETLoader node.'])
    await bad({}, /no UNETLoader node/)
  })
  it('writes template.json from the text that was checked', async () => {
    const text = '{\n  "1": {"class_type": "UNETLoader", "inputs": {}},\n  "9": {"class_type": "PreviewImage", "inputs": {}}\n}\n'
    await writeFile(tplPath, text)
    const svc = service()
    const job = await svc.start(req({ prompts: ['one'] }))
    expect(await readFile(join(gridsDir, job.id, 'template.json'), 'utf8')).toBe(text)
    await waitDone(svc, job.id)
  })
  it('refuses a ratio axis when every block has its own value, but allows it when some are default', async () => {
    const blocks = (b: Record<string, number>): MergeRecipe => ({ ...recipe, mode: 'blocks', blockNode: 'ModelMergeBlocks', blocks: b })
    await bad({ recipe: blocks({ input: 0.1, middle: 0.2, out: 0.3 }) }, /Every block has its own value.*Clear some block values or sweep a LoRA strength\./)
    const svc = service()
    const job = await svc.start(req({ recipe: blocks({ input: 0.1, middle: 0.2 }) }))
    await waitDone(svc, job.id)
  })
  it('refuses an unreachable server and a shared queue that was not accepted', async () => {
    fake.conn.reachable = false
    await bad({}, /No ComfyUI server is reachable/)
    fake.conn = { ...fake.conn, reachable: true, own: false, sharedQueueAccepted: false }
    await bad({}, /Accept its shared queue/)
  })
  it('allows a server the app did not start once its queue was accepted', async () => {
    fake.conn = { ...fake.conn, own: false, sharedQueueAccepted: true }
    const svc = service()
    const job = await svc.start(req())
    expect(job.own).toBe(false)
    await waitDone(svc, job.id)
  })
  it('allows one grid at a time', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    await expect(svc.start(req())).rejects.toThrow(/already running/)
    await svc.cancel(job.id)
    const again = await svc.start(req())
    expect(again.id).not.toBe(job.id)
    await svc.cancel(again.id)
  })
})

describe('running a grid', () => {
  it('runs column by column and keeps the cells row-major', async () => {
    const svc = service()
    const job = await svc.start(req({ axis: { kind: 'ratio', loraIndex: null, values: [0.1234567, 0.9] }, prompts: ['one', 'two', 'three'] }))
    expect(job.cells.map((c) => [c.col, c.row])).toEqual([
      [0, 0], [1, 0],
      [0, 1], [1, 1],
      [0, 2], [1, 2]
    ])
    expect(job.cells.every((c) => c.status === 'pending')).toBe(true)
    expect(job.request.axis.values).toEqual([0.1235, 0.9])
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    expect(built.map((b) => [b.recipe.ratio, b.prompt, b.seed])).toEqual([
      [0.1235, 'one', 5], [0.1235, 'two', 5], [0.1235, 'three', 5],
      [0.9, 'one', 5], [0.9, 'two', 5], [0.9, 'three', 5]
    ])
    expect(done.cells.map((c) => [c.col, c.row])).toEqual(job.cells.map((c) => [c.col, c.row]))
    expect(done.cells.every((c) => c.status === 'done' && c.file === `c${c.col}-r${c.row}.png`)).toBe(true)
    expect(fake.client.closed).toBeGreaterThan(0)
  })

  it('writes the images, template.json and grid.json (atomically, with no temp file left)', async () => {
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    const dir = join(gridsDir, job.id)
    expect((await readdir(dir)).sort()).toEqual(['c0-r0.png', 'c0-r1.png', 'c1-r0.png', 'c1-r1.png', 'grid.json', 'template.json'])
    expect((await readFile(join(dir, 'c0-r0.png'))).toString()).toBe('PNG-out.png')
    expect(JSON.parse(await readFile(join(dir, 'template.json'), 'utf8'))).toEqual(TEMPLATE)
    const rec = JSON.parse(await readFile(join(dir, 'grid.json'), 'utf8')) as GridRecord
    expect(rec).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', serverVersion: '0.46' })
    expect(rec.job.status).toBe('done')
    expect(rec.job.cells.every((c) => c.status === 'done')).toBe(true)
    expect(done.finishedAt).not.toBeNull()
  })

  it('writes grid.json after every cell', async () => {
    const svc = service()
    const seen: number[] = []
    svc.on('job', () => undefined)
    // ComfyUI knows a prompt until it ends. Without this the service gives the prompt up when the read below takes longer
    // than three looks at the queue (a busy PC), and the cell fails.
    fake.client.queue = async () => ({ running: fake.client.queued.map((q) => q.id), pending: [] })
    fake.client.script = (n, id, h, f) => {
      void (async () => {
        const rec = JSON.parse(await readFile(join(gridsDir, 'g1', 'grid.json'), 'utf8')) as GridRecord
        seen.push(rec.job.cells.filter((c) => c.status === 'done').length)
        succeed(n, id, h, f)
      })()
    }
    const job = await svc.start(req())
    await waitDone(svc, job.id)
    expect(seen).toEqual([0, 1, 2, 3])
  })

  it('completes block inputs and applies the lora strength axis', async () => {
    const svc = service()
    const job = await svc.start(
      req({
        recipe: { ...recipe, mode: 'blocks', blockNode: 'ModelMergeBlocks', blocks: { out: 0.3 } },
        axis: { kind: 'ratio', loraIndex: null, values: [0.25, 0.75] },
        prompts: ['one']
      })
    )
    await waitDone(svc, job.id)
    expect(built[0].recipe.blocks).toEqual({ input: 0.25, middle: 0.25, out: 0.3 })
    expect(built[1].recipe.blocks).toEqual({ input: 0.75, middle: 0.75, out: 0.3 })

    const lora = { name: 'l.safetensors', strength: 1, clipStrength: 1 }
    built.length = 0
    const j2 = await svc.start(req({ recipe: { ...recipe, loras: [lora, { ...lora, name: 'm.safetensors' }] }, axis: { kind: 'loraStrength', loraIndex: 1, values: [-1, 2] }, prompts: ['one'] }))
    await waitDone(svc, j2.id)
    expect(built.map((b) => b.recipe.loras.map((l) => l.strength))).toEqual([[1, -1], [1, 2]])
  })

  it('keeps the real extension ComfyUI returns', async () => {
    fake.client.script = (_n, id, h, f) => {
      f.histories.set(id, okEntry(id, '9', 'pic.webp'))
      h.onSuccess?.(id)
    }
    const svc = service()
    const job = await svc.start(req({ prompts: ['one'] }))
    const done = await waitDone(svc, job.id)
    expect(done.cells[0].file).toBe('c0-r0.webp')
    expect((await readdir(join(gridsDir, job.id))).includes('c0-r0.webp')).toBe(true)
  })

  it('marks a cell without an image as an error and goes on', async () => {
    fake.client.script = (n, id, h, f) => {
      f.histories.set(id, n === 2 ? okEntry(id, '5') : okEntry(id))
      h.onSuccess?.(id)
    }
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    const bad = done.cells.filter((c) => c.status === 'error')
    expect(bad).toHaveLength(1)
    expect(bad[0].error).toMatch(/without returning an image/)
    expect(done.cells.filter((c) => c.status === 'done')).toHaveLength(3)
  })

  it('waits for the history entry that ComfyUI writes just after execution_success', async () => {
    let calls = 0
    fake.client.script = (_n, id, h, f) => {
      f.histories.set(id, okEntry(id))
      h.onSuccess?.(id)
    }
    const real = fake.client.history
    fake.client.history = async (id) => (++calls <= 2 ? null : real(id))
    const svc = service({ pollMs: 1000 })
    const job = await svc.start(req({ prompts: ['one'], axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] } }))
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    expect(done.cells.every((c) => c.status === 'done')).toBe(true)
  })

  it('gives up on a missing history entry after 8 looks', async () => {
    let calls = 0
    fake.client.script = (_n, id, h) => h.onSuccess?.(id)
    fake.client.history = async () => (calls++, null)
    const svc = service({ pollMs: 1000 })
    const job = await svc.start(req({ prompts: ['one'] }))
    const done = await waitDone(svc, job.id)
    expect(done.cells.every((c) => c.status === 'error')).toBe(true)
    expect(calls).toBe(16)
  })

  it('records an execution error on one cell and continues', async () => {
    fake.client.script = (n, id, h, f) => (n === 1 ? h.onError?.({ promptId: id, message: 'out of memory', nodeId: '3' }) : succeed(n, id, h, f))
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    const c = done.cells.find((x) => x.col === 0 && x.row === 0)
    expect(c).toMatchObject({ status: 'error', error: 'out of memory' })
    expect(done.status).toBe('done')
    expect(done.cells.filter((x) => x.status === 'done')).toHaveLength(3)
  })

  it('records a template that does not fit as a cell error', async () => {
    const svc = service()
    const job = await svc.start(req({ prompts: ['BAD', 'good'] }))
    const done = await waitDone(svc, job.id)
    expect(done.cells.filter((c) => c.row === 0).every((c) => c.status === 'error' && /does not fit/.test(c.error ?? ''))).toBe(true)
    expect(done.cells.filter((c) => c.row === 1).every((c) => c.status === 'done')).toBe(true)
  })

  it('becomes an error when every cell failed', async () => {
    fake.client.script = (_n, id, h) => h.onError?.({ promptId: id, message: 'boom', nodeId: null })
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('error')
  })

  it('learns the end of a cell from history when no websocket event arrives', async () => {
    fake.client.script = (_n, id, _h, f) => {
      f.histories.set(id, okEntry(id))
    }
    const svc = service()
    const job = await svc.start(req({ prompts: ['one'] }))
    expect((await waitDone(svc, job.id)).status).toBe('done')
  })

  it('stops with a job error when the connection is lost, cancelling the rest', async () => {
    fake.client.script = (n, id, h, f) => {
      if (n === 1) return succeed(n, id, h, f)
      f.historyThrows = new Error('connect ECONNREFUSED')
    }
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('error')
    expect(done.error).toMatch(/Lost the connection.*ECONNREFUSED/)
    expect(done.cells.filter((c) => c.status === 'done')).toHaveLength(1)
    expect(done.cells.filter((c) => c.status === 'cancelled')).toHaveLength(3)
    expect(fake.client.queued).toHaveLength(2)
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as GridRecord
    expect(rec.job.status).toBe('error')
  })

  it('treats a queue request with no answer as a lost connection, but an HTTP 400 as a cell error', async () => {
    fake.client.queueThrows = new Error('Could not reach http://x')
    const svc = service()
    const job = await svc.start(req())
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('error')
    expect(done.cells.every((c) => c.status === 'cancelled')).toBe(true)

    fake.client.queueThrows = Object.assign(new Error('node 3: bad input'), { status: 400 })
    const j2 = await svc.start(req({ prompts: ['one'] }))
    const d2 = await waitDone(svc, j2.id)
    expect(d2.status).toBe('error')
    expect(d2.cells.every((c) => c.status === 'error' && /bad input/.test(c.error ?? ''))).toBe(true)
  })

  it('emits status changes at once and throttles progress events', async () => {
    let t = 1_000_000
    fake.client.script = (n, id, h, f) => {
      for (let i = 1; i <= 10; i++) {
        t += 10
        h.onProgress?.({ promptId: id, node: '1', value: i, max: 10 })
      }
      succeed(n, id, h, f)
    }
    const svc = service({ now: () => t })
    const events: GridJob[] = []
    svc.on('job', (j: GridJob) => events.push(j))
    const job = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, job.id)
    expect(events.at(-1)?.status).toBe('done')
    expect(events[0].status).toBe('running')
    const withProgress = events.filter((e) => e.progress && e.progress.max === 10)
    expect(withProgress.length).toBeGreaterThan(0)
    expect(withProgress.length).toBeLessThan(20)
  })
})

describe('cancel', () => {
  it('deletes only its own prompt, interrupts by its id and marks the rest cancelled', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
    const cancelled = await svc.cancel(job.id)
    expect(cancelled.status).toBe('cancelled')
    expect(fake.client.deleted).toEqual([['p1']])
    expect(fake.client.interrupted).toEqual(['p1'])
    expect(cancelled.cells.every((c) => c.status === 'cancelled')).toBe(true)
    await new Promise((r) => setTimeout(r, 30))
    expect(fake.client.queued).toHaveLength(1)
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as GridRecord
    expect(rec.job.status).toBe('cancelled')
    expect((await svc.cancel(job.id)).status).toBe('cancelled')
    expect(fake.client.deleted).toHaveLength(1)
  })

  it('keeps finished cells and cancels the later ones', async () => {
    fake.client.script = (n, id, h, f) => {
      if (n === 1) succeed(n, id, h, f)
    }
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 200 && fake.client.queued.length < 2; i++) await new Promise((r) => setTimeout(r, 5))
    const c = await svc.cancel(job.id)
    expect(c.cells.filter((x) => x.status === 'done')).toHaveLength(1)
    expect(c.cells.filter((x) => x.status === 'cancelled')).toHaveLength(3)
    expect(fake.client.deleted).toEqual([['p2']])
  })

  it('throws and keeps running when the server could not be reached', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
    fake.client.deletePending = async () => {
      throw new Error('down')
    }
    fake.client.interrupt = async () => {
      throw new Error('down')
    }
    fake.client.queue = async () => ({ running: ['p1'], pending: [] })
    await expect(svc.cancel(job.id)).rejects.toThrow('down')
    expect((await svc.list()).find((j) => j.id === job.id)?.status).toBe('running')
    fake.client.deletePending = async () => undefined
    fake.client.interrupt = async () => undefined
    await svc.cancel(job.id)
  })

  it('keeps running to the end after a cancel that failed (the loop never exits on it)', async () => {
    let release: (() => void) | null = null
    fake.client.script = (n, id, h, f) => {
      if (n === 1) release = () => succeed(n, id, h, f)
      else succeed(n, id, h, f)
    }
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
    fake.client.deletePending = async () => {
      throw new Error('down')
    }
    fake.client.interrupt = async () => {
      throw new Error('down')
    }
    fake.client.queue = async () => ({ running: ['p1'], pending: [] })
    await expect(svc.cancel(job.id)).rejects.toThrow('down')
    await new Promise((r) => setTimeout(r, 20))
    expect(fake.client.queued).toHaveLength(1)
    release!()
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    expect(done.cells.every((c) => c.status === 'done')).toBe(true)
  })

  it('counts a cancel as done when both calls fail but the prompt is no longer in the queue', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
    fake.client.deletePending = async () => {
      throw new Error('down')
    }
    fake.client.interrupt = async () => {
      throw new Error('down')
    }
    expect((await svc.cancel(job.id)).status).toBe('cancelled')
  })

  it('cancels a prompt whose submission is still in flight, by its own id only', async () => {
    let answer: ((v: { promptId: string; number: number }) => void) | null = null
    fake.client.queuePrompt = async (prompt) => {
      fake.client.queued.push({ prompt, id: 'late' })
      return new Promise((r) => {
        answer = r
      })
    }
    const svc = service()
    const job = await svc.start(req())
    for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
    const pending = svc.cancel(job.id)
    await new Promise((r) => setTimeout(r, 20))
    expect(fake.client.deleted).toEqual([])
    answer!({ promptId: 'late', number: 1 })
    const c = await pending
    expect(c.status).toBe('cancelled')
    expect(fake.client.deleted).toEqual([['late']])
    expect(fake.client.interrupted).toEqual(['late'])
    expect(c.cells.every((x) => x.status === 'cancelled')).toBe(true)
    await new Promise((r) => setTimeout(r, 30))
    expect(fake.client.queued).toHaveLength(1)
  })

  describe('on a server the app did not start', () => {
    beforeEach(() => {
      fake.conn = { ...fake.conn, own: false, sharedQueueAccepted: true }
      fake.client.script = () => undefined
    })
    const startAndWait = async (svc: GridService): Promise<GridJob> => {
      const job = await svc.start(req())
      for (let i = 0; i < 100 && fake.client.queued.length === 0; i++) await new Promise((r) => setTimeout(r, 5))
      return job
    }

    it('deletes by id and never interrupts', async () => {
      const svc = service()
      const job = await startAndWait(svc)
      const c = await svc.cancel(job.id)
      expect(c.status).toBe('cancelled')
      expect(fake.client.deleted).toEqual([['p1']])
      expect(fake.client.interrupted).toEqual([])
    })

    it('lets a prompt that already runs there finish and ignores its result', async () => {
      const svc = service()
      const job = await startAndWait(svc)
      fake.client.deletePending = async () => {
        throw new Error('cannot delete a running prompt')
      }
      fake.client.queue = async () => ({ running: ['p1'], pending: [] })
      const c = await svc.cancel(job.id)
      expect(c.status).toBe('cancelled')
      expect(c.cells.every((x) => x.status === 'cancelled')).toBe(true)
      expect(fake.client.interrupted).toEqual([])
      fake.client.histories.set('p1', okEntry('p1'))
      fake.client.handlers?.onSuccess?.('p1')
      await new Promise((r) => setTimeout(r, 30))
      expect((await svc.list()).find((j) => j.id === job.id)?.cells.every((x) => x.status === 'cancelled')).toBe(true)
      expect(fake.client.queued).toHaveLength(1)
    })

    it('throws when the delete failed and the prompt still waits in the queue', async () => {
      const svc = service()
      const job = await startAndWait(svc)
      fake.client.deletePending = async () => {
        throw new Error('down')
      }
      fake.client.queue = async () => ({ running: [], pending: ['p1'] })
      await expect(svc.cancel(job.id)).rejects.toThrow('down')
      expect((await svc.list()).find((j) => j.id === job.id)?.status).toBe('running')
      fake.client.deletePending = async () => undefined
      await svc.cancel(job.id)
    })
  })

  it('refuses an unknown grid', async () => {
    await expect(service().cancel('nope')).rejects.toThrow(/not running/)
  })
})

describe('list', () => {
  const record = (id: string, status: GridJob['status'], createdAt: number): GridRecord => ({
    app: 'RulZ Model Merger',
    appVersion: '1',
    serverVersion: null,
    job: {
      id,
      request: req(),
      templateName: 't.json',
      status,
      serverUrl: 'http://x',
      own: true,
      createdAt,
      finishedAt: status === 'running' ? null : createdAt + 1,
      cells: [
        { col: 0, row: 0, status: 'done', file: 'c0-r0.png', error: null, seconds: 1 },
        { col: 1, row: 0, status: status === 'running' ? 'running' : 'done', file: null, error: null, seconds: null },
        { col: 0, row: 1, status: status === 'running' ? 'pending' : 'done', file: null, error: null, seconds: null }
      ],
      progress: null,
      error: null
    }
  })
  const put = async (id: string, text: string): Promise<void> => {
    await mkdir(join(gridsDir, id), { recursive: true })
    await writeFile(join(gridsDir, id, 'grid.json'), text)
  }

  it('merges disk and memory newest first without duplicates, skipping broken folders', async () => {
    await put('old', JSON.stringify(record('old', 'done', 10)))
    await put('mid', JSON.stringify(record('mid', 'error', 20)))
    await put('broken', '{ nope')
    await put('wrongid', JSON.stringify(record('other', 'done', 99)))
    await mkdir(join(gridsDir, 'empty'), { recursive: true })
    const svc = service()
    const job = await svc.start(req())
    await waitDone(svc, job.id)
    const list = await svc.list()
    expect(list.map((j) => j.id)).toEqual([job.id, 'mid', 'old'])
    expect(list.filter((j) => j.id === job.id)).toHaveLength(1)
  })

  it('shows a grid left running on disk as cancelled with its unfinished cells cancelled', async () => {
    await put('stale', JSON.stringify(record('stale', 'running', 10)))
    const [j] = await service().list()
    expect(j.status).toBe('cancelled')
    expect(j.cells.map((c) => c.status)).toEqual(['done', 'cancelled', 'cancelled'])
    expect(j.finishedAt).not.toBeNull()
  })

  it('skips records that lack the shape the pages rely on', async () => {
    const good = record('good', 'done', 10)
    await put('good', JSON.stringify(good))
    const variants: Record<string, (j: Record<string, unknown>) => void> = {
      norecipe: (j) => {
        delete (j.request as Record<string, unknown>).recipe
      },
      noaxis: (j) => {
        delete (j.request as Record<string, unknown>).axis
      },
      novalues: (j) => {
        ;((j.request as Record<string, unknown>).axis as Record<string, unknown>).values = 'x'
      },
      noprompts: (j) => {
        delete (j.request as Record<string, unknown>).prompts
      },
      norequest: (j) => {
        delete j.request
      },
      notime: (j) => {
        j.createdAt = 'yesterday'
      },
      badcell: (j) => {
        ;(j.cells as unknown[]).push(7)
      }
    }
    for (const [name, mutate] of Object.entries(variants)) {
      const rec = structuredClone(record(name, 'done', 20)) as unknown as { job: Record<string, unknown> }
      mutate(rec.job)
      await put(name, JSON.stringify(rec))
    }
    expect((await service().list()).map((j) => j.id)).toEqual(['good'])
    await expect(service().setFavourites('norecipe', [])).rejects.toThrow(/not known/)
  })

  it('returns an empty list when the folder does not exist', async () => {
    expect(await service().list()).toEqual([])
  })
})

describe('image, saveImage, openFolder, delete', () => {
  async function finished(): Promise<{ svc: GridService; id: string }> {
    const svc = service()
    const job = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, job.id)
    return { svc, id: job.id }
  }

  it('returns a data URL for a valid cell image', async () => {
    const { svc, id } = await finished()
    const url = await svc.image(id, 'c0-r0.png')
    expect(url).toBe(`data:image/png;base64,${Buffer.from('PNG-out.png').toString('base64')}`)
    await writeFile(join(gridsDir, id, 'c1-r0.jpg'), 'J')
    expect(await svc.image(id, 'c1-r0.jpg')).toMatch(/^data:image\/jpeg;base64,/)
    await writeFile(join(gridsDir, id, 'c2-r0.webp'), 'W')
    expect(await svc.image(id, 'c2-r0.webp')).toMatch(/^data:image\/webp;base64,/)
  })

  it('refuses names that are not cell images and ids that are not folders', async () => {
    const { svc, id } = await finished()
    for (const bad of ['grid.json', 'template.json', '../grid.json', '..\\x.png', 'c0-r0.png.exe', 'c0-r0.gif', 'a/c0-r0.png', 'c-r.png', '']) {
      await expect(svc.image(id, bad)).rejects.toThrow()
    }
    await writeFile(join(root, 'secret.png'), 'S')
    for (const badId of ['..', '../', `..${'/'}${'grids'}`, 'a/b', 'a\\b', '', 'nope', '.']) {
      await expect(svc.image(badId, 'c0-r0.png')).rejects.toThrow(/not known|not a grid/)
    }
  })

  it('knows a grid that exists only on disk', async () => {
    await mkdir(join(gridsDir, 'disk'), { recursive: true })
    await writeFile(join(gridsDir, 'disk', 'grid.json'), '{}')
    await writeFile(join(gridsDir, 'disk', 'c0-r0.png'), 'D')
    expect(await service().image('disk', 'c0-r0.png')).toMatch(/^data:image\/png;base64,/)
  })

  it('saves only PNG data URLs under the size cap, through the save dialog', async () => {
    const svc = service()
    const ok = `data:image/png;base64,${Buffer.from('hello').toString('base64')}`
    await expect(svc.saveImage('data:image/jpeg;base64,AAAA', 'x.png')).rejects.toThrow(/Only PNG/)
    await expect(svc.saveImage('data:text/html;base64,AAAA', 'x.png')).rejects.toThrow(/Only PNG/)
    await expect(svc.saveImage('file:///c:/x.png', 'x.png')).rejects.toThrow(/Only PNG/)
    await expect(svc.saveImage('data:image/png;base64,@@@', 'x.png')).rejects.toThrow(/not valid/)
    await expect(svc.saveImage(`data:image/png;base64,${'A'.repeat(90 * 1024 * 1024)}`, 'x.png')).rejects.toThrow(/64 MB/)
    expect(await svc.saveImage(ok, 'x.png')).toBeNull()
    const target = join(root, 'out.png')
    savePath = target
    expect(await svc.saveImage(ok, 'x.png')).toBe(target)
    expect((await readFile(target)).toString()).toBe('hello')
  })

  it('sanitizes the suggested file name', async () => {
    const names: string[] = []
    const svc = service({ pickSavePath: async (n) => (names.push(n), null) })
    const ok = `data:image/png;base64,${Buffer.from('h').toString('base64')}`
    await svc.saveImage(ok, '..\\..\\evil:name?.PNG')
    await svc.saveImage(ok, '')
    expect(names).toEqual(['.._.._evil_name_.png'.replace(/^\.+/, ''), 'grid.png'])
    expect(names[0]).not.toMatch(/[\\/:?]/)
  })

  it('opens the folder of a known grid only', async () => {
    const { svc, id } = await finished()
    await svc.openFolder(id)
    expect(opened).toEqual([join(gridsDir, id)])
    await expect(svc.openFolder('../x')).rejects.toThrow()
    expect(opened).toHaveLength(1)
  })

  it('moves a finished grid to the recycle bin and refuses while it runs', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    await expect(svc.delete(job.id)).rejects.toThrow(/still running/)
    expect(trashed).toEqual([])
    await svc.cancel(job.id)
    await svc.delete(job.id)
    expect(trashed).toEqual([join(gridsDir, job.id)])
    await expect(svc.delete('../x')).rejects.toThrow()
  })

  it('drops a sweep of this session whose folder was deleted outside the app', async () => {
    fake.client.script = () => undefined
    const svc = service({
      trashItem: async () => {
        throw new Error('nothing to move')
      }
    })
    const job = await svc.start(req())
    await svc.cancel(job.id)
    await expect(svc.delete(job.id)).rejects.toThrow('nothing to move')
    await rm(join(gridsDir, job.id), { recursive: true })
    await svc.delete(job.id)
    expect((await svc.list()).map((g) => g.id)).not.toContain(job.id)
  })
})

describe('seed rows', () => {
  const seedReq = (over: Partial<GridRequest> = {}): GridRequest => req({ rowKind: 'seeds', prompts: ['one'], seeds: [11, 22, 33], ...over })
  const bad = async (over: Partial<GridRequest>, re: RegExp): Promise<void> => {
    await expect(service().start(seedReq(over))).rejects.toThrow(re)
    expect(fake.client.queued).toHaveLength(0)
  }

  it('validates the prompt and the seeds', async () => {
    await bad({ prompts: ['a', 'b'] }, /exactly 1 prompt/)
    await bad({ prompts: [] }, /exactly 1 prompt/)
    await bad({ prompts: ['  '] }, /needs text/)
    await bad({ seeds: [] }, /1 to 4 seeds/)
    await bad({ seeds: undefined }, /1 to 4 seeds/)
    await bad({ seeds: [1, 2, 3, 4, 5] }, /1 to 4 seeds/)
    await bad({ seeds: [1, 1] }, /different/)
    await bad({ seeds: [-1] }, /whole number/)
    await bad({ seeds: [1.5] }, /whole number/)
    await bad({ seeds: [2 ** 53] }, /whole number/)
    await bad({ seeds: [Number.NaN] }, /whole number/)
    await bad({ rowKind: 'columns' as unknown as 'seeds' }, /Unknown kind of rows/)
  })

  it('accepts the largest seed and ignores the single seed field', async () => {
    const svc = service()
    const job = await svc.start(seedReq({ seeds: [0, 2 ** 53 - 1], seed: -5 }))
    await waitDone(svc, job.id)
  })

  it('makes values x seeds cells, each with its own seed and the one prompt', async () => {
    const svc = service()
    const job = await svc.start(seedReq({ axis: { kind: 'ratio', loraIndex: null, values: [0.1, 0.9] } }))
    expect(job.cells.map((c) => [c.col, c.row])).toEqual([
      [0, 0], [1, 0],
      [0, 1], [1, 1],
      [0, 2], [1, 2]
    ])
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    expect(built.map((b) => [b.recipe.ratio, b.prompt, b.seed])).toEqual([
      [0.1, 'one', 11], [0.1, 'one', 22], [0.1, 'one', 33],
      [0.9, 'one', 11], [0.9, 'one', 22], [0.9, 'one', 33]
    ])
  })

  it('still runs prompt rows with the one seed when rowKind is prompts or absent', async () => {
    const svc = service()
    const job = await svc.start(req({ rowKind: 'prompts', seeds: [9, 8] }))
    await waitDone(svc, job.id)
    expect(built.map((b) => [b.prompt, b.seed])).toEqual([['one', 5], ['two', 5], ['one', 5], ['two', 5]])
  })

  it('lists a grid from 0.5.0 without rowKind', async () => {
    const old = req()
    expect('rowKind' in old).toBe(false)
    const job: GridJob = {
      id: 'v05',
      request: old,
      templateName: 't.json',
      status: 'done',
      serverUrl: 'http://x',
      own: true,
      createdAt: 5,
      finishedAt: 6,
      cells: [0, 1].flatMap((row) => [0, 1].map((col) => ({ col, row, status: 'done' as const, file: `c${col}-r${row}.png`, error: null, seconds: 1 }))),
      progress: null,
      error: null
    }
    await mkdir(join(gridsDir, 'v05'), { recursive: true })
    await writeFile(join(gridsDir, 'v05', 'grid.json'), JSON.stringify({ app: 'RulZ Model Merger', appVersion: '0.5.0', serverVersion: null, job }))
    const [j] = await service().list()
    expect(j.id).toBe('v05')
    expect(j.favourites).toBeUndefined()
    expect(j.cells).toHaveLength(4)
  })
})

describe('favourites', () => {
  it('keeps only cells inside the grid, removes duplicates, sorts, rewrites grid.json and emits the job', async () => {
    const svc = service()
    const job = await svc.start(req())
    await waitDone(svc, job.id)
    const events: GridJob[] = []
    svc.on('job', (j: GridJob) => events.push(j))
    const out = await svc.setFavourites(job.id, [
      { col: 1, row: 1 },
      { col: 0, row: 0 },
      { col: 1, row: 1 },
      { col: 2, row: 0 },
      { col: 0, row: 2 },
      { col: -1, row: 0 },
      { col: 0.5, row: 0 },
      { col: 1, row: 0 }
    ])
    expect(out.favourites).toEqual([{ col: 0, row: 0 }, { col: 1, row: 0 }, { col: 1, row: 1 }])
    expect(events.at(-1)?.favourites).toEqual(out.favourites)
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as GridRecord
    expect(rec.job.favourites).toEqual(out.favourites)
    expect(rec.job.status).toBe('done')
    expect((await svc.list())[0].favourites).toEqual(out.favourites)
    const cleared = await svc.setFavourites(job.id, [])
    expect(cleared.favourites).toEqual([])
    expect((await readdir(join(gridsDir, job.id))).some((n) => n.endsWith('.tmp'))).toBe(false)
  })

  it('uses seed rows for the row count', async () => {
    const svc = service()
    const job = await svc.start(req({ rowKind: 'seeds', prompts: ['one'], seeds: [1, 2, 3] }))
    await waitDone(svc, job.id)
    const out = await svc.setFavourites(job.id, [{ col: 0, row: 2 }, { col: 0, row: 3 }])
    expect(out.favourites).toEqual([{ col: 0, row: 2 }])
  })

  it('rejects a running grid and an unknown id', async () => {
    fake.client.script = () => undefined
    const svc = service()
    const job = await svc.start(req())
    await expect(svc.setFavourites(job.id, [{ col: 0, row: 0 }])).rejects.toThrow(/still running/)
    await svc.cancel(job.id)
    await expect(svc.setFavourites('nope', [])).rejects.toThrow(/not known/)
    await expect(svc.setFavourites('../x', [])).rejects.toThrow(/not known/)
  })

  it('works on a grid from an earlier session and keeps the rest of the record', async () => {
    const first = service()
    const job = await first.start(req())
    await waitDone(first, job.id)
    const second = service()
    const events: GridJob[] = []
    second.on('job', (j: GridJob) => events.push(j))
    const out = await second.setFavourites(job.id, [{ col: 1, row: 0 }])
    expect(out.favourites).toEqual([{ col: 1, row: 0 }])
    expect(events).toHaveLength(1)
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as GridRecord
    expect(rec).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', serverVersion: '0.46' })
    expect(rec.job.favourites).toEqual([{ col: 1, row: 0 }])
    expect(rec.job.cells.every((c) => c.status === 'done')).toBe(true)
  })
})

describe('model file sweeps', () => {
  const mf = (models: string[], over: Partial<GridRequest> = {}): GridRequest =>
    req({ axis: { kind: 'modelFile', loraIndex: null, values: models.map((_, i) => i), models }, ...over })
  const files = ['m.safetensors', 'quantized/m_int8.safetensors', 'quantized/m_mix.safetensors']
  const mfPrompt = vi.fn((_t: unknown, _i: unknown, model: string, _prompt: string, _seed: number) => ({
    '1': { class_type: 'UNETLoader', inputs: { unet_name: model } },
    '9': { class_type: 'PreviewImage', inputs: {} }
  }))
  const withMf = (extra: Partial<ConstructorParameters<typeof GridService>[0]> = {}): GridService =>
    service({
      template: {
        inspectTemplate: (_json, path) => info(path),
        checkTemplateForRecipe: () => 'merge check must not run',
        buildGridPrompt: () => {
          throw new Error('merge prompt must not run')
        },
        buildModelFilePrompt: mfPrompt as never,
        checkTemplateForModelFile: () => tplCheck
      },
      listModelFiles: async () => files,
      ...extra
    })

  beforeEach(() => mfPrompt.mockClear())

  it('validates the files', async () => {
    const svc = withMf()
    await expect(svc.start(mf(['a.safetensors']))).rejects.toThrow(/2 to 8/)
    await expect(svc.start(mf(['a.safetensors', 'a.safetensors']))).rejects.toThrow(/different/)
    await expect(svc.start(mf(['a.safetensors', '../b.safetensors']))).rejects.toThrow(/not a file name/)
    await expect(svc.start(mf(['a.safetensors', '/abs/b.safetensors']))).rejects.toThrow(/not a file name/)
    await expect(svc.start(mf(['a.safetensors', 'b.ckpt']))).rejects.toThrow(/not a .safetensors/)
    await expect(svc.start(mf(Array.from({ length: 9 }, (_, i) => `f${i}.safetensors`)))).rejects.toThrow(/2 to 8/)
    const bad = mf(files)
    bad.axis.values = [0, 2, 1]
    await expect(svc.start(bad)).rejects.toThrow(/column numbers/)
  })

  it('refuses a checkpoint template and checks the files exist on the own server', async () => {
    tplCheck = 'The template loads a checkpoint.'
    await expect(withMf().start(mf(files))).rejects.toThrow(/checkpoint/)
    tplCheck = null
    await expect(withMf().start(mf(['m.safetensors', 'gone.safetensors']))).rejects.toThrow(/Not found in the diffusion_models folder: gone.safetensors/)
  })

  it('checks another server against the UNETLoader list of object_info, or skips when it has none', async () => {
    fake.conn = { ...fake.conn, own: false, sharedQueueAccepted: true }
    fake.client.objectInfo = async () => ({ UNETLoader: { input: { required: { unet_name: [['m.safetensors', 'quantized\\m_int8.safetensors']] } } } })
    await expect(withMf().start(mf(['m.safetensors', 'quantized/m_mix.safetensors']))).rejects.toThrow(/Not found in the server.*m_mix/)
    const svc = withMf()
    const job = await svc.start(mf(['m.safetensors', 'quantized/m_int8.safetensors']))
    await waitDone(svc, job.id)
    fake.client.objectInfo = async () => ({})
    const svc2 = withMf()
    const job2 = await svc2.start(mf(['x.safetensors', 'y.safetensors']))
    await waitDone(svc2, job2.id)
  })

  it('ignores the recipe and runs one file per column, column by column', async () => {
    validate.mockImplementation(() => ['recipe problem'])
    const svc = withMf()
    const job = await svc.start(mf(['m.safetensors', 'quantized\\m_int8.safetensors'], { recipe: { ...recipe, a: '', b: '' } }))
    expect(job.request.axis.models).toEqual(['m.safetensors', 'quantized/m_int8.safetensors'])
    const done = await waitDone(svc, job.id)
    expect(done.status).toBe('done')
    expect(mfPrompt.mock.calls.map((c) => [c[2], c[3], c[4]])).toEqual([
      ['m.safetensors', 'one', 5],
      ['m.safetensors', 'two', 5],
      ['quantized/m_int8.safetensors', 'one', 5],
      ['quantized/m_int8.safetensors', 'two', 5]
    ])
    expect(fake.client.queued.map((q) => (q.prompt['1'] as { inputs: { unet_name: string } }).inputs.unet_name)).toEqual([
      'm.safetensors',
      'm.safetensors',
      'quantized/m_int8.safetensors',
      'quantized/m_int8.safetensors'
    ])
    const rec = JSON.parse(await readFile(join(gridsDir, job.id, 'grid.json'), 'utf8')) as GridRecord
    expect(rec.job.request.axis.models).toHaveLength(2)
    expect((await svc.list()).find((j) => j.id === job.id)?.request.axis.kind).toBe('modelFile')
  })

  it('lists the model files through the dependency', async () => {
    expect(await withMf().listModelFiles()).toEqual(files)
    await expect(service().listModelFiles()).rejects.toThrow(/not available/)
  })
})

// ------------------------------------------------------------------ 0.22.0: block ratio and a second setting

const blocksRecipe = (b: Record<string, number> = {}): MergeRecipe => ({ ...recipe, mode: 'blocks', blockNode: 'ModelMergeBlocks', blocks: b })
const ratioAxis = (values = [0.2, 0.8]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const blockAxis = (blockKeys: string[], values = [0, 1]): GridAxis => ({ kind: 'blockRatio', loraIndex: null, values, blockKeys })
const loraAxis = (loraIndex: number, values = [0.5, 1]): GridAxis => ({ kind: 'loraStrength', loraIndex, values })
const twoLoras = [
  { name: 'l.safetensors', strength: 1, clipStrength: 1 },
  { name: 'm.safetensors', strength: 1, clipStrength: 1 }
]

describe('block ratio and second setting: validation', () => {
  const bad = async (over: Partial<GridRequest>, re: RegExp): Promise<void> => {
    await expect(service().start(req(over))).rejects.toThrow(re)
    expect(fake.client.queued).toHaveLength(0)
  }
  it('checks a block ratio setting', async () => {
    const r = blocksRecipe()
    await bad({ recipe: r, axis: blockAxis([], [0, 1]) }, /Choose which blocks/)
    await bad({ recipe: r, axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1] } }, /Choose which blocks/)
    await bad({ recipe: r, axis: blockAxis(['input', 'input']) }, /blocks must all be different/)
    await bad({ recipe: r, axis: blockAxis(['input', ''] ) }, /needs a name/)
    await bad({ recipe: r, axis: blockAxis([7 as unknown as string]) }, /needs a name/)
    await bad({ recipe: r, axis: blockAxis('input' as unknown as string[]) }, /Choose which blocks/)
    await bad({ recipe: r, axis: blockAxis(['input'], [0, 1.5]) }, /block ratio must be between 0 and 1/)
    await bad({ recipe: recipe, axis: blockAxis(['input']) }, /only vary in blocks mode/)
  })
  it('turns away block names the node does not have, naming up to five', async () => {
    await expect(service().start(req({ recipe: blocksRecipe(), axis: blockAxis(['input', 'nope']) }))).rejects.toThrow(/not inputs of ModelMergeBlocks: nope\./)
    const many = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    await expect(service().start(req({ recipe: blocksRecipe(), axis: blockAxis(many, [0, 1]) }))).rejects.toThrow(/: a, b, c, d, e and 2 more\./)
    // Both settings are looked at, and a name that is only on the prototype is not an input.
    await expect(service().start(req({ recipe: blocksRecipe(), axis: ratioAxis(), axisY: blockAxis(['toString']) }))).rejects.toThrow(/not inputs.*toString/)
    await expect(service().start(req({ recipe: blocksRecipe(), axis: ratioAxis(), axisY: blockAxis(['__proto__']) }))).rejects.toThrow(/needs a name/)
    expect(fake.client.queued).toHaveLength(0)
  })
  it('does not check block names when the server gives no inputs (as for other block checks)', async () => {
    blockInputsReported = null
    const svc = service()
    const job = await svc.start(req({ recipe: blocksRecipe(), axis: blockAxis(['whatever']), prompts: ['one'] }))
    await waitDone(svc, job.id)
  })
  it('checks the second setting like the first and says which one is wrong', async () => {
    await bad({ axisY: ratioAxis([0.5]) }, /^Down setting: Use 2 to 8 values/)
    await bad({ axis: ratioAxis([0.1, 2]), axisY: { kind: 'multiplier', loraIndex: null, values: [0, 1] } }, /Across setting: The ratio must be between/)
    await bad({ recipe: { ...recipe, mode: 'addDifference', c: 'c.safetensors' }, axisY: ratioAxis() , axis: { kind: 'multiplier', loraIndex: null, values: [0, 1] } }, /Down setting: The ratio can only vary in weighted or blocks/)
    await bad({ axisY: { kind: 'multiplier', loraIndex: null, values: [0, 3] } }, /Down setting: .*multiplier/)
    await bad({ axisY: loraAxis(0) }, /Down setting: Choose which LoRA/)
    await bad({ axisY: loraAxis(5, [0, 20]) }, /Down setting: A LoRA strength must be between -10 and 10/)
    await bad({ axisY: { kind: 'ratio', loraIndex: null, values: [0.1, Number.NaN] } }, /Down setting: Every value must be a number/)
    await bad({ axisY: blockAxis(['input']) }, /Down setting: A block ratio can only vary in blocks mode/)
    await bad({ axisY: { kind: 'sideways' as unknown as 'ratio', loraIndex: null, values: [0, 1] } }, /Down setting: Unknown setting/)
  })
  it('refuses axisY that is null or garbage with a message, never a crash', async () => {
    for (const y of [null, 7, 'x', [], true, {}]) {
      await bad({ axisY: y as unknown as GridAxis }, /./)
    }
    await bad({ axisY: null as unknown as GridAxis }, /second setting is not valid/)
  })
  it('refuses pairs that do not work together', async () => {
    await bad({ axisY: ratioAxis([0.1, 0.9]) }, /two different settings/)
    await bad({ recipe: { ...recipe, loras: twoLoras }, axis: loraAxis(0), axisY: loraAxis(0) }, /two different LoRAs/)
    await bad({ recipe: blocksRecipe(), axis: blockAxis(['input', 'out']), axisY: blockAxis(['out']) }, /share a block/)
    await bad({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }, axisY: ratioAxis() }, /Model file sweep cannot vary a second setting/)
    await bad({ axisY: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } }, /Model file sweep cannot vary a second setting/)
  })
  it('refuses a ratio setting when every block is set, by the Merge page or by the other setting', async () => {
    const all = blocksRecipe({ input: 0.1, middle: 0.2 })
    await expect(service().start(req({ recipe: all, axis: ratioAxis(), axisY: blockAxis(['out']) }))).rejects.toThrow(
      /Every block has its own value.*the other setting.*Clear some block values or sweep a LoRA strength\./
    )
    // The ratio on the second setting counts too.
    await expect(service().start(req({ recipe: all, axis: blockAxis(['out']), axisY: ratioAxis() }))).rejects.toThrow(/Every block has its own value/)
    expect(fake.client.queued).toHaveLength(0)
    // A block that nothing sets keeps the ratio working.
    const svc = service()
    const job = await svc.start(req({ recipe: all, axis: ratioAxis(), axisY: blockAxis(['input']), prompts: ['one'] }))
    await waitDone(svc, job.id)
  })
  it('allows a ratio setting next to a block ratio when some block is still free', async () => {
    const svc = service()
    const job = await svc.start(req({ recipe: blocksRecipe(), axis: ratioAxis(), axisY: blockAxis(['input']), prompts: ['one'] }))
    await waitDone(svc, job.id)
  })
})

describe('second setting: cells, order and recipes', () => {
  const xy = (over: Partial<GridRequest> = {}): GridRequest =>
    req({
      recipe: { ...recipe, loras: twoLoras },
      axis: ratioAxis([0.1, 0.9]),
      axisY: loraAxis(1, [0.25, 0.5, 0.75]),
      prompts: ['one', 'two'],
      ...over
    })

  it('makes columns x (pages x Y values) cells, row-major, and rounds the Y values', async () => {
    const svc = service()
    const job = await svc.start(xy({ axisY: loraAxis(1, [0.123456, 0.5, 0.75]) }))
    expect(job.request.axisY?.values).toEqual([0.1235, 0.5, 0.75])
    expect(job.cells).toHaveLength(2 * 3 * 2)
    expect(job.cells.map((c) => [c.col, c.row])).toEqual(
      [0, 1, 2, 3, 4, 5].flatMap((row) => [0, 1].map((col) => [col, row]))
    )
    await waitDone(svc, job.id)
  })

  it('runs column by column, then Y value, then page, so one merge runs for all its prompts in a row', async () => {
    const svc = service()
    const job = await svc.start(xy())
    await waitDone(svc, job.id)
    expect(built.map((b) => [b.recipe.ratio, b.recipe.loras[1].strength, b.prompt])).toEqual([
      [0.1, 0.25, 'one'], [0.1, 0.25, 'two'],
      [0.1, 0.5, 'one'], [0.1, 0.5, 'two'],
      [0.1, 0.75, 'one'], [0.1, 0.75, 'two'],
      [0.9, 0.25, 'one'], [0.9, 0.25, 'two'],
      [0.9, 0.5, 'one'], [0.9, 0.5, 'two'],
      [0.9, 0.75, 'one'], [0.9, 0.75, 'two']
    ])
    // The queued prompts follow the same order, and the images keep their own cell names.
    expect(fake.client.queued).toHaveLength(12)
    const done = await waitDone(svc, job.id)
    expect(done.cells.every((c) => c.status === 'done' && c.file === `c${c.col}-r${c.row}.png`)).toBe(true)
  })

  it('runs seed pages the same way and gives each page its seed', async () => {
    const svc = service()
    const job = await svc.start(xy({ rowKind: 'seeds', prompts: ['one'], seeds: [11, 22] }))
    await waitDone(svc, job.id)
    expect(built.slice(0, 6).map((b) => [b.recipe.loras[1].strength, b.seed])).toEqual([[0.25, 11], [0.25, 22], [0.5, 11], [0.5, 22], [0.75, 11], [0.75, 22]])
    expect(built.every((b) => b.prompt === 'one')).toBe(true)
  })

  it('sends the right recipe for each cell with either setting first, and applies block ratios on top of completeBlocks', async () => {
    const svc = service()
    const job = await svc.start(
      req({ recipe: blocksRecipe({ out: 0.3 }), axis: blockAxis(['input'], [0, 1]), axisY: ratioAxis([0.25, 0.75]), prompts: ['one'] })
    )
    await waitDone(svc, job.id)
    // Columns: block ratio 0 then 1; rows: ratio 0.25 then 0.75 (the unset block takes the ratio).
    expect(built.map((b) => b.recipe.blocks)).toEqual([
      { input: 0, middle: 0.25, out: 0.3 },
      { input: 0, middle: 0.75, out: 0.3 },
      { input: 1, middle: 0.25, out: 0.3 },
      { input: 1, middle: 0.75, out: 0.3 }
    ])
    built.length = 0
    const j2 = await svc.start(
      req({ recipe: blocksRecipe({}), axis: ratioAxis([0.25, 0.75]), axisY: blockAxis(['input'], [0, 1]), prompts: ['one'] })
    )
    await waitDone(svc, j2.id)
    expect(built.map((b) => b.recipe.blocks)).toEqual([
      { input: 0, middle: 0.25, out: 0.25 },
      { input: 1, middle: 0.25, out: 0.25 },
      { input: 0, middle: 0.75, out: 0.75 },
      { input: 1, middle: 0.75, out: 0.75 }
    ])
  })

  it('keeps the old order without a second setting', async () => {
    const svc = service()
    const job = await svc.start(req({ prompts: ['one', 'two', 'three'] }))
    await waitDone(svc, job.id)
    expect(built.map((b) => [b.recipe.ratio, b.prompt])).toEqual([
      [0.2, 'one'], [0.2, 'two'], [0.2, 'three'],
      [0.8, 'one'], [0.8, 'two'], [0.8, 'three']
    ])
  })

  it('fails a cell, not the run, when its Y or X value is missing', async () => {
    const svc = service()
    const job = await svc.start(xy({ prompts: ['one'] }))
    // A damaged value list (after the check): the cells that need the value fail one by one.
    const ctxJob = (svc as unknown as { jobs: Array<{ job: GridJob }> }).jobs[0].job
    ctxJob.request.axisY!.values[2] = undefined as unknown as number
    ctxJob.request.axis.values[1] = undefined as unknown as number
    const done = await waitDone(svc, job.id)
    expect(done.cells.filter((c) => c.status === 'error').map((c) => [c.col, c.row])).toEqual([[1, 0], [1, 1], [0, 2], [1, 2]])
    expect(done.cells.filter((c) => c.status === 'error').every((c) => /no value/.test(c.error ?? ''))).toBe(true)
    expect(done.cells.filter((c) => c.status === 'done').map((c) => [c.col, c.row])).toEqual([[0, 0], [0, 1]])
    expect(done.status).toBe('done')
  })
})

describe('second setting: grid.json', () => {
  const read = async (id: string): Promise<Record<string, unknown>> => JSON.parse(await readFile(join(gridsDir, id, 'grid.json'), 'utf8')) as Record<string, unknown>

  it('writes version 2 only for a second setting or a block ratio', async () => {
    const svc = service()
    const plain = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, plain.id)
    expect('version' in (await read(plain.id))).toBe(false)
    const withY = await svc.start(req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0), prompts: ['one'] }))
    await waitDone(svc, withY.id)
    expect((await read(withY.id)).version).toBe(2)
    const block = await svc.start(req({ recipe: blocksRecipe(), axis: blockAxis(['input']), prompts: ['one'] }))
    await waitDone(svc, block.id)
    expect((await read(block.id)).version).toBe(2)
    // The first write (while running) has it too.
    const slow = service()
    fake.client.script = () => undefined
    const j = await slow.start(req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0), prompts: ['one'] }))
    expect((await read(j.id)).version).toBe(2)
    await slow.cancel(j.id)
    expect((await read(j.id)).version).toBe(2)
  })

  it('keeps the version when a grid of an earlier session is starred', async () => {
    const first = service()
    const job = await first.start(req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0), prompts: ['one', 'two'] }))
    await waitDone(first, job.id)
    const out = await service().setFavourites(job.id, [{ col: 1, row: 3 }])
    expect(out.favourites).toEqual([{ col: 1, row: 3 }])
    const rec = await read(job.id)
    expect(rec.version).toBe(2)
    expect((rec.job as GridJob).favourites).toEqual([{ col: 1, row: 3 }])
  })

  it('keeps stars on later pages, in this session and later, and drops those past the last row', async () => {
    const svc = service()
    // 2 columns, 2 prompts x 2 Y values = 4 rows.
    const job = await svc.start(req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0), prompts: ['one', 'two'] }))
    await waitDone(svc, job.id)
    const stars = [{ col: 1, row: 3 }, { col: 0, row: 2 }, { col: 0, row: 4 }, { col: 2, row: 0 }]
    const mine = await svc.setFavourites(job.id, stars)
    expect(mine.favourites).toEqual([{ col: 0, row: 2 }, { col: 1, row: 3 }])
    const later = await service().setFavourites(job.id, stars)
    expect(later.favourites).toEqual(mine.favourites)
    expect((await service().list())[0].favourites).toEqual(mine.favourites)
  })

  it('also counts seed pages times Y values', async () => {
    const svc = service()
    const job = await svc.start(req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0, [0, 1, 2]), rowKind: 'seeds', prompts: ['one'], seeds: [1, 2] }))
    await waitDone(svc, job.id)
    const out = await svc.setFavourites(job.id, [{ col: 0, row: 5 }, { col: 0, row: 6 }])
    expect(out.favourites).toEqual([{ col: 0, row: 5 }])
  })
})

describe('second setting: reading records', () => {
  const put = async (id: string, rec: unknown): Promise<void> => {
    await mkdir(join(gridsDir, id), { recursive: true })
    await writeFile(join(gridsDir, id, 'grid.json'), JSON.stringify(rec))
  }
  const cellsFor = (cols: number, rows: number): GridJob['cells'] =>
    Array.from({ length: rows }, (_, row) => Array.from({ length: cols }, (_, col) => ({ col, row, status: 'done' as const, file: `c${col}-r${row}.png`, error: null, seconds: 1 }))).flat()
  const record = (id: string, over: Partial<GridRequest> = {}, extra: Record<string, unknown> = {}, cells?: GridJob['cells']): Record<string, unknown> => {
    const request = req({ recipe: { ...recipe, loras: twoLoras }, axisY: loraAxis(0, [0, 1, 2]), prompts: ['one', 'two'], ...over })
    const yv = (request.axisY as GridAxis | undefined)?.values
    const ny = request.axisY === undefined ? 1 : Array.isArray(yv) ? yv.length : 3 // cells match the list; 3 when a case ruins it
    const rows = (request.rowKind === 'seeds' ? (request.seeds ?? []).length : request.prompts.length) * ny
    const job: GridJob = {
      id, request, templateName: 't.json', status: 'done', serverUrl: 'http://x', own: true, createdAt: 10, finishedAt: 11,
      cells: cells ?? cellsFor(request.axis.values.length, rows), progress: null, error: null
    }
    return { version: 2, app: 'RulZ Model Merger', appVersion: '0.22.0', serverVersion: null, job, ...extra }
  }
  const ids = async (): Promise<string[]> => (await service().list()).map((j) => j.id)

  it('reads a good grid with a second setting', async () => {
    await put('good', record('good'))
    expect(await ids()).toEqual(['good'])
  })

  it('skips a grid with a version newer than this app or a version that is not a number', async () => {
    await put('future', record('future', {}, { version: 3 }))
    await put('text', record('text', {}, { version: '2' }))
    await put('nul', record('nul', {}, { version: null }))
    await put('obj', record('obj', {}, { version: {} }))
    await put('same', record('same'))
    await put('old', record('old', {}, { version: 1 }))
    expect((await ids()).sort()).toEqual(['old', 'same'])
    await expect(service().setFavourites('future', [])).rejects.toThrow(/not known/)
  })

  it('skips a grid with a second setting that lacks what the pages rely on', async () => {
    const cases: Record<string, Partial<GridRequest>> = {
      ykind: { axisY: { kind: 'nope' as unknown as 'ratio', loraIndex: null, values: [0, 1, 2] } },
      ymodelfile: { axisY: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } },
      yfew: { axisY: loraAxis(0, [1]) },
      ymany: { axisY: loraAxis(0, [0, 1, 2, 3, 4, 5, 6, 7, 8]) },
      ynan: { axisY: loraAxis(0, [0, '1' as unknown as number, 2]) },
      ynull: { axisY: null as unknown as GridAxis },
      ytext: { axisY: 'x' as unknown as GridAxis },
      samekind: { axisY: { kind: 'ratio', loraIndex: null, values: [0, 1] } },
      samelora: { axis: loraAxis(0), axisY: loraAxis(0) },
      xmodelfile: { axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } },
      xkind: { axis: { kind: 'nope' as unknown as 'ratio', loraIndex: null, values: [0, 1] } },
      noblocks: { axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1] } },
      badblocks: { axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: [3 as unknown as string] } },
      yblocks: { axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: 'x' as unknown as string[] } }
    }
    await put('good', record('good'))
    for (const [name, over] of Object.entries(cases)) await put(name, record(name, over))
    expect(await ids()).toEqual(['good'])
  })

  it('skips a grid whose second LoRA setting has no LoRA to act on, or whose block names are empty', async () => {
    const cases: Record<string, Partial<GridRequest>> = {
      yfar: { axisY: loraAxis(7, [0, 1, 2]) },
      yneg: { axisY: loraAxis(-1, [0, 1, 2]) },
      yfrac: { axisY: loraAxis(0.5, [0, 1, 2]) },
      ynoindex: { axisY: { kind: 'loraStrength', loraIndex: null, values: [0, 1, 2] } },
      yemptykey: { axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1, 2], blockKeys: [''] } },
      yemptylist: { axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1, 2], blockKeys: [] } }
    }
    await put('good', record('good'))
    for (const [name, over] of Object.entries(cases)) await put(name, record(name, over))
    expect(await ids()).toEqual(['good'])
    // The first setting is not checked against the LoRAs: older records stay listed as they are.
    await put('xfar', record('xfar', { axis: loraAxis(9), axisY: undefined }))
    expect((await ids()).sort()).toEqual(['good', 'xfar'])
  })

  it('skips a grid whose cells do not match columns x rows', async () => {
    await put('good', record('good'))
    const full = cellsFor(2, 6)
    await put('short', record('short', {}, {}, full.slice(0, 11)))
    await put('long', record('long', {}, {}, [...full, { ...full[0], row: 6 }]))
    await put('dup', record('dup', {}, {}, [...full.slice(0, 11), full[0]]))
    await put('outcol', record('outcol', {}, {}, [...full.slice(0, 11), { ...full[0], col: 2, row: 5 }]))
    await put('outrow', record('outrow', {}, {}, [...full.slice(0, 11), { ...full[0], col: 1, row: 7 }]))
    await put('frac', record('frac', {}, {}, [...full.slice(0, 11), { ...full[0], col: 1, row: 5.5 }]))
    await put('nocol', record('nocol', {}, {}, [...full.slice(0, 11), { row: 5 } as unknown as GridJob['cells'][number]]))
    // As if the pages were counted without the Y values (a 0.21 reader's layout).
    await put('flat', record('flat', {}, {}, cellsFor(2, 2)))
    expect(await ids()).toEqual(['good'])
  })

  it('decides by the fields, not the version', async () => {
    // A second setting with no version still has to pass; a block ratio without a second setting needs only block names.
    await put('yNoVersion', record('yNoVersion', {}, { version: undefined }))
    await put('yBad', record('yBad', { axisY: loraAxis(0, [1]) }, { version: undefined }))
    await put('blk', record('blk', { axis: blockAxis(['input']), axisY: undefined, recipe: blocksRecipe() }, { version: undefined }))
    await put('blkBad', record('blkBad', { axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1] }, axisY: undefined }, { version: undefined }))
    await put('blkEmpty', record('blkEmpty', { axis: blockAxis([]), axisY: undefined }, { version: undefined }))
    expect((await ids()).sort()).toEqual(['blk', 'yNoVersion'])
  })

  it('reads a 0.5.0 record exactly as before (no version, no rowKind) and stars it unchanged', async () => {
    const old = req()
    const job: GridJob = {
      id: 'v05', request: old, templateName: 't.json', status: 'done', serverUrl: 'http://x', own: true, createdAt: 5, finishedAt: 6,
      cells: cellsFor(2, 2), progress: null, error: null
    }
    // A cell list that is shorter than the grid is still shown for a grid with one setting (no stricter check than before).
    const short: GridJob = { ...job, id: 'v05short', cells: cellsFor(2, 2).slice(0, 3) }
    for (const j of [job, short]) await put(j.id, { app: 'RulZ Model Merger', appVersion: '0.5.0', serverVersion: null, job: j })
    expect((await ids()).sort()).toEqual(['v05', 'v05short'])
    const out = await service().setFavourites('v05', [{ col: 1, row: 1 }])
    expect(out.favourites).toEqual([{ col: 1, row: 1 }])
    const rec = JSON.parse(await readFile(join(gridsDir, 'v05', 'grid.json'), 'utf8')) as Record<string, unknown>
    expect('version' in rec).toBe(false)
    expect(Object.keys((rec.job as GridJob).request)).toEqual(Object.keys(old))
  })
})

describe('input files and file records', () => {
  const sha = (text: string): string => createHash('sha256').update(text).digest('hex')
  const inputName = (content: string, name: string): string => `rulz_${sha(content).slice(0, 16)}_${name}`
  const sent = (): unknown[] => fake.client.queued.map((q) => (q.prompt['3'] as { inputs: { image: string } }).inputs.image)
  const template = {
    inspectTemplate: (_json: unknown, path: string) => info(path),
    checkTemplateForRecipe: () => null,
    checkTemplateForModelFile: () => null,
    buildGridPrompt: () => ({ '3': { class_type: 'LoadImage', inputs: { image: 'a.png' } } }),
    buildModelFilePrompt: () => ({ '3': { class_type: 'LoadImage', inputs: { image: 'a.png' } } })
  }
  let folders: OwnFolders

  const put = async (file: string, content: string | Buffer): Promise<void> => {
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, content)
  }
  const model = (tag: string): Buffer => {
    const header = Buffer.from(JSON.stringify({ __metadata__: { tag }, w: { dtype: 'U8', shape: [1], data_offsets: [0, 1] } }))
    const length = Buffer.alloc(8)
    length.writeBigUInt64LE(BigInt(header.length))
    return Buffer.concat([length, header, Buffer.from([1])])
  }
  const withInputs = (extra: Partial<ConstructorParameters<typeof GridService>[0]> = {}): GridService => service({ template, ownFolders: () => folders, ...extra })
  const gridFolders = async (): Promise<string[]> => readdir(gridsDir).catch(() => [])
  const saved = async (id: string): Promise<GridRecord> => JSON.parse(await readFile(join(gridsDir, id, 'grid.json'), 'utf8')) as GridRecord

  beforeEach(async () => {
    folders = { base: join(root, 'base'), comfy: join(root, 'ComfyUI'), models: join(root, 'models'), path: nativePath }
    await put(join(folders.comfy, 'input', 'a.png'), 'picture')
    await put(join(folders.models, 'diffusion_models', 'a.safetensors'), model('a'))
    await put(join(folders.models, 'diffusion_models', 'b.safetensors'), model('b'))
  })

  it('copies the input file over, sends the copy’s name and keeps the workflow’s name in template.json', async () => {
    const svc = withInputs()
    const job = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, job.id)
    const name = inputName('picture', 'a.png')
    expect(sent()).toEqual([name, name])
    expect(await readFile(join(folders.base, 'input', name), 'utf8')).toBe('picture')
    expect(await readFile(join(gridsDir, job.id, 'template.json'), 'utf8')).toBe(JSON.stringify(TEMPLATE))
  })

  it('records the models and input files, and keeps the records through a reload and favourites', async () => {
    const svc = withInputs()
    const job = await svc.start(req({ prompts: ['one'] }))
    const records = [
      { kind: 'model', name: 'a.safetensors' },
      { kind: 'model', name: 'b.safetensors' },
      { kind: 'input', name: 'a.png', size: 7, hash: sha('picture') }
    ]
    expect(job.files).toMatchObject(records)
    expect((await saved(job.id)).job.files).toEqual(job.files)
    // The layout version does not change: older apps go on showing the sweep.
    expect((await saved(job.id)).version).toBeUndefined()
    await waitDone(svc, job.id)
    expect((await svc.setFavourites(job.id, [{ col: 0, row: 0 }])).files).toEqual(job.files)
    const later = withInputs()
    expect((await later.list())[0].files).toEqual(job.files)
    expect((await later.setFavourites(job.id, [{ col: 1, row: 0 }])).files).toEqual(job.files)
    expect((await saved(job.id)).job.files).toEqual(job.files)
  })

  it('records only what the recipe loads, and a file that cannot be read never stops the sweep', async () => {
    const svc = withInputs()
    const loras = [{ name: 'gone.safetensors', strength: 1, clipStrength: 1 }]
    const job = await svc.start(req({ recipe: { ...recipe, mode: 'bake', loras }, axis: loraAxis(0), prompts: ['one'] }))
    expect(job.files?.map((f) => `${f.kind} ${f.name}`)).toEqual(['model a.safetensors', 'input a.png'])
    expect((await waitDone(svc, job.id)).status).toBe('done')
  })

  it('does the same for a Model file sweep and records its model files', async () => {
    const svc = withInputs({ listModelFiles: async () => ['a.safetensors', 'b.safetensors'] })
    const job = await svc.start(req({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }, prompts: ['one'] }))
    await waitDone(svc, job.id)
    expect(sent()).toEqual([inputName('picture', 'a.png'), inputName('picture', 'a.png')])
    expect(job.files?.map((f) => `${f.kind} ${f.name}`)).toEqual(['model a.safetensors', 'model b.safetensors', 'input a.png'])
  })

  it('refuses the start when a file is found nowhere, and leaves nothing behind', async () => {
    await rm(join(folders.comfy, 'input', 'a.png'))
    await expect(withInputs().start(req())).rejects.toThrow('The workflow reads files that were not found: "a.png"')
    expect(await gridFolders()).toEqual([])
    expect(fake.client.queued).toEqual([])
  })

  it('makes no sweep when the app closes while the files are brought over', async () => {
    let svc: GridService | null = null
    svc = withInputs({
      ownFolders: () => {
        svc?.close()
        return folders
      }
    })
    await expect(svc.start(req())).rejects.toThrow('The app is closing.')
    expect(await gridFolders()).toEqual([])
    expect(fake.client.queued).toEqual([])
  })

  it('leaves a sweep on a server by URL as it was', async () => {
    fake.conn = { ...fake.conn, own: false }
    const ownFolders = vi.fn(() => folders)
    const svc = withInputs({ ownFolders })
    const job = await svc.start(req({ prompts: ['one'] }))
    await waitDone(svc, job.id)
    expect(ownFolders).not.toHaveBeenCalled()
    expect(sent()).toEqual(['a.png', 'a.png'])
    expect(job.files).toBeUndefined()
    expect(await readdir(join(folders.base, 'input')).catch(() => null)).toBeNull()
  })
})
