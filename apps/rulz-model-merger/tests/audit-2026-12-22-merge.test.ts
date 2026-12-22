// Fixes of the 2026-12-22 audit in the merge part: runner, graph, file checks and the job list.
import { win32 } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RECIPE, type MergeCheck, type MergeRecipe } from '@shared/merge'
import { DEFAULT_SETTINGS } from '@shared/types'
import { ComfyClient, ComfyError, type ComfyEventHandlers } from '../src/main/comfy/client'
import { buildMergeGraph, buildMergeModelSubgraph } from '../src/main/merge/graph'
import { blockNodeOptions, checkMerge, describeLoraFile, describeModelFile, normalizeKeys } from '../src/main/merge/inspect'
import { MergeRunner, type MergeClient } from '../src/main/merge/runner'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { OwnServer } from '../src/main/server/ownServer'
import { FakeProcessTable, FakeServerProcess, MemServerFiles } from './fixtures/fakeServer'
import { mergeRecipeSummary } from '../src/renderer/src/lib/history'
import { sourcesText } from '../src/renderer/src/lib/merge'

const files = new Map<string, SafetensorsHeader>()
vi.mock('../src/main/models/safetensors', () => ({
  readSafetensorsHeader: async (p: string) => {
    const h = files.get(p)
    if (!h) throw new Error(`no such file ${p}`)
    return h
  }
}))

type Tensors = Record<string, [string, number[]]>
const header = (tensors: Tensors, metadata: Record<string, string> = {}): SafetensorsHeader => ({
  tensors: Object.fromEntries(Object.entries(tensors).map(([k, [dtype, shape]]) => [k, { dtype, shape, offsets: [0, 0] as [number, number] }])),
  metadata,
  headerBytes: 10,
  fileBytes: 1000,
  headerSha256: 'x'
})
const each = (n: number, make: (i: number) => Tensors): Tensors => Object.assign({}, ...Array.from({ length: n }, (_, i) => make(i))) as Tensors
const blocks = (prefix: string, n = 10): Tensors => each(n, (i) => ({ [`${prefix}blocks.${i}.weight`]: ['BF16', [64, 64]] }))
const src = (name: string, h: SafetensorsHeader): { info: ReturnType<typeof describeModelFile>; header: SafetensorsHeader } => ({ info: describeModelFile(name, h), header: h })
const pair = (a: SafetensorsHeader, b: SafetensorsHeader): string[] =>
  checkMerge({ kind: 'diffusion', mode: 'weighted', a: src('a', a), b: src('b', b), c: null, objectInfo: {}, ramFreeBytes: null, loras: [] }).problems
const bake = (a: SafetensorsHeader, lora: SafetensorsHeader): MergeCheck =>
  checkMerge({ kind: 'diffusion', mode: 'bake', a: src('a', a), b: null, c: null, objectInfo: {}, ramFreeBytes: null, loras: [describeLoraFile('lora', lora, a, null)] })

const OWN_URL = 'http://127.0.0.1:8288'
const MODELS = 'C:\\ai\\models'
const OUT = 'C:\\app\\comfy\\output\\diffusion_models'
const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'merged' }
const info: Record<string, unknown> = {
  UNETLoader: { input: { required: { unet_name: [['a.safetensors', 'b.safetensors']] } } },
  LoraLoaderModelOnly: { input: { required: { lora_name: [['l.safetensors']] } } },
  ModelMergeSimple: {},
  ModelSave: {},
  ModelMergeFake: {
    input: { required: { model1: ['MODEL'], model2: ['MODEL'], 'x.': ['FLOAT', {}], 'blocks.0.': ['FLOAT', {}], 'blocks.1.': ['FLOAT', {}], 'final.': ['FLOAT', {}] } }
  }
}
const REFUSED = new ComfyError('Could not reach http://x: ECONNREFUSED', { unreachable: true })
const TIMEOUT = new ComfyError('No answer from http://x after 10 s.')
const http = (status: number): ComfyError => new ComfyError(`http://x answered HTTP ${status}`, { status })

function setup(own = true) {
  let ids = 0
  const f = {
    own,
    handlers: null as ComfyEventHandlers | null,
    /** Every call to the server fails with this. */
    down: null as Error | null,
    /** Only the interrupt call fails with this. */
    interruptDown: null as Error | null,
    polls: 0,
    pollMs: 2,
    queued: [] as Array<Record<string, { class_type: string; inputs: Record<string, unknown> }>>,
    outputs: [] as Array<{ name: string; mtime: number }>,
    moves: [] as string[],
    runner: null as unknown as MergeRunner
  }
  const answer = async <T>(v: T): Promise<T> => {
    if (f.down) throw f.down
    return v
  }
  const client: MergeClient = {
    objectInfo: () => answer(info),
    queuePrompt: async (prompt) => {
      f.queued.push(prompt as (typeof f.queued)[number])
      return answer({ promptId: `p${f.queued.length}`, number: 1 })
    },
    history: () => {
      f.polls++
      return answer(null)
    },
    queue: () => answer({ running: [`p${f.queued.length}`], pending: [] }),
    deletePending: () => answer(undefined),
    interrupt: async () => {
      if (f.interruptDown) throw f.interruptDown
      return answer(undefined)
    },
    openEvents: (_id, h) => {
      f.handlers = h
      return { close: () => undefined }
    }
  }
  f.runner = new MergeRunner({
    client: () => client,
    getConnection: async () => ({ url: OWN_URL, reachable: true, own, sharedQueueAccepted: true, version: '1' }),
    getOwnRecord: () => (own ? { baseDir: 'C:\\app\\comfy' } : null),
    ownSettings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '1',
    newId: () => `job-${++ids}`,
    files: {
      resolveModelsDir: async () => MODELS,
      freeMemoryBytes: async () => null,
      listOutputCandidates: async () => f.outputs.map((o) => ({ ...o, path: win32.join(OUT, o.name), sizeBytes: 1000 })),
      moveNoOverwrite: async (from) => {
        f.moves.push(from)
        return { path: 'C:\\moved', sidecar: null, sourceKept: null }
      }
    },
    writeText: async () => undefined,
    get pollMs() {
      return f.pollMs
    },
    findRetryMs: 1
  })
  return f
}
const job = (f: ReturnType<typeof setup>) => f.runner.jobs()[0]
const waitPolls = (f: ReturnType<typeof setup>, n: number): Promise<void> => {
  const until = f.polls + n
  return vi.waitFor(() => expect(f.polls).toBeGreaterThanOrEqual(until), { timeout: 5000, interval: 2 })
}
const saved = (tensors: Tensors, jobId: string): SafetensorsHeader => header(tensors, { modelmerger_recipe: JSON.stringify({ jobId }) })
/** Runs one merge to its end; the server saves `out` as merged_00001_. */
async function finish(f: ReturnType<typeof setup>, out: Tensors, mtime = 1, r: MergeRecipe = recipe) {
  const j = await f.runner.start(r)
  files.set(win32.join(OUT, 'merged_00001_.safetensors'), saved(out, j.id))
  f.outputs = [{ name: 'merged_00001_.safetensors', mtime }]
  f.handlers!.onSuccess!(j.promptId!)
  await vi.waitFor(() => expect(['done', 'error']).toContain(job(f).status))
  return job(f)
}
const setModels = (a: SafetensorsHeader, b = a): void => {
  files.set(`${MODELS}\\diffusion_models\\a.safetensors`, a)
  files.set(`${MODELS}\\diffusion_models\\b.safetensors`, b)
}

beforeEach(() => {
  files.clear()
  setModels(header(blocks('')))
})

describe('merge-1: a server that is gone during a merge', () => {
  it('ends the merge when the process of the own server has ended, and a new one can start', async () => {
    const f = setup()
    await f.runner.start(recipe)
    f.down = REFUSED
    f.runner.ownServerExited('http://127.0.0.1:9999')
    expect(f.runner.isBusy()).toBe(true)
    f.runner.ownServerExited(OWN_URL)
    expect(job(f)).toMatchObject({ status: 'error', error: expect.stringContaining('server stopped before the merge finished') })
    expect(f.runner.isBusy()).toBe(false)
    f.down = null
    expect((await f.runner.start(recipe)).status).toBe('queued')
  })
  it('does not call a merge of the own server failed from the connection alone', async () => {
    const f = setup()
    await f.runner.start(recipe)
    f.down = REFUSED
    await waitPolls(f, 80)
    expect(f.runner.isBusy()).toBe(true)
    await expect(f.runner.cancel('job-1')).rejects.toThrow(/Could not reach/)
    expect(f.runner.isBusy()).toBe(true)
  }, 15_000)
  it('the own server says exited only when its process is really gone', async () => {
    const base = 'C:\\b\\comfy'
    const proc = new FakeServerProcess({} as never)
    const server = new OwnServer({
      settings: () => ({ ...DEFAULT_SETTINGS.ownServer, baseDir: base }),
      probe: async () => ({ argv: ['--base-directory', base, '--port', '8288'], devices: ['cpu'] }),
      startProcess: () => {
        setTimeout(() => proc.announce(42), 1)
        return proc
      },
      queryProcess: (pid) => new FakeProcessTable().query(pid),
      sendCtrlC: async () => 0,
      killTree: async () => true,
      files: new MemServerFiles(),
      pollMs: 2
    })
    const exited: string[] = []
    server.on('exited', (url: string) => exited.push(url))
    expect((await server.start(8288)).status).toBe('running')
    // A stop that cannot confirm the end: the merge could still be writing.
    proc.stopEnds = 'never'
    expect((await server.stop()).status).toBe('error')
    expect(exited).toEqual([])
    proc.exit(1)
    expect(exited).toEqual([OWN_URL])
  })
  it('leaves a merge that is being checked alone: its file was saved', async () => {
    const f = setup()
    const j = await f.runner.start(recipe)
    files.set(win32.join(OUT, 'merged_00001_.safetensors'), saved(blocks('model.diffusion_model.'), j.id))
    f.outputs = [{ name: 'merged_00001_.safetensors', mtime: 1 }]
    f.handlers!.onSuccess!(j.promptId!)
    f.runner.ownServerExited(OWN_URL)
    await vi.waitFor(() => expect(job(f).status).toBe('done'))
  })
  it('gives up on a server by URL only after a long row of refused connections, never for slow answers', async () => {
    const f = setup(false)
    await f.runner.start(recipe)
    f.down = TIMEOUT
    await waitPolls(f, 80)
    expect(f.runner.isBusy()).toBe(true)
    f.down = REFUSED
    await waitPolls(f, 20)
    expect(f.runner.isBusy()).toBe(true)
    await vi.waitFor(() => expect(job(f).status).toBe('error'), { timeout: 5000 })
    expect(job(f).error).toMatch(/may still finish there/)
    expect(f.runner.isBusy()).toBe(false)
  }, 15_000)
  it.each([
    ['refuses', REFUSED],
    ['never answers', TIMEOUT],
    ['is gone behind a tunnel (502)', http(502)],
    ['is slow behind a tunnel (504)', http(504)]
  ])('Cancel ends a merge on a server by URL that %s', async (_what, down) => {
    const f = setup(false)
    await f.runner.start(recipe)
    f.down = down
    await waitPolls(f, 6)
    expect(await f.runner.cancel('job-1')).toMatchObject({ status: 'cancelled', error: expect.stringContaining('may still finish there') })
    expect(f.runner.isBusy()).toBe(false)
  })
  it('Cancel is not given up when the server answered the last poll', async () => {
    const f = setup(false)
    f.pollMs = 3_600_000
    await f.runner.start(recipe)
    f.down = TIMEOUT
    await expect(f.runner.cancel('job-1')).rejects.toThrow(/No answer/)
    expect(f.runner.isBusy()).toBe(true)
  })
  it.each([true, false])('Cancel does not call a merge cancelled that still runs because only the interrupt failed (own: %s)', async (own) => {
    const f = setup(own)
    await f.runner.start(recipe)
    f.interruptDown = TIMEOUT
    await expect(f.runner.cancel('job-1')).rejects.toThrow(/No answer.*still running/)
    expect(f.runner.isBusy()).toBe(true)
    f.interruptDown = null
    expect((await f.runner.cancel('job-1')).status).toBe('cancelled')
  })
  it.each([
    [502, 'error'],
    [530, 'error'],
    [503, 'queued'],
    [504, 'queued'],
    [524, 'queued']
  ])('a long row of HTTP %i from a tunnel leaves the merge as %s', async (status, end) => {
    const f = setup(false)
    await f.runner.start(recipe)
    f.down = http(status)
    if (end === 'error') await vi.waitFor(() => expect(job(f).status).toBe('error'), { timeout: 5000 })
    else await waitPolls(f, 80)
    expect(job(f).status).toBe(end)
  }, 15_000)
  it('the client tells a refused connection from a timeout', async () => {
    const no = new ComfyClient(OWN_URL, { fetch: (async () => Promise.reject(new TypeError('fetch failed'))) as typeof fetch })
    await expect(no.queue()).rejects.toMatchObject({ unreachable: true })
    const slow = new ComfyClient(OWN_URL, {
      timeoutMs: 5,
      fetch: ((_u: unknown, init: RequestInit) => new Promise((_r, reject) => init.signal!.addEventListener('abort', () => reject(new Error('aborted'))))) as typeof fetch
    })
    await expect(slow.queue()).rejects.toMatchObject({ unreachable: undefined })
  })
})

describe('merge-2: files with the prefix net. (Anima Base)', () => {
  const base = header(blocks('net.'))
  it('merges with a file that has the usual prefix', () => {
    expect(pair(base, header(blocks('model.diffusion_model.')))).toEqual([])
  })
  it('takes a fitting LoRA and fits a block node', () => {
    const lora = header(each(10, (i) => ({ [`diffusion_model.blocks.${i}.lora_down.weight`]: ['BF16', [4, 64]], [`diffusion_model.blocks.${i}.lora_up.weight`]: ['BF16', [64, 4]] })))
    expect(bake(base, lora).problems).toEqual([])
    const node = blockNodeOptions({ ModelMergeFake: { input: { required: { model1: ['MODEL'], model2: ['MODEL'], 'blocks.': ['FLOAT', {}] } } } }, base)[0]
    expect(node.match).toBe(1)
  })
  it('the saved file, which has the usual prefix, passes the check', async () => {
    setModels(base)
    expect((await finish(setup(), blocks('model.diffusion_model.'))).output!.verify).toMatchObject({ ok: true, missingKeys: 0, extraKeys: 0 })
  })
  it('a few keys that only start with net. are no prefix', () => {
    expect(normalizeKeys(header({ ...blocks(''), 'net.0.weight': ['BF16', [1]] })).prefix).toBe('')
  })
})

describe('merge-3 and merge-9: LoRA names ComfyUI maps itself', () => {
  const unet = header(each(4, (i) => ({ [`model.diffusion_model.input_blocks.${i}.1.transformer_blocks.0.attn1.to_q.weight`]: ['F16', [320, 320]] })))
  const kohya = header(
    each(4, (i) => ({
      [`lora_unet_down_blocks_${i}_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight`]: ['F16', [8, 320]],
      [`lora_unet_down_blocks_${i}_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight`]: ['F16', [320, 8]]
    }))
  )
  it('an SD 1.5 kohya LoRA is not refused, the app says it cannot check it', () => {
    const c = bake(unet, kohya)
    expect(c.problems).toEqual([])
    expect(c.warnings.join()).toMatch(/cannot check it before baking/)
  })
  it('it is still refused for a model that is no UNet', () => {
    expect(bake(header(blocks('')), kohya).problems.join()).toMatch(/none of its 4 layers are in A/)
  })
  it.each([
    ['unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor.to_q', '_lora.down.weight', '_lora.up.weight'],
    ['unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q', '.lora_linear_layer.down.weight', '.lora_linear_layer.up.weight'],
    ['transformer_blocks.0.attn1.to_q', '.lora_A', '.lora_B']
  ])('reads the layers of %s%s', (layer, down, up) => {
    const c = bake(unet, header({ [layer + down]: ['F16', [8, 320]], [layer + up]: ['F16', [320, 8]] }))
    expect(c.problems).toEqual([])
    expect(c.loras[0]).toMatchObject({ format: 'LoRA', rank: 8, modules: 1 })
  })
})

describe('merge-4: skipped LoRA weights are counted in every run', () => {
  const nodes = (prompt: Record<string, unknown>): Array<Record<string, unknown>> =>
    Object.values(prompt as Record<string, { class_type: string; inputs: Record<string, unknown> }>).filter((n) => n.class_type.startsWith('LoraLoader')).map((n) => n.inputs)
  it.each(['diffusion', 'checkpoint'] as const)('the LoRA loaders of a %s merge run again in each job, those of a sweep stay cached', (kind) => {
    const r: MergeRecipe = { ...recipe, kind, loras: [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }, { name: 'm.safetensors', strength: 1, clipStrength: 1 }] }
    expect(nodes(buildMergeGraph(r, { jobId: 'j1' }).prompt).map((i) => i.rulz_job_id)).toEqual(['j1', 'j1'])
    expect(nodes(buildMergeModelSubgraph(r, 'x').nodes).some((i) => 'rulz_job_id' in i)).toBe(false)
  })
})

describe('merge-5: a file name that became free again', () => {
  const good = blocks('model.diffusion_model.')
  it('finds the second result under the name of the first', async () => {
    const f = setup()
    await finish(f, good, 1)
    expect(await finish(f, good, 2)).toMatchObject({ id: 'job-2', status: 'done', output: { relPath: 'diffusion_models/merged_00001_.safetensors' } })
  })
  it('does not move the second file for the first merge', async () => {
    const f = setup()
    await finish(f, good, 1)
    await finish(f, good, 2)
    await expect(f.runner.moveToModels('job-1')).rejects.toThrow(/no longer the one this merge saved/)
    expect(f.moves).toEqual([])
    expect((await f.runner.moveToModels('job-2')).output!.movedTo).toBe('C:\\moved')
  })
})

describe('merge-6: files in the older quantized layouts', () => {
  const n = 10
  const old = header({
    scaled_fp8: ['F8_E4M3', [2]],
    ...each(n, (i) => ({ [`blocks.${i}.weight`]: ['F8_E4M3', [64, 64]], [`blocks.${i}.scale_weight`]: ['F32', [1]], [`blocks.${i}.scale_input`]: ['F32', [1]] }))
  })
  const out = (scale = true): Tensors =>
    each(n, (i) => ({
      [`model.diffusion_model.blocks.${i}.weight`]: ['F8_E4M3', [64, 64]],
      [`model.diffusion_model.blocks.${i}.comfy_quant`]: ['U8', [27]],
      ...(scale || i > 0 ? { [`model.diffusion_model.blocks.${i}.weight_scale`]: ['F32', [1]] as [string, number[]] } : {})
    }))
  it('a correct result of an old scaled fp8 file passes, a missing scale does not', async () => {
    setModels(old)
    expect((await finish(setup(), out())).output!.verify).toMatchObject({ ok: true, missingKeys: 0, extraKeys: 0 })
    expect((await finish(setup(), out(false))).output!.verify).toMatchObject({ ok: false, missingKeys: 1 })
  })
  it('a correct result of a file with _quantization_metadata passes', async () => {
    setModels(header(each(n, (i) => ({ [`blocks.${i}.weight`]: ['F8_E4M3', [64, 64]], [`blocks.${i}.weight_scale`]: ['F32', [1]] })), { _quantization_metadata: '{"layers":{}}' }))
    expect((await finish(setup(), out())).output!.verify).toMatchObject({ ok: true, extraKeys: 0 })
  })
  it('quantization data in a plain model still counts as extra', async () => {
    setModels(header(each(n, (i) => ({ [`blocks.${i}.weight`]: ['BF16', [64, 64]] }))))
    expect((await finish(setup(), out())).output!.verify).toMatchObject({ ok: false, extraKeys: 20 })
  })
  it('old and new fp8 files are the same model type', () => {
    expect(pair(old, header(out()))).toEqual([])
  })
})

describe('merge-7: two files that both mix formats', () => {
  const int8 = (i: number, shape = [64, 64]): Tensors => ({ [`blocks.${i}.weight`]: ['I8', shape], [`blocks.${i}.weight_scale`]: ['F32', [shape[0], 1]] })
  const nvfp4 = (i: number): Tensors => ({
    [`blocks.${i}.weight`]: ['U8', [64, 32]],
    [`blocks.${i}.weight_scale`]: ['F8_E4M3', [64, 4]],
    [`blocks.${i}.weight_scale_2`]: ['F32', []]
  })
  const w6 = (i: number): Tensors => ({ [`blocks.${i}.weight`]: ['I8', [64, 48]], [`blocks.${i}.weight_s_rel`]: ['U8', [64, 4]], [`blocks.${i}.weight_s_channel`]: ['F32', [64]] })
  const mixA = header(each(20, (i) => (i % 2 ? int8(i) : nvfp4(i))))
  it('can be merged when they pack the same layer differently', () => {
    expect(describeModelFile('a', mixA).quantLabel).toBe('mixed')
    expect(pair(mixA, header(each(20, (i) => (i % 2 ? nvfp4(i) : int8(i)))))).toEqual([])
    expect(pair(mixA, header(each(20, w6)))).toEqual([])
  })
  it('int8 files with one scale per row and one per tensor can be merged', () => {
    expect(pair(header(each(10, (i) => int8(i))), header(each(10, (i) => ({ ...int8(i), [`blocks.${i}.weight_scale`]: ['F32', []] }))))).toEqual([])
  })
  it('a layer of another size is still found', () => {
    expect(pair(mixA, header(each(20, (i) => int8(i, [64, 128])))).join()).toMatch(/20 layers with a different shape/)
  })
})

describe('merge-8: weights no block input covers take the share of A', () => {
  it('the first block value sent is an untouched one, in any order of touching', () => {
    const r: MergeRecipe = { ...recipe, mode: 'blocks', blockNode: 'ModelMergeFake', ratio: 0.5, blocks: { 'final.': 0, 'x.': 0.25, 'blocks.0.': 0.5, 'blocks.1.': 0.5 } }
    const node = Object.values(buildMergeGraph(r).prompt as Record<string, { class_type: string; inputs: Record<string, unknown> }>).find((n) => n.class_type === 'ModelMergeFake')!
    const sent = Object.entries(node.inputs).filter(([, v]) => typeof v === 'number')
    expect(sent[0][1]).toBe(0.5)
    expect(Object.fromEntries(sent)).toEqual(r.blocks)
  })
})

describe('merge-10: the files named in the job list', () => {
  it('names C only when the merge used it', () => {
    const r = { a: 'x\\a.safetensors', b: 'b.safetensors', c: 'c.safetensors' }
    expect(sourcesText({ ...r, mode: 'weighted' })).toBe('a.safetensors and b.safetensors')
    expect(sourcesText({ ...r, mode: 'blocks' })).toBe('a.safetensors and b.safetensors')
    expect(sourcesText({ ...r, mode: 'bake' })).toBe('a.safetensors')
    expect(sourcesText({ ...r, mode: 'addDifference' })).toBe('a.safetensors and b.safetensors and c.safetensors')
  })
})

describe('queue-history-1: a finished Per block merge keeps the blocks the user set', () => {
  it('in the job, while the server gets every block; a reopened one follows a new share of A', async () => {
    const f = setup()
    const r: MergeRecipe = { ...recipe, mode: 'blocks', blockNode: 'ModelMergeFake', ratio: 0.5, blocks: { 'final.': 0 } }
    const j = await finish(f, blocks('model.diffusion_model.'), 1, r)
    expect(j.recipe).toEqual(r)
    expect(mergeRecipeSummary(j.recipe)).toBe(mergeRecipeSummary(r))
    const sent = (i: number): Record<string, unknown> => Object.values(f.queued[i]).find((n) => n.class_type === 'ModelMergeFake')!.inputs
    expect(sent(0)).toMatchObject({ 'final.': 0, 'x.': 0.5, 'blocks.0.': 0.5, 'blocks.1.': 0.5 })
    await f.runner.start({ ...j.recipe, ratio: 0.9 })
    expect(sent(1)).toMatchObject({ 'final.': 0, 'x.': 0.9, 'blocks.0.': 0.9, 'blocks.1.': 0.9 })
  })
})
