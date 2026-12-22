// Audit of 2026-12-22: sample grids, their scores and the workflow a measurement uses.
import { promises as fs } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { axisLabel, type GridJob, type GridRecord, type GridRequest } from '@shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import { ComfyClient, ComfyError, type ComfyEventHandlers } from '../src/main/comfy/client'
import { renderPrompt, waitForPrompt, type RenderState } from '../src/main/grid/render'
import { ScoreStore } from '../src/main/grid/scoreStore'
import { GridService, type GridClient } from '../src/main/grid/service'
import { buildGridPrompt, buildMeasureWorkflow, inspectTemplate } from '../src/main/grid/template'
import { GRID_IMAGE_MAX_PIXELS, layoutGrid } from '../src/renderer/src/lib/grid'
import { makeGrid } from './scores-helpers'

type Api = Record<string, { class_type: string; inputs: Record<string, unknown> }>

const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }
const n = (class_type: string, inputs: Record<string, unknown>): Api[string] => ({ class_type, inputs })

/** Flux Fill / canny / depth: both conditionings pass through `mid` (node 38), FluxGuidance on the positive side. */
const fluxTemplate = (mid: Api[string]): Api => ({
  '1': n('UNETLoader', { unet_name: 'base.safetensors', weight_dtype: 'default' }),
  '7': n('CLIPTextEncode', { text: 'old negative', clip: ['34', 0] }),
  '8': n('VAEDecode', { samples: ['31', 0], vae: ['32', 0] }),
  '9': n('SaveImage', { filename_prefix: 'f', images: ['8', 0] }),
  '17': n('LoadImage', { image: 'i.png' }),
  '23': n('CLIPTextEncode', { text: 'old positive', clip: ['34', 0] }),
  '26': n('FluxGuidance', { guidance: 30, conditioning: ['23', 0] }),
  '31': n('KSampler', { seed: 1, steps: 20, model: ['1', 0], positive: ['38', 0], negative: ['38', 1], latent_image: ['38', 2] }),
  '32': n('VAELoader', { vae_name: 'v.safetensors' }),
  '34': n('DualCLIPLoader', { clip_name1: 'a', clip_name2: 'b' }),
  '38': mid,
  '50': n('ControlNetLoader', { control_net_name: 'c' })
})
const inpaint = (): Api[string] => n('InpaintModelConditioning', { positive: ['26', 0], negative: ['7', 0], vae: ['32', 0], pixels: ['17', 0], mask: ['17', 1] })
const controlNet = (): Api[string] => n('ControlNetApplyAdvanced', { positive: ['26', 0], negative: ['7', 0], control_net: ['50', 0], image: ['17', 0], strength: 0.6 })

describe('the prompt of a template', () => {
  it('goes to the positive encoder when both conditionings pass through one node', () => {
    for (const mid of [inpaint(), controlNet()]) {
      const t = fluxTemplate(mid)
      const info = inspectTemplate(t, 'f.json')
      expect(info.error).toBeNull()
      expect(info.promptInput).toMatchObject({ id: '23', input: 'text' })
      expect(info.defaultPrompt).toBe('old positive')
      for (const p of [buildGridPrompt(t, info, recipe, 'NEW', 5) as Api, buildMeasureWorkflow(t, info, 'NEW') as Api]) {
        expect(p['23'].inputs.text).toBe('NEW')
        expect(p['7'].inputs.text).toBe('old negative')
      }
    }
  })

  it('does not warn about a shared text node when only the positive side of the negative chain has it', () => {
    const t = fluxTemplate(inpaint())
    // The negative output passes one more node, so the sampler's two links come from different nodes.
    t['40'] = n('ConditioningSetTimestepRange', { conditioning: ['38', 1], start: 0, end: 1 })
    t['7'] = n('ConditioningZeroOut', { conditioning: ['23', 0] })
    t['31'].inputs.negative = ['40', 0]
    expect(inspectTemplate(t, 'f.json').warnings.join(' ')).not.toMatch(/same text node/)
    // A node without a negative input gives its positive on both outputs: there the text is shared.
    delete t['38'].inputs.negative
    expect(inspectTemplate(t, 'f.json').warnings.join(' ')).toMatch(/same text node/)
  })

  it('fills every prompt input of the SD3 and HiDream encoders', () => {
    for (const [cls, keys] of [
      ['CLIPTextEncodeSD3', ['clip_l', 'clip_g', 't5xxl']],
      ['CLIPTextEncodeHiDream', ['clip_l', 'clip_g', 't5xxl', 'llama']]
    ] as const) {
      const t = fluxTemplate(inpaint())
      t['23'] = n(cls, { ...Object.fromEntries(keys.map((k) => [k, 'old'])), clip: ['34', 0] })
      const p = buildGridPrompt(t, inspectTemplate(t, 's.json'), recipe, 'NEW', 5) as Api
      for (const k of keys) expect(p['23'].inputs[k]).toBe('NEW')
      expect(p['23'].inputs.clip).toEqual(['34', 0])
    }
  })
})

describe('the walk to the positive prompt', () => {
  /** The nodes whose text the grid prompt replaced. */
  const filled = (t: Api): string[] => {
    const info = inspectTemplate(t, 'w.json')
    expect(info.error).toBeNull()
    const p = buildGridPrompt(t, info, recipe, 'NEW', 5) as Api
    return Object.keys(p).filter((id) => Object.values(p[id].inputs).includes('NEW'))
  }

  it('does not enter a text-driven detector that makes the mask or control image', () => {
    const dino = n('GroundingDinoSAMSegment', { prompt: 'face', image: ['17', 0] })
    const mask = fluxTemplate(inpaint())
    mask['38'].inputs.mask = ['62', 1]
    mask['62'] = dino
    expect(filled(mask)).toEqual(['23'])
    const control = fluxTemplate(controlNet())
    control['38'].inputs.image = ['62', 0]
    control['62'] = dino
    expect(filled(control)).toEqual(['23'])
    // SAM 3 takes its text as a conditioning, nearer than the positive encoder.
    const sam = fluxTemplate(inpaint())
    sam['38'].inputs.mask = ['62', 0]
    sam['38'].inputs.positive = ['27', 0]
    sam['27'] = n('ReferenceLatent', { conditioning: ['26', 0], latent: ['28', 0] })
    sam['28'] = n('VAEEncode', { pixels: ['17', 0], vae: ['32', 0] })
    sam['62'] = n('SAM3_Detect', { image: ['17', 0], conditioning: ['64', 0] })
    sam['64'] = n('CLIPTextEncode', { text: 'face', clip: ['34', 0] })
    expect(filled(sam)).toEqual(['23'])
  })

  it('stays off inputs named negative_A and negative_B', () => {
    const pair = n('PairConditioningCombine', { positive_A: ['26', 0], negative_A: ['7', 0], positive_B: ['26', 0], negative_B: ['7', 0] })
    expect(filled(fluxTemplate(pair))).toEqual(['23'])
  })

  it('leaves the motion prompt of WanAnimate2ToVideo (positive_pose) alone', () => {
    // The pose encoder is nearer than the main one, which has FluxGuidance in front.
    const t = fluxTemplate(n('WanAnimate2ToVideo', { positive_pose: ['63', 0], positive: ['26', 0], negative: ['7', 0], vae: ['32', 0] }))
    t['63'] = n('CLIPTextEncode', { text: 'the person dances', clip: ['34', 0] })
    expect(filled(t)).toEqual(['23'])
  })

  it('passes through switches and reroutes, and follows other inputs when no conditioning leads to a text', () => {
    const t = fluxTemplate(inpaint())
    t['38'].inputs.positive = ['60', 0]
    t['60'] = n('Switch', { condition: ['61', 0], if_true: ['26', 0], if_false: ['26', 0] })
    t['61'] = n('Compare', { a: 1, b: 2 })
    expect(filled(t)).toEqual(['23'])
    // An encoder that takes its text through an input of another name.
    t['23'] = n('MyEncoder', { conditioning: ['65', 0], caption: ['66', 0] })
    t['65'] = n('EmptyConditioning', {})
    t['66'] = n('TextBox', { text: 'old' })
    expect(filled(t)).toEqual(['66'])
  })

  it('sets the text of an encoder fed by a primitive string', () => {
    const t = fluxTemplate(inpaint())
    t['23'].inputs.text = ['66', 0]
    t['66'] = n('PrimitiveStringMultiline', { value: 'old' })
    expect(inspectTemplate(t, 'w.json').defaultPrompt).toBe('old')
    expect(filled(t)).toEqual(['23'])
  })

  it('finds the prompt of a DualCFGGuider and of a HunyuanDiT encoder', () => {
    const t = fluxTemplate(inpaint())
    t['31'] = n('SamplerCustomAdvanced', { guider: ['41', 0], noise: ['40', 0], latent_image: ['38', 2] })
    t['40'] = n('RandomNoise', { noise_seed: 1 })
    t['41'] = n('DualCFGGuider', { model: ['1', 0], cond1: ['38', 0], cond2: ['7', 0], negative: ['38', 1] })
    expect(filled(t)).toEqual(['23'])
    t['23'] = n('CLIPTextEncodeHunyuanDiT', { clip: ['34', 0], bert: 'old', mt5xl: 'old' })
    const p = buildGridPrompt(t, inspectTemplate(t, 'd.json'), recipe, 'NEW', 5) as Api
    expect(p['23'].inputs).toMatchObject({ bert: 'NEW', mt5xl: 'NEW' })
  })

  it('finds the prompt of a Lumina 2 encoder, not the one of a detector', () => {
    const t = fluxTemplate(inpaint())
    t['23'] = n('CLIPTextEncodeLumina2', { clip: ['34', 0], system_prompt: 'superior', user_prompt: 'old' })
    t['38'].inputs.mask = ['62', 1]
    t['62'] = n('GroundingDinoSAMSegment', { prompt: 'face', image: ['17', 0] })
    expect(filled(t)).toEqual(['23'])
    expect(inspectTemplate(t, 'l.json').promptInput).toMatchObject({ id: '23', input: 'user_prompt' })
  })
})

describe('a seed computed by another node', () => {
  it('is replaced by the chosen seed', () => {
    const t = fluxTemplate(inpaint())
    t['31'].inputs.seed = ['50', 0]
    t['50'] = n('ComfyMathExpression', { expression: 'a*2', 'values.a': ['51', 0] })
    t['51'] = n('PrimitiveInt', { value: 5 })
    const info = inspectTemplate(t, 's.json')
    expect(info.seedInputs).toEqual([{ id: '31', input: 'seed' }])
    for (const seed of [11, 12]) expect((buildGridPrompt(t, info, recipe, 'x', seed) as Api)['31'].inputs.seed).toBe(seed)
  })

  it('is kept when it follows a seed the grid already sets', () => {
    const t = fluxTemplate(inpaint())
    t['31'].inputs.seed = ['51', 0]
    t['8'].inputs.samples = ['33', 0]
    t['33'] = n('KSampler', { ...t['31'].inputs, seed: ['50', 0], latent_image: ['31', 0] })
    t['50'] = n('ComfyMathExpression', { expression: 'a+1', 'values.a': ['51', 0] })
    t['51'] = n('PrimitiveInt', { value: 5 })
    const info = inspectTemplate(t, 's.json')
    expect(info.seedInputs).toEqual([{ id: '51', input: 'value' }])
    const p = buildGridPrompt(t, info, recipe, 'x', 11) as Api
    expect(p['51'].inputs.value).toBe(11)
    expect(p['33'].inputs.seed).toEqual(['50', 0])
  })
})

describe('a server that is busy but alive', () => {
  const slow = (): ComfyError => new ComfyError('No answer from http://x/history/p1 after 10 s.')
  const refused = (): ComfyError => new ComfyError('Could not reach http://x: ECONNREFUSED', { unreachable: true })
  const entry = (promptId: string): unknown => ({ promptId, completed: true, statusStr: 'success', images: [{ nodeId: '9', image: { filename: 'o.png', subfolder: '', type: 'temp' } }], error: null })
  const state = (client: Record<string, unknown>): RenderState => ({
    client: client as unknown as GridClient,
    promptId: null,
    cancelled: false,
    outcomes: new Map(),
    wake: null,
    cancelRequested: false,
    cancelling: null,
    submitting: null
  })
  const timing = { pollMs: 2, historyRetryMs: 1 }
  /** A function that fails with `error` for its first `times` calls. */
  const after = <T>(times: number, error: () => Error, value: (...a: string[]) => T) => {
    let calls = 0
    return async (...a: string[]): Promise<T> => {
      if (calls++ < times) throw error()
      return value(...a)
    }
  }

  it('is waited for: timeouts of history and view do not end the render', async () => {
    const st = state({
      queuePrompt: async () => ({ promptId: 'p1', number: 1 }),
      history: after(12, slow, entry),
      queue: async () => ({ running: [], pending: [] }),
      viewImage: after(5, slow, () => Buffer.from('PNG'))
    })
    expect(await renderPrompt(st, {}, new Set(['9']), 'c', timing)).toMatchObject({ status: 'ok' })
    // The same looks after the end was told by the websocket.
    const st2 = state({
      queuePrompt: async () => ({ promptId: 'p1', number: 1 }),
      history: after(12, slow, entry),
      viewImage: async () => Buffer.from('PNG')
    })
    st2.outcomes.set('p1', { ok: true, message: '' })
    expect(await renderPrompt(st2, {}, new Set(['9']), 'c', timing)).toMatchObject({ status: 'ok' })
  })

  it('is given up after refused connections, or after a long silence', async () => {
    await expect(waitForPrompt(state({ history: after(3, refused, entry) }), 'p1', timing)).rejects.toThrow(/Lost the connection.*ECONNREFUSED/)
    await expect(waitForPrompt(state({ history: after(1e9, slow, entry) }), 'p1', { ...timing, silentMs: 30 })).rejects.toThrow(/Lost the connection.*No answer/)
  })

  it('is given up soon once a cancel could not reach it', async () => {
    const st = state({ history: after(1e9, slow, entry) })
    st.cancelFailed = true
    await expect(waitForPrompt(st, 'p1', timing)).rejects.toThrow(/Lost the connection.*No answer/)
  }, 3000)

  it('gets longer to accept a prompt that could not be found again, and the usual time otherwise', async () => {
    vi.useFakeTimers()
    try {
      const hang = ((_u: unknown, init: RequestInit) => new Promise((_, no) => init.signal?.addEventListener('abort', () => no(new Error('aborted'))))) as unknown as typeof fetch
      const client = new ComfyClient('http://127.0.0.1:8188', { fetch: hang })
      const texts: string[] = []
      void client.queuePrompt({}, 'c').catch((e: Error) => texts.push(e.message))
      void client.queuePrompt({}, 'c', undefined, 'my-id').catch((e: Error) => texts.push(e.message))
      await vi.advanceTimersByTimeAsync(11_000)
      expect(texts).toEqual([expect.stringContaining('after 10 s')])
      await vi.advanceTimersByTimeAsync(50_000)
      expect(texts[1]).toContain('after 60 s')
    } finally {
      vi.useRealTimers()
    }
  })

  it('finds a prompt again whose submit got no answer in time', async () => {
    let id = ''
    const client = {
      queuePrompt: async (_p: unknown, _c: string, _e: unknown, wanted: string) => {
        id = wanted
        throw slow()
      },
      history: async (promptId: string) => (promptId === id ? entry(promptId) : null),
      queue: async () => ({ running: [], pending: [] }),
      viewImage: async () => Buffer.from('PNG')
    }
    const st = state(client)
    expect(await renderPrompt(st, {}, new Set(['9']), 'c', timing)).toMatchObject({ status: 'ok' })
    expect(st.promptId).toBe(id)
    // The server never took it: only this image fails.
    const none = await renderPrompt(state({ ...client, history: async () => null }), {}, new Set(['9']), 'c', timing)
    expect(none).toMatchObject({ status: 'error', message: expect.stringMatching(/did not take this prompt/) })
  })

  it('gets the prompt id the app made', async () => {
    let body: Record<string, unknown> = {}
    const fetchFn = (async (_url: unknown, init: RequestInit) => {
      body = JSON.parse(String(init.body)) as Record<string, unknown>
      return new Response(JSON.stringify({ prompt_id: 'x', number: 1 }))
    }) as unknown as typeof fetch
    await new ComfyClient('http://127.0.0.1:1', { fetch: fetchFn }).queuePrompt({}, 'c', undefined, 'id-1')
    expect(body).toEqual({ prompt: {}, client_id: 'c', prompt_id: 'id-1' })
  })
})

describe('the workflow a measurement uses', () => {
  it('has literal seeds and steps where the template links them, so the engine can set them', () => {
    const t = fluxTemplate(inpaint())
    t['20'] = n('PrimitiveInt', { value: 777 })
    t['21'] = n('PrimitiveInt', { value: 30 })
    t['22'] = n('Reroute', { value: ['21', 0] })
    t['31'].inputs.seed = ['20', 0]
    t['31'].inputs.steps = ['21', 0]
    const wf = buildMeasureWorkflow(t, inspectTemplate(t, 'f.json'), 'x') as Api
    expect(wf['31'].inputs).toMatchObject({ seed: 777, steps: 30, model: ['1', 0] })
    expect(wf['20']).toBeUndefined()
    expect(wf['21']).toBeUndefined()
    expect(t['31'].inputs.seed).toEqual(['20', 0])
    // A computed value cannot be read, but the engine still needs a whole number to replace.
    t['31'].inputs.steps = ['22', 0]
    t['31'].inputs.seed = ['22', 0]
    const computed = buildMeasureWorkflow(t, inspectTemplate(t, 'f.json'), 'x') as Api
    expect(Number.isInteger(computed['31'].inputs.steps)).toBe(true)
    expect(Number.isInteger(computed['31'].inputs.seed)).toBe(true)
  })
})

describe('GridService', () => {
  let root: string
  let gridsDir: string
  let tplPath: string
  let queued: Api[]
  let unetLists: string[][]
  let infoCalls: number
  let dead: boolean
  let stopped: string[]

  const gone = (): void => {
    if (dead) throw new Error('connect ECONNREFUSED')
  }
  const client = (): GridClient => {
    let h: ComfyEventHandlers | null = null
    const c = {
      objectInfo: async () => {
        const list = unetLists[Math.min(infoCalls++, unetLists.length - 1)]
        return { UNETLoader: { input: { required: { unet_name: [list] } } } }
      },
      queuePrompt: async (prompt: Record<string, unknown>) => {
        queued.push(prompt as Api)
        const promptId = `p${queued.length}`
        setTimeout(() => dead || h?.onSuccess?.(promptId), 1)
        return { promptId, number: 1 }
      },
      history: async (promptId: string) => {
        gone()
        return { promptId, completed: true, statusStr: 'success', images: [{ nodeId: '9', image: { filename: 'o.png', subfolder: '', type: 'temp' } }], error: null }
      },
      queue: async () => {
        gone()
        return { running: [], pending: [] }
      },
      deletePending: async (ids: string[]) => {
        stopped.push(...ids)
        gone()
      },
      interrupt: async () => gone(),
      viewImage: async () => Buffer.from('PNG'),
      openEvents: (_id: string, handlers: ComfyEventHandlers) => {
        h = handlers
        return { close: () => undefined }
      }
    }
    return c as unknown as GridClient
  }
  const service = (): GridService => {
    const c = client()
    let seq = 0
    return new GridService({
      client: () => c,
      getConnection: async () => ({ url: 'http://127.0.0.1:8188', reachable: true, own: true, sharedQueueAccepted: true, version: '0.46' }),
      appVersion: '1',
      gridsDir,
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: async () => undefined,
      openPath: async () => undefined,
      newId: () => `g${++seq}`,
      listModelFiles: async () => ['base.safetensors', 'quantized/base_int8.safetensors'],
      pollMs: 5,
      historyRetryMs: 1
    })
  }
  const request = (): GridRequest => ({
    recipe,
    axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['base.safetensors', 'quantized/base_int8.safetensors'] },
    prompts: ['one'],
    seed: 5,
    templatePath: tplPath
  })
  const ended = async (svc: GridService, id: string): Promise<GridJob> => {
    await vi.waitFor(async () => expect((await svc.getJob(id))?.status).not.toBe('running'), { timeout: 4500, interval: 5 })
    return (await svc.getJob(id)) as GridJob
  }

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), 'grid-audit-'))
    gridsDir = join(root, 'grids')
    tplPath = join(root, 'tpl.json')
    await writeFile(tplPath, JSON.stringify(fluxTemplate(inpaint())))
    queued = []
    infoCalls = 0
    dead = false
    stopped = []
    unetLists = [['base.safetensors', 'quantized\\base_int8.safetensors']]
  })
  afterEach(async () => {
    vi.restoreAllMocks()
    await rm(root, { recursive: true, force: true })
  })

  it('sends a model file in a sub-folder with the spelling the server lists', async () => {
    const svc = service()
    const job = await svc.start(request())
    expect((await ended(svc, job.id)).status).toBe('done')
    expect(queued.map((p) => p['1'].inputs.unet_name)).toEqual(['base.safetensors', 'quantized\\base_int8.safetensors'])
    // The record keeps the app's own spelling.
    expect(job.request.axis.models).toEqual(['base.safetensors', 'quantized/base_int8.safetensors'])
  })

  it('looks at the server list again when a cached one lacks a file that is on disk', async () => {
    unetLists = [['base.safetensors'], ['base.safetensors', 'quantized\\base_int8.safetensors']]
    const svc = service()
    await svc.serverObjectInfo('http://127.0.0.1:8188', client())
    infoCalls = 1
    const job = await svc.start(request())
    await ended(svc, job.id)
    expect(queued[1]['1'].inputs.unet_name).toBe('quantized\\base_int8.safetensors')
  })

  it('a start whose grid.json cannot be written leaves nothing running', async () => {
    // A folder where the first grid's temporary file goes.
    await mkdir(join(gridsDir, 'g1', 'grid.json.tmp'), { recursive: true })
    const svc = service()
    await expect(svc.start(request())).rejects.toThrow(/could not be saved/)
    expect(svc.isBusy()).toBe(false)
    expect(await svc.list()).toEqual([])
    const second = await svc.start(request())
    expect((await ended(svc, second.id)).status).toBe('done')
  })

  it('ends a sweep whose server died, also after a cancel that could not reach it', async () => {
    const svc = service()
    const job = await svc.start(request())
    dead = true
    await vi.waitFor(() => expect(queued).toHaveLength(1))
    await svc.cancel(job.id).catch(() => undefined)
    stopped = []
    const out = await ended(svc, job.id)
    expect(out.status).toBe('error')
    expect(out.error).toMatch(/Lost the connection/)
    // The server may only have been silent: it is told to drop the prompt.
    await vi.waitFor(() => expect(stopped).toEqual(['p1']))
    expect(svc.isBusy()).toBe(false)
  })

  /** One EPERM (as Windows gives while a scanner holds the file) for the first rename that `hit` picks. */
  const lockOnce = (hit: (from: string) => Promise<boolean>): { locked: () => boolean } => {
    const real = fs.rename.bind(fs)
    let done = false
    vi.spyOn(fs, 'rename').mockImplementation(async (from, to) => {
      if (!done && (await hit(String(from)))) {
        done = true
        throw Object.assign(new Error('EPERM: operation not permitted, rename'), { code: 'EPERM' })
      }
      await real(from, to)
    })
    return { locked: () => done }
  }

  it('keeps the final state when grid.json is locked for a moment, also for stars of an older grid', async () => {
    const lock = lockOnce(async (from) => (JSON.parse(await readFile(from, 'utf8')) as GridRecord).job.status === 'done')
    const svc = service()
    const job = await svc.start(request())
    await ended(svc, job.id)
    expect(lock.locked()).toBe(true)
    const later = service()
    expect((await later.getJob(job.id))?.status).toBe('done')
    vi.restoreAllMocks()
    const again = lockOnce(async () => true)
    expect((await later.setFavourites(job.id, [{ col: 1, row: 0 }])).favourites).toEqual([{ col: 1, row: 0 }])
    expect(again.locked()).toBe(true)
  })

  it('saves scores when scores.json is locked for a moment', async () => {
    const g = await makeGrid(gridsDir, 's1')
    const lock = lockOnce(async () => true)
    const store = new ScoreStore(gridsDir, '1')
    const none = g.job.cells.map(() => null)
    await store.update(g.job, (f) => {
      f.entries['col:0'] = { reference: { kind: 'column', col: 0 }, ssim: none, lpips: none, lpipsAbsent: null, notes: [], createdAt: 1 }
    })
    expect(lock.locked()).toBe(true)
    expect(Object.keys((await store.read(g.job)).file?.entries ?? {})).toEqual(['col:0'])
  })
})

describe('labels and the saved picture', () => {
  it('names a LoRA without its folder, whichever slash the server uses', () => {
    for (const name of ['styles\\my_lora.safetensors', 'styles/my_lora.safetensors']) {
      const r = { ...recipe, loras: [{ name, strength: 1, clipStrength: 1 }] }
      expect(axisLabel({ kind: 'loraStrength', loraIndex: 0, values: [0.8] }, r, 0.8)).toBe('my_lora strength 0.8')
    }
  })

  it('scales a tall page down so its PNG can be saved', () => {
    for (const [cols, rows, w, h] of [
      [2, 8, 1536, 2048],
      [3, 8, 1024, 1536],
      [8, 8, 1024, 2048]
    ]) {
      const L = layoutGrid(cols, rows, w, h, undefined, 70)
      expect(L.width * L.height).toBeLessThanOrEqual(GRID_IMAGE_MAX_PIXELS)
      expect(L.width * L.height).toBeGreaterThan(GRID_IMAGE_MAX_PIXELS * 0.9)
      expect(L.cellW / L.cellH).toBeCloseTo(w / h, 2)
    }
  })
})
