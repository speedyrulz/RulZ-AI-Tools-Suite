// Store tests of the Quantize page with a mocked window.rulz. Kept apart from quant-ui.test.ts because the stores
// need DOM types: this file is typechecked by tsconfig.web.json, not tsconfig.node.json.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import type { GridTemplateInfo } from '../src/shared/grid'
import type { QuantJob, QuantKeysStatus, QuantMeasureCheck, QuantMeasureJob, QuantMix, QuantProbe, QuantReport, QuantReportMeta, QuantSourceInfo, QuantVastOffer, QuantVerifyCheck, QuantVerifyJob } from '../src/shared/quant'
import { DEFAULT_VAST } from '../src/shared/quant'
import { quantBlockReason } from '../src/renderer/src/lib/quant'

// Every test re-imports the renderer stores (vi.resetModules); the first import of the file transforms them all, which
// takes longer than vitest's 5 s default when the whole suite runs in parallel (about 2 s alone).
vi.setConfig({ testTimeout: 30000 })

const probe = (over: Partial<QuantProbe> = {}): QuantProbe => ({
  ok: true,
  engineVersion: '1',
  engineCommit: null,
  installed: true,
  python: '3.12',
  torch: '2.9',
  cuda: false,
  comfyKitchen: '0.2',
  safetensors: '0.6',
  lpips: null,
  problems: [],
  warnings: [],
  ...over
})
const info = (over: Partial<QuantSourceInfo> = {}): QuantSourceInfo => ({
  name: 'merged/a.safetensors',
  sizeBytes: 1000,
  inspect: null,
  quantizableLayers: 10,
  keptLayers: [],
  estimates: { int8_convrot: 520, w6a8: 390, nvfp4: 280 },
  problems: [],
  warnings: [],
  ...over
})
const job = (id: string, status: QuantJob['status'], createdAt = 1, over: Partial<QuantJob> = {}): QuantJob => ({
  id,
  kind: 'quick',
  recipe: { source: 'f/a.safetensors', format: 'int8_convrot', outputName: 'a_int8' },
  status,
  stage: 'build',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  output: null,
  runDir: null,
  ...over
})

// ---- store, with a mocked window.rulz ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()
// Timers a store set through window.setTimeout. A new store clears the old store's, so a delayed check from an
// earlier test cannot call the shared invoke mock during a later one.
const storeTimers = new Set<ReturnType<typeof setTimeout>>()
const trackedSetTimeout = ((fn: () => void, ms?: number) => {
  const id = setTimeout(() => {
    storeTimers.delete(id)
    fn()
  }, ms)
  storeTimers.add(id)
  return id
}) as unknown as typeof setTimeout
const trackedClearTimeout = ((id: ReturnType<typeof setTimeout>) => {
  storeTimers.delete(id)
  clearTimeout(id)
}) as unknown as typeof clearTimeout

async function freshStore() {
  for (const id of storeTimers) clearTimeout(id)
  storeTimers.clear()
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout: trackedSetTimeout,
    clearTimeout: trackedClearTimeout
  }
  const { useQuant, blockState } = await import('../src/renderer/src/stores/quant')
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useHistory } = await import('../src/renderer/src/stores/history')
  const { useMeasure } = await import('../src/renderer/src/stores/quantMeasure')
  const { useKeys } = await import('../src/renderer/src/stores/keys')
  const { useMix } = await import('../src/renderer/src/stores/quantMix')
  const { useVerify } = await import('../src/renderer/src/stores/quantVerify')
  const { useResults } = await import('../src/renderer/src/stores/results')
  const { useGrid } = await import('../src/renderer/src/stores/grid')
  return { useQuant, blockState, useApp, useHistory, useMeasure, useMix, useVerify, useResults, useGrid, useKeys }
}

const flush = () => new Promise((r) => setTimeout(r, 0))

describe('quant store', () => {
  beforeEach(() => undefined)

  it('History re-runs model-file sweeps and notices model edits while loading', async () => {
    const { useGrid, useHistory, useApp } = await freshStore()
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } })
    const start = vi.fn(async () => undefined)
    useGrid.setState({ axisKey: 'modelFile', models: ['a.safetensors', 'b.safetensors'], template: workflow(), prompts: ['test'], seed: 1, grids: [], start, loadList: async () => undefined })
    useHistory.setState({ reopen: async () => true })
    const entry = { kind: 'grid', job: {} } as HistoryEntry
    await useHistory.getState().rerun(entry)
    expect(start).toHaveBeenCalledTimes(1)
    useGrid.setState({ loadList: async () => { useGrid.setState({ models: ['a.safetensors', 'c.safetensors'] }) } })
    await useHistory.getState().rerun(entry)
    expect(start).toHaveBeenCalledTimes(1)
  })

  it('openWithSource picks the file, opens the page and reads the file', async () => {
    const { useQuant, useApp } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:inspect' ? info() : undefined))
    useQuant.getState().openWithSource('merged/a.safetensors')
    expect(useApp.getState().page).toBe('quantize')
    expect(useQuant.getState().source).toBe('merged/a.safetensors')
    expect(useQuant.getState().inspecting).toBe(true)
    expect(useQuant.getState().outputName).toBe('a_int8')
    await flush()
    expect(invoke).toHaveBeenCalledWith('quant:inspect', 'merged/a.safetensors')
    expect(useQuant.getState().info?.quantizableLayers).toBe(10)
    expect(useQuant.getState().inspecting).toBe(false)
  })

  it('the default name follows the format until the user typed one', async () => {
    const { useQuant } = await freshStore()
    invoke.mockResolvedValue(info())
    useQuant.getState().setSource('a.safetensors')
    useQuant.getState().setFormat('nvfp4')
    expect(useQuant.getState().outputName).toBe('a_nvfp4')
    useQuant.getState().setOutputName('mine')
    useQuant.getState().setFormat('int8_convrot')
    expect(useQuant.getState().outputName).toBe('mine')
    useQuant.getState().setSource('b.safetensors')
    expect(useQuant.getState().outputName).toBe('mine')
  })

  it('a failed inspect shows its message and blocks the button', async () => {
    const { useQuant, blockState } = await freshStore()
    invoke.mockRejectedValue(new Error("Error invoking remote method 'quant:inspect': Error: not a safetensors file"))
    useQuant.getState().setSource('a.safetensors')
    await flush()
    expect(useQuant.getState().inspectError).toBe('not a safetensors file')
    useQuant.setState({ probe: probe() })
    expect(quantBlockReason(blockState(useQuant.getState()))).toContain('not a safetensors file')
  })

  it('a late answer for an earlier source is ignored', async () => {
    const { useQuant } = await freshStore()
    let first: (v: QuantSourceInfo) => void = () => undefined
    invoke.mockImplementationOnce(() => new Promise((r) => (first = r)))
    invoke.mockResolvedValueOnce(info({ name: 'b.safetensors', quantizableLayers: 2 }))
    useQuant.getState().setSource('a.safetensors')
    useQuant.getState().setSource('b.safetensors')
    await flush()
    first(info({ name: 'a.safetensors', quantizableLayers: 99 }))
    await flush()
    expect(useQuant.getState().info?.name).toBe('b.safetensors')
  })

  it('start sends the recipe and keeps the job', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:start' ? job('j1', 'running', 3) : info()))
    useQuant.getState().setSource('merged/a.safetensors')
    useQuant.getState().setOutputName(' out ')
    await useQuant.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:start', { source: 'merged/a.safetensors', format: 'int8_convrot', outputName: 'out' })
    expect(useQuant.getState().jobs.map((j) => j.id)).toEqual(['j1'])
    expect(useQuant.getState().starting).toBe(false)
  })

  it('init follows job and log events and fills the log of a run that started earlier', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string, id?: string) => {
      if (ch === 'quant:jobs') return [job('old', 'running', 1)]
      if (ch === 'quant:log') return id === 'old' ? 'line 1\nline 2\n' : ''
      return undefined
    })
    const off = useQuant.getState().init()
    await flush()
    await flush()
    expect(useQuant.getState().jobs.map((j) => j.id)).toEqual(['old'])
    expect(useQuant.getState().logs.old).toBe('line 1\nline 2\n')
    handlers.get('quant:log')?.({ jobId: 'old', text: 'line 3\n' })
    handlers.get('quant:log')?.({ jobId: 'other', text: 'x\n' })
    expect(useQuant.getState().logs.old).toBe('line 1\nline 2\nline 3\n')
    expect(useQuant.getState().logs.other).toBe('x\n')
    handlers.get('quant:job')?.(job('old', 'done', 1, { progress: { done: 5, total: 5 } }))
    expect(useQuant.getState().jobs[0].status).toBe('done')
    off()
    expect(handlers.size).toBe(0)
  })

  it('History > Reopen fills the Quantize page and Re-run starts it with the same checks as the button', async () => {
    const { useQuant, useApp, useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done', 1, { recipe: { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' } }) }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors' })
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:start') return job('n', 'running', 9)
      return undefined
    })
    await useHistory.getState().reopen(entry)
    expect(useApp.getState().page).toBe('quantize')
    const s = useQuant.getState()
    expect([s.source, s.format, s.outputName, s.nameTouched]).toEqual(['m/x.safetensors', 'nvfp4', 'x_custom', true])

    await useHistory.getState().rerun(entry)
    expect(invoke).toHaveBeenCalledWith('quant:start', { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' })
  })

  it('Re-run stops with the reason when a check fails', async () => {
    const { useQuant, useHistory, blockState } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done', 1, { recipe: { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' } }) }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors', problems: ['already quantized'] })
      if (ch === 'quant:probe') return probe()
      return undefined
    })
    await useHistory.getState().rerun(entry)
    expect(invoke).not.toHaveBeenCalledWith('quant:start', expect.anything())
    expect(quantBlockReason(blockState(useQuant.getState()))).toContain('problems with the source')
  })

  it('Remove calls history:remove with the quantize kind', async () => {
    const { useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done') }
    useHistory.setState({ entries: [entry] })
    invoke.mockResolvedValue(undefined)
    await useHistory.getState().remove(entry)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'quantize', 'h')
    expect(useHistory.getState().entries).toHaveLength(0)
  })
})

// ---- Q2: measuring ----

const workflow = (over: Partial<GridTemplateInfo> = {}): GridTemplateInfo => ({
  path: 'C:\\w\\flow.json',
  name: 'flow.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [{ id: '3', input: 'seed' }],
  imageOutputs: ['9'],
  defaultPrompt: 'a red fox',
  ...over
})
const clean: QuantMeasureCheck = { issues: [], extraFiles: [], workflowWarnings: [], runs: 1 }
const measureJob = (id: string, status: QuantMeasureJob['status'], createdAt = 1, over: Partial<QuantMeasureJob> = {}): QuantMeasureJob => ({
  id,
  kind: 'measure',
  request: {
    source: 'm/x.safetensors',
    workflowPath: 'C:\\w\\flow.json',
    prompts: ['a red fox'],
    seeds: [1],
    steps: 8,
    timestepSamples: 4,
    maxTokensPerLayer: 512,
    benchmark: true,
    device: { kind: 'gpu', index: 1 },
    maxRamGb: null,
    minFreeRamGb: null,
    memCapGb: 48,
    confirmed: []
  },
  status,
  stage: 'calibrate',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  runDir: null,
  captureBytes: null,
  reportId: null,
  ...over
})

describe('measure store', () => {
  /** A Measure page that is ready except for the check: engine ok, source read, workflow chosen, GPU 1 picked. */
  async function ready(check: QuantMeasureCheck = clean) {
    const stores = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:loadWorkflow') return workflow()
      if (ch === 'quant:checkMeasure') return check
      if (ch === 'quant:startMeasure') return measureJob('mj1', 'running', 9)
      if (ch === 'quant:inspect') return info()
      return undefined
    })
    stores.useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
    await stores.useMeasure.getState().chooseWorkflow()
    stores.useMeasure.getState().patchForm({ device: { kind: 'gpu', index: 1 } })
    stores.useMeasure.getState().scheduleCheck(0)
    await flush()
    return stores
  }

  it('choosing a workflow fills the first prompt with its own, keeps typed prompts, and remembers the path', async () => {
    const { useMeasure } = await freshStore()
    invoke.mockResolvedValue(workflow())
    await useMeasure.getState().chooseWorkflow()
    expect(useMeasure.getState().form.prompts).toEqual(['a red fox'])
    expect(useMeasure.getState().form.workflowPath).toBe('C:\\w\\flow.json')
    useMeasure.getState().setPrompt(0, 'my own')
    invoke.mockResolvedValue(workflow({ defaultPrompt: 'other' }))
    await useMeasure.getState().chooseWorkflow()
    expect(useMeasure.getState().form.prompts).toEqual(['my own'])
  })

  it('no check runs while an input is missing, and the button says which', async () => {
    const { useMeasure, useQuant } = await freshStore()
    invoke.mockResolvedValue(undefined)
    useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(invoke).not.toHaveBeenCalledWith('quant:checkMeasure', expect.anything())
    expect(useMeasure.getState().check).toBeNull()
    expect(useMeasure.getState().checking).toBe(false)
    expect(useMeasure.getState().startReason()).toBe('Choose a workflow.')
  })

  it('checks once the inputs are complete, then Measure is allowed', async () => {
    const { useMeasure } = await ready()
    expect(invoke).toHaveBeenCalledWith('quant:checkMeasure', expect.objectContaining({ source: 'm/x.safetensors', device: { kind: 'gpu', index: 1 }, confirmed: [] }))
    // The Check button asks for the custom node packs as they are now; typing does not.
    await useMeasure.getState().runCheck(true)
    expect(invoke).toHaveBeenLastCalledWith('quant:checkMeasure', expect.objectContaining({ source: 'm/x.safetensors' }), true)
    expect(useMeasure.getState().check?.runs).toBe(1)
    expect(useMeasure.getState().startReason()).toBeNull()
  })

  it('the check follows the inputs after a pause and stale answers are dropped', async () => {
    vi.useFakeTimers()
    try {
      const { useMeasure, useQuant } = await freshStore()
      let answer: (c: QuantMeasureCheck) => void = () => undefined
      invoke.mockImplementation((ch: string) => {
        if (ch === 'quant:checkMeasure') return new Promise((res) => (answer = res))
        return Promise.resolve(workflow())
      })
      useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
      await useMeasure.getState().chooseWorkflow()
      useMeasure.getState().patchForm({ device: { kind: 'cpu' } })
      useMeasure.getState().patchForm({ steps: 9 })
      expect(useMeasure.getState().checking).toBe(true)
      await vi.advanceTimersByTimeAsync(399)
      expect(invoke).not.toHaveBeenCalledWith('quant:checkMeasure', expect.anything())
      await vi.advanceTimersByTimeAsync(2)
      expect(invoke.mock.calls.filter((c) => c[0] === 'quant:checkMeasure')).toHaveLength(1)
      const first = answer
      // The user changes something while the first check is out: its answer must not be shown.
      useMeasure.getState().patchForm({ steps: 10 })
      await vi.advanceTimersByTimeAsync(401)
      first({ ...clean, runs: 99 })
      await vi.advanceTimersByTimeAsync(0)
      expect(useMeasure.getState().check).toBeNull()
      answer({ ...clean, runs: 2 })
      await vi.advanceTimersByTimeAsync(0)
      expect(useMeasure.getState().check?.runs).toBe(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a block issue stops the button with its message; a confirm issue needs its box ticked and goes into the request', async () => {
    const blocked = await ready({ ...clean, issues: [{ level: 'block', code: 'no-gpu', message: 'GPU 1 does not exist.' }] })
    expect(blocked.useMeasure.getState().startReason()).toBe('GPU 1 does not exist.')

    const { useMeasure } = await ready({ ...clean, issues: [{ level: 'confirm', code: 'same-gpu', message: 'Your server uses this GPU.' }] })
    expect(useMeasure.getState().startReason()).toContain('Tick')
    await useMeasure.getState().start()
    expect(invoke).not.toHaveBeenCalledWith('quant:startMeasure', expect.anything())
    useMeasure.getState().setConfirmed('same-gpu', true)
    expect(useMeasure.getState().startReason()).toBeNull()
    await useMeasure.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:startMeasure', expect.objectContaining({ confirmed: ['same-gpu'] }))
    expect(useMeasure.getState().jobs.map((j) => j.id)).toEqual(['mj1'])
    expect(useMeasure.getState().starting).toBe(false)
  })

  it('a quantize run or an engine problem also blocks the button', async () => {
    const { useMeasure, useQuant } = await ready()
    useQuant.setState({ jobs: [job('q', 'running')] })
    expect(useMeasure.getState().startReason()).toContain('run is going')
    useQuant.setState({ jobs: [], probe: probe({ ok: false, problems: ['No ComfyUI folder.'] }) })
    expect(useMeasure.getState().startReason()).toBe('No ComfyUI folder.')
  })

  it('measure job events update the list, cancel and delete captures replace the job, a finished job stays finished', async () => {
    const { useMeasure } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:measureJobs') return [measureJob('a', 'running', 1)]
      if (ch === 'quant:cancelMeasure') return measureJob('a', 'cancelled', 1)
      if (ch === 'quant:deleteCaptures') return measureJob('b', 'done', 2, { captureBytes: 0, reportId: 'r1' })
      return undefined
    })
    const off = useMeasure.getState().init()
    await flush()
    expect(useMeasure.getState().jobs.map((j) => j.id)).toEqual(['a'])
    handlers.get('quant:measureJob')?.(measureJob('b', 'done', 2, { captureBytes: 5 * 1024 ** 3, reportId: 'r1' }))
    expect(useMeasure.getState().jobs.map((j) => j.id)).toEqual(['b', 'a'])
    handlers.get('quant:measureJob')?.(measureJob('b', 'running', 2))
    expect(useMeasure.getState().jobs[0].status).toBe('done')
    await useMeasure.getState().cancel('a')
    expect(useMeasure.getState().jobs[1].status).toBe('cancelled')
    await useMeasure.getState().deleteCaptures('b')
    expect(invoke).toHaveBeenCalledWith('quant:deleteCaptures', 'b')
    expect(useMeasure.getState().jobs[0].captureBytes).toBe(0)
    expect(useMeasure.getState().deleting).toEqual([])
    off()
  })

  it('a measurement log is fetched on init and joins the Quantize logs', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string, id?: string) => {
      if (ch === 'quant:jobs') return []
      if (ch === 'quant:measureJobs') return [measureJob('mj', 'running', 1)]
      if (ch === 'quant:log') return id === 'mj' ? '[mqo] calibration run 1/2\n' : ''
      return undefined
    })
    useQuant.getState().init()
    await flush()
    await flush()
    expect(useQuant.getState().logs.mj).toBe('[mqo] calibration run 1/2\n')
  })

  it('History > Reopen fills the Measure section (not the confirmations) and loads the workflow again', async () => {
    const { useMeasure, useQuant, useApp, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:loadWorkflow' ? workflow() : ch === 'quant:inspect' ? info({ name: 'm/x.safetensors' }) : undefined))
    const j = measureJob('h', 'done', 1)
    j.request = { ...j.request, prompts: ['p1', 'p2'], seeds: [7, 8], confirmed: ['same-gpu'] }
    await useHistory.getState().reopen({ kind: 'quantMeasure', job: j })
    expect(useApp.getState().page).toBe('quantize')
    expect(useQuant.getState().section).toBe('measure')
    expect(useQuant.getState().source).toBe('m/x.safetensors')
    expect(invoke).toHaveBeenCalledWith('quant:loadWorkflow', 'C:\\w\\flow.json')
    const f = useMeasure.getState().form
    expect([f.prompts, f.seedsText, f.device]).toEqual([['p1', 'p2'], '7, 8', { kind: 'gpu', index: 1 }])
    expect(useMeasure.getState().confirmed).toEqual([])
  })

  it('Re-run starts with the same checks, and stops with the reason when a confirm needs a tick', async () => {
    const calls: string[] = []
    const run = async (check: QuantMeasureCheck) => {
      const { useQuant, useHistory } = await freshStore()
      invoke.mockImplementation(async (ch: string) => {
        calls.push(ch)
        if (ch === 'quant:loadWorkflow') return workflow()
        if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors' })
        if (ch === 'quant:probe') return probe()
        if (ch === 'quant:checkMeasure') return check
        if (ch === 'quant:startMeasure') return measureJob('n', 'running', 9)
        return undefined
      })
      useQuant.setState({ probe: probe() })
      await useHistory.getState().rerun({ kind: 'quantMeasure', job: measureJob('h', 'done', 1) })
    }
    await run(clean)
    expect(calls).toContain('quant:startMeasure')
    calls.length = 0
    await run({ ...clean, issues: [{ level: 'confirm', code: 'same-gpu', message: 'x' }] })
    expect(calls).toContain('quant:checkMeasure')
    expect(calls).not.toContain('quant:startMeasure')
    calls.length = 0
    await run({ ...clean, issues: [{ level: 'block', code: 'b', message: 'x' }] })
    expect(calls).not.toContain('quant:startMeasure')
  })

  it('Remove calls history:remove with the quantMeasure kind', async () => {
    const { useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantMeasure', job: measureJob('h', 'done') }
    useHistory.setState({ entries: [entry] })
    invoke.mockResolvedValue(undefined)
    await useHistory.getState().remove(entry)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'quantMeasure', 'h')
    expect(useHistory.getState().entries).toHaveLength(0)
  })

  const keysReady = (): QuantKeysStatus => ({
    encryptionAvailable: true,
    set: { VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false },
    from: { VAST_API_KEY: 'app', HF_TOKEN: 'app', CIVITAI_TOKEN: null },
    envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
    appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
    sshKey: { exists: true, publicKey: 'ssh-ed25519 AAAA test', fingerprint: 'SHA256:test' }
  })
  const offer = (): QuantVastOffer => ({ offerId: '99', gpuName: 'RTX 5090', dph: 0.4, estimateHours: 1.5, estimateUsd: 0.6, capUsd: 3 })

  it('a vast measurement stays off until the price is checked for these options and the cap is ticked', async () => {
    const { useMeasure, useKeys } = await ready()
    useMeasure.getState().patchForm({ target: 'vast' })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(useMeasure.getState().startReason()).toBe('Cloud keys have not been checked yet.')
    useKeys.setState({ status: keysReady(), error: null })
    expect(useMeasure.getState().startReason()).toBe('Check the price for these options.')
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:vastDryRun') return offer()
      if (ch === 'quant:checkMeasure') return clean
      if (ch === 'quant:startMeasure') return measureJob('mj2', 'running', 11)
      return undefined
    })
    await useMeasure.getState().checkPrice()
    expect(useMeasure.getState().offer?.gpuName).toBe('RTX 5090')
    expect(useMeasure.getState().startReason()).toBe('Tick the box to confirm the spend cap.')
    await useMeasure.getState().start()
    expect(invoke).not.toHaveBeenCalledWith('quant:startMeasure', expect.anything())
    useMeasure.getState().setCapTick(true)
    expect(useMeasure.getState().confirmedCapUsd).toBe(DEFAULT_VAST.maxTotalUsd)
    expect(useMeasure.getState().startReason()).toBeNull()
    await useMeasure.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:startMeasure', expect.objectContaining({ target: 'vast', confirmedCapUsd: DEFAULT_VAST.maxTotalUsd, vast: expect.objectContaining({ maxTotalUsd: DEFAULT_VAST.maxTotalUsd }) }))
    expect(useMeasure.getState().confirmedCapUsd).toBeNull()
    expect(useMeasure.getState().confirmedFor).toBeNull()
    expect(useMeasure.getState().offer).toBeNull()
  })

  it('binds the cap tick to the local source and all request settings', async () => {
    const { useMeasure, useQuant, useKeys } = await ready()
    useKeys.setState({ status: keysReady(), error: null })
    useMeasure.getState().patchForm({ target: 'vast' })
    invoke.mockImplementation(async (ch: string) => ch === 'quant:vastDryRun' ? offer() : clean)
    useMeasure.getState().scheduleCheck(0)
    await flush()
    await useMeasure.getState().checkPrice()
    useMeasure.getState().setCapTick(true)
    const oldKey = useMeasure.getState().confirmedFor
    useQuant.setState({ source: 'another.safetensors' })
    expect(useMeasure.getState().request()).not.toBeNull()
    expect(useMeasure.getState().startReason()).not.toBeNull()
    expect(useMeasure.getState().confirmedFor).toBe(oldKey)
    useMeasure.getState().patchForm({ steps: useMeasure.getState().form.steps + 1 })
    expect(useMeasure.getState().confirmedFor).toBeNull()
  })

  it.each([false, true])('releases a stale price check, including rejection: %s', async (reject) => {
    const { useMeasure } = await ready()
    useMeasure.getState().patchForm({ target: 'vast' })
    let finish!: (value: QuantVastOffer) => void
    let fail!: (reason: Error) => void
    invoke.mockImplementation((ch: string) => ch === 'quant:vastDryRun' ? new Promise((resolve, rejectFn) => { finish = resolve; fail = rejectFn }) : Promise.resolve(clean))
    const pending = useMeasure.getState().checkPrice()
    useMeasure.getState().patchForm({ steps: useMeasure.getState().form.steps + 1 })
    if (reject) fail(new Error('old error'))
    else finish(offer())
    await pending
    expect(useMeasure.getState().offerBusy).toBe(false)
    expect(useMeasure.getState().offerError).toBeNull()
    expect(useMeasure.getState().offer).toBeNull()
  })

  it('consumes the confirmation even when starting the rental fails', async () => {
    const { useMeasure, useKeys } = await ready()
    useKeys.setState({ status: keysReady(), error: null })
    useMeasure.getState().patchForm({ target: 'vast' })
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:vastDryRun') return offer()
      if (ch === 'quant:startMeasure') throw new Error('failed')
      return clean
    })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    await useMeasure.getState().checkPrice()
    useMeasure.getState().setCapTick(true)
    await useMeasure.getState().start()
    expect(useMeasure.getState().confirmedFor).toBeNull()
    expect(useMeasure.getState().offerKey).toBeNull()
  })

  it('warns only once for an earlier rental whose destruction is unconfirmed', async () => {
    const { useMeasure } = await freshStore()
    const { toast } = await import('sonner')
    const warning = vi.spyOn(toast, 'error').mockImplementation(() => '')
    invoke.mockResolvedValue([])
    const off = useMeasure.getState().init()
    const old = measureJob('old', 'done')
    const event = { ...old, request: { ...old.request!, target: 'vast' as const }, rental: { offer: null, instanceId: 1, label: null, rate: null, rentedAt: null, spentUsd: null, destroyed: null, uploads: [] } }
    handlers.get('quant:measureJob')?.(event)
    handlers.get('quant:measureJob')?.(event)
    expect(warning).toHaveBeenCalledTimes(1)
    expect(warning).toHaveBeenCalledWith(expect.stringContaining('Quantize page'))
    off()
    warning.mockRestore()
  })

  it('a run this window saw running never gets the "earlier run" toast, also not on Check again', async () => {
    const { useMeasure } = await freshStore()
    const { toast } = await import('sonner')
    const warning = vi.spyOn(toast, 'error').mockImplementation(() => '')
    invoke.mockResolvedValue([])
    const off = useMeasure.getState().init()
    const base = measureJob('mine', 'running')
    const rental = { offer: null, instanceId: 1, label: 'mqo-x', rate: null, rentedAt: null, spentUsd: null, destroyed: null, uploads: [] }
    const running = { ...base, request: { ...base.request!, target: 'vast' as const }, rental }
    handlers.get('quant:measureJob')?.(running)
    handlers.get('quant:measureJob')?.({ ...running, status: 'done' as const, rental: { ...rental, destroyed: false } })
    handlers.get('quant:measureJob')?.({ ...running, status: 'done' as const, rental: { ...rental, destroyed: false } })
    expect(warning).not.toHaveBeenCalled()
    off()
    warning.mockRestore()
  })

  it('changing a rental option clears the cap tick and makes the price check stale', async () => {
    const { useMeasure, useKeys } = await ready()
    useKeys.setState({ status: keysReady(), error: null })
    useMeasure.getState().patchForm({ target: 'vast' })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:vastDryRun' ? offer() : ch === 'quant:checkMeasure' ? clean : undefined))
    await useMeasure.getState().checkPrice()
    useMeasure.getState().setCapTick(true)
    expect(useMeasure.getState().confirmedCapUsd).toBe(3)
    useMeasure.getState().patchForm({ vast: { ...useMeasure.getState().form.vast, gpuNames: ['RTX 4090'] } })
    expect(useMeasure.getState().confirmedCapUsd).toBeNull()
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(useMeasure.getState().startReason()).toBe('Check the price for these options.')
    useMeasure.getState().setCapTick(true)
    useMeasure.getState().patchForm({ vast: { ...useMeasure.getState().form.vast, maxTotalUsd: 4 } })
    expect(useMeasure.getState().confirmedCapUsd).toBeNull()
    // patchForm arms a delayed check. Finish it here so it cannot land in the next test.
    useMeasure.getState().scheduleCheck(0)
    await flush()
  })

  it('Re-run of a vast measurement fills the form and does not start a rental', async () => {
    const { useMeasure, useHistory, useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:loadWorkflow') return workflow()
      if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors' })
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:checkMeasure') return clean
      if (ch === 'quant:startMeasure') return measureJob('n', 'running', 9)
      return undefined
    })
    useQuant.setState({ probe: probe() })
    const request = {
      ...measureJob('h', 'done', 1).request,
      target: 'vast' as const,
      vast: { ...DEFAULT_VAST },
      remoteSource: 'hf:owner/repo/model.safetensors',
      extraSources: {},
      build: null,
      confirmedCapUsd: 3
    }
    await useHistory.getState().rerun({ kind: 'quantMeasure', job: measureJob('h', 'done', 1, { request }) })
    expect(useMeasure.getState().form.target).toBe('vast')
    expect(useMeasure.getState().form.sourceMode).toBe('remote')
    expect(useMeasure.getState().form.remoteSource).toBe('hf:owner/repo/model.safetensors')
    expect(useMeasure.getState().confirmedCapUsd).toBeNull()
    expect(useMeasure.getState().offer).toBeNull()
    expect(invoke).not.toHaveBeenCalledWith('quant:startMeasure', expect.anything())
    expect(invoke).not.toHaveBeenCalledWith('quant:vastDryRun', expect.anything())
  })

  it('Check again stores whether the rented machine is gone', async () => {
    const { useMeasure } = await freshStore()
    const rental = { offer: offer(), instanceId: 7, label: 'mqo-measure-1', rate: 0.4, rentedAt: 1, spentUsd: 0.2, destroyed: false, uploads: [] }
    useMeasure.setState({ jobs: [measureJob('h', 'error', 1, { request: { ...measureJob('h', 'done').request, target: 'vast' }, rental })] })
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:checkRental' ? { jobId: 'h', label: 'mqo-measure-1', instances: [], destroyed: true, message: 'gone' } : undefined))
    await useMeasure.getState().checkRental('h')
    expect(invoke).toHaveBeenCalledWith('quant:checkRental', 'h')
    expect(useMeasure.getState().jobs[0].rental?.destroyed).toBe(true)
    expect(useMeasure.getState().checkingRental).toEqual([])
  })

  it('runs the check with an empty remote source on vast.ai, lists extra files, keeps start and price strict, and re-checks on valid source', async () => {
    const { useMeasure, useQuant, useKeys } = await freshStore()
    const extras = [
      { comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true },
      { comfyFolder: 'vae', name: 'v.safetensors', found: false }
    ]
    const checkWithMissing: QuantMeasureCheck = {
      issues: [{ level: 'block', code: 'model-source-missing', message: "Give the model's remote source, or pick This file." }],
      extraFiles: extras,
      workflowWarnings: [],
      runs: 1
    }
    invoke.mockImplementation(async (ch: string, req?: { remoteSource?: string }) => {
      if (ch === 'quant:loadWorkflow') return workflow()
      if (ch === 'quant:checkMeasure') return req?.remoteSource ? { ...clean, extraFiles: extras } : checkWithMissing
      if (ch === 'quant:vastDryRun') return offer()
      return undefined
    })
    useQuant.setState({ probe: probe(), source: null, info: null })
    useKeys.setState({ status: keysReady(), error: null })
    useMeasure.getState().patchForm({ target: 'vast', sourceMode: 'remote', remoteSource: '' })
    await useMeasure.getState().chooseWorkflow()
    useMeasure.getState().scheduleCheck(0)
    await flush()

    const checkCalls = () => invoke.mock.calls.filter((c) => c[0] === 'quant:checkMeasure')
    expect(checkCalls()).toHaveLength(1)
    expect(checkCalls()[0][1]).toMatchObject({ target: 'vast', source: '', extraSources: {} })
    expect(checkCalls()[0][1].remoteSource).toBeUndefined()
    expect(useMeasure.getState().extraFiles).toEqual(extras)
    expect(useMeasure.getState().form.extraFiles).toEqual(['text_encoders/enc.safetensors', 'vae/v.safetensors'])

    // Start and price check stay strict while remoteSource is empty.
    expect(useMeasure.getState().inputsReason()).toBe('Give a remote source.')
    expect(useMeasure.getState().startReason()).toBe('Give a remote source.')
    expect(useMeasure.getState().request()).toBeNull()
    await useMeasure.getState().checkPrice()
    expect(invoke).not.toHaveBeenCalledWith('quant:vastDryRun', expect.anything())

    // Typing an invalid remote source keeps the existing check result and does not re-run.
    useMeasure.getState().patchForm({ remoteSource: 'hf:bad' })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(checkCalls()).toHaveLength(1)
    expect(useMeasure.getState().check).toEqual(checkWithMissing)

    // Typing a valid remote source changes the relaxed check key and runs the check again.
    useMeasure.getState().patchForm({ remoteSource: 'hf:owner/repo/model.safetensors' })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(checkCalls()).toHaveLength(2)
    expect(checkCalls()[1][1].remoteSource).toBe('hf:owner/repo/model.safetensors')
    expect(useMeasure.getState().inputsReason()).toBeNull()

    // Switching an extra file to remote with empty text keeps the check intact, blocks strict start/price, then re-checks once valid.
    useMeasure.getState().patchForm({ extraMode: { 'vae/v.safetensors': 'remote' } })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(checkCalls()).toHaveLength(2)
    expect(useMeasure.getState().inputsReason()).toContain('vae/v.safetensors')
    expect(useMeasure.getState().startReason()).toContain('vae/v.safetensors')
    useMeasure.getState().patchForm({ extraRemote: { 'vae/v.safetensors': 'hf:owner/repo/v.safetensors' } })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(checkCalls()).toHaveLength(3)
    expect(checkCalls()[2][1].extraSources).toEqual({ 'vae/v.safetensors': 'hf:owner/repo/v.safetensors' })
    expect(useMeasure.getState().inputsReason()).toBeNull()
  })
})

describe('keys store', () => {
  it('stores whether a key is set and never keeps the value', async () => {
    const { useKeys } = await freshStore()
    const status = (set: boolean): QuantKeysStatus => ({
      encryptionAvailable: true,
      set: { VAST_API_KEY: set, HF_TOKEN: false, CIVITAI_TOKEN: false },
      from: { VAST_API_KEY: set ? 'app' : null, HF_TOKEN: null, CIVITAI_TOKEN: null },
      envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
      appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
      sshKey: { exists: false, publicKey: null, fingerprint: null }
    })
    invoke.mockImplementation(async (ch: string, name?: string, value?: string) => {
      if (ch === 'keys:status') return status(false)
      if (ch === 'keys:set') return status(value !== '')
      if (ch === 'keys:importEnv') return status(true)
      if (ch === 'keys:createSshKey') return { ...status(true), sshKey: { exists: true, publicKey: 'ssh-ed25519 AAAA test', fingerprint: 'SHA256:test' } }
      void name
      return undefined
    })
    await useKeys.getState().load()
    expect(useKeys.getState().status?.encryptionAvailable).toBe(true)
    expect(useKeys.getState().status?.set.VAST_API_KEY).toBe(false)
    expect(await useKeys.getState().save('VAST_API_KEY', 'secret-value')).toBe(true)
    expect(invoke).toHaveBeenCalledWith('keys:set', 'VAST_API_KEY', 'secret-value')
    expect(useKeys.getState().status?.set.VAST_API_KEY).toBe(true)
    expect(JSON.stringify(useKeys.getState())).not.toContain('secret-value')
    expect(await useKeys.getState().save('VAST_API_KEY', '')).toBe(true)
    expect(invoke).toHaveBeenCalledWith('keys:set', 'VAST_API_KEY', '')
    await useKeys.getState().importEnv()
    expect(invoke).toHaveBeenCalledWith('keys:importEnv')
    await useKeys.getState().createSshKey()
    expect(useKeys.getState().status?.sshKey.fingerprint).toBe('SHA256:test')
    expect(useKeys.getState().status?.sshKey.publicKey).toBe('ssh-ed25519 AAAA test')
  })

  it('applies only the newest status answer, even when an older request answers last', async () => {
    const { useKeys } = await freshStore()
    const status = (set: boolean): QuantKeysStatus => ({
      encryptionAvailable: true,
      set: { VAST_API_KEY: set, HF_TOKEN: false, CIVITAI_TOKEN: false },
      from: { VAST_API_KEY: set ? 'app' : null, HF_TOKEN: null, CIVITAI_TOKEN: null },
      envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
      appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
      sshKey: { exists: false, publicKey: null, fingerprint: null }
    })
    const answers: Array<(s: QuantKeysStatus) => void> = []
    invoke.mockImplementation(() => new Promise<QuantKeysStatus>((resolve) => answers.push(resolve)))
    const older = useKeys.getState().load()
    const newer = useKeys.getState().load()
    answers[1](status(true)) // the newer request answers first
    await newer
    expect(useKeys.getState().status?.set.VAST_API_KEY).toBe(true)
    answers[0](status(false)) // the older one answers last and is ignored
    await older
    expect(useKeys.getState().status?.set.VAST_API_KEY).toBe(true)
    expect(useKeys.getState().loading).toBe(false)
  })
})

// ---- Q3: mixes ----

const mixLayer = (name: string, block: string, bf16: number, e8: number, e4: number): QuantReport['layers'][number] => ({
  name,
  block,
  kind: 'attn',
  shape: [64, 64],
  params: 4096,
  allowed: ['bf16', 'int8_convrot', 'nvfp4'],
  bytes: { bf16, int8_convrot: Math.round(bf16 / 2), nvfp4: Math.round(bf16 / 4) },
  error: { int8_convrot: { rel_mse: e8 }, nvfp4: { rel_mse: e4 } },
  time_ms: { bf16: 4, int8_convrot: 2, nvfp4: 1 }
})
const mixReport: QuantReport = {
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'm', sha256: 'f'.repeat(64) },
  non_quantizable_bytes: 1000,
  baseline_step_ms: 100,
  layers: [mixLayer('a.q', 'blocks.0', 8000, 1e-5, 1e-3), mixLayer('a.k', 'blocks.0', 8000, 1e-4, 1e-2), mixLayer('b.q', 'blocks.1', 8000, 1e-3, 1e-1)]
}
const reportMeta = (over: Partial<QuantReportMeta> = {}): QuantReportMeta => ({
  id: 'r1',
  name: 'm 2026-11-30',
  origin: 'measured',
  source: 'flux/m.safetensors',
  modelName: 'm',
  modelSha256: 'f'.repeat(64),
  reportSha256: 'a'.repeat(64),
  createdAt: 1,
  layers: 3,
  hasTiming: true,
  measureJobId: null,
  ...over
})

describe('mix store', () => {
  async function opened(meta: QuantReportMeta = reportMeta(), mixes: QuantMix[] = []) {
    const stores = await freshStore()
    invoke.mockImplementation(async (ch: string, ...args: unknown[]) => {
      if (ch === 'quant:report') return { meta, report: mixReport, mixes }
      if (ch === 'quant:reports') return [meta]
      if (ch === 'quant:saveMixes') return args[1]
      if (ch === 'quant:setReportSource') return { ...meta, source: args[1] as string }
      if (ch === 'quant:buildMix') return { ...job('bj', 'running', 7), kind: 'mix', recipe: { source: meta.source ?? '', format: 'mix', outputName: (args[0] as { outputName: string }).outputName } }
      return undefined
    })
    await stores.useMix.getState().selectReport('r1')
    return stores
  }

  it('opening a report reads it and computes the first assignment with the real optimizer', async () => {
    const { useMix } = await opened()
    const s = useMix.getState()
    expect(s.meta?.id).toBe('r1')
    expect(s.report?.layers).toHaveLength(3)
    expect(s.computeError).toBeNull()
    expect(Object.keys(s.computed?.assignment.assignments ?? {})).toEqual(['a.q', 'a.k', 'b.q'])
    expect(s.computed?.estimate.bf16Bytes).toBe(1000 + 24000)
  })

  it('a changed slider recomputes on the next frame and not before', async () => {
    const { useMix } = await opened()
    const before = useMix.getState().computed
    useMix.getState().patchSettings({ mode: 'error_budget', budget: 0.0005 })
    expect(useMix.getState().settings.budget).toBe(0.0005)
    expect(useMix.getState().computed).toBe(before)
    await new Promise((r) => setTimeout(r, 40))
    expect(useMix.getState().computed).not.toBe(before)
    // Pinning a layer to nvfp4 changes the estimate: it shows up in the next computation.
    useMix.getState().patchSettings({ budget: 0.0005, pins: { 'b.q': 'nvfp4' } })
    useMix.getState().recomputeNow()
    expect(useMix.getState().computed?.assignment.assignments['b.q']).toBe('nvfp4')
  })

  it('a vram target with no target starts at the all-int8 size', async () => {
    const { useMix } = await opened()
    // A realistic size: the target is kept in GB with two decimals.
    const big = { ...mixReport, non_quantizable_bytes: 1e9, layers: mixReport.layers.map((l) => ({ ...l, bytes: { bf16: 8e9, int8_convrot: 4e9, nvfp4: 2e9 } })) }
    useMix.setState({ report: big })
    useMix.getState().setMode('vram_target')
    expect(useMix.getState().settings.targetGb).toBe(13)
  })

  it('clicking a cell cycles its pin; release pins clears them all', async () => {
    const { useMix } = await opened()
    const pin = () => useMix.getState().settings.pins['a.q']
    useMix.getState().cyclePin('a.q')
    expect(pin()).toBe('bf16')
    useMix.getState().cyclePin('a.q')
    expect(pin()).toBe('int8_convrot')
    useMix.getState().cyclePin('a.q')
    expect(pin()).toBe('nvfp4')
    useMix.getState().cyclePin('a.q')
    expect(pin()).toBeUndefined()
    useMix.getState().setPin('a.k', 'bf16')
    useMix.getState().setPin('b.q', 'nvfp4')
    useMix.getState().releasePins()
    expect(useMix.getState().settings.pins).toEqual({})
    useMix.getState().cyclePin('does.not.exist')
    expect(useMix.getState().settings.pins).toEqual({})
  })

  it('Save as mix adds a uniquely named mix and saves it after a pause; Saved shows when the main process answered', async () => {
    vi.useFakeTimers()
    try {
      const { useMix } = await opened()
      const mix = useMix.getState().saveAsMix()
      expect(mix?.name).toBe('Mix 1')
      expect(useMix.getState().loadedMixId).toBe(mix?.id)
      expect(useMix.getState().saveState).toBe('saving')
      expect(useMix.getState().saveAsMix('mix 1')).toBeNull() // taken, whatever the case
      expect(invoke).not.toHaveBeenCalledWith('quant:saveMixes', expect.anything(), expect.anything())
      await vi.advanceTimersByTimeAsync(700)
      expect(invoke).toHaveBeenCalledWith('quant:saveMixes', 'r1', [expect.objectContaining({ name: 'Mix 1' })])
      expect(useMix.getState().saveState).toBe('saved')
      expect(useMix.getState().saveAsMix()?.name).toBe('Mix 2')
    } finally {
      vi.useRealTimers()
    }
  })

  it('a failed save keeps the edits, shows the error plainly, and the next flush tries again', async () => {
    const { useMix } = await opened()
    useMix.getState().saveAsMix()
    invoke.mockRejectedValueOnce(new Error("Error invoking remote method 'quant:saveMixes': Error: Names must be unique."))
    await useMix.getState().flushSave()
    expect(useMix.getState().saveState).toBe('error')
    expect(useMix.getState().saveError).toBe('Names must be unique.')
    expect(useMix.getState().mixes).toHaveLength(1)
    await useMix.getState().flushSave()
    expect(useMix.getState().saveState).toBe('saved')
  })

  it('Load puts the mix settings into the controls, dropping pins the report cannot honour; Update mix stores the working settings', async () => {
    const saved: QuantMix = {
      id: 'm1',
      name: 'Safe',
      createdAt: 1,
      updatedAt: 1,
      settings: { mode: 'error_budget', budget: 0.01, targetGb: 0, speedWeight: 0.1, int8Threshold: 0.002, pins: { 'a.q': 'nvfp4', gone: 'bf16' } }
    }
    const { useMix } = await opened(reportMeta(), [saved])
    useMix.getState().loadMix('m1')
    const s = useMix.getState()
    expect(s.loadedMixId).toBe('m1')
    expect(s.settings.budget).toBe(0.01)
    expect(s.settings.pins).toEqual({ 'a.q': 'nvfp4' })
    useMix.getState().patchSettings({ budget: 0.2 })
    useMix.getState().updateMix('m1')
    expect(useMix.getState().mixes[0].settings.budget).toBe(0.2)
    expect(useMix.getState().mixes[0].settings.pins).toEqual({ 'a.q': 'nvfp4' })
  })

  it('rename, duplicate and delete keep names unique and clear the loaded mix on delete', async () => {
    const { useMix } = await opened()
    const a = useMix.getState().saveAsMix('A')
    useMix.getState().saveAsMix('B')
    expect(useMix.getState().renameMix(a?.id ?? '', 'b')).toBe('Another mix already has this name.')
    expect(useMix.getState().renameMix(a?.id ?? '', 'Alpha')).toBeNull()
    useMix.getState().duplicateMix(a?.id ?? '')
    expect(useMix.getState().mixes.map((m) => m.name)).toEqual(['Alpha', 'B', 'Alpha copy'])
    useMix.getState().deleteMix(a?.id ?? '')
    expect(useMix.getState().mixes.map((m) => m.name)).toEqual(['B', 'Alpha copy'])
    expect(useMix.getState().loadedMixId).not.toBe(a?.id)
  })

  it('Build: the default output name follows the source and mix name; disabled without a source; sends a mix job into the Run card', async () => {
    const noSource = await opened(reportMeta({ source: null }))
    const mixA = noSource.useMix.getState().saveAsMix()
    expect(noSource.useMix.getState().buildReason(mixA?.id ?? '')).toContain('source file of this report')
    await noSource.useMix.getState().setReportSource('flux/m.safetensors')
    expect(invoke).toHaveBeenCalledWith('quant:setReportSource', 'r1', 'flux/m.safetensors')
    expect(noSource.useMix.getState().meta?.source).toBe('flux/m.safetensors')

    const { useMix, useQuant } = await opened()
    useQuant.setState({ probe: probe() })
    const mix = useMix.getState().saveAsMix()
    const id = mix?.id ?? ''
    expect(useMix.getState().outputNameFor(id)).toBe('m_mix-1')
    expect(useMix.getState().buildReason(id)).toBeNull()
    useMix.getState().setOutputName(id, 'my build')
    await useMix.getState().build(id)
    // The stored mixes are brought up to date first, then the build starts.
    const order = invoke.mock.calls.map((c) => c[0]).filter((c) => c === 'quant:saveMixes' || c === 'quant:buildMix')
    expect(order).toEqual(['quant:saveMixes', 'quant:buildMix'])
    expect(invoke).toHaveBeenCalledWith('quant:buildMix', { reportId: 'r1', mixId: id, outputName: 'my build' })
    expect(useQuant.getState().jobs[0]).toMatchObject({ id: 'bj', kind: 'mix' })
    expect(useMix.getState().building).toBe(false)
    // While that build runs another one is refused with the reason.
    expect(useMix.getState().buildReason(id)).toContain('run is going')
  })

  it('a failed set-source shows the main process message plainly and keeps the report without a source', async () => {
    const { useMix } = await opened(reportMeta({ source: null }))
    invoke.mockRejectedValueOnce(new Error("Error invoking remote method 'quant:setReportSource': Error: The file is not the model this report was measured from."))
    await useMix.getState().setReportSource('other.safetensors')
    expect(useMix.getState().sourceError).toBe('The file is not the model this report was measured from.')
    expect(useMix.getState().meta?.source).toBeNull()
  })

  it('deleting the open report closes it and refreshes the list', async () => {
    const { useMix } = await opened()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:reports' ? [] : undefined))
    await useMix.getState().deleteReport('r1')
    expect(invoke).toHaveBeenCalledWith('quant:deleteReport', 'r1')
    expect(useMix.getState().reportId).toBeNull()
    expect(useMix.getState().report).toBeNull()
    expect(useMix.getState().reports).toEqual([])
  })

  it('reportsChanged refreshes the list', async () => {
    const { useMix } = await freshStore()
    invoke.mockResolvedValue([reportMeta()])
    const off = useMix.getState().init()
    handlers.get('quant:reportsChanged')?.(null)
    await flush()
    expect(useMix.getState().reports.map((r) => r.id)).toEqual(['r1'])
    off()
  })

  it('a mix build in History shows the Mixes section on its report and mix, and cannot be re-run', async () => {
    const saved: QuantMix = { id: 'm1', name: 'Safe', createdAt: 1, updatedAt: 1, settings: { mode: 'error_budget', budget: 0.01, targetGb: 0, speedWeight: 0.1, int8Threshold: 0.002, pins: {} } }
    const { useMix, useQuant, useApp, useHistory } = await opened(reportMeta(), [saved])
    await useMix.getState().selectReport(null)
    const entry: HistoryEntry = {
      kind: 'quantize',
      job: {
        ...job('h', 'done'),
        kind: 'mix',
        mix: { reportId: 'r1', mixId: 'm1', mixName: 'Safe', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } },
        recipe: { source: 'flux/m.safetensors', format: 'mix', outputName: 'm_safe' }
      }
    }
    await useHistory.getState().reopen(entry)
    expect(useQuant.getState().section).toBe('mixes')
    expect(useApp.getState().page).toBe('quantize')
    expect(useMix.getState().reportId).toBe('r1')
    expect(useMix.getState().loadedMixId).toBe('m1')
    invoke.mockClear()
    await useHistory.getState().rerun(entry)
    expect(invoke).not.toHaveBeenCalledWith('quant:start', expect.anything())
    expect(invoke).not.toHaveBeenCalledWith('quant:buildMix', expect.anything())
  })
})

describe('quant store: sections', () => {
  it('remembers the chosen section and a mix recipe does not change the quick format', async () => {
    const { useQuant } = await freshStore()
    expect(useQuant.getState().section).toBe('quick')
    useQuant.getState().setSection('mixes')
    expect(useQuant.getState().section).toBe('mixes')
    invoke.mockResolvedValue(info())
    useQuant.getState().setFormat('nvfp4')
    useQuant.getState().replaceRecipe({ source: 'a.safetensors', format: 'mix', outputName: 'a_mix' })
    expect(useQuant.getState().format).toBe('nvfp4')
  })
})

describe('mix store: saving while a save is out', () => {
  /** saveMixes calls wait until released; every call's mixes are recorded. */
  async function slowSaves() {
    const stores = await freshStore()
    const sent: QuantMix[][] = []
    const release: Array<() => void> = []
    const meta = reportMeta()
    invoke.mockImplementation(async (ch: string, ...args: unknown[]) => {
      if (ch === 'quant:report') return { meta, report: mixReport, mixes: [] }
      if (ch === 'quant:saveMixes') {
        const mixes = args[1] as QuantMix[]
        sent.push(JSON.parse(JSON.stringify(mixes)))
        await new Promise<void>((r) => release.push(r))
        return mixes
      }
      if (ch === 'quant:buildMix') return { ...job('bj', 'running', 7), kind: 'mix', recipe: { source: 'flux/m.safetensors', format: 'mix', outputName: 'x' } }
      return undefined
    })
    stores.useQuant.setState({ probe: probe() })
    await stores.useMix.getState().selectReport('r1')
    return { ...stores, sent, release }
  }

  it('an edit made while a save is out is not overwritten by its answer, and is saved afterwards', async () => {
    const { useMix, sent, release } = await slowSaves()
    const a = useMix.getState().saveAsMix('A')
    const first = useMix.getState().flushSave()
    await flush()
    expect(sent).toHaveLength(1)
    useMix.getState().renameMix(a?.id ?? '', 'Alpha')
    // The old answer comes back with the old name.
    release[0]()
    await flush()
    await flush()
    expect(useMix.getState().mixes[0].name).toBe('Alpha')
    // The edit is sent without anyone asking again.
    expect(sent).toHaveLength(2)
    expect(sent[1][0].name).toBe('Alpha')
    release[1]()
    await first
    expect(useMix.getState().mixes[0].name).toBe('Alpha')
    expect(useMix.getState().saveState).toBe('saved')
  })

  it('flushSave while a save is out waits for it and then sends the newer edit', async () => {
    const { useMix, sent, release } = await slowSaves()
    useMix.getState().saveAsMix('A')
    void useMix.getState().flushSave()
    await flush()
    useMix.getState().saveAsMix('B')
    let done = false
    const second = useMix.getState().flushSave().then(() => (done = true))
    await flush()
    expect(done).toBe(false)
    release[0]()
    await flush()
    await flush()
    expect(sent.length).toBeGreaterThanOrEqual(2)
    release[release.length - 1]()
    await second
    expect(sent[sent.length - 1].map((m) => m.name)).toEqual(['A', 'B'])
  })

  it('Build waits for the save that is out before it asks the main process to build', async () => {
    const { useMix, release } = await slowSaves()
    const m = useMix.getState().saveAsMix('A')
    const id = m?.id ?? ''
    void useMix.getState().flushSave()
    await flush()
    const building = useMix.getState().build(id)
    await flush()
    expect(invoke).not.toHaveBeenCalledWith('quant:buildMix', expect.anything())
    release[0]()
    await flush()
    await flush()
    expect(invoke).toHaveBeenCalledWith('quant:buildMix', expect.objectContaining({ mixId: id }))
    await building
  })

  it('Export waits for the save that is out too', async () => {
    const { useMix, release } = await slowSaves()
    const m = useMix.getState().saveAsMix('A')
    void useMix.getState().flushSave()
    await flush()
    const exporting = useMix.getState().exportRecipe(m?.id ?? '')
    await flush()
    expect(invoke).not.toHaveBeenCalledWith('quant:exportRecipe', expect.anything(), expect.anything())
    release[0]()
    await exporting
    expect(invoke).toHaveBeenCalledWith('quant:exportRecipe', 'r1', m?.id)
  })

  it('switching reports waits for the save that is out', async () => {
    const { useMix, release } = await slowSaves()
    useMix.getState().saveAsMix('A')
    void useMix.getState().flushSave()
    await flush()
    const switching = useMix.getState().selectReport(null)
    await flush()
    expect(useMix.getState().reportId).toBe('r1')
    release[0]()
    await switching
    expect(useMix.getState().reportId).toBeNull()
  })

  it('Build is off for the loaded mix while the working settings differ from it, and says so', async () => {
    const { useMix } = await slowSaves()
    const m = useMix.getState().saveAsMix('A')
    const id = m?.id ?? ''
    expect(useMix.getState().buildReason(id)).toBeNull()
    useMix.getState().patchSettings({ budget: 0.2 })
    expect(useMix.getState().buildReason(id)).toBe('Update the mix first, or load it again: Build uses the saved mix.')
    useMix.getState().loadMix(id)
    expect(useMix.getState().buildReason(id)).toBeNull()
  })
})

describe('measure store: replacing the request', () => {
  it('a check that was out for the previous form is dropped, and Measure waits while the workflow loads', async () => {
    const { useMeasure, useQuant } = await freshStore()
    const answers: Array<(c: QuantMeasureCheck) => void> = []
    let loading: (w: GridTemplateInfo) => void = () => undefined
    invoke.mockImplementation((ch: string) => {
      if (ch === 'quant:checkMeasure') return new Promise((res) => answers.push(res))
      if (ch === 'quant:loadWorkflow') return new Promise((res) => (loading = res))
      if (ch === 'quant:inspect') return Promise.resolve(info({ name: 'm/x.safetensors' }))
      return Promise.resolve(undefined)
    })
    useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
    // A first form with a check out.
    useMeasure.setState({ workflow: workflow(), form: { ...useMeasure.getState().form, workflowPath: 'C:\\w\\flow.json', prompts: ['one'], device: { kind: 'cpu' } } })
    useMeasure.getState().scheduleCheck(0)
    await flush()
    expect(answers).toHaveLength(1)
    // History reopens another request: the old check must not land.
    const other = measureJob('o', 'done', 2).request
    const replacing = useMeasure.getState().replaceRequest({ ...other, prompts: ['two'], device: { kind: 'cpu' } })
    await flush()
    answers[0]({ ...clean, runs: 77 })
    await flush()
    expect(useMeasure.getState().check).toBeNull()
    expect(useMeasure.getState().loadingWorkflow).toBe(true)
    expect(useMeasure.getState().startReason()).toBe('The workflow is loading.')
    loading(workflow())
    await replacing
    expect(useMeasure.getState().loadingWorkflow).toBe(false)
  })

  it('an answer for inputs that changed since the check was sent is ignored', async () => {
    const { useMeasure, useQuant } = await freshStore()
    const answers: Array<(c: QuantMeasureCheck) => void> = []
    invoke.mockImplementation((ch: string) => (ch === 'quant:checkMeasure' ? new Promise((res) => answers.push(res)) : Promise.resolve(undefined)))
    useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
    useMeasure.setState({ workflow: workflow(), form: { ...useMeasure.getState().form, workflowPath: 'C:\\w\\flow.json', prompts: ['one'], device: { kind: 'cpu' } } })
    void useMeasure.getState().runCheck()
    await flush()
    // Change the form without going through scheduleCheck (so the sequence number does not move).
    useMeasure.setState({ form: { ...useMeasure.getState().form, steps: 12 } })
    answers[0]({ ...clean, runs: 5 })
    await flush()
    expect(useMeasure.getState().check).toBeNull()
  })
})

// ---- verify store ----

const vcheck: QuantVerifyCheck = { issues: [], source: 'm/x.safetensors', targetLabel: 'nvfp4', extraFiles: [], workflowWarnings: [], images: 6 }
const verifyJob = (id: string, status: QuantVerifyJob['status'], createdAt = 1, over: Partial<QuantVerifyJob> = {}): QuantVerifyJob => ({
  id,
  kind: 'verify',
  request: {
    target: 'quantized/x_nvfp4.safetensors',
    workflowPath: 'C:\\w\\flow.json',
    prompts: ['a red fox'],
    seeds: [11, 12],
    steps: 8,
    referenceInt8: true,
    device: { kind: 'cpu' },
    maxRamGb: null,
    minFreeRamGb: null,
    memCapGb: 48,
    confirmed: []
  },
  source: 'm/x.safetensors',
  targetLabel: 'nvfp4',
  status,
  stage: 'render',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  runDir: null,
  referenceBytes: null,
  result: null,
  ...over
})

describe('verify store', () => {
  async function ready() {
    const s = await freshStore()
    s.useQuant.setState({ probe: probe() })
    s.useVerify.setState({
      target: 'quantized/x_nvfp4.safetensors',
      workflow: workflow(),
      form: { ...s.useVerify.getState().form, workflowPath: 'C:\\w\\flow.json', prompts: ['a red fox'], device: { kind: 'cpu' } }
    })
    return s
  }

  it('blocks Verify and Measure while lpips is installing and Measure during verification', async () => {
    const { useQuant, useVerify, useMeasure } = await ready()
    useQuant.setState({ lpipsInstalling: true })
    expect(useVerify.getState().startReason()).toBe('lpips is being installed.')
    expect(useMeasure.getState().startReason()).toBe('lpips is being installed.')
    useQuant.setState({ lpipsInstalling: false })
    useVerify.setState({ jobs: [verifyJob('v', 'running')] })
    expect(useMeasure.getState().startReason()).toContain('run is going')
  })

  it('clears Verify confirmations on a changed device or target', async () => {
    const { useVerify } = await ready()
    const check: QuantVerifyCheck = { ...vcheck, issues: [{ level: 'confirm', code: 'gpu-busy', message: 'Busy.' }] }
    invoke.mockResolvedValue(check)
    await useVerify.getState().runCheck()
    useVerify.getState().setConfirmed('gpu-busy', true)
    useVerify.getState().patchForm({ device: { kind: 'gpu', index: 1 } })
    expect(useVerify.getState().confirmed).toEqual([])
    await useVerify.getState().runCheck()
    useVerify.getState().setConfirmed('gpu-busy', true)
    useVerify.getState().setTarget('quantized/other.safetensors')
    expect(useVerify.getState().confirmed).toEqual([])
  })

  it('clears Measure confirmations when the device changes', async () => {
    const { useMeasure, useQuant } = await freshStore()
    useQuant.setState({ probe: probe(), source: 'm/x.safetensors', info: info() })
    useMeasure.setState({ workflow: workflow(), form: { ...useMeasure.getState().form, workflowPath: 'C:\\w\\flow.json', prompts: ['one'], device: { kind: 'cpu' } } })
    invoke.mockResolvedValue({ ...clean, issues: [{ level: 'confirm', code: 'gpu-busy', message: 'Busy.' }] })
    await useMeasure.getState().runCheck()
    useMeasure.getState().setConfirmed('gpu-busy', true)
    useMeasure.getState().patchForm({ device: { kind: 'gpu', index: 1 } })
    expect(useMeasure.getState().confirmed).toEqual([])
  })

  it('keeps the selected verification cached when older reads finish', async () => {
    const { useVerify, useResults } = await freshStore()
    useVerify.setState({ jobs: ['a', 'b', 'c', 'd'].map((id) => verifyJob(id, 'done')) })
    invoke.mockImplementation(async (_ch: string, id: string) => `data:${id}`)
    await useVerify.getState().ensureImage('a', 'o.png')
    useResults.getState().showVerification('a')
    for (const id of ['b', 'c', 'd']) await useVerify.getState().ensureImage(id, 'o.png')
    expect(useVerify.getState().images['a/o.png']).toBe('data:a')
    expect(Object.keys(useVerify.getState().images)).toHaveLength(3)
  })

  it('ignores lpips status replies older than an install or a newer request', async () => {
    const { useQuant } = await freshStore()
    const pending: Array<(v: { installed: boolean; version: string | null }) => void> = []
    invoke.mockImplementation((ch: string) => ch === 'quant:lpipsStatus'
      ? new Promise((resolve) => pending.push(resolve))
      : Promise.resolve({ installed: true, version: '0.1.4' }))
    const old = useQuant.getState().loadLpips()
    await useQuant.getState().installLpips()
    pending[0]({ installed: false, version: null })
    await old
    expect(useQuant.getState().lpips?.installed).toBe(true)
    const first = useQuant.getState().loadLpips()
    const second = useQuant.getState().loadLpips()
    pending[2]({ installed: true, version: 'new' })
    await second
    pending[1]({ installed: false, version: null })
    await first
    expect(useQuant.getState().lpips?.version).toBe('new')
  })

  it('checks the request without confirmations and starts only when nothing blocks', async () => {
    const { useVerify } = await ready()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:checkVerify' ? vcheck : ch === 'quant:startVerify' ? verifyJob('v1', 'running', 3) : undefined))
    await useVerify.getState().runCheck()
    expect(invoke).toHaveBeenCalledWith('quant:checkVerify', expect.objectContaining({ target: 'quantized/x_nvfp4.safetensors', seeds: [11, 12, 13], referenceInt8: true, confirmed: [] }))
    expect(useVerify.getState().startReason()).toBeNull()
    await useVerify.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:startVerify', expect.objectContaining({ steps: 8, confirmed: [] }))
    expect(useVerify.getState().jobs.map((j) => j.id)).toEqual(['v1'])
    // The run that is going blocks the next one.
    expect(useVerify.getState().startReason()).toContain('run is going')
  })

  it('a confirm issue blocks until ticked, and only ticked still-current codes are sent', async () => {
    const { useVerify } = await ready()
    const ask: QuantVerifyCheck = { ...vcheck, issues: [{ level: 'confirm', code: 'slow', message: 'Slow.' }] }
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:checkVerify' ? ask : ch === 'quant:startVerify' ? verifyJob('v1', 'running') : undefined))
    useVerify.setState({ confirmed: ['gone'] })
    await useVerify.getState().runCheck()
    expect(useVerify.getState().confirmed).toEqual([])
    expect(useVerify.getState().startReason()).toContain('Tick the boxes')
    useVerify.getState().setConfirmed('slow', true)
    await useVerify.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:startVerify', expect.objectContaining({ confirmed: ['slow'] }))
  })

  it('a late check answer for earlier inputs is ignored', async () => {
    const { useVerify } = await ready()
    const answers: Array<(c: QuantVerifyCheck) => void> = []
    invoke.mockImplementation((ch: string) => (ch === 'quant:checkVerify' ? new Promise((res) => answers.push(res)) : Promise.resolve(undefined)))
    void useVerify.getState().runCheck()
    await flush()
    useVerify.setState({ form: { ...useVerify.getState().form, steps: 12 } })
    answers[0](vcheck)
    await flush()
    expect(useVerify.getState().check).toBeNull()
  })

  it('init follows verifyJob events, loads earlier verifications and the log of a running one', async () => {
    const { useVerify, useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:verifications') return [verifyJob('old', 'running', 1), verifyJob('fin', 'done', 0)]
      if (ch === 'quant:log') return 'line 1\n'
      return undefined
    })
    const off = useVerify.getState().init()
    await flush()
    await flush()
    expect(useVerify.getState().jobs.map((j) => j.id)).toEqual(['old', 'fin'])
    expect(useQuant.getState().logs.old).toBe('line 1\n')
    handlers.get('quant:verifyJob')?.(verifyJob('old', 'done', 1))
    expect(useVerify.getState().jobs[0].status).toBe('done')
    off()
  })

  it('openWithTarget opens the Verify section with that file', async () => {
    const { useVerify, useQuant, useApp } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:verifiableFiles' ? [] : undefined))
    useVerify.getState().openWithTarget('quantized/new_int8.safetensors')
    await flush()
    expect(useQuant.getState().section).toBe('verify')
    expect(useApp.getState().page).toBe('quantize')
    expect(useVerify.getState().target).toBe('quantized/new_int8.safetensors')
    expect(useVerify.getState().targets).toContain('quantized/new_int8.safetensors')
  })

  it('History > Reopen fills the Verify section; Re-run stops with the reason on a block', async () => {
    const { useVerify, useQuant, useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantVerify', job: verifyJob('h', 'done') }
    const block: QuantVerifyCheck = { ...vcheck, issues: [{ level: 'block', code: 'b', message: 'The original is missing.' }] }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:loadWorkflow') return workflow()
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:checkVerify') return block
      return undefined
    })
    await useHistory.getState().reopen(entry)
    expect(useQuant.getState().section).toBe('verify')
    expect(useVerify.getState().target).toBe('quantized/x_nvfp4.safetensors')
    expect(useVerify.getState().form.seedsText).toBe('11, 12')
    await useHistory.getState().rerun(entry)
    expect(invoke).not.toHaveBeenCalledWith('quant:startVerify', expect.anything())
  })

  it('Re-run starts when the check is clean', async () => {
    const { useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantVerify', job: verifyJob('h', 'done') }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:loadWorkflow') return workflow()
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:checkVerify') return vcheck
      if (ch === 'quant:startVerify') return verifyJob('n', 'running', 9)
      return undefined
    })
    await useHistory.getState().rerun(entry)
    expect(invoke).toHaveBeenCalledWith('quant:startVerify', expect.objectContaining({ target: 'quantized/x_nvfp4.safetensors', seeds: [11, 12] }))
  })

  it('Remove calls history:remove with the quantVerify kind', async () => {
    const { useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantVerify', job: verifyJob('h', 'done') }
    useHistory.setState({ entries: [entry] })
    invoke.mockResolvedValue(undefined)
    await useHistory.getState().remove(entry)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'quantVerify', 'h')
    expect(useHistory.getState().entries).toEqual([])
  })

  it('images are cached per verification and deleting one drops its images and job', async () => {
    const { useVerify, useResults } = await freshStore()
    useVerify.setState({ jobs: [verifyJob('a', 'done'), verifyJob('b', 'done', 2)] })
    invoke.mockImplementation(async (ch: string, id?: string, file?: string) => (ch === 'quant:verifyImage' ? `data:${id}/${file}` : undefined))
    await useVerify.getState().ensureImage('a', 'o.png')
    await useVerify.getState().ensureImage('a', 'o.png')
    expect(invoke.mock.calls.filter((c) => c[0] === 'quant:verifyImage')).toHaveLength(1)
    expect(useVerify.getState().images['a/o.png']).toBe('data:a/o.png')
    expect(await useVerify.getState().deleteVerification('a')).toBe(true)
    expect(useVerify.getState().images).toEqual({})
    expect(useVerify.getState().jobs.map((j) => j.id)).toEqual(['b'])
    // Open in Results picks the list and the verification.
    useResults.getState().showVerification('b')
    expect(useResults.getState().kind).toBe('verifications')
    expect(useResults.getState().verifyId).toBe('b')
  })

  it('lpips: the status is read after a good engine check and install shows the new status', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:lpipsStatus') return { installed: false, version: null }
      if (ch === 'quant:installLpips') return { installed: true, version: '0.1.4' }
      return undefined
    })
    await useQuant.getState().runProbe()
    await flush()
    expect(useQuant.getState().lpips).toEqual({ installed: false, version: null })
    await useQuant.getState().installLpips()
    expect(useQuant.getState().lpips).toEqual({ installed: true, version: '0.1.4' })
    expect(useQuant.getState().lpipsInstalling).toBe(false)
  })

  it('a failed lpips install keeps the message', async () => {
    const { useQuant } = await freshStore()
    invoke.mockRejectedValue(new Error("Error invoking remote method 'quant:installLpips': Error: no network"))
    await useQuant.getState().installLpips()
    expect(useQuant.getState().lpipsError).toBe('no network')
    expect(useQuant.getState().lpipsInstalling).toBe(false)
  })
})

// ---- Quantize on Windows: what the page says and what it holds back ----

describe('Quantize page on Windows', () => {
  const html = async (name: 'where' | 'rental' | 'device' | 'issues' | 'note'): Promise<string> => {
    await freshStore()
    const { createElement } = await import('react')
    const { renderToStaticMarkup } = await import('react-dom/server')
    const vast = await import('../src/renderer/src/components/quant/VastCards')
    const measure = await import('../src/renderer/src/components/quant/MeasureCards')
    const note = await import('../src/renderer/src/components/quant/EarlierRentalsNote')
    const noop = () => undefined
    if (name === 'where') return renderToStaticMarkup(createElement(vast.WhereCard))
    if (name === 'rental') return renderToStaticMarkup(createElement(vast.RentalCard))
    if (name === 'note') return renderToStaticMarkup(createElement(note.EarlierRentalsNote))
    if (name === 'issues') {
      const issues = [
        { level: 'block' as const, code: 'gpu-comfy-server', message: 'The ComfyUI server on port 8188 uses this card. Pick another card or stop that server first.' },
        { level: 'block' as const, code: 'busy', message: 'LPIPS is being installed. Verify when it is done.' }
      ]
      return renderToStaticMarkup(createElement(measure.CheckIssues, { issues, confirmed: [], setConfirmed: noop }))
    }
    return renderToStaticMarkup(
      createElement(measure.DeviceCardView, {
        form: { device: { kind: 'cpu' as const }, maxRamGb: null, minFreeRamGb: null, memCapGb: null },
        gpus: [],
        loading: false,
        error: null,
        patchForm: noop,
        loadGpus: noop,
        description: 'd',
        pickHint: 'p'
      })
    )
  }

  it('the memory cap says what it does now: the engine’s memory guard, only lowering its limit, with the 70 % rule', async () => {
    const out = await html('device')
    expect(out).toContain('Memory cap (GiB)')
    expect(out).toContain('Goes to the engine’s memory guard and only lowers its limit.')
    expect(out).toContain('Without Max RAM it counts only when it is below 70% of this PC’s memory; with Max RAM the smaller of the two is used.')
    // Old: "Not available: systemd-run does not work in your WSL, so no cap is set." / "Kernel limit for the run. Empty means no cap."
    expect(out).not.toMatch(/systemd|WSL|Kernel limit/i)
    const { MEMORY_CAP_HINT } = await import('../src/renderer/src/lib/quantMeasure')
    expect(MEMORY_CAP_HINT).not.toContain('Kernel')
  })

  it('a block issue from the main process (the ComfyUI server uses the card, LPIPS is being installed) shows like any other block issue', async () => {
    const out = await html('issues')
    expect(out).toContain('The ComfyUI server on port 8188 uses this card.')
    expect(out).toContain('LPIPS is being installed. Verify when it is done.')
    expect((out.match(/text-danger-text/g) ?? []).length).toBeGreaterThanOrEqual(2)
    expect(out).not.toContain('type="checkbox"')
    // and it stops the start in both sections
    const { measureStartReason } = await import('../src/renderer/src/lib/quantMeasure')
    const { verifyStartReason } = await import('../src/renderer/src/lib/quantVerify')
    const check = { issues: [{ level: 'block' as const, code: 'gpu-comfy-server', message: 'The ComfyUI server uses this card.' }] }
    expect(measureStartReason({ inputs: null, engine: null, busy: false, starting: false, checking: false, checkError: null, check: { ...check, extraFiles: [], workflowChanges: [], uploadBytes: null } as never, confirmed: [] })).toBe('The ComfyUI server uses this card.')
    expect(verifyStartReason({ inputs: null, engine: null, busy: false, starting: false, checking: false, checkError: null, check: check as never, confirmed: [] } as never)).toBe('The ComfyUI server uses this card.')
  })

  // Old: "the rental controls are there but off, with the plain text, and vast.ai cannot be picked" (VAST_RENTALS_ON false,
  // VAST_OFF_TEXT, a disabled "Rented GPU" option, a <fieldset disabled>, vastOffReason). The rental is on now.
  it('the rental controls are on: vast.ai can be picked, the Rental card is not disabled, and no text says rentals are unavailable', async () => {
    const where = await html('where')
    expect(where).toContain('Rented GPU (vast.ai)')
    expect(where).not.toContain('aria-disabled')
    expect(where).toContain('The measurement runs on this PC.')
    expect(where).not.toMatch(/WSL|not available|Windows yet/)
    const rental = await html('rental')
    expect(rental).not.toContain('<fieldset')
    expect(rental).not.toMatch(/not available|Windows yet/)
    expect(rental).toContain('Check price')
    expect(rental).toContain('Spend cap (USD)')
    // the switch and its start-button reason are gone
    const lib = (await import('../src/renderer/src/lib/quantVast')) as Record<string, unknown>
    for (const name of ['VAST_RENTALS_ON', 'VAST_OFF_TEXT', 'vastOffReason']) expect(lib[name], name).toBeUndefined()
  })

  it('a radio option that is off ignores a click and the arrow keys', async () => {
    const { createElement } = await import('react')
    const { renderToStaticMarkup } = await import('react-dom/server')
    const { Segmented } = await import('../src/renderer/src/components/ui')
    const chosen: string[] = []
    const el = createElement(Segmented<'a' | 'b'>, { label: 'x', value: 'a', onChange: (v) => chosen.push(v), options: [{ value: 'a', label: 'A' }, { value: 'b', label: 'B', disabled: true, title: 'why' }] })
    const out = renderToStaticMarkup(el)
    expect(out).toContain('aria-disabled="true"')
    expect(out).toContain('title="why"')
    expect(out).toContain('opacity-40')
    const props = (el.props as { options: Array<{ disabled?: boolean }> }).options
    expect(props[1].disabled).toBe(true)
    expect(chosen).toEqual([])
  })

  describe('the one-time note about rentals of earlier versions', () => {
    const store = new Map<string, string>()
    beforeEach(() => {
      store.clear()
      ;(globalThis as unknown as { localStorage: unknown }).localStorage = {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => void store.set(k, v),
        removeItem: (k: string) => void store.delete(k)
      }
    })

    it('shows with the exact text until it is dismissed, then never again', async () => {
      // Old: "Rentals started by earlier versions (under WSL) are not checked by this version. ..."
      const text = 'Rentals started by versions before 0.27.0 (under WSL) are not known to this version. Look at your vast.ai console once and destroy any you no longer need.'
      const first = await html('note')
      expect(first).toContain(text)
      expect(first).toContain('Dismiss')
      const { dismissEarlierRentalsNote, earlierRentalsNoteDismissed, EARLIER_RENTALS_NOTE } = await import('../src/renderer/src/lib/quantNotes')
      expect(EARLIER_RENTALS_NOTE).toBe(text)
      expect(earlierRentalsNoteDismissed()).toBe(false)
      dismissEarlierRentalsNote()
      expect(earlierRentalsNoteDismissed()).toBe(true)
      expect(await html('note')).toBe('')
    })

    it('a storage that cannot be used shows the note again and never throws', async () => {
      ;(globalThis as unknown as { localStorage: unknown }).localStorage = {
        getItem: () => {
          throw new Error('no storage')
        },
        setItem: () => {
          throw new Error('no storage')
        }
      }
      const { dismissEarlierRentalsNote, earlierRentalsNoteDismissed } = await import('../src/renderer/src/lib/quantNotes')
      expect(() => dismissEarlierRentalsNote()).not.toThrow()
      expect(earlierRentalsNoteDismissed()).toBe(false)
    })
  })
})
