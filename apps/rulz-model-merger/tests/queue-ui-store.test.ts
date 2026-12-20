// Store and reason tests of the Queue page and the "Add to queue" buttons, with a mocked window.rulz. The stores need DOM
// types, so this file is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { extractMemoryProblem } from '../src/shared/extract'
import { QUEUE_MAX_ENTRIES, emptyQueueState, type QueueEntry, type QueueState } from '../src/shared/queue'

vi.setConfig({ testTimeout: 30000 })

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()

const entry = (id: string, status: QueueEntry['status'], over: Partial<QueueEntry> = {}): QueueEntry =>
  ({
    id,
    kind: 'extract',
    recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors', rank: 8, outputName: 'o' },
    title: `Extract LoRA: ${id}`,
    addedAt: 1,
    target: null,
    wsl: null,
    stamp: null,
    status,
    jobId: null,
    error: null,
    note: null,
    startedAt: null,
    finishedAt: null,
    ...over
  }) as QueueEntry
const stateWith = (entries: QueueEntry[], over: Partial<QueueState> = {}): QueueState => ({ ...emptyQueueState(), entries, ...over })

async function fresh() {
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
    }
  }
  const { useQueue } = await import('../src/renderer/src/stores/queue')
  const { useMerge } = await import('../src/renderer/src/stores/merge')
  const { useExtract } = await import('../src/renderer/src/stores/extract')
  const { useQuant } = await import('../src/renderer/src/stores/quant')
  const { useLoraMerge } = await import('../src/renderer/src/stores/loraMerge')
  return { useQueue, useMerge, useExtract, useQuant, useLoraMerge }
}

function deferred<T>() {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('the queue store', () => {
  beforeEach(() => undefined)

  it('reads the queue at start and follows its events', async () => {
    const { useQueue } = await fresh()
    invoke.mockResolvedValue(stateWith([entry('a', 'waiting')]))
    const off = useQueue.getState().init()
    await Promise.resolve()
    await Promise.resolve()
    expect(useQueue.getState().state?.entries).toHaveLength(1)
    handlers.get('queue:state')?.(stateWith([entry('a', 'running'), entry('b', 'waiting')]))
    expect(useQueue.getState().state?.entries.map((e) => e.status)).toEqual(['running', 'waiting'])
    off()
    expect(handlers.has('queue:state')).toBe(false)
  })

  it('an answer that was overtaken by a newer event is dropped', async () => {
    const { useQueue } = await fresh()
    invoke.mockResolvedValue(stateWith([], { rev: 1 }))
    useQueue.getState().init()
    const d = deferred<QueueState>()
    invoke.mockReturnValue(d.promise)
    const p = useQueue.getState().start()
    handlers.get('queue:state')?.(stateWith([entry('a', 'running')], { rev: 5 }))
    d.resolve(stateWith([entry('a', 'checking')], { rev: 4 }))
    await p
    expect(useQueue.getState().state?.entries[0].status).toBe('running')
  })

  it('the first answer wins over an older event that came before it', async () => {
    const { useQueue } = await fresh()
    const d = deferred<QueueState>()
    invoke.mockReturnValue(d.promise)
    useQueue.getState().init()
    handlers.get('queue:state')?.(stateWith([], { rev: 1 }))
    d.resolve(stateWith([entry('a', 'waiting')], { rev: 2 }))
    await new Promise((r) => setTimeout(r, 0))
    expect(useQueue.getState().state?.entries).toHaveLength(1)
  })

  it('two quick clicks add one job', async () => {
    const { useQueue } = await fresh()
    const d = deferred<QueueState>()
    invoke.mockReturnValue(d.promise)
    const req = { kind: 'extract', recipe: { kind: 'diffusion', a: 'a', b: 'b', rank: 8, outputName: 'o' } } as never
    const first = useQueue.getState().add(req)
    const second = useQueue.getState().add(req)
    expect(await second).toBe(false)
    expect(useQueue.getState().adding).toBe(true)
    d.resolve(stateWith([entry('a', 'waiting')]))
    expect(await first).toBe(true)
    expect(invoke).toHaveBeenCalledTimes(1)
    expect(useQueue.getState().adding).toBe(false)
    expect(useQueue.getState().state?.entries).toHaveLength(1)
  })

  it('a refusal leaves the list as it was and the button usable again', async () => {
    const { useQueue } = await fresh()
    useQueue.setState({ state: stateWith([entry('a', 'waiting')]) })
    invoke.mockRejectedValue(new Error("Error invoking remote method 'queue:add': Error: The queue is full."))
    expect(await useQueue.getState().add({ kind: 'extract', recipe: {} } as never)).toBe(false)
    expect(useQueue.getState().adding).toBe(false)
    expect(useQueue.getState().state?.entries).toHaveLength(1)
  })

  it('the buttons call the main process and take its answer', async () => {
    const { useQueue } = await fresh()
    invoke.mockResolvedValue(stateWith([entry('a', 'waiting')], { running: true }))
    await useQueue.getState().start()
    expect(invoke).toHaveBeenLastCalledWith('queue:start')
    await useQueue.getState().move('a', -1)
    expect(invoke).toHaveBeenLastCalledWith('queue:move', 'a', -1)
    await useQueue.getState().setStopOnFailure(false)
    expect(invoke).toHaveBeenLastCalledWith('queue:setStopOnFailure', false)
    expect(await useQueue.getState().cancelCurrent()).toBe(true)
    invoke.mockRejectedValue(new Error('no'))
    expect(await useQueue.getState().cancelCurrent()).toBe(false)
  })
})

describe('what each page sends to the queue', () => {
  it('merge: the recipe of the form', async () => {
    const { useQueue, useMerge } = await fresh()
    invoke.mockResolvedValue(stateWith([entry('a', 'waiting')]))
    useMerge.setState({ recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'out' } })
    expect(await useMerge.getState().addToQueue()).toBe(true)
    expect(invoke).toHaveBeenCalledWith('queue:add', { kind: 'merge', recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'out' } })
    expect(useQueue.getState().state).not.toBeNull()
  })

  it('extract: the output name is trimmed like Start does', async () => {
    const { useExtract } = await fresh()
    invoke.mockResolvedValue(stateWith([]))
    useExtract.setState({ recipe: { kind: 'diffusion', a: 'a', b: 'b', rank: 8, outputName: '  my lora ' } })
    await useExtract.getState().addToQueue()
    expect(invoke).toHaveBeenCalledWith('queue:add', { kind: 'extract', recipe: { kind: 'diffusion', a: 'a', b: 'b', rank: 8, outputName: 'my lora' } })
  })

  it('quantize: nothing is queued without a source', async () => {
    const { useQuant } = await fresh()
    invoke.mockResolvedValue(stateWith([]))
    useQuant.setState({ source: null })
    expect(await useQuant.getState().addToQueue()).toBe(false)
    expect(invoke).not.toHaveBeenCalled()
    useQuant.setState({ source: 'f/a.safetensors', format: 'nvfp4', outputName: 'a_nvfp4' })
    await useQuant.getState().addToQueue()
    expect(invoke).toHaveBeenCalledWith('queue:add', { kind: 'quantize', recipe: expect.objectContaining({ source: 'f/a.safetensors', format: 'nvfp4' }) })
  })
})

describe('reasons for "Add to queue"', () => {
  it('merge: a running or starting merge does not matter, everything else does', async () => {
    const { mergeQueueReason, mergeStartReason } = await import('../src/renderer/src/lib/history')
    const base = {
      recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'out' },
      connected: true,
      nodes: {},
      jobs: [{ status: 'running' as const }],
      check: { problems: [] },
      checking: false,
      checkError: null,
      starting: true
    }
    expect(mergeStartReason(base)).toContain('still running')
    expect(mergeQueueReason(base)).toBeNull()
    expect(mergeQueueReason({ ...base, connected: false })).toBe('Connect to ComfyUI on the Server page first.')
    expect(mergeQueueReason({ ...base, recipe: { ...base.recipe, b: '' } })).toBe('Choose A and B.')
    expect(mergeQueueReason({ ...base, check: { problems: ['x'] } })).toBe('Fix the problems in the check first.')
  })

  it('extract: too little memory right now does not stop it, other problems do', async () => {
    const { extractQueueReason, extractStartReason, extractKey } = await import('../src/renderer/src/lib/extract')
    const recipe = { kind: 'diffusion' as const, a: 'a', b: 'b', rank: 8, outputName: 'o' }
    const GIB = 1024 ** 3
    const memory = extractMemoryProblem(30 * GIB, 10 * GIB)
    const base = { recipe, jobs: [{ status: 'running' as const }], checkKey: extractKey(recipe), checking: false, checkError: null, starting: true }
    const tight = { problems: [memory], ramNeededBytes: 30 * GIB, ramFreeBytes: 10 * GIB }
    expect(extractStartReason({ ...base, check: tight })).toContain('An extract is running')
    expect(extractQueueReason({ ...base, check: tight })).toBeNull()
    expect(extractQueueReason({ ...base, check: { ...tight, problems: ['Model A was not found.', memory] } })).toBe('Model A was not found.')
    expect(extractQueueReason({ ...base, check: { problems: [memory] } })).toBe(memory) // no numbers: it cannot be told apart, so it blocks
    expect(extractQueueReason({ ...base, check: null })).toBe('The files have not been checked yet.')
  })

  it('LoRA merge, quantize, mix and sweep: busy and starting are ignored', async () => {
    const lora = await import('../src/renderer/src/lib/loraMerge')
    const rows = [
      { id: '1', name: 'a.safetensors', weight: 1 },
      { id: '2', name: 'b.safetensors', weight: 1 }
    ]
    const loraState = { rows, check: { problems: [] } as never, checking: false, checkError: null, jobs: [{ status: 'running' as const }], starting: true, outputName: 'o', mode: 'concat' as const }
    expect(lora.loraMergeBlockReason(loraState as never)).toBe('A LoRA merge is running.')
    expect(lora.loraMergeQueueReason(loraState as never)).toBeNull()

    const quant = await import('../src/renderer/src/lib/quant')
    const q = { probe: { ok: true, problems: [] }, probing: false, probeError: null, source: null, info: null, inspecting: false, inspectError: null, outputName: 'o', jobs: [{ status: 'running' as const }], starting: true, measureBusy: true, verifyBusy: true, lpipsBusy: true }
    expect(quant.quantBlockReason(q as never)).toBe('lpips is being installed.')
    expect(quant.quantQueueReason(q as never)).toBe('Pick a source file.')

    const mix = await import('../src/renderer/src/lib/quantMix')
    const m = { source: 'a.safetensors', mixSaved: true, dirty: false, busy: true, starting: true, outputName: 'out', engine: null }
    expect(mix.mixBuildReason(m)).toBe('A quantize or measure run is going.')
    expect(mix.mixQueueReason(m)).toBeNull()
    expect(mix.mixQueueReason({ ...m, dirty: true })).toContain('Update the mix first')

    const grid = await import('../src/renderer/src/lib/grid')
    const g = { grids: [{ status: 'running' as const }], connected: false, starting: true, template: null }
    expect(grid.gridBlockReason(g as never)).toContain('still running')
    expect(grid.gridQueueReason(g as never)).toBe('Connect to ComfyUI on the Server page first.')
  })
})

describe('queue page helpers', () => {
  it('counts waiting jobs, labels the navigation, and says why adding is off', async () => {
    const q = await import('../src/renderer/src/lib/queue')
    const s = stateWith([entry('a', 'done'), entry('b', 'waiting'), entry('c', 'checking'), entry('d', 'error'), entry('e', 'waiting')])
    expect(q.queueWaitingCount(s)).toBe(3)
    expect(q.queueWaitingCount(null)).toBe(0)
    expect(q.queueNavLabel(0)).toBe('Queue')
    expect(q.queueNavLabel(1)).toBe('Queue, 1 job waiting')
    expect(q.queueNavLabel(3)).toBe('Queue, 3 jobs waiting')
    expect(q.queueAddBlock(null)).toBeNull()
    expect(q.queueAddBlock(stateWith([]))).toBeNull()
    expect(q.queueAddBlock(stateWith([], { locked: 'newer file' }))).toBe('newer file')
    const full = stateWith(Array.from({ length: QUEUE_MAX_ENTRIES }, (_, i) => entry(`e${i}`, 'done')))
    expect(q.queueAddBlock(full)).toContain('full')
    expect(q.queuePosition(s.entries, 'b')).toBe(1)
    expect(q.queuePosition(s.entries, 'c')).toBe(2)
    expect(q.queuePosition(s.entries, 'e')).toBe(3)
    expect(q.queuePosition(s.entries, 'a')).toBeNull()
  })

  it('says what the queue is doing, and what a job does', async () => {
    const q = await import('../src/renderer/src/lib/queue')
    expect(q.queueStateText(stateWith([entry('a', 'waiting')]))).toContain('Press Start queue')
    expect(q.queueStateText(stateWith([entry('a', 'waiting')], { pauseReason: 'The queue does not start by itself after a restart.' }))).toContain('after a restart')
    expect(q.queueStateText(stateWith([entry('a', 'checking')], { running: true, waiting: 'Waiting for a merge to finish.' }))).toBe('Waiting for a merge to finish.')
    expect(q.queueStateText(stateWith([entry('a', 'running')], { running: true, pausing: true }))).toContain('Pausing')
    expect(q.queueEntrySummary(entry('a', 'waiting'))).toContain('rank 8')
    expect(q.queueEntrySummary({ ...entry('a', 'error'), kind: 'invalid', rawKind: null, recipe: 5 } as never)).toBe('This entry could not be read.')
    expect(q.canRetry(entry('a', 'error'))).toBe(true)
    expect(q.canRetry(entry('a', 'waiting'))).toBe(false)
    expect(q.canRetry({ ...entry('a', 'error'), kind: 'invalid', rawKind: null, recipe: 5 } as never)).toBe(false)
    expect(q.progressText({ done: 1, total: 4 })).toEqual({ fraction: 0.25, text: '25%' })
    expect(q.progressText({ value: 3, max: 0 })).toBeNull()
  })
})
