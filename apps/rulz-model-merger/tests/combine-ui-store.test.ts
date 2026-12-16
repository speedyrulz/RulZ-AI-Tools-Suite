// Store tests of Combine fine-tunes with a mocked window.rulz. Like extract-ui-store.test.ts this file needs DOM types, so it is
// typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_COMBINE_RECIPE, type CombineCheck, type CombineJob, type CombineRecipe } from '../src/shared/combine'
import type { HistoryEntry } from '../src/shared/history'
import { emptyQueueState, type QueueEntry } from '../src/shared/queue'
import { combineKey } from '../src/renderer/src/lib/combine'
import { QUEUE_KIND_LABEL, queueEntrySummary } from '../src/renderer/src/lib/queue'

// Every test re-imports the renderer stores (vi.resetModules); the first import transforms them all.
vi.setConfig({ testTimeout: 30000 })

const check = (over: Partial<CombineCheck> = {}): CombineCheck => ({
  a: null,
  tunes: [],
  problems: [],
  warnings: [],
  layers: 100,
  estimatedBytes: 1024,
  diskFreeBytes: 1024 ** 3,
  ramNeededBytes: 1024 ** 2,
  ramFreeBytes: 1024 ** 3,
  ...over
})
const recipe = (over: Partial<CombineRecipe> = {}): CombineRecipe => ({
  ...DEFAULT_COMBINE_RECIPE,
  a: 'base.safetensors',
  tunes: [
    { name: 'one.safetensors', weight: 1 },
    { name: 'two.safetensors', weight: 0.5 }
  ],
  outputName: 'combined',
  ...over
})
const job = (id: string, status: CombineJob['status'], createdAt = 1, over: Partial<CombineJob> = {}): CombineJob => ({
  id,
  recipe: recipe(),
  status,
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 1,
  progress: null,
  error: null,
  output: null,
  ...over
})

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()

async function freshStore() {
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
    // Late-bound, so the fake timers of the test apply.
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: ReturnType<typeof setTimeout>) => globalThis.clearTimeout(id)
  }
  const { useCombine } = await import('../src/renderer/src/stores/combine')
  const { useExtract } = await import('../src/renderer/src/stores/extract')
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useHistory } = await import('../src/renderer/src/stores/history')
  const { useQueue } = await import('../src/renderer/src/stores/queue')
  const { useMerge } = await import('../src/renderer/src/stores/merge')
  return { useCombine, useExtract, useApp, useHistory, useQueue, useMerge }
}

const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms)
const DEBOUNCE = 400

/** A promise the test settles by hand, to answer calls in a chosen order. */
function deferred<T>() {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('combine store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('starts with two empty fine-tunes of weight 1, and its own copy of the defaults', async () => {
    const { useCombine } = await freshStore()
    const s = useCombine.getState()
    expect(s.recipe).toEqual(DEFAULT_COMBINE_RECIPE)
    expect(s.recipe.tunes).not.toBe(DEFAULT_COMBINE_RECIPE.tunes)
    s.patchTunes((t) => [...t.slice(0, 1), { ...t[1], name: 'x' }])
    expect(DEFAULT_COMBINE_RECIPE.tunes[1].name).toBe('')
  })

  it('checks after a pause, sends the recipe without its name, and enables the start', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    useCombine.getState().setRecipe({ a: 'base.safetensors' })
    expect(useCombine.getState().checking).toBe(false) // no fine-tune yet
    useCombine.getState().patchTunes((t) => t.map((x, i) => (i === 0 ? { ...x, name: 'tuned/one.safetensors' } : x)))
    expect(useCombine.getState().checking).toBe(true)
    expect(invoke).not.toHaveBeenCalledWith('combine:inspect', expect.anything())
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenCalledWith('combine:inspect', {
      kind: 'diffusion',
      a: 'base.safetensors',
      tunes: [
        { name: 'tuned/one.safetensors', weight: 1 },
        { name: '', weight: 1 }
      ],
      method: 'ties',
      keep: 0.2,
      drop: 0.5,
      seed: 0,
      textEncoder: 'combine'
    })
    const s = useCombine.getState()
    expect(s.checking).toBe(false)
    expect(s.checkKey).toBe(combineKey(s.recipe))
    expect(s.recipe.outputName).toBe('base_ties')
  })

  it('drops an answer that comes after a newer question, and an old failure too', async () => {
    const { useCombine } = await freshStore()
    const first = deferred<CombineCheck>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'combine:inspect') return []
      return ++calls === 1 ? first.promise : check({ layers: 7 })
    })
    useCombine.setState({ recipe: recipe({ tunes: [{ name: 'one.safetensors', weight: 1 }, { name: '', weight: 1 }] }) })
    useCombine.getState().setRecipe({ a: 'first.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(1)
    useCombine.getState().setRecipe({ a: 'second.safetensors' })
    useCombine.getState().setRecipe({ a: 'third.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(2) // the two quick changes sent one request
    expect(useCombine.getState().check?.layers).toBe(7)
    first.resolve(Promise.reject(new Error('late failure')) as never)
    await tick()
    expect(useCombine.getState().checkError).toBeNull()
    expect(useCombine.getState().check?.layers).toBe(7)
    expect(useCombine.getState().checkKey).toBe(combineKey(useCombine.getState().recipe))
  })

  it('shows a failed check as an error, without the old answer', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'combine:inspect') throw new Error("Error invoking remote method 'combine:inspect': Error: WSL is not set up")
      return []
    })
    useCombine.setState({ recipe: recipe() })
    useCombine.getState().setRecipe({ a: 'other.safetensors' })
    await tick(DEBOUNCE)
    expect(useCombine.getState().checkError).toBe('WSL is not set up')
    expect(useCombine.getState().check).toBeNull()
    expect(useCombine.getState().checkKey).toBeNull()
  })

  it('a weight, Keep or method change keeps the answer on screen and asks again; a file change clears it', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    useCombine.setState({ recipe: recipe() })
    useCombine.getState().runCheck()
    await tick(DEBOUNCE)
    const before = useCombine.getState().check
    expect(before).not.toBeNull()
    useCombine.getState().patchTunes((t) => t.map((x, i) => (i === 1 ? { ...x, weight: 0.8 } : x)))
    expect(useCombine.getState().check).toBe(before)
    expect(useCombine.getState().checking).toBe(true)
    await tick(DEBOUNCE)
    expect(useCombine.getState().checkKey).toBe(combineKey(useCombine.getState().recipe))
    useCombine.getState().setRecipe({ keep: 0.4 })
    expect(useCombine.getState().check).not.toBeNull()
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenLastCalledWith('combine:inspect', expect.objectContaining({ keep: 0.4 }))
    useCombine.getState().setRecipe({ method: 'dare' })
    expect(useCombine.getState().check).not.toBeNull()
    await tick(DEBOUNCE)
    useCombine.getState().setRecipe({ a: 'other.safetensors' })
    expect(useCombine.getState().check).toBeNull()
  })

  it('a setting of the other method asks nothing', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    useCombine.setState({ recipe: recipe() })
    useCombine.getState().runCheck()
    await tick(DEBOUNCE)
    invoke.mockClear()
    useCombine.getState().setRecipe({ seed: 99, drop: 0.7 })
    expect(useCombine.getState().checking).toBe(false)
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalled()
    expect(useCombine.getState().recipe).toMatchObject({ seed: 99, drop: 0.7 })
  })

  it('does not ask while the form cannot make a question', async () => {
    const { useCombine } = await freshStore()
    invoke.mockResolvedValue([])
    useCombine.getState().setRecipe({ a: 'x.safetensors' })
    // The same file as the base model, and as another fine-tune.
    useCombine.getState().patchTunes((t) => t.map((x, i) => (i === 0 ? { ...x, name: 'x.safetensors' } : x)))
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalledWith('combine:inspect', expect.anything())
    expect(useCombine.getState().checking).toBe(false)
    useCombine.getState().patchTunes((t) => t.map((x, i) => (i === 0 ? { ...x, name: 'y.safetensors', weight: 0 } : x)))
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalledWith('combine:inspect', expect.anything())
  })

  it('adds and removes fine-tunes within 2..5 and asks for the list again', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    useCombine.setState({ recipe: recipe() })
    const { addTune, removeTune } = await import('../src/renderer/src/lib/combine')
    for (let i = 0; i < 6; i++) useCombine.getState().patchTunes(addTune)
    expect(useCombine.getState().recipe.tunes).toHaveLength(5)
    for (let i = 0; i < 6; i++) useCombine.getState().patchTunes((t) => removeTune(t, t.length - 1))
    expect(useCombine.getState().recipe.tunes).toHaveLength(2)
    // The removed rows were empty or equal to the first two: the answer to ask is the one of the two chosen files.
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenLastCalledWith('combine:inspect', expect.objectContaining({ tunes: [{ name: 'one.safetensors', weight: 1 }, { name: 'two.safetensors', weight: 0.5 }] }))
  })

  it('another kind empties the base model and the fine-tunes, keeps their weights, and ignores a late list of the old kind', async () => {
    const { useCombine } = await freshStore()
    const diffusionList = deferred<string[]>()
    invoke.mockImplementation(async (ch: string, kind?: string) => {
      if (ch !== 'extract:models') return []
      return kind === 'diffusion' ? diffusionList.promise : ['ckpt/one.safetensors']
    })
    useCombine.setState({ recipe: recipe() })
    void useCombine.getState().loadModels()
    useCombine.getState().setRecipe({ kind: 'checkpoint' })
    await tick()
    expect(useCombine.getState().recipe).toMatchObject({
      kind: 'checkpoint',
      a: '',
      tunes: [
        { name: '', weight: 1 },
        { name: '', weight: 0.5 }
      ]
    })
    expect(useCombine.getState().models).toEqual(['ckpt/one.safetensors'])
    diffusionList.resolve(['flux/old.safetensors'])
    await tick()
    expect(useCombine.getState().models).toEqual(['ckpt/one.safetensors'])
  })

  it('shows a model list that could not be read', async () => {
    const { useCombine } = await freshStore()
    invoke.mockRejectedValue(new Error('no models folder'))
    await useCombine.getState().loadModels()
    expect(useCombine.getState().modelsError).toBe('no models folder')
    expect(useCombine.getState().models).toEqual([])
    expect(useCombine.getState().modelsLoading).toBe(false)
  })

  it('the suggested name follows the base model and the method until the user types; an emptied name follows again', async () => {
    const { useCombine } = await freshStore()
    invoke.mockResolvedValue([])
    useCombine.getState().setRecipe({ a: 'flux/base.safetensors' })
    expect(useCombine.getState().recipe.outputName).toBe('base_ties')
    useCombine.getState().setRecipe({ method: 'dare' })
    expect(useCombine.getState().recipe.outputName).toBe('base_dare')
    useCombine.getState().setRecipe({ outputName: 'mine' })
    useCombine.getState().setRecipe({ a: 'other.safetensors' })
    useCombine.getState().setRecipe({ method: 'ties' })
    expect(useCombine.getState().recipe.outputName).toBe('mine')
    useCombine.getState().setRecipe({ outputName: '' })
    useCombine.getState().setRecipe({ a: 'c.safetensors' })
    expect(useCombine.getState().recipe.outputName).toBe('c_ties')
  })

  it('starts with the trimmed name and its own copy of the tunes, and lists the job', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string, arg?: CombineRecipe) => (ch === 'combine:start' ? job('j1', 'running', 5, { recipe: arg! }) : []))
    useCombine.setState({ recipe: recipe({ outputName: '  my model ', method: 'dare', seed: 5 }) })
    await useCombine.getState().start()
    expect(invoke).toHaveBeenCalledWith('combine:start', recipe({ outputName: 'my model', method: 'dare', seed: 5 }))
    const sent = invoke.mock.calls.find((c) => c[0] === 'combine:start')![1] as CombineRecipe
    expect(sent.tunes).not.toBe(useCombine.getState().recipe.tunes)
    expect(useCombine.getState().jobs.map((j) => j.id)).toEqual(['j1'])
    expect(useCombine.getState().starting).toBe(false)
  })

  it('a refused start leaves no job and the button usable again', async () => {
    const { useCombine } = await freshStore()
    invoke.mockRejectedValue(new Error("Error invoking remote method 'combine:start': Error: An extract is running."))
    useCombine.setState({ recipe: recipe() })
    await useCombine.getState().start()
    expect(useCombine.getState().jobs).toEqual([])
    expect(useCombine.getState().starting).toBe(false)
  })

  it('follows job events, keeps a finished job, and refreshes the model list when the file is saved', async () => {
    const { useCombine } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:jobs' ? [job('old', 'done', 1)] : []))
    useCombine.getState().init()
    await tick()
    expect(useCombine.getState().jobs.map((j) => j.id)).toEqual(['old'])
    const emit = handlers.get('combine:job')!
    emit(job('j1', 'running', 2, { progress: { done: 1, total: 4 } }))
    expect(useCombine.getState().jobs[0].progress).toEqual({ done: 1, total: 4 })
    expect(invoke).not.toHaveBeenCalledWith('extract:models', expect.anything())
    emit(job('j1', 'checking', 2, { progress: { done: 1, total: 2 } }))
    expect(useCombine.getState().jobs[0].status).toBe('checking')
    emit(job('j1', 'done', 2, { output: {} as never }))
    expect(invoke).toHaveBeenCalledWith('extract:models', 'diffusion')
    emit(job('j1', 'running', 2))
    expect(useCombine.getState().jobs[0].status).toBe('done')
  })

  it('cancel keeps the answer of the main process and says whether it was taken', async () => {
    const { useCombine } = await freshStore()
    useCombine.setState({ jobs: [job('j1', 'running', 1)] })
    invoke.mockResolvedValueOnce(job('j1', 'cancelled', 1))
    expect(await useCombine.getState().cancel('j1')).toBe(true)
    expect(useCombine.getState().jobs[0].status).toBe('cancelled')
    invoke.mockRejectedValueOnce(new Error('too late'))
    expect(await useCombine.getState().cancel('j1')).toBe(false)
  })

  it('Add to queue sends the form, name trimmed, as a job of kind combine', async () => {
    const { useCombine, useQueue } = await freshStore()
    invoke.mockResolvedValue(emptyQueueState())
    useCombine.setState({ recipe: recipe({ outputName: ' q ' }) })
    expect(await useCombine.getState().addToQueue()).toBe(true)
    expect(invoke).toHaveBeenCalledWith('queue:add', { kind: 'combine', recipe: recipe({ outputName: 'q' }) })
    expect(useQueue.getState().state).not.toBeNull()
  })
})

describe('History and combine entries', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })
  const tuned = recipe({ kind: 'checkpoint', method: 'dare', seed: 123, drop: 0.3, textEncoder: 'a', outputName: 'my_model' })
  const entry = (r: CombineRecipe, status: CombineJob['status'] = 'done'): HistoryEntry => ({ kind: 'combine', job: job('h1', status, 1, { recipe: r }) })

  it('Reopen fills the form, keeps the name and opens the Merge page on the Combine half', async () => {
    const { useCombine, useExtract, useApp, useHistory } = await freshStore()
    invoke.mockResolvedValue([])
    useApp.setState({ page: 'history' })
    expect(await useHistory.getState().reopen(entry(tuned))).toBe(true)
    expect(useCombine.getState().recipe).toEqual(tuned)
    expect(useCombine.getState().nameTouched).toBe(true)
    expect(useExtract.getState().mode).toBe('combine')
    expect(useApp.getState().page).toBe('merge')
    expect(invoke).toHaveBeenCalledWith('extract:models', 'checkpoint')
  })

  it('Reopen of a damaged recipe fills the form with what can be read and does not throw', async () => {
    const { useCombine, useHistory } = await freshStore()
    invoke.mockResolvedValue([])
    const damaged = { kind: 'combine', job: { id: 'z', recipe: { a: 'base.safetensors', tunes: 'none' }, status: 'done' } } as unknown as HistoryEntry
    expect(await useHistory.getState().reopen(damaged)).toBe(true)
    expect(useCombine.getState().recipe.a).toBe('base.safetensors')
    expect(useCombine.getState().recipe.tunes).toHaveLength(2)
    const empty = { kind: 'combine', job: { id: 'y' } } as unknown as HistoryEntry
    await expect(useHistory.getState().reopen(empty)).resolves.toBe(true)
  })

  it('Reopen of a normal merge leaves the Combine half', async () => {
    const { useCombine, useExtract, useHistory } = await freshStore()
    invoke.mockResolvedValue([])
    useCombine.getState().replaceRecipe(tuned)
    expect(useExtract.getState().mode).toBe('combine')
    const merge = { kind: 'merge', job: { id: 'm1', recipe: { a: 'a', b: 'b', loras: [], mode: 'weighted', ratio: 0.5, outputName: 'm', kind: 'diffusion' }, status: 'done' } } as unknown as HistoryEntry
    expect(await useHistory.getState().reopen(merge)).toBe(true)
    expect(useExtract.getState().mode).toBe('merge')
  })

  it('Re-run starts when the check is clean, without a ComfyUI connection', async () => {
    const { useCombine, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'combine:inspect') return check()
      if (ch === 'combine:start') return job('new', 'running', 9)
      return []
    })
    const run = useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    await run
    expect(invoke).toHaveBeenCalledWith('combine:start', tuned)
    expect(useCombine.getState().jobs.map((j) => j.id)).toEqual(['new'])
  })

  it('Re-run does not start when the check has a problem', async () => {
    const { useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check({ problems: ['Not enough free disk space.'] }) : []))
    const run = useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    await run
    expect(invoke).not.toHaveBeenCalledWith('combine:start', expect.anything())
  })

  it('Re-run does not start while a combine or an extract is running', async () => {
    const { useCombine, useExtract, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    useCombine.setState({ jobs: [job('busy', 'checking', 2)] })
    await useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalledWith('combine:start', expect.anything())
    expect(invoke).not.toHaveBeenCalledWith('combine:inspect', expect.anything())
    useCombine.setState({ jobs: [] })
    useExtract.setState({ jobs: [{ id: 'x', status: 'running' } as never] })
    const run = useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    await run
    expect(invoke).not.toHaveBeenCalledWith('combine:start', expect.anything())
  })

  it('Re-run stops when the form was changed while it waited', async () => {
    const { useCombine, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'combine:inspect' ? check() : []))
    const run = useHistory.getState().rerun(entry(tuned))
    await tick()
    useCombine.getState().setRecipe({ drop: 0.8 })
    await tick(DEBOUNCE)
    await run
    expect(invoke).not.toHaveBeenCalledWith('combine:start', expect.anything())
  })

  it('Remove asks the main process to forget the entry and drops the row', async () => {
    const { useHistory } = await freshStore()
    invoke.mockResolvedValue(undefined)
    const e = entry(tuned)
    useHistory.setState({ entries: [e], loaded: true })
    await useHistory.getState().remove(e)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'combine', 'h1')
    expect(useHistory.getState().entries).toEqual([])
  })
})

describe('Queue entries of kind combine', () => {
  const q = (r: CombineRecipe): QueueEntry => ({ id: 'q1', kind: 'combine', recipe: r, title: 'Combine', addedAt: 1, target: null, wsl: null, stamp: null, status: 'waiting', jobId: null, error: null, note: null, startedAt: null, finishedAt: null }) as QueueEntry
  it('has a label and a summary in the words of History', () => {
    expect(QUEUE_KIND_LABEL.combine).toBe('Combine')
    expect(queueEntrySummary(q(recipe({ method: 'dare', seed: 4 })))).toBe('DARE of one × 1, two × 0.5 on base, drop 50%, seed 4')
  })
  it('does not throw on a damaged recipe', () => {
    expect(() => queueEntrySummary(q(null as never))).not.toThrow()
    expect(() => queueEntrySummary(q({ tunes: 7 } as never))).not.toThrow()
  })
})
