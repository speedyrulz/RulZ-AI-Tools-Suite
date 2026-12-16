// Store tests of Extract a LoRA with a mocked window.rulz. Like quant-store.test.ts this file needs DOM types, so it is
// typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_EXTRACT_RECIPE, type ExtractCheck, type ExtractJob, type ExtractRecipe } from '../src/shared/extract'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE, type MergeJob } from '../src/shared/merge'
import { extractKey } from '../src/renderer/src/lib/extract'

// Every test re-imports the renderer stores (vi.resetModules); the first import transforms them all.
vi.setConfig({ testTimeout: 30000 })

const check = (over: Partial<ExtractCheck> = {}): ExtractCheck => ({
  a: null,
  b: null,
  problems: [],
  warnings: [],
  layers: 100,
  estimatedBytes: 1024,
  diskFreeBytes: 1024 ** 3,
  ramNeededBytes: 1024 ** 2,
  ramFreeBytes: 1024 ** 3,
  ...over
})
const job = (id: string, status: ExtractJob['status'], createdAt = 1, over: Partial<ExtractJob> = {}): ExtractJob => ({
  id,
  recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' },
  status,
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 1,
  progress: null,
  error: null,
  output: null,
  ...over
})
const mergeJob = (movedTo: string | null): MergeJob => ({
  id: 'm1',
  recipe: { ...DEFAULT_RECIPE, kind: 'diffusion', a: 'flux/base.safetensors', b: 'tuned.safetensors' },
  status: 'done',
  serverUrl: 'x',
  own: true,
  promptId: null,
  createdAt: 1,
  finishedAt: 2,
  progress: null,
  error: null,
  output: { relPath: 'r.safetensors', wslPath: '/out/r.safetensors', sizeBytes: 1, sidecarPath: null, verify: null, movedTo }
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
  const { useExtract } = await import('../src/renderer/src/stores/extract')
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useHistory } = await import('../src/renderer/src/stores/history')
  const { useLoraMerge } = await import('../src/renderer/src/stores/loraMerge')
  return { useExtract, useApp, useHistory, useLoraMerge }
}

const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms)
const DEBOUNCE = 400

/** A promise the test settles by hand, to answer calls in a chosen order. */
function deferred<T>() {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('extract store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('remembers the mode for the session', async () => {
    const { useExtract } = await freshStore()
    expect(useExtract.getState().mode).toBe('merge')
    useExtract.getState().setMode('extract')
    useExtract.getState().setRecipe({ a: 'a.safetensors' })
    expect(useExtract.getState().mode).toBe('extract')
  })

  it('checks after a pause, names the answer after the files, and enables the start', async () => {
    const { useExtract } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:inspect' ? check() : []))
    useExtract.getState().setRecipe({ a: 'a.safetensors' })
    expect(useExtract.getState().checking).toBe(false) // B is still missing
    useExtract.getState().setRecipe({ b: 'tuned/b.safetensors' })
    expect(useExtract.getState().checking).toBe(true)
    expect(invoke).not.toHaveBeenCalledWith('extract:inspect', expect.anything())
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenCalledWith('extract:inspect', { kind: 'diffusion', a: 'a.safetensors', b: 'tuned/b.safetensors', rank: 32 })
    const s = useExtract.getState()
    expect(s.checking).toBe(false)
    expect(s.checkKey).toBe(extractKey(s.recipe))
    expect(s.recipe.outputName).toBe('b_lora_r32')
  })

  it('drops an answer that comes after a newer question', async () => {
    const { useExtract } = await freshStore()
    const first = deferred<ExtractCheck>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'extract:inspect') return []
      return ++calls === 1 ? first.promise : check({ layers: 7 })
    })
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors' } })
    useExtract.getState().setRecipe({ b: 'one.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(1)
    useExtract.getState().setRecipe({ b: 'two.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(2)
    expect(useExtract.getState().check?.layers).toBe(7)
    // The old answer arrives late and must not replace the new one.
    first.resolve(check({ layers: 1, problems: ['old problem'] }))
    await tick()
    expect(useExtract.getState().check?.layers).toBe(7)
    expect(useExtract.getState().checkKey).toBe(extractKey({ ...useExtract.getState().recipe }))
  })

  it('drops an old failure too, and a change before the pause sends one request only', async () => {
    const { useExtract } = await freshStore()
    const first = deferred<ExtractCheck>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'extract:inspect') return []
      return ++calls === 1 ? first.promise : check()
    })
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors' } })
    useExtract.getState().setRecipe({ b: 'one.safetensors' })
    await tick(DEBOUNCE)
    useExtract.getState().setRecipe({ b: 'two.safetensors' })
    useExtract.getState().setRecipe({ b: 'three.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(2)
    first.resolve(Promise.reject(new Error('late failure')) as never)
    await tick()
    expect(useExtract.getState().checkError).toBeNull()
    expect(useExtract.getState().check).not.toBeNull()
  })

  it('shows a failed check as an error, without the old answer', async () => {
    const { useExtract } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'extract:inspect') throw new Error("Error invoking remote method 'extract:inspect': Error: WSL is not set up")
      return []
    })
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors' } })
    useExtract.getState().setRecipe({ b: 'b.safetensors' })
    await tick(DEBOUNCE)
    expect(useExtract.getState().checkError).toBe('WSL is not set up')
    expect(useExtract.getState().check).toBeNull()
    expect(useExtract.getState().checkKey).toBeNull()
  })

  it('a rank change keeps the answer on screen and asks again; a source change clears it', async () => {
    const { useExtract } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:inspect' ? check() : []))
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors' } })
    useExtract.getState().setRecipe({ b: 'b.safetensors' })
    await tick(DEBOUNCE)
    const before = useExtract.getState().check
    expect(before).not.toBeNull()
    useExtract.getState().setRecipe({ rank: 64 })
    expect(useExtract.getState().check).toBe(before)
    expect(useExtract.getState().checking).toBe(true)
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenLastCalledWith('extract:inspect', expect.objectContaining({ rank: 64 }))
    expect(useExtract.getState().checkKey).toBe(extractKey(useExtract.getState().recipe))
    useExtract.getState().setRecipe({ a: 'other.safetensors' })
    expect(useExtract.getState().check).toBeNull()
  })

  it('another kind empties A and B and reads the list of that kind, ignoring a late list of the old kind', async () => {
    const { useExtract } = await freshStore()
    const diffusionList = deferred<string[]>()
    invoke.mockImplementation(async (ch: string, kind?: string) => {
      if (ch !== 'extract:models') return []
      return kind === 'diffusion' ? diffusionList.promise : ['ckpt/one.safetensors']
    })
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    void useExtract.getState().loadModels()
    useExtract.getState().setRecipe({ kind: 'checkpoint' })
    await tick()
    expect(useExtract.getState().recipe).toMatchObject({ kind: 'checkpoint', a: '', b: '' })
    expect(useExtract.getState().models).toEqual(['ckpt/one.safetensors'])
    diffusionList.resolve(['flux/old.safetensors'])
    await tick()
    expect(useExtract.getState().models).toEqual(['ckpt/one.safetensors'])
  })

  it('shows a model list that could not be read', async () => {
    const { useExtract } = await freshStore()
    invoke.mockRejectedValue(new Error('no models folder'))
    await useExtract.getState().loadModels()
    expect(useExtract.getState().modelsError).toBe('no models folder')
    expect(useExtract.getState().models).toEqual([])
    expect(useExtract.getState().modelsLoading).toBe(false)
  })

  it('does not ask while A and B are the same file', async () => {
    const { useExtract } = await freshStore()
    invoke.mockResolvedValue([])
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'x.safetensors' } })
    useExtract.getState().setRecipe({ b: 'x.safetensors' })
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalledWith('extract:inspect', expect.anything())
    expect(useExtract.getState().checking).toBe(false)
  })

  it('the typed name is kept; an emptied name follows the files again', async () => {
    const { useExtract } = await freshStore()
    invoke.mockResolvedValue([])
    useExtract.getState().setRecipe({ outputName: 'mine' })
    useExtract.getState().setRecipe({ b: 'b.safetensors' })
    useExtract.getState().setRecipe({ rank: 16 })
    expect(useExtract.getState().recipe.outputName).toBe('mine')
    useExtract.getState().setRecipe({ outputName: '' })
    useExtract.getState().setRecipe({ b: 'c.safetensors' })
    expect(useExtract.getState().recipe.outputName).toBe('c_lora_r16')
  })

  it('starts with the trimmed name and lists the job', async () => {
    const { useExtract } = await freshStore()
    invoke.mockImplementation(async (ch: string, arg?: ExtractRecipe) => (ch === 'extract:start' ? job('j1', 'running', 5, { recipe: arg! }) : []))
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: '  my lora ' } })
    await useExtract.getState().start()
    expect(invoke).toHaveBeenCalledWith('extract:start', expect.objectContaining({ a: 'a.safetensors', b: 'b.safetensors', rank: 32, outputName: 'my lora' }))
    expect(useExtract.getState().jobs.map((j) => j.id)).toEqual(['j1'])
    expect(useExtract.getState().starting).toBe(false)
  })

  it('follows job events, keeps a finished job, and refreshes the LoRA lists when a file is saved', async () => {
    const { useExtract, useLoraMerge } = await freshStore()
    const loadList = vi.fn(async () => undefined)
    useLoraMerge.setState({ loadList })
    invoke.mockResolvedValue([])
    useExtract.getState().init()
    const emit = handlers.get('extract:job')!
    emit(job('j1', 'running', 1, { progress: { done: 1, total: 4 } }))
    expect(useExtract.getState().jobs[0].progress).toEqual({ done: 1, total: 4 })
    expect(loadList).not.toHaveBeenCalled()
    emit(job('j1', 'done', 1, { output: {} as never }))
    expect(loadList).toHaveBeenCalledTimes(1)
    emit(job('j1', 'running', 1))
    expect(useExtract.getState().jobs[0].status).toBe('done')
  })

  it('Extract from a merge: A is the merge A, B the file in the models folder, and the Extract half opens', async () => {
    const { useExtract, useApp } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:models' ? ['merged/out_00001_.safetensors'] : []))
    useApp.setState({ page: 'history' })
    useExtract.setState({ recipe: { ...DEFAULT_EXTRACT_RECIPE, kind: 'checkpoint', rank: 64 } })
    const ok = useExtract.getState().fillFromMerge(mergeJob('/mnt/c/ComfyUI/models/diffusion_models/merged/out_00001_.safetensors'))
    expect(ok).toBe(true)
    const s = useExtract.getState()
    expect(s.mode).toBe('extract')
    expect(s.recipe).toMatchObject({ kind: 'diffusion', a: 'flux/base.safetensors', b: 'merged/out_00001_.safetensors', rank: 64, outputName: 'out_00001__lora_r64' })
    expect(useApp.getState().page).toBe('merge')
    expect(s.checking).toBe(true)
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenCalledWith('extract:models', 'diffusion')
    expect(invoke).toHaveBeenCalledWith('extract:inspect', { kind: 'diffusion', a: 'flux/base.safetensors', b: 'merged/out_00001_.safetensors', rank: 64 })
  })

  it('Extract from a merge does nothing while the file is not in the models folder', async () => {
    const { useExtract, useApp } = await freshStore()
    invoke.mockResolvedValue([])
    useApp.setState({ page: 'history' })
    expect(useExtract.getState().fillFromMerge(mergeJob(null))).toBe(false)
    expect(useExtract.getState().recipe).toEqual(DEFAULT_EXTRACT_RECIPE)
    expect(useExtract.getState().mode).toBe('merge')
    expect(useApp.getState().page).toBe('history')
  })
})

describe('History and extract entries', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })
  const entry = (recipe: ExtractRecipe, status: ExtractJob['status'] = 'done'): HistoryEntry => ({ kind: 'extract', job: job('h1', status, 1, { recipe }) })
  const tuned: ExtractRecipe = { kind: 'checkpoint', a: 'base.safetensors', b: 'tuned.safetensors', rank: 128, outputName: 'my_lora' }

  it('Reopen fills the form, keeps the name and opens the Merge page on the Extract half', async () => {
    const { useExtract, useApp, useHistory } = await freshStore()
    invoke.mockResolvedValue([])
    useApp.setState({ page: 'history' })
    expect(await useHistory.getState().reopen(entry(tuned))).toBe(true)
    const s = useExtract.getState()
    expect(s.recipe).toEqual(tuned)
    expect(s.nameTouched).toBe(true)
    expect(s.mode).toBe('extract')
    expect(useApp.getState().page).toBe('merge')
    expect(invoke).toHaveBeenCalledWith('extract:models', 'checkpoint')
  })

  it('Reopen of a normal merge leaves the Extract half', async () => {
    const { useExtract, useHistory } = await freshStore()
    invoke.mockResolvedValue([])
    useExtract.getState().setMode('extract')
    const merged = mergeJob(null)
    expect(await useHistory.getState().reopen({ kind: 'merge', job: merged } as HistoryEntry)).toBe(true)
    expect(useExtract.getState().mode).toBe('merge')
  })

  it('Re-run starts when the check is clean, without a ComfyUI connection', async () => {
    const { useExtract, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'extract:inspect') return check()
      if (ch === 'extract:start') return job('new', 'running', 9)
      return []
    })
    const run = useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    await run
    expect(invoke).toHaveBeenCalledWith('extract:start', tuned)
    expect(useExtract.getState().jobs.map((j) => j.id)).toEqual(['new'])
  })

  it('Re-run does not start when the check has a problem', async () => {
    const { useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:inspect' ? check({ problems: ['Not enough free disk space.'] }) : []))
    const run = useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    await run
    expect(invoke).not.toHaveBeenCalledWith('extract:start', expect.anything())
  })

  it('Re-run does not start while another extract is running', async () => {
    const { useExtract, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:inspect' ? check() : []))
    useExtract.setState({ jobs: [job('busy', 'running', 2)] })
    await useHistory.getState().rerun(entry(tuned))
    await tick(DEBOUNCE)
    expect(invoke).not.toHaveBeenCalledWith('extract:start', expect.anything())
    expect(invoke).not.toHaveBeenCalledWith('extract:inspect', expect.anything())
  })

  it('Re-run stops when the form was changed while it waited', async () => {
    const { useExtract, useHistory } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'extract:inspect' ? check() : []))
    const run = useHistory.getState().rerun(entry(tuned))
    // The form is reopened and the page waits for its check; the user edits it meanwhile.
    await tick()
    useExtract.getState().setRecipe({ rank: 8 })
    await tick(DEBOUNCE)
    await run
    expect(invoke).not.toHaveBeenCalledWith('extract:start', expect.anything())
  })

  it('Remove asks the main process to forget the entry and drops the row', async () => {
    const { useHistory } = await freshStore()
    invoke.mockResolvedValue(undefined)
    const e = entry(tuned)
    useHistory.setState({ entries: [e], loaded: true })
    await useHistory.getState().remove(e)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'extract', 'h1')
    expect(useHistory.getState().entries).toEqual([])
  })
})
