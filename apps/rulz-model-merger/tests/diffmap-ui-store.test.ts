// Store tests of Compare models with a mocked window.rulz. Like extract-ui-store.test.ts this file needs DOM types, so it is
// typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { DiffCheck, DiffInspection, DiffJob, DiffLayer, DiffResult } from '../src/shared/diffmap'
import type { BlockNodeOption, MergeCheck, ModelFileInfo } from '../src/shared/merge'
import type { ConnectionStatus, ServerCapabilities } from '../src/shared/types'

vi.setConfig({ testTimeout: 30000 })

const layer = (n: string, d2: number, a2 = 100): DiffLayer => ({ n, s: [4, 4], d2, a2, b2: a2, ab: a2 - d2 / 2, f2: 0 })
const result = (): DiffResult => {
  const layers = [layer('blocks.0.w', 4), layer('blocks.1.w', 1), layer('blocks.2.w', 0), layer('final.w', 9)]
  return { summary: { layers: 4, unchanged: 1, unmatched: 0, unmatchedSample: [], quantized: false, tables: 0, bothInt8: false }, layers }
}
const dcheck = (over: Partial<DiffCheck> = {}): DiffCheck => ({ a: null, b: null, problems: [], warnings: [], layers: 4, ramNeededBytes: 1, ramFreeBytes: 2, ...over })
const inspection = (over: Partial<DiffInspection> = {}): DiffInspection => ({ check: dcheck(), key: 'k1', stored: null, storedProblem: null, ...over })
const stored = (): NonNullable<DiffInspection['stored']> => ({ createdAt: 77, appVersion: '1', recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' }, result: result() })
const job = (status: DiffJob['status'], over: Partial<DiffJob> = {}): DiffJob => ({
  id: 'j1',
  recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' },
  status,
  createdAt: 1,
  finishedAt: status === 'running' ? null : 2,
  progress: null,
  error: null,
  result: null,
  note: null,
  key: 'k1',
  ...over
})

const info = (): ModelFileInfo => ({ name: 'x', readable: true, error: null, sizeBytes: 1, tensorCount: 1, dtypes: {}, quantized: false, quantLabel: null, keyPrefix: '' })
const node = (name: string, inputs: string[]): BlockNodeOption => ({ node: name, inputs, match: 1, activeInputs: inputs })
const mcheck = (over: Partial<MergeCheck> = {}): MergeCheck => ({
  a: info(),
  b: info(),
  c: null,
  compatible: true,
  problems: [],
  warnings: [],
  blockNodes: [node('ModelMergeTest', ['blocks.0.', 'blocks.1.', 'blocks.2.'])],
  suggestedBlockNode: 'ModelMergeTest',
  loras: [],
  ramNeededBytes: null,
  ramFreeBytes: null,
  ...over
})
const status = (over: Partial<ConnectionStatus> = {}): ConnectionStatus => ({ url: 'http://x', reachable: true, own: true, version: '1', devices: [], sharedQueueAccepted: false, error: null, ...over })
const caps = (over: Partial<ServerCapabilities> = {}): ServerCapabilities => ({
  checkpoints: [],
  diffusionModels: ['a.safetensors', 'b.safetensors'],
  loras: [],
  textEncoders: [],
  vaes: [],
  nodes: {},
  blockMergeNodes: [],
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
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: ReturnType<typeof setTimeout>) => globalThis.clearTimeout(id)
  }
  const { useDiff, waitForMergeCheck } = await import('../src/renderer/src/stores/diffmap')
  const { useMerge } = await import('../src/renderer/src/stores/merge')
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useGrid } = await import('../src/renderer/src/stores/grid')
  const { useExtract } = await import('../src/renderer/src/stores/extract')
  return { useDiff, waitForMergeCheck, useMerge, useApp, useGrid, useExtract }
}

const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms)
const DEBOUNCE = 400

function deferred<T>() {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('the compare store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('checks after a pause and shows the kept result of these files at once', async () => {
    const { useDiff } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'diff:inspect' ? inspection({ stored: stored() }) : []))
    useDiff.getState().setRecipe({ a: 'a.safetensors' })
    expect(useDiff.getState().checking).toBe(false) // B is missing
    useDiff.getState().setRecipe({ b: 'b.safetensors' })
    expect(useDiff.getState().checking).toBe(true)
    expect(invoke).not.toHaveBeenCalledWith('diff:inspect', expect.anything())
    await tick(DEBOUNCE)
    expect(invoke).toHaveBeenCalledWith('diff:inspect', { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' })
    const s = useDiff.getState()
    expect(s.checking).toBe(false)
    expect(s.shown).toMatchObject({ kept: true, createdAt: 77 })
    expect(s.shown?.result.layers).toHaveLength(4)
  })

  it('a changed pair or kind clears the result; an answer to an older question is dropped', async () => {
    const { useDiff } = await freshStore()
    const first = deferred<DiffInspection>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'diff:inspect') return []
      return ++calls === 1 ? first.promise : inspection({ check: dcheck({ layers: 7 }) })
    })
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: '' } })
    useDiff.getState().setRecipe({ b: 'one.safetensors' })
    await tick(DEBOUNCE)
    useDiff.getState().setRecipe({ b: 'two.safetensors' })
    await tick(DEBOUNCE)
    expect(useDiff.getState().check?.layers).toBe(7)
    first.resolve(inspection({ stored: stored() }))
    await tick()
    expect(useDiff.getState().check?.layers).toBe(7)
    expect(useDiff.getState().shown).toBeNull()
    useDiff.setState({ shown: { result: result(), kept: true, createdAt: 1, key: 'k1' } })
    useDiff.getState().setRecipe({ kind: 'checkpoint' })
    expect(useDiff.getState()).toMatchObject({ shown: null, check: null, recipe: { kind: 'checkpoint', a: '', b: '' } })
  })

  it('a finished job shows its result when it is for the files on screen, and one for other files does not', async () => {
    const { useDiff } = await freshStore()
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    useDiff.getState().init()
    handlers.get('diff:job')?.(job('running'))
    expect(useDiff.getState().shown).toBeNull()
    handlers.get('diff:job')?.(job('done', { result: result(), note: 'could not be kept' }))
    expect(useDiff.getState().shown).toMatchObject({ kept: false })
    // an event that comes late does not undo the end
    handlers.get('diff:job')?.(job('running'))
    expect(useDiff.getState().job?.status).toBe('done')
    useDiff.setState({ shown: null, recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'other.safetensors' } })
    handlers.get('diff:job')?.(job('done', { result: result() }))
    expect(useDiff.getState().shown).toBeNull()
  })

  it('a result that could not be kept stays while the same files are checked again, and a kept one wins', async () => {
    const { useDiff } = await freshStore()
    invoke.mockImplementation(async () => inspection())
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' }, shown: { result: result(), kept: false, createdAt: 1, key: 'k1' } })
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(useDiff.getState().shown?.kept).toBe(false)
    invoke.mockImplementation(async () => inspection({ stored: stored() }))
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(useDiff.getState().shown?.kept).toBe(true)
  })

  it('an answer asked before a run finished does not clear the result that run put on screen; it asks again', async () => {
    const { useDiff } = await freshStore()
    const first = deferred<DiffInspection>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'diff:inspect') return []
      return ++calls === 1 ? first.promise : inspection({ stored: stored() })
    })
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    useDiff.getState().init()
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(calls).toBe(1)
    // the run ends and is kept; the old question had not seen it
    handlers.get('diff:job')?.(job('done', { result: result() }))
    expect(useDiff.getState().shown).not.toBeNull()
    first.resolve(inspection()) // "nothing stored", as it was when asked
    await tick()
    expect(useDiff.getState().shown).not.toBeNull()
    await tick(DEBOUNCE)
    expect(calls).toBe(2)
    expect(useDiff.getState().shown).toMatchObject({ kept: true, createdAt: 77 })
    expect(useDiff.getState().checking).toBe(false)
  })

  it('a result that could not be kept goes away when the files are no longer the compared ones', async () => {
    const { useDiff } = await freshStore()
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' }, shown: { result: result(), kept: false, createdAt: 1, key: 'k1' } })
    invoke.mockImplementation(async () => inspection({ key: 'k2' })) // the same names, another file
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(useDiff.getState().shown).toBeNull()
    useDiff.setState({ shown: { result: result(), kept: false, createdAt: 1, key: 'k2' } })
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(useDiff.getState().shown?.kept).toBe(false)
    // a key that is not known cannot show the same files
    invoke.mockImplementation(async () => inspection({ key: null }))
    useDiff.getState().runCheck()
    await tick(DEBOUNCE)
    expect(useDiff.getState().shown).toBeNull()
  })

  it('a run that ends at once is not shown as running when the answer of start comes after the event', async () => {
    const { useDiff } = await freshStore()
    const answer = deferred<DiffJob>()
    invoke.mockImplementation(async (ch: string) => (ch === 'diff:start' ? answer.promise : []))
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    useDiff.getState().init()
    const p = useDiff.getState().start()
    handlers.get('diff:job')?.(job('error', { error: 'It failed.' }))
    answer.resolve(job('running'))
    await p
    expect(useDiff.getState().job).toMatchObject({ status: 'error', error: 'It failed.' })
  })

  it('start refuses nothing itself, and shows the main process sentence as a toast', async () => {
    const { useDiff } = await freshStore()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'diff:start') return job('running')
      return []
    })
    useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    await useDiff.getState().start()
    expect(invoke).toHaveBeenCalledWith('diff:start', { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' })
    expect(useDiff.getState().job?.status).toBe('running')
    expect(useDiff.getState().starting).toBe(false)
  })
})

describe('the follow-up buttons', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  async function ready(opts: { caps?: ServerCapabilities | null; status?: ConnectionStatus | null } = {}) {
    const s = await freshStore()
    s.useApp.setState({ status: opts.status === undefined ? status() : opts.status, capabilities: opts.caps === undefined ? caps() : opts.caps })
    s.useDiff.setState({ recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' }, shown: { result: result(), kept: true, createdAt: 1, key: 'k1' } })
    s.useMerge.setState({ recipe: { ...s.useMerge.getState().recipe, mode: 'weighted', outputName: 'my merge', loras: [{ name: 'x.safetensors', strength: 0.5 } as never] } })
    s.useExtract.getState().setMode('compare')
    s.useApp.getState().setPage('merge')
    return s
  }
  const answer = (check: MergeCheck | Promise<MergeCheck>) =>
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'merge:inspect') return check
      return []
    })

  it('puts A, B and Per block into the Merge form, waits for that check, then fills the blocks', async () => {
    const s = await ready()
    // An older check of the form is still on its way when the button is pressed.
    const old = deferred<MergeCheck>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'merge:inspect') return []
      return ++calls === 1 ? old.promise : mcheck()
    })
    s.useMerge.getState().setRecipe({ a: 'z.safetensors', b: 'y.safetensors' })
    await tick(DEBOUNCE)
    expect(calls).toBe(1)
    const keptName = s.useMerge.getState().recipe.outputName
    const p = s.useDiff.getState().useAsRatios()
    await tick(DEBOUNCE)
    // the old answer comes now, with another node: it must not be used
    old.resolve(mcheck({ blockNodes: [node('Old', ['x.'])], suggestedBlockNode: 'Old' }))
    await p
    const m = s.useMerge.getState().recipe
    expect(m).toMatchObject({ kind: 'diffusion', mode: 'blocks', a: 'a.safetensors', b: 'b.safetensors', blockNode: 'ModelMergeTest', outputName: keptName })
    expect(m.loras).toHaveLength(1)
    // blocks.0 changes 20 %, blocks.1 10 %, blocks.2 not at all (the layer outside the node's inputs does not set the scale)
    expect(m.blocks).toEqual({ 'blocks.0.': 0, 'blocks.1.': 0.5, 'blocks.2.': 1 })
    expect(s.useApp.getState().page).toBe('merge')
    expect(s.useExtract.getState().mode).toBe('merge')
    const note = s.useDiff.getState().notice
    expect(note?.tone).toBe('ok')
    expect(note?.text).toMatch(/final\.w/)
    expect(note?.text).toMatch(/first input \(blocks\.0\./)
    expect(s.useDiff.getState().preparing).toBeNull()
  })

  it('a block node picked for another model A is not kept, one picked for this A is', async () => {
    const flux = { ...node('ModelMergeFlux1', ['double_blocks.0.']), match: 0 }
    const other = { ...node('ModelMergeOther', ['blocks.']), match: 0.95 }
    const both = mcheck({ blockNodes: [...mcheck().blockNodes, other, flux] })
    for (const [a, picked, expected] of [
      ['flux.safetensors', 'ModelMergeFlux1', 'ModelMergeTest'],
      ['a.safetensors', 'ModelMergeOther', 'ModelMergeOther']
    ] as const) {
      const s = await ready()
      answer(both)
      s.useMerge.setState({ recipe: { ...s.useMerge.getState().recipe, mode: 'blocks', a, b: 'b.safetensors', blockNode: picked } })
      const p = s.useDiff.getState().useAsRatios()
      await tick(DEBOUNCE)
      await p
      expect(s.useMerge.getState().recipe.blockNode).toBe(expected)
      expect(s.useDiff.getState().notice?.tone).toBe('ok')
    }
  })

  it('the slider sets how far the most changed block goes', async () => {
    const s = await ready()
    s.useDiff.getState().setStrength(0.5)
    answer(mcheck())
    const p = s.useDiff.getState().useAsRatios()
    await tick(DEBOUNCE)
    await p
    expect(s.useMerge.getState().recipe.blocks).toEqual({ 'blocks.0.': 0.5, 'blocks.1.': 0.75, 'blocks.2.': 1 })
  })

  it('does nothing more when the form was changed meanwhile, and says so', async () => {
    const s = await ready()
    answer(mcheck())
    const p = s.useDiff.getState().useAsRatios()
    s.useMerge.getState().setRecipe({ b: 'other.safetensors' })
    await tick(DEBOUNCE)
    await p
    expect(s.useMerge.getState().recipe.blocks).toEqual({})
    expect(s.useDiff.getState().notice).toMatchObject({ tone: 'warn', text: expect.stringContaining('changed meanwhile') })
    expect(s.useApp.getState().page).toBe('merge')
  })

  it('names the reason: not connected, no model list, a model the server does not list, no fitting node, a bad header', async () => {
    const reasons = async (setup: Parameters<typeof ready>[0], check?: MergeCheck): Promise<string> => {
      const s = await ready(setup)
      answer(check ?? mcheck())
      const p = s.useDiff.getState().useAsRatios()
      await tick(DEBOUNCE)
      await p
      expect(s.useMerge.getState().recipe.blocks).toEqual({})
      expect(s.useDiff.getState().notice?.tone).toBe('warn')
      return s.useDiff.getState().notice?.text ?? ''
    }
    expect(await reasons({ status: status({ reachable: false }) })).toMatch(/not connected/)
    expect(await reasons({ status: status({ own: false, sharedQueueAccepted: false }) })).toMatch(/not connected/)
    expect(await reasons({ caps: null })).toMatch(/not been read/)
    expect(await reasons({ caps: caps({ diffusionModels: ['a.safetensors'] }) })).toMatch(/does not list model B \(b\.safetensors\)/)
    expect(await reasons(undefined, mcheck({ blockNodes: [], suggestedBlockNode: null }))).toMatch(/no block merge node/)
    expect(await reasons(undefined, mcheck({ a: { ...info(), readable: false, error: 'bad' } }))).toMatch(/header of model A could not be read \(bad\)/)
  })

  it('the first reasons change nothing in the Merge form', async () => {
    const s = await ready({ status: status({ reachable: false }) })
    const before = s.useMerge.getState().recipe
    await s.useDiff.getState().useAsRatios()
    expect(s.useMerge.getState().recipe).toBe(before)
    expect(invoke).not.toHaveBeenCalledWith('merge:inspect', expect.anything())
  })

  it('a dropped check (ComfyUI went away) ends the wait with a reason', async () => {
    const s = await ready()
    const never = deferred<MergeCheck>()
    answer(never.promise)
    const p = s.useDiff.getState().useAsRatios()
    await tick(DEBOUNCE)
    s.useApp.setState({ status: status({ reachable: false }) })
    await p
    expect(s.useDiff.getState().notice?.text).toMatch(/disconnected/)
  })

  it('gives up when the check never comes', async () => {
    const s = await ready()
    answer(deferred<MergeCheck>().promise)
    const p = s.useDiff.getState().useAsRatios()
    await tick(61_000)
    await p
    expect(s.useDiff.getState().notice?.text).toMatch(/took too long/)
  })

  it('sweeps the ticked blocks as Block ratio, second setting off, share of A 1, and starts nothing', async () => {
    const s = await ready()
    s.useGrid.getState().setAxisKeyY('none')
    answer(mcheck())
    s.useDiff.getState().setTicked(['blocks.1.', 'blocks.2.'])
    const p = s.useDiff.getState().sweepBlocks()
    await tick(DEBOUNCE)
    await p
    expect(s.useMerge.getState().recipe).toMatchObject({ mode: 'blocks', ratio: 1, blocks: {}, blockNode: 'ModelMergeTest', a: 'a.safetensors', b: 'b.safetensors' })
    const g = s.useGrid.getState()
    expect(g.axisKey).toBe('blockRatio')
    expect(g.blockKeys).toEqual(['blocks.1.', 'blocks.2.'])
    expect(g.axisYKey).toBe('none')
    expect(s.useApp.getState().page).toBe('sweep')
    expect(invoke).not.toHaveBeenCalledWith('grid:start', expect.anything())
    expect(s.useDiff.getState().notice?.tone).toBe('ok')
  })

  it('sweeps the default ticks as they are on screen, and names a ticked block no node input covers', async () => {
    const s = await ready()
    answer(mcheck())
    // On screen (grouped by prefix) the default tick is final. (30 % of A, the most energy): no input covers it.
    const p = s.useDiff.getState().sweepBlocks()
    await tick(DEBOUNCE)
    await p
    expect(s.useGrid.getState().blockKeys).not.toContain('final.')
    const n = s.useDiff.getState().notice
    expect(n?.tone).toBe('warn')
    expect(n?.text).toMatch(/nothing to sweep/)
    expect(n?.text).toMatch(/no input of ModelMergeTest covers them: final\./)
    expect(s.useApp.getState().page).toBe('merge')
  })

  it('once the node is known the blocks are regrouped, and the default ticks are chosen among the blocks that can be swept', async () => {
    const s = await ready()
    answer(mcheck())
    let p = s.useDiff.getState().useAsRatios() // makes the form hold these models and the node
    await tick(DEBOUNCE)
    await p
    const { currentTicks } = await import('../src/renderer/src/lib/diffmap')
    const layers = s.useDiff.getState().shown!.result.layers
    const inputs = ['blocks.0.', 'blocks.1.', 'blocks.2.']
    // "Layers outside the block inputs" is never ticked by default
    expect([...currentTicks(layers, null, null, inputs)]).toEqual(['blocks.0.'])
    s.useApp.getState().setPage('merge')
    p = s.useDiff.getState().sweepBlocks()
    await tick(DEBOUNCE)
    await p
    expect(s.useGrid.getState().blockKeys).toEqual(['blocks.0.'])
    expect(s.useDiff.getState().notice?.tone).toBe('ok')
  })

  it('ticks made by prefix follow the regrouping: only the covered ones are swept, the others are named', async () => {
    const s = await ready()
    answer(mcheck())
    s.useDiff.getState().setTicked(['blocks.1.', 'final.'])
    const p = s.useDiff.getState().sweepBlocks()
    await tick(DEBOUNCE)
    await p
    expect(s.useGrid.getState().blockKeys).toEqual(['blocks.1.'])
    expect(s.useDiff.getState().notice?.text).toMatch(/Not swept, because no input of ModelMergeTest covers them: final\./)
    expect(s.useApp.getState().page).toBe('sweep')
  })

  it('nothing ticked: says so and leaves the Merge form alone', async () => {
    const s = await ready()
    answer(mcheck())
    s.useDiff.getState().setTicked([])
    const before = s.useMerge.getState().recipe
    await s.useDiff.getState().sweepBlocks()
    expect(s.useMerge.getState().recipe).toBe(before)
    expect(s.useDiff.getState().notice?.text).toMatch(/No block is ticked/)
  })

  it('any edit of the Merge form while the check runs ends the wait; the check\'s own node choice does not', async () => {
    const edits: Array<[string, (m: Awaited<ReturnType<typeof freshStore>>['useMerge']) => void]> = [
      ['output name', (m) => m.getState().setRecipe({ outputName: 'mine' })],
      ['ratio', (m) => m.getState().setRecipe({ ratio: 0.3 })],
      ['node picked by the user', (m) => m.getState().setRecipe({ blockNode: 'Other' })],
      ['a block value', (m) => m.getState().setBlock(['blocks.0.'], 0.2)],
      ['block reset', (m) => m.getState().resetBlocks()]
    ]
    for (const [, edit] of edits) {
      const s = await ready()
      const gate = deferred<MergeCheck>()
      answer(gate.promise)
      const p = s.useDiff.getState().useAsRatios()
      await tick(DEBOUNCE) // the check is on its way
      edit(s.useMerge)
      gate.resolve(mcheck())
      await tick()
      await p
      expect(s.useDiff.getState().notice).toMatchObject({ tone: 'warn', text: expect.stringContaining('changed meanwhile') })
      expect(s.useMerge.getState().recipe.blocks).toEqual({})
      expect(s.useApp.getState().page).toBe('merge')
    }
  })

  it('an edit that asked for a new check of its own does not let that check satisfy the wait', async () => {
    const s = await ready()
    const first = deferred<MergeCheck>()
    let calls = 0
    invoke.mockImplementation(async (ch: string) => {
      if (ch !== 'merge:inspect') return []
      return ++calls === 1 ? first.promise : mcheck()
    })
    const p = s.useDiff.getState().useAsRatios()
    await tick(DEBOUNCE)
    s.useMerge.getState().setRecipe({ c: 'c.safetensors' }) // asks for another check
    await tick(DEBOUNCE)
    await p
    expect(calls).toBe(2)
    expect(s.useDiff.getState().notice?.text).toMatch(/changed meanwhile/)
    expect(s.useMerge.getState().recipe.blocks).toEqual({})
    first.resolve(mcheck())
  })

  it('the revision of the Merge form is raised by edits and not by the check', async () => {
    const s = await ready()
    answer(mcheck())
    const m = s.useMerge
    const r0 = m.getState().revision
    m.getState().setRecipe({ a: 'a.safetensors', b: 'b.safetensors', mode: 'blocks' })
    const r1 = m.getState().revision
    expect(r1).toBeGreaterThan(r0)
    await tick(DEBOUNCE)
    expect(m.getState().recipe.blockNode).toBe('ModelMergeTest')
    expect(m.getState().revision).toBe(r1)
    m.getState().setBlock(['blocks.0.'], 1)
    m.getState().resetBlocks()
    m.getState().replaceRecipe({ ...m.getState().recipe })
    expect(m.getState().revision).toBe(r1 + 3)
  })

  it('a sweep with nothing to sweep says so', async () => {
    const s = await ready()
    answer(mcheck())
    s.useDiff.getState().setTicked(['final.w'.slice(0, 5) + '.'])
    const p = s.useDiff.getState().sweepBlocks()
    await tick(DEBOUNCE)
    await p
    expect(s.useDiff.getState().notice).toMatchObject({ tone: 'warn', text: expect.stringContaining('nothing to sweep') })
    expect(s.useApp.getState().page).toBe('merge')
  })

  it('the node inputs name the blocks once the Merge form holds these models', async () => {
    const s = await ready()
    answer(mcheck())
    const p = s.useDiff.getState().useAsRatios()
    await tick(DEBOUNCE)
    await p
    const { nodeInputsFor } = await import('../src/renderer/src/lib/diffmap')
    expect(nodeInputsFor({ recipe: s.useMerge.getState().recipe, check: s.useMerge.getState().check }, s.useDiff.getState().recipe)).toEqual(['blocks.0.', 'blocks.1.', 'blocks.2.'])
  })
})
