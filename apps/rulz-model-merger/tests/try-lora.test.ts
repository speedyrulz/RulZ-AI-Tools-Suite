// "Try this LoRA": the pure helpers, and the setup with its Undo. The stores are loaded by path at run time (this file is
// typechecked without DOM types) with a mocked window.rulz.
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { recipeForCell, type GridRequest } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { buildBlockState, buildGridRequest, gridBlockReason, resolveAxisOption } from '../src/renderer/src/lib/grid'
import {
  LORA_SWEEP_FORM,
  findListed,
  loraSweepRecipe,
  notListedText,
  replaceSentence,
  tryLoraPrefill,
  tryLoraSource,
  type TryLoraEntry
} from '../src/renderer/src/lib/tryLora'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn(() => 1), dismiss: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const template = { path: 'C:\\w\\flow.json', name: 'flow.json', error: null, warnings: [], modelLoader: { id: '1', classType: 'UNETLoader' }, promptInput: null, seedInputs: [], imageOutputs: ['9'], defaultPrompt: null }

const loraJob = (over: Record<string, unknown> = {}): TryLoraEntry =>
  ({ kind: 'loraMerge', job: { id: 'l1', status: 'done', output: { loraName: 'merged/mix.safetensors', verify: { ok: true, message: 'Fine.' } }, ...over } }) as never
const extractJob = (over: Record<string, unknown> = {}): TryLoraEntry =>
  ({
    kind: 'extract',
    job: { id: 'e1', status: 'done', recipe: { kind: 'checkpoint', a: 'sub/base.safetensors' }, output: { loraName: 'extracted/x.safetensors', verify: { ok: true, message: '' } }, ...over }
  }) as never

describe('which jobs get the button', () => {
  it('shows nothing until the job is done', () => {
    for (const status of ['running', 'saving', 'error', 'cancelled']) expect(tryLoraSource(loraJob({ status }))).toBeNull()
    expect(tryLoraSource(extractJob({ status: 'error', output: null }))).toBeNull()
  })
  it('gives no name, and does not throw, for a saved entry with no file', () => {
    for (const output of [null, undefined, {}, { loraName: 7 }, { loraName: '' }, 'x']) {
      expect(tryLoraSource(loraJob({ output }))).toEqual({ loraName: null, warning: null })
    }
  })
  it("passes on the saved file's failed check", () => {
    const out = { loraName: 'a.safetensors', verify: { ok: false, message: 'a layer is missing' } }
    expect(tryLoraSource(loraJob({ output: out }))?.warning).toEqual({ tone: 'warn', text: 'The check after saving found a problem: a layer is missing' })
    expect(tryLoraSource(extractJob({ output: out }))?.warning?.tone).toBe('danger')
    expect(tryLoraSource(extractJob({ output: out }))?.warning?.text).toContain('a layer is missing')
  })
})

describe('prefill and names', () => {
  it("takes an extract's own base model, and the Merge page's model A for a merged LoRA", () => {
    const merge = { kind: 'diffusion' as const, a: 'on-the-page.safetensors' }
    expect(tryLoraPrefill(extractJob(), merge)).toEqual({ kind: 'checkpoint', base: 'sub/base.safetensors' })
    expect(tryLoraPrefill(loraJob(), merge)).toEqual({ kind: 'diffusion', base: 'on-the-page.safetensors' })
    expect(tryLoraPrefill(extractJob({ recipe: null }), merge)).toEqual({ kind: 'diffusion', base: '' })
  })
  it("matches with either slash and returns the server's spelling", () => {
    const list = ['merged\\mix.safetensors', 'other.safetensors']
    expect(findListed('merged/mix.safetensors', list)).toBe('merged\\mix.safetensors')
    expect(findListed('merged\\mix.safetensors', ['merged/mix.safetensors'])).toBe('merged/mix.safetensors')
    expect(findListed('mix.safetensors', list)).toBeNull()
    expect(findListed('', [''])).toBeNull()
  })
  it('names the files, not their folders, in the sentence', () => {
    expect(replaceSentence('a\\base.safetensors', 'merged/mix.safetensors')).toBe('This replaces the merge on the Merge page with base.safetensors + mix.safetensors (Bake LoRAs).')
    expect(replaceSentence('', 'mix.safetensors')).toContain('the base model + mix.safetensors')
  })
})

describe('the sweep', () => {
  it('varies the one LoRA from 0 to 1 and can start', () => {
    const recipe = loraSweepRecipe('diffusion', 'base.safetensors', 'merged/mix.safetensors')
    expect(recipe).toMatchObject({ kind: 'diffusion', mode: 'bake', a: 'base.safetensors', outputName: 'base_mix', loras: [{ name: 'merged/mix.safetensors', strength: 1, clipStrength: 1 }] })
    const form = { ...LORA_SWEEP_FORM, template, models: [], blockKeys: [], valuesTextY: '', blockKeysY: [], rowKind: 'prompts' as const, prompts: ['p'], seed: 1, seeds: [], grids: [], starting: false }
    expect(gridBlockReason(buildBlockState(true, form, recipe, null))).toBeNull()
    const axis = resolveAxisOption(recipe, form.axisKey)!
    const req = buildGridRequest({ recipe, axis, valuesText: form.valuesText, rowKind: 'prompts', prompts: ['p'], seeds: [], seed: 1, templatePath: template.path })
    expect(req.axis).toEqual({ kind: 'loraStrength', loraIndex: 0, values: [0, 0.25, 0.5, 0.75, 1] })
    expect(req.axisY).toBeUndefined()
  })
  // What the dialog says about checkpoints.
  it('keeps the text encoder strength in the 0 column', () => {
    const recipe = loraSweepRecipe('checkpoint', 'base.safetensors', 'mix.safetensors')
    const req = { recipe, axis: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } } as GridRequest
    expect(recipeForCell(req, { col: 0, row: 0 }).loras[0]).toMatchObject({ strength: 0, clipStrength: 1 })
  })
})

// ---- the setup and its Undo ----

async function stores(loras: string[] = ['merged\\mix.safetensors']) {
  vi.resetModules()
  toast.info.mockClear()
  toast.success.mockClear()
  const caps = { checkpoints: [], diffusionModels: ['sub\\base.safetensors'], loras, nodes: {}, blockMergeNodes: [] }
  // What the server lists when it is asked again.
  const fresh = { current: caps as unknown }
  const invoke = vi.fn(async (channel: string) => {
    if (channel === 'comfy:capabilities') return fresh.current
    return new Promise(() => undefined)
  })
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: { invoke, on: () => () => undefined },
    setTimeout: () => 0,
    clearTimeout: () => undefined
  }
  const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
  const { useApp } = await load('stores/app.ts')
  const { useMerge } = await load('stores/merge.ts')
  const { useGrid } = await load('stores/grid.ts')
  const { useExtract } = await load('stores/extract.ts')
  const tryLora = await load('stores/tryLora.ts')
  useApp.setState({ status: { reachable: true, own: true, sharedQueueAccepted: false, url: 'u' }, capabilities: caps, page: 'loras' })
  useMerge.setState({ recipe: { ...DEFAULT_RECIPE, a: 'old-a.safetensors', b: 'old-b.safetensors', outputName: 'my name' }, nameTouched: true })
  useGrid.setState({ axisKey: 'ratio', from: 0.1, to: 0.9, steps: 3, valuesText: '0.1, 0.9', axisYKey: 'multiplier', prompts: ['keep me'], seed: 42, template })
  useExtract.setState({ mode: 'extract' })
  const undo = (): void => {
    const calls = toast.success.mock.calls as unknown as Array<[string, { action: { onClick: () => void } }]>
    calls[calls.length - 1][1].action.onClick()
  }
  const setUp = (wanted?: () => boolean): Promise<string | null> =>
    tryLora.setUpLoraSweep({ lora: 'merged/mix.safetensors', kind: 'diffusion', base: 'sub/base.safetensors' }, wanted)
  return { useApp, useMerge, useGrid, useExtract, invoke, fresh, caps, setUp, undo, tryLora }
}

const listReads = (invoke: { mock: { calls: unknown[][] } }): number => invoke.mock.calls.filter((c) => c[0] === 'comfy:capabilities').length

describe('set up sweep', () => {
  it("fills both pages with the server's spelling, keeps prompts, seed and workflow, and starts nothing", async () => {
    const s = await stores()
    expect(await s.setUp()).toBeNull()
    expect(s.useMerge.getState().recipe).toMatchObject({ mode: 'bake', a: 'sub\\base.safetensors', b: '', loras: [{ name: 'merged\\mix.safetensors', strength: 1, clipStrength: 1 }] })
    expect(s.useMerge.getState().nameTouched).toBe(false)
    expect(s.useGrid.getState()).toMatchObject({ ...LORA_SWEEP_FORM, prompts: ['keep me'], seed: 42, template })
    expect(s.useApp.getState().page).toBe('sweep')
    expect(listReads(s.invoke)).toBe(0)
    expect(s.invoke.mock.calls.some((c) => c[0] === 'grid:start')).toBe(false)
  })

  it('reads the lists once more for a file it does not find', async () => {
    const s = await stores([])
    s.fresh.current = { ...s.caps, loras: ['merged\\mix.safetensors'] }
    expect(await s.setUp()).toBeNull()
    expect(listReads(s.invoke)).toBe(1)
  })

  it('says so and changes nothing when the file or the base is still not listed', async () => {
    const s = await stores([])
    const before = s.useMerge.getState().recipe
    expect(await s.setUp()).toBe(notListedText('file', 'merged/mix.safetensors'))
    expect(listReads(s.invoke)).toBe(1)
    s.fresh.current = { ...s.caps, loras: ['merged\\mix.safetensors'], diffusionModels: [] }
    expect(await s.setUp()).toBe(notListedText('base model', 'sub/base.safetensors'))
    expect(s.useMerge.getState().recipe).toBe(before)
    expect(s.useGrid.getState().axisKey).toBe('ratio')
    expect(s.useApp.getState().page).toBe('loras')
  })

  it('does nothing when not connected, or when the dialog is closed while the lists are read', async () => {
    const s = await stores([])
    s.fresh.current = { ...s.caps, loras: ['merged\\mix.safetensors'] }
    const before = s.useMerge.getState().recipe
    expect(await s.setUp(() => false)).toBeNull()
    expect(s.useMerge.getState().recipe).toBe(before)
    expect(s.useApp.getState().page).toBe('loras')
    s.useApp.setState({ status: null })
    expect(await s.setUp()).toMatch(/Connect to ComfyUI/)
    expect(s.useMerge.getState().recipe).toBe(before)
  })
})

describe('undo', () => {
  it('restores the recipe, the typed name, the half of the Merge page and the Sweep fields', async () => {
    const s = await stores()
    const before = s.useMerge.getState().recipe
    await s.setUp()
    // Prompts and seed are not part of the setup: a change to them stays.
    s.useGrid.setState({ prompts: ['typed after'] })
    s.undo()
    expect(s.useMerge.getState().recipe).toBe(before)
    expect(s.useMerge.getState().nameTouched).toBe(true)
    expect(s.useExtract.getState().mode).toBe('extract')
    expect(s.useGrid.getState()).toMatchObject({ axisKey: 'ratio', from: 0.1, to: 0.9, steps: 3, valuesText: '0.1, 0.9', axisYKey: 'multiplier', prompts: ['typed after'] })
  })

  it('LoRA files find their slot again after Undo, and need none of the old merge after the setup', async () => {
    const s = await stores()
    const loras = ['cat', 'style'].map((n) => ({ name: `${n}.safetensors`, strength: 1, clipStrength: 1 }))
    s.useMerge.getState().setRecipe({ loras })
    s.useGrid.getState().setAxisKey('loraFile:1')
    s.useGrid.getState().setAxisKey('ratio')
    await s.setUp()
    expect(s.useGrid.getState().loraFileKey).toBe('loraFile')
    s.undo()
    s.useGrid.getState().setAxisKey('loraFile')
    expect(s.useGrid.getState().axisKey).toBe('loraFile:1')
  })

  it('leaves a half of the Merge page opened since', async () => {
    const s = await stores()
    await s.setUp()
    s.useExtract.setState({ mode: 'compare' })
    s.undo()
    expect(s.useExtract.getState().mode).toBe('compare')
  })

  it('does not overwrite a later change, and says why', async () => {
    for (const edit of ['recipe', 'sweep'] as const) {
      const s = await stores()
      await s.setUp()
      if (edit === 'recipe') s.useMerge.getState().setRecipe({ outputName: 'typed after' })
      else s.useGrid.getState().setValuesText('0, 1')
      const recipe = s.useMerge.getState().recipe
      const values = s.useGrid.getState().valuesText
      s.undo()
      expect(toast.info).toHaveBeenCalledWith(s.tryLora.UNDO_GONE_TEXT)
      expect(s.useMerge.getState().recipe).toBe(recipe)
      expect(s.useGrid.getState().valuesText).toBe(values)
    }
  })
})
