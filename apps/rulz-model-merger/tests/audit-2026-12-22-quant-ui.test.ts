// Fixes of the review of the 2026-12-22 audit on the Measure and Verify pages. The stores and components need DOM types, so
// they are loaded by path at run time (this file is typechecked by tsconfig.node.json) with a mocked window.rulz.
import { resolve } from 'node:path'
import { readFileSync } from 'node:fs'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.setConfig({ testTimeout: 30000 })
vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))

/** useState slots of the component called by press tests; null: React's own useState. */
const hooks = vi.hoisted(() => ({ slots: null as unknown[] | null, at: 0 }))
vi.mock('react', async (original) => {
  const react = await original<typeof import('react')>()
  const useState = (init: unknown): unknown => {
    const slots = hooks.slots
    if (!slots) return react.useState(init)
    const i = hooks.at++
    if (!(i in slots)) slots[i] = init
    return [slots[i], (v: unknown) => (slots[i] = v)]
  }
  return { ...react, useState }
})

const RENDERER = resolve(__dirname, '../src/renderer/src')
const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
const invoke = vi.fn()

beforeEach(() => {
  vi.resetModules()
  invoke.mockReset()
  hooks.slots = null
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: { invoke, on: () => () => undefined },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
})

describe('r-gaps-app-2: Cancel after a stop that was not delivered', () => {
  it('can be pressed again once the job reports the failure', async () => {
    const { CancelButton } = await load('components/ui.tsx')
    const onCancel = vi.fn(async () => true)
    hooks.slots = []
    const render = (failures?: number): { disabled: boolean; onClick: () => void } => {
      hooks.at = 0
      return CancelButton({ onCancel, failures }).props
    }
    expect(render().disabled).toBe(false)
    render().onClick()
    await Promise.resolve()
    expect(render().disabled).toBe(true)
    expect(render(1).disabled).toBe(false)
    render(1).onClick()
    await Promise.resolve()
    expect(render(1).disabled).toBe(true)
    expect(render(2).disabled).toBe(false)
    onCancel.mockResolvedValueOnce(false)
    render(2).onClick()
    await new Promise((r) => setTimeout(r, 0))
    expect(render(2).disabled).toBe(false)
  })

  it('the running measurement hands the count of its rental to the button', () => {
    expect(readFileSync(resolve(RENDERER, 'components/quant/MeasureCards.tsx'), 'utf8')).toMatch(/<CancelButton [^\n]*failures=\{job\.rental\?\.stopFailed\}/)
  })
})

describe('r-gaps-app-4: a corrected workflow saved under the same name', () => {
  const info = { path: 'C:\\w.json', name: 'w.json', error: null, warnings: [], modelLoader: { id: '1', classType: 'UNETLoader' }, promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' }, seedInputs: [], imageOutputs: ['3'], defaultPrompt: 'p' }
  const block = { level: 'block', code: 'file-missing', message: 'vae/old.safetensors is not there' }

  it.each([
    ['quant:checkMeasure', 'stores/quantMeasure.ts', 'useMeasure'],
    ['quant:checkVerify', 'stores/quantVerify.ts', 'useVerify']
  ])('%s runs again when the file is chosen again', async (channel, file, name) => {
    let issues: unknown[] = [block]
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:loadWorkflow') return info
      if (ch === channel) return { issues, extraFiles: [], workflowWarnings: [], runs: 1, images: 1, source: null, targetLabel: null }
      return undefined
    })
    const store = (await load(file))[name]
    ;(await load('stores/quant.ts')).useQuant.setState({ source: 'x.safetensors' })
    if (name === 'useVerify') store.setState({ target: 'quantized/x.safetensors' })
    store.setState({ form: { ...store.getState().form, device: { kind: 'cpu' }, prompts: ['p'] } })
    const checked = (n: number) => vi.waitFor(() => {
      expect(invoke.mock.calls.filter((c) => c[0] === channel)).toHaveLength(n)
      expect(store.getState().checking).toBe(false)
    }, 5000)
    await store.getState().chooseWorkflow()
    await checked(1)
    expect(store.getState().check.issues).toEqual([block])
    if (name === 'useMeasure') store.setState({ offer: { dph: 1 }, offerKey: 'k', confirmedCapUsd: 3, confirmedFor: 'k' })
    issues = []
    await store.getState().chooseWorkflow()
    expect(store.getState().check).toBeNull()
    await checked(2)
    expect(store.getState().check.issues).toEqual([])
    if (name === 'useMeasure') expect(store.getState()).toMatchObject({ offer: null, offerKey: null, confirmedCapUsd: null, confirmedFor: null })
  })
})
