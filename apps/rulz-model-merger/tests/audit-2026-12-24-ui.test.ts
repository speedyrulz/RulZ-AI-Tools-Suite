// Fixes of the audit of 2026-12-24 in the stores, with a mocked window.rulz. Needs DOM types, so it is typechecked by
// tsconfig.web.json and left out of tsconfig.node.json.
import * as Tooltip from '@radix-ui/react-tooltip'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GRID_UNKNOWN, type GridJob } from '../src/shared/grid'
import type { LoraMergeRecipe } from '../src/shared/loraMerge'
import type { ServerCapabilities } from '../src/shared/types'

vi.setConfig({ testTimeout: 30_000 })
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))

const invoke = vi.fn()
const fresh = (): void => {
  vi.resetModules()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke, on: () => () => undefined } }
}
const remote = (channel: string, text: string): Error => new Error(`Error invoking remote method '${channel}': Error: ${text}`)

afterEach(() => vi.useRealTimers())

describe('history that cannot be read', () => {
  it('says so, keeps what was read before, and recovers with the next read', async () => {
    fresh()
    const { useHistory } = await import('../src/renderer/src/stores/history')
    invoke.mockRejectedValueOnce(remote('history:list', 'locked'))
    await useHistory.getState().refresh()
    expect(useHistory.getState()).toMatchObject({ loaded: false, error: 'locked' })
    invoke.mockResolvedValueOnce([])
    await useHistory.getState().refresh()
    expect(useHistory.getState()).toMatchObject({ loaded: true, error: null })
  })
})

describe('a sweep whose folder was deleted outside the app', () => {
  const grid = (id: string): GridJob => ({ id, createdAt: 1, cells: [] }) as unknown as GridJob

  it('leaves the list when it is removed; another error keeps it', async () => {
    fresh()
    const { useGrid } = await import('../src/renderer/src/stores/grid')
    useGrid.setState({ grids: [grid('a'), grid('b')], selectedId: 'b' })
    invoke.mockRejectedValueOnce(remote('grid:delete', 'The file is in use.'))
    await useGrid.getState().remove('b')
    expect(useGrid.getState().grids).toHaveLength(2)
    invoke.mockRejectedValueOnce(remote('grid:delete', GRID_UNKNOWN))
    await useGrid.getState().remove('b')
    expect(useGrid.getState().grids.map((g) => g.id)).toEqual(['a'])
    expect(useGrid.getState().selectedId).toBeNull()
  })
})

describe('Install LPIPS on the Results page', () => {
  it('keeps the outcome of an install when the page is left and opened again', async () => {
    fresh()
    const { useLpips } = await import('../src/renderer/src/stores/lpips')
    let done!: (v: unknown) => void
    invoke.mockImplementation((ch: string) => (ch === 'lpips:install' ? new Promise((r) => (done = r)) : Promise.resolve({ installed: false, busy: false })))
    const run = useLpips.getState().install()
    await useLpips.getState().load()
    expect(useLpips.getState().installing).toBe(true)
    done({ ok: false, message: 'No network.', missing: [], output: '' })
    await run
    expect(useLpips.getState()).toMatchObject({ installing: false, result: { message: 'No network.' }, status: { busy: false } })
  })

  it('asks again while an install that was started elsewhere runs', async () => {
    fresh()
    vi.useFakeTimers()
    const { useLpips } = await import('../src/renderer/src/stores/lpips')
    invoke.mockResolvedValueOnce({ installed: false, busy: true }).mockResolvedValue({ installed: true, busy: false })
    await useLpips.getState().load()
    expect(useLpips.getState().status?.busy).toBe(true)
    await vi.advanceTimersByTimeAsync(3500)
    expect(useLpips.getState().status).toEqual({ installed: true, busy: false })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(invoke).toHaveBeenCalledTimes(2)
  })
})

/** The values of the number boxes in the markup. A box ignores a typed value that equals the shown one. */
const boxes = (el: ReactElement): string[] => {
  const html = renderToStaticMarkup(createElement(Tooltip.Provider, null, el))
  const inputs = (html.match(/<input [^>]*>/g) ?? []).filter((i) => i.includes('type="number"'))
  return inputs.map((i) => / value="([^"]*)"/.exec(i)?.[1] ?? '')
}

// Found by the audit of 2026-12-27.
describe('a share or strength between two hundredths (a zoomed-in sweep saves 0.125)', () => {
  beforeEach(() => {
    fresh()
    invoke.mockResolvedValue([])
  })

  it('is shown as it is next to a slider, without float noise', async () => {
    const { SliderField } = await import('../src/renderer/src/components/merge/controls')
    const shown = (value: number): string[] => boxes(createElement(SliderField, { value, onChange: () => undefined, label: 'Share of A' }))
    expect(shown(0.125)).toEqual(['0.125'])
    expect(shown(0.1 + 0.2)).toEqual(['0.3'])
  })

  it('is shown as it is for a LoRA of the merge', async () => {
    const { LorasCard } = await import('../src/renderer/src/components/merge/LorasCard')
    const { useMerge } = await import('../src/renderer/src/stores/merge')
    // Static markup reads the first state of a store, so that is the one to change.
    const first = useMerge.getInitialState()
    first.recipe = { ...first.recipe, kind: 'checkpoint', loras: [{ name: 'l.safetensors', strength: 0.125, clipStrength: 0.375 }] }
    const caps = { loras: ['l.safetensors'] } as unknown as ServerCapabilities
    expect(boxes(createElement(LorasCard, { caps }))).toEqual(['0.125', '0.375'])
  })

  it('is shown as it is for a LoRA of a LoRA merge', async () => {
    const { InputsCard } = await import('../src/renderer/src/components/loraMerge/InputsCard')
    const { useLoraMerge } = await import('../src/renderer/src/stores/loraMerge')
    useLoraMerge.getInitialState().rows = [{ name: '', weight: 0.125 }]
    expect(boxes(createElement(InputsCard))).toEqual(['0.125'])
  })

  it('is written in full in the formula and the LoRA merge summary', async () => {
    const { formulaText } = await import('../src/renderer/src/lib/merge')
    const { recipeSummary } = await import('../src/renderer/src/lib/loraMerge')
    const r = { ratio: 0.125, multiplier: 1.125, blocks: {} }
    expect(formulaText({ ...r, mode: 'weighted' })).toBe('A × 0.125 + B × 0.875')
    expect(formulaText({ ...r, mode: 'addDifference' })).toBe('A + (B − C) × 1.125')
    expect(formulaText({ ...r, ratio: 1 / 3, mode: 'weighted' })).toBe('A × 0.3333 + B × 0.6667')
    expect(formulaText({ ...r, ratio: 1, mode: 'weighted' })).toBe('A × 1.00 + B × 0.00')
    const sum = (mode: 'concat' | 'shrink', ...weights: number[]): string =>
      recipeSummary({ inputs: weights.map((weight, i) => ({ name: `${'ab'[i]}.safetensors`, weight })), mode, rank: 8 } as LoraMergeRecipe)
    expect(sum('concat', 0.125, 0.375)).toBe('a × 0.125, b × 0.375 (every rank kept)')
    expect(sum('concat', 0.125)).toBe('Re-weight a (weight 0.125)')
    expect(sum('shrink', 0.125)).toBe('Shrink a to rank 8 (weight 0.125)')
  })
})
