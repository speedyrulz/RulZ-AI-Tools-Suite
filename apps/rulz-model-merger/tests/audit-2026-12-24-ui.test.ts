// Fixes of the audit of 2026-12-24 in the stores, with a mocked window.rulz. Needs DOM types, so it is typechecked by
// tsconfig.web.json and left out of tsconfig.node.json.
import { afterEach, describe, expect, it, vi } from 'vitest'
import { GRID_UNKNOWN, type GridJob } from '../src/shared/grid'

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
