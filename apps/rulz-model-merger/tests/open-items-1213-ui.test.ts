// Open items of 2026-12-13, renderer side: unsaved quantization mixes are handed to the main process (a synchronous call) while
// the window unloads, and the unload is never cancelled. The store is loaded by path at run time (this file is typechecked by
// tsconfig.node.json, which has no DOM) with a mocked window.
import { resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const invoke = vi.fn()
const saveMixesOnUnload = vi.fn()

interface UnloadEvent {
  preventDefault: ReturnType<typeof vi.fn>
  returnValue: unknown
}
type Listener = (e: UnloadEvent) => void

async function freshMix(reportId: string | null = 'r1') {
  vi.resetModules()
  invoke.mockReset()
  saveMixesOnUnload.mockReset()
  saveMixesOnUnload.mockReturnValue(true)
  const win = {
    rulz: { invoke, on: () => () => undefined, saveMixesOnUnload },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    close: vi.fn()
  }
  ;(globalThis as unknown as { window: unknown }).window = win
  const mod: Record<string, any> = await import(/* @vite-ignore */ resolve(RENDERER, 'stores/quantMix.ts')) // eslint-disable-line @typescript-eslint/no-explicit-any
  const useMix = mod.useMix
  const mixA = { id: 'm1', name: 'Mix 1', settings: { pins: {} }, createdAt: 1, updatedAt: 1 }
  useMix.setState({ reportId, mixes: [mixA] })
  useMix.getState().init()
  const listener = win.addEventListener.mock.calls.find((c) => c[0] === 'beforeunload')![1] as Listener
  const fire = (): UnloadEvent => {
    const e: UnloadEvent = { preventDefault: vi.fn(), returnValue: undefined }
    listener(e)
    return e
  }
  return { useMix, win, fire, exported: mod }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await Promise.resolve()
}

afterEach(() => {
  vi.useRealTimers()
})

describe('quantization mixes are handed over when the window unloads', () => {
  it('unsaved edits: handed over once with the latest mixes, the unload is not cancelled', async () => {
    vi.useFakeTimers()
    const { useMix, win, fire } = await freshMix()
    useMix.getState().renameMix('m1', 'Renamed') // waiting for the 600 ms delay
    const e = fire()
    expect(e.preventDefault).not.toHaveBeenCalled()
    expect(e.returnValue).toBeUndefined()
    expect(win.close).not.toHaveBeenCalled()
    expect(saveMixesOnUnload).toHaveBeenCalledTimes(1)
    expect(saveMixesOnUnload).toHaveBeenCalledWith('r1', expect.arrayContaining([expect.objectContaining({ name: 'Renamed' })]))
    // The debounce timer is gone: no second save through invoke.
    await vi.advanceTimersByTimeAsync(2000)
    expect(invoke).not.toHaveBeenCalled()
    // A second unload event hands nothing over again.
    fire()
    expect(saveMixesOnUnload).toHaveBeenCalledTimes(1)
  })

  it('edits made while a save is in flight: handed over with the newest mixes', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix()
    invoke.mockImplementation((ch: string, _id: string, mixes: unknown) => (ch === 'quant:saveMixes' ? new Promise(() => undefined) : Promise.resolve(mixes)))
    useMix.getState().renameMix('m1', 'First')
    await vi.advanceTimersByTimeAsync(700) // the debounce fires: the first save is out and not answered
    expect(invoke).toHaveBeenCalledTimes(1)
    useMix.getState().renameMix('m1', 'Second') // newer edit while the first save is out
    const e = fire()
    expect(e.preventDefault).not.toHaveBeenCalled()
    expect(saveMixesOnUnload).toHaveBeenCalledTimes(1)
    expect(saveMixesOnUnload).toHaveBeenCalledWith('r1', expect.arrayContaining([expect.objectContaining({ name: 'Second' })]))
  })

  it('a save in flight with no newer edits behind it: nothing is handed over', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix()
    invoke.mockImplementation(() => new Promise(() => undefined))
    useMix.getState().renameMix('m1', 'Out')
    await vi.advanceTimersByTimeAsync(700)
    expect(invoke).toHaveBeenCalledTimes(1)
    fire()
    expect(saveMixesOnUnload).not.toHaveBeenCalled()
  })

  it('a failed save is handed over at unload so the edits are not lost', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix()
    invoke.mockRejectedValue(new Error('disk full'))
    useMix.getState().renameMix('m1', 'Failing')
    await vi.advanceTimersByTimeAsync(700)
    await flush()
    expect(useMix.getState().saveState).toBe('error')
    fire()
    expect(saveMixesOnUnload).toHaveBeenCalledTimes(1)
    expect(saveMixesOnUnload).toHaveBeenCalledWith('r1', expect.arrayContaining([expect.objectContaining({ name: 'Failing' })]))
  })

  it('nothing unsaved: not called, not cancelled', async () => {
    vi.useFakeTimers()
    const { win, fire } = await freshMix()
    const e = fire()
    expect(e.preventDefault).not.toHaveBeenCalled()
    expect(e.returnValue).toBeUndefined()
    expect(win.close).not.toHaveBeenCalled()
    expect(saveMixesOnUnload).not.toHaveBeenCalled()
    expect(invoke).not.toHaveBeenCalled()
  })

  it('edits that were already saved: not called', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix()
    invoke.mockImplementation(async (ch: string, _id: string, mixes: unknown) => (ch === 'quant:saveMixes' ? mixes : undefined))
    useMix.getState().renameMix('m1', 'Saved')
    await vi.advanceTimersByTimeAsync(700)
    await flush()
    fire()
    expect(saveMixesOnUnload).not.toHaveBeenCalled()
  })

  it('no open report: not called', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix(null)
    useMix.getState().renameMix('m1', 'No report')
    const e = fire()
    expect(e.preventDefault).not.toHaveBeenCalled()
    expect(saveMixesOnUnload).not.toHaveBeenCalled()
  })

  it('the cancel-and-close flow is gone', async () => {
    const { exported } = await freshMix()
    expect(exported.CLOSE_SAVE_TIMEOUT_MS).toBeUndefined()
  })
})
