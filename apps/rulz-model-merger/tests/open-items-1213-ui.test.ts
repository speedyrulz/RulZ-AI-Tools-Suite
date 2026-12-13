// Open items of 2026-12-13, renderer side: unsaved quantization mixes are saved before the window closes. The store is loaded by
// path at run time (this file is typechecked by tsconfig.node.json, which has no DOM) with a mocked window.
import { resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const invoke = vi.fn()

interface UnloadEvent {
  preventDefault: ReturnType<typeof vi.fn>
  returnValue: unknown
}
type Listener = (e: UnloadEvent) => void

async function freshMix() {
  vi.resetModules()
  invoke.mockReset()
  const win = {
    rulz: { invoke, on: () => () => undefined },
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
  useMix.setState({ reportId: 'r1', mixes: [mixA] })
  useMix.getState().init()
  const listener = win.addEventListener.mock.calls.find((c) => c[0] === 'beforeunload')![1] as Listener
  const fire = (): UnloadEvent => {
    const e: UnloadEvent = { preventDefault: vi.fn(), returnValue: undefined }
    listener(e)
    return e
  }
  return { useMix, win, fire, timeoutMs: mod.CLOSE_SAVE_TIMEOUT_MS as number }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await Promise.resolve()
}

afterEach(() => {
  vi.useRealTimers()
})

describe('quantization mixes are saved before the window closes', () => {
  it('unsaved edits: the close is cancelled, the save is sent, then the window closes again', async () => {
    vi.useFakeTimers()
    const { useMix, win, fire } = await freshMix()
    invoke.mockImplementation(async (ch: string, _id: string, mixes: unknown) => (ch === 'quant:saveMixes' ? mixes : undefined))
    useMix.getState().renameMix('m1', 'Renamed') // waiting for the 600 ms delay
    const e = fire()
    expect(e.preventDefault).toHaveBeenCalled()
    expect(e.returnValue).toBe(false)
    expect(win.close).not.toHaveBeenCalled()
    await flush()
    expect(invoke).toHaveBeenCalledWith('quant:saveMixes', 'r1', expect.arrayContaining([expect.objectContaining({ name: 'Renamed' })]))
    expect(win.close).toHaveBeenCalledTimes(1)
    // The second close passes through.
    const second = fire()
    expect(second.preventDefault).not.toHaveBeenCalled()
    expect(win.close).toHaveBeenCalledTimes(1)
  })

  it('a save in flight and newer edits behind it: both are saved before the window closes', async () => {
    vi.useFakeTimers()
    const { useMix, win, fire } = await freshMix()
    const saved: string[] = []
    let releaseFirst: () => void = () => undefined
    invoke.mockImplementation((ch: string, _id: string, mixes: Array<{ name: string }>) => {
      if (ch !== 'quant:saveMixes') return Promise.resolve(undefined)
      saved.push(mixes[0].name)
      if (saved.length === 1) return new Promise((r) => (releaseFirst = () => r(mixes)))
      return Promise.resolve(mixes)
    })
    useMix.getState().renameMix('m1', 'First')
    await vi.advanceTimersByTimeAsync(700) // the debounce fires: the first save is out and not answered
    expect(saved).toEqual(['First'])
    useMix.getState().renameMix('m1', 'Second') // newer edit while the first save is out
    const e = fire()
    expect(e.preventDefault).toHaveBeenCalled()
    await flush()
    expect(win.close).not.toHaveBeenCalled() // still waiting for the first save
    releaseFirst()
    await flush()
    expect(saved).toEqual(['First', 'Second'])
    expect(win.close).toHaveBeenCalledTimes(1)
  })

  it('a save that never answers: the window closes after the timeout', async () => {
    vi.useFakeTimers()
    const { useMix, win, fire, timeoutMs } = await freshMix()
    invoke.mockImplementation(() => new Promise(() => undefined))
    useMix.getState().renameMix('m1', 'Hung')
    fire()
    await vi.advanceTimersByTimeAsync(timeoutMs - 100)
    expect(win.close).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(200)
    expect(win.close).toHaveBeenCalledTimes(1)
    expect(fire().preventDefault).not.toHaveBeenCalled()
  })

  it('a save that fails does not hold the window open', async () => {
    vi.useFakeTimers()
    const { useMix, win, fire } = await freshMix()
    invoke.mockRejectedValue(new Error('disk full'))
    useMix.getState().renameMix('m1', 'Failing')
    fire()
    await flush()
    expect(win.close).toHaveBeenCalledTimes(1)
    expect(fire().preventDefault).not.toHaveBeenCalled()
  })

  it('nothing unsaved: the close is not cancelled or delayed', async () => {
    vi.useFakeTimers()
    const { win, fire } = await freshMix()
    const e = fire()
    expect(e.preventDefault).not.toHaveBeenCalled()
    expect(e.returnValue).toBeUndefined()
    expect(win.close).not.toHaveBeenCalled()
    expect(invoke).not.toHaveBeenCalled()
  })

  it('edits that were already saved: the close is not cancelled', async () => {
    vi.useFakeTimers()
    const { useMix, fire } = await freshMix()
    invoke.mockImplementation(async (ch: string, _id: string, mixes: unknown) => (ch === 'quant:saveMixes' ? mixes : undefined))
    useMix.getState().renameMix('m1', 'Saved')
    await vi.advanceTimersByTimeAsync(700)
    await flush()
    expect(fire().preventDefault).not.toHaveBeenCalled()
  })
})
