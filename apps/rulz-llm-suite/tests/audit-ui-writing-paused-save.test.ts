// lib/pausedSave.ts: the pause behind the sampling and budget fields of the Project tab.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PausedSave } from '../src/renderer/src/lib/pausedSave'

describe('PausedSave', () => {
  let releases: (() => void)[]
  const save = vi.fn((_v: number) => new Promise<void>((r) => releases.push(r)))
  const settled = vi.fn()

  beforeEach(() => {
    vi.useFakeTimers()
    releases = []
    save.mockClear()
    settled.mockClear()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('saves the last value once, after the pause', async () => {
    const p = new PausedSave(save, settled)
    p.push(1)
    await vi.advanceTimersByTimeAsync(400)
    p.push(2)
    await vi.advanceTimersByTimeAsync(499)
    expect(save).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1)
    expect(save.mock.calls).toEqual([[2]])
  })

  it('flush sends a waiting value at once, and only once', async () => {
    const p = new PausedSave(save, settled)
    p.flush()
    expect(save).not.toHaveBeenCalled()
    p.push(1)
    p.flush()
    await vi.advanceTimersByTimeAsync(1000)
    expect(save.mock.calls).toEqual([[1]])
  })

  it('an older save that ends after a newer edit does not settle', async () => {
    const p = new PausedSave(save, settled)
    p.push(1)
    p.flush()
    p.push(2)
    releases[0]()
    await vi.advanceTimersByTimeAsync(0)
    expect(settled).not.toHaveBeenCalled()
    p.flush()
    releases[1]()
    await vi.advanceTimersByTimeAsync(0)
    expect(settled).toHaveBeenCalledTimes(1)
  })
})
