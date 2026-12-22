import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ThumbLoader, THUMB_START_DELAY_MS, type ThumbRequest } from '@renderer/thumbs'

const req = (n: number, modified = 1): ThumbRequest => ({ path: `C:\\p\\${n}.jpg`, edge: 144, modified, bytes: 10 })

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

function api() {
  const calls: string[] = []
  return { calls, thumbnail: vi.fn(async (path: string) => { calls.push(path); return `data:${path}` }) }
}

describe('ThumbLoader', () => {
  it('answers and remembers', async () => {
    const a = api()
    const t = new ThumbLoader(a)
    const got: (string | null)[] = []
    t.request(req(1), (u) => got.push(u))
    await vi.advanceTimersByTimeAsync(THUMB_START_DELAY_MS + 5)
    expect(got).toEqual(['data:C:\\p\\1.jpg'])
    expect(t.peek(req(1))).toBe('data:C:\\p\\1.jpg')
    expect(t.peek(req(1, 2))).toBeUndefined() // another modified time is another picture
  })
  it('a tile that scrolled away before the start never asks', async () => {
    const a = api()
    const t = new ThumbLoader(a)
    const cancel = t.request(req(1), () => undefined)
    cancel()
    await vi.advanceTimersByTimeAsync(500)
    expect(a.thumbnail).not.toHaveBeenCalled()
  })
  it('a cancelled tile is not called back, but the answer is kept', async () => {
    let release: () => void = () => undefined
    const t = new ThumbLoader({ thumbnail: () => new Promise<string | null>((r) => { release = () => r('data:late') }) })
    const done = vi.fn()
    const cancel = t.request(req(1), done)
    await vi.advanceTimersByTimeAsync(THUMB_START_DELAY_MS + 1)
    cancel()
    release()
    await vi.advanceTimersByTimeAsync(10)
    expect(done).not.toHaveBeenCalled()
    expect(t.peek(req(1))).toBe('data:late')
  })
  it('runs a few at a time, the newest waiting one first', async () => {
    const release: (() => void)[] = []
    const calls: string[] = []
    const t = new ThumbLoader({ thumbnail: (p: string) => { calls.push(p); return new Promise<string | null>((r) => release.push(() => r(p))) } }, 2)
    for (let i = 1; i <= 5; i++) t.request(req(i), () => undefined)
    await vi.advanceTimersByTimeAsync(THUMB_START_DELAY_MS + 1)
    expect(calls).toEqual(['C:\\p\\1.jpg', 'C:\\p\\2.jpg'])
    release.shift()?.()
    await vi.advanceTimersByTimeAsync(1)
    expect(calls[2]).toBe('C:\\p\\5.jpg')
  })
  it('keeps null for a file with no preview, and the cache is bounded', async () => {
    const t = new ThumbLoader({ thumbnail: async () => null }, 4, 3)
    for (let i = 1; i <= 6; i++) t.request(req(i), () => undefined)
    await vi.advanceTimersByTimeAsync(THUMB_START_DELAY_MS + 50)
    expect(t.size).toBe(3)
    expect(t.peek(req(6))).toBeNull()
  })
})
