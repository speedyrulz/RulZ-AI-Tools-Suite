// @vitest-environment happy-dom
// The Runs page's Fleet queue (useFleetQueue): a PC with no Fleet is asked rarely (but still found again within 30 s), and an
// answer equal to the one held draws nothing again. Counted in requests and renders.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { FleetQueue } from './fleetQueueModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const queue = vi.hoisted(() => ({ fn: vi.fn() }))
vi.mock('./fleetQueueModel', async (orig) => ({ ...(await orig<typeof import('./fleetQueueModel')>()), fleetCalls: { queue: () => queue.fn() } }))

const { ApiError } = await import('./api')
const { useFleetQueue, forgetFleetQueue, QUEUE_POLL_MS } = await import('./useFleetQueue')

type Hook = ReturnType<typeof useFleetQueue>
let root: Root | null = null
let renders = 0
let latest: Hook
async function mount() {
  function Probe() {
    renders += 1
    latest = useFleetQueue(true)
    return null
  }
  const host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(Probe)) })
}
const tick = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
const q = (over: Partial<FleetQueue> = {}): FleetQueue => ({
  paused: false, waiting: [], starting: [], recent: [], instances: [], by_instance: {}, looking: false, looked: null, ...over
})

beforeEach(() => {
  vi.useFakeTimers()
  renders = 0
})
afterEach(async () => {
  await act(async () => { root?.unmount() })
  root = null
  forgetFleetQueue()
  queue.fn.mockReset()
  vi.useRealTimers()
})

describe('a PC with no Fleet', () => {
  it('is asked once at first and then once in 30 s, not every 5 s', async () => {
    queue.fn.mockRejectedValue(new ApiError(404, 'not_found', 'no Fleet'))
    await mount()
    expect(queue.fn).toHaveBeenCalledTimes(1)
    expect(latest.available).toBe(false)
    await tick(120_000)
    // at 30, 60, 90 and 120 s
    expect(queue.fn).toHaveBeenCalledTimes(5)
  })

  it('a 503 is the same, and a Fleet that comes up is found at the next ask (within 30 s) and then read every 5 s again', async () => {
    queue.fn.mockRejectedValue(new ApiError(503, 'unavailable', 'no Fleet'))
    await mount()
    queue.fn.mockResolvedValue(q({ waiting: [] }))
    await tick(29_000)
    expect(latest.available).toBe(false)
    await tick(1000)
    expect(latest.available).toBe(true)
    expect(latest.data).toEqual(q())
    const n = queue.fn.mock.calls.length
    await tick(QUEUE_POLL_MS)
    expect(queue.fn).toHaveBeenCalledTimes(n + 1)
  })

  it('reload() asks at once even then', async () => {
    queue.fn.mockRejectedValue(new ApiError(404, 'not_found', 'no Fleet'))
    await mount()
    queue.fn.mockResolvedValue(q({ paused: true }))
    await act(async () => { latest.reload() })
    expect(latest.available).toBe(true)
    expect(latest.data?.paused).toBe(true)
  })

  it('draws nothing again while it keeps answering no', async () => {
    queue.fn.mockRejectedValue(new ApiError(404, 'not_found', 'no Fleet'))
    await mount()
    const before = renders
    await tick(150_000)
    expect(renders).toBe(before)
  })
})

describe('an equal answer', () => {
  it('draws nothing again and keeps the same data object', async () => {
    queue.fn.mockImplementation(() => Promise.resolve(q({ waiting: [], by_instance: { a: ['x'] } })))
    await mount()
    const first = latest.data
    const before = renders
    await tick(QUEUE_POLL_MS * 6)
    expect(queue.fn).toHaveBeenCalledTimes(7)
    expect(renders).toBe(before)
    expect(latest.data).toBe(first)
  })

  it('a changed answer is drawn, and so is an error after good answers and the good answer after it', async () => {
    queue.fn.mockImplementation(() => Promise.resolve(q()))
    await mount()
    queue.fn.mockImplementation(() => Promise.resolve(q({ paused: true })))
    await tick(QUEUE_POLL_MS)
    expect(latest.data?.paused).toBe(true)
    queue.fn.mockImplementation(() => Promise.reject(new Error('boom')))
    await tick(QUEUE_POLL_MS)
    expect(latest.error).toBe('boom')
    expect(latest.available).toBe(true)
    expect(latest.data?.paused).toBe(true)
    queue.fn.mockImplementation(() => Promise.resolve(q({ paused: true })))
    await tick(QUEUE_POLL_MS)
    expect(latest.error).toBeNull()
    expect(latest.data?.paused).toBe(true)
  })
})
