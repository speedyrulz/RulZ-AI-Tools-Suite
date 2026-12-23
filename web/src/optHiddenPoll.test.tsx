// @vitest-environment happy-dom
// The GPUs page's polled reads (useRoute: instances 30 s, account 60 s, render 30 s, downloads 15 s, events 20 s) are not made
// while the tab is hidden; one read when it is shown again if a beat was skipped. Counted in requests.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const getJson = vi.fn()
vi.mock('./api', async (orig) => ({ ...(await orig<typeof import('./api')>()), getJson: (p: string) => getJson(p) }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useLiveTopics: () => {} }))

const { useRoute, forgetGpuRoutes } = await import('./useGpus')

let hidden = false
const setHidden = (v: boolean) => {
  hidden = v
  document.dispatchEvent(new Event('visibilitychange'))
}
let root: Root | null = null
let latest: { data: { n: number } | null } = { data: null }

async function mount(path: string | null, every: number) {
  function Probe() {
    latest = useRoute<{ n: number }>(path, every)
    return null
  }
  const host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(Probe)) })
}
const tick = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })

beforeEach(() => {
  vi.useFakeTimers()
  hidden = false
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden })
  let n = 0
  getJson.mockImplementation(() => Promise.resolve({ n: ++n }))
})
afterEach(async () => {
  await act(async () => { root?.unmount() })
  root = null
  forgetGpuRoutes()
  getJson.mockReset()
  vi.useRealTimers()
  delete (document as unknown as Record<string, unknown>).hidden
})

describe('useRoute while the tab is hidden', () => {
  it('reads on every beat while shown (the answer is the newest one)', async () => {
    await mount('/api/v1/vast/instances', 30_000)
    expect(getJson).toHaveBeenCalledTimes(1)
    await tick(90_000)
    expect(getJson).toHaveBeenCalledTimes(4)
    expect(latest.data).toEqual({ n: 4 })
  })

  it('makes no read while hidden, and one read at once when shown again', async () => {
    await mount('/api/v1/vast/instances', 30_000)
    setHidden(true)
    await tick(300_000)
    expect(getJson).toHaveBeenCalledTimes(1)
    await act(async () => { setHidden(false) })
    expect(getJson).toHaveBeenCalledTimes(2)
    expect(latest.data).toEqual({ n: 2 })
    // and it goes on with its beat
    await tick(30_000)
    expect(getJson).toHaveBeenCalledTimes(3)
  })

  it('a flip that missed no beat reads nothing when it ends', async () => {
    await mount('/api/v1/fleet/downloads', 15_000)
    await tick(5000)
    setHidden(true)
    await tick(5000)
    await act(async () => { setHidden(false) })
    expect(getJson).toHaveBeenCalledTimes(1)
  })

  it('a route read once (no beat) gains no read from the tab being shown again', async () => {
    await mount('/api/v1/vast/filters', 0)
    setHidden(true)
    await tick(120_000)
    await act(async () => { setHidden(false) })
    expect(getJson).toHaveBeenCalledTimes(1)
  })

  it('stops listening when it unmounts', async () => {
    await mount('/api/v1/vast/instances', 30_000)
    setHidden(true)
    await tick(60_000)
    await act(async () => { root!.unmount() })
    root = null
    await act(async () => { setHidden(false) })
    expect(getJson).toHaveBeenCalledTimes(1)
  })
})
