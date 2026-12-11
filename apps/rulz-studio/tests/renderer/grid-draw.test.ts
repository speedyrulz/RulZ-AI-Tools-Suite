import type { TestRun, TestStatus } from '@shared/types'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FAKE_RECIPES, sampleSettings } from '@renderer/dev/fakeStudio'
import { GridLoadError, LOAD_TRIES, loadWithRetry, renderGridPng } from '@renderer/lib/gridDraw'

// A canvas that records nothing: enough for renderGridPng to run in node.
class FakeCanvas {
  constructor(
    readonly width: number,
    readonly height: number
  ) {}
  getContext(): unknown {
    const store: Record<string | symbol, unknown> = {}
    return new Proxy(store, {
      get: (t, k) => (k === 'measureText' ? () => ({ width: 10 }) : k in t ? t[k] : () => undefined),
      set: (t, k, v) => {
        t[k] = v
        return true
      }
    })
  }
  async convertToBlob(): Promise<Blob> {
    return new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])])
  }
}

function status(states: ('done' | 'failed' | 'cancelled' | 'gone')[]): TestStatus {
  const base = sampleSettings(FAKE_RECIPES[0], 1, 'a lighthouse', [])
  const run: TestRun = {
    id: 't1',
    createdAt: 0,
    spec: { name: 'Draw', base, x: { kind: 'steps', values: states.map((_s, i) => i + 1) }, seeds: [1], gpu: 'both' },
    cols: states.map((_s, i) => `${i + 1} steps`),
    rows: [''],
    cells: states.map((_s, i) => ({ col: i, row: 0, jobId: `j${i}` }))
  }
  return { run, needsGrid: true, cells: states.map((state, i) => ({ state, itemId: state === 'done' ? `item${i}` : undefined })) }
}

let fetchCalls: string[]
let failures: Map<string, number> // url -> how many tries fail before one works (Infinity: never works)
beforeEach(() => {
  fetchCalls = []
  failures = new Map()
  vi.stubGlobal('OffscreenCanvas', FakeCanvas)
  vi.stubGlobal('createImageBitmap', async () => ({ width: 8, height: 8, close: () => undefined }))
  vi.stubGlobal('fetch', async (url: string) => {
    fetchCalls.push(url)
    const left = failures.get(url) ?? 0
    if (left > 0) {
      failures.set(url, left - 1)
      throw new Error('network hiccup')
    }
    return { ok: true, status: 200, blob: async () => new Blob(['x']) }
  })
})
afterEach(() => vi.unstubAllGlobals())

const opts = { recipeLabel: 'Test', mediaUrl: (id: string) => `studio-media://item/${id}`, retryDelayMs: 0 }

describe('loadWithRetry', () => {
  it('tries again after a failure, up to the given number of tries, and throws the last error', async () => {
    let n = 0
    expect(await loadWithRetry(async () => (++n < 3 ? Promise.reject(new Error('no')) : 'ok'), 3, 0)).toBe('ok')
    expect(n).toBe(3)
    let m = 0
    await expect(loadWithRetry(async () => Promise.reject(new Error(`fail ${++m}`)), 3, 0)).rejects.toThrow('fail 3')
    expect(m).toBe(3)
    expect(LOAD_TRIES).toBe(3)
  })
})

describe('renderGridPng and a picture that will not load', () => {
  it('retries a picture that failed twice, then draws the grid', async () => {
    failures.set('studio-media://item/item1', 2)
    const png = await renderGridPng(status(['done', 'done']), opts)
    expect(png.length).toBeGreaterThan(0)
    expect(fetchCalls.filter((u) => u.endsWith('item1')).length).toBe(3)
  })

  it('does not save a grid with a hole: a picture that fails every try is an error', async () => {
    failures.set('studio-media://item/item0', Number.POSITIVE_INFINITY)
    const err = await renderGridPng(status(['done', 'done']), opts).then(
      () => undefined,
      (e: unknown) => e
    )
    expect(err).toBeInstanceOf(GridLoadError)
    expect((err as GridLoadError).failed).toBe(1)
    expect((err as Error).message).toMatch(/1 picture of the test could not be loaded/)
    expect(fetchCalls.filter((u) => u.endsWith('item0')).length).toBe(LOAD_TRIES)
  })

  it('still draws failed, cancelled and gone cells as labelled boxes without any loading', async () => {
    const png = await renderGridPng(status(['failed', 'cancelled', 'gone', 'done']), opts)
    expect(png.length).toBeGreaterThan(0)
    expect(fetchCalls).toEqual(['studio-media://item/item3'])
  })
})
