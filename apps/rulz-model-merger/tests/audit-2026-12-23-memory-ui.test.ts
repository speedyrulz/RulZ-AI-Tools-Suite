// Memory audit of 2026-12-23, the pages: free the grid canvas early, and read verification images a few at a time.
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'

const COMPOSE = '../src/renderer/src/components/grid/compose'
const VERIFY = '../src/renderer/src/stores/quantVerify'
const GRID_LIB = '../src/renderer/src/lib/grid'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

it('empties the canvas before the PNG is read, with the same drawing and result', async () => {
  const log: string[] = []
  const canvas = {
    width: 0,
    height: 0,
    getContext: () => ({
      fillRect: () => undefined,
      fillText: (t: string) => void log.push(`text ${t}`),
      measureText: (t: string) => ({ width: t.length }),
      drawImage: () => void log.push('draw')
    }),
    toBlob(done: (b: Blob) => void) {
      log.push(`blob ${this.width > 0 && this.height > 0}`)
      setTimeout(() => done(new Blob(['png'], { type: 'image/png' })), 0)
    }
  }
  vi.stubGlobal('document', { createElement: () => canvas })
  vi.stubGlobal(
    'Image',
    class {
      naturalWidth = 64
      naturalHeight = 64
      onload = (): void => undefined
      set src(_: string) {
        setTimeout(() => this.onload(), 0)
      }
      async decode(): Promise<void> {}
    }
  )
  vi.stubGlobal(
    'FileReader',
    class {
      result = ''
      onload = (): void => undefined
      readAsDataURL(b: Blob): void {
        log.push(`read ${canvas.width}x${canvas.height}`)
        void b.text().then((t) => {
          this.result = t
          this.onload()
        })
      }
    }
  )
  const job = {
    id: 'g',
    status: 'done',
    request: {
      recipe: { ...DEFAULT_RECIPE, a: 'a', b: 'b' },
      axis: { kind: 'ratio', loraIndex: null, values: [0, 1] },
      axisY: null,
      prompts: ['p'],
      seed: 1,
      templatePath: 't'
    },
    cells: [
      { col: 0, row: 0, status: 'done', file: 'c0.png', error: null, seconds: 1 },
      { col: 1, row: 0, status: 'error', file: null, error: 'x', seconds: null }
    ]
  } as unknown as GridJob
  const { composeGridPng } = await import(/* @vite-ignore */ COMPOSE)
  expect(await composeGridPng(job, { 'g/c0.png': 'data:x' })).toBe('png')
  expect(log.slice(-4)).toEqual(['draw', 'text Failed', 'blob true', 'read 0x0'])
})

describe('verification images', () => {
  const files = Array.from({ length: 10 }, (_, i) => `${i}.png`)
  const flush = async (): Promise<void> => {
    for (let i = 0; i < 20; i++) await Promise.resolve()
  }

  /** The store with one verification; every quant:verifyImage read stays open until the test ends it. */
  async function setup() {
    const calls: string[] = []
    const open: Array<{ ok: () => void; fail: () => void }> = []
    const invoke = vi.fn((ch: string, _id?: string, file?: string): Promise<unknown> => {
      if (ch !== 'quant:verifyImage') return Promise.resolve({ ok: true, data: null })
      calls.push(file as string)
      return new Promise((resolve, reject) => {
        open.push({ ok: () => resolve({ ok: true, data: `data:${file}` }), fail: () => reject(new Error('read')) })
      })
    })
    vi.stubGlobal('window', { rulz: { invoke, on: () => () => undefined }, setTimeout, clearTimeout })
    const { useVerify } = await import(/* @vite-ignore */ VERIFY)
    const { IMAGE_FETCH_LIMIT } = await import(/* @vite-ignore */ GRID_LIB)
    useVerify.setState({ jobs: [{ id: 'v1' }], images: {} } as never)
    const ask = (): void => files.forEach((f) => void useVerify.getState().ensureImage('v1', f))
    return { useVerify, calls, open, ask, limit: IMAGE_FETCH_LIMIT as number }
  }

  it('reads a few at a time and gets them all', async () => {
    const { useVerify, calls, open, ask, limit } = await setup()
    ask()
    ask()
    await flush()
    expect(calls).toHaveLength(limit)
    while (open.length) {
      expect(open.length).toBeLessThanOrEqual(limit)
      open.shift()?.ok()
      await flush()
    }
    expect(calls).toEqual(files)
    expect(Object.keys(useVerify.getState().images)).toHaveLength(10)
  })

  it('frees the slot of a failed read, and asks for that image again later', async () => {
    const { useVerify, calls, open, ask, limit } = await setup()
    ask()
    await flush()
    for (let i = 0; i < limit; i++) open.shift()?.fail()
    await flush()
    expect(calls).toHaveLength(2 * limit)
    while (open.length) {
      open.shift()?.ok()
      await flush()
    }
    expect(Object.keys(useVerify.getState().images)).toHaveLength(10 - limit)
    ask()
    await flush()
    expect(calls).toHaveLength(10 + limit)
  })

  it('reads nothing more for a verification deleted while its images waited', async () => {
    const { useVerify, calls, open, ask, limit } = await setup()
    ask()
    await flush()
    useVerify.setState({ jobs: [] })
    while (open.length) {
      open.shift()?.ok()
      await flush()
    }
    expect(calls).toHaveLength(limit)
    expect(useVerify.getState().images).toEqual({})
    // Every slot came back.
    useVerify.setState({ jobs: [{ id: 'v1' }] } as never)
    ask()
    await flush()
    expect(calls).toHaveLength(2 * limit)
  })
})
