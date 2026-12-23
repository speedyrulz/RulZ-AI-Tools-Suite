/// <reference lib="dom" />
// Memory held by the window: dictation keeps 16-bit blocks and frees them at Stop, and a dataset run drops the streamed
// copy of a finished output. Both must give the same results as before.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { startRecording } from '../src/renderer/src/lib/recorder'
import { encodeWav } from '../src/shared/voice'

const h = vi.hoisted(() => ({ listeners: new Map<string, (p: unknown) => void>() }))
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

describe('dictation', () => {
  let node: { onaudioprocess: ((e: unknown) => void) | null; connect: () => void; disconnect: () => void }

  beforeEach(() => {
    node = { onaudioprocess: null, connect: () => undefined, disconnect: () => undefined }
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop: () => undefined }] }) } })
    vi.stubGlobal(
      'AudioContext',
      class {
        destination = {}
        createMediaStreamSource = () => ({ connect: () => undefined, disconnect: () => undefined })
        createScriptProcessor = () => node
        close = async () => undefined
      }
    )
  })
  afterEach(() => vi.unstubAllGlobals())

  const feed = (samples: Float32Array): void => node.onaudioprocess?.({ inputBuffer: { getChannelData: () => samples } })

  it('gives the bytes encodeWav gives for the same samples', async () => {
    const rec = await startRecording()
    const blocks = [[0, 1, -1, 0.5, -0.5], [1.5, -1.5, NaN, Infinity, -Infinity], [0.99999, -0.99999, 1e-9, -1e-9, 0.123456]]
    // One buffer for every block, as the audio API may reuse it.
    const shared = new Float32Array(5)
    for (const b of blocks) {
      shared.set(b)
      feed(shared)
    }
    const wav = rec.stop()
    expect(Buffer.from(wav).equals(Buffer.from(encodeWav(Float32Array.from(blocks.flat()), 16_000)))).toBe(true)
    expect(rec.seconds()).toBe(15 / 16_000)
    expect(rec.stop()).toEqual(wav)
  })

  it('has the level of the float samples', async () => {
    const rec = await startRecording()
    feed(Float32Array.from([0.1, -0.3, 0.2]))
    expect(rec.level()).toBeCloseTo(Math.fround(0.3) * 0.4 * 2, 12)
    rec.cancel()
  })

  it('stops taking blocks at 20 minutes and keeps the length after Stop', async () => {
    const rec = await startRecording()
    const block = new Float32Array(7_000_000).fill(0.25)
    for (let i = 0; i < 4; i++) feed(block)
    const wav = rec.stop()
    expect(wav.length).toBe(44 + 21_000_000 * 2)
    expect(new DataView(wav.buffer).getUint32(40, true)).toBe(42_000_000)
    expect(rec.seconds()).toBe(21_000_000 / 16_000)
  })
})

describe('dataset store', () => {
  beforeEach(() => {
    vi.resetModules()
    h.listeners.clear()
    vi.stubGlobal('window', {
      rulz: {
        invoke: async () => [],
        on: (channel: string, fn: (p: unknown) => void) => {
          h.listeners.set(channel, fn)
          return () => undefined
        }
      }
    })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('drops the streamed text of an output once it is no longer running', async () => {
    const { useDataset } = await import('../src/renderer/src/stores/dataset')
    await useDataset.getState().init()
    useDataset.setState({ run: { id: 'r', items: [{ id: 'a' }, { id: 'b' }] } as never })
    const emit = (channel: string, payload: unknown): void => h.listeners.get(channel)!(payload)
    const item = (id: string, state: string): void => emit('dataset:item', { item: { id, state }, summary: { id: 'r' } })
    emit('dataset:delta', { id: 'r', itemId: 'a', text: 'one' })
    emit('dataset:delta', { id: 'r', itemId: 'b', text: 'two' })
    item('a', 'running')
    expect(useDataset.getState().live).toEqual({ a: 'one', b: 'two' })
    item('a', 'done')
    expect(useDataset.getState().live).toEqual({ b: 'two' })
    expect(useDataset.getState().run?.items[0]).toEqual({ id: 'a', state: 'done' })
  })
})
