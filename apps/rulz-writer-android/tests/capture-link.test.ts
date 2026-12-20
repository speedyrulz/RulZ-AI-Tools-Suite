import { beforeEach, describe, expect, it, vi } from 'vitest'

// Item E: a quick note goes only over a connection to its own computer. While a computer is being added (paired
// again), the link store names the new computer before the socket is switched to it; nothing may be sent over the old
// computer's connection in that time. The real link store runs here, on a pretend connection.

const h = vi.hoisted(() => {
  const state = {
    connected: false,
    /** The computer the pretend socket belongs to. */
    socketFor: null as string | null,
    invoked: [] as string[],
    prefs: {} as Record<string, unknown>,
    listeners: [] as ((s: { kind: string }) => void)[],
    /** Preferences writes of this key wait until released. */
    gateKey: null as string | null,
    gate: null as Promise<void> | null
  }
  const setState = (kind: string): void => {
    state.connected = kind === 'connected'
    for (const l of [...state.listeners]) l({ kind })
  }
  return { state, setState }
})

vi.mock('../src/lib/native', () => ({
  isNative: false,
  deviceName: async () => 'Phone',
  loadPref: async (key: string, fallback: unknown) => (key in h.state.prefs ? structuredClone(h.state.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    if (key === h.state.gateKey && h.state.gate) await h.state.gate
    h.state.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/lib/speech', () => ({ stopReading: () => undefined }))
vi.mock('../src/stores/project', () => ({
  useProject: { getState: () => ({ state: null }), subscribe: () => () => undefined }
}))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class extends Error {},
  link: {
    get connected() {
      return h.state.connected
    },
    get state() {
      return { kind: h.state.connected ? 'connected' : 'idle' }
    },
    onState: (fn: (s: { kind: string }) => void) => {
      h.state.listeners.push(fn)
      return () => undefined
    },
    on: () => () => undefined,
    connect: (c: { id: string }) => {
      // Like RemoteLink.connect: the old socket is dropped at once, the new one is connecting.
      h.state.socketFor = c.id
      h.setState('connecting')
    },
    disconnect: () => {
      h.state.socketFor = null
      h.setState('idle')
    },
    invoke: async (channel: string) => {
      h.state.invoked.push(`${channel} on ${h.state.socketFor}`)
      throw new Error('Lost the connection.')
    }
  }
}))

const PC1 = { id: 'pc1', name: 'Desk', host: '100.1.1.1', port: 7860, token: 't1' }
const PC2 = { id: 'pc2', name: 'Laptop', host: '100.2.2.2', port: 7860, token: 't2' }
const tick = (): Promise<void> => new Promise((r) => setImmediate(r))

beforeEach(() => {
  vi.resetModules()
  Object.assign(h.state, { connected: false, socketFor: null, invoked: [], prefs: {}, listeners: [], gateKey: null, gate: null })
})

describe('E. the delivery lease and the computer of the live connection', () => {
  it('sends nothing for the computer being paired again over the old computer’s connection', async () => {
    const note = { id: 'n1', computerId: 'pc2', folder: 'F', projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', text: 'For pc2', createdAt: 0, block: '**x**\nFor pc2' }
    h.state.prefs = { computers: [PC1, PC2], currentComputer: 'pc1', captureQueue: { pc2: [note] } }
    const { useLink } = await import('../src/stores/link')
    const { useCapture } = await import('../src/stores/capture')
    await useLink.getState().load()
    expect(h.state.socketFor).toBe('pc1')
    h.setState('connected')
    await useCapture.getState().init()
    // Pairing pc2 again: the list of computers is written while the socket still belongs to pc1.
    let release!: () => void
    h.state.gate = new Promise<void>((r) => (release = r))
    h.state.gateKey = 'computers'
    const adding = useLink.getState().add({ name: PC2.name, host: PC2.host, port: PC2.port, token: 't2b' })
    for (let i = 0; i < 5; i++) await tick()
    expect(useLink.getState().currentId).toBe('pc2')
    expect(h.state.socketFor).toBe('pc1')
    await useCapture.getState().flush()
    expect(h.state.invoked).toEqual([])
    release()
    await adding
    expect(h.state.socketFor).toBe('pc2')
    expect(h.state.invoked).toEqual([])
  })

  it('sends a note once the connection to its own computer is up', async () => {
    const note = { id: 'n1', computerId: 'pc2', folder: 'F', projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', text: 'For pc2', createdAt: 0, block: '**x**\nFor pc2' }
    h.state.prefs = { computers: [PC1, PC2], currentComputer: 'pc2', captureQueue: { pc2: [note] } }
    const { useLink } = await import('../src/stores/link')
    const { useCapture } = await import('../src/stores/capture')
    await useLink.getState().load()
    await useCapture.getState().init()
    h.setState('connected')
    for (let i = 0; i < 5; i++) await tick()
    await useCapture.getState().flush()
    expect(h.state.invoked[0]).toBe('novel:openProject on pc2')
  })
})
