import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PHONE_PROTOCOL } from '../src/shared/phone'

// Which computer the connection belongs to, and what is refused on the phone: the real link store over the real
// connection, with a pretend socket and Preferences that can be held back.

const h = vi.hoisted(() => ({ gate: null as Promise<void> | null, prefs: new Map<string, unknown>() }))
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  deviceName: async () => 'Phone',
  loadPref: async (key: string, fallback: unknown) => h.prefs.get(key) ?? fallback,
  savePref: async (key: string, value: unknown) => {
    await h.gate
    h.prefs.set(key, value)
    return true
  }
}))

class Socket {
  static all: Socket[] = []
  readyState = 0
  sent: string[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor(readonly url: string) {
    Socket.all.push(this)
  }
  send(data: string): void {
    this.sent.push(data)
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  welcome(): void {
    this.onopen?.({} as Event)
    this.onmessage?.({ data: JSON.stringify({ t: 'welcome', protocol: PHONE_PROTOCOL, name: 'pc', version: '1' }) } as MessageEvent)
  }
}
const last = (): Socket => Socket.all[Socket.all.length - 1]
const tick = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) await Promise.resolve()
}

const PC1 = { id: 'pc1', name: 'Desk', host: '100.1.1.1', port: 7860, token: 't1' }
const PC2 = { id: 'pc2', name: 'Laptop', host: '100.2.2.2', port: 7860, token: 't2' }
const { id: _1, ...desk } = PC1
const { id: _2, ...laptop } = PC2

const started = async (computers: unknown[], currentComputer: string | null) => {
  vi.resetModules()
  h.prefs = new Map<string, unknown>([
    ['computers', computers],
    ['currentComputer', currentComputer]
  ])
  const store = await import('../src/stores/link')
  const { link } = await import('../src/lib/remote')
  await store.useLink.getState().load()
  return { ...store, link }
}

beforeEach(() => {
  Socket.all = []
  h.gate = null
  vi.stubGlobal('WebSocket', Socket)
})
afterEach(() => vi.unstubAllGlobals())

describe('pairing a computer', () => {
  it('another one chosen while the list is being written stays the one that is connected', async () => {
    const { useLink, linkedComputerId, currentComputer, link } = await started([PC1], 'pc1')
    let go = (): void => undefined
    h.gate = new Promise<void>((r) => (go = r))
    const adding = useLink.getState().add(laptop)
    await tick()
    useLink.getState().select('pc1')
    go()
    await adding
    expect(currentComputer()?.id).toBe('pc1')
    expect(linkedComputerId()).toBe('pc1')
    expect(link.computerId).toBe('pc1')
    expect(last().url).toContain('100.1.1.1')
  })

  it('forgotten again, or back to the list, while it is being written: nothing is connected', async () => {
    for (const leave of ['remove', 'select'] as const) {
      const { useLink, linkedComputerId, link } = await started([], null)
      let go = (): void => undefined
      h.gate = new Promise<void>((r) => (go = r))
      const adding = useLink.getState().add(laptop)
      await tick()
      const sockets = Socket.all.length
      if (leave === 'remove') void useLink.getState().remove(useLink.getState().currentId!)
      else useLink.getState().select(null)
      go()
      await adding
      await tick()
      expect(linkedComputerId()).toBeNull()
      expect(link.computerId).toBeNull()
      expect(Socket.all.length).toBe(sockets)
      h.gate = null
    }
  })

  it('the first one, and the same one again with a new code, are connected', async () => {
    const { useLink, linkedComputerId, currentComputer, link } = await started([], null)
    expect(link.computerId).toBeNull()
    await useLink.getState().add(desk)
    const id = currentComputer()!.id
    expect(linkedComputerId()).toBe(id)
    expect(link.computerId).toBe(id)
    await useLink.getState().add({ ...desk, token: 'new' })
    expect(currentComputer()).toMatchObject({ id, token: 'new' })
    last().welcome()
    expect(last().sent[0]).toContain('"token":"new"')
    expect(link.connected).toBe(true)
  })
})

describe('a message over the computer’s limit', () => {
  it('is refused on the phone, the connection and the other requests go on', async () => {
    const { link } = await started([PC1], 'pc1')
    last().welcome()
    const save = (text: string) => link.invoke('novel:saveFile', { folder: 'F', path: 'manuscript/a.md', text, baseHash: 'h' })
    const sent = last().sent.length
    // Two bytes each once encoded: under the limit in characters, over it in bytes.
    const error = await save('é'.repeat(2_200_000)).then(
      () => null,
      (e: unknown) => e
    )
    expect(error).toMatchObject({ refused: true, tooLarge: true })
    expect((error as Error).message).toMatch(/too long/)
    // (Told apart from a project that has to be opened again.)
    expect((error as Error).message).not.toMatch(/not open/i)
    expect(last().sent).toHaveLength(sent)
    void save('é'.repeat(2_000_000)).catch(() => undefined)
    expect(last().sent).toHaveLength(sent + 1)
    expect(link.connected).toBe(true)
  })
})
