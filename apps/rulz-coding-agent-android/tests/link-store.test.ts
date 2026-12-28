import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { Computer } from '../src/lib/computers'

// The link store with the phone's storage and the app's one connection replaced: what it connects to, and when.

const prefs = new Map<string, unknown>()
let saveGate: Promise<void> | null = null

vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (prefs.has(key) ? prefs.get(key) : fallback),
  savePref: async (key: string, value: unknown) => {
    if (saveGate) await saveGate
    prefs.set(key, value)
  },
  deviceName: async () => 'Pixel'
}))

const calls: string[] = []
let target: Computer | null = null
let linkState: (s: object) => void = () => undefined
let overName = false
vi.mock('../src/lib/remote', () => ({
  link: {
    state: { kind: 'idle' },
    get target() {
      return target
    },
    onState: (f: (s: object) => void) => {
      linkState = f
      return () => undefined
    },
    get overName() {
      return overName
    },
    connect: (c: Computer) => {
      target = c
      calls.push(`connect ${c.id}`)
    },
    hold: (c: Computer, _device: string, reason: string) => {
      target = c
      calls.push(`hold ${c.id} ${reason}`)
    },
    disconnect: () => {
      target = null
      calls.push('disconnect')
    }
  }
}))

const pc = (id: string, extra: Partial<Computer> = {}): Computer => ({ id, name: `pc-${id}`, host: `100.0.0.${id.length}`, port: 7420, token: 't', ...extra })

async function freshStore() {
  vi.resetModules()
  calls.length = 0
  target = null
  return (await import('../src/stores/link')).useLink
}

describe('the link store', () => {
  beforeEach(() => {
    prefs.clear()
    saveGate = null
  })

  it('does not try a computer that turned the phone away when the app starts; it shows why', async () => {
    prefs.set('computers', [pc('a', { slot: 0, denied: 'wrong-code' }), pc('b', { slot: 1 })])
    prefs.set('currentComputer', 'a')
    const useLink = await freshStore()
    await useLink.getState().load()
    expect(calls).toEqual(['hold a wrong-code'])
    // Choosing it is the owner's own try.
    useLink.getState().select('a')
    expect(calls.at(-1)).toBe('connect a')
  })

  it('keeps which of the two addresses worked', async () => {
    prefs.set('computers', [pc('a', { slot: 0, dns: 'a.ts.net' })])
    prefs.set('currentComputer', 'a')
    const useLink = await freshStore()
    await useLink.getState().load()
    for (const name of [true, false]) {
      overName = name
      linkState({ kind: 'connected', name: 'a', version: '1.0.0' })
      expect(useLink.getState().computers[0].nameFirst).toBe(name)
      await vi.waitFor(() => expect((prefs.get('computers') as Computer[])[0].nameFirst).toBe(name))
    }
  })

  it('connects a computer that was not refused when the app starts', async () => {
    prefs.set('computers', [pc('a', { slot: 0 })])
    prefs.set('currentComputer', 'a')
    const useLink = await freshStore()
    await useLink.getState().load()
    expect(calls).toEqual(['connect a'])
  })

  it('does not connect a newly paired computer after the owner chose another one while it was being saved', async () => {
    prefs.set('computers', [pc('a', { slot: 0 })])
    prefs.set('currentComputer', 'a')
    const useLink = await freshStore()
    await useLink.getState().load()
    let release = (): void => undefined
    saveGate = new Promise<void>((r) => (release = r))
    const adding = useLink.getState().add({ name: 'new-pc', host: '100.0.0.9', port: 7420, token: 'n' })
    // While the save is slow, the owner goes back to the first computer.
    useLink.getState().select('a')
    release()
    await adding
    expect(useLink.getState().currentId).toBe('a')
    expect(target?.id).toBe('a')
    expect(calls.at(-1)).toBe('connect a')
  })
})
