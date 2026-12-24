import { afterEach, describe, expect, it, vi } from 'vitest'
const prefs = vi.hoisted(() => ({} as Record<string, unknown>))
vi.mock('../src/lib/native', () => ({ isNative: false, loadPref: async (k: string, f: unknown) => prefs[k] ?? f, savePref: async (k: string, v: unknown) => { prefs[k] = v; return true }, deviceName: async () => 'x' }))
const urls: string[] = []
class S { onopen = null; onmessage = null; onclose: null | (() => void) = null; onerror = null; readyState = 0; constructor(u: string) { urls.push(u); setTimeout(() => this.onclose?.(), 1) } send() {} close() {} }
vi.stubGlobal('WebSocket', S)
import { cleanHost, parsePairingLink, validHost } from '../src/lib/computers'
import { useLink } from '../src/stores/link'
import { link } from '../src/lib/remote'
afterEach(() => link.disconnect())
describe('pairing', () => {
  it('a link never makes the phone connect to a host the Connect question does not name', async () => {
    await useLink.getState().add({ name: 'my-pc', host: '100.88.114.32', port: 7421, token: 'good' })
    const id = useLink.getState().currentId
    const p = parsePairingLink('rulzwriter://pair?host=100.88.114.32&port=7421&token=x&name=my-pc&dns=evil.example.com')!
    urls.length = 0
    await useLink.getState().add(p)
    // What App.tsx's sheet shows: name, host, port.
    await new Promise((r) => setTimeout(r, 1200))
    expect(useLink.getState().currentId).toBe(id)
    expect(urls.length).toBeGreaterThan(0)
    expect(urls.filter((u) => !u.includes(p.host))).toEqual([])
  })
  it('refuses a typed address that can never work', () => {
    for (const bad of ['', 'my pc', 'pc!', '100.1.2.3,', '100.88.114.322', '100.88.1114.32', '100.88.114..32']) expect(validHost(cleanHost(bad)), bad).toBe(false)
    for (const good of ['100.88.114.32', 'http://100.88.114.32:7421/x', 'my-pc', 'pc.tail1.ts.net', 'fd7a:115c::1']) expect(validHost(cleanHost(good)), good).toBe(true)
  })
})
