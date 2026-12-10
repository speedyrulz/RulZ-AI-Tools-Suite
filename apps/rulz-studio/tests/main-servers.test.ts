import { describe, expect, it } from 'vitest'
import type { ServerConfig, StudioSettings } from '../src/shared/types'
import type { ComfyClient } from '../src/main/contracts'
import { createServerRegistry, decodeWsl, detectWsl } from '../src/main/servers'

function fakeSettings(init: Partial<StudioSettings> = {}) {
  let s = { clientId: 'cid-12345', manualServers: [], disabledServerIds: [], ...init } as StudioSettings
  return {
    firstStart: true,
    get: () => structuredClone(s),
    set: (p: Partial<StudioSettings>) => ((s = { ...s, ...p }), structuredClone(s))
  }
}
const launcher = (id: string, port: number): ServerConfig => ({
  id, name: id, url: `http://127.0.0.1:${port}`, source: 'launcher', enabled: true
})
const fakeClient = (url: string, clientId: string): ComfyClient => ({ baseUrl: url, clientId }) as ComfyClient

describe('detectWsl', () => {
  it('takes the first real distro and its user', async () => {
    const calls: string[][] = []
    const info = await detectWsl(async (args) => {
      calls.push(args)
      return args[0] === '-l' ? 'docker-desktop\r\nUbuntu-24.04\r\n' : 'someone\n'
    })
    expect(info).toEqual({ distro: 'Ubuntu-24.04', user: 'someone' })
    expect(calls[1]).toEqual(['-d', 'Ubuntu-24.04', '--exec', 'whoami'])
  })
  it('gives nothing when wsl fails', async () => {
    expect(await detectWsl(async () => { throw new Error('timeout') })).toEqual({})
  })
  it('decodes UTF-16 output', () => {
    expect(decodeWsl(Buffer.from('Ubuntu\r\n', 'utf16le'))).toBe('Ubuntu\r\n')
    expect(decodeWsl(Buffer.from('Ubuntu\n', 'utf8'))).toBe('Ubuntu\n')
  })
})

describe('server registry', () => {
  it('passes the WSL defaults to the launcher reader', () => {
    let seen: unknown
    const reg = createServerRegistry({
      appData: 'A', settings: fakeSettings(), wsl: { distro: 'D', user: 'u' }, makeClient: fakeClient,
      readLauncher: (_a, d) => ((seen = d), [launcher('launcher:x', 8188)])
    })
    expect(reg.list()).toHaveLength(1)
    expect(seen).toEqual({ distro: 'D', user: 'u' })
  })

  it('adds, disables, removes manual servers and keeps one client per server', () => {
    const made: string[] = []
    const reg = createServerRegistry({
      appData: 'A', settings: fakeSettings(), readLauncher: () => [launcher('launcher:x', 8188)],
      makeClient: (u, c) => (made.push(u), fakeClient(u, c))
    })
    const list = reg.addManual('Box', 'localhost:9000')
    expect(list.map((c) => c.id)).toEqual(['launcher:x', 'manual:http://localhost:9000'])
    expect(() => reg.addManual('Dup', 'http://127.0.0.1:8188')).toThrow(/already/)
    const a = reg.handles()
    const b = reg.handles()
    expect(a[1].client).toBe(b[1].client)
    expect(made).toHaveLength(2)
    expect(reg.setEnabled('launcher:x', false).find((c) => c.id === 'launcher:x')?.enabled).toBe(false)
    expect(reg.handles().map((h) => h.config.id)).toEqual(['manual:http://localhost:9000'])
    expect(() => reg.removeManual('launcher:x')).toThrow()
    expect(reg.removeManual('manual:http://localhost:9000').map((c) => c.id)).toEqual(['launcher:x'])
    expect(() => reg.setEnabled('manual:nope', true)).toThrow()
  })

  it('seeds the two local ports only with no launcher config and no manual servers', () => {
    const none = createServerRegistry({ appData: 'A', settings: fakeSettings(), readLauncher: () => [], makeClient: fakeClient })
    none.seedDefaults()
    expect(none.list().map((c) => c.url)).toEqual(['http://127.0.0.1:8188', 'http://127.0.0.1:8189'])
    const withLauncher = createServerRegistry({
      appData: 'A', settings: fakeSettings(), readLauncher: () => [launcher('launcher:x', 8188)], makeClient: fakeClient
    })
    withLauncher.seedDefaults()
    expect(withLauncher.list()).toHaveLength(1)
  })

  it('picks up WSL defaults found later', () => {
    const seen: unknown[] = []
    const reg = createServerRegistry({
      appData: 'A', settings: fakeSettings(), makeClient: fakeClient,
      readLauncher: (_a, d) => (seen.push(d), [launcher('launcher:x', 8188)]), now: () => 0
    })
    reg.list()
    reg.setWsl({ distro: 'D', user: 'u' })
    reg.list()
    expect(seen).toEqual([{ distro: undefined, user: undefined }, { distro: 'D', user: 'u' }])
  })

  it('is empty with noServers', () => {
    const reg = createServerRegistry({
      appData: 'A', settings: fakeSettings({ manualServers: [{ name: 'a', url: 'http://a:1' }] }),
      readLauncher: () => [launcher('launcher:x', 8188)], makeClient: fakeClient, noServers: true
    })
    reg.seedDefaults()
    expect(reg.list()).toEqual([])
    expect(reg.handles()).toEqual([])
  })
})
