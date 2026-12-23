// The watch timer of phone access repeats nothing while Tailscale stays off.
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import type { PhoneStatus } from '../src/shared/phone'
import type { AppSettings } from '../src/shared/types'
import { PhoneAccess } from '../src/main/phone/access'
import { PhoneServer, type PhoneHost } from '../src/main/phone/server'

function setup(phoneEnabled = true) {
  const h = { settings: { ...DEFAULT_SETTINGS, phoneEnabled, phonePort: 0, phoneToken: 'x' } as AppSettings, addresses: [] as string[], emitted: [] as PhoneStatus[] }
  const host: PhoneHost = { version: '1', name: 'pc', subscribe: () => () => undefined, invoke: async () => undefined, release: () => undefined }
  const access = new PhoneAccess({
    settings: { get: () => h.settings, update: async (patch) => (h.settings = { ...h.settings, ...patch }) },
    host,
    emit: (s) => h.emitted.push(s),
    addresses: () => h.addresses,
    dnsName: async () => undefined
  })
  return Object.assign(h, { access })
}

describe('phone access without Tailscale', () => {
  it('reports it once, not at every look', async () => {
    const h = setup()
    const close = vi.spyOn(PhoneServer.prototype, 'close')
    try {
      for (let i = 0; i < 5; i++) await h.access.start()
      expect(h.emitted.map((s) => s.state)).toEqual(['no-tailscale'])
      expect(close).toHaveBeenCalledTimes(1)
    } finally {
      await h.access.dispose()
      close.mockRestore()
    }
  })

  it('still reports a new port, and being turned off and on again', async () => {
    const h = setup()
    try {
      await h.access.start()
      h.settings = { ...h.settings, phonePort: 45_678 }
      await h.access.start()
      expect(h.emitted.map((s) => s.port)).toEqual([0, 45_678])
      await h.access.setEnabled(false)
      expect(await h.access.setEnabled(true)).toMatchObject({ enabled: true, state: 'no-tailscale' })
      expect(h.emitted.map((s) => s.state)).toEqual(['no-tailscale', 'no-tailscale', 'off', 'no-tailscale'])
    } finally {
      await h.access.dispose()
    }
  })

  it('still closes the server when Tailscale goes away, and listens when it comes back', async () => {
    const h = setup()
    const close = vi.spyOn(PhoneServer.prototype, 'close')
    try {
      h.addresses = ['127.0.0.1']
      await h.access.start()
      expect(h.access.status().state).toBe('on')
      close.mockClear()
      h.addresses = []
      await h.access.start()
      expect(close).toHaveBeenCalledTimes(1)
      expect(h.emitted.at(-1)?.state).toBe('no-tailscale')
      h.addresses = ['127.0.0.1']
      await h.access.start()
      expect(h.emitted.at(-1)?.state).toBe('on')
    } finally {
      await h.access.dispose()
      close.mockRestore()
    }
  })
})
