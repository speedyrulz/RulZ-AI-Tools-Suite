// @vitest-environment happy-dom
// Settings > Notifications: the two boxes a channel opts into (a picture, a link), with where the picture goes printed
// beside them, both off for a new channel, and saved under the keys the server reads.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SettingsPage, forgetSettingsKeep } from './SettingsPage'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const channel = { id: 'c1', kind: 'ntfy', url_masked: 'https://ntfy.sh/…', has_url: true, enabled: true, events: ['run_finished'], send_pictures: false, link: false }
let saved: { channels: Record<string, unknown>[] } | null = null
let root: Root | null = null

const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
const button = (label: string) => [...(document.querySelector('[role="dialog"]') ?? document).querySelectorAll('button')].find((b) => b.textContent?.trim() === label || b.getAttribute('aria-label') === label)!
const press = async (label: string) => { await act(async () => { button(label).click() }); await flush() }

beforeEach(() => {
  saved = null
  forgetSettingsKeep()
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const path = String(url).split('?')[0]
    if (init?.method === 'PUT' && path === '/api/v1/settings/notify') saved = JSON.parse(String(init.body))
    const body = path === '/api/v1/settings/notify'
      ? { channels: [channel], kinds: { ntfy: 'ntfy' }, events: { local: {}, fleet: {}, spend: {} }, defaults: [], errors: {} }
      : path === '/api/v1/settings'
        ? { local: true, native_dialog: false, history: { folder: 'D:/hist', missing: false, moving: false }, notify: { configured: true, channels: 1 }, after: { action: 'nothing', command: '', counting: false, seconds_left: null, notice: '' }, autostop: null }
        : {}
    return { ok: true, status: 200, text: async () => JSON.stringify(body), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
})

describe('pictures and the link in the notification settings', () => {
  it('are off until ticked, say where the picture goes, and are saved as send_pictures and link', async () => {
    const host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
    await act(async () => { root!.render(createElement(SettingsPage)) })
    await flush()
    await press('Edit notifications')
    for (const label of ['Send pictures', 'Link to the run']) expect(button(label).getAttribute('aria-checked')).toBe('false')
    expect(document.body.textContent).toContain('anyone who knows a public ntfy topic can see it')
    expect(document.body.textContent).toContain('names of this PC and of your tailnet')
    await press('Send pictures')
    await press('Link to the run')
    await press('Save')
    expect(saved!.channels[0]).toMatchObject({ send_pictures: true, link: true })
    expect(saved!.channels[0]).not.toHaveProperty('pictures')
  })
})
