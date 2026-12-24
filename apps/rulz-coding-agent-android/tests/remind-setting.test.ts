import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'

// Settings > Notifications: the "Remind me again" switch, on the phone.

vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} })
vi.stubGlobal('document', { documentElement: { classList: { toggle() {} } }, addEventListener() {} })
vi.mock('sonner', () => ({ toast: {} }))
vi.mock('../src/lib/native', async (original) => ({ ...(await original<object>()), isNative: true }))
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return {
    create: (init: never) => {
      const store = createStore(init) as { getState: () => unknown }
      return Object.assign((select?: (s: unknown) => unknown) => (select ? select(store.getState()) : store.getState()), store)
    }
  }
})

let html = ''
const switchTag = async (prefs: object): Promise<string> => {
  const { useAlerts } = await import('../src/stores/alerts')
  const { useApp } = await import('../src/stores/app')
  const { DEFAULT_SETTINGS } = await import('../src/shared/defaults')
  const { Settings } = await import('../src/pages/Settings')
  useAlerts.setState((s) => ({ prefs: { ...s.prefs, ...prefs } }))
  useApp.setState({ settings: DEFAULT_SETTINGS as never })
  html = renderToString(createElement(Settings))
  expect(html).toContain('After 5 and 15 minutes, if I&#x27;m still waiting')
  return /<button[^>]*aria-label="Remind me again"[^>]*>/.exec(html)?.[0] ?? ''
}

describe('the "Remind me again" switch', () => {
  it('is on by default', async () => {
    const tag = await switchTag({ waiting: true })
    expect(tag).toContain('aria-checked="true"')
    expect(tag).not.toContain('disabled=""')
  })
  it('is off and can not be used while "When I\'m waiting for you" is off', async () => {
    const tag = await switchTag({ waiting: false })
    expect(tag).toContain('aria-checked="false"')
    expect(tag).toContain('disabled=""')
  })
  it('says what it needs when the background connection is off', async () => {
    const needs = 'While you use other apps, this needs'
    await switchTag({ waiting: true, background: true })
    expect(html).not.toContain(needs)
    await switchTag({ waiting: true, background: false })
    expect(html).toContain(needs)
  })
})
