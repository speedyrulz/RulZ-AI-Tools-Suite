/// <reference lib="dom" />
// The theme after a settings save that failed.
import { expect, it, vi } from 'vitest'

vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

it('the window shows the saved theme again when saving the new one failed', async () => {
  const dark = { on: false }
  vi.stubGlobal('document', { documentElement: { classList: { toggle: (_c: string, v: boolean) => (dark.on = v) } } })
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
  vi.stubGlobal('window', {
    matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
    rulz: {
      invoke: async (ch: string) => {
        if (ch === 'settings:get') return { theme: 'light', re: {} }
        if (ch === 'settings:update' || ch === 'settings:set') throw new Error('disk full')
        return null
      },
      on: () => () => undefined
    }
  })
  const { useApp } = await import('../src/renderer/src/stores/app')
  await useApp.getState().init()
  expect(dark.on).toBe(false)
  await useApp.getState().setTheme('dark')
  expect(useApp.getState().settings?.theme).toBe('light')
  expect(dark.on).toBe(false)
})
