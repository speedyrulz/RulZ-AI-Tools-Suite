import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'
import { NotificationsBody } from '@renderer/components/settings/NotificationsSection'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { TooltipProvider } from '@renderer/components/ui'
import { useApp } from '@renderer/stores/app'
import { startEvents } from '@renderer/stores/events'
import { boot, teardown } from './helpers'

afterEach(teardown)

const body = (over: Partial<Parameters<typeof NotificationsBody>[0]>): string =>
  renderToString(createElement(NotificationsBody, { enabled: true, error: null, busy: false, onToggle: () => undefined, onTest: () => undefined, ...over }))

describe('notifications in the window', () => {
  it('has its card on the Settings page', async () => {
    await boot()
    const out = renderToString(createElement(TooltipProvider, null, createElement(SettingsPage)))
    expect(out).toContain('Notifications')
    expect(out).toContain('Tell me about my rental')
    expect(out).toContain('Do not disturb')
  })

  it('shows the switch and why a test did not appear', () => {
    expect(body({})).toContain('aria-checked="true"')
    expect(body({ enabled: false })).toContain('aria-checked="false"')
    expect(body({})).not.toContain('role="alert"')
    expect(body({ error: 'Windows did not show the notification.' })).toContain('Windows did not show the notification.')
  })

  it('opens the Rental page when a notification is clicked', async () => {
    const { fake } = await boot()
    const stop = startEvents()
    expect(useApp.getState().page).not.toBe('rental')
    fake.fake.openPage('rental')
    expect(useApp.getState().page).toBe('rental')
    stop()
  })
})
