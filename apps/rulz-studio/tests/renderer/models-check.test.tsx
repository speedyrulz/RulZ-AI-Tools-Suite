import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { api } from '@renderer/lib/api'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { useApp } from '@renderer/stores/app'
import { useServers } from '@renderer/stores/servers'
import { boot, teardown, type Harness } from './helpers'

vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('the ComfyUI folder field and the Models section on the Settings page', () => {
  it('shows a folder field for each server on this PC and a Models card with a Refresh button', () => {
    const out = html(SettingsPage)
    expect(out).toContain('ComfyUI folder on this PC')
    expect(out).toContain('>Models<')
    expect(out).toContain('>Refresh<')
    expect(out).not.toContain('WSL')
  })

  it('saves a folder, keeps what was saved in the settings, and clears it again', async () => {
    const id = useServers.getState().servers[0].id
    const r = await useServers.getState().setComfyFolder(id, 'C:\\ai\\ComfyUI')
    expect(r?.saved).toBe(true)
    expect(useApp.getState().settings?.comfyFolders?.[id]).toBe('C:\\ai\\ComfyUI')
    expect(useServers.getState().servers[0].comfyRoot).toBe('C:\\ai\\ComfyUI')
    expect(html(SettingsPage)).toContain('value="C:\\ai\\ComfyUI"')
    expect((await useServers.getState().setComfyFolder(id, '  '))?.saved).toBe(true)
    expect(useApp.getState().settings?.comfyFolders?.[id]).toBeUndefined()
    expect(useServers.getState().servers[0].comfyRoot).toBeUndefined()
  })

  it('hands the plain reason back for a folder that is refused, and changes nothing', async () => {
    const id = useServers.getState().servers[0].id
    const r = await useServers.getState().setComfyFolder(id, 'D:\\nowhere')
    expect(r).toMatchObject({ saved: false, problem: 'That folder does not exist.' })
    expect(useApp.getState().settings?.comfyFolders).toBeUndefined()
  })

  it('runs the check through the window API', async () => {
    const report = await api().modelsCheck.run()
    expect(report.servers.length).toBeGreaterThan(0)
    expect(h.fake.fake.state.calls).toContain('modelsCheck.run')
  })
})
