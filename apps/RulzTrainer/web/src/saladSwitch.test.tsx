// @vitest-environment happy-dom
// Without `salad: true` in the app's state no page shows anything of SaladCloud; with it the Train page has a second send button and
// the GPUs page a switch between the clouds.
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { saladAccount } from './saladFixtures'
import { EMPTY_STATE } from './types'

const held = vi.hoisted(() => ({ salad: false }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useSaladOn: () => held.salad, useSnapshot: () => ({ state: { ...EMPTY_STATE, ...(held.salad ? { salad: true } : {}) }, conn: 'live' }) }))
vi.mock('./TrainConfigMenu', () => ({ ConfigMenu: () => null }))
vi.mock('./SaladSendDialog', () => ({ SaladSendDialog: () => createElement('p', null, 'the SaladCloud dialog') }))
import { GpusPage } from './GpusPage'
import { forgetChoices } from './kept'
import { Buttons, type Actions, type Gate } from './TrainSummary'
import { forgetGpuRoutes } from './useGpus'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
let host: HTMLDivElement
let root: Root
let asked: string[]
const show = (el: ReactElement) => act(async () => { root.render(el); await new Promise((r) => setTimeout(r, 15)) })
const btn = (text: string) => [...document.querySelectorAll('button')].find((b) => b.textContent?.trim() === text)
const click = (text: string) => act(async () => { btn(text)!.dispatchEvent(new MouseEvent('click', { bubbles: true })); await new Promise((r) => setTimeout(r, 15)) })
const buttons = (send = { can: true, why: '' }) => createElement(Buttons, {
  g: { startCan: true, startWhy: '', queueCan: true, queueWhy: '', issues: [] } as Gate, a: { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined } as Actions, send
})

beforeEach(() => {
  held.salad = false
  asked = []
  forgetGpuRoutes()
  forgetChoices()
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    asked.push(url)
    const body = url.endsWith('/salad') ? saladAccount() : url.endsWith('/salad/sends') ? { sends: [], runs_here: true } : url.includes('/salad/machines') ? { machines: [] } : null
    return new Response(JSON.stringify(body ?? { error: 'not_found', message: 'nf' }), { status: body ? 200 : 404 })
  }))
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
})
afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })

describe('SaladCloud switched off', () => {
  it('is nowhere on the pages, and its routes are not asked', async () => {
    await show(buttons())
    expect(btn('Send to vast.ai')).toBeTruthy()
    expect(document.body.textContent).not.toContain('SaladCloud')
    await show(createElement(GpusPage))
    expect(document.body.textContent).not.toContain('SaladCloud')
    expect(asked.filter((u) => u.includes('salad'))).toEqual([])
  })
})

describe('SaladCloud switched on', () => {
  beforeEach(() => { held.salad = true })
  it('has its own send button beside vast.ai\'s, held back by the same reasons', async () => {
    await show(buttons({ can: false, why: 'The settings are still loading.' }))
    expect(btn('Send to SaladCloud')!.disabled).toBe(true)
    expect(btn('Send to SaladCloud')!.title).toBe('The settings are still loading.')
    await show(buttons())
    await click('Send to SaladCloud')
    expect(document.body.textContent).toContain('the SaladCloud dialog')
  })
  it('the GPUs page begins with vast.ai and shows SaladCloud on a click', async () => {
    await show(createElement(GpusPage))
    expect(btn('vast.ai')!.getAttribute('aria-pressed')).toBe('true')
    expect(asked.filter((u) => u.includes('salad'))).toEqual([])
    await click('SaladCloud')
    expect(btn('SaladCloud')!.getAttribute('aria-pressed')).toBe('true')
    expect(document.body.textContent).toContain('This app has no SaladCloud machine open')
  })
})
